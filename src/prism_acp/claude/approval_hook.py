"""prism-acp's Claude PreToolUse hook. STANDALONE: standard library only, never imports prism_acp.

Installed into each session's private directory and run by Claude Code as
``<python> -I -S approve.py guard <wait-seconds>``. Two roles in one file:

- ``guard`` (what Claude runs): starts this same script as a ``worker`` with the same interpreter, hands it the hook
  input, and exits 0 ONLY when the worker exited 42 having printed a canonical, valid ``allow``. A valid ``deny`` exits
  2 with that JSON; anything else (a crash, a timeout, a silent exit 0, odd output) prints a deny and exits 2. Claude
  Code treats an empty or plain-text exit 0, and a non-2 failure, as permission to run the tool, so nothing but a
  validated allow may ever leave this process as 0.
- ``worker``: sends the token and the hook input over the loopback channel named in ``PRISM_ACP_APPROVAL_SOCKET``
  (token in ``PRISM_ACP_APPROVAL_TOKEN``; both come from the environment, never argv), validates the answer, prints
  it canonically and exits 42 for allow, 2 for anything else. Never install the worker as an unguarded hook.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from typing import Any, NoReturn

EXPLICIT_ALLOW = 42
MAX_BYTES = 1_000_000
MAX_WAIT = 86_400
_FAILED = "prism-acp: approval hook failed or denied; tool call blocked\n"


def canonical(decision: str, reason: str) -> bytes:
    return (
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": decision,
                    "permissionDecisionReason": reason,
                }
            },
            ensure_ascii=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("ascii")


def valid_answer(parsed: Any) -> str | None:
    """The decision in a parsed answer, or None unless it is exactly our three-field PreToolUse decision."""
    if not isinstance(parsed, dict) or list(parsed.keys()) != ["hookSpecificOutput"]:
        return None
    answer = parsed["hookSpecificOutput"]
    if not isinstance(answer, dict) or len(answer) != 3:
        return None
    if answer.get("hookEventName") != "PreToolUse":
        return None
    if not isinstance(answer.get("permissionDecisionReason"), str):
        return None
    decision = answer.get("permissionDecision")
    return decision if decision in ("allow", "deny") else None


def write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while len(view) > 0:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short write")
        view = view[written:]


def read_bounded(stream_fd: int, limit: int) -> bytes | None:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(stream_fd, 65536)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def wait_of(text: str) -> int | None:
    if not text.isascii() or not text.isdigit() or len(text) > 6:
        return None
    value = int(text)
    return value if 1 <= value <= MAX_WAIT else None


def strict_json(data: bytes) -> Any:
    """A JSON value from UTF-8 bytes, refusing NaN/Infinity and invalid UTF-8; raises ValueError."""

    def refuse(name: str) -> NoReturn:
        raise ValueError(name)

    return json.loads(data.decode("utf-8", "strict"), parse_constant=refuse)


# --- worker -------------------------------------------------------------------------------------------------------


def worker(wait: int) -> NoReturn:
    deadline = time.monotonic() + wait

    def block(why: str) -> NoReturn:
        try:
            write_all(1, canonical("deny", why))
        finally:
            os._exit(2)

    address = os.environ.get("PRISM_ACP_APPROVAL_SOCKET", "")
    token = os.environ.get("PRISM_ACP_APPROVAL_TOKEN", "")
    host, _, port_text = address.rpartition(":")
    # The channel is loopback, always: an address naming anything else is refused, not dialled.
    if (
        host != "127.0.0.1"
        or not port_text.isascii()
        or not port_text.isdigit()
        or len(port_text) > 5
    ):
        block("no approval channel; the tool call is blocked")
    port = int(port_text)
    if not 1 <= port <= 65535 or len(token) != 64 or not token.isascii() or not token.isalnum():
        block("no approval channel; the tool call is blocked")

    body = read_bounded(0, MAX_BYTES)
    try:
        if body is None or not isinstance(strict_json(body), dict):
            raise ValueError("not an object")
    except ValueError:
        block("unreadable hook input; the tool call is blocked")

    try:
        connection = socket.create_connection((host, port), timeout=10)
    except OSError:
        block("the approval channel is unreachable; the tool call is blocked")
    try:
        connection.settimeout(max(0.1, deadline - time.monotonic()))
        connection.sendall(token.encode("ascii") + b"\n" + body)
        connection.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        total = 0
        while True:
            connection.settimeout(max(0.01, deadline - time.monotonic()))
            chunk = connection.recv(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_BYTES:
                block("approval answer is too large; the tool call is blocked")
            chunks.append(chunk)
    except OSError:
        block("approval timed out or the channel failed; the tool call is blocked")
    finally:
        connection.close()
    answer = b"".join(chunks)
    status, newline, rest = answer.partition(b"\n")
    if newline == b"" or status != b"200":
        block("the approval channel refused; the tool call is blocked")
    try:
        parsed = strict_json(rest)
    except ValueError:
        block("unreadable answer; the tool call is blocked")
    decision = valid_answer(parsed)
    if decision is None:
        block("unreadable answer; the tool call is blocked")
    # Reconstruct only our decision; never forward other hook fields (updatedInput, continue, ...).
    write_all(1, canonical(decision, parsed["hookSpecificOutput"]["permissionDecisionReason"]))
    os._exit(EXPLICIT_ALLOW if decision == "allow" else 2)


# --- guard --------------------------------------------------------------------------------------------------------


def guard(wait: int) -> NoReturn:
    def fail() -> NoReturn:
        try:
            write_all(
                1, canonical("deny", "No valid approval was received; the tool call is blocked.")
            )
            write_all(2, _FAILED.encode("ascii"))
        finally:
            os._exit(2)

    body = read_bounded(0, MAX_BYTES)
    if body is None:
        fail()
    flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
    child = None
    try:
        child = subprocess.Popen(
            [sys.executable, "-I", "-S", os.path.abspath(__file__), "worker", str(wait)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=flags,
        )
        # Internal deadline one second past the worker's own, and before Claude's (wait + 5).
        out, _ = child.communicate(body, timeout=wait + 1)
        code = child.returncode
    except BaseException:  # noqa: BLE001  (fail closed: any failure blocks the tool call)
        if child is not None:
            try:
                child.kill()
            except BaseException:  # noqa: BLE001, S110  (already gone)
                pass
        fail()
    if len(out) > MAX_BYTES:
        fail()
    try:
        parsed = strict_json(out)
    except ValueError:
        fail()
    decision = valid_answer(parsed)
    if decision is None:
        fail()
    reason = parsed["hookSpecificOutput"]["permissionDecisionReason"]
    if out != canonical(decision, reason):
        fail()
    if code == EXPLICIT_ALLOW and decision == "allow":
        write_all(1, out)
        os._exit(0)
    if code == 2 and decision == "deny":
        # A valid denial is passed on; worker error text and unvalidated output never are.
        write_all(1, out)
        write_all(2, _FAILED.encode("ascii"))
        os._exit(2)
    fail()


def main(argv: list[str]) -> NoReturn:
    role = argv[1] if len(argv) == 3 else ""
    wait = wait_of(argv[2]) if len(argv) == 3 else None
    if wait is None or role not in ("guard", "worker"):
        write_all(
            1, canonical("deny", "The approval hook was misconfigured; the tool call is blocked.")
        )
        os._exit(2)
    if role == "guard":
        guard(wait)
    worker(wait)


if __name__ == "__main__":
    try:
        main(sys.argv)
    except BaseException:  # noqa: BLE001, S110  (fail closed: exit 2 below)
        pass
    # Nothing reaches here but a failure: every success path left through os._exit.
    os._exit(2)
