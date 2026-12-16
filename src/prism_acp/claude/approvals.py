"""PERMISSION PROMPTS FOR CLAUDE: a person approves a tool call before it runs.

Claude Code's documented route in ``-p`` mode is a PreToolUse command hook. This supplies one for a single invocation
(``--settings``), a private channel the hook hands each call to (:mod:`.approval_server`), and the mapping both ways.
Ported from prism-acp-php 0.2.0 ``Approvals`` and ``PhpRuntime`` (prism-acp-ts src/claude/approvals.ts).

FAILS CLOSED. Only an explicit "allow once" allows. A cancelled request, an unknown option, no handler, a wrong token,
no channel, a malformed answer: deny, or exit 2, which blocks. The hook is also marked ``onFailure: "block"``.

The hook is :mod:`.approval_hook`, a stdlib-only Python script run with ``-I -S`` by a verified interpreter, where
the reference's is a Node script. It runs as a GUARD that maps only its worker's validated explicit allow (exit 42) to
exit 0 and everything else to 2: Claude Code treats an empty or plain-text exit 0, and a non-2 failure, as permission
to run the tool, so a crash anywhere must never look like either.
"""

from __future__ import annotations

import ntpath
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from typing import Any

from .. import _js, json_codec
from .. import env as child_env
from ..agent.events import PermissionOutcome
from ..process import windows_command
from ..process.errors import ContainmentUnavailable, ProcessTreeError

#: How long a call may wait for a person, in seconds: a person may be away.
WAIT_SECONDS = 86_400

#: The hook worker's exit status for a validated explicit allow. Only the guard may see it.
EXPLICIT_ALLOW = 42

_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z", re.ASCII)
_TOOL_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z", re.ASCII)
_UNSAFE_PATH = re.compile("[\x00\r\n]")


def cli_version(value: Any) -> str | None:
    """``onFailure: block`` needs stable Claude 2.1.295 or later; no opaque or prerelease version claims."""
    if not isinstance(value, str):
        return None
    match = _VERSION.match(value)
    if match is None:
        return None
    parts = match.groups()
    for part in parts:
        if len(part) > 16 or (len(part) == 16 and part > "9007199254740991"):
            return None
    major, minor, patch = (int(part) for part in parts)
    if major > 2 or (major == 2 and (minor > 1 or (minor == 1 and patch >= 295))):
        return value
    return None


def wait_seconds(seconds: Any) -> int:
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int)
        or seconds < 1
        or seconds > WAIT_SECONDS
    ):
        raise ValueError("permission prompt timeout must be from 1 to 86400 seconds")
    return seconds


def is_absolute_path(path: str) -> bool:
    """An absolute Windows path with a drive or a UNC share: never drive-relative (``\\\\x``) or relative."""
    return windows_command.is_absolute(path)


def matcher(tools: list[str]) -> str:
    """Claude's matcher for the named tools. Only the explicit sentinel ``["*"]`` selects every tool (``""``)."""
    if not isinstance(tools, list) or len(tools) == 0:
        raise ValueError("permission prompts need at least one tool name")
    if tools == ["*"]:
        return ""
    for tool in tools:
        # A tool name that could widen the hook's matcher (a regular expression) is refused.
        if not isinstance(tool, str) or _TOOL_NAME.match(tool) is None:
            raise ValueError(
                "refusing tool name "
                + (json_codec.encode(tool) if isinstance(tool, str) else _js.describe(tool))
                + ": a tool name is a single identifier"
            )
    return "|".join(tools)


def settings(
    python_binary: str, hook_path: str, tools: list[str], timeout_seconds: int = WAIT_SECONDS
) -> dict[str, Any]:
    """The ``--settings`` hooks for this invocation: one exec-form PreToolUse guard for the named tools. The verified
    interpreter and hook path are separate arguments, so a path with spaces is never re-split."""
    match = matcher(tools)
    wait = wait_seconds(timeout_seconds)
    for path in (python_binary, hook_path):
        if path == "" or _UNSAFE_PATH.search(path) is not None or not is_absolute_path(path):
            raise ValueError("permission hook paths must be absolute single-line paths")
    return {
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": match,
                    "hooks": [
                        {
                            "type": "command",
                            "command": python_binary,
                            "args": ["-I", "-S", hook_path, "guard", str(wait)],
                            "timeout": wait + 5,
                            "onFailure": "block",
                        }
                    ],
                }
            ]
        }
    }


def permission_request_for(hook_input: dict[str, Any]) -> dict[str, Any]:
    """The request a client sees: the same shape the Codex driver raises, with Allow once and Deny."""
    tool = _js.string(hook_input, "tool_name")
    tool = "Tool" if tool is None else tool
    args = hook_input.get("tool_input")
    summary = ""
    for key in ("command", "file_path", "url", "description"):
        found = _js.string(args, key)
        if found is not None:
            summary = found
            break
    tool_call_id = _js.string(hook_input, "tool_use_id")
    return {
        "toolCall": {
            "toolCallId": "claude-permission-" + secrets.token_hex(4)
            if tool_call_id is None
            else tool_call_id,
            "title": f"{tool}: {summary}" if summary != "" else tool,
            "rawInput": args,
        },
        "options": [
            {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
            {"optionId": "reject_once", "name": "Deny", "kind": "reject_once"},
        ],
    }


def decision_for(outcome: Any) -> dict[str, str]:
    """The hook's answer: allow ONLY for an explicit "allow once". The client's own reason when it gave one."""
    if not isinstance(outcome, PermissionOutcome):
        outcome = PermissionOutcome.cancelled()
    if outcome.allows_once():
        return {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "permissionDecisionReason": outcome.reason or "Allowed by the person.",
        }
    fallback = (
        "The request was cancelled."
        if outcome.outcome == "cancelled"
        else "The person denied this tool call."
    )
    return {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": outcome.reason or fallback,
    }


def hook_source() -> bytes:
    """The hook script's bytes, installed into each session's private directory."""
    with open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "approval_hook.py"), "rb"
    ) as handle:
        return handle.read()


# --- the interpreter that runs the hook ---------------------------------------------------------------------------

_PROBE_SECONDS = 5.0
_PROBE_BOUND = 256


def python_runtime(given: str | None) -> str:
    """A verified absolute path to a console Python interpreter for the hook.

    ``None`` means this process's own interpreter. Refused: a relative, multi-line or missing path, a windowed
    ``pythonw`` (no stdout: every answer would be lost), an embedded host with no interpreter, and anything that does
    not run ``-I -S -c`` under containment, print exactly the probe's random token and exit 0 with nothing on stderr.
    """
    if sys.platform != "win32":
        raise ContainmentUnavailable(
            "Claude permission prompts require Windows Job Object containment in this release"
        )
    if given is None:
        given = sys.executable or ""
    if (
        given == ""
        or _UNSAFE_PATH.search(given) is not None
        or not is_absolute_path(given)
        or not os.path.isfile(given)
    ):
        raise ProcessTreeError(
            "Claude permission prompts require an absolute existing Python interpreter path"
        )
    path = os.path.realpath(given)
    if ntpath.basename(path).lower().startswith("pythonw"):
        raise ProcessTreeError(
            "a windowed pythonw interpreter cannot answer a hook; permission prompts refused"
        )
    expected = "prism-acp-python-" + secrets.token_hex(12)
    code = f"import sys\nsys.stdout.write({expected!r})\nsys.stdout.flush()"
    if not _probe(path, ["-I", "-S", "-c", code], expected):
        raise ProcessTreeError(
            "the selected python_binary did not verify as a working Python interpreter; permission prompts refused"
        )
    return path


def _probe(path: str, args: list[str], expected: str) -> bool:
    """Run the interpreter once, suspended into its own Job Object before its first instruction, and bounded."""
    assert sys.platform == "win32"
    from ..process.job_object import Job, JobError, resume_suspended

    create_suspended = 0x00000004
    create_no_window = 0x08000000
    try:
        job = Job()
    except JobError:
        return False
    try:
        try:
            popen = subprocess.Popen(
                [path, *args],
                executable=path,
                cwd=os.path.dirname(path),
                env=child_env.build(os.environ).env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                close_fds=True,
                creationflags=create_suspended | create_no_window,
            )
        except OSError:
            return False
        out: dict[str, bytes] = {"stdout": b"", "stderr": b""}

        def drain(name: str, stream: Any) -> None:
            # Bounded: a hostile binary that floods its output fills the pipe and is ended with the job.
            while len(out[name]) <= _PROBE_BOUND:
                try:
                    chunk = os.read(stream.fileno(), 4096)
                except OSError:
                    return
                if not chunk:
                    return
                out[name] += chunk

        try:
            job.assign(popen.pid)
            if not resume_suspended(popen.pid):
                return False
            readers = [
                threading.Thread(target=drain, args=("stdout", popen.stdout), daemon=True),
                threading.Thread(target=drain, args=("stderr", popen.stderr), daemon=True),
            ]
            for reader in readers:
                reader.start()
            deadline = time.monotonic() + _PROBE_SECONDS
            try:
                code = popen.wait(_PROBE_SECONDS)
            except subprocess.TimeoutExpired:
                return False
            for reader in readers:
                reader.join(max(0.0, deadline - time.monotonic()))
            survivors = job.end_tree()
            return (
                code == 0
                and out["stdout"] == expected.encode("ascii")
                and out["stderr"] == b""
                and survivors == 0
            )
        except JobError:
            return False
        finally:
            if popen.poll() is None:
                popen.kill()
            for stream in (popen.stdout, popen.stderr):
                if stream is not None:
                    stream.close()
    finally:
        job.terminate()
        job.close()
