"""The permission channel and the hook FAIL CLOSED: only an explicit allow once, validated end to end, runs a tool.

Ported from prism-acp-php 0.2.0 ApprovalServerDeadlineTest and ApprovalGuardTest, with the hostile cases added: a
wrong token, an oversize body, a late answer, a client cancellation, a garbage reply, a crashing worker and a silent
exit 0 all deny. The hook runs as Claude runs it: ``python -I -S approve.py guard <wait>``, stdin in, exit code out.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import run

from prism_acp.agent.events import PermissionOutcome
from prism_acp.claude import approval_server
from prism_acp.claude.approval_server import ApprovalServer

HOOK = Path(approval_server.__file__).with_name("approval_hook.py")
INPUT = {
    "session_id": "s",
    "tool_name": "Bash",
    "tool_input": {"command": "rm -rf /tmp/x"},
    "tool_use_id": "toolu_1",
}

Ask = Callable[[dict[str, Any]], Awaitable[Any]]


def answer(outcome: Any) -> Ask:
    async def ask(_: dict[str, Any]) -> Any:
        return outcome

    return ask


async def never(_: dict[str, Any]) -> Any:
    await asyncio.Event().wait()


async def exchange(address: str, payload: bytes, hold: bool = False) -> bytes:
    host, port = address.rsplit(":", 1)
    reader, writer = await asyncio.open_connection(host, int(port))
    writer.write(payload)
    await writer.drain()
    if not hold:
        writer.write_eof()
    data = await asyncio.wait_for(reader.read(), 10)
    writer.close()
    return data


def status_of(data: bytes) -> str:
    return data.split(b"\n", 1)[0].decode()


def decision_of(data: bytes) -> dict[str, Any]:
    parsed: dict[str, Any] = json.loads(data.split(b"\n", 1)[1])["hookSpecificOutput"]
    return parsed


# --- the server ---------------------------------------------------------------------------------------------------


def test_an_explicit_allow_once_is_the_only_allow() -> None:
    async def scenario() -> list[dict[str, Any]]:
        out = []
        for outcome in (
            PermissionOutcome.selected("allow_once", "fine"),
            PermissionOutcome.selected("reject_once"),
            PermissionOutcome.selected("allow_always"),
            PermissionOutcome.cancelled(),
            "allow_once",
            {"outcome": "selected", "optionId": "allow_once"},
        ):
            server = ApprovalServer(answer(outcome))
            channel = server.listen()
            data = await exchange(
                channel["socket"], channel["token"].encode() + b"\n" + json.dumps(INPUT).encode()
            )
            server.close()
            assert status_of(data) == "200"
            out.append(decision_of(data))
        return out

    decisions = run(scenario)
    assert [d["permissionDecision"] for d in decisions] == [
        "allow",
        "deny",
        "deny",
        "deny",
        "deny",
        "deny",
    ]
    assert decisions[0]["permissionDecisionReason"] == "fine"


@pytest.mark.parametrize(
    ("make", "status"),
    [
        (lambda token: b"0" * 64 + b"\n{}", "401"),
        (lambda token: token[:-1] + b"\n{}", "401"),
        (lambda token: token.upper() + b"\n{}", "401"),
        (lambda token: token + b" \n{}", "401"),
        (lambda token: b"", "401"),
        (lambda token: token, "400"),
        (lambda token: token + b"\n[]", "400"),
        (lambda token: token + b"\n{not json", "400"),
        (lambda token: token + b'\n{"a":NaN}', "400"),
        (lambda token: token + b'\n{"a":"\xff"}', "400"),
        (lambda token: token + b"\n" + b" " * (approval_server.MAX_REQUEST_BYTES + 1), "413"),
    ],
    ids=[
        "zeros",
        "short",
        "case",
        "padded",
        "empty",
        "no-body",
        "array",
        "garbage",
        "nan",
        "bad-utf8",
        "oversize",
    ],
)
def test_a_bad_request_is_refused_and_never_asks(
    make: Callable[[bytes], bytes], status: str
) -> None:
    asked: list[Any] = []

    async def ask(value: dict[str, Any]) -> Any:
        asked.append(value)
        return PermissionOutcome.selected("allow_once")

    async def scenario() -> bytes:
        server = ApprovalServer(ask)
        channel = server.listen()
        try:
            return await exchange(channel["socket"], make(channel["token"].encode()))
        finally:
            server.close()

    data = run(scenario)
    assert status_of(data) == status
    assert data == (status + "\n").encode()
    assert asked == []


def test_an_incomplete_unauthenticated_request_is_bounded_without_asking() -> None:
    async def scenario() -> bytes:
        server = ApprovalServer(answer(PermissionOutcome.selected("allow_once")), read_seconds=0.2)
        channel = server.listen()
        try:
            return await exchange(channel["socket"], channel["token"].encode()[:10], hold=True)
        finally:
            server.close()

    assert run(scenario) == b"408\n"


def test_a_pending_decision_expires_as_a_cancellation_and_a_late_allow_is_never_written() -> None:
    late: asyncio.Future[Any] | None = None

    async def scenario() -> bytes:
        nonlocal late
        loop = asyncio.get_running_loop()
        late = loop.create_future()

        async def ask(_: dict[str, Any]) -> Any:
            assert late is not None
            return await late

        server = ApprovalServer(ask, timeout_seconds=1)
        channel = server.listen()
        data = await exchange(channel["socket"], channel["token"].encode() + b"\n{}")
        if not late.done():
            late.set_result(PermissionOutcome.selected("allow_once"))
        await asyncio.sleep(0.05)
        server.close()
        return data

    data = run(scenario)
    assert status_of(data) == "200"
    assert decision_of(data)["permissionDecision"] == "deny"
    assert decision_of(data)["permissionDecisionReason"] == "The request was cancelled."


def test_a_handler_that_fails_denies() -> None:
    async def boom(_: dict[str, Any]) -> Any:
        raise RuntimeError("handler broke")

    async def scenario() -> bytes:
        server = ApprovalServer(boom)
        channel = server.listen()
        try:
            return await exchange(channel["socket"], channel["token"].encode() + b"\n{}")
        finally:
            server.close()

    assert decision_of(run(scenario))["permissionDecision"] == "deny"


def test_closing_the_channel_drops_a_pending_call_without_an_answer() -> None:
    async def scenario() -> bytes:
        server = ApprovalServer(never)
        channel = server.listen()
        pending = asyncio.ensure_future(
            exchange(channel["socket"], channel["token"].encode() + b"\n{}")
        )
        await asyncio.sleep(0.2)
        server.close()
        return await pending

    assert run(scenario) == b""


# --- the hook -----------------------------------------------------------------------------------------------------


async def hook(
    channel: dict[str, str] | None,
    stdin: bytes = json.dumps(INPUT).encode(),
    wait: int = 5,
    script: Path = HOOK,
    role: str = "guard",
) -> tuple[int, bytes, bytes]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PRISM_ACP_")}
    if channel is not None:
        env["PRISM_ACP_APPROVAL_SOCKET"] = channel["socket"]
        env["PRISM_ACP_APPROVAL_TOKEN"] = channel["token"]
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-S",
        str(script),
        role,
        str(wait),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    out, err = await asyncio.wait_for(process.communicate(stdin), wait + 10)
    assert process.returncode is not None
    return process.returncode, out, err


def with_server(ask: Ask, **kwargs: Any) -> tuple[int, bytes, bytes]:
    async def scenario() -> tuple[int, bytes, bytes]:
        server = ApprovalServer(ask)
        channel = server.listen()
        try:
            return await hook(channel, **kwargs)
        finally:
            server.close()

    return run(scenario, 60)


def test_the_guard_exits_zero_only_for_a_validated_explicit_allow() -> None:
    code, out, _ = with_server(answer(PermissionOutcome.selected("allow_once", "yes")))
    assert code == 0
    assert json.loads(out) == {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "permissionDecisionReason": "yes",
        }
    }


@pytest.mark.parametrize(
    "outcome",
    [
        PermissionOutcome.selected("reject_once"),
        PermissionOutcome.cancelled(),
        PermissionOutcome.selected("bogus"),
        "allow_once",
    ],
)
def test_the_guard_blocks_every_other_answer(outcome: Any) -> None:
    code, out, err = with_server(answer(outcome))
    assert code == 2
    assert json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert b"tool call blocked" in err


def test_the_guard_blocks_a_wrong_token_and_a_missing_or_foreign_channel() -> None:
    async def scenario() -> list[tuple[int, bytes, bytes]]:
        server = ApprovalServer(answer(PermissionOutcome.selected("allow_once")))
        channel = server.listen()
        try:
            return [
                await hook({"socket": channel["socket"], "token": "0" * 64}),
                await hook(None),
                await hook({"socket": "10.0.0.1:443", "token": channel["token"]}),
                await hook(
                    {
                        "socket": "localhost:" + channel["socket"].rsplit(":", 1)[1],
                        "token": channel["token"],
                    }
                ),
                await hook({"socket": channel["socket"], "token": channel["token"] + "\n"}),
            ]
        finally:
            server.close()

    for code, out, _ in run(scenario, 60):
        assert code == 2
        assert json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.parametrize(
    "stdin",
    [b"", b"[]", b"{not json", b'{"a":NaN}', b"\xff\xfe{}", b"{}" + b" " * 1_000_000],
    ids=["empty", "array", "garbage", "nan", "bad-utf8", "oversize"],
)
def test_malformed_hook_input_is_refused_before_contacting_the_channel(stdin: bytes) -> None:
    asked: list[Any] = []

    async def ask(value: dict[str, Any]) -> Any:
        asked.append(value)
        return PermissionOutcome.selected("allow_once")

    code, _, _ = with_server(ask, stdin=stdin)
    assert code == 2
    assert asked == []


def test_the_guard_denies_when_nobody_answers_before_its_deadline() -> None:
    code, out, _ = with_server(never, wait=1)
    assert code == 2
    assert json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.parametrize(
    "reply",
    [
        b"200\n",
        b"200\nnot json",
        b"200 \n{}",
        b"201\n{}",
        b'200\n{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"allow"}}',
        b'200\n{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"allow","permissionDecisionReason":"x","updatedInput":{}}}',
        b'200\n{"hookSpecificOutput":{"hookEventName":"PostToolUse","permissionDecision":"allow","permissionDecisionReason":"x"}}',
        b'200\n{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"ask","permissionDecisionReason":"x"}}',
        b'200\n{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"allow","permissionDecisionReason":"x"},"continue":true}',
        b'200\n{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"allow","permissionDecisionReason":1}}',
        b"200\n" + b"x" * 1_000_001,
    ],
    ids=range(11),
)
def test_a_garbage_reply_from_the_channel_blocks(reply: bytes) -> None:
    async def scenario() -> tuple[int, bytes, bytes]:
        async def respond(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.read()
            writer.write(reply)
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(respond, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            return await hook({"socket": f"127.0.0.1:{port}", "token": "a" * 64})
        finally:
            server.close()

    code, out, _ = run(scenario, 60)
    assert code == 2
    assert json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"


MUTANTS = {
    # The worker crashes outright: Python's exit 1 is a non-blocking error to Claude, so the guard must turn it to 2.
    "crash": "def worker(wait: int) -> NoReturn:\n    sys.stderr.write('Traceback: boom')\n    os._exit(1)\n\n\ndef _original_worker",
    # The worker exits 0 silently: Claude reads an empty exit 0 as permission.
    "silent": "def worker(wait: int) -> NoReturn:\n    os._exit(0)\n\n\ndef _original_worker",
    # A valid allow, but exit 0 instead of 42: only the explicit status allows.
    "allow-exit-0": (
        "def worker(wait: int) -> NoReturn:\n    write_all(1, canonical('allow', 'x'))\n    os._exit(0)\n\n\n"
        "def _original_worker"
    ),
    # Exit 42 with a denial printed: the status alone never allows.
    "deny-exit-42": (
        "def worker(wait: int) -> NoReturn:\n    write_all(1, canonical('deny', 'x'))\n    os._exit(42)\n\n\n"
        "def _original_worker"
    ),
    # Exit 42 with a non-canonical allow (extra whitespace): only the canonical form passes.
    "loose-allow": (
        'def worker(wait: int) -> NoReturn:\n    write_all(1, b\'{"hookSpecificOutput": {"hookEventName":"PreToolUse",'
        '"permissionDecision":"allow","permissionDecisionReason":"x"}}\\n\')\n    os._exit(42)\n\n\n'
        "def _original_worker"
    ),
    # The worker hangs: the guard's own deadline denies.
    "hang": "def worker(wait: int) -> NoReturn:\n    time.sleep(600)\n    os._exit(42)\n\n\ndef _original_worker",
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_the_guard_maps_only_the_validated_explicit_allow_status_to_success(
    name: str, tmp_path: Path
) -> None:
    source = HOOK.read_text(encoding="utf-8")
    assert "def worker(wait: int) -> NoReturn:" in source
    mutant = tmp_path / "approve.py"
    replacement = MUTANTS[name] + "(wait: int) -> NoReturn:"
    mutant.write_text(
        source.replace("def worker(wait: int) -> NoReturn:", replacement, 1), encoding="utf-8"
    )

    async def scenario() -> tuple[int, bytes, bytes]:
        return await hook({"socket": "127.0.0.1:9", "token": "a" * 64}, wait=1, script=mutant)

    code, out, _ = run(scenario, 60)
    assert code == 2, name
    assert json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.parametrize(
    "argv",
    [
        ["guard"],
        ["guard", "0"],
        ["guard", "86401"],
        ["guard", "-1"],
        ["other", "5"],
        ["guard", "\u0665"],
    ],
)
def test_a_misconfigured_hook_blocks(argv: list[str]) -> None:
    async def scenario() -> int:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-S",
            str(HOOK),
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(process.communicate(b"{}"), 20)
        assert process.returncode is not None
        return process.returncode

    assert run(scenario, 30) == 2


def test_the_hook_imports_nothing_from_this_package() -> None:
    source = HOOK.read_text(encoding="utf-8")
    assert "prism_acp" not in source.split('"""', 2)[2]
    assert "import netguard" not in source
