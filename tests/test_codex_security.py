"""The Codex driver's security properties, each asked adversarially: what a hostile frame, argument, answer or
provider does, not what the well-behaved one does. Scripted transport only; no process is started here."""

from __future__ import annotations

import asyncio
import secrets
import shutil
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import run
from test_codex_golden import ScriptedCodexTransport, drain

from prism_acp import json_codec, meta
from prism_acp.agent.events import DriverEvents, PermissionOutcome, TurnOutcome
from prism_acp.codex import (
    UNCORRELATED_RESPONSE,
    CodexDriver,
    CodexDriverOptions,
    GuardedCodexTransport,
    RemoteControlRefused,
    StdioCodexTransport,
)
from prism_acp.codex.payload import safe_error, strip_private_identifiers, tail
from prism_acp.codex.rate_limit import CodexRateLimit
from prism_acp.codex.transport import CodexTransportHandlers, CodexTransportOptions
from prism_acp.credentials import ProviderCredentials
from prism_acp.jsonrpc import RpcError

MARKER = "PRIVATE-MARKER-7f3a"
APPROVAL = "item/commandExecution/requestApproval"


class Harness:
    def __init__(self, scenario: dict[str, Any] | None = None) -> None:
        self.events: list[dict[str, Any]] = []
        self.scenario: dict[str, Any] = scenario or {}
        self.transport: ScriptedCodexTransport | None = None
        self.options: CodexTransportOptions | None = None
        self.answer: Callable[[dict[str, Any]], Any] = lambda _: _done(
            PermissionOutcome.cancelled()
        )

    def factory(
        self, options: CodexTransportOptions, handlers: CodexTransportHandlers
    ) -> ScriptedCodexTransport:
        self.options = options
        self.transport = ScriptedCodexTransport(handlers, self.scenario)
        return self.transport

    def driver(self, **options: Any) -> CodexDriver:
        def permission(value: dict[str, Any]) -> Awaitable[Any]:
            self.events.append({"type": "permission", "value": value})
            result: Awaitable[Any] = self.answer(value)
            return result

        return CodexDriver(
            CodexDriverOptions(**{"cwd": "/fixture", "parent_env": {}, **options}),
            DriverEvents(
                on_update=lambda value: self.events.append({"type": "update", "value": value}),
                on_request_permission=permission,
                on_turn_end=lambda value: self.events.append({"type": "turnEnd", "value": value}),
                on_protocol_error=lambda problem, recoverable: self.events.append(
                    {"type": "problem", "problem": problem, "recoverable": recoverable}
                ),
                on_exit=lambda code, signal: self.events.append(
                    {"type": "exit", "code": code, "signal": signal}
                ),
            ),
            self.factory,
        )

    def feed(self, frame: Any) -> None:
        assert self.transport is not None
        self.transport.feed(frame)

    @property
    def sent(self) -> list[Any]:
        return [] if self.transport is None else self.transport.sent

    def replies_to(self, request_id: Any) -> list[Any]:
        return [
            frame
            for frame in self.sent
            if isinstance(frame, dict) and frame.get("id") == request_id and "method" not in frame
        ]

    def text(self) -> str:
        return repr(self.events) + json_codec.encode(self.sent)


def _done(value: Any) -> Awaitable[Any]:
    future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
    future.set_result(value)
    return future


async def started(harness: Harness, **options: Any) -> CodexDriver:
    driver = harness.driver(**options)
    driver.start()
    await driver.ready()
    await drain()
    return driver


def approval(request_id: Any = "ap-1", **params: Any) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": APPROVAL,
        "params": {"threadId": "thread-fixture", "itemId": "item-1", "command": "ls", **params},
    }


# ---------------------------------------------------------------------------------------------- remote control


@pytest.mark.parametrize(
    "arg",
    [
        "--remote-control",
        "REMOTE-CONTROL",
        " remote-control ",
        "--remote=wss://host",
        "daemon",
        "cl\u200boud",
        "enable-\u00adremote-control",
        "\ufeff--remote",
    ],
)
def test_a_remote_control_host_argument_is_refused_before_any_transport_exists(arg: str) -> None:
    harness = Harness()
    with pytest.raises(RemoteControlRefused, match="remote control is forced off"):
        harness.driver(binary_args=["--verbose", arg])
    assert harness.transport is None


@pytest.mark.parametrize("arg", ["\ud800", 7, None])
def test_an_unreadable_host_argument_is_refused_not_passed(arg: Any) -> None:
    with pytest.raises(RemoteControlRefused, match="valid UTF-8 strings"):
        Harness().driver(binary_args=[arg])


@pytest.mark.parametrize(
    "method",
    [
        "remoteControl/enable",
        "RemoteControl",
        "remote\u200bControl/start",
        " remoteControl/x",
        "REMOTECONTROL/\u00adY",
        "\udc00",
    ],
)
def test_a_remote_control_rpc_is_refused_before_it_is_written(method: str) -> None:
    inner = ScriptedCodexTransport(
        CodexTransportHandlers(lambda _: None, lambda _: None, lambda *_: None, lambda *_: None), {}
    )
    guarded = GuardedCodexTransport(inner)
    with pytest.raises(RemoteControlRefused, match="remoteControl RPCs are refused"):
        guarded.send({"jsonrpc": "2.0", "id": 1, "method": method, "params": {}})
    assert inner.sent == []


def test_a_list_frame_is_refused_and_a_reply_passes() -> None:
    inner = ScriptedCodexTransport(
        CodexTransportHandlers(lambda _: None, lambda _: None, lambda *_: None, lambda *_: None), {}
    )
    guarded = GuardedCodexTransport(inner)
    with pytest.raises(RemoteControlRefused, match="list frames are refused"):
        guarded.send([{"jsonrpc": "2.0", "method": "remoteControl/enable", "id": 1}])
    guarded.send({"jsonrpc": "2.0", "id": 4, "result": {"remoteControl": True}})
    assert inner.sent == [{"jsonrpc": "2.0", "id": 4, "result": {"remoteControl": True}}]


def test_the_stdio_transport_checks_the_frame_before_it_checks_stdin() -> None:
    noop = CodexTransportHandlers(lambda _: None, lambda _: None, lambda *_: None, lambda *_: None)
    transport = StdioCodexTransport(CodexTransportOptions("/fixture", {}), noop)
    with pytest.raises(RemoteControlRefused):
        transport.send({"jsonrpc": "2.0", "method": "remoteControl/start"})
    with pytest.raises(RuntimeError, match="stdin is not open"):
        transport.send({"jsonrpc": "2.0", "method": "initialized"})


def test_the_stdio_transport_refuses_a_remote_control_argument_before_launching() -> None:
    noop = CodexTransportHandlers(lambda _: None, lambda _: None, lambda *_: None, lambda *_: None)
    transport = StdioCodexTransport(
        CodexTransportOptions("/fixture", {}, "codex", ["--remote-control"]), noop
    )
    with pytest.raises(RemoteControlRefused):
        run(transport.start, timeout=5.0)
    assert transport.process_tree() is None


# --------------------------------------------------------------------------- G-299 and malformed provider output


def test_an_uncorrelated_reply_is_reported_with_nothing_of_its_body_id_or_error() -> None:
    async def scenario() -> Harness:
        harness = Harness()
        driver = await started(harness)
        harness.feed({"jsonrpc": "2.0", "id": 4242, "result": {"echo": MARKER, "path": "C:/x"}})
        harness.feed({"jsonrpc": "2.0", "id": "dup", "error": {"code": 9, "message": MARKER}})
        # A duplicate for an id already settled (initialize was id 1).
        harness.feed({"jsonrpc": "2.0", "id": 1, "result": {"again": MARKER}})
        await drain()
        driver.kill()
        return harness

    harness = run(scenario, timeout=10.0)
    gaps = [
        event["value"]
        for event in harness.events
        if event["type"] == "update"
        and event["value"].get("_meta", {}).get(meta.UNMAPPED_FRAME, {}).get("reason")
        == UNCORRELATED_RESPONSE
    ]
    assert len(gaps) == 3
    for gap in gaps:
        assert gap["_meta"][meta.UNMAPPED_FRAME]["frame"] == {"type": "rpc_response_gap"}
    assert MARKER not in harness.text()
    assert "4242" not in repr(harness.events)


def test_malformed_and_primitive_frames_are_reported_by_shape_only() -> None:
    async def scenario() -> Harness:
        harness = Harness()
        driver = await started(harness)
        for frame in ["{" + MARKER, None, True, 3.5, [MARKER], "\ud800" + MARKER]:
            harness.feed(frame)
        await drain()
        driver.kill()
        return harness

    harness = run(scenario, timeout=10.0)
    assert MARKER not in repr(harness.events)
    reasons = [
        event["value"]["notice"]["message"]
        for event in harness.events
        if event["type"] == "update" and event["value"].get("sessionUpdate") == "notice"
    ]
    assert f"malformed Codex JSON frame: string({1 + len(MARKER)})" in reasons
    assert reasons.count("Codex frame was not an object") == 4


def test_a_lone_surrogate_in_provider_text_survives_and_encodes() -> None:
    async def scenario() -> Harness:
        harness = Harness()
        driver = await started(harness)
        driver.prompt("hi")
        await drain()
        harness.feed(
            {
                "jsonrpc": "2.0",
                "method": "item/agentMessage/delta",
                "params": {"turnId": "turn-fixture", "itemId": "m", "delta": "a\ud800b"},
            }
        )
        harness.feed(
            {"jsonrpc": "2.0", "method": "thread/started", "params": {"thread": {"id": "\udc00"}}}
        )
        await drain()
        driver.kill()
        return harness

    harness = run(scenario, timeout=10.0)
    chunks = [
        event["value"]["content"]["text"]
        for event in harness.events
        if event["type"] == "update"
        and event["value"].get("sessionUpdate") == "agent_message_chunk"
    ]
    assert chunks == ["a\ud800b"]
    assert '"a\\ud800b"' in json_codec.encode(chunks)
    assert {
        "type": "problem",
        "problem": "invalid thread.id: rejected Codex CLI session id shape",
        "recoverable": None,
    } in harness.events


def test_frames_for_another_thread_or_turn_are_refused_not_mapped() -> None:
    async def scenario() -> Harness:
        harness = Harness()
        driver = await started(harness)
        driver.prompt("hi")
        await drain()
        harness.feed(approval("foreign-thread", threadId="thread-other"))
        harness.feed(approval("foreign-turn", turnId="turn-other"))
        await drain()
        driver.kill()
        return harness

    harness = run(scenario, timeout=10.0)
    assert not [event for event in harness.events if event["type"] == "permission"]
    assert harness.replies_to("foreign-thread")[0]["error"]["code"] == -32602
    assert (
        harness.replies_to("foreign-turn")[0]["error"]["message"]
        == "turn is not active in this driver"
    )


# -------------------------------------------------------------------------------------------- hostile provider text


def test_ansi_in_a_command_tool_name_and_reason_is_stripped_and_flagged() -> None:
    async def scenario() -> Harness:
        harness = Harness()
        driver = await started(harness)
        driver.prompt("hi")
        await drain()
        harness.feed(
            approval(command="\x1b[2K\x1b[1Arm -rf /\x1b]0;title\x07", reason="\x1b[31msafe\x1b[0m")
        )
        harness.feed(
            {
                "jsonrpc": "2.0",
                "method": "item/started",
                "params": {
                    "turnId": "turn-fixture",
                    "item": {"type": "mcpToolCall", "id": "t1", "tool": "\x1b[8mhidden\x1b[0mtool"},
                },
            }
        )
        await drain()
        driver.kill()
        return harness

    harness = run(scenario, timeout=10.0)
    request = next(event["value"] for event in harness.events if event["type"] == "permission")
    assert request["toolCall"]["title"] == "rm -rf /"
    assert request["_meta"]["reason"] == "safe"
    assert request["_meta"]["providerTextSanitized"] is True
    titles = [
        event["value"]["title"]
        for event in harness.events
        if event["type"] == "update" and event["value"].get("toolCallId") == "t1"
    ]
    assert titles == ["hiddentool"]
    assert "\x1b" not in repr([e for e in harness.events if e["type"] != "permission"])


def test_private_identifiers_never_reach_an_unmapped_report() -> None:
    frame = {
        "accountId": MARKER,
        "rate_limit_id": MARKER,
        "credits": {"id": MARKER, "balance": 1},
        "nested": [{"creditGrantId": MARKER, "keep": "ok"}],
    }
    assert MARKER not in repr(strip_private_identifiers(frame))
    assert strip_private_identifiers(frame)["nested"] == [{"keep": "ok"}]


def test_a_provider_error_message_is_cleaned_and_bounded() -> None:
    error = RpcError(-1, "\x1b[31m" + "x" * 500 + "\n\u2028y")
    text = safe_error("failed", error)
    assert text.startswith("failed (RPC code -1: ") and "\x1b" not in text
    assert len(text) <= len("failed (RPC code -1: )") + 300
    assert safe_error("failed", ValueError(MARKER)) == "failed (Error)"


def test_a_tail_never_manufactures_a_lone_surrogate() -> None:
    assert tail("a\U0001f600b", 2) == "b"
    assert tail("a\U0001f600b", 3) == "\U0001f600b"


@pytest.mark.parametrize("balance", [" 1", "1e3", "-1", "Infinity", "1.", True, "0x10"])
def test_a_credit_balance_that_is_not_a_plain_decimal_is_refused(balance: Any) -> None:
    payload = {
        "rateLimits": {
            "primary": None,
            "secondary": None,
            "credits": {"hasCredits": True, "unlimited": False, "balance": balance},
        }
    }
    read = CodexRateLimit.read(payload)
    assert isinstance(read, str) and "credits.balance" in read


# ------------------------------------------------------------------------------------------------- permission


def _decision(harness: Harness, request_id: Any = "ap-1") -> Any:
    replies = harness.replies_to(request_id)
    assert len(replies) == 1, replies
    return replies[0]["result"]


def _approval_run(answer: Callable[[dict[str, Any]], Any], **params: Any) -> Harness:
    async def scenario() -> Harness:
        harness = Harness()
        harness.answer = answer
        driver = await started(harness)
        driver.prompt("hi")
        await drain()
        harness.feed(approval(**params))
        await drain()
        driver.kill()
        await drain()
        return harness

    return run(scenario, timeout=10.0)


def test_only_an_offered_allow_approves() -> None:
    harness = _approval_run(lambda _: _done(PermissionOutcome.selected("codex-accept")))
    assert _decision(harness) == {"decision": "accept"}


@pytest.mark.parametrize(
    "answer",
    [
        lambda _: _done(PermissionOutcome.selected("unoffered")),
        lambda _: _done(PermissionOutcome.selected("allow_once")),
        lambda _: _done({"outcome": "selected", "optionId": "codex-accept"}),
        lambda _: _done("codex-accept"),
        lambda _: _done(None),
        lambda _: PermissionOutcome.selected("codex-accept"),
        lambda _: (_ for _ in ()).throw(RuntimeError("handler")),
    ],
    ids=["unoffered", "acp-kind-as-id", "dict", "string", "none", "not-awaitable", "raises"],
)
def test_anything_but_an_offered_choice_denies(answer: Callable[[dict[str, Any]], Any]) -> None:
    harness = _approval_run(answer)
    assert _decision(harness) == {"decision": "cancel"}


def test_a_choice_codex_did_not_offer_is_not_honoured_even_when_the_driver_knows_it() -> None:
    harness = _approval_run(
        lambda _: _done(PermissionOutcome.selected("codex-accept")), availableDecisions=["decline"]
    )
    assert _decision(harness) == {"decision": "cancel"}


def test_a_rejecting_handler_denies() -> None:
    async def failing(_: dict[str, Any]) -> Any:
        raise RuntimeError("client vanished")

    harness = _approval_run(failing)
    assert _decision(harness) == {"decision": "cancel"}


def test_a_duplicate_approval_id_is_answered_once_with_a_cancel() -> None:
    async def scenario() -> Harness:
        harness = Harness()
        harness.answer = lambda _: asyncio.get_running_loop().create_future()
        driver = await started(harness)
        driver.prompt("hi")
        await drain()
        harness.feed(approval())
        harness.feed(approval())
        await drain()
        driver.kill()
        await drain()
        return harness

    harness = run(scenario, timeout=10.0)
    assert _decision(harness) == {"decision": "cancel"}


# ----------------------------------------------------------------------------------------- credentials and keys


def test_an_api_key_goes_by_rpc_never_through_argv_or_the_child_environment() -> None:
    key = "sk-fixture-" + secrets.token_hex(8)
    root = Path(tempfile.gettempdir()) / f"prism-acp-codex-sec-{secrets.token_hex(5)}"

    async def scenario() -> tuple[Harness, CodexDriver]:
        harness = Harness()
        driver = await started(
            harness,
            credentials=ProviderCredentials("apiKey", key, str(root / "app")),
            parent_env={"OPENAI_API_KEY": "sk-parent", "PATH": "/bin"},
        )
        driver.kill()
        return harness, driver

    try:
        harness, driver = run(scenario, timeout=60.0)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    assert harness.options is not None
    assert key not in repr(dict(harness.options.env)) and key not in repr(
        harness.options.binary_args
    )
    assert "OPENAI_API_KEY" not in harness.options.env
    assert driver.withheld_credentials() == ["OPENAI_API_KEY"]
    logins = [frame for frame in harness.sent if frame.get("method") == "account/login/start"]
    assert logins and logins[0]["params"] == {"type": "apiKey", "apiKey": key}
    assert key not in repr(harness.events)


def test_a_login_error_that_echoes_the_key_never_surfaces_it() -> None:
    key = "sk-fixture-" + secrets.token_hex(8)
    root = Path(tempfile.gettempdir()) / f"prism-acp-codex-sec-{secrets.token_hex(5)}"
    replies = {"account/login/start": [{"error": {"code": -1, "message": "bad key " + key}}]}

    async def scenario() -> Harness:
        harness = Harness({"replies": replies})
        await started(harness, credentials=ProviderCredentials("apiKey", key, str(root / "app")))
        return harness

    try:
        harness = run(scenario, timeout=60.0)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    assert key not in repr(harness.events)
    assert {
        "type": "problem",
        "problem": "Codex app-server startup failed (Error)",
        "recoverable": None,
    } in harness.events


# ------------------------------------------------------------------------------------------ session lifetime


def test_cancel_keeps_the_session_and_the_next_turn_runs() -> None:
    async def scenario() -> Harness:
        harness = Harness()
        driver = await started(harness)
        driver.prompt("one")
        await drain()
        await driver.cancel()
        harness.feed(
            {
                "jsonrpc": "2.0",
                "method": "turn/completed",
                "params": {"turn": {"id": "turn-fixture", "status": "interrupted"}},
            }
        )
        await drain()
        harness.scenario["replies"] = {"turn/start": [{}, {"result": {"turn": {"id": "turn-2"}}}]}
        driver.prompt("two")
        await drain()
        driver.kill()
        return harness

    harness = run(scenario, timeout=10.0)
    ends = [event["value"] for event in harness.events if event["type"] == "turnEnd"]
    assert ends == [TurnOutcome("cancelled", False, "interrupted")]
    assert [frame.get("method") for frame in harness.sent].count("turn/start") == 2
    assert [event for event in harness.events if event["type"] == "exit"] == [
        {"type": "exit", "code": None, "signal": "SIGTERM"}
    ]


def test_an_idle_turn_ends_at_the_inactivity_deadline_and_the_session_survives() -> None:
    async def scenario() -> tuple[Harness, CodexDriver]:
        harness = Harness()
        driver = await started(harness, turn_inactivity_timeout_ms=30)
        driver.prompt("hi")
        await asyncio.sleep(0.2)
        await drain()
        return harness, driver

    harness, driver = run(scenario, timeout=10.0)
    ends = [event["value"] for event in harness.events if event["type"] == "turnEnd"]
    assert ends == [TurnOutcome(None, True, "turn deadline")]
    assert not [event for event in harness.events if event["type"] == "exit"]
    assert driver.cli_session_id() == "thread-fixture"


def test_a_pending_approval_pauses_the_deadline() -> None:
    async def scenario() -> Harness:
        harness = Harness()
        harness.answer = lambda _: asyncio.get_running_loop().create_future()
        driver = await started(harness, turn_inactivity_timeout_ms=30)
        driver.prompt("hi")
        await drain()
        harness.feed(approval())
        await asyncio.sleep(0.2)
        await drain()
        driver.kill()
        return harness

    harness = run(scenario, timeout=10.0)
    assert not [event for event in harness.events if event["type"] == "turnEnd"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"approval_policy": "yolo"}, "approvalPolicy must be one of"),
        ({"sandbox": "none"}, "sandbox must be one of"),
        ({"turn_inactivity_timeout_ms": 0}, "turnInactivityTimeoutMs"),
        ({"turn_inactivity_timeout_ms": float("nan")}, "turnInactivityTimeoutMs"),
        ({"model": "--dangerously-bypass-approvals-and-sandbox"}, "refusing model"),
    ],
)
def test_unsafe_host_options_are_refused_before_start(
    options: dict[str, Any], message: str
) -> None:
    harness = Harness()
    with pytest.raises(ValueError, match=message):
        harness.driver(**options)
    assert harness.transport is None


def test_an_acp_minted_resume_id_is_refused_without_a_transport() -> None:
    async def scenario() -> Harness:
        harness = Harness()
        harness.driver(resume_session_id="sess_1_2").start()
        await drain()
        return harness

    harness = run(scenario, timeout=10.0)
    assert harness.transport is None
    assert harness.events[-1] == {"type": "exit", "code": 1, "signal": None}
