"""The Codex driver against the published TypeScript driver's protocol oracle (prism-acp-ts 0.25.1, d78555a).

The same 101 scenarios the PHP port replays, with the same three G-362 corrections applied to the EXPECTED side, in
the open, rather than edited into a fixture CI regenerates. Each scenario feeds frames to a scripted transport and
compares every frame the driver sent and every event it raised, byte for byte after canonical key order.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import os
import secrets
import shutil
import tempfile
from collections.abc import Awaitable
from pathlib import Path
from typing import Any

import pytest
from conftest import FIXTURES, run

from prism_acp import _js, json_codec, mcp, meta
from prism_acp.agent.events import DriverEvents, PermissionOutcome, TurnOutcome
from prism_acp.codex import CodexDriver, CodexDriverOptions
from prism_acp.codex.transport import CodexTransportHandlers, CodexTransportOptions
from prism_acp.credentials import ProviderCredentials
from prism_acp.process.provider import ProcessTree, StopVerdict

ORACLE = json_codec.decode((FIXTURES / "codex" / "codex-driver.json").read_text(encoding="utf-8"))
SCENARIOS: list[dict[str, Any]] = ORACLE["scenarios"]
DELTA_REASON = "turn/plan/delta is not a plan snapshot"

_OPTION_NAMES = {
    "cwd": "cwd",
    "binary": "binary",
    "binaryArgs": "binary_args",
    "parentEnv": "parent_env",
    "allowEnv": "allow_env",
    "resumeSessionId": "resume_session_id",
    "mcpServers": "mcp_servers",
    "disabledMcpServers": "disabled_mcp_servers",
    "turnInactivityTimeoutMs": "turn_inactivity_timeout_ms",
    "model": "model",
    "approvalPolicy": "approval_policy",
    "sandbox": "sandbox",
    "mcpToolApproval": "mcp_tool_approval",
    "credentials": "credentials",
}


async def drain() -> None:
    """Run every callback already due, and the ones they schedule, without advancing any timer."""
    for _ in range(64):
        await asyncio.sleep(0)


class ScriptedCodexTransport:
    """The oracle scenario's provider: replies to requests from ``replies``, else a fixed default, a tick later."""

    def __init__(self, handlers: CodexTransportHandlers, scenario: dict[str, Any]) -> None:
        self.handlers = handlers
        self.scenario = scenario
        self.sent: list[Any] = []
        self.closes = 0
        self._indexes: dict[str, int] = {}

    async def start(self) -> None:
        return None

    def close(self) -> None:
        self.closes += 1

    async def stop(self, grace_ms: int = 5000) -> StopVerdict:
        return StopVerdict(True, True, 0, True)

    def process_tree(self) -> ProcessTree | None:
        return None

    def feed(self, frame: Any) -> None:
        self.handlers.on_frame(frame)

    def send(self, frame: Any) -> None:
        self.sent.append(copy.deepcopy(frame))
        value = json_codec.decode(json_codec.encode(frame))
        method = _js.string(value, "method")
        if method is None or not _js.has(value, "id"):
            return
        index = self._indexes.get(method, 0)
        self._indexes[method] = index + 1
        script = _js.get(self.scenario.get("replies"), method)
        reply = script[index] if isinstance(script, list) and index < len(script) else None
        if not isinstance(reply, dict):
            reply = {"result": _default_result(method)}
        response = {"jsonrpc": "2.0", "id": value["id"], **reply}
        asyncio.get_running_loop().call_soon(self.handlers.on_frame, response)


def _default_result(method: str) -> dict[str, Any]:
    if method in ("thread/start", "thread/resume"):
        return {"thread": {"id": "thread-fixture"}, "model": "fixture-model"}
    if method == "turn/start":
        return {"turn": {"id": "turn-fixture"}}
    if method == "account/login/start":
        return {"type": "apiKey"}
    if method in ("thread/turns/list", "thread/items/list"):
        return {"data": [], "nextCursor": None}
    if method == "model/list":
        return {
            "data": [
                {
                    "id": "fixture-model",
                    "model": "fixture-model",
                    "displayName": "Fixture",
                    "isDefault": True,
                }
            ],
            "nextCursor": None,
        }
    if method == "account/rateLimits/read":
        return {
            "ordinaryUsageAllowed": True,
            "rateLimits": {
                "primary": {"usedPercent": 10, "windowDurationMins": 300, "resetsAt": 1800000000},
                "secondary": None,
            },
        }
    return {}


def _options(
    scenario: dict[str, Any], private_home: str, subscription_home: str
) -> CodexDriverOptions:
    raw: dict[str, Any] = {"cwd": "/fixture", "parentEnv": {}, **scenario.get("options", {})}
    if "credentials" in raw:
        given = raw["credentials"]
        home = given.get("home")
        raw["credentials"] = ProviderCredentials(
            given["mode"],
            given.get("apiKey"),
            None if home is None else home.replace("@key-home", private_home),
        )
    if "mcpServers" in raw:
        raw["mcpServers"] = mcp.read(raw["mcpServers"])
    raw["parentEnv"] = {
        name: value.replace("@subscription-home", subscription_home)
        for name, value in raw["parentEnv"].items()
    }
    return CodexDriverOptions(**{_OPTION_NAMES[name]: value for name, value in raw.items()})


async def run_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    holder: dict[str, Any] = {}
    root = Path(tempfile.gettempdir()) / f"prism-acp-codex-key-golden-{secrets.token_hex(5)}"
    private_home = str(root / "app")
    subscription_home = str(root / "subscription")
    choice = scenario.get("permission")

    def on_update(value: dict[str, Any]) -> None:
        events.append({"type": "update", "value": copy.deepcopy(value)})

    def on_problem(problem: str, recoverable: bool | None) -> None:
        event: dict[str, Any] = {"type": "problem", "problem": problem}
        if recoverable is not None:
            event["detail"] = {"recoverable": recoverable}
        events.append(event)

    def on_turn_end(value: TurnOutcome) -> None:
        outcome: dict[str, Any] = {
            "stopReason": value.stop_reason,
            "isError": value.is_error,
            "raw": value.raw,
        }
        if value.failure is not None:
            outcome["failure"] = value.failure.to_json()
        events.append({"type": "turnEnd", "value": outcome})

    def on_exit(code: int | None, signal: str | None) -> None:
        events.append({"type": "exit", "code": code, "signal": signal})

    def on_permission(value: dict[str, Any]) -> Awaitable[Any]:
        events.append({"type": "permission", "value": copy.deepcopy(value)})
        if choice == "throw":
            raise RuntimeError("fixture callback")
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        if choice == "pending":
            return future
        answer = PermissionOutcome.cancelled()
        if choice == "unknown":
            answer = PermissionOutcome.selected("unoffered")
        elif choice == "allow":
            chosen = value["options"][0]["optionId"]
            for option in value["options"]:
                if option["kind"] == "allow_once":
                    chosen = option["optionId"]
                    break
            answer = PermissionOutcome.selected(chosen)
        future.set_result(answer)
        return future

    def factory(
        options: CodexTransportOptions, handlers: CodexTransportHandlers
    ) -> ScriptedCodexTransport:
        holder["env"] = dict(options.env)
        holder["transport"] = ScriptedCodexTransport(handlers, scenario)
        return holder["transport"]  # type: ignore[no-any-return]

    driver = CodexDriver(
        _options(scenario, private_home, subscription_home),
        DriverEvents(
            on_update=on_update,
            on_request_permission=on_permission,
            on_turn_end=on_turn_end,
            on_protocol_error=on_problem,
            on_exit=on_exit,
        ),
        factory,
    )
    # A virtual clock: time moves only in a "wait" action, as under the reference's fake timers. asyncio runs any
    # timer due within the monotonic clock's resolution at once, and that resolution is 15.6 ms on Windows before
    # Python 3.13, so on a real clock a 10 ms deadline would fire before the scenario ever waited. The virtual
    # clock is exact, so its resolution is too.
    loop = asyncio.get_running_loop()
    clock = [loop.time()]
    loop.time = lambda: clock[0]  # type: ignore[method-assign]
    loop._clock_resolution = 1e-9  # type: ignore[attr-defined]
    try:
        driver.start()
        await driver.ready()
        await drain()
        for action in scenario["actions"]:
            kind = action["type"]
            if kind == "frame":
                frame = json_codec.decode(json_codec.encode(action["frame"]))
                repeat = action.get("repeatDelta")
                if repeat is not None:
                    frame["params"]["delta"] = repeat["text"] * repeat["count"]
                holder["transport"].feed(frame)
            elif kind == "prompt":
                driver.prompt(action["content"])
            elif kind == "cancel":
                await driver.cancel()
            elif kind == "models":
                events.append({"type": "models", "value": await driver.model_state()})
            elif kind == "setModel":
                await driver.set_model(action["model"])
            elif kind == "wait":
                clock[0] += action["ms"] / 1000
            else:
                raise AssertionError(f"unknown oracle action {kind}")
            await drain()
    finally:
        driver.kill()
        await drain()
        shutil.rmtree(root, ignore_errors=True)

    transport = holder.get("transport")
    result: dict[str, Any] = {
        "sent": [] if transport is None else transport.sent,
        "events": events,
        "closes": 0 if transport is None else transport.closes,
    }
    child_env = holder.get("env")
    if scenario.get("auditCredentials"):
        result["childEnv"] = child_env
        result["withheld"] = driver.withheld_credentials()
    text = json_codec.encode(result)
    if scenario.get("auditMcp"):
        assert child_env is not None
        names = [name for name in child_env if name.startswith("PRISM_ACP_MCP_TOKEN_")]
        assert len(names) == 1
        assert child_env[names[0]] == "fixture-explicit-token"
        result["childEnv"] = child_env
        text = json_codec.encode(result).replace(names[0], "PRISM_ACP_MCP_TOKEN_FIXTURE_0")
    for path, marker in ((private_home, "@key-home"), (subscription_home, "@subscription-home")):
        text = text.replace(json_codec.encode_string(path)[1:-1], marker)
    decoded: dict[str, Any] = json_codec.decode(text)
    return decoded


def compact(value: Any) -> Any:
    """A long preview compared by its exact UTF-16 length and UTF-8 digest, keeping the fixture small."""
    if isinstance(value, str) and _js.length(value) > 1024:
        return {
            "$comparison": "long-string",
            "utf16Length": _js.length(value),
            "utf8Sha256": hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest(),
        }
    if isinstance(value, list):
        return [compact(entry) for entry in value]
    if isinstance(value, dict):
        return {key: compact(entry) for key, entry in value.items()}
    return value


def canonical(value: Any) -> Any:
    if isinstance(value, list):
        return [canonical(entry) for entry in value]
    if isinstance(value, dict):
        return {key: canonical(value[key]) for key in sorted(value)}
    return value


def g362(expected: dict[str, Any]) -> dict[str, Any]:
    """The G-362 corrections to the 0.25.1 oracle, as the PHP port's G362Oracle applies them."""
    corrected = dict(expected)
    corrected["events"] = [_g362_event(event) for event in expected["events"]]
    return corrected


def _g362_event(event: Any) -> Any:
    value = event.get("value") if isinstance(event, dict) else None
    if event.get("type") != "update" or not isinstance(value, dict):
        return event
    if value.get("sessionUpdate") == "plan" and isinstance(value.get("entries"), list):
        entries = [
            {"content": entry["content"], "priority": "medium", "status": entry["status"]}
            if isinstance(entry, dict) and "priority" not in entry
            else entry
            for entry in value["entries"]
        ]
        return {"type": "update", "value": {**value, "entries": entries}}
    if value.get("sessionUpdate") == "plan_update" and "delta" in value:
        delta = value["delta"]
        frame = delta if isinstance(delta, dict) else {"turnId": "turn-fixture", "delta": delta}
        return {
            "type": "update",
            "value": {
                "sessionUpdate": "notice",
                "notice": {"level": "debug", "message": DELTA_REASON},
                "_meta": {meta.UNMAPPED_FRAME: {"reason": DELTA_REASON, "frame": frame}},
            },
        }
    return event


def test_the_oracle_is_the_pinned_reference() -> None:
    assert ORACLE["reference"] == {
        "package": "@particle-academy/prism-acp",
        "version": "0.25.1",
        "source": "d78555a4884e60ad1d8766eead8f2a7f40eb3eb7",
    }
    assert len(SCENARIOS) == 101


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["name"] for s in SCENARIOS])
def test_matches_the_published_typescript_driver(scenario: dict[str, Any]) -> None:
    actual = run(lambda: run_scenario(scenario), timeout=20.0)
    assert json_codec.encode(canonical(compact(actual))) == json_codec.encode(
        canonical(g362(scenario["expected"]))
    )


def test_no_scenario_left_a_credential_home_behind() -> None:
    leftovers = [
        name
        for name in os.listdir(tempfile.gettempdir())
        if name.startswith("prism-acp-codex-key-golden-")
    ]
    assert leftovers == []


def test_the_comparison_is_not_vacuous() -> None:
    """A dropped event, or one changed value, must fail the comparison this file relies on."""
    scenario = SCENARIOS[0]
    actual = json_codec.encode(canonical(compact(run(lambda: run_scenario(scenario)))))
    expected = g362(scenario["expected"])
    dropped = {**expected, "events": expected["events"][:-1]}
    changed = {**expected, "closes": expected["closes"] + 1}
    assert actual == json_codec.encode(canonical(expected))
    assert actual != json_codec.encode(canonical(dropped))
    assert actual != json_codec.encode(canonical(changed))
