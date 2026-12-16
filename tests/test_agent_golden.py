"""THE AGENT SURFACE BEHAVES AS THE REFERENCE'S DOES.

Every scenario in tests/fixtures/agent/agent-scenarios.json (client frames and driver events, against a scripted
driver) went through prism-acp-ts's AcpAgent, and agent-expected.json is what it sent, what it asked of the driver and
what it reported, in order. The same steps run here and the two logs are compared entry by entry, as JSON text.

The fixtures are the PHP port's, byte for byte, with the PHP port's one recorded correction (G-362): a driver's start
options carry ``clientCapabilities: {plan: false}`` after ``mcpServers``, which the corpus predates.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from conftest import FIXTURES, run

from prism_acp import json_codec
from prism_acp.agent import DriverEvents, PermissionOutcome, TurnOutcome
from prism_acp.agent.acp_agent import AcpAgent
from prism_acp.jsonrpc import JsonRpcPeer
from prism_acp.prompt import PromptRefused
from prism_acp.turn_failure import TurnFailure

_DIR = FIXTURES / "agent"
SCENARIOS: list[Any] = json_codec.decode(
    (_DIR / "agent-scenarios.json").read_text(encoding="utf-8")
)["scenarios"]
EXPECTED: list[Any] = json_codec.decode((_DIR / "agent-expected.json").read_text(encoding="utf-8"))[
    "results"
]


def _pick(value: Any, n: int) -> Any:
    if not isinstance(value, list):
        return value
    # The reference's `value[n] ?? value[value.length - 1]`: a null entry counts as missing.
    if n < len(value) and value[n] is not None:
        return value[n]
    return value[-1] if value else None


class FakeDriver:
    """The scenario driver, as tools/golden/agent.mjs builds it for the reference: it records every call and behaves
    as the scenario says. Optional abilities are declared by having the method, so there is one class per
    combination."""

    def __init__(
        self,
        index: int,
        spec: dict[str, Any],
        options: dict[str, Any],
        events: DriverEvents,
        log: list[Any],
    ) -> None:
        self.index = index
        self.spec = spec
        self.options = options
        self.events = events
        self.log = log
        self.prompts = 0
        self.cancels = 0

    def start(self) -> None:
        self.log.append({"call": [self.index, "start", self.options]})

    def prompt(self, content: str | list[dict[str, Any]]) -> None:
        self.log.append({"call": [self.index, "prompt", content]})
        how = _pick(self.spec.get("promptThrows"), self.prompts)
        self.prompts += 1
        if how == "refused":
            raise PromptRefused(0, "image/png", "the driver will not send it")
        if how == "error":
            raise RuntimeError("the agent could not be written to")

    def end_input(self) -> None:
        self.log.append({"call": [self.index, "endInput"]})

    def kill(self) -> None:
        self.log.append({"call": [self.index, "kill"]})

    def cli_session_id(self) -> str | None:
        value = self.spec.get("cliSessionId")
        return value if isinstance(value, str) else None

    def withheld_credentials(self) -> list[str]:
        return []

    async def _cancel(self) -> None:
        self.log.append({"call": [self.index, "cancel"]})
        how = _pick(self.spec.get("cancel", "ok"), self.cancels)
        self.cancels += 1
        if how == "reject":
            raise RuntimeError("the agent refused the interrupt")

    async def _model_state(self) -> Any:
        if self.spec["models"] == "reject":
            raise RuntimeError("no model list")
        return json_codec.decode(json_codec.encode(self.spec["models"]))

    async def _set_model(self, model_id: str) -> None:
        self.log.append({"call": [self.index, "setModel", model_id]})
        if model_id.startswith("-"):
            raise RuntimeError("refusing model " + json_codec.encode(model_id))


class _WithCancel(FakeDriver):
    async def cancel(self) -> None:
        await self._cancel()


class _WithModels(FakeDriver):
    async def model_state(self) -> Any:
        return await self._model_state()

    async def set_model(self, model_id: str) -> None:
        await self._set_model(model_id)


class _WithAll(_WithCancel):
    async def model_state(self) -> Any:
        return await self._model_state()

    async def set_model(self, model_id: str) -> None:
        await self._set_model(model_id)


def _make(
    index: int, spec: dict[str, Any], options: dict[str, Any], events: DriverEvents, log: list[Any]
) -> FakeDriver:
    cancel = _pick(spec.get("cancel", "ok"), 0) != "none"
    models = spec.get("models") is not None and spec.get("models") != "none"
    cls = (
        _WithAll
        if cancel and models
        else _WithCancel
        if cancel
        else _WithModels
        if models
        else FakeDriver
    )
    return cls(index, spec, options, events, log)


async def _drain() -> None:
    # PHP's Loop::drain: run until nothing is ready. Every fake settles at once, so a bounded number of turns of
    # the loop is enough; the bound only guards against a scenario that never settles.
    for _ in range(50):
        await asyncio.sleep(0)


def agent_entry(entry: Any) -> Any:
    """G362Oracle::agentEntry: the one recorded correction to the reference corpus."""
    call = entry.get("call") if isinstance(entry, dict) else None
    if (
        not isinstance(call, list)
        or len(call) < 3
        or call[1] != "start"
        or not isinstance(call[2], dict)
        or "clientCapabilities" in call[2]
    ):
        return entry
    options: dict[str, Any] = {}
    for key, value in call[2].items():
        options[key] = value
        if key == "mcpServers":
            options["clientCapabilities"] = {"plan": False}
    return {**entry, "call": [call[0], call[1], options, *call[3:]]}


async def run_scenario(scenario: dict[str, Any]) -> list[str]:
    log: list[Any] = []
    drivers: list[FakeDriver] = []
    ids = [0]
    spec: dict[str, Any] = scenario.get("driver") or {}
    capabilities = scenario.get("capabilities")
    probe = scenario.get("probe")

    peer = JsonRpcPeer(
        send=lambda message: log.append({"sent": message}),
        on_protocol_error=lambda problem, _frame: log.append({"peerProblem": problem}),
    )

    def factory(options: dict[str, Any], events: DriverEvents) -> FakeDriver:
        driver = _make(len(drivers), spec, options, events, log)
        drivers.append(driver)
        return driver

    def new_id() -> str:
        ids[0] += 1
        return f"s{ids[0]}"

    def probe_session(session_id: str) -> dict[str, str]:
        assert isinstance(probe, dict)
        found = probe.get(session_id)
        if isinstance(found, dict):
            return {"existence": found["existence"], "detail": found["detail"]}
        return {"existence": "present", "detail": ""}

    AcpAgent(
        peer=peer,
        driver_factory=factory,
        driver_capabilities=capabilities,
        probe_session=probe_session if probe is not None else None,
        agent_info={"name": "golden", "version": "1"},
        new_session_id=new_id,
        on_stderr=lambda session_id, line: log.append({"stderr": [session_id, line]}),
        on_protocol_error=lambda session_id, problem, recoverable: log.append(
            {"problem": [session_id, problem, recoverable]}
        ),
    )

    for step in scenario["steps"]:
        log.append({"step": step})
        if "client" in step:
            peer.receive(step["client"])
        else:
            index = step["driver"]
            events = drivers[index].events
            if "update" in step and events.on_update is not None:
                events.on_update(json_codec.decode(json_codec.encode(step["update"])))
            if "turnEnd" in step and events.on_turn_end is not None:
                end = step["turnEnd"]
                failure_spec = end.get("failure")
                failure = (
                    TurnFailure(
                        failure_spec["reason"],
                        failure_spec["kind"],
                        failure_spec.get("resetsAtMs"),
                    )
                    if isinstance(failure_spec, dict)
                    else None
                )
                events.on_turn_end(
                    TurnOutcome(end["stopReason"], end["isError"], end["raw"], failure)
                )
            if "exit" in step and events.on_exit is not None:
                events.on_exit(step["exit"], None)
            if "stderr" in step and events.on_stderr is not None:
                events.on_stderr(step["stderr"])
            if "protocolError" in step and events.on_protocol_error is not None:
                events.on_protocol_error(step["protocolError"], step.get("recoverable"))
            if "permission" in step and events.on_request_permission is not None:
                pending = asyncio.ensure_future(
                    events.on_request_permission(
                        json_codec.decode(json_codec.encode(step["permission"]))
                    )
                )

                def record(done: asyncio.Future[Any], index: int = index) -> None:
                    error = done.exception()
                    if error is not None:
                        log.append({"permissionError": [index, str(error)]})
                        return
                    outcome = done.result()
                    assert isinstance(outcome, PermissionOutcome)
                    shape: dict[str, Any] = {"outcome": outcome.outcome}
                    if outcome.option_id is not None:
                        shape["optionId"] = outcome.option_id
                    if outcome.reason is not None:
                        shape["reason"] = outcome.reason
                    log.append({"permission": [index, shape]})

                pending.add_done_callback(record)
        await _drain()

    return [json_codec.encode(entry) for entry in log]


def test_runs_every_scenario() -> None:
    assert len(SCENARIOS) == len(EXPECTED)
    assert len(SCENARIOS) > 8


@pytest.mark.parametrize(
    ("index", "name"), [(i, s["name"]) for i, s in enumerate(SCENARIOS)], ids=lambda v: str(v)
)
def test_behaves_as_the_reference(index: int, name: str) -> None:
    want = [json_codec.encode(agent_entry(entry)) for entry in EXPECTED[index]["log"]]
    got = run(lambda: run_scenario(SCENARIOS[index]))
    for n, line in enumerate(want):
        assert (got[n] if n < len(got) else "(nothing)") == line, f"{name}: entry {n} differs"
    assert len(got) == len(want)
