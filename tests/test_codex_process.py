"""The Codex driver over a real, contained process: ``fake_codex.py`` stands in for ``codex app-server``.

Never a real Codex CLI. Each test is bounded by ``run(..., timeout=...)``.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
from conftest import FAKES, run, windows_only

from prism_acp import meta
from prism_acp.agent.events import DriverEvents
from prism_acp.codex import UNCORRELATED_RESPONSE, CodexDriver, CodexDriverOptions
from prism_acp.credentials import ProviderCredentials
from prism_acp.process.provider import StopVerdict

FAKE = str(FAKES / "fake_codex.py")
MARKER = "FAKE-CODEX-PRIVATE-MARKER"


class Recorder:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.turn_ended = asyncio.Event()

    def driver_events(self) -> DriverEvents:
        def turn_end(value: Any) -> None:
            self.events.append({"type": "turnEnd", "value": value})
            self.turn_ended.set()

        return DriverEvents(
            on_update=lambda value: self.events.append({"type": "update", "value": value}),
            on_turn_end=turn_end,
            on_protocol_error=lambda problem, recoverable: self.events.append(
                {"type": "problem", "problem": problem, "recoverable": recoverable}
            ),
            on_stderr=lambda line: self.events.append({"type": "stderr", "line": line}),
            on_exit=lambda code, signal: self.events.append(
                {"type": "exit", "code": code, "signal": signal}
            ),
        )


#: No credential and nothing inherited, but SYSTEMROOT: Python 3.10 on Windows cannot start without it.
MINIMAL_ENV = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:/Windows")}


def options(mode: str, **extra: Any) -> CodexDriverOptions:
    return CodexDriverOptions(
        cwd=str(Path(__file__).parent),
        binary=sys.executable,
        binary_args=["-I", FAKE, mode],
        **extra,
    )


@windows_only
def test_a_turn_runs_and_the_key_never_reaches_argv_or_the_child_environment() -> None:
    key = "sk-fixture-" + secrets.token_hex(8)
    root = Path(tempfile.gettempdir()) / f"prism-acp-codex-proc-{secrets.token_hex(5)}"
    parent = {
        "PATH": "C:/Windows/System32",
        "SYSTEMROOT": "C:/Windows",
        "OPENAI_API_KEY": "sk-parent-" + secrets.token_hex(4),
    }

    async def scenario() -> tuple[Recorder, CodexDriver, StopVerdict]:
        recorder = Recorder()
        driver = CodexDriver(
            options(
                "normal",
                parent_env=parent,
                credentials=ProviderCredentials("apiKey", key, str(root / "app")),
            ),
            recorder.driver_events(),
        )
        driver.start()
        await driver.ready()
        driver.prompt("hello")
        await asyncio.wait_for(recorder.turn_ended.wait(), 15)
        verdict = await driver.stop(3000)
        return recorder, driver, verdict

    try:
        recorder, driver, verdict = run(scenario, timeout=60.0)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    chunks = [
        event["value"]["content"]["text"]
        for event in recorder.events
        if event["type"] == "update"
        and event["value"].get("sessionUpdate") == "agent_message_chunk"
    ]
    report = json.loads("".join(chunks))
    assert report["loginKeyReceived"] is True
    assert report["keyInArgv"] is False
    assert report["keyInEnv"] is False
    assert report["argv"] == ["normal", "app-server", "--listen", "stdio://"]
    assert "OPENAI_API_KEY" not in report["envNames"]
    assert "CODEX_HOME" in report["envNames"]
    assert driver.withheld_credentials() == ["OPENAI_API_KEY"]
    assert key not in repr(recorder.events)
    assert verdict.survivors == 0 and verdict.verified is True


@windows_only
def test_hostile_output_is_reported_by_shape_and_nothing_of_it_is_forwarded() -> None:
    async def scenario() -> Recorder:
        recorder = Recorder()
        driver = CodexDriver(options("hostile", parent_env=MINIMAL_ENV), recorder.driver_events())
        driver.start()
        await driver.ready()
        await asyncio.sleep(0.3)
        await driver.stop(3000)
        return recorder

    recorder = run(scenario, timeout=30.0)
    assert MARKER not in repr(recorder.events)
    problems = [event for event in recorder.events if event["type"] == "problem"]
    assert any(
        "not valid JSON" in event["problem"] and event["recoverable"] is True for event in problems
    )
    stderr = [event["line"] for event in recorder.events if event["type"] == "stderr"]
    assert stderr == [
        f"Codex stderr line withheld ({len('token ' + MARKER)} characters)",
        "Codex stderr line withheld (11 characters)",
    ]
    gaps = [
        event["value"]["_meta"][meta.UNMAPPED_FRAME]
        for event in recorder.events
        if event["type"] == "update"
        and event["value"].get("_meta", {}).get(meta.UNMAPPED_FRAME, {}).get("reason")
        == UNCORRELATED_RESPONSE
    ]
    assert gaps == [{"reason": UNCORRELATED_RESPONSE, "frame": {"type": "rpc_response_gap"}}] * 2
    # The session still started: the garbage cost nothing but the garbage.
    assert any(
        event["type"] == "update"
        and event["value"].get("_meta", {}).get(meta.CLI_SESSION_ID) == "thread-fake"
        for event in recorder.events
    )


@windows_only
def test_stop_ends_the_whole_process_tree_and_proves_it() -> None:
    async def scenario() -> tuple[StopVerdict, Any]:
        driver = CodexDriver(options("tree", parent_env=MINIMAL_ENV), Recorder().driver_events())
        driver.start()
        await driver.ready()
        tree = driver.process_tree()
        return await driver.stop(1000), tree

    verdict, tree = run(scenario, timeout=30.0)
    assert tree is not None and tree.containment == "job-object"
    assert verdict.empty is True
    assert verdict.survivors == 0
    assert verdict.verified is True


def test_a_platform_without_containment_is_refused_before_anything_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")

    async def scenario() -> tuple[Recorder, CodexDriver]:
        recorder = Recorder()
        driver = CodexDriver(options("normal", parent_env=MINIMAL_ENV), recorder.driver_events())
        driver.start()
        await driver.ready()
        return recorder, driver

    recorder, driver = run(scenario, timeout=10.0)
    assert driver.process_tree() is None
    assert {
        "type": "problem",
        "problem": "Codex app-server startup failed (Error)",
        "recoverable": None,
    } in recorder.events
    assert recorder.events[-1] == {"type": "exit", "code": None, "signal": "SIGTERM"}
