"""ClaudeDriver against a process: tests/fakes/fake_claude.py, never a real CLI.

Ported from prism-acp-php 0.2.0 ClaudeDriverTest, with the hostile cases added. Every assertion is about what the
CHILD received or what the client was told, read from the fake's log and the driver's events.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from conftest import FAKES, run, windows_only

from prism_acp import mcp
from prism_acp.agent.events import DriverEvents, PermissionOutcome, TurnOutcome
from prism_acp.claude.driver import ClaudeDriver
from prism_acp.claude.options import ClaudeDriverOptions
from prism_acp.credentials import ProviderCredentials
from prism_acp.models import ModelListError
from prism_acp.process.errors import ContainmentUnavailable, ProcessTreeError

pytestmark = windows_only

FAKE = str(FAKES / "fake_claude.py")
SESSION = "9adbc891-a558-48e0-93b0-460d6500ead8"
DUMMY_KEY = "dummy-explicit-key"


@dataclass
class Seen:
    updates: list[dict[str, Any]] = field(default_factory=list)
    turns: list[TurnOutcome] = field(default_factory=list)
    problems: list[tuple[str, bool | None]] = field(default_factory=list)
    stderr: list[str] = field(default_factory=list)
    exits: list[tuple[int | None, str | None]] = field(default_factory=list)
    asked: list[dict[str, Any]] = field(default_factory=list)

    def texts(self) -> list[str]:
        return [
            u["content"]["text"]
            for u in self.updates
            if u.get("sessionUpdate") == "agent_message_chunk"
            and isinstance(u.get("content"), dict)
        ]


def events(
    seen: Seen, permission: Callable[[dict[str, Any]], Awaitable[Any]] | None = None
) -> DriverEvents:
    async def ask(request: dict[str, Any]) -> Any:
        seen.asked.append(request)
        assert permission is not None
        return await permission(request)

    return DriverEvents(
        on_update=seen.updates.append,
        on_request_permission=ask if permission is not None else None,
        on_turn_end=seen.turns.append,
        on_protocol_error=lambda problem, recoverable: seen.problems.append((problem, recoverable)),
        on_stderr=seen.stderr.append,
        on_exit=lambda code, signal: seen.exits.append((code, signal)),
    )


def parent_env(log: Path, **extra: str) -> dict[str, str | None]:
    env: dict[str, str | None] = {
        k: v for k, v in os.environ.items() if not k.startswith(("FAKE_", "PRISM_ACP_"))
    }
    env.update(
        {
            "FAKE_CLAUDE_LOG": str(log),
            # Outranking credentials a host might have lying around: every one must be withheld, in any spelling.
            "ANTHROPIC_API_KEY": "sk-should-never-arrive",
            "anthropic_auth_token": "tok-should-never-arrive",
            "Claude_Code_OAuth_Token": "oauth-should-never-arrive",
            **extra,
        }
    )
    return env


def options(
    tmp_path: Path, log: Path | None = None, env: dict[str, str] | None = None, **given: Any
) -> ClaudeDriverOptions:
    log = log or tmp_path / "fake.log"
    allow = ["FAKE_CLAUDE_LOG", *(env or {}).keys()]
    return ClaudeDriverOptions(
        cwd=str(tmp_path),
        binary=sys.executable,
        binary_args=["-I", FAKE],
        parent_env=parent_env(log, **(env or {})),
        allow_env=given.pop("allow_env", allow),
        **given,
    )


def log_of(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


async def until(predicate: Callable[[], bool], seconds: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("timed out waiting for the driver")
        await asyncio.sleep(0.02)


async def turn(driver: ClaudeDriver, seen: Seen, said: str) -> TurnOutcome:
    before = len(seen.turns)
    driver.prompt(said)
    await until(lambda: len(seen.turns) > before)
    return seen.turns[before]


def drive(
    tmp_path: Path,
    script: Callable[[ClaudeDriver, Seen], Awaitable[Any]],
    permission: Callable[[dict[str, Any]], Awaitable[Any]] | None = None,
    **given: Any,
) -> tuple[Any, Seen]:
    seen = Seen()

    async def scenario() -> Any:
        driver = ClaudeDriver(options(tmp_path, **given), events(seen, permission))
        driver.start()
        try:
            return await script(driver, seen)
        finally:
            verdict = await driver.stop(2000)
            assert verdict.verified and verdict.survivors == 0

    return run(scenario, 60), seen


# --- launch -------------------------------------------------------------------------------------------------------


def test_the_cli_gets_exactly_the_documented_flags_its_model_and_no_outranking_credential(
    tmp_path: Path,
) -> None:
    async def script(driver: ClaudeDriver, seen: Seen) -> list[str]:
        await turn(driver, seen, "hello")
        return driver.withheld_credentials()

    withheld, _ = drive(
        tmp_path, script, model="haiku", allowed_tools=["Bash(git log:*)", "Read, Write"]
    )
    (first, *_) = log_of(tmp_path / "fake.log")
    assert first["argv"][:7] == [
        "--print",
        "--output-format",
        "stream-json",
        "--input-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
    ]
    assert first["argv"][first["argv"].index("--model") + 1] == "haiku"
    at = first["argv"].index("--allowed-tools")
    assert first["argv"][at + 1 : at + 3] == ["Bash(git log:*)", "Read, Write"]
    assert first["argv"].count("--settings") == 1
    assert first["argv"][-1] == '{"disableRemoteControl":true}'
    names = {name.upper() for name in first["env"]}
    for secret in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        assert secret not in names
    assert first["keyMatchesDummy"] is False
    assert sorted(name.upper() for name in withheld) == [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
    ]
    assert not any(name.startswith("PRISM_ACP_APPROVAL") for name in first["env"])


def test_an_allow_listed_outranking_credential_is_still_withheld(tmp_path: Path) -> None:
    async def script(driver: ClaudeDriver, seen: Seen) -> None:
        await turn(driver, seen, "hello")

    drive(
        tmp_path,
        script,
        allow_env=[
            "FAKE_CLAUDE_LOG",
            "ANTHROPIC_API_KEY",
            "anthropic_api_key",
            "CLAUDE_CODE_OAUTH_TOKEN",
        ],
    )
    names = {name.upper() for name in log_of(tmp_path / "fake.log")[0]["env"]}
    assert "ANTHROPIC_API_KEY" not in names and "CLAUDE_CODE_OAUTH_TOKEN" not in names


def test_the_session_id_comes_first_then_the_turn_then_its_end_after_usage(tmp_path: Path) -> None:
    async def script(driver: ClaudeDriver, seen: Seen) -> TurnOutcome:
        return await turn(driver, seen, "hello")

    outcome, seen = drive(tmp_path, script)
    assert outcome.stop_reason == "end_turn" and not outcome.is_error
    assert seen.updates[0]["_meta"]["particle.academy/cli_session_id"] == SESSION
    assert "echo: hello" in seen.texts()
    assert seen.updates[-1]["sessionUpdate"] == "usage_update"
    assert seen.updates[-1]["used"] == 10 + 100 + 5 + 7


def test_models_come_from_initialize_cleaned_and_the_live_model_switches(tmp_path: Path) -> None:
    async def script(driver: ClaudeDriver, seen: Seen) -> tuple[Any, Any]:
        state = await driver.model_state()
        await driver.set_model("haiku")
        with pytest.raises(RuntimeError):
            await driver.set_model("refuse-me")
        with pytest.raises(ValueError):
            await driver.set_model("--dangerously-skip-permissions")
        return state, await driver.model_state()

    (state, after), _ = drive(tmp_path, script)
    ids = [model["modelId"] for model in state["availableModels"]]
    assert ids == ["default", "haiku"]
    assert "\x1b" not in state["availableModels"][0]["name"]
    assert state["currentModelId"] == "default"
    assert after["currentModelId"] == "haiku"


def test_a_cancelled_turn_ends_cancelled_and_the_session_goes_on(tmp_path: Path) -> None:
    async def script(driver: ClaudeDriver, seen: Seen) -> tuple[TurnOutcome, TurnOutcome]:
        driver.prompt("slow")
        await until(lambda: "working" in seen.texts())
        await driver.cancel()
        await until(lambda: len(seen.turns) == 1)
        return seen.turns[0], await turn(driver, seen, "again")

    (cancelled, after), _ = drive(tmp_path, script)
    assert (
        cancelled.stop_reason == "cancelled"
        and not cancelled.is_error
        and cancelled.raw == "aborted_streaming"
    )
    assert after.stop_reason == "end_turn"


def test_a_failed_turn_says_why_and_when_the_limit_resets(tmp_path: Path) -> None:
    async def script(driver: ClaudeDriver, seen: Seen) -> TurnOutcome:
        failed = await turn(driver, seen, "fail")
        clean = await turn(driver, seen, "after")
        assert clean.failure is None
        return failed

    outcome, _ = drive(tmp_path, script)
    assert outcome.is_error and outcome.failure is not None
    assert outcome.failure.to_json() == {
        "reason": "rate_limit",
        "kind": "rate_limit",
        "resetsAtMs": 1800000000000,
    }


def test_a_resume_id_that_is_not_a_cli_session_id_is_refused_before_anything_starts(
    tmp_path: Path,
) -> None:
    seen = Seen()

    async def scenario() -> None:
        driver = ClaudeDriver(options(tmp_path, resume_session_id="--settings={}"), events(seen))
        driver.start()
        assert driver.process_tree() is None

    run(scenario)
    assert seen.exits == [(1, None)]
    assert seen.problems == [("invalid resumeSessionId: rejected CLI session id shape", None)]
    assert not (tmp_path / "fake.log").exists()


def test_the_exit_of_a_cli_that_dies_mid_turn_is_reported(tmp_path: Path) -> None:
    async def script(driver: ClaudeDriver, seen: Seen) -> None:
        driver.prompt("exit")
        await until(lambda: len(seen.exits) == 1)

    _, seen = drive(tmp_path, script)
    assert seen.exits == [(3, None)]
    assert "about to go" in seen.texts()


def test_hostile_stream_json_loses_one_frame_at_a_time_and_names_no_content(tmp_path: Path) -> None:
    async def script(driver: ClaudeDriver, seen: Seen) -> list[Any]:
        await turn(driver, seen, "hostile")
        await turn(driver, seen, "bad-session")
        return driver.unmapped

    unmapped, seen = drive(tmp_path, script)
    assert ("NDJSON frame is not valid JSON (9 bytes; content withheld)", True) in seen.problems
    assert ("invalid session_id: rejected Claude CLI session id shape", None) in seen.problems
    tool_calls = [u for u in seen.updates if u.get("sessionUpdate") == "tool_call"]
    assert [u["toolCallId"] for u in tool_calls] == ["dup", "dup"]
    assert "\x1b" not in tool_calls[0]["title"] and "\x07" not in tool_calls[0]["title"]
    assert "kind" not in tool_calls[1]
    assert {"type": "mystery", "payload": [1, 2, 3]} in unmapped and [] in unmapped
    assert any("\ud800" in text for text in seen.texts())


def test_the_whole_tree_ends_on_stop_and_says_so(tmp_path: Path) -> None:
    seen = Seen()

    async def scenario() -> Any:
        driver = ClaudeDriver(options(tmp_path), events(seen))
        driver.start()
        await turn(driver, seen, "grandchild")
        assert any(text.startswith("grandchild ") for text in seen.texts())
        tree = driver.process_tree()
        assert tree is not None and tree.containment == "job-object"
        return await driver.stop(500)

    verdict = run(scenario, 60)
    assert verdict.verified is True and verdict.survivors == 0 and verdict.empty is True


# --- files --------------------------------------------------------------------------------------------------------


def test_the_mcp_config_is_private_handed_by_path_and_removed_when_the_cli_exits(
    tmp_path: Path,
) -> None:
    servers = mcp.read(
        [
            {
                "name": "files",
                "command": "C:\\tools\\mcp.exe",
                "args": ["--root", "C:\\a b"],
                "env": [],
            }
        ]
    )

    async def script(driver: ClaudeDriver, seen: Seen) -> list[str]:
        await turn(driver, seen, "file")
        argv: list[str] = log_of(tmp_path / "fake.log")[0]["argv"]
        return argv

    argv, seen = drive(tmp_path, script, mcp_servers=servers)
    path = argv[argv.index("--mcp-config") + 1]
    assert json.loads(seen.texts()[-1])["mcpServers"]["files"]["command"] == "C:\\tools\\mcp.exe"
    assert not os.path.exists(path) and not os.path.exists(os.path.dirname(path))


def test_selective_denial_and_wildcard_approval_share_one_private_settings_file(
    tmp_path: Path,
) -> None:
    async def allow(_: dict[str, Any]) -> Any:
        return PermissionOutcome.selected("allow_once")

    async def script(driver: ClaudeDriver, seen: Seen) -> tuple[dict[str, Any], str]:
        await turn(driver, seen, "settings")
        argv = log_of(tmp_path / "fake.log")[0]["argv"]
        return json.loads(seen.texts()[-1]), argv[argv.index("--settings") + 1]

    (settings, path), seen = drive(
        tmp_path, script, allow, permission_prompts=["*"], disabled_mcp_servers=["inherited"]
    )
    assert settings["disableRemoteControl"] is True
    assert settings["deniedMcpServers"] == [{"serverName": "inherited"}]
    assert settings["hooks"]["PreToolUse"][0]["matcher"] == ""
    hook = settings["hooks"]["PreToolUse"][0]["hooks"][0]
    assert hook["args"][:2] == ["-I", "-S"] and hook["onFailure"] == "block"
    assert not os.path.exists(path) and not os.path.exists(os.path.dirname(path))
    assert seen.problems == []


def test_selective_denial_alone_writes_no_hook(tmp_path: Path) -> None:
    async def script(driver: ClaudeDriver, seen: Seen) -> dict[str, Any]:
        await turn(driver, seen, "settings")
        settings: dict[str, Any] = json.loads(seen.texts()[-1])
        return settings

    settings, _ = drive(tmp_path, script, disabled_mcp_servers=["inherited"])
    assert settings == {
        "deniedMcpServers": [{"serverName": "inherited"}],
        "disableRemoteControl": True,
    }


# --- permission prompts, end to end through the hook --------------------------------------------------------------


def hook_report(seen: Seen) -> dict[str, Any]:
    report: dict[str, Any] = json.loads(seen.texts()[-1])
    return report


def test_a_tool_runs_only_on_an_explicit_allow_once_with_the_clients_reason(tmp_path: Path) -> None:
    async def allow(_: dict[str, Any]) -> Any:
        return PermissionOutcome.selected("allow_once", "approved in the test")

    async def script(driver: ClaudeDriver, seen: Seen) -> None:
        await turn(driver, seen, "hook Bash")

    _, seen = drive(tmp_path, script, allow, permission_prompts=["Bash"])
    report = hook_report(seen)
    assert report["exit"] == 0
    assert report["stdout"]["hookSpecificOutput"] == {
        "hookEventName": "PreToolUse",
        "permissionDecision": "allow",
        "permissionDecisionReason": "approved in the test",
    }
    assert seen.asked[0]["toolCall"]["title"] == "Bash: rm -rf /tmp/x"
    env = log_of(tmp_path / "fake.log")[0]
    # The channel token is in the environment, never in argv.
    assert "PRISM_ACP_APPROVAL_TOKEN" in env["env"]
    assert not any(
        len(arg) == 64 and all(c in "0123456789abcdef" for c in arg) for arg in env["argv"]
    )


@pytest.mark.parametrize(
    "outcome",
    [
        PermissionOutcome.selected("reject_once"),
        PermissionOutcome.cancelled(),
        PermissionOutcome.selected("unknown"),
        "allow_once",
        None,
    ],
    ids=["reject", "cancel", "unknown", "string", "none"],
)
def test_anything_else_denies(outcome: Any, tmp_path: Path) -> None:
    async def answer(_: dict[str, Any]) -> Any:
        return outcome

    async def script(driver: ClaudeDriver, seen: Seen) -> None:
        await turn(driver, seen, "hook Bash")

    _, seen = drive(tmp_path, script, answer, permission_prompts=["Bash"])
    report = hook_report(seen)
    assert report["exit"] == 2
    assert report["stdout"]["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_a_handler_that_raises_denies(tmp_path: Path) -> None:
    async def boom(_: dict[str, Any]) -> Any:
        raise RuntimeError("client went away")

    async def script(driver: ClaudeDriver, seen: Seen) -> None:
        await turn(driver, seen, "hook Bash")

    _, seen = drive(tmp_path, script, boom, permission_prompts=["Bash"])
    assert hook_report(seen)["exit"] == 2


def test_nobody_handling_permission_requests_denies(tmp_path: Path) -> None:
    async def script(driver: ClaudeDriver, seen: Seen) -> None:
        await turn(driver, seen, "hook Bash")

    _, seen = drive(tmp_path, script, None, permission_prompts=["Bash"])
    assert hook_report(seen)["exit"] == 2


def test_an_unmatched_tool_gets_no_hook_and_names_cannot_widen_the_matcher(tmp_path: Path) -> None:
    async def allow(_: dict[str, Any]) -> Any:
        return PermissionOutcome.selected("allow_once")

    async def script(driver: ClaudeDriver, seen: Seen) -> None:
        await turn(driver, seen, "hook Write")

    _, seen = drive(tmp_path, script, allow, permission_prompts=["Bash"])
    assert seen.texts()[-1] == "no hook for Write"
    with pytest.raises(ValueError):
        ClaudeDriver(options(tmp_path, permission_prompts=["Bash|.*"]))


def test_a_cli_version_without_the_hook_contract_refuses_approvals_and_ends_held_turns(
    tmp_path: Path,
) -> None:
    async def allow(_: dict[str, Any]) -> Any:
        return PermissionOutcome.selected("allow_once")

    async def script(driver: ClaudeDriver, seen: Seen) -> None:
        driver.prompt("hook Bash")
        await until(lambda: len(seen.turns) == 1 and len(seen.exits) == 1)
        with pytest.raises(RuntimeError):
            driver.prompt("again")
        with pytest.raises(ModelListError):
            await driver.model_state()

    _, seen = drive(
        tmp_path, script, allow, permission_prompts=["Bash"], env={"FAKE_CLAUDE_VERSION": "2.1.294"}
    )
    assert seen.turns[0].stop_reason == "refusal" and seen.turns[0].is_error
    assert seen.asked == []
    # The held prompt was never written to the CLI.
    assert not any(
        "stdin" in entry and entry["stdin"].get("type") == "user"
        for entry in log_of(tmp_path / "fake.log")
    )


def test_a_system_init_that_changes_the_validated_version_refuses_approvals(tmp_path: Path) -> None:
    async def allow(_: dict[str, Any]) -> Any:
        return PermissionOutcome.selected("allow_once")

    async def script(driver: ClaudeDriver, seen: Seen) -> None:
        await turn(driver, seen, "hello")
        driver.prompt("reinit 2.1.400")
        await until(lambda: len(seen.exits) == 1)

    _, seen = drive(tmp_path, script, allow, permission_prompts=["Bash"])
    assert (
        "Claude system/init omitted or changed the validated permission-hook version",
        None,
    ) in seen.problems
    assert seen.turns[-1].stop_reason == "refusal"


def test_an_unverifiable_interpreter_is_refused_before_a_key_home_or_a_launch(
    tmp_path: Path,
) -> None:
    home = tmp_path / "claude-home"
    credentials = ProviderCredentials("apiKey", DUMMY_KEY, str(home))
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    candidates = [
        "python.exe",
        "C:relative\\python.exe",
        str(tmp_path / "missing.exe"),
        str(FAKES / "fake_claude.py"),
    ]
    if pythonw.is_file():
        candidates.append(str(pythonw))
    for candidate in candidates:
        seen = Seen()

        async def scenario(binary: str = candidate, seen: Seen = seen) -> None:
            driver = ClaudeDriver(
                options(
                    tmp_path,
                    permission_prompts=["Bash"],
                    python_binary=binary,
                    credentials=credentials,
                ),
                events(seen),
            )
            with pytest.raises(ProcessTreeError):
                driver.start()

        run(scenario)
        assert not home.exists(), candidate
        assert not (tmp_path / "fake.log").exists(), candidate


def test_permission_directory_is_removed_before_stop_returns(tmp_path: Path) -> None:
    async def allow(_: dict[str, Any]) -> Any:
        return PermissionOutcome.selected("allow_once")

    async def script(driver: ClaudeDriver, seen: Seen) -> str:
        await turn(driver, seen, "hello")
        argv: list[str] = log_of(tmp_path / "fake.log")[0]["argv"]
        return os.path.dirname(argv[argv.index("--settings") + 1])

    directory, seen = drive(tmp_path, script, allow, permission_prompts=["*"])
    assert not os.path.exists(directory)
    assert seen.problems == []


# --- API-key mode -------------------------------------------------------------------------------------------------


def test_an_explicit_key_reaches_the_cli_only_through_its_own_home_and_never_its_stderr(
    tmp_path: Path,
) -> None:
    home = tmp_path / "claude-home"
    credentials = ProviderCredentials("apiKey", DUMMY_KEY, str(home))

    async def script(driver: ClaudeDriver, seen: Seen) -> str:
        # The fake writes back what the prompt names; the key itself reached it through its environment (checked
        # below through keyMatchesDummy), so this asks only whether the driver redacts the key it configured.
        await turn(driver, seen, f"stderr-echo {DUMMY_KEY}")
        driver.prompt(f"stderr-cutoff {DUMMY_KEY}")
        await until(lambda: len(seen.exits) == 1)
        return driver.stderr

    stderr, seen = drive(tmp_path, script, credentials=credentials)
    first = log_of(tmp_path / "fake.log")[0]
    assert first["keyMatchesDummy"] is True
    assert "CLAUDE_CONFIG_DIR" in first["env"]
    assert DUMMY_KEY not in stderr and DUMMY_KEY[:8] not in stderr.replace("[redacted]", "")
    assert all(DUMMY_KEY not in line for line in seen.stderr)
    assert "fixture diagnostic \u96ea" in stderr and "complete" in stderr
    assert stderr.endswith("fixture cutoff [redacted]")
    # The host's own outranking key was still withheld; only the app's key went through.
    assert "sk-should-never-arrive" not in json.dumps(first)


# --- platforms ----------------------------------------------------------------------------------------------------


def test_no_containment_means_no_launch_and_nothing_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    before = set(os.listdir(os.environ.get("TEMP", str(tmp_path))))

    async def scenario() -> None:
        driver = ClaudeDriver(
            options(
                tmp_path,
                permission_prompts=["*"],
                mcp_servers=mcp.read(
                    [{"name": "m", "command": "C:\\m.exe", "args": [], "env": []}]
                ),
            ),
        )
        with pytest.raises(ContainmentUnavailable):
            driver.start()

    run(scenario)
    after = set(os.listdir(os.environ.get("TEMP", str(tmp_path))))
    assert not [name for name in after - before if name.startswith("prism-acp-")]
    assert not (tmp_path / "fake.log").exists()
