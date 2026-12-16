"""What reaches the Claude CLI's command line, and what is refused before anything is written or spawned.

Ported from prism-acp-php 0.2.0 ClaudeToolRulesTest, ApprovalMatcherTest, ApprovalVersionTest and the launch-flag
cases of ClaudeDriverTest, with the hostile spellings added.
"""

from __future__ import annotations

from typing import Any

import pytest

from prism_acp import json_codec
from prism_acp.agent.events import PermissionOutcome
from prism_acp.claude import approvals, launch_settings
from prism_acp.claude.driver import (
    CAPABILITIES,
    ClaudeDriver,
    args,
    prompt_line,
    turn_outcome_of,
)
from prism_acp.claude.launch_settings import RemoteControlRefused
from prism_acp.claude.options import ClaudeDriverOptions
from prism_acp.claude.tool_rules import ClaudeToolRuleError, rules

BASE = [
    "--print",
    "--output-format",
    "stream-json",
    "--input-format",
    "stream-json",
    "--verbose",
    "--include-partial-messages",
]


def options(**given: Any) -> ClaudeDriverOptions:
    return ClaudeDriverOptions(cwd="C:\\work", **given)


# --- tool rules (G-305) -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["allowed_tools", "disallowed_tools"])
def test_each_rule_is_its_own_value_after_one_flag(field: str) -> None:
    flag = "--allowed-tools" if field == "allowed_tools" else "--disallowed-tools"
    out = args(
        options(
            **{
                field: [
                    "Bash(git log:*)",
                    "Read, Write",
                    'Edit("a b")',
                    "WebFetch(domain:\u96ea.jp)",
                ]
            }
        )
    )
    at = out.index(flag)
    assert out[at + 1 : at + 5] == [
        "Bash(git log:*)",
        "Read, Write",
        'Edit("a b")',
        "WebFetch(domain:\u96ea.jp)",
    ]
    assert out.count(flag) == 1


def test_both_lists_stay_separate_in_order_and_an_empty_list_emits_no_flag() -> None:
    out = args(options(allowed_tools=["Read"], disallowed_tools=["Bash"]))
    assert out[len(BASE) : len(BASE) + 4] == [
        "--allowed-tools",
        "Read",
        "--disallowed-tools",
        "Bash",
    ]
    assert "--allowed-tools" not in args(options())


HOSTILE_RULES = [
    ["--dangerously-skip-permissions"],
    ["-p"],
    [" \u00a0--settings={}"],
    ["\ufeff-x"],
    [""],
    ["   "],
    ["Read\nBash"],
    ["Read\x00"],
    ["Read\x1b[31m"],
    ["Read\u2028"],
    ["Read\x85"],
    ["Read\ud800"],
    ["Read", 7],
    [None],
]


@pytest.mark.parametrize("value", HOSTILE_RULES, ids=range(len(HOSTILE_RULES)))
def test_a_malformed_rule_is_refused_naming_field_and_index_never_the_rule(
    value: list[Any],
) -> None:
    with pytest.raises(ClaudeToolRuleError) as caught:
        rules(value, "allowedTools")
    index = next(i for i, rule in enumerate(value) if rule != "Read")
    assert str(caught.value).startswith(f"allowedTools[{index}] must contain")
    assert caught.value.code == "invalid_claude_tool_rule"
    for rule in value:
        if isinstance(rule, str) and rule.strip():
            assert rule.strip() not in str(caught.value)


def test_a_non_list_is_refused_with_no_index() -> None:
    with pytest.raises(ClaudeToolRuleError) as caught:
        rules("Read,Bash", "disallowedTools")
    assert caught.value.index is None
    assert str(caught.value).startswith("disallowedTools must contain")


def test_a_bad_rule_is_refused_at_construction() -> None:
    with pytest.raises(ClaudeToolRuleError):
        ClaudeDriver(options(disallowed_tools=["--allowed-tools"]))


# --- host args and remote control ---------------------------------------------------------------------------------

SMUGGLED = [
    "--settings",
    "--settings={}",
    "--SETTINGS",
    "--set\u00adtings",
    "--settings\u200b",
    " --settings",
    "--\u2060settings",
    "--Remote-Control",
    "--rc=1",
    "remote-control",
    "--teleport",
    "--cloud",
    "--remote",
    "--remote-control-session-name-prefix=x",
    "--\u212aemote",  # Kelvin sign: not a K, must not lower to "--kemote"; included to pin the comparison.
]


@pytest.mark.parametrize("arg", SMUGGLED[:-1])
def test_binary_args_cannot_smuggle_settings_or_remote_control(arg: str) -> None:
    with pytest.raises(RemoteControlRefused) as caught:
        ClaudeDriver(options(binary_args=["-I", "fake.py", arg]))
    assert caught.value.refusal == "remote_control_refused"


def test_binary_args_that_cannot_be_read_are_refused() -> None:
    for bad in (["\ud800"], [3], "--settings"):
        with pytest.raises(RemoteControlRefused):
            launch_settings.assert_host_args(bad)


def test_ordinary_binary_args_pass() -> None:
    launch_settings.assert_host_args(["-I", "C:\\fake claude.py", "--settingsfile-is-not-settings"])


def test_exactly_one_settings_value_and_remote_control_forced_off() -> None:
    out = args(options())
    assert out.count("--settings") == 1
    assert out[-2:] == ["--settings", '{"disableRemoteControl":true}']
    assert launch_settings.merge({"disableRemoteControl": False, "x": 1}) == {
        "disableRemoteControl": True,
        "x": 1,
    }


def test_the_documented_flags_in_order() -> None:
    out = args(
        options(resume_session_id="abc", permission_mode="plan", model="haiku"), "C:\\m\\mcp.json"
    )
    assert out == [
        *BASE,
        "--resume",
        "abc",
        "--permission-mode",
        "plan",
        "--model",
        "haiku",
        "--mcp-config",
        "C:\\m\\mcp.json",
        "--settings",
        '{"disableRemoteControl":true}',
    ]


@pytest.mark.parametrize("model", ["--dangerously-skip-permissions", "-m", "", "   ", "\u3000"])
def test_a_flag_shaped_or_empty_model_is_refused_before_launch(model: str) -> None:
    with pytest.raises(ValueError):
        ClaudeDriver(options(model=model))


@pytest.mark.parametrize("mode", ["--dangerously-skip-permissions", "default", "PLAN", "plan "])
def test_an_unknown_permission_mode_is_refused(mode: str) -> None:
    with pytest.raises(ValueError):
        ClaudeDriver(options(permission_mode=mode))


def test_mcp_servers_need_a_config_path() -> None:
    with pytest.raises(ValueError):
        args(options(mcp_servers=[{"name": "x"}]))


# --- options ------------------------------------------------------------------------------------------------------


def test_for_session_takes_only_session_fields_and_keeps_trusted_policy() -> None:
    trusted = options(
        binary="C:\\bin\\claude.exe",
        binary_args=["-x"],
        permission_prompts=["Bash"],
        allowed_tools=["Read"],
        disallowed_tools=["Write"],
        disabled_mcp_servers=["inherited"],
        permission_timeout_seconds=60,
        python_binary="C:\\py\\python.exe",
        model="haiku",
    )
    session = trusted.for_session(
        {
            "cwd": "D:\\other",
            "mcpServers": [],
            "resumeSessionId": "s1",
            "clientCapabilities": {"fs": {}},
            # Hostile extras an ACP client might send: none may land.
            "binary": "evil.exe",
            "permissionPrompts": None,
            "permission_prompts": None,
            "allowedTools": ["*"],
            "python_binary": "C:\\evil\\python.exe",
        }
    )
    assert session.cwd == "D:\\other" and session.resume_session_id == "s1"
    assert session.client_capabilities == {"fs": {}}
    for name in (
        "binary",
        "binary_args",
        "permission_prompts",
        "allowed_tools",
        "disallowed_tools",
        "disabled_mcp_servers",
        "permission_timeout_seconds",
        "python_binary",
        "model",
        "credentials",
        "parent_env",
    ):
        assert getattr(session, name) == getattr(trusted, name), name


# --- approvals ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "version",
    [
        None,
        2,
        "",
        "2.1.294",
        "2.1",
        "2.1.295-beta",
        "v2.1.295",
        "02.1.295",
        "2.1.295 ",
        "2.1.\u0661\u0669\u0665",
        "1.99.999",
        "99999999999999999.0.0",
    ],
)
def test_versions_without_the_hook_failure_contract_are_refused(version: Any) -> None:
    assert approvals.cli_version(version) is None


@pytest.mark.parametrize(
    "version", ["2.1.295", "2.1.310", "2.2.0", "3.0.0", "9007199254740991.0.0"]
)
def test_the_stable_minimum_and_later_are_accepted(version: str) -> None:
    assert approvals.cli_version(version) == version


@pytest.mark.parametrize("seconds", [0, -1, 86_401, True, 1.5, "60"])
def test_the_wait_is_bounded(seconds: Any) -> None:
    with pytest.raises(ValueError):
        approvals.wait_seconds(seconds)


def test_wildcard_is_only_the_explicit_sentinel_and_names_cannot_inject_a_regex() -> None:
    assert approvals.matcher(["*"]) == ""
    assert approvals.matcher(["Bash", "Write"]) == "Bash|Write"
    bads: list[list[str]] = [
        ["Bash|.*"],
        [".*"],
        ["*", "Bash"],
        ["Bash "],
        ["Ba\u0455h"],
        ["mcp__x__y-z"],
        [],
        ["Bash\n"],
    ]
    for bad in bads:
        with pytest.raises(ValueError):
            approvals.matcher(bad)


def test_settings_are_exec_form_with_a_bounded_timeout_and_block_on_failure() -> None:
    out = approvals.settings("C:\\Py thon\\python.exe", "C:\\t mp\\approve.py", ["*"], 60)
    (entry,) = out["hooks"]["PreToolUse"]
    assert entry["matcher"] == ""
    assert entry["hooks"] == [
        {
            "type": "command",
            "command": "C:\\Py thon\\python.exe",
            "args": ["-I", "-S", "C:\\t mp\\approve.py", "guard", "60"],
            "timeout": 65,
            "onFailure": "block",
        }
    ]
    for python, hook in (
        ("python.exe", "C:\\a.py"),
        ("C:\\p.exe", "a.py"),
        ("C:\\p\n.exe", "C:\\a.py"),
        ("\\p.exe", "C:\\a.py"),
    ):
        with pytest.raises(ValueError):
            approvals.settings(python, hook, ["Bash"])


def test_only_an_explicit_allow_once_allows() -> None:
    allow = approvals.decision_for(PermissionOutcome.selected("allow_once", "ok by me"))
    assert allow == {
        "hookEventName": "PreToolUse",
        "permissionDecision": "allow",
        "permissionDecisionReason": "ok by me",
    }
    for outcome, reason in (
        (PermissionOutcome.selected("reject_once"), "The person denied this tool call."),
        (PermissionOutcome.selected("allow_always"), "The person denied this tool call."),
        (PermissionOutcome.selected("ALLOW_ONCE"), "The person denied this tool call."),
        (PermissionOutcome.cancelled(), "The request was cancelled."),
        ("allow_once", "The request was cancelled."),
        (None, "The request was cancelled."),
        ({"outcome": "selected", "optionId": "allow_once"}, "The request was cancelled."),
    ):
        decision = approvals.decision_for(outcome)
        assert decision["permissionDecision"] == "deny"
        assert decision["permissionDecisionReason"] == reason


def test_the_permission_request_offers_allow_once_or_deny() -> None:
    request = approvals.permission_request_for(
        {"tool_name": "Bash", "tool_input": {"command": "ls"}, "tool_use_id": "toolu_1"}
    )
    assert request["toolCall"] == {
        "toolCallId": "toolu_1",
        "title": "Bash: ls",
        "rawInput": {"command": "ls"},
    }
    assert [option["optionId"] for option in request["options"]] == ["allow_once", "reject_once"]
    anonymous = approvals.permission_request_for({})
    assert anonymous["toolCall"]["toolCallId"].startswith("claude-permission-")
    assert anonymous["toolCall"]["title"] == "Tool"


# --- prompt and outcome -------------------------------------------------------------------------------------------


def test_prompt_lines_use_the_cli_envelope() -> None:
    line = prompt_line(
        [{"type": "text", "text": "hi"}, {"type": "image", "mimeType": "image/png", "data": "aGk="}]
    )
    assert json_codec.decode(line) == {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "aGk="},
                },
            ],
        },
    }
    assert line.endswith("\n") and line.count("\n") == 1
    assert "resource-blob" not in CAPABILITIES["promptBlocks"]


def test_turn_outcomes() -> None:
    canceled = turn_outcome_of({"type": "result", "subtype": "success", "stop_reason": "canceled"})
    assert canceled is not None and canceled.stop_reason == "cancelled"
    clean = turn_outcome_of({"type": "result", "subtype": "success"})
    assert clean is not None and clean.stop_reason == "end_turn" and not clean.is_error
    odd = turn_outcome_of({"type": "result", "subtype": "success", "stop_reason": "__proto__"})
    assert odd is not None and odd.stop_reason is None and odd.raw == "__proto__"
    error = turn_outcome_of({"type": "result", "is_error": True, "stop_reason": "end_turn"})
    assert error is not None and error.stop_reason is None and error.is_error
    assert turn_outcome_of({"type": "assistant"}) is None
    assert turn_outcome_of([]) is None
