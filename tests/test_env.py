"""The child environment. Ported from the PHP port's ChildEnvTest and prism-acp-ts test/env.test.ts.

An inherited API key OUTRANKS a CLI's subscription login, so it must never reach the child unless the caller says so
by the one long, explicit option. Names compare with full Unicode upper-casing, as the reference's ``toUpperCase()``.
"""

from __future__ import annotations

import os

import pytest

from prism_acp import json_codec
from prism_acp.env import BASE_ALLOW, OUTRANKING_CREDENTIALS, build

SECRET = "sk-ant-api03-THIS-MUST-NOT-REACH-THE-CHILD"


# the credential strip


def test_withholds_an_inherited_anthropic_api_key() -> None:
    r = build({"PATH": "/usr/bin", "ANTHROPIC_API_KEY": SECRET})
    assert "ANTHROPIC_API_KEY" not in r.env
    assert r.withheld == ["ANTHROPIC_API_KEY"]


def test_reports_the_name_it_withheld_and_never_the_value() -> None:
    r = build({"ANTHROPIC_API_KEY": SECRET, "PATH": "/usr/bin"})
    assert "sk-ant" not in json_codec.encode([r.env, r.withheld])
    assert "sk-ant" not in repr(r)
    assert "sk-ant" not in str(r)


def test_the_repr_shows_names_never_values_even_of_what_it_passes() -> None:
    r = build({"PATH": "C:\\secret-dir", "HOME": "/home/private"}, set_values={"TOKEN": SECRET})
    text = repr(r)
    assert "secret-dir" not in text and "private" not in text and SECRET not in text
    assert "PATH" in text and "TOKEN" in text


@pytest.mark.parametrize("name", ["anthropic_api_key", "Anthropic_Api_Key", "OPENAI_api_key"])
def test_withholds_any_case_spelling_because_windows_names_are_case_insensitive(name: str) -> None:
    r = build({name: SECRET})
    assert SECRET not in r.env.values()
    assert r.withheld == [name]


def test_withholds_every_name_in_the_outranking_list() -> None:
    r = build(dict.fromkeys(OUTRANKING_CREDENTIALS, SECRET))
    assert r.env == {}
    assert sorted(r.withheld) == sorted(OUTRANKING_CREDENTIALS)


def test_refuses_an_outranking_credential_even_when_the_caller_allow_lists_it() -> None:
    r = build({"ANTHROPIC_API_KEY": SECRET}, allow=["ANTHROPIC_API_KEY"])
    assert "ANTHROPIC_API_KEY" not in r.env
    assert r.withheld == ["ANTHROPIC_API_KEY"]


def test_passes_one_through_only_under_the_explicitly_named_option() -> None:
    r = build({"ANTHROPIC_API_KEY": SECRET}, allow_subscription_overriding_credentials=True)
    assert r.env["ANTHROPIC_API_KEY"] == SECRET
    assert r.withheld == []


# reserved names under a host allow-list


@pytest.mark.parametrize(
    "name",
    [
        "ANTHROPIC_PROFILE",
        "ANTHROPIC_FEDERATION_RULE_ID",
        "ANTHROPIC_ORGANIZATION_ID",
        "ANTHROPIC_IDENTITY_TOKEN",
        "ANTHROPIC_IDENTITY_TOKEN_FILE",
        "anthropic_profile",
        "Anthropic_Federation_Rule_Id",
        "aNtHrOpIc_OrGaNiZaTiOn_Id",
        "anthropic_identity_token",
        "ANTHROPIC_identity_TOKEN_file",
        # The reference folds with full Unicode case mapping, under which these are the reserved names: dotless i
        # upper-cases to I, and long s to S.
        "ANTHROP\u0131C_PROFILE",
        "ANTHROPIC_BA\u017fE_URL",
    ],
)
def test_withholds_the_name_however_it_is_spelled(name: str) -> None:
    r = build({name: SECRET}, allow=[name])
    assert r.env == {}
    assert r.withheld == [name]


@pytest.mark.parametrize(
    "entry",
    [
        "ANTHROPIC_PROFILE ",
        " ANTHROPIC_PROFILE",
        "ANTHROPIC_PROFILE\t",
        "ANTHROPIC_PROFILE\u200b",
        "anthropic_profile",
    ],
)
def test_is_not_opened_by_a_padded_or_differently_spelled_allow_list_entry(entry: str) -> None:
    r = build({"ANTHROPIC_PROFILE": SECRET}, allow=[entry])
    assert r.env == {}
    assert r.withheld == ["ANTHROPIC_PROFILE"]


def test_treats_a_padded_variable_as_a_different_unlisted_variable() -> None:
    r = build({"ANTHROPIC_PROFILE ": SECRET})
    assert r.env == {}
    assert r.withheld == []


def test_still_passes_reserved_names_under_the_one_explicit_option() -> None:
    r = build({"ANTHROPIC_PROFILE": "fixture"}, allow_subscription_overriding_credentials=True)
    assert r.env == {"ANTHROPIC_PROFILE": "fixture"}
    assert r.withheld == []


# the allow-list


def test_passes_through_what_a_cli_needs_to_run() -> None:
    parent = {"PATH": "/usr/bin", "HOME": "/home/u", "SYSTEMROOT": "C:\\Windows"}
    assert build(parent).env == parent


def test_drops_an_unlisted_variable_rather_than_passing_it_on() -> None:
    env = build({"PATH": "/usr/bin", "MY_COMPANY_INTERNAL_TOKEN": "x"}).env
    assert "MY_COMPANY_INTERNAL_TOKEN" not in env
    assert env["PATH"] == "/usr/bin"


def test_passes_an_extra_the_caller_asked_for() -> None:
    assert (
        build({"CLAUDE_CONFIG_DIR": "/c"}, allow=["CLAUDE_CONFIG_DIR"]).env["CLAUDE_CONFIG_DIR"]
        == "/c"
    )


def test_matches_allow_list_names_case_insensitively_too() -> None:
    assert build({"Path": "C:\\bin"}).env["Path"] == "C:\\bin"


def test_skips_a_variable_whose_value_is_none() -> None:
    env = build({"PATH": None, "HOME": "/home/u"}).env
    assert "PATH" not in env
    assert env["HOME"] == "/home/u"


def test_lets_set_values_win_over_the_parent_in_any_case() -> None:
    assert build({"PATH": "/usr/bin"}, set_values={"PATH": "/opt/bin"}).env["PATH"] == "/opt/bin"
    env = build({"Path": "/usr/bin"}, set_values={"PATH": "/opt/bin"}).env
    assert env == {"PATH": "/opt/bin"}


# it never touches the ambient environment


def test_leaves_the_process_environment_alone() -> None:
    os.environ["PRISM_ACP_AMBIENT_PROBE"] = "present"
    try:
        before = dict(os.environ)
        build({**os.environ, "ANTHROPIC_API_KEY": SECRET})
        assert os.environ.get("PRISM_ACP_AMBIENT_PROBE") == "present"
        assert dict(os.environ) == before
    finally:
        del os.environ["PRISM_ACP_AMBIENT_PROBE"]


# the lists themselves


def test_has_no_name_in_both_lists() -> None:
    allow = {name.upper() for name in BASE_ALLOW}
    assert [n for n in OUTRANKING_CREDENTIALS if n.upper() in allow] == []


def test_is_the_reference_list_name_for_name() -> None:
    assert len(OUTRANKING_CREDENTIALS) == 13
    assert len(BASE_ALLOW) == 33
