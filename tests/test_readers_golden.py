"""EVERY PURE READER GIVES THE REFERENCE'S ANSWER.

tests/fixtures/shared/units.json holds prism-acp-ts's output for a systematic hostile input set: each field of a valid
payload replaced by each hostile value, and deleted. It is the PHP port's units.json, minus the two Claude sections,
which tests/fixtures/claude/units.json carries for test_claude_golden. Inputs are JSON text, decoded here as a
provider's line would be. Ported from the PHP port's ReadersGoldenTest.
"""

from __future__ import annotations

from typing import Any

import pytest
from conftest import FIXTURES

from prism_acp import json_codec
from prism_acp.codex import CodexRateLimit
from prism_acp.session_id import is_valid_cli_session_id
from prism_acp.text import strip_ansi_control_sequences
from prism_acp.turn_failure import TurnFailure

UNITS: Any = json_codec.decode((FIXTURES / "shared" / "units.json").read_text(encoding="utf-8"))


def test_was_recorded_from_the_reference() -> None:
    assert UNITS["reference"] == "prism-acp-ts 0.25.1"
    for name in ("codexRateLimit", "codexFailure", "text", "sessionId"):
        assert len(UNITS[name]) > 10, name


def _read_result(read: CodexRateLimit | str) -> str:
    if isinstance(read, str):
        return json_codec.encode({"ok": False, "reason": read})
    return json_codec.encode({"ok": True, "limit": read.to_json()})


@pytest.mark.parametrize("case", UNITS["codexRateLimit"], ids=lambda _: "")
def test_reads_a_codex_rate_limit_and_words_the_notice_as_the_reference(case: list[Any]) -> None:
    given, expected, notice = case
    read = CodexRateLimit.read(json_codec.decode(given))
    assert _read_result(read) == expected
    assert (read.notice() if isinstance(read, CodexRateLimit) else None) == notice


@pytest.mark.parametrize("case", UNITS["codexFailure"], ids=lambda _: "")
def test_reads_a_codex_turn_failure_as_the_reference(case: list[Any]) -> None:
    given, expected = case
    failure = TurnFailure.from_codex(json_codec.decode(given))
    assert json_codec.encode(None if failure is None else failure.to_json()) == expected


@pytest.mark.parametrize("case", UNITS["text"], ids=lambda _: "")
def test_strips_terminal_control_sequences_as_the_reference(case: list[Any]) -> None:
    given, expected = case
    text, changed = strip_ansi_control_sequences(json_codec.decode(given))
    assert json_codec.encode({"text": text, "changed": changed}) == expected


@pytest.mark.parametrize("case", UNITS["sessionId"], ids=lambda _: "")
def test_accepts_a_cli_session_id_exactly_when_the_reference_does(case: list[Any]) -> None:
    given, expected = case
    assert is_valid_cli_session_id(json_codec.decode(given)) is expected
