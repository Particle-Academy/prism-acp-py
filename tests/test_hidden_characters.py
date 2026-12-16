"""Every code point, checked against the TypeScript reference's own sets as its runtime matches them.

tests/fixtures/shared/hidden-characters.json was recorded from prism-acp-ts's source (the PHP port's fixture, byte for
byte). The Python sets are spelled out code point by code point, so a difference is a difference in the lists, never
in which Unicode version an interpreter was built with. Ported from the PHP port's HiddenCharactersTest.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from conftest import FIXTURES

from prism_acp import json_codec
from prism_acp.hidden_characters import MARKDOWN, PLAN, PROVIDER, in_markdown, in_plan_text

RECORDING: Any = json_codec.decode(
    (FIXTURES / "shared" / "hidden-characters.json").read_text(encoding="utf-8")
)


def recorded(name: str) -> set[int]:
    out: set[int] = set()
    for first, last in RECORDING["sets"][name]["ranges"]:
        out.update(range(first, last + 1))
    return out


@pytest.mark.parametrize(
    ("name", "pattern"),
    [("plan", PLAN), ("markdown", MARKDOWN), ("provider", PROVIDER)],
    ids=["plan ids and paths", "markdown content", "provider text"],
)
def test_matches_the_reference_on_every_code_point(name: str, pattern: re.Pattern[str]) -> None:
    want = recorded(name)
    differences: list[str] = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ours = pattern.search(chr(cp)) is not None
        if ours != (cp in want):
            differences.append(f"U+{cp:04X} {'Python only' if ours else 'reference only'}")
    assert differences == []


def test_was_recorded_from_the_reference_this_port_follows() -> None:
    assert RECORDING["reference"] == "@particle-academy/prism-acp 0.48.0"
    assert "\\p{Cf}" in RECORDING["sets"]["plan"]["pattern"]


@pytest.mark.parametrize(
    "text",
    ["a" + chr(0xD800), "a" + chr(0xDFFF), chr(0xDC00), chr(0xD83D)],
    ids=["d800", "dfff", "dc00", "d83d"],
)
def test_treats_a_lone_surrogate_as_hidden(text: str) -> None:
    # The Python equivalent of the PHP rows on invalid UTF-8: a str cannot hold those bytes, but it can hold the lone
    # surrogate the reference refuses.
    assert in_plan_text(text)
    assert in_markdown(text)
    assert PROVIDER.search(text) is not None


def test_a_well_formed_astral_character_is_not_a_surrogate() -> None:
    assert not in_plan_text("\U0001f600")
    assert not in_markdown("\U0001f600")


def test_refuses_a_carriage_return_in_markdown_only_when_no_line_feed_follows_it() -> None:
    assert not in_markdown("a\r\nb")
    assert in_markdown("a\rb")
    assert in_markdown("a\r")
    assert in_markdown("a\r\r\n")
    assert in_plan_text("a\r\nb")
