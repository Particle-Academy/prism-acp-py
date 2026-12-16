"""``provider_text.bound``, as prism-acp-ts's ``boundProviderText``: hidden and control characters marked as
``<U+XXXX>``, then bounded to a number of UTF-16 code units with TRUNCATED appended when cut. Provider text can be any
size, so the work done must follow the bound, not the input.

Ported from the PHP port's ProviderTextTest: the shortcut (only the first ``max + 1`` characters are ever marked) must
give exactly what the reference's whole-text algorithm gives.
"""

from __future__ import annotations

import random

import pytest

from prism_acp import _js
from prism_acp.hidden_characters import PROVIDER
from prism_acp.provider_text import MAX, TRUNCATED, bound


def _slice_units(value: str, units: int) -> str:
    """``string.slice(0, units)`` over UTF-16, a split pair leaving its high half, as JavaScript does."""
    data = value.encode("utf-16-le", "surrogatepass")[: units * 2]
    return data.decode("utf-16-le", "surrogatepass")


def bound_whole(value: str, maximum: int) -> str:
    """The reference's algorithm over the whole input, step for step, with no shortcut."""
    marked = PROVIDER.sub(lambda m: f"<U+{ord(m.group(0)):04X}>", value)
    if _js.length(marked) <= maximum:
        return marked
    cut = _slice_units(marked, maximum)
    mark = cut.rfind("<U+")
    if mark != -1 and ">" not in cut[mark:]:
        cut = cut[:mark]
    if cut and 0xD800 <= ord(cut[-1]) <= 0xDBFF:
        cut = cut[:-1]
    return cut + TRUNCATED


def test_bounds_very_large_text() -> None:
    text = "r\x1b" * 4_000_000
    bounded = bound(text)
    assert bounded.endswith(TRUNCATED)
    assert _js.length(bounded) <= MAX + 12
    assert "\x1b" not in bounded


PIECES = [
    "a",
    "\u00e9",
    "\U0001f600",
    "\x1b",
    "\u202e",
    "\r",
    "\n",
    "\t",
    "\ud800",
    "\udfff",
    "<U+",
    ">",
    "\U000e0041",
]


def _cases() -> list[tuple[str, int]]:
    rng = random.Random(377)
    cases: list[tuple[str, int]] = []
    for maximum in (1, 2, 7, 8, 9, 16, 33):
        for _ in range(40):
            length = rng.randint(0, 4 * maximum + 12)
            cases.append(("".join(rng.choice(PIECES) for _ in range(length)), maximum))
    cases.append(("a" * (MAX - 1) + "\U0001f600tail", MAX))
    cases.append(("a" * (MAX - 3) + "\x1btail", MAX))
    cases.append(("\U0001f600" * 3000 + "\ud800", MAX))
    return cases


@pytest.mark.parametrize(("value", "maximum"), _cases(), ids=lambda v: str(v)[:12])
def test_gives_the_same_result_as_marking_and_cutting_the_whole_text(
    value: str, maximum: int
) -> None:
    assert bound(value, maximum) == bound_whole(value, maximum)


def test_never_ends_in_a_split_character_or_a_split_mark() -> None:
    assert bound("a" * (MAX - 1) + "\U0001f600tail") == "a" * (MAX - 1) + TRUNCATED
    assert bound("a" * (MAX - 3) + "\x1btail") == "a" * (MAX - 3) + TRUNCATED


def test_leaves_short_text_with_tabs_and_line_feeds_alone() -> None:
    assert bound("tab\tand\nline") == "tab\tand\nline"
    assert bound("cr\r") == "cr<U+000D>"
