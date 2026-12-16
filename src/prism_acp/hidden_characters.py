"""The characters a client would not show, or that change what it shows, spelled out code point by code point.

Each set is written out rather than taken from ``unicodedata.category`` or ``str.isprintable``: an engine default
follows whichever Unicode version that engine was built with, so two languages can disagree without either one
changing its code. ``FORMAT`` lists every format character (``Cf``) of Unicode 17.0, the version the TypeScript
reference's runtime uses, identically to the PHP port's ``Support\\HiddenCharacters``.

A Python string can hold a lone surrogate (JSON keeps one). Text that holds one is treated as holding a hidden
character everywhere here, as the PHP port treats text that is not valid UTF-8.
"""

from __future__ import annotations

import re

FORMAT = (
    "\u00ad\u0600-\u0605\u061c\u06dd\u070f\u0890-\u0891\u08e2\u180e"
    "\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff\ufff9-\ufffb"
    "\U000110bd\U000110cd\U00013430-\U0001343f\U0001bca0-\U0001bca3\U0001d173-\U0001d17a"
    "\U000e0001\U000e0020-\U000e007f"
)
_SURROGATES = "\ud800-\udfff"
_INVISIBLE = "\ufe00-\ufe0f\U000e0100-\U000e01ef\u034f\u180b-\u180f\u2800\u115f\u1160\u3164\uffa0\u2028\u2029"

#: Not shown, or not one line: every C0 control, DEL, C1, every format character, variation selectors and more.
PLAN = re.compile("[\x00-\x1f\x7f-\x9f" + FORMAT + _INVISIBLE + _SURROGATES + "]")

#: What markdown plan content may not hold. Line breaks (LF, CRLF) and zero-width joiners are allowed.
MARKDOWN = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u206f\u2028\u2029\ufeff\ufff9-\ufffb"
    + _SURROGATES
    + "]|\r(?!\n)"
)

#: What provider text has marked: PLAN without tab and line feed, which provider text may keep.
PROVIDER = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f" + FORMAT + _INVISIBLE + _SURROGATES + "]")


def in_plan_text(value: str) -> bool:
    return PLAN.search(value) is not None


def in_markdown(value: str) -> bool:
    return MARKDOWN.search(value) is not None
