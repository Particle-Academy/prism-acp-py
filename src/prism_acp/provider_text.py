"""Untrusted provider text, made safe to show. Ported from prism-acp-ts's ``boundProviderText`` (``src/text.ts``).

Hidden and control characters are marked VISIBLE as ``<U+XXXX>``, not removed, so a reader can see that something was
there and nothing invisible reorders or hides the text around it. The result is then bounded to a number of UTF-16
code units, the unit the reference counts in, with :data:`TRUNCATED` appended when it was cut. The cut never splits a
character or a ``<U+XXXX>`` mark. Work and memory are proportional to the bound, never to the size of the text.
"""

from __future__ import annotations

from . import _js
from .hidden_characters import PROVIDER

#: The most UTF-16 code units one piece of provider text keeps, after marking, before TRUNCATED.
MAX = 2048

#: Appended to provider text cut at MAX.
TRUNCATED = "\u2026[truncated]"


def bound(value: str, maximum: int = MAX) -> str:
    # Marking never shortens a character, so only the first maximum + 1 characters can reach the result.
    value = value[: max(maximum, 0) + 1]
    marked = PROVIDER.sub(lambda m: f"<U+{ord(m.group(0)):04X}>", value)
    if _js.length(marked) <= maximum:
        return marked
    cut = _js.slice_units(marked, maximum)
    if cut and 0xD800 <= ord(cut[-1]) <= 0xDBFF:
        # Never a split character: the high half of a pair the bound cut through is left out whole.
        cut = cut[:-1]
    mark = cut.rfind("<U+")
    if mark != -1 and ">" not in cut[mark:]:
        cut = cut[:mark]
    return cut + TRUNCATED
