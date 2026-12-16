"""``allowedTools`` / ``disallowedTools`` rules, refused before launch when malformed.

Ported from prism-acp-php 0.2.0 ``ClaudeToolRuleError`` (prism-acp-ts 0.41.2). Each rule is its own argv value after
one flag (G-305): no delimiter is added, so a comma or space inside a rule cannot split it, and a rule shaped like an
option is refused rather than handed to the CLI as one.
"""

from __future__ import annotations

import re
from typing import Any

#: JavaScript's ``String#trim`` / ``\\s`` set, so every port refuses alike.
_JS_SPACE = "\t\n\x0b\x0c\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_OPTION_OR_EMPTY = re.compile("[" + _JS_SPACE + "]*(?:-|\\Z)")
_CONTROL = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_SURROGATE = re.compile("[\ud800-\udfff]")


class ClaudeToolRuleError(ValueError):
    CODE = "invalid_claude_tool_rule"

    def __init__(self, field: str, index: int | None) -> None:
        self.field = field
        self.index = index
        self.code = self.CODE
        # The rule itself is never echoed: it is host input that may be option-shaped or carry control characters.
        super().__init__(
            field
            + ("" if index is None else f"[{index}]")
            + " must contain non-empty permission rules without option prefixes, control characters or"
            " malformed Unicode"
        )


def rules(value: Any, field: str) -> list[str]:
    """The rules as separate argv values, in caller order; ``field`` is ``allowedTools`` or ``disallowedTools``.

    Refuses a non-list, a non-string, an empty or whitespace rule, a rule whose first non-space character is ``-``,
    C0/DEL/C1 controls, U+2028/U+2029, and a lone surrogate (malformed Unicode).
    """
    if not isinstance(value, (list, tuple)):
        raise ClaudeToolRuleError(field, None)
    out: list[str] = []
    for index, rule in enumerate(value):
        if (
            not isinstance(rule, str)
            or _SURROGATE.search(rule) is not None
            or _OPTION_OR_EMPTY.match(rule) is not None
            or _CONTROL.search(rule) is not None
        ):
            raise ClaudeToolRuleError(field, index)
        out.append(rule)
    return out
