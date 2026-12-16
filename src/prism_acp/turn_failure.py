"""Why a turn failed, when the provider said.

Carried on a TurnOutcome and on the error a failed ``session/prompt`` answers with
(``_meta["particle.academy/turn_failure"]``). A client holding a turn "until the limit resets" needs to know the turn
failed ON the limit, not infer it from a rate-limit event that happened to arrive in the same turn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from . import _js, provider_text

#: Claude Code's assistant ``error`` values (claude-code 2.1.301). An unknown value is ``other``, never dropped.
CLAUDE_KINDS = {
    "rate_limit": "rate_limit",
    "overloaded": "overloaded",
    "authentication_failed": "auth",
    "oauth_org_not_allowed": "auth",
    "cloud_credential_error": "auth",
    "billing_error": "billing",
    "account_on_hold": "billing",
    "verification_required": "billing",
}

#: Codex's ``codexErrorInfo`` values (codex-cli 0.156.1). A usage limit is a quota window, held like a rate limit.
CODEX_KINDS = {
    "usageLimitExceeded": "rate_limit",
    "rateLimitExceeded": "rate_limit",
    "serverOverloaded": "overloaded",
    "unauthorized": "auth",
}

#: The five kinds a client acts on. A failure constructed with any other is sent as ``other``.
KINDS = ("rate_limit", "overloaded", "auth", "billing", "other")

#: The last instant a JavaScript Date can hold, in epoch milliseconds.
MAX_DATE_MS = 8_640_000_000_000_000

#: Provider text's bound plus its marker, so bounded text is unchanged.
_WIRE_TEXT_MAX = provider_text.MAX + 12


@dataclass(frozen=True)
class TurnFailure:
    #: The provider's own reason, verbatim.
    reason: str
    #: ``rate_limit`` | ``overloaded`` | ``auth`` | ``billing`` | ``other``
    kind: str
    #: When the limit resets, in epoch milliseconds, ONLY when a rate-limit event in the same turn said so.
    resets_at_ms: int | float | None = None

    @staticmethod
    def from_codex(error: Any) -> TurnFailure | None:
        """A failed Codex turn's ``error`` (TurnError), as a failure; None when it names no reason."""
        if not isinstance(error, dict):
            return None
        info = error.get("codexErrorInfo")
        reason: str | None = None
        if isinstance(info, str):
            reason = info
        elif isinstance(info, dict):
            keys = list(info.keys())
            reason = keys[0] if keys else None
        if not reason:
            return None
        return TurnFailure(reason, CODEX_KINDS.get(reason, "other"))

    def wire(self) -> dict[str, Any] | None:
        """This failure as the wire carries it, or None when it names no reason."""
        return None if self.reason == "" else self.to_json()

    def to_json(self) -> dict[str, Any]:
        """The wire form, rebuilt from the documented fields and nothing else, each checked: the reason marked and
        bounded as provider text, the kind one of KINDS, and the reset only when it is a date JavaScript can hold,
        rounded up to a whole millisecond."""
        out: dict[str, Any] = {
            "reason": provider_text.bound(self.reason, _WIRE_TEXT_MAX),
            "kind": self.kind if self.kind in KINDS else "other",
        }
        reset = self.resets_at_ms
        if _js.is_number(reset) and math.isfinite(reset) and 0 <= reset <= MAX_DATE_MS:
            out["resetsAtMs"] = reset if isinstance(reset, int) else math.ceil(reset)
        return out
