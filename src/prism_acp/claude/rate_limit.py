"""The rate-limit payload the Claude CLI reports, declared and narrowed.

Ported from prism-acp-php 0.2.0 ``ClaudeRateLimit`` (itself from prism-acp-ts src/claude/rate-limit.ts). A renamed
field must be LOUD: a gauge built from a payload this cannot read is absent and explained, never zero and plausible.

- ``status`` is open: every captured frame says "allowed", so test ``!= "allowed"``.
- The provider sends SECONDS in ``resetsAt``; ``resets_at_ms`` is converted here, exactly once, with no unit sniffing.
- One malformed window refuses the whole payload, so a bad ``five_hour`` never quietly shows ``seven_day`` instead.
- ``raw`` carries the provider's object verbatim, so a field the provider adds is never dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .. import _js

#: A reset past JavaScript's last date (8.64e15 ms) is refused like any other malformed field (G-97).
_REPRESENTABLE = "valid epoch seconds representable as a JavaScript date"
_POSITIVE = "finite number > 0 (epoch seconds)"
_SMALLEST = 5e-324


def _ms(seconds: float) -> int | float:
    """Seconds to milliseconds, as JavaScript multiplies doubles."""
    if isinstance(seconds, int) and abs(seconds) > _js.MAX_SAFE_INTEGER:
        return float(seconds) * 1000
    return seconds * 1000


def _representable(seconds: float) -> bool:
    return _ms(seconds) <= 8.64e15


def _refuse(path: str, expected: str, got: Any, absent: bool) -> str:
    return f"rate_limit: {path} expected {expected}, got " + _js.describe(got, absent)


@dataclass(frozen=True)
class ClaudeRateLimit:
    status: str
    resets_at_ms: int | float
    rate_limit_type: str
    overage_status: str | None
    overage_disabled_reason: str | None
    is_using_overage: bool | None
    #: name -> {"utilization": n, "resetsAtMs": n}, in the provider's order.
    windows: dict[str, dict[str, int | float]]
    raw: dict[str, Any]

    @staticmethod
    def parse(value: Any) -> ClaudeRateLimit | None:
        read = ClaudeRateLimit.read(value)
        return read if isinstance(read, ClaudeRateLimit) else None

    @staticmethod
    def read(value: Any) -> ClaudeRateLimit | str:
        """The value, or WHY it was refused: the explanation is all a human gets when the provider changes shape."""
        if not isinstance(value, dict):
            return _refuse("payload", "an object", value, False)
        status = value.get("status")
        if not isinstance(status, str):
            return _refuse("status", "string", status, "status" not in value)
        kind = value.get("rateLimitType")
        if not isinstance(kind, str):
            return _refuse("rateLimitType", "string", kind, "rateLimitType" not in value)
        resets_at = value.get("resetsAt")
        if not _js.finite(resets_at, _SMALLEST):
            return _refuse("resetsAt", _POSITIVE, resets_at, "resetsAt" not in value)
        if not _representable(resets_at):
            return _refuse("resetsAt", _REPRESENTABLE, resets_at, False)
        # An absent unifiedWindows is refused, not read as "no windows": it is the only part that says what is left.
        unified = value.get("unifiedWindows")
        if not isinstance(unified, dict):
            return _refuse("unifiedWindows", "an object", unified, "unifiedWindows" not in value)
        windows: dict[str, dict[str, int | float]] = {}
        for name, window in unified.items():
            if not isinstance(window, dict):
                return _refuse(f"unifiedWindows.{name}", "an object", window, False)
            utilization = window.get("utilization")
            if not _js.finite(utilization, 0):
                return _refuse(
                    f"unifiedWindows.{name}.utilization",
                    "finite number >= 0",
                    utilization,
                    "utilization" not in window,
                )
            window_resets = window.get("resetsAt")
            if not _js.finite(window_resets, _SMALLEST):
                return _refuse(
                    f"unifiedWindows.{name}.resetsAt",
                    _POSITIVE,
                    window_resets,
                    "resetsAt" not in window,
                )
            if not _representable(window_resets):
                return _refuse(
                    f"unifiedWindows.{name}.resetsAt", _REPRESENTABLE, window_resets, False
                )
            windows[name] = {"utilization": utilization, "resetsAtMs": _ms(window_resets)}
        overage_status = value.get("overageStatus")
        overage_reason = value.get("overageDisabledReason")
        using_overage = value.get("isUsingOverage")
        return ClaudeRateLimit(
            status,
            _ms(resets_at),
            kind,
            overage_status if isinstance(overage_status, str) else None,
            overage_reason if isinstance(overage_reason, str) else None,
            using_overage if isinstance(using_overage, bool) else None,
            windows,
            value,
        )

    def binding(self) -> dict[str, int | float] | None:
        """The binding window, when the frame reported it."""
        return self.windows.get(self.rate_limit_type)

    def notice(self) -> str:
        """The sentence a human reads, carrying the two numbers they would otherwise open a debugger to see."""
        binding = self.binding()
        resets_at_ms = binding["resetsAtMs"] if binding is not None else self.resets_at_ms
        used = (
            ""
            if binding is None
            else " at "
            + _js.number_to_string(_js.js_round(binding["utilization"] * 100))
            + "% used"
        )
        return (
            f"Rate limit: {self.rate_limit_type} window{used}, resets "
            + _js.iso_string(resets_at_ms)
            + "."
        )

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "resetsAtMs": self.resets_at_ms,
            "rateLimitType": self.rate_limit_type,
        }
        if self.overage_status is not None:
            out["overageStatus"] = self.overage_status
        if self.overage_disabled_reason is not None:
            out["overageDisabledReason"] = self.overage_disabled_reason
        if self.is_using_overage is not None:
            out["isUsingOverage"] = self.is_using_overage
        out["windows"] = {name: dict(window) for name, window in self.windows.items()}
        out["raw"] = self.raw
        return out
