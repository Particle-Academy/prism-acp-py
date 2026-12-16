"""Codex's percentage-based rate limit, read from an allow-list of fields.

Identifiers and unknown fields never pass through. ``resetsAtMs`` is converted from Codex's epoch SECONDS. Ported
from prism-acp-ts ``src/codex/rate-limit.ts`` through the PHP port's ``CodexRateLimit``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from .. import _js

_ABSENT: Any = object()
_DECIMAL = re.compile(r"[0-9]+(?:\.[0-9]+)?\Z", re.ASCII)
_MAX_DATE_MS = 8.64e15


@dataclass(frozen=True)
class CodexRateLimit:
    ordinary_usage_allowed: bool | None
    plan_type: str | None
    primary: dict[str, Any] | None
    secondary: dict[str, Any] | None
    credits: dict[str, Any] | None
    #: bool, None, or absent when the payload did not carry it
    spend_control_reached: Any
    #: str, None, or absent when the payload did not carry it
    rate_limit_reached_type: Any
    available_reset_credits: int | float | None

    @staticmethod
    def parse(value: Any) -> CodexRateLimit | None:
        read = CodexRateLimit.read(value)
        return read if isinstance(read, CodexRateLimit) else None

    @staticmethod
    def read(value: Any) -> CodexRateLimit | str:
        """The rate limit, or the refusal text naming the first field that failed (never its value)."""
        if not isinstance(value, dict):
            return _refuse("payload", "an object", value, False)
        outer = value
        inner = value.get("rateLimits")
        rates: dict[str, Any] = inner if isinstance(inner, dict) else value

        ordinary = outer.get("ordinaryUsageAllowed")
        if ordinary is None:
            ordinary = rates.get("ordinaryUsageAllowed")
        if ordinary is not None and not isinstance(ordinary, bool):
            return _refuse("ordinaryUsageAllowed", "boolean or null", ordinary, False)

        primary = _window(rates, "primary")
        if isinstance(primary, str):
            return primary
        secondary = _window(rates, "secondary")
        if isinstance(secondary, str):
            return secondary

        credits: dict[str, Any] | None = None
        raw_credits = rates.get("credits")
        if raw_credits is not None:
            if not isinstance(raw_credits, dict):
                return _refuse("rateLimits.credits", "an object or null", raw_credits, False)
            has_credits = raw_credits.get("hasCredits")
            if not isinstance(has_credits, bool):
                return _refuse(
                    "rateLimits.credits.hasCredits",
                    "boolean",
                    has_credits,
                    "hasCredits" not in raw_credits,
                )
            unlimited = raw_credits.get("unlimited")
            if not isinstance(unlimited, bool):
                return _refuse(
                    "rateLimits.credits.unlimited",
                    "boolean",
                    unlimited,
                    "unlimited" not in raw_credits,
                )
            balance = raw_credits.get("balance")
            # Codex's current CreditsSnapshot uses decimal strings. Whitespace, exponents, signs, booleans, infinity
            # and trailing junk never become valid credits.
            numeric = (
                float(balance)
                if isinstance(balance, str) and _DECIMAL.match(balance) is not None
                else balance
            )
            if numeric is not None and not _js.finite(numeric, 0):
                return _refuse(
                    "rateLimits.credits.balance",
                    "finite non-negative decimal string, number or null",
                    balance,
                    False,
                )
            credits = {"hasCredits": has_credits, "unlimited": unlimited, "balance": numeric}

        plan_type = rates.get("planType")
        if "planType" in rates and not isinstance(plan_type, str):
            return _refuse("rateLimits.planType", "string", plan_type, False)

        spend = rates.get("spendControlReached", _ABSENT)
        if spend is not _ABSENT and spend is not None and not isinstance(spend, bool):
            return _refuse("rateLimits.spendControlReached", "boolean or null", spend, False)
        reached = rates.get("rateLimitReachedType", _ABSENT)
        if reached is not _ABSENT and reached is not None and not isinstance(reached, str):
            return _refuse("rateLimits.rateLimitReachedType", "string or null", reached, False)

        reset_credits: int | float | None = None
        reset_object = outer.get("rateLimitResetCredits")
        if isinstance(reset_object, dict) and "availableCount" in reset_object:
            count = reset_object["availableCount"]
            if not _js.is_safe_integer(count) or count < 0:
                return _refuse("rateLimitResetCredits.availableCount", "integer >= 0", count, False)
            reset_credits = count

        return CodexRateLimit(
            ordinary,
            plan_type if isinstance(plan_type, str) else None,
            primary,
            secondary,
            credits,
            spend,
            reached,
            reset_credits,
        )

    def notice(self) -> str:
        if self.primary is None:
            return "Codex rate limit usage is unavailable."
        return (
            "Codex rate limit: "
            + _js.number_to_string(self.primary["usedPercent"])
            + "% used in "
            + _js.number_to_string(self.primary["windowDurationMins"])
            + " minutes, resets "
            + _js.iso_string(self.primary["resetsAtMs"])
            + "."
        )

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ordinaryUsageAllowed": self.ordinary_usage_allowed}
        if self.plan_type is not None:
            out["planType"] = self.plan_type
        out["primary"] = None if self.primary is None else dict(self.primary)
        out["secondary"] = None if self.secondary is None else dict(self.secondary)
        if self.credits is not None:
            out["credits"] = dict(self.credits)
        if self.spend_control_reached is not _ABSENT:
            out["spendControlReached"] = self.spend_control_reached
        if self.rate_limit_reached_type is not _ABSENT:
            out["rateLimitReachedType"] = self.rate_limit_reached_type
        if self.available_reset_credits is not None:
            out["availableResetCredits"] = self.available_reset_credits
        return out


def _window(rates: dict[str, Any], key: str) -> dict[str, Any] | str | None:
    path = f"rateLimits.{key}"
    absent = key not in rates
    value = rates.get(key)
    # An absent window is refused (JS: undefined is neither null nor an object); only an explicit null is "none".
    if value is None and not absent:
        return None
    if not isinstance(value, dict):
        return _refuse(path, "an object or null", value, absent)
    used = value.get("usedPercent")
    if not _js.finite(used, 0):
        return _refuse(
            f"{path}.usedPercent", "finite number >= 0", used, "usedPercent" not in value
        )
    minutes = value.get("windowDurationMins")
    if not _js.is_safe_integer(minutes) or minutes < 1:
        return _refuse(
            f"{path}.windowDurationMins",
            "safe integer >= 1",
            minutes,
            "windowDurationMins" not in value,
        )
    resets_at = value.get("resetsAt")
    if not _js.finite(resets_at, 5e-324):
        return _refuse(
            f"{path}.resetsAt",
            "finite number > 0 (epoch seconds)",
            resets_at,
            "resetsAt" not in value,
        )
    resets_at_ms = resets_at * 1000
    if not math.isfinite(resets_at_ms) or resets_at_ms > _MAX_DATE_MS:
        return _refuse(
            f"{path}.resetsAt",
            "valid epoch seconds representable as a JavaScript date",
            resets_at,
            False,
        )
    return {"usedPercent": used, "windowDurationMins": minutes, "resetsAtMs": resets_at_ms}


def _refuse(path: str, expected: str, got: Any, absent: bool) -> str:
    return f"codex_rate_limit: {path} expected {expected}, got {_js.describe(got, absent)}"
