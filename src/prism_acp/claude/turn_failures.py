"""One Claude turn's failure, read from the frames as they pass. Ported from prism-acp-php 0.2.0 ``ClaudeTurnFailures``.

Fed every frame the driver accepts; :meth:`ClaudeTurnFailures.take` at the turn's ``result`` returns the failure (if
any) and starts the next turn clean.
"""

from __future__ import annotations

from typing import Any

from ..turn_failure import CLAUDE_KINDS, TurnFailure
from .rate_limit import ClaudeRateLimit


class ClaudeTurnFailures:
    def __init__(self) -> None:
        self._reason: str | None = None
        self._resets_at_ms: int | float | None = None

    def observe(self, frame: Any) -> None:
        if not isinstance(frame, dict):
            return
        kind = frame.get("type")
        error = frame.get("error")
        # The main thread's error only: a subagent's failure is reported inside its own tool result.
        if (
            kind == "assistant"
            and isinstance(error, str)
            and frame.get("parent_tool_use_id") is None
        ):
            self._reason = error
        # A breached window's reset: the only reset this failure may report. An `allowed` event is not a breach.
        if kind == "rate_limit_event":
            info = frame.get("rate_limit_info")
            read = ClaudeRateLimit.read(frame if info is None else info)
            if isinstance(read, ClaudeRateLimit) and read.status != "allowed":
                binding = read.binding()
                self._resets_at_ms = (
                    binding["resetsAtMs"] if binding is not None else read.resets_at_ms
                )

    def take(self) -> TurnFailure | None:
        """The turn's failure, or None; clears for the next turn either way."""
        reason, resets_at_ms = self._reason, self._resets_at_ms
        self._reason = None
        self._resets_at_ms = None
        if reason is None:
            return None
        kind = CLAUDE_KINDS.get(reason, "other")
        return TurnFailure(reason, kind, resets_at_ms if kind == "rate_limit" else None)
