"""What a driver reports, and the values that cross between a driver and the agent surface.

Ported from prism-acp-ts's ``DriverEvents``, ``TurnOutcome`` and ``PermissionOutcome``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from ..turn_failure import TurnFailure

#: ACP's five stop reasons. No sixth, and no "unknown".
STOP_REASONS = ("end_turn", "max_tokens", "max_turn_requests", "refusal", "cancelled")


@dataclass(frozen=True)
class TurnOutcome:
    """How a turn ended."""

    #: One of STOP_REASONS; None when the turn did not finish cleanly, which session/prompt answers as an error.
    stop_reason: str | None
    is_error: bool
    #: The provider's own reason string, kept even when it maps to nothing.
    raw: str | None
    #: Why a failed turn failed, when the provider said. None on a turn that completed.
    failure: TurnFailure | None = None

    def with_failure(self, failure: TurnFailure) -> TurnOutcome:
        return replace(self, failure=failure)


@dataclass(frozen=True)
class PermissionOutcome:
    """The client's answer to a permission request.

    ``reason`` is what the agent is told about the answer instead of the default text: for a decision that is not
    the person's. It never changes the decision. An empty string counts as absent.
    """

    #: ``selected`` or ``cancelled``
    outcome: str
    option_id: str | None
    reason: str | None

    @staticmethod
    def selected(option_id: str, reason: str | None = None) -> PermissionOutcome:
        return PermissionOutcome("selected", option_id, reason or None)

    @staticmethod
    def cancelled(reason: str | None = None) -> PermissionOutcome:
        return PermissionOutcome("cancelled", None, reason or None)

    def allows_once(self) -> bool:
        """Only an explicit "allow once" allows."""
        return self.outcome == "selected" and self.option_id == "allow_once"


@dataclass(frozen=True)
class DriverEvents:
    """What a driver reports, as callbacks.

    - ``on_update``: one ACP ``session/update`` payload.
    - ``on_request_permission``: a tool call waits for a person; returns an awaitable of the client's choice.
      Anything but an explicit choice the driver offered denies, and so does a value that is not a
      :class:`PermissionOutcome` at all: a driver checks what it got.
    - ``on_turn_end``: one turn finished. Separate from ``on_exit``: the agent stays alive across turns.
    - ``on_protocol_error``: a problem; ``recoverable`` True means ONE thing was lost and the session goes on, None
      makes no such claim.
    - ``on_stderr``: a line the agent wrote to stderr; the clearest explanation of an auth or billing problem arrives
      there and nowhere else.
    - ``on_exit``: the agent's process ended, with its code (or None) and a signal name (or None).
    """

    on_update: Callable[[dict[str, Any]], None] | None = None
    on_request_permission: Callable[[dict[str, Any]], Awaitable[Any]] | None = None
    on_turn_end: Callable[[TurnOutcome], None] | None = None
    on_protocol_error: Callable[[str, bool | None], None] | None = None
    on_stderr: Callable[[str], None] | None = None
    on_exit: Callable[[int | None, str | None], None] | None = None
