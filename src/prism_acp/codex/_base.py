"""The Codex driver's state, declared once so its three mapping mixins (items, notifications, permissions) and the
driver itself agree on it. Nothing here is public."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from ..agent.events import DriverEvents, TurnOutcome
from ..jsonrpc import JsonRpcPeer
from .options import CodexDriverOptions
from .transport import CodexTransport

APPROVAL_METHODS = (
    "item/commandExecution/requestApproval",
    "item/fileChange/requestApproval",
    "item/permissions/requestApproval",
    "applyPatchApproval",
    "execCommandApproval",
)

KNOWN_NOTIFICATIONS = (
    "model/rerouted",
    "thread/started",
    "thread/status/changed",
    "turn/started",
    "turn/completed",
    "item/started",
    "item/completed",
    "item/commandExecution/outputDelta",
    "serverRequest/resolved",
    "item/agentMessage/delta",
    "item/reasoning/summaryTextDelta",
    "item/reasoning/textDelta",
    "turn/plan/updated",
    "turn/plan/delta",
    "thread/tokenUsage/updated",
    "account/rateLimits/updated",
    "contextCompacted",
    "thread/compaction/started",
    "collabAgentSpawnBegin",
    "collabAgentSpawnEnd",
    "collabAgentMessage",
    "collabAgentToolCall",
    "collabAgentToolResult",
)


class PendingApproval:
    """One server approval request awaiting its answer: resolved natively, or cancelled by the driver."""

    __slots__ = ("cancel", "resolved")

    def __init__(self, resolved: Callable[[], None], cancel: Callable[[], None]) -> None:
        self.resolved = resolved
        self.cancel = cancel


class CodexDriverBase:
    _options: CodexDriverOptions
    _events: DriverEvents
    _loop: asyncio.AbstractEventLoop | None
    _transport: CodexTransport | None
    _peer: JsonRpcPeer | None
    _closed: bool
    _turn_in_flight: bool
    _thread_id: str | None
    _active_turn: str | None
    _items: dict[str, dict[str, Any]]
    _active_item_ids: dict[str, bool]
    _message_deltas: dict[str, bool]
    _reasoning_deltas: dict[str, bool]
    _command_outputs: dict[str, tuple[str, bool]]
    _command_output_timers: dict[str, asyncio.TimerHandle]
    _pending_approvals: dict[str, PendingApproval]
    _item_sequence: int
    _approval_sequence: int

    # Implemented by the driver.
    def _emit(self, update: dict[str, Any]) -> None:
        raise NotImplementedError

    def _unmapped(self, reason: str, frame: Any) -> None:
        raise NotImplementedError

    def _problem(self, problem: str, recoverable: bool | None) -> None:
        raise NotImplementedError

    def _send_server_reply(self, frame: dict[str, Any]) -> None:
        raise NotImplementedError

    def _require_loop(self) -> asyncio.AbstractEventLoop:
        raise NotImplementedError

    def _require_peer(self) -> JsonRpcPeer:
        raise NotImplementedError

    def _finish_turn(self, outcome: TurnOutcome, turn_id: str | None = None) -> None:
        raise NotImplementedError

    def _set_thread_id(self, value: Any) -> None:
        raise NotImplementedError

    def _report_model(self, model: str | None) -> None:
        raise NotImplementedError

    def _send_pending_cancel(self, turn_id: str) -> None:
        raise NotImplementedError

    def _note_turn_activity(self, method: str | None, value: Any) -> None:
        raise NotImplementedError

    def _pause_turn_deadline(self) -> None:
        raise NotImplementedError

    def _resume_turn_deadline_if_ready(self, reset: bool = False) -> None:
        raise NotImplementedError

    # Implemented by the mixins.
    def _map_item(self, item: dict[str, Any], replay: bool, completed: bool = False) -> None:
        raise NotImplementedError

    def _clear_command_outputs(self) -> None:
        raise NotImplementedError

    def _handle_approval(self, request_id: Any, method: str, value: Any) -> None:
        raise NotImplementedError

    def _emit_rate_limit(self, value: Any) -> None:
        raise NotImplementedError
