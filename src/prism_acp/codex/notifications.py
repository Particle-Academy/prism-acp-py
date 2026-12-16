"""The Codex driver's inbound dispatch: server requests, notifications, and replies to its own requests.

A frame for another thread or another turn is reported and refused, never mapped: it is not this session's.
"""

from __future__ import annotations

from typing import Any

from .. import _js, json_codec, meta
from ..agent.events import TurnOutcome
from ..plan import PRIORITY
from ..session_id import is_valid_cli_session_id
from ..text import strip_ansi_control_sequences
from ..turn_failure import TurnFailure
from ._base import APPROVAL_METHODS, KNOWN_NOTIFICATIONS, CodexDriverBase
from .payload import describe, public_update, tail, text_tool_content
from .rate_limit import CodexRateLimit

#: How much of one command's output a live preview keeps, in UTF-16 units.
COMMAND_PREVIEW_UNITS = 1_000_000
#: How long command output gathers before one preview update is sent.
COMMAND_PREVIEW_SECONDS = 0.2
_CANCELLED = ("interrupted", "canceled", "cancelled")


class CodexNotifications(CodexDriverBase):
    def _receive(self, raw: Any) -> None:
        if self._closed:
            return
        frame = raw
        if isinstance(raw, str):
            try:
                frame = json_codec.decode(raw)
            except Exception:  # noqa: BLE001  (malformed provider text is reported by its length only)
                description = f"string({_js.length(raw)})"
                self._unmapped(
                    "malformed Codex JSON frame: " + description,
                    {"type": "malformed_json", "description": description},
                )
                return
        if not isinstance(frame, dict):
            self._unmapped("Codex frame was not an object", {"description": describe(frame)})
            return
        method = _js.string(frame, "method")
        params = frame.get("params")
        thread_id = _js.string(params, "threadId")
        thread = _js.get(params, "thread")
        if (
            thread_id is None
            and method == "thread/started"
            and is_valid_cli_session_id(_js.get(thread, "id"))
        ):
            thread_id = _js.string(thread, "id")
        frame_id = frame.get("id")
        has_id = isinstance(frame_id, str) or _js.is_number(frame_id)
        if (
            method is not None
            and thread_id is not None
            and self._thread_id is not None
            and thread_id != self._thread_id
        ):
            self._unmapped("Codex frame belongs to another thread: " + method, {"method": method})
            if has_id:
                self._send_server_reply(
                    {
                        "jsonrpc": "2.0",
                        "id": frame_id,
                        "error": {"code": -32602, "message": "thread is not owned by this driver"},
                    }
                )
            return
        self._note_turn_activity(method, params)
        if method is not None and has_id:
            self._server_request(method, frame_id, params, frame)
            return
        if method is not None:
            self._handle_notification(method, params)
            return
        # A reply to one of this driver's own requests, or a frame the peer will report as uncorrelated.
        self._require_peer().receive(frame)

    def _server_request(
        self, method: str, frame_id: Any, params: Any, frame: dict[str, Any]
    ) -> None:
        turn_id = _js.string(params, "turnId")
        if self._active_turn is not None and turn_id is not None and turn_id != self._active_turn:
            self._unmapped("Codex request belongs to another turn: " + method, frame)
            self._send_server_reply(
                {
                    "jsonrpc": "2.0",
                    "id": frame_id,
                    "error": {"code": -32602, "message": "turn is not active in this driver"},
                }
            )
            return
        if method in APPROVAL_METHODS:
            self._handle_approval(frame_id, method, params)
        elif method == "mcpServer/elicitation/request":
            server = _js.string(params, "serverName")
            server = "an MCP server" if server is None else server
            message = _js.string(params, "message") or ""
            mode = _js.string(params, "mode")
            mode = "unknown" if mode is None else mode
            quoted = json_codec.encode(server)
            self._problem(
                f"Codex asked {quoted} for an answer this driver cannot give ({mode}): "
                f"{strip_ansi_control_sequences(message)[0]}. Declined. "
                f"Set mcpToolApproval for {quoted} to let its tools run without asking.",
                True,
            )
            self._send_server_reply(
                {"jsonrpc": "2.0", "id": frame_id, "result": {"action": "decline"}}
            )
        else:
            self._unmapped("unhandled Codex server request: " + method, frame)
            self._send_server_reply(
                {
                    "jsonrpc": "2.0",
                    "id": frame_id,
                    "error": {"code": -32601, "message": "method not supported: " + method},
                }
            )

    def _handle_notification(self, method: str, params: Any) -> None:
        obj: dict[str, Any] = params if isinstance(params, dict) else {}
        turn_id = _js.string(obj, "turnId")
        if turn_id is None:
            turn_id = _js.string(obj.get("turn"), "id")
        if self._active_turn is not None and turn_id is not None and turn_id != self._active_turn:
            self._unmapped(
                "Codex notification belongs to another turn: " + method,
                {"method": method, "params": params},
            )
            return
        if method not in KNOWN_NOTIFICATIONS:
            self._unmapped(
                "unmapped Codex notification: " + method, {"method": method, "params": params}
            )
            return
        if method == "serverRequest/resolved":
            request_id = obj.get("requestId")
            if isinstance(request_id, str) or _js.is_number(request_id):
                key = (
                    request_id if isinstance(request_id, str) else _js.number_to_string(request_id)
                )
                pending = self._pending_approvals.get(key)
                if pending is not None:
                    pending.resolved()
            else:
                self._unmapped("serverRequest/resolved omitted requestId", obj)
        elif method == "item/commandExecution/outputDelta":
            self._output_delta(obj)
        elif method == "model/rerouted":
            model = _js.string(obj, "toModel")
            if model is None or model == "":
                self._unmapped("model/rerouted omitted toModel", obj)
            else:
                self._report_model(model)
        elif method == "thread/started":
            thread = obj.get("thread")
            if isinstance(thread, dict) and "id" in thread:
                self._set_thread_id(thread["id"])
            else:
                self._unmapped("thread/started omitted thread.id", obj)
        elif method == "thread/status/changed":
            flags = _js.get(obj.get("status"), "activeFlags")
            if isinstance(flags, list) and any(
                flag == "waitingOnApproval" and isinstance(flag, str) for flag in flags
            ):
                self._emit(
                    {
                        "sessionUpdate": "notice",
                        "notice": {"level": "info", "message": "Codex is waiting for permission."},
                    }
                )
            self._unmapped("thread/status/changed has no other ACP mapping", obj)
        elif method == "turn/started":
            started = _js.string(obj.get("turn"), "id")
            if started is not None:
                self._active_turn = started
                self._turn_in_flight = True
                self._send_pending_cancel(started)
            else:
                self._unmapped("turn/started omitted turn.id", obj)
        elif method == "turn/completed":
            self._turn_completed(obj)
        elif method in ("item/started", "item/completed"):
            item = obj.get("item")
            self._map_item(
                item if isinstance(item, dict) else {}, False, method == "item/completed"
            )
        elif method in (
            "item/agentMessage/delta",
            "item/reasoning/summaryTextDelta",
            "item/reasoning/textDelta",
        ):
            self._delta(method, obj)
        elif method == "turn/plan/updated":
            self._emit_plan(obj.get("plan"), "plan")
        elif method == "turn/plan/delta":
            # Not forwarded (G-362). ACP's plan_update replaces a whole plan by id and goes only to a client that
            # advertised plan updates; a delta fits neither. Codex sends its plan whole, through turn/plan/updated.
            self._unmapped("turn/plan/delta is not a plan snapshot", obj)
        elif method == "thread/tokenUsage/updated":
            self._emit_usage(obj.get("tokenUsage"))
        elif method == "account/rateLimits/updated":
            self._emit_rate_limit(obj.get("rateLimits"))
        elif method in ("contextCompacted", "thread/compaction/started"):
            self._emit(public_update("compaction_update", obj))
        else:
            self._emit(public_update("subagent_update", obj))

    def _turn_completed(self, obj: dict[str, Any]) -> None:
        turn = obj.get("turn")
        turn_id = _js.string(turn, "id")
        if turn_id is None:
            turn_id = self._active_turn
        turn_status = _js.string(turn, "status")
        turn_status = "failed" if turn_status is None else turn_status
        if not _js.has(turn, "status"):
            self._unmapped("turn/completed omitted status", obj)
        elif turn_status not in ("completed", *_CANCELLED, "failed"):
            self._unmapped("turn/completed had an unknown status", obj)
        if turn_id is None:
            self._unmapped("turn/completed did not contain a turn id", obj)
            return
        if turn_status == "completed":
            outcome = TurnOutcome("end_turn", False, turn_status)
        elif turn_status in _CANCELLED:
            outcome = TurnOutcome("cancelled", False, turn_status)
        else:
            outcome = TurnOutcome(
                None, True, turn_status, TurnFailure.from_codex(_js.get(turn, "error"))
            )
        self._finish_turn(outcome, turn_id)

    def _output_delta(self, obj: dict[str, Any]) -> None:
        item_id = _js.string(obj, "itemId")
        delta = obj.get("delta")
        if item_id is None or not isinstance(delta, str):
            self._unmapped("command output delta omitted itemId or string delta", obj)
            return
        previous = self._command_outputs.get(item_id)
        combined = ("" if previous is None else previous[0]) + delta
        truncated = _js.length(combined) > COMMAND_PREVIEW_UNITS
        was_truncated = previous is not None and previous[1]
        self._command_outputs[item_id] = (
            tail(combined, COMMAND_PREVIEW_UNITS),
            truncated or was_truncated,
        )
        if truncated and not was_truncated:
            self._unmapped(
                f"command output preview truncated to the last {COMMAND_PREVIEW_UNITS} characters",
                {"itemId": item_id},
            )
        if item_id not in self._command_output_timers:

            def flush() -> None:
                self._command_output_timers.pop(item_id, None)
                output = self._command_outputs.get(item_id)
                if output is not None:
                    self._emit(
                        {
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": item_id,
                            "content": text_tool_content(output[0]),
                        }
                    )

            self._command_output_timers[item_id] = self._require_loop().call_later(
                COMMAND_PREVIEW_SECONDS, flush
            )

    def _delta(self, method: str, obj: dict[str, Any]) -> None:
        message = method == "item/agentMessage/delta"
        item_id = _js.string(obj, "itemId")
        if item_id is not None:
            if message:
                self._message_deltas[item_id] = True
            else:
                self._reasoning_deltas[item_id] = True
            self._active_item_ids[item_id] = True
            self._pause_turn_deadline()
        else:
            self._unmapped(method + " omitted itemId", obj)
        delta = obj.get("delta")
        if not isinstance(delta, str):
            self._unmapped(method + " omitted string delta", obj)
            return
        update: dict[str, Any] = {
            "sessionUpdate": "agent_message_chunk" if message else "agent_thought_chunk"
        }
        if message and item_id is not None:
            update["messageId"] = item_id
        update["content"] = {"type": "text", "text": delta}
        self._emit(update)

    def _emit_rate_limit(self, value: Any) -> None:
        read = CodexRateLimit.read(value)
        if isinstance(read, str):
            self._unmapped(read, {"method": "account/rateLimits"})
            return
        level = "warning" if read.ordinary_usage_allowed is False else "info"
        self._emit(
            meta.with_meta(
                {"sessionUpdate": "notice", "notice": {"level": level, "message": read.notice()}},
                {meta.RATE_LIMIT: read.to_json()},
            )
        )

    def _emit_usage(self, value: Any) -> None:
        prefix = "thread/tokenUsage/updated "
        total = _js.get(value, "total")
        if not isinstance(total, dict):
            self._unmapped(prefix + "omitted total", value)
            return
        counts: dict[str, Any] = {}
        for field in ("inputTokens", "outputTokens"):
            count = total.get(field)
            if not _js.is_safe_integer(count) or count < 0:
                self._unmapped(f"{prefix}total.{field} expected a non-negative integer", value)
                return
            counts[field] = count
        if counts["inputTokens"] + counts["outputTokens"] > _js.MAX_SAFE_INTEGER:
            self._unmapped(prefix + "total token sum exceeds a safe integer", value)
            return
        for field in ("cachedInputTokens", "reasoningOutputTokens"):
            count = total.get(field)
            if count is not None and (not _js.is_safe_integer(count) or count < 0):
                self._unmapped(
                    f"{prefix}total.{field} expected a non-negative integer or null", value
                )
                return
            counts[field] = count
        window = _js.get(value, "modelContextWindow")
        if not _js.is_safe_integer(window) or window <= 0:
            self._unmapped(prefix + "modelContextWindow expected a positive safe integer", value)
            return
        used = _js.get(_js.get(value, "last"), "totalTokens")
        if not _js.is_safe_integer(used) or used < 0:
            self._unmapped(prefix + "last.totalTokens expected a non-negative integer", value)
            return
        self._emit(
            {
                "sessionUpdate": "usage_update",
                "used": used,
                "size": window,
                "_meta": {meta.USAGE: {"scope": "thread", **counts}, **counts},
            }
        )

    def _emit_plan(self, value: Any, session_update: str) -> None:
        if not isinstance(value, list):
            self._unmapped("turn/plan/updated omitted plan array", value)
            return
        entries: list[dict[str, Any]] = []
        for index, entry in enumerate(value):
            entry_status = _js.string(entry, "status")
            if entry_status not in ("completed", "inProgress", "pending"):
                self._unmapped("turn/plan/updated entry had an unknown status", entry)
            content = _js.string(entry, "step")
            if content is None:
                content = _js.string(entry, "title")
            # priority is required by ACP (G-362): a client built from the schema drops an entry without one.
            entries.append(
                {
                    "content": f"Step {index + 1}" if content is None else content,
                    "priority": PRIORITY,
                    "status": "completed"
                    if entry_status == "completed"
                    else ("in_progress" if entry_status == "inProgress" else "pending"),
                }
            )
        self._emit({"sessionUpdate": session_update, "entries": entries})
