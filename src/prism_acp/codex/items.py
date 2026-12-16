"""Codex thread items as ACP updates. Live items and replayed history share this mapper, including the duplicate
suppression of a message already streamed as deltas, and command output previews."""

from __future__ import annotations

from typing import Any

from .. import _js
from ..text import strip_ansi_control_sequences
from ._base import CodexDriverBase
from .payload import status, text_from_content, text_tool_content

_ABSENT: Any = object()

_FINISHED_STATUSES = (
    "completed",
    "failed",
    "declined",
    "canceled",
    "cancelled",
    "exited",
    "interrupted",
)


def _clean(text: str) -> str:
    return strip_ansi_control_sequences(text)[0]


class CodexItems(CodexDriverBase):
    def _map_item(self, item: dict[str, Any], replay: bool, completed: bool = False) -> None:
        kind = _js.string(item, "type") or "unknown"
        item_id = _js.string(item, "id")
        if item_id is None:
            item_id = _js.string(item, "itemId")
        if item_id is None:
            self._item_sequence += 1
            item_id = f"codex-{kind}-{self._item_sequence}"
        finished = completed or replay
        tool_update = "tool_call_update" if completed and not replay else "tool_call"
        if not replay:
            if completed:
                self._active_item_ids.pop(item_id, None)
                self._resume_turn_deadline_if_ready(True)
            else:
                self._active_item_ids[item_id] = True
                self._pause_turn_deadline()
        if (
            finished
            and "status" in item
            and (_js.string(item, "status") or "") not in _FINISHED_STATUSES
        ):
            self._unmapped("completed Codex item had an unknown status", item)

        if kind == "userMessage":
            if replay or completed:
                text = text_from_content(item.get("content"))
                if text != "":
                    self._emit(
                        {
                            "sessionUpdate": "user_message_chunk",
                            "content": {"type": "text", "text": text},
                        }
                    )
                else:
                    self._unmapped("Codex userMessage had no text content", item)
            return

        if kind == "agentMessage":
            text = _js.string(item, "text") or ""
            message = {
                "sessionUpdate": "agent_message_chunk",
                "messageId": item_id,
                "content": {"type": "text", "text": text},
            }
            if replay:
                if text != "":
                    self._emit(message)
                else:
                    self._unmapped("replayed agentMessage had no text", item)
            elif completed:
                had = self._message_deltas.pop(item_id, None) is not None
                if not had and text != "":
                    self._emit(message)
                elif not had:
                    self._unmapped("completed agentMessage had no text or deltas", item)
            return

        if kind == "reasoning":
            summary = item.get("summary")
            content = item.get("content")
            text = (
                "".join(text_from_content(entry) for entry in summary)
                if isinstance(summary, list)
                else ""
            )
            if text == "" and isinstance(content, list):
                text = "".join(text_from_content(entry) for entry in content)
            thought = {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": text},
            }
            if replay:
                if text != "":
                    self._emit(thought)
                else:
                    self._unmapped("replayed reasoning item had no summary", item)
            elif completed:
                had = self._reasoning_deltas.pop(item_id, None) is not None
                if not had and text != "":
                    self._emit(thought)
                elif not had:
                    self._unmapped("completed reasoning item had no summary or deltas", item)
            return

        if kind in ("commandExecution", "execCommand"):
            self._map_command(item, item_id, replay, finished, tool_update)
            return

        if kind in ("fileChange", "patchApply"):
            if not finished:
                self._items[item_id] = item
            changes = item.get("changes")
            if changes is None:
                changes = item.get("fileChanges")
            if changes is None:
                changes = item.get("patch", _ABSENT)
            if changes is _ABSENT:
                self._unmapped("Codex file-change item omitted changes", item)
            update: dict[str, Any] = {
                "sessionUpdate": tool_update,
                "toolCallId": item_id,
                "title": "Apply file changes",
                "kind": "edit",
                "status": status(item.get("status")) if finished else "in_progress",
            }
            if changes is not _ABSENT:
                update["rawInput"] = changes
            self._emit(update)
            if completed:
                self._items.pop(item_id, None)
            return

        if kind in ("mcpToolCall", "dynamicToolCall"):
            self._map_tool_call(item, item_id, kind, finished, tool_update)
            return

        if kind == "contextCompaction":
            self._emit(
                {
                    "sessionUpdate": "compaction_update",
                    "status": "completed" if finished else "in_progress",
                }
            )
            return

        self._unmapped("unmapped Codex item: " + kind, item)

    def _map_command(
        self, item: dict[str, Any], item_id: str, replay: bool, finished: bool, tool_update: str
    ) -> None:
        command = _js.string(item, "command") or ""
        output = _js.string(item, "aggregatedOutput")
        if output is None and not replay:
            held = self._command_outputs.get(item_id)
            output = None if held is None else held[0]
        if finished and not replay:
            self._clear_command_output(item_id)
        raw_input: dict[str, Any] = {} if command == "" else {"command": command}
        if "cwd" in item:
            raw_input["cwd"] = item["cwd"]
        update: dict[str, Any] = {
            "sessionUpdate": tool_update,
            "toolCallId": item_id,
            "title": "Run command" if command == "" else _clean(command),
            "kind": "execute",
            "status": status(item.get("status"), item.get("exitCode"))
            if finished
            else "in_progress",
            "rawInput": raw_input,
        }
        if finished:
            raw: dict[str, Any] = {}
            if output is not None:
                raw["output"] = output
            for key in ("exitCode", "durationMs"):
                if key in item:
                    raw[key] = item[key]
            update["rawOutput"] = raw
        if finished and output is not None:
            update["content"] = text_tool_content(output)
        self._emit(update)

    def _map_tool_call(
        self, item: dict[str, Any], item_id: str, kind: str, finished: bool, tool_update: str
    ) -> None:
        output: Any
        content: Any
        if kind == "mcpToolCall":
            output = item.get("result")
            if output is None:
                output = item.get("error", _ABSENT)
            content = _js.get(item.get("result"), "content")
        else:
            output = {"contentItems": item.get("contentItems"), "success": item.get("success")}
            content = item.get("contentItems")
        text: list[dict[str, Any]] = []
        if isinstance(content, list):
            for entry in content:
                entry_type = _js.get(entry, "type")
                entry_text = _js.get(entry, "text")
                if (
                    entry_type == "text"
                    or (kind == "dynamicToolCall" and entry_type == "inputText")
                ) and isinstance(entry_text, str):
                    text.extend(text_tool_content(entry_text))
        error = _js.string(item.get("error"), "message")
        if error is not None:
            text.extend(text_tool_content(error))
        title = _js.string(item, "tool")
        if title is None:
            title = _js.string(item, "name")
        failed = item.get("success") is False or item.get("error") is not None
        update: dict[str, Any] = {
            "sessionUpdate": tool_update,
            "toolCallId": item_id,
            "title": _clean(title if title is not None else "Tool call"),
            "status": ("failed" if failed else status(item.get("status")))
            if finished
            else "in_progress",
        }
        if "arguments" in item:
            update["rawInput"] = item["arguments"]
        if finished and output is not _ABSENT:
            update["rawOutput"] = output
        if finished and text:
            update["content"] = text
        self._emit(update)

    def _clear_command_output(self, item_id: str) -> None:
        timer = self._command_output_timers.pop(item_id, None)
        if timer is not None:
            timer.cancel()
        self._command_outputs.pop(item_id, None)

    def _clear_command_outputs(self) -> None:
        for timer in self._command_output_timers.values():
            timer.cancel()
        self._command_output_timers = {}
        self._command_outputs = {}
