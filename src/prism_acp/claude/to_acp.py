"""Translate the Claude CLI's ``stream-json`` output into ACP session updates.

Ported from prism-acp-php 0.2.0 ``ClaudeToAcp`` (itself from prism-acp-ts src/claude/to-acp.ts, whose comments carry
the reasoning). Its output is byte-compared against the reference's golden corpus (``tests/fixtures/claude``).

Stateful on purpose: ``content_block_start`` names a block and its index, and the deltas that follow carry only the
index, so the mapper remembers what each index is.
"""

from __future__ import annotations

from typing import Any

from .. import _js, json_codec, meta
from ..text import strip_ansi_control_sequences
from .rate_limit import ClaudeRateLimit

#: ACP's tool kinds, from a tool NAME. An unrecognised tool gets NO kind rather than ``other``. A plain dict lookup:
#: the reference's object literal answered ``__proto__`` with ``{}`` (G-96).
TOOL_KINDS = {
    "read": "read",
    "notebookread": "read",
    "write": "edit",
    "edit": "edit",
    "notebookedit": "edit",
    "multiedit": "edit",
    "bash": "execute",
    "bashoutput": "execute",
    "killshell": "execute",
    "glob": "search",
    "grep": "search",
    "webfetch": "fetch",
    "websearch": "fetch",
    "task": "think",
    "todowrite": "other",
}

_Spec = tuple[str, str, str]

_BACKGROUND_TASK_FIELDS: tuple[_Spec, ...] = (
    ("run_id", "runId", "string"),
    ("task_type", "taskType", "string"),
    ("subagent_type", "subagentType", "string"),
    ("description", "description", "text"),
    ("parent_task_id", "parentTaskId", "string"),
    ("ambient", "ambient", "boolean"),
)

_TASK_FIELDS: tuple[_Spec, ...] = (
    ("run_id", "runId", "string"),
    ("tool_use_id", "toolUseId", "string"),
    ("description", "description", "text"),
    ("task_type", "taskType", "string"),
    ("subagent_type", "subagentType", "string"),
    ("is_backgrounded", "isBackgrounded", "boolean"),
    ("spawn_depth", "spawnDepth", "number"),
    ("parent_task_id", "parentTaskId", "string"),
    ("ambient", "ambient", "boolean"),
    ("status", "status", "string"),
    ("reason", "reason", "string"),
    ("output_file", "outputFile", "string"),
    ("summary", "summary", "text"),
    ("last_tool_name", "lastToolName", "string"),
)

_TASK_PATCH_FIELDS: tuple[_Spec, ...] = (
    ("status", "status", "string"),
    ("description", "description", "text"),
    ("end_time", "endTime", "number"),
    ("total_paused_ms", "totalPausedMs", "number"),
    ("error", "error", "text"),
    ("is_backgrounded", "isBackgrounded", "boolean"),
)

_TASK_USAGE_FIELDS: tuple[_Spec, ...] = (
    ("total_tokens", "totalTokens", "number"),
    ("tool_uses", "toolUses", "number"),
    ("duration_ms", "durationMs", "number"),
)

_TASK_EVENTS = {
    "task_started": ("started", "task started"),
    "task_progress": ("progress", "task progress"),
    "task_updated": ("updated", "task updated"),
    "task_notification": ("ended", "task ended"),
}

_STDOUT_OPEN = "<local-command-stdout>"
_STDOUT_CLOSE = "</local-command-stdout>"


class _Undefined:
    """JavaScript's ``undefined``, distinct from ``null`` (None): a message with no id."""

    def __repr__(self) -> str:
        return "undefined"


UNDEFINED: Any = _Undefined()


def _own(obj: object, key: str) -> Any:
    return obj[key] if isinstance(obj, dict) and key in obj else UNDEFINED


def _same(a: Any, b: Any) -> bool:
    """JavaScript's ``===`` between two parsed values: numbers and strings by value, objects by identity."""
    if _js.is_number(a) and _js.is_number(b):
        return bool(a == b)
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return a is b
    return type(a) is type(b) and bool(a == b)


def _tag(value: Any) -> str:
    return value if isinstance(value, str) else ""


def kind_of(name: str) -> str | None:
    return TOOL_KINDS.get(name.lower())


def _index_of(value: Any) -> str:
    return _js.number_to_string(value) if _js.is_number(value) else "-1"


def _number_of(value: Any) -> int | float:
    return value if _js.is_number(value) else 0


def _string_or(value: Any, default: str) -> str:
    return value if isinstance(value, str) else default


def _without_slash(name: str) -> str:
    return name.removeprefix("/")


def _try_parse(text: str) -> Any:
    if _js.trim(text) == "":
        return UNDEFINED
    try:
        return json_codec.decode(text)
    except ValueError:
        return UNDEFINED


def _context_window_of(model_usage: Any) -> int | float | None:
    if not isinstance(model_usage, dict):
        return None
    for entry in model_usage.values():
        size = _js.number(entry, "contextWindow")
        if size is not None:
            return size
    return None


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(_js.string(entry, "text") or "" for entry in content)


def _copy_fields(source: dict[str, Any], specs: tuple[_Spec, ...]) -> dict[str, Any]:
    """Copy the fields present AND of the documented type; a wrong type is left out, not coerced."""
    out: dict[str, Any] = {}
    sanitized = False
    for source_key, target, kind in specs:
        value = source.get(source_key)
        if kind == "text":
            if not isinstance(value, str):
                continue
            clean, changed = strip_ansi_control_sequences(value)
            out[target] = clean
            sanitized = sanitized or changed
        elif (
            (kind == "string" and isinstance(value, str))
            or (kind == "number" and _js.is_number(value))
            or (kind == "boolean" and isinstance(value, bool))
        ):
            out[target] = value
    if sanitized:
        out["providerTextSanitized"] = True
    return out


def _notice(level: str, message: str) -> dict[str, Any]:
    return {"sessionUpdate": "notice", "notice": {"level": level, "message": message}}


class ClaudeToAcp:
    def __init__(self) -> None:
        #: Frames this mapper did not recognise. Kept rather than counted: the first question anyone asks is which.
        self.unmapped: list[Any] = []
        self._blocks: dict[str, dict[str, Any]] = {}
        self._last_call: dict[str, int | float] | None = None
        #: None is the reset state and UNDEFINED a message that had no id: they compare as different values.
        self._last_call_id: Any = None
        self._compacted_to: int | float | None = None
        self._announced: set[str] = set()

    def frame(self, value: Any) -> list[dict[str, Any]]:
        """Translate one CLI frame into zero or more ACP updates."""
        if not isinstance(value, dict):
            return self._unknown(value)
        kind = _tag(value.get("type"))
        if kind == "stream_event":
            event = value.get("event")
            parent = value.get("parent_tool_use_id")
            if isinstance(event, dict):
                event_type = event.get("type")
                message = event.get("message")
                if event_type == "message_start" and isinstance(message, dict):
                    self._note_call(parent, message.get("usage"))
                    if parent is None:
                        self._last_call_id = _own(message, "id")
                elif event_type == "message_delta":
                    self._note_call(parent, event.get("usage"))
            return self._stream_event(event)
        if kind == "user":
            return self._user_frame(value)
        if kind == "system":
            return self._system_frame(value)
        if kind == "result":
            return self._result_frame(value)
        if kind == "rate_limit_event":
            return self._rate_limit(value)
        if kind == "assistant":
            message = value.get("message")
            parent = value.get("parent_tool_use_id")
            if isinstance(message, dict) and message.get("model") == "<synthetic>":
                return self._synthetic_text(message)
            if (
                isinstance(message, dict)
                and parent is None
                and not _same(self._last_call_id, _own(message, "id"))
            ):
                self._note_call(parent, message.get("usage"))
                self._last_call_id = _own(message, "id")
            return self._subagent_calls(value)
        return self._unknown(value)

    def _note_call(self, parent: Any, usage: Any) -> None:
        if parent is not None or not isinstance(usage, dict):
            return
        if not _js.is_number(usage.get("input_tokens")) and not _js.is_number(
            usage.get("output_tokens")
        ):
            return
        self._last_call = {
            "inputTokens": _number_of(usage.get("input_tokens")),
            "cacheReadInputTokens": _number_of(usage.get("cache_read_input_tokens")),
            "cacheCreationInputTokens": _number_of(usage.get("cache_creation_input_tokens")),
            "outputTokens": _number_of(usage.get("output_tokens")),
        }

    def _synthetic_text(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        content = message.get("content")
        updates: list[dict[str, Any]] = []
        for block in content if isinstance(content, list) else []:
            text = _js.string(block, "text")
            if _js.get(block, "type") == "text" and text is not None:
                updates.append(
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": text},
                    }
                )
        return updates

    def _subagent_calls(self, value: dict[str, Any]) -> list[dict[str, Any]]:
        parent = value.get("parent_tool_use_id")
        content = _js.get(value.get("message"), "content")
        if not isinstance(parent, str) or not isinstance(content, list):
            return []
        updates: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            tool_call_id = block.get("id")
            if not isinstance(tool_call_id, str) or tool_call_id in self._announced:
                continue
            self._announced.add(tool_call_id)
            name = _js.string(block, "name")
            name = "unknown" if name is None else name
            update: dict[str, Any] = {
                "sessionUpdate": "tool_call",
                "toolCallId": tool_call_id,
                "title": strip_ansi_control_sequences(name)[0],
                "name": name,
                "status": "pending",
            }
            raw_input = block.get("input")
            if isinstance(raw_input, dict):
                update["rawInput"] = raw_input
            kind = kind_of(name)
            if kind is not None:
                update["kind"] = kind
            updates.append(meta.with_meta(update, {meta.PARENT_TOOL_CALL: parent}))
        return updates

    def _stream_event(self, event: Any) -> list[dict[str, Any]]:
        if not isinstance(event, dict):
            return self._unknown(event)
        kind = event.get("type")
        if kind == "content_block_start":
            return self._block_start(event)
        if kind == "content_block_delta":
            return self._block_delta(event)
        if kind == "content_block_stop":
            return self._block_stop(event)
        if kind in ("message_start", "message_delta", "message_stop") and isinstance(kind, str):
            return []
        return self._unknown(event)

    def _block_start(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        index = _index_of(event.get("index"))
        block = event.get("content_block")
        kind = _js.get(block, "type")
        if kind in ("text", "thinking") and isinstance(kind, str):
            self._blocks[index] = {"kind": kind, "rawInputJson": ""}
            return []
        if kind == "tool_use":
            tool_call_id = _js.string(block, "id")
            tool_call_id = f"tool_{index}" if tool_call_id is None else tool_call_id
            name = _js.string(block, "name")
            name = "unknown" if name is None else name
            self._blocks[index] = {
                "kind": "tool_use",
                "toolCallId": tool_call_id,
                "name": name,
                "rawInputJson": "",
            }
            update: dict[str, Any] = {
                "sessionUpdate": "tool_call",
                "toolCallId": tool_call_id,
                # `name` is the machine lookup key and stays verbatim; `title` is UI chrome.
                "title": strip_ansi_control_sequences(name)[0],
                "name": name,
                "status": "pending",
            }
            tool_kind = kind_of(name)
            if tool_kind is not None:
                update["kind"] = tool_kind
            return [update]
        return self._unknown(event)

    def _block_delta(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        index = _index_of(event.get("index"))
        delta = event.get("delta")
        kind = _tag(_js.get(delta, "type"))
        if kind == "text_delta":
            return [
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": _string_or(_js.get(delta, "text"), "")},
                }
            ]
        if kind == "thinking_delta":
            # The estimate rides in _meta, never in usage_update: it is an estimate, and usage_update is measurement.
            chunk: dict[str, Any] = {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": _string_or(_js.get(delta, "thinking"), "")},
            }
            estimate = _js.get(delta, "estimated_tokens")
            if _js.is_number(estimate):
                return [meta.with_meta(chunk, {meta.THINKING_TOKENS_ESTIMATE: estimate})]
            return [chunk]
        if kind == "signature_delta":
            return [
                meta.with_meta(
                    {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": ""},
                    },
                    {meta.THINKING_SIGNATURE: _string_or(_js.get(delta, "signature"), "")},
                )
            ]
        if kind == "input_json_delta":
            # Accumulated, not emitted per fragment: half an argument list would misrepresent what will run.
            state = self._blocks.get(index)
            if state is not None and state["kind"] == "tool_use":
                state["rawInputJson"] += _string_or(_js.get(delta, "partial_json"), "")
            return []
        return self._unknown(event)

    def _block_stop(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        index = _index_of(event.get("index"))
        state = self._blocks.pop(index, None)
        if state is None or state["kind"] != "tool_use" or "toolCallId" not in state:
            return []
        update: dict[str, Any] = {
            "sessionUpdate": "tool_call_update",
            "toolCallId": state["toolCallId"],
            "status": "in_progress",
        }
        # rawInput only when the arguments parse: a half-written string under rawInput is worse than none.
        parsed = _try_parse(state["rawInputJson"])
        if parsed is not UNDEFINED:
            update["rawInput"] = parsed
        return [update]

    def _user_frame(self, value: dict[str, Any]) -> list[dict[str, Any]]:
        content = _js.get(value.get("message"), "content")
        if isinstance(content, str):
            # A built-in command's own output, replayed as a user frame wrapped in <local-command-stdout>.
            trimmed = _js.trim(content)
            if (
                len(trimmed) >= len(_STDOUT_OPEN) + len(_STDOUT_CLOSE)
                and trimmed.startswith(_STDOUT_OPEN)
                and trimmed.endswith(_STDOUT_CLOSE)
            ):
                said = _js.trim(trimmed[len(_STDOUT_OPEN) : len(trimmed) - len(_STDOUT_CLOSE)])
                if said == "":
                    return []
                return [
                    meta.with_meta(
                        {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": said},
                        },
                        {meta.LOCAL_COMMAND: True},
                    )
                ]
            # The summary a compaction carries forward: the model's next context, not something said here.
            if value.get("isSynthetic") is True:
                return []
        updates: list[dict[str, Any]] = []
        for entry in content if isinstance(content, list) else []:
            if not isinstance(entry, dict) or entry.get("type") != "tool_result":
                continue
            tool_call_id = entry.get("tool_use_id")
            if not isinstance(tool_call_id, str):
                continue
            # Defaulting a failed call to `completed` would report a failure as a success.
            update: dict[str, Any] = {
                "sessionUpdate": "tool_call_update",
                "toolCallId": tool_call_id,
                "status": "failed" if entry.get("is_error") is True else "completed",
                "content": [
                    {
                        "type": "content",
                        "content": {"type": "text", "text": _text_of(entry.get("content"))},
                    }
                ],
            }
            parent = value.get("parent_tool_use_id")
            updates.append(
                meta.with_meta(update, {meta.PARENT_TOOL_CALL: parent})
                if isinstance(parent, str)
                else update
            )
        return updates if updates else self._unknown(value)

    def _system_frame(self, value: dict[str, Any]) -> list[dict[str, Any]]:
        subtype = _tag(value.get("subtype"))
        if subtype == "commands_changed":
            commands = value.get("commands")
            return [
                {
                    "sessionUpdate": "available_commands_update",
                    "availableCommands": commands if isinstance(commands, list) else [],
                }
            ]
        if subtype == "compact_boundary":
            source = value.get("compact_metadata")
            data: dict[str, Any] = source if isinstance(source, dict) else {}
            pre = _js.number(data, "pre_tokens")
            post = _js.number(data, "post_tokens")
            if post is not None:
                self._compacted_to = post
            compaction: dict[str, Any] = {
                "trigger": _js.string(data, "trigger"),
                "preTokens": pre,
                "postTokens": post,
            }
            dropped = _js.number(data, "cumulative_dropped_tokens")
            if dropped is not None:
                compaction["droppedTokens"] = dropped
            duration = _js.number(data, "duration_ms")
            if duration is not None:
                compaction["durationMs"] = duration
            compaction["raw"] = data
            message = (
                "Compacted the context from "
                + _js.locale_en(pre)
                + " to "
                + _js.locale_en(post)
                + " tokens."
                if pre is not None and post is not None
                else "Compacted the context."
            )
            return [meta.with_meta(_notice("info", message), {meta.COMPACTION: compaction})]
        if subtype == "thinking_tokens":
            return [
                meta.with_meta(
                    _notice("debug", "thinking"),
                    {meta.THINKING_TOKENS_ESTIMATE: value.get("estimated_tokens")},
                )
            ]
        if subtype == "permission_denied":
            return self._permission_denied(value)
        if subtype == "init":
            # The CLI's OWN session id: the only string `--resume` accepts. Emitted on the FIRST frame.
            cli_session_id = value.get("session_id")
            if not isinstance(cli_session_id, str):
                return self._unknown(value)
            model = value.get("model")
            entries: dict[str, Any] = {meta.CLI_SESSION_ID: cli_session_id}
            if isinstance(model, str) and model != "":
                entries[meta.MODEL] = model
            updates = [meta.with_meta(_notice("debug", "session started"), entries)]
            commands = _commands_from_init(value)
            if commands is not None:
                updates.append(commands)
            return updates
        if subtype == "background_tasks_changed":
            return self._background_tasks(value)
        if subtype in _TASK_EVENTS:
            return self._task(value, subtype)
        # `status` and `api_retry` included: not mapped, but RECORDED.
        return self._unknown(value)

    def _permission_denied(self, value: dict[str, Any]) -> list[dict[str, Any]]:
        tool_call_id = value.get("tool_use_id")
        if not isinstance(tool_call_id, str):
            return self._unknown(value)
        details: dict[str, Any] = {}
        sanitized_any = False
        for field in (
            "tool_name",
            "decision_reason_type",
            "decision_reason_code",
            "decision_reason",
        ):
            raw = value.get(field)
            if isinstance(raw, str):
                clean, changed = strip_ansi_control_sequences(raw)
                details[field] = clean
                sanitized_any = sanitized_any or changed
        message = value.get("message")
        content = strip_ansi_control_sequences(message) if isinstance(message, str) else None
        if content is not None and content[1]:
            sanitized_any = True
        # Preserve the fact of sanitization without echoing removed provider bytes.
        if sanitized_any:
            details["providerTextSanitized"] = True
        update: dict[str, Any] = {
            "sessionUpdate": "tool_call_update",
            "toolCallId": tool_call_id,
            "status": "failed",
        }
        if content is not None:
            update["content"] = [
                {"type": "content", "content": {"type": "text", "text": content[0]}}
            ]
        return [meta.with_meta(update, {meta.PERMISSION_DENIED: details})]

    def _background_tasks(self, value: dict[str, Any]) -> list[dict[str, Any]]:
        entries = value.get("tasks")
        if not isinstance(entries, list):
            return self._unknown(value)
        tasks: list[dict[str, Any]] = []
        malformed = False
        for entry in entries:
            task_id = _js.get(entry, "task_id")
            if not isinstance(entry, dict) or not isinstance(task_id, str) or task_id == "":
                malformed = True
                continue
            tasks.append({"taskId": task_id, **_copy_fields(entry, _BACKGROUND_TASK_FIELDS)})
        # A bad entry must not withhold the rest of the set, and must not vanish either: the frame is recorded.
        if malformed:
            self.unmapped.append(value)
        return [
            meta.with_meta(_notice("debug", "background tasks"), {meta.BACKGROUND_TASKS: tasks})
        ]

    def _task(self, value: dict[str, Any], subtype: str) -> list[dict[str, Any]]:
        task_id = value.get("task_id")
        if not isinstance(task_id, str) or task_id == "":
            return self._unknown(value)
        event, message = _TASK_EVENTS[subtype]
        task: dict[str, Any] = {
            "event": event,
            "taskId": task_id,
            **_copy_fields(value, _TASK_FIELDS),
        }
        sanitized = task.get("providerTextSanitized") is True
        patch_source = value.get("patch")
        if isinstance(patch_source, dict):
            patch = _copy_fields(patch_source, _TASK_PATCH_FIELDS)
            if patch.get("providerTextSanitized") is True:
                del patch["providerTextSanitized"]
                sanitized = True
            task["patch"] = patch
        usage = value.get("usage")
        if isinstance(usage, dict):
            task["usage"] = _copy_fields(usage, _TASK_USAGE_FIELDS)
        if sanitized:
            task["providerTextSanitized"] = True
        return [meta.with_meta(_notice("debug", message), {meta.TASK: task})]

    def _result_frame(self, value: dict[str, Any]) -> list[dict[str, Any]]:
        source = value.get("usage")
        usage: dict[str, Any] = source if isinstance(source, dict) else {}
        # The TURN's totals, kept in _meta for cost. Not `used`: they count the context once per call in the turn.
        split: dict[str, Any] = {
            "scope": "turn",
            "inputTokens": _number_of(usage.get("input_tokens")),
            "outputTokens": _number_of(usage.get("output_tokens")),
            "cacheReadInputTokens": _js.number(usage, "cache_read_input_tokens"),
            "cacheCreationInputTokens": _js.number(usage, "cache_creation_input_tokens"),
        }
        size = _context_window_of(value.get("modelUsage"))
        last_call, compacted_to = self._last_call, self._compacted_to
        self._last_call = None
        self._last_call_id = None
        self._compacted_to = None
        if size is None:
            return [
                meta.with_meta(
                    _notice("debug", "turn complete"),
                    {
                        meta.UNMAPPED_FRAME: {
                            "reason": "usage_update needs a context size",
                            "usage": usage,
                        }
                    },
                )
            ]
        if last_call is None and compacted_to is not None:
            return [
                meta.with_meta(
                    {"sessionUpdate": "usage_update", "used": compacted_to, "size": size},
                    {meta.USAGE: split},
                )
            ]
        if last_call is None:
            return [
                meta.with_meta(
                    _notice("debug", "turn complete"),
                    {
                        meta.UNMAPPED_FRAME: {
                            "reason": "usage_update needs a per-call usage; the turn reported none",
                            "usage": usage,
                        }
                    },
                )
            ]
        used = (
            last_call["inputTokens"]
            + last_call["cacheReadInputTokens"]
            + last_call["cacheCreationInputTokens"]
            + last_call["outputTokens"]
        )
        update = meta.with_meta(
            {"sessionUpdate": "usage_update", "used": used, "size": size},
            {meta.USAGE: {**split, "lastCall": last_call}},
        )
        cost = value.get("total_cost_usd")
        if _js.is_number(cost):
            update["cost"] = {"amount": cost, "currency": "USD"}
        return [update]

    def _rate_limit(self, value: dict[str, Any]) -> list[dict[str, Any]]:
        info = value.get("rate_limit_info")
        read = ClaudeRateLimit.read(value if info is None else info)
        if isinstance(read, str):
            return [
                meta.with_meta(
                    _notice("warning", "The provider reported a rate limit."),
                    {meta.UNMAPPED_FRAME: {"reason": read, "frame": value}},
                )
            ]
        return [
            meta.with_meta(_notice("warning", read.notice()), {meta.RATE_LIMIT: read.to_json()})
        ]

    def _unknown(self, frame: Any) -> list[dict[str, Any]]:
        """Record a frame with no mapping and emit nothing. Nothing is dropped silently."""
        self.unmapped.append(frame)
        return []


def _commands_from_init(value: dict[str, Any]) -> dict[str, Any] | None:
    """The ``available_commands_update`` an ``init`` frame implies; None when it carries neither list."""
    slash = value.get("slash_commands")
    skills = value.get("skills")
    if not isinstance(slash, list) and not isinstance(skills, list):
        return None
    terminal = value.get("terminal_slash_commands")
    terminal_only = {
        _without_slash(command)
        for command in (terminal if isinstance(terminal, list) else [])
        if isinstance(command, str) and command != ""
    }
    seen: set[str] = set()
    available: list[dict[str, Any]] = []

    def add(raw: Any, source: str) -> None:
        if not isinstance(raw, str) or raw == "":
            return
        name = _without_slash(raw)
        if name == "" or name in seen or name in terminal_only:
            return
        seen.add(name)
        available.append(
            {
                "name": name,
                "description": "Skill" if source == "skill" else "Command",
                "_meta": {meta.COMMAND_SOURCE: source},
            }
        )

    for command in slash if isinstance(slash, list) else []:
        add(command, "command")
    for skill in skills if isinstance(skills, list) else []:
        add(skill, "skill")
    plugins: list[dict[str, Any]] = []
    raw_plugins = value.get("plugins")
    for plugin in raw_plugins if isinstance(raw_plugins, list) else []:
        name = _js.get(plugin, "name")
        if not isinstance(plugin, dict) or not isinstance(name, str) or name == "":
            continue
        entry = {"name": name}
        for field in ("source", "version"):
            field_value = plugin.get(field)
            if isinstance(field_value, str) and field_value != "":
                entry[field] = field_value
        plugins.append(entry)
    agents = value.get("agents")
    subagents = [
        a for a in (agents if isinstance(agents, list) else []) if isinstance(a, str) and a != ""
    ]
    return meta.with_meta(
        {"sessionUpdate": "available_commands_update", "availableCommands": available},
        {meta.PLUGINS: plugins, meta.SUBAGENTS: subagents},
    )
