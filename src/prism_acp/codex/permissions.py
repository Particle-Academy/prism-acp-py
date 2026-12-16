"""Codex's five native approval shapes, kept distinct through the one ACP permission surface.

Only an explicit choice the driver OFFERED approves anything. An unoffered option id, a value that is not a
:class:`PermissionOutcome`, a handler that raises or rejects, a handler that returns no awaitable at all: each answers
Codex with the method's cancel result.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from typing import Any

from .. import _js, meta
from ..agent.events import PermissionOutcome
from ..text import strip_ansi_control_sequences
from ._base import CodexDriverBase, PendingApproval

_ABSENT: Any = object()
_LEGACY = ("applyPatchApproval", "execCommandApproval")
_COMMAND_RAW_FIELDS = (
    "command",
    "cwd",
    "kind",
    "environmentId",
    "additionalPermissions",
    "commandActions",
    "networkApprovalContext",
    "proposedNetworkPolicyAmendments",
)


class _ApprovalState:
    __slots__ = ("cleared", "settled")

    def __init__(self) -> None:
        self.settled = False
        self.cleared = False


def cancel_approval_result(method: str) -> dict[str, Any]:
    """What a refusal answers for each method: the narrowest grant, or abort/cancel."""
    if method == "item/permissions/requestApproval":
        return {"permissions": {}, "scope": "turn"}
    return {"decision": "abort" if method in _LEGACY else "cancel"}


def codex_decision(method: str, outcome: PermissionOutcome, choices: dict[str, Any]) -> Any:
    """The client's answer as Codex's decision. Anything but a selected, offered option cancels."""
    if (
        outcome.outcome != "selected"
        or outcome.option_id is None
        or outcome.option_id not in choices
    ):
        return cancel_approval_result(method)
    choice = choices[outcome.option_id]
    if method == "item/permissions/requestApproval":
        return choice if isinstance(choice, dict) else {"permissions": {}, "scope": "turn"}
    if method in _LEGACY:
        decision = choice["decision"] if _js.has(choice, "decision") else choice
        denied = _js.get(decision, "denied")
        if outcome.reason and isinstance(decision, dict) and isinstance(denied, dict):
            rest = {key: value for key, value in decision.items() if key != "denied"}
            decision = {"denied": {**denied, "rejection": outcome.reason}, **rest}
        return {"decision": decision}
    return {"decision": choice}


def string_array(value: Any) -> list[str] | None:
    if not isinstance(value, list) or not all(isinstance(entry, str) for entry in value):
        return None
    return value


class CodexPermissions(CodexDriverBase):
    def _handle_approval(self, request_id: Any, method: str, value: Any) -> None:
        params: dict[str, Any] = value if isinstance(value, dict) else {}
        key = request_id if isinstance(request_id, str) else _js.number_to_string(request_id)
        existing = self._pending_approvals.get(key)
        if existing is not None:
            self._unmapped(
                "duplicate active Codex approval request id", {"method": method, "id": request_id}
            )
            existing.cancel()
            return
        loop = self._require_loop()
        result: asyncio.Future[Any] = loop.create_future()
        state = _ApprovalState()
        if not self._pending_approvals:
            self._pause_turn_deadline()

        def release() -> None:
            self._pending_approvals.pop(key, None)
            self._resume_turn_deadline_if_ready()

        def finish(answer: Any) -> None:
            if state.settled:
                return
            state.settled = True
            if not result.done():
                result.set_result(answer)

        def resolved() -> None:
            # Codex resolved the request itself: nothing is sent.
            if state.cleared:
                return
            state.cleared = True
            state.settled = True
            release()
            if not result.done():
                result.set_result(None)

        def cancel() -> None:
            if state.cleared:
                return
            state.cleared = True
            state.settled = True
            release()
            try:
                if self._transport is not None:
                    self._transport.send(
                        {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "result": cancel_approval_result(method),
                        }
                    )
            except Exception:  # noqa: BLE001, S110  (a closed transport has nobody left to answer)
                pass
            if not result.done():
                result.set_result(None)

        self._pending_approvals[key] = PendingApproval(resolved, cancel)

        def answer() -> None:
            # As a Promise continuation: native resolution or turn completion may clear an answer before it is sent.
            chosen = result.result()
            if chosen is None or state.cleared:
                return
            state.cleared = True
            release()
            try:
                if self._transport is not None:
                    self._transport.send({"jsonrpc": "2.0", "id": request_id, "result": chosen})
            except Exception:  # noqa: BLE001, S110  (a closed transport has nobody left to answer)
                pass

        result.add_done_callback(lambda _: loop.call_soon(answer))
        request, choices = self._permission_request(method, params)
        try:
            handler = self._events.on_request_permission
            pending = handler(request) if handler is not None else None
            if not inspect.isawaitable(pending):
                finish(cancel_approval_result(method))
                return
            future = asyncio.ensure_future(pending)
        except Exception:  # noqa: BLE001  (a handler that raises denies)
            finish(cancel_approval_result(method))
            return

        def decided(done: asyncio.Future[Any]) -> None:
            if done.cancelled() or done.exception() is not None:
                finish(cancel_approval_result(method))
                return
            outcome = done.result()
            finish(
                codex_decision(method, outcome, choices)
                if isinstance(outcome, PermissionOutcome)
                else cancel_approval_result(method)
            )

        future.add_done_callback(decided)

    def _permission_request(
        self, method: str, params: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        choices: dict[str, Any] = {}
        options: list[dict[str, Any]] = []

        def add(
            option_id: str,
            name: str,
            kind: str,
            decision: Any,
            option_meta: dict[str, Any] | None = None,
        ) -> None:
            option: dict[str, Any] = {
                "optionId": option_id,
                "name": strip_ansi_control_sequences(name)[0],
                "kind": kind,
            }
            if option_meta is not None:
                option["_meta"] = option_meta
            choices[option_id] = decision
            options.append(option)

        tool_id = _js.string(params, "itemId")
        if tool_id is None:
            tool_id = _js.string(params, "callId")
        if tool_id is None:
            tool_id = _js.string(params, "approvalId")
        if tool_id is None:
            self._approval_sequence += 1
            tool_id = f"codex-permission-{self._approval_sequence}"
        title = "Codex requests permission"
        raw: Any = _ABSENT
        reason = _js.string(params, "reason")

        if method == "item/commandExecution/requestApproval":
            title, raw = self._command_options(method, params, add)
        elif method == "item/fileChange/requestApproval":
            title = "Apply file changes"
            item = self._items.get(tool_id)
            raw = _js.get(item, "changes")
            if raw is None:
                raw = _js.get(item, "fileChanges")
            if raw is None:
                raw = {"grantRoot": params.get("grantRoot")}
            add("codex-accept", "Allow once", "allow_once", "accept")
            add(
                "codex-accept-session", "Allow for this session", "allow_always", "acceptForSession"
            )
            add("codex-decline", "Reject", "reject_once", "decline")
            add("codex-cancel", "Cancel request", "reject_once", "cancel")
        elif method == "item/permissions/requestApproval":
            title = "Request additional permissions"
            raw = params.get("permissions", _ABSENT)
            granted = {"permissions": params["permissions"]} if "permissions" in params else {}
            add(
                "codex-grant-turn",
                "Allow for this turn",
                "allow_once",
                {**granted, "scope": "turn"},
            )
            add(
                "codex-grant-session",
                "Allow for this session",
                "allow_always",
                {**granted, "scope": "session"},
            )
            add("codex-deny", "Reject", "reject_once", {"permissions": {}, "scope": "turn"})
        else:
            patch = method == "applyPatchApproval"
            command = _js.string(params, "command")
            title = (
                "Apply file changes" if patch else ("Run command" if command is None else command)
            )
            call_id = _js.string(params, "callId")
            tool_id = tool_id if call_id is None else call_id
            if patch:
                raw = params.get("fileChanges", _ABSENT)
            else:
                raw = {field: params[field] for field in ("command", "cwd") if field in params}
            add("codex-approve", "Allow once", "allow_once", {"decision": "approved"})
            add(
                "codex-approve-session",
                "Allow for this session",
                "allow_always",
                {"decision": "approved_for_session"},
            )
            add(
                "codex-deny",
                "Reject and continue",
                "reject_once",
                {"decision": {"denied": {"rejection": "Declined by user"}}},
            )
            add("codex-abort", "Cancel this turn", "reject_once", {"decision": "abort"})

        if not options:
            add("codex-cancel", "Reject", "reject_once", _fallback(method))
            self._unmapped(
                "Codex approval had no recognised available decisions",
                {"method": method, "params": params},
            )
        clean_title, title_changed = strip_ansi_control_sequences(title)
        tool: dict[str, Any] = {"toolCallId": tool_id, "title": clean_title, "status": "pending"}
        if "commandExecution" in method or method == "execCommandApproval":
            tool["kind"] = "execute"
        elif "fileChange" in method or method == "applyPatchApproval":
            tool["kind"] = "edit"
        if raw is not _ABSENT:
            tool["rawInput"] = raw
        request_meta: dict[str, Any] = {meta.NS + "/codex_permission_method": method}
        reason_changed = False
        if reason is not None:
            clean_reason, reason_changed = strip_ansi_control_sequences(reason)
            request_meta["reason"] = clean_reason
        if title_changed or reason_changed:
            request_meta["providerTextSanitized"] = True
        return {"toolCall": tool, "options": options, "_meta": request_meta}, choices

    def _command_options(
        self,
        method: str,
        params: dict[str, Any],
        add: Callable[..., None],
    ) -> tuple[str, Any]:
        command = _js.string(params, "command")
        title = "Run command" if command is None else command
        network = params.get("networkApprovalContext")
        host = _js.string(network, "host")
        protocol = _js.string(network, "protocol")
        if host is not None and protocol is not None:
            title = f"Allow network access to {host} ({protocol})"
        elif params.get("kind") == "writeStdin":
            title = "Send input to terminal: " + ("" if command is None else command)
        raw = {field: params[field] for field in _COMMAND_RAW_FIELDS if field in params}
        amendment = string_array(params.get("proposedExecpolicyAmendment"))
        offered: Any = params.get("availableDecisions")
        if offered is None:
            offered = ["accept", "acceptForSession", "decline", "cancel"]
            if amendment is not None:
                offered.append(
                    {"acceptWithExecpolicyAmendment": {"execpolicy_amendment": amendment}}
                )
            rules = params.get("proposedNetworkPolicyAmendments")
            if isinstance(rules, list):
                for rule in rules:
                    offered.append(
                        {"applyNetworkPolicyAmendment": {"network_policy_amendment": rule}}
                    )
        elif not isinstance(offered, list):
            offered = []
        network_choice = 0
        for decision in offered:
            if decision == "accept" and isinstance(decision, str):
                add("codex-accept", "Allow once", "allow_once", "accept")
            elif decision == "acceptForSession" and isinstance(decision, str):
                add(
                    "codex-accept-session",
                    "Allow for this session",
                    "allow_always",
                    "acceptForSession",
                )
            elif decision == "cancel" and isinstance(decision, str):
                add("codex-cancel", "Reject", "reject_once", "cancel")
            elif decision == "decline" and isinstance(decision, str):
                add("codex-decline", "Reject and continue", "reject_once", "decline")
            elif isinstance(_js.get(decision, "acceptWithExecpolicyAmendment"), dict):
                argv = string_array(
                    _js.get(decision["acceptWithExecpolicyAmendment"], "execpolicy_amendment")
                )
                argv = amendment if argv is None else argv
                if argv is not None:
                    add(
                        "codex-accept-amendment",
                        "Allow and remember this command",
                        "allow_always",
                        {"acceptWithExecpolicyAmendment": {"execpolicy_amendment": argv}},
                        {meta.EXEC_POLICY_AMENDMENT: argv},
                    )
                else:
                    self._unmapped(
                        "Codex execpolicy amendment omitted its argv",
                        {"method": method, "params": params},
                    )
            elif isinstance(_js.get(decision, "applyNetworkPolicyAmendment"), dict):
                rule = _js.get(decision["applyNetworkPolicyAmendment"], "network_policy_amendment")
                rule_host = _js.string(rule, "host")
                action = _js.get(rule, "action")
                if (
                    rule_host is not None
                    and action in ("allow", "deny")
                    and isinstance(action, str)
                ):
                    add(
                        f"codex-network-{network_choice}",
                        ("Allow" if action == "allow" else "Deny") + f" {rule_host} and remember",
                        "allow_always" if action == "allow" else "reject_always",
                        {
                            "applyNetworkPolicyAmendment": {
                                "network_policy_amendment": {"host": rule_host, "action": action}
                            }
                        },
                    )
                    network_choice += 1
                else:
                    self._unmapped(
                        "Codex network policy amendment omitted host or action", {"method": method}
                    )
            else:
                self._unmapped(
                    "unmapped Codex command approval decision",
                    {"method": method, "decision": decision},
                )
        return title, raw


def _fallback(method: str) -> Any:
    if method == "item/permissions/requestApproval":
        return {"permissions": {}, "scope": "turn"}
    return {"decision": "abort"} if method in _LEGACY else "cancel"
