"""The Codex driver: one ACP session on one ``codex app-server`` thread.

Ported from the PHP port's ``CodexDriver`` (v0.2.0), itself ported from the published TypeScript driver (0.25.1) and
checked against that driver's protocol oracle; the same oracle runs here (``tests/test_codex_golden.py``).

What it guarantees, each with a test:

- Remote control is off by construction: no host argument can turn it on and no ``remoteControl/*`` frame is written.
- An API key reaches Codex by RPC (``account/login/start``), never through argv or the child's environment, and a
  provider error that might echo it is never surfaced.
- Only an explicit, offered choice approves anything; every other answer cancels.
- A reply that matches no request is reported with a fixed reason and nothing of its body, id or error (G-299).
- Frames for another thread or turn are refused, never mapped.
"""

from __future__ import annotations

import asyncio
import base64
import os
import re
from collections.abc import Awaitable
from typing import Any

from .. import _js, json_codec, mcp, meta, models, private_directory, prompt
from .. import env as child_env
from ..agent.events import DriverEvents, TurnOutcome
from ..credentials import ApiKeyHome
from ..jsonrpc import JsonRpcPeer
from ..process.provider import ProcessTree, StopVerdict
from ..session_id import is_valid_cli_session_id
from ._base import PendingApproval
from .items import CodexItems
from .notifications import CodexNotifications
from .options import CodexDriverOptions
from .payload import safe_error, strip_private_identifiers
from .permissions import CodexPermissions
from .remote_control import assert_host_args
from .transport import (
    CodexTransportHandlers,
    CodexTransportOptions,
    GuardedCodexTransport,
    StdioCodexTransport,
    TransportFactory,
)

CAPABILITIES: dict[str, Any] = {
    "permissionRequests": True,
    "transcriptReplay": True,
    "mcpCapabilities": {"http": True, "sse": False},
    "promptBlocks": ["text", "image", "resource-text"],
    "cancel": True,
}

#: The reference's fixed report for a reply that matches no request (0.38.0, G-299).
UNCORRELATED_RESPONSE = "Codex RPC response could not be correlated"

#: The identity sent in ``initialize``: the pinned reference's, as the PHP port sends it (G-100 owns this).
CLIENT_INFO = {"name": "@particle-academy/prism-acp", "version": "0.4.1"}

APPROVAL_POLICIES = ("untrusted", "on-request", "never")
SANDBOXES = ("read-only", "workspace-write", "danger-full-access")

_ACP_SESSION_ID = re.compile(r"sess_[0-9]+_[0-9]+\Z", re.ASCII)
_IMAGE_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
}
_COMPLETED_TURNS_KEPT = 64
_MODEL_PAGES = 20
_HISTORY_PAGES = 10_000


class CodexDriver(CodexItems, CodexNotifications, CodexPermissions):
    """Drives ``codex app-server`` over JSON-RPC. ``start`` is called on the running asyncio loop."""

    CAPABILITIES = CAPABILITIES
    UNCORRELATED_RESPONSE = UNCORRELATED_RESPONSE

    def __init__(
        self,
        options: CodexDriverOptions,
        events: DriverEvents | None = None,
        transport_factory: TransportFactory | None = None,
    ) -> None:
        if options.model is not None:
            meta.assert_model(options.model)
        assert_host_args(options.binary_args)
        if options.approval_policy is not None and options.approval_policy not in APPROVAL_POLICIES:
            raise ValueError("approvalPolicy must be one of: untrusted, on-request, never")
        if options.sandbox is not None and options.sandbox not in SANDBOXES:
            raise ValueError(
                "sandbox must be one of: read-only, workspace-write, danger-full-access"
            )
        timeout = options.turn_inactivity_timeout_ms
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not timeout > 0
            or timeout == float("inf")
        ):
            raise ValueError("turnInactivityTimeoutMs must be a positive finite number")
        # Revalidate trusted host values too, before asynchronous startup, from value-only copies.
        servers = mcp.read(json_codec.decode(json_codec.encode(options.mcp_servers)))
        self._disabled_mcp_servers = mcp.read_disabled(list(options.disabled_mcp_servers), servers)
        session = mcp.codex_session_config(servers, dict(options.mcp_tool_approval))
        self._mcp_config: dict[str, Any] | None = session["config"]
        self._mcp_env: dict[str, str] = session["env"]

        self._options = options
        self._events = events if events is not None else DriverEvents()
        self._transport_factory: TransportFactory = (
            transport_factory if transport_factory is not None else StdioCodexTransport
        )
        self._loop = None
        self._transport = None
        self._peer = None
        self._ready: asyncio.Future[None] | None = None
        self._started = False
        self._closed = False
        self._turn_in_flight = False
        self._session_update_sent = False
        self._thread_id = None
        self._active_turn = None
        self._current_model_id: str | None = None
        self._model_override: str | None = None
        self._queued_prompt: list[dict[str, Any]] | None = None
        self._completed_turns: dict[str, bool] = {}
        self._items = {}
        self._active_item_ids = {}
        self._message_deltas = {}
        self._reasoning_deltas = {}
        self._command_outputs = {}
        self._command_output_timers = {}
        self._pending_approvals = {}
        self._item_sequence = 0
        self._approval_sequence = 0
        self._image_sequence = 0
        self._image_directory: str | None = None
        self._image_files: list[str] = []
        self._withheld: list[str] = []
        self._pending_cancel: asyncio.Future[None] | None = None
        self._tasks: set[asyncio.Future[Any]] = set()
        self._deadline_timer: asyncio.TimerHandle | None = None
        self._deadline_expires_at = 0.0
        self._deadline_remaining_ms = 0.0

    def __repr__(self) -> str:
        return f"CodexDriver(thread={self._thread_id!r}, closed={self._closed})"

    # ----------------------------------------------------------------------------------------------- public surface

    async def ready(self) -> None:
        """Completes when startup has finished, successfully or not (a failure is reported through the events)."""
        if self._ready is not None:
            await asyncio.shield(self._ready)

    def cli_session_id(self) -> str | None:
        return self._thread_id

    def withheld_credentials(self) -> list[str]:
        return list(self._withheld)

    def process_tree(self) -> ProcessTree | None:
        return None if self._transport is None else self._transport.process_tree()

    def start(self) -> None:
        if self._started:
            raise RuntimeError("driver already started")
        self._loop = asyncio.get_running_loop()
        self._started = True
        resume = self._options.resume_session_id
        if resume is not None and not is_valid_cli_session_id(resume):
            self._problem("invalid resumeSessionId: rejected CLI session id shape", None)
            self._closed = True
            self._exit(1, None)
            return
        if resume is not None and _ACP_SESSION_ID.match(resume) is not None:
            self._problem(
                "refusing an ACP-minted session id; resume with the Codex id carried as "
                + meta.CLI_SESSION_ID,
                None,
            )
            self._exit(1, None)
            return
        self._ready = self._loop.create_task(self._startup())

    def prompt(self, content: str | list[dict[str, Any]]) -> None:
        if not self._started or self._closed:
            raise RuntimeError("driver is not started, or has exited")
        if self._turn_in_flight or self._queued_prompt is not None:
            raise RuntimeError("Codex turn already in flight")
        turn_input: list[dict[str, Any]] = []
        for block in prompt.blocks(content, CAPABILITIES["promptBlocks"]):
            kind = prompt.block_kind(block)
            if kind == "text":
                turn_input.append({"type": "text", "text": block["text"]})
            elif kind == "image":
                turn_input.append({"type": "localImage", "path": self._write_image(block)})
            else:
                resource = block.get("resource")
                if not isinstance(resource, dict):
                    raise RuntimeError("checked resource prompt lost its fields")
                turn_input.append({"type": "text", "text": prompt.file_as_text(resource)})
        self._turn_in_flight = True
        if self._peer is None or self._thread_id is None:
            self._queued_prompt = turn_input
            return
        self._start_turn(turn_input)

    async def cancel(self) -> None:
        if self._closed or not self._turn_in_flight:
            return
        if self._queued_prompt is not None:
            self._queued_prompt = None
            self._finish_turn(TurnOutcome("cancelled", False, "cancelled before start"))
            return
        if self._active_turn is not None:
            await self._interrupt(self._active_turn)
            return
        if self._pending_cancel is None:
            self._pending_cancel = self._require_loop().create_future()
        await asyncio.shield(self._pending_cancel)

    def end_input(self) -> None:
        """Codex takes one turn at a time over a live connection: there is no input stream to close."""

    def kill(self) -> None:
        self._shutdown()

    async def stop(self, grace_ms: int = 5000) -> StopVerdict:
        verdict: Awaitable[StopVerdict] | None = None
        if self._transport is not None:
            verdict = asyncio.ensure_future(self._transport.stop(grace_ms))
        self._shutdown(close_transport=False)
        return StopVerdict(True, True, 0, True) if verdict is None else await verdict

    async def model_state(self) -> dict[str, Any]:
        if not self._started:
            raise RuntimeError("driver is not started")
        await self.ready()
        available: list[dict[str, Any]] = []
        cursor: str | None = None
        # Mirrors the pinned reference. G-99 tracks the catalog paging limitation.
        for _ in range(_MODEL_PAGES):
            result = await self._require_peer().request(
                "model/list", {"cursor": cursor, "includeHidden": False}
            )
            available.extend(models.codex_models_of(result))
            following = result.get("nextCursor") if isinstance(result, dict) else None
            cursor = following if isinstance(following, str) and following != "" else None
            if cursor is None:
                break
        current = self._current_model_id
        if current is None:
            current = next(
                (model["modelId"] for model in available if model.get("isDefault") is True), None
            )
        return {"availableModels": available, "currentModelId": current}

    async def set_model(self, model_id: str) -> None:
        self._model_override = meta.assert_model(model_id)
        self._current_model_id = self._model_override

    # ------------------------------------------------------------------------------------------------------ startup

    async def _startup(self) -> None:
        try:
            await self._connect()
        except Exception as cause:  # noqa: BLE001  (any startup failure ends the session, reported structurally)
            self._problem(safe_error("Codex app-server startup failed", cause), None)
            self._finish_turn(TurnOutcome(None, True, "app-server startup failed"))
            self._shutdown()

    async def _connect(self) -> None:
        parent: Any = self._options.parent_env
        if parent is None:
            parent = os.environ
        keyed = ApiKeyHome.check("codex", self._options.credentials, parent)
        built = child_env.build(
            parent,
            ["CODEX_HOME", "CODEX_CONFIG_DIR", "XDG_CONFIG_HOME", *self._options.allow_env],
            {**(keyed.environment("codex") if keyed is not None else {}), **self._mcp_env},
        )
        self._withheld = list(built.withheld)
        handlers = CodexTransportHandlers(
            on_frame=self._receive,
            on_stderr=self._stderr,
            on_problem=self._problem,
            on_exit=self._on_exit,
        )
        transport = GuardedCodexTransport(
            self._transport_factory(
                CodexTransportOptions(
                    self._options.cwd,
                    built.env,
                    self._options.binary,
                    tuple(self._options.binary_args),
                ),
                handlers,
            )
        )
        self._transport = transport
        # G-299: a reply this peer cannot correlate may echo our input, private paths or provider error data. Its
        # body, id and problem text are never forwarded; only a fixed reason and a fixed frame.
        self._peer = JsonRpcPeer(
            transport.send,
            lambda _problem, _frame: self._unmapped(
                UNCORRELATED_RESPONSE, {"type": "rpc_response_gap"}
            ),
        )
        await transport.start()
        peer = self._require_peer()
        await peer.request("initialize", {"clientInfo": dict(CLIENT_INFO), "capabilities": {}})
        peer.notify("initialized")
        if keyed is not None:
            await self._login_with_api_key(peer, keyed)
        config = await self._thread_config(peer)
        params: dict[str, Any] = {"cwd": self._options.cwd}
        if config is not None:
            params["config"] = config
        if self._options.sandbox is not None:
            params["sandbox"] = self._options.sandbox
        if self._options.model is not None:
            params["model"] = self._options.model
        resume = self._options.resume_session_id
        if resume is None:
            params["approvalPolicy"] = self._options.approval_policy or "on-request"
            result = await peer.request("thread/start", params)
            thread_id = _thread_id_of(result)
            if thread_id is None or thread_id == "":
                raise RuntimeError("thread/start response did not contain thread.id")
        else:
            params["threadId"] = resume
            params["excludeTurns"] = True
            if self._options.approval_policy is not None:
                params["approvalPolicy"] = self._options.approval_policy
            result = await peer.request("thread/resume", params)
            thread_id = _thread_id_of(result)
            if thread_id is None or thread_id == "" or thread_id != resume:
                raise RuntimeError("thread/resume did not return the requested Codex thread id")
        self._set_thread_id(thread_id)
        model = result.get("model") if isinstance(result, dict) else None
        self._report_model(model if isinstance(model, str) else None)
        if resume is not None:
            await self._replay_history()
        try:
            self._emit_rate_limit(await peer.request("account/rateLimits/read", {}))
        except Exception as cause:  # noqa: BLE001  (a missing rate limit is reported, never fatal)
            self._unmapped(
                safe_error("account/rateLimits/read failed", cause),
                {"method": "account/rateLimits/read"},
            )
        queued = self._queued_prompt
        self._queued_prompt = None
        if queued is not None:
            self._start_turn(queued)

    async def _login_with_api_key(self, peer: JsonRpcPeer, keyed: ApiKeyHome) -> None:
        try:
            result = await peer.request(
                "account/login/start", {"type": "apiKey", "apiKey": keyed.key()}
            )
        except Exception:  # noqa: BLE001  (every failure is the same refusal, with nothing of the cause)
            # A provider error may echo the key: never chain it, never surface its message.
            raise RuntimeError("Codex refused the API key login") from None
        if not isinstance(result, dict) or result.get("type") != "apiKey":
            raise RuntimeError("Codex did not confirm the API key login")

    async def _thread_config(self, peer: JsonRpcPeer) -> dict[str, Any] | None:
        config = self._mcp_config
        bindings = list(self._mcp_env)
        if not self._disabled_mcp_servers and not bindings:
            return config
        response = await peer.request(
            "config/read", {"cwd": self._options.cwd, "includeLayers": False}
        )
        effective = response.get("config") if isinstance(response, dict) else None
        if not isinstance(effective, dict):
            raise RuntimeError(  # noqa: TRY004  (a provider answer, not a caller's argument)
                "Codex did not return effective MCP configuration"
            )
        if self._disabled_mcp_servers:
            inherited = effective.get("mcp_servers", {})
            # An explicit null is invalid, unlike an absent dictionary.
            if not isinstance(inherited, dict):
                raise RuntimeError("Codex returned invalid inherited MCP configuration")
            config = mcp.codex_disabled_config(config, self._disabled_mcp_servers, inherited)
        if bindings:
            config = mcp.codex_shell_policy(
                config if config is not None else {},
                bindings,
                effective.get("shell_environment_policy"),
            )
        return config

    # -------------------------------------------------------------------------------------------------------- turns

    def _write_image(self, block: dict[str, Any]) -> str:
        if self._image_directory is None:
            self._image_directory = private_directory.create("prism-acp-codex-")
        mime = block.get("mimeType")
        data = block.get("data")
        if not isinstance(mime, str) or not isinstance(data, str):
            raise RuntimeError("checked image prompt lost its fields")  # noqa: TRY004  (an invariant)
        self._image_sequence += 1
        extension = _IMAGE_EXTENSIONS.get(mime, "img")
        path = os.path.join(self._image_directory, f"prompt-{self._image_sequence}.{extension}")
        try:
            descriptor = os.open(
                path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600
            )
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(base64.b64decode(data))
            os.chmod(path, 0o600)
        except (OSError, ValueError):
            raise RuntimeError("failed to create a private Codex prompt image") from None
        self._image_files.append(path)
        return path

    def _start_turn(self, turn_input: list[dict[str, Any]]) -> None:
        thread_id = self._thread_id
        if thread_id is None:
            self._queued_prompt = turn_input
            return
        self._begin_turn_deadline()
        params: dict[str, Any] = {
            "threadId": thread_id,
            "cwd": self._options.cwd,
            "input": turn_input,
        }
        if self._model_override is not None:
            params["model"] = self._model_override
        self._spawn(self._run_turn_start(params))

    async def _run_turn_start(self, params: dict[str, Any]) -> None:
        try:
            value = await self._require_peer().request("turn/start", params)
        except Exception as cause:  # noqa: BLE001  (reported structurally; the turn ends as an error)
            self._problem(safe_error("Codex turn/start failed", cause), None)
            self._finish_turn(TurnOutcome(None, True, "turn/start failed"))
            return
        turn = value.get("turn") if isinstance(value, dict) else None
        turn_id = turn.get("id") if isinstance(turn, dict) else None
        if isinstance(turn_id, str) and turn_id not in self._completed_turns:
            self._active_turn = turn_id
            self._touch_turn_deadline()
            self._send_pending_cancel(turn_id)

    async def _interrupt(self, turn_id: str) -> None:
        if self._thread_id is None:
            return
        try:
            await self._require_peer().request(
                "turn/interrupt", {"threadId": self._thread_id, "turnId": turn_id}
            )
        except Exception as cause:  # noqa: BLE001  (re-raised as structural text only)
            raise RuntimeError(safe_error("Codex turn/interrupt failed", cause)) from None

    def _send_pending_cancel(self, turn_id: str) -> None:
        pending = self._pending_cancel
        self._pending_cancel = None
        if pending is None:
            return

        def settle(done: asyncio.Future[None]) -> None:
            if pending.done():
                return
            if done.cancelled():
                pending.cancel()
            elif done.exception() is not None:
                pending.set_exception(done.exception())  # type: ignore[arg-type]
            else:
                pending.set_result(None)

        self._spawn(self._interrupt(turn_id)).add_done_callback(settle)

    def _release_pending_cancel(self) -> None:
        pending = self._pending_cancel
        self._pending_cancel = None
        if pending is not None and not pending.done():
            pending.set_result(None)

    def _finish_turn(self, outcome: TurnOutcome, turn_id: str | None = None) -> None:
        turn_id = self._active_turn if turn_id is None else turn_id
        if turn_id is not None and turn_id in self._completed_turns:
            return
        if turn_id is not None:
            self._completed_turns[turn_id] = True
            if len(self._completed_turns) > _COMPLETED_TURNS_KEPT:
                del self._completed_turns[next(iter(self._completed_turns))]
        if not self._turn_in_flight and self._active_turn is None:
            return
        self._clear_turn_deadline()
        self._release_pending_cancel()
        self._active_turn = None
        self._turn_in_flight = False
        for pending in list(self._pending_approvals.values()):
            pending.resolved()
        self._items = {}
        self._active_item_ids = {}
        self._message_deltas = {}
        self._reasoning_deltas = {}
        self._clear_command_outputs()
        if self._events.on_turn_end is not None:
            self._events.on_turn_end(outcome)

    # ------------------------------------------------------------------------------------------------------ history

    async def _replay_history(self) -> None:
        cursor: str | None = None
        seen: set[str] = set()
        while True:
            if len(seen) >= _HISTORY_PAGES:
                self._unmapped(
                    "thread/turns/list exceeded the 10000-page safety limit",
                    {"method": "thread/turns/list"},
                )
                return
            params: dict[str, Any] = {
                "threadId": self._thread_id,
                "sortDirection": "asc",
                "itemsView": "notLoaded",
                "limit": 100,
            }
            if cursor is not None:
                params["cursor"] = cursor
            response = await self._require_peer().request("thread/turns/list", params)
            turns = response.get("data") if isinstance(response, dict) else None
            if not isinstance(turns, list):
                self._unmapped("thread/turns/list response omitted data array", response)
                return
            for turn in turns:
                turn_id = turn.get("id") if isinstance(turn, dict) else None
                if not isinstance(turn_id, str):
                    self._unmapped("thread/turns/list entry omitted id", turn)
                    continue
                await self._replay_turn_items(turn_id)
            cursor = self._next_cursor(response, "thread/turns/list", seen)
            if cursor is None:
                return

    async def _replay_turn_items(self, turn_id: str) -> None:
        cursor: str | None = None
        seen: set[str] = set()
        while True:
            if len(seen) >= _HISTORY_PAGES:
                self._unmapped(
                    "thread/items/list exceeded the 10000-page safety limit",
                    {"method": "thread/items/list"},
                )
                return
            params: dict[str, Any] = {
                "threadId": self._thread_id,
                "turnId": turn_id,
                "sortDirection": "asc",
                "limit": 100,
            }
            if cursor is not None:
                params["cursor"] = cursor
            response = await self._require_peer().request("thread/items/list", params)
            entries = response.get("data") if isinstance(response, dict) else None
            if not isinstance(entries, list):
                self._unmapped("thread/items/list response omitted data array", response)
                return
            for entry in entries:
                if not isinstance(entry, dict):
                    self._unmapped("thread/items/list entry was not an object", entry)
                    continue
                item = entry.get("item")
                self._map_item(item if isinstance(item, dict) else entry, True)
            cursor = self._next_cursor(response, "thread/items/list", seen)
            if cursor is None:
                return

    def _next_cursor(self, response: Any, method: str, seen: set[str]) -> str | None:
        following = response.get("nextCursor") if isinstance(response, dict) else None
        if following is None:
            return None
        if isinstance(following, str) and following != "":
            if following in seen:
                self._unmapped(method + " repeated a page cursor", {"method": method})
                return None
            seen.add(following)
            return following
        self._unmapped(method + " nextCursor expected a non-empty string or null", response)
        return None

    # ---------------------------------------------------------------------------------------------- shared helpers

    def _set_thread_id(self, value: Any) -> None:
        if not isinstance(value, str) or not is_valid_cli_session_id(value):
            self._problem("invalid thread.id: rejected Codex CLI session id shape", None)
            return
        if self._thread_id is not None and self._thread_id != value:
            self._unmapped(
                "Codex thread id changed during a session",
                {"previous": self._thread_id, "current": value},
            )
            return
        self._thread_id = value
        if self._session_update_sent:
            return
        self._session_update_sent = True
        self._emit(
            meta.with_meta(
                {
                    "sessionUpdate": "notice",
                    "notice": {"level": "debug", "message": "Codex session started"},
                },
                {meta.CLI_SESSION_ID: value},
            )
        )

    def _report_model(self, model: str | None) -> None:
        if model is None or model == "":
            return
        self._current_model_id = model
        self._emit(
            meta.with_meta(
                {"sessionUpdate": "notice", "notice": {"level": "debug", "message": "model"}},
                {meta.MODEL: model},
            )
        )

    def _emit(self, update: dict[str, Any]) -> None:
        if not self._closed and self._events.on_update is not None:
            self._events.on_update(update)

    def _unmapped(self, reason: str, frame: Any) -> None:
        self._emit(
            meta.with_meta(
                {"sessionUpdate": "notice", "notice": {"level": "debug", "message": reason}},
                {
                    meta.UNMAPPED_FRAME: {
                        "reason": reason,
                        "frame": strip_private_identifiers(frame),
                    }
                },
            )
        )

    def _problem(self, problem: str, recoverable: bool | None) -> None:
        if self._events.on_protocol_error is not None:
            self._events.on_protocol_error(problem, recoverable)

    def _stderr(self, line: str) -> None:
        if self._events.on_stderr is not None:
            self._events.on_stderr(line)

    def _exit(self, code: int | None, signal: str | None) -> None:
        if self._events.on_exit is not None:
            self._events.on_exit(code, signal)

    def _send_server_reply(self, frame: dict[str, Any]) -> None:
        try:
            if self._transport is not None:
                self._transport.send(frame)
        except Exception:  # noqa: BLE001  (a reply that cannot be written is reported, not raised)
            self._problem("could not answer Codex server request (transport unavailable)", None)

    def _require_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            raise RuntimeError("Codex driver has not started")
        return self._loop

    def _require_peer(self) -> JsonRpcPeer:
        if self._peer is None:
            raise RuntimeError("Codex App Server has not started")
        return self._peer

    def _spawn(self, work: Any) -> asyncio.Future[Any]:
        task: asyncio.Future[Any] = asyncio.ensure_future(work, loop=self._require_loop())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # --------------------------------------------------------------------------------------------------- shutdown

    def _shutdown(self, close_transport: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        self._release()
        if close_transport and self._transport is not None:
            self._transport.close()
        if self._peer is not None:
            self._peer.fail(RuntimeError("Codex driver stopped"))
        self._exit(None, "SIGTERM")

    def _on_exit(self, code: int | None, signal: str | None) -> None:
        if self._closed:
            return
        self._closed = True
        self._release()
        if self._peer is not None:
            self._peer.fail(RuntimeError("Codex app-server exited"))
        self._exit(code, signal)

    def _release(self) -> None:
        self._clear_turn_deadline()
        self._release_pending_cancel()
        self._remove_images()
        self._clear_command_outputs()
        pending: list[PendingApproval] = list(self._pending_approvals.values())
        for approval in pending:
            approval.cancel()

    def _remove_images(self) -> None:
        directory = self._image_directory
        self._image_directory = None
        if directory is not None and not private_directory.remove(directory, *self._image_files):
            self._problem("failed to remove the temporary Codex prompt-image directory", True)
        self._image_files = []

    # ------------------------------------------------------------------------------------------- turn deadline

    def _note_turn_activity(self, method: str | None, value: Any) -> None:
        if not self._turn_in_flight:
            return
        turn_id = _string(value, "turnId")
        if turn_id is None:
            turn_id = _string(value.get("item") if isinstance(value, dict) else None, "turnId")
        if turn_id is None:
            turn_id = _string(value.get("turn") if isinstance(value, dict) else None, "id")
        if turn_id is not None:
            if self._active_turn is None or turn_id == self._active_turn:
                self._touch_turn_deadline()
            return
        if method == "thread/status/changed" or (
            method is not None and method.startswith(("turn/", "item/"))
        ):
            self._touch_turn_deadline()

    def _begin_turn_deadline(self) -> None:
        self._deadline_remaining_ms = float(self._options.turn_inactivity_timeout_ms)
        self._schedule_turn_deadline()

    def _touch_turn_deadline(self) -> None:
        if self._turn_in_flight and not self._has_outstanding_work():
            self._deadline_remaining_ms = float(self._options.turn_inactivity_timeout_ms)
            self._schedule_turn_deadline()

    def _pause_turn_deadline(self) -> None:
        if self._deadline_timer is None:
            return
        now = self._require_loop().time() * 1000
        self._deadline_remaining_ms = max(0.0, self._deadline_expires_at - now)
        self._deadline_timer.cancel()
        self._deadline_timer = None

    def _resume_turn_deadline_if_ready(self, reset: bool = False) -> None:
        if not self._turn_in_flight or self._has_outstanding_work():
            return
        if reset:
            self._deadline_remaining_ms = float(self._options.turn_inactivity_timeout_ms)
        self._schedule_turn_deadline()

    def _schedule_turn_deadline(self) -> None:
        if not self._turn_in_flight or self._has_outstanding_work() or self._closed:
            return
        loop = self._require_loop()
        if self._deadline_timer is not None:
            self._deadline_timer.cancel()
        self._deadline_expires_at = loop.time() * 1000 + self._deadline_remaining_ms
        self._deadline_timer = loop.call_later(
            self._deadline_remaining_ms / 1000, self._deadline_expired
        )

    def _deadline_expired(self) -> None:
        self._deadline_timer = None
        if not self._turn_in_flight or self._has_outstanding_work():
            return
        timeout = self._options.turn_inactivity_timeout_ms
        self._emit(
            {
                "sessionUpdate": "notice",
                "notice": {
                    "level": "warning",
                    "message": "Codex turn inactivity deadline expired after "
                    + _js.number_to_string(timeout)
                    + " ms.",
                },
            }
        )
        self._unmapped(
            "Codex turn deadline expired", {"method": "turn deadline", "timeoutMs": timeout}
        )
        self._finish_turn(TurnOutcome(None, True, "turn deadline"))

    def _clear_turn_deadline(self) -> None:
        if self._deadline_timer is not None:
            self._deadline_timer.cancel()
        self._deadline_timer = None
        self._deadline_remaining_ms = 0.0
        self._deadline_expires_at = 0.0

    def _has_outstanding_work(self) -> bool:
        return bool(self._pending_approvals) or bool(self._active_item_ids)


def _thread_id_of(result: Any) -> str | None:
    thread = result.get("thread") if isinstance(result, dict) else None
    value = thread.get("id") if isinstance(thread, dict) else None
    return value if isinstance(value, str) else None


def _string(value: Any, key: str) -> str | None:
    found = value.get(key) if isinstance(value, dict) else None
    return found if isinstance(found, str) else None
