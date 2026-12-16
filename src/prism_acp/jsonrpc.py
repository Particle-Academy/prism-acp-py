"""A bidirectional JSON-RPC 2.0 peer, ported from prism-acp-ts ``src/jsonrpc.ts``.

ACP is symmetric: the client calls ``session/prompt`` on the agent and the agent calls ``session/request_permission``
back on the client. Both sides send requests and both answer them, so this is a peer. It is transport-agnostic: it
is given a ``send`` callback and fed parsed frames.

Four decisions, each pinned because the alternative hangs:

- An inbound request with no handler gets a JSON-RPC error, never silence: silence parks the far side forever.
- A handler that raises still produces a response.
- Transport death rejects EVERY in-flight request (:meth:`JsonRpcPeer.fail`).
- Correlation is strictly by id, with no ordering assumption. A response for an id that is not outstanding (never
  sent, or a DUPLICATE for one already settled) is reported, never delivered.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Awaitable, Callable
from typing import Any

from . import _js

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

_ABSENT: Any = object()

RequestHandler = Callable[[Any], Any]
NotificationHandler = Callable[[Any], None]


class RpcError(Exception):
    """An error a handler raises to control the code the peer sends."""

    def __init__(self, code: int, message: str, data: Any = _ABSENT) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    @property
    def has_data(self) -> bool:
        return self.data is not _ABSENT


class RpcTimeoutError(Exception):
    """A reply deadline says nothing about whether the remote side consumed the request."""

    def __init__(self) -> None:
        super().__init__("RPC reply deadline exceeded")


class JsonRpcPeer:
    def __init__(
        self,
        send: Callable[[Any], None],
        on_protocol_error: Callable[[str, Any], None] | None = None,
    ) -> None:
        self._send = send
        self._on_protocol_error = on_protocol_error
        self._requests: dict[str, RequestHandler] = {}
        self._notifications: dict[str, NotificationHandler] = {}
        self._pending: dict[str, tuple[asyncio.Future[Any], str]] = {}
        self._next_id = 1
        self._failure: BaseException | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    def handle(self, method: str, handler: RequestHandler) -> JsonRpcPeer:
        """Register a handler for an inbound request. It may be a plain function or a coroutine function."""
        self._requests[method] = handler
        return self

    def on_notify(self, method: str, handler: NotificationHandler) -> JsonRpcPeer:
        self._notifications[method] = handler
        return self

    @property
    def failed(self) -> bool:
        return self._failure is not None

    @property
    def in_flight(self) -> int:
        """How many outbound requests are awaiting a response."""
        return len(self._pending)

    async def request(
        self, method: str, params: Any = _ABSENT, timeout_ms: float | None = None
    ) -> Any:
        """Send a request and return its result. Raises :class:`RpcError` for an error reply."""
        if self._failure is not None:
            raise self._failure
        if timeout_ms is not None and (not math.isfinite(timeout_ms) or timeout_ms <= 0):
            raise ValueError("RPC timeout must be positive")
        request_id = self._next_id
        self._next_id += 1
        key = str(request_id)
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[key] = (future, method)
        try:
            self._send(_payload(method, params, request_id))
        except BaseException:
            # A transport that refuses the write must not leave the caller waiting on a request never sent.
            self._pending.pop(key, None)
            raise
        if timeout_ms is None:
            return await future
        try:
            return await asyncio.wait_for(asyncio.shield(future), timeout_ms / 1000)
        except asyncio.TimeoutError:
            self._pending.pop(key, None)
            if not future.done():
                future.cancel()
            raise RpcTimeoutError() from None

    def notify(self, method: str, params: Any = _ABSENT) -> None:
        if self._failure is not None:
            raise self._failure
        self._send(_payload(method, params, None))

    def receive(self, frame: Any) -> Awaitable[None]:
        """Feed one inbound frame, already parsed. Returns an awaitable that completes when a request has answered,
        for a caller that wants to wait; every path responds on its own either way."""
        if not isinstance(frame, dict):
            self._protocol_error("frame is not a JSON-RPC object", frame)
            return _done()
        frame_id = frame.get("id", _ABSENT)
        has_id = isinstance(frame_id, str) or _js.is_number(frame_id)
        method = frame.get("method")
        if isinstance(method, str) and has_id:
            task = asyncio.get_running_loop().create_task(self._on_request(method, frame, frame_id))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return task
        if isinstance(method, str):
            self._on_notification(method, frame)
        elif has_id:
            self._on_response(frame, frame_id)
        else:
            self._protocol_error("frame has neither a method nor an id", frame)
        return _done()

    def fail(self, reason: BaseException) -> None:
        """Abandon the peer: reject every in-flight request with the same reason, and refuse new ones."""
        if self._failure is not None:
            return
        self._failure = reason
        pending = list(self._pending.values())
        self._pending.clear()
        for future, method in pending:
            if not future.done():
                error = RuntimeError(f"{method}: {reason}")
                error.__cause__ = reason
                future.set_exception(error)

    async def _on_request(self, method: str, frame: dict[str, Any], request_id: Any) -> None:
        handler = self._requests.get(method)
        if handler is None:
            self._safe_send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": METHOD_NOT_FOUND, "message": f"method not found: {method}"},
                }
            )
            return
        try:
            result = handler(frame.get("params"))
            if inspect.isawaitable(result):
                result = await result
            self._safe_send({"jsonrpc": "2.0", "id": request_id, "result": result})
        except RpcError as cause:
            error: dict[str, Any] = {"code": cause.code, "message": cause.message}
            if cause.has_data:
                error["data"] = cause.data
            self._safe_send({"jsonrpc": "2.0", "id": request_id, "error": error})
        except Exception as cause:  # noqa: BLE001 - a raising handler must still answer
            self._safe_send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": INTERNAL_ERROR, "message": str(cause)},
                }
            )

    def _safe_send(self, message: dict[str, Any]) -> None:
        try:
            self._send(message)
        except Exception as cause:  # noqa: BLE001 - a failed write is reported, never raised into the loop
            self._protocol_error(f"reply could not be sent: {type(cause).__name__}", None)

    def _on_notification(self, method: str, frame: dict[str, Any]) -> None:
        handler = self._notifications.get(method)
        if handler is None:
            # No reply exists for a notification, so it is surfaced locally instead.
            self._protocol_error(f"unhandled notification: {method}", frame)
            return
        try:
            handler(frame.get("params"))
        except Exception as cause:  # noqa: BLE001 - surfaced as a protocol error, as the reference does
            self._protocol_error(f"notification handler threw: {cause}", frame)

    def _on_response(self, frame: dict[str, Any], frame_id: Any) -> None:
        key = frame_id if isinstance(frame_id, str) else _js.number_to_string(frame_id)
        entry = self._pending.pop(key, None)
        if entry is None:
            # Never sent, or a duplicate for one already settled: the two sides disagree about what is outstanding.
            self._protocol_error(f"response for unknown id: {key}", frame)
            return
        future, _method = entry
        if future.done():
            return
        error = frame.get("error")
        if isinstance(error, dict):
            code = error.get("code")
            message = error.get("message")
            future.set_exception(
                RpcError(
                    int(code) if _js.is_safe_integer(code) else INTERNAL_ERROR,
                    message if isinstance(message, str) else "unknown RPC error",
                    error.get("data", _ABSENT),
                )
            )
            return
        future.set_result(frame.get("result"))

    def _protocol_error(self, problem: str, frame: Any) -> None:
        if self._on_protocol_error is not None:
            self._on_protocol_error(problem, frame)


def _payload(method: str, params: Any, request_id: int | None) -> dict[str, Any]:
    # In the reference's key order: jsonrpc, method, then id. Params omitted rather than sent as null.
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if request_id is not None:
        message["id"] = request_id
    if params is not _ABSENT:
        message["params"] = params
    return message


def _done() -> Awaitable[None]:
    future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    future.set_result(None)
    return future
