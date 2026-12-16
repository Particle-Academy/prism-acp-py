"""The driver's end of the permission-prompt channel. Ported from prism-acp-php 0.2.0 ``ApprovalServer``.

Bound (synchronously) before Claude starts, on 127.0.0.1 with an ephemeral port, it answers each hook call with the
client's decision. The wire is this package's own, between its hook and this server: the token line, then the hook
input, then end-of-stream; the answer is a status line, then the JSON the hook prints.

- A request without the session's 256-bit token (compared in constant time) is refused ``401``.
- A body that is not a JSON object: ``400``. One over the bound: ``413``.
- A request that does not arrive in full within the read deadline: ``408``.
- A decision still pending at the wait deadline: ``200`` with a cancellation, which denies; the late answer is never
  written, because the connection is gone.
- Anything that is not a :class:`PermissionOutcome` (a handler that failed or answered something else) is a
  cancellation, which denies.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import secrets
import socket
from collections.abc import Awaitable, Callable
from typing import Any

from .. import json_codec
from ..agent.events import PermissionOutcome
from . import approvals

#: The hook refuses input over 1,000,000 bytes; the token line rides on top.
MAX_REQUEST_BYTES = 1_000_000 + 64 + 1

#: A hook writes its whole request at once. One that dribbles is cut off long before a person's wait is over.
READ_SECONDS = 30.0

#: Connections answered at once. The channel serves one CLI; a flood is refused, which the hook reads as a block.
MAX_CONNECTIONS = 64

_WRITE_SECONDS = 5.0

Ask = Callable[[dict[str, Any]], Awaitable[Any]]


class ApprovalServer:
    def __init__(
        self,
        ask: Ask,
        timeout_seconds: int = approvals.WAIT_SECONDS,
        read_seconds: float = READ_SECONDS,
    ) -> None:
        self._ask = ask
        self._timeout = approvals.wait_seconds(timeout_seconds)
        self._read_seconds = min(float(read_seconds), float(self._timeout))
        self._token = secrets.token_hex(32)
        self._socket: socket.socket | None = None
        self._server: asyncio.AbstractServer | None = None
        self._starting: asyncio.Task[None] | None = None
        self._handlers: set[asyncio.Task[None]] = set()
        self._closed = False

    def listen(self) -> dict[str, str]:
        """Bind now, so the channel exists before the CLI is started, and say what the hook needs.

        Must be called on a running loop. Connections queue in the listen backlog until the server starts accepting.
        """
        loop = asyncio.get_running_loop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", 0))
            sock.listen(MAX_CONNECTIONS)
            sock.setblocking(False)
        except OSError:
            sock.close()
            raise RuntimeError("the permission-prompt channel could not be opened") from None
        self._socket = sock
        port = sock.getsockname()[1]
        self._starting = loop.create_task(self._serve(sock))
        return {"socket": f"127.0.0.1:{port}", "token": self._token}

    @property
    def token(self) -> str:
        return self._token

    async def _serve(self, sock: socket.socket) -> None:
        server = await asyncio.start_server(self._connection, sock=sock, limit=MAX_REQUEST_BYTES)
        if self._closed:
            server.close()
            return
        self._server = server

    def close(self) -> None:
        """Stop accepting, and drop every connection: a hook whose answer was not written blocks its tool call."""
        self._closed = True
        if self._starting is not None and not self._starting.done():
            self._starting.cancel()
        if self._server is not None:
            self._server.close()
            self._server = None
        if self._socket is not None:
            with contextlib.suppress(OSError):
                self._socket.close()
            self._socket = None
        for task in list(self._handlers):
            task.cancel()

    async def _connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if self._closed or len(self._handlers) >= MAX_CONNECTIONS or task is None:
            writer.close()
            return
        self._handlers.add(task)
        try:
            status, outcome = await self._decide(reader)
            if self._closed:
                return
            body = (
                ""
                if outcome is None
                else json_codec.encode({"hookSpecificOutput": approvals.decision_for(outcome)})
            )
            writer.write((status + "\n" + body).encode("utf-8", "surrogatepass"))
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.drain(), _WRITE_SECONDS)
        except (asyncio.CancelledError, Exception):  # noqa: BLE001, S110  (no answer written: the hook blocks)
            pass
        finally:
            self._handlers.discard(task)
            writer.close()

    async def _decide(self, reader: asyncio.StreamReader) -> tuple[str, PermissionOutcome | None]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout
        try:
            request = await asyncio.wait_for(self._read(reader), self._read_seconds)
        except asyncio.TimeoutError:
            return "408", None
        if request is None:
            return "413", None
        line, newline, rest = request.partition(b"\n")
        presented = line if newline else request
        if not hmac.compare_digest(presented, self._token.encode("ascii")):
            return "401", None
        try:
            hook_input = json_codec.decode(rest.decode("utf-8", "strict"))
        except ValueError:
            hook_input = None
        if not isinstance(hook_input, dict):
            return "400", None
        try:
            pending = asyncio.ensure_future(self._ask(hook_input))
        except Exception:  # noqa: BLE001  (fail closed)
            return "200", PermissionOutcome.cancelled()
        try:
            outcome = await asyncio.wait_for(pending, max(0.0, deadline - loop.time()))
        except Exception:  # noqa: BLE001  (fail closed)
            # A timeout, or a handler that failed: a cancellation, which denies.
            return "200", PermissionOutcome.cancelled()
        return "200", outcome if isinstance(
            outcome, PermissionOutcome
        ) else PermissionOutcome.cancelled()

    async def _read(self, reader: asyncio.StreamReader) -> bytes | None:
        """The whole request, or None when it exceeds the bound."""
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await reader.read(65536)
            if not chunk:
                return b"".join(chunks)
            total += len(chunk)
            if total > MAX_REQUEST_BYTES:
                return None
            chunks.append(chunk)
