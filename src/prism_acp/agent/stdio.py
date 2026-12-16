"""Serve the ACP agent over a pipe: the client spawns the agent and they exchange NDJSON on its stdin and stdout.

The lines that join :class:`~prism_acp.ndjson.NdjsonFramer`, :class:`~prism_acp.jsonrpc.JsonRpcPeer` and
:class:`~prism_acp.agent.acp_agent.AcpAgent` to a pair of byte streams. Ported from prism-acp-ts ``src/acp/stdio.ts``
(through the PHP port's ``Stdio``); the streams are parameters, so the whole surface can be driven in a test.

The PHP port relays stdin through a contained helper process, because PHP's ``stream_select`` cannot wait on a
Windows pipe. Python needs no relay: a daemon thread blocks on the input and hands each chunk to the event loop.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, BinaryIO

from ..jsonrpc import JsonRpcPeer
from ..ndjson import Frame, NdjsonFramer, encode_line
from .acp_agent import AcpAgent

#: The most read from the input at once.
CHUNK_BYTES = 65536


@dataclass
class Served:
    agent: AcpAgent
    peer: JsonRpcPeer
    #: Settles when the client's input has ended and every session has been told to stop.
    closed: asyncio.Future[None]


def serve(
    input_stream: BinaryIO,
    output_stream: BinaryIO,
    agent: Callable[[JsonRpcPeer], AcpAgent],
    on_protocol_error: Callable[[str], None] | None = None,
) -> Served:
    """Serve one client on ``input_stream`` and ``output_stream`` (binary). Call from a running event loop."""
    loop = asyncio.get_running_loop()
    write_lock = threading.Lock()

    def send(message: Any) -> None:
        data = encode_line(message).encode("utf-8", "surrogatepass")
        with write_lock:
            try:
                output_stream.write(data)
                output_stream.flush()
            except (OSError, ValueError) as cause:
                raise RuntimeError("the client's input is closed") from cause

    def peer_problem(problem: str, _frame: Any) -> None:
        if on_protocol_error is not None:
            on_protocol_error(problem)

    peer = JsonRpcPeer(send=send, on_protocol_error=peer_problem)
    served = agent(peer)
    connection = _Connection(input_stream, peer, served, on_protocol_error, loop)
    return Served(served, peer, connection.closed)


class _Connection:
    """One client's input, delivered to the peer as frames until it ends."""

    def __init__(
        self,
        input_stream: BinaryIO,
        peer: JsonRpcPeer,
        agent: AcpAgent,
        on_protocol_error: Callable[[str], None] | None,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._input = input_stream
        self._peer = peer
        self._agent = agent
        self._on_protocol_error = on_protocol_error
        self._loop = loop
        self._framer = NdjsonFramer()
        self._finishing = False
        self.closed: asyncio.Future[None] = loop.create_future()
        threading.Thread(target=self._read, name="prism-acp-stdin", daemon=True).start()

    def _read(self) -> None:
        read = getattr(self._input, "read1", None) or self._input.read
        while True:
            try:
                chunk = read(CHUNK_BYTES)
            except (OSError, ValueError):
                self._post(self._finish, False, "client input failed")
                return
            if not chunk:
                self._post(self._finish, True, "client disconnected")
                return
            self._post(self._push, bytes(chunk))

    def _post(self, callback: Callable[..., None], *args: Any) -> None:
        try:
            self._loop.call_soon_threadsafe(callback, *args)
        except RuntimeError:
            # The loop has closed: nobody is left to serve.
            pass

    def _push(self, chunk: bytes) -> None:
        if not self._finishing:
            self._deliver(self._framer.push(chunk))

    def _deliver(self, frames: list[Frame]) -> None:
        for frame in frames:
            if not frame.ok:
                # The size, never the content: a line that is not JSON may be anything.
                message = frame.error.message if frame.error is not None else None
                if self._on_protocol_error is not None:
                    self._on_protocol_error(message or "NDJSON frame could not be read")
                continue
            self._peer.receive(frame.value)

    def _finish(self, flush: bool, reason: str) -> None:
        if self._finishing:
            return
        self._finishing = True
        # Flush first: a client's last message may have no trailing newline.
        if flush:
            self._deliver(self._framer.end())
        # A request just delivered is handled by a task the loop has queued; closing after it, not before, lets that
        # handler reach its driver first, as it does in the reference, where the handler runs at once.
        self._loop.call_soon(self._close, reason)

    def _close(self, reason: str) -> None:
        # Every session's agent outlives this stream unless it is told otherwise.
        self._agent.close_all()
        self._peer.fail(RuntimeError(reason))
        self.closed.set_result(None)
