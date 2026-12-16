"""How the Codex driver reaches an App Server: a transport carries JSON-RPC frames both ways.

:class:`StdioCodexTransport` runs ``codex app-server --listen stdio://`` inside the same contained provider process as
the Claude driver, with no shell. :class:`GuardedCodexTransport` wraps whatever transport an embedder supplies, so
every frame the driver writes passes the remote-control check first.
"""

from __future__ import annotations

import codecs
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .. import _js
from ..ndjson import Frame, NdjsonFramer
from ..process import provider as process
from ..process.provider import ProcessTree, ProviderProcess, StopVerdict
from . import remote_control
from .payload import tail

#: How much stderr is held while waiting for a newline, in UTF-16 units.
STDERR_BUFFER_UNITS = 64_000


@dataclass(frozen=True)
class CodexTransportHandlers:
    on_frame: Callable[[Any], None]
    on_stderr: Callable[[str], None]
    #: A problem; ``recoverable`` True means one frame was lost and the session goes on, None makes no claim.
    on_problem: Callable[[str, bool | None], None]
    on_exit: Callable[[int | None, str | None], None]


@dataclass(frozen=True)
class CodexTransportOptions:
    cwd: str
    env: Mapping[str, str]
    binary: str = "codex"
    binary_args: tuple[str, ...] | list[str] = ()

    def __repr__(self) -> str:
        return f"CodexTransportOptions(cwd={self.cwd!r}, binary={self.binary!r}, env=<{len(self.env)} names>)"


TransportFactory = Callable[[CodexTransportOptions, CodexTransportHandlers], "CodexTransport"]


@runtime_checkable
class CodexTransport(Protocol):
    async def start(self) -> None: ...

    def send(self, frame: Any) -> None: ...

    def close(self) -> None: ...

    async def stop(self, grace_ms: int = 5000) -> StopVerdict: ...

    def process_tree(self) -> ProcessTree | None: ...


class GuardedCodexTransport:
    """Every frame passes :func:`remote_control.checked_frame` before the inner transport sees it."""

    def __init__(self, inner: CodexTransport) -> None:
        self._inner = inner

    async def start(self) -> None:
        await self._inner.start()

    def send(self, frame: Any) -> None:
        self._inner.send(remote_control.checked_frame(frame))

    def close(self) -> None:
        self._inner.close()

    async def stop(self, grace_ms: int = 5000) -> StopVerdict:
        return await self._inner.stop(grace_ms)

    def process_tree(self) -> ProcessTree | None:
        return self._inner.process_tree()


class StdioCodexTransport:
    """App Server over stdio, in a contained process tree. Stderr is never forwarded as text: only its line lengths,
    because a provider's stderr can carry a key, a path or a prompt."""

    def __init__(self, options: CodexTransportOptions, handlers: CodexTransportHandlers) -> None:
        self._options = options
        self._handlers = handlers
        self._framer = NdjsonFramer()
        self._stderr_text = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._provider: ProviderProcess | None = None
        self._started = False
        self._closing = False
        self._stderr_overflow_reported = False
        self._stderr_buffer = ""
        self._exit_code: int | None = None

    async def start(self) -> None:
        if self._started:
            raise RuntimeError("Codex transport already started")
        remote_control.assert_host_args(self._options.binary_args)
        self._started = True
        self._provider = process.launch(
            self._options.binary,
            [*self._options.binary_args, "app-server", "--listen", "stdio://"],
            self._options.cwd,
            self._options.env,
            on_stdout=lambda data: self._frames(self._framer.push(data)),
            on_stderr=lambda data: self._stderr(self._stderr_text.decode(data, final=False)),
            on_exited=self._on_exited,
            on_closed=self._on_closed,
        )

    def send(self, frame: Any) -> None:
        line = remote_control.encoded_frame(frame)
        if self._provider is None or self._provider.closed or self._closing:
            raise RuntimeError("Codex app-server stdin is not open")
        self._provider.write(line.encode("utf-8"))

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._provider is not None:
            self._provider.close_input()
            self._provider.kill()

    async def stop(self, grace_ms: int = 5000) -> StopVerdict:
        self._closing = True
        if self._provider is not None:
            return await self._provider.stop(grace_ms)
        return StopVerdict(True, True, 0, True)

    def process_tree(self) -> ProcessTree | None:
        return None if self._provider is None else self._provider.tree

    def _on_exited(self, code: int) -> None:
        self._exit_code = code

    def _on_closed(self) -> None:
        self._closing = True
        self._frames(self._framer.end())
        self._stderr(self._stderr_text.decode(b"", final=True))
        self._handlers.on_exit(self._exit_code, None)

    def _frames(self, frames: list[Frame]) -> None:
        for frame in frames:
            if frame.ok:
                self._handlers.on_frame(frame.value)
            else:
                message = frame.error.message if frame.error is not None else None
                self._handlers.on_problem(message or "invalid Codex frame", True)

    def _stderr(self, text: str) -> None:
        self._stderr_buffer += text
        if _js.length(self._stderr_buffer) > STDERR_BUFFER_UNITS:
            if not self._stderr_overflow_reported:
                self._stderr_overflow_reported = True
                self._handlers.on_problem(
                    f"Codex stderr buffer exceeded {STDERR_BUFFER_UNITS} characters", None
                )
            self._stderr_buffer = tail(self._stderr_buffer, STDERR_BUFFER_UNITS)
        while (newline := self._stderr_buffer.find("\n")) != -1:
            line = self._stderr_buffer[:newline]
            self._stderr_buffer = self._stderr_buffer[newline + 1 :]
            line = line.removesuffix("\r")
            if line != "":
                self._handlers.on_stderr(
                    f"Codex stderr line withheld ({_js.length(line)} characters)"
                )
