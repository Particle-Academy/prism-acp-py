"""A provider CLI running inside a Job Object that owns its whole process tree: the one way this package runs one.

Never through a shell (see :mod:`windows_command`). A platform with no containment here is refused before any process
starts, never run uncontained. Output is read on background threads and delivered to callbacks on the asyncio loop
that launched the provider, in order: every stdout and stderr chunk, then ``on_exited`` (only when the provider ended
on its own), then ``on_closed`` once, when nothing more will arrive.

The tree ends on :meth:`ProviderProcess.stop` or :meth:`ProviderProcess.kill`; when the provider exits on its own (its
leftover children go with it, as the reference's supervisor ends them); and when the host process dies (the kernel
closes the job handle).
"""

from __future__ import annotations

import asyncio
import os
import queue
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from . import windows_command
from .errors import ContainmentUnavailable, ProcessTreeError

#: How long a stop waits for the tree's report after terminating it. The same 10 s as the reference.
REPORT_SECONDS = 10.0

_CREATE_SUSPENDED = 0x00000004
_READ_CHUNK = 65536


@dataclass(frozen=True)
class StopVerdict:
    """What a stop found. The same shape as the reference's StopVerdict."""

    #: The provider exited on its own, before the tree was terminated.
    graceful: bool
    #: No process of the tree is left.
    empty: bool
    #: Processes the job still counted after terminating the tree; None when it could not count.
    survivors: int | None
    #: The job's count was actually observed. False means no observation was obtained: never report it as proven.
    verified: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "graceful": self.graceful,
            "empty": self.empty,
            "survivors": self.survivors,
            "verified": self.verified,
        }


@dataclass(frozen=True)
class ProcessTree:
    """The provider's process, and what holds its tree. Record these to find the tree from outside."""

    provider_pid: int
    #: The process holding the job handle. In this port that is the host itself; there is no separate supervisor.
    supervisor_pid: int
    #: ``job-object`` on Windows. Nothing else is offered.
    containment: str


def launch(
    command: str,
    args: list[str],
    cwd: str,
    env: Mapping[str, str],
    *,
    on_stdout: Callable[[bytes], None],
    on_stderr: Callable[[bytes], None],
    on_exited: Callable[[int], None],
    on_closed: Callable[[], None],
) -> ProviderProcess:
    """Start ``command args`` in its own Job Object. Must be called on a running asyncio loop.

    Refused with :class:`ContainmentUnavailable` on every platform but Windows, before anything is resolved or run.
    """
    if sys.platform != "win32":
        raise ContainmentUnavailable(
            "cannot contain the provider: this release supports Windows Job Objects only"
        )
    loop = asyncio.get_running_loop()
    return ProviderProcess._start(
        loop, command, args, cwd, env, on_stdout, on_stderr, on_exited, on_closed
    )


class ProviderProcess:
    def __init__(self) -> None:
        raise TypeError("use prism_acp.process.launch()")

    @classmethod
    def _start(
        cls,
        loop: asyncio.AbstractEventLoop,
        command: str,
        args: list[str],
        cwd: str,
        env: Mapping[str, str],
        on_stdout: Callable[[bytes], None],
        on_stderr: Callable[[bytes], None],
        on_exited: Callable[[int], None],
        on_closed: Callable[[], None],
    ) -> ProviderProcess:
        assert sys.platform == "win32"
        from .job_object import Job, JobError, resume_suspended

        resolved = windows_command.resolve(command, env)
        line = windows_command.command_line([resolved.application, *resolved.args, *args])
        directory = os.path.realpath(cwd)
        if not os.path.isdir(directory):
            raise ProcessTreeError("the working directory does not exist")

        try:
            job = Job()
        except JobError as error:
            raise ProcessTreeError(f"failed to start the provider ({error.args[0]})") from None
        try:
            popen = subprocess.Popen(
                line,
                executable=resolved.application,
                cwd=directory,
                env=dict(env),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                close_fds=True,
                creationflags=_CREATE_SUSPENDED,
            )
        except OSError as error:
            job.close()
            raise ProcessTreeError(
                f"failed to start the provider ({getattr(error, 'winerror', None) or 'spawn'})"
            ) from None
        try:
            # Assigned BEFORE its first instruction: the process is suspended until resumed below.
            job.assign(popen.pid)
            if not resume_suspended(popen.pid):
                raise ProcessTreeError("failed to start the provider (resume)")
        except (JobError, ProcessTreeError) as error:
            popen.kill()
            job.close()
            popen.wait()
            for stream in (popen.stdin, popen.stdout, popen.stderr):
                if stream is not None:
                    stream.close()
            if isinstance(error, ProcessTreeError):
                raise
            raise ProcessTreeError(f"failed to start the provider ({error.args[0]})") from None

        self = object.__new__(cls)
        self._init(loop, popen, job, on_stdout, on_stderr, on_exited, on_closed)
        return self

    def _init(
        self,
        loop: asyncio.AbstractEventLoop,
        popen: subprocess.Popen[bytes],
        job: Any,
        on_stdout: Callable[[bytes], None],
        on_stderr: Callable[[bytes], None],
        on_exited: Callable[[int], None],
        on_closed: Callable[[], None],
    ) -> None:
        self._loop = loop
        self._popen = popen
        self._job = job
        self._on_stdout = on_stdout
        self._on_stderr = on_stderr
        self._on_exited = on_exited
        self._on_closed = on_closed
        self._input_closed = False
        self._killed = False
        self._closed = False
        self._exit_code: int | None = None
        self._survivors: int | None = None
        self._observed = False
        self._closed_event = asyncio.Event()
        self._writes: queue.Queue[bytes | None] = queue.Queue()
        self.tree = ProcessTree(popen.pid, os.getpid(), "job-object")
        assert popen.stdout is not None and popen.stderr is not None
        self._readers = [
            threading.Thread(target=self._read, args=(popen.stdout, "stdout"), daemon=True),
            threading.Thread(target=self._read, args=(popen.stderr, "stderr"), daemon=True),
        ]
        for reader in self._readers:
            reader.start()
        threading.Thread(target=self._write_loop, daemon=True).start()
        threading.Thread(target=self._watch, daemon=True).start()

    @property
    def exit_code(self) -> int | None:
        """The provider's exit code once it exited on its own; None while running, or when it was terminated."""
        return self._exit_code

    @property
    def closed(self) -> bool:
        return self._closed

    def write(self, data: bytes) -> None:
        """Queue bytes for the provider's stdin. Never blocks the loop; a large prompt is written by a thread."""
        if self._input_closed:
            raise ProcessTreeError("the provider's input is closed")
        self._writes.put(bytes(data))

    def close_input(self) -> None:
        """Close the provider's stdin once queued writes are written: an end-of-input, not a kill."""
        if not self._input_closed:
            self._input_closed = True
            self._writes.put(None)

    def kill(self) -> None:
        """Terminate the whole tree now."""
        self._killed = True
        self._job.terminate()

    def verdict(self, graceful: bool) -> StopVerdict:
        if self._observed:
            survivors = self._survivors
            return StopVerdict(graceful, survivors == 0, survivors, True)
        # No count was obtained. The job handle closes with this process, so the kernel ends the tree, but nobody
        # observed that.
        return StopVerdict(graceful, True, None, False)

    async def stop(self, grace_ms: int = 5000) -> StopVerdict:
        """Close input, give the provider ``grace_ms`` to exit on its own, terminate the tree, and return the verdict
        once the tree is reported empty (or the wait for the report gives up)."""
        if not self._closed:
            self.close_input()
            try:
                await asyncio.wait_for(self._exited_or_closed(), max(grace_ms, 0) / 1000)
            except asyncio.TimeoutError:
                pass
            if self._exit_code is None and self._popen.poll() is None:
                self.kill()
            try:
                await asyncio.wait_for(self._closed_event.wait(), REPORT_SECONDS)
            except asyncio.TimeoutError:
                pass
        return self.verdict(self._exit_code is not None)

    async def wait_closed(self) -> None:
        await self._closed_event.wait()

    async def _exited_or_closed(self) -> None:
        while self._exit_code is None and not self._closed:
            if self._popen.poll() is not None:
                return
            await asyncio.sleep(0.02)

    # Threads. Nothing below runs on the loop; every callback is handed to it in order.

    def _post(self, callback: Callable[..., None], *args: Any) -> None:
        try:
            self._loop.call_soon_threadsafe(callback, *args)
        except RuntimeError:
            pass  # The loop is closed: nobody is listening any more.

    def _read(self, stream: Any, name: str) -> None:
        handler = self._on_stdout if name == "stdout" else self._on_stderr
        fd = stream.fileno()
        while True:
            try:
                chunk = os.read(fd, _READ_CHUNK)
            except OSError:
                break
            if not chunk:
                break
            self._post(handler, chunk)

    def _write_loop(self) -> None:
        stdin = self._popen.stdin
        assert stdin is not None
        broken = False
        while True:
            data = self._writes.get()
            if data is None:
                break
            if broken:
                continue
            try:
                stdin.write(data)
                stdin.flush()
            except OSError:
                broken = True  # The provider is gone or closed its input; its exit is reported by the watcher.
        try:
            stdin.close()
        except OSError:
            pass

    def _watch(self) -> None:
        code = self._popen.wait()
        killed = self._killed
        # The provider ended (or was ended): its leftover children go with it, and the job says how many remain.
        survivors = self._job.end_tree()
        for reader in self._readers:
            reader.join(REPORT_SECONDS)
        self._survivors = survivors
        self._observed = survivors is not None
        self._job.close()
        self._writes.put(None)
        if not killed:
            self._post(self._deliver_exit, code)
        self._post(self._deliver_closed)

    def _deliver_exit(self, code: int) -> None:
        # Only posted when the provider ended before any kill: a kill that came first means the tree was ended,
        # not left to finish, and there is no exit of its own to report.
        self._exit_code = code
        self._on_exited(code)

    def _deliver_closed(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._closed_event.set()
        for stream in (self._popen.stdout, self._popen.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        self._on_closed()
