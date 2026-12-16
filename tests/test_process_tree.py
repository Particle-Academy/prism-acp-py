"""Process-tree containment, row for row with the PHP port's ProcessTreeTest and PlatformTest.

The provider runs in its own Windows Job Object, assigned while it is still suspended, with KILL_ON_JOB_CLOSE and no
breakaway. These tests attack that: a DETACHED grandchild that asks to break away, an orphaned grandchild, a host that
is killed outright, and shell metacharacters in arguments. Every one runs Python fakes; no provider CLI is started.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import FAKES, run, windows_only

from prism_acp import env
from prism_acp.process import (
    ContainmentUnavailable,
    ProcessTreeError,
    ProviderProcess,
    StopVerdict,
    launch,
)

TREE = str(FAKES / "process_tree.py")
SRC = str(Path(__file__).resolve().parent.parent / "src")


def _alive(pid: int) -> bool:
    import ctypes

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)  # noqa: B009 - mypy on Linux
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def _pids(path: Path, want: int, timeout: float = 15.0) -> list[int]:
    deadline = time.monotonic() + timeout
    while True:
        lines = path.read_text(encoding="utf-8").split() if path.exists() else []
        pids = [int(line) for line in lines if line.isdigit()]
        if len(pids) >= want or time.monotonic() > deadline:
            return pids
        time.sleep(0.05)


async def _wait_pids(path: Path, want: int, timeout: float = 15.0) -> list[int]:
    return await asyncio.to_thread(_pids, path, want, timeout)


def _all_gone(pids: list[int], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while any(_alive(pid) for pid in pids):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


class Tree:
    def __init__(self) -> None:
        self.stdout = b""
        self.stderr = b""
        self.exited: list[int] = []
        self.closed = 0
        self.process: ProviderProcess | None = None

    def start(self, pid_file: Path, extra_env: dict[str, str] | None = None) -> ProviderProcess:
        def out(chunk: bytes) -> None:
            self.stdout += chunk

        def err(chunk: bytes) -> None:
            self.stderr += chunk

        def closed() -> None:
            self.closed += 1

        self.process = launch(
            sys.executable,
            ["-I", TREE, str(pid_file)],
            os.getcwd(),
            env.build(os.environ, set_values=extra_env or {}).env,
            on_stdout=out,
            on_stderr=err,
            on_exited=self.exited.append,
            on_closed=closed,
        )
        return self.process


def test_refuses_unsupported_containment_before_running_anything(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "ran"
    monkeypatch.setattr(sys, "platform", "linux")

    async def attempt() -> None:
        launch(
            sys.executable,
            ["-I", "-c", f"open({str(marker)!r}, 'w').close()"],
            str(tmp_path),
            {},
            on_stdout=lambda _c: None,
            on_stderr=lambda _c: None,
            on_exited=lambda _c: None,
            on_closed=lambda: None,
        )

    with pytest.raises(ContainmentUnavailable):
        run(attempt)
    assert isinstance(ContainmentUnavailable("x"), ProcessTreeError)
    assert not marker.exists()


@windows_only
def test_stdin_and_stdout_are_the_providers_and_stop_leaves_no_process(tmp_path: Path) -> None:
    pid_file = tmp_path / "pids"

    async def scenario() -> tuple[Tree, StopVerdict, list[int]]:
        tree = Tree()
        process = tree.start(pid_file)
        pids = await _wait_pids(pid_file, 3)
        assert process.tree.provider_pid == pids[0] or process.tree.provider_pid in pids
        assert process.tree.supervisor_pid == os.getpid()
        assert process.tree.containment == "job-object"
        process.write(b"hello\n")
        for _ in range(200):
            if b"echo:hello" in tree.stdout:
                break
            await asyncio.sleep(0.02)
        verdict = await process.stop(500)
        return tree, verdict, pids

    tree, verdict, pids = run(scenario)
    assert b"echo:hello\n" in tree.stdout
    assert len(pids) == 3
    assert verdict == StopVerdict(graceful=False, empty=True, survivors=0, verified=True)
    assert tree.exited == []
    assert tree.closed == 1
    assert _all_gone(pids)


@windows_only
def test_a_detached_grandchild_cannot_break_away_from_the_job(tmp_path: Path) -> None:
    pid_file = tmp_path / "pids"

    async def scenario() -> list[int]:
        tree = Tree()
        process = tree.start(pid_file)
        pids = await _wait_pids(pid_file, 3)
        await process.stop(0)
        return pids

    pids = run(scenario)
    lines = pid_file.read_text(encoding="utf-8").split()
    assert "breakaway-refused" in lines
    assert "breakaway-ALLOWED" not in lines
    assert _all_gone(pids)


@windows_only
def test_a_provider_that_exits_within_the_grace_is_graceful_and_its_children_still_go(
    tmp_path: Path,
) -> None:
    pid_file = tmp_path / "pids"

    async def scenario() -> tuple[Tree, StopVerdict, list[int]]:
        tree = Tree()
        process = tree.start(pid_file, {"EXIT_ON_EOF": "1"})
        pids = await _wait_pids(pid_file, 3)
        return tree, await process.stop(10_000), pids

    tree, verdict, pids = run(scenario)
    assert verdict == StopVerdict(graceful=True, empty=True, survivors=0, verified=True)
    assert tree.exited == [7]
    assert _all_gone(pids)


@windows_only
def test_a_provider_that_ends_on_its_own_takes_its_leftover_children_with_it(
    tmp_path: Path,
) -> None:
    pid_file = tmp_path / "pids"

    async def scenario() -> tuple[Tree, list[int]]:
        tree = Tree()
        process = tree.start(pid_file, {"EXIT_ON_EOF": "1"})
        pids = await _wait_pids(pid_file, 3)
        process.close_input()
        await asyncio.wait_for(process.wait_closed(), 15)
        assert process.exit_code == 7
        assert process.verdict(True) == StopVerdict(True, True, 0, True)
        return tree, pids

    tree, pids = run(scenario)
    assert tree.exited == [7]
    assert tree.closed == 1
    assert _all_gone(pids)


@windows_only
def test_kill_ends_the_tree_and_reports_no_exit_of_its_own(tmp_path: Path) -> None:
    pid_file = tmp_path / "pids"

    async def scenario() -> tuple[Tree, list[int]]:
        tree = Tree()
        process = tree.start(pid_file)
        pids = await _wait_pids(pid_file, 3)
        process.kill()
        await asyncio.wait_for(process.wait_closed(), 15)
        assert process.exit_code is None
        with pytest.raises(ProcessTreeError):
            process.close_input()
            process.write(b"late")
        return tree, pids

    tree, pids = run(scenario)
    assert tree.exited == []
    assert _all_gone(pids)


@windows_only
def test_an_orphaned_detached_grandchild_is_still_in_the_job_and_still_ends(tmp_path: Path) -> None:
    pid_file = tmp_path / "pids"

    async def scenario() -> list[int]:
        tree = Tree()
        process = tree.start(pid_file, {"ORPHAN": "1"})
        pids = await _wait_pids(pid_file, 3)
        # Level 1 has exited: the grandchild has no parent left in the tree, only the job.
        await asyncio.sleep(0.3)
        verdict = await process.stop(0)
        assert verdict.empty and verdict.verified and verdict.survivors == 0
        return pids

    assert _all_gone(run(scenario))


@windows_only
def test_a_hard_kill_of_the_host_leaves_nothing_of_the_tree_within_2_s(tmp_path: Path) -> None:
    pid_file = tmp_path / "pids"
    host = subprocess.Popen(
        [sys.executable, "-I", str(FAKES / "tree_host.py"), SRC, str(pid_file)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert host.stdout is not None
        assert host.stdout.readline().strip() == b"ready"
        pids = _pids(pid_file, 3)
        assert len(pids) == 3
        assert all(_alive(pid) for pid in pids)
    finally:
        # TerminateProcess: no finally block, no atexit, no cleanup of any kind runs in the host.
        host.kill()
        host.wait(10)
    assert _all_gone(pids, 2.0)


@windows_only
def test_arguments_arrive_exactly_shell_metacharacters_included(tmp_path: Path) -> None:
    weird = [
        "a b",
        'q"uote',
        "back\\slash\\",
        "& echo pwned",
        "| more",
        "%PATH%",
        "^caret",
        "!bang!",
        "",
        "trail\\\\",
        "\xe9\U0001f600",
    ]

    async def scenario() -> tuple[bytes, list[int]]:
        out: list[bytes] = []
        codes: list[int] = []
        process = launch(
            sys.executable,
            [
                "-I",
                "-c",
                "import sys,json;sys.stdout.write(json.dumps(sys.argv[1:]))",
                *weird,
            ],
            str(tmp_path),
            env.build(os.environ).env,
            on_stdout=out.append,
            on_stderr=lambda _c: None,
            on_exited=codes.append,
            on_closed=lambda: None,
        )
        await asyncio.wait_for(process.wait_closed(), 15)
        return b"".join(out), codes

    output, codes = run(scenario)
    assert codes == [0]
    assert json.loads(output) == weird


@windows_only
def test_a_binary_that_does_not_exist_is_refused_before_anything_starts(tmp_path: Path) -> None:
    async def attempt() -> Any:
        return launch(
            "prism-acp-no-such-binary-" + str(os.getpid()),
            [],
            str(tmp_path),
            env.build(os.environ).env,
            on_stdout=lambda _c: None,
            on_stderr=lambda _c: None,
            on_exited=lambda _c: None,
            on_closed=lambda: None,
        )

    with pytest.raises(ProcessTreeError):
        run(attempt)


@windows_only
def test_a_working_directory_that_does_not_exist_is_refused(tmp_path: Path) -> None:
    async def attempt() -> Any:
        return launch(
            sys.executable,
            ["-I", "-c", "pass"],
            str(tmp_path / "missing"),
            env.build(os.environ).env,
            on_stdout=lambda _c: None,
            on_stderr=lambda _c: None,
            on_exited=lambda _c: None,
            on_closed=lambda: None,
        )

    with pytest.raises(ProcessTreeError):
        run(attempt)
