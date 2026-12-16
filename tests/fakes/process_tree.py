"""A provider stand-in with a process tree to end. The PHP port's process-tree.cjs, in Python.

Level 0 (the "provider") echoes stdin to stdout and starts level 1, which starts level 2 DETACHED: its own console
and process group, and it first ASKS TO BREAK AWAY from the job, the way a tool subprocess that wants to outlive its
parent would. Every level appends its pid to the file in argv[1]; level 2 appends ``breakaway-refused`` when Windows
refused the breakaway (the job forbids it), and ``breakaway-ALLOWED`` when it did not.

    ORPHAN=1        level 1 exits once level 2 is up, orphaning it
    EXIT_ON_EOF=1   level 0 exits with code 7 when its stdin closes

Launched as ``sys.executable -I process_tree.py <pid file> [level]``. It never touches the network.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import netguard  # noqa: F401, I001  (the guard is loaded before anything else runs)

import subprocess
import time

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def append(path: str, line: str) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def spawn(path: str, level: int) -> subprocess.Popen[bytes]:
    args = [sys.executable, "-I", os.path.abspath(__file__), path, str(level)]
    quiet = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if level < 2:
        return subprocess.Popen(args, **quiet)  # type: ignore[call-overload,no-any-return]
    detached = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    try:
        child = subprocess.Popen(  # type: ignore[call-overload]
            args, creationflags=detached | CREATE_BREAKAWAY_FROM_JOB, **quiet
        )
        append(path, "breakaway-ALLOWED")
        return child  # type: ignore[no-any-return]
    except OSError:
        append(path, "breakaway-refused")
        return subprocess.Popen(args, creationflags=detached, **quiet)  # type: ignore[call-overload,no-any-return]


def main() -> None:
    path = sys.argv[1]
    level = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if level < 2:
        spawn(path, level + 1)
        if level == 1 and os.environ.get("ORPHAN"):
            time.sleep(0.1)
            append(path, str(os.getpid()))
            os._exit(0)
    append(path, str(os.getpid()))
    if level == 0:
        stdin = sys.stdin.buffer
        while True:
            data = stdin.readline()
            if not data:
                break
            sys.stdout.buffer.write(b"echo:" + data)
            sys.stdout.buffer.flush()
        if os.environ.get("EXIT_ON_EOF"):
            os._exit(7)
    while True:
        time.sleep(3600)


main()
