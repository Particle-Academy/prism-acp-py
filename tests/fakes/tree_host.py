"""A host that launches the process-tree fake through prism_acp and then waits to be killed.

Launched as ``sys.executable -I tree_host.py <src dir> <pid file>``. It prints ``ready`` once the tree is up. The test
then terminates THIS process outright: no cleanup runs, and only the kernel closing the job handle can end the tree.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import netguard  # noqa: F401, I001  (the guard is loaded before anything else runs)

import asyncio

sys.path.insert(0, sys.argv[1])

from prism_acp import env
from prism_acp.process import launch


async def main() -> None:
    fake = os.path.join(os.path.dirname(os.path.abspath(__file__)), "process_tree.py")
    launch(
        sys.executable,
        ["-I", fake, sys.argv[2]],
        os.getcwd(),
        env.build(os.environ).env,
        on_stdout=lambda _chunk: None,
        on_stderr=lambda _chunk: None,
        on_exited=lambda _code: None,
        on_closed=lambda: None,
    )
    print("ready", flush=True)
    await asyncio.sleep(3600)


asyncio.run(main())
