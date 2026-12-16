# The network guard is the FIRST thing every test session loads.
import netguard  # noqa: F401, I001  (import order is the point)

import asyncio
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

import pytest

T = TypeVar("T")

FAKES = Path(__file__).parent / "fakes"
FIXTURES = Path(__file__).parent / "fixtures"

windows_only = pytest.mark.skipif(
    sys.platform != "win32", reason="provider containment is Windows Job Objects only"
)


def run(factory: Callable[[], Awaitable[T]], timeout: float = 30.0) -> T:
    """Run one coroutine on a fresh loop, with a hard timeout so a hung protocol fails instead of parking CI."""

    async def bounded() -> T:
        return await asyncio.wait_for(factory(), timeout)

    return asyncio.run(bounded())
