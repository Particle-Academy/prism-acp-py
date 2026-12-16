"""``prism-acp``: serve Claude or Codex as an ACP agent on this process's stdin and stdout.

Ported from the PHP port's ``bin/prism-acp``, option for option. Windows only: Linux and macOS are refused before any
provider starts, because the process-tree containment this package relies on is a Windows Job Object.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Any, TextIO

from . import meta
from ._version import VERSION
from .agent.acp_agent import AcpAgent
from .agent.events import DriverEvents
from .agent.stdio import serve
from .jsonrpc import JsonRpcPeer
from .process.errors import ContainmentUnavailable
from .process.windows_command import is_absolute

HELP = (
    "Prism ACP: Claude and Codex on Windows (preview)\n"
    "Usage: prism-acp [--provider=claude|codex] [--cwd=ABSOLUTE_PATH] [--model=MODEL] "
    "[--claude-binary=ABSOLUTE_PATH] [--codex-binary=ABSOLUTE_PATH]\n"
    "Claude is the default; every Claude tool requests permission through the ACP client. Codex uses "
    "on-request approvals and its own sandbox default. Linux and macOS are not supported.\n"
)

#: Printed for every failure. Never a path, a provider payload or an exception: this is a protocol transport, and a
#: message here can carry anything an exception held.
FAILED = "Prism ACP could not start or continue. Check supported platform, CLI installation and options (--help).\n"

_OPTION = re.compile(r"--(provider|cwd|model|claude-binary|codex-binary)=(.+)\Z", re.DOTALL)


class UsageError(ValueError):
    pass


def parse(argv: Sequence[str]) -> dict[str, str] | str:
    """The options, or ``"help"`` / ``"version"``. Raises :class:`UsageError` for an unknown, empty or repeated one."""
    options: dict[str, str] = {}
    for argument in argv:
        if argument in ("--help", "-h"):
            return "help"
        if argument == "--version":
            return "version"
        match = _OPTION.match(argument)
        if match is None or match.group(1) in options:
            raise UsageError("unknown, empty or repeated option; use --help")
        options[match.group(1)] = match.group(2)
    provider = options.get("provider", "claude")
    if provider not in ("claude", "codex"):
        raise UsageError("provider must be claude or codex")
    return options


def build(
    options: Mapping[str, str], platform: str = sys.platform
) -> tuple[Any, dict[str, Any], str]:
    """The base driver options, the capabilities to declare and the provider, refusing anything unsupported before
    a provider starts."""
    provider = options.get("provider", "claude")
    if platform != "win32":
        raise ContainmentUnavailable("this preview supports Windows Job Objects only")
    if "cwd" in options and not is_absolute(options["cwd"]):
        raise UsageError("the working directory must be absolute")
    cwd = os.path.realpath(options.get("cwd") or os.getcwd())
    if not os.path.isdir(cwd):
        raise UsageError("the working directory does not exist")
    model = meta.assert_model(options["model"]) if "model" in options else None
    if provider == "codex":
        from .codex import CodexDriver, CodexDriverOptions

        return (
            CodexDriverOptions(cwd=cwd, binary=options.get("codex-binary", "codex"), model=model),
            dict(CodexDriver.CAPABILITIES),
            provider,
        )
    from .claude import ClaudeDriver, ClaudeDriverOptions

    return (
        ClaudeDriverOptions(
            cwd=cwd,
            binary=options.get("claude-binary", "claude"),
            model=model,
            # Every CLI tool goes through the ACP permission round trip. Unknown or new tools cannot bypass it.
            permission_prompts=["*"],
        ),
        {**ClaudeDriver.CAPABILITIES, "permissionRequests": True},
        provider,
    )


async def _serve(base: Any, capabilities: dict[str, Any], provider: str) -> None:
    def driver_factory(session: dict[str, Any], events: DriverEvents) -> Any:
        if provider == "codex":
            from .codex import CodexDriver

            return CodexDriver(base.for_session(session), events)
        from .claude import ClaudeDriver

        return ClaudeDriver(base.for_session(session), events)

    def agent(peer: JsonRpcPeer) -> AcpAgent:
        return AcpAgent(peer=peer, driver_factory=driver_factory, driver_capabilities=capabilities)

    served = serve(sys.stdin.buffer, sys.stdout.buffer, agent)
    await served.closed


def main(
    argv: Sequence[str] | None = None, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> int:
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    try:
        parsed = parse(sys.argv[1:] if argv is None else argv)
        if parsed == "help":
            out.write(HELP)
            return 0
        if parsed == "version":
            out.write(VERSION + "\n")
            return 0
        assert isinstance(parsed, dict)
        base, capabilities, provider = build(parsed)
        asyncio.run(_serve(base, capabilities, provider))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:  # noqa: BLE001 - every failure gets the same message and nothing else
        err.write(FAILED)
        return 1
