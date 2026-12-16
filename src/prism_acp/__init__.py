"""Agent Client Protocol (ACP) for the signed-in Claude and Codex CLIs, from Python.

The Python port of prism-acp. The reference is the TypeScript package
``@particle-academy/prism-acp``; a PHP port is ``particle-academy/prism-acp``.

The providers live in :mod:`prism_acp.claude` and :mod:`prism_acp.codex`, and the agent surface in
:mod:`prism_acp.agent`; they are imported from there, so importing this package starts nothing.
"""

from ._version import VERSION
from .agent import AcpAgent, DriverEvents, PermissionOutcome, TurnOutcome, serve
from .jsonrpc import JsonRpcPeer, RpcError
from .process import ContainmentUnavailable, ProcessTreeError
from .turn_failure import TurnFailure

__all__ = [
    "VERSION",
    "AcpAgent",
    "ContainmentUnavailable",
    "DriverEvents",
    "JsonRpcPeer",
    "PermissionOutcome",
    "ProcessTreeError",
    "RpcError",
    "TurnFailure",
    "TurnOutcome",
    "serve",
]
