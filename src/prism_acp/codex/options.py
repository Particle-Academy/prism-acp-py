"""Trusted host options for the Codex driver. Per-session ACP values enter only through :meth:`for_session`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ..credentials import ProviderCredentials


@dataclass(frozen=True)
class CodexDriverOptions:
    cwd: str
    binary: str = "codex"
    binary_args: list[str] = field(default_factory=list)
    #: The environment the child's is built from; None means ``os.environ``.
    parent_env: Mapping[str, str | None] | None = None
    allow_env: list[str] = field(default_factory=list)
    resume_session_id: str | None = None
    mcp_servers: list[dict[str, Any]] = field(default_factory=list)
    disabled_mcp_servers: list[str] = field(default_factory=list)
    turn_inactivity_timeout_ms: float = 600_000
    model: str | None = None
    #: ``untrusted`` | ``on-request`` | ``never``
    approval_policy: str | None = None
    #: ``read-only`` | ``workspace-write`` | ``danger-full-access``
    sandbox: str | None = None
    mcp_tool_approval: dict[str, str] = field(default_factory=dict)
    #: An API key in its own home, or None for the CLI's own sign-in.
    credentials: ProviderCredentials | None = None
    #: What the client advertised in ``initialize``; carried for the surface, not read by this driver.
    client_capabilities: dict[str, Any] | None = None

    def __repr__(self) -> str:
        # Never the environment or the credentials: a repr ends up in logs and tracebacks.
        return (
            f"CodexDriverOptions(cwd={self.cwd!r}, binary={self.binary!r}, "
            f"binary_args={self.binary_args!r}, resume_session_id={self.resume_session_id!r})"
        )

    def for_session(self, session: Mapping[str, Any]) -> CodexDriverOptions:
        """These options for one ACP session: its cwd, MCP servers, resume id and client capabilities. Everything
        the host set is kept."""
        capabilities = session.get("clientCapabilities")
        return replace(
            self,
            cwd=session["cwd"],
            resume_session_id=session.get("resumeSessionId"),
            mcp_servers=list(session.get("mcpServers") or []),
            client_capabilities=capabilities if isinstance(capabilities, dict) else None,
        )
