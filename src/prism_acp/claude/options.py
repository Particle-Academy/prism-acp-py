"""How a :class:`~prism_acp.claude.driver.ClaudeDriver` runs the CLI. Ported from prism-acp-php 0.2.0
``ClaudeDriverOptions``.

Everything here is TRUSTED HOST POLICY except what :meth:`ClaudeDriverOptions.for_session` takes from an ACP session:
its cwd, its MCP servers, the session it resumes and the client's capabilities. Nothing an ACP client sends can
change the binary, the environment, the tool rules, the permission prompts or the credentials.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ..credentials import ProviderCredentials
from .approvals import WAIT_SECONDS


@dataclass(frozen=True)
class ClaudeDriverOptions:
    #: The agent's working directory: absolute.
    cwd: str
    binary: str = "claude"
    #: Placed before the provider's own arguments: for a binary that is an interpreter. ``--settings`` and the
    #: remote-control flags are refused here.
    binary_args: tuple[str, ...] | list[str] = ()
    #: The environment to build the child's from; this process's when None.
    parent_env: Mapping[str, str | None] | None = None
    #: Extra environment names to pass through to the child.
    allow_env: tuple[str, ...] | list[str] = ()
    #: Resume an existing CLI session instead of starting a new one.
    resume_session_id: str | None = None
    #: Explicit per-session MCP servers, as :func:`prism_acp.mcp.read` returns them.
    mcp_servers: tuple[dict[str, Any], ...] | list[dict[str, Any]] = ()
    #: One of ``ClaudeDriver.PERMISSION_MODES``.
    permission_mode: str | None = None
    #: An alias (``sonnet``) or a full id; None is the CLI's own default.
    model: str | None = None
    #: Ask before these tools run (single identifiers), or ``["*"]`` for every tool. None: no prompts.
    permission_prompts: tuple[str, ...] | list[str] | None = None
    #: Trusted absolute Python interpreter for the hook; this process's when None. Verified before use.
    python_binary: str | None = None
    allowed_tools: tuple[str, ...] | list[str] = ()
    disallowed_tools: tuple[str, ...] | list[str] = ()
    #: Trusted host policy, never ACP input: inherited MCP servers to deny by name.
    disabled_mcp_servers: tuple[str, ...] | list[str] = ()
    credentials: ProviderCredentials | None = None
    #: Trusted host policy, 1..86400 seconds. The hook guard expires before Claude's own timeout.
    permission_timeout_seconds: int = WAIT_SECONDS
    #: The ACP client's capabilities, as ``initialize`` reported them.
    client_capabilities: Mapping[str, Any] = field(default_factory=dict)

    def for_session(self, session: Mapping[str, Any]) -> ClaudeDriverOptions:
        """These options for one ACP session. Only ``cwd``, ``mcpServers``, ``resumeSessionId`` and
        ``clientCapabilities`` are taken from it; every trusted policy field is kept."""
        resume = session.get("resumeSessionId")
        capabilities = session.get("clientCapabilities")
        return replace(
            self,
            cwd=session["cwd"],
            mcp_servers=list(session.get("mcpServers") or []),
            resume_session_id=resume if isinstance(resume, str) else None,
            client_capabilities=dict(capabilities) if isinstance(capabilities, Mapping) else {},
        )
