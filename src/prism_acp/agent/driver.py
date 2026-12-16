"""What a driver must offer the agent surface, whichever CLI it drives. Ported from prism-acp-ts's ``AgentDriver``.

The reference's optional methods are separate protocols here, and a driver declares one by implementing it:
:class:`CancelsTurns` (``cancel``), :class:`ReportsModels` (``model_state``, ``set_model``) and
:class:`OwnsProcessTree` (``stop``, ``process_tree``). Both shipped drivers implement all three.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..process.provider import ProcessTree, StopVerdict


@runtime_checkable
class AgentDriver(Protocol):
    def start(self) -> None:
        """Start the agent. Called on the running asyncio loop; refusals raise here, before anything runs."""

    def prompt(self, content: str | list[dict[str, Any]]) -> None:
        """One user turn. Text blocks alone arrive as their text, joined; content blocks arrive only when the driver
        declares their kinds in its capabilities. A driver may still raise PromptRefused for a block it cannot send."""

    def end_input(self) -> None:
        """Close the agent's input: no more turns are coming."""

    def kill(self) -> None:
        """End the agent and every process it started."""

    def cli_session_id(self) -> str | None:
        """The provider's own session id, once it announced one; what ``session/load`` resumes with."""

    def withheld_credentials(self) -> list[str]:
        """Names of credentials withheld from the agent's environment."""


@runtime_checkable
class CancelsTurns(Protocol):
    async def cancel(self) -> None:
        """Interrupt the turn in flight and keep the agent alive. Raises if the agent refused."""


@runtime_checkable
class ReportsModels(Protocol):
    async def model_state(self) -> Any:
        """The model state (see :func:`prism_acp.models.state`)."""

    async def set_model(self, model_id: str) -> None:
        """Switch the live session's model. Raises if the agent refused."""


@runtime_checkable
class OwnsProcessTree(Protocol):
    async def stop(self, grace_ms: int = 5000) -> StopVerdict:
        """Close input, wait the grace, terminate the tree, and say whether anything is left."""

    def process_tree(self) -> ProcessTree | None:
        """The agent's pid and what holds its tree; None until it is running."""
