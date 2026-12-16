"""The Claude Code CLI driver: ``claude --print`` in stream-json mode, contained, mapped to ACP.

Ported from prism-acp-php 0.2.0 ``src/Claude``.
"""

from __future__ import annotations

from .driver import CAPABILITIES, PERMISSION_MODES, ClaudeDriver, args, prompt_line, turn_outcome_of
from .launch_settings import RemoteControlRefused
from .options import ClaudeDriverOptions
from .rate_limit import ClaudeRateLimit
from .to_acp import ClaudeToAcp
from .tool_rules import ClaudeToolRuleError
from .turn_failures import ClaudeTurnFailures

__all__ = [
    "CAPABILITIES",
    "PERMISSION_MODES",
    "ClaudeDriver",
    "ClaudeDriverOptions",
    "ClaudeRateLimit",
    "ClaudeToAcp",
    "ClaudeToolRuleError",
    "ClaudeTurnFailures",
    "RemoteControlRefused",
    "args",
    "prompt_line",
    "turn_outcome_of",
]
