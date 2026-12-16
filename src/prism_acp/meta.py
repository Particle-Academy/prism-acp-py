"""This package's ``_meta`` keys, namespaced so they cannot collide with ACP's own or a client's.

Every string is the reference's (prism-acp-ts ``src/meta.ts``), character for character: a client reading ``_meta``
must not care which language produced the update.
"""

from __future__ import annotations

from typing import Any

from . import _js, json_codec

NS = "particle.academy"

#: Reserved by ACP for W3C trace context.
RESERVED = ("traceparent", "tracestate", "baggage")

THINKING_SIGNATURE = NS + "/thinking_signature"
THINKING_TOKENS_ESTIMATE = NS + "/thinking_tokens_estimate"
RATE_LIMIT = NS + "/rate_limit"
PERMISSION_DENIED = NS + "/permission_denied"
DRIVER_CAPABILITIES = NS + "/driver_capabilities"
EXEC_POLICY_AMENDMENT = NS + "/execpolicy_amendment"
BACKGROUND_TASKS = NS + "/background_tasks"
TASK = NS + "/task"
UNMAPPED_FRAME = NS + "/unmapped_frame"
CLI_SESSION_ID = NS + "/cli_session_id"
MODEL = NS + "/model"
COMMAND_SOURCE = NS + "/command_source"
PLUGINS = NS + "/plugins"
SUBAGENTS = NS + "/subagents"
USAGE = NS + "/usage"
PARENT_TOOL_CALL = NS + "/parent_tool_call_id"
TURN_FAILURE = NS + "/turn_failure"
COMPACTION = NS + "/compaction"
LOCAL_COMMAND = NS + "/local_command"
PERMISSION_REASON = NS + "/permission_reason"
MODEL_INFO = NS + "/model_info"
#: On a plan update: ``{planId, revision, planStatus, holdingApprovalId}``. See :mod:`prism_acp.plan`.
PLAN = NS + "/plan"
#: On each plan entry: ``{id, state, owner, approvalId}``, the step's real state.
PLAN_STEP = NS + "/plan_step"


def key(name: str) -> str:
    """A namespaced key; a bare name only, never one of ACP's reserved trace keys."""
    if name == "":
        raise ValueError("meta key name must not be empty")
    if "/" in name:
        raise ValueError(f"meta key name must not contain '/': {name}")
    if name in RESERVED:
        raise ValueError(f"'{name}' is reserved by ACP for W3C trace context")
    return NS + "/" + name


def with_meta(value: dict[str, Any], entries: dict[str, Any]) -> dict[str, Any]:
    """Attach ``_meta`` entries without disturbing the object's own fields. Existing ``_meta`` is MERGED: two mapping
    sites can both have something to say about one update, and the second must not erase the first."""
    existing = value.get("_meta")
    out = dict(value)
    out["_meta"] = {**(existing if isinstance(existing, dict) else {}), **entries}
    return out


def assert_model(model: str) -> str:
    """A model a client asked for, refused before it reaches a provider's command line or request: empty, or shaped
    like a flag (``--dangerously-skip-permissions`` passed as a model would be read by the CLI as the flag)."""
    if _js.trim(model) == "" or model.startswith("-"):
        raise ValueError(
            f"refusing model {json_codec.encode(model)}: "
            'a model is a non-empty name that does not start with "-"'
        )
    return model
