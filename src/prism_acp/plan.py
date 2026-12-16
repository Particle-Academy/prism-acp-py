"""An agent plan, as ACP shows it (G-360 section 6). prism-acp-ts's ``src/plan.ts`` is the same mapping, row for row.

``plan`` is a full replacement of the session's one checklist and every client accepts it. ``plan_update`` (keyed by
``planId``) and ``plan_removed`` exist only for a client that advertised ``clientCapabilities.plan``, and MUST NOT be
sent to any other. The agent surface also enforces that on every update a driver sends.

ACP's ``completed`` means "successfully completed", and it has no failed or skipped status. A failed or skipped step is
therefore shown UNCHECKED, labelled ``[failed]`` or ``[skipped]``, with the real state in ``_meta``. Every entry's
``priority`` is ``medium``: a step has none, the field is required, and any other value would be invented.

Titles are model text. They are cleaned (terminal escapes, controls, invisible and bidi characters become spaces; NFKC
folds fullwidth forms; every Unicode space becomes an ASCII one), bounded, and ALWAYS shown after
:data:`TITLE_NEUTRAL`, so model text never stands where a host label stands, however it is spelled. This follows the
TypeScript reference (0.49), which replaced the look-alike check the PHP port 0.2.0 still carries.

A snapshot is ``{planId, revision, planStatus, holdingApprovalId?, steps: [{id, title, state, owner?, approvalId?}]}``.
A malformed one raises :class:`PlanProjectionError` rather than being guessed at.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from . import _js, meta
from .hidden_characters import PLAN as _HIDDEN
from .text import strip_ansi_control_sequences

#: The longest title shown, in code points, including the prefix and the ``…`` that marks a cut.
TITLE_MAX = 160
#: The most steps one plan may carry: prism-harness's operator ceiling.
STEPS_MAX = 50
#: Every entry's priority.
PRIORITY = "medium"
#: The most entries the agent surface sends in one plan update; more refuses the whole update.
ENTRIES_MAX = 256
#: The longest plan entry ``content`` the agent surface sends, in code points.
ENTRY_CONTENT_MAX = 1024
#: The largest ``_meta`` the agent surface sends on a plan update or entry, in UTF-8 bytes of its JSON.
META_MAX_BYTES = 16384
#: The longest markdown plan ``content`` the agent surface sends, in code points.
MARKDOWN_MAX = 65536
#: The longest markdown plan ``path`` the agent surface sends, in code points.
PATH_MAX = 4096
#: The longest ``planId`` the agent surface sends, in code points.
ID_MAX = 256
#: Shown for a title that is empty once cleaned. Host text, so it carries no prefix.
UNTITLED = "Untitled step"
#: Put before every model-written title, so the text at the start of an entry is always the host's.
TITLE_NEUTRAL = "Step: "

_STATUS = {
    "todo": "pending",
    "waiting_input": "pending",
    "waiting_condition": "pending",
    "proposed": "pending",
    "running": "in_progress",
    "held": "in_progress",
    "done": "completed",
    "failed": "pending",
    "skipped": "pending",
}
_PLAN_STATUSES = ("proposed", "active", "waiting", "blocked", "done", "cancelled", "rejected")
_OWNERS = ("agent", "human")
_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
#: Every Unicode space separator (Zs), spelled out: each becomes an ASCII space.
_SPACES = re.compile("[ \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")


class PlanProjectionError(ValueError):
    """A plan snapshot this module will not guess at."""


def client_accepts_plan_updates(client_capabilities: Any) -> bool:
    """Whether ``clientCapabilities`` advertises plan updates: omitted or null means no; an object means yes."""
    return isinstance(_js.get(client_capabilities, "plan"), dict)


def update(snapshot: Mapping[str, Any], client: Mapping[str, Any]) -> dict[str, Any]:
    """The ``session/update`` that shows this plan: ``plan_update`` for a client that advertised plan, else ``plan``."""
    plan_id = _checked_id(snapshot.get("planId"), "planId")
    revision = snapshot.get("revision")
    if not _js.is_safe_integer(revision) or revision < 0:
        raise PlanProjectionError("revision must be a non-negative integer")
    status = snapshot.get("planStatus")
    if not isinstance(status, str) or status not in _PLAN_STATUSES:
        raise PlanProjectionError("unknown plan status")
    holding = _optional_id(snapshot.get("holdingApprovalId"), "holdingApprovalId")
    steps = snapshot.get("steps")
    if not isinstance(steps, list):
        raise PlanProjectionError("steps must be a list")
    if len(steps) > STEPS_MAX:
        raise PlanProjectionError(f"a plan carries at most {STEPS_MAX} steps")
    seen: set[str] = set()
    entries: list[dict[str, Any]] = []
    for step in steps:
        built = entry(step)
        step_id = built["_meta"][meta.PLAN_STEP]["id"]
        if step_id in seen:
            raise PlanProjectionError("duplicate step id")
        seen.add(step_id)
        entries.append(built)
    plan_meta = {
        meta.PLAN: {
            "planId": plan_id,
            "revision": revision,
            "planStatus": status,
            "holdingApprovalId": holding,
        }
    }
    if client.get("plan") is True:
        return {
            "sessionUpdate": "plan_update",
            "plan": {"type": "items", "planId": plan_id, "entries": entries, "_meta": plan_meta},
        }
    return {"sessionUpdate": "plan", "entries": entries, "_meta": plan_meta}


def removed(plan_id: str, client: Mapping[str, Any]) -> dict[str, Any] | None:
    """``plan_removed`` for a client that advertised plan; None (send nothing) for one that did not."""
    checked = _checked_id(plan_id, "planId")
    return (
        {"sessionUpdate": "plan_removed", "planId": checked} if client.get("plan") is True else None
    )


def entry(step: Any) -> dict[str, Any]:
    """One ACP ``PlanEntry``. The step is the caller's data and is checked here."""
    if not isinstance(step, Mapping):
        raise PlanProjectionError("a step must be an object")
    step_id = _checked_id(step.get("id"), "step id")
    state = step.get("state")
    if not isinstance(state, str) or state not in _STATUS:
        raise PlanProjectionError("unknown step state")
    owner = step.get("owner")
    if owner is None:
        owner = "agent"
    if not isinstance(owner, str) or owner not in _OWNERS:
        raise PlanProjectionError("unknown step owner")
    title_text = step.get("title")
    if not isinstance(title_text, str):
        raise PlanProjectionError("a step title must be a string")
    approval_id = _optional_id(step.get("approvalId"), "approvalId")
    # The host's labels, from the step's state and owner and nothing else; the model's title follows, prefixed.
    label = ("[failed] " if state == "failed" else "[skipped] " if state == "skipped" else "") + (
        "(you) " if owner == "human" else ""
    )
    return {
        "content": label + title(title_text),
        "priority": PRIORITY,
        "status": _STATUS[state],
        "_meta": {
            meta.PLAN_STEP: {
                "id": step_id,
                "state": state,
                "owner": owner,
                "approvalId": approval_id,
            }
        },
    }


def title(value: str) -> str:
    """A model-written title, made safe to show: one line, nothing hidden, always opening with TITLE_NEUTRAL, at most
    TITLE_MAX code points with the prefix. A title that cleans down to nothing is the host's UNTITLED."""
    text = strip_ansi_control_sequences(value)[0]
    text = unicodedata.normalize("NFKC", text)
    text = _HIDDEN.sub(" ", text)
    text = _SPACES.sub(" ", text)
    text = re.sub(" {2,}", " ", text)
    start = 0
    while start < len(text) and (
        text[start] == " " or unicodedata.category(text[start]).startswith("M")
    ):
        start += 1
    cleaned = _trim_space(text[start:])
    if cleaned == "":
        return UNTITLED
    full = TITLE_NEUTRAL + cleaned
    if len(full) > TITLE_MAX:
        return _trim_space(full[: TITLE_MAX - 1]) + "\u2026"
    return full


def _trim_space(text: str) -> str:
    begin = 1 if text.startswith(" ") else 0
    end = len(text) - 1 if text.endswith(" ") and len(text) > begin else len(text)
    return text[begin:end]


def _checked_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or _ID.match(value) is None:
        raise PlanProjectionError(f"{name} is not a valid id")
    return value


def _optional_id(value: Any, name: str) -> str | None:
    return None if value is None else _checked_id(value, name)
