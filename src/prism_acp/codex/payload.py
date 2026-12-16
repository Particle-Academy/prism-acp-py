"""Field-privacy and bounded-text rules shared by the Codex driver's mappers. Ported from the PHP port's
``CodexPayload``, which follows the pinned TypeScript driver."""

from __future__ import annotations

import re
from typing import Any

from .. import _js
from ..jsonrpc import RpcError
from ..private_directory import DirectoryCleanupError, DirectoryProtectionError
from ..text import strip_ansi_control_sequences

_PRIVATE_KEY = re.compile(r"(?:account|credit|ratelimit|limit).*id\Z", re.DOTALL)
_SENSITIVE_PARENTS = (
    "account",
    "ratelimit",
    "ratelimits",
    "limit",
    "ratelimitresetcredits",
    "credit",
    "credits",
)
_WHITESPACE = re.compile(
    "[\u0009-\u000d \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]+"
)


def strip_private_identifiers(value: Any, sensitive: bool = False) -> Any:
    """A copy without account, credit and rate-limit identifiers. Inside a sensitive subtree a bare ``id`` goes too."""
    if isinstance(value, list):
        return [strip_private_identifiers(entry, sensitive) for entry in value]
    if not isinstance(value, dict):
        return value
    result: dict[str, Any] = {}
    for key, entry in value.items():
        normalized = str(key).replace("_", "").replace("-", "").lower()
        if _PRIVATE_KEY.search(normalized) is not None or (sensitive and normalized == "id"):
            continue
        child = sensitive or normalized in _SENSITIVE_PARENTS
        result[key] = strip_private_identifiers(entry, child)
    return result


def describe(value: Any) -> str:
    """A value by its shape only: a string is its length, never its text."""
    return _js.describe(value)


def public_update(session_update: str, value: dict[str, Any]) -> dict[str, Any]:
    public = strip_private_identifiers(value)
    update: dict[str, Any] = {"sessionUpdate": session_update}
    for key, entry in public.items():
        update[key] = entry
    return update


def safe_error(prefix: str, cause: BaseException) -> str:
    """A failure as text that carries no provider-controlled content beyond a cleaned, bounded RPC message."""
    if isinstance(cause, (DirectoryProtectionError, DirectoryCleanupError)):
        # Both types construct fixed structural messages, without a path or credential.
        return f"{prefix} ({cause.kind}): {cause}"
    if isinstance(cause, RpcError):
        cleaned = _WHITESPACE.sub(" ", strip_ansi_control_sequences(cause.message)[0])
        message = _js.slice_units(_js.trim(cleaned), 300)
        return f"{prefix} (RPC code {cause.code}" + ("" if message == "" else f": {message}") + ")"
    # The cross-language contract is structural, never an exception's message.
    return f"{prefix} (Error)"


def tail(text: str, units: int) -> str:
    """The last ``units`` UTF-16 units, without manufacturing a lone surrogate: a pair the cut would split is
    dropped whole."""
    if _js.length(text) <= units:
        return text
    count = 0
    start = len(text)
    for index in range(len(text) - 1, -1, -1):
        width = 2 if ord(text[index]) > 0xFFFF else 1
        if count + width > units:
            break
        count += width
        start = index
    return text[start:]


def text_tool_content(text: str) -> list[dict[str, Any]]:
    return [{"type": "content", "content": {"type": "text", "text": text}}]


def text_from_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    return "".join(_js.string(entry, "text") or "" for entry in value)


def status(value: Any, exit_code: Any = None) -> str:
    if value == "failed" or value == "declined" or (_js.is_number(exit_code) and exit_code != 0):
        return "failed"
    if value == "completed" or (value == "exited" and _js.is_number(exit_code) and exit_code == 0):
        return "completed"
    return "in_progress"
