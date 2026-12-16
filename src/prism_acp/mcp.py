"""A session's MCP servers, as the ACP client supplies them, with explicit credentials.

Ported from prism-acp-ts ``src/mcp.ts`` (and the PHP port's ``McpServers``). The whole list is validated before any
child starts, and a bad entry refuses the list rather than being dropped. Diagnostics name the field, never a URL,
header, argument or credential.

A server is a dict: ``{"name", "command", "args": [str], "env": [NamedValue]}`` for stdio, or
``{"type": "http"|"sse", "name", "url", "headers": [NamedValue]}``. A named value is ``{"name", "value"}``.
"""

from __future__ import annotations

import copy
import re
import secrets
from collections.abc import Mapping
from typing import Any, NoReturn

from . import _js, json_codec
from .jsonrpc import INVALID_PARAMS, RpcError

#: Codex's documented per-server tool approval modes (``mcp_servers.<id>.default_tools_approval_mode``).
TOOL_APPROVALS = ("auto", "prompt", "writes", "approve")

_ABSENT: Any = object()
#: Pass this for a field the caller omitted; ``None`` is an explicit null, which is refused where a list is required.
ABSENT: Any = _ABSENT

_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+\Z")
_JS_SPACE = "[" + re.escape(_js.WHITESPACE) + "]"
_BEARER_WORD = re.compile(r"Bearer(?:" + _JS_SPACE + r"|\Z)", re.IGNORECASE)
_BEARER_TOKEN = re.compile(r"Bearer[ \t]+(.+)\Z", re.IGNORECASE | re.DOTALL)
_ANY_SPACE = re.compile(_JS_SPACE)


class McpServersError(RpcError, ValueError):
    """An MCP server list that is refused. ``code`` is JSON-RPC invalid params, as the reference throws it."""

    def __init__(self, reason: str) -> None:
        super().__init__(INVALID_PARAMS, f"invalid mcpServers: {reason}")


def _invalid(reason: str) -> NoReturn:
    raise McpServersError(reason)


def read_disabled(value: Any, servers: list[dict[str, Any]]) -> list[str]:
    """A trusted host's deny list of inherited server names: distinct, valid, and none of the explicit servers."""
    if value is _ABSENT:
        return []
    if not isinstance(value, list):
        raise ValueError(  # noqa: TRY004  (one refusal type for every malformed list, as the reference)
            "disabledMcpServers must be an array of distinct non-empty names"
        )
    active = {server["name"] for server in servers}
    seen: set[str] = set()
    for name in value:
        if (
            not isinstance(name, str)
            or _js.trim(name) != name
            or name == ""
            or re.search(r"[\x00-\x1f\x7f]", name) is not None
            or name in seen
            or name in active
        ):
            raise ValueError(
                "disabledMcpServers must contain distinct valid names, separate from explicit mcpServers"
            )
        seen.add(name)
    return list(value)


def read(value: Any = _ABSENT) -> list[dict[str, Any]]:
    """Validate the entire list. Absent is no servers; an explicit null is not a list and is refused."""
    if value is _ABSENT:
        return []
    if not isinstance(value, list):
        _invalid("must be an array")
    names: set[str] = set()
    servers: list[dict[str, Any]] = []
    for index, entry in enumerate(value):
        prefix = f"entry {index}"
        if not isinstance(entry, dict):
            _invalid(f"{prefix} must be an object")
        name = _text(entry.get("name"), f"{prefix}.name", False)
        if name in names:
            _invalid(f"{prefix} has a duplicate server name")
        names.add(name)
        kind = entry.get("type")
        if kind in ("http", "sse"):
            url = _text(entry.get("url"), f"{prefix}.url", False)
            if not _is_http_url(url):
                _invalid(f"{prefix}.url must be an absolute HTTP or HTTPS URL")
            servers.append(
                {
                    "type": kind,
                    "name": name,
                    "url": url,
                    "headers": _pairs(entry.get("headers"), f"{prefix}.headers", True),
                }
            )
            continue
        if "type" in entry and kind != "stdio":
            _invalid(f"{prefix} has an unsupported transport")
        command = _text(entry.get("command"), f"{prefix}.command", False)
        if not command.startswith("/") and re.match(r"[A-Za-z]:[\\/]", command) is None:
            _invalid(f"{prefix}.command must be an absolute path")
        args = entry.get("args")
        if not isinstance(args, list):
            _invalid(f"{prefix}.args must be an array")
        servers.append(
            {
                "name": name,
                "command": command,
                "args": [_text(arg, f"{prefix}.args", True) for arg in args],
                "env": _pairs(entry.get("env"), f"{prefix}.env", False),
            }
        )
    return servers


def assert_support(servers: list[dict[str, Any]], capabilities: Mapping[str, Any]) -> None:
    for server in servers:
        kind = server.get("type", "stdio")
        if kind == "http" and not capabilities.get("http"):
            _invalid("HTTP transport is not supported by this driver")
        if kind == "sse" and not capabilities.get("sse"):
            _invalid("SSE transport is not supported by this driver")


def claude_config(servers: list[dict[str, Any]]) -> dict[str, Any]:
    """The ``--mcp-config`` document for Claude."""
    entries: dict[str, Any] = {}
    for server in servers:
        if "command" in server:
            entries[server["name"]] = {
                "type": "stdio",
                "command": server["command"],
                "args": list(server["args"]),
                "env": _named_values(server["env"]),
            }
        else:
            entries[server["name"]] = {
                "type": server["type"],
                "url": server["url"],
                "headers": _named_values(server["headers"]),
            }
    return {"mcpServers": json_codec.ordered(entries)}


def codex_config(
    servers: list[dict[str, Any]], approval: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """App Server thread/start and thread/resume config overrides. ``approval`` names servers in the list only, and
    only Codex's documented modes: anything else is refused, loudly, rather than dropped."""
    approval = approval or {}
    assert_support(servers, {"http": True, "sse": False})
    names = [server["name"] for server in servers]
    for name, mode in approval.items():
        if name not in names:
            _invalid(
                f"mcpToolApproval names {json_codec.encode(name)}, which is not one of the MCP servers given"
            )
        if mode not in TOOL_APPROVALS:
            _invalid(
                f"mcpToolApproval for {json_codec.encode(name)} is {json_codec.encode(mode)}; "
                "Codex documents auto, prompt, writes and approve"
            )
    entries: dict[str, Any] = {}
    for server in servers:
        entry: dict[str, Any] = (
            {
                "command": server["command"],
                "args": list(server["args"]),
                "env": _named_values(server["env"]),
            }
            if "command" in server
            else {"url": server["url"], "http_headers": _named_values(server["headers"])}
        )
        if server["name"] in approval:
            entry["default_tools_approval_mode"] = approval[server["name"]]
        entries[server["name"]] = entry
    return {"mcp_servers": json_codec.ordered(entries)}


def codex_session_config(
    servers: list[dict[str, Any]], approval: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """``{"config": dict | None, "env": dict}``: explicit HTTP bearers bound to a fresh variable in this child's
    environment, never in thread config or argv.

    The approval map is validated even when there are no servers (as the PHP port does, deliberately): a policy
    naming a server that does not exist is refused rather than silently ignored.
    """
    config = codex_config(servers, approval)
    if not servers:
        return {"config": None, "env": {}}
    env: dict[str, str] = {}
    for server in servers:
        if "command" in server:
            continue
        for header in server["headers"]:
            if header["name"].lower() != "authorization":
                continue
            authorization = header["value"].strip(" \t")
            if _BEARER_WORD.match(authorization) is None:
                continue
            match = _BEARER_TOKEN.match(authorization)
            if match is None or _ANY_SPACE.search(match.group(1)) is not None:
                _invalid("Bearer Authorization must contain a non-empty token without whitespace")
            name = "PRISM_ACP_MCP_TOKEN_" + secrets.token_hex(16).upper()
            env[name] = match.group(1)
            entry = config["mcp_servers"][server["name"]]
            entry["bearer_token_env_var"] = name
            entry["http_headers"] = {
                field: value
                for field, value in entry["http_headers"].items()
                if field.lower() != "authorization"
            }
    if env:
        # Native shell snapshots persist exported environment values: no per-session bearer becomes a file.
        config["features"] = {"shell_snapshot": False}
    return {"config": config, "env": env}


def codex_shell_policy(
    config: dict[str, Any], bindings: list[str], effective: Any
) -> dict[str, Any]:
    """Preserve effective native shell policy, adding exclusions for precisely these bearer names."""

    def invalid() -> NoReturn:
        raise RuntimeError(
            "Codex returned a shell environment policy that cannot safely exclude MCP bearer bindings"
        )

    policy = {} if effective is None or effective is _ABSENT else effective
    if not isinstance(policy, dict):
        invalid()
    raw_excluded = policy.get("exclude")
    excluded = [] if raw_excluded is None else raw_excluded
    if not _string_list(excluded):
        invalid()
    raw_set = policy.get("set")
    assigned = {} if raw_set is None else raw_set
    if not isinstance(assigned, dict):
        invalid()
    names = {name.upper() for name in bindings}
    # Native set runs AFTER exclusions: a conflicting assignment must not restore a credential binding.
    if any(name.upper() in names for name in assigned):
        invalid()
    preserved = {field: value for field, value in policy.items() if value is not None}
    filters = policy.get("filters")
    if filters is not None:
        if not isinstance(filters, dict):
            invalid()
        if any(value not in ("include", "exclude") for value in filters.values()):
            invalid()
        include_only = policy.get("include_only")
        if excluded or (isinstance(include_only, list) and include_only):
            invalid()
        preserved.pop("exclude", None)
        preserved.pop("include_only", None)
        preserved["filters"] = {**filters, **{name: "exclude" for name in bindings}}
    else:
        preserved["exclude"] = [*excluded, *bindings]
    return {**config, "shell_environment_policy": preserved}


def codex_disabled_config(
    config: dict[str, Any] | None, disabled: list[str], inherited: dict[str, Any]
) -> dict[str, Any]:
    """A disabled native entry still needs a valid transport. URL fields are never mixed into a stdio entry."""
    raw = (config or {}).get("mcp_servers")
    entries: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
    if raw is not None and not isinstance(raw, dict):
        raise RuntimeError("validated MCP configuration lost its server dictionary")
    for name in disabled:
        present = name in inherited
        existing = inherited.get(name) if present else None
        if present and not isinstance(existing, dict):
            raise RuntimeError("Codex returned invalid inherited MCP configuration")
        transport: dict[str, Any]
        if existing is None:
            transport = {"url": "http://127.0.0.1:1"}
        elif isinstance(existing.get("command"), str) and existing["command"] != "":
            if "args" in existing and not _string_list(existing["args"]):
                raise RuntimeError("Codex returned invalid inherited MCP configuration")
            transport = {"command": existing["command"]}
            if "args" in existing:
                transport["args"] = list(existing["args"])
        elif isinstance(existing.get("url"), str) and existing["url"] != "":
            transport = {"url": existing["url"]}
        else:
            raise RuntimeError("Codex returned invalid inherited MCP transport")
        transport["enabled"] = False
        entries[name] = transport
    result = copy.copy(config) if config is not None else {}
    result["mcp_servers"] = entries
    return result


def _string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(entry, str) for entry in value)


def _is_http_url(url: str) -> bool:
    """Whether a URL is absolute HTTP(S) as the WHATWG URL parser reads it: leading and trailing C0 controls and
    spaces removed, the scheme matched without case, and a non-empty host made of no forbidden code point. Where this
    subset and that parser could differ, it refuses."""
    url = re.sub(r"\A[\x00-\x20]+|[\x00-\x20]+\Z", "", url)
    url = re.sub(r"[\t\n\r]", "", url)
    match = re.match(r"(https?):(.*)\Z", url, re.IGNORECASE | re.DOTALL)
    if match is None:
        return False
    rest = match.group(2).lstrip("/\\")
    authority = re.split(r"[/\\?#]", rest, maxsplit=1)[0]
    at = authority.rfind("@")
    host_port = authority if at == -1 else authority[at + 1 :]
    if host_port.startswith("["):
        return re.match(r"\[[0-9A-Fa-f:.]+\](?::[0-9]*)?\Z", host_port) is not None
    colon = host_port.rfind(":")
    host = host_port if colon == -1 else host_port[:colon]
    port = "" if colon == -1 else host_port[colon + 1 :]
    if port != "" and (not (port.isascii() and port.isdigit()) or int(port) > 65535):
        return False
    if host == "" or re.search(r"[\x00-\x20#%/:<>?@\[\\\]^|\x7f]", host) is not None:
        return False
    return not _ends_in_number(host) or _is_ipv4(host)


def _ascii_digits(text: str) -> bool:
    return text != "" and text.isascii() and text.isdigit()


def _ends_in_number(host: str) -> bool:
    labels = host.split(".")
    if labels[-1] == "" and len(labels) > 1:
        labels.pop()
    last = labels[-1]
    return last != "" and (
        _ascii_digits(last) or re.match(r"0[xX][0-9A-Fa-f]*\Z", last) is not None
    )


def _is_ipv4(host: str) -> bool:
    parts = host.split(".")
    if parts[-1] == "" and len(parts) > 1:
        parts.pop()
    if len(parts) > 4:
        return False
    numbers: list[int] = []
    for part in parts:
        if part == "":
            return False
        hexadecimal = re.match(r"0[xX]([0-9A-Fa-f]*)\Z", part)
        if hexadecimal is not None:
            numbers.append(int(hexadecimal.group(1) or "0", 16))
        elif len(part) > 1 and part[0] == "0":
            if re.match(r"[0-7]+\Z", part[1:]) is None:
                return False
            numbers.append(int(part[1:], 8))
        elif _ascii_digits(part):
            numbers.append(int(part))
        else:
            return False
    last = numbers.pop()
    if any(number > 255 for number in numbers):
        return False
    limit: int = 256 ** (5 - len(parts))
    return last < limit


def _named_values(values: list[dict[str, str]]) -> dict[str, str]:
    return json_codec.ordered([(pair["name"], pair["value"]) for pair in values])


def _pairs(value: Any, field: str, header: bool) -> list[dict[str, str]]:
    if not isinstance(value, list):
        _invalid(f"{field} must be an array")
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for entry in value:
        if not isinstance(entry, dict):
            _invalid(f"{field} entries must be objects")
        name = _text(entry.get("name"), f"{field}.name", False)
        bad = (
            _HEADER_NAME.match(name) is None if header else re.search(r"[=\r\n]", name) is not None
        )
        if bad:
            _invalid(f"{field} contains an invalid name")
        folded = name.lower()
        if folded in seen:
            _invalid(f"{field} contains duplicate names")
        seen.add(folded)
        item = _text(entry.get("value"), f"{field}.value", True)
        if header and re.search(r"[\r\n]", item) is not None:
            _invalid(f"{field} contains an invalid header value")
        out.append({"name": name, "value": item})
    return out


def _text(value: Any, field: str, empty: bool) -> str:
    if not isinstance(value, str) or "\x00" in value or (not empty and _js.trim(value) == ""):
        _invalid(f"{field} must be {'a' if empty else 'a non-empty'} string without NUL")
    return value
