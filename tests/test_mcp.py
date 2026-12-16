"""MCP server lists: hostile names, URLs, headers and bearer tokens are refused before any config is written."""

from __future__ import annotations

import re
from typing import Any

import pytest

from prism_acp import mcp
from prism_acp.jsonrpc import INVALID_PARAMS

STDIO = {"name": "files", "command": "/usr/bin/files-mcp", "args": ["--root", "/srv"], "env": []}


def http(
    name: str = "remote", url: str = "https://mcp.example.test/v1", headers: Any = None
) -> dict[str, Any]:
    return {"type": "http", "name": name, "url": url, "headers": [] if headers is None else headers}


def refused(value: Any) -> str:
    with pytest.raises(mcp.McpServersError) as caught:
        mcp.read(value)
    assert caught.value.code == INVALID_PARAMS
    return str(caught.value)


def test_absent_is_no_servers_and_null_is_refused() -> None:
    assert mcp.read() == []
    assert "must be an array" in refused(None)


def test_reads_stdio_and_http() -> None:
    servers = mcp.read([STDIO, http(headers=[{"name": "X-Team", "value": "a"}])])
    assert servers[0] == {
        "name": "files",
        "command": "/usr/bin/files-mcp",
        "args": ["--root", "/srv"],
        "env": [],
    }
    assert servers[1]["headers"] == [{"name": "X-Team", "value": "a"}]


@pytest.mark.parametrize("name", ["", " ", "\u3000", None, 7, "a\x00b"])
def test_empty_or_nul_names_are_refused(name: Any) -> None:
    assert "entry 0.name" in refused([{**STDIO, "name": name}])


def test_duplicate_server_names_are_refused() -> None:
    assert "duplicate server name" in refused([STDIO, {**STDIO}])


@pytest.mark.parametrize("command", ["files-mcp", "./files-mcp", "..\\files-mcp", "C:files"])
def test_relative_commands_are_refused(command: str) -> None:
    assert "must be an absolute path" in refused([{**STDIO, "command": command}])


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ftp://example.test/",
        "https://",
        "http://[::1",
        "https://999.1.1.1/",
        "https://1.2.3.4.5/",
        "mcp.example.test/v1",
    ],
)
def test_non_http_urls_are_refused(url: str) -> None:
    assert "absolute HTTP or HTTPS URL" in refused([http(url=url)])


@pytest.mark.parametrize("name", ["X Team", "X:Team", "X\r\nInjected", "", "X\xe9"])
def test_invalid_header_names_are_refused(name: str) -> None:
    message = refused([http(headers=[{"name": name, "value": "v"}])])
    assert "headers" in message


@pytest.mark.parametrize("value", ["a\r\nX-Injected: 1", "a\nb", "a\rb"])
def test_header_values_cannot_split_lines(value: str) -> None:
    assert "invalid header value" in refused([http(headers=[{"name": "X-A", "value": value}])])


def test_header_names_are_unique_in_any_case() -> None:
    headers = [{"name": "Authorization", "value": "a"}, {"name": "authorization", "value": "b"}]
    assert "duplicate names" in refused([http(headers=headers)])


@pytest.mark.parametrize("name", ["A=B", "A\nB", "A\rB"])
def test_invalid_env_names_are_refused(name: str) -> None:
    assert "invalid name" in refused([{**STDIO, "env": [{"name": name, "value": "x"}]}])


def test_unknown_transport_is_refused() -> None:
    assert "unsupported transport" in refused([{**STDIO, "type": "websocket"}])


def test_assert_support_refuses_missing_transports() -> None:
    servers = mcp.read([http(), {**http("events"), "type": "sse"}])
    with pytest.raises(mcp.McpServersError, match="HTTP transport"):
        mcp.assert_support(servers, {})
    with pytest.raises(mcp.McpServersError, match="SSE transport"):
        mcp.assert_support(servers, {"http": True})
    mcp.assert_support(mcp.read([STDIO]), {})


def test_claude_config_shape() -> None:
    config = mcp.claude_config(mcp.read([STDIO, http(headers=[{"name": "X-A", "value": "1"}])]))
    assert config == {
        "mcpServers": {
            "files": {
                "type": "stdio",
                "command": "/usr/bin/files-mcp",
                "args": ["--root", "/srv"],
                "env": {},
            },
            "remote": {
                "type": "http",
                "url": "https://mcp.example.test/v1",
                "headers": {"X-A": "1"},
            },
        }
    }


def test_codex_approval_names_only_given_servers_and_documented_modes() -> None:
    servers = mcp.read([STDIO])
    with pytest.raises(mcp.McpServersError, match="not one of the MCP servers given"):
        mcp.codex_config(servers, {"other": "auto"})
    with pytest.raises(mcp.McpServersError, match="Codex documents"):
        mcp.codex_config(servers, {"files": "yolo"})
    entry = mcp.codex_config(servers, {"files": "prompt"})["mcp_servers"]["files"]
    assert entry["default_tools_approval_mode"] == "prompt"


def test_session_config_validates_approval_with_no_servers() -> None:
    with pytest.raises(mcp.McpServersError):
        mcp.codex_session_config([], {"ghost": "auto"})
    assert mcp.codex_session_config([]) == {"config": None, "env": {}}


def test_bearer_moves_out_of_config_into_a_fresh_env_binding() -> None:
    token = "dummy-bearer-value"
    servers = mcp.read([http(headers=[{"name": "authorization", "value": f"Bearer {token}"}])])
    first = mcp.codex_session_config(servers)
    second = mcp.codex_session_config(servers)
    [name] = first["env"]
    assert re.fullmatch(r"PRISM_ACP_MCP_TOKEN_[0-9A-F]{32}", name)
    assert name not in second["env"]  # fresh per session
    assert first["env"][name] == token
    entry = first["config"]["mcp_servers"]["remote"]
    assert entry["bearer_token_env_var"] == name
    assert entry["http_headers"] == {}
    assert token not in repr(first["config"])
    assert first["config"]["features"] == {"shell_snapshot": False}


@pytest.mark.parametrize(
    "value",
    [
        "Bearer",
        "Bearer ",
        "Bearer private token",
        "Bearer a\u00a0b",
        "Bearer a\ufeffb",
        "Bearer a\u2028b",
        "Bearer\u00a0token",
    ],
)
def test_malformed_bearer_is_refused(value: str) -> None:
    servers = mcp.read([http(headers=[{"name": "Authorization", "value": value}])])
    with pytest.raises(mcp.McpServersError, match="Bearer Authorization must contain"):
        mcp.codex_session_config(servers)


def test_non_bearer_authorization_stays_a_header() -> None:
    servers = mcp.read([http(headers=[{"name": "Authorization", "value": "Basic abc"}])])
    result = mcp.codex_session_config(servers)
    assert result["env"] == {}
    assert result["config"]["mcp_servers"]["remote"]["http_headers"] == {
        "Authorization": "Basic abc"
    }


def test_shell_policy_excludes_bindings() -> None:
    policy = mcp.codex_shell_policy(
        {"a": 1}, ["PRISM_ACP_MCP_TOKEN_X"], {"exclude": ["HOME"], "inherit": "all"}
    )
    assert policy == {
        "a": 1,
        "shell_environment_policy": {
            "exclude": ["HOME", "PRISM_ACP_MCP_TOKEN_X"],
            "inherit": "all",
        },
    }
    filtered = mcp.codex_shell_policy({}, ["B"], {"filters": {"A": "include"}})
    assert filtered["shell_environment_policy"]["filters"] == {"A": "include", "B": "exclude"}


@pytest.mark.parametrize("name", ["PRISM_ACP_MCP_TOKEN_X", "prism_acp_mcp_token_x"])
def test_shell_policy_refuses_a_set_that_restores_a_binding(name: str) -> None:
    with pytest.raises(RuntimeError, match="cannot safely exclude"):
        mcp.codex_shell_policy({}, ["PRISM_ACP_MCP_TOKEN_X"], {"set": {name: "x"}})


@pytest.mark.parametrize(
    "effective",
    [
        [],
        "x",
        {"exclude": "HOME"},
        {"set": []},
        {"filters": {"A": "maybe"}},
        {"filters": {}, "exclude": ["A"]},
    ],
)
def test_shell_policy_refuses_unreadable_policy(effective: Any) -> None:
    with pytest.raises(RuntimeError, match="cannot safely exclude"):
        mcp.codex_shell_policy({}, ["B"], effective)


@pytest.mark.parametrize(
    "disabled", [[""], [" duplicate"], ["duplicate "], ["bad\nname"], ["dup", "dup"], [None], [1]]
)
def test_disabled_names_are_refused(disabled: list[Any]) -> None:
    with pytest.raises(ValueError, match="disabledMcpServers"):
        mcp.read_disabled(disabled, [])


def test_disabled_names_cannot_overlap_explicit_servers() -> None:
    with pytest.raises(ValueError, match="separate from explicit"):
        mcp.read_disabled(["files"], mcp.read([STDIO]))
    assert mcp.read_disabled(["other"], mcp.read([STDIO])) == ["other"]


def test_disabled_config_keeps_a_valid_transport() -> None:
    result = mcp.codex_disabled_config(
        None,
        ["a", "b", "c"],
        {
            "a": {"command": "/bin/a", "args": ["x"], "env": {"SECRET": "s"}},
            "b": {"url": "https://b.test", "x": 1},
        },
    )
    assert result["mcp_servers"] == {
        "a": {"command": "/bin/a", "args": ["x"], "enabled": False},
        "b": {"url": "https://b.test", "enabled": False},
        "c": {"url": "http://127.0.0.1:1", "enabled": False},
    }


@pytest.mark.parametrize(
    "inherited", [{"a": "x"}, {"a": {}}, {"a": {"command": "/b", "args": [1]}}]
)
def test_disabled_config_refuses_invalid_inherited_entries(inherited: dict[str, Any]) -> None:
    with pytest.raises(RuntimeError):
        mcp.codex_disabled_config(None, ["a"], inherited)
