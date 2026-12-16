"""Windows command lines and command resolution. Ported from the PHP port's WindowsCommandTest and prism-acp-ts
test/process-tree.test.ts.

The provider is never run through a shell, so its arguments must survive CreateProcess exactly, shell metacharacters
included; and a command name never resolves against the current directory, where a hostile repository could plant a
``claude.exe``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import windows_only

from prism_acp.process.errors import ProcessTreeError
from prism_acp.process.windows_command import command_line, is_absolute, resolve


def test_quotes_only_what_needs_it() -> None:
    assert command_line(["C:\\a\\node.exe", "x", "a b", ""]) == 'C:\\a\\node.exe x "a b" ""'
    assert command_line(['say "hi"']) == '"say \\"hi\\""'
    assert command_line(["dir\\"]) == "dir\\"
    assert command_line(["a dir\\"]) == '"a dir\\\\"'


@pytest.mark.parametrize(
    ("arg", "quoted"),
    [
        ("tab\there", '"tab\there"'),
        ('a\\"b', '"a\\\\\\"b"'),
        ("a\\\\b c", '"a\\\\b c"'),
        ("trailing\\\\ ", '"trailing\\\\ "'),
        ("\\\\host\\share", "\\\\host\\share"),
        ("a&b|c>d", "a&b|c>d"),
    ],
)
def test_quotes_backslashes_and_quotes_by_the_command_line_to_argv_rules(
    arg: str, quoted: str
) -> None:
    assert command_line([arg]) == quoted


@pytest.mark.parametrize("arg", ["a\x00b", "\x00", "ok\x00 --dangerously-skip-permissions"])
def test_refuses_a_nul_which_would_silently_cut_the_command_line(arg: str) -> None:
    with pytest.raises(ProcessTreeError, match="NUL"):
        command_line(["C:\\a.exe", arg])


ARGS = [
    "plain",
    "with space",
    'quote"inside',
    "trailing\\",
    "trailing space\\ ",
    "",
    "a&b|c>d %PATH% ^x",
    "\u00fcn\u00efc\u00f6d\u00e9",
    '\\\\host\\share\\"x"',
    "$(echo hi)",
    "--flag=a b",
    '"',
    '\\"',
]


@windows_only
def test_arguments_arrive_exactly_in_a_real_child_with_no_shell(tmp_path: Path) -> None:
    script = tmp_path / "argv.py"
    script.write_text(
        "import json, sys\nsys.stdout.write(json.dumps(sys.argv[1:], ensure_ascii=True))\n",
        encoding="utf-8",
    )
    line = command_line([sys.executable, "-I", str(script), *ARGS])
    # A string is handed to CreateProcess verbatim; no shell reads it.
    done = subprocess.run(line, capture_output=True, check=True, timeout=60, shell=False)
    assert json.loads(done.stdout) == ARGS


def test_is_absolute_accepts_drive_and_unc_paths_only() -> None:
    assert is_absolute("C:\\x")
    assert is_absolute("c:/x")
    assert is_absolute("\\\\server\\share")
    assert not is_absolute("C:x")
    assert not is_absolute(".\\claude.exe")
    assert not is_absolute("claude")
    assert not is_absolute("\\x")


SHIM = (
    "@ECHO off\r\nGOTO start\r\n:find_dp0\r\nSET dp0=%~dp0\r\nEXIT /b\r\n:start\r\nSETLOCAL\r\n"
    "CALL :find_dp0\r\n\r\n"
    'IF EXIST "%dp0%\\node.exe" (\r\n'
    '  SET "_prog=%dp0%\\node.exe"\r\n'
    ") ELSE (\r\n"
    '  SET "_prog=node"\r\n'
    "  SET PATHEXT=%PATHEXT:;.JS;=;%\r\n"
    ")\r\n\r\n"
    'endLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & "%_prog%"  '
    '"%dp0%\\node_modules\\@openai\\codex\\bin\\codex.js" %*\r\n'
)


def _shim_dir(root: Path) -> str:
    bin_dir = root / "node_modules" / "@openai" / "codex" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "codex.js").write_text("", encoding="utf-8")
    (root / "codex.cmd").write_text(SHIM, encoding="utf-8", newline="")
    return str(root)


@windows_only
def test_runs_an_npm_shim_as_node_and_its_script_with_the_shims_own_node(tmp_path: Path) -> None:
    directory = _shim_dir(tmp_path)
    (tmp_path / "node.exe").write_bytes(b"")
    resolved = resolve("codex", {"PATH": directory, "PATHEXT": ".COM;.EXE;.BAT;.CMD"})
    assert resolved.application == directory + "\\node.exe"
    assert resolved.args == [directory + "\\node_modules\\@openai\\codex\\bin\\codex.js"]


@windows_only
def test_refuses_a_batch_file_that_is_not_an_npm_shim(tmp_path: Path) -> None:
    (tmp_path / "claude.cmd").write_text("@echo off\r\nclaude-real.exe %*\r\n", encoding="utf-8")
    with pytest.raises(ProcessTreeError, match="not an npm shim"):
        resolve("claude", {"PATH": str(tmp_path)})


@windows_only
def test_refuses_a_shim_whose_script_does_not_exist(tmp_path: Path) -> None:
    directory = _shim_dir(tmp_path)
    (tmp_path / "node_modules" / "@openai" / "codex" / "bin" / "codex.js").unlink()
    with pytest.raises(ProcessTreeError, match="does not exist"):
        resolve("codex", {"PATH": directory})


@windows_only
def test_runs_an_exe_as_itself_never_searches_the_cwd_and_refuses_a_relative_path(
    tmp_path: Path,
) -> None:
    (tmp_path / "claude.exe").write_bytes(b"")
    assert resolve("claude", {"PATH": str(tmp_path)}).application == str(tmp_path) + "\\claude.exe"
    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        with pytest.raises(ProcessTreeError, match="not found"):
            resolve("claude", {"PATH": ""})
        with pytest.raises(ProcessTreeError, match="absolute"):
            resolve(".\\claude.exe", {"PATH": ""})
        # A relative PATH entry (".", or a bare name) is skipped, not resolved against the cwd.
        with pytest.raises(ProcessTreeError, match="not found"):
            resolve("claude", {"PATH": ".;" + tmp_path.name})
    finally:
        os.chdir(cwd)


@windows_only
def test_refuses_an_extension_that_needs_a_shell(tmp_path: Path) -> None:
    (tmp_path / "claude.ps1").write_text("", encoding="utf-8")
    with pytest.raises(ProcessTreeError, match="cannot be run without a shell"):
        resolve("claude", {"PATH": str(tmp_path), "PATHEXT": ".PS1"})


@windows_only
def test_reads_path_and_pathext_case_insensitively_and_unquotes_entries(tmp_path: Path) -> None:
    (tmp_path / "claude.exe").write_bytes(b"")
    resolved = resolve("claude", {"Path": f'"{tmp_path}"', "PathExt": ".EXE"})
    assert resolved.application == str(tmp_path) + "\\claude.exe"
