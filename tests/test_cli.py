"""The ``prism-acp`` command: its options, its refusals, and that a failure prints nothing a payload could carry."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import windows_only

from prism_acp import VERSION, cli
from prism_acp.process import ContainmentUnavailable

SRC = str(Path(__file__).resolve().parent.parent / "src")


def test_help_and_version() -> None:
    out = io.StringIO()
    assert cli.main(["--help"], out, io.StringIO()) == 0
    assert out.getvalue() == cli.HELP
    out = io.StringIO()
    assert cli.main(["--version"], out, io.StringIO()) == 0
    assert out.getvalue() == VERSION + "\n"


@pytest.mark.parametrize(
    "argv",
    [
        ["--provider=gemini"],
        ["--provider="],
        ["--provider"],
        ["--unknown=1"],
        ["--provider=claude", "--provider=codex"],
        ["--model=a", "--model=b"],
        ["positional"],
        ["--cwd"],
    ],
)
def test_unknown_empty_or_repeated_options_are_refused(argv: list[str]) -> None:
    with pytest.raises(cli.UsageError):
        cli.parse(argv)


def test_refuses_every_platform_but_windows_before_a_provider_starts(tmp_path: Path) -> None:
    with pytest.raises(ContainmentUnavailable):
        cli.build({"provider": "claude", "cwd": str(tmp_path)}, platform="linux")
    with pytest.raises(ContainmentUnavailable):
        cli.build({"provider": "codex"}, platform="darwin")


def test_the_working_directory_must_be_absolute_and_exist(tmp_path: Path) -> None:
    with pytest.raises(cli.UsageError):
        cli.build({"cwd": "relative\\dir"}, platform="win32")
    with pytest.raises(cli.UsageError):
        cli.build({"cwd": str(tmp_path / "missing")}, platform="win32")


# As the reference refuses: empty (by JavaScript's trim, so no-break spaces count as empty) or shaped like a flag.
@pytest.mark.parametrize(
    "model", ["-oops", "--dangerously-skip-permissions", "", "  ", "\u00a0\ufeff"]
)
def test_a_model_that_is_empty_or_could_be_read_as_a_flag_is_refused(
    model: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError):
        cli.build({"cwd": str(tmp_path), "model": model}, platform="win32")


@windows_only  # an absolute working directory is a Windows path here
def test_claude_asks_before_every_tool_and_declares_permission_requests(tmp_path: Path) -> None:
    base, capabilities, provider = cli.build(
        {"cwd": str(tmp_path), "model": "claude-sonnet-5-5"}, platform="win32"
    )
    assert provider == "claude"
    assert list(base.permission_prompts) == ["*"]
    assert base.model == "claude-sonnet-5-5"
    assert base.binary == "claude"
    assert capabilities["permissionRequests"] is True


@windows_only  # an absolute working directory is a Windows path here
def test_codex_uses_its_own_defaults(tmp_path: Path) -> None:
    base, _capabilities, provider = cli.build(
        {"provider": "codex", "cwd": str(tmp_path), "codex-binary": "C:\\tools\\codex.exe"},
        platform="win32",
    )
    assert provider == "codex"
    assert base.binary == "C:\\tools\\codex.exe"
    assert base.approval_policy is None


def test_a_failure_prints_one_generic_line_and_nothing_from_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-ant-PRIVATE-MARKER C:\\Users\\someone\\.claude"

    def explode(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError(secret)

    monkeypatch.setattr(cli, "build", explode)
    out, err = io.StringIO(), io.StringIO()
    assert cli.main([], out, err) == 1
    assert err.getvalue() == cli.FAILED
    assert out.getvalue() == ""
    assert "PRIVATE" not in err.getvalue()


def test_the_module_entry_point_runs_and_refuses_with_exit_code_1() -> None:
    env = {**os.environ, "PYTHONPATH": SRC}
    done = subprocess.run(
        [sys.executable, "-m", "prism_acp", "--provider=nope"],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    assert done.returncode == 1
    assert done.stdout == b""
    assert done.stderr.decode("utf-8").replace("\r\n", "\n") == cli.FAILED
    version = subprocess.run(
        [sys.executable, "-m", "prism_acp", "--version"],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    assert version.returncode == 0
    assert version.stdout.decode("utf-8").strip() == VERSION
