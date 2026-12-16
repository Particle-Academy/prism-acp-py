"""Private directories: made owner-only before anything is written, verified by metadata alone, and refused with a
structural message that names no path."""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
from conftest import windows_only

from prism_acp import private_directory as pd

PERMISSIONS = (
    "Private directory is not verifiably private. Reset this folder's permissions using the documented chmod/icacls "
    "commands, or choose a new app-owned directory. Restore current-user ownership and owner-only access before "
    "retrying."
)


def test_messages_are_the_reference_messages() -> None:
    assert str(pd.DirectoryProtectionError()) == PERMISSIONS
    assert str(pd.DirectoryProtectionError(True)).startswith(
        "credentials.home is not verifiably private."
    )
    assert str(pd.DirectoryProtectionError(reason="entry_limit")) == (
        "Private directory verification exceeded the entry count limit of 16,384. Prune old app-owned session/log "
        "files, or use a fresh app-owned home before retrying."
    )
    assert pd.DirectoryProtectionError(reason="depth_limit").reason == "depth_limit"
    assert pd.DirectoryProtectionError(reason="time_limit").reason == "time_limit"
    # An unknown reason is never echoed: it becomes the permissions refusal.
    unknown = pd.DirectoryProtectionError(reason="/home/someone/.claude")
    assert unknown.reason == "permissions" and str(unknown) == PERMISSIONS
    assert pd.DirectoryProtectionError.kind == "unsafe_directory"
    assert pd.DirectoryCleanupError().kind == "cleanup_failed"
    assert str(pd.DirectoryCleanupError()).startswith("Private directory cleanup failed.")


def test_create_verify_remove() -> None:
    directory = pd.create("prism-acp-test-")
    try:
        assert os.path.isdir(directory)
        assert Path(directory).parent == Path(tempfile.gettempdir())
        pd.assert_protected(directory)
        file = os.path.join(directory, "token")
        Path(file).write_text("x", encoding="utf-8")
        if sys.platform != "win32":
            os.chmod(file, 0o600)
        pd.assert_protected(directory)
    finally:
        assert pd.remove(directory, os.path.join(directory, "token"))
    assert not os.path.exists(directory)


def test_remove_reports_what_it_could_not_remove(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "left").write_text("x", encoding="utf-8")
    assert pd.remove(str(tmp_path / "d")) is False
    assert pd.remove(str(tmp_path / "d"), str(tmp_path / "d" / "left")) is True


def test_a_missing_path_or_a_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(pd.DirectoryProtectionError) as caught:
        pd.assert_protected(str(tmp_path / "missing"))
    assert str(tmp_path) not in str(caught.value)
    (tmp_path / "f").write_text("x", encoding="utf-8")
    with pytest.raises(pd.DirectoryProtectionError):
        pd.assert_protected(str(tmp_path / "f"))
    with pytest.raises(pd.DirectoryProtectionError):
        pd.protect(str(tmp_path / "f"))


def test_a_linked_directory_is_refused(tmp_path: Path) -> None:
    target = Path(pd.create("prism-acp-test-"))
    link = tmp_path / "link"
    try:
        if sys.platform == "win32":
            command = f"New-Item -ItemType Junction -Path '{link}' -Target '{target}' -ErrorAction Stop | Out-Null"
            powershell = (
                os.environ.get("SystemRoot") or "C:\\Windows"
            ) + "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"
            subprocess.run(
                [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=True,
                timeout=60,
            )
        else:
            os.symlink(target, link)
        with pytest.raises(pd.DirectoryProtectionError):
            pd.assert_protected(str(link))
        with pytest.raises(pd.DirectoryProtectionError):
            pd.protect(str(link))
    finally:
        if sys.platform == "win32":
            os.rmdir(link)
        else:
            link.unlink()
        pd.remove(str(target))


def test_the_windows_script_is_the_reference_script_byte_for_byte() -> None:
    reference = (
        Path(__file__).parents[2] / "acp-php-020" / "src" / "Support" / "PrivateDirectory.php"
    )
    if not reference.is_file():
        pytest.skip("the PHP reference worktree is not beside this checkout")
    source = reference.read_text(encoding="utf-8")
    body = source.split("<<<'DIRECTORY_PERMISSION_SOURCE'\n")[1].split(
        "\n        DIRECTORY_PERMISSION_SOURCE"
    )[0]
    expected = "\n".join(line.removeprefix("        ") for line in body.split("\n"))
    assert pd.WINDOWS_PERMISSION_SCRIPT == expected


def test_the_script_takes_no_interpolated_path() -> None:
    assert "{" + "directory" not in pd.WINDOWS_PERMISSION_SCRIPT
    assert "PRISM_ACP_DIRECTORY_DATA" in pd.WINDOWS_PERMISSION_SCRIPT


def test_windows_invocation_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_run(
        command: list[str], environment: dict[str, str], deadline: float
    ) -> tuple[int, str]:
        seen["command"], seen["env"] = command, environment
        return 0, pd.PROOF

    monkeypatch.setattr(pd, "_run", fake_run)
    monkeypatch.setenv("SystemRoot", "C:\\Windows")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-must-be-withheld")
    pd._windows_permissions("C:\\data\\\u00e9", True, 1e18)
    command = seen["command"]
    assert command[:-1] == [
        "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-EncodedCommand",
    ]
    assert base64.b64decode(command[-1]).decode("utf-16-le") == pd.WINDOWS_PERMISSION_SCRIPT
    env = seen["env"]
    assert env["PSModulePath"] == ""
    assert base64.b64decode(env["PRISM_ACP_DIRECTORY_DATA"]).decode("utf-8") == "C:\\data\\\u00e9"
    assert (
        env["PRISM_ACP_DIRECTORY_MODE"],
        env["PRISM_ACP_DIRECTORY_DEPTH"],
        env["PRISM_ACP_DIRECTORY_ENTRIES"],
    ) == (
        "protect",
        "16",
        "16384",
    )
    assert "ANTHROPIC_API_KEY" not in env
    assert "C:\\data" not in " ".join(command)


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        ((2, ""), "depth_limit"),
        ((3, ""), "entry_limit"),
        ((1, ""), "permissions"),
        ((0, "private-directory-v2"), "permissions"),
        ((0, "private-directory-v1\n"), "permissions"),
        ((0, ""), "permissions"),
    ],
)
def test_windows_verdict_is_only_the_exact_proof(
    monkeypatch: pytest.MonkeyPatch, result: tuple[int, str], reason: str
) -> None:
    monkeypatch.setattr(pd, "_run", lambda command, environment, deadline: result)
    with pytest.raises(pd.DirectoryProtectionError) as caught:
        pd._windows_permissions("C:\\x", False, 1e18)
    assert caught.value.reason == reason


def test_run_enforces_the_deadline_and_the_output_bound() -> None:
    import time

    with pytest.raises(pd.DirectoryProtectionError) as caught:
        pd._run([sys.executable, "-c", "pass"], dict(os.environ), time.monotonic() - 1)
    assert caught.value.reason == "time_limit"
    with pytest.raises(pd.DirectoryProtectionError) as caught:
        pd._run(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            dict(os.environ),
            time.monotonic() + 1,
        )
    assert caught.value.reason == "time_limit"
    with pytest.raises(pd.DirectoryProtectionError) as caught:
        pd._run([sys.executable, "-c", "print('x' * 300)"], dict(os.environ), time.monotonic() + 20)
    assert caught.value.reason == "permissions"
    assert pd._run(
        [sys.executable, "-c", "print('ok', end='')"], dict(os.environ), time.monotonic() + 20
    ) == (0, "ok")


@windows_only
def test_an_inherited_acl_is_refused_on_windows(tmp_path: Path) -> None:
    (tmp_path / "plain").mkdir()
    with pytest.raises(pd.DirectoryProtectionError):
        pd.assert_protected(str(tmp_path / "plain"))


@windows_only
def test_protect_then_verify_on_windows(tmp_path: Path) -> None:
    (tmp_path / "home").mkdir()
    pd.protect(str(tmp_path / "home"))
    pd.assert_protected(str(tmp_path / "home"))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX metadata walk")
@pytest.mark.parametrize("mode", [0o750, 0o705, 0o1700, 0o2700, 0o500])
def test_posix_root_must_be_exactly_0700(tmp_path: Path, mode: int) -> None:
    home = tmp_path / "home"
    home.mkdir()
    os.chmod(home, mode)
    try:
        with pytest.raises(pd.DirectoryProtectionError):
            pd.assert_protected(str(home))
    finally:
        os.chmod(home, 0o700)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX metadata walk")
def test_posix_children_must_be_owner_only_and_regular(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(0o700)
    os.chmod(home, 0o700)
    child = home / "settings.json"
    child.write_text("{}", encoding="utf-8")
    os.chmod(child, 0o644)
    with pytest.raises(pd.DirectoryProtectionError):
        pd.assert_protected(str(home))
    os.chmod(child, 0o600)
    pd.assert_protected(str(home))
    os.symlink("/etc/hostname", home / "link")
    with pytest.raises(pd.DirectoryProtectionError):
        pd.assert_protected(str(home))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX metadata walk")
def test_posix_depth_limit(tmp_path: Path) -> None:
    home = tmp_path / "home"
    node = home
    for _ in range(18):
        node.mkdir(0o700)
        os.chmod(node, 0o700)
        node = node / "d"
    with pytest.raises(pd.DirectoryProtectionError) as caught:
        pd.assert_protected(str(home))
    assert caught.value.reason == "depth_limit"
