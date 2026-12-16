"""API-key credentials: the key never leaks through repr/str/errors, and a home that is (or aliases) the user's own
subscription home, or is not owner-only, is refused. Goldens are prism-acp 0.2.0's, from TS 0.25.1."""

from __future__ import annotations

import hashlib
import os
import pickle
import secrets
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from conftest import FIXTURES, windows_only

from prism_acp import json_codec
from prism_acp.credentials import REDACTED, ApiKeyHome, ProviderCredentials, SecretRedactor
from prism_acp.private_directory import DirectoryProtectionError

DUMMY = "dummy-explicit-key-not-real"


def load(name: str) -> Any:
    return json_codec.decode((FIXTURES / "shared" / name).read_text(encoding="utf-8"))


REDACT = load("redact.json")
CREDENTIALS = load("credentials.json")


@pytest.mark.parametrize(
    "scenario", REDACT["scenarios"], ids=[s["name"] for s in REDACT["scenarios"]]
)
def test_redactor_matches_every_published_three_way_split(scenario: dict[str, Any]) -> None:
    try:
        characters = list(scenario["text"])
        digest = hashlib.sha256()
        count = 0
        for first in range(len(characters) + 1):
            for second in range(first, len(characters) + 1):
                redactor = SecretRedactor(scenario["secret"])
                output = [
                    redactor.push("".join(characters[:first])),
                    redactor.push("".join(characters[first:second])),
                    redactor.push("".join(characters[second:])),
                    redactor.end(),
                    redactor.end(),
                ]
                line = (
                    json_codec.encode({"first": first, "second": second, "output": output}) + "\n"
                )
                digest.update(line.encode("utf-8", "surrogatepass"))
                count += 1
        actual: dict[str, Any] = {"ok": True, "splitCount": count, "sha256": digest.hexdigest()}
    except Exception as error:  # noqa: BLE001  (the golden records refusals as data)
        actual = {"ok": False, "message": str(error)}
    assert json_codec.encode(actual) == json_codec.encode(scenario["expected"])


def test_redactor_never_releases_the_secret_at_any_split() -> None:
    secret = "dummy-key-\u00e9\U0001f511-end"
    text = f"a {secret} b {secret}{secret} {secret[:-1]}"
    for cut in range(len(text) + 1):
        redactor = SecretRedactor(secret)
        out = redactor.push(text[:cut]) + redactor.push(text[cut:]) + redactor.end()
        assert secret not in out
        assert secret[:-1] not in out


def test_redactor_refuses_an_empty_secret_and_hides_itself() -> None:
    with pytest.raises(ValueError, match="a secret to redact cannot be empty"):
        SecretRedactor("")
    redactor = SecretRedactor(DUMMY)
    redactor.push("x dummy-ex")
    assert repr(redactor) == "SecretRedactor()" and DUMMY[:5] not in repr(redactor)
    with pytest.raises(TypeError):
        pickle.dumps(redactor)
    assert REDACTED == "[redacted]"


def test_provider_credentials_never_show_the_key() -> None:
    credentials = ProviderCredentials("apiKey", DUMMY, "/srv/app")
    assert credentials.key() == DUMMY
    for shown in (repr(credentials), str(credentials), f"{credentials}", repr([credentials])):
        assert DUMMY not in shown and "[redacted]" in shown
    assert not hasattr(credentials, "__dict__")
    with pytest.raises(TypeError):
        pickle.dumps(credentials)
    assert ProviderCredentials().mode == "subscription"


def test_api_key_home_cannot_be_constructed_unchecked() -> None:
    with pytest.raises(TypeError):
        ApiKeyHome(DUMMY, "/srv/app")


@pytest.fixture
def root() -> Iterator[Path]:
    path = Path(tempfile.gettempdir()) / ("prism-acp-key-golden-" + secrets.token_hex(5))
    path.mkdir(0o700)
    (path / "file").write_text("sentinel", encoding="utf-8")
    try:
        yield path
    finally:
        # Only the exact generated fixture children can have been created; never recurse through provider paths.
        for alias in ("chain", "alias"):
            _unlink(path / alias)
        for child in ("moved", "tenant/provider", "tenant", "app"):
            if (path / child).is_dir():
                (path / child).rmdir()
        (path / "file").unlink()
        path.rmdir()


def _link(target: Path, alias: Path) -> None:
    if sys.platform != "win32":
        os.symlink(target, alias)
        return
    command = f"New-Item -ItemType Junction -Path {_quote(alias)} -Target {_quote(target)} -ErrorAction Stop | Out-Null"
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


def _quote(value: Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _unlink(alias: Path) -> None:
    if sys.platform == "win32":
        if os.path.lexists(alias):
            os.rmdir(alias)  # removes the junction itself, never its target's contents
    elif alias.is_symlink():
        alias.unlink()


def _native() -> str:
    return (
        os.environ.get("USERPROFILE") if sys.platform == "win32" else os.environ.get("HOME")
    ) or ""


def _expand(value: Any, root: str) -> Any:
    if isinstance(value, str):
        return value.replace("@root", root).replace("@native", _native())
    if isinstance(value, list):
        return [_expand(entry, root) for entry in value]
    if isinstance(value, dict):
        return {key: _expand(entry, root) for key, entry in value.items()}
    return value


def _normalized(value: Any, root: str) -> Any:
    if isinstance(value, str):
        return value.replace(root, "@root").replace("\\", "/")
    if isinstance(value, list):
        return [_normalized(entry, root) for entry in value]
    if isinstance(value, dict):
        return {key: _normalized(entry, root) for key, entry in value.items()}
    return value


@pytest.mark.parametrize(
    "scenario", CREDENTIALS["scenarios"], ids=[s["name"] for s in CREDENTIALS["scenarios"]]
)
def test_credentials_match_the_published_home_rules(scenario: dict[str, Any], root: Path) -> None:
    if scenario.get("setup") == "aliases":
        (root / "moved").mkdir()
        _link(root / "moved", root / "alias")
        _link(root / "alias", root / "chain")
    data = _expand(scenario, str(root))
    given = data.get("credentials")
    credentials = (
        None
        if given is None
        else ProviderCredentials(given["mode"], given.get("apiKey"), given.get("home"))
    )
    try:
        checked = ApiKeyHome.check(data["provider"], credentials, data.get("parentEnv") or {})
        actual: dict[str, Any] = {
            "ok": True,
            "result": None if checked is None else {"apiKey": checked.key(), "home": checked.home},
        }
        if checked is not None:
            actual["env"] = checked.environment(data["provider"])
        actual = _normalized(actual, str(root))
    except Exception as error:  # noqa: BLE001  (the golden records refusals as data)
        actual = {"ok": False, "message": str(error)}
    assert json_codec.encode(actual) == json_codec.encode(scenario["expected"])


def test_key_never_appears_in_repr_or_refusals(root: Path) -> None:
    checked = ApiKeyHome.check(
        "claude", ProviderCredentials("apiKey", DUMMY, str(root / "app")), {}
    )
    assert checked is not None
    for shown in (repr(checked), str(checked)):
        assert DUMMY not in shown and "[redacted]" in shown
    with pytest.raises(TypeError):
        pickle.dumps(checked)
    with pytest.raises(ValueError) as caught:
        ApiKeyHome.check(
            "claude", ProviderCredentials("apiKey", DUMMY + "\n", str(root / "app")), {}
        )
    assert DUMMY not in str(caught.value)


def test_case_and_dot_segment_aliases_of_the_moved_home_are_refused(root: Path) -> None:
    (root / "moved").mkdir()
    spelled = str(root / "x" / ".." / "moved" / ".")
    if sys.platform == "win32":
        spelled = spelled.upper()
    with pytest.raises(ValueError, match="own codex configuration home"):
        ApiKeyHome.check(
            "codex",
            ProviderCredentials("apiKey", DUMMY, spelled),
            {"Codex_Home": f"  {root / 'moved'}  "},
        )


def test_missing_child_under_an_aliased_ancestor_is_refused(root: Path) -> None:
    (root / "moved").mkdir()
    _link(root / "moved", root / "alias")
    with pytest.raises(ValueError, match="own claude configuration home"):
        ApiKeyHome.check(
            "claude",
            ProviderCredentials("apiKey", DUMMY, str(root / "alias")),
            {"CLAUDE_CONFIG_DIR": str(root / "moved")},
        )


def test_an_aliased_home_is_never_admitted(root: Path) -> None:
    (root / "moved").mkdir()
    _link(root / "moved", root / "alias")
    with pytest.raises(DirectoryProtectionError) as caught:
        ApiKeyHome.check("codex", ProviderCredentials("apiKey", DUMMY, str(root / "alias")), {})
    assert caught.value.kind == "unsafe_directory"
    assert str(caught.value).startswith("credentials.home is not verifiably private.")


def test_unknown_provider_is_refused(root: Path) -> None:
    with pytest.raises(ValueError, match="claude or codex"):
        ApiKeyHome.check("gemini", ProviderCredentials("apiKey", DUMMY, str(root / "app")), {})


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_an_unprotected_existing_home_is_refused_and_left_alone(root: Path) -> None:
    (root / "app").mkdir(0o755)
    os.chmod(root / "app", 0o755)
    with pytest.raises(DirectoryProtectionError):
        ApiKeyHome.check("codex", ProviderCredentials("apiKey", DUMMY, str(root / "app")), {})
    assert (
        os.stat(root / "app").st_mode & 0o777
    ) == 0o755  # an existing home is never re-permissioned


@windows_only
def test_an_inherited_acl_home_is_refused_on_windows(root: Path) -> None:
    (root / "app").mkdir()  # inherits the temp directory's ACL: not protected
    with pytest.raises(DirectoryProtectionError):
        ApiKeyHome.check("codex", ProviderCredentials("apiKey", DUMMY, str(root / "app")), {})


def test_a_home_that_loses_protection_refuses_the_handoff(root: Path) -> None:
    checked = ApiKeyHome.check(
        "claude", ProviderCredentials("apiKey", DUMMY, str(root / "app")), {}
    )
    assert checked is not None
    (root / "app").rmdir()
    with pytest.raises(DirectoryProtectionError):
        checked.environment("claude")
    with pytest.raises(DirectoryProtectionError):
        checked.key()
