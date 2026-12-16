"""Provider credentials: subscription by default, or an API key confined to its own app-owned home.

This is prism-acp 0.2.0's ``Credentials`` namespace. ``ApiKeyHome`` follows PHP rather than the TypeScript reference
where they differ, because PHP is the stricter of the two and documents why: every admission AND every handoff
re-verifies that the home is owner-only, and a home that resolves (through case, dot segments, a junction or a
symlink, or a moved ``CLAUDE_CONFIG_DIR``/``CODEX_HOME``) onto the user's own subscription home is refused.

A key never appears in a ``repr``, a ``str`` or an exception message.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping

from . import _js
from .private_directory import (
    DirectoryCleanupError,
    DirectoryProtectionError,
    assert_protected,
    protect,
)
from .process.windows_command import is_absolute as _windows_absolute

REDACTED = "[redacted]"
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class ProviderCredentials:
    """App/tenant configuration, never accepted from ACP or model output. No key prefix/length policy is imposed."""

    __slots__ = ("__api_key", "home", "mode")

    def __init__(
        self, mode: str = "subscription", api_key: str | None = None, home: str | None = None
    ) -> None:
        self.mode = mode
        self.__api_key = api_key
        self.home = home

    def key(self) -> str | None:
        return self.__api_key

    def __repr__(self) -> str:
        return f"ProviderCredentials(mode={self.mode!r}, api_key={REDACTED!r}, home={self.home!r})"

    __str__ = __repr__

    def __reduce__(self) -> str:
        raise TypeError("ProviderCredentials cannot be pickled: it holds a key")


class ApiKeyHome:
    """A checked key and its native home. Every admission and handoff verifies owner-only protection."""

    __slots__ = ("__api_key", "home")

    def __init__(self, api_key: str, home: str, *, _checked: object = None) -> None:
        if _checked is not _CHECKED:
            raise TypeError("an ApiKeyHome is made by ApiKeyHome.check")
        self.__api_key = api_key
        self.home = home

    @classmethod
    def check(
        cls,
        provider: str,
        credentials: ProviderCredentials | None,
        parent_env: Mapping[str, str | None],
    ) -> ApiKeyHome | None:
        """None for subscription mode; otherwise a key confined to a verified, owner-only home that is not the
        user's own subscription home. Creates (and protects) the home when it does not exist."""
        if credentials is None or credentials.mode == "subscription":
            return None
        if credentials.mode != "apiKey":
            raise ValueError('credentials.mode must be "subscription" or "apiKey"')
        key = credentials.key()
        if not isinstance(key, str) or _js.trim(key) == "" or _CONTROL.search(key) is not None:
            raise ValueError(
                "credentials.apiKey must be a non-empty key with no control characters"
            )
        if credentials.home is None or not _absolute(credentials.home):
            raise ValueError("credentials.home must be an absolute path")
        home = _normalize(credentials.home)
        variable = _variable(provider)
        if sys.platform == "win32":
            native = os.environ.get("USERPROFILE") or (
                (os.environ.get("HOMEDRIVE") or "") + (os.environ.get("HOMEPATH") or "")
            )
        else:
            native = os.environ.get("HOME") or ""
        if not _absolute(native):
            raise RuntimeError("cannot determine the native subscription configuration home")
        subscription_homes = [_normalize(native + os.sep + "." + provider)]
        for name, value in parent_env.items():
            if name.upper() == variable:
                moved = _js.trim(value or "")
                if moved != "" and _absolute(moved):
                    subscription_homes.append(_normalize(moved))
                break
        for subscription_home in subscription_homes:
            if _canonical(home) == _canonical(subscription_home):
                raise ValueError(
                    f"credentials.home is this user's own {provider} configuration home: an API key there "
                    "would replace or mix with their subscription login"
                )
        if os.path.lexists(home):
            if not os.path.isdir(home):
                raise ValueError("credentials.home exists and is not a directory")
            _verify(home)
        else:
            created = False
            try:
                os.makedirs(home, 0o700)
                created = True
                protect(home)
                assert_protected(home)
            except BaseException as error:  # noqa: BLE001  (fail closed: remove the home, then refuse)
                # A failed first attempt must not leave an unprotected home that a retry treats as app-provided.
                if created:
                    try:
                        os.rmdir(home)
                    except OSError:
                        raise DirectoryCleanupError() from None
                reason = (
                    error.reason if isinstance(error, DirectoryProtectionError) else "permissions"
                )
                raise DirectoryProtectionError(True, reason) from None
        return cls(key, home, _checked=_CHECKED)

    def environment(self, provider: str) -> dict[str, str]:
        """The variables that point the provider CLI at this home (and, for Claude, carry the key)."""
        _verify(self.home)
        if provider == "claude":
            return {"CLAUDE_CONFIG_DIR": self.home, "ANTHROPIC_API_KEY": self.__api_key}
        return {_variable(provider): self.home}

    def key(self) -> str:
        _verify(self.home)
        return self.__api_key

    def __repr__(self) -> str:
        return f"ApiKeyHome(home={self.home!r}, api_key={REDACTED!r})"

    __str__ = __repr__

    def __reduce__(self) -> str:
        raise TypeError("ApiKeyHome cannot be pickled: it holds a key")


_CHECKED = object()


class SecretRedactor:
    """TS 0.25.1 semantics over decoded text: release safe diagnostics, retain only a possible key prefix."""

    __slots__ = ("__held", "__secret")

    def __init__(self, secret: str) -> None:
        if secret == "":
            raise ValueError("a secret to redact cannot be empty")
        self.__secret = secret
        self.__held = ""

    def push(self, chunk: str) -> str:
        text = (self.__held + chunk).replace(self.__secret, REDACTED)
        keep = self.__pending_prefix(text)
        self.__held = text[len(text) - keep :]
        return text[: len(text) - keep]

    def end(self) -> str:
        held = self.__held
        self.__held = ""
        return REDACTED if _js.length(held) >= 4 else held

    def __pending_prefix(self, text: str) -> int:
        for length in range(min(len(text), len(self.__secret) - 1), 0, -1):
            if self.__secret.startswith(text[-length:]):
                return length
        return 0

    def __repr__(self) -> str:
        return "SecretRedactor()"

    def __reduce__(self) -> str:
        raise TypeError("SecretRedactor cannot be pickled: it holds a key")


def _verify(home: str) -> None:
    try:
        assert_protected(home)
    except DirectoryProtectionError as error:
        raise DirectoryProtectionError(True, error.reason) from None
    except Exception:  # noqa: BLE001  (fail closed with no OS diagnostic)
        raise DirectoryProtectionError(True) from None


def _variable(provider: str) -> str:
    if provider == "claude":
        return "CLAUDE_CONFIG_DIR"
    if provider == "codex":
        return "CODEX_HOME"
    raise ValueError("credential provider must be claude or codex")


def _absolute(path: str) -> bool:
    return _windows_absolute(path) if sys.platform == "win32" else path.startswith("/")


def _normalize(path: str) -> str:
    """Lexical absolute resolution, including dot segments, without requiring the directory to exist."""
    if sys.platform == "win32":
        path = path.replace("\\", "/")
        if path.startswith("//"):
            parts = path[2:].split("/")
            server = parts.pop(0) if parts else ""
            share = parts.pop(0) if parts else ""
            prefix = "//" + server + "/" + share + "/"
        else:
            prefix = path[:3]
            parts = path[3:].split("/")
    else:
        prefix = "/"
        parts = path.split("/")
    stack: list[str] = []
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if stack:
                stack.pop()
        else:
            stack.append(part)
    return (prefix + "/".join(stack)).replace("/", os.sep)


def _canonical(path: str) -> str:
    """Resolve existing junction/symlink ancestors too, so a missing child cannot conceal an alias."""
    suffix: list[str] = []
    ancestor = path
    while True:
        try:
            real = os.path.realpath(ancestor, strict=True)
            break
        except (OSError, RuntimeError):
            parent = os.path.dirname(ancestor)
            if parent == ancestor:
                real = ancestor
                break
            suffix.insert(0, os.path.basename(ancestor))
            ancestor = parent
    canonical = real.rstrip("\\/") + ("" if not suffix else os.sep + os.sep.join(suffix))
    return canonical if sys.platform.startswith("linux") else canonical.lower()
