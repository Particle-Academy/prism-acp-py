"""What to run on Windows, and how to write its command line, WITHOUT a shell.

Ported from prism-acp-ts ``src/process-tree.ts`` (and the PHP port's ``WindowsCommand``), rule for rule:

- The binary is found on PATH with PATHEXT, the way CreateProcess callers do, but the CURRENT DIRECTORY IS NEVER
  SEARCHED (cmd.exe searches it first, so a workspace could plant a ``claude.exe``).
- A relative path is refused. An ``.exe`` or ``.com`` runs as itself.
- A ``.cmd`` or ``.bat`` runs only if it is an npm shim, as node + its script. Anything else would need cmd.exe, which
  interprets its arguments, so it is refused rather than run unquoted.
- The command line is quoted so the C runtime and ``CommandLineToArgvW`` read back exactly the argv given, with
  backslashes literal except before a quote. Shell metacharacters (``& | % ^ > $``) are plain text: no shell reads it.

These functions are pure string and file logic, so they are tested on every platform.
"""

from __future__ import annotations

import ntpath
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

from .errors import ProcessTreeError

_NPM_SHIM = re.compile(r'"%_prog%"\s+"%dp0%\\([^"%\r\n]+)"\s+%\*\s*$', re.MULTILINE)
_ABSOLUTE = re.compile(r"^([A-Za-z]:[\\/]|[\\/]{2}[^\\/])")
_NEEDS_QUOTES = re.compile(r'[\s"]')


@dataclass(frozen=True)
class Resolved:
    application: str
    args: list[str]


def command_line(argv: list[str]) -> str:
    """Quote ``argv`` so that the C runtime and CommandLineToArgvW read back exactly these arguments."""
    quoted: list[str] = []
    for arg in argv:
        if "\x00" in arg:
            raise ProcessTreeError(
                "an argument holds a NUL character, which a command line cannot carry"
            )
        if arg != "" and _NEEDS_QUOTES.search(arg) is None:
            quoted.append(arg)
            continue
        out = ['"']
        backslashes = 0
        for ch in arg:
            if ch == "\\":
                backslashes += 1
                continue
            if ch == '"':
                out.append("\\" * (backslashes * 2 + 1) + '"')
            else:
                out.append("\\" * backslashes + ch)
            backslashes = 0
        out.append("\\" * (backslashes * 2) + '"')
        quoted.append("".join(out))
    return " ".join(quoted)


def is_absolute(path: str) -> bool:
    return _ABSOLUTE.match(path) is not None


def _lookup(env: Mapping[str, str], name: str) -> str | None:
    for key, value in env.items():
        if key.lower() == name:
            return value
    return None


def resolve(command: str, env: Mapping[str, str]) -> Resolved:
    """Resolve ``command`` against PATH, as CreateProcess callers do, never the current directory.

    PATH and PATHEXT are read from ``env`` (the child's environment), case-insensitively.
    """
    extensions = [
        e
        for e in (
            part.lower() for part in (_lookup(env, "pathext") or ".COM;.EXE;.BAT;.CMD").split(";")
        )
        if e
    ]
    has_path = re.search(r"[\\/:]", command) is not None
    if has_path and not is_absolute(command):
        raise ProcessTreeError("a provider binary given as a path must be absolute")
    if has_path:
        directories = [""]
    else:
        directories = [
            d
            for d in (
                re.sub(r'^"(.*)"$', r"\1", part) for part in (_lookup(env, "path") or "").split(";")
            )
            if d != "" and is_absolute(d)
        ]
    own = ntpath.splitext(command)[1].lower()
    names = [command] if own != "" and own in extensions else [command + e for e in extensions]
    for directory in directories:
        for name in names:
            candidate = name if directory == "" else directory.rstrip("\\/") + "\\" + name
            if not os.path.isfile(candidate):
                continue
            extension = ntpath.splitext(candidate)[1].lower()
            if extension in (".exe", ".com"):
                return Resolved(candidate, [])
            if extension in (".cmd", ".bat"):
                return _npm_shim(candidate, env)
            raise ProcessTreeError(
                f"the provider resolves to a {extension} file, which cannot be run without a shell"
            )
    raise ProcessTreeError("the provider binary was not found on PATH")


def _npm_shim(shim: str, env: Mapping[str, str]) -> Resolved:
    text = ""
    try:
        if os.path.getsize(shim) <= 65_536:
            with open(shim, encoding="utf-8", errors="replace") as handle:
                text = handle.read()
    except OSError:
        text = ""
    match = _NPM_SHIM.search(text)
    if match is None:
        raise ProcessTreeError(
            "the provider is a batch file that is not an npm shim; give the path of its .exe instead"
        )
    directory = ntpath.dirname(shim)
    script = directory + "\\" + match.group(1)
    if not os.path.isfile(script):
        raise ProcessTreeError("the npm shim names a script that does not exist")
    local = directory + "\\node.exe"
    if os.path.isfile(local):
        return Resolved(local, [script])
    return Resolved(resolve("node.exe", env).application, [script])
