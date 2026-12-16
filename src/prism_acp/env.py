"""The environment handed to a spawned agent CLI: built from an ALLOW-list, never inherited wholesale.

An agent CLI on a consumer subscription carries no API key, but its SDK resolves credentials from an ORDERED list in
which an inherited API key comes first. A valid inherited key bills per token while the session looks like a
subscription session; an invalid one fails every call with 401 instead of falling back to the working login. So
credentials that outrank the subscription are withheld, even when a caller allow-lists them; only the explicitly
named option passes one through.

Per spawn, never ambient: this builds the CHILD's environment and never touches the process's own. Names compare
case-insensitively with full Unicode upper-casing, as the reference's ``toUpperCase()``, because Windows environment
names are case-insensitive. Values are never logged or returned except into the child's environment.

The lists are the reference's (prism-acp-ts ``src/env.ts``), name for name.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

#: Credentials that outrank a CLI's own subscription login.
OUTRANKING_CREDENTIALS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_URL",
    "CLAUDE_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    # Anthropic profiles and Workload Identity Federation.
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_IDENTITY_TOKEN",
    "ANTHROPIC_IDENTITY_TOKEN_FILE",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)

#: What a CLI needs in order to run at all. Anything beyond this is passed explicitly, where a diff shows it.
BASE_ALLOW = (
    # POSIX
    "PATH",
    "HOME",
    "SHELL",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "TZ",
    "USER",
    "LOGNAME",
    # Windows
    "APPDATA",
    "COMSPEC",
    "LOCALAPPDATA",
    "NUMBER_OF_PROCESSORS",
    "OS",
    "PATHEXT",
    "PROCESSOR_ARCHITECTURE",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERDOMAIN",
    "USERNAME",
    "USERPROFILE",
    "WINDIR",
    # Networking, on both
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
)


def fold(name: str) -> str:
    """Every name comparison goes through here: full Unicode upper-casing, as the reference's ``toUpperCase()``."""
    return name.upper()


@dataclass(frozen=True)
class ChildEnv:
    #: The environment to hand to the child.
    env: dict[str, str]
    #: NAMES of outranking credentials found and withheld; never their values.
    withheld: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        # Values never appear in a repr, a log line or a traceback.
        return f"ChildEnv(names={sorted(self.env)!r}, withheld={self.withheld!r})"


def build(
    parent: Mapping[str, str | None],
    allow: Iterable[str] = (),
    set_values: Mapping[str, str] | None = None,
    allow_subscription_overriding_credentials: bool = False,
) -> ChildEnv:
    """Build a child environment allow-list-first.

    ``parent`` is usually ``os.environ``. ``allow`` names extra variables to pass through beyond BASE_ALLOW.
    ``set_values`` are applied last, so they win, and replace an inherited name in any case. The ONLY way to pass an
    outranking credential through is ``allow_subscription_overriding_credentials``.
    """
    outranking = {fold(name) for name in OUTRANKING_CREDENTIALS}
    allowed = {fold(name) for name in (*BASE_ALLOW, *allow)}
    env: dict[str, str] = {}
    withheld: list[str] = []
    for name, value in parent.items():
        if value is None:
            continue
        key = fold(name)
        if key in outranking:
            # Refused even when listed in allow: adding a name to the allow-list must never be how a subscription
            # user ends up billed per token.
            if allow_subscription_overriding_credentials:
                env[name] = value
            else:
                withheld.append(name)
            continue
        if key in allowed:
            env[name] = value
    for name, value in (set_values or {}).items():
        # An explicit value replaces every alternate-case inherited spelling, as Windows would see them as one.
        for existing in [existing for existing in env if fold(existing) == fold(name)]:
            del env[existing]
        env[name] = value
    return ChildEnv(env, withheld)
