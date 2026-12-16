"""Provider session ids cross from untrusted frames into resume requests and argv."""

from __future__ import annotations

import re

# \Z, not $: a $ would accept a trailing newline, and this id is passed as an argument.
_CLI_SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z", re.ASCII)


def is_valid_cli_session_id(value: object) -> bool:
    return isinstance(value, str) and _CLI_SESSION_ID.match(value) is not None
