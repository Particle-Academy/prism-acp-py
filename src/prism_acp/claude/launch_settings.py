"""The settings every Claude launch carries: remote control is off, and no option turns it back on.

``disableRemoteControl`` is Claude Code's documented switch. Delivered with ``--settings``, it sits above the user,
project and local settings files, and nothing is written to the person's own files. Ported from prism-acp-php 0.2.0
``ClaudeLaunchSettings`` and ``LaunchToken`` (prism-acp-ts src/remote-control.ts): padding and invisible format
characters removed, then full Unicode lower-casing, then the part before any ``=``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .. import json_codec

#: Applied last, so no other settings value can replace it.
FORCED: dict[str, Any] = {"disableRemoteControl": True}

#: Host arguments a launch refuses.
REFUSED = (
    "--remote-control",
    "--remote-control-session-name-prefix",
    "remote-control",
    "--rc",
    "--cloud",
    "--remote",
    "--teleport",
    "--settings",
)

#: The reference's PADDING: JavaScript's ``\\s``, spelled out, plus the invisible format characters.
_PADDING = re.compile(
    "[\x09-\x0d\x20\xa0\xad\u1680\u180e\u2000-\u200f\u2028-\u202f\u205f-\u2064\u3000\ufeff]"
)
_SURROGATE = re.compile("[\ud800-\udfff]")


class RemoteControlRefused(ValueError):
    """A launch or a frame that would turn remote control on, refused before anything is spawned or written.

    One class for both providers, as in the reference and the PHP port."""

    CODE = "remote_control_refused"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.refusal = self.CODE
        self.code = self.CODE


def normalise(token: str) -> str | None:
    """The comparable form, or None for text that is not valid Unicode (a lone surrogate) and so cannot be compared."""
    if _SURROGATE.search(token) is not None:
        return None
    return _PADDING.sub("", token).lower()


def merge(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The other keys are kept; the forced ones win."""
    return {**settings, **FORCED}


def inline() -> str:
    """The inline ``--settings`` value for a launch that has no settings file of its own."""
    return json_codec.encode(FORCED)


def assert_host_args(args: Any) -> None:
    """Checked before anything is written or spawned. An argument that cannot be read is refused, not passed."""
    if not isinstance(args, (list, tuple)):
        raise RemoteControlRefused("binaryArgs must be valid UTF-8 strings")
    for arg in args:
        token = normalise(arg) if isinstance(arg, str) else None
        if token is None:
            raise RemoteControlRefused("binaryArgs must be valid UTF-8 strings")
        token = token.split("=", 1)[0]
        if token in REFUSED:
            raise RemoteControlRefused(
                f"binaryArgs may not carry {token}: remote control is forced off for claude launches"
            )
