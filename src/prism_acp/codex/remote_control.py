"""Remote control is off for every Codex launch.

Codex has no documented per-launch switch for remote control, so this port keeps it off by construction:

- The launch is always ``app-server --listen stdio://``.
- Host arguments cannot add a remote-control flag or subcommand.
- No ``remoteControl/*`` request or notification is ever written.

Ported from prism-acp-ts ``src/remote-control.ts`` through the PHP port's ``CodexRemoteControl``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from .. import json_codec
from ..claude.launch_settings import RemoteControlRefused
from ..ndjson import encode_line

__all__ = [
    "REFUSED",
    "RemoteControlRefused",
    "assert_host_args",
    "checked_frame",
    "encoded_frame",
    "normalise",
]

#: Host arguments a launch refuses, compared after :func:`normalise`.
REFUSED = (
    "--remote-control",
    "remote-control",
    "enable-remote-control",
    "daemon",
    "--remote",
    "cloud",
)

#: The reference's PADDING: JavaScript's ``\\s`` spelled out, plus the invisible format characters. The same set,
#: codepoint for codepoint, as the PHP port's ``LaunchToken``.
_PADDING = re.compile(
    "[\u0009-\u000d \u00a0\u00ad\u1680\u180e\u2000-\u200f\u2028-\u202f\u205f-\u2064\u3000\ufeff]"
)


def normalise(token: str) -> str | None:
    """The comparable form of a launch argument or method name: padding and invisible format characters removed,
    then full Unicode lower-casing. None for text that is not valid Unicode (a lone surrogate), so it cannot be
    compared and is refused rather than passed."""
    try:
        token.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return _PADDING.sub("", token).lower()


def assert_host_args(args: Iterable[Any]) -> None:
    """Checked before anything is spawned. An argument that cannot be read is refused, not passed."""
    for arg in args:
        token = normalise(arg) if isinstance(arg, str) else None
        if token is None:
            raise RemoteControlRefused("binaryArgs must be valid UTF-8 strings")
        token = token.split("=", 1)[0]
        if token in REFUSED:
            raise RemoteControlRefused(
                f"binaryArgs may not carry {token}: remote control is forced off for codex launches"
            )


def encoded_frame(frame: Any) -> str:
    """The line to write for a frame. It is serialised once and the SERIALISED form is what gets checked, so a value
    cannot show the check one thing and the wire another.

    A frame is one JSON-RPC object: a list is refused outright, since nothing in the driver sends one. Replies have no
    method and pass. Raises :class:`RemoteControlRefused`, or ValueError/TypeError for a value that cannot be
    encoded; nothing is written either way.
    """
    line = encode_line(frame)
    _assert_written(json_codec.decode(line))
    return line


def checked_frame(frame: Any) -> Any:
    """The value to hand a transport that does its own encoding. An ordinary dict frame with a string method (or no
    method) stays the dict it was; anything else becomes the decoded form of what was checked."""
    line = encoded_frame(frame)
    if isinstance(frame, dict) and ("method" not in frame or isinstance(frame["method"], str)):
        return frame
    return json_codec.decode(line)


def _assert_written(written: Any) -> None:
    if isinstance(written, list):
        raise RemoteControlRefused("list frames are refused: a Codex frame is one JSON-RPC object")
    method = written.get("method") if isinstance(written, dict) else None
    if not isinstance(method, str):
        return
    name = normalise(method)
    if name is None or name == "remotecontrol" or name.startswith("remotecontrol/"):
        raise RemoteControlRefused(
            "remoteControl RPCs are refused: remote control is forced off for codex launches"
        )
