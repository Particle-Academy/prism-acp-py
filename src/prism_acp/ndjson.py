"""NDJSON framing: one JSON value per line, newline-delimited.

The three decisions are PINNED, identically in every port (prism-acp-ts ``src/ndjson.ts`` is the reference):

1. A trailing ``\\r`` is STRIPPED before parsing, not left to the parser's tolerance.
2. :data:`MAX_LINE_BYTES` is 64,000,000 in every port. It bounds a runaway line (a producer that never writes a
   newline); it is not a size budget for ordinary frames. A line still accumulating is measured too, so an endless
   line is cut at the cap instead of growing the buffer forever.
3. An oversized or unparseable line reports its SIZE, never its CONTENT: a line can carry a prompt, a file or a
   credential.

Blank lines are skipped. Bytes are decoded as Node's streaming decoder decodes them: a character split between two
chunks is held until it completes, and each malformed sequence becomes U+FFFD. Work per chunk is proportional to the
chunk, never to the line pending before it.
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass
from typing import Any

from . import _js, json_codec

#: The same number in every port.
MAX_LINE_BYTES = 64_000_000


@dataclass(frozen=True)
class FrameError:
    """Why a line could not be read. Carries the line's SIZE, never any of its content."""

    #: ``oversize`` when the cap was hit, ``invalid-json`` when parsing failed.
    kind: str
    #: Byte length of the offending line, reported instead of its content.
    bytes: int
    #: Safe to log: never contains any part of the line.
    message: str

    @staticmethod
    def oversize(size: int) -> FrameError:
        return FrameError(
            "oversize",
            size,
            f"NDJSON frame exceeds {MAX_LINE_BYTES} bytes ({size} bytes; content withheld)",
        )

    @staticmethod
    def invalid_json(size: int) -> FrameError:
        return FrameError(
            "invalid-json", size, f"NDJSON frame is not valid JSON ({size} bytes; content withheld)"
        )


@dataclass(frozen=True)
class Frame:
    """One NDJSON line: a decoded value, or the reason it could not be read."""

    ok: bool
    value: Any = None
    error: FrameError | None = None


def utf8_length(text: str) -> int:
    """UTF-8 byte length, counting a lone surrogate as three bytes, as the reference counts it."""
    return len(text.encode("utf-8", "surrogatepass"))


def parse_line(line: str) -> Frame | None:
    """Parse one line. None for a blank line, which is not an error."""
    text = line.removesuffix("\r")
    if _js.trim(text) == "":
        return None
    size = utf8_length(text)
    if size > MAX_LINE_BYTES:
        return Frame(False, error=FrameError.oversize(size))
    try:
        return Frame(True, value=json_codec.decode(text))
    except (ValueError, TypeError):
        # The reason, never the line: the parser's own message can quote the input.
        return Frame(False, error=FrameError.invalid_json(size))


def encode_line(value: Any) -> str:
    """Serialise one value as an NDJSON line, trailing newline included."""
    return json_codec.encode(value) + "\n"


class NdjsonFramer:
    """Bytes (or text) in, frames out."""

    def __init__(self) -> None:
        self._buffer: list[str] = []
        self._pending_bytes = 0
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, chunk: bytes | str) -> list[Frame]:
        """Feed one chunk. Returns every frame completed by it, which may be none."""
        text = chunk if isinstance(chunk, str) else self._decoder.decode(chunk, final=False)
        return self._append(text)

    def end(self) -> list[Frame]:
        """Finish the stream: a producer that exits without a trailing newline has still sent a complete line."""
        frames = self._append(self._decoder.decode(b"", final=True))
        rest = "".join(self._buffer)
        self._buffer = []
        self._pending_bytes = 0
        frame = parse_line(rest) if rest else None
        return frames if frame is None else [*frames, frame]

    def _append(self, text: str) -> list[Frame]:
        frames: list[Frame] = []
        if not text:
            return frames
        newline = text.find("\n")
        if newline == -1:
            self._buffer.append(text)
            self._pending_bytes += utf8_length(text)
        else:
            start = 0
            while newline != -1:
                if start == 0:
                    line = "".join(self._buffer) + text[:newline]
                    self._buffer = []
                else:
                    line = text[start:newline]
                frame = parse_line(line)
                if frame is not None:
                    frames.append(frame)
                start = newline + 1
                newline = text.find("\n", start)
            rest = text[start:]
            self._buffer = [rest] if rest else []
            self._pending_bytes = utf8_length(rest)
        if self._pending_bytes > MAX_LINE_BYTES:
            pending = self._pending_bytes
            self._buffer = []
            self._pending_bytes = 0
            frames.append(Frame(False, error=FrameError.oversize(pending)))
        return frames
