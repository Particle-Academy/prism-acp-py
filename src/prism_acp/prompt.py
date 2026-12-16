"""Prompt content: what a person sends in one turn, as ACP carries it.

A block is ACP's own prompt ContentBlock, field for field (``text``; ``image`` with base64 ``data`` and ``mimeType``;
``resource`` holding ``text`` or a base64 ``blob``), as the dict the wire delivered, so a client's blocks reach a
driver unchanged. A plain string is one text block. Ported from prism-acp-ts ``src/prompt.ts``.
"""

from __future__ import annotations

import hashlib
import re
import struct
from typing import Any

from . import _js

#: The kinds a driver may declare it takes.
KINDS = ("text", "image", "resource-text", "resource-blob")

#: The image types both providers document taking (Anthropic's vision guide: JPEG, PNG, GIF, WebP).
IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")

_KIND_LABEL = {
    "text": "text",
    "image": "images",
    "resource-text": "text files",
    "resource-blob": "binary files",
}

_BASE64 = re.compile(r"[A-Za-z0-9+/]+={0,2}\Z")


class PromptRefused(ValueError):
    """A prompt a driver will not send, naming the block. The WHOLE prompt is refused: sending the sentence without
    the picture beside it would answer a question the person did not ask."""

    def __init__(self, index: int, block: str, reason: str) -> None:
        super().__init__(f"prompt refused at block {index + 1} ({block}): {reason}")
        #: Zero-based position of the refused block.
        self.index = index
        #: What the block was, as far as it could be read (``image/bmp``, ``resource_link``, ...).
        self.block = block


def block_kind(block: Any) -> str | None:
    """The kind of a block, or None when it is not one of ACP's prompt blocks this package knows how to send."""
    kind = _js.get(block, "type")
    if kind == "text":
        return "text"
    if kind == "image":
        return "image"
    if kind == "resource":
        resource = _js.get(block, "resource")
        if _js.string(resource, "text") is not None:
            return "resource-text"
        if _js.string(resource, "blob") is not None:
            return "resource-blob"
    return None


def blocks(content: str | list[Any], accepts: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    """Check a prompt against what a driver takes and return its blocks. Raises PromptRefused for the FIRST block it
    will not send -- including a text block or file whose text contains the frame tag of ANY text file in the same
    prompt -- so nothing is written for a prompt that would arrive incomplete or with a frame that could be closed
    early. Each file's tag is computed before any text is checked."""
    items: list[Any] = [{"type": "text", "text": content}] if isinstance(content, str) else content
    if not items:
        raise ValueError("a prompt needs at least one block")
    checked: list[dict[str, Any]] = []
    for index, block in enumerate(items):
        kind = block_kind(block)
        if kind is None or not isinstance(block, dict):
            raise PromptRefused(index, _describe(block), "not a prompt block this driver can send")
        if kind not in accepts:
            raise PromptRefused(
                index, _describe(block), f"this driver does not take {_KIND_LABEL[kind]}"
            )
        if kind == "text" and _js.string(block, "text") is None:
            raise PromptRefused(index, "text", "it has no text")
        if kind == "image":
            mime = _js.string(block, "mimeType")
            if mime is None or mime not in IMAGE_TYPES:
                raise PromptRefused(
                    index, _describe(block), "images must be one of " + ", ".join(IMAGE_TYPES)
                )
            data = _js.string(block, "data")
            if data is None or data == "" or _BASE64.match(data) is None:
                raise PromptRefused(index, _describe(block), "its data is not base64 image bytes")
        if kind in ("resource-text", "resource-blob"):
            resource = _js.get(block, "resource")
            uri = _js.string(resource, "uri")
            if uri is None or uri == "":
                raise PromptRefused(index, _describe(block), "it has no uri")
            if kind == "resource-blob" and _js.string(resource, "blob") == "":
                raise PromptRefused(index, _describe(block), "its blob is empty")
        checked.append(block)
    # Every file's frame tag, then every text in the prompt against all of them: a text holding any tag of this
    # prompt -- its own or another file's -- could close that frame early, so the prompt is refused instead.
    tags = [
        _tag_for(*_file_fields(block["resource"]))
        for block in checked
        if block_kind(block) == "resource-text"
    ]
    for index, block in enumerate(checked):
        text = (
            _js.string(block, "text")
            if block_kind(block) == "text"
            else _js.string(_js.get(block, "resource"), "text")
        )
        if text is not None and any(tag in text for tag in tags):
            raise PromptRefused(
                index, _describe(block), "its text contains a file frame tag of this prompt"
            )
    return checked


#: What is escaped in a header attribute: everything but printable ASCII, and ``"``, ``&``, ``<``, ``>`` within it.
_FILE_HEADER_ESCAPES = re.compile("[^\\x20\\x21\\x23-\\x25\\x27-\\x3b\\x3d\\x3f-\\x7e]")

_HEADER_NAMED = {'"': "&quot;", "&": "&amp;", "<": "&lt;", ">": "&gt;"}

#: A surrogate pair, or a surrogate on its own. A Python string can hold either as separate code points.
_SURROGATES = re.compile("[\\ud800-\\udbff][\\udc00-\\udfff]|[\\ud800-\\udfff]")


def _surrogate(match: re.Match[str]) -> str:
    found = match.group(0)
    if len(found) == 2:
        return chr(0x10000 + ((ord(found[0]) - 0xD800) << 10) + (ord(found[1]) - 0xDC00))
    return "\ufffd"


def _well_formed(value: str) -> str:
    """Each unpaired surrogate as U+FFFD and each pair as its code point, as JavaScript's ``toWellFormed()``."""
    return _SURROGATES.sub(_surrogate, value)


def _file_header_char(match: re.Match[str]) -> str:
    character = match.group(0)
    return _HEADER_NAMED.get(character) or f"&#x{ord(character):X};"


def _file_fields(resource: dict[str, Any]) -> tuple[str, str | None, str]:
    mime = _js.string(resource, "mimeType")
    return (
        _well_formed(_js.string(resource, "uri") or ""),
        None if mime is None else _well_formed(mime),
        _well_formed(_js.string(resource, "text") or ""),
    )


def _length_prefixed(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack(">Q", len(data)) + data


def _tag_for(uri: str, mime: str | None, text: str) -> str:
    digest = hashlib.sha256(_length_prefixed(uri))
    digest.update(b"\x00" if mime is None else b"\x01" + _length_prefixed(mime))
    digest.update(_length_prefixed(text))
    return "file-" + digest.hexdigest()[:32]


def file_frame_tag(resource: dict[str, Any]) -> str:
    """The tag a file's frame carries: ``file-`` and the first 32 lowercase hex digits of SHA-256 over, in order,

    - the uri: its UTF-8 byte length as an unsigned 64-bit big-endian integer, then its UTF-8 bytes;
    - the type: one byte 0x00 when there is none (absent or not a string), else 0x01, then its length and bytes;
    - the text: its length and bytes as above;

    each taken after unpaired surrogates become U+FFFD.
    """
    return _tag_for(*_file_fields(resource))


def _frame(uri: str, mime: str | None, text: str, tag: str) -> str:
    if tag in text:
        raise ValueError("a text file cannot be framed: its text contains its own frame tag")
    kind = (
        "" if mime is None else f' mimeType="{_FILE_HEADER_ESCAPES.sub(_file_header_char, mime)}"'
    )
    uri = _FILE_HEADER_ESCAPES.sub(_file_header_char, uri)
    return f'<{tag} uri="{uri}"{kind}>\n{text}\n</{tag}>'


def file_as_text(resource: dict[str, Any]) -> str:
    """A text file as prompt text, in a frame whose tag name is derived from the file itself::

        <file-0123456789abcdef0123456789abcdef uri="file:///work/notes.md" mimeType="text/markdown">
        ...the file's text, exactly as supplied...
        </file-0123456789abcdef0123456789abcdef>

    The uri, the type and the text are chosen by whoever supplied the file. The guarantee: the closing tag
    ``</file-H>`` occurs exactly once, as the final line, and the header is one line naming exactly the supplied uri
    and type. The text is carried RAW -- not escaped -- so a model can quote and edit it byte for byte. The bytes are
    identical to the TypeScript reference's ``fileAsText``.

    - ``H`` is :func:`file_frame_tag`: 32 lowercase hex digits of SHA-256 over the uri, the type and the text. A text
      cannot contain ``file-H`` without containing its own digest; if it ever does, it is refused, not framed.
    - Across a prompt, :func:`blocks` refuses any text block or file whose text contains the frame tag of ANY file in
      the same prompt, so each ``</file-H>`` the model reads occurs exactly once, as the last line of its frame.
    - Header attributes: printable ASCII is kept except ``"`` ``&`` ``<`` ``>``, which become ``&quot;`` ``&amp;``
      ``&lt;`` ``&gt;``; EVERY other code point becomes ``&#xHEX;``, uppercase hex without leading zeros. A
      ``mimeType`` that is not a string is left out, as an absent one is.
    - Before anything else, each unpaired surrogate in the uri, type and text becomes U+FFFD.
    """
    uri, mime, text = _file_fields(resource)
    return _frame(uri, mime, text, _tag_for(uri, mime, text))


def _describe(block: Any) -> str:
    """What a block is, for a refusal: its MIME type where it has one, else its ACP type. Never its content."""
    if not isinstance(block, dict):
        if isinstance(block, str):
            return "string"
        if isinstance(block, bool):
            return "boolean"
        if isinstance(block, (int, float)):
            return "number"
        # JavaScript's typeof: null and an array are both "object".
        return "object"
    resource = _js.get(block, "resource")
    mime = _js.string(block, "mimeType")
    if mime is None:
        mime = _js.string(resource, "mimeType")
    kind = _js.string(block, "type")
    if kind is None:
        kind = "untyped"
    # Both are the sender's words: written as the frame header writes them, so a refusal is one line of plain ASCII.
    kind = _FILE_HEADER_ESCAPES.sub(_file_header_char, kind)
    return kind if mime is None else f"{kind} {_FILE_HEADER_ESCAPES.sub(_file_header_char, mime)}"
