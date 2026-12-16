"""Prompt content: what a person sends in one turn, as ACP carries it.

A block is ACP's own prompt ContentBlock, field for field (``text``; ``image`` with base64 ``data`` and ``mimeType``;
``resource`` holding ``text`` or a base64 ``blob``), as the dict the wire delivered, so a client's blocks reach a
driver unchanged. A plain string is one text block. Ported from prism-acp-ts ``src/prompt.ts``.
"""

from __future__ import annotations

import re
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
    will not send, so nothing is written for a prompt that would arrive incomplete."""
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
    return checked


#: What is escaped in a file's text: ``<``, an ``&`` that starts something entity-shaped, and the characters a model
#: may read as ``<`` besides ``<`` itself -- Unicode's confusables for ``<`` (U+02C2, U+1438, U+16B2, U+2039, U+276E,
#: U+1D236), its compatibility forms (U+FE64 small, U+FF1C fullwidth), the angle brackets (U+2329, U+276C, U+27E8,
#: U+29FC, U+3008), and the invisible tag characters U+E0000..U+E007F, which spell ASCII without showing anything.
#: Spelled out code point by code point, identically to the TypeScript reference and the PHP port.
_FILE_TEXT_ESCAPES = re.compile(
    "<|&(?=[#A-Za-z])|[\u02c2\u1438\u16b2\u2039\u2329\u276c\u276e\u27e8\u29fc\u3008\ufe64\uff1c"
    "\U0001d236\U000e0000-\U000e007f]"
)

#: What is escaped in a header attribute: everything but printable ASCII, and ``"``, ``&``, ``<``, ``>`` within it.
_FILE_HEADER_ESCAPES = re.compile("[^\x20\x21\x23-\x25\x27-\x3b\x3d\x3f-\x7e]")

_HEADER_NAMED = {'"': "&quot;", "&": "&amp;", "<": "&lt;", ">": "&gt;"}


def _hex_ref(character: str) -> str:
    return f"&#x{ord(character):X};"


def _file_body_char(match: re.Match[str]) -> str:
    character = match.group(0)
    if character == "<":
        return "&lt;"
    if character == "&":
        return "&amp;"
    return _hex_ref(character)


def _file_header_char(match: re.Match[str]) -> str:
    character = match.group(0)
    return _HEADER_NAMED.get(character) or _hex_ref(character)


def file_as_text(resource: dict[str, Any]) -> str:
    """A text file as prompt text, framed so the model can tell where the file starts and ends and which file it is::

        <file uri="file:///work/notes.md" mimeType="text/markdown">
        ...the file's text...
        </file>

    The uri, the type and the text are chosen by whoever supplied the file, so none of them may end the frame or open
    another one. The frame's own ``<file`` and ``</file>`` are the ONLY two tags in the output, whatever the input.
    The bytes are identical to the TypeScript reference's ``fileAsText``.

    - Header attributes (uri, mimeType): printable ASCII is kept except ``"`` ``&`` ``<`` ``>``, which become
      ``&quot;`` ``&amp;`` ``&lt;`` ``&gt;``; EVERY other code point becomes ``&#xHEX;``. The header is one line of
      plain ASCII.
    - Body: ``<`` becomes ``&lt;``; ``&`` becomes ``&amp;`` when the next character is ``#`` or an ASCII letter; and
      each character a model may read as ``<`` (``_FILE_TEXT_ESCAPES``) becomes ``&#xHEX;``. Everything else is kept.
    - A ``mimeType`` that is not a string is left out, as an absent one is.

    Hex is uppercase, without leading zeros.
    """
    mime = _js.string(resource, "mimeType")
    kind = (
        "" if mime is None else f' mimeType="{_FILE_HEADER_ESCAPES.sub(_file_header_char, mime)}"'
    )
    uri = _FILE_HEADER_ESCAPES.sub(_file_header_char, _js.string(resource, "uri") or "")
    text = _FILE_TEXT_ESCAPES.sub(_file_body_char, _js.string(resource, "text") or "")
    return f'<file uri="{uri}"{kind}>\n{text}\n</file>'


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
    return kind if mime is None else f"{kind} {mime}"
