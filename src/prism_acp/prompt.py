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


def file_as_text(resource: dict[str, Any]) -> str:
    """A text file as prompt text: its uri and type on an opening line, then its text, then a closing line."""
    mime = _js.string(resource, "mimeType")
    label = "" if mime is None else f" ({mime})"
    uri = _js.string(resource, "uri") or ""
    text = _js.string(resource, "text") or ""
    return f"<file {uri}{label}>\n{text}\n</file>"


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
