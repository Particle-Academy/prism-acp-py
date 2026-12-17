"""Prompt blocks: a block the driver cannot send refuses the WHOLE prompt, and the refusal never quotes content."""

from __future__ import annotations

from typing import Any

import pytest

from prism_acp import prompt

ALL = prompt.KINDS
PNG = {"type": "image", "mimeType": "image/png", "data": "iVBORw0KGgo="}


def refused(content: Any, accepts: tuple[str, ...] = ALL) -> prompt.PromptRefused:
    with pytest.raises(prompt.PromptRefused) as caught:
        prompt.blocks(content, accepts)
    return caught.value


def test_string_is_one_text_block() -> None:
    assert prompt.blocks("hi", ("text",)) == [{"type": "text", "text": "hi"}]


def test_empty_prompt_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one block"):
        prompt.blocks([], ALL)


def test_block_kinds() -> None:
    assert prompt.block_kind({"type": "text"}) == "text"
    assert prompt.block_kind(PNG) == "image"
    assert (
        prompt.block_kind({"type": "resource", "resource": {"uri": "u", "text": "t"}})
        == "resource-text"
    )
    assert (
        prompt.block_kind({"type": "resource", "resource": {"uri": "u", "blob": "AA=="}})
        == "resource-blob"
    )
    assert prompt.block_kind({"type": "resource_link"}) is None
    assert prompt.block_kind("text") is None


def test_unsupported_kind_names_the_block_not_its_content() -> None:
    secret = "dummy private notes"
    error = refused(
        [
            {"type": "text", "text": "ok"},
            {"type": "resource", "resource": {"uri": "u", "text": secret}},
        ],
        ("text",),
    )
    assert error.index == 1
    assert error.block == "resource"
    assert (
        str(error) == "prompt refused at block 2 (resource): this driver does not take text files"
    )
    assert secret not in str(error)


@pytest.mark.parametrize("mime", ["image/bmp", "image/svg+xml", "text/html", None])
def test_unlisted_image_types_are_refused(mime: Any) -> None:
    error = refused([{**PNG, "mimeType": mime}])
    assert "images must be one of image/png, image/jpeg, image/gif, image/webp" in str(error)


@pytest.mark.parametrize("data", ["", "not base64!", "AAAA\n", "AA===", None, "AA=A"])
def test_image_data_must_be_base64(data: Any) -> None:
    assert "not base64 image bytes" in str(refused([{**PNG, "data": data}]))


def test_text_without_text_is_refused() -> None:
    assert (
        str(refused([{"type": "text", "text": 5}]))
        == "prompt refused at block 1 (text): it has no text"
    )


def test_resource_needs_a_uri_and_blob_bytes() -> None:
    assert "no uri" in str(refused([{"type": "resource", "resource": {"text": "t"}}]))
    assert "blob is empty" in str(
        refused([{"type": "resource", "resource": {"uri": "u", "blob": ""}}])
    )


@pytest.mark.parametrize(
    ("block", "described"),
    [
        ("x", "string"),
        (True, "boolean"),
        (3, "number"),
        (None, "object"),
        ([], "object"),
        ({}, "untyped"),
    ],
)
def test_non_blocks_are_described_by_shape(block: Any, described: str) -> None:
    assert refused([block]).block == described


def test_refusal_describes_mime() -> None:
    assert (
        refused([{"type": "resource_link", "mimeType": "application/pdf"}]).block
        == "resource_link application/pdf"
    )


def test_file_as_text() -> None:
    out = prompt.file_as_text({"uri": "file:///a.md", "mimeType": "text/markdown", "text": "x"})
    rule, header, body, close = out.split("\n")
    tag = close[2:-1]
    assert rule == prompt.FILE_FRAME_RULE
    assert (header, body, close) == (
        f'<{tag} uri="file:///a.md" mimeType="text/markdown">',
        "x",
        f"</{tag}>",
    )
