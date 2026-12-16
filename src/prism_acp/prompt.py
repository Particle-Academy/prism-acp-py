"""Prompt content: what a person sends in one turn, as ACP carries it.

A block is ACP's own prompt ContentBlock, field for field (``text``; ``image`` with base64 ``data`` and ``mimeType``;
``resource`` holding ``text`` or a base64 ``blob``), as the dict the wire delivered, so a client's blocks reach a
driver unchanged. A plain string is one text block. Ported from prism-acp-ts ``src/prompt.ts``.
"""

from __future__ import annotations

import hashlib
import re
import struct
import unicodedata
from dataclasses import dataclass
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
        super().__init__(
            f"prompt refused ({block}): {reason}"
            if index < 0
            else f"prompt refused at block {index + 1} ({block}): {reason}"
        )
        #: Zero-based position of the refused block, or -1 when the refusal is of the prompt as a whole.
        self.index = index
        #: What the block was, as far as it could be read (``image/bmp``, ``resource_link``, ...).
        self.block = block


#: The most blocks one prompt may hold. A larger prompt is refused, as the prompt, before any block is read -- so the
#: work done for a prompt is bounded whatever its length.
MAX_PROMPT_BLOCKS = 10_000


@dataclass(frozen=True)
class _Snapshot:
    """A block's fields, each read exactly once. Every check and every byte sent is taken from this, never the block."""

    shape: str
    record: bool
    type: Any = None
    text: Any = None
    mime_type: Any = None
    data: Any = None
    resource: tuple[Any, Any, Any, Any] | None = None  # uri, mimeType, text, blob


def _snapshot(block: Any) -> _Snapshot:
    if not isinstance(block, dict):
        return _Snapshot(_shape(block), False)
    resource = _js.get(block, "resource")
    return _Snapshot(
        "object",
        True,
        _js.get(block, "type"),
        _js.get(block, "text"),
        _js.get(block, "mimeType"),
        _js.get(block, "data"),
        None
        if not isinstance(resource, dict)
        else (
            _js.get(resource, "uri"),
            _js.get(resource, "mimeType"),
            _js.get(resource, "text"),
            _js.get(resource, "blob"),
        ),
    )


def _kind_of(s: _Snapshot) -> str | None:
    if s.type == "text":
        return "text"
    if s.type == "image":
        return "image"
    if s.type == "resource" and s.resource is not None:
        if isinstance(s.resource[2], str):
            return "resource-text"
        if isinstance(s.resource[3], str):
            return "resource-blob"
    return None


def block_kind(block: Any) -> str | None:
    """The kind of a block, or None when it is not one of ACP's prompt blocks this package knows how to send."""
    return _kind_of(_snapshot(block))


@dataclass(frozen=True)
class PreparedBlock:
    """One block as a driver sends it, built from a single read of the block's fields.

    ``type`` is ``text`` (``text``), ``image`` (``mime_type``, ``data``), ``file`` (``text`` is the framed file and
    ``tag`` its frame tag) or ``binary-file`` (``uri``, ``mime_type``, ``data`` is the base64 blob). ``index`` is the
    block's position in the prompt."""

    type: str
    index: int
    text: str = ""
    mime_type: str | None = None
    data: str = ""
    tag: str = ""
    uri: str = ""


def prepare(content: str | list[Any], accepts: list[str] | tuple[str, ...]) -> list[PreparedBlock]:
    """Check a prompt against what a driver takes, and return it as the driver will send it. Each block's fields are
    read ONCE; every check and every byte sent comes from that single read. Raises PromptRefused -- naming the first
    block it will not send, or the prompt as a whole (index -1) -- for more than MAX_PROMPT_BLOCKS blocks; an unknown
    type, a kind outside ``accepts``, an image of an undocumented type, a block whose required fields are missing or
    empty; and a prompt whose emitted text does not hold its file frames exactly as framed (see
    :func:`_check_prompt_frames`). Matches the TypeScript reference's ``preparePrompt``."""
    if isinstance(content, str):
        items: list[Any] = [{"type": "text", "text": content}]
    else:
        if len(content) > MAX_PROMPT_BLOCKS:
            raise PromptRefused(
                -1, "prompt", f"a prompt may hold at most {MAX_PROMPT_BLOCKS} blocks"
            )
        items = list(content)
    if not items:
        raise ValueError("a prompt needs at least one block")
    prepared: list[PreparedBlock] = []
    snapshots: list[_Snapshot] = []
    for index, block in enumerate(items):
        s = _snapshot(block)
        snapshots.append(s)
        kind = _kind_of(s)
        if kind is None:
            raise PromptRefused(index, _describe(s), "not a prompt block this driver can send")
        if kind not in accepts:
            raise PromptRefused(
                index, _describe(s), f"this driver does not take {_KIND_LABEL[kind]}"
            )
        if kind == "text":
            if not isinstance(s.text, str):
                raise PromptRefused(index, "text", "it has no text")
            prepared.append(PreparedBlock("text", index, text=_well_formed(s.text)))
            continue
        if kind == "image":
            if not isinstance(s.mime_type, str) or s.mime_type not in IMAGE_TYPES:
                raise PromptRefused(
                    index, _describe(s), "images must be one of " + ", ".join(IMAGE_TYPES)
                )
            if not isinstance(s.data, str) or s.data == "" or _BASE64.match(s.data) is None:
                raise PromptRefused(index, _describe(s), "its data is not base64 image bytes")
            prepared.append(PreparedBlock("image", index, mime_type=s.mime_type, data=s.data))
            continue
        if s.resource is None:
            raise RuntimeError("a checked resource block lost its fields")
        uri, mime, text, blob = s.resource
        if not isinstance(uri, str) or uri == "":
            raise PromptRefused(index, _describe(s), "it has no uri")
        well_mime = _well_formed(mime) if isinstance(mime, str) else None
        if kind == "resource-blob":
            if blob == "":
                raise PromptRefused(index, _describe(s), "its blob is empty")
            prepared.append(
                PreparedBlock(
                    "binary-file", index, mime_type=well_mime, data=blob, uri=_well_formed(uri)
                )
            )
            continue
        well_uri, well_text = _well_formed(uri), _well_formed(text)
        tag = _tag_for(well_uri, well_mime, well_text)
        prepared.append(
            PreparedBlock("file", index, text=_frame(well_uri, well_mime, well_text, tag), tag=tag)
        )
    problem = _check_prompt_frames(prepared)
    if problem is not None:
        at, reason = problem
        raise PromptRefused(at, "prompt" if at < 0 else _describe(snapshots[at]), reason)
    return prepared


def blocks(content: str | list[Any], accepts: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    """Check a prompt against what a driver takes and return its blocks. Raises PromptRefused exactly when
    :func:`prepare` would. A driver sends what :func:`prepare` returns; this is for a caller that only wants the
    verdict."""
    prepare(content, accepts)
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)


def _fold(value: str) -> str:
    """The emitted text as the frame check reads it: NFKC, then case-folded."""
    return unicodedata.normalize("NFKC", value).casefold()


_TAG_NAME = re.compile("file-([0-9a-f]{32})")
_HEX_RUN = re.compile("[0-9a-f]{32,}")


def _frame_problem(folded: str, allowed: dict[str, int], known: dict[str, int]) -> str | None:
    """Why a folded text does not hold exactly ``allowed`` frames, or None when it does. Every ``file-`` followed by
    32 hex digits must name a known frame, and each known digest must occur -- anywhere, as any 32-digit window of a
    run of hex digits -- exactly twice per copy allowed."""
    for match in _TAG_NAME.finditer(folded):
        if match.group(1) not in known:
            return "its text names a file frame tag that is not framed in this prompt"
    counts: dict[str, int] = {}
    for run in _HEX_RUN.finditer(folded):
        hex_run = run.group(0)
        for i in range(len(hex_run) - 31):
            window = hex_run[i : i + 32]
            if window in known:
                counts[window] = counts.get(window, 0) + 1
    for digest in known:
        if counts.get(digest, 0) != 2 * allowed.get(digest, 0):
            return "its text contains a file frame tag of this prompt"
    return None


def _check_prompt_frames(prepared: list[PreparedBlock]) -> tuple[int, str] | None:
    """The frame check, over the prompt's EMITTED text: every text the driver sends (text blocks, and each file as
    framed), joined in order with nothing between them, folded with NFKC and then case-folded. It holds when every
    ``file-`` followed by 32 hex digits names a file framed in this prompt, and each framed file's digest occurs
    exactly twice per identical copy of that file -- its opening and closing tag, nowhere else. Text that splits a tag
    across blocks, carries one in a header, or spells one with compatibility or case variants is therefore refused.
    The check is one linear pass; only a refusal re-reads the blocks one by one, to name the first that is wrong on its
    own, else the prompt. NFKC and case folding come from each language's Unicode tables, so a character added to
    Unicode after one of them may fold differently between the three ports."""
    copies: dict[str, int] = {}
    segments: list[tuple[int, str, str | None]] = []
    for block in prepared:
        if block.type == "file":
            digest = block.tag[len("file-") :]
            copies[digest] = copies.get(digest, 0) + 1
            segments.append((block.index, block.text, digest))
        elif block.type == "text":
            segments.append((block.index, block.text, None))
    if _frame_problem(_fold("".join(text for _, text, _ in segments)), copies, copies) is None:
        return None
    for index, text, own in segments:
        local = _frame_problem(_fold(text), {} if own is None else {own: 1}, copies)
        if local is not None:
            return index, local
    return -1, "its text, joined, contains a file frame tag of this prompt"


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
    and type. What holds for the returned text, after NFKC and case folding: the frame's digest occurs exactly twice
    -- in the opening tag and in the closing tag, which is the final line -- and ``file-`` followed by 32 hex digits
    occurs nowhere else; otherwise this raises ``ValueError``. The text is carried RAW -- not escaped -- so a model
    can quote and edit it byte for byte. The bytes are identical to the TypeScript reference's ``fileAsText``.

    - ``H`` is :func:`file_frame_tag`: 32 lowercase hex digits of SHA-256 over the uri, the type and the text. A text
      cannot contain its own digest without a SHA-256 fixed point, so no list of lookalike characters is needed.
    - Across a whole prompt, :func:`prepare` holds the same over all the text it sends.
    - Header attributes: printable ASCII is kept except ``"`` ``&`` ``<`` ``>``, which become ``&quot;`` ``&amp;``
      ``&lt;`` ``&gt;``; EVERY other code point becomes ``&#xHEX;``, uppercase hex without leading zeros. A
      ``mimeType`` that is not a string is left out, as an absent one is.
    - Before anything else, each unpaired surrogate in the uri, type and text becomes U+FFFD.
    """
    uri, mime, text = _file_fields(resource)
    tag = _tag_for(uri, mime, text)
    framed = _frame(uri, mime, text, tag)
    digest = tag[len("file-") :]
    if _frame_problem(_fold(framed), {digest: 1}, {digest: 1}) is not None:
        raise ValueError("a text file cannot be framed: its text contains a file frame tag")
    return framed


def _shape(value: Any) -> str:
    """JavaScript's ``typeof`` of a value that is not a block: null and an array are both "object"."""
    if isinstance(value, str):
        return "string"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return "object"


def _one_line(value: str) -> str:
    """The sender's words in a refusal: well-formed, then written as the frame header writes them -- one ASCII line."""
    return _FILE_HEADER_ESCAPES.sub(_file_header_char, _well_formed(value))


def _describe(s: _Snapshot) -> str:
    """What a block is, for a refusal: its MIME type where it has one, else its ACP type. Never its content."""
    if not s.record:
        return s.shape
    mime = s.mime_type
    if not isinstance(mime, str):
        mime = s.resource[1] if s.resource is not None and isinstance(s.resource[1], str) else None
    kind = s.type if isinstance(s.type, str) else "untyped"
    return _one_line(kind) if mime is None else f"{_one_line(kind)} {_one_line(mime)}"
