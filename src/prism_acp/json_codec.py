"""JSON in and out, made to match JavaScript's ``JSON.parse`` / ``JSON.stringify`` where the wire can see it.

- Objects decode to ``dict`` and arrays to ``list``, so ``{}`` and ``[]`` stay different values.
- ``NaN``, ``Infinity`` and ``-Infinity`` are refused on input: they are Python extensions, not JSON, and
  ``JSON.parse`` refuses them.
- An integer beyond 2^53 decodes to the nearest double, as ``JSON.parse`` rounds it.
- Key order follows JavaScript: an object's array-index keys ("0" .. "4294967294", no leading zeros) come first in
  ascending order, then every other key in arrival order, on input and on output.
- Numbers encode in JavaScript's spelling (``1e+21``, ``1e-7``, ``1000000000000000``, ``0`` for negative zero), and a
  non-finite number encodes as ``null``.
- ``/`` and non-ASCII characters, U+2028 and U+2029 included, are written unescaped, as ``JSON.stringify`` does.
- A lone UTF-16 surrogate (``"\\ud800"``) is KEPT on input, as JavaScript keeps it, and written back as the same
  escape, as the well-formed ``JSON.stringify`` writes it. Unlike the PHP port, which cannot hold one, this port is
  byte-identical to the reference here; nothing this package writes ever puts a raw surrogate on a UTF-8 stream.
- Nesting deeper than :data:`MAX_DEPTH` is refused, on input and output, so a hostile frame cannot exhaust the stack.
  ``JSON.parse`` has no fixed limit; no real frame comes near this one.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from . import _js

#: The deepest nesting accepted, on input and output. The PHP port's limit, and well inside Python's recursion limit.
MAX_DEPTH = 512

_encode_string = json.encoder.encode_basestring
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")
_DEPTH_TOKENS = re.compile(r'"(?:[^"\\]|\\.)*"|[\[\]{}]')


class JsonDepthError(ValueError):
    """Nesting deeper than :data:`MAX_DEPTH`."""


def is_array_index(key: str) -> bool:
    """An array index in JavaScript's sense: the canonical spelling of an integer from 0 to 2^32 - 2."""
    if not key or len(key) > 10 or not key.isascii() or not key.isdigit():
        return False
    if key[0] == "0" and key != "0":
        return False
    return int(key) <= 4294967294


def ordered(pairs: list[tuple[str, Any]] | dict[str, Any]) -> dict[str, Any]:
    """An object in the key order JavaScript gives it: array-index keys first, ascending, then the rest in order."""
    items = list(pairs.items()) if isinstance(pairs, dict) else pairs
    if not any(is_array_index(key) for key, _ in items):
        return dict(items)
    merged: dict[str, Any] = {}
    for key, value in items:
        merged[key] = value
    indexes = sorted((key for key in merged if is_array_index(key)), key=int)
    out = {key: merged[key] for key in indexes}
    for key, value in merged.items():
        if key not in out:
            out[key] = value
    return out


def _parse_int(text: str) -> int | float:
    if text == "-0":
        return -0.0  # JSON.parse("-0") is negative zero, and toLocaleString shows its sign.
    value = int(text)
    return value if -9007199254740992 <= value <= 9007199254740992 else float(value)


def _refuse_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _check_depth(text: str) -> None:
    if text.count("[") + text.count("{") <= MAX_DEPTH:
        return
    depth = 0
    for match in _DEPTH_TOKENS.finditer(text):
        token = match.group(0)
        if token in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                raise JsonDepthError(f"JSON nesting exceeds {MAX_DEPTH} levels")
        elif token in "]}":
            depth -= 1


def decode(text: str) -> Any:
    """Parse one JSON text, as ``JSON.parse`` would. Raises ``ValueError`` (never quoting the input) when invalid."""
    _check_depth(text)
    try:
        return json.loads(
            text,
            object_pairs_hook=ordered,
            parse_int=_parse_int,
            parse_constant=_refuse_constant,
        )
    except RecursionError:
        raise JsonDepthError(f"JSON nesting exceeds {MAX_DEPTH} levels") from None


def encode_string(value: str) -> str:
    """One JSON string literal, as ``JSON.stringify`` writes it."""
    text: str = _encode_string(value)
    if _LONE_SURROGATE.search(text) is None:
        return text
    return _LONE_SURROGATE.sub(lambda m: f"\\u{ord(m.group(0)):04x}", text)


def encode_number(value: float) -> str:
    """One JSON number, as ``JSON.stringify`` writes it: ``null`` for a non-finite one."""
    if isinstance(value, float) and not math.isfinite(value):
        return "null"
    if isinstance(value, int) and abs(value) > 9007199254740992:
        # A JavaScript number cannot hold it: written as the double it would have been.
        return _js.number_to_string(float(value))
    return _js.number_to_string(value)


def encode(value: Any) -> str:
    """Serialise ``value`` as ``JSON.stringify`` would, with no whitespace. Raises ``TypeError`` for a value JSON
    cannot carry (bytes, a set, an object), and :class:`JsonDepthError` for one nested too deeply."""
    parts: list[str] = []
    _write(value, parts, 0)
    return "".join(parts)


def _write(value: Any, parts: list[str], depth: int) -> None:
    if value is None:
        parts.append("null")
    elif value is True:
        parts.append("true")
    elif value is False:
        parts.append("false")
    elif isinstance(value, str):
        parts.append(encode_string(value))
    elif isinstance(value, (int, float)):
        parts.append(encode_number(value))
    elif isinstance(value, dict):
        if depth >= MAX_DEPTH:
            raise JsonDepthError(f"JSON nesting exceeds {MAX_DEPTH} levels")
        keys = list(value.keys())
        for key in keys:
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
        if any(is_array_index(key) for key in keys):
            keys = [key for key in ordered({key: None for key in keys})]
        parts.append("{")
        first = True
        for key in keys:
            if not first:
                parts.append(",")
            first = False
            parts.append(encode_string(key))
            parts.append(":")
            _write(value[key], parts, depth + 1)
        parts.append("}")
    elif isinstance(value, (list, tuple)):
        if depth >= MAX_DEPTH:
            raise JsonDepthError(f"JSON nesting exceeds {MAX_DEPTH} levels")
        parts.append("[")
        for index, item in enumerate(value):
            if index:
                parts.append(",")
            _write(item, parts, depth + 1)
        parts.append("]")
    else:
        raise TypeError(f"a {type(value).__name__} cannot be written as JSON")
