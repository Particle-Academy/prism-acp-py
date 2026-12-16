"""JSON matches the reference byte for byte. Ported from the PHP port's NdjsonTest ("JSON matches the reference") and
prism-acp-ts test/ndjson.test.ts. Each expected string is what JavaScript's ``JSON.stringify`` produces for the same
value.

Where PHP and the reference differ, this port follows the reference: a lone surrogate escape is KEPT and written back
as the same escape (PHP, which cannot hold one, replaces it with U+FFFD).
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from prism_acp import json_codec
from prism_acp.json_codec import MAX_DEPTH, JsonDepthError, decode, encode


def roundtrip(text: str) -> str:
    return encode(decode(text))


def test_keeps_an_empty_object_an_object_and_an_empty_list_a_list() -> None:
    assert roundtrip('{"a":{},"b":[]}') == '{"a":{},"b":[]}'


def test_leaves_slashes_non_ascii_and_the_line_separators_unescaped() -> None:
    value = {"u": "https://x.test/a", "k": "\u6f22", "ls": "\u2028\u2029"}
    assert encode(value) == '{"u":"https://x.test/a","k":"\u6f22","ls":"\u2028\u2029"}'


def test_orders_keys_as_json_parse_does() -> None:
    text = '{"b":1,"2":2,"1":3,"01":4,"4294967295":5,"4294967294":6,"n":{"z":0,"0":1}}'
    assert (
        roundtrip(text)
        == '{"1":3,"2":2,"4294967294":6,"b":1,"01":4,"4294967295":5,"n":{"0":1,"z":0}}'
    )


def test_orders_keys_on_output_too() -> None:
    assert encode({"b": 1, "10": 2, "2": 3}) == '{"2":3,"10":2,"b":1}'


def test_a_duplicate_key_keeps_its_first_position_and_its_last_value() -> None:
    assert roundtrip('{"a":1,"b":2,"a":3}') == '{"a":3,"b":2}'


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            '{"big":9007199254740993,"neg":-0.0,"huge":1e400,"tiny":1.5e-7,"e15":1e15,'
            '"e21":1e21,"f":0.1,"i":12}',
            '{"big":9007199254740992,"neg":0,"huge":null,"tiny":1.5e-7,"e15":1000000000000000,'
            '"e21":1e+21,"f":0.1,"i":12}',
            id="precision, negative zero, overflow and spelling",
        ),
        pytest.param(
            '{"n":[1e20,123456789012345680000,-1e-7,5e-324,1.7976931348623157e308]}',
            '{"n":[100000000000000000000,123456789012345680000,-1e-7,5e-324,1.7976931348623157e+308]}',
            id="the edges of the plain spelling",
        ),
        pytest.param(
            '{"s":"1e+15 and -0 stay text","k":"a\\\\u0041"}',
            '{"s":"1e+15 and -0 stay text","k":"a\\\\u0041"}',
            id="number-like text inside strings is left alone",
        ),
    ],
)
def test_numbers_are_read_and_written_as_the_reference_does(text: str, expected: str) -> None:
    assert roundtrip(text) == expected


def test_negative_zero_decodes_as_negative_zero_and_encodes_as_zero() -> None:
    value = decode("-0")
    assert isinstance(value, float)
    assert math.copysign(1.0, value) == -1.0
    assert encode(value) == "0"
    assert encode(-0.0) == "0"


def test_an_integer_beyond_two_to_the_53_is_the_double_javascript_holds() -> None:
    assert decode("9007199254740993") == 9007199254740992
    assert encode(2**64) == "18446744073709552000"
    assert encode(9007199254740993) == "9007199254740992"


@pytest.mark.parametrize("text", ["NaN", "Infinity", "-Infinity", '{"a":NaN}', "[Infinity]"])
def test_refuses_the_non_json_constants_on_input(text: str) -> None:
    with pytest.raises(ValueError):
        decode(text)


def test_writes_a_non_finite_number_as_null_as_json_stringify_does() -> None:
    assert encode([math.nan, math.inf, -math.inf]) == "[null,null,null]"


@pytest.mark.parametrize(
    "text",
    ["", "{", "{'a':1}", "[1,]", '{"a":1,}', "01", '"\u0001"', "\ufeff{}", "{}\u2028", "undefined"],
)
def test_refuses_what_json_parse_refuses(text: str) -> None:
    with pytest.raises(ValueError):
        decode(text)


def test_a_refusal_never_quotes_the_input() -> None:
    secret = "sk-ant-SUPERSECRET-DO-NOT-LOG"
    with pytest.raises(ValueError) as caught:
        decode('{"k":"' + secret + '"')
    # Python's own message names a position, not the text; nothing of the input reaches it.
    assert secret not in str(caught.value)


def test_keeps_a_lone_surrogate_and_writes_it_back_as_the_same_escape() -> None:
    # The reference: JSON.parse keeps it, and the well-formed JSON.stringify writes the escape back.
    value = decode('{"c":"\\ud800z","pair":"\\ud83d\\ude00","esc":"\\\\ud800","low":"\\udfff"}')
    assert value["c"] == "\ud800z"
    assert value["pair"] == "\U0001f600"
    assert value["esc"] == "\\ud800"
    assert value["low"] == "\udfff"
    assert encode(value) == '{"c":"\\ud800z","pair":"\U0001f600","esc":"\\\\ud800","low":"\\udfff"}'


def test_encoded_text_never_carries_a_raw_surrogate() -> None:
    text = encode({"a": "\ud800\udc00\udbff", "\udc00": 1})
    assert all(not 0xD800 <= ord(ch) <= 0xDFFF for ch in text)
    # It survives UTF-8, which a raw surrogate would not.
    assert text.encode("utf-8").decode("utf-8") == text
    # Read back as JavaScript reads it: an escaped high + low pair is one astral character.
    assert decode(text) == {"a": "\U00010000\udbff", "\udc00": 1}


def _nested(depth: int) -> str:
    return "[" * depth + "]" * depth


def test_accepts_nesting_at_the_depth_limit() -> None:
    assert decode(_nested(MAX_DEPTH)) is not None


@pytest.mark.parametrize("depth", [MAX_DEPTH + 1, 100_000])
def test_refuses_nesting_past_the_depth_limit_without_exhausting_the_stack(depth: int) -> None:
    with pytest.raises(JsonDepthError):
        decode(_nested(depth))
    with pytest.raises(JsonDepthError):
        decode('{"a":' * depth + "1" + "}" * depth)


def test_brackets_inside_strings_do_not_count_toward_depth() -> None:
    text = '["' + "[" * (MAX_DEPTH * 2) + '"]'
    assert decode(text) == ["[" * (MAX_DEPTH * 2)]


def test_refuses_writing_nesting_past_the_depth_limit() -> None:
    value: Any = []
    for _ in range(MAX_DEPTH + 1):
        value = [value]
    with pytest.raises(JsonDepthError):
        encode(value)


@pytest.mark.parametrize("value", [b"bytes", {1, 2}, object(), {1: "non-string key"}])
def test_refuses_to_write_a_value_json_cannot_carry(value: Any) -> None:
    with pytest.raises(TypeError):
        encode(value)


def test_writes_a_tuple_as_a_list_and_bools_as_bools_never_numbers() -> None:
    assert encode((True, False, None, 1)) == "[true,false,null,1]"


def test_is_array_index_matches_javascript() -> None:
    assert json_codec.is_array_index("0")
    assert json_codec.is_array_index("4294967294")
    assert not json_codec.is_array_index("4294967295")
    assert not json_codec.is_array_index("01")
    assert not json_codec.is_array_index("-1")
    assert not json_codec.is_array_index("\u0661")  # an Arabic-Indic digit is not an index
    assert not json_codec.is_array_index("")
