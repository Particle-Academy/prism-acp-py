"""NDJSON framing. Ported from the PHP port's NdjsonTest and NdjsonChunkingTest and prism-acp-ts test/ndjson.test.ts.

The three framing decisions are pinned identically in every port: a trailing CR is stripped, the byte cap is the same
number, and a framing error reports the line's size, never its content.

Malformed UTF-8 becomes U+FFFD, one per malformed sequence, as Node's TextDecoder does. A lone surrogate ESCAPE in a
line is kept, as the reference keeps it (the PHP port replaces it; it cannot hold one).
"""

from __future__ import annotations

import pytest

from prism_acp import json_codec
from prism_acp.ndjson import (
    MAX_LINE_BYTES,
    Frame,
    NdjsonFramer,
    encode_line,
    parse_line,
    utf8_length,
)

SECRET = "sk-ant-SUPERSECRET-DO-NOT-LOG"


def frames_of(chunks: list[bytes | str]) -> list[Frame]:
    framer = NdjsonFramer()
    out: list[Frame] = []
    for chunk in chunks:
        out.extend(framer.push(chunk))
    return [*out, *framer.end()]


def values(frames: list[Frame]) -> list[str]:
    out: list[str] = []
    for frame in frames:
        if frame.ok:
            out.append(json_codec.encode(frame.value))
        else:
            assert frame.error is not None
            out.append(f"{frame.error.kind}:{frame.error.bytes}")
    return out


def _bad(line: str | None) -> Frame:
    frame = parse_line(line or "")
    assert frame is not None and not frame.ok and frame.error is not None
    return frame


# framing


def test_reads_one_line() -> None:
    assert values(frames_of([b'{"a":1}\n'])) == ['{"a":1}']


def test_reads_a_line_that_arrives_across_chunks() -> None:
    assert values(frames_of([b'{"a', b'":1}', b"\n"])) == ['{"a":1}']


def test_reads_several_lines_from_one_chunk() -> None:
    assert values(frames_of([b'{"a":1}\n{"b":2}\n'])) == ['{"a":1}', '{"b":2}']


def test_keeps_a_trailing_line_that_never_got_its_newline() -> None:
    assert values(frames_of([b'{"a":1}'])) == ['{"a":1}']


def test_skips_blank_lines_rather_than_failing_on_them() -> None:
    assert values(frames_of([b"\n", b"  \n", b'{"a":1}\n', b"\n"])) == ['{"a":1}']


# decision 1: a trailing CR is stripped, not left to the parser


def test_parses_a_crlf_framed_stream() -> None:
    assert values(frames_of([b'{"a":1}\r\n{"b":2}\r\n'])) == ['{"a":1}', '{"b":2}']


def test_strips_the_cr_at_the_line_level() -> None:
    frame = parse_line('{"a":1}\r')
    assert frame is not None and frame.ok
    assert json_codec.encode(frame.value) == '{"a":1}'


def test_treats_a_cr_only_line_as_blank() -> None:
    assert parse_line("\r") is None


def test_does_not_count_the_stripped_cr_in_a_bad_lines_size() -> None:
    error = _bad("{nope\r").error
    assert error is not None and error.bytes == 5


def test_strips_only_one_trailing_cr() -> None:
    # A second CR is content, and JSON whitespace: the line still parses.
    frame = parse_line('{"a":1}\r\r')
    assert frame is not None and frame.ok


# decision 2: the byte cap is the same number everywhere


def test_the_cap_is_64_000_000() -> None:
    assert MAX_LINE_BYTES == 64_000_000


def test_accepts_a_line_just_under_the_cap() -> None:
    frame = parse_line(json_codec.encode({"a": "x" * (MAX_LINE_BYTES - 20)}))
    assert frame is not None and frame.ok


def test_refuses_a_completed_line_over_the_cap() -> None:
    error = _bad(json_codec.encode({"a": "x" * MAX_LINE_BYTES})).error
    assert error is not None and error.kind == "oversize"


def test_refuses_an_unterminated_line_over_the_cap_instead_of_buffering_forever() -> None:
    framer = NdjsonFramer()
    half = b"x" * (MAX_LINE_BYTES // 2 + 100_000)
    assert framer.push(half) == []
    frames = framer.push(half)
    assert len(frames) == 1 and not frames[0].ok


def test_measures_the_cap_in_bytes() -> None:
    # 3-byte ideographs under the cap in characters are over it in bytes.
    chars = MAX_LINE_BYTES // 3 + 10
    error = _bad(json_codec.encode({"a": "\u6f22" * chars})).error
    assert error is not None and error.kind == "oversize"


def test_counts_pending_bytes_as_text_encoder_would_including_surrogates() -> None:
    unit = "\u4e2d\U0001f600\ud800"
    per_unit = utf8_length(unit)
    assert per_unit == 3 + 4 + 3
    repeat = MAX_LINE_BYTES // per_unit + 1
    frames = NdjsonFramer().push(unit * repeat)
    assert len(frames) == 1 and frames[0].error is not None
    assert (frames[0].error.kind, frames[0].error.bytes) == ("oversize", per_unit * repeat)


def test_keeps_counting_a_pending_line_across_chunks() -> None:
    framer = NdjsonFramer()
    chunk = b"x" * 4_000_000
    frames: list[Frame] = []
    for _ in range(17):
        frames.extend(framer.push(chunk))
    assert len(frames) == 1 and frames[0].error is not None
    assert (frames[0].error.kind, frames[0].error.bytes) == ("oversize", 68_000_000)


def test_starts_counting_afresh_after_a_newline() -> None:
    framer = NdjsonFramer()
    half = "x" * 40_000_000
    assert len(framer.push(f'"{half}"\n"'.encode())) == 1
    frames = framer.push(f'{half}"\n'.encode())
    assert len(frames) == 1 and frames[0].ok and frames[0].value == half


# decision 3: a framing error reports size, never content


def test_withholds_the_content_of_an_oversized_line() -> None:
    error = _bad(json_codec.encode({"k": SECRET + "x" * MAX_LINE_BYTES})).error
    assert error is not None
    assert "sk-ant" not in error.message
    assert error.bytes > MAX_LINE_BYTES


def test_withholds_the_content_of_an_unparseable_line() -> None:
    error = _bad('{"k":"' + SECRET + '"').error
    assert error is not None
    assert error.kind == "invalid-json"
    assert "sk-ant" not in error.message
    assert "sk-ant" not in repr(error)


def test_still_reports_the_byte_size() -> None:
    error = _bad("{nope").error
    assert error is not None and error.bytes == 5


# UTF-8 across chunk boundaries


def test_does_not_corrupt_a_character_split_between_chunks() -> None:
    data = '{"a":"\u6f22\u5b57"}\n'.encode()
    assert values(frames_of([data[:8], data[8:]])) == ['{"a":"\u6f22\u5b57"}']


WIRE = '\n{"x":"\u6f22\U0001f600"}\r\n[]\nfalse\n{"bad":'.encode()


@pytest.mark.parametrize("size", [1, 2, 3, 7, 31, 1024])
def test_preserves_order_utf8_crlf_blanks_and_an_invalid_eof_across_any_boundaries(
    size: int,
) -> None:
    framer = NdjsonFramer()
    frames: list[Frame] = []
    for offset in range(0, len(WIRE), size):
        frames.extend(framer.push(WIRE[offset : offset + size]))
        assert framer.push(b"") == []
    frames.extend(framer.end())
    assert values(frames) == ['{"x":"\u6f22\U0001f600"}', "[]", "false", "invalid-json:7"]
    assert framer.end() == []


def test_frames_identically_at_every_split_point() -> None:
    # Every single split point, including inside every multi-byte character.
    data = '{"a":"\u00e9\u6f22\U0001f600"}\r\n{"b":[1,2]}\n'.encode()
    expected = ['{"a":"\u00e9\u6f22\U0001f600"}', '{"b":[1,2]}']
    for split in range(len(data) + 1):
        assert values(frames_of([data[:split], data[split:]])) == expected, split


def test_joins_an_old_prefix_to_the_first_new_line_and_keeps_only_the_final_partial() -> None:
    framer = NdjsonFramer()
    assert framer.push(b'{"a":') == []
    assert values(framer.push(b'1}\n{"b":2}\n{"c":')) == ['{"a":1}', '{"b":2}']
    assert framer.push(b"3}") == []
    assert values(framer.end()) == ['{"c":3}']
    assert framer.end() == []


def test_handles_a_dense_chunk_and_leaves_an_unterminated_tail_for_eof() -> None:
    framer = NdjsonFramer()
    frames = framer.push(b"0\n \r\n{}\n" * 10_000 + b'{"tail":true}')
    assert values(frames) == ["0", "{}"] * 10_000
    assert values(framer.end()) == ['{"tail":true}']


def test_malformed_utf8_becomes_replacement_characters_one_per_malformed_sequence() -> None:
    assert values(frames_of([b'{"a":"x\xff\xe2\x82y"}\n'])) == ['{"a":"x\ufffd\ufffdy"}']


def test_scrubs_malformed_utf8_only_after_its_line_is_joined_and_withholds_invalid_content() -> (
    None
):
    framer = NdjsonFramer()
    assert framer.push(b'{"v":"A\xe2') == []
    frames = framer.push(b'\x82B"}\nowned-marker\xff\r\n')
    assert values(frames) == ['{"v":"A\ufffdB"}', "invalid-json:15"]
    assert frames[1].error is not None and "owned-marker" not in frames[1].error.message


def test_a_truncated_character_at_eof_is_a_replacement_character() -> None:
    # '"a' and U+FFFD: five bytes.
    assert values(frames_of([b'"a\xc3'])) == ["invalid-json:5"]
    assert values(frames_of([b'"a\xc3"'])) == ['"a\ufffd"']


def test_clears_an_oversized_pending_line_once_and_recovers_at_a_later_newline() -> None:
    framer = NdjsonFramer()
    marker = "owned-marker"
    frames = framer.push((marker + "x" * (MAX_LINE_BYTES - len(marker) + 1)).encode())
    assert len(frames) == 1
    error = frames[0].error
    assert error is not None
    assert (error.kind, error.bytes) == ("oversize", MAX_LINE_BYTES + 1)
    assert marker not in error.message
    assert values(framer.push(b'\n{"after":true}\n')) == ['{"after":true}']
    assert framer.end() == []


def test_reports_an_oversized_completed_line_without_losing_a_later_frame() -> None:
    framer = NdjsonFramer()
    line = '{"v":"' + "x" * MAX_LINE_BYTES + '"}'
    frames = framer.push((line + "\n{}\n").encode())
    assert values(frames) == [f"oversize:{len(line)}", "{}"]
    assert framer.end() == []


def test_accepts_an_exactly_capped_pending_line_completed_by_crlf_in_the_next_chunk() -> None:
    framer = NdjsonFramer()
    line = '"' + "x" * (MAX_LINE_BYTES - 2) + '"'
    assert len(line) == MAX_LINE_BYTES
    assert framer.push(line.encode()) == []
    frames = framer.push(b"\r\n{}")
    assert len(frames) == 1 and frames[0].ok
    assert len(frames[0].value) == MAX_LINE_BYTES - 2
    assert values(framer.end()) == ["{}"]


# Edge-case lines, as the reference's framer and JSON.stringify read them


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        pytest.param("\u00a0\ufeff  ", [], id="a line of JavaScript whitespace is blank"),
        pytest.param('{"a":1}\u2028', ["invalid-json:10"], id="U+2028 is not JSON whitespace"),
        pytest.param(
            '{"c":"\\ud800z","esc":"\\\\ud800"}',
            ['{"c":"\\ud800z","esc":"\\\\ud800"}'],
            id="a lone surrogate escape is kept, as the reference keeps it",
        ),
    ],
)
def test_reads_edge_case_lines_as_the_reference_does(line: str, expected: list[str]) -> None:
    assert values(frames_of([(line + "\n").encode()])) == expected


def test_a_hostile_line_cannot_put_a_raw_surrogate_on_the_wire() -> None:
    frames = frames_of([b'{"c":"\\udfff"}\n'])
    assert frames[0].ok
    line = encode_line(frames[0].value)
    assert line == '{"c":"\\udfff"}\n'
    line.encode("utf-8")  # strict: would raise on a raw surrogate


@pytest.mark.parametrize("hostile", [b"[" * 100_000, b'{"a":' * 100_000], ids=["arrays", "objects"])
def test_refuses_hostile_nesting_as_invalid_json_without_crashing(hostile: bytes) -> None:
    assert values(frames_of([hostile + b"\n"])) == [f"invalid-json:{len(hostile)}"]


def test_round_trips_a_frame_through_the_framer() -> None:
    line = encode_line({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert line == '{"jsonrpc":"2.0","id":1,"method":"initialize"}\n'
    assert values(frames_of([line.encode()])) == ['{"jsonrpc":"2.0","id":1,"method":"initialize"}']


def test_frames_identically_however_the_stream_is_chunked() -> None:
    sample = "a\u00e9\u6f22\U0001f600" * 125
    lines = [{"a": 1}, {"text": sample}, {"b": [1, 2, 3]}, {"text": sample[:37]}]
    stream = "".join(encode_line(v) for v in lines).encode()
    expected = [json_codec.encode(v) for v in lines]
    for size in (1, 2, 3, 7, 64, 1000, len(stream)):
        framer = NdjsonFramer()
        frames: list[Frame] = []
        for offset in range(0, len(stream), size):
            frames.extend(framer.push(stream[offset : offset + size]))
        frames.extend(framer.end())
        assert values(frames) == expected, size
