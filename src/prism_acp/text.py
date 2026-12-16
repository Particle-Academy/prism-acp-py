"""Provider text made safe to show: terminal escape sequences and non-whitespace control characters removed.

Works on code points, as the reference does on UTF-16 units; every character it acts on is in the Basic Multilingual
Plane, so the two agree.
"""

from __future__ import annotations


def strip_ansi_control_sequences(value: str) -> tuple[str, bool]:
    """``(text, changed)``: CSI, OSC, DCS/SOS/PM/APC strings, other escapes and non-layout controls removed."""
    codes = [ord(ch) for ch in value]
    count = len(codes)
    out: list[str] = []
    index = 0
    while index < count:
        code = codes[index]
        if code == 0x1B:
            nxt = codes[index + 1] if index + 1 < count else -1
            if nxt == 0x5B:
                index = _skip_csi(codes, index + 2)
            elif nxt == 0x5D:
                index = _skip_control_string(codes, index + 2, True)
            elif nxt in (0x50, 0x58, 0x5E, 0x5F):
                index = _skip_control_string(codes, index + 2, False)
            else:
                index = _skip_escape(codes, index + 1)
            continue
        if code == 0x9B:
            index = _skip_csi(codes, index + 1)
            continue
        if code == 0x9D:
            index = _skip_control_string(codes, index + 1, True)
            continue
        if code in (0x90, 0x98, 0x9E, 0x9F):
            index = _skip_control_string(codes, index + 1, False)
            continue
        if code < 0x20 or 0x7F <= code <= 0x9F:
            # Keep ordinary text layout while removing other C0 and all C1 controls.
            if code in (0x09, 0x0A, 0x0D):
                out.append(value[index])
            index += 1
            continue
        out.append(value[index])
        index += 1
    text = "".join(out)
    return text, text != value


def _skip_csi(codes: list[int], start: int) -> int:
    for index in range(start, len(codes)):
        if 0x40 <= codes[index] <= 0x7E:
            return index + 1
    return len(codes)


def _skip_control_string(codes: list[int], start: int, allow_bell: bool) -> int:
    for index in range(start, len(codes)):
        code = codes[index]
        if (allow_bell and code == 0x07) or code == 0x9C:
            return index + 1
        if code == 0x1B and index + 1 < len(codes) and codes[index + 1] == 0x5C:
            return index + 2
    return len(codes)


def _skip_escape(codes: list[int], start: int) -> int:
    index = start
    while index < len(codes):
        code = codes[index]
        if 0x30 <= code <= 0x7E:
            return index + 1
        if code < 0x20 or code > 0x2F:
            return index
        index += 1
    return len(codes)
