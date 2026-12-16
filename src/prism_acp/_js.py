"""The few JavaScript semantics the reference's output depends on.

Text built here must read byte for byte as it does in prism-acp-ts: a string's length (UTF-16 code units, not code
points), a number's spelling, an ISO date, ``String#trim`` and ``Math.round``. A JSON object is a ``dict`` and a JSON
array a ``list`` throughout this package, the shapes :mod:`prism_acp.json_codec` produces. ``bool`` is never a number
here, although Python says ``isinstance(True, int)``.
"""

from __future__ import annotations

import datetime
import math
import re
from typing import Any, TypeGuard

#: The largest integer JavaScript represents exactly (``Number.MAX_SAFE_INTEGER``).
MAX_SAFE_INTEGER = 9007199254740991

#: JavaScript's whitespace (``String#trim``): ASCII, no-break spaces, U+2028/9 and the BOM.
WHITESPACE = "\t\n\x0b\x0c\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"

_REPR = re.compile(r"^([0-9]+)(?:\.([0-9]+))?(?:e([+-]?[0-9]+))?$")


def is_object(value: object) -> TypeGuard[dict[str, Any]]:
    """A JSON object: a ``dict``, never a list."""
    return isinstance(value, dict)


def is_number(value: object) -> TypeGuard[int | float]:
    """A number in the JSON sense: an int or a float, finite or not, and never a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def get(obj: object, key: str) -> Any:
    """A property of a JSON object, or None when the value is not an object or lacks it (JS's ``undefined``)."""
    return obj.get(key) if isinstance(obj, dict) else None


def has(obj: object, key: str) -> bool:
    """Whether a JSON object HAS the property, null or not."""
    return isinstance(obj, dict) and key in obj


def string(obj: object, key: str) -> str | None:
    """``typeof x.key === 'string' ? x.key : undefined``."""
    value = get(obj, key)
    return value if isinstance(value, str) else None


def number(obj: object, key: str) -> int | float | None:
    """``typeof x.key === 'number' ? x.key : undefined``."""
    value = get(obj, key)
    return value if is_number(value) else None


def finite(value: object, minimum: float) -> TypeGuard[int | float]:
    """A finite number at or above ``minimum``."""
    return is_number(value) and math.isfinite(value) and value >= minimum


def is_safe_integer(value: object) -> TypeGuard[int | float]:
    """``Number.isSafeInteger``: a whole number within +/-(2^53 - 1). A float such as 60.0 qualifies."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return abs(value) <= MAX_SAFE_INTEGER
    return (
        isinstance(value, float)
        and math.isfinite(value)
        and value.is_integer()
        and abs(value) <= MAX_SAFE_INTEGER
    )


def length(value: str) -> int:
    """``string.length``: UTF-16 code units."""
    return len(value) + sum(1 for ch in value if ord(ch) > 0xFFFF)


def trim(value: str) -> str:
    """``String#trim``, which removes JavaScript's whitespace, not Python's."""
    return value.strip(WHITESPACE)


def slice_units(value: str, units: int) -> str:
    """``string.slice(0, units)``: the first ``units`` UTF-16 code units.

    A character the cut would split in two is cut as JavaScript cuts it: its high surrogate is kept, alone. That lone
    surrogate is written as the escape ``\\udXXX`` by :func:`prism_acp.json_codec.encode`, exactly as
    ``JSON.stringify`` writes it.
    """
    if units <= 0:
        return ""
    out: list[str] = []
    count = 0
    for ch in value:
        code = ord(ch)
        width = 2 if code > 0xFFFF else 1
        if count + width > units:
            if width == 2 and count + 1 == units:
                out.append(chr(0xD800 + ((code - 0x10000) >> 10)))
            break
        out.append(ch)
        count += width
        if count == units:
            break
    return "".join(out)


def js_round(value: float) -> int | float:
    """``Math.round``: the nearest integer, a half rounding toward +infinity."""
    if isinstance(value, int) or not math.isfinite(value):
        return value
    floor = math.floor(value)
    rounded = floor + 1 if value - floor >= 0.5 else floor
    return int(rounded) if abs(rounded) <= MAX_SAFE_INTEGER else float(rounded)


def number_to_string(value: float) -> str:
    """``String(number)``: JavaScript's shortest round-trip spelling, an exponent only outside 1e-7 <= |n| < 1e21."""
    if isinstance(value, bool):
        raise TypeError("a bool is not a number")
    if isinstance(value, int):
        return str(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    # repr gives the shortest digits that round-trip, as JavaScript's algorithm does; only the layout differs.
    match = _REPR.match(repr(abs(value)))
    if match is None:  # pragma: no cover - repr of a finite float always matches
        raise ValueError("unexpected float representation")
    whole, fraction, exponent_text = match.group(1), match.group(2) or "", match.group(3)
    exponent = int(exponent_text) if exponent_text is not None else 0
    joined = whole + fraction
    stripped = joined.lstrip("0")
    leading = len(joined) - len(stripped)
    digits = stripped.rstrip("0")
    k = len(digits)
    n = len(whole) + exponent - leading
    if k <= n <= 21:
        return sign + digits + "0" * (n - k)
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * (-n) + digits
    e = n - 1
    mantissa = digits if k == 1 else digits[0] + "." + digits[1:]
    return sign + mantissa + "e" + ("+" if e >= 0 else "-") + str(abs(e))


def locale_en(value: float) -> str:
    """``Number#toLocaleString('en-US')``: grouped thousands, at most three fraction digits."""
    if isinstance(value, int):
        return f"{value:,}"
    if not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("\u221e" if value > 0 else "-\u221e")
    negative = value < 0 or (value == 0 and math.copysign(1.0, value) < 0)
    text = f"{abs(value):,.3f}".rstrip("0").rstrip(".")
    return ("-" if negative else "") + text


def iso_string(ms: float) -> str:
    """``Date#toISOString`` for epoch milliseconds; a time outside +/-8.64e15 ms is refused, as JavaScript refuses it."""
    if not math.isfinite(ms) or abs(ms) > 8.64e15:
        raise ValueError("Invalid time value")
    whole = math.ceil(ms) if ms < 0 else math.floor(ms)
    seconds, millis = divmod(int(whole), 1000)
    epoch = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
    days, rest = divmod(seconds, 86400)
    # datetime cannot hold years outside 1..9999, so the date is computed from a proleptic ordinal.
    ordinal = epoch.toordinal() + days
    if 1 <= ordinal <= datetime.date.max.toordinal():
        date = datetime.date.fromordinal(ordinal)
        year, month, day = date.year, date.month, date.day
    else:
        year, month, day = _civil_from_days(days)
    hour, rest = divmod(rest, 3600)
    minute, second = divmod(rest, 60)
    year_text = (
        f"{year:04d}" if 0 <= year <= 9999 else ("-" if year < 0 else "+") + f"{abs(year):06d}"
    )
    return f"{year_text}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{second:02d}.{millis:03d}Z"


def _civil_from_days(days: int) -> tuple[int, int, int]:
    """Howard Hinnant's days-to-civil algorithm, for years datetime cannot hold."""
    z = days + 719468
    era = (z if z >= 0 else z - 146096) // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + 3 if mp < 10 else mp - 9
    return (y + 1 if m <= 2 else y), m, d


def describe(value: object, absent: bool = False) -> str:
    """Describe a value WITHOUT quoting it: a string by its type and length only (it may be a prompt or a key)."""
    if absent:
        return "undefined"
    if value is None:
        return "null"
    if isinstance(value, str):
        return f"string({length(value)})"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return number_to_string(value)
    if isinstance(value, list):
        return f"array({len(value)})"
    return "object"
