from __future__ import annotations

import re
from pathlib import Path

import prism_acp


def test_the_version_constant_matches_the_declared_version() -> None:
    # tomllib is 3.11+, and the floor is 3.10: the one line is read directly.
    text = Path(__file__).parents[1].joinpath("pyproject.toml").read_text(encoding="utf-8")
    declared = re.search(r'^version = "([^"]+)"$', text, re.MULTILINE)
    assert declared is not None
    assert prism_acp.VERSION == declared.group(1)
