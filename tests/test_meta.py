"""``_meta`` keys and model ids. Ported from the PHP port's MetaTest and prism-acp-ts test/meta.test.ts."""

from __future__ import annotations

import pytest

from prism_acp import meta


def test_namespaces_a_bare_name() -> None:
    assert meta.key("model") == "particle.academy/model"


@pytest.mark.parametrize("name", ["", "a/b", "traceparent", "tracestate", "baggage"])
def test_refuses_an_empty_name_a_slash_and_acps_reserved_trace_keys(name: str) -> None:
    with pytest.raises(ValueError):
        meta.key(name)


def test_merges_into_existing_meta_rather_than_replacing_it() -> None:
    update = {"sessionUpdate": "notice", "_meta": {"a": 1}}
    merged = meta.with_meta(update, {"b": 2})
    assert merged == {"sessionUpdate": "notice", "_meta": {"a": 1, "b": 2}}
    # The input is not changed.
    assert update == {"sessionUpdate": "notice", "_meta": {"a": 1}}


def test_replaces_a_meta_that_is_not_an_object() -> None:
    assert meta.with_meta({"_meta": "x"}, {"b": 2}) == {"_meta": {"b": 2}}


def test_every_key_constant_is_namespaced() -> None:
    names = [n for n in dir(meta) if n.isupper() and n not in ("NS", "RESERVED")]
    assert names
    for name in names:
        assert getattr(meta, name).startswith(meta.NS + "/"), name


def test_passes_an_ordinary_model_name_through() -> None:
    assert meta.assert_model("claude-sonnet-5-5") == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    "model", ["", "   ", "\u00a0\ufeff", "-x", "--dangerously-skip-permissions"]
)
def test_refuses_an_empty_or_flag_shaped_model(model: str) -> None:
    with pytest.raises(ValueError, match="refusing model"):
        meta.assert_model(model)
