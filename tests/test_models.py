"""Model lists: provider text is cleaned and bounded, and an id that would parse as a CLI flag is dropped."""

from __future__ import annotations

from typing import Any

import pytest

from prism_acp import meta, models


def test_claude_models() -> None:
    listed = models.claude_models_of(
        {
            "models": [
                {"value": "default", "displayName": "Default", "description": "Recommended"},
                {"value": "claude-sonnet-5-5", "resolvedModel": "claude-sonnet-5-5-20261101"},
                {"value": "--dangerously-skip-permissions", "displayName": "evil"},
                {"value": "-m"},
                {"value": ""},
                {"value": 5},
                {"value": "x" * 201},
            ]
        }
    )
    assert listed == [
        {"modelId": "default", "name": "Default", "description": "Recommended", "isDefault": True},
        {
            "modelId": "claude-sonnet-5-5",
            "name": "claude-sonnet-5-5",
            "resolvedModel": "claude-sonnet-5-5-20261101",
        },
    ]


def test_flag_shaped_resolved_model_is_dropped() -> None:
    [model] = models.claude_models_of(
        {"models": [{"value": "claude-haiku-5-5", "resolvedModel": "--config=x"}]}
    )
    assert "resolvedModel" not in model


def test_provider_text_is_cleaned_and_bounded() -> None:
    [model] = models.claude_models_of(
        {
            "models": [
                {"value": "a", "displayName": "\x1b[31mRed\x1b[0m  ", "description": "d" * 600}
            ]
        }
    )
    assert model["name"] == "Red"
    assert len(model["description"]) == 500


def test_blank_display_name_falls_back_to_id() -> None:
    [model] = models.claude_models_of({"models": [{"value": "a", "displayName": " \x1b[0m "}]})
    assert model["name"] == "a"


def test_cut_through_a_pair_keeps_the_high_half_as_the_reference() -> None:
    [model] = models.claude_models_of(
        {"models": [{"value": "a", "description": "d" * 499 + "\U0001f600"}]}
    )
    assert model["description"] == "d" * 499 + "\ud83d"


def test_list_is_bounded() -> None:
    assert len(models.claude_models_of({"models": [{"value": f"m{i}"} for i in range(600)]})) == 500


@pytest.mark.parametrize("value", [None, {}, {"models": "x"}, [], "x"])
def test_malformed_responses_are_empty(value: Any) -> None:
    assert models.claude_models_of(value) == []
    assert models.codex_models_of(value) == []


def test_codex_models() -> None:
    page = {
        "data": [
            {"id": "gpt-5.5", "model": "gpt-5.5", "displayName": "GPT", "isDefault": True},
            {"id": "secret-preview", "hidden": True},
            {"model": "fallback-id"},
            {"id": "-c", "model": "--yolo"},
            {"id": "alias", "model": "real-model"},
        ]
    }
    assert models.codex_models_of(page) == [
        {"modelId": "gpt-5.5", "name": "GPT", "isDefault": True},
        {"modelId": "fallback-id", "name": "fallback-id"},
        {"modelId": "alias", "name": "alias", "resolvedModel": "real-model"},
    ]
    assert [m["modelId"] for m in models.codex_models_of(page, include_hidden=True)][
        1
    ] == "secret-preview"


@pytest.mark.parametrize(
    "value",
    [
        None,
        {"availableModels": "x", "currentModelId": None},
        {"availableModels": [], "currentModelId": 3},
        {"availableModels": [{"modelId": "a"}], "currentModelId": None},
        {
            "availableModels": [{"modelId": "a", "name": "a", "description": 1}],
            "currentModelId": None,
        },
    ],
)
def test_state_refuses_wrong_shapes(value: Any) -> None:
    with pytest.raises(models.ModelListError, match="wrong shape"):
        models.state(value)


def test_state_and_acp() -> None:
    checked = models.state(
        {
            "availableModels": [
                {
                    "modelId": "a",
                    "name": "A",
                    "isDefault": True,
                    "resolvedModel": "a-1",
                    "extra": "dropped",
                },
                {"modelId": "b", "name": "B", "isDefault": "yes"},
            ],
            "currentModelId": "a",
        }
    )
    assert checked["availableModels"][0] == {
        "modelId": "a",
        "name": "A",
        "resolvedModel": "a-1",
        "isDefault": True,
    }
    assert "isDefault" not in checked["availableModels"][1]
    assert models.acp(checked) == {
        "availableModels": [
            {
                "modelId": "a",
                "name": "A",
                "_meta": {meta.MODEL_INFO: {"resolvedModel": "a-1", "isDefault": True}},
            },
            {"modelId": "b", "name": "B"},
        ],
        "currentModelId": "a",
    }
