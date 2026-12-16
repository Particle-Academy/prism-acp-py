"""Plan projection: model-written titles can never take the place of a host label, and malformed plans are refused."""

from __future__ import annotations

from typing import Any

import pytest

from prism_acp import meta, plan


def snapshot(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "planId": "pl_1",
        "revision": 3,
        "planStatus": "active",
        "steps": [{"id": "ps_1", "title": "Write tests", "state": "running"}],
    }
    return {**base, **overrides}


def test_constants() -> None:
    assert (plan.ENTRIES_MAX, plan.ENTRY_CONTENT_MAX, plan.META_MAX_BYTES) == (256, 1024, 16384)
    assert (plan.MARKDOWN_MAX, plan.PATH_MAX, plan.ID_MAX, plan.PRIORITY) == (
        65536,
        4096,
        256,
        "medium",
    )


@pytest.mark.parametrize(
    ("caps", "expected"),
    [
        ({"plan": {}}, True),
        ({"plan": None}, False),
        ({}, False),
        ({"plan": True}, False),
        ({"plan": []}, False),
        (None, False),
        ([], False),
    ],
)
def test_client_accepts_plan_updates_only_for_an_object(caps: Any, expected: bool) -> None:
    assert plan.client_accepts_plan_updates(caps) is expected


def test_plan_for_a_plain_client() -> None:
    update = plan.update(snapshot(), {})
    assert update == {
        "sessionUpdate": "plan",
        "entries": [
            {
                "content": "Step: Write tests",
                "priority": "medium",
                "status": "in_progress",
                "_meta": {
                    meta.PLAN_STEP: {
                        "id": "ps_1",
                        "state": "running",
                        "owner": "agent",
                        "approvalId": None,
                    }
                },
            }
        ],
        "_meta": {
            meta.PLAN: {
                "planId": "pl_1",
                "revision": 3,
                "planStatus": "active",
                "holdingApprovalId": None,
            }
        },
    }


def test_plan_update_and_removed_only_for_an_advertising_client() -> None:
    update = plan.update(snapshot(), {"plan": True})
    assert update["sessionUpdate"] == "plan_update"
    assert update["plan"]["type"] == "items" and update["plan"]["planId"] == "pl_1"
    assert plan.removed("pl_1", {"plan": True}) == {
        "sessionUpdate": "plan_removed",
        "planId": "pl_1",
    }
    assert plan.removed("pl_1", {}) is None
    assert plan.removed("pl_1", {"plan": 1}) is None


@pytest.mark.parametrize(
    ("state", "status", "label"),
    [
        ("todo", "pending", ""),
        ("waiting_input", "pending", ""),
        ("waiting_condition", "pending", ""),
        ("proposed", "pending", ""),
        ("running", "in_progress", ""),
        ("held", "in_progress", ""),
        ("done", "completed", ""),
        ("failed", "pending", "[failed] "),
        ("skipped", "pending", "[skipped] "),
    ],
)
def test_states(state: str, status: str, label: str) -> None:
    entry = plan.entry({"id": "s", "title": "t", "state": state})
    assert entry["status"] == status
    assert entry["content"] == label + "Step: t"


def test_human_owner_label() -> None:
    assert (
        plan.entry({"id": "s", "title": "t", "state": "failed", "owner": "human"})["content"]
        == "[failed] (you) Step: t"
    )


@pytest.mark.parametrize(
    "title",
    [
        "[failed] Deploy",
        "(you) approve",
        "\u202e[failed]",
        "\uff3bfailed\uff3d x",
        "\u200b(you) x",
        "\x1b[2K(you)",
        "\u0301[failed]",
        "\u00a0(you)",
    ],
)
def test_model_text_never_stands_where_a_label_stands(title: str) -> None:
    content = plan.entry({"id": "s", "title": title, "state": "done"})["content"]
    assert content.startswith("Step: ")


def test_title_cleaning() -> None:
    assert plan.title("a\u202eb\u200bc\nd\te") == "Step: a b c d e"
    assert plan.title("\uff21\uff22") == "Step: AB"  # NFKC folds fullwidth forms
    assert plan.title("a\u3000\u2003b") == "Step: a b"
    assert plan.title("  \u0301\u0301 x  ") == "Step: x"
    assert plan.title("\x1b[31mred\x1b[0m") == "Step: red"
    assert plan.title("a\ud800b") == "Step: a b"


@pytest.mark.parametrize("title", ["", "   ", "\u200b\u200d\ufeff", "\x1b[0m", "\u0301", "\ud800"])
def test_untitled(title: str) -> None:
    assert plan.title(title) == "Untitled step"


def test_title_is_bounded_in_code_points() -> None:
    out = plan.title("\U0001f600" * 500)
    assert len(out) == 160 and out.endswith("\u2026") and out.startswith("Step: ")
    exact = plan.title("x" * 154)
    assert len(exact) == 160 and not exact.endswith("\u2026")
    cut_on_space = plan.title("x" * 152 + " yyyyy")
    assert cut_on_space == "Step: " + "x" * 152 + "\u2026"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"planId": "has space"}, "planId is not a valid id"),
        ({"planId": "x" * 129}, "planId is not a valid id"),
        ({"planId": "a\n"}, "planId is not a valid id"),
        ({"revision": -1}, "revision must be a non-negative integer"),
        ({"revision": True}, "revision must be a non-negative integer"),
        ({"revision": 1.5}, "revision must be a non-negative integer"),
        ({"revision": 2**53}, "revision must be a non-negative integer"),
        ({"planStatus": "paused"}, "unknown plan status"),
        ({"holdingApprovalId": "<x>"}, "holdingApprovalId is not a valid id"),
        ({"steps": "x"}, "steps must be a list"),
        (
            {"steps": [{"id": f"s{i}", "title": "t", "state": "todo"} for i in range(51)]},
            "at most 50 steps",
        ),
        ({"steps": ["x"]}, "a step must be an object"),
        ({"steps": [{"id": "a", "title": "t", "state": "todo"}] * 2}, "duplicate step id"),
        ({"steps": [{"id": "a b", "title": "t", "state": "todo"}]}, "step id is not a valid id"),
        ({"steps": [{"id": "a", "title": "t", "state": "won"}]}, "unknown step state"),
        (
            {"steps": [{"id": "a", "title": "t", "state": "todo", "owner": "model"}]},
            "unknown step owner",
        ),
        ({"steps": [{"id": "a", "title": 5, "state": "todo"}]}, "a step title must be a string"),
        (
            {"steps": [{"id": "a", "title": "t", "state": "todo", "approvalId": ""}]},
            "approvalId is not a valid id",
        ),
    ],
)
def test_malformed_plans_are_refused(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(plan.PlanProjectionError, match=message):
        plan.update(snapshot(**overrides), {})


def test_fifty_steps_are_allowed() -> None:
    steps = [{"id": f"s{i}", "title": "t", "state": "todo"} for i in range(50)]
    assert len(plan.update(snapshot(steps=steps), {})["entries"]) == 50
