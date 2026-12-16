"""THE MODELS A PROVIDER ACTUALLY OFFERS, for the account that is signed in. Ported from prism-acp-ts ``src/models.ts``.

- Claude: the control ``initialize`` request's ``models`` (``value``, ``resolvedModel``, ``displayName``,
  ``description``).
- Codex: the app-server's paged ``model/list``.

A model is ``{"modelId", "name", "description"?, "resolvedModel"?, "isDefault"?}``; the session state is
``{"availableModels": [model], "currentModelId": str | None}``, ACP's (unstable) session model state. Provider text
is cut at 500 UTF-16 units, as in the reference (a cut through a surrogate pair keeps its high half, as there).
"""

from __future__ import annotations

from typing import Any

from . import _js, meta
from .text import strip_ansi_control_sequences

_MAX_MODELS = 500
_MAX_TEXT = 500


class ModelListError(RuntimeError):
    """A provider would not say which models it offers. The message names no path."""


def claude_models_of(initialize_response: Any) -> list[dict[str, Any]]:
    """The models in Claude's ``initialize`` response. Entries without a usable id are left out, not guessed at."""
    models = _js.get(initialize_response, "models")
    if not isinstance(models, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in models[:_MAX_MODELS]:
        model_id = _model_id(_js.get(entry, "value"))
        if model_id is None:
            continue
        model: dict[str, Any] = {
            "modelId": model_id,
            "name": _text(_js.get(entry, "displayName")) or model_id,
        }
        description = _text(_js.get(entry, "description"))
        if description is not None:
            model["description"] = description
        resolved = _model_id(_js.get(entry, "resolvedModel"))
        if resolved is not None:
            model["resolvedModel"] = resolved
        if model_id == "default":
            model["isDefault"] = True
        out.append(model)
    return out


def codex_models_of(page: Any, include_hidden: bool = False) -> list[dict[str, Any]]:
    """The models in one page of Codex's ``model/list`` (``data``). Hidden ones are left out unless asked for."""
    data = _js.get(page, "data")
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in data[:_MAX_MODELS]:
        if _js.get(entry, "hidden") is True and not include_hidden:
            continue
        model_id = _model_id(_js.get(entry, "id"))
        if model_id is None:
            model_id = _model_id(_js.get(entry, "model"))
        if model_id is None:
            continue
        model: dict[str, Any] = {
            "modelId": model_id,
            "name": _text(_js.get(entry, "displayName")) or model_id,
        }
        description = _text(_js.get(entry, "description"))
        if description is not None:
            model["description"] = description
        resolved = _model_id(_js.get(entry, "model"))
        if resolved is not None and resolved != model_id:
            model["resolvedModel"] = resolved
        if _js.get(entry, "isDefault") is True:
            model["isDefault"] = True
        out.append(model)
    return out


def state(value: Any) -> dict[str, Any]:
    """A model state, checked: what a driver delivered is only trusted once it has this shape. Raises
    ModelListError otherwise, so a malformed list is reported as no list rather than passed on."""
    wrong = "the agent reported a model list of the wrong shape"
    available = value.get("availableModels") if isinstance(value, dict) else None
    current = value.get("currentModelId") if isinstance(value, dict) else None
    if not isinstance(available, list) or (current is not None and not isinstance(current, str)):
        raise ModelListError(wrong)
    models: list[dict[str, Any]] = []
    for model in available:
        if (
            not isinstance(model, dict)
            or not isinstance(model.get("modelId"), str)
            or not isinstance(model.get("name"), str)
        ):
            raise ModelListError(wrong)
        checked: dict[str, Any] = {"modelId": model["modelId"], "name": model["name"]}
        for field in ("description", "resolvedModel"):
            if model.get(field) is not None:
                if not isinstance(model[field], str):
                    raise ModelListError(wrong)
                checked[field] = model[field]
        if model.get("isDefault") is True:
            checked["isDefault"] = True
        models.append(checked)
    return {"availableModels": models, "currentModelId": current}


def acp(model_state: dict[str, Any]) -> dict[str, Any]:
    """The driver's model state in ACP's shape: what ACP's model info has no field for rides in ``_meta``."""
    models: list[dict[str, Any]] = []
    for model in model_state["availableModels"]:
        entry: dict[str, Any] = {"modelId": model["modelId"], "name": model["name"]}
        if model.get("description") is not None:
            entry["description"] = model["description"]
        extra: dict[str, Any] = {}
        if model.get("resolvedModel") is not None:
            extra["resolvedModel"] = model["resolvedModel"]
        if model.get("isDefault") is not None:
            extra["isDefault"] = model["isDefault"]
        if extra:
            entry["_meta"] = {meta.MODEL_INFO: extra}
        models.append(entry)
    return {"availableModels": models, "currentModelId": model_state["currentModelId"]}


def _text(value: Any) -> str | None:
    """Provider text is shown to a person: control sequences removed, trimmed, and bounded."""
    if not isinstance(value, str):
        return None
    clean = _js.trim(strip_ansi_control_sequences(value)[0])
    return None if clean == "" else _js.slice_units(clean, _MAX_TEXT)


def _model_id(value: Any) -> str | None:
    """A model id is also an argument the provider is handed back: it must pass the check a ``model`` option does."""
    if not isinstance(value, str) or _js.length(value) > 200:
        return None
    try:
        return meta.assert_model(value)
    except ValueError:
        return None
