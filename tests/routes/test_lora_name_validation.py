"""An adapter name that cannot become a model route is refused at the boundary."""

import pytest

from gpustack.api.exceptions import BadRequestException
from gpustack.routes.models import normalize_lora_list, validate_lora_route_names
from gpustack.schemas.models import ModelCreate


def _entry(lora_name: str) -> dict:
    return {"lora_name": lora_name, "source": "local_path", "local_path": "/data/lora"}


def _model(name: str, lora_names: list, **kwargs) -> ModelCreate:
    return ModelCreate(
        name=name,
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        backend=kwargs.pop("backend", "vLLM"),
        backend_version="1.0.0",
        lora_list=[_entry(lora_name) for lora_name in lora_names],
        **kwargs,
    )


@pytest.mark.parametrize("lora_name", ["a=b", "a b", "a,b"])
def test_a_name_the_route_schema_cannot_hold_is_refused(lora_name):
    model = _model("qwen3", [lora_name], enable_model_route=True)
    normalize_lora_list(model)

    with pytest.raises(BadRequestException) as exc_info:
        validate_lora_route_names(model)

    assert "cannot be used as a model route" in exc_info.value.message


def test_the_same_name_is_accepted_without_a_model_route():
    # No route is created, so nothing has to hold the name.
    model = _model("qwen3", ["a=b"], enable_model_route=False)
    normalize_lora_list(model)

    validate_lora_route_names(model)


def test_an_ordinary_name_is_accepted_with_a_model_route():
    model = _model("qwen3", ["adapter1"], enable_model_route=True)
    normalize_lora_list(model)

    validate_lora_route_names(model)


def test_stopping_an_existing_deployment_is_not_refused():
    # A stricter name rule must not prevent releasing an allocation.
    model = _model("qwen3", ["a=b"], enable_model_route=True)
    normalize_lora_list(model)

    validate_lora_route_names(model, stopping_only=True)


# ── Through the route ──────────────────────────────────────────


def _route_harness(monkeypatch) -> None:
    from unittest.mock import AsyncMock

    from gpustack.routes import models as model_routes

    monkeypatch.setattr(
        model_routes, "load_model_backend_families", AsyncMock(return_value={})
    )
    monkeypatch.setattr(model_routes, "validate_gpu_ids", AsyncMock(return_value=None))


@pytest.mark.asyncio
async def test_the_route_refuses_it_with_a_model_route(monkeypatch):
    from gpustack.routes import models as model_routes

    _route_harness(monkeypatch)
    model = _model("qwen3", ["a=b"], enable_model_route=True)

    with pytest.raises(BadRequestException) as exc_info:
        await model_routes.validate_model_in(None, model, cluster_id=1)

    assert "cannot be used as a model route" in exc_info.value.message


@pytest.mark.asyncio
async def test_the_route_accepts_it_without_a_model_route(monkeypatch):
    from gpustack.routes import models as model_routes

    _route_harness(monkeypatch)
    model = _model("qwen3", ["a=b"], enable_model_route=False)

    await model_routes.validate_model_in(None, model, cluster_id=1)
