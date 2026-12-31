"""An adapter name SGLang cannot read back is refused when the deployment is saved."""

import pytest

from gpustack.api.exceptions import BadRequestException
from gpustack.routes.models import normalize_lora_list, validate_sglang_lora_names
from gpustack.schemas.models import (
    BackendEnum,
    LoraListEntry,
    Model,
    ModelCreate,
    ModelUpdate,
)
from gpustack.validation.pd.common import effective_model_spec


def _entry(lora_name: str) -> LoraListEntry:
    return LoraListEntry(
        lora_name=lora_name, source="local_path", local_path="/data/lora"
    )


def _model(
    name: str, lora_names: list, backend: str = "SGLang", **kwargs
) -> ModelCreate:
    return ModelCreate(
        name=name,
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        backend=backend,
        backend_version="1.0.0",
        lora_list=[_entry(lora_name) for lora_name in lora_names],
        **kwargs,
    )


def test_sglang_refuses_a_lora_name_holding_the_entry_separator():
    model = _model("qwen3", ["a=b"])
    normalize_lora_list(model)

    with pytest.raises(BadRequestException) as exc_info:
        validate_sglang_lora_names(model, backend_family=BackendEnum.SGLANG)

    assert "must not contain '='" in exc_info.value.message


def test_sglang_refuses_the_separator_after_the_base_prefix():
    model = _model("qwen3", ["qwen3:a=b"])
    normalize_lora_list(model)

    with pytest.raises(BadRequestException) as exc_info:
        validate_sglang_lora_names(model, backend_family=BackendEnum.SGLANG)

    assert "must not contain '='" in exc_info.value.message


def test_sglang_keeps_an_ordinary_lora_name():
    model = _model("qwen3", ["adapter1"])
    normalize_lora_list(model)

    validate_sglang_lora_names(model, backend_family=BackendEnum.SGLANG)

    assert model.lora_list[0].lora_name == "qwen3:adapter1"


def test_another_backend_keeps_the_separator_in_a_lora_name():
    # Only SGLang splits --lora-paths entries on '='; the other backends hand
    # the adapters over as config entries, so the name is left alone.
    model = _model("qwen3", ["a=b"], backend="vLLM")
    normalize_lora_list(model)

    validate_sglang_lora_names(model, backend_family=BackendEnum.VLLM)

    assert model.lora_list[0].lora_name == "qwen3:a=b"


def test_a_stored_adapter_is_refused_when_the_update_omits_the_list():
    # Switching a vLLM deployment to SGLang sends no lora_list at all, so the
    # names have to be read from the merged deployment, not from the request.
    stored = Model(
        id=10,
        name="qwen3",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        backend="vLLM",
        replicas=1,
        lora_list=[_entry("qwen3:a=b")],
    )
    update = ModelUpdate.model_validate(
        {
            "name": "qwen3",
            "source": "huggingface",
            "huggingface_repo_id": "Qwen/Qwen3-0.6B",
            "backend": "SGLang",
        }
    )

    effective = effective_model_spec(update, stored)

    with pytest.raises(BadRequestException) as exc_info:
        validate_sglang_lora_names(effective, backend_family=BackendEnum.SGLANG)

    assert "must not contain '='" in exc_info.value.message


def test_a_deployment_that_sets_its_own_lora_paths_is_left_alone():
    # GPUStack renders no --lora-paths entry of its own here, so the name
    # never reaches the engine as a '<name>=<path>' entry.
    model = _model(
        "qwen3",
        ["a=b"],
        backend_parameters=['--lora-paths={"lora_name":"a=b","lora_path":"/data"}'],
    )
    normalize_lora_list(model)

    validate_sglang_lora_names(model, backend_family=BackendEnum.SGLANG)


def test_stopping_an_existing_deployment_is_not_refused():
    # A stricter engine policy must not prevent releasing an allocation.
    model = _model("qwen3", ["a=b"])
    normalize_lora_list(model)

    validate_sglang_lora_names(
        model, backend_family=BackendEnum.SGLANG, stopping_only=True
    )


# ── Through the route ──────────────────────────────────────────
# The call site is what decides when the check runs, so these go through
# validate_model_in rather than the helpers.


def _stored(backend: str, lora_names: list, replicas: int = 1) -> Model:
    return Model(
        id=10,
        name="qwen3",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        backend=backend,
        replicas=replicas,
        lora_list=[_entry(lora_name) for lora_name in lora_names],
    )


def _route_harness(monkeypatch) -> None:
    from unittest.mock import AsyncMock

    from gpustack.routes import models as model_routes

    monkeypatch.setattr(
        model_routes, "load_model_backend_families", AsyncMock(return_value={})
    )
    monkeypatch.setattr(model_routes, "validate_gpu_ids", AsyncMock(return_value=None))


@pytest.mark.asyncio
async def test_a_stop_only_put_on_a_stored_adapter_is_accepted(monkeypatch):
    from gpustack.routes import models as model_routes

    _route_harness(monkeypatch)
    stored = _stored("SGLang", ["qwen3:a=b"])
    stop_update = ModelUpdate.model_validate(
        {
            "name": "qwen3",
            "source": "huggingface",
            "huggingface_repo_id": "Qwen/Qwen3-0.6B",
            "backend": "SGLang",
            "lora_list": [
                {"lora_name": "a=b", "source": "local_path", "local_path": "/data/lora"}
            ],
            "replicas": 0,
        }
    )

    await model_routes.validate_model_in(None, stop_update, cluster_id=1, stored=stored)


@pytest.mark.asyncio
async def test_switching_to_sglang_without_a_lora_list_is_rejected(monkeypatch):
    from gpustack.routes import models as model_routes

    _route_harness(monkeypatch)
    stored = _stored("vLLM", ["qwen3:a=b"])
    switch = ModelUpdate.model_validate(
        {
            "name": "qwen3",
            "source": "huggingface",
            "huggingface_repo_id": "Qwen/Qwen3-0.6B",
            "backend": "SGLang",
        }
    )

    with pytest.raises(BadRequestException) as exc_info:
        await model_routes.validate_model_in(None, switch, cluster_id=1, stored=stored)

    assert "must not contain '='" in exc_info.value.message


@pytest.mark.asyncio
async def test_a_deployment_that_sets_its_own_lora_paths_is_accepted(monkeypatch):
    from gpustack.routes import models as model_routes

    _route_harness(monkeypatch)
    model = _model(
        "qwen3",
        ["a=b"],
        backend_parameters=['--lora-paths={"lora_name":"a=b","lora_path":"/data"}'],
    )

    await model_routes.validate_model_in(None, model, cluster_id=1)


@pytest.mark.asyncio
async def test_a_run_command_that_sets_its_own_lora_paths_is_accepted(monkeypatch):
    from gpustack.routes import models as model_routes

    _route_harness(monkeypatch)
    model = _model(
        "qwen3",
        ["a=b"],
        run_command=(
            "python3 -m sglang.launch_server --lora-paths "
            "'{\"lora_name\":\"a=b\",\"lora_path\":\"/data/lora\"}'"
        ),
    )

    await model_routes.validate_model_in(None, model, cluster_id=1)


def test_an_image_model_is_left_alone():
    # It launches through _build_command_args_for_diffusion, which emits no
    # --lora-paths, so no entry reaches the engine.
    model = _model("qwen3", ["a=b"], categories=["image"])
    normalize_lora_list(model)

    validate_sglang_lora_names(model, backend_family=BackendEnum.SGLANG)


@pytest.mark.asyncio
async def test_an_image_model_through_the_route_is_accepted(monkeypatch):
    from gpustack.routes import models as model_routes

    _route_harness(monkeypatch)
    model = _model("qwen3", ["a=b"], categories=["image"])

    await model_routes.validate_model_in(None, model, cluster_id=1)
