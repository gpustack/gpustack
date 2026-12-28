import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.scheduler import evaluator
from gpustack.schemas.catalog_source import (
    KIND_MODEL_SET,
    CatalogModelEntry,
    build_catalog_entries,
    normalize_catalog_yaml,
)
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.source import SourceContent, SourceTypeEnum
from gpustack.schemas.workers import GPUDeviceStatus
from gpustack.server import catalog
from gpustack.utils.command import find_parameter
from gpustack.utils.compat_importlib import pkg_resources


@pytest.fixture(
    scope="module", params=["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def catalog_entries(request):
    path = pkg_resources.files("gpustack.assets").joinpath(request.param)
    content = normalize_catalog_yaml(catalog.read_builtin_catalog_text(str(path)))
    entries = [
        CatalogModelEntry(
            kind=entry.kind,
            name=entry.name,
            payload=entry.payload,
            source_name="builtin",
            source_type=SourceTypeEnum.BUILTIN,
        )
        for entry in build_catalog_entries(
            [SourceContent("builtin", SourceTypeEnum.BUILTIN, content)]
        )
        if entry.kind == KIND_MODEL_SET
    ]
    # Synthetic recipes keep GPU selection coverage independent of catalog availability.
    source = (
        dict(source="huggingface", huggingface_repo_id="test/hardware-defaults")
        if request.param == "model-catalog.yaml"
        else dict(source="model_scope", model_scope_model_id="test/hardware-defaults")
    )
    entries.append(
        CatalogModelEntry(
            kind=KIND_MODEL_SET,
            name="hardware-defaults",
            source_name="builtin",
            source_type=SourceTypeEnum.BUILTIN,
            payload=dict(
                name="hardware-defaults",
                specs=[
                    dict(
                        **source,
                        backend="vLLM",
                        gpu_filters=dict(vendor="nvidia", compute_capability=cc),
                        backend_parameters=[
                            f"--kv-cache-dtype={dtype}",
                            '--attention-config={"indexer_kv_dtype":"fp8"}',
                            *(["--moe-backend=marlin"] if dtype == "fp8" else []),
                        ],
                    )
                    for cc, dtype in [
                        (">=9.0,<13.0,!=10.*,!=11.*", "fp8"),
                        (">=10.0,<11.0", "nvfp4"),
                    ]
                ],
            ),
        )
    )
    return request.param, entries


@pytest.fixture
def packaged_catalog(catalog_entries, monkeypatch):
    filename, entries = catalog_entries
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=None)
    )
    # Evaluation may modify nested payloads; only parsing is shared across tests.
    monkeypatch.setattr(
        catalog, "_model_set_entries", AsyncMock(return_value=deepcopy(entries))
    )
    return filename


def make_model(catalog_file, name="hardware-defaults", **kwargs):
    if catalog_file == "model-catalog.yaml":
        org = "Nanbeige" if name.startswith("Nanbeige") else "test"
        source = dict(source="huggingface", huggingface_repo_id=f"{org}/{name}")
    else:
        org = "nanbeige" if name.startswith("Nanbeige") else "test"
        source = dict(source="model_scope", model_scope_model_id=f"{org}/{name}")
    return ModelSpec(**source, backend="vLLM", **kwargs)


def make_worker(name="hopper", vendor="nvidia", cc="9.0", arch_family=None):
    return SimpleNamespace(
        name=name,
        labels={"accelerator": name},
        status=SimpleNamespace(
            gpu_devices=[
                GPUDeviceStatus(
                    vendor=vendor,
                    compute_capability=cc,
                    arch_family=arch_family,
                    type="cann" if vendor == "ascend" else "cuda",
                    index=0,
                )
            ]
        ),
    )


@pytest.mark.asyncio
async def test_catalog_defaults_preserve_the_declared_environment(monkeypatch):
    catalog_env = {
        "GPUSTACK_SKIP_MODEL_EVALUATION": "1",
        "VLLM_LOGGING_LEVEL": "INFO",
    }
    model = make_model("model-catalog.yaml")
    catalog_spec = model.model_copy(update={"env": catalog_env})
    monkeypatch.setattr(
        evaluator,
        "get_catalog_spec_by_source_key",
        AsyncMock(return_value=catalog_spec),
    )

    assert await evaluator.set_default_spec(None, model, [])
    assert model.env == catalog_env
    assert model.env is not catalog_spec.env
    assert catalog_spec.env == catalog_env


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cc,cache_dtype",
    [
        ("9.0", "fp8"),
        ("10.0", "nvfp4"),
        ("10.3", "nvfp4"),
        ("12.0", "fp8"),
        ("12.1", "fp8"),
    ],
)
async def test_evaluation_uses_gpu_specific_defaults(
    packaged_catalog, monkeypatch, cc, cache_dtype
):
    model = make_model(packaged_catalog)
    # Stop after default selection, before metadata or resource evaluation.
    monkeypatch.setattr(evaluator, "set_gguf_model_file_path", AsyncMock())
    monkeypatch.setattr(
        evaluator, "evaluate_model_input", AsyncMock(return_value=(False, []))
    )
    result = await evaluator.evaluate_model(None, None, model, [make_worker(cc=cc)], [])
    assert result.default_spec is not None
    parameters = result.default_spec.backend_parameters
    assert find_parameter(parameters, ["kv-cache-dtype"]) == cache_dtype
    assert ("--moe-backend=marlin" in parameters) is (cache_dtype == "fp8")
    attention = json.loads(find_parameter(parameters, ["attention-config"]))
    assert attention["indexer_kv_dtype"] == "fp8"


@pytest.mark.asyncio
async def test_hopper_and_blackwell_rtx_share_default_recipe(packaged_catalog):
    model = make_model(packaged_catalog)
    workers = [make_worker(), make_worker("rtx-pro-6000", cc="12.0")]
    assert await evaluator.set_default_spec(None, model, workers)
    assert find_parameter(model.backend_parameters, ["kv-cache-dtype"]) == "fp8"
    assert "--moe-backend=marlin" in model.backend_parameters


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["vLLM", "SGLang"])
async def test_direct_h3_selection_carries_catalog_metadata(packaged_catalog, backend):
    source = (
        "huggingface" if packaged_catalog == "model-catalog.yaml" else "model_scope"
    )
    model = ModelSpec(
        name="user-alias",
        backend=backend,
        source=source,
        **(
            {"huggingface_repo_id": "MiniMaxAI/MiniMax-H3"}
            if source == "huggingface"
            else {"model_scope_model_id": "MiniMax/MiniMax-H3"}
        ),
        meta={"custom": "preserved"},
    )
    assert await evaluator.set_default_spec(None, model, [make_worker()])
    assert model.meta == {"custom": "preserved", "video": {"family": "minimax_h3"}}
    assert model.backend_parameters


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["gpu", "worker"])
async def test_manual_selection_narrows_default_hardware(packaged_catalog, selection):
    model = make_model(
        packaged_catalog,
        **(
            {"gpu_selector": {"gpu_ids": ["hopper:cuda:0"]}}
            if selection == "gpu"
            else {"worker_selector": {"accelerator": "hopper"}}
        ),
    )
    workers = [make_worker("blackwell", cc="10.0"), make_worker()]
    await evaluator.set_default_spec(None, model, workers)
    assert find_parameter(model.backend_parameters, ["kv-cache-dtype"]) == "fp8"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workers",
    [
        [],
        [make_worker(cc=None)],
        [make_worker(cc="8.0")],
        [make_worker(cc="11.0")],
        [make_worker(cc="13.0")],
        [make_worker(vendor="amd", cc="10.0")],
        [make_worker(), make_worker("blackwell", cc="10.0")],
        [make_worker(), make_worker("unsupported", cc="8.0")],
    ],
)
async def test_no_hardware_default_for_missing_unsupported_or_mixed_gpus(
    packaged_catalog, workers
):
    model = make_model(packaged_catalog)
    assert not await evaluator.set_default_spec(None, model, workers)
    assert model.backend_parameters is None


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["gpu", "worker"])
async def test_unmatched_selection_does_not_use_other_devices(
    packaged_catalog, selection
):
    model = make_model(
        packaged_catalog,
        **(
            {"gpu_selector": {"gpu_ids": ["missing:cuda:0"]}}
            if selection == "gpu"
            else {"worker_selector": {"accelerator": "missing"}}
        ),
    )
    await evaluator.set_default_spec(None, model, [make_worker()])
    assert model.backend_parameters is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workers",
    [[], [make_worker(vendor="ascend", cc=None, arch_family="Ascend910B3")]],
)
async def test_unrestricted_recipe_is_available_on_ascend_or_without_gpus(
    packaged_catalog, workers
):
    model = make_model(packaged_catalog, name="Nanbeige4.3-33B")
    assert await evaluator.set_default_spec(None, model, workers)
    assert "--reasoning-parser=qwen3" in model.backend_parameters
    assert find_parameter(model.backend_parameters, ["dtype"]) is None
    assert find_parameter(model.backend_parameters, ["gpu-memory-utilization"]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("parameters", [[], ["--max-model-len=8192"]])
async def test_explicit_parameters_are_preserved(packaged_catalog, parameters):
    model = make_model(packaged_catalog, backend_parameters=parameters, env={})
    assert not await evaluator.set_default_spec(None, model, [make_worker()])
    assert model.backend_parameters == parameters
    assert model.env == {}


@pytest.mark.asyncio
async def test_explicit_backend_does_not_receive_another_backend_recipe(
    packaged_catalog,
):
    model = make_model(packaged_catalog)
    model.backend = "SGLang"
    assert not await evaluator.set_default_spec(None, model, [make_worker()])
    assert model.backend_parameters is None


@pytest.mark.asyncio
async def test_catalog_backend_resolves_family_before_gpu_count_defaults(monkeypatch):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import BackendEnum, get_backend_family

    model = ModelSpec(
        source="local_path",
        local_path="/models/llm",
        owner_principal_id=42,
        gpu_selector={"gpu_ids": ["a:cuda:0", "a:cuda:1", "a:cuda:2"]},
    )
    recipe = model.model_copy(
        update={"backend": "vendor-vllm", "backend_parameters": ["--tp=3"]}
    )
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=recipe)
    )
    monkeypatch.setattr(
        InferenceBackend,
        "cached_all",
        AsyncMock(
            return_value=[
                InferenceBackend(
                    backend_name="vendor-vllm", backend_family=BackendEnum.SGLANG
                ),
                InferenceBackend(
                    backend_name="vendor-vllm",
                    owner_principal_id=42,
                    backend_family=BackendEnum.VLLM,
                ),
            ]
        ),
    )

    families = {}
    assert await evaluator.set_default_spec(None, model, [], backend_families=families)
    assert model.backend == "vendor-vllm"
    assert get_backend_family(model, families) == BackendEnum.VLLM
    assert model.gpu_selector.gpus_per_replica == 3
