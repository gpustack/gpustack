"""Version commands constrain ordinary vLLM placement without changing a deployment."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.policies.candidate_selectors import base_candidate_selector
from gpustack.policies.candidate_selectors import vllm_resource_fit_selector as vllm
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import evaluator, scheduler
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import BackendEnum, GPUSelector
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_19_4090_24gx2,
)
from tests.utils.model import new_model


@pytest.fixture
def deployment(monkeypatch):
    backend = InferenceBackend.model_validate(
        {
            "backend_name": "vLLM",
            "is_built_in": True,
            "version_configs": {
                "nightly-custom": {
                    "image_name": "example/vllm:nightly",
                    "custom_framework": "cuda",
                    "run_command": "serve {{model_path}} --tensor-parallel-size={{TP}}",
                }
            },
        }
    )
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[backend])
    )
    model = new_model(
        1,
        "example",
        huggingface_repo_id="test/example",
        backend=BackendEnum.VLLM,
        backend_version="nightly-custom",
        env={"TP": "2"},
    )
    return model, backend


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "two_cards,option,command,parameters,expected",
    [
        (False, "--tensor-parallel-size={{TP}}", None, [], None),
        (True, "--tensor-parallel-size={{TP}}", None, [], 2),
        (True, "--pipeline-parallel-size=2", None, [], 2),
        (True, "--data-parallel-size=2", None, [], 2),
        (False, "--tp=2", "serve {{model_path}} --tp=1", [], 1),
        (False, "--tp=2", None, ["-tp 1"], 1),
        (False, "--tp=2", None, ["--tp=1"], 1),
        (False, '--tp="{{gpu_count}}"', None, [], 1),
        (False, "--gpu-memory-utilization=0.5", None, [], 1),
    ],
)
async def test_version_command_constrains_candidates(
    config, monkeypatch, deployment, two_cards, option, command, parameters, expected
):
    model, backend = deployment
    version = backend.version_configs.root[model.backend_version]
    version.run_command = 'serve "{{model_path}}" ' + option
    model.env["gpu_count"] = "8"
    model.run_command = command
    model.backend_parameters = parameters
    worker = linux_nvidia_19_4090_24gx2() if two_cards else linux_nvidia_1_4090_24gx1()
    monkeypatch.setattr(
        scheduler.WorkerFilterChain, "filter", AsyncMock(return_value=([worker], []))
    )
    monkeypatch.setattr(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        AsyncMock(
            return_value=SimpleNamespace(
                architectures=["Qwen3ForCausalLM"],
                num_attention_heads=8,
                max_position_embeddings=32768,
            )
        ),
    )
    monkeypatch.setattr(
        vllm, "estimate_model_vram", AsyncMock(return_value=4 * 1024**3)
    )
    before = model.model_dump()
    candidate, messages = await scheduler.find_candidate(
        object(),
        config,
        model,
        [worker],
        [],
        resource_view=ResourceView([]),
        families_by_owner={},
        backend_families={},
        release_read_tx=False,
    )
    assert (len(candidate.gpu_indexes) if candidate else None) == expected, messages
    if option == "--gpu-memory-utilization=0.5":
        total = worker.status.gpu_devices[0].memory.total
        assert candidate.computed_resource_claim.vram == {0: int(total * 0.5)}
    assert model.model_dump() == before


@pytest.mark.asyncio
async def test_manual_pool_uses_version_width_without_persisting_command(
    deployment, monkeypatch
):
    model, _ = deployment
    model.gpu_selector = GPUSelector(gpu_ids=[f"worker:cuda:{i}" for i in range(4)])
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )
    await evaluator.set_default_spec(object(), model, [], backend_families={})
    assert model.gpu_selector.gpus_per_replica == 2
    assert model.run_command is None
    assert model.env == {"TP": "2"}


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [None, ""])
async def test_enqueue_sizes_manual_pool_from_default_custom_version(
    deployment, monkeypatch, version
):
    model, backend = deployment
    backend.default_version = model.backend_version
    model.backend_version = version
    model.gpu_selector = GPUSelector(gpu_ids=[f"worker:cuda:{i}" for i in range(4)])
    monkeypatch.setattr(
        scheduler, "_evaluate_pretrained_config_core", AsyncMock(return_value=False)
    )
    await scheduler.evaluate_pretrained_config(model, for_enqueue=True)
    assert model.gpu_selector.gpus_per_replica == 2
    assert model.backend_version == version
    assert model.run_command is None


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["nightly-custom", "", None])
async def test_family_version_uses_owner_env_for_rendering_only(deployment, version):
    model, backend = deployment
    backend.backend_name = model.backend = "vendor"
    backend.backend_family = BackendEnum.VLLM
    backend.is_built_in = False
    backend.default_version = model.backend_version
    model.backend_version = version
    model.env = {}
    model.owner_principal_id = 42
    model.gpu_selector = GPUSelector(gpu_ids=[f"worker:cuda:{i}" for i in range(4)])
    backend.default_env = {"TP": "1"}
    owner = InferenceBackend(
        backend_name="vendor",
        owner_principal_id=42,
        default_env={"TP": "2", "GPUSTACK_SKIP_GPU_COUNT_CHECK": "1"},
    )
    InferenceBackend.cached_all.return_value = [backend, owner]
    assert await scheduler.set_vllm_version_width(None, model, BackendEnum.VLLM)
    assert model.gpu_selector.gpus_per_replica == 2
    assert model.run_command is None
    assert model.env == {}


@pytest.mark.asyncio
async def test_standard_runner_does_not_inherit_custom_flags(deployment):
    model, backend = deployment
    backend.version_configs.root[model.backend_version].built_in_frameworks = ["cuda"]
    model.gpu_selector = GPUSelector(gpu_ids=["worker:cuda:0"])
    assert not await scheduler.set_vllm_version_width(None, model, BackendEnum.VLLM)
    assert model.gpu_selector.gpus_per_replica is None


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["nightly-custom", None, ""])
async def test_version_width_waits_for_metadata_before_omni_selection(
    deployment, monkeypatch, version
):
    model, backend = deployment
    backend.default_version = model.backend_version
    model.backend_version = version
    model.categories = []
    model.gpu_selector = GPUSelector(gpu_ids=["worker:cuda:0"])
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )
    await evaluator.set_default_spec(AsyncMock(), model, [], backend_families={})
    assert model.gpu_selector.gpus_per_replica is None
    model.categories = ["image"]
    InferenceBackend.cached_all.reset_mock()
    assert not await scheduler.set_vllm_version_width(None, model, BackendEnum.VLLM)
    InferenceBackend.cached_all.assert_not_awaited()


@pytest.mark.asyncio
async def test_unavailable_version_catalog_blocks_placement(
    config, deployment, monkeypatch
):
    model, _ = deployment
    worker = linux_nvidia_1_4090_24gx1()
    InferenceBackend.cached_all.side_effect = RuntimeError("catalog unavailable")
    monkeypatch.setattr(
        scheduler.WorkerFilterChain, "filter", AsyncMock(return_value=([worker], []))
    )
    candidate, messages = await scheduler.find_candidate(
        object(),
        config,
        model,
        [worker],
        [],
        resource_view=ResourceView([]),
        families_by_owner={},
        backend_families={},
        release_read_tx=False,
    )
    assert candidate is None
    assert "vLLM backend version" in messages[0]
