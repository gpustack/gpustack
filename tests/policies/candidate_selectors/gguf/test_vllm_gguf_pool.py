from unittest.mock import AsyncMock

import pytest

from gpustack.policies.candidate_selectors import gguf_resource_fit_selector as gguf
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import evaluator, scheduler
from gpustack.scheduler.calculator import (
    Estimate,
    LayerMemoryEstimate,
    MemoryEstimate,
    ModelResourceClaim,
)
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.models import BackendEnum, GPUSelector, ModelInstance, SourceEnum
from gpustack.validation.scheduler import EngineCompatibilityError
from tests.fixtures.workers.fixtures import linux_nvidia_4_4080_16gx4
from tests.utils.model import new_model


@pytest.fixture
def deployment(monkeypatch):
    worker = linux_nvidia_4_4080_16gx4()
    model = new_model(
        1,
        "demo",
        huggingface_repo_id="example/demo-GGUF",
        huggingface_filename="demo.gguf",
        categories=[],
        backend=BackendEnum.VLLM,
        backend_version="custom",
        gpu_selector=GPUSelector(gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(4)]),
    )
    backend = InferenceBackend(
        backend_name=BackendEnum.VLLM,
        is_built_in=True,
        default_version="custom",
        version_configs=VersionConfigDict(
            root={
                "custom": {
                    "image_name": "example/vllm",
                    "run_command": "serve {{model_path}} --tp=2",
                }
            }
        ),
    )
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[backend])
    )
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )

    async def estimate(model, *args, tensor_split=None, **kwargs):
        count = len(tensor_split or [1])
        layer = LayerMemoryEstimate(1024, 1024, handleLayers=1)
        item = MemoryEstimate(True, layer, [layer] * count, offloadLayers=1)
        return ModelResourceClaim(model, Estimate([item], "llama"))

    monkeypatch.setattr(scheduler, "calculate_gguf_model_resource_claim", estimate)
    monkeypatch.setattr(gguf, "calculate_gguf_model_resource_claim", estimate)
    return model, worker, backend


async def _select(model, worker, instances=()):
    selector = gguf.GGUFResourceFitSelector(
        model,
        list(instances),
        resource_view=ResourceView(instances),
        backend_family=BackendEnum.VLLM,
    )
    return await selector.select_candidates([worker])


@pytest.mark.asyncio
@pytest.mark.parametrize("preview", [True, False])
@pytest.mark.parametrize(
    "command,parameters,pinned,width",
    [
        (None, [], None, 2),
        ("serve {{model_path}} --tp=1", [], None, 1),
        (None, ["--tensor-parallel-size=1"], None, 1),
        (None, ["--pipeline-parallel-size=2"], None, 4),
        (None, [], 4, 4),
    ],
)
async def test_manual_gguf_layout(
    deployment, preview, command, parameters, pinned, width
):
    model, worker, _ = deployment
    model.run_command = command
    model.backend_parameters = parameters
    model.gpu_selector.gpus_per_replica = pinned
    before = list(model.gpu_selector.gpu_ids)
    if preview:
        await evaluator.set_default_spec(
            AsyncMock(), model, [worker], backend_families={}
        )
    await scheduler.evaluate_gguf_model(
        model, [worker], backend_family=BackendEnum.VLLM
    )
    assert model.gpu_selector.gpus_per_replica == width
    candidates = await _select(model, worker)
    assert candidates and all(len(c.gpu_indexes) == width for c in candidates)
    assert model.gpu_selector.gpu_ids == before
    assert model.run_command == command
    assert model.backend_parameters == parameters
    assert len(worker.status.gpu_devices) == 4


@pytest.mark.asyncio
async def test_saved_width_cannot_underallocate_after_tp_edit(deployment, config):
    model, worker, _ = deployment
    model.image_name = "example/vllm"
    model.backend_parameters = ["--tp=2"]
    await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica == 2
    model.backend_parameters = ["--tp=4"]
    await scheduler.evaluate_gguf_model(model, [worker])
    session = AsyncMock()
    session.in_transaction = lambda: False
    candidate, messages = await scheduler.find_candidate(
        session,
        config,
        model,
        [worker],
        [],
        resource_view=ResourceView([]),
        backend_families={},
        families_by_owner={},
    )
    assert candidate is None
    assert any("gpus_per_replica=2" in msg and "4 GPUs" in msg for msg in messages)
    assert model.gpu_selector.gpus_per_replica == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("pool_size,replicas", [(4, 1), (2, 2)])
async def test_gguf_pool_uses_entrypoint_width(deployment, pool_size, replicas):
    model, worker, backend = deployment
    backend.default_entrypoint = "vllm serve -tp=2"
    backend.version_configs.root["custom"].run_command = None
    model.gpu_selector.gpu_ids = model.gpu_selector.gpu_ids[:pool_size]
    model.replicas = replicas

    await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica == 2
    assert model.run_command is None
    assert len((await _select(model, worker))[0].gpu_indexes) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source", ["parameters", "command", "version", "entrypoint", "pp", "dp"]
)
async def test_explicit_width_must_cover_the_effective_world_size(deployment, source):
    model, worker, backend = deployment
    model.gpu_selector.gpus_per_replica = 2
    if source == "version":
        backend.version_configs.root["custom"].run_command = "--tp=4"
    elif source == "entrypoint":
        backend.version_configs.root["custom"].entrypoint = "vllm serve -tp=4"
        backend.version_configs.root["custom"].run_command = None
    elif source == "command":
        model.run_command = "--tp=4"
    else:
        model.backend_parameters = [
            "--tp=4" if source == "parameters" else f"--{source}=2"
        ]
    with pytest.raises(EngineCompatibilityError, match="gpus_per_replica=2.*4 GPUs"):
        await _select(model, worker)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["GPUSTACK_MANUAL_DP", "GPUSTACK_SKIP_GPU_COUNT_CHECK"])
async def test_count_opt_out_keeps_pinned_width(deployment, key):
    model, worker, _ = deployment
    model.env = {key: "1"}
    model.gpu_selector.gpus_per_replica = 1
    candidates = await _select(model, worker)
    assert candidates and all(len(c.gpu_indexes) == 1 for c in candidates)
    InferenceBackend.cached_all.assert_not_awaited()


@pytest.mark.asyncio
async def test_gguf_pinned_width_survives_catalog_retry(deployment):
    model, worker, backend = deployment
    model.gpu_selector.gpus_per_replica = 4
    InferenceBackend.cached_all.side_effect = [TimeoutError(), [backend]]
    with pytest.raises(scheduler.VLLMBackendUnavailable):
        await _select(model, worker)
    assert model.gpu_selector.gpus_per_replica == 4
    assert len((await _select(model, worker))[0].gpu_indexes) == 4


@pytest.mark.asyncio
async def test_gguf_width_uses_the_owners_version(deployment):
    model, worker, backend = deployment
    owner = backend.model_copy(deep=True, update={"owner_principal_id": 7})
    owner.version_configs.root["custom"].run_command = "--tp=4"
    InferenceBackend.cached_all.return_value = [backend, owner]
    model.gpu_selector.gpus_per_replica = 2
    model.owner_principal_id = 7
    with pytest.raises(EngineCompatibilityError, match="gpus_per_replica=2.*4 GPUs"):
        await _select(model, worker)
    model.owner_principal_id = 8
    assert len((await _select(model, worker))[0].gpu_indexes) == 2


@pytest.mark.asyncio
async def test_default_width_leaves_room_for_the_second_replica(deployment):
    model, worker, backend = deployment
    backend.version_configs.root["custom"].run_command = "serve {{model_path}}"
    model.replicas = 2
    await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica == 2
    first = (await _select(model, worker))[0]
    instance = ModelInstance(
        id=1,
        name="first",
        model_id=model.id,
        model_name=model.name,
        worker_id=worker.id,
        gpu_indexes=first.gpu_indexes,
        computed_resource_claim=first.computed_resource_claim,
    )
    second = (await _select(model, worker, [instance]))[0]
    assert len(first.gpu_indexes) == len(second.gpu_indexes) == 2
    assert set(first.gpu_indexes).isdisjoint(second.gpu_indexes)


@pytest.mark.asyncio
async def test_negative_width_cannot_slice_the_manual_pool(deployment):
    model, worker, _ = deployment
    model.gpu_selector.gpus_per_replica = -1
    with pytest.raises(ValueError, match="gpus_per_replica must be positive"):
        await _select(model, worker)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["", None, "custom"])
async def test_gguf_version_width_survives_auto_selection(deployment, version):
    model, worker, _ = deployment
    model.backend_version = version
    assert await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica == 2
    assert model.backend_version == version


@pytest.mark.asyncio
async def test_gguf_pool_respects_selected_ids_and_available_vram(deployment):
    model, worker, _ = deployment
    model.gpu_selector.gpu_ids = model.gpu_selector.gpu_ids[1:]
    model.gpu_selector.gpus_per_replica = 2
    worker.status.gpu_devices[1].memory.total = 0
    candidates = await _select(model, worker)
    assert candidates and set(candidates[0].gpu_indexes) == {2, 3}
    assert set(candidates[0].computed_resource_claim.vram) == {2, 3}
    assert len(worker.status.gpu_devices) == 4


@pytest.mark.asyncio
async def test_gguf_manual_pool_cannot_satisfy_version_width(deployment):
    model, worker, _ = deployment
    model.gpu_selector.gpu_ids = model.gpu_selector.gpu_ids[:1]
    await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica == 2
    assert not await _select(model, worker)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [SourceEnum.HUGGING_FACE, SourceEnum.MODEL_SCOPE])
async def test_automatic_file_discovery_does_not_pin_the_pool(
    deployment, monkeypatch, source
):
    model, worker, _ = deployment
    model.source = source
    model.huggingface_filename = None
    if source == SourceEnum.MODEL_SCOPE:
        model.model_scope_model_id = model.huggingface_repo_id
        model.huggingface_repo_id = None
    monkeypatch.setattr(evaluator, "run_in_thread", AsyncMock(return_value="demo.gguf"))
    await evaluator.set_default_spec(AsyncMock(), model, [worker], backend_families={})
    await evaluator.set_gguf_model_file_path(AsyncMock(), model)
    await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica == 2


@pytest.mark.asyncio
async def test_preview_waits_for_gguf_image_classification(deployment, monkeypatch):
    model, worker, _ = deployment
    model.gpu_selector.gpu_ids = model.gpu_selector.gpu_ids[:1]
    await evaluator.set_default_spec(AsyncMock(), model, [worker], backend_families={})
    assert model.gpu_selector.gpus_per_replica is None
    claim = await scheduler.calculate_gguf_model_resource_claim(model)
    claim.resource_claim_estimate.imageOnly = True
    monkeypatch.setattr(
        scheduler, "calculate_gguf_model_resource_claim", AsyncMock(return_value=claim)
    )
    await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica == 1


@pytest.mark.asyncio
async def test_repo_name_alone_does_not_disable_pretrained_sizing(deployment):
    model, worker, _ = deployment
    model.huggingface_filename = None
    await evaluator.set_default_spec(AsyncMock(), model, [worker], backend_families={})
    await scheduler.set_placement_gpus_per_replica(
        model, backend_family=BackendEnum.VLLM
    )
    assert model.gpu_selector.gpus_per_replica


@pytest.mark.asyncio
async def test_classified_preview_sizes_the_replica(deployment):
    model, worker, _ = deployment
    model.categories = ["llm"]
    await evaluator.set_default_spec(AsyncMock(), model, [worker], backend_families={})
    assert model.gpu_selector.gpus_per_replica == 2


@pytest.mark.asyncio
async def test_explicit_image_does_not_implicitly_select_a_version(deployment):
    model, worker, _ = deployment
    model.image_name = "example/image"
    model.backend_version = None
    await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica == 4
    assert len((await _select(model, worker))[0].gpu_indexes) == 4


@pytest.mark.asyncio
async def test_gguf_family_env_only_renders_the_command(deployment):
    model, worker, definition = deployment
    model.backend = definition.backend_name = "team-vllm"
    definition.is_built_in = False
    definition.default_env = {"TP": "1", "GPUSTACK_SKIP_GPU_COUNT_CHECK": "1"}
    definition.version_configs.root["custom"].run_command = "--tp={{TP}}"
    model.env = {"TP": "2"}
    await scheduler.evaluate_gguf_model(
        model, [worker], backend_family=BackendEnum.VLLM
    )
    assert model.gpu_selector.gpus_per_replica == 2
    assert model.env == {"TP": "2"}


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["GPUSTACK_MANUAL_DP", "GPUSTACK_SKIP_GPU_COUNT_CHECK"])
async def test_operator_managed_pool_retains_all_devices(deployment, key):
    model, worker, _ = deployment
    model.env = {key: "1"}
    await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica == 4
    assert len((await _select(model, worker))[0].gpu_indexes) == 4


@pytest.mark.asyncio
async def test_gguf_catalog_failure_does_not_pin_a_guessed_width(deployment):
    model, worker, backend = deployment
    InferenceBackend.cached_all.side_effect = [TimeoutError(), [backend]]
    with pytest.raises(scheduler.VLLMBackendUnavailable):
        await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica is None
    await scheduler.evaluate_gguf_model(model, [worker])
    assert model.gpu_selector.gpus_per_replica == 2


@pytest.mark.asyncio
async def test_gguf_special_layouts_keep_exact_set_scheduling(deployment):
    model, _, _ = deployment
    model.gpu_selector.gpus_per_replica = 2
    assert await gguf.vllm_gguf_pool_width(model, BackendEnum.CUSTOM) is None
    model.backend_parameters = ["--tensor-split=1,2,3,4"]
    assert await gguf.vllm_gguf_pool_width(model, BackendEnum.VLLM) is None
    model.backend_parameters = []
    model.gpu_selector.gpu_ids[-1] = "second:cuda:0"
    assert await gguf.vllm_gguf_pool_width(model, BackendEnum.VLLM) is None
