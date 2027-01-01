"""Version commands constrain vLLM placement without changing a deployment."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from sqlmodel import Session, create_engine

from gpustack.policies.candidate_selectors import base_candidate_selector
from gpustack.policies.candidate_selectors import vgpu_resource_fit_selector as vgpu
from gpustack.policies.candidate_selectors import vllm_resource_fit_selector as vllm
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import evaluator, scheduler
from gpustack.scheduler.calculator import Estimate, ModelResourceClaim
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    GPUSelector,
    GPUTypeSelector,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
)
from gpustack.schemas.port_reservations import WorkerPortAvailability
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_5_a100_80gx2,
    linux_nvidia_6_a100_80gx2,
    linux_nvidia_19_4090_24gx2,
)
from tests.utils.model import new_model, new_model_instance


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
    before = model.model_dump()
    candidate, messages = await _find_candidate(config, monkeypatch, model, worker)
    assert (len(candidate.gpu_indexes) if candidate else None) == expected, messages
    if option == "--gpu-memory-utilization=0.5":
        total = worker.status.gpu_devices[0].memory.total
        assert candidate.computed_resource_claim.vram == {0: int(total * 0.5)}
    assert model.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,source,option,flag",
    [
        (
            "external",
            "version",
            "--tensor-parallel-size={{TP}}",
            "tensor-parallel-size",
        ),
        ("hybrid", "model", "-pp 2", "pipeline-parallel-size"),
        (
            "multi-port-external",
            "entrypoint",
            "--pcp=2",
            "prefill-context-parallel-size",
        ),
        (
            "external",
            "version",
            "--prefill_context_parallel_size=2",
            "prefill-context-parallel-size",
        ),
        ("hybrid", "version", "--dp=2", "data-parallel-size"),
        ("external", "entrypoint", "--dpl=2", "data-parallel-size-local"),
    ],
)
async def test_managed_lb_rejects_command_only_parallelism(
    config, monkeypatch, deployment, mode, source, option, flag
):
    model, backend = deployment
    version = backend.version_configs.root[model.backend_version]
    version.entrypoint = "vllm serve"
    version.run_command = "{{model_path}}"
    if source == "entrypoint":
        version.entrypoint += " " + option
    elif source == "model":
        model.run_command = "{{model_path}} " + option
    else:
        version.run_command += " " + option
    model.backend_parameters = [f"--data-parallel-{mode}-lb"]
    if flag != "data-parallel-size":
        model.backend_parameters.append("--dp=2")
    before = model.model_dump()
    candidate, messages = await _find_candidate(
        config, monkeypatch, model, linux_nvidia_19_4090_24gx2()
    )
    assert candidate is None
    assert any(
        f"--{flag}" in message and "backend_parameters" in message
        for message in messages
    ), messages
    assert model.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
async def test_managed_lb_checks_only_effective_command(
    config, monkeypatch, deployment, manual
):
    model, _ = deployment
    model.backend_parameters = ["--data-parallel-external-lb", "--dp=1"]
    if manual:
        model.env["GPUSTACK_MANUAL_DP"] = "1"
    else:
        model.run_command = 'serve {{model_path}} --served-model-name "foo --tp=2"'
    candidate, messages = await _find_candidate(
        config, monkeypatch, model, linux_nvidia_19_4090_24gx2()
    )
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == (2 if manual else 1)


@pytest.fixture
def omni_pool(deployment, monkeypatch):
    model, backend = deployment
    model.gpu_type_selector = GPUTypeSelector(type="pool")
    model.backend_parameters = ["--omni"]
    model.env = {"gpu_count": "4"}
    detail = vgpu.GPUInstanceTypeDetail(
        manufacturer="NVIDIA", product="Device 2685 (VGA compatible)", memory="24Gi"
    )
    monkeypatch.setattr(
        vgpu.VGPUResourceFitSelector,
        "_get_instance_type_detail",
        AsyncMock(return_value=detail),
    )
    monkeypatch.setattr(
        vgpu.VGPUResourceFitSelector,
        "_load_cluster_devices",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        vgpu, "estimate_model_vram", AsyncMock(return_value=4 * 1024**3)
    )
    return model, backend


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "two_cards,option,command,parameters,expected",
    [
        (False, "--tensor-parallel-size=2", None, [], None),
        (True, "--tensor-parallel-size=2", None, [], 2),
        (True, "--pp=2", None, [], 2),
        (True, "--tp=2", "serve --tp=1", [], 1),
        (True, "--tp=2", None, ["--tp 1"], 1),
        (True, "--tp={{gpu_count}}", None, [], 1),
        (True, "--deploy-config=custom --tp=2", None, [], 1),
        (True, "--tp=2", None, ["--pp=2"], None),
        (True, "--tp=0", None, ["--pp=2"], 2),
    ],
)
async def test_omni_version_sizes_whole_card_claim(
    config, monkeypatch, omni_pool, two_cards, option, command, parameters, expected
):
    model, backend = omni_pool
    version = backend.version_configs.root[model.backend_version]
    version.run_command = "serve {{model_path}} " + option
    model.run_command = command
    model.backend_parameters.extend(parameters)
    worker = linux_nvidia_19_4090_24gx2() if two_cards else linux_nvidia_1_4090_24gx1()
    before = model.model_dump()
    candidate, messages = await _find_candidate(config, monkeypatch, model, worker)
    assert model.model_dump() == before
    if expected is None:
        assert candidate is None
    else:
        assert candidate is not None, messages
        assert candidate.computed_resource_claim.vram == {
            i: 24 * 1024**3 for i in range(expected)
        }


@pytest.mark.asyncio
async def test_omni_whole_cards_render_version_env(config, monkeypatch, omni_pool):
    model, backend = omni_pool
    model.backend = backend.backend_name = "vendor"
    backend.backend_family = BackendEnum.VLLM
    version = backend.version_configs.root[model.backend_version]
    version.env = {"TP": "2", "GPUSTACK_MODEL_RAM_CLAIM": "12345"}
    worker = linux_nvidia_19_4090_24gx2()
    before = model.model_dump()
    candidate, messages = await _find_candidate(
        config, monkeypatch, model, worker, {model.backend: BackendEnum.VLLM}
    )
    assert candidate is not None, messages
    assert len(candidate.computed_resource_claim.vram) == 2
    assert candidate.computed_resource_claim.ram == 0
    assert model.model_dump() == before


@pytest.mark.asyncio
async def test_omni_pool_capacity_uses_the_same_version_width(
    config, monkeypatch, omni_pool
):
    from gpustack.scheduler.group_capacity import GroupCapacity

    model, backend = omni_pool
    backend.version_configs.root[model.backend_version].run_command = "serve --tp=2"
    small = linux_nvidia_1_4090_24gx1()
    large = linux_nvidia_19_4090_24gx2()
    workers = [small, large]
    monkeypatch.setattr(
        scheduler.WorkerFilterChain, "filter", AsyncMock(return_value=(workers, []))
    )
    capacity = GroupCapacity(config, model, workers, [], resource_view=ResourceView([]))
    slots = await capacity(None, [small.id, large.id], [])
    assert slots == {small.id: 0, large.id: 1}
    InferenceBackend.cached_all.assert_awaited_once()


async def _find_candidate(config, monkeypatch, model, worker, backend_families=None):
    workers = worker if isinstance(worker, list) else [worker]
    snapshots = {
        worker.id: WorkerPortAvailability(
            worker_id=worker.id, generation=uuid4(), port_range="40000-40063"
        )
        for worker in workers
    }
    monkeypatch.setattr(
        "gpustack.scheduler.port_budget.worker_port_snapshots",
        AsyncMock(return_value=snapshots),
    )
    monkeypatch.setattr(
        "gpustack.scheduler.port_budget.CacheServiceInstance.all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        scheduler.WorkerFilterChain, "filter", AsyncMock(return_value=(workers, []))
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
    return await scheduler.find_candidate(
        AsyncMock(),
        config,
        model,
        workers,
        [],
        resource_view=ResourceView([]),
        families_by_owner={},
        backend_families=backend_families or {},
        release_read_tx=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("own_command", [True, False])
async def test_reloaded_model_keeps_command_layout(
    config, monkeypatch, deployment, own_command
):
    model, backend = deployment
    if own_command:
        model.run_command = "serve {{model_path}} --tp={{TP}}"
        backend.version_configs.root[model.backend_version].run_command = "--tp=1"
    engine = create_engine("sqlite://")
    Model.__table__.create(engine)
    with Session(engine) as session:
        session.add(model)
        session.commit()
        model_id = model.id

    with Session(engine) as session:
        loaded = session.get(Model, model_id)
        before = loaded.model_dump()
        candidate, messages = await _find_candidate(
            config, monkeypatch, loaded, linux_nvidia_19_4090_24gx2()
        )
        assert candidate and len(candidate.gpu_indexes) == 2, messages
        if own_command:
            cards = scheduler._cards_per_member(loaded, backend_family=BackendEnum.VLLM)
            assert cards == 2
        assert loaded.model_dump() == before
        assert not session.dirty

        loaded.gpu_selector = GPUSelector(
            gpu_ids=[f"worker:cuda:{i}" for i in range(4)]
        )
        monkeypatch.setattr(
            scheduler, "_evaluate_pretrained_config_core", AsyncMock(return_value=False)
        )
        await scheduler.evaluate_pretrained_config(loaded, for_enqueue=True)
        assert loaded.gpu_selector.gpus_per_replica == 2
        assert loaded.run_command == before["run_command"]
        assert loaded.env == before["env"]


@pytest.mark.asyncio
@pytest.mark.parametrize("dimension", ["tp", "pp", "dp"])
async def test_default_entrypoint_requires_both_cards(
    config, monkeypatch, deployment, dimension
):
    model, backend = deployment
    backend.default_entrypoint = f"vllm serve -{dimension}=2"
    backend.version_configs.root[model.backend_version].run_command = None
    model.distributed_inference_across_workers = True
    workers = [linux_nvidia_5_a100_80gx2(), linux_nvidia_6_a100_80gx2()]
    for worker in workers:
        worker.status.gpu_devices = worker.status.gpu_devices[:1]
    candidate, _ = await _find_candidate(config, monkeypatch, model, workers[:1])
    assert candidate is None
    candidate, messages = await _find_candidate(config, monkeypatch, model, workers)
    assert candidate is not None, messages
    members = [candidate, *candidate.subordinate_workers]
    assert [len(w.gpu_indexes) for w in members] == [1, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", [None, "vllm serve -pp=2"])
async def test_manual_pool_uses_version_width_without_persisting_command(
    deployment, monkeypatch, entrypoint
):
    model, backend = deployment
    if entrypoint:
        version = backend.version_configs.root[model.backend_version]
        version.entrypoint = entrypoint
        version.run_command = None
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
    result = await scheduler.set_vllm_version_width(None, model, BackendEnum.VLLM)
    assert result is scheduler.VLLMVersionWidth.UPDATED
    assert model.gpu_selector.gpus_per_replica == 2
    assert model.run_command is None
    assert model.env == {}


@pytest.fixture
def removed_family_version(deployment):
    model, backend = deployment
    backend.backend_name = model.backend = "vendor"
    backend.backend_family = BackendEnum.VLLM
    backend.is_built_in = False
    backend.default_run_command = "serve {{model_path}} --tensor-parallel-size={{TP}}"
    backend.default_env = {"TP": "1"}
    latest = backend.version_configs.root[model.backend_version]
    latest.run_command = "serve {{model_path}} --tp=4"
    latest.entrypoint = "vllm"
    latest.env = {"TP": "2"}
    model.backend_version = "removed"
    model.env = {}
    return model, backend, latest


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "default_tp,latest_tp,model_env,expected",
    [("1", "2", {}, 1), ("2", "1", {}, 2), ("1", "2", {"TP": "2"}, 2)],
)
async def test_removed_family_version_uses_default_command_env(
    config,
    monkeypatch,
    removed_family_version,
    default_tp,
    latest_tp,
    model_env,
    expected,
):
    model, backend, latest = removed_family_version
    backend.default_env = {"TP": default_tp}
    latest.env = {"TP": latest_tp}
    # A custom image permits placement even when the pinned version is gone.
    model.image_name = "example/pinned"
    model.env = model_env

    before = model.model_dump()
    candidate, messages = await _find_candidate(
        config,
        monkeypatch,
        model,
        linux_nvidia_19_4090_24gx2(),
        {"vendor": BackendEnum.VLLM},
    )
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == expected
    assert model.model_dump() == before

    template = await evaluator._load_launch_template(None, model, cached_catalog=True)
    assert template.entrypoint_args == ["vllm"]
    assert template.run_command == backend.default_run_command
    assert template.render_env["TP"] == str(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("family", [BackendEnum.VLLM, BackendEnum.SGLANG])
@pytest.mark.parametrize("image", [None, "example/pinned"])
async def test_removed_family_version_saves_manual_width_before_filtering(
    monkeypatch, removed_family_version, family, image
):
    model, backend, latest = removed_family_version
    if family == BackendEnum.SGLANG:
        backend.backend_family = family
        backend.default_run_command = "--tp={{TP}}"
        latest.entrypoint = "sglang"
        latest.run_command = "--tp=4"
    model.image_name = image
    model.gpu_selector = GPUSelector(gpu_ids=["worker:cuda:0", "worker:cuda:1"])
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )
    await evaluator.set_default_spec(
        object(), model, [], backend_families={"vendor": family}
    )
    assert model.gpu_selector.gpus_per_replica == 1
    assert model.backend_version == "removed"
    assert model.run_command is None
    assert model.env == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["", None])
async def test_explicit_builtin_image_inherits_only_entrypoint(deployment, version):
    model, backend = deployment
    backend.default_version = model.backend_version
    backend.default_entrypoint = "vllm serve -pp=2"
    model.image_name = "example/pinned"
    model.backend_version = version
    InferenceBackend.cached_all.side_effect = [TimeoutError(), [backend]]
    with pytest.raises(scheduler.VLLMBackendUnavailable):
        await evaluator.vllm_version_placement_model(
            AsyncMock(), model, BackendEnum.VLLM
        )
    view = await evaluator.vllm_version_placement_model(
        AsyncMock(), model, BackendEnum.VLLM
    )
    assert view.run_command is None
    assert scheduler.model_gpus_per_replica(view, backend_family=BackendEnum.VLLM) == 2
    assert model.backend_version == version


@pytest.mark.asyncio
async def test_removed_builtin_pin_uses_worker_entrypoint(deployment):
    model, backend = deployment
    model.backend_version = "removed"
    backend.default_entrypoint = "vllm serve -tp=4"
    assert backend.get_container_entrypoint(model.backend_version) is None
    view = await evaluator.vllm_version_placement_model(
        AsyncMock(), model, BackendEnum.VLLM
    )
    assert view is model
    InferenceBackend.cached_all.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version,expected", [("", "--tp=1"), (None, "--tp=2"), ("nightly-custom", "--tp=2")]
)
async def test_family_explicit_image_keeps_version_lookup(
    deployment, version, expected
):
    model, backend = deployment
    backend.backend_name = model.backend = "vendor"
    backend.backend_family = BackendEnum.VLLM
    backend.is_built_in = False
    backend.default_version = model.backend_version
    backend.default_run_command = "--tp=1"
    backend.version_configs.root[backend.default_version].run_command = "--tp=2"
    model.backend_version = version
    model.image_name = "example/pinned"
    view = await evaluator.vllm_version_placement_model(
        AsyncMock(), model, BackendEnum.VLLM
    )
    assert view.run_command == expected
    assert model.backend_version == version
    assert model.run_command is None


@pytest.mark.asyncio
async def test_standard_runner_does_not_inherit_custom_flags(deployment):
    model, backend = deployment
    backend.version_configs.root[model.backend_version].built_in_frameworks = ["cuda"]
    model.gpu_selector = GPUSelector(gpu_ids=["worker:cuda:0"])
    result = await scheduler.set_vllm_version_width(None, model, BackendEnum.VLLM)
    assert result is scheduler.VLLMVersionWidth.UNCHANGED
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
    result = await scheduler.set_vllm_version_width(None, model, BackendEnum.VLLM)
    assert result is scheduler.VLLMVersionWidth.UNCHANGED
    InferenceBackend.cached_all.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True])
async def test_unavailable_version_catalog_blocks_placement(
    config, deployment, monkeypatch, managed
):
    model, backend = deployment
    if managed:
        model.backend_parameters = ["--data-parallel-external-lb", "--dp=2", "--tp=1"]
    worker = linux_nvidia_19_4090_24gx2()
    InferenceBackend.cached_all.side_effect = [TimeoutError(), [backend]]
    with pytest.raises(scheduler.VLLMBackendUnavailable, match="vLLM backend version"):
        await _find_candidate(config, monkeypatch, model, worker)
    candidate, messages = await _find_candidate(config, monkeypatch, model, worker)
    assert candidate and len(candidate.gpu_indexes) == 2, messages


@pytest.mark.asyncio
@pytest.mark.parametrize("own_command", [False, True])
@pytest.mark.parametrize("gguf", [False, True])
async def test_enqueue_retries_catalog_without_pinning_pool(
    monkeypatch, deployment, own_command, gguf
):
    model, backend = deployment
    if gguf:
        model.huggingface_filename = "model.gguf"
        model.categories = []
        model.distributable = False
        estimate = Estimate(
            items=[], architecture="bert", embeddingOnly=True, distributable=True
        )
        monkeypatch.setattr(
            scheduler,
            "calculate_gguf_model_resource_claim",
            AsyncMock(return_value=ModelResourceClaim(model, estimate)),
        )
    if own_command:
        model.run_command = "{{model_path}}"
        backend.default_entrypoint = "vllm serve -tp=2"
    model.gpu_selector = GPUSelector(gpu_ids=[f"worker:cuda:{i}" for i in range(4)])
    instance = new_model_instance(1, "example-0", model.id)
    instance.created_at = instance.updated_at = datetime.now(timezone.utc)
    session = AsyncMock()
    session.in_transaction = lambda: False
    session.__aenter__.return_value = session
    monkeypatch.setattr(scheduler, "async_session", lambda: session)
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=instance))
    # A retry reloads the row without any uncommitted GGUF classification.
    retry = model.model_copy(deep=True)
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(side_effect=[model, retry]))
    monkeypatch.setattr(scheduler.Worker, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        scheduler, "load_model_backend_families", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        scheduler, "_evaluate_pretrained_config_core", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(scheduler.ModelInstanceService, "update", AsyncMock())
    update = AsyncMock()
    monkeypatch.setattr(scheduler.ModelService, "update", update)
    engine = scheduler.Scheduler.__new__(scheduler.Scheduler)
    engine._queue = AsyncMock()
    InferenceBackend.cached_all.side_effect = [TimeoutError(), [backend]]

    await engine._evaluate_instance(instance)
    assert instance.state == ModelInstanceStateEnum.ANALYZING, instance.state_message
    assert model.gpu_selector.gpus_per_replica is None
    update.assert_not_awaited()
    engine._queue.put.assert_not_awaited()

    instance.updated_at -= timedelta(minutes=4)
    await engine._evaluate_instance(instance)
    assert retry.gpu_selector.gpus_per_replica == 2
    if gguf:
        assert retry.categories == [CategoryEnum.EMBEDDING]
        assert retry.distributable
    update.assert_awaited_once_with(retry)
    engine._queue.put.assert_awaited_once_with(instance)
