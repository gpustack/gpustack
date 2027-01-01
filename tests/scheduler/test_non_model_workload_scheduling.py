from types import SimpleNamespace
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from gpustack.policies.base import Allocated, ModelInstanceScheduleCandidate
from gpustack.policies.resource_view import ResourceView
from gpustack.policies.worker_filters import backend_framework_filter
from gpustack.scheduler import evaluator, scheduler, port_budget
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    DisaggregationSpec,
    GPUSelector,
    GPUTypeSelector,
    Model,
    ModelInstance,
    ModelInstancePublic,
    ModelInstanceStateEnum,
    RoleSpec,
    SourceEnum,
    role_effective_model,
)
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.schemas.workers import WorkerStatus
from gpustack.validation.pd.roles import validate_roles
from tests.fixtures.workers.fixtures import linux_nvidia_1_4090_24gx1
from tests.utils.mock import mock_async_session
from tests.utils.model import new_model_instance

GIB = 1024**3


@pytest.fixture
def scheduling(monkeypatch):
    worker = linux_nvidia_1_4090_24gx1()
    worker.cluster_id = 1
    worker.status.supports_non_model_workload = True
    worker.status.memory.total = 8 * GIB
    worker.system_reserved.ram = 0
    monkeypatch.setattr(backend_framework_filter, "async_session", mock_async_session)
    monkeypatch.setattr(
        backend_framework_filter.RunnerOverrideEntry, "all", AsyncMock(return_value=[])
    )
    backend = InferenceBackend(
        backend_name="custom-frontend",
        owner_principal_id=None,
        version_configs=VersionConfigDict(
            root={
                framework: {
                    "image_name": "test:same-image",
                    "custom_framework": framework,
                }
                for framework in ("cpu", "cuda")
            }
        ),
    )
    monkeypatch.setattr(InferenceBackend, "all", AsyncMock(return_value=[backend]))
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[backend])
    )
    monkeypatch.setattr(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.path_exists",
        AsyncMock(return_value=SimpleNamespace(exists=True)),
    )
    monkeypatch.setattr("gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)
    monkeypatch.setattr(
        port_budget,
        "worker_port_snapshots",
        AsyncMock(
            return_value={
                worker.id: WorkerPortAvailability(
                    worker_id=worker.id, generation=uuid4(), port_range="40000-40255"
                )
            }
        ),
    )
    estimate = AsyncMock(return_value=3 * GIB)
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector.estimate_model_vram",
        estimate,
    )
    return worker, estimate


def deployment(**kwargs):
    return Model(
        id=1,
        name="frontend",
        source="local_path",
        local_path="/models/tokenizer",
        cluster_id=1,
        **{
            "backend": "custom-frontend",
            "backend_version": "cpu",
            "env": {"GPUSTACK_NON_MODEL_WORKLOAD": "true"},
            **kwargs,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["cpu", "cuda", "direct-image"])
@pytest.mark.parametrize("cpu_offloading", [False, True])
@pytest.mark.parametrize("gpu_full", [False, True])
@pytest.mark.parametrize("ram", [None, 4, 16])
@pytest.mark.parametrize("cpu", [None, "1.5"])
async def test_non_model_placement_uses_only_ram(
    config, scheduling, version, cpu_offloading, gpu_full, ram, cpu
):
    worker, estimate = scheduling
    env = {"GPUSTACK_NON_MODEL_WORKLOAD": "true"}
    if ram is not None:
        env["GPUSTACK_MODEL_RAM_CLAIM"] = str(ram * GIB)
    if cpu is not None:
        env["GPUSTACK_MODEL_CPU_CLAIM"] = cpu
    model = deployment(
        backend="Custom" if version == "direct-image" else "custom-frontend",
        backend_version=None if version == "direct-image" else version,
        image_name="test:same-image" if version == "direct-image" else None,
        run_command="python -m frontend",
        env=env,
        cpu_offloading=cpu_offloading,
    )
    reservations = {
        worker.id: Allocated(
            ram=0,
            vram={0: worker.status.gpu_devices[0].memory.total} if gpu_full else {},
        )
    }
    candidate, messages = await scheduler.find_candidate(
        None,
        config,
        model,
        [worker],
        [],
        resource_view=ResourceView([], reservations=reservations),
    )
    estimate.assert_not_awaited()
    if ram == 16:
        assert candidate is None
        assert any("RAM" in message for message in messages)
        return
    assert candidate is not None, messages
    assert candidate.gpu_indexes is None
    assert candidate.gpu_type is None
    assert candidate.computed_resource_claim.vram == {}
    claim = candidate.computed_resource_claim
    assert claim.ram == (ram or 2) * GIB
    assert claim.non_model_workload is True
    assert claim.cpu == (float(cpu) if cpu is not None else None)
    assert claim.cpu_millicores is None
    assert claim.gpu_type_selector is None


@pytest.mark.asyncio
@pytest.mark.parametrize("with_metadata", [False, True])
async def test_non_model_placement_skips_unsupported_workers(
    config, scheduling, with_metadata
):
    worker, _ = scheduling
    legacy = linux_nvidia_1_4090_24gx1()
    legacy.id = worker.id + 1
    legacy.cluster_id = worker.cluster_id
    legacy.status.supports_non_model_workload = False

    workers = [legacy, worker]
    metadata = (
        [w.model_copy(update={"status": None}) for w in workers]
        if with_metadata
        else None
    )
    candidate, messages = await scheduler.find_candidate(
        None,
        config,
        deployment(),
        workers,
        [],
        resource_view=ResourceView([]),
        metadata_workers=metadata,
    )

    assert candidate is not None, messages
    assert candidate.worker.id == worker.id
    assert any("1/2 workers with non-model workload support" in m for m in messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_status", [False, True])
async def test_non_model_placement_waits_for_capability_report(
    config, scheduling, missing_status
):
    worker, _ = scheduling
    model = deployment()
    upgraded = worker.status
    legacy = upgraded.model_dump(exclude={"supports_non_model_workload"})
    worker.status = None if missing_status else WorkerStatus.model_validate(legacy)

    candidate, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert candidate is None
    assert any("non-model workload" in m and "Upgrade" in m for m in messages)

    worker.status = upgraded
    candidate, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert candidate is not None, messages
    assert candidate.worker.id == worker.id


@pytest.mark.asyncio
async def test_non_model_admission_rechecks_locked_worker(
    config, scheduling, monkeypatch
):
    worker, _ = scheduling
    model = deployment()
    candidate, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert candidate is not None, messages
    locked = linux_nvidia_1_4090_24gx1()
    locked.cluster_id = worker.cluster_id
    locked.status.supports_non_model_workload = False
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[locked])
    )
    instance = new_model_instance(1, "frontend", model.id)
    session = SimpleNamespace(rollback=AsyncMock())
    reasons = []

    admission = await scheduler._lock_scheduling_admission(
        session,
        model,
        [instance],
        {instance.id: candidate},
        instances=[instance],
        reasons=reasons,
    )

    assert admission is None
    assert any("non-model workload" in reason for reason in reasons)
    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["router", "kv-conductor"])
async def test_accelerator_free_roles_do_not_require_non_model_support(role):
    worker = linux_nvidia_1_4090_24gx1()
    model = deployment(
        backend=BackendEnum.VLLM,
        env={},
        roles=[RoleSpec(name="prefill"), RoleSpec(name="decode"), RoleSpec(name=role)],
    )
    filters = scheduler.placement_worker_filters(model, role, cpu_only=True)
    status = next(f for f in filters if isinstance(f, scheduler.StatusFilter))
    workers, messages = await status.filter([worker])
    assert workers == [worker], messages


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["cpu", "cuda"])
@pytest.mark.parametrize("flag", [None, "false"])
async def test_cpu_framework_without_non_model_opt_in_keeps_existing_gpu_scheduling(
    config, scheduling, version, flag
):
    worker, estimate = scheduling
    worker.status.supports_non_model_workload = False
    model = deployment(
        backend_version=version,
        env={} if flag is None else {"GPUSTACK_NON_MODEL_WORKLOAD": flag},
        cpu_offloading=False,
    )
    candidate, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    estimate.assert_awaited_once()
    assert candidate is not None, messages
    assert candidate.gpu_type == "cuda"
    assert candidate.gpu_indexes == [0]
    assert candidate.computed_resource_claim.vram == {0: 3 * GIB}
    assert candidate.computed_resource_claim.non_model_workload is False
    assert candidate.computed_resource_claim.cpu is None
    assert candidate.computed_resource_claim.gpu_type_selector is None


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("commit", [False, True])
async def test_placement_snapshot_survives_config_edits_and_instance_roundtrip(
    config, scheduling, monkeypatch, enabled, commit
):
    from gpustack.worker.backends.custom import CustomServer

    worker, _ = scheduling
    model = deployment(
        backend_version="cuda",
        env={
            "GPUSTACK_NON_MODEL_WORKLOAD": str(enabled).lower(),
            "GPUSTACK_MODEL_CPU_CLAIM": "1.5",
            "GPUSTACK_MODEL_RAM_CLAIM": str(4 * GIB),
        },
    )
    candidate, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert candidate is not None, messages
    expected = candidate.computed_resource_claim.model_copy(deep=True)
    instance = new_model_instance(1, "frontend", 1)
    instance.source = SourceEnum(model.source)
    instance.local_path = model.local_path
    instance.created_at = instance.updated_at = datetime.now(timezone.utc)
    update = AsyncMock()
    monkeypatch.setattr(
        scheduler,
        "ModelInstanceService",
        MagicMock(return_value=SimpleNamespace(update=update)),
    )
    # Persist the requirements from candidate selection even if the caller's
    # model object is edited before writeback.
    model.env = {"GPUSTACK_NON_MODEL_WORKLOAD": str(not enabled).lower()}
    assert await scheduler.apply_candidate_to_instance(
        None,
        model,
        instance,
        candidate,
        commit=commit,
        admission={instance.id: instance},
    )
    assert update.await_count == int(commit)
    if commit:
        assert update.await_args.args[0].computed_resource_claim == expected
    persisted = instance.model_dump_json()
    for env in (
        {},
        {"GPUSTACK_NON_MODEL_WORKLOAD": "true", "GPUSTACK_MODEL_RAM_CLAIM": "invalid"},
        {"GPUSTACK_NON_MODEL_WORKLOAD": "false", "GPUSTACK_MODEL_CPU_CLAIM": "8"},
    ):
        backend = CustomServer.__new__(CustomServer)
        public = ModelInstancePublic.model_validate_json(persisted)
        backend._model_instance = ModelInstance.model_validate(public.model_dump())
        backend._model = model.model_copy(update={"env": env})
        backend._model_spec = backend._model
        backend._worker = worker
        assert backend._model_instance.computed_resource_claim == expected
        resources = backend._get_configured_resources()
        if enabled:
            assert resources == {"cpu": 1.5, "memory": 4 * GIB}
        else:
            assert "cpu" not in resources and "memory" not in resources
            assert resources


@pytest.mark.asyncio
async def test_rescheduling_captures_the_new_container_requirements(config, scheduling):
    worker, _ = scheduling
    model = deployment()
    first, _ = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    model.env.update(
        {"GPUSTACK_MODEL_RAM_CLAIM": str(4 * GIB), "GPUSTACK_MODEL_CPU_CLAIM": "2"}
    )
    second, _ = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert first.computed_resource_claim.ram == 2 * GIB
    assert first.computed_resource_claim.cpu is None
    assert second.computed_resource_claim.ram == 4 * GIB
    assert second.computed_resource_claim.cpu == 2

    instance = new_model_instance(1, "frontend", 1)
    for candidate in (first, second):
        assert await scheduler.apply_candidate_to_instance(
            None,
            model,
            instance,
            candidate,
            commit=False,
            admission={instance.id: instance},
        )
        assert instance.computed_resource_claim == candidate.computed_resource_claim
    assert instance.computed_resource_claim.non_model_workload is True
    assert instance.computed_resource_claim.cpu == 2
    assert instance.computed_resource_claim.ram == 4 * GIB

    model.env = {}
    third, _ = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert await scheduler.apply_candidate_to_instance(
        None,
        model,
        instance,
        third,
        commit=False,
        admission={instance.id: instance},
    )
    assert instance.computed_resource_claim.non_model_workload is False
    assert instance.computed_resource_claim.cpu is None
    assert instance.computed_resource_claim.gpu_type_selector is None


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["custom-frontend", BackendEnum.VLLM])
@pytest.mark.parametrize(
    "selector",
    [
        GPUTypeSelector(type="pool", accelerator_sliced_memory_percentage=40),
        GPUTypeSelector(type="pool", accelerator_partitioned_profile="1g.5gb"),
        GPUTypeSelector(
            type="pool",
            accelerator_sliced_memory_percentage=0,
            accelerator_sliced_cores_percentage=0,
        ),
    ],
)
async def test_gpu_placement_captures_selector_independently_of_model_edits(
    config, scheduling, monkeypatch, selector, backend
):
    from gpustack.policies.candidate_selectors import VGPUResourceFitSelector

    worker, _ = scheduling
    model = deployment(backend_version="cuda", env={})
    allocation, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert allocation is not None, messages
    # Isolate the operator's allocation response from the snapshot write path.
    monkeypatch.setattr(
        VGPUResourceFitSelector,
        "select_candidates",
        AsyncMock(return_value=[allocation]),
    )
    model.backend = backend
    model.backend_version = None
    model.image_name = "test:inference"
    model.gpu_type_selector = selector.model_copy(deep=True)
    candidate, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert candidate is not None, messages
    saved = candidate.computed_resource_claim
    model.gpu_type_selector.type = "different-pool"
    model.gpu_type_selector = None
    model.backend = "Custom"
    model.env = {"GPUSTACK_NON_MODEL_WORKLOAD": "true"}
    assert saved.non_model_workload is False
    assert saved.gpu_type_selector == selector

    model.env = {}
    model.gpu_type_selector = GPUTypeSelector(
        type="updated-pool", accelerator_sliced_memory_percentage=80
    )
    rescheduled, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert rescheduled is not None, messages
    updated = rescheduled.computed_resource_claim
    assert updated.non_model_workload is False
    assert updated.gpu_type_selector == model.gpu_type_selector
    assert updated.gpu_type_selector is not model.gpu_type_selector
    assert saved.gpu_type_selector == selector


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_allocated", [False, True])
@pytest.mark.parametrize("non_model", [False, True])
async def test_builtin_to_custom_rescheduling_updates_resource_record(
    config, scheduling, monkeypatch, gpu_allocated, non_model
):
    worker, _ = scheduling
    model = deployment(
        backend=BackendEnum.VLLM,
        backend_version=None,
        image_name="test:inference",
        env={},
    )
    allocation = ModelInstanceScheduleCandidate(
        worker=worker,
        gpu_indexes=[0] if gpu_allocated else None,
        gpu_type="cuda" if gpu_allocated else None,
        computed_resource_claim=ComputedResourceClaim(
            ram=3 * GIB, vram={0: GIB} if gpu_allocated else {}
        ),
    )
    # The backend selector supplies the allocation; find_candidate records it.
    monkeypatch.setattr(
        scheduler,
        "VLLMResourceFitSelector",
        MagicMock(
            return_value=SimpleNamespace(
                select_candidates=AsyncMock(return_value=[allocation])
            )
        ),
    )
    first, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert first is not None, messages
    instance = new_model_instance(1, "frontend", 1)
    assert await scheduler.apply_candidate_to_instance(
        None, model, instance, first, commit=False, admission={instance.id: instance}
    )
    recorded = instance.computed_resource_claim.model_copy(deep=True)
    assert recorded.non_model_workload is False
    assert recorded.cpu is None
    assert recorded.gpu_type_selector is None

    model.backend = "Custom"
    model.run_command = "python -m frontend"
    model.distributed_inference_across_workers = False
    model.env = {
        "GPUSTACK_NON_MODEL_WORKLOAD": str(non_model).lower(),
        "GPUSTACK_MODEL_CPU_CLAIM": "2",
        "GPUSTACK_MODEL_RAM_CLAIM": str(4 * GIB),
    }
    scheduler.validate_non_model_workload(model)
    assert instance.computed_resource_claim == recorded

    second, messages = await scheduler.find_candidate(
        None,
        config,
        model,
        [worker],
        [instance],
        exclude_instance_id=instance.id,
        resource_view=ResourceView([instance]),
    )
    assert second is not None, messages
    assert instance.computed_resource_claim == recorded
    assert await scheduler.apply_candidate_to_instance(
        None, model, instance, second, commit=False, admission={instance.id: instance}
    )
    updated = instance.computed_resource_claim
    assert updated == second.computed_resource_claim
    assert updated.non_model_workload is non_model
    assert updated.cpu == (2 if non_model else None)
    assert updated.ram == 4 * GIB
    assert updated.gpu_type_selector is None
    assert recorded.ram == 3 * GIB


@pytest.mark.parametrize("role", [None, "decode"])
@pytest.mark.parametrize("disaggregation", [None, DisaggregationSpec(mode="vllm-nixl")])
def test_resource_record_excludes_role_and_pd_deployments(
    scheduling, role, disaggregation
):
    worker, _ = scheduling
    model = deployment(
        backend=BackendEnum.VLLM,
        backend_version=None,
        env={},
        roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
        disaggregation=disaggregation,
    )
    validate_roles(model)
    effective = role_effective_model(model, role)
    assert effective.roles == model.roles
    claim = ComputedResourceClaim(ram=2 * GIB, vram={0: GIB})
    candidate = ModelInstanceScheduleCandidate(worker, [0], claim)

    scheduler._snapshot_container_resources(effective, role, candidate)

    assert candidate.computed_resource_claim is claim
    assert claim.non_model_workload is None
    assert claim.cpu is None
    assert claim.gpu_type_selector is None


def test_resource_record_excludes_instance_whose_role_was_removed(scheduling):
    worker, _ = scheduling
    model = deployment(backend=BackendEnum.VLLM, env={}, roles=[])
    claim = ComputedResourceClaim(ram=2 * GIB, vram={0: GIB})
    candidate = ModelInstanceScheduleCandidate(worker, [0], claim)

    # A removed role's instance remains a role instance until it is retired.
    scheduler._snapshot_container_resources(model, "decode", candidate)

    assert candidate.computed_resource_claim is claim
    assert claim.non_model_workload is None


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["tokenizer", "model.gguf"])
async def test_evaluation_accepts_non_model_files_without_architecture_or_weight_parsing(
    config, scheduling, monkeypatch, tmp_path, filename
):
    worker, estimate = scheduling
    source = tmp_path / filename
    source.touch()
    model = ModelSpec(
        source="local_path",
        local_path=str(source),
        cluster_id=1,
        backend="Custom",
        image_name="test:frontend",
        run_command="python -m frontend",
        env={"GPUSTACK_NON_MODEL_WORKLOAD": "true"},
    )
    parsing = AsyncMock(side_effect=AssertionError("must not inspect model weights"))
    monkeypatch.setattr(scheduler, "evaluate_gguf_model", parsing)
    monkeypatch.setattr(scheduler, "evaluate_pretrained_config", parsing)
    monkeypatch.setattr(evaluator, "get_catalog_spec_by_source_key", parsing)
    result = await evaluator.evaluate_model(
        config, None, model, [worker], [], resource_view=ResourceView([])
    )
    assert result.compatible, result
    assert result.resource_claim.ram == 2 * GIB
    assert result.resource_claim.vram == 0
    estimate.assert_not_awaited()
    parsing.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,repo_field,filename_field,api_method",
    [
        (
            "huggingface",
            "huggingface_repo_id",
            "huggingface_filename",
            "HfApi.list_repo_files",
        ),
        (
            "model_scope",
            "model_scope_model_id",
            "model_scope_file_path",
            "HubApi.get_model_files",
        ),
    ],
)
async def test_non_model_gguf_filename_completion_keeps_zero_vram(
    config, scheduling, monkeypatch, source, repo_field, filename_field, api_method
):
    worker, estimate = scheduling
    filename = "model-Q4_K_M.gguf"
    files = [filename, "tokenizer.json"]
    list_files = MagicMock(
        return_value=files if source == "huggingface" else [{"Path": f} for f in files]
    )
    monkeypatch.setattr(f"gpustack.utils.hub.{api_method}", list_files)
    monkeypatch.setattr(evaluator, "is_repo_cached", lambda *_: True)
    parsing = AsyncMock(side_effect=AssertionError("must not inspect model weights"))
    monkeypatch.setattr(scheduler, "evaluate_gguf_model", parsing)
    monkeypatch.setattr(scheduler, "evaluate_pretrained_config", parsing)
    model = ModelSpec(
        source=source,
        **{repo_field: "test/frontend-GGUF"},
        cluster_id=1,
        backend="Custom",
        image_name="test:frontend",
        run_command="python -m frontend",
        env={"GPUSTACK_NON_MODEL_WORKLOAD": "true"},
    )

    result = await evaluator.evaluate_model(
        config, None, model, [worker], [], resource_view=ResourceView([])
    )

    assert result.compatible, result
    assert getattr(model, filename_field) == filename
    assert result.resource_claim.ram == 2 * GIB
    assert result.resource_claim.vram == 0
    list_files.assert_called_once()
    parsing.assert_not_awaited()
    estimate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields,error",
    [
        ({}, None),
        *[
            ({"backend": "Custom", **fields}, "image_name and run_command")
            for fields in (
                {},
                {"image_name": "test:frontend"},
                {"run_command": "python -m service"},
            )
        ],
        *[
            (
                {"env": {"GPUSTACK_NON_MODEL_WORKLOAD": "true", key: "0"}},
                key,
            )
            for key in (
                "GPUSTACK_MODEL_RAM_CLAIM",
                "GPUSTACK_MODEL_CPU_CLAIM",
                "GPUSTACK_MODEL_VRAM_CLAIM",
            )
        ],
        ({"gpu_selector": GPUSelector(gpu_ids=["missing:cuda:0"])}, "gpu_ids"),
        (
            {"gpu_selector": GPUSelector(gpus_per_replica=2)},
            "gpus_per_replica",
        ),
        (
            {"gpu_type_selector": GPUTypeSelector(type="test-slice")},
            "gpu_type_selector",
        ),
        (
            {"distributed_inference_across_workers": True},
            "distributed_inference_across_workers",
        ),
    ],
)
async def test_non_model_instance_analysis_validates_before_queueing(
    monkeypatch, fields, error
):
    model = deployment(**fields)
    instance = new_model_instance(
        1, "frontend", 1, state=ModelInstanceStateEnum.ANALYZING
    )
    instance.created_at = instance.updated_at = datetime.now(timezone.utc) - timedelta(
        minutes=5
    )
    instance_scheduler = scheduler.Scheduler.__new__(scheduler.Scheduler)
    instance_scheduler._queue = SimpleNamespace(put=AsyncMock())
    monkeypatch.setattr(InferenceBackend, "cached_all", AsyncMock(return_value=[]))
    monkeypatch.setattr(scheduler, "async_session", mock_async_session)
    monkeypatch.setattr(
        scheduler.ModelInstance, "one_by_id", AsyncMock(return_value=instance)
    )
    monkeypatch.setattr(scheduler.Model, "one_by_id", AsyncMock(return_value=model))
    worker_lookup = AsyncMock(side_effect=AssertionError("metadata is not required"))
    monkeypatch.setattr(scheduler.Worker, "all", worker_lookup)
    update = AsyncMock()
    monkeypatch.setattr(
        scheduler,
        "ModelInstanceService",
        MagicMock(return_value=SimpleNamespace(update=update)),
    )
    await instance_scheduler._evaluate_instance(instance)
    if error is None:
        instance_scheduler._queue.put.assert_awaited_once_with(instance)
        update.assert_not_awaited()
    else:
        instance_scheduler._queue.put.assert_not_awaited()
        assert instance.state == ModelInstanceStateEnum.ERROR
        assert error in instance.state_message
        update.assert_awaited_once_with(instance)
    worker_lookup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    [
        "GPUSTACK_MODEL_CPU_CLAIM",
        "GPUSTACK_MODEL_RAM_CLAIM",
        "GPUSTACK_MODEL_VRAM_CLAIM",
    ],
)
async def test_evaluation_rejects_invalid_resources_before_placement(
    config, monkeypatch, key
):
    find_candidate = AsyncMock(side_effect=AssertionError("invalid input"))
    monkeypatch.setattr(scheduler, "find_candidate", find_candidate)
    model = ModelSpec(
        source="local_path",
        local_path="/models/tokenizer",
        backend="Custom",
        image_name="test:frontend",
        run_command="python -m frontend",
        env={"GPUSTACK_NON_MODEL_WORKLOAD": "true", key: "0"},
    )
    result = await evaluator.evaluate_model(config, None, model, [], [])
    assert not result.compatible
    assert any(key in message for message in result.compatibility_messages)
    find_candidate.assert_not_awaited()
