from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from gpustack_runtime.detector import ManufacturerEnum

from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.policies.worker_filters.gpu_schedulability_filter import (
    GPUSchedulabilityFilter,
    candidate_gpus_admitted,
)
from gpustack.policies.worker_filters.label_matching_filter import LabelMatchingFilter
from gpustack.scheduler.evaluator import candidate_gpus, evaluate_environment
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    GPUSelector,
    GPUTypeSelector,
    Model,
    ModelInstanceSubordinateWorker,
    RoleSpec,
)
from gpustack.schemas.workers import (
    GPUDeviceConfig,
    GPUDeviceStatus,
    GPUMaintenance,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server.cluster_accelerators import cluster_vendors
from gpustack.server.model_revisions import _normalize_spec


def _gpu(index: int, uuid: str, vendor: str = "nvidia", gpu_type: str = "cuda"):
    return GPUDeviceStatus(
        vendor=vendor,
        type=gpu_type,
        index=index,
        name=f"GPU-{index}",
        uuid=uuid,
        memory=MemoryInfo(total=80 * 1024**3, used=0),
    )


def _worker(
    worker_id: int,
    name: str,
    devices,
    *,
    labels=None,
    gpu_device_configs=None,
    cluster_id: int = 1,
) -> Worker:
    now = datetime.now(timezone.utc)
    return Worker(
        id=worker_id,
        name=name,
        hostname=name,
        ip=f"192.0.2.{worker_id}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"worker-uuid-{worker_id}",
        cluster_id=cluster_id,
        state=WorkerStateEnum.READY,
        labels=labels or {},
        created_at=now,
        updated_at=now,
        status=WorkerStatus(gpu_devices=devices),
        gpu_device_configs=gpu_device_configs,
    )


def _model(**kwargs) -> Model:
    defaults = dict(
        id=1,
        name="test-model",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="vLLM",
        replicas=1,
    )
    defaults.update(kwargs)
    return Model(**defaults)


@pytest.mark.asyncio
async def test_single_gpu_maintenance_keeps_healthy_gpus_on_same_worker():
    devices = [_gpu(i, f"GPU-{i}") for i in range(8)]
    worker = _worker(
        1,
        "w1",
        devices,
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(
                uuid="GPU-0",
                type="cuda",
                index=0,
                maintenance=GPUMaintenance(enabled=True, message="Xid 79"),
            )
        },
    )
    kept, messages = await GPUSchedulabilityFilter(_model()).filter([worker])

    assert len(kept) == 1
    assert [g.index for g in kept[0].status.gpu_devices] == [1, 2, 3, 4, 5, 6, 7]
    # Original worker instance is not mutated.
    assert len(worker.status.gpu_devices) == 8
    assert any("maintenance" in msg for msg in messages)


@pytest.mark.asyncio
async def test_all_gpus_in_maintenance_excludes_gpu_workload_but_keeps_cpu_only():
    devices = [_gpu(0, "GPU-0"), _gpu(1, "GPU-1")]
    worker = _worker(
        1,
        "w1",
        devices,
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(
                uuid="GPU-0",
                maintenance=GPUMaintenance(enabled=True),
            ),
            "uuid:GPU-1": GPUDeviceConfig(
                uuid="GPU-1",
                maintenance=GPUMaintenance(enabled=True),
            ),
        },
    )
    gpu_kept, _ = await GPUSchedulabilityFilter(_model(), cpu_only=False).filter(
        [worker]
    )
    assert gpu_kept == []

    cpu_kept, _ = await GPUSchedulabilityFilter(_model(), cpu_only=True).filter(
        [worker]
    )
    assert len(cpu_kept) == 1
    assert cpu_kept[0].id == 1


@pytest.mark.asyncio
async def test_gpu_label_selector_is_independent_from_worker_labels():
    worker_a = _worker(
        1,
        "w1",
        [_gpu(0, "GPU-A0"), _gpu(1, "GPU-A1")],
        labels={"zone": "az1"},
        gpu_device_configs={
            "uuid:GPU-A0": GPUDeviceConfig(
                uuid="GPU-A0", labels={"tier": "high", "biz": "search"}
            )
        },
    )
    worker_b = _worker(
        2,
        "w2",
        [_gpu(0, "GPU-B0")],
        labels={"zone": "az2"},
        gpu_device_configs={
            "uuid:GPU-B0": GPUDeviceConfig(uuid="GPU-B0", labels={"tier": "high"})
        },
    )

    # Worker label 'zone=az1' is not inherited by GPU label_selector.
    model_inherit_check = _model(
        gpu_selector=GPUSelector(label_selector={"zone": "az1"})
    )
    kept, _ = await GPUSchedulabilityFilter(model_inherit_check).filter(
        [worker_a, worker_b]
    )
    assert kept == []

    # Combined worker_selector + gpu_selector.label_selector applies AND semantics.
    model_combined = _model(
        worker_selector={"zone": "az1"},
        gpu_selector=GPUSelector(label_selector={"tier": "high"}),
    )
    w_kept, _ = await LabelMatchingFilter(model_combined).filter([worker_a, worker_b])
    g_kept, _ = await GPUSchedulabilityFilter(model_combined).filter(w_kept)
    assert [w.name for w in g_kept] == ["w1"]
    assert [g.index for g in g_kept[0].status.gpu_devices] == [0]


@pytest.mark.asyncio
async def test_manual_gpu_ids_hitting_maintenance_reports_specific_gpu_reason():
    worker = _worker(
        1,
        "w1",
        [_gpu(0, "GPU-0"), _gpu(1, "GPU-1")],
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(
                uuid="GPU-0",
                maintenance=GPUMaintenance(enabled=True, message="ECC uncorrectable"),
            )
        },
    )
    model = _model(gpu_selector=GPUSelector(gpu_ids=["w1:cuda:0"]))
    kept, messages = await GPUSchedulabilityFilter(model).filter([worker])

    assert len(kept) == 1
    assert [g.index for g in kept[0].status.gpu_devices] == [1]
    assert any(
        "Selected GPU w1:cuda:0 is in maintenance mode (ECC uncorrectable)." in m
        for m in messages
    )


def test_candidate_gpus_admitted_blocks_concurrent_maintenance_or_label_change():
    primary = _worker(
        1,
        "w1",
        [_gpu(0, "GPU-0"), _gpu(1, "GPU-1")],
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(uuid="GPU-0", labels={"tier": "prod"}),
            "uuid:GPU-1": GPUDeviceConfig(
                uuid="GPU-1",
                labels={"tier": "prod"},
                maintenance=GPUMaintenance(enabled=True),
            ),
        },
    )
    subordinate = _worker(
        2,
        "w2",
        [_gpu(0, "GPU-20")],
        gpu_device_configs={
            "uuid:GPU-20": GPUDeviceConfig(uuid="GPU-20", labels={"tier": "staging"})
        },
    )
    model = _model(
        gpu_selector=GPUSelector(label_selector={"tier": "prod"}),
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                gpu_selector=GPUSelector(label_selector={"tier": "prod"}),
            )
        ],
    )
    workers_by_id = {1: primary, 2: subordinate}

    ok_candidate = ModelInstanceScheduleCandidate(
        worker=primary,
        gpu_indexes=[0],
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(vram={0: 1024}),
    )
    assert candidate_gpus_admitted(workers_by_id, model, ok_candidate) is True

    maint_candidate = ModelInstanceScheduleCandidate(
        worker=primary,
        gpu_indexes=[1],
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(vram={1: 1024}),
    )
    assert (
        candidate_gpus_admitted(workers_by_id, model, maint_candidate, role="prefill")
        is False
    )

    bad_sub_candidate = ModelInstanceScheduleCandidate(
        worker=primary,
        gpu_indexes=[0],
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(vram={0: 1024}),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                worker_name="w2",
                worker_ip="192.0.2.2",
                worker_ifname="eth0",
                gpu_type="cuda",
                gpu_indexes=[0],
            )
        ],
    )
    assert candidate_gpus_admitted(workers_by_id, model, bad_sub_candidate) is False


def test_evaluator_candidate_gpus_excludes_maintenance_and_applies_label_selector():
    worker = _worker(
        1,
        "w1",
        [_gpu(0, "GPU-0"), _gpu(1, "GPU-1"), _gpu(2, "GPU-2")],
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(
                uuid="GPU-0",
                labels={"tier": "a"},
                maintenance=GPUMaintenance(enabled=True),
            ),
            "uuid:GPU-1": GPUDeviceConfig(uuid="GPU-1", labels={"tier": "a"}),
            "uuid:GPU-2": GPUDeviceConfig(uuid="GPU-2", labels={"tier": "b"}),
        },
    )
    model = _model(gpu_selector=GPUSelector(label_selector={"tier": "a"}))
    gpus = candidate_gpus(model, [worker])
    assert [g.index for g in gpus] == [1]


@pytest.mark.asyncio
async def test_cluster_vendors_excludes_gpus_in_maintenance(monkeypatch):
    worker = _worker(
        1,
        "w1",
        [
            _gpu(0, "GPU-0", vendor="nvidia", gpu_type="cuda"),
            _gpu(1, "GPU-1", vendor="amd", gpu_type="rocm"),
        ],
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(
                uuid="GPU-0", maintenance=GPUMaintenance(enabled=True)
            )
        },
    )
    monkeypatch.setattr(Worker, "all_by_fields", AsyncMock(return_value=[worker]))
    vendors = await cluster_vendors(AsyncMock(), cluster_id=1)
    assert vendors == {"amd"}


def test_gpu_selector_rejects_mutual_exclusion_and_invalid_keys():
    with pytest.raises(ValueError, match="mutually exclusive"):
        GPUSelector(gpu_ids=["w1:cuda:0"], label_selector={"tier": "a"})

    with pytest.raises(ValueError, match="non-empty"):
        GPUSelector(label_selector={"": "a"})

    with pytest.raises(ValueError, match="cannot contain '='"):
        GPUSelector(label_selector={"a=b": "c"})

    # Valid combination: gpus_per_replica + label_selector
    sel = GPUSelector(gpus_per_replica=2, label_selector={"tier": "a"})
    assert sel.gpus_per_replica == 2
    assert sel.label_selector == {"tier": "a"}


def test_model_revision_normalizes_empty_gpu_label_selector():
    spec = {
        "worker_selector": {},
        "gpu_selector": {"gpus_per_replica": 1, "label_selector": {}},
    }
    _normalize_spec(spec, "my-model")
    assert spec["gpu_selector"]["label_selector"] is None


def test_candidate_gpus_admitted_fails_closed_when_worker_status_missing():
    worker_no_status = _worker(1, "w1", [_gpu(0, "GPU-0")]).model_copy(
        update={"status": None}
    )
    worker_no_devices = _worker(2, "w2", None)
    model = _model()
    candidate = ModelInstanceScheduleCandidate(
        worker=worker_no_status,
        gpu_indexes=[0],
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(vram={0: 1024}),
    )
    assert candidate_gpus_admitted({1: worker_no_status}, model, candidate) is False

    candidate_no_devices = ModelInstanceScheduleCandidate(
        worker=worker_no_devices,
        gpu_indexes=[0],
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(vram={0: 1024}),
    )
    assert (
        candidate_gpus_admitted({2: worker_no_devices}, model, candidate_no_devices)
        is False
    )


def test_candidate_gpus_admitted_rechecks_gpu_type_selector_maintenance():
    all_maint = _worker(
        1,
        "w1",
        [_gpu(0, "GPU-0"), _gpu(1, "GPU-1")],
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(
                uuid="GPU-0", maintenance=GPUMaintenance(enabled=True)
            ),
            "uuid:GPU-1": GPUDeviceConfig(
                uuid="GPU-1", maintenance=GPUMaintenance(enabled=True)
            ),
        },
    )
    partial_maint = _worker(
        2,
        "w2",
        [_gpu(0, "GPU-20"), _gpu(1, "GPU-21")],
        gpu_device_configs={
            "uuid:GPU-20": GPUDeviceConfig(
                uuid="GPU-20", maintenance=GPUMaintenance(enabled=True)
            ),
        },
    )
    model = _model(gpu_type_selector=GPUTypeSelector(type="a100-slice"))

    cand_all_maint = ModelInstanceScheduleCandidate(
        worker=all_maint,
        gpu_indexes=None,
        computed_resource_claim=ComputedResourceClaim(),
    )
    assert candidate_gpus_admitted({1: all_maint}, model, cand_all_maint) is False

    cand_partial = ModelInstanceScheduleCandidate(
        worker=partial_maint,
        gpu_indexes=None,
        computed_resource_claim=ComputedResourceClaim(),
    )
    assert candidate_gpus_admitted({2: partial_maint}, model, cand_partial) is True

    # An unrelated healthy GPU of another type must not admit a candidate whose
    # target gpu_type is in maintenance.
    mixed_worker = _worker(
        3,
        "w3",
        [
            _gpu(0, "GPU-30", vendor="nvidia", gpu_type="cuda"),
            _gpu(1, "GPU-31", vendor="amd", gpu_type="rocm"),
        ],
        gpu_device_configs={
            "uuid:GPU-30": GPUDeviceConfig(
                uuid="GPU-30", maintenance=GPUMaintenance(enabled=True)
            ),
        },
    )
    cand_mixed_cuda = ModelInstanceScheduleCandidate(
        worker=mixed_worker,
        gpu_indexes=None,
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(),
    )
    assert candidate_gpus_admitted({3: mixed_worker}, model, cand_mixed_cuda) is False


@pytest.mark.asyncio
async def test_gpu_label_selector_message_excludes_maintenance_and_zero_gpu_workers():
    worker_with_gpus = _worker(
        1,
        "w1",
        [_gpu(0, "GPU-0"), _gpu(1, "GPU-1"), _gpu(2, "GPU-2")],
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(
                uuid="GPU-0",
                labels={"tier": "prod"},
                maintenance=GPUMaintenance(enabled=True),
            ),
            "uuid:GPU-1": GPUDeviceConfig(uuid="GPU-1", labels={"tier": "prod"}),
            "uuid:GPU-2": GPUDeviceConfig(uuid="GPU-2", labels={"tier": "dev"}),
        },
    )
    cpu_worker = _worker(2, "w-cpu", [])

    model = _model(gpu_selector=GPUSelector(label_selector={"tier": "prod"}))
    kept, messages = await GPUSchedulabilityFilter(model).filter(
        [worker_with_gpus, cpu_worker]
    )
    assert [w.name for w in kept] == ["w1"]
    assert [g.index for g in kept[0].status.gpu_devices] == [1]
    assert any("Matched 1/2 GPUs by GPU label selector" in m for m in messages)

    # When every non-maintenance GPU matches, a 0-GPU worker does not emit
    # a GPU label selector mismatch message.
    all_matching_worker = _worker(
        3,
        "w3",
        [_gpu(0, "GPU-30")],
        gpu_device_configs={
            "uuid:GPU-30": GPUDeviceConfig(uuid="GPU-30", labels={"tier": "prod"})
        },
    )
    kept2, messages2 = await GPUSchedulabilityFilter(model).filter(
        [all_matching_worker, cpu_worker]
    )
    assert [w.name for w in kept2] == ["w3"]
    assert not any("GPU label selector" in m for m in messages2)


@pytest.mark.asyncio
async def test_evaluate_environment_excludes_maintenance_and_label_filtered_gpus():
    ascend_gpu = _gpu(0, "NPU-0", vendor=ManufacturerEnum.ASCEND.value, gpu_type="cann")
    worker_maint = _worker(
        1,
        "w-npu",
        [ascend_gpu],
        gpu_device_configs={
            "uuid:NPU-0": GPUDeviceConfig(
                uuid="NPU-0",
                labels={"pool": "npu"},
                maintenance=GPUMaintenance(enabled=True),
            )
        },
    )
    mindie_model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="org/model",
        backend=BackendEnum.ASCEND_MINDIE,
    )
    ok, msgs = await evaluate_environment(mindie_model, [worker_maint])
    assert ok is False
    assert any("Ascend NPUs" in m for m in msgs)

    # Draft PD ModelSpec excludes non-matching label_selector GPUs per role.
    worker_labeled = _worker(
        2,
        "w-npu-2",
        [ascend_gpu],
        gpu_device_configs={
            "uuid:NPU-0": GPUDeviceConfig(uuid="NPU-0", labels={"pool": "other"})
        },
    )
    pd_mindie = ModelSpec(
        source="huggingface",
        huggingface_repo_id="org/model",
        backend=BackendEnum.ASCEND_MINDIE,
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                gpu_selector=GPUSelector(label_selector={"pool": "npu"}),
            )
        ],
    )
    ok_pd, msgs_pd = await evaluate_environment(pd_mindie, [worker_labeled])
    assert ok_pd is False
    assert any("Ascend NPUs" in m for m in msgs_pd)

    # SGLang evaluates against schedulable GPUs so a maintenance SM75 GPU does
    # not reject a healthy SM80 GPU.
    sm75 = _gpu(0, "GPU-T4").model_copy(update={"compute_capability": "7.5"})
    sm80 = _gpu(1, "GPU-A100").model_copy(update={"compute_capability": "8.0"})
    sglang_worker = _worker(
        3,
        "w-nv",
        [sm75, sm80],
        gpu_device_configs={
            "uuid:GPU-T4": GPUDeviceConfig(
                uuid="GPU-T4", maintenance=GPUMaintenance(enabled=True)
            ),
        },
    )
    sglang_model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
    )
    ok_sg, _ = await evaluate_environment(sglang_model, [sglang_worker])
    assert ok_sg is True


def test_sglang_get_min_gpu_sum_handles_label_selector_with_gpus_per_replica():
    from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
        MemFractionStaticCalculator,
    )

    calc = object.__new__(MemFractionStaticCalculator)
    calc._model = _model(
        backend=BackendEnum.SGLANG,
        gpu_selector=GPUSelector(
            label_selector={"tier": "prod"},
            gpus_per_replica=2,
        ),
    )
    calc._selected_gpu_indexes_by_gpu_type_and_worker = {}
    calc._gpu_type = "cuda"

    worker = _worker(1, "w1", [_gpu(0, "GPU-0"), _gpu(1, "GPU-1")])
    assert calc._get_min_gpu_sum([worker]) == 80 * 1024**3


def test_pd_mode_resolver_excludes_maintenance_and_applies_gpu_label_selector():
    from gpustack.schemas.models import DisaggregationSpec, ModelSpecBase
    from gpustack.server.pd.mode_resolver import (
        _worker_accelerators,
        _workers_for_role,
    )

    worker = _worker(
        1,
        "w1",
        [
            _gpu(0, "GPU-0", vendor="nvidia", gpu_type="cuda"),
            _gpu(1, "GPU-1", vendor="amd", gpu_type="rocm"),
        ],
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(
                uuid="GPU-0",
                labels={"tier": "prod"},
                maintenance=GPUMaintenance(enabled=True),
            ),
            "uuid:GPU-1": GPUDeviceConfig(
                uuid="GPU-1",
                labels={"tier": "staging"},
            ),
        },
    )

    # _worker_accelerators excludes maintenance GPUs.
    accel_indexes = [dev.index for _, dev, _ in _worker_accelerators([worker])]
    assert accel_indexes == [1]

    prefill = RoleSpec(
        name="prefill",
        replicas=1,
        gpu_selector=GPUSelector(label_selector={"tier": "staging"}),
    )
    decode = RoleSpec(
        name="decode",
        replicas=1,
        gpu_selector=GPUSelector(label_selector={"tier": "prod"}),
    )
    spec = ModelSpecBase(
        name="pd-model",
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[prefill, decode],
    )

    # Prefill matches only GPU-1 (staging); decode matches nothing because GPU-0 is in maintenance.
    prefill_workers = _workers_for_role(spec, prefill, [worker])
    assert len(prefill_workers) == 1
    assert [g.index for g in prefill_workers[0].status.gpu_devices] == [1]
    assert _workers_for_role(spec, decode, [worker]) == []


def test_pd_mode_resolver_excludes_maintenance_pinned_gpu_id():
    from gpustack.schemas.models import DisaggregationSpec, ModelSpecBase
    from gpustack.server.pd.mode_resolver import _workers_for_role

    worker = _worker(
        1,
        "w1",
        [
            _gpu(0, "GPU-0", vendor="nvidia", gpu_type="cuda"),
            _gpu(1, "GPU-1", vendor="nvidia", gpu_type="cuda"),
        ],
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(
                uuid="GPU-0",
                maintenance=GPUMaintenance(enabled=True),
            ),
        },
    )

    pinned_maint = RoleSpec(
        name="prefill",
        replicas=1,
        gpu_selector=GPUSelector(gpu_ids=["w1:cuda:0"]),
    )
    pinned_healthy = RoleSpec(
        name="decode",
        replicas=1,
        gpu_selector=GPUSelector(gpu_ids=["w1:cuda:1"]),
    )
    spec = ModelSpecBase(
        name="pd-pin",
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[pinned_maint, pinned_healthy],
    )

    assert _workers_for_role(spec, pinned_maint, [worker]) == []
    decode_workers = _workers_for_role(spec, pinned_healthy, [worker])
    assert len(decode_workers) == 1
    assert [g.index for g in decode_workers[0].status.gpu_devices] == [1]


def test_candidate_gpus_admitted_enforces_gpu_type_selector_card_count():
    from gpustack.schemas.models import GPUTypeSelector

    # Two-card whole-card InstanceType claim must be rejected when only one healthy GPU remains.
    worker_one_healthy = _worker(
        1,
        "w1",
        [_gpu(0, "GPU-0"), _gpu(1, "GPU-1")],
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(
                uuid="GPU-0", maintenance=GPUMaintenance(enabled=True)
            )
        },
    )
    model = _model(gpu_type_selector=GPUTypeSelector(type="h100-pool"))
    two_card_candidate = ModelInstanceScheduleCandidate(
        worker=worker_one_healthy,
        gpu_indexes=None,
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(
            vram={0: 40 * 1024**3, 1: 40 * 1024**3}
        ),
        eligible_gpu_indexes_by_worker={1: [0, 1]},
    )
    assert (
        candidate_gpus_admitted({1: worker_one_healthy}, model, two_card_candidate)
        is False
    )

    # With both GPUs healthy, the two-card claim is admitted.
    worker_two_healthy = _worker(1, "w1", [_gpu(0, "GPU-0"), _gpu(1, "GPU-1")])
    assert (
        candidate_gpus_admitted({1: worker_two_healthy}, model, two_card_candidate)
        is True
    )

    # Pool-scoped eligible indexes prevent a healthy non-pool GPU from masking a maintenance pool GPU.
    single_pool_candidate = ModelInstanceScheduleCandidate(
        worker=worker_one_healthy,
        gpu_indexes=None,
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(vram={0: 40 * 1024**3}),
        eligible_gpu_indexes_by_worker={1: [0]},
    )
    assert (
        candidate_gpus_admitted({1: worker_one_healthy}, model, single_pool_candidate)
        is False
    )


def test_worker_backend_sets_preferred_index_for_vgpu_when_maintenance_present(
    monkeypatch,
):
    from types import SimpleNamespace
    from gpustack_runtime.deployer import WorkloadPlan
    from gpustack.schemas.models import GPUTypeSelector, ModelInstance
    from gpustack.schemas.workers import (
        GPUDeviceStatusPublic,
        WorkerPublic,
        WorkerPublicStatus,
    )
    from gpustack.worker.backends import base as backend_base

    monkeypatch.setattr(
        backend_base,
        "transform_workload_plan",
        lambda _cfg, plan, _reg: plan,
    )
    monkeypatch.setattr(backend_base, "get_model_instance_workloads", lambda _mi: None)
    monkeypatch.setattr(backend_base, "pod_log_labels", lambda *_args: {})
    monkeypatch.setattr(
        backend_base.InferenceServer, "_leave_unless_wanted", lambda self: None
    )

    worker_with_maint = WorkerPublic.model_validate(
        {
            "id": 1,
            "name": "w1",
            "hostname": "w1",
            "ip": "10.0.0.1",
            "ifname": "eth0",
            "port": 10150,
            "cluster_id": 1,
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "status": WorkerPublicStatus(
                gpu_devices=[
                    GPUDeviceStatusPublic(
                        index=0,
                        name="NVIDIA H100",
                        vendor="nvidia",
                        type="cuda",
                        uuid="GPU-0",
                        maintenance=GPUMaintenance(enabled=True),
                    ),
                    GPUDeviceStatusPublic(
                        index=1,
                        name="NVIDIA H100",
                        vendor="nvidia",
                        type="cuda",
                        uuid="GPU-1",
                    ),
                ]
            ),
        }
    )

    class _StubServer(backend_base.InferenceServer):
        def start(self):
            pass

    server = object.__new__(_StubServer)
    server._worker = worker_with_maint
    server._config = SimpleNamespace()
    server._fallback_registry = None
    server._model = _model(gpu_type_selector=GPUTypeSelector(type="h100-pool"))
    server._model_instance = ModelInstance(
        id=1,
        name="mi-1",
        model_id=1,
        model_name="m",
        worker_id=1,
        gpu_type="cuda",
    )

    plan = WorkloadPlan(name="w-plan", containers=[])
    transformed = server._transform_workload_plan(plan)
    assert transformed.instance_type == "h100-pool"
    assert transformed.annotations == {
        "device.gpustack.ai/accelerator.preferred-index": "1"
    }

    # Without a known gpu_type on the instance, no preferred-index annotation is added.
    server._model_instance.gpu_type = None
    plan_unknown_type = WorkloadPlan(name="w-plan-unknown", containers=[])
    transformed_unknown = server._transform_workload_plan(plan_unknown_type)
    assert not transformed_unknown.annotations

    # Without any maintenance GPU on the worker, no preferred-index annotation is added.
    server._model_instance.gpu_type = "cuda"
    worker_with_maint.status.gpu_devices[0].maintenance = None
    plan_clean = WorkloadPlan(name="w-plan-clean", containers=[])
    transformed_clean = server._transform_workload_plan(plan_clean)
    assert not transformed_clean.annotations


@pytest.mark.asyncio
async def test_group_solver_retries_constrained_role_first():
    from types import SimpleNamespace
    from gpustack.scheduler.group_solver import (
        GatherRequest,
        GroupPlacement,
        RoleDemand,
        solve_group_placement,
    )
    from gpustack.topology.tree import build_topology, layer_names

    # Single worker with 2 cards: card 0 (prefill-only) and card 1 (unlabeled).
    # Decode can land on either card and greedily picks card 0 first, starving prefill.
    root = build_topology([], [SimpleNamespace(id=1, name="w1", labels={})])
    scopes = layer_names([])

    async def capacity(role, worker_ids, placed):
        used_cards = set()
        for entry in placed:
            if entry.role == "prefill":
                used_cards.add(0)
            else:
                for card in (0, 1):
                    if card not in used_cards:
                        used_cards.add(card)
                        break
        if role == "prefill":
            free = 0 if 0 in used_cards else 1
        else:
            free = len({0, 1} - used_cards)
        return {wid: free for wid in worker_ids}

    result = await solve_group_placement(
        root,
        [
            RoleDemand(role="prefill", replicas=1, weight=1),
            RoleDemand(role="decode", replicas=1, weight=1),
        ],
        capacity,
        scopes,
        GatherRequest(layer=None, must=False),
    )

    assert isinstance(result, GroupPlacement)
    assert list(result.assignments.keys()) == ["prefill", "decode"]
    assert result.assignments == {"prefill": [1], "decode": [1]}


def test_label_selector_skips_cpu_only_fallback_in_gguf_and_admission():
    from gpustack.policies.candidate_selectors.gguf_resource_fit_selector import (
        GGUFResourceFitSelector,
    )

    selector = object.__new__(GGUFResourceFitSelector)
    selector._model = _model(
        cpu_offloading=True,
        gpu_selector=GPUSelector(label_selector={"tier": "prod"}),
    )
    selector._selected_gpu_ids = []
    assert (
        selector._should_skip_for_manual_scheduling(
            selector.find_single_worker_cpu_candidates
        )
        is True
    )

    # Admission rejects a CPU-only (gpu_indexes=None) candidate when label_selector is set.
    worker = _worker(
        1,
        "w1",
        [_gpu(0, "GPU-0")],
        gpu_device_configs={
            "uuid:GPU-0": GPUDeviceConfig(uuid="GPU-0", labels={"tier": "prod"})
        },
    )
    cpu_candidate = ModelInstanceScheduleCandidate(
        worker=worker,
        gpu_indexes=None,
        computed_resource_claim=ComputedResourceClaim(ram=8 * 1024**3),
    )
    assert candidate_gpus_admitted({1: worker}, selector._model, cpu_candidate) is False


@pytest.mark.asyncio
async def test_custom_backend_selector_enforces_gpus_per_replica_and_no_cpu_fallback(
    monkeypatch,
):
    from gpustack.config.config import Config
    from gpustack.policies.candidate_selectors import (
        custom_backend_resource_fit_selector as custom_mod,
    )
    from gpustack.policies.resource_view import ResourceView

    worker = _worker(
        1,
        "w1",
        [
            _gpu(i, f"GPU-{i}").model_copy(
                update={
                    "memory": MemoryInfo(
                        total=24 * 1024**3,
                        used=0,
                        allocated=0,
                        is_unified_memory=False,
                    )
                }
            )
            for i in range(4)
        ],
    )
    from gpustack.schemas.workers import SystemReserved

    worker.status.memory = MemoryInfo(
        total=128 * 1024**3,
        used=0,
        allocated=0,
        is_unified_memory=False,
    )
    worker.system_reserved = SystemReserved(ram=0, vram=0)
    cfg = Config(data_dir="/tmp")

    async def _run(vram_gib: int, *, gpus_per_replica: int, cpu_offloading: bool):
        monkeypatch.setattr(
            custom_mod,
            "estimate_model_vram",
            AsyncMock(return_value=vram_gib * 1024**3),
        )
        model = _model(
            backend=BackendEnum.CUSTOM,
            cpu_offloading=cpu_offloading,
            gpu_selector=GPUSelector(
                label_selector={"tier": "prod"},
                gpus_per_replica=gpus_per_replica,
            ),
        )
        selector = custom_mod.CustomBackendResourceFitSelector(
            cfg,
            model,
            [],
            resource_view=ResourceView([]),
        )
        return await selector.select_candidates([worker])

    # 10 GiB with gpus_per_replica=2 gets exactly 2 GPUs, not 1.
    c_small = await _run(10, gpus_per_replica=2, cpu_offloading=True)
    assert len(c_small) == 1
    assert len(c_small[0].gpu_indexes) == 2

    # 30 GiB with gpus_per_replica=2 gets exactly 2 GPUs, not all 4.
    c_medium = await _run(30, gpus_per_replica=2, cpu_offloading=True)
    assert len(c_medium) == 1
    assert len(c_medium[0].gpu_indexes) == 2

    # 60 GiB exceeds 2x24 GiB and must not spill to 4 GPUs or fall back to CPU-only.
    c_large = await _run(60, gpus_per_replica=2, cpu_offloading=True)
    assert c_large == []

    # 30 GiB with gpus_per_replica=1 cannot spill into multi-GPU or fall back to CPU-only.
    c_single_overflow = await _run(30, gpus_per_replica=1, cpu_offloading=True)
    assert c_single_overflow == []
