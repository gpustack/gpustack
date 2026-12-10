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
