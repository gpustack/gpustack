from datetime import datetime, timezone

import pytest

from gpustack.routes.workers import update_worker_data
from gpustack.schemas.workers import (
    GPUCoreInfo,
    GPUDeviceConfig,
    GPUDeviceStatus,
    GPUMaintenance,
    MemoryInfo,
    Worker,
    WorkerCreate,
    WorkerPublic,
    WorkerStatus,
)
from gpustack.utils.gpu_config import (
    get_gpu_device_config,
    get_gpu_labels,
    get_gpu_maintenance,
    is_gpu_in_maintenance,
    update_gpu_device_configs,
    validate_gpu_label_map,
)


def _gpu(index: int, uuid: str = "", gpu_type: str = "cuda") -> GPUDeviceStatus:
    return GPUDeviceStatus(
        vendor="nvidia",
        type=gpu_type,
        index=index,
        name=f"GPU-{index}",
        uuid=uuid,
    )


def _worker(devices=None, gpu_device_configs=None, name="worker-1") -> Worker:
    now = datetime.now(timezone.utc)
    return Worker(
        id=1,
        name=name,
        hostname="host-1",
        ip="192.0.2.1",
        ifname="eth0",
        port=10150,
        worker_uuid="worker-uuid-1",
        cluster_id=1,
        created_at=now,
        updated_at=now,
        status=WorkerStatus(gpu_devices=devices or []),
        gpu_device_configs=gpu_device_configs,
    )


def test_uuid_priority_survives_gpu_index_drift():
    gpu0 = _gpu(0, uuid="GPU-AAA")
    configs = update_gpu_device_configs(
        None,
        gpu0,
        labels={"tier": "high"},
        labels_set=True,
        maintenance=GPUMaintenance(enabled=True, message="Xid 79"),
        maintenance_set=True,
    )
    assert "uuid:GPU-AAA" in configs

    # Simulate index shift where GPU-AAA moves to index 1 and GPU-BBB takes index 0.
    drifted_a = _gpu(1, uuid="GPU-AAA")
    drifted_b = _gpu(0, uuid="GPU-BBB")
    worker = _worker(devices=[drifted_b, drifted_a], gpu_device_configs=configs)

    assert is_gpu_in_maintenance(worker, drifted_a) is True
    assert get_gpu_maintenance(worker, drifted_a).message == "Xid 79"
    assert get_gpu_labels(worker, drifted_a) == {"tier": "high"}

    assert is_gpu_in_maintenance(worker, drifted_b) is False
    assert get_gpu_labels(worker, drifted_b) == {}


def test_slot_fallback_when_uuid_missing_and_promotes_when_uuid_appears():
    no_uuid_gpu = _gpu(0, uuid="", gpu_type="cann")
    configs = update_gpu_device_configs(
        None,
        no_uuid_gpu,
        labels={"pool": "ascend"},
        labels_set=True,
    )
    assert list(configs.keys()) == ["slot:cann:0"]

    # When driver later reports a UUID, lookup still finds the slot entry and
    # subsequent updates promote it to the UUID key without duplicates.
    with_uuid_gpu = _gpu(0, uuid="NPU-001", gpu_type="cann")
    assert get_gpu_device_config(configs, with_uuid_gpu).labels == {"pool": "ascend"}

    promoted = update_gpu_device_configs(
        configs,
        with_uuid_gpu,
        maintenance=GPUMaintenance(enabled=True, message="ECC"),
        maintenance_set=True,
    )
    assert list(promoted.keys()) == ["uuid:NPU-001"]
    assert promoted["uuid:NPU-001"].labels == {"pool": "ascend"}
    assert promoted["uuid:NPU-001"].maintenance.enabled is True


def test_clearing_labels_and_maintenance_prunes_empty_entry():
    gpu0 = _gpu(0, uuid="GPU-AAA")
    configs = update_gpu_device_configs(
        None,
        gpu0,
        labels={"tier": "prod"},
        labels_set=True,
        maintenance=GPUMaintenance(enabled=True, message="check"),
        maintenance_set=True,
    )
    configs = update_gpu_device_configs(
        configs,
        gpu0,
        labels={},
        labels_set=True,
        maintenance=GPUMaintenance(enabled=False),
        maintenance_set=True,
    )
    assert configs == {}


def test_worker_public_merges_gpu_configs_and_excludes_raw_map():
    gpu0 = _gpu(0, uuid="GPU-AAA")
    gpu1 = _gpu(1, uuid="GPU-BBB")
    configs = {
        "uuid:GPU-AAA": GPUDeviceConfig(
            uuid="GPU-AAA",
            type="cuda",
            index=0,
            labels={"biz": "search"},
            maintenance=GPUMaintenance(enabled=True, message="ECC error"),
        )
    }
    worker = _worker(devices=[gpu0, gpu1], gpu_device_configs=configs, name="renamed")
    public = WorkerPublic.model_validate(worker.model_dump())

    assert public.status.gpu_devices[0].labels == {"biz": "search"}
    assert public.status.gpu_devices[0].maintenance.enabled is True
    assert public.status.gpu_devices[0].maintenance.message == "ECC error"
    assert public.status.gpu_devices[1].labels == {}
    assert public.status.gpu_devices[1].maintenance is None
    assert "gpu_device_configs" not in public.model_dump()


def test_worker_public_validates_worker_instance_directly():
    gpu0 = GPUDeviceStatus(
        vendor="nvidia",
        type="cuda",
        index=0,
        name="GPU-0",
        uuid="GPU-AAA",
        core=GPUCoreInfo(total=108, utilization_rate=10.0),
        memory=MemoryInfo(total=80 * 1024**3, used=1024),
    )
    configs = {
        "uuid:GPU-AAA": GPUDeviceConfig(
            uuid="GPU-AAA",
            type="cuda",
            index=0,
            labels={"tier": "prod"},
            maintenance=GPUMaintenance(enabled=True, message="Xid 79"),
        )
    }
    worker = _worker(devices=[gpu0], gpu_device_configs=configs)

    # Validates directly from the Worker/GPUDeviceStatus instances as watch streams do.
    public = WorkerPublic.model_validate(worker)

    assert public.status.gpu_devices[0].labels == {"tier": "prod"}
    assert public.status.gpu_devices[0].maintenance.enabled is True
    assert public.status.gpu_devices[0].maintenance.message == "Xid 79"
    assert public.status.gpu_devices[0].core.total == 108
    assert "gpu_device_configs" not in public.model_dump()


def test_worker_reregistration_preserves_gpu_device_configs():
    gpu0 = _gpu(0, uuid="GPU-AAA")
    configs = {
        "uuid:GPU-AAA": GPUDeviceConfig(
            uuid="GPU-AAA",
            type="cuda",
            index=0,
            labels={"tier": "prod"},
            maintenance=GPUMaintenance(enabled=True, message="Xid"),
        )
    }
    existing = _worker(devices=[gpu0], gpu_device_configs=configs)
    incoming = WorkerCreate(
        name="worker-1",
        hostname="host-1",
        ip="192.0.2.1",
        ifname="eth0",
        port=10150,
        worker_uuid="worker-uuid-1",
        cluster_id=1,
        labels={"env": "prod"},
        status=WorkerStatus(gpu_devices=[gpu0]),
    )
    merged = update_worker_data(incoming, existing=existing)
    assert merged.gpu_device_configs == configs


@pytest.mark.parametrize(
    "bad_labels",
    [
        {"": "val"},
        {"a=b": "val"},
    ],
)
def test_validate_gpu_label_map_rejects_invalid_keys(bad_labels):
    with pytest.raises(ValueError):
        validate_gpu_label_map(bad_labels)
