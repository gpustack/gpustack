"""Unit tests for release hardware inventory classification."""

from unittest.mock import Mock

from e2e.utils.evidence import inspect_hardware
from e2e.utils.release_matrix import ExecutionTarget, HardwareRequirements
from e2e.utils.targets import EngineTarget


def _target(**overrides) -> EngineTarget:
    values = {
        "engine": "vLLM",
        "engine_version": "0.32.0",
        "accelerator": "cuda",
        "accelerator_version": "12.9",
        "platform": "linux/amd64",
    }
    values.update(overrides)
    return EngineTarget(**values)


def _execution_target(target, min_gpus=1, per_worker=1):
    return ExecutionTarget(
        engine_target=target,
        case_id="case-a",
        nodeid="tests/a.py::test_a",
        hardware=HardwareRequirements(
            min_gpus=min_gpus,
            min_gpus_per_worker=per_worker,
        ),
    )


def _worker(devices=None, **overrides):
    worker = {
        "id": 7,
        "name": "worker-a",
        "state": "ready",
        "status": {
            "hostname": "host-a",
            "kernel": {"name": "Linux", "architecture": "x86_64"},
            "gpu_devices": (
                [
                    {
                        "uuid": "GPU-a",
                        "name": "NVIDIA H100",
                        "type": "cuda",
                        "driver_version": "575.57.08",
                        "runtime_version": "12.9",
                        "compute_capability": "9.0",
                    }
                ]
                if devices is None
                else devices
            ),
        },
    }
    worker.update(overrides)
    return worker


def _client(workers):
    client = Mock()
    client.list_workers.return_value = {"items": workers}
    return client


def test_matching_hardware_passes_preflight():
    target = _target()
    result = inspect_hardware(_client([_worker()]), [_execution_target(target)])

    assert result["status"] == "PASS"
    assert result["workers"][0]["devices"][0]["uuid"] == "GPU-a"
    assert result["missing"] == []


def test_complete_inventory_without_a_matching_device_is_no_hardware():
    target = _target()
    worker = _worker(devices=[{"name": "Other", "type": "rocm"}])

    result = inspect_hardware(_client([worker]), [_execution_target(target)])

    assert result["status"] == "NO_HARDWARE"
    assert result["missing"][0]["case_id"] == "case-a"


def test_empty_worker_inventory_is_no_hardware():
    target = _target()

    result = inspect_hardware(_client([]), [_execution_target(target)])

    assert result["status"] == "NO_HARDWARE"
    assert result["ready_workers"] == 0


def test_unavailable_worker_inventory_is_inconclusive():
    target = _target()
    client = Mock()
    client.list_workers.side_effect = RuntimeError("API unavailable")

    result = inspect_hardware(client, [_execution_target(target)])

    assert result["status"] == "INCONCLUSIVE"
    assert "API unavailable" in result["reason"]


def test_malformed_worker_inventory_is_inconclusive():
    target = _target()

    result = inspect_hardware(_client(["not-a-worker"]), [_execution_target(target)])

    assert result["status"] == "INCONCLUSIVE"
    assert "not an object" in result["reason"]


def test_incomplete_platform_inventory_is_inconclusive():
    target = _target()
    worker = _worker()
    worker["status"]["kernel"]["architecture"] = ""

    result = inspect_hardware(_client([worker]), [_execution_target(target)])

    assert result["status"] == "INCONCLUSIVE"
    assert "platform inventory" in result["reason"]


def test_missing_required_driver_evidence_is_inconclusive():
    target = _target(host_driver_version="575.57.08")
    worker = _worker()
    del worker["status"]["gpu_devices"][0]["driver_version"]

    result = inspect_hardware(_client([worker]), [_execution_target(target)])

    assert result["status"] == "INCONCLUSIVE"
    assert "driver_version" in result["reason"]


def test_per_worker_gpu_count_is_checked():
    target = _target(accelerator="rocm", accelerator_version="6.4")
    devices = [
        {"name": "AMD GPU 0", "type": "rocm"},
        {"name": "AMD GPU 1", "type": "rocm"},
    ]
    execution_target = _execution_target(target, min_gpus=2, per_worker=2)

    insufficient = inspect_hardware(
        _client([_worker(devices=devices[:1])]), [execution_target]
    )
    sufficient = inspect_hardware(
        _client([_worker(devices=devices)]), [execution_target]
    )

    assert insufficient["status"] == "NO_HARDWARE"
    assert sufficient["status"] == "PASS"


def test_platform_mismatch_is_no_hardware_when_inventory_is_complete():
    target = _target(platform="linux/arm64")

    result = inspect_hardware(_client([_worker()]), [_execution_target(target)])

    assert result["status"] == "NO_HARDWARE"
    assert result["workers"][0]["platform_matches"] is False
