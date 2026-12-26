"""A pool's GPU is loaded or reported free only for what the devices show."""

from types import SimpleNamespace

import pytest
from gpustack_runtime.detector import Device, ManufacturerEnum

from gpustack.detectors.runtime import runtime
from gpustack.schemas.models import GPU_MEMORY_NOT_RELEASED, ComputedResourceClaim
from gpustack.utils.gpu_driver_memory import driver_memory
from gpustack.worker import engine_sleep, fast_load, gpu_memory

MIB = 1024**2
TOTAL = 48 * 1024


def device(index, uuid, memory=TOTAL, memory_used=100, manufacturer="nvidia"):
    return SimpleNamespace(
        index=index,
        uuid=uuid,
        memory=memory,
        memory_used=memory_used,
        manufacturer=ManufacturerEnum(manufacturer),
    )


@pytest.fixture
def devices(monkeypatch):
    """What the runtime reports; change the list to change it."""
    found = [device(0, "gpu-a"), device(1, "gpu-b")]
    monkeypatch.setattr(runtime, "detect_devices", lambda fast=True: found)
    return found


def claim(vram=40 * 1024, uuids=((0, "gpu-a"),)):
    return ComputedResourceClaim(
        vram={index: vram * MIB for index, _ in uuids}, gpu_uuids=dict(uuids)
    )


def test_a_claim_without_uuids_is_not_looked_at(monkeypatch):
    def fail(**_):
        raise AssertionError("nobody asked for it")

    monkeypatch.setattr(runtime, "detect_devices", fail)
    plain = ComputedResourceClaim(vram={0: TOTAL * MIB})
    for claimed in (None, plain):
        assert gpu_memory.loading_obstacle(claimed) is None
        assert gpu_memory.release_obstacle(claimed) is None


@pytest.mark.parametrize("vram", [40 * 1024, TOTAL])
def test_a_free_gpu_may_be_loaded(devices, vram):
    """Also by a claim on all of it: the driver keeps a little for itself."""
    assert gpu_memory.loading_obstacle(claim(vram)) is None
    assert gpu_memory.release_obstacle(claim(vram)) is None


@pytest.mark.parametrize("vram", [58982, 62259, 65536])
def test_an_idle_npu_may_be_loaded(devices, vram):
    """Its driver keeps more than 5 % of a 910B2 for itself."""
    devices[0] = device(0, "gpu-a", 65536, 3440, "ascend")
    assert gpu_memory.loading_obstacle(claim(vram)) is None
    assert gpu_memory.release_obstacle(claim(vram)) is None
    devices[0].memory_used = 3440 + 8 * 1024
    assert gpu_memory.loading_obstacle(claim(vram)) is not None
    assert gpu_memory.release_obstacle(claim(vram)) is not None


@pytest.mark.parametrize(
    "vendor, total, kept",
    [
        ("ascend", 65536, 4096),
        ("ascend", 32768, 4096),
        ("ascend", 25600, 2048),
        ("ascend", 0, 0),
        ("nvidia", 65536, 0),
        (None, 65536, 0),
    ],
)
def test_a_small_npu_is_not_said_to_lose_as_much_as_a_large_one(vendor, total, kept):
    assert driver_memory(vendor, total * MIB) == kept * MIB


@pytest.mark.parametrize("used", [30 * 1024, None])
def test_memory_in_use_or_unknown_keeps_the_gpu_closed(devices, used):
    devices[0].memory_used = used
    assert gpu_memory.loading_obstacle(claim()) is not None
    assert gpu_memory.release_obstacle(claim()) is not None


def test_a_refused_load_says_whether_memory_is_in_the_way(devices):
    """The Server finds another GPU then, and does not blame the model."""
    devices[0].memory_used = 30 * 1024
    assert gpu_memory.loading_obstacle(claim()).startswith(GPU_MEMORY_NOT_RELEASED)
    devices[0].uuid = "gpu-c"
    assert GPU_MEMORY_NOT_RELEASED not in gpu_memory.loading_obstacle(claim())


def test_a_gpu_whose_size_is_unknown_stays_closed(devices):
    devices[0].memory = 0
    assert gpu_memory.loading_obstacle(claim()) is not None


@pytest.mark.parametrize("found", [[], RuntimeError("driver lost")])
def test_an_unreadable_node_keeps_its_gpus_closed(monkeypatch, found):
    def detect(fast=True):
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(runtime, "detect_devices", detect)
    assert gpu_memory.loading_obstacle(claim()) is not None
    assert gpu_memory.release_obstacle(claim()) is not None


def test_nothing_is_loaded_onto_another_gpu_with_the_same_index(devices):
    devices[0].uuid, devices[1].uuid = "gpu-b", "gpu-a"
    assert "expected gpu-a, found gpu-b" in gpu_memory.loading_obstacle(claim())
    devices.clear()
    devices.append(device(1, "gpu-a", memory=1, memory_used=0))
    assert "found none" in gpu_memory.loading_obstacle(claim())


def test_the_gpu_that_was_used_is_followed_to_its_new_index(devices):
    devices[0].index, devices[1].index = 1, 0
    assert gpu_memory.release_obstacle(claim()) is None
    devices[0].memory_used = 30 * 1024
    assert "GPU 1 has" in gpu_memory.release_obstacle(claim())


def test_a_gpu_that_is_gone_holds_nothing_back(devices):
    del devices[0]
    assert gpu_memory.release_obstacle(claim()) is None
    assert gpu_memory.loading_obstacle(claim()) is not None


def test_waiting_ends_as_soon_as_the_memory_is_back(devices, monkeypatch):
    devices[0].memory_used = 30 * 1024
    naps = []

    def sleep(seconds):
        naps.append(seconds)
        if len(naps) == 3:
            devices[0].memory_used = 100

    monkeypatch.setattr(gpu_memory.time, "sleep", sleep)
    check = gpu_memory.loading_obstacle
    assert gpu_memory.wait_until_clear(check, claim(), 60) is None
    assert len(naps) == 3
    devices[0].memory_used = 30 * 1024
    assert "less than" in gpu_memory.wait_until_clear(check, claim(), 0)


def _mig_card():
    def part(index, used):
        return {
            "index": index,
            "name": "1g.12gb",
            "uuid": f"MIG-{index}",
            "driver_version": "570.86.15",
            "runtime_version": "12.8",
            "compute_capability": "9.0",
            "cores": 16,
            "cores_utilization": 0,
            "memory": 12000,
            "memory_used": used,
            "memory_utilization": 0,
            "appendix": {"mig": True},
        }

    def card(index, used, **appendix):
        return Device(
            manufacturer=ManufacturerEnum.NVIDIA,
            index=index,
            uuid=f"GPU-{index}",
            memory=96000,
            memory_used=used,
            appendix=appendix,
        )

    parts = [part(2, 5000), part(3, 7000)]
    return [card(0, 12000, mig=True, mig_devices=parts), card(1, 100)]


@pytest.mark.parametrize("deploys_onto_parts", [True, False])
def test_every_reader_names_the_devices_as_deployments_do(
    monkeypatch, deploys_onto_parts
):
    """The indexes of a replica are those of the parts where it is placed on one."""
    monkeypatch.setattr(runtime, "detect_devices", lambda fast=True: _mig_card())
    monkeypatch.setattr(runtime, "_mig_devices_addressable", lambda: deploys_onto_parts)
    free = fast_load.free_gpu_memory()
    assert free == {i: m.free for i, m in gpu_memory.read_gpu_memory().items()}
    used = {index: engine_sleep.gpu_memory_used([index]) for index in range(4)}
    if deploys_onto_parts:
        assert free == {2: 7000 * MIB, 3: 5000 * MIB, 1: 95900 * MIB}
        assert used == {0: None, 1: 100 * MIB, 2: 5000 * MIB, 3: 7000 * MIB}
    else:
        assert free == {0: 84000 * MIB, 1: 95900 * MIB}
        assert used == {0: 12000 * MIB, 1: 100 * MIB, 2: None, 3: None}
