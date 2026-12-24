"""Refusal messages must explain GPUs that are idle but already allocated."""

import pytest

from gpustack.policies.candidate_selectors import (
    SGLangResourceFitSelector,
    VLLMResourceFitSelector,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    ModelInstanceStateEnum,
)
from gpustack.utils.unit import byte_to_gib
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_3_4090_24gx1,
    linux_nvidia_4_4080_16gx4,
)
from tests.utils.model import new_model, new_model_instance

GIB = 1024**3
OWNER = 7
OTHER_OWNER = 8

SELECTORS = {
    BackendEnum.VLLM: (VLLMResourceFitSelector, "--gpu-memory-utilization"),
    BackendEnum.SGLANG: (SGLangResourceFitSelector, "--mem-fraction-static"),
}
backends = pytest.mark.parametrize("backend", list(SELECTORS))


def _model(backend, fraction=0.8, vram_claim=200 * GIB, **kwargs):
    return new_model(
        1,
        "model",
        huggingface_repo_id="deepseek-ai/DeepSeek-R1",
        backend=backend.value,
        backend_parameters=[f"{SELECTORS[backend][1]}={fraction}"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(vram_claim)},
        owner_principal_id=OWNER,
        **kwargs,
    )


def _holder(index, worker, vram, owner=OWNER):
    """An instance that failed to start but keeps its GPU allocation."""
    instance = new_model_instance(
        10 + index,
        f"holder-{index}",
        1,
        worker.id,
        ModelInstanceStateEnum.ERROR,
        [index],
        ComputedResourceClaim(ram=0, vram={index: vram}),
    )
    instance.owner_principal_id = owner
    return instance


async def _refusal(config, backend, model, workers, instances):
    selector = SELECTORS[backend][0](
        config, model, instances, resource_view=ResourceView(instances)
    )
    assert await selector.select_candidates(workers) == []
    return "".join(selector.get_messages())


@backends
@pytest.mark.asyncio
async def test_every_gpu_partially_allocated(config, backend):
    worker = linux_nvidia_4_4080_16gx4()
    instances = [_holder(i, worker, (4 + i) * GIB) for i in range(4)]

    message = await _refusal(config, backend, _model(backend), [worker], instances)

    assert "could be sized" not in message
    assert "0/4 of GPUs meet the VRAM utilization ratio, providing 0.00 GiB" in message
    assert "4/4 of GPUs do not have enough allocatable VRAM" in message
    assert (
        "worker host-4-4080 GPU 0 has 11.99 of 15.99 GiB allocatable (75.0%), "
        "allocated to holder-0 (4.00 GiB); worker host-4-4080 GPU 1"
    ) in message
    # The GPU furthest from fitting is only counted.
    assert "holder-3" not in message
    assert "; and 1 more." in message


@backends
@pytest.mark.asyncio
async def test_fully_allocated_worker_is_reported(config, backend):
    worker = linux_nvidia_4_4080_16gx4()
    instances = [
        _holder(gpu.index, worker, gpu.memory.total)
        for gpu in worker.status.gpu_devices
    ]

    message = await _refusal(config, backend, _model(backend), [worker], instances)

    assert "could be sized" not in message
    assert "0/4 of GPUs meet the VRAM utilization ratio" in message
    assert "0.00 of 15.99 GiB allocatable (0.0%)" in message


@backends
@pytest.mark.asyncio
async def test_provided_vram_counts_only_gpus_meeting_the_ratio(config, backend):
    worker = linux_nvidia_4_4080_16gx4()
    instances = [_holder(i, worker, 8 * GIB) for i in range(2)]
    expected = sum(int(gpu.memory.total * 0.8) for gpu in worker.status.gpu_devices[2:])

    message = await _refusal(config, backend, _model(backend), [worker], instances)

    assert (
        "2/4 of GPUs meet the VRAM utilization ratio, "
        f"providing {byte_to_gib(expected):.2f} GiB of allocatable VRAM."
    ) in message
    assert "2/4 of GPUs do not have enough allocatable VRAM" in message


@backends
@pytest.mark.parametrize("instance_owner", [OTHER_OWNER, None])
@pytest.mark.asyncio
async def test_other_owners_instances_are_not_named(config, backend, instance_owner):
    worker = linux_nvidia_4_4080_16gx4()
    foreign = _holder(0, worker, 3 * GIB, owner=instance_owner)
    foreign.name = "secret"
    instances = [_holder(0, worker, 2 * GIB), foreign]

    message = await _refusal(config, backend, _model(backend), [worker], instances)

    assert "secret" not in message
    assert "allocated to holder-0 (2.00 GiB), 1 other instance (3.00 GiB)." in message


@backends
@pytest.mark.asyncio
async def test_no_instance_is_named_without_a_known_owner(config, backend):
    worker = linux_nvidia_4_4080_16gx4()
    model = _model(backend)
    model.owner_principal_id = None
    instances = [_holder(0, worker, 5 * GIB, owner=None)]

    message = await _refusal(config, backend, model, [worker], instances)

    assert "holder-0" not in message
    assert "allocated to 1 instance (5.00 GiB)." in message


@backends
@pytest.mark.asyncio
async def test_distributed_refusal_names_blocked_gpus(config, backend):
    workers = [linux_nvidia_4_4080_16gx4(), linux_nvidia_4_4080_16gx4()]
    workers[1].id, workers[1].name = 99, "host4080-b"
    instances = [_holder(0, worker, 8 * GIB) for worker in workers]

    message = await _refusal(config, backend, _model(backend), workers, instances)

    assert "2/8 of GPUs do not have enough allocatable VRAM" in message
    assert "worker host-4-4080 GPU 0" in message
    assert "worker host4080-b GPU 0" in message


@backends
@pytest.mark.asyncio
async def test_unallocated_gpus_are_not_reported_as_blocked(config, backend):
    message = await _refusal(
        config, backend, _model(backend), [linux_nvidia_4_4080_16gx4()], []
    )

    assert "4/4 of GPUs meet the VRAM utilization ratio" in message
    assert "do not have enough allocatable VRAM" not in message


@pytest.mark.parametrize("reverse", [False, True])
@backends
@pytest.mark.asyncio
async def test_single_gpu_message_uses_the_largest_worker(config, backend, reverse):
    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
    instances = [_holder(0, workers[0], 10 * GIB)]
    total = workers[1].status.gpu_devices[0].memory.total
    largest = total - workers[1].system_reserved.vram
    if reverse:
        workers.reverse()
    model = _model(backend, distributed_inference_across_workers=False)

    message = await _refusal(config, backend, model, workers, instances)

    assert (
        f"only has {byte_to_gib(largest)} GiB allocatable VRAM "
        f"({largest / total * 100:.2f}%)"
    ) in message


@pytest.mark.asyncio
async def test_sglang_reports_vram_it_cannot_combine(config):
    worker = linux_nvidia_4_4080_16gx4()
    instances = [_holder(i, worker, 6 * GIB) for i in range(2)]
    card = int(worker.status.gpu_devices[0].memory.total * 0.5)
    model = _model(BackendEnum.SGLANG, fraction=0.5)

    message = await _refusal(config, BackendEnum.SGLANG, model, [worker], instances)

    assert (
        "4/4 of GPUs meet the VRAM utilization ratio, "
        f"providing {byte_to_gib(card * 4):.2f} GiB"
    ) in message
    assert f"SGLang can combine at most {byte_to_gib(card * 2):.2f} GiB" in message
