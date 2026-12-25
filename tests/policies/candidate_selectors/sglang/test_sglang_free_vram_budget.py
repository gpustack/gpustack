"""SGLang takes --mem-fraction-static of the VRAM free at startup, not of the card."""

import pytest

from gpustack.policies.candidate_selectors import (
    SGLangResourceFitSelector,
    VLLMResourceFitSelector,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    GPUSelector,
    ModelInstance,
)
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_4_4080_16gx4,
)
from tests.utils.model import new_model

GIB = 1024**3
H100_VRAM = 81559 * 1024**2


def _worker(worker_id=1, name="a", load=linux_nvidia_4_4080_16gx4, total=None):
    worker = load()
    worker.id, worker.name = worker_id, name
    for gpu in worker.status.gpu_devices:
        gpu.memory.total = total or gpu.memory.total
    return worker


def _free(worker, index, used):
    total = worker.status.gpu_devices[index].memory.total
    return total - int(total * used)


def _selector(
    config,
    workers,
    used,
    vram_claim,
    fraction,
    backend=BackendEnum.SGLANG,
    **kwargs,
):
    """Size a model for GPUs of which ``used[worker name][index]`` is taken."""
    instances = [
        ModelInstance(
            id=worker.id * 100 + index,
            name=f"holder-{worker.name}-{index}",
            worker_id=worker.id,
            model_id=1,
            model_name="other",
            gpu_indexes=[index],
            computed_resource_claim=ComputedResourceClaim(
                ram=0,
                vram={
                    index: int(worker.status.gpu_devices[index].memory.total * share)
                },
            ),
        )
        for worker in workers
        for index, share in enumerate(used[worker.name])
        if share
    ]
    selector_type, parameter = {
        BackendEnum.SGLANG: (SGLangResourceFitSelector, "--mem-fraction-static"),
        BackendEnum.VLLM: (VLLMResourceFitSelector, "--gpu-memory-utilization"),
    }[backend]
    model = new_model(
        1,
        "model",
        huggingface_repo_id="deepseek-ai/DeepSeek-R1",
        backend=backend,
        backend_parameters=[f"{parameter}={fraction}"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(vram_claim)},
        **kwargs,
    )
    return selector_type(
        config, model, instances, resource_view=ResourceView(instances)
    )


async def _select(config, workers, *args, **kwargs):
    return await _selector(config, workers, *args, **kwargs).select_candidates(workers)


@pytest.mark.parametrize(
    "backend, used, budget",
    [
        (BackendEnum.SGLANG, 0, H100_VRAM * 0.5),
        # Free VRAM is 47.8 GiB, of which SGLang can use 23.9 GiB.
        (BackendEnum.SGLANG, 0.4, None),
        # vLLM reserves the fraction of the whole card whatever else is on it.
        (BackendEnum.VLLM, 0.4, H100_VRAM * 0.5),
    ],
    ids=["sglang-idle", "sglang-shared", "vllm-shared"],
)
@pytest.mark.asyncio
async def test_single_gpu(config, backend, used, budget):
    worker = _worker(load=linux_nvidia_1_4090_24gx1, total=H100_VRAM)

    candidates = await _select(
        config, [worker], {"a": [used]}, 35 * GIB, 0.5, backend=backend
    )

    booked = [c.computed_resource_claim.vram for c in candidates]
    assert booked == ([{0: int(budget)}] if budget else [])


@pytest.mark.asyncio
async def test_single_gpu_books_the_share_of_free_vram(config):
    worker = _worker(load=linux_nvidia_1_4090_24gx1, total=H100_VRAM)

    candidates = await _select(config, [worker], {"a": [0.4]}, 20 * GIB, 0.5)

    assert len(candidates) == 1
    claim = candidates[0].computed_resource_claim
    assert claim.vram == {0: int(_free(worker, 0, 0.4) * 0.5)}
    assert claim.vram_utilization == 0.5


@pytest.mark.asyncio
async def test_multi_gpu_takes_enough_gpus_for_the_free_vram(config):
    """Two GPUs would do if the fraction were taken of the whole card."""
    worker = _worker()

    candidates = await _select(config, [worker], {"a": [0.18] * 4}, 24 * GIB, 0.8)

    assert len(candidates) == 1
    vram = candidates[0].computed_resource_claim.vram
    assert vram == dict.fromkeys(range(4), int(_free(worker, 0, 0.18) * 0.8))
    assert sum(vram.values()) >= 24 * GIB


@pytest.mark.asyncio
async def test_multi_gpu_budget_follows_the_gpu_with_least_free_vram(config):
    worker = _worker()
    used = [0.1, 0.18, 0.1, 0.1]

    candidates = await _select(config, [worker], {"a": used}, 40 * GIB, 0.8)

    assert len(candidates) == 1
    assert candidates[0].computed_resource_claim.vram == dict.fromkeys(
        [0, 2, 3, 1], int(_free(worker, 1, 0.18) * 0.8)
    )


@pytest.mark.parametrize("claim_gib, placed", [(80, True), (90, False)])
@pytest.mark.asyncio
async def test_multi_worker_budget_follows_the_gpu_with_least_free_vram(
    config, claim_gib, placed
):
    """Eight GPUs with 10.5 GiB each, although one worker could give 11.5 GiB."""
    workers = [_worker(1, "a"), _worker(2, "b")]
    used = {"a": [0.1] * 4, "b": [0.18] * 4}

    candidates = await _select(config, workers, used, claim_gib * GIB, 0.8)

    assert len(candidates) == placed
    if placed:
        candidate = candidates[0]
        budget = dict.fromkeys(range(4), int(_free(workers[1], 0, 0.18) * 0.8))
        assert candidate.computed_resource_claim.vram == budget
        subordinate = candidate.subordinate_workers[0].computed_resource_claim
        assert subordinate.vram == budget


@pytest.mark.parametrize("claim_gib, overcommit", [(20, False), (35, True)])
@pytest.mark.asyncio
async def test_manual_selection(config, claim_gib, overcommit):
    worker = _worker(load=linux_nvidia_1_4090_24gx1, total=H100_VRAM)
    gpu_type = worker.status.gpu_devices[0].type

    candidates = await _select(
        config,
        [worker],
        {"a": [0.4]},
        claim_gib * GIB,
        0.5,
        gpu_selector=GPUSelector(gpu_ids=[f"a:{gpu_type}:0"], gpus_per_replica=1),
    )

    assert len(candidates) == 1
    assert candidates[0].overcommit is overcommit
    assert candidates[0].computed_resource_claim.vram == {
        0: int(_free(worker, 0, 0.4) * 0.5)
    }


@pytest.mark.parametrize(
    "used, claim_gib, fraction, placed, quoted",
    [
        (0.4, 20, 0.5, True, (H100_VRAM - int(H100_VRAM * 0.4)) * 0.5),
        # A small model on a busy GPU must not look as if it needed little VRAM.
        (0.4, 4, 0.8, False, H100_VRAM * 0.8),
        (0.4, 60, 0.5, False, 60 * GIB),
    ],
    ids=["fits", "gpu-too-busy", "model-too-large"],
)
@pytest.mark.asyncio
async def test_quoted_claim_is_the_vram_an_instance_reserves(
    config, used, claim_gib, fraction, placed, quoted
):
    worker = _worker(load=linux_nvidia_1_4090_24gx1, total=H100_VRAM)
    selector = _selector(config, [worker], {"a": [used]}, claim_gib * GIB, fraction)

    candidates = await selector.select_candidates([worker])

    assert len(candidates) == placed
    assert selector.get_resource_claim().vram == int(quoted)
    if placed:
        booked = candidates[0].computed_resource_claim.vram
        assert sum(booked.values()) == int(quoted)
