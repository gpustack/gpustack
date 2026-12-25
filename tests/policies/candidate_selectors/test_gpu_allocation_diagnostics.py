"""Refusal messages must explain GPUs that are idle but already allocated."""

from unittest.mock import AsyncMock, patch

import pytest

from gpustack.policies.candidate_selectors import (
    SGLangResourceFitSelector,
    VLLMResourceFitSelector,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler.offer_slot import count_offer_slots
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    ComputedResourceClaim,
    ModelInstanceStateEnum,
)
from gpustack.schemas.principals import platform_principal_id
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


def _worker(load=linux_nvidia_4_4080_16gx4, owner=OWNER, **kwargs):
    worker = load(**kwargs)
    worker.owner_principal_id = owner
    return worker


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
    worker = _worker()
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
    worker = _worker()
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
    worker = _worker()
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
    worker = _worker()
    foreign = _holder(0, worker, 3 * GIB, owner=instance_owner)
    foreign.name = "secret"
    instances = [_holder(0, worker, 2 * GIB), foreign]

    message = await _refusal(config, backend, _model(backend), [worker], instances)

    assert "secret" not in message
    assert "allocated to holder-0 (2.00 GiB), 1 other instance (3.00 GiB)." in message


@backends
@pytest.mark.asyncio
async def test_no_instance_is_named_without_a_known_owner(config, backend):
    worker = _worker()
    worker.owner_principal_id = None
    model = _model(backend)
    model.owner_principal_id = None
    instances = [_holder(0, worker, 5 * GIB, owner=None)]

    message = await _refusal(config, backend, model, [worker], instances)

    assert "holder-0" not in message
    assert "allocated to 1 instance (5.00 GiB)." in message


@backends
@pytest.mark.asyncio
async def test_distributed_refusal_names_blocked_gpus(config, backend):
    workers = [_worker(), _worker()]
    workers[1].id, workers[1].name = 99, "host4080-b"
    instances = [_holder(0, worker, 8 * GIB) for worker in workers]

    message = await _refusal(config, backend, _model(backend), workers, instances)

    assert "2/8 of GPUs do not have enough allocatable VRAM" in message
    assert "worker host-4-4080 GPU 0" in message
    assert "worker host4080-b GPU 0" in message


@backends
@pytest.mark.asyncio
async def test_unallocated_gpus_are_not_reported_as_blocked(config, backend):
    message = await _refusal(config, backend, _model(backend), [_worker()], [])

    assert "4/4 of GPUs meet the VRAM utilization ratio" in message
    assert "do not have enough allocatable VRAM" not in message


@pytest.mark.parametrize("reverse", [False, True])
@backends
@pytest.mark.asyncio
async def test_single_gpu_message_uses_the_largest_worker(config, backend, reverse):
    workers = [_worker(linux_nvidia_1_4090_24gx1), _worker(linux_nvidia_3_4090_24gx1)]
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
    worker = _worker()
    instances = [_holder(i, worker, 6 * GIB) for i in range(2)]
    total = worker.status.gpu_devices[0].memory.total
    partial, idle = int((total - 6 * GIB) * 0.5), int(total * 0.5)
    model = _model(BackendEnum.SGLANG, fraction=0.5)

    message = await _refusal(config, BackendEnum.SGLANG, model, [worker], instances)

    assert (
        "4/4 of GPUs meet the VRAM utilization ratio, "
        f"providing {byte_to_gib((partial + idle) * 2):.2f} GiB"
    ) in message
    assert (
        f"SGLang can combine at most {byte_to_gib(idle * 2):.2f} GiB of it, "
        "because it needs GPUs with similar allocatable VRAM."
    ) in message


@pytest.mark.asyncio
async def test_sglang_provided_vram_is_a_share_of_the_free_vram(config):
    """The refusal must not claim more VRAM than the model needs."""
    worker = _worker()
    total = worker.status.gpu_devices[0].memory.total
    used = int(total * 0.4)
    instances = [_holder(i, worker, used) for i in range(4)]
    model = _model(BackendEnum.SGLANG, fraction=0.5, vram_claim=30 * GIB)

    message = await _refusal(config, BackendEnum.SGLANG, model, [worker], instances)

    assert "need to provide at least 60.0 GiB of allocatable VRAM" in message
    provided = byte_to_gib(int((total - used) * 0.5) * 4)
    assert provided < 30
    assert (
        "4/4 of GPUs meet the VRAM utilization ratio, "
        f"providing {provided:.2f} GiB of allocatable VRAM."
    ) in message


async def _sglang_candidates(config, vram_claim, workers, used):
    """Place a model on GPUs of which ``used[worker name][index]`` is taken."""
    instances = [
        _holder(index, worker, int(gpu.memory.total * share))
        for worker in workers
        for index, (gpu, share) in enumerate(
            zip(worker.status.gpu_devices or [], used.get(worker.name, []))
        )
        if share
    ]
    selector = SGLangResourceFitSelector(
        config,
        _model(BackendEnum.SGLANG, vram_claim=vram_claim),
        instances,
        resource_view=ResourceView(instances),
    )
    return await selector.select_candidates(workers)


def _named_workers(*names):
    workers = []
    for number, name in enumerate(names, start=1):
        worker = _worker()
        worker.id, worker.name = number, name
        workers.append(worker)
    return workers


def _sized_workers(sizes):
    """Build workers from ``{name: (GPU count, GiB per GPU)}``."""
    workers = _named_workers(*sizes)
    for worker, (count, gib) in zip(workers, sizes.values()):
        worker.status.gpu_devices = worker.status.gpu_devices[:count]
        for gpu in worker.status.gpu_devices:
            gpu.memory.total = gib * GIB
    return workers


def _placed_workers(candidate):
    return {candidate.worker.name} | {
        worker.worker_name for worker in candidate.subordinate_workers or []
    }


@pytest.mark.asyncio
async def test_sglang_gpu_below_the_ratio_does_not_rule_out_similar_ones(config):
    workers = _named_workers("a")

    candidates = await _sglang_candidates(
        config, 20 * GIB, workers, {"a": [0.25, 0.18, 0.18, 0.18]}
    )

    assert len(candidates) == 1
    assert len(candidates[0].gpu_indexes) == 2
    assert 0 not in candidates[0].gpu_indexes


@pytest.mark.parametrize(
    "names, other_used",
    [
        (("a", "b", "other"), [0.25, 0.18, 0.18, 0.18]),
        (("other", "a", "b"), [0.25, 0.18, 0.18, 0.18]),
        (("other", "a", "b"), [0, 0, 0, 0]),
    ],
    ids=["blocked-last", "blocked-first", "unbalanced-first"],
)
@pytest.mark.asyncio
async def test_sglang_spans_the_workers_with_similar_vram(config, names, other_used):
    used = {"a": [0.18] * 4, "b": [0.18] * 4, "other": other_used}

    candidates = await _sglang_candidates(
        config, 75 * GIB, _named_workers(*names), used
    )

    assert len(candidates) == 1
    assert _placed_workers(candidates[0]) == {"a", "b"}


@pytest.mark.parametrize("names", [("other", "a", "b"), ("a", "b", "other")])
@pytest.mark.asyncio
async def test_sglang_prefers_similar_workers_over_one_with_less_vram(config, names):
    candidates = await _sglang_candidates(
        config, 75 * GIB, _named_workers(*names), {"other": [0.18] * 4}
    )

    assert len(candidates) == 1
    assert _placed_workers(candidates[0]) == {"a", "b"}


@pytest.mark.parametrize(
    "extra, used",
    [({}, {}), ({"x": (4, 24)}, {"x": [0.5]})],
    ids=["alone", "with-a-blocked-worker"],
)
@pytest.mark.asyncio
async def test_sglang_similar_worker_with_fewer_gpus_does_not_block_a_pair(
    config, extra, used
):
    workers = _sized_workers({"a": (4, 16), "b": (4, 16), "c": (2, 16), **extra})

    candidates = await _sglang_candidates(config, 90 * GIB, workers, used)

    assert len(candidates) == 1
    assert _placed_workers(candidates[0]) == {"a", "b"}


@pytest.mark.parametrize(
    "sizes, vram_claim",
    [
        ({"a": (1, 16), "b": (1, 24)}, 28 * GIB),
        ({"a": (4, 16), "b": (2, 16), "c": (4, 24), "d": (2, 24)}, 120 * GIB),
    ],
    ids=["one-gpu-per-group", "uneven-gpu-counts-in-every-group"],
)
@pytest.mark.asyncio
async def test_sglang_does_not_mix_groups_without_an_even_one(
    config, sizes, vram_claim
):
    assert await _sglang_candidates(config, vram_claim, _sized_workers(sizes), {}) == []


@pytest.mark.parametrize("gpu_devices", [None, []])
@pytest.mark.asyncio
async def test_sglang_spans_workers_in_a_cluster_with_a_cpu_worker(config, gpu_devices):
    workers = _named_workers("a", "b", "cpu")
    workers[2].status.gpu_devices = gpu_devices

    candidates = await _sglang_candidates(
        config, 75 * GIB, workers[2:] + workers[:2], {"a": [0] * 4, "b": [0] * 4}
    )

    assert len(candidates) == 1
    assert candidates[0].worker.name == "a"
    assert [w.worker_name for w in candidates[0].subordinate_workers] == ["b"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.asyncio
async def test_sglang_blocked_worker_does_not_hide_the_parallelism_error(
    config, reverse
):
    usable, blocked = _worker(), _worker()
    blocked.id, blocked.name = 99, "larger"
    for gpu in blocked.status.gpu_devices:
        gpu.memory.total *= 5
    instances = [
        _holder(gpu.index, blocked, int(gpu.memory.total * 0.3))
        for gpu in blocked.status.gpu_devices
    ]
    workers = [blocked, usable] if reverse else [usable, blocked]
    model = _model(
        BackendEnum.SGLANG,
        vram_claim=30 * GIB,
        distributed_inference_across_workers=False,
    )
    selector = SGLangResourceFitSelector(
        config, model, instances, resource_view=ResourceView(instances)
    )
    init_model_parameters = selector._init_model_parameters

    async def init_with_indivisible_heads(workers):
        await init_model_parameters(workers)
        selector._num_attention_heads = 25

    selector._init_model_parameters = init_with_indivisible_heads

    assert await selector.select_candidates(workers) == []
    message = "".join(selector.get_messages())
    assert "attention heads (25) must be divisible by tensor parallel size (4)" in (
        message
    )


@pytest.mark.asyncio
async def test_sglang_reports_a_vram_shortage_with_the_parallelism_error(config):
    """Three usable GPUs suit neither the attention heads nor the model's size."""
    worker = _worker()
    total = worker.status.gpu_devices[0].memory.total
    instances = [
        _holder(i, worker, int(total * used))
        for i, used in enumerate([0.25, 0.18, 0.18, 0.18])
    ]
    model = _model(BackendEnum.SGLANG)

    message = await _refusal(config, BackendEnum.SGLANG, model, [worker], instances)

    assert "attention heads (128) must be divisible by tensor parallel size (3)" in (
        message
    )
    provided = byte_to_gib(int((total - int(total * 0.18)) * 0.8) * 3)
    assert (
        "3/4 of GPUs meet the VRAM utilization ratio, "
        f"providing {provided:.2f} GiB of allocatable VRAM."
    ) in message


@pytest.mark.asyncio
async def test_sglang_diffusion_is_not_measured_against_the_ratio(config):
    worker = _worker()
    instances = [_holder(i, worker, 10 * GIB) for i in range(4)]
    model = _model(BackendEnum.SGLANG, categories=[CategoryEnum.IMAGE])
    with patch(
        "gpustack.policies.candidate_selectors.sglang_resource_fit_selector"
        ".estimate_diffusion_model_vram",
        AsyncMock(return_value=100 * GIB),
    ):
        message = await _refusal(config, BackendEnum.SGLANG, model, [worker], instances)

    assert "VRAM utilization ratio" not in message


@backends
@pytest.mark.parametrize("worker_owner", [OTHER_OWNER, None])
@pytest.mark.asyncio
async def test_another_owners_worker_is_only_summarized(config, backend, worker_owner):
    worker = _worker(owner=worker_owner)
    foreign = _holder(1, worker, 7 * GIB, owner=OTHER_OWNER)
    foreign.name = "secret"
    instances = [
        _holder(0, worker, 5 * GIB),
        foreign,
        _holder(2, worker, 6 * GIB, owner=OTHER_OWNER),
    ]

    message = await _refusal(config, backend, _model(backend), [worker], instances)

    assert message.endswith(
        "- 3/4 of GPUs do not have enough allocatable VRAM to meet the VRAM "
        "utilization ratio. Your instances holding VRAM on them: holder-0 (5.00 GiB)."
    )
    assert "secret" not in message
    assert "holder-2" not in message


@backends
@pytest.mark.asyncio
async def test_platform_deployment_sees_platform_worker_details(config, backend):
    worker = _worker(owner=None)
    model = _model(backend)
    model.owner_principal_id = platform_principal_id()
    instances = [_holder(0, worker, 5 * GIB, owner=platform_principal_id())]

    message = await _refusal(config, backend, model, [worker], instances)

    assert "GPU 0 has 10.99 of 15.99 GiB allocatable" in message
    assert "allocated to holder-0 (5.00 GiB)" in message


@backends
@pytest.mark.asyncio
async def test_planned_group_members_are_not_reported_as_allocations(config, backend):
    worker = _worker(linux_nvidia_1_4090_24gx1)

    offer = await count_offer_slots(
        lambda instances: SELECTORS[backend][0](
            config,
            _model(backend, vram_claim=10 * GIB),
            instances,
            resource_view=ResourceView(instances),
        ),
        [worker],
        [],
        limit=2,
    )

    assert offer.slots == 1
    assert offer.notes
    assert offer.blocked_gpus.checked
    assert offer.blocked_gpus.message() is None
