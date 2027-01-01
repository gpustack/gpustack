"""SGLang takes --mem-fraction-static of the VRAM free at startup, not of the card.

Free VRAM decides whether a model fits. A placement reserves the fraction of the
whole card, the most SGLang can take after the other instances have left.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.policies.candidate_selectors import (
    SGLangResourceFitSelector,
    VLLMResourceFitSelector,
)
from gpustack.policies.candidate_selectors.base_candidate_selector import (
    ModelParameters,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.policies.scorers.placement_scorer import PlacementScorer
from gpustack.policies.worker_filters.gpu_schedulability_filter import (
    GPUSchedulabilityFilter,
)
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    DistributedServers,
    ExtendedKVCacheConfig,
    GPUSelector,
    ModelInstance,
    ModelInstanceSubordinateWorker,
    PlacementStrategyEnum,
    ROUTER_DEFAULT_MEMORY,
)
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_4_4080_16gx4,
)
from gpustack.schemas.workers import GPUDeviceConfig, GPUMaintenance, SystemReserved
from gpustack.utils.context_length import estimate_available_kv_bytes_per_gpu
from gpustack.utils.model_instance_workers import SGLANG_MULTI_NODE_DP_ERROR
from tests.utils.model import new_model

GIB = 1024**3
H100_VRAM = 81559 * 1024**2


def _worker(worker_id=1, name="a", load=linux_nvidia_4_4080_16gx4, total=None):
    worker = load()
    worker.id, worker.name = worker_id, name
    for gpu in worker.status.gpu_devices:
        gpu.memory.total = total or gpu.memory.total
    return worker


def _reserved(worker, fraction, indexes=range(4)):
    return {
        index: int(worker.status.gpu_devices[index].memory.total * fraction)
        for index in indexes
    }


def _placement(candidate):
    """Map each worker of a candidate to the VRAM it reserves."""
    placement = {candidate.worker.name: candidate.computed_resource_claim.vram}
    for member in candidate.subordinate_workers or []:
        placement[member.worker_name] = member.computed_resource_claim.vram
    return placement


def _selector(
    config,
    workers,
    used,
    vram_claim,
    fraction,
    backend=BackendEnum.SGLANG,
    parameters=(),
    managed_sglang=False,
    skip_gpu_count_check=False,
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
        for index, share in enumerate(used.get(worker.name, []))
        if share
    ]
    selector_type, parameter = {
        BackendEnum.SGLANG: (SGLangResourceFitSelector, "--mem-fraction-static"),
        BackendEnum.VLLM: (VLLMResourceFitSelector, "--gpu-memory-utilization"),
    }[backend]
    env = {"GPUSTACK_MODEL_VRAM_CLAIM": str(vram_claim)}
    if skip_gpu_count_check:
        env["GPUSTACK_SKIP_GPU_COUNT_CHECK"] = "1"
    model = new_model(
        1,
        "model",
        huggingface_repo_id="deepseek-ai/DeepSeek-R1",
        backend=backend,
        backend_parameters=(
            [f"{parameter}={fraction}", *parameters]
            if fraction is not None
            else list(parameters)
        ),
        env=env,
        **kwargs,
    )
    return selector_type(
        config,
        model,
        instances,
        resource_view=ResourceView(instances),
        **({"managed_sglang": True} if managed_sglang else {}),
    )


async def _select(config, workers, *args, **kwargs):
    return await _selector(config, workers, *args, **kwargs).select_candidates(workers)


@pytest.mark.asyncio
async def test_shared_gpu_uses_largest_fitting_fraction(config):
    worker = _worker(load=linux_nvidia_1_4090_24gx1, total=24 * GIB)
    selector = _selector(config, [worker], {"a": [0.25]}, 8 * GIB, None)
    (candidate,) = await selector.select_candidates([worker])
    assert selector.get_resource_claim().vram == 18 * GIB
    claim = candidate.computed_resource_claim
    assert claim.vram_utilization == 0.75
    assert claim.vram == {0: 18 * GIB}
    assert candidate.usable_vram_per_gpu == 13.5 * GIB
    assert "0.847" in claim.vram_utilization_reason
    assert "0.75" in claim.vram_utilization_reason


@pytest.mark.asyncio
async def test_idle_worker_keeps_default_before_shared_gpu_fallback(config):
    workers = _workers_of({"a": (1, 24), "b": (1, 24)})
    candidates = await _select(config, workers, {"a": [0.25]}, 8 * GIB, None)

    (candidate,) = candidates
    assert candidate.worker.name == "b"
    assert candidate.computed_resource_claim.vram_utilization == 0.847
    assert candidate.computed_resource_claim.vram_utilization_reason is None


@pytest.mark.parametrize(
    "claim,parameters",
    [
        (8 * GIB, ["--mem-fraction-static=0.85"]),
        (8 * GIB, ["--mem_fraction_static", "0.85"]),
        (8 * GIB, ["--mem-fraction-static=0"]),
        (8 * GIB, ["--mem-fraction-static=1e-310"]),
        (8 * GIB, ["--config /models/sglang.yaml"]),
        (8 * GIB, ["--mem-fraction-static=0.5 --mem_fraction_static=0.85"]),
        (14 * GIB, []),  # weights alone exceed the 13.5 GiB startup budget
        (13 * GIB + 500 * 1024**2, []),  # fits, but leaves almost no KV cache
        (8 * GIB, ["--context-length=131072"]),
    ],
)
@pytest.mark.asyncio
async def test_no_fallback_on_override_or_insufficient_kv(config, claim, parameters):
    worker = _worker(load=linux_nvidia_1_4090_24gx1, total=24 * GIB)
    assert not await _select(
        config, [worker], {"a": [0.25]}, claim, None, parameters=parameters
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("nodes", [1, 2])
@pytest.mark.parametrize("manual", [False, True])
async def test_shared_ranks_use_one_fraction_and_reserve_for_restart(
    config, nodes, manual
):
    workers = _workers_of({name: (2, 24) for name in "ab"[:nodes]})
    used = {w.name: [0.20, 0.25] for w in workers}
    candidates = await _select(
        config,
        workers,
        used,
        16 * GIB,
        None,
        parameters=[f"--tp-size={2 * nodes}"],
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers)) if manual else None,
    )

    (candidate,) = candidates
    assert _placement(candidate) == {
        w.name: {0: 18 * GIB, 1: 18 * GIB} for w in workers
    }
    assert candidate.usable_vram_per_gpu == 13.5 * GIB
    for member in [candidate, *(candidate.subordinate_workers or [])]:
        assert member.computed_resource_claim.vram_utilization == 0.75


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
async def test_shared_fraction_uses_selected_capacity_default(config, manual):
    workers = _workers_of({"small": (1, 24), "large": (1, 80)})
    pins = (
        GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=1) if manual else None
    )
    [candidate] = await _select(
        config,
        workers,
        {"large": [0.2]},
        30 * GIB,
        None,
        parameters=["--tp=1"],
        backend_version="1.0.0",
        gpu_selector=pins,
    )
    assert candidate.worker.name == "large"
    claim = candidate.computed_resource_claim
    assert claim.vram_utilization == 0.8
    assert "from 0.817 to 0.8 " in claim.vram_utilization_reason


@pytest.mark.asyncio
async def test_shared_fraction_cannot_exceed_inferred_graph_budget(config):
    workers = _workers_of({"a": (4, 16)})
    candidates = await _select(
        config,
        workers,
        {"a": [0.25] * 4},
        2 * GIB,
        None,
        parameters=["--attn-dp-size=4", "--cuda-graph-max-bs-decode=598"],
        backend_version="1.0.0",
    )
    assert not candidates


@pytest.mark.asyncio
async def test_shared_gpu_with_no_kv_room_can_still_shard(config):
    worker = _worker(total=24 * GIB)
    worker.status.gpu_devices = worker.status.gpu_devices[:2]
    candidates = await _select(
        config, [worker], {"a": [0.25, 0.25]}, 13 * GIB + 500 * 1024**2, None
    )
    (candidate,) = candidates
    assert candidate.computed_resource_claim.vram == {0: 18 * GIB, 1: 18 * GIB}


@pytest.mark.asyncio
async def test_default_across_workers_beats_a_lower_fraction_on_one(config):
    workers = _workers_of({"a": (1, 24), "b": (1, 24), "large": (1, 64)})
    candidates = await _select(config, workers, {"large": [0.25]}, 25 * GIB, None)
    (candidate,) = candidates
    assert set(_placement(candidate)) == {"a", "b"}
    assert candidate.computed_resource_claim.vram_utilization_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("used_b", [0.24, 0.25], ids=["distinct", "tied"])
async def test_shared_workers_keep_the_tightest_rank_across_nodes(
    config, manual, used_b
):
    # The best pair fits at 0.75 even though the whole pool only fits at 0.72.
    workers = _workers_of({"a": (1, 24), "b": (1, 24), "c": (1, 24)})
    selector = _selector(
        config,
        workers,
        {"a": [0.28], "b": [used_b], "c": [0.25]},
        16 * GIB,
        None,
        parameters=["--tp=2"],
        gpu_selector=(
            GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=2)
            if manual
            else None
        ),
    )
    (candidate,) = await selector.select_candidates(workers)
    assert _placement(candidate) == {"b": {0: 18 * GIB}, "c": {0: 18 * GIB}}
    assert candidate.usable_vram_per_gpu == 13.5 * GIB
    assert not candidate.overcommit
    assert selector.get_messages() == []


@pytest.mark.asyncio
async def test_shared_workers_respect_vram_balance(config):
    workers = _workers_of({"a": (1, 24), "b": (1, 24)})
    selector = _selector(
        config, workers, {"b": [0.25]}, 16 * GIB, None, parameters=["--tp=2"]
    )
    assert not await selector.select_candidates(workers)


@pytest.mark.asyncio
async def test_shared_gpu_chooses_best_type_and_rounds_down(config):
    workers = _workers_of({"a": (1, 24), "b": (1, 24)})
    workers[1].status.gpu_devices[0].type = "rocm"
    (candidate,) = await _select(
        config, workers, {"a": [0.3], "b": [0.2501]}, 8 * GIB, None
    )
    assert candidate.worker.name == "b"
    assert candidate.computed_resource_claim.vram_utilization == 0.749
    assert _placement(candidate) == {"b": {0: int(24 * GIB * 0.749)}}


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [1, 2])
async def test_manual_insufficient_kv_preserves_overcommit_policy(config, replicas):
    workers = _workers_of({"a": (1, 24)})
    candidates = await _select(
        config,
        workers,
        {"a": [0.25]},
        13 * GIB + 500 * 1024**2,
        None,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers)),
        replicas=replicas,
    )
    if replicas == 1:
        (candidate,) = candidates
        assert candidate.overcommit
        assert candidate.computed_resource_claim.vram_utilization == 0.847
        assert candidate.computed_resource_claim.vram_utilization_reason is None
    else:
        assert not candidates


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "native,parameters,fits",
    [
        (32768, [], False),
        (4096, [], True),
        (32768, ["--context_length=4096"], True),
        (32768, ["--context-length={{LENGTH}}"], True),
        (4096, ["--context-length={{UNKNOWN}}"], False),
        (32768, ["--context-length=4096", "--context-length=8192"], False),
    ],
)
async def test_shared_fraction_requires_room_for_two_contexts(
    config, monkeypatch, native, parameters, fits
):
    # 32 layers x 8 KV heads x 128 x 2 bytes x K,V = 128 KiB/token.
    # 1 GiB of KV space fits two 4096-token requests or a single 8192.
    metadata = SimpleNamespace(
        max_position_embeddings=native,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_size=4096,
        torch_dtype="float16",
    )
    workers = _workers_of({"a": (1, 24)})
    selector = _selector(
        config, workers, {"a": [0.25]}, int(12.5 * GIB), None, parameters=parameters
    )
    selector._model.env["LENGTH"] = "4096"
    monkeypatch.setattr(
        selector, "_load_pretrained_config", AsyncMock(return_value=metadata)
    )
    assert bool(await selector.select_candidates(workers)) is fits


@pytest.mark.asyncio
async def test_explicit_run_command_fraction_sizes_the_claim(config):
    workers = _workers_of({"a": (1, 24)})
    (candidate,) = await _select(
        config,
        workers,
        {"a": [0.25]},
        8 * GIB,
        None,
        run_command="--mem-fraction-static=0.6",
    )
    assert candidate.computed_resource_claim.vram_utilization == 0.6
    assert candidate.computed_resource_claim.vram_utilization_reason is None
    assert _placement(candidate) == {"a": {0: int(24 * GIB * 0.6)}}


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
async def test_single_gpu_reserves_what_sglang_can_take_after_a_restart(config):
    worker = _worker(load=linux_nvidia_1_4090_24gx1, total=H100_VRAM)

    candidates = await _select(config, [worker], {"a": [0.4]}, 20 * GIB, 0.5)

    assert len(candidates) == 1
    claim = candidates[0].computed_resource_claim
    assert claim.vram == _reserved(worker, 0.5, [0])
    assert claim.vram_utilization == 0.5


@pytest.mark.asyncio
async def test_kv_cache_is_estimated_from_the_free_vram(config):
    worker = _worker(load=linux_nvidia_1_4090_24gx1, total=H100_VRAM)
    parameters = ["--mem-fraction-static=0.5"]
    kv_cache = []
    for used in (0, 0.4):
        candidates = await _select(config, [worker], {"a": [used]}, 20 * GIB, 0.5)
        kv_cache.append(
            estimate_available_kv_bytes_per_gpu(
                candidates[0],
                parameters,
                BackendEnum.SGLANG.value,
                env={"GPUSTACK_MODEL_VRAM_CLAIM": str(20 * GIB)},
                workers=[worker],
            )[0]
        )

    lost = int(H100_VRAM * 0.5) - int((H100_VRAM - int(H100_VRAM * 0.4)) * 0.5)
    assert kv_cache[0] - kv_cache[1] == lost


@pytest.mark.asyncio
async def test_binpack_prefers_the_fuller_gpu(config):
    worker = _worker(total=H100_VRAM)
    used = {"a": [0, 0.4, 0.2]}
    selector = _selector(
        config,
        [worker],
        used,
        20 * GIB,
        0.5,
        placement_strategy=PlacementStrategyEnum.BINPACK,
    )
    candidates = await selector.select_candidates([worker])

    scored = await PlacementScorer(
        selector._model, [], resource_view=selector._resource_view
    ).score(candidates)

    ranking = sorted(scored, key=lambda c: c.score, reverse=True)
    assert [c.gpu_indexes for c in ranking[:2]] == [[1], [2]]
    assert ranking[1].score > ranking[2].score


@pytest.mark.asyncio
async def test_multi_gpu_takes_enough_gpus_for_the_free_vram(config):
    """Two GPUs would do if the fraction were taken of the whole card."""
    worker = _worker()

    candidates = await _select(config, [worker], {"a": [0.18] * 4}, 24 * GIB, 0.8)

    assert [_placement(c) for c in candidates] == [{"a": _reserved(worker, 0.8)}]


@pytest.mark.parametrize("claim_gib, placed", [(41, True), (43, False)])
@pytest.mark.asyncio
async def test_multi_gpu_budget_follows_the_gpu_with_least_free_vram(
    config, claim_gib, placed
):
    """Four GPUs with 10.5 GiB each, although three of them could give 11.5 GiB."""
    worker = _worker()
    used = {"a": [0.1, 0.18, 0.1, 0.1]}

    candidates = await _select(config, [worker], used, claim_gib * GIB, 0.8)

    assert [_placement(c) for c in candidates] == (
        [{"a": _reserved(worker, 0.8)}] if placed else []
    )


@pytest.fixture
def dense_model(monkeypatch):
    """Data parallel ranks each hold a full copy of a dense model."""
    monkeypatch.setattr(ModelParameters, "is_moe", False)


@pytest.mark.asyncio
async def test_data_parallel_skips_gpus_too_small_for_one_copy(config, dense_model):
    """Two copies fit in the total of the shared GPUs, but one copy fits in neither."""
    worker = _worker(total=80 * GIB)
    used = {"a": [0.4, 0.4, 0, 0]}

    candidates = await _select(
        config, [worker], used, 30 * GIB, 0.5, parameters=["--dp-size=2"]
    )

    assert [_placement(c) for c in candidates] == [
        {"a": _reserved(worker, 0.5, [2, 3])}
    ]


@pytest.mark.asyncio
async def test_data_parallel_skips_workers_too_small_for_one_copy(config, dense_model):
    # Each worker has room for four ranks, but only b can fit 60 GiB per TP pair.
    workers = [_worker(i, name, total=80 * GIB) for i, name in enumerate("ab", 1)]
    used = {"a": [0.4] * 4, "b": []}

    candidates = await _select(
        config,
        workers,
        used,
        60 * GIB,
        0.5,
        parameters=["--tp-size=2", "--dp-size=2"],
    )

    assert [_placement(c) for c in candidates] == [{"b": _reserved(workers[1], 0.5)}]


@pytest.mark.parametrize("claim_gib, placed", [(80, True), (90, False)])
@pytest.mark.asyncio
async def test_multi_worker_budget_follows_the_gpu_with_least_free_vram(
    config, claim_gib, placed
):
    """Eight GPUs with 10.5 GiB each, although one worker could give 11.5 GiB."""
    workers = [_worker(1, "a"), _worker(2, "b")]
    used = {"a": [0.1] * 4, "b": [0.18] * 4}

    candidates = await _select(config, workers, used, claim_gib * GIB, 0.8)

    reserved = _reserved(workers[0], 0.8)
    assert [_placement(c) for c in candidates] == (
        [{"a": reserved, "b": reserved}] if placed else []
    )


@pytest.mark.parametrize("gpus_per_replica", [None, 8])
@pytest.mark.parametrize("names", ["abc", "acb", "bac"])
@pytest.mark.asyncio
async def test_multi_worker_combines_the_workers_with_most_free_vram(
    config, names, gpus_per_replica
):
    """Any pair with "b" is just too small, whatever the order of the workers."""
    workers = [_worker(i, name) for i, name in enumerate(names, 1)]
    used = {"a": [], "b": [0.06] * 4, "c": []}
    selection = {}
    if gpus_per_replica:
        selection["gpu_selector"] = GPUSelector(
            label_selector={"pool": "test"}, gpus_per_replica=gpus_per_replica
        )

    candidates = await _select(config, workers, used, 101 * GIB, 0.8, **selection)

    assert len(candidates) == 1
    assert set(_placement(candidates[0])) == {"a", "c"}


@pytest.mark.asyncio
async def test_refusal_names_the_largest_combination(config):
    """Adding "c" would give three workers, but less VRAM than "a" and "b" alone."""
    workers = [_worker(i, name) for i, name in enumerate("cabd", 1)]
    used = {"a": [], "b": [], "c": [0.5] * 4, "d": [0.6] * 4}
    selector = _selector(config, workers, used, 200 * GIB, 0.5)

    assert await selector.select_candidates(workers) == []

    message = "".join(selector.get_messages())
    assert "The optimal combination ['a', 'b'] provides" in message
    assert "There are 1 worker that can provide 4 GPUs" in message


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
    assert _placement(candidates[0]) == {"a": _reserved(worker, 0.5, [0])}


def _gpu_ids(workers):
    return [
        f"{worker.name}:{gpu.type}:{gpu.index}"
        for worker in workers
        for gpu in worker.status.gpu_devices
    ]


def _two_gpu_workers(names):
    workers = [_worker(i, name, total=80 * GIB) for i, name in enumerate(names, 1)]
    for worker in workers:
        worker.status.gpu_devices = worker.status.gpu_devices[:2]
    return workers


@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize("used_share", [0.4, 0.6], ids=["shared", "below-the-ratio"])
@pytest.mark.parametrize("names", ["abc", "acb", "bac"])
@pytest.mark.asyncio
async def test_manual_multi_worker_combines_the_workers_with_most_free_vram(
    config, names, used_share, replicas
):
    """Only "a" and "c" fit together, whatever the order of the workers."""
    workers = _two_gpu_workers(names)

    candidates = await _select(
        config,
        workers,
        {"a": [], "b": [used_share] * 2, "c": []},
        130 * GIB,
        0.5,
        replicas=replicas,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )

    assert len(candidates) == 1
    assert set(_placement(candidates[0])) == {"a", "c"}
    assert not candidates[0].overcommit


@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize(
    "used_share, overcommit",
    [(0, False), (0.2, False), (0.3, True), (0.5, True), (0.6, True), (0.9, True)],
)
@pytest.mark.asyncio
async def test_manual_data_parallel_overcommits_when_a_copy_does_not_fit(
    config, dense_model, used_share, overcommit, replicas
):
    """A fuller GPU must never be accepted where a freer one is refused."""
    workers = _two_gpu_workers("a")

    candidates = await _select(
        config,
        workers,
        {"a": [used_share] * 2},
        30 * GIB,
        0.5,
        parameters=["--dp-size=2"],
        replicas=replicas,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=2),
    )

    if overcommit and replicas > 1:
        assert candidates == []
    else:
        assert [c.overcommit for c in candidates] == [overcommit]


@pytest.mark.asyncio
async def test_manual_data_parallel_explains_the_overcommitted_copy(
    config, dense_model
):
    workers = _two_gpu_workers("a")
    selector = _selector(
        config,
        workers,
        {"a": [0.4] * 2},
        30 * GIB,
        0.5,
        parameters=["--dp-size=2"],
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=2),
    )

    assert len(await selector.select_candidates(workers)) == 1

    message = "".join(selector.get_messages())
    assert "Manual GPU selection resulted in resource overcommit." in message
    assert "Each model copy needs approximately 30.0 GiB across 1 GPUs" in message


@pytest.mark.asyncio
async def test_manual_data_parallel_refuses_gpus_too_small_when_idle(
    config, dense_model
):
    worker = _worker(total=40 * GIB)
    worker.status.gpu_devices = worker.status.gpu_devices[:2]

    candidates = await _select(
        config,
        [worker],
        {"a": []},
        30 * GIB,
        0.5,
        parameters=["--dp-size=2"],
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids([worker]), gpus_per_replica=2),
    )

    assert candidates == []


@pytest.mark.parametrize("cause", ["missing", "maintenance"])
@pytest.mark.parametrize("fraction", [None, 0.5])
@pytest.mark.parametrize("names, placed", [("abc", True), ("bac", True), ("ab", False)])
@pytest.mark.asyncio
async def test_manual_multi_worker_skips_a_worker_without_usable_gpus(
    config, names, placed, cause, fraction, text_model
):
    """Worker "b" keeps other GPUs, but none of those selected on it."""
    workers = [_worker(i, name, total=80 * GIB) for i, name in enumerate(names, 1)]
    selector = GPUSelector(
        gpu_ids=[
            f"{worker.name}:{gpu.type}:{gpu.index}"
            for worker in workers
            for gpu in worker.status.gpu_devices[:2]
        ],
        gpus_per_replica=4,
    )
    blocked = next(worker for worker in workers if worker.name == "b")
    for gpu in blocked.status.gpu_devices:
        gpu.uuid = f"gpu-{gpu.index}"
    if cause == "missing":
        blocked.status.gpu_devices = blocked.status.gpu_devices[2:]
    else:
        blocked.gpu_device_configs = {
            f"uuid:{gpu.uuid}": GPUDeviceConfig(
                uuid=gpu.uuid, maintenance=GPUMaintenance(enabled=True)
            )
            for gpu in blocked.status.gpu_devices[:2]
        }
    model = _selector(
        config, workers, {}, 130 * GIB, fraction, gpu_selector=selector
    )._model
    workers, _ = await GPUSchedulabilityFilter(model).filter(workers)
    assert {worker.name for worker in workers} == set(names)

    candidates = await _select(
        config, workers, {}, 130 * GIB, fraction, gpu_selector=selector
    )

    assert [set(_placement(c)) for c in candidates] == ([{"a", "c"}] if placed else [])


def _workers_of(sizes):
    """Build workers from ``{name: (GPU count, GiB per GPU)}``."""
    workers = []
    for worker_id, (name, (count, gib)) in enumerate(sizes.items(), 1):
        worker = _worker(worker_id, name, total=int(gib * GIB))
        worker.status.gpu_devices = worker.status.gpu_devices[:count]
        workers.append(worker)
    return workers


@pytest.fixture
def text_model(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.base_candidate_selector."
        "get_pretrained_config_with_workers",
        AsyncMock(return_value=SimpleNamespace(num_attention_heads=32)),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "width,large,claim,expected",
    [(1, 80, 60, 0.830), (1, 48, 36, 0.849), (4, 80, 100, 0.707)],
)
@pytest.mark.parametrize("manual", [False, True])
async def test_unselected_small_gpu_does_not_reprice_a_replica(
    config, text_model, width, large, claim, expected, manual
):
    workers = _workers_of({"small": (width, 24), "large": (width, large)})
    parameters = (
        ["--tp=4", "--attn-dp-size=4", "--cuda-graph-max-bs-decode=512"]
        if width == 4
        else []
    )
    pins = (
        GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=width)
        if manual
        else None
    )
    candidates = await _select(
        config,
        workers,
        {},
        claim * GIB,
        None,
        parameters=parameters,
        backend_version="1.0.0",
        gpu_selector=pins,
    )
    assert len(candidates) == 1
    candidate = candidates[0]
    assert not candidate.overcommit
    assert candidate.computed_resource_claim.vram_utilization == expected
    assert candidate.usable_vram_per_gpu == int(large * GIB * expected)
    assert _placement(candidate) == {
        "large": _reserved(workers[1], expected, range(width))
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
async def test_each_single_gpu_candidate_keeps_its_own_fraction(
    config, text_model, manual
):
    worker = _worker(total=24 * GIB)
    worker.status.gpu_devices[1].memory.total = 48 * GIB
    worker.status.gpu_devices[2].memory.total = 80 * GIB
    worker.status.gpu_devices = worker.status.gpu_devices[:3]
    pins = (
        GPUSelector(gpu_ids=_gpu_ids([worker]), gpus_per_replica=1) if manual else None
    )
    candidates = await _select(
        config, [worker], {}, 2 * GIB, None, backend_version="1.0.0", gpu_selector=pins
    )
    assert {
        c.gpu_indexes[0]: c.computed_resource_claim.vram_utilization for c in candidates
    } == {
        0: 0.704,
        1: 0.849,
        2: 0.830,
    }


@pytest.mark.asyncio
async def test_budget_window_cannot_borrow_a_lower_ratio(config, text_model):
    # 64 GiB free can cover the weights, but the 80 GiB card needs 66.4 GiB
    # free for the reservation. A nearby 24 GiB card cannot relax that gate.
    workers = _workers_of({"a": (1, 24), "b": (1, 80)})
    selector = _selector(
        config,
        workers,
        {"b": [0.2]},
        30 * GIB,
        None,
        parameters=["--tp=1"],
        backend_version="1.0.0",
    )
    assert await selector.select_candidates(workers) == []
    assert "1/2 of GPUs do not have enough" in " ".join(selector.get_messages())


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("distributed", [False, True])
async def test_budget_window_includes_its_minimum_capacity(
    config, text_model, manual, distributed
):
    # The 48 GiB cards have more free memory but neither meets its own 84.6%
    # threshold. The 81.5% budget applies only to pairs including the 40 GiB card.
    if distributed:
        workers = _workers_of({"a": (1, 48), "b": (1, 48), "c": (1, 40)})
        used = {"a": [8 / 48], "b": [8 / 48], "c": [2 / 40]}
    else:
        workers = _workers_of({"a": (3, 48)})
        workers[0].status.gpu_devices[2].memory.total = 40 * GIB
        used = {"a": [8 / 48, 8 / 48, 2 / 40]}
    pins = (
        GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=2) if manual else None
    )
    candidates = await _select(
        config,
        workers,
        used,
        61 * GIB,
        None,
        parameters=["--tp=2"],
        backend_version="1.0.0",
        gpu_selector=pins,
    )
    assert len(candidates) == 1
    assert not candidates[0].overcommit
    if distributed:
        assert "c" in _placement(candidates[0])
    else:
        assert 2 in candidates[0].gpu_indexes
    assert candidates[0].computed_resource_claim.vram_utilization == 0.815
    assert candidates[0].usable_vram_per_gpu == int(38 * GIB * 0.815)


@pytest.mark.asyncio
@pytest.mark.parametrize("fraction", [None, 0.5])
async def test_pinned_replica_uses_its_own_minimum_capacity(
    config, text_model, fraction
):
    workers = _workers_of({"other": (1, 24), "one": (1, 48), "two": (1, 80)})
    pins = GPUSelector(gpu_ids=_gpu_ids(workers[1:]), gpus_per_replica=2)
    candidates = await _select(
        config,
        workers,
        {},
        10 * GIB,
        fraction,
        gpu_selector=pins,
        backend_version="1.0.0",
        parameters=["--tp=2"],
    )
    assert len(candidates) == 1
    candidate = candidates[0]
    assert set(_placement(candidate)) == {"one", "two"}
    # The smaller participating card sets the fraction even when its fraction
    # is greater than the one computed for the larger card.
    for member in [candidate, *candidate.subordinate_workers]:
        assert member.computed_resource_claim.vram_utilization == (fraction or 0.846)


@pytest.mark.asyncio
@pytest.mark.parametrize("fraction", [None, 0.846])
async def test_single_worker_tries_overlapping_free_vram_windows(
    config, text_model, fraction
):
    workers = _workers_of({"a": (3, 48)})
    # 41 and 45 GiB fit the balance check but cannot host 72 GiB. 45 and 48 can.
    candidates = await _select(
        config,
        workers,
        {"a": [7 / 48, 3 / 48, 0]},
        72 * GIB,
        fraction,
        parameters=["--tp=2"],
        backend_version="1.0.0",
    )
    assert [_placement(c) for c in candidates] == [
        {"a": _reserved(workers[0], 0.846, [1, 2])}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim,workers_per_replica,gpus_per_worker", [(50, 1, 1), (100, 1, 2), (200, 2, 2)]
)
async def test_auto_stops_at_first_feasible_strategy(
    config, text_model, claim, workers_per_replica, gpus_per_worker
):
    workers = _workers_of({"a": (2, 80), "b": (2, 80)})
    candidates = await _select(config, workers, {}, claim * GIB, 0.8)
    assert candidates
    for candidate in candidates:
        placement = _placement(candidate)
        assert len(placement) == workers_per_replica
        assert all(len(cards) == gpus_per_worker for cards in placement.values())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "manual,small_width,skip_gpu_count_check,replicas",
    [
        (False, 2, False, 1),
        (False, 4, False, 1),
        (True, 2, False, 1),
        (True, 2, True, 1),
        (True, 2, True, 2),
    ],
)
async def test_multi_worker_fraction_uses_only_selected_workers(
    config, text_model, manual, small_width, skip_gpu_count_check, replicas
):
    sizes = {"small": (small_width, 24), "b": (2, 80), "c": (2, 80)}
    if replicas == 2:
        sizes.update({"d": (2, 80), "e": (2, 80)})
    workers = _workers_of(sizes)
    pins = (
        GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4) if manual else None
    )
    candidates = await _select(
        config,
        workers,
        {},
        100 * GIB,
        None,
        gpu_selector=pins,
        skip_gpu_count_check=skip_gpu_count_check,
        replicas=replicas,
        backend_version="1.0.0",
        parameters=["--tp=4", "--attn-dp-size=4", "--cuda-graph-max-bs-decode=512"],
    )
    assert len(candidates) == 1
    candidate = candidates[0]
    assert not candidate.overcommit
    placement = _placement(candidate)
    assert len(placement) == 2
    assert placement.keys() <= sizes.keys() - {"small"}
    for member in [candidate, *candidate.subordinate_workers]:
        assert member.computed_resource_claim.vram_utilization == 0.707
        assert set(member.computed_resource_claim.vram.values()) == {
            int(80 * GIB * 0.707)
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("fraction", [None, 0.5])
@pytest.mark.parametrize("in_command", [False, True])
@pytest.mark.parametrize(
    "width,tp,nodes,used,expected",
    [
        (4, 4, None, {}, {"a": 4}),
        (4, 4, 2, {}, {"b": 2, "c": 2}),
        (3, 4, 2, {"c": [0.3, 0.3]}, {"a": 2, "b": 2}),
        (3, 2, 2, {"a": [0.05] * 3}, {"a": 3, "b": 1}),
        (3, 2, 2, {"a": [0.12] * 3}, {"a": 3, "b": 1}),
    ],
)
async def test_manual_count_opt_out_respects_declared_nodes(
    config, text_model, fraction, in_command, width, tp, nodes, used, expected
):
    workers = _workers_of({"a": (width, 52), "b": (2, 52), "c": (2, 52)})
    parameters = [f"--tp={tp}"]
    if nodes:
        parameters.append(f"--nnodes={nodes}")
    selector = _selector(
        config,
        workers,
        used,
        2 * GIB,
        fraction,
        parameters=[] if in_command else parameters,
        run_command=" ".join(parameters) if in_command else None,
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
        skip_gpu_count_check=True,
    )
    [candidate] = await selector.select_candidates(workers)
    assert {name: len(vram) for name, vram in _placement(candidate).items()} == expected
    assert not candidate.overcommit
    assert not selector.get_messages()


@pytest.mark.asyncio
@pytest.mark.parametrize("nodes", [None, 2])
@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize("spare_pins", [False, True])
async def test_manual_count_override_retries_overcommitted_split(
    config, text_model, nodes, replicas, spare_pins
):
    # A 3+1 split needs a busy third GPU. Each Worker can still supply two.
    width = 3 if spare_pins else 2
    sizes = {"a": (3, 52), **{name: (width, 52) for name in "bcde"[: 2 * replicas]}}
    workers = _workers_of(sizes)
    used = {name: [0, 0, 0.7] for name in sizes} if spare_pins else {"a": [0.7] * 3}
    parameters = ["--tp=2"]
    if nodes:
        parameters.append(f"--nnodes={nodes}")
    selector = _selector(
        config,
        workers,
        used,
        2 * GIB,
        0.5,
        parameters=parameters,
        replicas=replicas,
        skip_gpu_count_check=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    [candidate] = await selector.select_candidates(workers)
    assert not candidate.overcommit
    placement = _placement(candidate)
    assert len(placement) == 2
    assert all(set(claim) == {0, 1} for claim in placement.values())
    if not spare_pins:
        assert "a" not in placement
    assert not selector.get_messages()


@pytest.mark.asyncio
async def test_manual_count_override_keeps_only_overcommit(config, text_model):
    workers = _workers_of({"a": (3, 52), "b": (1, 52), "c": (1, 52)})
    selector = _selector(
        config,
        workers,
        {"a": [0.7] * 3},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--nnodes=2"],
        skip_gpu_count_check=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    [candidate] = await selector.select_candidates(workers)
    assert candidate.overcommit
    assert [len(claim) for claim in _placement(candidate).values()] == [3, 1]
    assert "resource overcommit" in " ".join(selector.get_messages())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "follower,extra,expected_fraction",
    [
        ((1, 80), {"small": (2, 24)}, 0.829),
        # An overcommitted 2+2 must not displace a viable user-managed 3+1.
        ((2, 48), {"c": (2, 24), "d": (2, 24)}, 0.846),
    ],
)
async def test_manual_count_opt_out_preserves_uneven_split(
    config, text_model, follower, extra, expected_fraction
):
    workers = _workers_of({"a": (3, 80), "b": follower, **extra})
    expected = {
        "a": _reserved(workers[0], expected_fraction, [0, 1, 2]),
        "b": _reserved(workers[1], expected_fraction, [0]),
    }
    [candidate] = await _select(
        config,
        workers,
        {},
        100 * GIB,
        None,
        parameters=["--tp=2"],
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
        skip_gpu_count_check=True,
    )
    assert not candidate.overcommit
    assert _placement(candidate) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("with_cache", [False, True])
async def test_manual_count_opt_out_prices_a_partial_follower(
    config, text_model, with_cache
):
    # After removing the 24 GiB GPUs, the busy Worker ranks ahead of b by
    # width. Keep the original group, priced for the one GPU b contributes.
    workers = _workers_of({"a": (3, 80), "b": (3, 80), "busy": (2, 80)})
    for gpu in workers[1].status.gpu_devices[1:]:
        gpu.memory.total = 24 * GIB
    cache = None
    if with_cache:
        cache = ExtendedKVCacheConfig(enabled=True, ram_ratio=2.0)
        for worker in workers:
            worker.status.memory.total = 512 * GIB
    [candidate] = await _select(
        config,
        workers,
        {"busy": [0.5, 0.5]},
        100 * GIB,
        None,
        parameters=["--tp=2"],
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
        skip_gpu_count_check=True,
        replicas=2,
        extended_kv_cache=cache,
    )
    assert not candidate.overcommit
    assert candidate.computed_resource_claim.vram_utilization == 0.829
    expected = {
        "a": _reserved(workers[0], 0.829, [0, 1, 2]),
        "b": _reserved(workers[1], 0.829, [0]),
    }
    assert _placement(candidate) == expected
    if with_cache:
        [follower] = candidate.subordinate_workers
        assert candidate.computed_resource_claim.ram == 2 * sum(expected["a"].values())
        assert follower.computed_resource_claim.ram == 2 * sum(expected["b"].values())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters,reason",
    [
        ([], "SGLang needs 2 GPUs on each of its 2 nodes"),
        (["--nnodes=1"], "--nnodes=1 conflicts with the 2 allocated workers"),
    ],
)
async def test_manual_count_opt_out_reports_invalid_layout(
    config, text_model, parameters, reason
):
    workers = _workers_of({"a": (3, 80), "b": (1, 80), "s": (2, 24)})
    selector = _selector(
        config,
        workers,
        {},
        30 * GIB,
        None,
        parameters=parameters,
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
        skip_gpu_count_check=True,
    )
    assert not await selector.select_candidates(workers)
    assert reason in " ".join(selector.get_messages())


@pytest.mark.asyncio
async def test_manual_count_opt_out_keeps_selected_warning(config, text_model):
    # A greedy 3+1 cannot run TP4. The valid 2+2 still needs an overcommit.
    workers = _workers_of({"a": (3, 80), "b": (2, 80), "c": (2, 80), "s": (1, 24)})
    selector = _selector(
        config,
        workers,
        {},
        300 * GIB,
        None,
        parameters=["--tp=4"],
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
        skip_gpu_count_check=True,
    )
    [candidate] = await selector.select_candidates(workers)
    assert set(_placement(candidate)) == {"b", "c"}
    assert candidate.computed_resource_claim.vram_utilization == 0.819
    assert candidate.overcommit
    message = " ".join(selector.get_messages())
    assert "Manual GPU selection resulted in resource overcommit" in message
    assert "GPUs on each" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other_widths,parameters,expected",
    [
        ((2,), ["--tp=4"], 0.679),
        ((2, 2), ["--tp=4"], 0.679),
        (
            (2, 2),
            ["--tp=4", "--attn-dp-size=4", "--cuda-graph-max-bs-decode=512"],
            0.275,
        ),
        ((3, 1), ["--tp=4"], 0.679),
        ((3, 1), [], 0.679),
    ],
)
async def test_manual_pool_keeps_local_overcommit_before_distributed_selection(
    config, text_model, other_widths, parameters, expected
):
    sizes = {"small": (4, 24)}
    sizes.update({name: (width, 80) for name, width in zip("bc", other_widths)})
    workers = _workers_of(sizes)
    selector = _selector(
        config,
        workers,
        {},
        80 * GIB,
        None,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
        backend_version="1.0.0",
        parameters=parameters,
    )
    [candidate] = await selector.select_candidates(workers)
    assert candidate.overcommit
    assert _placement(candidate) == {"small": _reserved(workers[0], expected)}
    assert "Manual GPU selection resulted in resource overcommit" in " ".join(
        selector.get_messages()
    )


@pytest.mark.asyncio
async def test_manual_pool_preserves_local_pins_on_a_mixed_worker(config, text_model):
    workers = _workers_of({"a": (4, 80), "b": (1, 80)})
    workers[0].status.gpu_devices[0].memory.total = 24 * GIB
    [candidate] = await _select(
        config,
        workers,
        {},
        100 * GIB,
        None,
        parameters=["--tp=4"],
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
        backend_version="1.0.0",
    )
    assert candidate.overcommit
    assert _placement(candidate) == {"a": _reserved(workers[0], 0.679)}


@pytest.mark.asyncio
@pytest.mark.parametrize("manual,expected", [(True, [2, 3]), (False, [0, 1])])
async def test_manual_and_auto_keep_their_gpu_preferences(
    config, text_model, manual, expected
):
    workers = _workers_of({"a": (4, 80)})
    pins = (
        GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=2) if manual else None
    )
    [candidate] = await _select(
        config,
        workers,
        {"a": [0.45, 0.45]},
        30 * GIB,
        0.5,
        parameters=["--tp=2"],
        gpu_selector=pins,
    )
    assert candidate.gpu_indexes == expected
    assert candidate.usable_vram_per_gpu == (40 if manual else 22) * GIB


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", list(PlacementStrategyEnum))
async def test_manual_pool_uses_idle_gpus_for_a_second_replica(
    config, text_model, strategy
):
    workers = _workers_of({"a": (4, 80)})
    options = dict(
        parameters=["--tp=2"],
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=2),
        placement_strategy=strategy,
        replicas=2,
    )
    [first] = await _select(config, workers, {}, 30 * GIB, 0.5, **options)
    assert first.gpu_indexes == [0, 1]
    used = [
        first.computed_resource_claim.vram[i] / (80 * GIB) for i in first.gpu_indexes
    ]
    [second] = await _select(config, workers, {"a": used}, 30 * GIB, 0.5, **options)
    assert second.gpu_indexes == [2, 3]
    assert second.usable_vram_per_gpu == first.usable_vram_per_gpu == 40 * GIB


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters,disable_check,expected",
    [
        (["--tp=2"], False, 0.829),
        (["--tp=2"], True, 0.829),
        (["--pp-size=2"], False, 0.834),
    ],
)
async def test_manual_pool_prefers_free_pins_across_capacities(
    config, text_model, parameters, disable_check, expected
):
    workers = _workers_of({"a": (4, 80)})
    for gpu in workers[0].status.gpu_devices[2:]:
        gpu.memory.total = 24 * GIB
    selector = _selector(
        config,
        workers,
        {"a": [0, 0, 1 / 6, 1 / 6]},
        20 * GIB,
        None,
        parameters=parameters,
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=2),
    )
    if disable_check:
        selector._model.env.update(CHECK_OFF)
    [candidate] = await selector.select_candidates(workers)
    assert candidate.gpu_indexes == [0, 1]
    assert candidate.computed_resource_claim.vram_utilization == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters,used,expected",
    [
        (["--tp=4"], {"c": [0.3, 0.3]}, "ab"),
        (["--pp-size=4"], {}, "ca"),
    ],
)
@pytest.mark.parametrize("spares", [False, True], ids=["two-per-node", "with-singles"])
async def test_manual_distributed_overcommit_keeps_a_legal_group_and_warning(
    config, text_model, parameters, used, expected, spares
):
    # The 80 GiB devices can supply four ranks only as 2+1+1. Adding
    # the two single-GPU Workers must not displace a valid 2+2 fallback.
    sizes = {"a": (2, 24), "b": (2, 24), "c": (2, 80)}
    if spares:
        sizes.update({"d": (1, 80), "e": (1, 80)})
    workers = _workers_of(sizes)
    selector = _selector(
        config,
        workers,
        used,
        80 * GIB,
        None,
        parameters=parameters,
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    [candidate] = await selector.select_candidates(workers)
    assert set(_placement(candidate)) == set(expected)
    assert candidate.overcommit
    message = " ".join(selector.get_messages())
    assert "Manual GPU selection resulted in resource overcommit" in message
    assert "nnodes" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "width,claim,mode,replicas,expected,overcommit",
    [
        (2, 30, "strict", 1, "ab", False),
        (2, 80, "strict", 1, "ab", True),
        (2, 80, "warn", 1, "cd", False),
        (2, 80, "strict", 2, "cd", False),
        (3, 30, "strict", 1, "ab", False),
        (3, 80, "strict", 1, "cd", False),
    ],
)
async def test_manual_distributed_balance_respects_overcommit_policy(
    config, text_model, width, claim, mode, replicas, expected, overcommit
):
    # c+d has ample VRAM but fails SGLang's 90% TP balance check.
    # A strict single replica may relax the estimate within a whole group.
    # A partial allocation must not introduce an overcommit to improve balance.
    workers = _workers_of(
        {"a": (width, 24), "b": (width, 24), "c": (2, 48), "d": (2, 80)}
    )
    [candidate] = await _select(
        config,
        workers,
        {},
        claim * GIB,
        None,
        parameters=["--tp=4"],
        backend_version="1.0.0",
        scheduler_validation=mode,
        replicas=replicas,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert set(_placement(candidate)) == set(expected)
    assert candidate.overcommit is overcommit


@pytest.mark.asyncio
async def test_manual_distributed_overcommit_can_still_host_the_router(
    config, text_model
):
    workers = _workers_of({name: (2, 80) for name in "abcd"})
    # Only a+b have enough VRAM for the estimate. Only c+d have room for SMG.
    for worker in workers[:2]:
        worker.system_reserved.ram = worker.status.memory.total - GIB
    selector = _selector(
        config,
        workers,
        {"c": [0.18] * 2, "d": [0.18] * 2},
        220 * GIB,
        None,
        parameters=["--tp=4", "--attn-dp-size=2"],
        backend_version="1.0.0",
        managed_sglang=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)
    [candidate] = await selector.select_candidates(workers)
    assert set(_placement(candidate)) == {"c", "d"}
    assert candidate.overcommit
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters,used,expected_workers",
    [
        ([], {}, {"a", "b"}),
        (["--tp=4"], {}, {"a", "b"}),
        (["--tp=4"], {"b": [0.1, 0.1]}, {"a", "b"}),
        (["--tp=4"], {"b": [0.3, 0.3]}, {"wide", "a"}),
        (["--tp=4"], {"b": [0.9, 0.9]}, {"wide", "a"}),
    ],
)
@pytest.mark.parametrize("fraction", [None, 0.8, 0.5])
async def test_manual_distributed_prefers_whole_workers_when_they_fit(
    config, text_model, parameters, used, expected_workers, fraction
):
    workers = _workers_of({"wide": (3, 80), "a": (2, 80), "b": (2, 80)})
    [candidate] = await _select(
        config,
        workers,
        used,
        80 * GIB,
        fraction,
        parameters=parameters,
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert set(_placement(candidate)) == expected_workers
    assert not candidate.overcommit
    assert candidate.computed_resource_claim.vram_utilization == (
        fraction or (0.819 if parameters else 0.831)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "used,claim,expected",
    [
        ([0, 0.05, 0.9], 2, [2, 2]),
        ([0, 0.30, 0.9], 2, [1, 1, 1, 1]),
        ([0, 0.30, 0.3], 2, [2, 2]),
        # Two nodes are balanced but offer only 98.8 GiB. Four offer 104 GiB.
        ([0, 0.05, 0.9], 100, [1, 1, 1, 1]),
    ],
)
async def test_manual_split_prefers_fewest_balanced_workers(
    config, text_model, used, claim, expected
):
    workers = _workers_of({name: (3, 52) for name in "abcd"})
    [candidate] = await _select(
        config,
        workers,
        {w.name: used for w in workers},
        claim * GIB,
        0.5,
        parameters=["--tp=4"],
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert [len(claim) for claim in _placement(candidate).values()] == expected
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("in_command", [False, True])
@pytest.mark.parametrize(
    "widths,tp,pp,nnodes,expected",
    [
        ([3, 3], 2, 2, None, [2, 2]),
        ([3, 2], 2, 2, None, [2, 2]),
        ([3, 3, 3], 2, 2, None, [2, 2]),
        ([3, 3, 2], 2, 2, None, [2, 2]),
        ([3, 3], 4, 1, None, [2, 2]),
        ([3, 3], 1, 4, None, [2, 2]),
        ([3, 3, 3, 3], 4, 1, 4, [1, 1, 1, 1]),
        ([4, 3], 4, 1, None, [4]),
        ([4, 3], 4, 1, 2, [2, 2]),
    ],
)
async def test_manual_fixed_parallelism_takes_only_required_ranks(
    config, text_model, widths, tp, pp, nnodes, expected, in_command
):
    workers = _workers_of({name: (4, 52) for name in "abcd"[: len(widths)]})
    pins, used = [], {}
    for worker, width in zip(workers, widths):
        pins.extend(f"{worker.name}:cuda:{i}" for i in range(4 - width, 4))
        if width == 3:
            # GPU 0 is idle but outside the pool. GPU 3 is pinned but busy.
            used[worker.name] = [0, 0, 0, 0.9]
    parameters = [f"--tp={tp}"]
    if pp > 1:
        parameters.append(f"--pp-size={pp}")
    if nnodes:
        parameters.append(f"--nnodes={nnodes}")
    [candidate] = await _select(
        config,
        workers,
        used,
        2 * GIB,
        0.5,
        parameters=[] if in_command else parameters,
        run_command=" ".join(parameters) if in_command else None,
        gpu_selector=GPUSelector(gpu_ids=pins, gpus_per_replica=4),
    )
    assert candidate.parallelism == {"tp": tp, "pp": pp, "dp": 1}
    assert not candidate.overcommit
    placement = _placement(candidate)
    assert [len(claim) for claim in placement.values()] == expected
    for name, claim in placement.items():
        assert all(f"{name}:cuda:{i}" in pins for i in claim)
        assert set(claim.values()) == {26 * GIB}
    assert all(len(w.status.gpu_devices) == 4 for w in workers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "widths,parameters,distributed,hints",
    [
        ([3, 1, 1], ["--tp=2", "--pp-size=2"], True, ["2 GPUs on each of 2 Workers"]),
        (
            [3, 3],
            ["--tp=4", "--nnodes=4"],
            True,
            ["--nnodes=4", "1 GPU on each of 4 Workers"],
        ),
        (
            [2, 2, 2],
            ["--tp=4", "--nnodes=4"],
            True,
            ["--nnodes=4", "1 GPU on each of 4 Workers"],
        ),
        ([3, 3], ["--tp=4", "--nnodes=1"], True, ["--nnodes=1", "4 GPUs on 1 Worker"]),
        ([3, 1, 1], ["--tp=2", "--dp=2"], True, [SGLANG_MULTI_NODE_DP_ERROR]),
        ([3, 3], ["--tp=4"], False, ["distributed_inference_across_workers=true"]),
    ],
)
async def test_manual_fixed_parallelism_explains_insufficient_pins(
    config, text_model, widths, parameters, distributed, hints
):
    workers = _workers_of({name: (width, 52) for name, width in zip("abc", widths)})
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=parameters,
        distributed_inference_across_workers=distributed,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert not await selector.select_candidates(workers)
    message = " ".join(selector.get_messages())
    for hint in hints:
        assert hint in message
    if SGLANG_MULTI_NODE_DP_ERROR in hints:
        assert "2 GPUs on each of 2 Workers" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize("skip_gpu_count_check", [False, True])
@pytest.mark.parametrize("parameters,expected", [([], 0.831), (["--tp=4"], 0.819)])
async def test_manual_layout_counts_only_participating_pins(
    config, text_model, parameters, expected, skip_gpu_count_check
):
    workers = _workers_of({"a": (3, 80), "b": (2, 80)})
    workers[0].status.gpu_devices[0].memory.total = 24 * GIB
    [candidate] = await _select(
        config,
        workers,
        {},
        100 * GIB,
        None,
        parameters=parameters,
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
        skip_gpu_count_check=skip_gpu_count_check,
    )
    assert _placement(candidate) == {
        "a": _reserved(workers[0], expected, [1, 2]),
        "b": _reserved(workers[1], expected, [0, 1]),
    }
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "nnodes,expected,overcommit",
    [(None, "cdef", False), (2, "ab", True), (4, "cdef", False), (1, "", None)],
)
async def test_manual_distributed_compares_only_permitted_layouts(
    config, text_model, nnodes, expected, overcommit
):
    workers = _workers_of(
        {**{"a": (2, 24), "b": (2, 24)}, **{name: (1, 80) for name in "cdef"}}
    )
    parameters = ["--tp=4"]
    if nnodes:
        parameters.append(f"--nnodes={nnodes}")
    selector = _selector(
        config,
        workers,
        {},
        80 * GIB,
        None,
        parameters=parameters,
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    candidates = await selector.select_candidates(workers)
    message = " ".join(selector.get_messages())
    if not expected:
        assert not candidates
        assert "nnodes" in message
        return
    [candidate] = candidates
    assert set(_placement(candidate)) == set(expected)
    assert candidate.overcommit is overcommit
    assert (
        "Manual GPU selection resulted in resource overcommit" in message
    ) is overcommit
    assert "nnodes" not in message


@pytest.mark.asyncio
async def test_manual_distributed_pool_prefers_largest_rank_budget(config, text_model):
    workers = _workers_of({"a": (2, 80), "b": (2, 80), "c": (2, 48), "d": (2, 48)})
    [candidate] = await _select(
        config,
        workers,
        {},
        90 * GIB,
        None,
        parameters=["--tp=4"],
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert set(_placement(candidate)) == {"a", "b"}
    assert candidate.usable_vram_per_gpu == int(80 * GIB * 0.819)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "used,claim,expected",
    [
        # Prefer the smallest suitable group, then the freest GPUs within it.
        ([8, 8, 0, 0], 70, [2, 3]),
        ([36, 36, 0, 0], 42, [0, 1]),
        ([40, 40, 40, 40, 0, 0], 70, [0, 1, 2, 3]),
    ],
)
async def test_auto_gpu_group_order(config, text_model, used, claim, expected):
    worker = _worker(total=80 * GIB)
    devices = worker.status.gpu_devices
    for i in range(len(devices), len(used)):
        devices.append(devices[0].model_copy(update={"index": i, "uuid": f"gpu-{i}"}))
    [candidate] = await _select(
        config,
        [worker],
        {"a": [n / 80 for n in used]},
        claim * GIB,
        0.5,
    )
    assert candidate.gpu_indexes == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("parameters", [[], ["--tp=2"]])
async def test_auto_drops_unusable_gpus_before_grouping(
    config, text_model, distributed, parameters
):
    # The 65 GiB card would split 67/69/74 GiB into two groups but cannot
    # meet the reservation of any eligible layout.
    shares = [n / 80 for n in (15, 13, 11, 6)]
    if distributed:
        workers = _workers_of({name: (1, 80) for name in "abcd"})
        used = {w.name: [share] for w, share in zip(workers, shares)}
    else:
        workers = _workers_of({"a": (4, 80)})
        used = {"a": shares}
    [candidate] = await _select(
        config,
        workers,
        used,
        80 * GIB,
        None,
        parameters=parameters,
        backend_version="1.0.0",
    )
    if distributed:
        assert set(_placement(candidate)) == {"c", "d"}
    else:
        assert candidate.gpu_indexes == [3, 2]


@pytest.mark.asyncio
async def test_implicit_tp_can_lower_the_group_reservation(config, text_model):
    workers = _workers_of({"a": (4, 24)})
    [candidate] = await _select(
        config, workers, {"a": [0.3] * 4}, 44 * GIB, None, backend_version="1.0.0"
    )
    assert candidate.gpu_indexes == [0, 1, 2, 3]
    assert candidate.computed_resource_claim.vram_utilization == 0.679


@pytest.mark.asyncio
async def test_auto_distributed_prefers_smaller_free_vram_pool_before_width(
    config, text_model
):
    workers = _workers_of({name: (1 if name in "abcd" else 2, 80) for name in "abcdef"})
    [candidate] = await _select(
        config,
        workers,
        {name: [0.15] for name in "abcd"},
        110 * GIB,
        0.8,
        parameters=["--tp=4"],
    )
    assert set(_placement(candidate)) == set("abcd")


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", list(PlacementStrategyEnum))
@pytest.mark.parametrize("fraction", [None, 0.75])
async def test_manual_pool_prefers_balanced_tp_before_scoring(
    config, text_model, strategy, fraction
):
    workers = _workers_of({"a": (3, 80)})
    workers[0].status.gpu_devices[2].memory.total = 48 * GIB
    selector = _selector(
        config,
        workers,
        {},
        50 * GIB,
        fraction,
        parameters=["--tp=2"],
        placement_strategy=strategy,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=2),
        backend_version="1.0.0",
    )
    candidates = await selector.select_candidates(workers)
    scored = await PlacementScorer(
        selector._model, [], workers=workers, resource_view=selector._resource_view
    ).score(candidates)
    winner = max(scored, key=lambda c: c.score)
    assert set(winner.gpu_indexes) == {0, 1}
    assert winner.computed_resource_claim.vram_utilization == (fraction or 0.829)


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_check", [False, True])
async def test_manual_pool_prefers_balanced_worker_when_available(
    config, text_model, disable_check
):
    workers = _workers_of({"mixed": (2, 80), "balanced": (2, 80)})
    workers[0].status.gpu_devices[1].memory.total = 48 * GIB
    selector = _selector(
        config,
        workers,
        {},
        50 * GIB,
        None,
        parameters=["--tp=2"],
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=2),
        backend_version="1.0.0",
    )
    if disable_check:
        selector._model.env.update(CHECK_OFF)
    candidates = await selector.select_candidates(workers)
    assert {c.worker.name for c in candidates} == (
        {"mixed", "balanced"} if disable_check else {"balanced"}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("balanced", [True, False])
async def test_manual_pool_can_reuse_a_gpu_in_a_balanced_window(
    config, text_model, balanced
):
    workers = _workers_of({"a": (3, 48)})
    # The first two GPUs have the highest free ratios but cannot run TP together.
    used = {"a": [0, 7 / 48, 8 / 48]}
    if not balanced:
        used["a"][2] = 0.7
    [candidate] = await _select(
        config,
        workers,
        used,
        50 * GIB,
        0.8,
        parameters=["--tp=2"],
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=2),
    )
    assert set(candidate.gpu_indexes) == ({1, 2} if balanced else {0, 1})
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters,expected,too_large",
    [
        ([], 0.679, 66),
        (["--attn-dp-size=4"], 0.601, 60),
    ],
)
async def test_implicit_tp_budget_matches_launch_width(
    config, text_model, parameters, expected, too_large
):
    workers = _workers_of({"a": (4, 24)})
    for options in (parameters, [*parameters, "--tp=4"]):
        kwargs = dict(parameters=options, backend_version="1.0.0")
        [candidate] = await _select(config, workers, {}, 54 * GIB, None, **kwargs)
        assert candidate.parallelism["tp"] == 4
        assert candidate.computed_resource_claim.vram_utilization == expected
        assert candidate.computed_resource_claim.vram == _reserved(workers[0], expected)
        assert not await _select(config, workers, {}, too_large * GIB, None, **kwargs)


@pytest.mark.asyncio
async def test_implicit_tp_reports_exhausted_graph_budget(config, text_model):
    workers = _workers_of({"a": (4, 16)})
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        None,
        parameters=["--attn-dp-size=4", "--cuda-graph-max-bs-decode=598"],
        backend_version="1.0.0",
    )
    assert await selector.select_candidates(workers) == []
    message = " ".join(selector.get_messages())
    assert "no VRAM" in message and "CUDA Graph" in message
    assert "must be divisible" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["auto", "pinned", "pool"])
async def test_implicit_distributed_budget_matches_launch_layout(
    config, text_model, selection
):
    sizes = {"a": (4, 80), "b": (4, 80)}
    if selection == "pool":
        sizes["c"] = (4, 80)
    workers = _workers_of(sizes)
    pins = (
        GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=8)
        if selection != "auto"
        else None
    )
    fractions = []
    for parameters in ([], ["--tp=4", "--pp-size=2"]):
        [candidate] = await _select(
            config,
            workers,
            {},
            300 * GIB,
            None,
            parameters=parameters,
            backend_version="1.0.0",
            gpu_selector=pins,
        )
        assert (candidate.parallelism["tp"], candidate.parallelism["pp"]) == (4, 2)
        fractions.append(candidate.computed_resource_claim.vram_utilization)
        assert (
            candidate.subordinate_workers[0].computed_resource_claim.vram_utilization
            == fractions[-1]
        )
    assert fractions[0] == fractions[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("fraction", [None, 0.846])
async def test_smaller_window_leaves_room_for_second_replica(
    config, text_model, fraction
):
    workers = _workers_of({"a": (4, 48)})
    used = {"a": [7 / 48, 7 / 48, 0, 0]}
    options = dict(
        parameters=["--tp=2"],
        backend_version="1.0.0",
        placement_strategy=PlacementStrategyEnum.BINPACK,
    )
    [first] = await _select(config, workers, used, 60 * GIB, fraction, **options)
    assert set(first.gpu_indexes) == {0, 1}
    for index, reserved in first.computed_resource_claim.vram.items():
        used["a"][index] += reserved / (48 * GIB)
    [second] = await _select(config, workers, used, 74 * GIB, fraction, **options)
    assert set(second.gpu_indexes) == {2, 3}


CHECK_OFF = {"SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false"}


@pytest.mark.asyncio
@pytest.mark.parametrize("a_free,b_free", [(56, 56), (72, 65)])
@pytest.mark.parametrize(
    "parameters,command,env,expected",
    [
        (["--tp=2", "--pp-size=2"], None, {}, [1, 2]),
        ([], "--tp=2 --pp-size=2", {}, [1, 2]),
        ([], "--tp={{gpu_count}} --pp-size=2", {}, [1, 2]),
        (["--tp=4"], None, CHECK_OFF, [0, 1]),
        (["--tp=1", "--pp-size=4"], None, {}, [0, 1]),
    ],
)
async def test_manual_split_balances_pinned_subsets_across_workers(
    config, text_model, a_free, b_free, parameters, command, env, expected
):
    workers = _workers_of({"a": (3, 80), "b": (3, 80)})
    pins = _gpu_ids(workers)
    # Even when A's 80/72 GiB pair is locally balanced, it cannot join B's 65 GiB GPUs.
    selector = _selector(
        config,
        workers,
        {"a": [0, 1 - a_free / 80, 1 - a_free / 80], "b": [1 - b_free / 80] * 3},
        2 * GIB,
        0.5,
        parameters=parameters,
        run_command=command,
        gpu_selector=GPUSelector(gpu_ids=pins, gpus_per_replica=4),
    )
    selector._model.env.update(env)
    [candidate] = await selector.select_candidates(workers)
    assert _placement(candidate) == {
        "a": _reserved(workers[0], 0.5, expected),
        "b": _reserved(workers[1], 0.5, [0, 1]),
    }
    assert not candidate.overcommit
    assert _gpu_ids(workers) == pins


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fraction,claim,load,no_ram",
    [
        (0.5, 170, 0.01, False),
        (None, 280, 0.01, False),
        (0.5, 2, 0.6, False),
        (0.5, 2, 0.01, True),
    ],
)
async def test_manual_vram_windows_skip_impossible_budgets(
    config, text_model, fraction, claim, load, no_ram
):
    workers = _workers_of({name: (3, 80) for name in "abcdefgh"})
    used = {
        w.name: [load + (3 * i + j) / 10000 for j in range(3)]
        for i, w in enumerate(workers)
    }
    selector = _selector(
        config,
        workers,
        used,
        claim * GIB,
        fraction,
        parameters=["--tp=4"],
        replicas=2,
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    if no_ram:
        selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)
        for worker in workers:
            worker.system_reserved.ram = worker.status.memory.total
    with patch.object(
        selector, "_manual_width_trials", wraps=selector._manual_width_trials
    ) as trials:
        assert not await selector.select_candidates(workers)
    # No width needs a second attempt if every Worker falls short.
    widths = [call.args[-1] for call in trials.call_args_list]
    assert len(widths) == len(set(widths))
    assert "does not allow overcommit" in " ".join(selector.get_messages())


@pytest.mark.asyncio
@pytest.mark.parametrize("template", [False, True])
@pytest.mark.parametrize("primary_ram", [1, 3])
@pytest.mark.parametrize("extra_pair", [False, True])
async def test_manual_vram_windows_respect_pinned_router_primary(
    config, text_model, template, primary_ram, extra_pair
):
    # Two whole Workers must not displace a pinned primary with spare GPUs.
    sizes = (
        {"a": (3, 80), "b": (2, 80), "c": (2, 80)}
        if extra_pair
        else {"a": (3, 80), "b": (3, 80)}
    )
    workers = _workers_of(sizes)
    a = workers[0]
    a.system_reserved.ram = a.status.memory.total - primary_ram * GIB
    # A's 56 GiB pair can join B's 58 GiB GPUs. B ranks first by free VRAM.
    parameters = [] if template else ["--tp=2", "--pp-size=2"]
    selector = _selector(
        config,
        workers,
        {
            "a": [0, 0.3, 0.3],
            **{w.name: [0.275] * len(w.status.gpu_devices) for w in workers[1:]},
        },
        2 * GIB,
        0.5,
        parameters=[*parameters, "--attn-dp-size=2"],
        run_command="--tp={{gpu_count}} --pp-size=2" if template else None,
        managed_sglang=True,
        backend_version="1.0.0",
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env.update(
        GPUSTACK_MAIN_WORKER="a", GPUSTACK_MODEL_RAM_CLAIM=str(GIB)
    )
    candidates = await selector.select_candidates(workers)
    if primary_ram == 1:
        assert not candidates
        message = " ".join(selector.get_messages())
        assert "Worker a" in message and "RAM for SMG" in message
        return

    [candidate] = candidates
    [follower] = candidate.subordinate_workers
    assert candidate.worker.id == a.id and follower.worker_id != a.id
    assert candidate.gpu_indexes == [1, 2]
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY
    assert follower.computed_resource_claim.ram == GIB
    assert not candidate.overcommit


@pytest.mark.asyncio
async def test_manual_subset_balance_keeps_router_and_capacity_claims(
    config, text_model
):
    a, b = workers = _workers_of({"a": (3, 48), "b": (3, 48)})
    a.status.gpu_devices[0].memory.total = 80 * GIB
    a.system_reserved.ram = a.status.memory.total - GIB
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        None,
        parameters=["--tp=4", "--attn-dp-size=2"],
        backend_version="1.0.0",
        managed_sglang=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)
    [candidate] = await selector.select_candidates(workers)
    [follower] = candidate.subordinate_workers
    assert candidate.worker.name == "b"
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY
    assert follower.computed_resource_claim.ram == GIB
    fraction = candidate.computed_resource_claim.vram_utilization
    assert _placement(candidate) == {
        "a": _reserved(a, fraction, [1, 2]),
        "b": _reserved(b, fraction, [0, 1]),
    }
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [2, 3], ids=["whole-workers", "split-stages"])
@pytest.mark.parametrize(
    "sizes,used,env,expected",
    [
        ([80, 48, 48], {}, {}, "bc"),
        ([48, 80, 48], {}, {}, "ac"),
        ([80, 80, 80], {"b": 0.4, "c": 0.4}, {}, "bc"),
        ([80, 72, 72], {}, {}, "ab"),
        ([80, 71, 71], {}, {}, "bc"),
        ([80, 80, 48, 48], {}, {}, "ab"),
        ([80, 48, 48], {}, CHECK_OFF, "ab"),
        ([80, 48, 48], {"c": 0.75}, {}, "ab"),
        ([80, 48, 32], {}, {}, "ab"),
    ],
)
async def test_manual_pipeline_prefers_balanced_free_vram(
    config, pinned, sizes, used, env, expected
):
    workers = _workers_of({name: (pinned, size) for name, size in zip("abcd", sizes)})
    selector = _selector(
        config,
        workers,
        {name: [share] * pinned for name, share in used.items()},
        2 * GIB,
        0.5,
        run_command="--tp={{gpu_count}} --pp-size=2",
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env.update(env)
    [candidate] = await selector.select_candidates(workers)
    placement = _placement(candidate)
    assert set(placement) == set(expected)
    assert all(len(claim) == 2 for claim in placement.values())
    assert not candidate.overcommit
    assert all(len(w.status.gpu_devices) == pinned for w in workers)


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [2, 3], ids=["whole-workers", "split-stages"])
@pytest.mark.parametrize(
    "sizes,low_ram,managed,env,expected",
    [
        ([52, 52], "a", True, {}, "ba"),
        ([52, 52], "a", True, CHECK_OFF, "ba"),
        ([80, 52, 51], "a", True, CHECK_OFF, "ba"),
        ([52, 51, 50], "ab", True, CHECK_OFF, "ca"),
        ([52, 51, 50], "ab", True, {**CHECK_OFF, "GPUSTACK_MAIN_WORKER": "a"}, None),
        ([52, 52], "a", True, {"GPUSTACK_MAIN_WORKER": "other"}, "ba"),
        ([52, 51], "a", True, {"GPUSTACK_MAIN_WORKER": " a "}, None),
        ([80, 52, 51], "b", True, {"GPUSTACK_MAIN_WORKER": "b"}, None),
        ([80, 52, 51], "b", True, {"GPUSTACK_MAIN_WORKER": "a"}, "ab"),
        ([52, 51, 50], "ab", True, {"GPUSTACK_MAIN_WORKER": "b"}, None),
        ([80, 52, 51], "b", True, {}, "cb"),
        ([52, 51, 50], "ab", True, {}, "ca"),
        ([80, 52, 51], "", True, {}, "bc"),
        ([80, 52, 51], "b", False, {}, "bc"),
        ([80, 79, 52, 51], "a", True, {}, "cd"),
    ],
)
async def test_manual_router_keeps_engine_only_workers_as_followers(
    config, pinned, sizes, low_ram, managed, env, expected, caplog
):
    workers = _workers_of({name: (pinned, size) for name, size in zip("abcd", sizes)})
    for worker in workers:
        if worker.name in low_ram:
            worker.system_reserved.ram = worker.status.memory.total - GIB
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--attn-dp-size=2"],
        managed_sglang=managed,
        run_command="--tp={{gpu_count}} --pp-size=2",
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env.update(env, GPUSTACK_MODEL_RAM_CLAIM=str(GIB))

    candidates = await selector.select_candidates(workers)
    if expected is None:
        assert not candidates
        messages = " ".join(selector.get_messages())
        assert "GPUSTACK_MAIN_WORKER" in messages + caplog.text
        assert "RAM for SMG" in messages
        return
    if expected == "ab":
        assert "GPUSTACK_MAIN_WORKER" in caplog.text

    [candidate] = candidates
    [follower] = candidate.subordinate_workers
    assert candidate.worker.name == expected[0]
    assert follower.worker_name == expected[1]
    assert len(candidate.gpu_indexes) == len(follower.gpu_indexes) == 2
    router_ram = ROUTER_DEFAULT_MEMORY if managed else 0
    assert candidate.computed_resource_claim.ram == GIB + router_ram
    assert follower.computed_resource_claim.ram == GIB
    assert candidate.computed_resource_claim.vram_utilization == 0.5
    assert follower.computed_resource_claim.vram_utilization == 0.5
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["no-ram", "busy-gpus"])
@pytest.mark.parametrize("fixed", [False, True])
async def test_manual_router_promotion_with_an_ineligible_extra_worker(
    config, busy, fixed
):
    width = 3 if fixed else 2
    parameters = ["--tp=2", "--pp-size=2"] if fixed else []
    workers = _workers_of({"a": (width, 52), "b": (width, 51), "c": (2, 50)})
    workers[0].system_reserved.ram = workers[0].status.memory.total - GIB
    if not busy:
        workers[2].system_reserved.ram = workers[2].status.memory.total
    selector = _selector(
        config,
        workers,
        {"c": [0.9, 0.9]} if busy else {},
        2 * GIB,
        0.5,
        parameters=[*parameters, "--attn-dp-size=2"],
        managed_sglang=True,
        run_command=None if fixed else "--tp={{gpu_count}} --pp-size=2",
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env.update(CHECK_OFF, GPUSTACK_MODEL_RAM_CLAIM=str(GIB))

    [candidate] = await selector.select_candidates(workers)
    [follower] = candidate.subordinate_workers
    assert candidate.worker.name == "b"
    assert follower.worker_name == "a"
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY
    assert follower.computed_resource_claim.ram == GIB
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True])
async def test_manual_router_promotion_preserves_worker_resources(
    config, busy, monkeypatch
):
    a, b = workers = _workers_of({"a": (4, 52), "b": (4, 51)})
    a.system_reserved.ram = a.status.memory.total - GIB
    a.ip, a.ifname = "192.0.2.1", "eth1"
    b.ip, b.ifname = "192.0.2.2", "eth2"
    pins = _gpu_ids(workers)
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=[pins[i] for i in (0, 2, 5, 7)]),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)
    if busy:
        instance = ModelInstance(
            id=20,
            worker_id=a.id,
            distributed_servers=DistributedServers(
                subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=99)]
            ),
        )
        instance.model = new_model(
            2, "other", huggingface_repo_id="org/other", backend=BackendEnum.SGLANG
        )
        selector._model_instances.append(instance)
        assert not await selector.select_candidates(workers)
        return

    def addresses(worker, indexes):
        return [f"10.0.{worker.id}.{i + 1}" for i in indexes]

    monkeypatch.setattr(selector, "_get_worker_gpu_addresses", addresses)
    [candidate] = await selector.select_candidates(workers)
    [follower] = candidate.subordinate_workers
    assert candidate.worker.id == b.id
    assert candidate.gpu_indexes == [1, 3]
    assert candidate.gpu_addresses == addresses(b, [1, 3])
    assert follower.worker_id == a.id
    assert (follower.worker_ip, follower.worker_ifname) == (a.ip, a.ifname)
    assert follower.gpu_indexes == [0, 2]
    assert follower.gpu_addresses == addresses(a, [0, 2])
    assert _placement(candidate) == {
        "b": _reserved(b, 0.5, [1, 3]),
        "a": _reserved(a, 0.5, [0, 2]),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
@pytest.mark.parametrize(
    "parameters, run_command",
    [
        (["--tp=2", "--pp-size=2", "--attn-dp-size=2"], None),
        (["--attn-dp-size=2"], "--tp={{gpu_count}} --pp-size=2"),
    ],
    ids=["fixed-tp", "template-tp"],
)
@pytest.mark.parametrize(
    "sizes",
    [(52, 52), (54, 52), (50, 52)],
    ids=["equal-vram", "a-more-vram", "b-more-vram"],
)
async def test_manual_router_overcommit_fallback_is_order_and_vram_independent(
    config, order, parameters, run_command, sizes
):
    """With one manual replica and insufficient engine RAM on Worker a, the
    fallback selects Worker b as primary in every input order and VRAM tiebreak."""
    size_by_name = dict(zip(("a", "b"), sizes))
    workers = _workers_of({name: (2, size_by_name[name]) for name in order})
    for worker in workers:
        if worker.name == "a":
            worker.system_reserved.ram = worker.status.memory.total
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=parameters,
        run_command=run_command,
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)

    [candidate] = await selector.select_candidates(workers)
    [follower] = candidate.subordinate_workers
    assert candidate.worker.name == "b"
    assert follower.worker_name == "a"
    assert candidate.overcommit is True
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY
    assert follower.computed_resource_claim.ram == GIB
    assert (
        "Worker a requires 1.0 GiB of RAM, but only 0.0 GiB is allocatable."
        in " ".join(selector.get_messages())
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sizes",
    [(52, 52, 52), (54, 52, 50)],
    ids=["equal-vram", "lowest-vram-last"],
)
@pytest.mark.parametrize(
    "gpus_per_replica, pp_size",
    [(4, 2), (6, 3)],
    ids=["two-of-three", "all-three"],
)
async def test_manual_router_overcommit_fallback_promotes_last_of_three_workers(
    config, sizes, gpus_per_replica, pp_size
):
    """When only the third Worker can host SMG, fallback promotes it first."""
    workers = _workers_of(
        {name: (2, size) for name, size in zip(("a", "b", "c"), sizes)}
    )
    for worker in workers[:2]:
        worker.system_reserved.ram = worker.status.memory.total
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", f"--pp-size={pp_size}", "--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(
            gpu_ids=_gpu_ids(workers), gpus_per_replica=gpus_per_replica
        ),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)

    [candidate] = await selector.select_candidates(workers)
    assert candidate.worker.name == "c"
    if gpus_per_replica == 4:
        assert candidate.subordinate_workers[0].worker_name == "a"
    assert candidate.overcommit is True
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY


@pytest.mark.asyncio
async def test_manual_router_main_worker_promotion_keeps_overcommit_warning(
    config, caplog
):
    """Promoting GPUSTACK_MAIN_WORKER in fallback keeps the overcommit warning."""
    workers = _workers_of({"a": (2, 52), "b": (2, 54)})
    workers[1].system_reserved.ram = workers[1].status.memory.total
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env.update(
        GPUSTACK_MAIN_WORKER="a", GPUSTACK_MODEL_RAM_CLAIM=str(GIB)
    )

    with caplog.at_level("INFO"):
        [candidate] = await selector.select_candidates(workers)
    assert candidate.worker.name == "a"
    assert candidate.overcommit is True
    assert (
        "Worker b requires 1.0 GiB of RAM, but only 0.0 GiB is allocatable."
        in " ".join(selector.get_messages())
    )
    assert "GPUSTACK_MAIN_WORKER selects a as the primary Worker." in caplog.text


@pytest.mark.asyncio
async def test_manual_router_main_worker_promotion_respects_distributed_limit(
    config, caplog
):
    """Fallback does not promote GPUSTACK_MAIN_WORKER when it is ineligible."""
    workers = _workers_of({"a": (2, 52), "b": (2, 54)})
    workers[1].system_reserved.ram = workers[1].status.memory.total
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env.update(
        GPUSTACK_MAIN_WORKER="a", GPUSTACK_MODEL_RAM_CLAIM=str(GIB)
    )
    existing = ModelInstance(
        id=20,
        worker_id=workers[0].id,
        distributed_servers=DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=99)]
        ),
    )
    existing.model = new_model(
        2, "other", huggingface_repo_id="org/other", backend=BackendEnum.SGLANG
    )
    selector._model_instances.append(existing)

    assert await selector.select_candidates(workers) == []
    assert "Skipping GPUSTACK_MAIN_WORKER promotion to a" in caplog.text
    messages = " ".join(selector.get_messages())
    assert "only one distributed SGLang instance" in messages
    assert "Worker 'a'" in messages


def test_format_sglang_smg_ram_message_multi_candidate_summary(config):
    """Multi-candidate SMG rejection summarizes up to three distinct Workers."""
    from gpustack.policies.base import ModelInstanceScheduleCandidate
    from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
        format_sglang_smg_ram_message,
    )

    workers = _workers_of({name: (1, 16) for name in ("a", "b", "c", "d")})
    for idx, worker in enumerate(workers):
        worker.system_reserved.ram = worker.status.memory.total - idx * 512 * 1024**2
    selector = _selector(config, workers, {}, GIB, 0.5, managed_sglang=True)
    candidates = [
        ModelInstanceScheduleCandidate(
            worker=worker,
            gpu_indexes=[0],
            computed_resource_claim=ComputedResourceClaim(ram=GIB),
        )
        for worker in workers
    ]

    two_msg = format_sglang_smg_ram_message(candidates[:2], selector)
    assert (
        "Worker a requires 3.0 GiB of RAM, but only 0.0 GiB is allocatable" in two_msg
    )
    assert (
        "Worker b requires 3.0 GiB of RAM, but only 0.5 GiB is allocatable" in two_msg
    )
    assert " more." not in two_msg

    four_msg = format_sglang_smg_ram_message(candidates, selector)
    assert (
        "Worker c requires 3.0 GiB of RAM, but only 1.0 GiB is allocatable" in four_msg
    )
    assert "Worker d" not in four_msg
    assert "; and 1 more." in four_msg


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "order, ram_gib_by_name, env, expected_worker, expected_avail",
    [
        (("a", "b"), {"a": 0, "b": 1}, {}, "a", "0 GiB"),
        (("b", "a"), {"a": 0, "b": 1}, {}, "b", "1 GiB"),
        (("a", "b"), {"a": 0, "b": 64}, {"GPUSTACK_MAIN_WORKER": "a"}, "a", "0 GiB"),
        (("b", "a"), {"a": 0, "b": 64}, {"GPUSTACK_MAIN_WORKER": "a"}, "a", "0 GiB"),
    ],
    ids=["no-host-ab", "no-host-ba", "pinned-a-ab", "pinned-a-ba"],
)
async def test_manual_router_overcommit_fallback_rejects_when_no_worker_fits_and_names_worker(
    config, order, ram_gib_by_name, env, expected_worker, expected_avail
):
    """When no eligible primary fits SMG, rejection names it and its free RAM."""
    workers = _workers_of({name: (2, 52) for name in order})
    for worker in workers:
        free_gib = ram_gib_by_name[worker.name]
        if free_gib < 64:
            worker.system_reserved.ram = worker.status.memory.total - free_gib * GIB
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env.update(env, GPUSTACK_MODEL_RAM_CLAIM=str(GIB))

    assert await selector.select_candidates(workers) == []
    messages = " ".join(selector.get_messages())
    assert "RAM for SMG" in messages
    assert f"Worker {expected_worker}" in messages
    assert "3 GiB" in messages
    assert expected_avail in messages


def test_promote_manual_router_primary_handles_missing_status_and_selection(config):
    """Promotion handles None worker status and None _selected_gpu_workers cleanly."""
    workers = _workers_of({"a": (2, 52), "b": (2, 52)})
    workers[0].status = None
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers[1:]), gpus_per_replica=4),
    )
    selector._selected_gpu_workers = None
    selector._model.env["GPUSTACK_MAIN_WORKER"] = "a"

    ranked = selector._promote_manual_router_primary(workers, 0.5, "cuda")
    assert [w.name for w in ranked] == ["a", "b"]

    selector._selected_gpu_workers = ["a", "b"]
    selector._selected_gpu_indexes_by_gpu_type_and_worker = {"cuda": {"b": [0, 1]}}
    ranked_pinned = selector._promote_manual_router_primary(workers, 0.5, "cuda")
    assert [w.name for w in ranked_pinned] == ["a", "b"]

    selector._model.env.pop("GPUSTACK_MAIN_WORKER")
    ranked_auto = selector._promote_manual_router_primary(workers, 0.5, "cuda")
    assert [w.name for w in ranked_auto] == ["a", "b"]

    # With exact_total False -> True across remaining reported GPUs, valid Worker promotes.
    selector._gpu_count = 2
    ranked_exact = selector._promote_manual_router_primary(workers, 0.5, "cuda")
    assert [w.name for w in ranked_exact] == ["b", "a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
async def test_manual_router_overcommit_fallback_still_rejects_two_replicas(
    config, order
):
    """Multi-replica manual placement still rejects overcommit in both orders."""
    workers = _workers_of({name: (2, 52) for name in order})
    for worker in workers:
        if worker.name == "a":
            worker.system_reserved.ram = worker.status.memory.total
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        replicas=2,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)

    assert await selector.select_candidates(workers) == []
    assert "does not allow overcommit" in " ".join(selector.get_messages())


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [2, 3])
@pytest.mark.parametrize("shortage", ["ram", "vram"])
async def test_manual_balance_does_not_introduce_overcommit(config, pinned, shortage):
    workers = _workers_of(
        {"a": (pinned, 80), "b": (pinned, 64), "c": (pinned, 48), "d": (pinned, 48)}
    )
    selector = _selector(
        config,
        workers,
        {},
        (110 if shortage == "vram" else 2) * GIB,
        0.5,
        run_command="--tp={{gpu_count}} --pp-size=2",
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    if shortage == "ram":
        selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(4 * GIB)
        workers[-1].system_reserved.ram = workers[-1].status.memory.total - GIB
    [candidate] = await selector.select_candidates(workers)
    assert set(_placement(candidate)) == {"a", "b"}
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["missing", "maintenance"])
async def test_manual_balance_does_not_promote_a_partial_primary(config, cause):
    workers = _workers_of({"a": (2, 80), "b": (3, 50), "c": (2, 48)})
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        run_command="--tp={{gpu_count}} --pp-size=2",
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    blocked = workers[1]
    if cause == "missing":
        blocked.status.gpu_devices.pop()
    else:
        gpu = blocked.status.gpu_devices[-1]
        blocked.gpu_device_configs = {
            f"uuid:{gpu.uuid}": GPUDeviceConfig(
                uuid=gpu.uuid, maintenance=GPUMaintenance(enabled=True)
            )
        }
    workers, _ = await GPUSchedulabilityFilter(selector._model).filter(workers)
    [candidate] = await selector.select_candidates(workers)
    assert all(set(claim) == {0, 1} for claim in _placement(candidate).values())
    assert len(_placement(candidate)) == 2
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["strict", "warn"])
@pytest.mark.parametrize(
    "params,claim,low_router_ram,expected",
    [
        (["--dp-size=2"], 56, "", "ab"),
        (["--dp-size=2"], 40, "", "cd"),
        (["--pp-size=2", "--attn-dp-size=2"], 2, "c", "dc"),
        (["--pp-size=2", "--attn-dp-size=2"], 2, "cd", "ab"),
        (["--pp-size=2", "--dp-size=2", "--enable-dp-attention"], 2, "c", "dc"),
        (["--pp-size=2", "--dp-size=2", "--enable-dp-attention"], 2, "cd", "ab"),
    ],
)
async def test_manual_balance_respects_copy_and_router_budgets(
    config, dense_model, params, claim, low_router_ram, expected, mode
):
    workers = _workers_of({"a": (2, 80), "b": (2, 64), "c": (2, 48), "d": (2, 48)})
    selector = _selector(
        config,
        workers,
        {},
        claim * GIB,
        0.5,
        parameters=["--tp=2", *params],
        managed_sglang=True,
        scheduler_validation=mode,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    for worker in workers:
        if worker.name in low_router_ram:
            worker.system_reserved.ram = worker.status.memory.total - GIB
    candidates = await selector.select_candidates(workers)
    # Warn mode still exercises per-copy capacity on multi-worker independent DP.
    independent = "--dp-size=2" in params and "--enable-dp-attention" not in params
    if independent and mode == "strict":
        assert not candidates
        assert SGLANG_MULTI_NODE_DP_ERROR in selector.get_messages()
        return
    [candidate] = candidates
    assert (SGLANG_MULTI_NODE_DP_ERROR in candidate.validation_warnings) == independent
    assert candidate.worker.name == expected[0]
    assert set(_placement(candidate)) == set(expected)
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [2, 3], ids=["whole-workers", "split-stages"])
@pytest.mark.parametrize("low_ram,expected", [("b", "cd"), ("bc", "de")])
async def test_manual_balance_retries_primaries_with_router_ram(
    config, pinned, low_ram, expected
):
    workers = _workers_of(
        {name: (pinned, size) for name, size in zip("abcde", [80, 52, 51, 50, 48])}
    )
    for worker in workers:
        if worker.name in low_ram:
            worker.system_reserved.ram = worker.status.memory.total - GIB
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        run_command="--tp={{gpu_count}} --pp-size=2",
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._managed_sglang = True
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)
    [candidate] = await selector.select_candidates(workers)

    assert candidate.worker.name == expected[0]
    assert set(_placement(candidate)) == set(expected)
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY
    assert candidate.subordinate_workers[0].computed_resource_claim.ram == GIB
    assert not candidate.overcommit


@pytest.mark.asyncio
async def test_manual_balance_keeps_the_selected_workers_overcommit_reason(config):
    workers = _workers_of({"a": (2, 80), "b": (2, 64), "c": (2, 48), "d": (2, 48)})
    workers[0].system_reserved.ram = workers[0].status.memory.total - GIB
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2"],
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(4 * GIB)
    busy = ModelInstance(
        id=20,
        name="busy",
        worker_id=workers[2].id,
        model_id=2,
        model_name="other",
        distributed_servers=DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=99)]
        ),
    )
    busy.model = new_model(
        2, "other", huggingface_repo_id="org/other", backend=BackendEnum.SGLANG
    )
    selector._model_instances.append(busy)
    [candidate] = await selector.select_candidates(workers)
    assert set(_placement(candidate)) == {"a", "b"}
    assert candidate.overcommit
    assert "Worker a requires" in " ".join(selector.get_messages())


@pytest.mark.asyncio
@pytest.mark.parametrize("tp,pp,expected", [(2, 2, "bc"), (1, 4, "ab")])
async def test_manual_memory_balance_follows_declared_tp(config, tp, pp, expected):
    workers = _workers_of({"a": (2, 80), "b": (2, 48), "c": (2, 48)})
    [candidate] = await _select(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=[f"--tp={tp}", f"--pp-size={pp}"],
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert set(_placement(candidate)) == set(expected)


@pytest.mark.parametrize(
    "sizes, used, claim_gib",
    [
        ({"a": (4, 16), "b": (4, 24)}, {}, 90),
        ({"a": (4, 16), "b": (2, 16), "c": (4, 24)}, {}, 90),
        ({"a": (4, 16), "b": (4, 16)}, {"a": [0.18] * 4}, 75),
        ({"a": (4, 16), "b": (4, 16)}, {"a": [0.18]}, 75),
    ],
    ids=["sizes", "other-gpu-count", "used", "one-gpu-used"],
)
@pytest.mark.parametrize(
    "parameters, env, placed",
    [
        ([], {}, False),
        # SGLang compares the GPUs of all pipeline stages.
        (["--tp-size=2", "--pp-size=4"], {}, False),
        # Without tensor parallelism it does not compare them.
        (["--tp-size=1", "--pp-size=8"], {}, True),
        ([], CHECK_OFF, True),
    ],
    ids=["default", "tp-and-pp", "pp-only", "check-off"],
)
@pytest.mark.asyncio
async def test_multi_worker_needs_similar_free_vram_when_sglang_checks_it(
    config, sizes, used, claim_gib, parameters, env, placed
):
    workers = _workers_of(sizes)
    selector = _selector(
        config, workers, used, claim_gib * GIB, 0.8, parameters=parameters
    )
    selector._model.env.update(env)

    candidates = await selector.select_candidates(workers)

    assert len(candidates) == placed
    message = "".join(selector.get_messages())
    assert ("SGLang needs GPUs with similar allocatable VRAM" in message) != placed
    assert ("set SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=false" in message) != placed


@pytest.mark.parametrize("claim_gib", [70, 90])
@pytest.mark.asyncio
async def test_different_free_vram_is_named_when_one_worker_lacks_only_gpus(
    config, claim_gib
):
    """ "b" alone provides 76.8 GiB, but has four of the eight required GPUs."""
    workers = _workers_of({"a": (4, 16), "b": (4, 24)})
    selector = _selector(
        config, workers, {}, claim_gib * GIB, 0.8, parameters=["--tp-size=8"]
    )

    assert await selector.select_candidates(workers) == []
    message = "".join(selector.get_messages())
    assert "could provide 102.4 GiB together" in message


@pytest.mark.parametrize("reserved_gib, placed", [(0, True), (1, True), (2, False)])
@pytest.mark.asyncio
async def test_multi_worker_counts_reserved_vram_as_used(config, reserved_gib, placed):
    workers = _workers_of({"a": (4, 16), "b": (4, 16)})
    for worker, gib in zip(workers, (reserved_gib, 0)):
        worker.system_reserved = SystemReserved(ram=0, vram=gib * GIB)

    candidates = await _select(config, workers, {}, 75 * GIB, 0.8)

    assert len(candidates) == placed


@pytest.mark.asyncio
async def test_multi_worker_pairs_any_two_workers_with_similar_free_vram(config):
    """ "b" is similar to both others, which are not similar to each other."""
    workers = _workers_of({"a": (4, 22), "b": (4, 24.4), "c": (4, 26)})

    placed = [
        [set(_placement(c)) for c in await _select(config, workers, {}, claim, 0.8)]
        for claim in (140 * GIB, 150 * GIB, 160 * GIB)
    ]

    assert placed == [[{"a", "b"}], [{"b", "c"}], []]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters",
    [
        ["--tp=2", "--pp-size=2", "--dp-size=2", "--enable-dp-attention"],
        ["--attn-dp-size=2"],
    ],
    ids=["fixed", "inferred"],
)
@pytest.mark.parametrize(
    "sizes, low_ram, managed, expected",
    [
        ([48, 48], "", True, "ab"),
        ([48, 48], "a", True, "ba"),
        ([48, 48, 44], "ab", True, "ca"),
        ([48, 48, 64, 64], "ab", True, "cd"),
        ([48, 48], "ab", True, None),
        ([48, 48], "a", False, "ab"),
    ],
)
async def test_auto_multi_worker_selects_a_primary_with_router_ram(
    config, parameters, sizes, low_ram, managed, expected
):
    workers = _workers_of({name: (2, size) for name, size in zip("abcd", sizes)})
    for worker in workers:
        if worker.name in low_ram:
            worker.system_reserved.ram = worker.status.memory.total - GIB
    selector = _selector(
        config,
        workers,
        {},
        80 * GIB,
        0.5,
        parameters=parameters,
        distributed_inference_across_workers=True,
    )
    selector._managed_sglang = managed
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)
    candidates = await selector.select_candidates(workers)
    if expected is None:
        assert not candidates
        assert "RAM for SMG" in " ".join(selector.get_messages())
        return

    [candidate] = candidates
    assert candidate.worker.name == expected[0]
    [follower] = candidate.subordinate_workers
    assert follower.worker_name == expected[1]
    assert candidate.computed_resource_claim.ram == GIB + (
        ROUTER_DEFAULT_MEMORY if managed else 0
    )
    assert follower.computed_resource_claim.ram == GIB
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters, claim_gib, placed",
    [
        (["--tp=2", "--pp-size=2", "--attn-dp-size=2"], 90, False),
        (["--attn-dp-size=2"], 90, True),
        (["--tp=2", "--dp-size=2"], 45, False),
    ],
    ids=["fixed", "grow-to-three", "per-copy"],
)
async def test_auto_router_primary_limits_vram(
    config, dense_model, parameters, claim_gib, placed
):
    # Only c can host SMG. Its 22 GiB per GPU limits a pair to 88 GiB,
    # or 44 GiB per copy with independent DP.
    workers = _workers_of({"a": (2, 48), "b": (2, 48), "c": (2, 44)})
    for worker in workers[:2]:
        worker.system_reserved.ram = worker.status.memory.total - GIB
    selector = _selector(
        config,
        workers,
        {},
        claim_gib * GIB,
        0.5,
        parameters=parameters,
        scheduler_validation="warn",
        distributed_inference_across_workers=True,
    )
    selector._managed_sglang = True
    candidates = await selector.select_candidates(workers)
    if not placed:
        assert not candidates
        return
    [candidate] = candidates
    assert candidate.worker.name == "c"
    assert set(_placement(candidate)) == {"a", "b", "c"}
    assert candidate.usable_vram_per_gpu == 22 * GIB


@pytest.mark.parametrize(
    "sizes, claim_gib, placed",
    [
        # One GPU per worker makes each of them a pipeline stage, without tensor
        # parallelism.
        ({"a": (1, 16), "b": (1, 24)}, 25, [{"a", "b"}]),
        ({"a": (1, 16), "b": (1, 24)}, 28, []),
        ({"a": (4, 16), "b": (2, 16), "c": (4, 24), "d": (2, 24)}, 90, []),
    ],
    ids=["one-gpu-each", "one-gpu-each-too-small", "no-similar-pair"],
)
@pytest.mark.asyncio
async def test_multi_worker_compares_vram_only_with_tensor_parallelism(
    config, sizes, claim_gib, placed
):
    candidates = await _select(config, _workers_of(sizes), {}, claim_gib * GIB, 0.8)

    assert [set(_placement(c)) for c in candidates] == placed


@pytest.mark.parametrize("used", [0.18, 0.5], ids=["different", "below-the-ratio"])
@pytest.mark.asyncio
async def test_a_required_gpu_count_is_met_by_similar_workers(config, used):
    """Three workers would have enough VRAM, but a replica needs exactly eight GPUs."""
    workers = _workers_of({name: (4, 16) for name in "abc"})
    pool = GPUSelector(label_selector={"pool": "test"}, gpus_per_replica=8)

    placed = [
        [
            set(_placement(c))
            for c in await _select(
                config,
                workers,
                {"b": [used] * 4},
                claim * GIB,
                0.8,
                gpu_selector=pool,
            )
        ]
        for claim in (100, 110)
    ]

    assert placed == [[{"a", "c"}], []]


@pytest.mark.asyncio
async def test_workers_below_the_ratio_are_reported_as_such(config):
    workers = _workers_of({"a": (4, 16), "b": (4, 16)})
    used = {"a": [0.5] * 4, "b": [0.5] * 4}
    selector = _selector(config, workers, used, 40 * GIB, 0.8)

    assert await selector.select_candidates(workers) == []
    message = "".join(selector.get_messages())
    assert "0/4 of GPUs meet the VRAM utilization ratio" in message


@pytest.mark.asyncio
async def test_a_vram_shortage_is_not_blamed_on_different_free_vram(config):
    workers = _workers_of({"a": (4, 16), "b": (4, 24)})
    selector = _selector(config, workers, {}, 200 * GIB, 0.8)

    assert await selector.select_candidates(workers) == []
    message = "".join(selector.get_messages())
    assert "similar allocatable VRAM" not in message
    assert "Cannot find a suitable worker combination" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
async def test_router_promotion_keeps_the_participating_gpu_budget(
    config, text_model, manual
):
    # Both larger Workers can run the engine, but only the smaller one can
    # host the router. Its free VRAM limits every rank in the replica.
    workers = _workers_of({"a": (2, 48), "b": (2, 48), "c": (2, 44)})
    for worker in workers[:2]:
        worker.system_reserved.ram = worker.status.memory.total - GIB
    pins = (
        GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4) if manual else None
    )
    selector = _selector(
        config,
        workers,
        {},
        120 * GIB,
        None,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        backend_version="1.0.0",
        gpu_selector=pins,
        managed_sglang=True,
        distributed_inference_across_workers=True,
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)
    [candidate] = await selector.select_candidates(workers)
    [follower] = candidate.subordinate_workers
    assert candidate.worker.name == "c"
    assert follower.worker_name == "a"
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY
    assert follower.computed_resource_claim.ram == GIB
    fraction = candidate.computed_resource_claim.vram_utilization
    assert fraction == follower.computed_resource_claim.vram_utilization == 0.818
    assert candidate.usable_vram_per_gpu == int(44 * GIB * fraction)
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("used", [0.9, 0.45], ids=["missing-budget", "wrong-worker"])
async def test_auto_router_reports_best_budget_without_router_ram(config, used):
    workers = _workers_of({"a": (2, 48), "b": (2, 48)})
    workers[0].system_reserved.ram = workers[0].status.memory.total - GIB
    selector = _selector(
        config,
        workers,
        {"b": [used, used]},
        80 * GIB,
        0.5,
        parameters=["--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)

    assert not await selector.select_candidates(workers)
    message = " ".join(selector.get_messages())
    assert "The optimal combination ['a'] provides 48.0 GiB" in message


@pytest.mark.asyncio
async def test_auto_router_retries_larger_capacity_after_engine_only_pool(
    config, text_model
):
    workers = _workers_of({"a": (2, 48), "b": (2, 48), "c": (2, 80), "d": (2, 80)})
    for worker in workers[:2]:
        worker.system_reserved.ram = worker.status.memory.total - GIB
    selector = _selector(
        config,
        workers,
        {},
        100 * GIB,
        None,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        backend_version="1.0.0",
        managed_sglang=True,
        distributed_inference_across_workers=True,
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)
    [candidate] = await selector.select_candidates(workers)
    assert set(_placement(candidate)) == {"c", "d"}
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pool_sizes",
    [
        {"a": 3, "b": 3},
        {"a": 3, "b": 2},
        {"a": 3, "b": 3, "c": 3},
        {"a": 3, "b": 3, "c": 2},
    ],
    ids=["3+3", "3+2", "3+3+3", "3+3+2"],
)
@pytest.mark.parametrize(
    "source, expected_parallelism",
    [
        ("params-tp2-pp2", {"tp": 2, "pp": 2, "dp": 1}),
        ("run-cmd-tp2-pp2", {"tp": 2, "pp": 2, "dp": 1}),
        ("params-tp4", {"tp": 4, "pp": 1, "dp": 1}),
        ("run-cmd-tp4", {"tp": 4, "pp": 1, "dp": 1}),
        ("params-tp1-pp4", {"tp": 1, "pp": 4, "dp": 1}),
        ("run-cmd-tp1-pp4", {"tp": 1, "pp": 4, "dp": 1}),
    ],
)
async def test_manual_fixed_parallelism_selects_equal_subset_from_larger_pools(
    config, pool_sizes, source, expected_parallelism
):
    workers = _workers_of({name: (count, 52) for name, count in pool_sizes.items()})
    pinned_ids = _gpu_ids(workers)
    kwargs = {}
    if source == "params-tp2-pp2":
        parameters = ["--tp=2", "--pp-size=2"]
    elif source == "run-cmd-tp2-pp2":
        parameters = []
        kwargs["run_command"] = "--model-path {{model_path}} --tp=2 --pp-size=2"
    elif source == "params-tp4":
        parameters = ["--tp=4"]
    elif source == "run-cmd-tp4":
        parameters = []
        kwargs["run_command"] = "--model-path {{model_path}} --tp=4"
    elif source == "run-cmd-tp1-pp4":
        parameters = []
        kwargs["run_command"] = "--model-path {{model_path}} --tp=1 --pp-size=4"
    else:
        parameters = ["--tp=1", "--pp-size=4"]
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=parameters,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=pinned_ids, gpus_per_replica=4),
        **kwargs,
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)

    [candidate] = await selector.select_candidates(workers)
    placement = _placement(candidate)
    assert len(placement) == 2
    assert all(len(claim) == 2 for claim in placement.values())
    for name, claim in placement.items():
        for index in claim:
            assert f"{name}:cuda:{index}" in pinned_ids
    assert all(len(w.status.gpu_devices) == pool_sizes[w.name] for w in workers)
    assert not candidate.overcommit
    assert candidate.parallelism == expected_parallelism


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pool_sizes",
    [
        {"a": 3, "b": 3},
        {"a": 3, "b": 2},
        {"a": 3, "b": 3, "c": 3},
        {"a": 3, "b": 3, "c": 2},
    ],
    ids=["3+3", "3+2", "3+3+3", "3+3+2"],
)
async def test_manual_fixed_tp_attention_dp_with_managed_router(config, pool_sizes):
    workers = _workers_of({name: (count, 52) for name, count in pool_sizes.items()})
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)

    [candidate] = await selector.select_candidates(workers)
    [follower] = candidate.subordinate_workers
    assert len(candidate.gpu_indexes) == len(follower.gpu_indexes) == 2
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY
    assert follower.computed_resource_claim.ram == GIB
    assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1, "attention_dp": 2}
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pool_sizes",
    [{"a": 3, "b": 3}, {"a": 3, "b": 2}, {"a": 3, "b": 3, "c": 2}],
    ids=["3+3", "3+2", "3+3+2"],
)
async def test_manual_fixed_tp_promotes_router_capable_primary(config, pool_sizes):
    workers = _workers_of({name: (count, 52) for name, count in pool_sizes.items()})
    workers[0].system_reserved.ram = workers[0].status.memory.total - GIB
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)

    [candidate] = await selector.select_candidates(workers)
    [follower] = candidate.subordinate_workers
    assert candidate.worker.name != "a"
    assert len(candidate.gpu_indexes) == len(follower.gpu_indexes) == 2
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY
    assert follower.computed_resource_claim.ram == GIB
    assert not candidate.overcommit


@pytest.mark.asyncio
async def test_manual_fixed_tp_subset_skips_busy_gpu_on_primary_worker(config):
    workers = _workers_of({"a": (3, 52), "b": (3, 52)})
    selector = _selector(
        config,
        workers,
        {"a": [0.9, 0.0, 0.0]},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2"],
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)

    [candidate] = await selector.select_candidates(workers)
    placement = _placement(candidate)
    assert set(placement) == {"a", "b"}
    assert sorted(placement["a"]) == [1, 2]
    assert len(placement["b"]) == 2
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pool_sizes",
    [{"a": 3, "b": 3, "c": 3}, {"a": 3, "b": 3, "c": 2}],
    ids=["3+3+3", "3+3+2"],
)
@pytest.mark.parametrize("reason", ["busy-gpus", "no-ram"])
async def test_manual_fixed_tp_subset_skips_ineligible_worker(
    config, pool_sizes, reason
):
    workers = _workers_of({name: (count, 52) for name, count in pool_sizes.items()})
    used = {}
    if reason == "busy-gpus":
        used["a"] = [0.9, 0.9, 0.0]
    else:
        workers[0].system_reserved.ram = workers[0].status.memory.total
    selector = _selector(
        config,
        workers,
        used,
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2"],
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)

    [candidate] = await selector.select_candidates(workers)
    placement = _placement(candidate)
    assert set(placement) == {"b", "c"}
    assert all(len(claim) == 2 for claim in placement.values())
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")], ids=["ab", "ba"])
async def test_manual_fixed_tp_subset_overcommit_keeps_router_capable_primary(
    config, order
):
    workers = _workers_of({name: (3, 52) for name in order})
    for worker in workers:
        if worker.name == "a":
            worker.system_reserved.ram = worker.status.memory.total
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--attn-dp-size=2"],
        managed_sglang=True,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(GIB)

    [candidate] = await selector.select_candidates(workers)
    [follower] = candidate.subordinate_workers
    assert candidate.worker.name == "b"
    assert follower.worker_name == "a"
    assert len(candidate.gpu_indexes) == len(follower.gpu_indexes) == 2
    assert candidate.computed_resource_claim.ram == GIB + ROUTER_DEFAULT_MEMORY
    assert follower.computed_resource_claim.ram == GIB
    assert candidate.overcommit


@pytest.mark.asyncio
async def test_manual_fixed_tp_preserves_whole_workers_when_they_fit(config):
    workers = _workers_of(
        {"wide1": (3, 80), "wide2": (3, 80), "a": (2, 48), "b": (2, 48)}
    )
    [candidate] = await _select(
        config,
        workers,
        {},
        60 * GIB,
        0.5,
        parameters=["--tp=4"],
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert set(_placement(candidate)) == {"a", "b"}
    assert not candidate.overcommit


@pytest.mark.asyncio
async def test_manual_fixed_tp_split_fit_beats_whole_worker_overcommit(config):
    workers = _workers_of({"wide": (3, 80), "a": (2, 80), "b": (2, 80)})
    [candidate] = await _select(
        config,
        workers,
        {"a": [0.9, 0.9]},
        60 * GIB,
        0.5,
        parameters=["--tp=4"],
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert set(_placement(candidate)) == {"wide", "b"}
    assert all(len(claim) == 2 for claim in _placement(candidate).values())
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pool_sizes, parameters, gpus_per_replica, required, forbidden",
    [
        (
            {"a": 3, "b": 1, "c": 1},
            ["--tp=2", "--pp-size=2"],
            4,
            ["TP=2, PP=2", "2 GPUs on each of 2 Workers"],
            [],
        ),
        (
            {"a": 3, "b": 1, "c": 1, "d": 1},
            ["--tp=2", "--pp-size=2", "--nnodes=2"],
            4,
            ["--nnodes=2", "2 GPUs on each of 2 Workers"],
            ["1 GPU on each of 4 Workers"],
        ),
        (
            {"a": 4, "b": 3},
            ["--tp=2", "--pp-size=3"],
            6,
            ["TP=2, PP=3", "2 GPUs on each of 3 Workers"],
            [],
        ),
        (
            {"a": 3, "b": 3},
            ["--tp=4", "--nnodes=1"],
            4,
            ["--nnodes=1", "4 GPUs on 1 Worker"],
            [],
        ),
        (
            {"a": 3, "b": 1, "c": 1},
            ["--tp=2", "--dp-size=2"],
            4,
            [SGLANG_MULTI_NODE_DP_ERROR],
            ["2 GPUs on each of 2 Workers"],
        ),
    ],
    ids=[
        "3+1+1-tp2-pp2",
        "nnodes2-filters-1x4",
        "4+3-tp2-pp3",
        "nnodes1-tp4",
        "strict-multi-node-dp",
    ],
)
async def test_manual_fixed_tp_mismatch_reports_constraint_and_usable_split(
    config, pool_sizes, parameters, gpus_per_replica, required, forbidden
):
    workers = _workers_of({name: (count, 52) for name, count in pool_sizes.items()})
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=parameters,
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(
            gpu_ids=_gpu_ids(workers), gpus_per_replica=gpus_per_replica
        ),
    )
    assert await selector.select_candidates(workers) == []
    message = " ".join(selector.get_messages())
    for text in required:
        assert text in message, message
    for text in forbidden:
        assert text not in message, message


@pytest.mark.asyncio
async def test_manual_fixed_tp_rejects_indivisible_nnodes(config):
    workers = _workers_of({"a": (3, 52), "b": (3, 52), "c": (3, 52)})
    selector = _selector(
        config,
        workers,
        {},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--nnodes=3"],
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    with pytest.raises(ValueError, match=r"must be divisible by nnodes \(3\)"):
        await selector.select_candidates(workers)


@pytest.mark.asyncio
async def test_standalone_run_command_projects_nnodes_and_auto_fraction(
    config, text_model
):
    workers = _workers_of({"a": (3, 80), "b": (3, 80)})
    blocked = _selector(
        config,
        workers,
        {},
        80 * GIB,
        None,
        run_command="--model-path {{model_path}} --tp=4 --nnodes=1",
        backend_version="1.0.0",
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert await blocked.select_candidates(workers) == []
    assert "--nnodes=1" in " ".join(blocked.get_messages())

    [from_cmd] = await _select(
        config,
        workers,
        {},
        80 * GIB,
        None,
        run_command="--model-path {{model_path}} --tp=4",
        backend_version="1.0.0",
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    [from_params] = await _select(
        config,
        workers,
        {},
        80 * GIB,
        None,
        parameters=["--tp=4"],
        backend_version="1.0.0",
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert from_cmd.parallelism == {"tp": 4, "pp": 1, "dp": 1}
    assert (
        from_cmd.computed_resource_claim.vram_utilization
        == from_params.computed_resource_claim.vram_utilization
    )


@pytest.mark.asyncio
async def test_manual_fixed_tp_uses_selected_gpu_capacities_for_minimum(
    config, text_model
):
    workers = _workers_of({"a": (3, 80), "b": (2, 80)})
    workers[0].status.gpu_devices[2].memory.total = 48 * GIB
    [candidate] = await _select(
        config,
        workers,
        {},
        80 * GIB,
        None,
        parameters=["--tp=4"],
        backend_version="1.0.0",
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    assert _placement(candidate) == {
        "a": _reserved(workers[0], 0.819, [0, 1]),
        "b": _reserved(workers[1], 0.819, [0, 1]),
    }
    assert not candidate.overcommit


@pytest.mark.asyncio
async def test_manual_fixed_tp_prefers_wider_split_over_slight_free_vram_advantage(
    config,
):
    workers = _workers_of({name: (3, 52) for name in "abcd"})
    used = {name: [0.0, 0.01, 0.01] for name in "abcd"}
    pins = GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4)

    # Confirm the narrower 4-Worker split is also feasible with higher per-GPU budget.
    [narrow] = await _select(
        config,
        workers,
        used,
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--nnodes=4"],
        distributed_inference_across_workers=True,
        gpu_selector=pins,
    )
    assert len(_placement(narrow)) == 4
    assert not narrow.overcommit

    [candidate] = await _select(
        config,
        workers,
        used,
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2"],
        distributed_inference_across_workers=True,
        gpu_selector=pins,
    )
    placement = _placement(candidate)
    assert len(placement) == 2
    assert all(len(claim) == 2 for claim in placement.values())
    assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1}
    assert not candidate.overcommit
    assert candidate.usable_vram_per_gpu < narrow.usable_vram_per_gpu

    # Balanced overcommit (2+2) still loses to balanced fit (1+1+1+1).
    overcommit_used = {name: [0.49, 0.51, 0.51] for name in "abcd"}
    [wide_overcommit] = await _select(
        config,
        workers,
        overcommit_used,
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2", "--nnodes=2"],
        distributed_inference_across_workers=True,
        gpu_selector=pins,
    )
    assert len(_placement(wide_overcommit)) == 2
    assert wide_overcommit.overcommit

    [fallback_narrow] = await _select(
        config,
        workers,
        overcommit_used,
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2"],
        distributed_inference_across_workers=True,
        gpu_selector=pins,
    )
    assert len(_placement(fallback_narrow)) == 4
    assert not fallback_narrow.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "last_used,expected_workers,expected_gpus",
    [(0.15, 2, {1, 2}), (0.80, 4, {0})],
)
async def test_manual_fixed_tp_retries_balanced_pins_before_more_nodes(
    config, last_used, expected_workers, expected_gpus
):
    # GPUs 1 and 2 can keep each TP group local if both meet the reservation.
    workers = _workers_of({name: (3, 52) for name in "abcd"})
    [candidate] = await _select(
        config,
        workers,
        {name: [0.0, 0.15, last_used] for name in "abcd"},
        2 * GIB,
        0.5,
        parameters=["--tp=2", "--pp-size=2"],
        distributed_inference_across_workers=True,
        gpu_selector=GPUSelector(gpu_ids=_gpu_ids(workers), gpus_per_replica=4),
    )
    placement = _placement(candidate)
    assert len(placement) == expected_workers
    assert all(set(claim) == expected_gpus for claim in placement.values())
    assert not candidate.overcommit
