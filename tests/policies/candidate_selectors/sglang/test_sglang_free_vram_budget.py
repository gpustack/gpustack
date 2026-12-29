"""SGLang takes --mem-fraction-static of the VRAM free at startup, not of the card.

Free VRAM decides whether a model fits. A placement reserves the fraction of the
whole card, the most SGLang can take after the other instances have left.
"""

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
    model = new_model(
        1,
        "model",
        huggingface_repo_id="deepseek-ai/DeepSeek-R1",
        backend=backend,
        backend_parameters=[f"{parameter}={fraction}", *parameters],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(vram_claim)},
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
@pytest.mark.parametrize("names, placed", [("abc", True), ("bac", True), ("ab", False)])
@pytest.mark.asyncio
async def test_manual_multi_worker_skips_a_worker_without_usable_gpus(
    config, names, placed, cause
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
    if cause == "missing":
        blocked.status.gpu_devices = blocked.status.gpu_devices[2:]
    else:
        blocked.gpu_device_configs = {
            f"uuid:{gpu.uuid}": GPUDeviceConfig(
                uuid=gpu.uuid, maintenance=GPUMaintenance(enabled=True)
            )
            for gpu in blocked.status.gpu_devices[:2]
        }
    model = _selector(config, workers, {}, 130 * GIB, 0.5, gpu_selector=selector)._model
    workers, _ = await GPUSchedulabilityFilter(model).filter(workers)
    assert {worker.name for worker in workers} == set(names)

    candidates = await _select(
        config, workers, {}, 130 * GIB, 0.5, gpu_selector=selector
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


CHECK_OFF = {"SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false"}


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
    assert candidate.computed_resource_claim.vram_utilization is None
    assert follower.computed_resource_claim.vram_utilization == 0.5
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
