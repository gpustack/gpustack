import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from gpustack import envs
from gpustack.policies.base import Allocated
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DistributedServers,
    ModelInstance,
    ModelInstanceSubordinateWorker,
)
from gpustack.server import cache as server_cache
from gpustack.server import worker_allocated_cache as allocations


@pytest_asyncio.fixture
async def query(monkeypatch):
    monkeypatch.setattr(allocations, "_entry_lock", asyncio.Lock())
    execute = AsyncMock(return_value=Mock(all=Mock(return_value=[])))

    @asynccontextmanager
    async def session():
        yield Mock(exec=execute)

    monkeypatch.setattr(allocations, "async_session", session)
    monkeypatch.setattr(
        allocations, "_get_cache_workers_ram", AsyncMock(return_value={})
    )
    await server_cache.cache.clear()
    yield execute
    await server_cache.cache.clear()


@pytest.mark.asyncio
async def test_cold_fleet_queries_once_and_warm_list_and_watch_share_entries(
    query, monkeypatch
):
    cache = server_cache.cache
    read = AsyncMock(wraps=cache.multi_get)
    publish = AsyncMock(wraps=cache.multi_set)
    monkeypatch.setattr(cache, "multi_get", read)
    monkeypatch.setattr(cache, "multi_set", publish)
    workers = range(1, 1001)
    result = await allocations.get_workers_allocated(iter(workers))
    assert len(result) == 1000
    assert all(value == Allocated(ram=0, vram={}) for value in result.values())
    query.assert_awaited_once()
    publish.assert_awaited_once()
    read.assert_awaited_once()
    assert read.await_args.kwargs["timeout"] == 0
    assert publish.await_args.kwargs["timeout"] == 0
    assert len(publish.await_args.args[0]) == 1000
    assert publish.await_args.kwargs["ttl"] == envs.SERVER_CACHE_TTL_SECONDS
    assert await allocations.get_workers_allocated(workers) == result
    assert await allocations.get_worker_allocated(42) == result[42]
    models = await allocations.get_workers_model_allocated(workers)
    assert models == dict.fromkeys(workers, Allocated(ram=0, vram={}))
    query.assert_awaited_once()
    publish.assert_awaited_once()


@pytest.mark.asyncio
async def test_only_misses_are_loaded_and_only_requested_workers_are_returned(query):
    distributed = ModelInstance(
        worker_id=10,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(ram=4, vram={0: 10}),
        distributed_servers=DistributedServers(
            subordinate_workers=[
                ModelInstanceSubordinateWorker(
                    worker_id=20,
                    computed_resource_claim=ComputedResourceClaim(ram=7, vram={1: 12}),
                )
            ]
        ),
    )
    router = ModelInstance(
        worker_id=20,
        role="router",
        computed_resource_claim=ComputedResourceClaim(ram=2, cpu_millicores=500),
    )
    query.return_value.all.return_value = [distributed, router]
    assert (await allocations.get_worker_model_allocated(10)).vram == {0: 10}
    gpu = await allocations.get_workers_model_allocated([10, 20, 20, 30])
    assert {wid: claims.vram for wid, claims in gpu.items()} == {
        10: {0: 10},
        20: {1: 12},
        30: {},
    }
    allocations._get_cache_workers_ram.assert_not_awaited()
    assert query.await_count == 2
    statement = query.await_args.args[0]
    assert list(statement.compile().params.values()) == [[20, 30]]
    assert "distributed_servers IS NOT NULL" in str(statement)
    gpu[20].vram[1] = 0
    gpu[20].vram_by_type[None][1] = 0
    allocations._get_cache_workers_ram.return_value = {20: 5}
    result = await allocations.get_workers_allocated([20, 30])
    assert result == {
        20: Allocated(ram=14, vram={1: 12}, cpu_millicores=500),
        30: Allocated(ram=0, vram={}),
    }
    assert result[20].vram_for("cuda") == {1: 12}
    assert query.await_count == 2
    await allocations.invalidate_workers_allocated([distributed])
    assert await allocations.get_workers_allocated([10, 20, 30]) == {
        10: Allocated(ram=4, vram={0: 10}),
        **result,
    }
    assert query.await_count == 3
    assert list(query.await_args.args[0].compile().params.values()) == [[10, 20]]


@pytest.mark.asyncio
async def test_overlapping_requests_share_in_flight_reads(query, monkeypatch):
    reads = AsyncMock(wraps=server_cache.cache.multi_get)
    monkeypatch.setattr(server_cache.cache, "multi_get", reads)
    started = asyncio.Event()
    resume = asyncio.Event()

    async def load(statement):
        if not started.is_set():
            started.set()
            await resume.wait()
        return Mock(all=Mock(return_value=[]))

    query.side_effect = load
    first = asyncio.create_task(allocations.get_workers_allocated([3, 1, 2]))
    await asyncio.wait_for(started.wait(), 2)
    second = asyncio.create_task(allocations.get_workers_model_allocated([2, 1, 4]))
    watch = asyncio.create_task(allocations.get_worker_allocated(3))
    await asyncio.sleep(0)
    try:
        # A disjoint page can finish while the first database read is blocked.
        other = await asyncio.wait_for(allocations.get_workers_model_allocated([5]), 2)
        assert other == {5: Allocated(ram=0, vram={})}
        assert not second.done() and not watch.done()
    finally:
        resume.set()
    _, gpu, worker = await asyncio.wait_for(asyncio.gather(first, second, watch), 2)
    assert gpu == dict.fromkeys([1, 2, 4], Allocated(ram=0, vram={}))
    assert worker == Allocated(ram=0, vram={})
    # Only the three lists need a batch lookup. The watch reuses its entry.
    assert reads.await_count == 3
    assert query.await_count == 3
    assert list(query.await_args.args[0].compile().params.values()) == [[4]]


@pytest.mark.asyncio
@pytest.mark.parametrize("remote", [False, True])
async def test_invalidated_worker_cannot_be_repopulated_by_an_older_query(
    query, remote
):
    started = asyncio.Event()
    resume = asyncio.Event()
    old = ModelInstance(
        worker_id=2, computed_resource_claim=ComputedResourceClaim(ram=9)
    )

    async def load(statement):
        if not started.is_set():
            started.set()
            await resume.wait()
            return Mock(all=Mock(return_value=[old]))
        return Mock(all=Mock(return_value=[]))

    query.side_effect = load
    first = asyncio.create_task(allocations.get_workers_allocated([1, 2]))
    await asyncio.wait_for(started.wait(), 2)
    if remote:
        await server_cache._local_delete_cache("WorkerAllocated.worker.2")
    else:
        await allocations.invalidate_workers_allocated([old])
    current = await asyncio.wait_for(allocations.get_worker_allocated(2), 2)
    resume.set()
    await first
    assert current.ram == 0
    fresh = await allocations.get_workers_allocated([1, 2])
    assert fresh[2] == current
    assert query.await_count == 2


@pytest.mark.asyncio
async def test_unavailable_allocations_are_never_cached_as_free(query):
    await allocations.get_worker_allocated(1)
    query.side_effect = RuntimeError("unavailable")
    assert (await allocations.get_workers_allocated([1, 2, 3])).keys() == {1}
    with pytest.raises(RuntimeError, match="unavailable"):
        await allocations.get_workers_model_allocated([1, 2, 3])
    query.side_effect = None
    assert (await allocations.get_workers_allocated([1, 2, 3])).keys() == {1, 2, 3}
    assert query.await_count == 4


@pytest.mark.asyncio
async def test_large_fleets_query_in_bounded_batches(query):
    result = await allocations.get_workers_allocated(range(1, 1002))
    assert len(result) == 1001
    assert query.await_count == 2
    batches = [
        next(iter(call.args[0].compile().params.values()))
        for call in query.await_args_list
    ]
    assert [len(batch) for batch in batches] == [1000, 1]
    assert set(batches[0]).isdisjoint(batches[1])


@pytest.mark.asyncio
async def test_cancelled_batch_releases_all_workers_for_retry(query):
    started = asyncio.Event()

    async def load(statement):
        started.set()
        await asyncio.Event().wait()

    query.side_effect = load
    task = asyncio.create_task(allocations.get_workers_allocated([1, 2]))
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    query.side_effect = None
    assert await asyncio.wait_for(
        allocations.get_workers_model_allocated([2, 1]), 2
    ) == dict.fromkeys([1, 2], Allocated(ram=0, vram={}))
    assert query.await_count == 2
