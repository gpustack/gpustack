import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpustack.schemas.models import ModelInstanceStateEnum, SourceEnum
from gpustack.server.bus import Event, EventType
from gpustack.worker.model_instance_replay import ModelInstanceReplay
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model_instance


@pytest.mark.asyncio
async def test_cancellation_does_not_release_other_requests():
    replay = ModelInstanceReplay()
    replay.expect([7], timeout=5)
    await asyncio.wait_for(replay.wait(8), timeout=1)
    first = asyncio.create_task(replay.wait(7))
    second = asyncio.create_task(replay.wait(7))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert not second.done()
    replay.release(7)
    await asyncio.wait_for(second, timeout=1)


@pytest.mark.asyncio
async def test_reconnect_does_not_extend_or_expire_another_wait():
    replay = ModelInstanceReplay()
    replay.expect([7], timeout=0)
    first = asyncio.create_task(replay.wait(7))
    await asyncio.sleep(0)
    replay.expect([7], timeout=5)
    await asyncio.wait_for(first, timeout=1)
    assert replay.pending(7)
    replay.expect([7, 8], timeout=0)
    await asyncio.wait_for(replay.wait(7), timeout=1)
    assert not replay.pending(7)
    assert not replay.pending(8)
    assert replay.epoch is None


@pytest.mark.asyncio
async def test_sync_cannot_release_a_later_snapshot():
    replay = ModelInstanceReplay()
    replay.expect([7, 8], timeout=5)
    kept = asyncio.create_task(replay.wait(7))
    dropped = asyncio.create_task(replay.wait(8))
    try:
        await asyncio.sleep(0)
        # A second disconnect can precede delivery of a queued sync result.
        ready = Mock(return_value=True)
        replay.complete_from_sync(replay.epoch, 7, ready)
        replay.expect([7], timeout=5)
        await asyncio.sleep(0)
        ready.assert_not_called()
        assert not kept.done()
        assert not dropped.done()
        await asyncio.to_thread(replay.complete_from_sync, replay.epoch, 7, ready)
        await asyncio.wait_for(kept, timeout=1)
        ready.assert_called_once_with()
    finally:
        kept.cancel()
        dropped.cancel()
        await asyncio.gather(kept, dropped, return_exceptions=True)


@pytest.mark.asyncio
async def test_sync_tolerates_watch_loop_shutdown(monkeypatch):
    replay = ModelInstanceReplay()
    replay.expect([7], timeout=5)
    loop = asyncio.get_running_loop()
    with monkeypatch.context() as patch:
        patch.setattr(loop, "call_soon_threadsafe", Mock(side_effect=RuntimeError()))
        patch.setattr(loop, "is_closed", lambda: True)
        replay.complete_from_sync(replay.epoch, 7, Mock())
    assert replay.pending(7)


@pytest.mark.asyncio
async def test_disabled_cache_never_waits_for_a_snapshot(tmp_path, monkeypatch):
    from gpustack.client.model_instance_client import ModelInstanceClient

    client = ModelInstanceClient(Mock(), enable_cache=False)
    client.awatch = AsyncMock(side_effect=[ConnectionError(), asyncio.CancelledError()])
    manager = ServeManager(
        lambda: 1,
        lambda: SimpleNamespace(model_instances=client),
        SimpleNamespace(log_dir=str(tmp_path)),
    )
    manager._model_instance_by_instance_id[7] = Mock()
    monkeypatch.setattr("gpustack.worker.serve_manager._MODEL_INSTANCE_WATCH_RETRY", 0)
    await manager.watch_model_instances_event()
    await asyncio.wait_for(manager.wait_for_model_instance_replay(7), timeout=1)


@pytest.fixture(params=[1, 2])
def router_assignment(tmp_path, request):
    instances = Mock()
    serve = ServeManager(
        lambda: request.param,
        lambda: SimpleNamespace(model_instances=instances),
        SimpleNamespace(log_dir=str(tmp_path)),
    )
    router = new_model_instance(
        7, "router", 1, worker_id=request.param, state=ModelInstanceStateEnum.RUNNING
    )
    router.source = SourceEnum.HUGGING_FACE
    router.huggingface_repo_id = "Qwen/Qwen3-0.6B"
    router.role = "router"
    router.restart_count = 2
    router.port = 40000
    router.ports = [router.port]
    return serve, instances, router


@pytest.mark.asyncio
@pytest.mark.parametrize("generation", [1, 3], ids=["stale", "unconfirmed"])
async def test_rejected_router_replay_waits_for_current_assignment(
    router_assignment, generation
):
    serve, instances, current = router_assignment
    rejected = current.model_copy(
        update={
            "name": f"router-{generation}",
            "restart_count": generation,
            "port": 41000,
            "ports": [41000],
        }
    )
    serve._model_instance_by_instance_id[current.id] = current
    instances.get.return_value = current
    instances.awatch = AsyncMock(side_effect=asyncio.CancelledError)
    await serve.watch_model_instances_event()
    callback = instances.awatch.await_args.kwargs["callback"]

    serve._replay.expect([current.id], timeout=5)
    instances.get_cached.return_value = rejected
    await callback(Event(type=EventType.CREATED, data=rejected))
    if generation > current.restart_count:
        instances.get.assert_called_once_with(id=current.id, use_cache=False)
    assert serve._model_instance_by_instance_id[current.id] is current
    assert serve._replay.pending(current.id)

    instances.get_cached.return_value = current
    await callback(Event(type=EventType.UPDATED, data=current))
    assert not serve._replay.pending(current.id)
    endpoint = serve.get_instance_endpoint_by_model_instance_id(
        current.id, model_id=current.model_id
    )
    assert endpoint.port == current.port


@pytest.mark.parametrize(
    "change",
    [{"restart_count": 1}, {"name": "retired-router"}, {"port": 41000}, None],
    ids=["generation", "name", "port", "removed"],
)
def test_router_lookup_requires_matching_local_assignment(router_assignment, change):
    serve, instances, local = router_assignment
    if change is not None:
        serve._model_instance_by_instance_id[local.id] = local
    instances.get_cached.return_value = local.model_copy(update=change)

    # The expired wait no longer protects the endpoint lookup.
    assert (
        serve.get_instance_endpoint_by_model_instance_id(
            local.id, model_id=local.model_id
        )
        is None
    )
