import asyncio
from contextlib import nullcontext, suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.config.config import Config
from gpustack.mixins import active_record
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.gpu_instance_persistent_volumes import GPUInstancePersistentVolume
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.model_files import ModelFile
from gpustack.schemas.models import SourceEnum
from gpustack.schemas.resource_events import EVENT_TYPE_DELETED
from gpustack.server import resource_event_logger
from gpustack.server import server as server_module
from gpustack.server.bus import Event, EventBus, EventType
from gpustack.server.controllers import ModelFileController
from gpustack.server.resource_event_logger import ResourceEventLogger
from gpustack.server.server import Server
from gpustack.utils.task import run_supervised


def _reads(*outcomes):
    """A ``cached_all`` stand-in that raises or returns each outcome in turn."""
    remaining = list(outcomes)
    calls = []

    async def cached_all(*args, **kwargs):
        calls.append(kwargs)
        outcome = remaining.pop(0) if remaining else []
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return cached_all, calls


async def _stop(tasks):
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_controller_resubscribes_after_its_initial_read_fails(
    temp_dir, monkeypatch
):
    config = Config(
        token="test",
        jwt_secret_key="test",
        data_dir=temp_dir,
        gateway_mode=GatewayModeEnum.disabled,
    )
    file = ModelFile(
        id=1,
        worker_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
    )
    bus = EventBus()
    cached_all, reads = _reads(OSError("database unavailable"), [file])
    reconciled = asyncio.Queue()

    async def reconcile(self, event):
        await reconciled.put(event)

    async def supervise_model_files_only(name, factory):
        if name == ModelFileController.__name__:
            await run_supervised(name, factory, initial_delay=0)

    monkeypatch.setattr(active_record, "event_bus", bus)
    monkeypatch.setattr(ModelFile, "cached_all", cached_all)
    monkeypatch.setattr(ModelFileController, "_reconcile", reconcile)
    monkeypatch.setattr(
        server_module, "run_supervised", supervise_model_files_only, raising=False
    )

    server = Server(config, None)
    server._start_controllers()
    try:
        replayed = await asyncio.wait_for(reconciled.get(), timeout=2)
        assert len(reads) == 2
        assert (replayed.type, replayed.data.id) == (EventType.CREATED, file.id)

        await bus.publish("modelfile", Event(type=EventType.UPDATED, data=file))
        updated = await asyncio.wait_for(reconciled.get(), timeout=2)
        assert (updated.type, updated.data.id) == (EventType.UPDATED, file.id)
    finally:
        await _stop(server._async_tasks)


@pytest.mark.asyncio
async def test_failing_background_task_is_restarted_while_the_server_serves(
    monkeypatch,
):
    bus = EventBus()
    cached_all, reads = _reads(OSError("database unavailable"))
    resubscribed = asyncio.Event()

    async def cached_clusters(*args, **kwargs):
        clusters = await cached_all(*args, **kwargs)
        if len(reads) > 1:
            resubscribed.set()
        return clusters

    monkeypatch.setattr(active_record, "event_bus", bus)
    monkeypatch.setattr(Cluster, "cached_all", cached_clusters)
    monkeypatch.setattr(server_module.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(
        server_module,
        "run_supervised",
        lambda name, factory: run_supervised(name, factory, initial_delay=0),
        raising=False,
    )

    server = Server(SimpleNamespace(), None)
    server._start_gpustack_operator_subscription()
    # Stands in for uvicorn's ``serve``, which runs until shutdown.
    server._create_async_task(asyncio.Event().wait())
    serving = asyncio.ensure_future(asyncio.gather(*server._async_tasks))
    try:
        await asyncio.wait_for(resubscribed.wait(), timeout=2)
        await asyncio.sleep(0)
        assert not serving.done()
    finally:
        await _stop(server._async_tasks)
        await asyncio.gather(serving, return_exceptions=True)


@pytest.mark.asyncio
async def test_failing_instance_subscription_leaves_volume_events_queued(monkeypatch):
    """The resource event logger's subscriptions are supervised apart: while the
    instance subscription fails and is restarted, the volume subscription keeps
    its queue and writes both deletions queued for it. A resubscribe would not
    replay them, since the volumes are gone."""
    bus = EventBus()
    volume_reads = []
    instance_reads = []
    volumes_subscribed = asyncio.Event()
    writing = asyncio.Event()
    instance_failed = asyncio.Event()
    resubscribed = asyncio.Event()
    drained = asyncio.Event()
    written = []

    async def cached_volumes(*args, **kwargs):
        volume_reads.append(kwargs)
        volumes_subscribed.set()
        return []

    async def cached_instances(*args, **kwargs):
        instance_reads.append(kwargs)
        if len(instance_reads) == 1:
            await writing.wait()
            instance_failed.set()
            raise OSError("database unavailable")
        resubscribed.set()
        return []

    async def write_event(self, **kwargs):
        writing.set()
        await instance_failed.wait()
        written.append((kwargs["resource_id"], kwargs["event_type"]))
        if len(written) == 2:
            drained.set()

    async def supervise_event_logger_only(name, factory):
        if name.startswith(ResourceEventLogger.__name__):
            await run_supervised(name, factory, initial_delay=0)

    monkeypatch.setattr(active_record, "event_bus", bus)
    monkeypatch.setattr(GPUInstance, "cached_all", cached_instances)
    monkeypatch.setattr(GPUInstancePersistentVolume, "cached_all", cached_volumes)
    monkeypatch.setattr(resource_event_logger, "async_session", nullcontext)
    monkeypatch.setattr(
        resource_event_logger,
        "latest_lifecycle_events",
        AsyncMock(side_effect=lambda *args, **kwargs: []),
    )
    monkeypatch.setattr(ResourceEventLogger, "_write_event", write_event)
    monkeypatch.setattr(
        server_module, "run_supervised", supervise_event_logger_only, raising=False
    )

    server = Server(SimpleNamespace(), None)
    server._start_resource_usage()
    try:
        await asyncio.wait_for(volumes_subscribed.wait(), timeout=2)
        for rid in (88, 89):
            volume = SimpleNamespace(
                id=rid, name=f"pv-{rid}", owner_principal_id=6, creator_id=10
            )
            await bus.publish(
                "gpuinstancepersistentvolume",
                Event(type=EventType.DELETED, data=volume),
            )
        await asyncio.wait_for(resubscribed.wait(), timeout=2)
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(drained.wait(), timeout=1)

        assert written == [(88, EVENT_TYPE_DELETED), (89, EVENT_TYPE_DELETED)]
        assert len(volume_reads) == 1
    finally:
        await _stop(server._async_tasks)
