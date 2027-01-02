"""Cloud provisioning driven through WorkerController with a real session and bus.

Retries depend on which writes publish events and on how the queue treats those
events, so only the cloud client and the unrelated worker handlers are faked.
"""

import asyncio
import time
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel

from gpustack.cloud_providers.abstract import CloudInstance, InstanceState
from gpustack.schemas.clusters import (
    CloudCredential,
    CloudOptions,
    Cluster,
    ClusterProvider,
    Credential,
    CredentialType,
    WorkerPool,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server import controllers, db
from gpustack.server.bus import Event, EventType
from gpustack.server.workqueue import WorkQueue

ORG_ID = 101
# Long enough that a retry honoring it cannot happen within a test.
NEVER = 3600.0


def _instance(status=InstanceState.CREATED, ip_address=None):
    return CloudInstance(
        name="w",
        image="",
        type="",
        region="nyc3",
        external_id="vm-1",
        status=status,
        ip_address=ip_address,
    )


def _client(**overrides):
    methods = {
        "get_instance": AsyncMock(return_value=_instance()),
        "wait_for_started": AsyncMock(return_value=_instance(InstanceState.RUNNING)),
        "wait_for_public_ip": AsyncMock(
            return_value=_instance(InstanceState.RUNNING, "192.0.2.1")
        ),
        "construct_user_data": AsyncMock(return_value=MagicMock()),
        "create_instance": AsyncMock(return_value="vm-1"),
        "delete_instance": AsyncMock(),
        "delete_ssh_key": AsyncMock(),
        "aclose": AsyncMock(),
    }
    return SimpleNamespace(**{**methods, **overrides})


@pytest_asyncio.fixture
async def database(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)
    monkeypatch.setattr(db, "engine", engine)
    await Worker._invalidate_cached_all()
    yield
    await Worker._invalidate_cached_all()
    await engine.dispose()


async def _seed(*, credential_owner=ORG_ID, **worker_fields):
    fields = {
        "state": WorkerStateEnum.PROVISIONING,
        "external_id": "vm-1",
        **worker_fields,
    }
    async with db.async_session() as session:
        session.add_all(
            [
                CloudCredential(
                    id=1,
                    name="credential",
                    owner_principal_id=credential_owner,
                    provider=ClusterProvider.DigitalOcean,
                    secret="secret",
                ),
                Cluster(
                    id=1,
                    name="cluster",
                    owner_principal_id=ORG_ID,
                    provider=ClusterProvider.DigitalOcean,
                    credential_id=1,
                    region="nyc3",
                    server_url="https://server.example",
                    registration_token="token",
                ),
                WorkerPool(
                    id=1,
                    name="pool",
                    cluster_id=1,
                    owner_principal_id=ORG_ID,
                    instance_type="type",
                    os_image="os",
                    image_name="image",
                    cloud_options=CloudOptions(),
                    replicas=1,
                    batch_size=1,
                ),
                Credential(
                    id=1,
                    credential_type=CredentialType.SSH,
                    public_key="public",
                    encoded_private_key="private",
                    external_id="key-1",
                ),
            ]
        )
        await session.commit()
        session.add(
            Worker(
                id=1,
                name="w",
                hostname="w",
                ip="",
                ifname="",
                port=0,
                worker_uuid="uuid",
                cluster_id=1,
                worker_pool_id=1,
                owner_principal_id=ORG_ID,
                provider=ClusterProvider.DigitalOcean,
                ssh_key_id=1,
                **fields,
            )
        )
        await session.commit()


async def _load():
    async with db.async_session() as session:
        return await Worker.one_by_id(session, 1)


async def _update(**fields):
    async with db.async_session() as session:
        worker = await Worker.one_by_id(session, 1)
        await worker.update(session, fields)


async def _eventually(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = condition()
        if asyncio.iscoroutine(result):
            result = await result
        if result:
            return
        await asyncio.sleep(0.01)
    pytest.fail("condition not reached in time")


@asynccontextmanager
async def _running(monkeypatch, client, *, backoff):
    monkeypatch.setattr(
        controllers, "get_client_from_provider", lambda *args, **kwargs: client
    )
    monkeypatch.setattr(
        controllers, "construct_cloud_instance", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        controllers, "get_cluster_image_name", lambda *args, **kwargs: "image"
    )
    monkeypatch.setattr(
        controllers, "worker_trace_endpoint", lambda *args, **kwargs: None
    )
    controller = controllers.WorkerController(MagicMock())
    controller._reconcile = AsyncMock()
    controller._announce_unreachable_instances = AsyncMock()
    controller._notify_relatives = AsyncMock()
    provisioning = controller._provisioning
    provisioning._queue = WorkQueue(backoff_base=backoff, backoff_max=backoff)
    task = asyncio.create_task(controller.start())
    try:
        yield provisioning
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_start_timeout_is_retried_until_the_instance_runs(database, monkeypatch):
    await _seed()
    client = _client()

    async def wait_for_started(_external_id):
        if client.wait_for_started.await_count < 3:
            raise TimeoutError("did not start")
        client.get_instance.return_value = _instance(InstanceState.RUNNING)
        return client.get_instance.return_value

    client.wait_for_started = AsyncMock(side_effect=wait_for_started)

    async with _running(monkeypatch, client, backoff=0.01):
        await _eventually(
            lambda: _state_is(WorkerStateEnum.INITIALIZING),
        )

    assert client.wait_for_started.await_count == 3


@pytest.mark.asyncio
async def test_public_ip_timeout_is_retried_until_an_address_appears(
    database, monkeypatch
):
    await _seed()
    running = _instance(InstanceState.RUNNING)
    client = _client(
        get_instance=AsyncMock(return_value=running),
        wait_for_public_ip=AsyncMock(
            side_effect=[
                TimeoutError("no address"),
                TimeoutError("no address"),
                _instance(InstanceState.RUNNING, "192.0.2.1"),
            ]
        ),
    )

    async with _running(monkeypatch, client, backoff=0.01):
        await _eventually(lambda: _state_is(WorkerStateEnum.INITIALIZING))

    assert (await _load()).advertise_address == "192.0.2.1"
    assert client.wait_for_public_ip.await_count == 3


@pytest.mark.asyncio
async def test_start_timeout_waits_for_backoff(database, monkeypatch):
    await _seed()
    client = _client(wait_for_started=AsyncMock(side_effect=TimeoutError("slow")))

    async with _running(monkeypatch, client, backoff=NEVER) as provisioning:
        await _eventually(lambda: provisioning._queue.failures((1,)) == 1)
        await asyncio.sleep(0.2)

    assert client.wait_for_started.await_count == 1
    assert (await _load()).state == WorkerStateEnum.PROVISIONING


@pytest.mark.asyncio
async def test_missing_instance_is_not_waited_for(database, monkeypatch):
    await _seed()
    client = _client(get_instance=AsyncMock(return_value=None))

    async with _running(monkeypatch, client, backoff=0.01):
        await _eventually(lambda: client.aclose.await_count == 1)
        await asyncio.sleep(0.1)

    client.get_instance.assert_awaited_once()
    client.wait_for_started.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_deletion_waits_for_backoff_despite_worker_events(
    database, monkeypatch
):
    """Neither recording the error nor an unrelated write shortens the backoff."""
    await _seed(state=WorkerStateEnum.DELETING, deleted_at=datetime(2026, 1, 2))
    client = _client(
        delete_instance=AsyncMock(side_effect=RuntimeError("still creating"))
    )

    async with _running(monkeypatch, client, backoff=NEVER) as provisioning:
        await _eventually(lambda: provisioning._queue.failures((1,)) == 1)
        await _update(labels={"edited": "yes"})
        await asyncio.sleep(0.2)

    client.delete_instance.assert_awaited_once()
    worker = await _load()
    assert worker.state == WorkerStateEnum.DELETING
    assert worker.external_id == "vm-1"
    assert "still creating" in worker.state_message


@pytest.mark.asyncio
async def test_failed_deletion_is_retried_until_it_succeeds(database, monkeypatch):
    await _seed(state=WorkerStateEnum.DELETING, deleted_at=datetime(2026, 1, 2))
    client = _client(
        delete_instance=AsyncMock(
            side_effect=[RuntimeError("busy"), RuntimeError("busy"), None]
        )
    )

    async with _running(monkeypatch, client, backoff=0.01) as provisioning:
        await _eventually(_row_is_gone)
        await _eventually(lambda: not provisioning._deleting)

    assert client.delete_instance.await_count == 3
    client.delete_ssh_key.assert_awaited_once_with("key-1")


@pytest.mark.asyncio
async def test_deletion_is_not_held_back_by_provisioning_backoff(database, monkeypatch):
    await _seed()
    client = _client(wait_for_started=AsyncMock(side_effect=TimeoutError("slow")))

    async with _running(monkeypatch, client, backoff=NEVER) as provisioning:
        await _eventually(lambda: provisioning._queue.failures((1,)) == 1)
        await _update(state=WorkerStateEnum.DELETING, deleted_at=datetime(2026, 1, 2))
        await _eventually(_row_is_gone)

    client.delete_instance.assert_awaited_once_with("vm-1")


@pytest.mark.asyncio
async def test_restart_resumes_a_deletion_that_was_backing_off(database, monkeypatch):
    await _seed(state=WorkerStateEnum.DELETING, deleted_at=datetime(2026, 1, 2))
    client = _client(delete_instance=AsyncMock(side_effect=RuntimeError("busy")))

    async with _running(monkeypatch, client, backoff=NEVER) as provisioning:
        await _eventually(lambda: provisioning._queue.failures((1,)) == 1)
        await provisioning.stop()
        client.delete_instance.side_effect = None
        provisioning.start()
        # Subscribing again replays the row, as a restarted controller does.
        provisioning.enqueue(Event(type=EventType.CREATED, data=await _load()))
        await _eventually(_row_is_gone)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state", [WorkerStateEnum.PROVISIONING, WorkerStateEnum.DELETING]
)
async def test_invalid_credential_parks_the_worker_in_error(
    database, monkeypatch, state
):
    await _seed(credential_owner=ORG_ID + 1, state=state)
    client = _client()

    async with _running(monkeypatch, client, backoff=0.01):
        await _eventually(lambda: _state_is(WorkerStateEnum.ERROR))

    worker = await _load()
    assert "must belong to the cluster's organization" in worker.state_message
    client.get_instance.assert_not_awaited()
    client.delete_instance.assert_not_awaited()


@pytest.mark.asyncio
async def test_instance_creation_failure_reports_the_provider_error(
    database, monkeypatch
):
    await _seed(external_id=None)
    client = _client(
        create_instance=AsyncMock(side_effect=RuntimeError("quota exceeded"))
    )

    async with _running(monkeypatch, client, backoff=0.01):
        await _eventually(lambda: _state_is(WorkerStateEnum.ERROR))

    assert (await _load()).state_message.endswith("quota exceeded")
    client.create_instance.assert_awaited_once()


@pytest.mark.asyncio
async def test_provider_client_construction_failure_parks_the_worker_in_error(
    database, monkeypatch
):
    await _seed()
    client = _client()
    async with _running(monkeypatch, client, backoff=0.01):
        monkeypatch.setattr(
            controllers,
            "get_client_from_provider",
            MagicMock(side_effect=ValueError("malformed provider credential")),
        )
        await _update(state_message="trigger")
        await _eventually(lambda: _state_is(WorkerStateEnum.ERROR))

    assert "malformed provider credential" in (await _load()).state_message


@pytest.mark.asyncio
async def test_persist_polled_provisioning_preserves_concurrent_provider_config_keys(
    database,
):
    await _seed(provider_config={"concurrent_tag": "keep", "volume_ids": ["vol-1"]})

    await controllers.WorkerProvisioningController._persist_polled_provisioning(
        1,
        updates={
            "provider_config": {"ssh_host": "198.51.100.5", "volume_ids": []},
            "state": WorkerStateEnum.INITIALIZING,
        },
        cluster_provisioned=False,
    )

    refreshed = await _load()
    assert refreshed.state == WorkerStateEnum.INITIALIZING
    assert refreshed.provider_config == {
        "concurrent_tag": "keep",
        "volume_ids": ["vol-1"],
        "ssh_host": "198.51.100.5",
    }


async def _state_is(state):
    return (await _load()).state == state


async def _row_is_gone():
    return await _load() is None
