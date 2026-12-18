"""Deleting a worker must free the tunnel claims its client id still holds.

A worker's tunnel registers the worker's address in the in-memory CIDR
registry, and that claim is only released when the websocket reports a
disconnect. A half-open tunnel may never report one, so the worker-delete
path releases the claims explicitly; otherwise a re-registered worker on the
same address is rejected as a foreign claim until the server restarts.

The release is also announced on the event bus, so the replica that actually
holds the tunnel releases it as well.
"""

import uuid
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest

from gpustack.routes import workers as workers_route
from gpustack.schemas.workers import Worker


def _session():
    session = MagicMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    return session


def _request(handler):
    request = MagicMock()
    request.app.state.message_server_handler = handler
    return request


def _patch_route(monkeypatch, worker, delete):
    monkeypatch.setattr(Worker, "one_by_id", AsyncMock(return_value=worker))
    monkeypatch.setattr(workers_route, "assert_resource_visible", lambda *a, **k: None)
    monkeypatch.setattr(
        workers_route, "assert_org_owned_writable", lambda *a, **k: None
    )
    monkeypatch.setattr(
        workers_route, "WorkerService", lambda session: MagicMock(delete=delete)
    )


def _worker(worker_uuid):
    worker = MagicMock(spec=Worker)
    worker.deleted_at = None
    worker.external_id = None
    worker.worker_uuid = worker_uuid
    worker.state = None
    worker.system_principal = None
    return worker


@pytest.mark.asyncio
async def test_delete_worker_releases_its_tunnel_claims(monkeypatch):
    worker_uuid = str(uuid.uuid4())
    worker = _worker(worker_uuid)
    delete = AsyncMock()
    _patch_route(monkeypatch, worker, delete)

    handler = MagicMock()
    handler.force_release = AsyncMock(return_value=True)

    await workers_route.delete_worker(
        request=_request(handler), ctx=MagicMock(), session=_session(), id=1
    )

    delete.assert_awaited_once_with(worker, soft=False, model_file_conditions=ANY)
    handler.force_release.assert_awaited_once_with(uuid.UUID(worker_uuid))


@pytest.mark.asyncio
async def test_delete_worker_without_worker_uuid_skips_release(monkeypatch, caplog):
    worker = _worker(None)
    delete = AsyncMock()
    _patch_route(monkeypatch, worker, delete)

    handler = MagicMock()
    handler.force_release = AsyncMock()

    await workers_route.delete_worker(
        request=_request(handler), ctx=MagicMock(), session=_session(), id=1
    )

    handler.force_release.assert_not_awaited()
    assert any("no worker_uuid" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_delete_worker_announces_the_release_before_releasing_locally(
    monkeypatch,
):
    # The tunnel may be held by another replica, which only learns of the
    # delete through the bus, so every replica is told before the local
    # release runs.
    worker_uuid = str(uuid.uuid4())
    _patch_route(monkeypatch, _worker(worker_uuid), AsyncMock())

    calls = []
    handler = MagicMock()

    async def announce(worker_uuid):
        calls.append("announce")

    async def release(client_id):
        calls.append("release")

    monkeypatch.setattr(workers_route, "publish_worker_tunnel_release", announce)
    handler.force_release = release

    await workers_route.delete_worker(
        request=_request(handler), ctx=MagicMock(), session=_session(), id=1
    )

    assert calls == ["announce", "release"]


@pytest.mark.asyncio
async def test_delete_worker_releases_locally_when_the_announce_fails(monkeypatch):
    # The row is already deleted. A failing announcement must not skip the
    # release on the replica that served the delete.
    worker_uuid = str(uuid.uuid4())
    _patch_route(monkeypatch, _worker(worker_uuid), AsyncMock())
    monkeypatch.setattr(
        workers_route,
        "publish_worker_tunnel_release",
        AsyncMock(side_effect=RuntimeError("bus down")),
    )
    handler = MagicMock()
    handler.force_release = AsyncMock(return_value=True)

    await workers_route.delete_worker(
        request=_request(handler), ctx=MagicMock(), session=_session(), id=1
    )

    handler.force_release.assert_awaited_once_with(uuid.UUID(worker_uuid))


@pytest.mark.asyncio
async def test_delete_worker_ignores_a_release_failure(monkeypatch):
    worker = _worker(str(uuid.uuid4()))
    delete = AsyncMock()
    _patch_route(monkeypatch, worker, delete)

    handler = MagicMock()
    handler.force_release = AsyncMock(side_effect=RuntimeError("registry gone"))

    # The row is already deleted, so a release failure must not fail the
    # request: a leftover claim is a degraded state, not a failed delete.
    await workers_route.delete_worker(
        request=_request(handler), ctx=MagicMock(), session=_session(), id=1
    )

    delete.assert_awaited_once()
