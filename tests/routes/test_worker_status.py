"""Invariants of the worker status reporting endpoint.

The status report is operational state, not identity: a worker may
describe its machine but may never rewrite the identity the server
assigned it.
"""

from types import SimpleNamespace

import pytest

from gpustack.routes import workers as workers_route
from gpustack.server.worker_status_buffer import (
    worker_status_flush_buffer,
    worker_status_flush_buffer_lock,
)
from gpustack.schemas.workers import WorkerStatus, WorkerStatusStored


def _user(worker_id: int = 1) -> SimpleNamespace:
    return SimpleNamespace(worker=SimpleNamespace(id=worker_id))


def _status(**overrides) -> WorkerStatusStored:
    fields = {
        "hostname": "worker-1",
        "ip": "10.0.0.9",
        "ifname": "eth0",
        "port": 10150,
        "status": WorkerStatus.get_default_status(),
        "worker_uuid": "attacker-uuid",
    }
    fields.update(overrides)
    return WorkerStatusStored(**fields)


@pytest.mark.asyncio
async def test_status_report_cannot_rewrite_worker_uuid():
    # A worker echoing (or forging) a worker_uuid in its status report
    # must not have the value written to its worker row: worker_uuid is
    # the route-ownership key in the proxy plane, so a rewrite would let
    # one worker impersonate another's registrations.
    status = _status(worker_uuid="victim-uuid")

    await workers_route.create_worker_status(_user(worker_id=7), status)

    async with worker_status_flush_buffer_lock:
        buffered = worker_status_flush_buffer.pop(7)
    assert "worker_uuid" not in buffered


@pytest.mark.asyncio
async def test_status_report_cannot_rewrite_registered_worker_version():
    status = WorkerStatusStored.model_validate(
        {**_status().model_dump(), 'worker_version': '2.3.1'}
    )
    await workers_route.create_worker_status(_user(worker_id=7), status)
    async with worker_status_flush_buffer_lock:
        buffered = worker_status_flush_buffer.pop(7)
    assert 'worker_version' not in buffered


@pytest.mark.asyncio
async def test_status_report_buffers_operational_fields():
    status = _status(ip="10.0.0.9", hostname="worker-1")

    await workers_route.create_worker_status(_user(worker_id=7), status)

    async with worker_status_flush_buffer_lock:
        buffered = worker_status_flush_buffer.pop(7)
    assert buffered["ip"] == "10.0.0.9"
    assert buffered["hostname"] == "worker-1"
    assert "heartbeat_time" in buffered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"advertise_address": "127.0.0.1:15000/config_dump#"},
        {"advertise_address": "127.0.0.1"},
        {"advertise_address": "169.254.169.254"},
        {"advertise_address": "localhost"},
        {"ip": "127.0.0.1"},
        {"ip": "::ffff:169.254.169.254"},
        {"port": 0},
        {"port": 70000},
        {"metrics_port": 0},
        {"metrics_port": -2},
        {"metrics_port": 70000},
    ],
)
async def test_status_report_rejects_disallowed_network_fields(overrides):
    from gpustack.api.exceptions import InvalidException

    worker_status_flush_buffer.pop(77, None)
    status = _status(**overrides)

    with pytest.raises(InvalidException):
        await workers_route.create_worker_status(_user(worker_id=77), status)

    async with worker_status_flush_buffer_lock:
        assert 77 not in worker_status_flush_buffer


@pytest.mark.asyncio
async def test_null_status_does_not_replace_a_buffered_report():
    from gpustack.api.exceptions import InvalidException

    user = _user(worker_id=79)
    report = _status(status={})
    await workers_route.create_worker_status(user, report)
    try:
        with pytest.raises(InvalidException) as exc:
            await workers_route.create_worker_status(user, _status(status=None))
        assert exc.value.status_code == 422
        assert "status" in exc.value.message
    finally:
        async with worker_status_flush_buffer_lock:
            buffered = worker_status_flush_buffer.pop(user.worker.id)
    assert buffered["status"] == report.status


@pytest.mark.asyncio
async def test_status_report_accepts_disabled_metrics_port_sentinel():
    status = _status(metrics_port=-1, advertise_address="")

    await workers_route.create_worker_status(_user(worker_id=78), status)

    async with worker_status_flush_buffer_lock:
        buffered = worker_status_flush_buffer.pop(78)
    assert buffered["metrics_port"] == -1
    assert buffered["advertise_address"] is None


@pytest.mark.parametrize("field", ["port", "metrics_port"])
def test_status_schema_rejects_boolean_ports(field):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _status(**{field: True})


@pytest.mark.asyncio
@pytest.mark.parametrize('empty', [True, False])
async def test_flush_keeps_registered_version_instead_of_late_packet(
    empty, monkeypatch
):
    from contextlib import asynccontextmanager
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock
    from gpustack.server import worker_status_buffer as buffer
    from gpustack.schemas.workers import (
        Worker,
        WorkerStateEnum,
    )
    from gpustack.server.services import WorkerService

    fresh = Worker(
        name='worker',
        hostname='worker',
        ip='10.0.0.1',
        id=7,
        status=WorkerStatus(),
        worker_version='2.3.0',
        state=WorkerStateEnum.NOT_READY,
        heartbeat_time=datetime.now(timezone.utc),
    )
    stale = fresh.model_copy(deep=True)
    stale.worker_version = '2.3.1'
    monkeypatch.setattr(
        'gpustack.extension.resolve_version_info', lambda: ('2.3.1', 'test')
    )

    @asynccontextmanager
    async def session():
        yield SimpleNamespace()

    packet = (
        None
        if empty
        else WorkerStatus.model_validate({'orchestration': {'protocol_version': 1}})
    )
    buffer.worker_status_flush_buffer[7] = {'status': packet, 'state_message': None}
    locked = AsyncMock(return_value=[fresh])
    monkeypatch.setattr(buffer, 'async_session', session)
    monkeypatch.setattr(Worker, 'all_by_fields', AsyncMock(return_value=[stale]))
    monkeypatch.setattr(Worker, 'all_by_ids', locked)
    persist = AsyncMock()
    monkeypatch.setattr(WorkerService, 'batch_update', persist)
    await buffer.flush_worker_status()
    locked.assert_awaited_once()
    assert locked.await_args.kwargs['for_update'] is True
    assert persist.await_args.args[0] == [fresh]
    assert fresh.worker_version == '2.3.0'
    assert fresh.state == WorkerStateEnum.READY


@pytest.mark.asyncio
async def test_status_report_include_identity_returns_public_identity(monkeypatch):
    import json
    from unittest.mock import AsyncMock
    from gpustack.server.services import WorkerService

    worker_row = SimpleNamespace(
        id=7,
        name="worker-7",
        ip="10.0.0.7",
        cluster_id=3,
        owner_principal_id=11,
        system_principal_id=22,
        worker_uuid="secret-worker-uuid",
        deleted_at=None,
    )
    monkeypatch.setattr(WorkerService, "get_by_id", AsyncMock(return_value=worker_row))

    default_resp = await workers_route.create_worker_status(
        _user(worker_id=7), _status()
    )
    assert default_resp.status_code == 204

    resp = await workers_route.create_worker_status(
        _user(worker_id=7), _status(), include_identity=True
    )
    async with worker_status_flush_buffer_lock:
        worker_status_flush_buffer.pop(7, None)

    assert resp.status_code == 200
    payload = json.loads(resp.body)
    assert payload == {
        "id": 7,
        "name": "worker-7",
        "ip": "10.0.0.7",
        "cluster_id": 3,
        "owner_principal_id": 11,
        "system_principal_id": 22,
        "me": True,
    }
    assert "worker_uuid" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_row",
    [
        None,
        SimpleNamespace(
            id=7,
            name="worker-7",
            ip="10.0.0.7",
            cluster_id=3,
            owner_principal_id=11,
            system_principal_id=22,
            deleted_at="2026-01-01T00:00:00Z",
        ),
    ],
)
async def test_status_report_include_identity_returns_204_when_unavailable(
    worker_row, monkeypatch
):
    from unittest.mock import AsyncMock
    from gpustack.server.services import WorkerService

    monkeypatch.setattr(WorkerService, "get_by_id", AsyncMock(return_value=worker_row))

    resp = await workers_route.create_worker_status(
        _user(worker_id=7), _status(), include_identity=True
    )
    async with worker_status_flush_buffer_lock:
        worker_status_flush_buffer.pop(7, None)

    assert resp.status_code == 204
