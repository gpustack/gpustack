"""Tests for state query filtering on GET /workers (paginated list and watch)."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.policies.base import Allocated
from gpustack.routes import workers as workers_route
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.workers import Worker, WorkerListParams, WorkerStateEnum
from gpustack.server.bus import Event, EventType

CTX = TenantContext(
    user=SimpleNamespace(kind=PrincipalType.USER),
    is_platform_admin=False,
    current_principal_id=101,
    org_role=OrgRole.OWNER,
    current_is_personal_scope=False,
)
USER = SimpleNamespace(worker=None)


def _worker(
    worker_id: int,
    *,
    state: WorkerStateEnum = WorkerStateEnum.READY,
    labels=None,
    owner: int = 101,
    cluster: int = 11,
) -> Worker:
    return Worker(
        id=worker_id,
        name=f"gpu-{worker_id}",
        state=state,
        labels=labels or {},
        owner_principal_id=owner,
        cluster_id=cluster,
        hostname=f"host-{worker_id}",
        ip=f"10.0.0.{worker_id}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"uuid-{worker_id}",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


@pytest_asyncio.fixture
async def worker_state_db(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Worker.__table__.create)
    async with AsyncSession(engine) as session:
        session.add_all(
            [
                _worker(1, state=WorkerStateEnum.READY, labels={"env": "prod"}),
                _worker(2, state=WorkerStateEnum.NOT_READY, labels={"env": "prod"}),
                _worker(
                    3, state=WorkerStateEnum.READY, cluster=22, labels={"env": "dev"}
                ),
                _worker(4, state=WorkerStateEnum.UNREACHABLE),
                _worker(5, state=WorkerStateEnum.READY, owner=202),
                _worker(6, state=WorkerStateEnum.MAINTENANCE),
            ]
        )
        await session.commit()

    monkeypatch.setattr(
        workers_route,
        "async_session",
        lambda: AsyncSession(engine, expire_on_commit=False),
    )

    async def allocations(worker_ids):
        return {worker_id: Allocated(ram=0, vram={}) for worker_id in worker_ids}

    monkeypatch.setattr(workers_route, "get_workers_allocated", allocations)
    yield engine
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state,cluster_id,expected_ids",
    [
        (WorkerStateEnum.READY, None, [1, 3]),
        (WorkerStateEnum.READY, 11, [1]),
        (WorkerStateEnum.NOT_READY, None, [2]),
        (WorkerStateEnum.UNREACHABLE, None, [4]),
        (WorkerStateEnum.MAINTENANCE, None, [6]),
        (WorkerStateEnum.ERROR, None, []),
        (None, None, [1, 2, 3, 4, 6]),
    ],
)
async def test_worker_state_filter_paginated_list(
    worker_state_db, state, cluster_id, expected_ids
):
    result = await workers_route.get_workers(
        USER,
        CTX,
        WorkerListParams(page=1, perPage=10, sort_by="name"),
        cluster_id=cluster_id,
        state=state,
    )
    assert sorted(w.id for w in result.items) == expected_ids
    assert result.pagination.total == len(expected_ids)


@pytest.mark.asyncio
async def test_worker_state_filter_combines_with_label_filter(worker_state_db):
    result = await workers_route.get_workers(
        USER,
        CTX,
        WorkerListParams(page=1, perPage=10),
        state=WorkerStateEnum.READY,
        label=["env=prod"],
    )
    assert [w.id for w in result.items] == [1]
    assert result.pagination.total == 1


@pytest.mark.asyncio
async def test_worker_state_filter_watch_tracks_state_transitions_without_label(
    monkeypatch,
):
    ready = _worker(1, state=WorkerStateEnum.READY)
    ready_updated = ready.model_copy(update={"hostname": "host-1-updated"})
    went_not_ready = ready.model_copy(update={"state": WorkerStateEnum.NOT_READY})
    not_ready = _worker(2, state=WorkerStateEnum.NOT_READY)
    became_ready = not_ready.model_copy(update={"state": WorkerStateEnum.READY})
    other_org = _worker(3, state=WorkerStateEnum.READY, owner=202)

    async def subscribe(**kwargs):
        yield Event(type=EventType.CREATED, data=ready)
        yield Event(type=EventType.CREATED, data=not_ready)
        yield Event(type=EventType.CREATED, data=other_org)
        # Worker 1 updates while still matching -> UPDATED.
        yield Event(type=EventType.UPDATED, data=ready_updated)
        # Worker 2 transitions into READY -> CREATED.
        yield Event(type=EventType.UPDATED, data=became_ready)
        # Worker 1 leaves READY -> DELETED tombstone; subsequent delete is ignored.
        yield Event(type=EventType.UPDATED, data=went_not_ready)
        yield Event(type=EventType.DELETED, data=went_not_ready)
        # Worker 2 deleted while still READY -> DELETED.
        yield Event(type=EventType.DELETED, data=became_ready)

    monkeypatch.setattr(Worker, "subscribe", subscribe)
    monkeypatch.setattr(workers_route, "_inject_allocated_into_event", AsyncMock())

    response = await workers_route.get_workers(
        USER,
        CTX,
        WorkerListParams(watch=True),
        state=WorkerStateEnum.READY,
    )
    payloads = [json.loads(frame) async for frame in response.body_iterator]
    assert [(p["type"], p["data"]["id"]) for p in payloads] == [
        (EventType.CREATED.value, 1),
        (EventType.UPDATED.value, 1),
        (EventType.CREATED.value, 2),
        (EventType.DELETED.value, 1),
        (EventType.DELETED.value, 2),
    ]
    assert payloads[3]["data"] == {"id": 1}


@pytest.mark.asyncio
async def test_worker_state_filter_watch_with_label_tracks_state_transitions(
    monkeypatch,
):
    ready = _worker(1, state=WorkerStateEnum.READY, labels={"env": "prod"})
    went_not_ready = ready.model_copy(update={"state": WorkerStateEnum.NOT_READY})
    wrong_label = _worker(2, state=WorkerStateEnum.READY, labels={"env": "dev"})

    async def subscribe(**kwargs):
        yield Event(type=EventType.CREATED, data=ready)
        yield Event(type=EventType.CREATED, data=wrong_label)
        yield Event(type=EventType.UPDATED, data=went_not_ready)

    monkeypatch.setattr(Worker, "subscribe", subscribe)
    monkeypatch.setattr(workers_route, "_inject_allocated_into_event", AsyncMock())

    response = await workers_route.get_workers(
        USER,
        CTX,
        WorkerListParams(watch=True),
        state=WorkerStateEnum.READY,
        label=["env=prod"],
    )
    payloads = [json.loads(frame) async for frame in response.body_iterator]
    assert [(p["type"], p["data"]["id"]) for p in payloads] == [
        (EventType.CREATED.value, 1),
        (EventType.DELETED.value, 1),
    ]
    assert payloads[1]["data"] == {"id": 1}


@pytest.mark.parametrize("watch", [False, True])
def test_invalid_state_query_returns_422_before_db_or_watch(monkeypatch, watch):
    session = MagicMock(side_effect=AssertionError("Unexpected database access"))
    subscribe = MagicMock(side_effect=AssertionError("Unexpected watch subscription"))
    monkeypatch.setattr(workers_route, "async_session", session)
    monkeypatch.setattr(Worker, "subscribe", subscribe)

    app = FastAPI()
    register_handlers(app)
    app.include_router(workers_route.router, prefix="/workers")
    app.dependency_overrides[get_current_user] = lambda: USER
    app.dependency_overrides[get_tenant_context] = lambda: CTX

    with TestClient(app) as client:
        response = client.get(
            "/workers", params={"state": "invalid_state", "watch": watch}
        )

    assert response.status_code == 422, response.text
    assert "state" in response.text
    session.assert_not_called()
    subscribe.assert_not_called()


def test_valid_state_query_http_round_trip(worker_state_db):
    app = FastAPI()
    register_handlers(app)
    app.include_router(workers_route.router, prefix="/workers")
    app.dependency_overrides[get_current_user] = lambda: USER
    app.dependency_overrides[get_tenant_context] = lambda: CTX

    with TestClient(app) as client:
        response = client.get("/workers", params={"state": "ready"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert sorted(item["id"] for item in body["items"]) == [1, 3]
    assert body["pagination"]["total"] == 2
