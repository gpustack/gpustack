import asyncio
from datetime import datetime, timezone
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from sqlalchemy import Text, and_, cast, or_
from sqlalchemy.dialects import mysql, postgresql, sqlite
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel, col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext
from gpustack.mixins import active_record as ar
from gpustack.routes import model_instances as mi_route
from gpustack.schemas.common import ListParams
from gpustack.schemas.models import (
    DistributedServers,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    ModelInstanceWorkload,
    SourceEnum,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.server.bus import Event, EventBus, EventType
from gpustack.utils.model_instance_workers import (
    distributed_servers_worker_ids,
    model_instance_assigned_worker_ids,
)
from tests.utils.model import new_model_instance, new_model_instance_workload


def _platform_admin_ctx() -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(id=1, kind=PrincipalType.USER, is_admin=True),
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
    )


def _org_ctx(principal_id: int) -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(
            id=100 + principal_id, kind=PrincipalType.USER, is_admin=False
        ),
        is_platform_admin=False,
        current_principal_id=principal_id,
        org_role=None,
    )


def _make_db_instance(
    *,
    id: int,
    name: str,
    worker_id: int | None,
    owner_principal_id: int = 1,
    cluster_id: int = 1,
    distributed_servers: DistributedServers | None = None,
) -> ModelInstance:
    now = datetime.now(timezone.utc)
    return ModelInstance(
        id=id,
        name=name,
        model_id=1,
        model_name="demo-model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="demo/model",
        worker_id=worker_id,
        worker_name=f"worker-{worker_id}" if worker_id is not None else None,
        worker_ip=f"10.0.0.{worker_id}" if worker_id is not None else None,
        cluster_id=cluster_id,
        owner_principal_id=owner_principal_id,
        state=ModelInstanceStateEnum.RUNNING,
        distributed_servers=distributed_servers,
        created_at=now,
        updated_at=now,
    )


def test_model_instance_assigned_worker_ids_covers_primary_subordinate_and_workloads():
    mi = new_model_instance(1, "mi-1", 1, worker_id=4)
    mi.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=5),
            ModelInstanceSubordinateWorker(worker_id=4),
        ],
        workloads=[
            ModelInstanceWorkload.model_validate(
                new_model_instance_workload(worker_id=6, node_rank=1)
            )
        ],
    )
    assert model_instance_assigned_worker_ids(mi) == frozenset({4, 5, 6})
    assert model_instance_assigned_worker_ids(mi.model_dump()) == frozenset({4, 5, 6})
    assert distributed_servers_worker_ids(None) == set()
    assert (
        model_instance_assigned_worker_ids(SimpleNamespace(worker_id=True))
        == frozenset()
    )


def test_assigned_worker_sql_prefilter_compiles_for_all_supported_dialects():
    expr = or_(
        col(ModelInstance.worker_id) == 42,
        and_(
            col(ModelInstance.distributed_servers).isnot(None),
            cast(ModelInstance.distributed_servers, Text).contains(
                "42", autoescape=True
            ),
        ),
    )
    stmt = select(ModelInstance.id).where(expr)
    pg_sql = str(stmt.compile(dialect=postgresql.dialect()))
    mysql_sql = str(stmt.compile(dialect=mysql.dialect()))
    sqlite_sql = str(stmt.compile(dialect=sqlite.dialect()))
    assert "CAST(model_instances.distributed_servers AS TEXT)" in pg_sql
    assert "CAST(model_instances.distributed_servers AS CHAR)" in mysql_sql
    assert "CAST(model_instances.distributed_servers AS TEXT)" in sqlite_sql


@pytest.mark.asyncio
async def test_event_bus_routes_assigned_worker_id_selectively_and_on_reassignment():
    bus = EventBus()
    sub4 = bus.subscribe("modelinstance", route_key=("assigned_worker_id", 4))
    sub5 = bus.subscribe("modelinstance", route_key=("assigned_worker_id", 5))
    sub6 = bus.subscribe("modelinstance", route_key=("assigned_worker_id", 6))
    sub99 = bus.subscribe("modelinstance", route_key=("assigned_worker_id", 99))

    # Pending instance without any assigned workers delivers to nobody.
    pending = _make_db_instance(id=1, name="pending", worker_id=None)
    bus._route_event(Event(type=EventType.CREATED, data=pending, id=1), "modelinstance")
    assert all(sub.queue.empty() for sub in (sub4, sub5, sub6, sub99))

    # Distributed instance on workers 4 (primary), 5 (subordinate), 6 (workload).
    mi = _make_db_instance(
        id=2,
        name="dist",
        worker_id=4,
        distributed_servers=DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=5)],
            workloads=[
                ModelInstanceWorkload.model_validate(
                    new_model_instance_workload(worker_id=6, node_rank=1)
                )
            ],
        ),
    )
    bus._route_event(Event(type=EventType.CREATED, data=mi, id=2), "modelinstance")
    assert (await sub4.receive()).id == 2
    assert (await sub5.receive()).id == 2
    assert (await sub6.receive()).id == 2
    assert sub99.queue.empty()

    # Reassigning away from worker 5 via changed_fields still routes to worker 5.
    old_ds = mi.distributed_servers
    new_ds = DistributedServers(
        subordinate_workers=[],
        workloads=[
            ModelInstanceWorkload.model_validate(
                new_model_instance_workload(worker_id=6, node_rank=1)
            )
        ],
    )
    updated = mi.model_copy(update={"distributed_servers": new_ds})
    bus._route_event(
        Event(
            type=EventType.UPDATED,
            data=updated,
            changed_fields={"distributed_servers": (old_ds, new_ds)},
            id=2,
        ),
        "modelinstance",
    )
    assert (await sub4.receive()).id == 2
    assert (await sub5.receive()).id == 2
    assert (await sub6.receive()).id == 2
    assert sub99.queue.empty()

    # HA cold-cache update with changes_unknown=True broadcasts safely to all.
    bus._route_event(
        Event(
            type=EventType.UPDATED,
            data=updated,
            changes_unknown=True,
            id=2,
        ),
        "modelinstance",
    )
    for sub in (sub4, sub5, sub6, sub99):
        assert (await sub.receive()).id == 2


@pytest.mark.asyncio
async def test_watch_assigned_worker_id_replays_indexed_and_emits_delete_on_unassign(
    monkeypatch,
):
    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)
    ar._REPLAY_INDEX_CACHE.clear()

    mi_primary = _make_db_instance(
        id=10, name="mi-w4", worker_id=4, owner_principal_id=1
    )
    mi_sub = _make_db_instance(
        id=11,
        name="mi-dist",
        worker_id=7,
        owner_principal_id=1,
        distributed_servers=DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=4)]
        ),
    )
    mi_other_worker = _make_db_instance(
        id=12, name="mi-w9", worker_id=9, owner_principal_id=1
    )
    mi_other_org = _make_db_instance(
        id=13, name="mi-other-org", worker_id=4, owner_principal_id=2
    )
    cached_rows = [mi_primary, mi_sub, mi_other_worker, mi_other_org]

    async def fake_cached_all(options=None):
        return cached_rows

    monkeypatch.setattr(ModelInstance, "cached_all", fake_cached_all)

    resp = await mi_route.get_model_instances(
        ctx=_org_ctx(1),
        params=ListParams(watch=True),
        assigned_worker_id=4,
    )
    frames = []

    async def consume():
        async for chunk in resp.body_iterator:
            text = chunk.decode() if isinstance(chunk, bytes) else chunk
            if not text.strip():
                continue
            frames.append(json.loads(text))
            if len(frames) == 3:
                break

    reader_task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)

    # Initial replay delivered only org-1 instances assigned to worker 4 (10 and 11).
    assert [f["data"]["id"] for f in frames] == [10, 11]
    assert (ModelInstance, "assigned_worker_id") in ar._REPLAY_INDEX_CACHE

    # Unassigning worker 4 from mi_sub emits a DELETED tombstone to worker 4's stream.
    old_ds = mi_sub.distributed_servers
    new_ds = DistributedServers(subordinate_workers=[])
    reassigned = mi_sub.model_copy(update={"distributed_servers": new_ds})
    bus._route_event(
        Event(
            type=EventType.UPDATED,
            data=reassigned,
            changed_fields={"distributed_servers": (old_ds, new_ds)},
            id=11,
        ),
        "modelinstance",
    )
    await asyncio.wait_for(reader_task, timeout=2.0)

    assert frames[2]["type"] == EventType.DELETED.value
    assert frames[2]["data"] == {"id": 11}

    # Invalidating cached_all clears the replay index entry for ModelInstance.
    await ModelInstance._invalidate_cached_all()
    assert (ModelInstance, "assigned_worker_id") not in ar._REPLAY_INDEX_CACHE


@pytest.mark.asyncio
async def test_list_assigned_worker_id_filters_db_without_substring_false_positives(
    monkeypatch,
):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all, tables=[ModelInstance.__table__]
        )

    async_session_factory = sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )

    @asynccontextmanager
    async def test_session():
        async with async_session_factory() as session:
            yield session

    monkeypatch.setattr(mi_route, "async_session", test_session)

    async with async_session_factory() as session:
        session.add_all(
            [
                _make_db_instance(
                    id=1, name="primary-w4", worker_id=4, owner_principal_id=1
                ),
                _make_db_instance(
                    id=2,
                    name="sub-w4",
                    worker_id=8,
                    owner_principal_id=1,
                    distributed_servers=DistributedServers(
                        subordinate_workers=[
                            ModelInstanceSubordinateWorker(worker_id=4)
                        ]
                    ),
                ),
                _make_db_instance(
                    id=3,
                    name="workload-w4",
                    worker_id=9,
                    owner_principal_id=1,
                    distributed_servers=DistributedServers(
                        workloads=[
                            ModelInstanceWorkload.model_validate(
                                new_model_instance_workload(worker_id=4, node_rank=1)
                            )
                        ]
                    ),
                ),
                # Substring trap: worker_id=14 contains digit "4" in JSON, must NOT match worker 4.
                _make_db_instance(
                    id=4,
                    name="sub-w14-trap",
                    worker_id=10,
                    owner_principal_id=1,
                    distributed_servers=DistributedServers(
                        subordinate_workers=[
                            ModelInstanceSubordinateWorker(worker_id=14)
                        ]
                    ),
                ),
                # Cross-tenant trap: assigned to worker 4 but owned by org 2.
                _make_db_instance(
                    id=5, name="other-org-w4", worker_id=4, owner_principal_id=2
                ),
            ]
        )
        await session.commit()

    org1_res = await mi_route.get_model_instances(
        ctx=_org_ctx(1),
        params=ListParams(page=-1),
        assigned_worker_id=4,
    )
    assert {item.id for item in org1_res.items} == {1, 2, 3}
    assert org1_res.pagination.total == 3

    # Non-matching worker returns clean empty pagination.
    empty_res = await mi_route.get_model_instances(
        ctx=_org_ctx(1),
        params=ListParams(page=-1),
        assigned_worker_id=999,
    )
    assert empty_res.items == []
    assert empty_res.pagination.total == 0

    # Platform admin sees both orgs' instances for worker 4, still excluding worker 14 trap.
    admin_res = await mi_route.get_model_instances(
        ctx=_platform_admin_ctx(),
        params=ListParams(page=-1),
        assigned_worker_id=4,
    )
    assert {item.id for item in admin_res.items} == {1, 2, 3, 5}

    await engine.dispose()


@pytest.mark.asyncio
async def test_orm_session_update_reassignment_routes_old_worker_and_invalidates_replay(
    monkeypatch,
):
    """Real ORM writes record find_history lists ``([old], [new])`` in
    ``changed_fields``. Both primary ``worker_id`` moves and removals from
    ``distributed_servers`` must still route to the departing worker and evict
    ``cached_all`` / replay index synchronously before publishing."""
    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)
    ar._REPLAY_INDEX_CACHE.clear()

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all, tables=[ModelInstance.__table__]
        )
    async_session_factory = sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )

    sub4 = bus.subscribe("modelinstance", route_key=("assigned_worker_id", 4))
    sub7 = bus.subscribe("modelinstance", route_key=("assigned_worker_id", 7))
    sub9 = bus.subscribe("modelinstance", route_key=("assigned_worker_id", 9))

    async with async_session_factory() as session:
        mi = _make_db_instance(
            id=20,
            name="orm-reassign",
            worker_id=4,
            owner_principal_id=1,
            distributed_servers=DistributedServers(
                subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=9)]
            ),
        )
        await ModelInstance.create(session, mi)
    await asyncio.sleep(0.05)
    assert (await sub4.receive()).id == 20
    assert (await sub9.receive()).id == 20
    assert sub7.queue.empty()

    # Seed replay index to verify after_commit clears it synchronously before publish.
    ar._REPLAY_INDEX_CACHE[(ModelInstance, "assigned_worker_id")] = ([], {})

    # Reassign primary worker 4 -> 7 and drop subordinate worker 9 via real ORM update.
    async with async_session_factory() as session:
        row = await session.get(ModelInstance, 20)
        await row.update(
            session,
            {
                "worker_id": 7,
                "distributed_servers": DistributedServers(subordinate_workers=[]),
            },
        )
    assert (ModelInstance, "assigned_worker_id") not in ar._REPLAY_INDEX_CACHE
    await asyncio.sleep(0.05)

    evt4 = await asyncio.wait_for(sub4.receive(), timeout=1.0)
    evt7 = await asyncio.wait_for(sub7.receive(), timeout=1.0)
    evt9 = await asyncio.wait_for(sub9.receive(), timeout=1.0)
    assert evt4.id == 20 and evt4.type == EventType.UPDATED
    assert evt7.id == 20 and evt7.type == EventType.UPDATED
    assert evt9.id == 20 and evt9.type == EventType.UPDATED

    await engine.dispose()
