"""Tests for ``StorageUsageCollector`` — volume window extraction + lifecycle
dispatch (PV meters from created to deleted, no attach split)."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.server.storage_usage_collector as sc
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
    GPUInstancePersistentVolumeTypeSpec,
)
from gpustack.schemas.metered_usage import (
    METER_STORAGE_CAPACITY,
    UNIT_MIB_SECONDS,
    MeteredUsage,
    MeteredUsageArchive,
)
from gpustack.schemas.resource_events import (
    EVENT_TYPE_ATTACHED,
    EVENT_TYPE_CREATED,
    EVENT_TYPE_DELETED,
    RESOURCE_TYPE_PERSISTENT_VOLUME,
    ResourceEvent,
    ResourceEventArchive,
)
from gpustack.server.storage_usage_collector import (
    StorageUsageCollector,
    _category_from_spec,
    _open_volume_from_event,
)


def make_pv_event(
    *,
    occurred_at: datetime,
    event_type: str,
    resource_id: int = 88,
    resource_name: str = "pv-models",
    capacity: str = "200Gi",
    storage_type: str | None = "ssd",
    volume_type_id: int | None = 5,
) -> ResourceEvent:
    return ResourceEvent(
        occurred_at=occurred_at,
        owner_principal_id=1,
        creator_id=7,
        resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
        resource_id=resource_id,
        resource_name=resource_name,
        event_type=event_type,
        spec_snapshot={
            "name": resource_name,
            "persistent_volume_type_id": volume_type_id,
            "spec": {"type_": storage_type, "capacity": capacity},
        },
    )


def test_open_volume_extracts_capacity_and_type():
    vol = _open_volume_from_event(
        make_pv_event(
            occurred_at=datetime(2026, 5, 26, 17, 0, 0), event_type=EVENT_TYPE_CREATED
        )
    )
    assert vol is not None
    assert vol.volume_id == 88
    assert vol.storage_type == "ssd"
    assert vol.volume_type_id == 5  # carried for provisioner-category lookup
    assert vol.capacity_mib == 200 * 1024
    assert vol.window_start == datetime(2026, 5, 26, 17, 0, 0)


def test_category_from_spec():
    # Provisioner kind comes from whichever config block is populated.
    class _Spec:
        def __init__(self, nfs=None, s3=None):
            self.nfs = nfs
            self.s3 = s3

    assert _category_from_spec(_Spec(nfs={"server": "x"})) == "nfs"
    assert _category_from_spec(_Spec(s3={"endpoint": "x"})) == "s3"
    assert _category_from_spec(_Spec()) is None
    # Also accept a plain dict (un-parsed JSON column).
    assert _category_from_spec({"nfs": {"server": "x"}}) == "nfs"
    assert _category_from_spec({"s3": {"endpoint": "x"}}) == "s3"
    assert _category_from_spec({}) is None
    assert _category_from_spec(None) is None


@pytest.mark.asyncio
async def test_created_opens_deleted_settles():
    c = StorageUsageCollector()
    with patch.object(c, "_settle_locked", new=AsyncMock()) as settle:
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        assert 88 in c._open
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 27, 17, 0, 0),
                event_type=EVENT_TYPE_DELETED,
            )
        )
        assert 88 not in c._open
        settle.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_delete_is_retained_and_a_repeated_delete_uses_original_close():
    c = StorageUsageCollector()
    closed_at = datetime(2026, 5, 27, 17, 0, 0)
    later_close = datetime(2026, 5, 27, 17, 5, 0)
    settle = AsyncMock(side_effect=[RuntimeError("database unavailable"), None])

    with patch.object(c, "_settle_locked", new=settle):
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        vol = c._open[88]

        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_pv_event(occurred_at=closed_at, event_type=EVENT_TYPE_DELETED)
            )

        assert c._open[88] is vol
        assert vol.closed_at == closed_at

        await c._handle_event(
            make_pv_event(occurred_at=later_close, event_type=EVENT_TYPE_DELETED)
        )

    assert 88 not in c._open
    assert [args.args[1] for args in settle.await_args_list] == [closed_at, closed_at]


@pytest.mark.asyncio
async def test_repeated_delete_failures_do_not_use_the_tick_retry_budget():
    c = StorageUsageCollector()
    closed_at = datetime(2026, 5, 27, 17, 0, 0)
    settle = AsyncMock(side_effect=RuntimeError("database unavailable"))

    with (
        patch.object(c, "_settle_locked", new=settle),
        patch.object(sc, "_CLOSE_SETTLE_MAX_ATTEMPTS", 3),
        patch.object(sc, "logger") as logger,
    ):
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        vol = c._open[88]

        for _ in range(3):
            with pytest.raises(RuntimeError, match="database unavailable"):
                await c._handle_event(
                    make_pv_event(
                        occurred_at=closed_at,
                        event_type=EVENT_TYPE_DELETED,
                    )
                )

    # Only failed ticks count toward the bound, so a burst of repeated delete
    # events cannot drop a tail that a later tick would still settle.
    assert c._open[88] is vol
    assert vol.close_settle_failures == 0
    assert settle.await_count == 3
    logger.error.assert_not_called()


@pytest.mark.asyncio
async def test_repeated_delete_with_earlier_timestamp_lowers_close_time():
    c = StorageUsageCollector()
    later_close = datetime(2026, 5, 27, 17, 5, 0)
    earlier_close = datetime(2026, 5, 27, 17, 0, 0)
    settle = AsyncMock(side_effect=[RuntimeError("database unavailable"), None])

    with patch.object(c, "_settle_locked", new=settle):
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        vol = c._open[88]
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_pv_event(
                    occurred_at=later_close,
                    event_type=EVENT_TYPE_DELETED,
                )
            )

        await c._handle_event(
            make_pv_event(
                occurred_at=earlier_close,
                event_type=EVENT_TYPE_DELETED,
            )
        )

    assert vol.closed_at == earlier_close
    assert [args.args[1] for args in settle.await_args_list] == [
        later_close,
        earlier_close,
    ]
    assert 88 not in c._open


@pytest.mark.asyncio
async def test_tick_retries_failed_delete_only_through_close_time():
    c = StorageUsageCollector()
    closed_at = datetime(2026, 5, 27, 17, 0, 0)
    now = datetime(2026, 5, 27, 18, 0, 0)
    settle = AsyncMock(side_effect=[RuntimeError("database unavailable"), None])

    with (
        patch.object(c, "_settle_locked", new=settle),
        patch.object(c, "_seal_due", new=AsyncMock()) as seal_due,
        patch.object(sc, "_utc_now", return_value=now),
    ):
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_pv_event(occurred_at=closed_at, event_type=EVENT_TYPE_DELETED)
            )

        await c._tick_once()

    assert 88 not in c._open
    assert [args.args[1] for args in settle.await_args_list] == [closed_at, closed_at]
    seal_due.assert_awaited_once_with(now, [])


@pytest.mark.asyncio
async def test_tick_excludes_failed_delete_from_sealing():
    c = StorageUsageCollector()
    closed_at = datetime(2026, 5, 27, 17, 0, 0)
    now = datetime(2026, 5, 27, 18, 0, 0)
    settle = AsyncMock(side_effect=RuntimeError("database unavailable"))
    lock_held = []

    async def record_lock(*args):
        lock_held.append(c._lock.locked())

    with (
        patch.object(c, "_settle_locked", new=settle),
        patch.object(
            c, "_seal_due", new=AsyncMock(side_effect=record_lock)
        ) as seal_due,
        patch.object(sc, "_utc_now", return_value=now),
    ):
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_pv_event(occurred_at=closed_at, event_type=EVENT_TYPE_DELETED)
            )

        await c._tick_once()

    assert c._open[88].closed_at == closed_at
    seal_due.assert_awaited_once_with(now, [88])
    # Sealing runs under the collector lock, after the pending ids are taken.
    assert lock_held == [True]


@pytest.mark.asyncio
async def test_tick_drops_closed_volume_after_bounded_settlement_failures():
    c = StorageUsageCollector()
    closed_at = datetime(2026, 5, 27, 17, 0, 0)
    settle = AsyncMock(side_effect=RuntimeError("database unavailable"))

    with (
        patch.object(c, "_settle_locked", new=settle),
        patch.object(c, "_seal_due", new=AsyncMock()) as seal_due,
        patch.object(sc, "_CLOSE_SETTLE_MAX_ATTEMPTS", 3),
        patch.object(sc, "logger") as logger,
    ):
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        vol = c._open[88]
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_pv_event(occurred_at=closed_at, event_type=EVENT_TYPE_DELETED)
            )

        for expected_failures in (1, 2):
            await c._tick_once()
            assert c._open[88] is vol
            assert vol.close_settle_failures == expected_failures

        await c._tick_once()

    assert 88 not in c._open
    assert settle.await_count == 4
    logger.error.assert_called_once()
    # The dropped window is sealable in the same tick.
    assert seal_due.await_args_list[-1].args[1] == []


@pytest.mark.asyncio
async def test_create_after_failed_delete_settles_tail_before_replacing_volume():
    c = StorageUsageCollector()
    closed_at = datetime(2026, 5, 27, 17, 0, 0)
    recreated_at = datetime(2026, 5, 27, 17, 10, 0)
    settle = AsyncMock(side_effect=[RuntimeError("database unavailable"), None])

    with patch.object(c, "_settle_locked", new=settle):
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        old_vol = c._open[88]
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_pv_event(occurred_at=closed_at, event_type=EVENT_TYPE_DELETED)
            )

        await c._handle_event(
            make_pv_event(occurred_at=recreated_at, event_type=EVENT_TYPE_CREATED)
        )

    assert settle.await_args_list[1].args == (old_vol, closed_at)
    assert c._open[88] is not old_vol
    assert c._open[88].window_start == recreated_at
    assert c._open[88].closed_at is None


@pytest.mark.asyncio
async def test_tick_settles_open_volume_to_now_and_keeps_it():
    c = StorageUsageCollector()
    now = datetime(2026, 5, 27, 18, 0, 0)

    with (
        patch.object(c, "_settle_locked", new=AsyncMock()) as settle,
        patch.object(c, "_seal_due", new=AsyncMock()),
        patch.object(sc, "_utc_now", return_value=now),
    ):
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        vol = c._open[88]
        await c._tick_once()

    settle.assert_awaited_once_with(vol, now)
    assert c._open[88] is vol


@pytest.mark.asyncio
async def test_attached_is_audit_only_no_rollup():
    c = StorageUsageCollector()
    with patch.object(c, "_settle_locked", new=AsyncMock()) as settle:
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 25, 0),
                event_type=EVENT_TYPE_ATTACHED,
            )
        )
        # attach doesn't pause or settle — PV meters regardless of attachment
        assert 88 in c._open
        settle.assert_not_awaited()


def test_zero_capacity_not_tracked():
    # defensive: unparseable capacity → not opened (capacity_mib == 0)
    vol = _open_volume_from_event(
        make_pv_event(
            occurred_at=datetime(2026, 5, 26, 17, 0, 0),
            event_type=EVENT_TYPE_CREATED,
            capacity="",
        )
    )
    assert vol is not None and vol.capacity_mib == 0


@pytest.mark.asyncio
async def test_create_installs_new_volume_when_pending_tail_settle_fails():
    c = StorageUsageCollector()
    closed_at = datetime(2026, 5, 27, 17, 0, 0)
    recreated_at = datetime(2026, 5, 27, 17, 10, 0)
    settle = AsyncMock(
        side_effect=[
            RuntimeError("database unavailable"),
            RuntimeError("database still unavailable"),
        ]
    )

    with (
        patch.object(c, "_settle_locked", new=settle),
        patch.object(sc, "logger") as logger,
    ):
        await c._handle_event(
            make_pv_event(
                occurred_at=datetime(2026, 5, 26, 17, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        old_vol = c._open[88]
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_pv_event(occurred_at=closed_at, event_type=EVENT_TYPE_DELETED)
            )
        await c._handle_event(
            make_pv_event(occurred_at=recreated_at, event_type=EVENT_TYPE_CREATED)
        )

    assert settle.await_args_list[1].args == (old_vol, closed_at)
    assert c._open[88] is not old_vol
    assert c._open[88].window_start == recreated_at
    logger.exception.assert_called_once()


@pytest_asyncio.fixture
async def storage_ledger(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")

    def session():
        return AsyncSession(engine, expire_on_commit=False)

    try:
        async with engine.begin() as conn:
            for table in (
                ResourceEvent,
                ResourceEventArchive,
                MeteredUsage,
                MeteredUsageArchive,
                GPUInstancePersistentVolumeType,
            ):
                await conn.run_sync(table.__table__.create)
        monkeypatch.setattr(sc, "async_session", session)
        monkeypatch.setattr(sc, "_utc_now", lambda: datetime(2026, 5, 26, 10, 25))
        yield session
    finally:
        await engine.dispose()


def _storage_type(id, category):
    spec = (
        {"nfs": {"server": "server.invalid", "share": "/models"}}
        if category == "nfs"
        else {"s3": {"endpoint": "https://storage.invalid"}}
    )
    return GPUInstancePersistentVolumeType(
        id=id,
        owner_principal_id=1,
        name="ssd",
        spec=GPUInstancePersistentVolumeTypeSpec.model_validate(spec),
        created_at=datetime(2026, 5, 25, 10),
    )


def _storage_row(table, start, minutes, category="nfs"):
    return table(
        id=1 if table is MeteredUsageArchive else None,
        owner_principal_id=1,
        resource_id=88,
        resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
        resource_name="pv-current-name",
        resource_display_name="Current display name",
        sku=f"volume--{category}--ssd",
        meter_key=METER_STORAGE_CAPACITY,
        unit=UNIT_MIB_SECONDS,
        quantity=minutes * 60 * 1024,
        bucket_start=start,
        settled_until=start + timedelta(minutes=minutes),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,volume_type_id,storage_type,expected_minutes",
    [
        ("original-type", 5, "ssd", 15),
        ("removed-with-hot-history", 5, "ssd", 15),
        ("removed-with-cold-history", 5, "ssd", 10),
        ("removed-no-history", 5, "ssd", 0),
        ("reused-id-no-history", 5, "ssd", 0),
        ("legacy-with-history", None, "ssd", 15),
        ("legacy-no-history", None, "ssd", 0),
        ("missing-storage-type", 5, None, 0),
        ("empty-storage-type", 5, "", 0),
    ],
)
async def test_startup_recovers_only_the_historical_pv_sku(
    storage_ledger, caplog, case, volume_type_id, storage_type, expected_minutes
):
    start = datetime(2026, 5, 26, 10)
    close = start + timedelta(minutes=15)
    table = MeteredUsageArchive if "cold" in case else MeteredUsage
    if case in {"original-type", "missing-storage-type", "empty-storage-type"}:
        pv_type = _storage_type(5, "nfs")
    elif case == "reused-id-no-history":
        pv_type = _storage_type(5, "s3")
        pv_type.created_at = close + timedelta(minutes=1)
    else:
        pv_type = _storage_type(6, "s3")
    async with storage_ledger() as session:
        session.add_all(
            [
                make_pv_event(
                    occurred_at=start,
                    event_type=EVENT_TYPE_CREATED,
                    volume_type_id=volume_type_id,
                    storage_type=storage_type,
                    capacity="1Gi",
                ),
                make_pv_event(occurred_at=close, event_type=EVENT_TYPE_DELETED),
                pv_type,
            ]
        )
        if "with-" in case:
            session.add(_storage_row(table, start, 10))
        await session.commit()

    collector = StorageUsageCollector()
    await collector._reconcile_open_volumes()
    assert collector._closed_windows == {}

    with patch.object(collector, "_seal_due", new=AsyncMock()) as seal_due:
        await collector._tick_once()
        await collector._tick_once()
    assert [call.args[1] for call in seal_due.await_args_list] == [[], []]

    async with storage_ledger() as session:
        rows = (await session.exec(select(table))).all()
        if table is MeteredUsageArchive:
            assert (await session.exec(select(MeteredUsage))).all() == []
        if not expected_minutes:
            assert rows == []
            errors = [
                record for record in caplog.records if record.levelname == "ERROR"
            ]
            assert len(errors) == 1
            assert "historical storage SKU" in errors[0].message
            assert "volume_id=88" in errors[0].message
            assert errors[0].exc_info is None
        else:
            assert [(row.sku, row.quantity) for row in rows] == [
                ("volume--nfs--ssd", expected_minutes * 60 * 1024)
            ]
            if "with-" in case:
                assert rows[0].resource_name == "pv-current-name"
                assert rows[0].resource_display_name == "Current display name"


@pytest.mark.asyncio
async def test_startup_replay_leaves_conflicting_historical_storage_skus_intact(
    storage_ledger, monkeypatch, caplog
):
    start = datetime(2026, 5, 26, 10)
    close = start + timedelta(minutes=15)
    async with storage_ledger() as session:
        session.add_all(
            [
                make_pv_event(
                    occurred_at=start, event_type=EVENT_TYPE_CREATED, capacity="1Gi"
                ),
                make_pv_event(occurred_at=close, event_type=EVENT_TYPE_DELETED),
                _storage_type(6, "s3"),
                _storage_row(MeteredUsage, start, 10),
                _storage_row(MeteredUsage, start, 10, category="s3"),
            ]
        )
        await session.commit()

    collector = StorageUsageCollector()
    await collector._reconcile_open_volumes()

    assert collector._closed_windows == {}
    monkeypatch.setattr(sc, "_utc_now", lambda: start + timedelta(hours=2))
    monkeypatch.setattr(sc.envs, "METERED_USAGE_SEAL_GRACE_SECONDS", 0)
    await collector._tick_once()
    await collector._tick_once()

    errors = [record for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1
    assert "historical storage SKU" in errors[0].message
    assert errors[0].exc_info is None
    async with storage_ledger() as session:
        rows = (await session.exec(select(MeteredUsage))).all()
        assert {row.sku: row.quantity for row in rows} == {
            "volume--nfs--ssd": 600 * 1024,
            "volume--s3--ssd": 600 * 1024,
        }
        assert all(row.sealed_at is not None for row in rows)


@pytest.mark.asyncio
async def test_repeated_startup_rebuilds_pending_pv_close_and_retries_db_failure(
    storage_ledger, monkeypatch
):
    start = datetime(2026, 5, 26, 10)
    close = start + timedelta(minutes=15)
    async with storage_ledger() as session:
        session.add_all(
            [
                make_pv_event(
                    occurred_at=start, event_type=EVENT_TYPE_CREATED, capacity="1Gi"
                ),
                make_pv_event(occurred_at=close, event_type=EVENT_TYPE_DELETED),
                _storage_type(5, "nfs"),
                _storage_row(MeteredUsage, start, 10),
            ]
        )
        await session.commit()

    resolve = sc._resolve_replay_storage_category
    unavailable = True

    async def resolve_category(session, vol):
        if unavailable:
            raise OperationalError(None, None, RuntimeError("database unavailable"))
        return await resolve(session, vol)

    monkeypatch.setattr(sc, "_resolve_replay_storage_category", resolve_category)
    collector = StorageUsageCollector()
    for _ in range(2):
        await collector._reconcile_open_volumes()
        assert list(collector._closed_windows) == [88]
        assert len(collector._closed_windows[88]) == 1
        assert not collector._closed_windows[88][0].category_resolved

    with patch.object(collector, "_seal_due", new=AsyncMock()) as seal_due:
        await collector._tick_once()
        seal_due.assert_awaited_once_with(sc._utc_now(), [88])

    unavailable = False
    with patch.object(collector, "_seal_due", new=AsyncMock()) as seal_due:
        await collector._tick_once()
        seal_due.assert_awaited_once_with(sc._utc_now(), [])
    assert collector._closed_windows == {}
    async with storage_ledger() as session:
        row = (await session.exec(select(MeteredUsage))).one()
        assert row.quantity == 900 * 1024
        assert row.settled_until == close.replace(tzinfo=timezone.utc)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cursors,warning",
    [
        ([10], "dropping 300s for archived"),
        ([15], None),
        ([5, 15], None),
        ([None], "missing settlement cursor for archived"),
        ([None, 10], "missing settlement cursor for archived"),
        ([None, 15], None),
    ],
)
async def test_startup_keeps_archived_pv_buckets_immutable_and_logs_unsettled_tail(
    storage_ledger, caplog, cursors, warning
):
    start = datetime(2026, 5, 26, 10)
    close = start + timedelta(minutes=15)
    async with storage_ledger() as session:
        session.add_all(
            [
                make_pv_event(
                    occurred_at=start, event_type=EVENT_TYPE_CREATED, capacity="1Gi"
                ),
                make_pv_event(occurred_at=close, event_type=EVENT_TYPE_DELETED),
                _storage_type(5, "nfs"),
            ]
        )
        for row_id, cursor in enumerate(cursors, start=1):
            row = _storage_row(MeteredUsageArchive, start, cursor or 5)
            row.id = row_id
            if cursor is None:
                row.settled_until = None
            session.add(row)
        await session.commit()

    collector = StorageUsageCollector()
    await collector._reconcile_open_volumes()
    assert collector._closed_windows == {}

    messages = [
        record.message for record in caplog.records if "archived" in record.message
    ]
    if warning:
        assert len(messages) == 1
        assert warning in messages[0]
    else:
        assert messages == []
    async with storage_ledger() as session:
        assert (await session.exec(select(MeteredUsage))).all() == []
        rows = (
            await session.exec(
                select(MeteredUsageArchive).order_by(MeteredUsageArchive.id)
            )
        ).all()
        assert [row.quantity for row in rows] == [
            (cursor or 5) * 60 * 1024 for cursor in cursors
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location,legacy_cursor,canonical_cursor,expected_canonical_quantity,warning",
    [
        ("hot", 10, None, 5, None),
        ("hot", 15, None, 0, None),
        ("hot", 10, 5, 10, None),
        ("hot", 10, 12, 5, None),
        ("sealed", 10, None, 0, "dropping 300s for sealed"),
        ("cold", 10, None, 0, "dropping 300s for archived"),
        ("cold", 15, None, 0, None),
        ("sealed", 10, 5, 10, None),
        ("cold", 10, 5, 10, None),
        ("hot", None, None, 0, "missing settlement cursor"),
        ("cold", None, None, 0, "missing settlement cursor"),
        ("hot", None, 10, 10, "missing settlement cursor"),
        ("cold", None, 15, 15, None),
    ],
)
async def test_startup_replay_clamps_legacy_storage_sku_without_rewriting_history(
    storage_ledger,
    caplog,
    location,
    legacy_cursor,
    canonical_cursor,
    expected_canonical_quantity,
    warning,
):
    start = datetime(2026, 5, 26, 10)
    close = start + timedelta(minutes=15)
    table = MeteredUsageArchive if location == "cold" else MeteredUsage
    legacy_quantity = legacy_cursor or 10
    if legacy_cursor and canonical_cursor and canonical_cursor < legacy_cursor:
        legacy_quantity -= canonical_cursor
    legacy = _storage_row(table, start, legacy_quantity)
    legacy.sku = "ssd"
    legacy.settled_until = (
        start + timedelta(minutes=legacy_cursor) if legacy_cursor else None
    )
    if location in {"sealed", "cold"}:
        legacy.sealed_at = close + timedelta(hours=1)
    async with storage_ledger() as session:
        session.add_all(
            [
                make_pv_event(
                    occurred_at=start, event_type=EVENT_TYPE_CREATED, capacity="1Gi"
                ),
                make_pv_event(occurred_at=close, event_type=EVENT_TYPE_DELETED),
                _storage_type(5, "nfs"),
                legacy,
            ]
        )
        if canonical_cursor:
            canonical = _storage_row(MeteredUsage, start, canonical_cursor)
            if legacy_cursor and canonical_cursor > legacy_cursor:
                canonical.quantity -= legacy_cursor * 60 * 1024
            session.add(canonical)
        await session.commit()

    collector = StorageUsageCollector()
    await collector._reconcile_open_volumes()
    assert collector._closed_windows == {}

    warnings = [
        record.message for record in caplog.records if record.levelname == "WARNING"
    ]
    if warning:
        assert len(warnings) == 1
        assert warning in warnings[0]
    else:
        assert warnings == []

    # A fresh collector must not change the recovered quantity on a replay.
    await StorageUsageCollector()._reconcile_open_volumes()
    async with storage_ledger() as session:
        old = (await session.exec(select(table).where(table.sku == "ssd"))).one()
        assert old.quantity == legacy_quantity * 60 * 1024
        assert old.settled_until == (
            (start + timedelta(minutes=legacy_cursor)).replace(tzinfo=timezone.utc)
            if legacy_cursor
            else None
        )
        rows = (
            await session.exec(
                select(MeteredUsage).where(MeteredUsage.sku == "volume--nfs--ssd")
            )
        ).all()
        if expected_canonical_quantity:
            assert len(rows) == 1
            assert rows[0].quantity == expected_canonical_quantity * 60 * 1024
            if warning is None:
                assert rows[0].settled_until == close.replace(tzinfo=timezone.utc)
        else:
            assert rows == []


@pytest.mark.asyncio
async def test_finalized_legacy_sku_does_not_block_a_later_pv_window(storage_ledger):
    bucket = datetime(2026, 5, 26, 10)
    start = bucket + timedelta(minutes=10)
    close = start + timedelta(minutes=5)
    old = _storage_row(MeteredUsageArchive, bucket, 10)
    old.sku = "ssd"
    async with storage_ledger() as session:
        session.add_all(
            [
                make_pv_event(
                    occurred_at=start, event_type=EVENT_TYPE_CREATED, capacity="1Gi"
                ),
                make_pv_event(occurred_at=close, event_type=EVENT_TYPE_DELETED),
                _storage_type(5, "nfs"),
                old,
            ]
        )
        await session.commit()

    await StorageUsageCollector()._reconcile_open_volumes()
    async with storage_ledger() as session:
        row = (await session.exec(select(MeteredUsage))).one()
        assert row.sku == "volume--nfs--ssd"
        assert row.quantity == 300 * 1024


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "legacy_cursor,canonical_cursor,warning",
    [
        (10, 5, "dropping 300s for archived"),
        (15, 5, None),
        (None, 15, None),
    ],
)
async def test_startup_uses_furthest_cursor_across_archived_pv_sku_formats(
    storage_ledger, caplog, legacy_cursor, canonical_cursor, warning
):
    start = datetime(2026, 5, 26, 10)
    close = start + timedelta(minutes=15)
    legacy = _storage_row(MeteredUsageArchive, start, legacy_cursor or 5)
    legacy.sku = "ssd"
    if legacy_cursor is None:
        legacy.settled_until = None
    canonical = _storage_row(MeteredUsageArchive, start, canonical_cursor)
    canonical.id = 2
    async with storage_ledger() as session:
        session.add_all(
            [
                make_pv_event(
                    occurred_at=start, event_type=EVENT_TYPE_CREATED, capacity="1Gi"
                ),
                make_pv_event(occurred_at=close, event_type=EVENT_TYPE_DELETED),
                _storage_type(5, "nfs"),
                legacy,
                canonical,
            ]
        )
        await session.commit()

    await StorageUsageCollector()._reconcile_open_volumes()
    messages = [
        record.message for record in caplog.records if "archived" in record.message
    ]
    assert len(messages) == int(warning is not None)
    if warning:
        assert warning in messages[0]
    async with storage_ledger() as session:
        assert (await session.exec(select(MeteredUsage))).all() == []
        rows = (await session.exec(select(MeteredUsageArchive))).all()
        assert {row.sku: row.quantity for row in rows} == {
            "ssd": (legacy_cursor or 5) * 60 * 1024,
            "volume--nfs--ssd": canonical_cursor * 60 * 1024,
        }


@pytest.mark.asyncio
async def test_legacy_pv_replay_cursor_matches_usage_key(storage_ledger):
    start = datetime(2026, 5, 26, 10)
    close = start + timedelta(minutes=15)
    other_resource = _storage_row(MeteredUsageArchive, start, 15)
    other_resource.resource_id = 89
    other_multiplier = _storage_row(MeteredUsageArchive, start, 15)
    other_multiplier.id = 2
    other_multiplier.sku_count = 2
    for row in (other_resource, other_multiplier):
        row.sku = "ssd"
    async with storage_ledger() as session:
        session.add_all(
            [
                make_pv_event(
                    occurred_at=start, event_type=EVENT_TYPE_CREATED, capacity="1Gi"
                ),
                make_pv_event(occurred_at=close, event_type=EVENT_TYPE_DELETED),
                _storage_type(5, "nfs"),
                other_resource,
                other_multiplier,
            ]
        )
        await session.commit()
    await StorageUsageCollector()._reconcile_open_volumes()

    async with storage_ledger() as session:
        row = (await session.exec(select(MeteredUsage))).one()
        assert row.sku == "volume--nfs--ssd"
        assert row.quantity == 900 * 1024


@pytest.mark.asyncio
@pytest.mark.parametrize("canonical", [False, True])
async def test_fully_settled_hot_pv_bucket_does_not_require_archive_lookup(canonical):
    start = datetime(2026, 5, 26, 10)
    close = start + timedelta(minutes=15)
    vol = _open_volume_from_event(
        make_pv_event(occurred_at=start, event_type=EVENT_TYPE_CREATED, capacity="1Gi")
    )
    row = _storage_row(MeteredUsage, start, 15) if canonical else None
    session = AsyncMock()
    session.exec.return_value = [("ssd", close, None)]
    assert (
        await sc._replay_bucket_seconds(
            session, vol, "volume--nfs--ssd", row, start, start, close
        )
        == 0
    )
    assert session.exec.await_count == (0 if canonical else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("outside_window", [False, True])
async def test_startup_ignores_non_evidence_of_historical_storage_sku(
    storage_ledger, outside_window
):
    start = datetime(2026, 5, 26, 10)
    close = start + timedelta(minutes=15)
    historical = _storage_row(MeteredUsageArchive, start, 10, category="s3")
    if outside_window:
        historical.bucket_start = start - timedelta(hours=1)
    else:
        historical.quantity = 0
    async with storage_ledger() as session:
        session.add_all(
            [
                make_pv_event(
                    occurred_at=start, event_type=EVENT_TYPE_CREATED, capacity="1Gi"
                ),
                make_pv_event(occurred_at=close, event_type=EVENT_TYPE_DELETED),
                _storage_type(5, "nfs"),
                historical,
            ]
        )
        await session.commit()

    collector = StorageUsageCollector()
    await collector._reconcile_open_volumes()
    assert collector._closed_windows == {}
    async with storage_ledger() as session:
        row = (await session.exec(select(MeteredUsage))).one()
        assert row.sku == "volume--nfs--ssd"
        assert row.quantity == 900 * 1024


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_sku", [False, True])
async def test_active_pv_startup_resumes_from_its_own_sku_in_hot_and_cold_tables(
    storage_ledger,
    legacy_sku,
):
    start = datetime(2026, 5, 26, 9)
    current = start + timedelta(hours=1)
    opening = ResourceEventArchive(
        **make_pv_event(
            occurred_at=start, event_type=EVENT_TYPE_CREATED, capacity="1Gi"
        ).model_dump(exclude={"id"}),
        id=1,
    )
    archived = _storage_row(MeteredUsageArchive, start, 60)
    if legacy_sku:
        archived.sku = "ssd"
    async with storage_ledger() as session:
        session.add_all(
            [
                opening,
                _storage_type(5, "nfs"),
                archived,
                _storage_row(MeteredUsage, current, 10, category="s3"),
            ]
        )
        await session.commit()

    collector = StorageUsageCollector()
    await collector._reconcile_open_volumes()
    await collector._tick_once()

    async with storage_ledger() as session:
        rows = (await session.exec(select(MeteredUsage))).all()
        nfs = [row for row in rows if row.sku == "volume--nfs--ssd"]
        assert [(row.bucket_start, row.quantity) for row in nfs] == [
            (current.replace(tzinfo=timezone.utc), 25 * 60 * 1024)
        ]
        old = (await session.exec(select(MeteredUsageArchive))).one()
        assert old.quantity == 3600 * 1024
