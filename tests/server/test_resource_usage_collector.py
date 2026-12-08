"""Tests for ``ResourceUsageCollector`` — window extraction, event dispatch
state machine, and the ``settled_until`` idempotency clamp.

The DB-touching upsert path (``_upsert_day``) is patched out; the math it
depends on is covered by ``_clamped_seconds`` (pure) here and by the splitter
tests in ``tests/utils/test_resource_usage.py``.
"""

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.server.resource_usage_collector as rc
from gpustack.schemas.resource_events import (
    EVENT_TYPE_CREATED,
    EVENT_TYPE_DELETED,
    EVENT_TYPE_PHASE_LEFT_METERED,
    EVENT_TYPE_PHASE_TO_METERED,
    RESOURCE_TYPE_GPU_INSTANCE,
    ResourceEvent,
    ResourceEventArchive,
)
from gpustack.server.resource_usage_collector import (
    ResourceUsageCollector,
    _clamped_seconds,
    _open_window_from_event,
)


@pytest.fixture(autouse=True)
def no_durable_pending(monkeypatch, request):
    """These tests exercise the in-memory collector without durable close rows."""
    if "durable_pending" not in request.fixturenames:
        monkeypatch.setattr(
            ResourceUsageCollector,
            "_drain_pending_locked",
            AsyncMock(return_value=set()),
        )


def make_event(
    *,
    occurred_at: datetime,
    event_type: str,
    resource_id: int = 1,
    resource_type: str = RESOURCE_TYPE_GPU_INSTANCE,
    resource_name: str = "gpu-instance-1",
    phase: str = "Ready",
    spec_snapshot: dict | None = None,
) -> ResourceEvent:
    snap = spec_snapshot or {
        "name": resource_name,
        "display_name": "GPU 1",
        # Device descriptor blob (JSON string) carrying per-card VRAM.
        "description": '{"spec": {"product": "NVIDIA-H100", "memory": "80Gi"}}',
        "spec": {
            "type_": "gpustack-nvidia-h100-c9bjn",
            "resources": {"cpu": "8", "ram": "125Gi", "accelerator": "2"},
            "volume": {"ephemeral": {"capacity": "500Gi"}},
        },
    }
    return ResourceEvent(
        occurred_at=occurred_at,
        owner_principal_id=42,
        owner_name="acme-org",
        creator_id=7,
        creator_name="bob",
        cluster_id=1,
        cluster_name="default",
        resource_type=resource_type,
        resource_id=resource_id,
        resource_name=resource_name,
        event_type=event_type,
        phase=phase,
        spec_snapshot=snap,
    )


# ---------------------------------------------------------------------------
# Window extraction
# ---------------------------------------------------------------------------


def test_open_window_extracts_sku_and_dims():
    evt = make_event(
        occurred_at=datetime(2026, 5, 26, 10, 0, 5),
        event_type=EVENT_TYPE_PHASE_TO_METERED,
    )
    w = _open_window_from_event(evt)
    assert w is not None
    assert w.resource_id == 1
    assert w.resource_type == RESOURCE_TYPE_GPU_INSTANCE
    assert w.gpu_count == 2
    # sku = the spec's ``type`` verbatim (the flavor name).
    assert w.sku == "gpustack-nvidia-h100-c9bjn"
    assert w.dimensions["gpu_type"] == "nvidia-h100"
    assert w.dimensions["memory_mib"] == 125 * 1024
    assert w.dimensions["vram_mib"] == 80 * 1024  # per-card VRAM from description
    assert w.window_start == datetime(2026, 5, 26, 10, 0, 5)
    # owner/creator/cluster name snapshots propagate from the event so the
    # rollup row stays attributable after the principals/cluster are deleted.
    assert w.owner_name == "acme-org"
    assert w.creator_name == "bob"
    assert w.cluster_name == "default"


def test_resolve_sku_count():
    from gpustack.server.resource_usage_collector import _resolve_sku_count

    # GPU: accelerator card count.
    assert _resolve_sku_count(2, 8000, 128000, None, None) == 2
    # CPU: base-flavor unit multiple (2c4g on 1c2g → 2; 3c6g → 3).
    assert _resolve_sku_count(0, 2000, 4096, 1000, 2048) == 2
    assert _resolve_sku_count(0, 3000, 6144, 1000, 2048) == 3
    # CPU: memory fallback when the cpu unit is unknown.
    assert _resolve_sku_count(0, 0, 4096, None, 2048) == 2
    # Unknown unit spec (legacy flavor) → 1.
    assert _resolve_sku_count(0, 2000, 4096, None, None) == 1


def test_open_window_cpu_unit_count():
    # A 2c4g CPU instance on a 1c2g base flavor → 2 units.
    snap = {
        "name": "cpu-1",
        "display_name": "CPU 1",
        "description": '{"spec": {"unitResources": {"cpu": "1000m", "ram": "2Gi"}}}',
        "spec": {
            "type_": "gpustack--generic-1c-2g",
            "resources": {"cpu": "2", "ram": "4Gi"},
        },
    }
    evt = make_event(
        occurred_at=datetime(2026, 5, 26, 10, 0, 5),
        event_type=EVENT_TYPE_PHASE_TO_METERED,
        spec_snapshot=snap,
    )
    w = _open_window_from_event(evt)
    assert w is not None
    assert w.gpu_count == 0
    # The unit multiplier lands on the sku_count column (2c4g / 1c2g = 2).
    assert w.sku_count == 2


def test_open_window_skips_empty_snapshot():
    # A phase_to_metered event whose snapshot carries no resources and no type
    # (empty / NULL snapshot — seed rows or a malformed event) must not mint a
    # bogus "cpu-0vcpu-0g" window that pollutes the breakdown / GPU-Hours.
    evt = make_event(
        occurred_at=datetime(2026, 5, 26, 10, 0, 5),
        event_type=EVENT_TYPE_PHASE_TO_METERED,
        spec_snapshot={"name": "ghost", "spec": {}},
    )
    assert _open_window_from_event(evt) is None


def test_open_window_none_without_resource_id():
    evt = make_event(
        occurred_at=datetime(2026, 5, 26, 10, 0, 5),
        event_type=EVENT_TYPE_PHASE_TO_METERED,
        resource_id=None,
    )
    assert _open_window_from_event(evt) is None


# ---------------------------------------------------------------------------
# settled_until clamp (the v2 idempotency core)
# ---------------------------------------------------------------------------


def test_clamped_seconds_fresh():
    # no prior high-water → full window counts
    assert (
        _clamped_seconds(
            datetime(2026, 5, 26, 10, 0, 0), datetime(2026, 5, 26, 10, 10, 0), None
        )
        == 600
    )


def test_clamped_seconds_partial_overlap():
    # already settled to 10:05 → only 10:05..10:10 counts
    assert (
        _clamped_seconds(
            datetime(2026, 5, 26, 10, 0, 0),
            datetime(2026, 5, 26, 10, 10, 0),
            datetime(2026, 5, 26, 10, 5, 0),
        )
        == 300
    )


def test_clamped_seconds_full_overlap_is_zero():
    # re-processing an already-settled segment adds nothing (replay-safe)
    assert (
        _clamped_seconds(
            datetime(2026, 5, 26, 10, 0, 0),
            datetime(2026, 5, 26, 10, 10, 0),
            datetime(2026, 5, 26, 10, 10, 0),
        )
        == 0
    )


def test_clamped_seconds_gap_window_not_double_counted():
    # window2 [10:20,10:30] with prior settled at 10:10 (window1 close) →
    # the 10:10–10:20 stop gap is excluded, full 600s of window2 counts.
    assert (
        _clamped_seconds(
            datetime(2026, 5, 26, 10, 20, 0),
            datetime(2026, 5, 26, 10, 30, 0),
            datetime(2026, 5, 26, 10, 10, 0),
        )
        == 600
    )


def test_clamped_seconds_subsecond_ticks_sum_to_full_hour():
    # Regression for #5710: a full hour filled by many ticks landing on
    # sub-second boundaries must total exactly 3600, not 3599. Truncating each
    # segment independently drops a fraction per tick; anchoring to bucket_start
    # makes the losses telescope.
    bucket_start = datetime(2026, 5, 26, 11, 0, 0)
    # Tick boundaries within the hour, each carrying microseconds. The first
    # segment starts at the exact hour, the last ends at the exact next hour.
    boundaries = [
        bucket_start,
        datetime(2026, 5, 26, 11, 5, 3, 200000),
        datetime(2026, 5, 26, 11, 10, 3, 500000),
        datetime(2026, 5, 26, 11, 23, 47, 900000),
        datetime(2026, 5, 26, 11, 41, 12, 100000),
        datetime(2026, 5, 26, 11, 55, 3, 700000),
        datetime(2026, 5, 26, 12, 0, 0),
    ]
    total = 0
    prior = None
    for i in range(len(boundaries) - 1):
        total += _clamped_seconds(boundaries[i], boundaries[i + 1], prior)
        prior = boundaries[i + 1]
    assert total == 3600


# ---------------------------------------------------------------------------
# Event dispatch state machine (upsert patched out)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_open_then_close_settles_once():
    c = ResourceUsageCollector()
    with patch.object(c, "_settle_locked", new=AsyncMock()) as settle:
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        assert 1 in c._open  # window opened
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 12, 0, 0),
                event_type=EVENT_TYPE_PHASE_LEFT_METERED,
            )
        )
        assert 1 not in c._open  # window closed
        settle.assert_awaited_once()


@pytest.mark.asyncio
async def test_dispatch_duplicate_close_is_idempotent():
    c = ResourceUsageCollector()
    with patch.object(c, "_settle_locked", new=AsyncMock()) as settle:
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 12, 0, 0),
                event_type=EVENT_TYPE_DELETED,
            )
        )
        # second close has no tracked window → no extra settle
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 12, 0, 1),
                event_type=EVENT_TYPE_PHASE_LEFT_METERED,
            )
        )
        settle.assert_awaited_once()


@pytest.mark.parametrize(
    "close_event_type", [EVENT_TYPE_PHASE_LEFT_METERED, EVENT_TYPE_DELETED]
)
@pytest.mark.asyncio
async def test_failed_close_is_retained_and_a_repeated_close_settles_original_close(
    close_event_type,
):
    c = ResourceUsageCollector()
    opened_at = datetime(2026, 5, 26, 10, 0, 5)
    closed_at = datetime(2026, 5, 26, 12, 0, 0)
    later_close = datetime(2026, 5, 26, 12, 5, 0)
    settle = AsyncMock(side_effect=[RuntimeError("database unavailable"), None])

    with patch.object(c, "_settle_locked", new=settle):
        await c._handle_event(
            make_event(
                occurred_at=opened_at,
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        window = c._open[1]

        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_event(occurred_at=closed_at, event_type=close_event_type)
            )

        assert c._open[1] is window
        assert window.closed_at == closed_at

        await c._handle_event(
            make_event(occurred_at=later_close, event_type=close_event_type)
        )

    assert 1 not in c._open
    assert [args.args[1] for args in settle.await_args_list] == [closed_at, closed_at]


@pytest.mark.asyncio
async def test_repeated_close_failures_do_not_use_the_tick_retry_budget():
    c = ResourceUsageCollector()
    closed_at = datetime(2026, 5, 26, 12, 0, 0)
    settle = AsyncMock(side_effect=RuntimeError("database unavailable"))

    with (
        patch.object(c, "_settle_locked", new=settle),
        patch.object(rc, "_CLOSE_SETTLE_MAX_ATTEMPTS", 3),
        patch.object(rc, "logger") as logger,
    ):
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        window = c._open[1]

        for _ in range(3):
            with pytest.raises(RuntimeError, match="database unavailable"):
                await c._handle_event(
                    make_event(
                        occurred_at=closed_at,
                        event_type=EVENT_TYPE_PHASE_LEFT_METERED,
                    )
                )

    # Only failed ticks count toward the bound, so a burst of repeated close
    # events cannot drop a tail that a later tick would still settle.
    assert c._open[1] is window
    assert window.close_settle_failures == 0
    assert settle.await_count == 3
    logger.error.assert_not_called()


@pytest.mark.asyncio
async def test_repeated_close_with_earlier_timestamp_lowers_close_time():
    c = ResourceUsageCollector()
    later_close = datetime(2026, 5, 26, 12, 5, 0)
    earlier_close = datetime(2026, 5, 26, 12, 0, 0)
    settle = AsyncMock(side_effect=[RuntimeError("database unavailable"), None])

    with patch.object(c, "_settle_locked", new=settle):
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        window = c._open[1]
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_event(
                    occurred_at=later_close,
                    event_type=EVENT_TYPE_PHASE_LEFT_METERED,
                )
            )

        await c._handle_event(
            make_event(
                occurred_at=earlier_close,
                event_type=EVENT_TYPE_PHASE_LEFT_METERED,
            )
        )

    assert window.closed_at == earlier_close
    assert [args.args[1] for args in settle.await_args_list] == [
        later_close,
        earlier_close,
    ]
    assert 1 not in c._open


@pytest.mark.asyncio
async def test_tick_retries_failed_close_only_through_close_time():
    c = ResourceUsageCollector()
    closed_at = datetime(2026, 5, 26, 12, 0, 0)
    now = datetime(2026, 5, 26, 13, 0, 0)
    settle = AsyncMock(side_effect=[RuntimeError("database unavailable"), None])

    with (
        patch.object(c, "_settle_locked", new=settle),
        patch.object(c, "_seal_due", new=AsyncMock()) as seal_due,
        patch.object(rc, "_utc_now", return_value=now),
    ):
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_event(
                    occurred_at=closed_at,
                    event_type=EVENT_TYPE_PHASE_LEFT_METERED,
                )
            )

        await c._tick_once()

    assert 1 not in c._open
    assert [args.args[1] for args in settle.await_args_list] == [closed_at, closed_at]
    seal_due.assert_awaited_once_with(now, [])


@pytest.mark.asyncio
async def test_tick_excludes_failed_close_from_sealing():
    c = ResourceUsageCollector()
    closed_at = datetime(2026, 5, 26, 12, 0, 0)
    now = datetime(2026, 5, 26, 13, 0, 0)
    settle = AsyncMock(side_effect=RuntimeError("database unavailable"))
    lock_held = []

    async def record_lock(*args):
        lock_held.append(c._lock.locked())

    with (
        patch.object(c, "_settle_locked", new=settle),
        patch.object(
            c, "_seal_due", new=AsyncMock(side_effect=record_lock)
        ) as seal_due,
        patch.object(rc, "_utc_now", return_value=now),
    ):
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_event(
                    occurred_at=closed_at,
                    event_type=EVENT_TYPE_PHASE_LEFT_METERED,
                )
            )

        await c._tick_once()

    assert c._open[1].closed_at == closed_at
    seal_due.assert_awaited_once_with(now, [1])
    # Sealing runs under the collector lock, after the pending ids are taken.
    assert lock_held == [True]


@pytest.mark.asyncio
async def test_tick_drops_closed_window_after_bounded_settlement_failures():
    c = ResourceUsageCollector()
    closed_at = datetime(2026, 5, 26, 12, 0, 0)
    settle = AsyncMock(side_effect=RuntimeError("database unavailable"))

    with (
        patch.object(c, "_settle_locked", new=settle),
        patch.object(c, "_seal_due", new=AsyncMock()) as seal_due,
        patch.object(rc, "_CLOSE_SETTLE_MAX_ATTEMPTS", 3),
        patch.object(rc, "logger") as logger,
    ):
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        window = c._open[1]
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_event(occurred_at=closed_at, event_type=EVENT_TYPE_DELETED)
            )

        for expected_failures in (1, 2):
            await c._tick_once()
            assert c._open[1] is window
            assert window.close_settle_failures == expected_failures

        await c._tick_once()

    assert 1 not in c._open
    assert settle.await_count == 4
    logger.error.assert_called_once()
    # The dropped window is sealable in the same tick.
    assert seal_due.await_args_list[-1].args[1] == []


@pytest.mark.asyncio
async def test_open_after_failed_close_settles_tail_before_replacing_window():
    c = ResourceUsageCollector()
    closed_at = datetime(2026, 5, 26, 12, 0, 0)
    reopened_at = datetime(2026, 5, 26, 12, 10, 0)
    settle = AsyncMock(side_effect=[RuntimeError("database unavailable"), None])

    with patch.object(c, "_settle_locked", new=settle):
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        old_window = c._open[1]
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_event(occurred_at=closed_at, event_type=EVENT_TYPE_DELETED)
            )

        await c._handle_event(
            make_event(
                occurred_at=reopened_at,
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )

    assert settle.await_args_list[1].args == (old_window, closed_at)
    assert c._open[1] is not old_window
    assert c._open[1].window_start == reopened_at
    assert c._open[1].closed_at is None


@pytest.mark.asyncio
async def test_tick_settles_open_window_to_now_and_keeps_it():
    c = ResourceUsageCollector()
    now = datetime(2026, 5, 26, 13, 0, 0)

    with (
        patch.object(c, "_settle_locked", new=AsyncMock()) as settle,
        patch.object(c, "_seal_due", new=AsyncMock()),
        patch.object(rc, "_utc_now", return_value=now),
    ):
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        window = c._open[1]
        await c._tick_once()

    settle.assert_awaited_once_with(window, now)
    assert c._open[1] is window


@pytest.mark.asyncio
async def test_dispatch_created_does_not_open_window():
    c = ResourceUsageCollector()
    with patch.object(c, "_settle_locked", new=AsyncMock()):
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 0),
                event_type=EVENT_TYPE_CREATED,
            )
        )
        # only phase_to_metered opens a window; created is recorded by the
        # logger separately and does not by itself start metering here.
        assert c._open == {}


# ---------------------------------------------------------------------------
# Startup reconcile — rebuild open windows from resource_events
# ---------------------------------------------------------------------------

NOW = datetime(2026, 5, 29, 12, 0, 0)


def _ue(**kw):
    base = dict(
        occurred_at=kw.pop("occurred_at"),
        owner_principal_id=5,
        creator_id=3,
        resource_type=RESOURCE_TYPE_GPU_INSTANCE,
        resource_id=1,
        resource_name="g1",
        event_type=kw.pop("event_type"),
        phase=kw.pop("phase", "Ready"),
        spec_snapshot={
            "name": "g1",
            "spec": {
                "type": "gpustack-nvidia-geforce-rtx-5090-d-xpw9t",
                "resources": {"cpu": "2", "ram": "2Gi", "accelerator": "1"},
            },
        },
        created_at=NOW,
        updated_at=NOW,
    )
    base.update(kw)
    return ResourceEvent(**base)


@pytest_asyncio.fixture
async def events_session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(ResourceEvent.__table__.create)
        await conn.run_sync(ResourceEventArchive.__table__.create)
    async with AsyncSession(engine) as s:
        yield s
    await engine.dispose()


@pytest.mark.asyncio
async def test_reconcile_seeds_open_window(events_session):
    # latest event is phase_to_metered with no later close → window open
    events_session.add_all(
        [
            _ue(
                occurred_at=datetime(2026, 5, 29, 10, 0, 0),
                event_type=EVENT_TYPE_CREATED,
                phase=None,
            ),
            _ue(
                occurred_at=datetime(2026, 5, 29, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            ),
        ]
    )
    await events_session.commit()

    c = ResourceUsageCollector()
    with patch.object(rc, "async_session", lambda: _yield(events_session)):
        await c._reconcile_open_windows()
    assert 1 in c._open
    w = c._open[1]
    assert w.gpu_count == 1
    assert w.sku == "gpustack-nvidia-geforce-rtx-5090-d-xpw9t"


@pytest.mark.asyncio
async def test_reconcile_skips_closed_window(events_session):
    # latest event is a close → no open window seeded
    events_session.add_all(
        [
            _ue(
                occurred_at=datetime(2026, 5, 29, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            ),
            _ue(
                occurred_at=datetime(2026, 5, 29, 11, 0, 0),
                event_type=EVENT_TYPE_DELETED,
            ),
        ]
    )
    await events_session.commit()

    c = ResourceUsageCollector()
    with patch.object(rc, "async_session", lambda: _yield(events_session)):
        await c._reconcile_open_windows()
    assert c._open == {}


@pytest.mark.asyncio
async def test_reconcile_remetered_window_is_open(events_session):
    # stop→start within history: the latest event (by id) is a re-meter, so the
    # window must be open again — guards the MAX(id)-per-resource reduction.
    events_session.add_all(
        [
            _ue(
                occurred_at=datetime(2026, 5, 29, 10, 0, 0),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            ),
            _ue(
                occurred_at=datetime(2026, 5, 29, 10, 30, 0),
                event_type=EVENT_TYPE_PHASE_LEFT_METERED,
            ),
            _ue(
                occurred_at=datetime(2026, 5, 29, 11, 0, 0),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            ),
        ]
    )
    await events_session.commit()

    c = ResourceUsageCollector()
    with patch.object(rc, "async_session", lambda: _yield(events_session)):
        await c._reconcile_open_windows()
    assert 1 in c._open
    assert c._open[1].window_start == datetime(2026, 5, 29, 11, 0, 0)


@pytest_asyncio.fixture
async def events_and_metered_session():
    """A session backing both tables — reconcile rebuilds windows from
    ``resource_events`` then seeds ``settled_through`` from ``metered_usage``."""
    from gpustack.schemas.metered_usage import MeteredUsage

    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(ResourceEvent.__table__.create)
        await conn.run_sync(ResourceEventArchive.__table__.create)
        await conn.run_sync(MeteredUsage.__table__.create)
    async with AsyncSession(engine) as s:
        yield s
    await engine.dispose()


@pytest.mark.asyncio
async def test_reconcile_seeds_settled_through_from_high_water_mark(
    events_and_metered_session,
):
    """On restart, a long-running instance resumes from MAX(settled_until)
    instead of re-iterating back to window_start."""
    from gpustack.schemas.metered_usage import (
        METER_INSTANCE_UPTIME,
        MeteredUsage,
    )

    s = events_and_metered_session
    s.add(
        _ue(
            occurred_at=datetime(2026, 5, 29, 10, 0, 5),
            event_type=EVENT_TYPE_PHASE_TO_METERED,
        )
    )
    # Two already-settled hourly buckets; the later high-water mark wins.
    hwm = datetime(2026, 5, 29, 11, 30, 0)
    s.add_all(
        [
            MeteredUsage(
                meter_key=METER_INSTANCE_UPTIME,
                resource_type=RESOURCE_TYPE_GPU_INSTANCE,
                resource_id=1,
                resource_name="g1",
                bucket_start=datetime(2026, 5, 29, 10, 0, 0),
                quantity=3600,
                unit="seconds",
                settled_until=datetime(2026, 5, 29, 11, 0, 0),
            ),
            MeteredUsage(
                meter_key=METER_INSTANCE_UPTIME,
                resource_type=RESOURCE_TYPE_GPU_INSTANCE,
                resource_id=1,
                resource_name="g1",
                bucket_start=datetime(2026, 5, 29, 11, 0, 0),
                quantity=1800,
                unit="seconds",
                settled_until=hwm,
            ),
        ]
    )
    await s.commit()

    c = ResourceUsageCollector()
    # Use a *closing* session CM: if the seeding ever escapes the reconcile's
    # `async with` block again, it would hit a closed session and the resume
    # below would silently regress to None — caught here, not swallowed.
    with patch.object(rc, "async_session", lambda: _closing_yield(s)):
        await c._reconcile_open_windows()

    assert 1 in c._open
    # window_start is the original event time; settled_through skips ahead to
    # the persisted high-water mark so the first settle resumes from there.
    assert c._open[1].window_start == datetime(2026, 5, 29, 10, 0, 5)
    assert c._open[1].settled_through == hwm


@asynccontextmanager
async def _yield(session):
    yield session


@asynccontextmanager
async def _closing_yield(session):
    """Like ``_yield`` but closes the session on exit — mirrors the real
    ``async_session`` so a seed/query that escaped the ``async with`` block
    (using a closed session) is caught by the test, not silently swallowed."""
    try:
        yield session
    finally:
        await session.close()


# ---------------------------------------------------------------------------
# Bucket sealing
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def metered_session():
    from gpustack.schemas.metered_usage import MeteredUsage

    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(MeteredUsage.__table__.create)
    async with AsyncSession(engine) as s:
        yield s
    await engine.dispose()


def _mu_row(bucket_hour: int, resource_id: Optional[int] = 1):
    from gpustack.schemas.metered_usage import (
        METER_INSTANCE_UPTIME,
        MeteredUsage,
    )

    return MeteredUsage(
        meter_key=METER_INSTANCE_UPTIME,
        resource_type=RESOURCE_TYPE_GPU_INSTANCE,
        resource_id=resource_id,
        resource_name=f"g{resource_id}",
        bucket_start=datetime(2026, 6, 1, bucket_hour, 0, 0),
        quantity=3600,
        unit="seconds",
    )


@pytest.mark.asyncio
async def test_seal_due_seals_elapsed_only(metered_session):
    from sqlmodel import select

    from gpustack.schemas.metered_usage import (
        METER_INSTANCE_UPTIME,
        MeteredUsage,
    )

    now = datetime(2026, 6, 1, 12, 30, 0)
    metered_session.add(_mu_row(10))  # ended 11:00 — past +grace
    metered_session.add(_mu_row(12))  # current hour — still open
    await metered_session.commit()

    await MeteredUsage.seal_due(metered_session, METER_INSTANCE_UPTIME, now, 600)

    rows = (
        await metered_session.exec(
            select(MeteredUsage).order_by(MeteredUsage.bucket_start)
        )
    ).all()
    sealed = {r.bucket_start.hour: r.sealed_at is not None for r in rows}
    assert sealed == {10: True, 12: False}


@pytest.mark.asyncio
async def test_seal_due_excludes_resource_with_pending_close(metered_session):
    from sqlmodel import select

    from gpustack.schemas.metered_usage import (
        METER_INSTANCE_UPTIME,
        MeteredUsage,
    )

    now = datetime(2026, 6, 1, 12, 30, 0)
    metered_session.add(_mu_row(10, resource_id=1))
    metered_session.add(_mu_row(10, resource_id=2))
    metered_session.add(_mu_row(10, resource_id=None))
    await metered_session.commit()

    await MeteredUsage.seal_due(
        metered_session,
        METER_INSTANCE_UPTIME,
        now,
        600,
        exclude_resource_ids=[1],
    )

    rows = (
        await metered_session.exec(
            select(MeteredUsage).order_by(MeteredUsage.resource_id)
        )
    ).all()
    sealed = {r.resource_id: r.sealed_at is not None for r in rows}
    assert sealed == {1: False, 2: True, None: True}


@pytest.mark.asyncio
async def test_seal_due_within_grace_stays_open(metered_session):
    from sqlmodel import select

    from gpustack.schemas.metered_usage import (
        METER_INSTANCE_UPTIME,
        MeteredUsage,
    )

    # Hour 11 ended at 12:00; at 12:05 with a 10-min grace it is NOT yet sealable.
    now = datetime(2026, 6, 1, 12, 5, 0)
    metered_session.add(_mu_row(11))
    await metered_session.commit()

    await MeteredUsage.seal_due(metered_session, METER_INSTANCE_UPTIME, now, 600)

    row = (await metered_session.exec(select(MeteredUsage))).first()
    assert row.sealed_at is None


@asynccontextmanager
async def _session_from(engine):
    """A fresh session per settle, closed on exit like the real
    ``async_session``, so an uncommitted transaction is rolled back."""
    async with AsyncSession(engine) as s:
        yield s


@pytest.mark.parametrize(
    "close_event_type", [EVENT_TYPE_PHASE_LEFT_METERED, EVENT_TYPE_DELETED]
)
@pytest.mark.asyncio
async def test_close_tail_is_billed_once_after_failed_settlement(close_event_type):
    from sqlmodel import select

    from gpustack.schemas.metered_usage import MeteredUsage
    from gpustack.schemas.resource_events import PendingResourceSettlement

    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(MeteredUsage.__table__.create)
        await conn.run_sync(PendingResourceSettlement.__table__.create)

    c = ResourceUsageCollector()
    real_upsert = c._upsert_bucket
    calls = {"n": 0}

    async def upsert_failing_on_close(*args, **kwargs):
        calls["n"] += 1
        await real_upsert(*args, **kwargs)
        if calls["n"] in (2, 3):
            raise RuntimeError("database unavailable")

    opened = datetime(2026, 5, 26, 10, 0, 0)
    closed = datetime(2026, 5, 26, 10, 15, 0)
    try:
        with (
            patch.object(rc, "async_session", lambda: _session_from(engine)),
            patch.object(c, "_upsert_bucket", new=upsert_failing_on_close),
            patch.object(rc.envs, "METERED_USAGE_SEAL_GRACE_SECONDS", 900),
        ):
            await c._handle_event(
                make_event(occurred_at=opened, event_type=EVENT_TYPE_PHASE_TO_METERED)
            )
            with patch.object(
                rc, "_utc_now", return_value=datetime(2026, 5, 26, 10, 10, 0)
            ):
                await c._tick_once()
            with pytest.raises(RuntimeError, match="database unavailable"):
                await c._handle_event(
                    make_event(occurred_at=closed, event_type=close_event_type)
                )
            # The first retry is past the bucket's seal cutoff and still fails.
            with patch.object(
                rc, "_utc_now", return_value=datetime(2026, 5, 26, 11, 16, 0)
            ):
                await c._tick_once()
            # A later retry bills only up to the close time, then seals the bucket.
            with patch.object(
                rc, "_utc_now", return_value=datetime(2026, 5, 26, 11, 20, 0)
            ):
                await c._tick_once()
            # A repeated close after recovery adds nothing.
            await c._handle_event(
                make_event(occurred_at=closed, event_type=close_event_type)
            )

        async with AsyncSession(engine) as s:
            rows = (await s.exec(select(MeteredUsage))).all()
        assert sum(r.quantity for r in rows) == 900
        assert max(rc._naive_utc(r.settled_until) for r in rows) == closed
        assert all(r.sealed_at is not None for r in rows)
        assert 1 not in c._open
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_open_installs_new_window_when_pending_tail_settle_fails():
    c = ResourceUsageCollector()
    closed_at = datetime(2026, 5, 26, 12, 0, 0)
    reopened_at = datetime(2026, 5, 26, 12, 10, 0)
    settle = AsyncMock(
        side_effect=[
            RuntimeError("database unavailable"),
            RuntimeError("database still unavailable"),
        ]
    )

    with (
        patch.object(c, "_settle_locked", new=settle),
        patch.object(rc, "logger") as logger,
    ):
        await c._handle_event(
            make_event(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
            )
        )
        old_window = c._open[1]
        with pytest.raises(RuntimeError, match="database unavailable"):
            await c._handle_event(
                make_event(occurred_at=closed_at, event_type=EVENT_TYPE_DELETED)
            )
        await c._handle_event(
            make_event(occurred_at=reopened_at, event_type=EVENT_TYPE_PHASE_TO_METERED)
        )

    assert settle.await_args_list[1].args == (old_window, closed_at)
    assert c._open[1] is not old_window
    assert c._open[1].window_start == reopened_at
    logger.exception.assert_called_once()


@pytest_asyncio.fixture
async def durable_pending(monkeypatch):
    from gpustack.schemas.gpu_instance_types import GPUInstanceType
    from gpustack.schemas.metered_usage import MeteredUsage, MeteredUsageArchive
    from gpustack.schemas.resource_events import PendingResourceSettlement

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            for model in (
                GPUInstanceType,
                MeteredUsage,
                MeteredUsageArchive,
                PendingResourceSettlement,
            ):
                await conn.run_sync(model.__table__.create)
        monkeypatch.setattr(rc, "async_session", lambda: _session_from(engine))
        yield engine
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("save_snapshot", [False, True])
@pytest.mark.parametrize("known_nonbillable", [False, True])
async def test_pending_instance_close_acknowledges_only_known_nonbillable(
    durable_pending, save_snapshot, known_nonbillable
):
    from pydantic import TypeAdapter
    from sqlmodel import select

    from gpustack.schemas.gpu_instance_types import GPUInstanceType, GPUInstanceTypeSpec
    from gpustack.schemas.metered_usage import METER_INSTANCE_UPTIME, MeteredUsage
    from gpustack.schemas.resource_events import PendingResourceSettlement

    collector = ResourceUsageCollector()
    catalog = GPUInstanceType(
        cluster_id=1,
        name="test-accelerated",
        spec=GPUInstanceTypeSpec(acceleratable=True),
    )
    catalog.snapshot = catalog.compute_snapshot()
    old_open = make_event(
        occurred_at=datetime(2026, 5, 26, 10, 0),
        event_type=EVENT_TYPE_PHASE_TO_METERED,
        spec_snapshot={
            "type_snapshot": catalog.snapshot,
            "spec": {
                "type_": catalog.name,
                "resources": (
                    {"accelerator": "0", "cpu": "8", "ram": "32Gi"}
                    if known_nonbillable
                    else {
                        "accelerator": "1",
                        "accelerator_partitioned_profile": "1g.10gb",
                    }
                ),
            },
        },
    )
    old_open.id = 1
    newer_open = make_event(
        occurred_at=datetime(2026, 5, 26, 10, 20),
        event_type=EVENT_TYPE_PHASE_TO_METERED,
    )
    newer_open.id = 3
    async with AsyncSession(durable_pending) as session:
        session.add(catalog)
        await session.flush()
        snapshot = (
            await collector.snapshot_for_close(session, old_open)
            if save_snapshot
            else None
        )
        if snapshot is not None:
            window = TypeAdapter(rc._OpenWindow).validate_python(snapshot)
            assert bool(window.nonbillable_reason) is known_nonbillable
        session.add_all(
            [
                PendingResourceSettlement(
                    close_event_id=2,
                    meter_key=METER_INSTANCE_UPTIME,
                    resource_id=1,
                    ended_at=datetime(2026, 5, 26, 10, 15),
                    open_event_snapshot=old_open.model_dump(mode="json"),
                    window_snapshot=snapshot,
                ),
                PendingResourceSettlement(
                    close_event_id=4,
                    meter_key=METER_INSTANCE_UPTIME,
                    resource_id=1,
                    ended_at=datetime(2026, 5, 26, 10, 35),
                    open_event_snapshot=newer_open.model_dump(mode="json"),
                ),
            ]
        )
        await session.commit()

    async with collector._lock:
        blocked = await collector._drain_pending_locked()
    async with AsyncSession(durable_pending) as session:
        rows = (await session.exec(select(MeteredUsage))).all()
        remaining = (await session.exec(select(PendingResourceSettlement))).all()
    if known_nonbillable:
        assert blocked == set()
        assert remaining == []
        assert len(rows) == 1
        assert rows[0].quantity == 900
        assert rc._naive_utc(rows[0].settled_until) == datetime(2026, 5, 26, 10, 35)
    else:
        assert blocked == {1}
        assert {row.close_event_id for row in remaining} == {2, 4}
        assert rows == []
