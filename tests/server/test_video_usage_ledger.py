"""Async video job ledger state machine and at-most-once metering guarantees."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import IntegrityError

from gpustack.schemas.model_usage import OperationEnum
from gpustack.schemas.videos import (
    VIDEO_JOB_STATUS_CANCELLED,
    VIDEO_JOB_STATUS_DELIVERED,
    VIDEO_JOB_STATUS_EXPIRED,
    VIDEO_JOB_STATUS_FAILED,
    VIDEO_JOB_STATUS_METERED,
    VIDEO_JOB_STATUS_PENDING,
    VideoUsageJob,
)
from gpustack.server import metrics_collector


class _FakeLedgerSession:
    """In-memory stand-in for ``video_usage_jobs`` DB operations."""

    def __init__(self, store: dict):
        self.store = store
        self._pending_add = []
        self.deleted_cutoffs = []

    def add(self, obj: VideoUsageJob):
        self._pending_add.append(obj)

    async def commit(self):
        for obj in self._pending_add:
            if obj.job_key in self.store:
                raise IntegrityError("duplicate job_key", {}, Exception("unique"))
            now = datetime.now(timezone.utc)
            obj.created_at = obj.created_at or now
            obj.updated_at = obj.updated_at or now
            self.store[obj.job_key] = obj
        self._pending_add.clear()

    async def rollback(self):
        self._pending_add.clear()

    async def exec(self, statement):
        sql = str(statement)
        params = statement.compile().params
        if sql.startswith("DELETE FROM video_usage_jobs"):
            terminal_cutoff = params.get("updated_at_1")
            pending_cutoff = params.get("created_at_1")
            self.deleted_cutoffs.append((terminal_cutoff, pending_cutoff))
            active_statuses = (VIDEO_JOB_STATUS_PENDING, VIDEO_JOB_STATUS_DELIVERED)
            to_delete = [
                k
                for k, v in self.store.items()
                if (
                    v.status not in active_statuses
                    and v.updated_at
                    and terminal_cutoff
                    and v.updated_at < terminal_cutoff
                )
                or (
                    v.status in active_statuses
                    and v.created_at
                    and pending_cutoff
                    and v.created_at < pending_cutoff
                )
            ]
            for k in to_delete:
                del self.store[k]
            return SimpleNamespace(rowcount=len(to_delete))

        if sql.startswith("UPDATE video_usage_jobs"):
            job_key = params.get("job_key_1")
            expected_status = params.get("status_1")
            new_status = params.get("status")
            row = self.store.get(job_key)
            if isinstance(expected_status, (list, tuple, set)):
                matched = row is not None and row.status in expected_status
            else:
                matched = row is not None and row.status == expected_status
            if matched:
                row.status = new_status
                row.updated_at = params.get("updated_at")
                return SimpleNamespace(rowcount=1)
            return SimpleNamespace(rowcount=0)

        if sql.startswith("SELECT"):
            job_key = params.get("job_key_1")
            row = self.store.get(job_key)
            result = MagicMock()
            result.scalars.return_value.first.return_value = row
            return result

        raise AssertionError(f"Unexpected statement: {sql}")


@pytest.fixture
def ledger_store(monkeypatch):
    store = {}

    @asynccontextmanager
    async def _fake_session():
        yield _FakeLedgerSession(store)

    monkeypatch.setattr(metrics_collector, "async_session", _fake_session)
    metrics_collector.gateway_details_buffer.clear()
    metrics_collector.gateway_details_by_id.clear()
    yield store
    metrics_collector.gateway_details_buffer.clear()
    metrics_collector.gateway_details_by_id.clear()


def _metric(**kwargs):
    base = dict(
        model="minimax-h3",
        model_id=7,
        model_route_id=21,
        user_id=2,
        access_key="ak-creator",
        organization_id="10",
        video_job_id="21:inst-9:vid_1",
        video_origin_job_id="vid_1",
        model_instance_id=9,
        started_at=1700000000000,
        completed_at=1700000015000,
    )
    base.update(kwargs)
    return metrics_collector.ModelUsageMetrics(**base)


@pytest.mark.asyncio
async def test_created_then_reconciled_meters_once_under_original_creator(ledger_store):
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="created",
                media_count=2,
                output_duration_ms=10000,
                media_width=768,
                media_height=1344,
            )
        ]
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_PENDING
    assert ledger_store["21:inst-9:vid_1"].requested_duration_ms == 5000
    assert not metrics_collector.gateway_details_buffer

    # Duplicate created event is idempotent.
    await metrics_collector.ingest_gateway_metrics(
        [_metric(video_job_event="created", media_count=2, output_duration_ms=10000)]
    )
    assert not metrics_collector.gateway_details_buffer

    # Server reconciler completes the job with upstream actual duration.
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(
            user_id=99,
            access_key="ak-poller",
            organization_id="999",
            media_count=0,  # response omitted num_outputs -> uses requested_count=2
            output_duration_ms=4080,  # per-clip actual duration from response
            media_width=1280,
            media_height=720,
            completed=True,
            status_code=200,
        ),
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_METERED
    assert len(metrics_collector.gateway_details_buffer) == 1
    detail = metrics_collector.gateway_details_buffer[0]
    assert detail.operation == OperationEnum.VIDEO_GENERATION
    # Original creator wins over poller.
    assert detail.user_id == 2
    assert detail.access_key == "ak-creator"
    assert detail.organization_id == "10"
    assert detail.media_count == 2
    assert detail.output_duration_ms == 8160
    assert (detail.media_width, detail.media_height) == (1280, 720)

    # Repeated reconciliation does not double-count.
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(media_count=2, output_duration_ms=8160, completed=True),
    )
    assert len(metrics_collector.gateway_details_buffer) == 1
    (rollup,) = metrics_collector._rollups_from_details(
        list(metrics_collector.gateway_details_buffer)
    )
    assert rollup.request_count == 1
    assert rollup.media_count == 2
    assert rollup.output_duration_ms == 8160


@pytest.mark.asyncio
async def test_gateway_accepts_supplementary_completed_and_ignores_failed_cancelled(
    ledger_store,
):
    """Plugin supplementary `completed` meters at-most-once while `failed`/`cancelled`
    from plugins remain ignored (owned exclusively by VideoUsageReconciler)."""
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="created",
                media_count=2,
                output_duration_ms=10000,
                media_width=1280,
                media_height=720,
            )
        ]
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_PENDING

    # Plugin-reported failed / cancelled MUST be ignored (DELETE never determines outcome).
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(video_job_event="failed"),
            _metric(video_job_event="cancelled"),
        ]
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_PENDING
    assert len(metrics_collector.gateway_details_buffer) == 0

    # Supplementary plugin `completed` claims pending -> metered before DELETE.
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="completed",
                user_id=99,
                access_key="ak-downloader",
                media_count=2,
                output_duration_ms=10080,
                completed=True,
                status_code=200,
            )
        ]
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_METERED
    assert len(metrics_collector.gateway_details_buffer) == 1
    detail = metrics_collector.gateway_details_buffer[0]
    assert detail.user_id == 2
    assert detail.access_key == "ak-creator"
    assert detail.media_count == 2
    assert detail.output_duration_ms == 10080

    # Subsequent duplicate plugin completed or reconciler completion does not double-meter.
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="completed",
                media_count=2,
                output_duration_ms=10080,
                completed=True,
                status_code=200,
            )
        ]
    )
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(media_count=2, output_duration_ms=10080, completed=True),
    )
    assert len(metrics_collector.gateway_details_buffer) == 1


@pytest.mark.asyncio
async def test_gateway_batch_orders_created_before_completed_and_backfills_expired(
    ledger_store, caplog
):
    """Intra-batch [completed, created] ordering succeeds, and late plugin completed
    transitions expired -> metered cleanly while expiry emits warning + counter."""
    metrics_collector.reset_expired_video_jobs_count()

    # Rapid batch containing completed before created still meters once.
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_id="21:inst-9:vid_fast",
                video_job_event="completed",
                media_count=0,
                output_duration_ms=None,
                completed=True,
                status_code=200,
            ),
            _metric(
                video_job_id="21:inst-9:vid_fast",
                video_job_event="created",
                media_count=1,
                output_duration_ms=5000,
            ),
        ]
    )
    assert ledger_store["21:inst-9:vid_fast"].status == VIDEO_JOB_STATUS_METERED
    assert len(metrics_collector.gateway_details_buffer) == 1
    assert metrics_collector.gateway_details_buffer[0].output_duration_ms == 5000

    # Create a second job, expire it with warning log + counter, then late-complete via plugin.
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_id="21:inst-9:vid_late",
                video_job_event="created",
                media_count=1,
                output_duration_ms=6000,
            )
        ]
    )
    with caplog.at_level("WARNING", logger="gpustack.server.metrics_collector"):
        expired = await metrics_collector.reconcile_video_job_expiry(
            "21:inst-9:vid_late", reason="not_found_confirmed"
        )
    assert expired is True
    assert ledger_store["21:inst-9:vid_late"].status == VIDEO_JOB_STATUS_EXPIRED
    assert metrics_collector.get_expired_video_jobs_count() == 1
    assert any("vid_late" in rec.message for rec in caplog.records)

    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_id="21:inst-9:vid_late",
                video_job_event="completed",
                media_count=0,
                output_duration_ms=None,
                completed=True,
                status_code=200,
            )
        ]
    )
    assert ledger_store["21:inst-9:vid_late"].status == VIDEO_JOB_STATUS_METERED
    assert len(metrics_collector.gateway_details_buffer) == 2
    assert metrics_collector.gateway_details_buffer[1].output_duration_ms == 6000


@pytest.mark.asyncio
async def test_reconciled_completion_without_response_params_falls_back_to_requested(
    ledger_store,
):
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="created",
                media_count=2,
                output_duration_ms=10000,
                media_width=900,
                media_height=600,
            )
        ]
    )
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(media_count=0, output_duration_ms=None, completed=True),
    )
    (detail,) = metrics_collector.gateway_details_buffer
    assert detail.media_count == 2
    assert detail.output_duration_ms == 10000
    assert (detail.media_width, detail.media_height) == (900, 600)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal_status, expected_code",
    [
        (VIDEO_JOB_STATUS_FAILED, 500),
        (VIDEO_JOB_STATUS_CANCELLED, 499),
    ],
)
async def test_failed_and_cancelled_jobs_record_terminal_audit_and_never_meter_output(
    ledger_store, terminal_status, expected_code
):
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="created",
                media_count=1,
                output_duration_ms=8000,
                request_id="req-create-1",
                request_path="/v1/videos",
                attributes={"app": "studio"},
            )
        ]
    )
    await metrics_collector.reconcile_video_job_termination(
        "21:inst-9:vid_1", terminal_status
    )
    assert ledger_store["21:inst-9:vid_1"].status == terminal_status
    assert len(metrics_collector.gateway_details_buffer) == 1
    audit = metrics_collector.gateway_details_buffer[0]
    assert audit.completed is False
    assert audit.status_code == expected_code
    assert audit.media_count == 0
    assert audit.output_duration_ms is None
    assert audit.request_id == "req-create-1"
    assert audit.request_path == "/v1/videos"
    assert audit.attributes == {"app": "studio"}
    # Failed/cancelled rows must NOT increment unknown_duration_requests.
    rollups = metrics_collector._rollups_from_details(
        metrics_collector.gateway_details_buffer
    )
    assert rollups[0].unknown_duration_requests == 0

    # A stray completion after terminal failure/cancel is ignored.
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(media_count=1, output_duration_ms=8000, completed=True),
    )
    assert len(metrics_collector.gateway_details_buffer) == 1


@pytest.mark.asyncio
async def test_completed_without_ledger_row_or_after_purge_never_double_meters(
    ledger_store,
):
    """At-most-once guarantee: completing a job with no pending ledger row
    (e.g. after retention purge) must NOT create a fallback row or double-meter."""
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="created",
                media_count=1,
                output_duration_ms=6000,
                request_id="req-create-purge",
            )
        ]
    )
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(
            media_count=1,
            output_duration_ms=6000,
            media_width=1920,
            media_height=1080,
            completed=True,
        ),
    )
    assert len(metrics_collector.gateway_details_buffer) == 1
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_METERED

    # Simulate retention purge removing the metered ledger row.
    ledger_store.clear()

    # A late completion after purge must NOT meter a second time.
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(
            media_count=1,
            output_duration_ms=6000,
            request_id="req-late-poll",
            completed=True,
        ),
    )
    assert len(metrics_collector.gateway_details_buffer) == 1
    assert "21:inst-9:vid_1" not in ledger_store


@pytest.mark.asyncio
async def test_unknown_duration_rollup_increments_generic_counter(ledger_store):
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="created",
                media_count=1,
                output_duration_ms=None,
                request_id="req-create",
                request_path="/v1/videos",
            )
        ]
    )
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(media_count=1, output_duration_ms=None, completed=True),
    )
    assert len(metrics_collector.gateway_details_buffer) == 1
    detail = metrics_collector.gateway_details_buffer[0]
    assert detail.media_count == 1
    assert detail.output_duration_ms is None
    assert detail.request_id == "req-create"
    rollups = metrics_collector._rollups_from_details(
        metrics_collector.gateway_details_buffer
    )
    assert rollups[0].unknown_duration_requests == 1


@pytest.mark.asyncio
async def test_legacy_plugin_post_videos_without_event_zeros_output(ledger_store):
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event=None,
                video_job_id=None,
                media_count=2,
                output_duration_ms=10000,
                request_path="/v1/videos",
                request_method="POST",
                request_id="req-legacy-post",
                completed=True,
                status_code=200,
            )
        ]
    )
    assert len(metrics_collector.gateway_details_buffer) == 1
    detail = metrics_collector.gateway_details_buffer[0]
    assert detail.media_count == 0
    assert detail.output_duration_ms is None


@pytest.mark.asyncio
async def test_expired_job_records_no_failure_and_can_still_transition_to_metered(
    ledger_store,
):
    """Expiring an unpolled job marks outcome unknown (no 504 error row) and
    still allows a late reconciliation completion to meter cleanly once."""
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="created",
                media_count=1,
                output_duration_ms=4000,
                request_id="req-create-exp",
            )
        ]
    )
    assert await metrics_collector.reconcile_video_job_expiry("21:inst-9:vid_1")
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_EXPIRED
    # Expiry must NOT write a synthetic 504 failure audit row.
    assert len(metrics_collector.gateway_details_buffer) == 0

    # Late completion transitions expired -> metered once.
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(
            media_count=2,
            output_duration_ms=10080,
            request_id="req-late-complete",
            completed=True,
        ),
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_METERED
    assert len(metrics_collector.gateway_details_buffer) == 1
    detail = metrics_collector.gateway_details_buffer[0]
    assert detail.completed is True
    assert detail.media_count == 2
    assert detail.output_duration_ms == 10080
    assert detail.request_id == "req-create-exp"

    # Second completion is still deduplicated.
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(media_count=2, output_duration_ms=10080, completed=True),
    )
    assert len(metrics_collector.gateway_details_buffer) == 1


@pytest.mark.asyncio
async def test_cleanup_expired_video_usage_jobs_removes_old_entries(ledger_store):
    now = datetime.now(timezone.utc)

    old_metered = VideoUsageJob(
        job_key="21:m:old-metered",
        status=VIDEO_JOB_STATUS_METERED,
        model="minimax-h3",
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(days=10),
    )
    mid_pending = VideoUsageJob(
        job_key="21:m:mid-pending",
        status=VIDEO_JOB_STATUS_PENDING,
        model="minimax-h3",
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(days=10),
    )
    stale_orphan_pending = VideoUsageJob(
        job_key="21:m:orphan-pending",
        status=VIDEO_JOB_STATUS_PENDING,
        model="minimax-h3",
        created_at=now - timedelta(days=45),
        updated_at=now - timedelta(days=45),
    )
    fresh_job = VideoUsageJob(
        job_key="21:m:fresh",
        status=VIDEO_JOB_STATUS_PENDING,
        model="minimax-h3",
        created_at=now,
        updated_at=now,
    )
    for job in (old_metered, mid_pending, stale_orphan_pending, fresh_job):
        ledger_store[job.job_key] = job

    deleted = await metrics_collector.cleanup_expired_video_usage_jobs(retention_days=7)
    assert deleted == 2
    assert "21:m:old-metered" not in ledger_store
    assert "21:m:orphan-pending" not in ledger_store
    # A 10-day pending job survives the 7-day terminal purge window.
    assert "21:m:mid-pending" in ledger_store
    assert "21:m:fresh" in ledger_store


@pytest.mark.asyncio
async def test_ingest_isolates_video_ledger_errors_from_regular_metrics(
    ledger_store, monkeypatch
):
    async def failing_process(_item):
        raise RuntimeError("transient ledger db error")

    monkeypatch.setattr(metrics_collector, "process_video_job_event", failing_process)

    regular = metrics_collector.ModelUsageMetrics(
        model="qwen3-4b",
        input_token=12,
        output_token=8,
    )
    failing_video = _metric(video_job_event="created", media_count=1)

    await metrics_collector.ingest_gateway_metrics([failing_video, regular])
    assert len(metrics_collector.gateway_details_buffer) == 1
    assert metrics_collector.gateway_details_buffer[0].model == "qwen3-4b"


@pytest.mark.asyncio
async def test_delivered_event_marks_ledger_without_premature_metering(ledger_store):
    """A ``delivered`` marker from /content records delivery without settling
    immediately so actual quantities from status/reconciler still win."""
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="created",
                media_count=4,
                output_duration_ms=40000,
                request_id="req-create-deliv",
            )
        ]
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_PENDING

    # /content emits delivered (quantity-less): transitions pending -> delivered,
    # does NOT buffer usage yet.
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="delivered",
                media_count=0,
                output_duration_ms=None,
                completed=True,
                request_id="req-content-deliv",
            )
        ]
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_DELIVERED
    assert len(metrics_collector.gateway_details_buffer) == 0

    # Expiry or cancelled termination cannot overwrite a delivered row.
    assert not await metrics_collector.reconcile_video_job_expiry("21:inst-9:vid_1")
    assert (
        await metrics_collector.reconcile_video_job_termination(
            "21:inst-9:vid_1", VIDEO_JOB_STATUS_CANCELLED
        )
        is None
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_DELIVERED

    # Reconciler (or status poll) then supplies actual quantities (2 clips x 6s)
    # and settles delivered -> metered accurately.
    await metrics_collector.reconcile_video_job_completion(
        "21:inst-9:vid_1",
        _metric(media_count=2, output_duration_ms=12000, completed=True),
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_METERED
    assert len(metrics_collector.gateway_details_buffer) == 1
    detail = metrics_collector.gateway_details_buffer[0]
    assert detail.media_count == 2
    assert detail.output_duration_ms == 12000
    assert detail.request_id == "req-create-deliv"

    # A subsequent delivered fallback or duplicate delivered event is a no-op.
    assert (
        await metrics_collector.reconcile_video_job_delivered_fallback(
            "21:inst-9:vid_1"
        )
        is None
    )
    await metrics_collector.ingest_gateway_metrics(
        [_metric(video_job_event="delivered", completed=True)]
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_METERED
    assert len(metrics_collector.gateway_details_buffer) == 1


@pytest.mark.asyncio
async def test_delivered_same_batch_ordering_and_expired_recovery(ledger_store):
    """Within one batch, created -> delivered -> completed runs in lifecycle order;
    an expired row receiving delivered recovers to delivered and settles once."""
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="completed",
                media_count=2,
                output_duration_ms=12000,
                completed=True,
                request_id="req-status",
            ),
            _metric(
                video_job_event="delivered",
                completed=True,
                request_id="req-content",
            ),
            _metric(
                video_job_event="created",
                media_count=4,
                output_duration_ms=40000,
                request_id="req-create",
            ),
        ]
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_METERED
    assert len(metrics_collector.gateway_details_buffer) == 1
    assert metrics_collector.gateway_details_buffer[0].media_count == 2
    assert metrics_collector.gateway_details_buffer[0].output_duration_ms == 12000

    # Expired row transitions expired -> delivered, then fallback settles once.
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_id="21:inst-9:vid_2",
                video_origin_job_id="vid_2",
                video_job_event="created",
                media_count=3,
                output_duration_ms=15000,
                request_id="req-create-2",
            )
        ]
    )
    assert await metrics_collector.reconcile_video_job_expiry("21:inst-9:vid_2")
    assert ledger_store["21:inst-9:vid_2"].status == VIDEO_JOB_STATUS_EXPIRED

    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_id="21:inst-9:vid_2",
                video_origin_job_id="vid_2",
                video_job_event="delivered",
                completed=True,
            )
        ]
    )
    assert ledger_store["21:inst-9:vid_2"].status == VIDEO_JOB_STATUS_DELIVERED

    settled = await metrics_collector.reconcile_video_job_delivered_fallback(
        "21:inst-9:vid_2", reason="delivered_not_found"
    )
    assert settled is not None
    assert settled.media_count == 3
    assert settled.output_duration_ms == 15000
    assert ledger_store["21:inst-9:vid_2"].status == VIDEO_JOB_STATUS_METERED


@pytest.mark.asyncio
async def test_delivered_fallback_never_meters_unconfirmed_pending_row(ledger_store):
    await metrics_collector.ingest_gateway_metrics(
        [
            _metric(
                video_job_event="created",
                media_count=2,
                output_duration_ms=10000,
                request_id="req-pending-only",
            )
        ]
    )
    assert (
        await metrics_collector.reconcile_video_job_delivered_fallback(
            "21:inst-9:vid_1"
        )
        is None
    )
    assert ledger_store["21:inst-9:vid_1"].status == VIDEO_JOB_STATUS_PENDING
    assert len(metrics_collector.gateway_details_buffer) == 0


@pytest.mark.asyncio
async def test_cleanup_preserves_delivered_rows_like_pending(ledger_store):
    now = datetime.now(timezone.utc)
    mid_delivered = VideoUsageJob(
        job_key="21:m:mid-delivered",
        status=VIDEO_JOB_STATUS_DELIVERED,
        model="minimax-h3",
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(days=10),
    )
    ledger_store[mid_delivered.job_key] = mid_delivered
    deleted = await metrics_collector.cleanup_expired_video_usage_jobs(retention_days=7)
    assert deleted == 0
    assert "21:m:mid-delivered" in ledger_store
