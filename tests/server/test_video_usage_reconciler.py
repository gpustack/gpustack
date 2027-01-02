import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import select as sa_select
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.model_provider import (
    BedrockConfig,
    ClaudeConfig,
    ModelProviderTypeEnum,
    OpenAIConfig,
    QwenConfig,
)
from gpustack.schemas.videos import (
    VIDEO_JOB_STATUS_DELIVERED,
    VIDEO_JOB_STATUS_EXPIRED,
    VIDEO_JOB_STATUS_FAILED,
    VIDEO_JOB_STATUS_METERED,
    VIDEO_JOB_STATUS_PENDING,
    VideoUsageJob,
)
from gpustack.server import metrics_collector, video_usage_reconciler
from gpustack.server.video_usage_reconciler import (
    VideoUsageReconciler,
    _parse_upstream_timestamp_ms,
    build_provider_video_poll_target,
    parse_upstream_video_status,
)
from gpustack.utils.url_security import URLSecurityError


def _job(**overrides) -> VideoUsageJob:
    now = datetime.now(timezone.utc)
    job_key = overrides.get("job_key", "21:inst-9:vid_abc")
    defaults = dict(
        job_key=job_key,
        origin_job_id="vid_abc",
        status=VIDEO_JOB_STATUS_PENDING,
        model="wan2.2",
        model_id=5,
        model_instance_id=9,
        model_route_id=21,
        user_id=7,
        access_key="ak-creator",
        organization_id="10",
        request_id=f"req-{job_key}",
        request_path="/v1/videos",
        tags={"app": "studio"},
        requested_count=1,
        requested_duration_ms=5000,
        requested_width=1280,
        requested_height=720,
        started_at=1700000000000,
        created_at=now - timedelta(minutes=10),
        updated_at=now - timedelta(minutes=10),
    )
    defaults.update(overrides)
    return VideoUsageJob(**defaults)


@asynccontextmanager
async def _in_memory_db(monkeypatch):
    # Use a temporary file-backed SQLite database with NullPool so concurrent
    # sessions from ``asyncio.gather(reconcile_instances_once(),
    # reconcile_providers_once())`` use independent connections rather than
    # sharing a single StaticPool connection.
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "video_reconciler.db"
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{db_path}",
            poolclass=NullPool,
        )
        async with engine.begin() as conn:
            await conn.run_sync(VideoUsageJob.__table__.create)

        session_factory = sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )

        @asynccontextmanager
        async def real_db_session():
            async with session_factory() as session:
                yield session

        monkeypatch.setattr(video_usage_reconciler, "async_session", real_db_session)
        monkeypatch.setattr(metrics_collector, "async_session", real_db_session)
        metrics_collector.gateway_details_buffer.clear()
        metrics_collector.gateway_details_by_id.clear()
        metrics_collector.reset_expired_video_jobs_count()
        try:
            yield session_factory
        finally:
            await engine.dispose()
            metrics_collector.gateway_details_buffer.clear()
            metrics_collector.gateway_details_by_id.clear()


def _stub_instances(monkeypatch):
    monkeypatch.setattr(
        VideoUsageReconciler,
        "_load_instances_and_workers",
        staticmethod(
            lambda _s, ids: _async_return(
                {
                    iid: (
                        SimpleNamespace(id=iid, model_id=5, worker_id=3),
                        SimpleNamespace(
                            id=3, ip="10.0.0.2", port=10150, deleted_at=None
                        ),
                    )
                    for iid in ids
                }
            )
        ),
    )


def test_parse_upstream_video_status_handles_completed_and_timestamp():
    job = _job()
    status, metric, completed_at_ms = parse_upstream_video_status(
        {
            "id": "vid_abc",
            "status": "completed",
            "seconds": 6,
            "size": "1920x1080",
            "completed_at": 1700000123,
            "data": [{"url": "https://example.com/v1.mp4"}],
        },
        job,
    )
    assert status == "completed"
    assert completed_at_ms == 1700000123000
    assert metric is not None
    assert metric.media_count == 1
    assert metric.output_duration_ms == 6000
    assert (metric.media_width, metric.media_height) == (1920, 1080)
    assert metric.completed_at == 1700000123000
    assert metric.upstream_response_id == "vid_abc"


def test_parse_upstream_timestamp_ms_rejects_non_finite_and_out_of_range():
    """Non-finite floats and out-of-range integers return None instead of raising."""
    for bad in (
        float("inf"),
        float("-inf"),
        float("nan"),
        "Infinity",
        "-Infinity",
        "NaN",
        10**30,
        10**400,
        -100,
        0,
        True,
        "not-a-date",
    ):
        assert _parse_upstream_timestamp_ms(bad) is None

    # Malformed completed_at in payload must not raise and falls back to finished_at.
    job = _job()
    status, metric, completed_at_ms = parse_upstream_video_status(
        {
            "id": "vid_inf",
            "status": "completed",
            "seconds": 5,
            "completed_at": float("inf"),
            "finished_at": 1700000200,
        },
        job,
    )
    assert status == "completed"
    assert completed_at_ms == 1700000200000
    assert metric is not None and metric.completed_at == 1700000200000

    # Pending job with NaN completed_at does not raise so expiry checks still run.
    st2, m2, ts2 = parse_upstream_video_status(
        {"id": "vid_nan", "status": "in_progress", "completed_at": float("nan")},
        job,
    )
    assert st2 == "in_progress"
    assert m2 is None
    assert ts2 is None


def test_parse_upstream_video_status_prefers_num_outputs_and_duration_s():
    """SGLang num_outputs and vLLM-Omni duration_s take precedence over ledger defaults."""
    job = _job(requested_count=1, requested_duration_ms=4000)
    status, metric, _ = parse_upstream_video_status(
        {
            "id": "vid_abc",
            "status": "completed",
            "num_outputs": 2,
            "duration_s": 5.04,
            "size": "1280x720",
        },
        job,
    )
    assert status == "completed"
    assert metric is not None
    assert metric.media_count == 2
    assert metric.output_duration_ms == 10080
    assert (metric.media_width, metric.media_height) == (1280, 720)

    final_metric = metrics_collector._build_metered_video_metric(metric, job)
    assert final_metric.media_count == 2
    assert final_metric.output_duration_ms == 10080


def test_build_provider_video_poll_target_openai_custom_and_unsupported():
    official = SimpleNamespace(
        config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
        api_tokens=["sk-official"],
        proxy_url=None,
    )
    assert build_provider_video_poll_target(official, "vid_123") == (
        "https://api.openai.com/v1/videos/vid_123",
        {"Authorization": "Bearer sk-official"},
        None,
    )

    custom = SimpleNamespace(
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="https://video.example.com/proxy/v1/",
        ),
        api_tokens=["sk-custom"],
        proxy_url="http://proxy.internal:8080",
    )
    assert build_provider_video_poll_target(custom, "vid_456") == (
        "https://video.example.com/proxy/v1/videos/vid_456",
        {"Authorization": "Bearer sk-custom"},
        "http://proxy.internal:8080",
    )

    qwen = SimpleNamespace(
        config=QwenConfig(type=ModelProviderTypeEnum.QWEN),
        api_tokens=["sk-qwen"],
        proxy_url=None,
    )
    assert build_provider_video_poll_target(qwen, "vid_q") == (
        "https://dashscope.aliyuncs.com/compatible-mode/v1/videos/vid_q",
        {"Authorization": "Bearer sk-qwen"},
        None,
    )

    claude = SimpleNamespace(
        config=ClaudeConfig(type=ModelProviderTypeEnum.CLAUDE),
        api_tokens=["sk-ant"],
        proxy_url=None,
    )
    assert build_provider_video_poll_target(claude, "vid_c") is None

    bedrock = SimpleNamespace(
        config=BedrockConfig(
            type=ModelProviderTypeEnum.BEDROCK,
            awsAccessKey="a",
            awsSecretKey="b",
            awsRegion="us-east-1",
        ),
        api_tokens=[],
        proxy_url=None,
    )
    assert build_provider_video_poll_target(bedrock, "vid_b") is None


@pytest.mark.asyncio
async def test_reconciler_completes_self_hosted_job_and_uses_upstream_completed_at(
    monkeypatch,
):
    async with _in_memory_db(monkeypatch) as session_factory:
        async with session_factory() as session:
            session.add(_job())
            await session.commit()

        _stub_instances(monkeypatch)

        async def fake_request_to_worker(**kwargs):
            assert kwargs["method"] == "GET"
            assert kwargs["path"] == "v1/videos/vid_abc"
            return (
                SimpleNamespace(status=200),
                json.dumps(
                    {
                        "id": "vid_abc",
                        "status": "completed",
                        "seconds": 8,
                        "completed_at": 1700000500,
                    }
                ).encode(),
            )

        monkeypatch.setattr(
            video_usage_reconciler, "request_to_worker", fake_request_to_worker
        )

        reconciler = VideoUsageReconciler(grace_period_seconds=15.0)
        count = await reconciler.reconcile_once()
        assert count == 1
        assert len(metrics_collector.gateway_details_buffer) == 1
        detail = metrics_collector.gateway_details_buffer[0]
        assert detail.output_duration_ms == 8000
        assert detail.completed_at == 1700000500000


@pytest.mark.asyncio
async def test_reconciler_polls_external_openai_provider_and_respects_429_backoff(
    monkeypatch,
):
    async with _in_memory_db(monkeypatch) as session_factory:
        async with session_factory() as session:
            session.add(
                _job(
                    job_key="21:provider-12:vid_p1",
                    origin_job_id="vid_p1",
                    model="sora-2",
                    model_id=None,
                    model_instance_id=None,
                    provider_id=12,
                )
            )
            session.add(
                _job(
                    job_key="21:provider-13:vid_p2",
                    origin_job_id="vid_p2",
                    model="sora-2",
                    model_id=None,
                    model_instance_id=None,
                    provider_id=13,
                )
            )
            session.add(
                _job(
                    job_key="21:provider-13:vid_p3",
                    origin_job_id="vid_p3",
                    model="sora-2",
                    model_id=None,
                    model_instance_id=None,
                    provider_id=13,
                )
            )
            await session.commit()

        providers = {
            12: SimpleNamespace(
                id=12,
                config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
                api_tokens=["sk-p12"],
                proxy_url="http://proxy:8080",
                deleted_at=None,
            ),
            13: SimpleNamespace(
                id=13,
                config=OpenAIConfig(
                    type=ModelProviderTypeEnum.OPENAI,
                    openaiCustomUrl="https://ext.example/v1",
                ),
                api_tokens=["sk-p13"],
                proxy_url=None,
                deleted_at=None,
            ),
        }

        monkeypatch.setattr(
            VideoUsageReconciler,
            "_load_providers",
            staticmethod(
                lambda _s, pids: _async_return(
                    {pid: providers.get(pid) for pid in pids}
                )
            ),
        )

        requested_urls = []

        async def fake_provider_request(url, headers, proxy_url=None, timeout=5.0):
            requested_urls.append((url, headers, proxy_url))
            if "vid_p1" in url:
                return (
                    200,
                    json.dumps(
                        {
                            "id": "vid_p1",
                            "status": "completed",
                            "seconds": 6,
                            "size": "1280x720",
                            "completed_at": 1700000600,
                        }
                    ).encode(),
                    None,
                )
            return (429, b'{"error":"rate_limited"}', "45")

        monkeypatch.setattr(
            video_usage_reconciler,
            "request_provider_video_status",
            fake_provider_request,
        )

        reconciler = VideoUsageReconciler(
            grace_period_seconds=15.0,
            provider_concurrency=1,
        )
        transitioned = await reconciler.reconcile_once()
        assert transitioned == 1
        assert len(metrics_collector.gateway_details_buffer) == 1
        detail = metrics_collector.gateway_details_buffer[0]
        assert detail.output_duration_ms == 6000
        assert (detail.media_width, detail.media_height) == (1280, 720)
        assert (
            "https://api.openai.com/v1/videos/vid_p1",
            {"Authorization": "Bearer sk-p12"},
            "http://proxy:8080",
        ) in requested_urls
        # Provider 13 returned 429 on vid_p2 -> backoff skips vid_p3 without a second call.
        p13_calls = [u for u, _, _ in requested_urls if "ext.example" in u]
        assert len(p13_calls) == 1
        assert reconciler._is_provider_backed_off(13)


@pytest.mark.asyncio
async def test_single_404_not_final_repeated_404_expires_and_recent_expired_recovers(
    monkeypatch, caplog
):
    # 1) A single 404 keeps the job pending; subsequent 200 completes it.
    # 2) Repeated 404s over the window expire with warning + counter.
    # 3) Recently expired jobs continue to be re-polled and recover.
    async with _in_memory_db(monkeypatch) as session_factory:
        async with session_factory() as session:
            session.add(
                _job(job_key="21:m:transient404", origin_job_id="vid_transient")
            )
            session.add(_job(job_key="21:m:confirmed404", origin_job_id="vid_gone"))
            session.add(_job(job_key="21:m:failed", origin_job_id="vid_failed"))
            session.add(
                _job(
                    job_key="21:p:old",
                    model_id=None,
                    model_instance_id=None,
                    origin_job_id=None,
                    provider_id=12,
                    created_at=datetime.now(timezone.utc) - timedelta(hours=30),
                )
            )
            await session.commit()

        _stub_instances(monkeypatch)

        transient_calls = 0
        gone_calls = 0
        gone_recovered = False

        async def fake_request_to_worker(**kwargs):
            nonlocal transient_calls, gone_calls
            path = kwargs["path"]
            if path.endswith("vid_failed"):
                return (
                    SimpleNamespace(status=200),
                    json.dumps({"id": "vid_failed", "status": "failed"}).encode(),
                )
            if path.endswith("vid_transient"):
                transient_calls += 1
                if transient_calls == 1:
                    return (SimpleNamespace(status=404), b'{"error":"restarting"}')
                return (
                    SimpleNamespace(status=200),
                    json.dumps(
                        {"id": "vid_transient", "status": "completed", "seconds": 7}
                    ).encode(),
                )
            if path.endswith("vid_gone"):
                gone_calls += 1
                if gone_recovered:
                    return (
                        SimpleNamespace(status=200),
                        json.dumps(
                            {"id": "vid_gone", "status": "completed", "seconds": 9}
                        ).encode(),
                    )
                return (SimpleNamespace(status=404), b'{"error":"not found"}')
            return (SimpleNamespace(status=404), b"{}")

        monkeypatch.setattr(
            video_usage_reconciler, "request_to_worker", fake_request_to_worker
        )

        reconciler = VideoUsageReconciler(
            grace_period_seconds=15.0,
            expiry_seconds=24 * 3600.0,
            missing_confirm_count=3,
            missing_confirm_window_seconds=0.0,
            recent_expired_poll_window_seconds=3600.0,
            recent_expired_poll_interval_seconds=0.0,
        )

        # Cycle 1: vid_failed -> failed, 21:p:old -> expired; both 404 jobs stay PENDING.
        with caplog.at_level("WARNING", logger="gpustack.server.metrics_collector"):
            c1 = await reconciler.reconcile_once()
        assert c1 == 2

        async with session_factory() as session:
            rows = {
                r.job_key: r.status
                for r in (await session.exec(sa_select(VideoUsageJob))).scalars().all()
            }
        assert rows["21:m:failed"] == VIDEO_JOB_STATUS_FAILED
        assert rows["21:p:old"] == VIDEO_JOB_STATUS_EXPIRED
        assert rows["21:m:transient404"] == VIDEO_JOB_STATUS_PENDING
        assert rows["21:m:confirmed404"] == VIDEO_JOB_STATUS_PENDING

        # Cycle 2: transient404 recovers to metered; confirmed404 sees 2nd 404 -> still pending.
        c2 = await reconciler.reconcile_once()
        assert c2 == 1
        async with session_factory() as session:
            rows = {
                r.job_key: r.status
                for r in (await session.exec(sa_select(VideoUsageJob))).scalars().all()
            }
        assert rows["21:m:transient404"] == VIDEO_JOB_STATUS_METERED
        assert rows["21:m:confirmed404"] == VIDEO_JOB_STATUS_PENDING

        # Cycle 3: confirmed404 sees 3rd 404 -> expires with warning log + counter.
        c3 = await reconciler.reconcile_once()
        assert c3 == 1
        assert reconciler.expired_count == 2  # 21:p:old + 21:m:confirmed404
        assert metrics_collector.get_expired_video_jobs_count() == 2
        assert any("21:m:confirmed404" in rec.message for rec in caplog.records)

        async with session_factory() as session:
            gone_row = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:m:confirmed404"
                    )
                )
            ).scalar_one()
            assert gone_row.status == VIDEO_JOB_STATUS_EXPIRED

        # Cycle 4: upstream later serves completed for the recently expired job ->
        # reconciler re-polls recently expired rows and transitions expired -> metered!
        gone_recovered = True
        c4 = await reconciler.reconcile_once()
        assert c4 == 1
        async with session_factory() as session:
            gone_row = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:m:confirmed404"
                    )
                )
            ).scalar_one()
            assert gone_row.status == VIDEO_JOB_STATUS_METERED

        metered_durations = [
            d.output_duration_ms
            for d in metrics_collector.gateway_details_buffer
            if d.completed
        ]
        assert sorted(metered_durations) == [7000, 9000]


@pytest.mark.asyncio
async def test_reconciler_handles_empty_worker_body_as_pending(monkeypatch):
    async with _in_memory_db(monkeypatch) as session_factory:
        async with session_factory() as session:
            session.add(_job(job_key="21:m:empty", origin_job_id="vid_empty"))
            await session.commit()

        _stub_instances(monkeypatch)

        async def fake_request_to_worker(**kwargs):
            return (SimpleNamespace(status=200), None)

        monkeypatch.setattr(
            video_usage_reconciler, "request_to_worker", fake_request_to_worker
        )

        reconciler = VideoUsageReconciler(grace_period_seconds=15.0)
        assert await reconciler.reconcile_once() == 0


@pytest.mark.asyncio
async def test_reconciler_rejects_unsafe_origin_job_id_and_caches_instance_lookups(
    monkeypatch,
):
    async with _in_memory_db(monkeypatch) as session_factory:
        async with session_factory() as session:
            session.add(_job(job_key="21:m:unsafe", origin_job_id="../../models?x=1"))
            session.add(
                _job(job_key="21:m:a", origin_job_id="vid_a", model_instance_id=9)
            )
            session.add(
                _job(job_key="21:m:b", origin_job_id="vid_b", model_instance_id=9)
            )
            await session.commit()

        batch_instance_calls = []
        polled_paths = []

        async def fake_batch_load(_s, inst_ids):
            if inst_ids:
                batch_instance_calls.append(set(inst_ids))
            return {
                iid: (
                    SimpleNamespace(id=iid, model_id=5, worker_id=3),
                    SimpleNamespace(id=3, ip="10.0.0.2", port=10150, deleted_at=None),
                )
                for iid in inst_ids
            }

        async def fake_request_to_worker(**kwargs):
            polled_paths.append(kwargs["path"])
            return (
                SimpleNamespace(status=200),
                json.dumps({"id": "x", "status": "in_progress"}).encode(),
            )

        monkeypatch.setattr(
            VideoUsageReconciler,
            "_load_instances_and_workers",
            staticmethod(fake_batch_load),
        )
        monkeypatch.setattr(
            video_usage_reconciler, "request_to_worker", fake_request_to_worker
        )

        reconciler = VideoUsageReconciler(grace_period_seconds=15.0)
        assert await reconciler.reconcile_once() == 0
        # Unsafe origin_job_id is never polled; shared model_instance_id=9 is batch-loaded once.
        assert set(polled_paths) == {"v1/videos/vid_a", "v1/videos/vid_b"}
        assert batch_instance_calls == [{9}]


@pytest.mark.asyncio
async def test_stuck_401_provider_and_unreachable_instance_never_starve_healthy_targets(
    monkeypatch,
):
    """Covers Blocking #3:
    1) 100 older jobs on a 401 provider must NOT starve a newer job on a healthy provider.
    2) 100 older jobs on an unreachable/timing-out instance must NOT starve a healthy instance
       and must trigger instance backoff so timeouts do not multiply across all 100 jobs.
    """
    async with _in_memory_db(monkeypatch) as session_factory:
        now = datetime.now(timezone.utc)
        async with session_factory() as session:
            # 100 older jobs on Provider 13 (401) + 1 newer job on healthy Provider 12.
            for idx in range(100):
                session.add(
                    _job(
                        job_key=f"21:p13:{idx}",
                        origin_job_id=f"p13_{idx}",
                        model="ext",
                        model_id=None,
                        model_instance_id=None,
                        provider_id=13,
                        created_at=now - timedelta(hours=3, minutes=idx),
                        updated_at=now - timedelta(hours=3, minutes=idx),
                    )
                )
            session.add(
                _job(
                    job_key="21:p12:healthy",
                    origin_job_id="p12_ok",
                    model="ext",
                    model_id=None,
                    model_instance_id=None,
                    provider_id=12,
                    created_at=now - timedelta(minutes=5),
                    updated_at=now - timedelta(minutes=5),
                )
            )
            # 100 older jobs on unreachable Instance 99 + 1 newer job on healthy Instance 10.
            for idx in range(100):
                session.add(
                    _job(
                        job_key=f"21:i99:{idx}",
                        origin_job_id=f"i99_{idx}",
                        model_instance_id=99,
                        created_at=now - timedelta(hours=3, minutes=idx),
                        updated_at=now - timedelta(hours=3, minutes=idx),
                    )
                )
            session.add(
                _job(
                    job_key="21:i10:healthy",
                    origin_job_id="i10_ok",
                    model_instance_id=10,
                    created_at=now - timedelta(minutes=5),
                    updated_at=now - timedelta(minutes=5),
                )
            )
            await session.commit()

        _stub_instances(monkeypatch)
        providers = {
            12: SimpleNamespace(
                id=12,
                config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
                api_tokens=["sk-ok"],
                proxy_url=None,
                deleted_at=None,
            ),
            13: SimpleNamespace(
                id=13,
                config=OpenAIConfig(
                    type=ModelProviderTypeEnum.OPENAI,
                    openaiCustomUrl="https://badauth.example/v1",
                ),
                api_tokens=["sk-bad"],
                proxy_url=None,
                deleted_at=None,
            ),
        }
        monkeypatch.setattr(
            VideoUsageReconciler,
            "_load_providers",
            staticmethod(
                lambda _s, pids: _async_return(
                    {pid: providers.get(pid) for pid in pids}
                )
            ),
        )

        p13_attempts = 0
        i99_attempts = 0

        async def fake_provider_request(url, headers, proxy_url=None, timeout=5.0):
            nonlocal p13_attempts
            if "p12_ok" in url:
                return (
                    200,
                    json.dumps(
                        {"id": "p12_ok", "status": "completed", "seconds": 5}
                    ).encode(),
                    None,
                )
            p13_attempts += 1
            return (401, b'{"error":"unauthorized"}', None)

        async def fake_worker_request(**kwargs):
            nonlocal i99_attempts
            if kwargs["path"].endswith("i10_ok"):
                return (
                    SimpleNamespace(status=200),
                    json.dumps(
                        {"id": "i10_ok", "status": "completed", "seconds": 6}
                    ).encode(),
                )
            i99_attempts += 1
            raise asyncio.TimeoutError("simulated worker timeout")

        monkeypatch.setattr(
            video_usage_reconciler,
            "request_provider_video_status",
            fake_provider_request,
        )
        monkeypatch.setattr(
            video_usage_reconciler, "request_to_worker", fake_worker_request
        )

        reconciler = VideoUsageReconciler(
            grace_period_seconds=15.0,
            batch_limit=100,
            instance_concurrency=1,
            provider_concurrency=1,
        )

        # Both healthy targets MUST complete in the very first cycle!
        transitioned = await reconciler.reconcile_once()
        assert transitioned == 2
        assert reconciler._is_provider_backed_off(13)
        assert reconciler._is_instance_backed_off(99)
        # Backoff short-circuits the remaining 99 jobs on each failing target.
        assert p13_attempts == 1
        assert i99_attempts == 1

        async with session_factory() as session:
            p12 = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:p12:healthy"
                    )
                )
            ).scalar_one()
            i10 = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:i10:healthy"
                    )
                )
            ).scalar_one()
            assert p12.status == VIDEO_JOB_STATUS_METERED
            assert i10.status == VIDEO_JOB_STATUS_METERED

        # In cycle 2, backed-off targets are excluded at SQL level (zero new attempts).
        assert await reconciler.reconcile_once() == 0
        assert p13_attempts == 1
        assert i99_attempts == 1


@pytest.mark.asyncio
async def test_cycle_timeout_bounds_slow_blackhole_targets_and_loops_are_independent(
    monkeypatch,
):
    """Covers Blocking #3 cycle bound + independent self-hosted/provider loops."""
    async with _in_memory_db(monkeypatch) as session_factory:
        async with session_factory() as session:
            # 10 distinct blackhole providers that hang for 5s each.
            for pid in range(100, 110):
                session.add(
                    _job(
                        job_key=f"21:p{pid}:hang",
                        origin_job_id=f"hang_{pid}",
                        model="ext",
                        model_id=None,
                        model_instance_id=None,
                        provider_id=pid,
                    )
                )
            # 1 fast healthy self-hosted job.
            session.add(
                _job(
                    job_key="21:i1:fast",
                    origin_job_id="fast_1",
                    model_instance_id=1,
                )
            )
            await session.commit()

        _stub_instances(monkeypatch)
        monkeypatch.setattr(
            VideoUsageReconciler,
            "_load_providers",
            staticmethod(
                lambda _s, pids: _async_return(
                    {
                        pid: SimpleNamespace(
                            id=pid,
                            config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
                            api_tokens=["sk-x"],
                            proxy_url=None,
                            deleted_at=None,
                        )
                        for pid in pids
                    }
                )
            ),
        )

        provider_calls = 0
        provider_cancelled = 0
        provider_started = asyncio.Event()

        async def slow_provider(url, headers, proxy_url=None, timeout=5.0):
            nonlocal provider_calls, provider_cancelled
            provider_calls += 1
            provider_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                provider_cancelled += 1
                raise

        async def fast_worker(**kwargs):
            return (
                SimpleNamespace(status=200),
                json.dumps(
                    {"id": "fast_1", "status": "completed", "seconds": 4}
                ).encode(),
            )

        monkeypatch.setattr(
            video_usage_reconciler, "request_provider_video_status", slow_provider
        )
        monkeypatch.setattr(video_usage_reconciler, "request_to_worker", fast_worker)

        # Self-hosted loop finishes without polling or waiting for slow providers.
        instance_reconciler = VideoUsageReconciler(
            grace_period_seconds=15.0,
            cycle_timeout_seconds=30.0,
        )
        inst_done = await instance_reconciler.reconcile_instances_once()
        assert inst_done == 1
        assert provider_calls == 0

        # Provider cycle cancels in-flight blackhole polls on timeout instead of
        # hanging, isolated from pre-poll SQLite query latency.
        async def controlled_provider_wait(fs, *, timeout=None, **kwargs):
            assert timeout is not None and timeout > 0
            await asyncio.wait_for(provider_started.wait(), timeout=10.0)
            return await asyncio.wait(fs, timeout=0, **kwargs)

        monkeypatch.setattr(
            video_usage_reconciler,
            "asyncio",
            _AsyncioWaitProxy(controlled_provider_wait),
        )
        provider_reconciler = VideoUsageReconciler(
            grace_period_seconds=15.0,
            cycle_timeout_seconds=30.0,
        )
        prov_done = await asyncio.wait_for(
            provider_reconciler.reconcile_providers_once(),
            timeout=5.0,
        )
        assert prov_done == 0
        assert provider_calls > 0
        assert provider_cancelled == provider_calls
        # Cancelled/timed-out tasks must NOT be recorded as polled.
        assert not provider_reconciler._provider_polled_keys
        assert not provider_reconciler._provider_last_polled_at


@pytest.mark.asyncio
async def test_reconciler_real_db_utc_datetime_no_provider_starvation_and_late_complete(
    monkeypatch,
):
    """End-to-end DB session test covering:
    1) UTCDateTime returns timezone-aware datetimes without TypeError.
    2) 105 older non-pollable provider jobs do not starve a newer self-hosted job.
    3) Aged non-pollable provider jobs expire without writing a 504 failure row,
       and a late completion still transitions expired -> metered once.
    """
    async with _in_memory_db(monkeypatch) as session_factory:
        now = datetime.now(timezone.utc)
        async with session_factory() as session:
            for idx in range(105):
                session.add(
                    VideoUsageJob(
                        job_key=f"21:prov:fresh-{idx}",
                        origin_job_id=f"prov_{idx}",
                        status=VIDEO_JOB_STATUS_PENDING,
                        model="ext-video",
                        provider_id=12,
                        model_instance_id=None,
                        created_at=now - timedelta(hours=2, minutes=idx),
                        updated_at=now - timedelta(hours=2, minutes=idx),
                    )
                )
            session.add(
                VideoUsageJob(
                    job_key="21:prov:aged",
                    origin_job_id="prov_aged",
                    status=VIDEO_JOB_STATUS_PENDING,
                    model="ext-video",
                    provider_id=12,
                    model_instance_id=None,
                    requested_count=1,
                    requested_duration_ms=4000,
                    created_at=now - timedelta(hours=26),
                    updated_at=now - timedelta(hours=26),
                )
            )
            session.add(
                VideoUsageJob(
                    job_key="21:m:self-hosted",
                    origin_job_id="vid_self",
                    status=VIDEO_JOB_STATUS_PENDING,
                    model="wan2.2",
                    model_id=5,
                    model_instance_id=9,
                    model_route_id=21,
                    requested_count=1,
                    requested_duration_ms=4000,
                    created_at=now - timedelta(minutes=10),
                    updated_at=now - timedelta(minutes=10),
                )
            )
            await session.commit()

        _stub_instances(monkeypatch)
        monkeypatch.setattr(
            VideoUsageReconciler,
            "_load_providers",
            staticmethod(
                lambda _s, pids: _async_return(
                    {
                        pid: SimpleNamespace(
                            id=pid,
                            config=ClaudeConfig(type=ModelProviderTypeEnum.CLAUDE),
                            api_tokens=[],
                            proxy_url=None,
                            deleted_at=None,
                        )
                        for pid in pids
                    }
                )
            ),
        )

        async def fake_request_to_worker(**kwargs):
            assert kwargs["path"] == "v1/videos/vid_self"
            return (
                SimpleNamespace(status=200),
                json.dumps(
                    {
                        "id": "vid_self",
                        "status": "completed",
                        "num_outputs": 2,
                        "duration_s": 5.04,
                    }
                ).encode(),
            )

        monkeypatch.setattr(
            video_usage_reconciler, "request_to_worker", fake_request_to_worker
        )

        reconciler = VideoUsageReconciler(
            grace_period_seconds=15.0,
            expiry_seconds=24 * 3600.0,
            batch_limit=100,
        )
        transitioned = await reconciler.reconcile_once()
        assert transitioned == 2

        assert len(metrics_collector.gateway_details_buffer) == 1
        metered = metrics_collector.gateway_details_buffer[0]
        assert metered.completed is True
        assert metered.media_count == 2
        assert metered.output_duration_ms == 10080

        async with session_factory() as session:
            self_row = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:m:self-hosted"
                    )
                )
            ).scalar_one()
            aged_row = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:prov:aged"
                    )
                )
            ).scalar_one()
            assert self_row.status == VIDEO_JOB_STATUS_METERED
            assert aged_row.status == VIDEO_JOB_STATUS_EXPIRED

        # Late completion via supplementary plugin event transitions expired -> metered once.
        await metrics_collector.ingest_gateway_metrics(
            [
                metrics_collector.ModelUsageMetrics(
                    model="ext-video",
                    model_route_id=21,
                    video_job_id="21:prov:aged",
                    video_job_event="completed",
                    media_count=1,
                    output_duration_ms=6000,
                    completed=True,
                    status_code=200,
                )
            ]
        )
        assert len(metrics_collector.gateway_details_buffer) == 2
        late_detail = metrics_collector.gateway_details_buffer[1]
        assert late_detail.completed is True
        assert late_detail.media_count == 1
        assert late_detail.output_duration_ms == 6000


@pytest.mark.asyncio
async def test_request_provider_video_status_enforces_ssrf_identity_and_size_cap(
    monkeypatch,
):
    # Non-http(s) scheme rejected before opening client.
    with pytest.raises(URLSecurityError):
        await video_usage_reconciler.request_provider_video_status(
            "file:///etc/passwd", {}
        )

    # Cloud metadata IP blocked by SSRF hook before sending request.
    with pytest.raises(URLSecurityError):
        await video_usage_reconciler.request_provider_video_status(
            "http://169.254.169.254/latest/meta-data/v1/videos/vid_1", {}
        )

    captured_headers = []
    response_headers_to_return = {"content-length": "999999"}
    body_read_called = False

    class FakeResponse:
        status_code = 200

        @property
        def headers(self):
            return response_headers_to_return

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_raw(self):
            nonlocal body_read_called
            body_read_called = True
            yield b"x" * 1024

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, headers=None):
            captured_headers.append(dict(headers or {}))
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)

    # 1. Oversized provider response is rejected and Accept-Encoding: identity is forced.
    with pytest.raises(ValueError, match="exceeds"):
        await video_usage_reconciler.request_provider_video_status(
            "https://api.openai.com/v1/videos/vid_big",
            {"Authorization": "Bearer sk-test", "accept-encoding": "gzip"},
            max_response_bytes=1024,
        )
    assert captured_headers[-1].get("Accept-Encoding") == "identity"
    assert "accept-encoding" not in captured_headers[-1]

    # 2. Compressed (gzip) response is rejected BEFORE reading/decompressing any body bytes.
    response_headers_to_return = {"content-encoding": "gzip", "content-length": "200"}
    body_read_called = False
    with pytest.raises(ValueError, match="Content-Encoding"):
        await video_usage_reconciler.request_provider_video_status(
            "https://api.openai.com/v1/videos/vid_gzip",
            {"Authorization": "Bearer sk-test"},
            max_response_bytes=1024,
        )
    assert body_read_called is False


@pytest.mark.asyncio
async def test_cycle_timeout_during_commit_does_not_lose_metered_usage_or_audit_row(
    monkeypatch,
):
    """Shielded settlement prevents cycle-timeout cancellation from splitting DB
    commit from usage/audit buffering (for both completion and termination)."""
    async with _in_memory_db(monkeypatch) as session_factory:
        async with session_factory() as session:
            session.add(_job(job_key="21:i9:vid_shield_ok", origin_job_id="vid_ok"))
            session.add(_job(job_key="21:i9:vid_shield_fail", origin_job_id="vid_fail"))
            await session.commit()

        _stub_instances(monkeypatch)

        original_complete = metrics_collector._complete_video_job
        original_terminate = metrics_collector._terminate_video_job
        both_committed = asyncio.Event()
        release_settlements = asyncio.Event()
        committed_count = 0
        completed_polls = 0
        cancelled_polls = 0

        async def _pause_after_commit():
            nonlocal committed_count
            committed_count += 1
            if committed_count == 2:
                both_committed.set()
            await release_settlements.wait()

        async def slow_commit_complete(session, job_key, metric):
            resolved = await original_complete(session, job_key, metric)
            # Pause right after DB commit, before usage/audit buffering.
            await _pause_after_commit()
            return resolved

        async def slow_commit_terminate(session, job_key, terminal_status, metric=None):
            resolved = await original_terminate(
                session, job_key, terminal_status, metric
            )
            await _pause_after_commit()
            return resolved

        async def controlled_wait(fs, *, timeout=None, **kwargs):
            assert timeout is not None and timeout > 0
            await asyncio.wait_for(both_committed.wait(), timeout=10.0)
            poll_tasks = list(fs)

            def _on_poll_done(task):
                nonlocal completed_polls, cancelled_polls
                completed_polls += 1
                if task.cancelled():
                    cancelled_polls += 1
                if completed_polls == len(poll_tasks):
                    release_settlements.set()

            for task in poll_tasks:
                task.add_done_callback(_on_poll_done)
            return await asyncio.wait(poll_tasks, timeout=0, **kwargs)

        monkeypatch.setattr(
            metrics_collector, "_complete_video_job", slow_commit_complete
        )
        monkeypatch.setattr(
            metrics_collector, "_terminate_video_job", slow_commit_terminate
        )
        monkeypatch.setattr(
            video_usage_reconciler,
            "asyncio",
            _AsyncioWaitProxy(controlled_wait),
        )

        async def fake_worker(**kwargs):
            if kwargs["path"].endswith("vid_ok"):
                return (
                    SimpleNamespace(status=200),
                    json.dumps(
                        {"id": "vid_ok", "status": "completed", "seconds": 8}
                    ).encode(),
                )
            return (
                SimpleNamespace(status=200),
                json.dumps({"id": "vid_fail", "status": "failed"}).encode(),
            )

        monkeypatch.setattr(video_usage_reconciler, "request_to_worker", fake_worker)

        # Trigger cycle-timeout cancellation deterministically after both DB commits
        # and before metric buffering, regardless of SQLite setup latency.
        reconciler = VideoUsageReconciler(
            grace_period_seconds=15.0,
            cycle_timeout_seconds=30.0,
            instance_concurrency=2,
        )
        try:
            transitioned = await asyncio.wait_for(
                reconciler.reconcile_instances_once(),
                timeout=5.0,
            )
        finally:
            release_settlements.set()
        assert cancelled_polls == 2
        assert transitioned == 2

        # Both DB rows are terminal AND both usage/audit rows landed in the buffer!
        async with session_factory() as session:
            rows = {
                r.job_key: r.status
                for r in (await session.exec(sa_select(VideoUsageJob))).scalars().all()
            }
        assert rows["21:i9:vid_shield_ok"] == VIDEO_JOB_STATUS_METERED
        assert rows["21:i9:vid_shield_fail"] == VIDEO_JOB_STATUS_FAILED

        assert len(metrics_collector.gateway_details_buffer) == 2
        by_req = {d.request_id: d for d in metrics_collector.gateway_details_buffer}
        assert by_req["req-21:i9:vid_shield_ok"].completed is True
        assert by_req["req-21:i9:vid_shield_ok"].output_duration_ms == 8000
        assert by_req["req-21:i9:vid_shield_fail"].completed is False
        assert by_req["req-21:i9:vid_shield_fail"].status_code == 500


@pytest.mark.asyncio
async def test_one_failing_job_does_not_delay_healthy_jobs_and_size_rejection_no_backoff(
    monkeypatch,
):
    """Covers both halves of Non-blocking #1:
    1) 1 oldest 502 job + 39 healthy jobs on one target: backoff-skipped jobs are not
       marked polled, so the next cycle after backoff meters all 39 healthy jobs in 1 cycle.
    2) Per-job response size/encoding rejection (ValueError) does NOT back off the provider.
    """
    async with _in_memory_db(monkeypatch) as session_factory:
        now = datetime.now(timezone.utc)
        async with session_factory() as session:
            # 1 oldest failing job + 39 healthy jobs on Instance 9.
            session.add(
                _job(
                    job_key="21:i9:bad-0",
                    origin_job_id="bad_0",
                    model_instance_id=9,
                    created_at=now - timedelta(minutes=60),
                    updated_at=now - timedelta(minutes=60),
                )
            )
            for idx in range(1, 40):
                session.add(
                    _job(
                        job_key=f"21:i9:ok-{idx}",
                        origin_job_id=f"ok_{idx}",
                        model_instance_id=9,
                        created_at=now - timedelta(minutes=60 - idx),
                        updated_at=now - timedelta(minutes=60 - idx),
                    )
                )
            # 1 oversized/encoded job + 5 healthy jobs on Provider 12.
            session.add(
                _job(
                    job_key="21:p12:oversized",
                    origin_job_id="prov_big",
                    model="ext",
                    model_id=None,
                    model_instance_id=None,
                    provider_id=12,
                    created_at=now - timedelta(minutes=50),
                    updated_at=now - timedelta(minutes=50),
                )
            )
            for idx in range(5):
                session.add(
                    _job(
                        job_key=f"21:p12:ok-{idx}",
                        origin_job_id=f"prov_ok_{idx}",
                        model="ext",
                        model_id=None,
                        model_instance_id=None,
                        provider_id=12,
                        created_at=now - timedelta(minutes=40 - idx),
                        updated_at=now - timedelta(minutes=40 - idx),
                    )
                )
            await session.commit()

        _stub_instances(monkeypatch)
        monkeypatch.setattr(
            VideoUsageReconciler,
            "_load_providers",
            staticmethod(
                lambda _s, pids: _async_return(
                    {
                        pid: SimpleNamespace(
                            id=pid,
                            config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
                            api_tokens=["sk-ok"],
                            proxy_url=None,
                            deleted_at=None,
                        )
                        for pid in pids
                    }
                )
            ),
        )

        async def fake_worker(**kwargs):
            if kwargs["path"].endswith("bad_0"):
                return (SimpleNamespace(status=502), b"bad gateway")
            jid = kwargs["path"].rsplit("/", 1)[-1]
            return (
                SimpleNamespace(status=200),
                json.dumps({"id": jid, "status": "completed", "seconds": 4}).encode(),
            )

        async def fake_provider(url, headers, proxy_url=None, timeout=5.0):
            if "prov_big" in url:
                raise ValueError(
                    "Unsupported provider video status Content-Encoding: gzip"
                )
            jid = url.rsplit("/", 1)[-1]
            return (
                200,
                json.dumps({"id": jid, "status": "completed", "seconds": 5}).encode(),
                None,
            )

        monkeypatch.setattr(video_usage_reconciler, "request_to_worker", fake_worker)
        monkeypatch.setattr(
            video_usage_reconciler, "request_provider_video_status", fake_provider
        )

        reconciler = VideoUsageReconciler(
            grace_period_seconds=15.0,
            batch_limit=100,
            instance_concurrency=1,
            provider_concurrency=1,
        )

        # Provider cycle: oversized/encoded job does NOT back off Provider 12,
        # so all 5 healthy provider jobs complete in the VERY FIRST cycle!
        prov_done = await reconciler.reconcile_providers_once()
        assert prov_done == 5
        assert not reconciler._is_provider_backed_off(12)

        # Instance cycle 1: bad_0 hits 502 -> backs off Instance 9; 39 healthy jobs are
        # skipped without being marked polled.
        inst_c1 = await reconciler.reconcile_instances_once()
        assert inst_c1 == 0
        assert reconciler._is_instance_backed_off(9)
        assert reconciler._instance_polled_keys.get(9) == {"21:i9:bad-0"}

        # Clear backoff (simulating 60s elapsed) -> Cycle 2 puts the 39 unseen healthy
        # jobs FIRST and completes ALL 39 in a SINGLE cycle!
        reconciler._instance_backoff_until.clear()
        inst_c2 = await reconciler.reconcile_instances_once()
        assert inst_c2 == 39


@pytest.mark.asyncio
async def test_recent_expired_repolling_covers_all_100_expired_jobs_across_batches(
    monkeypatch,
):
    """Cooling expired jobs are excluded in SQL before LIMIT so all 100 expired jobs
    get re-polled across 5 batches of 20 instead of repeatedly scanning only the newest.
    """
    async with _in_memory_db(monkeypatch) as session_factory:
        now = datetime.now(timezone.utc)
        async with session_factory() as session:
            for idx in range(100):
                session.add(
                    _job(
                        job_key=f"21:i9:exp-{idx:03d}",
                        origin_job_id=f"exp_{idx:03d}",
                        status=VIDEO_JOB_STATUS_EXPIRED,
                        model_instance_id=9,
                        created_at=now - timedelta(hours=1, minutes=idx),
                        updated_at=now - timedelta(minutes=1, seconds=idx),
                    )
                )
            await session.commit()

        _stub_instances(monkeypatch)
        polled_ids = []

        async def fake_worker(**kwargs):
            jid = kwargs["path"].rsplit("/", 1)[-1]
            polled_ids.append(jid)
            return (SimpleNamespace(status=404), b'{"error":"not found"}')

        monkeypatch.setattr(video_usage_reconciler, "request_to_worker", fake_worker)

        reconciler = VideoUsageReconciler(
            grace_period_seconds=15.0,
            recent_expired_poll_window_seconds=3600.0,
            recent_expired_poll_interval_seconds=300.0,
            recent_expired_batch_limit=20,
        )

        for _ in range(5):
            await reconciler.reconcile_instances_once()

        assert len(polled_ids) == 100
        assert len(set(polled_ids)) == 100


@pytest.mark.asyncio
async def test_delivered_job_polls_immediately_and_meters_actual_quantities(
    monkeypatch,
):
    """A ``delivered`` job (from /content without prior status poll) bypasses
    the grace period, polls upstream for actual quantities, and settles accurately
    (2 clips x 6s instead of requested 4 clips x 10s)."""
    async with _in_memory_db(monkeypatch) as session_factory:
        now = datetime.now(timezone.utc)
        async with session_factory() as session:
            session.add(
                _job(
                    job_key="21:inst-9:vid_deliv_actual",
                    origin_job_id="vid_deliv_actual",
                    status=VIDEO_JOB_STATUS_DELIVERED,
                    requested_count=4,
                    requested_duration_ms=10000,
                    created_at=now - timedelta(seconds=2),  # within 60s grace period
                    updated_at=now - timedelta(seconds=1),
                )
            )
            await session.commit()

        _stub_instances(monkeypatch)

        async def fake_worker(**_kwargs):
            payload = {
                "id": "vid_deliv_actual",
                "status": "completed",
                "seconds": 6,
                "data": [{"url": "a.mp4"}, {"url": "b.mp4"}],
            }
            return (SimpleNamespace(status=200), json.dumps(payload).encode())

        monkeypatch.setattr(video_usage_reconciler, "request_to_worker", fake_worker)

        reconciler = VideoUsageReconciler(grace_period_seconds=60.0)
        transitioned = await reconciler.reconcile_instances_once()
        assert transitioned == 1
        assert reconciler.expired_count == 0
        assert len(metrics_collector.gateway_details_buffer) == 1
        detail = metrics_collector.gateway_details_buffer[0]
        assert detail.media_count == 2
        assert detail.output_duration_ms == 12000

        async with session_factory() as session:
            row = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:inst-9:vid_deliv_actual"
                    )
                )
            ).scalar_one()
            assert row.status == VIDEO_JOB_STATUS_METERED


@pytest.mark.asyncio
async def test_delivered_job_deleted_before_poll_falls_back_to_requested_params(
    monkeypatch,
):
    """When a client downloads /content and immediately DELETEs the job,
    confirmed 404 on a ``delivered`` row settles from requested ledger params
    rather than expiring unmetered."""
    async with _in_memory_db(monkeypatch) as session_factory:
        now = datetime.now(timezone.utc)
        async with session_factory() as session:
            session.add(
                _job(
                    job_key="21:inst-9:vid_deliv_404",
                    origin_job_id="vid_deliv_404",
                    status=VIDEO_JOB_STATUS_DELIVERED,
                    requested_count=2,
                    requested_duration_ms=5000,
                    created_at=now - timedelta(seconds=5),
                    updated_at=now - timedelta(seconds=1),
                )
            )
            await session.commit()

        _stub_instances(monkeypatch)

        async def fake_worker(**_kwargs):
            return (SimpleNamespace(status=404), b'{"error":"not found"}')

        monkeypatch.setattr(video_usage_reconciler, "request_to_worker", fake_worker)

        reconciler = VideoUsageReconciler(
            grace_period_seconds=60.0,
            missing_confirm_count=2,
            missing_confirm_window_seconds=120.0,
        )
        # First 404 waits for confirmation count and window.
        assert await reconciler.reconcile_instances_once() == 0
        assert len(metrics_collector.gateway_details_buffer) == 0

        # Simulate confirmation window elapsed, then second 404 confirms gone
        # -> settles from requested params (2 x 5s).
        count, first_seen = reconciler._missing_state["21:inst-9:vid_deliv_404"]
        reconciler._missing_state["21:inst-9:vid_deliv_404"] = (
            count,
            first_seen - 121.0,
        )
        assert await reconciler.reconcile_instances_once() == 1
        assert reconciler.expired_count == 0
        assert len(metrics_collector.gateway_details_buffer) == 1
        detail = metrics_collector.gateway_details_buffer[0]
        assert detail.media_count == 2
        assert detail.output_duration_ms == 10000

        async with session_factory() as session:
            row = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:inst-9:vid_deliv_404"
                    )
                )
            ).scalar_one()
            assert row.status == VIDEO_JOB_STATUS_METERED


@pytest.mark.asyncio
async def test_delivered_job_unsupported_provider_and_unpollable_settle_immediately(
    monkeypatch,
):
    """Delivered jobs on unsupported providers (405/501) or missing origin_job_id
    settle via requested-parameter fallback instead of expiring unmetered."""
    async with _in_memory_db(monkeypatch) as session_factory:
        now = datetime.now(timezone.utc)
        async with session_factory() as session:
            session.add(
                _job(
                    job_key="21:p12:vid_deliv_unsup",
                    origin_job_id="vid_deliv_unsup",
                    status=VIDEO_JOB_STATUS_DELIVERED,
                    model_id=None,
                    model_instance_id=None,
                    provider_id=12,
                    requested_count=1,
                    requested_duration_ms=8000,
                    created_at=now - timedelta(seconds=5),
                    updated_at=now - timedelta(seconds=1),
                )
            )
            session.add(
                _job(
                    job_key="21:p12:vid_deliv_unpollable",
                    origin_job_id=None,
                    status=VIDEO_JOB_STATUS_DELIVERED,
                    model_id=None,
                    model_instance_id=None,
                    provider_id=None,
                    requested_count=3,
                    requested_duration_ms=4000,
                    created_at=now - timedelta(seconds=5),
                    updated_at=now - timedelta(seconds=1),
                )
            )
            await session.commit()

        monkeypatch.setattr(
            VideoUsageReconciler,
            "_load_providers",
            staticmethod(
                lambda _s, pids: _async_return(
                    {
                        pid: SimpleNamespace(
                            id=pid,
                            config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
                            api_tokens=["sk-ok"],
                            proxy_url=None,
                            deleted_at=None,
                        )
                        for pid in pids
                    }
                )
            ),
        )

        async def fake_provider(url, headers, proxy_url=None, timeout=5.0):
            return (405, b"method not allowed", None)

        monkeypatch.setattr(
            video_usage_reconciler, "request_provider_video_status", fake_provider
        )

        reconciler = VideoUsageReconciler(grace_period_seconds=60.0)
        transitioned = await reconciler.reconcile_providers_once()
        assert transitioned == 2
        assert reconciler.expired_count == 0
        assert len(metrics_collector.gateway_details_buffer) == 2
        by_req = {d.request_id: d for d in metrics_collector.gateway_details_buffer}
        assert by_req["req-21:p12:vid_deliv_unsup"].media_count == 1
        assert by_req["req-21:p12:vid_deliv_unsup"].output_duration_ms == 8000
        assert by_req["req-21:p12:vid_deliv_unpollable"].media_count == 3
        assert by_req["req-21:p12:vid_deliv_unpollable"].output_duration_ms == 12000


@pytest.mark.asyncio
@pytest.mark.parametrize("upstream_status", ["expired", "cancelled"])
async def test_delivered_job_upstream_expired_or_cancelled_falls_back_not_failed(
    monkeypatch,
    upstream_status,
):
    """If upstream marks an already-delivered job as expired or cancelled,
    reconciler settles from requested params instead of writing a failed row."""
    async with _in_memory_db(monkeypatch) as session_factory:
        now = datetime.now(timezone.utc)
        job_key = f"21:inst-9:vid_deliv_up_{upstream_status}"
        origin_id = f"vid_deliv_up_{upstream_status}"
        async with session_factory() as session:
            session.add(
                _job(
                    job_key=job_key,
                    origin_job_id=origin_id,
                    status=VIDEO_JOB_STATUS_DELIVERED,
                    requested_count=1,
                    requested_duration_ms=7000,
                    created_at=now - timedelta(seconds=5),
                    updated_at=now - timedelta(seconds=1),
                )
            )
            await session.commit()

        _stub_instances(monkeypatch)

        async def fake_worker(**_kwargs):
            return (
                SimpleNamespace(status=200),
                json.dumps({"id": origin_id, "status": upstream_status}).encode(),
            )

        monkeypatch.setattr(video_usage_reconciler, "request_to_worker", fake_worker)

        reconciler = VideoUsageReconciler(grace_period_seconds=60.0)
        assert await reconciler.reconcile_instances_once() == 1
        assert reconciler.expired_count == 0
        assert len(metrics_collector.gateway_details_buffer) == 1
        detail = metrics_collector.gateway_details_buffer[0]
        assert detail.completed is True
        assert detail.media_count == 1
        assert detail.output_duration_ms == 7000


@pytest.mark.asyncio
async def test_delivered_job_upstream_failed_records_failure_not_metered(
    monkeypatch,
):
    """Explicit upstream ``failed`` overrides a ``delivered`` marker so a
    non-standard 2xx error body on /content is never billed as a completed video."""
    async with _in_memory_db(monkeypatch) as session_factory:
        now = datetime.now(timezone.utc)
        async with session_factory() as session:
            session.add(
                _job(
                    job_key="21:inst-9:vid_deliv_failed",
                    origin_job_id="vid_deliv_failed",
                    status=VIDEO_JOB_STATUS_DELIVERED,
                    requested_count=2,
                    requested_duration_ms=5000,
                    created_at=now - timedelta(seconds=5),
                    updated_at=now - timedelta(seconds=1),
                )
            )
            await session.commit()

        _stub_instances(monkeypatch)

        async def fake_worker(**_kwargs):
            return (
                SimpleNamespace(status=200),
                json.dumps({"id": "vid_deliv_failed", "status": "failed"}).encode(),
            )

        monkeypatch.setattr(video_usage_reconciler, "request_to_worker", fake_worker)

        reconciler = VideoUsageReconciler(grace_period_seconds=60.0)
        assert await reconciler.reconcile_instances_once() == 1
        assert reconciler.expired_count == 0
        assert len(metrics_collector.gateway_details_buffer) == 1
        detail = metrics_collector.gateway_details_buffer[0]
        assert detail.completed is False
        assert detail.media_count == 0
        assert detail.output_duration_ms is None

        async with session_factory() as session:
            row = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:inst-9:vid_deliv_failed"
                    )
                )
            ).scalar_one()
            assert row.status == VIDEO_JOB_STATUS_FAILED


@pytest.mark.asyncio
async def test_delivered_job_transient_503_on_aged_row_retries_and_meters_actuals(
    monkeypatch,
):
    """A 25-hour-old row that recently transitioned ``expired -> delivered``
    measures expiry age from ``updated_at``: a single transient 503 leaves it
    ``delivered`` so the next poll can still meter actual upstream quantities."""
    async with _in_memory_db(monkeypatch) as session_factory:
        now = datetime.now(timezone.utc)
        async with session_factory() as session:
            session.add(
                _job(
                    job_key="21:inst-9:vid_deliv_retry",
                    origin_job_id="vid_deliv_retry",
                    status=VIDEO_JOB_STATUS_DELIVERED,
                    requested_count=4,
                    requested_duration_ms=10000,
                    created_at=now - timedelta(hours=25),
                    updated_at=now - timedelta(seconds=10),
                )
            )
            await session.commit()

        _stub_instances(monkeypatch)
        calls = 0

        async def fake_worker(**_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return (SimpleNamespace(status=503), b"service unavailable")
            payload = {
                "id": "vid_deliv_retry",
                "status": "completed",
                "seconds": 6,
                "data": [{"url": "a.mp4"}, {"url": "b.mp4"}],
            }
            return (SimpleNamespace(status=200), json.dumps(payload).encode())

        monkeypatch.setattr(video_usage_reconciler, "request_to_worker", fake_worker)

        reconciler = VideoUsageReconciler(
            grace_period_seconds=60.0,
            expiry_seconds=86400.0,
        )
        # First cycle hits 503: must NOT lock in requested params (4 clips / 40s).
        assert await reconciler.reconcile_instances_once() == 0
        assert len(metrics_collector.gateway_details_buffer) == 0

        async with session_factory() as session:
            row = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:inst-9:vid_deliv_retry"
                    )
                )
            ).scalar_one()
            assert row.status == VIDEO_JOB_STATUS_DELIVERED

        # Backoff clears -> second cycle fetches actuals (2 clips / 12s).
        reconciler._instance_backoff_until.clear()
        assert await reconciler.reconcile_instances_once() == 1
        assert len(metrics_collector.gateway_details_buffer) == 1
        detail = metrics_collector.gateway_details_buffer[0]
        assert detail.media_count == 2
        assert detail.output_duration_ms == 12000

        async with session_factory() as session:
            row = (
                await session.exec(
                    sa_select(VideoUsageJob).where(
                        VideoUsageJob.job_key == "21:inst-9:vid_deliv_retry"
                    )
                )
            ).scalar_one()
            assert row.status == VIDEO_JOB_STATUS_METERED


class _AsyncioWaitProxy:
    """Delegate all ``asyncio`` attributes except ``wait`` for deterministic tests."""

    def __init__(self, wait_fn):
        self._wait_fn = wait_fn

    def __getattr__(self, name):
        if name == "wait":
            return self._wait_fn
        return getattr(asyncio, name)


async def _async_return(value):
    return value
