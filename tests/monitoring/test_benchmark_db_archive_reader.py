"""Read one saved package with its authorization and publication metadata."""

from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException, ForbiddenException
from gpustack.monitoring import archive
from gpustack.monitoring.benchmark_payload import encode_payload
from gpustack.schemas.benchmark_monitoring_payload import BenchmarkMonitoringPayload
from tests.monitoring.test_benchmarks import _ctx, _history


@pytest.mark.asyncio
async def test_replay_uses_published_permission_and_size_after_source_changes():
    history = _history()
    context = history.context.model_dump(mode='json')
    context['instances'] = [
        dict(id=id, name=f'instance-{id}', worker_id=3, worker_ids=[3], gpu_indexes=[0])
        for id in (12, 13)
    ]
    package = encode_payload({'context': context, 'scopes': {}})
    benchmark = SimpleNamespace(
        id=7, run_id='replay', owner_principal_id=4, cluster_id=1
    )
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    try:
        async with engine.begin() as conn:
            await conn.run_sync(BenchmarkMonitoringPayload.__table__.create)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add(
                BenchmarkMonitoringPayload(
                    benchmark_id=7,
                    run_id='replay',
                    owner_principal_id=4,
                    state='ready',
                    sealed=True,
                    write_seq=3,
                    payload=package.data,
                    payload_sha256=package.sha256,
                    compressed_bytes=package.compressed_bytes,
                    uncompressed_bytes=package.uncompressed_bytes,
                    hardware_visible=False,
                    snapshot=history.snapshot.model_dump(mode='json'),
                )
            )
            await session.commit()
        async with AsyncSession(engine) as session:
            response = await archive.read_archive_context(session, _ctx(), benchmark)
        assert response.observation_storage.content_version == '3'
        assert response.observation_storage.compressed_bytes is None
        assert response.resource_status == 'restricted'
        assert response.workers == [] and response.devices == []
        assert all(
            m.worker_id is None and m.worker_ids == [] and m.gpu_indexes == []
            for m in response.instances
        )
        async with AsyncSession(engine) as session:
            with pytest.raises(ForbiddenException):
                await archive.read_archive_resources(session, _ctx(), benchmark)
            with pytest.raises(ConflictException) as err:
                await archive.read_archive_metrics(
                    session, _ctx(), benchmark, content_version='2'
                )
            assert err.value.details['code'] == 'benchmark_archive_content_changed'
        async with AsyncSession(engine) as session:
            current = await session.get(BenchmarkMonitoringPayload, 7)
            current.hardware_visible = True
            await session.commit()
            response = await archive.read_archive_context(session, _ctx(), benchmark)
            assert response.workers[0].name == 'secret-worker'
            assert (
                response.observation_storage.compressed_bytes
                == package.compressed_bytes
            )
            phase = await archive.read_archive_phase_observations(
                session, _ctx(), benchmark, phase_ids=['128:0']
            )
            assert phase['content_version'] == '3'
            assert (
                phase['phases']['128:0']['runtime'].reason
                == 'archive_scope_unavailable'
            )
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    'prometheus_url,source_interval,request_step,expected',
    [
        (None, None, 5, 5),
        (None, 1, 1, 5),
        ('https://prometheus.example', 30, 5, 30),
        ('https://prometheus.example', 10, 30, 30),
    ],
)
def test_capture_enrollment_respects_source_resolution(
    monkeypatch, prometheus_url, source_interval, request_step, expected
):
    from unittest.mock import Mock

    from gpustack.schemas.benchmark import Benchmark, BenchmarkSnapshot

    monkeypatch.setattr(
        archive,
        'get_global_config',
        lambda: SimpleNamespace(
            prometheus_url=prometheus_url,
            benchmark_archive_sample_step_seconds=request_step,
            benchmark_archive_source_interval_seconds=source_interval,
        ),
    )
    benchmark = Benchmark(
        id=7,
        name='run',
        model_id=9,
        run_id='new-run',
        owner_principal_id=4,
        snapshot=BenchmarkSnapshot(monitoring=_history().snapshot),
    )
    session = Mock()
    archive.enroll_archive(session, benchmark)
    row = session.add.call_args.args[0]
    assert row.benchmark_id == 7 and row.run_id == 'new-run'
    assert row.plan['step'] == expected
    assert row.plan['rate_window'] == max(75, 4 * (source_interval or 5))
    assert row.state == 'pending'


@pytest.mark.asyncio
async def test_worker_updates_cannot_backfill_preexisting_benchmark(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    session = Mock()
    lock = AsyncMock(return_value=None)
    monkeypatch.setattr(archive, 'locked_payload', lock)
    await archive.update_archive_snapshot(session, SimpleNamespace(id=7, run_id='old'))
    lock.assert_awaited_once_with(session, 7)
    session.add.assert_not_called()


@pytest.mark.asyncio
async def test_archive_status_and_completion_respect_payload_too_large_stop():
    from gpustack.monitoring.benchmark_payload import _TERMINAL_RETRY_AT
    from gpustack.schemas.benchmark import BenchmarkSnapshot, BenchmarkStateEnum

    history = _history()
    package = encode_payload(
        {'context': history.context.model_dump(mode='json'), 'scopes': {}}
    )
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    try:
        async with engine.begin() as conn:
            await conn.run_sync(BenchmarkMonitoringPayload.__table__.create)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            # Saved partial archive stopped after hitting archive_payload_too_large
            session.add(
                BenchmarkMonitoringPayload(
                    benchmark_id=10,
                    run_id='run-partial',
                    owner_principal_id=4,
                    state='partial',
                    data_coverage='partial',
                    capture_complete=False,
                    sealed=True,
                    repair_requested=False,
                    write_seq=1,
                    payload=package.data,
                    payload_sha256=package.sha256,
                    compressed_bytes=package.compressed_bytes,
                    uncompressed_bytes=package.uncompressed_bytes,
                    last_error='archive_payload_too_large',
                    retry_at=_TERMINAL_RETRY_AT,
                    snapshot=history.snapshot.model_dump(mode='json'),
                )
            )
            # No saved archive stopped after hitting archive_payload_too_large
            session.add(
                BenchmarkMonitoringPayload(
                    benchmark_id=11,
                    run_id='run-failed',
                    owner_principal_id=4,
                    state='failed',
                    data_coverage='none',
                    capture_complete=False,
                    sealed=True,
                    repair_requested=False,
                    write_seq=0,
                    last_error='archive_payload_too_large',
                    retry_at=_TERMINAL_RETRY_AT,
                    snapshot=history.snapshot.model_dump(mode='json'),
                )
            )
            await session.commit()

        partial_benchmark = SimpleNamespace(
            id=10,
            run_id='run-partial',
            owner_principal_id=4,
            cluster_id=1,
            state=BenchmarkStateEnum.COMPLETED,
            target_mode='model',
            snapshot=BenchmarkSnapshot(monitoring=history.snapshot),
        )
        failed_benchmark = SimpleNamespace(
            id=11,
            run_id='run-failed',
            owner_principal_id=4,
            cluster_id=1,
            state=BenchmarkStateEnum.COMPLETED,
            target_mode='model',
            snapshot=BenchmarkSnapshot(monitoring=history.snapshot),
        )

        async with AsyncSession(engine, expire_on_commit=False) as session:
            partial_status = await archive.archive_status(
                session, _ctx(), partial_benchmark
            )
            failed_status = await archive.archive_status(
                session, _ctx(), failed_benchmark
            )
            assert partial_status['state'] == 'partial'
            assert partial_status['content_version'] == '1'
            assert partial_status['last_error'] == 'archive_payload_too_large'
            assert partial_status['sealed'] is True
            assert failed_status['state'] == 'failed'
            assert failed_status['content_version'] is None
            assert failed_status['last_error'] == 'archive_payload_too_large'
            assert failed_status['sealed'] is True

            # Completion path must leave both stopped archives out of the queue.
            await archive.update_archive_snapshot(
                session, partial_benchmark, results=[]
            )
            await archive.update_archive_snapshot(session, failed_benchmark, results=[])
            await session.commit()

        async with AsyncSession(engine) as session:
            for benchmark_id in (10, 11):
                row = await session.get(BenchmarkMonitoringPayload, benchmark_id)
                assert row.sealed is True
                assert row.repair_requested is False
                assert row.finalize_requested_at is None
                assert row.retry_at == _TERMINAL_RETRY_AT
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_mid_run_payload_too_large_refreshes_snapshot_for_manual_retry():
    from gpustack.monitoring.benchmark_payload import _TERMINAL_RETRY_AT
    from gpustack.schemas.benchmark import BenchmarkSnapshot, BenchmarkStateEnum
    from gpustack.server.benchmark_monitoring_archiver import frozen_history

    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as conn:
        await conn.run_sync(BenchmarkMonitoringPayload.metadata.create_all)

    def _stage(seq, start, end):
        return SimpleNamespace(
            input_tokens=128,
            sequence=seq,
            rate=float(seq),
            raw_metrics={
                'scheduler_metrics': {
                    'measure_start_time': start,
                    'measure_end_time': end,
                    'request_start_time': start,
                    'request_end_time': end,
                }
            },
        )

    try:
        history = _history()
        stage1 = _stage(1, 1000.0, 1010.0)
        stage2 = _stage(2, 1010.0, 1020.0)

        running_benchmark = SimpleNamespace(
            id=12,
            run_id='run-mid-stop',
            owner_principal_id=4,
            cluster_id=1,
            state=BenchmarkStateEnum.RUNNING,
            target_mode='model',
            snapshot=BenchmarkSnapshot(monitoring=history.snapshot),
            load_type=None,
            request_rate=None,
            concurrency=None,
            stages=None,
            auto_tune=False,
        )
        initial_snapshot = archive._capture_snapshot(
            running_benchmark, history.snapshot, [stage1]
        )

        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add(
                BenchmarkMonitoringPayload(
                    benchmark_id=12,
                    run_id='run-mid-stop',
                    owner_principal_id=4,
                    state='failed',
                    data_coverage='none',
                    capture_complete=False,
                    sealed=True,
                    repair_requested=False,
                    write_seq=0,
                    snapshot_seq=1,
                    fencing_token=2,
                    last_error='archive_payload_too_large',
                    retry_at=_TERMINAL_RETRY_AT,
                    snapshot=initial_snapshot,
                )
            )
            await session.commit()

        completed_benchmark = SimpleNamespace(
            id=12,
            run_id='run-mid-stop',
            owner_principal_id=4,
            cluster_id=1,
            state=BenchmarkStateEnum.COMPLETED,
            target_mode='model',
            snapshot=BenchmarkSnapshot(monitoring=history.snapshot),
            load_type=None,
            request_rate=None,
            concurrency=None,
            stages=None,
            auto_tune=False,
        )

        async with AsyncSession(engine, expire_on_commit=False) as session:
            await archive.update_archive_snapshot(
                session, completed_benchmark, results=[stage1, stage2]
            )
            await session.commit()

        async with AsyncSession(engine, expire_on_commit=False) as session:
            row = await session.get(BenchmarkMonitoringPayload, 12)
            assert row.snapshot['state'] == 'completed'
            assert len(row.snapshot['results']) == 2
            assert row.snapshot_seq == 2
            assert row.sealed is True
            assert row.retry_at == _TERMINAL_RETRY_AT
            assert row.lease_owner is None and row.lease_until == 0
            assert row.fencing_token == 2
            assert row.finalize_requested_at is None
            assert row.repair_requested is False

            # Manual retry later must see the terminal completed snapshot and both stages.
            status = await archive.retry_archive(session, _ctx(), completed_benchmark)
            assert status['state'] == 'finalizing'
            assert status['last_error'] is None

        async with AsyncSession(engine) as session:
            row = await session.get(BenchmarkMonitoringPayload, 12)
            assert row.repair_requested is True
            assert row.retry_at == 0
            assert row.last_error is None
            rebuilt = frozen_history(
                SimpleNamespace(id=12, state=row.snapshot['state']),
                row.snapshot,
                [SimpleNamespace(**r) for r in row.snapshot['results']],
                now=10000.0,
            )
            assert len(rebuilt.context.stages) == 2
            assert rebuilt.context.run_window.start == 1000.0
            assert rebuilt.context.run_window.end == 1020.0
    finally:
        await engine.dispose()
