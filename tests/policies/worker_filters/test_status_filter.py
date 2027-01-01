import pytest

from gpustack.policies.worker_filters.status_filter import (
    ReportedStatusFilter,
    StatusFilter,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum, WorkerStatus


def _worker(worker_id: int, status):
    return Worker(
        id=worker_id,
        name=f"worker-{worker_id}",
        hostname=f"worker-{worker_id}",
        ip=f"192.0.2.{worker_id}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"worker-uuid-{worker_id}",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        status=status,
    )


class _DeferredStatusWorker:
    id = 1
    name = "deferred"
    state = WorkerStateEnum.READY

    @property
    def status(self):
        raise AssertionError("StatusFilter must not access deferred Worker.status")


@pytest.mark.asyncio
async def test_reported_status_filter_keeps_reported_and_empty_status():
    populated = _worker(1, WorkerStatus.get_default_status())
    empty = _worker(2, WorkerStatus())

    kept, messages = await ReportedStatusFilter().filter([populated, empty])

    assert kept == [populated, empty]
    assert messages == []


@pytest.mark.asyncio
async def test_reported_status_filter_skips_null_status_with_diagnostics():
    healthy = _worker(1, WorkerStatus.get_default_status())
    missing = _worker(2, None)

    kept, messages = await ReportedStatusFilter().filter([healthy, missing])
    assert kept == [healthy]
    assert messages == ["Matched 1/2 workers with reported status."]

    kept_none, messages_none = await ReportedStatusFilter().filter([missing])
    assert kept_none == []
    assert messages_none == ["Matched 0/1 workers with reported status."]


@pytest.mark.asyncio
async def test_status_filter_does_not_access_deferred_status():
    deferred = _DeferredStatusWorker()

    kept, messages = await StatusFilter(None).filter([deferred])

    assert kept == [deferred]
    assert messages == []
