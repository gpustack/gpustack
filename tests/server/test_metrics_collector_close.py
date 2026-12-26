"""The last write of usage reports before a process ends."""

import asyncio
import logging

import pytest
import pytest_asyncio

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.routes.gateway_metrics import report_gateway_metrics
from gpustack.server import metrics_collector as mc


class Database:
    def __init__(self):
        self.answers = asyncio.Event()
        self.asked = asyncio.Event()
        self.batches = []
        self.failures = 0

    async def store(self, _rollups, details):
        self.batches.append([row.request_id for row in details])
        self.asked.set()
        await self.answers.wait()
        if self.failures:
            self.failures -= 1
            raise RuntimeError("connection lost")


@pytest_asyncio.fixture
async def database(monkeypatch):
    monkeypatch.setattr(mc, "gateway_details_buffer", [])
    monkeypatch.setattr(mc, "gateway_details_by_id", {})
    monkeypatch.setattr(mc, "_writing_by_id", {})
    monkeypatch.setattr(mc, "gateway_buffers_lock", asyncio.Lock())
    monkeypatch.setattr(mc, "_flush_lock", asyncio.Lock())
    monkeypatch.setattr(mc, "_reports_closed", False)
    database = Database()
    monkeypatch.setattr(mc, "store_usage_metrics", database.store)
    return database


def report(request_id):
    return mc.ModelUsageMetrics(model="m", request_id=request_id, model_route_id=1)


@pytest.mark.asyncio
async def test_the_last_write_waits_for_the_one_that_runs(database):
    await mc.accumulate_gateway_metrics([report("a")])
    periodic = asyncio.create_task(mc.flush_gateway_metrics())
    await database.asked.wait()
    await mc.accumulate_gateway_metrics([report("b")])
    closing = asyncio.create_task(mc.close_gateway_metrics())
    await asyncio.sleep(0.01)
    assert database.batches == [["a"]]
    database.answers.set()
    await asyncio.gather(periodic, closing)
    assert database.batches == [["a"], ["b"]]


@pytest.mark.asyncio
async def test_reports_of_a_failed_write_are_part_of_the_last_one(database):
    database.failures = 1
    database.answers.set()
    await mc.accumulate_gateway_metrics([report("a")])
    await mc.flush_gateway_metrics()
    await mc.close_gateway_metrics()
    assert database.batches == [["a"], ["a"]]
    assert mc.gateway_details_buffer == []


@pytest.mark.asyncio
@pytest.mark.parametrize("already_writing", [False, True])
async def test_a_write_that_is_cut_off_is_not_repeated_but_logged(
    database, caplog, already_writing
):
    await mc.accumulate_gateway_metrics([report("a")])
    if already_writing:
        periodic = asyncio.create_task(mc.flush_gateway_metrics())
        await database.asked.wait()
    with caplog.at_level(logging.ERROR, logger=mc.logger.name):
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(mc.close_gateway_metrics(), 0.05)
    if already_writing:
        periodic.cancel()
        await asyncio.gather(periodic, return_exceptions=True)
    assert database.batches == [["a"]]
    assert "with 1 usage report" in caplog.text


@pytest.mark.asyncio
async def test_a_report_that_would_not_be_written_is_refused(database):
    database.answers.set()
    await mc.close_gateway_metrics()
    with pytest.raises(ServiceUnavailableException) as refused:
        await report_gateway_metrics([report("late")])
    assert refused.value.status_code == 503
    assert mc.gateway_details_buffer == []


@pytest.mark.asyncio
async def test_reports_are_refused_but_not_written_without_time_left(database, caplog):
    database.answers.set()
    await mc.accumulate_gateway_metrics([report("a")])
    with caplog.at_level(logging.ERROR, logger=mc.logger.name):
        await mc.close_gateway_metrics(0)
    with pytest.raises(mc.ReportsClosedError):
        await mc.accumulate_gateway_metrics([report("late")])
    assert database.batches == []
    assert "with 1 usage report" in caplog.text


@pytest.mark.asyncio
async def test_the_last_write_ends_with_its_time(database, caplog):
    await mc.accumulate_gateway_metrics([report("a")])
    with caplog.at_level(logging.ERROR, logger=mc.logger.name):
        await mc.close_gateway_metrics(0.05)
    assert database.batches == [["a"]]
    assert "with 1 usage report" in caplog.text
