"""Requests the Server forwards itself are counted until their response ends."""

import asyncio
import sys
import threading
from contextlib import aclosing

import pytest

from gpustack.exporter.proxy_metrics import (
    ProxyMetricsCollector,
    count_proxied_request,
    proxied_requests,
    publish_for,
    retire,
)
from gpustack.routes.openai import _counted_stream


def _counts(model_id, instance_id):
    labels = {"model_id": str(model_id), "model_instance_id": str(instance_id)}
    values = {
        sample.name.removeprefix("gpustack:server_proxy_"): sample.value
        for metric in ProxyMetricsCollector().collect()
        for sample in metric.samples
        if sample.labels == labels
    }
    return values.get("inflight_requests"), values.get("requests_total")


async def _chunks(count):
    for _ in range(count):
        yield b"data", {}, 200


def test_the_marker_is_there_before_any_request():
    names = [m.name for m in ProxyMetricsCollector().collect() if m.samples]
    assert "gpustack:server_proxy_tracking" in names


@pytest.mark.asyncio
async def test_a_stream_counts_until_its_last_chunk():
    stream = _counted_stream(901, 1, _chunks(2))
    assert _counts(901, 1) == (None, None)
    async for _ in stream:
        assert _counts(901, 1) == (1, 1)
    assert _counts(901, 1) == (0, 1)


@pytest.mark.asyncio
async def test_a_stream_that_is_abandoned_or_fails_is_given_back():
    async with aclosing(_counted_stream(902, 1, _chunks(5))) as stream:
        await anext(stream)
        assert _counts(902, 1) == (1, 1)
    assert _counts(902, 1) == (0, 1)

    async def broken():
        yield b"data", {}, 200
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        async for _ in _counted_stream(902, 1, broken()):
            pass
    assert _counts(902, 1) == (0, 2)


def test_what_another_process_forwards_is_added_to_the_own_requests():
    with count_proxied_request(903, 1):
        publish_for("other", {(903, 1): 2}, {(903, 1): 5, (903, 2): 1})
        assert _counts(903, 1) == (3, 6)
        assert _counts(903, 2) == (0, 1)
        inflight, started = proxied_requests()
        assert (inflight[903, 1], started[903, 1]) == (1, 1)
    retire("other")


def test_a_first_request_shows_before_it_counts_as_started():
    publish_for("other", {(905, 1): 1}, {})
    assert _counts(905, 1) == (1, 0)
    retire("other")


def test_a_process_that_is_gone_leaves_nothing_unfinished_but_its_total():
    """The total is a counter: one that went back would look like new requests."""
    publish_for("first", {(904, 1): 2}, {(904, 1): 5})
    retire("first")
    retire("first")
    assert _counts(904, 1) == (0, 5)
    publish_for("second", {(904, 1): 1}, {(904, 1): 1})
    assert _counts(904, 1) == (1, 6)
    retire("second")


def test_a_scrape_can_run_while_requests_come_in():
    failures = []
    done = threading.Event()

    def scrape():
        while not done.is_set():
            try:
                list(ProxyMetricsCollector().collect())
            except RuntimeError as e:
                failures.append(e)
                return

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    scraper = threading.Thread(target=scrape)
    scraper.start()
    try:
        for instance_id in range(3000):
            with count_proxied_request(909, instance_id):
                pass
    finally:
        done.set()
        scraper.join()
        sys.setswitchinterval(interval)
    assert not failures
