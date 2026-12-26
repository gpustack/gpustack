"""Inference requests this Server forwards to model instances itself.

Most inference traffic goes from the gateway to the instances and is counted
there. Requests the Server forwards (no gateway, the assistant, benchmarks)
pass no gateway filter, so they are counted here, under the same two notions:
how many are unfinished, and how many were ever started.

A plugin may forward requests in a process of its own that nobody scrapes. The
Server that runs such a process publishes its counts together with its own.
"""

import threading
from collections import Counter
from contextlib import contextmanager
from typing import Dict, Iterator, Mapping, Tuple

from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

from gpustack.utils.name import metric_name

_LABELS = ["model_id", "model_instance_id"]

# (model id, instance id)
Replica = Tuple[int, int]

# A scrape reads in another thread than the one that serves the requests.
_lock = threading.Lock()

_inflight: "Counter[Replica]" = Counter()
_started: "Counter[Replica]" = Counter()
# By the name of another process, what it said last.
_others: Dict[str, Tuple["Counter[Replica]", "Counter[Replica]"]] = {}
# What processes that are gone had started. A counter must never go back.
_retired: "Counter[Replica]" = Counter()


def proxied_requests() -> "Tuple[Counter[Replica], Counter[Replica]]":
    """How many requests this process has unfinished, and ever started."""
    with _lock:
        return Counter(_inflight), Counter(_started)


def publish_for(
    process: str, inflight: Mapping[Replica, int], started: Mapping[Replica, int]
) -> None:
    """Publish what another process counted since it began, until :func:`retire`."""
    with _lock:
        _others[process] = (Counter(inflight), Counter(started))


def retire(process: str) -> None:
    """Stop counting the unfinished requests of a process that is gone."""
    with _lock:
        _, started = _others.pop(process, (None, Counter()))
        _retired.update(started)


@contextmanager
def count_proxied_request(model_id: int, instance_id: int) -> Iterator[None]:
    """Count one request from its dispatch until its response has ended.

    For a streamed response that is the end of the stream, so this has to wrap
    the generator's body and not the code that builds the response.
    """
    key = (model_id, instance_id)
    with _lock:
        _started[key] += 1
        _inflight[key] += 1
    try:
        yield
    finally:
        with _lock:
            _inflight[key] -= 1


class ProxyMetricsCollector(Collector):
    """Expose the counts; a pair stays listed at 0 once it was used."""

    def collect(self) -> Iterator[Metric]:
        inflight = GaugeMetricFamily(
            metric_name("server_proxy_inflight_requests"),
            "Unfinished inference requests forwarded by the Server itself",
            labels=_LABELS,
        )
        started = CounterMetricFamily(
            metric_name("server_proxy_requests"),
            "Inference requests forwarded by the Server itself",
            labels=_LABELS,
        )
        with _lock:
            ever, unfinished = _started + _retired, Counter(_inflight)
            for process_inflight, process_started in _others.values():
                ever.update(process_started)
                unfinished.update(process_inflight)
        # Another process may say that it has a request before it says that it
        # started one.
        for key in ever.keys() | unfinished.keys():
            labels = [str(value) for value in key]
            started.add_metric(labels, ever[key])
            inflight.add_metric(labels, unfinished[key])
        yield GaugeMetricFamily(
            metric_name("server_proxy_tracking"),
            "Present on every Server that counts the requests it forwards",
            value=1,
        )
        yield inflight
        yield started
