"""Process-wide metrics for client watch-stream rotation.

The generated clients run in both the Worker (where rotation happens) and the
Server (which imports the client package for its own control-plane calls). The
counter lives in this module and is registered by each process's exporter, so
importing a client never touches a registry as a side effect and registering
twice is a no-op.
"""

import threading
from typing import Dict, Iterator, Tuple

from prometheus_client.core import CounterMetricFamily, Metric
from prometheus_client.registry import Collector, CollectorRegistry

from gpustack.utils.name import metric_name

WATCH_ROTATIONS_METRIC = metric_name("watch_rotations_total")
ROTATION_RESULTS = ("swapped", "aborted")

_lock = threading.Lock()
_counts: Dict[Tuple[str, str], int] = {}
_registered_registry_ids = set()


def record_watch_rotation(resource: str, result: str) -> None:
    """Count one rotation attempt for ``resource`` with ``swapped``/``aborted``."""
    if result not in ROTATION_RESULTS:
        raise ValueError(f"unknown watch rotation result: {result}")
    with _lock:
        key = (resource, result)
        _counts[key] = _counts.get(key, 0) + 1


def watch_rotation_counts() -> Dict[Tuple[str, str], int]:
    """Snapshot the rotation counters, mainly for tests and diagnostics."""
    with _lock:
        return dict(_counts)


def reset_watch_rotation_counts() -> None:
    """Clear the counters; tests use this to keep cases independent."""
    with _lock:
        _counts.clear()


class WatchRotationMetricsCollector(Collector):
    """Expose ``gpustack:watch_rotations_total{resource,result}``."""

    def collect(self) -> Iterator[Metric]:
        family = CounterMetricFamily(
            WATCH_ROTATIONS_METRIC,
            "Watch stream rotations completed by this process, by resource "
            "and outcome (swapped or aborted).",
            labels=["resource", "result"],
        )
        for (resource, result), count in watch_rotation_counts().items():
            family.add_metric([resource, result], count)
        yield family


def register_watch_rotation_metrics(registry: CollectorRegistry) -> None:
    """Register the rotation collector at most once per registry."""
    if id(registry) in _registered_registry_ids:
        return
    registry.register(WatchRotationMetricsCollector())
    _registered_registry_ids.add(id(registry))
