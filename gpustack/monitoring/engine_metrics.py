"""What an engine tells of its load, read by the Server and by the Worker."""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Mapping, Optional, Tuple

from gpustack.utils.metrics import get_builtin_metrics_config

_RUNNING_METRIC = "gpustack:num_requests_running"
_WAITING_METRIC = "gpustack:num_requests_waiting"
_KV_USAGE_METRIC = "gpustack:kv_cache_usage_ratio"
# Prefills that are done but whose KV a Decode is still fetching.
_HANDOFF_METRIC = "gpustack:pd_prefill_inflight_queue_requests"
_FINISHED_METRICS = frozenset(
    {"gpustack:request_success", "gpustack:requests_processed"}
)
# Requests some engines park outside both queues above.
_PARKED_METRICS = frozenset(
    {
        "gpustack:num_requests_swapped",
        "gpustack:num_requests_grammar_waiting",
        "gpustack:num_requests_paused",
        "gpustack:pd_prefill_bootstrap_queue_requests",
        "gpustack:pd_decode_prealloc_queue_requests",
        "gpustack:pd_decode_transfer_queue_requests",
        _HANDOFF_METRIC,
    }
)


@dataclass(frozen=True)
class ReplicaLoad:
    """What one replica's engine reports about its current work."""

    in_flight: float
    kv_usage: Optional[float] = None
    """Share of the KV cache that is allocated, None when not reported."""
    finished: Tuple[float, ...] = ()
    """Cumulative finished requests of each engine that counts them."""
    waiting: float = 0.0
    """The part of ``in_flight`` that is queued."""
    handoffs: Optional[float] = None
    """The part of ``in_flight`` whose KV a Decode is fetching, None where the
    engine does not count them."""


@lru_cache(maxsize=1)
def _native_metric_names() -> Mapping[str, str]:
    """Engine metric name -> platform metric name, across every engine."""
    wanted = {_RUNNING_METRIC, _WAITING_METRIC, _KV_USAGE_METRIC}
    wanted |= _PARKED_METRICS | _FINISHED_METRICS
    names = {}
    for versions in get_builtin_metrics_config().get("runtime_mapping", {}).values():
        for mapping in (versions or {}).values():
            for native, target in (mapping or {}).items():
                if isinstance(target, str) and target in wanted:
                    names[native] = target
    return names


def parse_replica_load(
    text: str, content_type: Optional[str] = None
) -> Optional[ReplicaLoad]:
    """Read the in-flight request count from an engine's metrics.

    Returns None unless the engine reports both its running and its waiting
    requests: an absent metric says nothing about whether it is idle.
    """
    # Its package starts with the whole Worker, which imports the Server.
    from gpustack.worker.runtime_metrics_client import parse_metrics_text

    names = _native_metric_names()
    totals: Dict[str, float] = {}
    kv_usage: Optional[float] = None
    finished: Optional[float] = None
    for family in parse_metrics_text(text, content_type):
        target = names.get(family.name)
        if target is None:
            continue
        for sample in family.samples:
            if not math.isfinite(sample.value):
                return None
            if target in _FINISHED_METRICS:
                # A counter also publishes the time it was created.
                if not sample.name.endswith("_created"):
                    finished = (finished or 0.0) + sample.value
            elif target == _KV_USAGE_METRIC:
                kv_usage = max(kv_usage or 0.0, sample.value)
            else:
                totals[target] = totals.get(target, 0.0) + sample.value
    if _RUNNING_METRIC not in totals or _WAITING_METRIC not in totals:
        return None
    return ReplicaLoad(
        in_flight=sum(totals.values()),
        kv_usage=kv_usage,
        finished=() if finished is None else (finished,),
        waiting=totals[_WAITING_METRIC],
        handoffs=totals.get(_HANDOFF_METRIC),
    )
