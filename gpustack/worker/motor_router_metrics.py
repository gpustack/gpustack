from math import isfinite

from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.metrics_core import Metric
from prometheus_client.samples import Sample

_NATIVE_INGRESS_COUNTER = "motor:router_received_requests"
_NATIVE_ENDPOINT_STATE = "motor:endpoint_state"
_NATIVE_UPSTREAM_HEALTH = "motor:router_upstream_health"
_NATIVE_ROLES = frozenset({"prefill", "decode", "encode", "union"})

_ROUTER_REQUESTS = "gpustack:pd_router_requests"
_ROUTER_REQUESTS_HELP = (
    "Requests the router handled, aggregated by route. The coarse denominator, "
    "used when no per-worker counter exists."
)
_UPSTREAM_HEALTH = (
    "gpustack:motor_router_upstream_health",
    "Whether the Motor scheduler considers this routable upstream endpoint healthy.",
)
_ENDPOINT_GAUGES = {
    "request_count": (
        "gpustack:motor_router_endpoint_inflight_requests",
        "Inference requests Motor has allocated to this endpoint and not yet released.",
    ),
    "fresh_load": (
        "gpustack:motor_router_endpoint_load_score",
        "Current load-balance score Motor computes for this endpoint.",
    ),
}


def add_motor_router_metric(
    unified_metrics: dict[str, Metric],
    family: Metric,
    sample: Sample,
    router_labels: dict[str, str],
) -> None:
    """Export the supported Motor Router metrics under Worker-owned labels."""
    if not isfinite(sample.value):
        return
    if family.name == _NATIVE_INGRESS_COUNTER and family.type == "counter":
        if sample.labels or not _is_request_count(sample.value):
            return
        if _ROUTER_REQUESTS not in unified_metrics:
            unified_metrics[_ROUTER_REQUESTS] = CounterMetricFamily(
                _ROUTER_REQUESTS, _ROUTER_REQUESTS_HELP
            )
        unified_metrics[_ROUTER_REQUESTS].add_sample(
            f"{_ROUTER_REQUESTS}_total", router_labels, sample.value, sample.timestamp
        )
        return
    if family.type != "gauge":
        return
    gauge = _endpoint_gauge(family.name, sample)
    if gauge is None:
        return
    native = sample.labels
    instance_id = native.get("instance_id", "")
    endpoint_id = native.get("endpoint_id", "")
    native_role = native.get("role")
    if not (
        instance_id.isascii()
        and instance_id.isdecimal()
        and endpoint_id.isascii()
        and endpoint_id.isdecimal()
        and native_role in _NATIVE_ROLES
    ):
        return
    name, description = gauge
    if name not in unified_metrics:
        unified_metrics[name] = GaugeMetricFamily(name, description)
    labels = {
        **router_labels,
        "instance_id": instance_id,
        "endpoint_id": endpoint_id,
        "native_role": native_role,
    }
    unified_metrics[name].add_sample(name, labels, sample.value, sample.timestamp)


def _is_request_count(value: float) -> bool:
    return value >= 0 and int(value) == value


def _endpoint_gauge(family_name: str, sample: Sample):
    if family_name == _NATIVE_UPSTREAM_HEALTH and sample.value in (0, 1):
        return _UPSTREAM_HEALTH
    if family_name == _NATIVE_ENDPOINT_STATE:
        stat = sample.labels.get("stat")
        if stat != "request_count" or _is_request_count(sample.value):
            return _ENDPOINT_GAUGES.get(stat)
    return None
