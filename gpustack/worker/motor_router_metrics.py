from collections.abc import Mapping
from math import isfinite

from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.metrics_core import Metric
from prometheus_client.samples import Sample

_NATIVE_INGRESS_COUNTER = "motor:router_received_requests"
_NATIVE_ENDPOINT_STATE = "motor:endpoint_state"
_NATIVE_UPSTREAM_HEALTH = "motor:router_upstream_health"
_NATIVE_ROLES = frozenset({"prefill", "decode", "encode", "union"})
# In PD / EPD deployments every inference request is allocated to a prefill
# (or union) endpoint once at entry; decode and encode allocations must not be
# summed on top or each request would be counted multiple times.
_INGRESS_ENDPOINT_ROLES = frozenset({"prefill", "union"})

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


def has_motor_router_ingress_counter(metrics: Mapping[str, Metric]) -> bool:
    """Return whether a Motor scrape includes a valid native ingress counter."""
    family = metrics.get(_NATIVE_INGRESS_COUNTER)
    if family is None or family.type != "counter":
        return False
    value_names = {_NATIVE_INGRESS_COUNTER, f"{_NATIVE_INGRESS_COUNTER}_total"}
    return any(
        sample.name in value_names
        and not sample.labels
        and isfinite(sample.value)
        and _is_request_count(sample.value)
        for sample in family.samples
    )


def add_motor_router_metric(
    unified_metrics: dict[str, Metric],
    family: Metric,
    sample: Sample,
    router_labels: dict[str, str],
    *,
    allow_endpoint_request_fallback: bool = True,
) -> None:
    """Export the supported Motor Router metrics under Worker-owned labels."""
    if not isfinite(sample.value):
        return
    if family.name == _NATIVE_INGRESS_COUNTER and family.type == "counter":
        if sample.labels or not _is_request_count(sample.value):
            return
        _add_router_request_sample(
            unified_metrics, router_labels, sample.value, sample.timestamp
        )
        return
    if family.type != "gauge":
        return
    if (
        allow_endpoint_request_fallback
        and family.name == _NATIVE_ENDPOINT_STATE
        and sample.labels.get("stat") == "total_cnt"
    ):
        endpoint_labels = _endpoint_labels(
            router_labels, sample.labels, roles=_INGRESS_ENDPOINT_ROLES
        )
        if endpoint_labels is not None and _is_request_count(sample.value):
            _add_router_request_sample(
                unified_metrics, endpoint_labels, sample.value, sample.timestamp
            )
        return
    gauge = _endpoint_gauge(family.name, sample)
    if gauge is None:
        return
    endpoint_labels = _endpoint_labels(
        router_labels, sample.labels, roles=_NATIVE_ROLES
    )
    if endpoint_labels is None:
        return
    name, description = gauge
    if name not in unified_metrics:
        unified_metrics[name] = GaugeMetricFamily(name, description)
    unified_metrics[name].add_sample(
        name, endpoint_labels, sample.value, sample.timestamp
    )


def _add_router_request_sample(
    unified_metrics: dict[str, Metric],
    labels: dict[str, str],
    value: float,
    timestamp,
) -> None:
    if _ROUTER_REQUESTS not in unified_metrics:
        unified_metrics[_ROUTER_REQUESTS] = CounterMetricFamily(
            _ROUTER_REQUESTS, _ROUTER_REQUESTS_HELP
        )
    unified_metrics[_ROUTER_REQUESTS].add_sample(
        f"{_ROUTER_REQUESTS}_total", labels, value, timestamp
    )


def _endpoint_labels(
    router_labels: dict[str, str],
    native: Mapping[str, str],
    *,
    roles: frozenset[str],
) -> dict[str, str] | None:
    instance_id = native.get("instance_id", "")
    endpoint_id = native.get("endpoint_id", "")
    native_role = native.get("role")
    if not (
        instance_id.isascii()
        and instance_id.isdecimal()
        and endpoint_id.isascii()
        and endpoint_id.isdecimal()
        and native_role in roles
    ):
        return None
    return {
        **router_labels,
        "instance_id": instance_id,
        "endpoint_id": endpoint_id,
        "native_role": native_role,
    }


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
