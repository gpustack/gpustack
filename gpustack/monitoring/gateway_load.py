"""What the gateway says about the requests each model instance is serving.

Every gateway process publishes its unfinished and started requests per
upstream service, and every Server the ones it forwards itself. Both also
publish a marker series for as long as they count, because a count does not
exist before its first request: only next to a fresh marker does a missing
count mean zero.

The gateway's counts per instance are Envoy's own, which it frees with the
instance. They begin when a request is sent on. One that has chosen an instance
while its body is still being uploaded is only known by its deployment, and
counts as load of each instance. So does every request of a gateway that shows no
counts of Envoy: it has sent nothing on so far, or was set up to leave them out.

Whoever else forwards requests to the instances says so through a source of its
own, see :func:`add_request_source`.
"""

import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Awaitable, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import aiohttp

from gpustack.config.config import get_global_config
from gpustack.monitoring.prometheus import prometheus_url, query_instant
from gpustack.schemas.config import GatewayModeEnum

logger = logging.getLogger(__name__)

# Published by the gpustack-lb plugin. The label `ai_cluster` holds
# "model-<model id>" for a deployment, or the service name of its entry.
GATEWAY_TRACKING = "gpustack_upstream_model_lb_tracking"
GATEWAY_ORIGIN_INFLIGHT = "gpustack_upstream_model_lb_origin_inflight"
GATEWAY_FALLBACK_INFLIGHT = "gpustack_upstream_model_lb_fallback_inflight"
GATEWAY_ORIGIN_STARTED = "gpustack_upstream_model_lb_origin_started"
GATEWAY_FALLBACK_STARTED = "gpustack_upstream_model_lb_fallback_started"
GATEWAY_ORIGIN_REJECTED = "gpustack_upstream_model_lb_origin_rejected"
GATEWAY_UPSTREAM_INFLIGHT = "gpustack_upstream_model_lb_upstream_inflight"
GATEWAY_UPSTREAM_STARTED = "gpustack_upstream_model_lb_upstream_started"
GATEWAY_UPLOADING = "gpustack_upstream_model_lb_uploading_inflight"
# Published by Envoy itself. The label `cluster_name` holds
# "outbound|<port>||<service name>".
ENVOY_ACTIVE = "envoy_cluster_upstream_rq_active"
ENVOY_PENDING = "envoy_cluster_upstream_rq_pending_active"
ENVOY_STARTED = "envoy_cluster_upstream_rq_total"
# Published by gpustack.exporter.proxy_metrics.
SERVER_TRACKING = "gpustack:server_proxy_tracking"
SERVER_INFLIGHT = "gpustack:server_proxy_inflight_requests"
SERVER_STARTED = "gpustack:server_proxy_requests_total"

GATEWAY_UP = 'up{higress=~".+"}'
"""Scrape health of the gateways the platform's own Prometheus knows."""

SAMPLE_FRESHNESS_SECONDS = 15.0
"""Three times the scrape interval."""

_WINDOW_SECONDS = 60

_CLUSTER_PREFIX = "outbound[|][0-9]+[|][|]"
_ENVOY = (ENVOY_ACTIVE, ENVOY_PENDING, ENVOY_STARTED)
# What a gateway says about a deployment as a whole.
_BY_DEPLOYMENT = (
    GATEWAY_ORIGIN_INFLIGHT,
    GATEWAY_FALLBACK_INFLIGHT,
    GATEWAY_ORIGIN_STARTED,
    GATEWAY_FALLBACK_STARTED,
)
_UNFINISHED = (
    ENVOY_ACTIVE,
    ENVOY_PENDING,
    GATEWAY_UPLOADING,
    GATEWAY_ORIGIN_INFLIGHT,
    GATEWAY_FALLBACK_INFLIGHT,
    SERVER_INFLIGHT,
)


class GatewayLoadStatus(str, Enum):
    KNOWN = "known"
    # A source that counts could not be read just now. It may be busy.
    UNKNOWN = "unknown"
    # Nothing in this installation counts requests per instance.
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class GatewayLoad:
    """Requests one instance is serving, as counted on their way to it."""

    status: GatewayLoadStatus
    in_flight: float = 0.0
    quiet_since: float = 0.0
    """Unix time since when it was without work and received none."""
    observed_at: float = 0.0
    """Unix time of the oldest reading the answer rests on."""
    reason: Optional[str] = field(default=None, compare=False)
    """Which source is missing, for the log. None if the load is known."""


UNKNOWN = GatewayLoad(GatewayLoadStatus.UNKNOWN)
UNAVAILABLE = GatewayLoad(GatewayLoadStatus.UNAVAILABLE)


def gateway_enabled() -> bool:
    return get_global_config().gateway_mode != GatewayModeEnum.disabled


def instance_services_pattern(model_id: int, instance_ids: Iterable[int]) -> str:
    """PromQL regex for the service names of these instances' endpoints.

    The first group captures the instance id.
    """
    # The names ModelInstanceEndpoint.registry_name and model_instance_registry
    # give: ranks and hybrid workers have a suffix of their own.
    ids = "|".join(str(i) for i in sorted(set(instance_ids)))
    return rf"model-{model_id}-({ids})(-dp[0-9]+|-w[0-9]+)?[.](static|dns)"


RequestSource = Callable[[int], Awaitable[Optional[Mapping[int, int]]]]
"""Tells how many requests somebody has unfinished with each instance of a
deployment, given the deployment's id. None when that is not known."""

_sources: List[RequestSource] = []


def add_request_source(source: RequestSource) -> Callable[[], None]:
    """Have the requests of ``source`` count as load. Returns what undoes it.

    It is asked anew for every reading, so unlike a scraped count its answer is
    never old. A source that fails keeps every instance from being taken for idle.
    """
    _sources.append(source)

    def remove() -> None:
        # All of them may have been taken away before.
        if source in _sources:
            _sources.remove(source)

    return remove


def forget_request_sources() -> None:
    """Take all of them away again."""
    _sources.clear()


async def read_source_counts(model_id: int) -> Optional[Dict[int, int]]:
    """How many requests the sources have unfinished with each instance.

    Unlike what is read from Prometheus this is true for the moment. Without a source
    it is empty.

    Returns:
        None if one of them does not know.
    """
    totals: Dict[int, int] = {}
    for source in list(_sources):
        try:
            counts = await source(model_id)
        except Exception as e:
            logger.warning(
                "Cannot read the requests to model %s: %s", model_id, type(e).__name__
            )
            counts = None
        if counts is None:
            return None
        for instance_id, count in counts.items():
            totals[instance_id] = totals.get(instance_id, 0) + count
    return totals


async def read_gateway_loads(
    model_id: int, instance_ids: Iterable[int]
) -> Dict[int, GatewayLoad]:
    """Read the load of each instance, from Prometheus and all other sources.

    What a source reports may be published to Prometheus as well, and counts
    twice then. Callers ask whether there is any load, not how much.
    """
    instance_ids = list(instance_ids)
    loads = await _read_published(model_id, instance_ids)
    counts = await read_source_counts(model_id) if instance_ids else {}
    if counts is None:
        unknown = _unknown("whoever else forwards requests could not be asked")
        return {instance_id: unknown for instance_id in instance_ids}
    for instance_id in instance_ids:
        count = counts.get(instance_id, 0)
        load = loads[instance_id]
        if count and load.status != GatewayLoadStatus.UNKNOWN:
            loads[instance_id] = replace(
                load,
                status=GatewayLoadStatus.KNOWN,
                in_flight=load.in_flight + count,
            )
    return loads


async def _read_published(
    model_id: int, instance_ids: List[int]
) -> Dict[int, GatewayLoad]:
    base_url = prometheus_url()
    if base_url is None or not instance_ids:
        return {instance_id: UNAVAILABLE for instance_id in instance_ids}
    services = instance_services_pattern(model_id, instance_ids)
    ids = "|".join(str(i) for i in instance_ids)
    window = f"[{_WINDOW_SECONDS}s]"
    now = time.time()
    try:
        async with aiohttp.ClientSession() as client:
            (reporting, tracking), clusters, gateway, deployment, server = (
                await asyncio.gather(
                    _read_reporting(client, base_url, now),
                    _read(
                        client,
                        base_url,
                        f'count by (job, instance) ({ENVOY_STARTED}'
                        '{cluster_name=~"outbound[|].*"})',
                        now,
                    ),
                    _read(
                        client,
                        base_url,
                        f'{{__name__=~"{ENVOY_ACTIVE}|{ENVOY_PENDING}|{ENVOY_STARTED}",'
                        f'cluster_name=~"{_CLUSTER_PREFIX}{services}"}}{window}',
                        now,
                    ),
                    _read(
                        client,
                        base_url,
                        f'{{__name__=~"{"|".join((GATEWAY_UPLOADING, *_BY_DEPLOYMENT))}",'
                        f'ai_cluster="model-{model_id}"}}{window}',
                        now,
                    ),
                    _read(
                        client,
                        base_url,
                        f'{{__name__=~"{SERVER_INFLIGHT}|{SERVER_STARTED}",'
                        f'model_id="{model_id}",model_instance_id=~"{ids}"}}{window}',
                        now,
                    ),
                )
            )
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
        logger.debug("Cannot read the gateway load of model %s: %s", model_id, e)
        unknown = _unknown(f"Prometheus could not be read ({type(e).__name__})")
        return {instance_id: unknown for instance_id in instance_ids}
    if reporting.status != GatewayLoadStatus.KNOWN:
        return {instance_id: reporting for instance_id in instance_ids}

    service_pattern = re.compile(_CLUSTER_PREFIX + services)
    shared = _counts_by_deployment(deployment, clusters)
    own: Dict[int, List[_Series]] = {
        instance_id: list(shared) for instance_id in instance_ids
    }
    for series in gateway:
        match = service_pattern.fullmatch(series.labels.get("cluster_name", ""))
        if match:
            own[int(match.group(1))].append(series)
    for series in server:
        own[int(series.labels["model_instance_id"])].append(series)
    return {
        instance_id: _evaluate(tracking, series) for instance_id, series in own.items()
    }


async def read_reporting_status(
    client: aiohttp.ClientSession, base_url: str, now: float
) -> GatewayLoadStatus:
    """Whether every source that counts requests is reporting right now.

    Raises:
        ValueError, aiohttp.ClientError: Prometheus gave no usable answer.
    """
    reporting, _ = await _read_reporting(client, base_url, now)
    return reporting.status


async def _read_reporting(
    client: aiohttp.ClientSession, base_url: str, now: float
) -> Tuple[GatewayLoad, "List[_Series]"]:
    markers = f'{{__name__=~"{GATEWAY_TRACKING}|{SERVER_TRACKING}"}}'
    tracking, up = await asyncio.gather(
        _read(client, base_url, f"{markers}[{_WINDOW_SECONDS}s]", now),
        _read(client, base_url, f"{GATEWAY_UP}[{_WINDOW_SECONDS}s]", now),
    )
    reporting = _reporting_status(tracking, up, now)
    if reporting.status == GatewayLoadStatus.UNAVAILABLE and _reports_all(
        await _read(client, base_url, f"count_over_time({markers}[1h])", now)
    ):
        # What reported lately is out of sight, not absent.
        reporting = _unknown(
            f"nothing was heard from {_missing_kinds(tracking)} for {_WINDOW_SECONDS} s"
        )
    return reporting, tracking


@dataclass(frozen=True)
class _Series:
    labels: Dict[str, str]
    samples: List[Tuple[float, float]]

    @property
    def name(self) -> str:
        return self.labels.get("__name__", "")

    @property
    def reporter(self) -> Tuple[Optional[str], Optional[str]]:
        return self.labels.get("job"), self.labels.get("instance")


async def _read(
    client: aiohttp.ClientSession, base_url: str, query: str, at: float
) -> List[_Series]:
    series = []
    for entry in await query_instant(client, base_url, query, at):
        points = entry.get("values") or [entry["value"]]
        samples = [(float(when), float(value)) for when, value in points]
        if not all(math.isfinite(value) for _, value in samples):
            raise ValueError("Non-finite gateway sample")
        series.append(_Series(entry.get("metric") or {}, samples))
    return series


def _unknown(reason: str) -> GatewayLoad:
    return GatewayLoad(GatewayLoadStatus.UNKNOWN, reason=reason)


def _reports_all(tracking: List[_Series]) -> bool:
    """Whether every kind of source this installation needs is among them."""
    return not _missing_kinds(tracking)


def _missing_kinds(tracking: List[_Series]) -> str:
    """The kinds of source this installation needs that are not among them."""
    # count_over_time drops the metric name, and a gateway's marker is the one
    # with a subject.
    needed = ["any gateway", "any Server"] if gateway_enabled() else ["any Server"]
    kinds = {_kind(series) for series in tracking}
    return " and ".join(kind for kind in needed if kind[4:] not in kinds)


def _kind(marker: _Series) -> str:
    return "gateway" if "ai_cluster" in marker.labels else "Server"


def _counts_by_deployment(
    deployment: List[_Series], clusters: List[_Series]
) -> List[_Series]:
    """The counts of a deployment that stand for each of its instances.

    Envoy creates the counts of a cluster with its first request, so one instance
    without any beside others was sent none, or is gone together with its last
    request. A gateway that shows none at all may have sent nothing yet, as one of
    several that gets no traffic, or may have been set up to leave them out. What it
    counts for the deployment is true of both. It leaves out requests that only read.
    """
    showing = {s.reporter for s in clusters}
    return [
        s
        for s in deployment
        if s.name == GATEWAY_UPLOADING or s.reporter not in showing
    ]


def _reporting_status(
    tracking: List[_Series], up: List[_Series], now: float
) -> GatewayLoad:
    if not _reports_all(tracking):
        return UNAVAILABLE
    oldest = now - SAMPLE_FRESHNESS_SECONDS
    for series in tracking:
        when = series.samples[-1][0]
        if when < oldest:
            return _unknown(
                f"the {_kind(series)} {series.reporter[1]} was last read "
                f"{int(now - when)} s ago"
            )
    reporters = {series.reporter for series in tracking}
    for series in up:
        when, healthy = series.samples[-1]
        # A gateway that is down, or runs without the counting plugin, may
        # still be serving requests nobody reports.
        if when < oldest:
            continue
        if not healthy:
            return _unknown(f"the gateway {series.reporter[1]} does not answer")
        if series.reporter not in reporters:
            return _unknown(
                f"the gateway {series.reporter[1]} runs without the plugin that "
                "counts requests"
            )
    return GatewayLoad(GatewayLoadStatus.KNOWN)


def _was_freed(series: _Series, tracking: List[_Series]) -> bool:
    """Whether a gateway stopped publishing this while it went on reporting.

    Envoy frees what it counts for an instance that was removed when the last
    request is done, without a final zero. The two were read by queries of their
    own, which may be one scrape apart, so one more has to show it.
    """
    last = series.samples[-1][0]
    return series.name in _ENVOY and any(
        sum(when > last for when, _ in marker.samples) >= 2
        for marker in tracking
        if marker.reporter == series.reporter
    )


def _evaluate(tracking: List[_Series], own: List[_Series]) -> GatewayLoad:
    observed_at = min(series.samples[-1][0] for series in tracking)
    # Nothing is known about the time before the window, or about the time
    # before a reporter that started within it.
    quiet_since = max(series.samples[0][0] for series in tracking)
    in_flight = 0.0
    for series in own:
        last = series.samples[-1][1]
        if series.name in _UNFINISHED:
            if not _was_freed(series, tracking):
                in_flight += max(0.0, last)
            busy = [when for when, value in series.samples if value > 0]
            if busy:
                quiet_since = max(quiet_since, busy[-1])
            continue
        # The count of started requests moved, or appeared, or was reset.
        unchanged = series.samples[-1][0]
        for when, value in reversed(series.samples):
            if value != last:
                break
            unchanged = when
        quiet_since = max(quiet_since, unchanged)
    return GatewayLoad(
        GatewayLoadStatus.KNOWN,
        in_flight=in_flight,
        quiet_since=quiet_since,
        observed_at=observed_at,
    )
