"""Taking interchangeable replicas out of service without cutting requests off.

A replica leaves in one direction: it is marked with ``draining_since``, the
gateway stops sending it work, its in-flight requests finish, and only then is
its runtime stopped. This module answers the two questions that path depends
on -- which replica costs least to remove, and whether a removed one is idle
yet. ``gpustack.server.replica_drain_ops`` owns the writes.

The Prefill and Decode members of an autoscaled PD deployment leave the same
way, with one more thing to wait for: a Prefill that has answered its request
may still hold the KV blocks a Decode has yet to fetch.
"""

import asyncio
import itertools
import logging
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Collection, Dict, Iterable, List, Mapping, Optional
from typing import Sequence, Set, Tuple

import aiohttp
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.monitoring.engine_metrics import (
    _HANDOFF_METRIC,
    ReplicaLoad,
    parse_replica_load,
)
from gpustack.monitoring.gateway_load import GatewayLoad, GatewayLoadStatus
from gpustack.schemas.models import (
    DEFAULT_DRAIN_TIMEOUT_SECONDS,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    RoleNameEnum,
)
from gpustack.schemas.workers import Worker
from gpustack.server.pd.mode_catalog import pd_mode_for_model
from gpustack.utils.metrics import get_builtin_metrics_config
from gpustack.utils.model_instance_workers import (
    ModelInstanceMetricsSource,
    has_model_instance_stop_barrier,
    model_instance_metrics_source_inventory,
)

logger = logging.getLogger(__name__)

# Requests already on their way to a replica when its endpoint was withdrawn
# are invisible to its metrics, so nothing is measured until they have arrived.
DRAIN_PROPAGATION_GRACE_SECONDS = 5.0
DRAIN_SAMPLE_INTERVAL_SECONDS = 3.0
# An engine that refuses new requests only has to be asked whether it is done.
DRAIN_HELD_SAMPLE_INTERVAL_SECONDS = 1.0
# One idle reading can fall between two requests; only consecutive ones count.
DRAIN_IDLE_SAMPLES = 2
# How often the log repeats what a drain is still waiting for.
DRAIN_REPORT_INTERVAL_SECONDS = 60.0
# Without engine metrics only the gateway vouches for a replica, so it has to
# have been without any request for longer.
DRAIN_GATEWAY_ONLY_QUIET_SECONDS = 20.0

_SCRAPE_TIMEOUT_SECONDS = 3
_SCRAPE_MAX_BYTES = 8 * 1024 * 1024

# The roles that serve requests and are interchangeable within their group.
DRAINED_ROLES = frozenset({RoleNameEnum.PREFILL.value, RoleNameEnum.DECODE.value})

# States in which a replica may hold requests. Lost contact does not prove the
# engine stopped, so an unreachable replica is assumed to be serving.
SERVING_STATES = frozenset(
    {ModelInstanceStateEnum.RUNNING, ModelInstanceStateEnum.UNREACHABLE}
)


def is_replica_drain(
    model: Model, instance: ModelInstance, instances: Sequence[ModelInstance]
) -> bool:
    """Whether ``instance`` is leaving on its own, rather than with its deployment.

    Of a PD group only Prefill and Decode members of an autoscaled deployment
    do, and its routers where the policy lets them be replaced while they
    serve; the others leave by their group's fixed window. A restart puts every
    instance behind one stop barrier, which releases them together. A
    deployment that was never autoscaled has no graceful drain: a managed
    replica it is giving up is already being torn down.
    """
    if instance.draining_since is None:
        return False
    role = instance.role or None
    if role is None:
        if getattr(model, "roles", None) or instance.group_id:
            return False
    elif not getattr(model, "roles", None):
        return False
    elif role not in DRAINED_ROLES and role != RoleNameEnum.ROUTER.value:
        return False
    policy = getattr(model, "autoscaling_policy", None)
    status = getattr(model, "scaling_status", None)
    # What the status says outlives the policy, so removing that does not cut a
    # drain short.
    if role == RoleNameEnum.ROUTER.value:
        autoscaled = (
            policy.allow_router_restart
            if policy is not None
            else status is not None and bool(status.roles)
        )
    else:
        if role is not None and status is not None:
            status = (status.roles or {}).get(role)
        autoscaled = policy is not None or (
            status is not None and status.last_scale_down_at is not None
        )
    if not autoscaled and (role or has_model_instance_stop_barrier(instance)):
        return False
    return getattr(model, "restarting_since", None) is None or any(
        item.draining_since is None for item in instances
    )


def withdrawal_seconds(instance: ModelInstance) -> float:
    """How long after its mark a replica may still be handed new requests.

    A PD router picks the Prefill and the Decode of a request together, so a
    withdrawn Decode looks idle while a request bound for it is still being
    prefilled. The group's fixed drain window covers that time.
    """
    if instance.role in DRAINED_ROLES:
        return max(
            DRAIN_PROPAGATION_GRACE_SECONDS, float(envs.SCHEDULER_DRAIN_WINDOW_SECONDS)
        )
    return DRAIN_PROPAGATION_GRACE_SECONDS


def handoff_window_seconds(model: Model) -> float:
    """How long a Prefill keeps KV for a Decode that gives no sign of life.

    Connectors lease the blocks: the Decode renews the lease while the request
    is queued with it, and once nobody renews, the Prefill frees them.
    """
    mode = pd_mode_for_model(model)
    lease = mode.kv_lease if mode is not None else None
    seconds = (lease.gpustack_default or lease.engine_default) if lease else None
    return float(max(seconds or 0, envs.SCHEDULER_DRAIN_WINDOW_SECONDS))


def handoffs_are_over(
    backend: Optional[str],
    load: ReplicaLoad,
    *,
    quiet: float,
    window: float,
    decodes: Collection[Optional[ReplicaLoad]],
) -> bool:
    """Whether a Prefill without requests also holds no KV for any Decode.

    Args:
        backend: The Prefill's backend.
        load: Its current reading, which shows no request in flight.
        quiet: Seconds its readings have shown no request and no finished one.
        window: See `handoff_window_seconds`.
        decodes: Current readings of the group's Decodes, None for an
            unreadable one.

    An engine with a hand-off queue answers by itself. It stops refreshing the
    queue's gauge while only hand-offs are left, though, so a zero counts only
    once the window has passed as well. Engines without one (vLLM) count held
    blocks as allocated KV and refresh that until the last is freed, so an
    empty cache proves the hand-offs are over. When the cache does not read
    empty, they are over once the lease has run out with no Decode queueing a
    request, because only a queued request renews it.
    """
    if load.handoffs is not None:
        return load.handoffs == 0 and quiet >= window
    if _HANDOFF_METRIC in _mapped_metrics(backend):
        return False
    if load.kv_usage == 0:
        return True
    return quiet >= window and all(
        decode is not None and decode.waiting == 0 for decode in decodes
    )


@lru_cache(maxsize=None)
def _mapped_metrics(backend: Optional[str]) -> Collection[str]:
    """The platform metrics a backend's engine metrics are mapped to."""
    versions = get_builtin_metrics_config().get("runtime_mapping", {}).get(backend)
    return frozenset(
        target
        for mapping in (versions or {}).values()
        for target in (mapping or {}).values()
        if isinstance(target, str)
    )


def drain_timeout_seconds(model: Model) -> float:
    """How long in-flight requests may hold a replica.

    Removing the policy does not shorten a drain that is already under way.
    """
    policy = getattr(model, "autoscaling_policy", None)
    if policy is None:
        return DEFAULT_DRAIN_TIMEOUT_SECONDS
    return policy.drain_timeout_sec


def removal_cost(
    instance: ModelInstance,
    load: Optional[ReplicaLoad],
    fallback: float,
    forwarded: int = 0,
) -> Tuple[float, ...]:
    """Sort key, cheapest replica to remove first.

    Args:
        instance: The candidate.
        load: Its current load, or None when it could not be read. An unknown
            load sorts after every known one, since it may be the busiest.
        fallback: Placement score that orders otherwise equal candidates.
        forwarded: Requests known to be on their way to it. Its engine may not
            count them yet, or may not count at all.
    """
    if instance.state not in SERVING_STATES:
        tier = (
            0
            if instance.state == ModelInstanceStateEnum.PENDING
            and not instance.worker_id
            else 1
        )
        return (tier, 0.0, 0.0, fallback)
    if instance.state == ModelInstanceStateEnum.UNREACHABLE:
        return (2, 0.0, 0.0, fallback)
    if load is None:
        return (3, math.inf, forwarded, fallback)
    return (3, max(load.in_flight, forwarded), load.kv_usage or 0.0, fallback)


def reports_engine_load(model: Model) -> bool:
    """Whether the deployment's backend is one whose load metrics are known."""
    mapping = get_builtin_metrics_config().get("runtime_mapping", {})
    return getattr(model, "backend", None) in mapping


def replica_is_idle(
    load: Optional[ReplicaLoad],
    gateway: GatewayLoad,
    *,
    engine_reports: bool,
    withdrawn_at: float,
) -> bool:
    """Judge one reading of a draining replica, see `what_keeps_replica`."""
    return not what_keeps_replica(
        load, gateway, engine_reports=engine_reports, withdrawn_at=withdrawn_at
    )


def what_keeps_replica(
    load: Optional[ReplicaLoad],
    gateway: GatewayLoad,
    *,
    engine_reports: bool,
    withdrawn_at: float,
    problem: Optional[str] = None,
) -> List[str]:
    """Say why one reading does not show that a draining replica is idle.

    Args:
        load: What its engine reports, None when that could not be read.
        gateway: What the gateway counts for it. A count that exists but could
            not be read keeps the replica; where nothing counts, the engine
            decides alone.
        engine_reports: Whether its backend publishes load metrics at all.
        withdrawn_at: Unix time from which on no request should reach it.
        problem: Why its engine could not be read.

    Returns:
        Every reason, for the log. None at all means that it is idle.
    """
    reasons = []
    counted = gateway.status != GatewayLoadStatus.UNAVAILABLE
    if load is not None and load.in_flight > 0:
        reasons.append(f"its engine has {load.in_flight:g} unfinished requests")
    if load is None and (engine_reports or not counted):
        reasons.append(
            f"the load of its engine is not known: {problem or 'no metrics'}"
        )
    if counted and gateway.status != GatewayLoadStatus.KNOWN:
        reasons.append(
            "how many requests the gateways sent it is not known: "
            f"{gateway.reason or 'no reading'}"
        )
    elif gateway.in_flight > 0:
        reasons.append(
            f"the gateways and Servers count {gateway.in_flight:g} unfinished requests"
        )
    if load is None and not reasons:
        quiet = gateway.observed_at - max(gateway.quiet_since, withdrawn_at)
        if quiet < DRAIN_GATEWAY_ONLY_QUIET_SECONDS:
            reasons.append(
                f"it got no request for only {max(0, int(quiet))} of "
                f"{int(DRAIN_GATEWAY_ONLY_QUIET_SECONDS)} s"
            )
    return reasons


def _engine_sources(instance: ModelInstance) -> List[ModelInstanceMetricsSource]:
    # The SGLang gateway in front of managed engines publishes no request
    # queue; the engines behind it do.
    return [
        source
        for source in model_instance_metrics_source_inventory(instance)
        if source.kind != "sglang_smg"
    ]


@dataclass(frozen=True)
class _ScrapeTarget:
    url: str
    proxy: Optional[str] = None
    proxy_token: Optional[str] = None


async def _scrape(
    client: aiohttp.ClientSession, target: _ScrapeTarget, problems: List[str]
) -> Optional[ReplicaLoad]:
    """Read one engine; None and an entry in ``problems`` if that fails."""
    headers = (
        {"Proxy-Authorization": f"Bearer {target.proxy_token}"}
        if target.proxy and target.proxy_token
        else None
    )
    try:
        async with client.get(
            target.url, proxy=target.proxy, headers=headers
        ) as response:
            if response.status != 200:
                problems.append(f"{target.url} answered {response.status}")
                return None
            body = bytearray()
            async for chunk in response.content.iter_chunked(64 * 1024):
                body.extend(chunk)
                if len(body) > _SCRAPE_MAX_BYTES:
                    problems.append(f"{target.url} answered too much")
                    return None
            load = parse_replica_load(
                body.decode("utf-8", errors="replace"),
                response.headers.get("Content-Type"),
            )
            if load is None:
                problems.append(f"{target.url} shows no counts of requests")
            return load
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
        logger.debug("Cannot read engine load from %s: %s", target.url, e)
        problems.append(f"{target.url} could not be read ({type(e).__name__})")
        return None


async def load_scrape_targets(
    session: AsyncSession, instances: Iterable[ModelInstance]
) -> Dict[int, List[_ScrapeTarget]]:
    """Resolve where each replica's engines publish metrics.

    Separate from the scrape so the caller can end its transaction, and with it
    the deployment's row lock, before any network I/O.
    """
    sources = {instance.id: _engine_sources(instance) for instance in instances}
    worker_ids = {item.worker_id for items in sources.values() for item in items}
    workers = (
        {worker.id: worker for worker in await Worker.all_by_ids(session, worker_ids)}
        if worker_ids
        else {}
    )
    targets: Dict[int, List[_ScrapeTarget]] = {}
    for instance_id, items in sources.items():
        resolved = []
        for item in items:
            worker = workers.get(item.worker_id)
            if worker is None:
                # Part of the replica is unreadable, so its total is unknown.
                resolved = []
                break
            proxy = worker.get_proxy_address()
            # Through the tunnel the request leaves from the Worker's own side.
            host = worker.ip if proxy else worker.get_dial_address()
            if not host:
                resolved = []
                break
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            resolved.append(
                _ScrapeTarget(
                    url=f"http://{host}:{item.metrics_port}/metrics",
                    proxy=proxy,
                    proxy_token=worker.token if proxy else None,
                )
            )
        targets[instance_id] = resolved
    return targets


def combined_load(loads: Iterable[Optional[ReplicaLoad]]) -> Optional[ReplicaLoad]:
    """What several engines report together, None unless every one is known."""
    loads = list(loads)
    if not loads or any(load is None for load in loads):
        return None
    usages = [load.kv_usage for load in loads]
    handoffs = [load.handoffs for load in loads]
    return ReplicaLoad(
        in_flight=sum(load.in_flight for load in loads),
        kv_usage=None if None in usages else max(usages),
        finished=tuple(itertools.chain(*(load.finished for load in loads))),
        waiting=sum(load.waiting for load in loads),
        handoffs=None if None in handoffs else sum(handoffs),
    )


async def sample_replica_loads(
    targets: Mapping[int, Sequence[_ScrapeTarget]],
    problems: Optional[Dict[int, str]] = None,
) -> Dict[int, Optional[ReplicaLoad]]:
    """Read every replica's load concurrently; None marks an unknown one.

    A replica is known only when each of its engines answered.

    Args:
        targets: Where each replica's engines publish metrics.
        problems: Is given the reason of every unknown one, for the log.
    """
    if problems is None:
        problems = {}
    problems.update(
        (instance_id, "no address to read its metrics from")
        for instance_id, items in targets.items()
        if not items
    )
    if not any(targets.values()):
        return {instance_id: None for instance_id in targets}
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(force_close=True),
        timeout=aiohttp.ClientTimeout(total=_SCRAPE_TIMEOUT_SECONDS),
    ) as client:

        async def read(
            instance_id: int, items: Sequence[_ScrapeTarget]
        ) -> Optional[ReplicaLoad]:
            failed: List[str] = []
            loads = await asyncio.gather(
                *(_scrape(client, item, failed) for item in items)
            )
            if failed:
                problems[instance_id] = ", ".join(failed)
            return combined_load(loads)

        results = await asyncio.gather(*(read(*item) for item in targets.items()))
    return dict(zip(targets, results))


class DrainTracker:
    """Counts consecutive idle readings of each draining replica.

    An endpoint that was not really withdrawn still receives requests, and a
    short one can come and go between two readings. Readings therefore only
    add up while the engine's count of finished requests stands still; growth,
    a reset by a restarted engine, or the count coming or going starts over.

    Held in memory on purpose: a restarted Server measures again instead of
    trusting readings it did not take, which only ever lengthens a drain.
    """

    def __init__(self):
        # Instance -> consecutive idle readings, time and load of the last one.
        self._idle: Dict[int, Tuple[int, float, Optional[ReplicaLoad]]] = {}
        # Instance -> start of its quiet time, finished requests since then.
        self._quiet: Dict[int, Tuple[float, Tuple[float, ...]]] = {}
        # Instance -> consecutive readings in which both sides counted nothing.
        self._vouched: Dict[int, int] = {}
        # Instances whose engines did not confirm that they refuse requests.
        self._not_held: Set[int] = set()
        # Instance -> what its drain waits for, and when the log said so last.
        self._waits: Dict[int, Tuple[str, Optional[float]]] = {}

    def begin(self, instance_id: int) -> None:
        """Start over: what was read before says nothing about this drain."""
        self.gone(instance_id)

    def may_be_held(self, instance_id: int) -> bool:
        """Whether asking its engine to refuse requests is worth it in this drain."""
        return instance_id not in self._not_held

    def give_up_hold(self, instance_id: int) -> None:
        """Have the rest of this drain rely on readings alone."""
        self._not_held.add(instance_id)

    def vouch_for_held(self, instance_id: int) -> None:
        """Record that an engine that lets no request in has none left."""
        self._vouched[instance_id] = DRAIN_IDLE_SAMPLES

    def vouch(self, instance_id: int, both: bool) -> None:
        """Record whether the gateway and the engine both know of no request."""
        self._vouched[instance_id] = (
            self._vouched.get(instance_id, 0) + 1 if both else 0
        )

    def is_vouched_for(self, instance_id: int) -> bool:
        """Whether both sides have said so often enough. Asking ends it."""
        return self._vouched.pop(instance_id, 0) >= DRAIN_IDLE_SAMPLES

    def waits_for(self, instance_id: int, reasons: Sequence[str]) -> bool:
        """Record what its drain waits for; return whether the log should say so.

        That is so for the first reading that has a reason, and then again only
        after a while. A replica without one just needs another reading.
        """
        said = self._waits.get(instance_id, ("", None))[1]
        now = time.monotonic()
        due = bool(reasons) and (
            said is None or now - said >= DRAIN_REPORT_INTERVAL_SECONDS
        )
        self._waits[instance_id] = ("; ".join(reasons), now if due else said)
        return due

    def last_wait(self, instance_id: int) -> str:
        """What its drain waited for at the last reading."""
        reason = self._waits.get(instance_id, ("", None))[0]
        return reason or "not read since"

    def is_moving(self, instance_id: int) -> bool:
        """Whether the last reading did not count towards its being idle."""
        return self._idle.get(instance_id, (0,))[0] == 0

    def next_sample_in(self, instance_id: int) -> float:
        """Seconds until another reading of this replica would count."""
        entry = self._idle.get(instance_id)
        if entry is None:
            return 0.0
        return max(0.0, entry[1] + DRAIN_SAMPLE_INTERVAL_SECONDS - time.monotonic())

    def quiet_seconds(self, instance_id: int, load: Optional[ReplicaLoad]) -> float:
        """Record a reading; return for how long no request has been seen.

        An unreadable load starts over: it may hide a request.
        """
        if load is None or load.in_flight > 0:
            self._quiet.pop(instance_id, None)
            return 0.0
        now = time.monotonic()
        since, finished = self._quiet.get(instance_id, (now, load.finished))
        if finished != load.finished:
            since = now
        self._quiet[instance_id] = (since, load.finished)
        return now - since

    def observe(
        self, instance_id: int, load: Optional[ReplicaLoad], idle: bool
    ) -> bool:
        """Record a reading; return whether the replica has proven idle.

        Args:
            instance_id: The replica.
            load: What its engine reported, None when it reported nothing.
            idle: Whether the reading, taken by itself, shows no work.
        """
        count, _, last = self._idle.get(instance_id, (0, 0.0, None))
        finished = load.finished if load is not None else None
        last_finished = last.finished if last is not None else None
        idle = idle and (count == 0 or finished == last_finished)
        count = count + 1 if idle else 0
        self._idle[instance_id] = (count, time.monotonic(), load)
        return count >= DRAIN_IDLE_SAMPLES

    def gone(self, instance_id: int) -> None:
        """Drop everything about a replica."""
        self.forget(instance_id)
        self._vouched.pop(instance_id, None)
        self._not_held.discard(instance_id)

    def forget(self, instance_id: int) -> None:
        """Drop the readings, but not what they have proven."""
        self._waits.pop(instance_id, None)
        self._idle.pop(instance_id, None)
        self._quiet.pop(instance_id, None)
