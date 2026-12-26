"""The part of replica convergence that takes replicas out of service.

It withdraws replicas, waits until they are idle, and then stops them or lets
them sleep. `gpustack.server.replica_drain` answers which replica to remove and
whether one is idle yet.
"""

import asyncio
import itertools
import logging
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.monitoring.engine_metrics import ReplicaLoad
from gpustack.monitoring.gateway_load import (
    UNAVAILABLE as GATEWAY_LOAD_UNAVAILABLE,
    GatewayLoadStatus,
    read_gateway_loads,
    read_source_counts,
)
from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    RoleNameEnum,
    RoleScalingStatus,
    RoleSpec,
    ScalingRunIntentEnum,
    ScalingStatus,
    servable_instances,
)
from gpustack.server.bus import Event
from gpustack.server.engine_sleep import (
    can_fall_asleep,
    hold_to_drain,
    in_pool,
    is_held,
    keeps_engines,
    pool_sleeps,
    put_to_sleep,
)
from gpustack.server.pd.router_handover import withdrawn_from_routers_at
from gpustack.server.replica_drain import (
    DRAINED_ROLES,
    DRAIN_HELD_SAMPLE_INTERVAL_SECONDS,
    DRAIN_PROPAGATION_GRACE_SECONDS,
    DRAIN_SAMPLE_INTERVAL_SECONDS,
    DrainTracker,
    SERVING_STATES,
    combined_load,
    drain_timeout_seconds,
    handoff_window_seconds,
    handoffs_are_over,
    is_replica_drain,
    load_scrape_targets,
    removal_cost,
    reports_engine_load,
    sample_replica_loads,
    what_keeps_replica,
    withdrawal_seconds,
)
from gpustack.server.services import ModelInstanceService, ModelService
from gpustack.server.sleep_reconcile import (
    _rests_at_zero,
    _runs_current_spec,
    _wake_for,
)
from gpustack.utils.model_instance_workers import (
    accepts_routed_requests,
    fills_place,
    is_resting,
)

# It logs under the name of the controllers it is part of.
logger = logging.getLogger("gpustack.server.controllers")

_STOP_CONFIRMATION_RECHECK_SECONDS = 5.0
_HANDOFFS_LEFT = "a Prefill may still hold KV for a Decode"
# So many engines that cannot be read are named in one line of the log.
_NAMED_PROBLEMS = 3
_replica_drains = DrainTracker()


def _replica_drain_changed(event: Event) -> bool:
    """Whether a role-less replica entered a drain, or left service during one.

    Either needs a Model pass: the first withdraws the endpoint, the second
    ends the drain without waiting for its next reading.
    """
    instance = event.data
    return (
        instance.draining_since is not None
        and not instance.role
        and not instance.group_id
        and bool({"draining_since", "state"}.intersection(event.changed_fields or {}))
    )


async def _stop_deployment(
    session: AsyncSession, model: Model, intent: dict, instances: List[ModelInstance]
) -> Optional[float]:
    """Stop every instance; returns like `sync_replicas`.

    Of a deployment that keeps its engines, those that were found idle sleep
    instead, and the ones that sleep already stay.
    """
    from gpustack.server.controllers import _lock_replica_sync_intent

    rests = _rests_at_zero(model)
    active = [
        i
        for i in instances
        if not (rests and is_resting(i) and i.draining_since is None)
    ]
    if rests and not active:
        return None
    drain_due, idle = await _drain_idle_deployment(session, model, intent, active)
    if drain_due is not None:
        return drain_due
    if rests and idle:
        engines = [i for i in active if i.role != RoleNameEnum.ROUTER.value]
        kept = await _keep_idle_replicas(session, model, engines)
        if kept:
            active = [i for i in active if i.id not in kept]
            if not await _lock_replica_sync_intent(session, model, intent):
                return 0
    instances = active
    # Stopping a deployment retires disconnected ownership; live Workers
    # still confirm teardown before their instance records are released.
    await ModelInstanceService(session).batch_delete(instances, retire_unreachable=True)
    return None


async def _drain_idle_deployment(
    session: AsyncSession, model: Model, intent: dict, instances: List[ModelInstance]
) -> Tuple[Optional[float], bool]:
    """Let a deployment finish what it was handed before it stops.

    That is one that scaled itself to zero, or whose engines are to sleep.

    A request may have been on its way when the deployment was found idle. The
    replicas that take requests are withdrawn first and everything keeps running
    until no request is left; then the whole deployment stops at once, so that a
    group never loses some of its members before the others. Until then, a
    request that starts the deployment again gets the same replicas back.

    Returns:
        Seconds until the next look, None when the deployment may stop now or
        was stopped by someone, which does not wait. And whether its replicas
        were found to be without requests.
    """
    from gpustack.server.controllers import _lock_replica_sync_intent

    status = model.scaling_status
    rests = _rests_at_zero(model)
    if not rests and (
        status is None
        or status.scaled_to_zero_at is None
        or status.run_intent != ScalingRunIntentEnum.ACTIVE
    ):
        return None, False
    serving = [i for i in instances if i.state in SERVING_STATES]
    entries = servable_instances(model, serving)
    if not entries or not all(accepts_routed_requests(i) for i in entries):
        return None, False
    now = datetime.now(timezone.utc)
    held = rests and await _can_be_held(session, model, entries)
    fresh = [i for i in entries if i.draining_since is None]
    if fresh:
        for instance in fresh:
            _replica_drains.begin(instance.id)
            await instance.update(session, {"draining_since": now}, auto_commit=False)
        await session.commit()
        await ModelInstanceService(session).invalidate_instances(fresh)
        logger.info("Model %s is idle; withdrawing it before it stops", model.name)
        if held and not envs.SLEEP_HOLD_DELAY_SECONDS:
            return await _drain_held_engines(session, model, intent, entries)
        grace = DRAIN_PROPAGATION_GRACE_SECONDS
        return envs.SLEEP_HOLD_DELAY_SECONDS if held else grace, False

    withdrawn_at = max(
        (
            since if since.tzinfo is not None else since.replace(tzinfo=timezone.utc)
        ).timestamp()
        for since in (i.draining_since for i in entries)
    )
    elapsed = now.timestamp() - withdrawn_at
    if held and elapsed < _hold_ends(model):
        wait = _hold_begins(withdrawn_at) - elapsed
        if wait > 0:
            return wait, False
        return await _drain_held_engines(session, model, intent, entries)
    if elapsed < DRAIN_PROPAGATION_GRACE_SECONDS:
        return DRAIN_PROPAGATION_GRACE_SECONDS - elapsed, False
    if elapsed >= drain_timeout_seconds(model):
        logger.warning(
            "Model %s still has requests, or an unreadable load, %ds after it was "
            "withdrawn; stopping it now. It waited because of this: %s",
            model.name,
            int(elapsed),
            _replica_drains.last_wait(entries[0].id),
        )
        return None, False
    wait = max(_replica_drains.next_sample_in(i.id) for i in entries)
    if wait > 0:
        return wait, False
    if not await _serving_replicas_idle(
        session,
        model,
        serving,
        entries,
        withdrawn_at + DRAIN_PROPAGATION_GRACE_SECONDS,
        handoffs=rests,
    ):
        return DRAIN_SAMPLE_INTERVAL_SECONDS, False
    # Reading them released the lock: the deployment may have been started again.
    if not await _lock_replica_sync_intent(session, model, intent):
        return 0, False
    for instance in serving:
        _replica_drains.forget(instance.id)
    return None, True


def _hold_begins(withdrawn_at: float) -> float:
    """How many seconds after its withdrawal an engine is asked to refuse requests."""
    delay = envs.SLEEP_HOLD_DELAY_SECONDS
    # MySQL and OceanBase round the time to whole seconds, so it may really have been
    # half a second later.
    return delay + 0.5 if delay and withdrawn_at.is_integer() else delay


def _hold_ends(model: Model) -> float:
    """How many seconds after its withdrawal an engine that refuses requests has to
    be done. However short its deployment wants that, it is asked at least once."""
    return max(
        drain_timeout_seconds(model),
        envs.SLEEP_HOLD_DELAY_SECONDS + DRAIN_PROPAGATION_GRACE_SECONDS,
    )


async def _can_be_held(
    session: AsyncSession, model: Model, entries: Sequence[ModelInstance]
) -> bool:
    """Whether the engines of a pool's deployment can refuse requests themselves."""
    return (
        in_pool(model)
        and not model.roles
        and all(
            can_fall_asleep(i) and _replica_drains.may_be_held(i.id) for i in entries
        )
        and await pool_sleeps(session, model)
    )


async def _drain_held_engines(
    session: AsyncSession, model: Model, intent: dict, entries: Sequence[ModelInstance]
) -> Tuple[Optional[float], bool]:
    """Let engines finish that take no new requests; returns like
    `_drain_idle_deployment`.

    They count what they let in themselves, so once that is done nothing can
    follow. One that does not confirm it is waited for like any other replica.
    """
    from gpustack.server.controllers import _lock_replica_sync_intent

    ids, name = [i.id for i in entries], _described(model)
    quiet = await hold_to_drain(session, entries)
    if quiet is None:
        for instance_id in ids:
            _replica_drains.give_up_hold(instance_id)
        return 0, False
    if not quiet:
        _report_wait(ids[0], name, ["its engines still work on requests"])
        return DRAIN_HELD_SAMPLE_INTERVAL_SECONDS, False
    # Asking them released the lock: the deployment may have been started again.
    if not await _lock_replica_sync_intent(session, model, intent):
        return 0, False
    for instance_id in ids:
        _replica_drains.forget(instance_id)
        _replica_drains.vouch_for_held(instance_id)
    return None, True


def _described(model: Model, instance: Optional[ModelInstance] = None) -> str:
    """What is draining, for the log."""
    if instance is None:
        return f"Model {model.name}"
    return f"Replica {instance.name} of model {model.name}"


def _in_short(problems: Sequence[str]) -> str:
    """The first few of them, and how many there are besides."""
    named = ", ".join(problems[:_NAMED_PROBLEMS])
    others = len(problems) - _NAMED_PROBLEMS
    return f"{named} and {others} more" if others > 0 else named


def _report_wait(instance_id: int, name: str, reasons: Sequence[str]) -> None:
    """Have the log say now and then what a drain is still waiting for."""
    if _replica_drains.waits_for(instance_id, reasons):
        logger.info("%s does not stop yet: %s", name, "; ".join(reasons))


async def _serving_replicas_idle(
    session: AsyncSession,
    model: Model,
    serving: Sequence[ModelInstance],
    entries: Sequence[ModelInstance],
    withdrawn_at: float,
    *,
    handoffs: bool = False,
) -> bool:
    """Take one reading; return whether enough of them showed no request.

    Ends the transaction, like `_measure_replica_drains`.

    Args:
        handoffs: Also wait until no Prefill holds KV for a Decode. An engine
            that is stopped takes it along either way; one that sleeps would
            let go of memory another engine still reads.
    """
    from gpustack.server.controllers import get_cluster_registry

    # A router publishes no queue of its own; the members behind it do.
    engines = [i for i in serving if i.role != RoleNameEnum.ROUTER.value]
    targets = await load_scrape_targets(session, engines)
    countable = (
        [i.id for i in entries]
        if await get_cluster_registry(session, model.cluster_id) is None
        else []
    )
    model_id, engine_reports = model.id, reports_engine_load(model)
    entry_ids, pooled = [i.id for i in entries], in_pool(model)
    described = _described(model)
    names = {i.id: i.name for i in engines}
    problems: Dict[int, str] = {}
    prefills = {
        i.id: i.backend
        for i in engines
        if handoffs and i.role == RoleNameEnum.PREFILL.value
    }
    decode_ids = [i.id for i in engines if i.role == RoleNameEnum.DECODE.value]
    window = handoff_window_seconds(model) if prefills else 0.0
    await session.commit()
    loads, gateway = await asyncio.gather(
        sample_replica_loads(targets, problems), read_gateway_loads(model_id, countable)
    )
    load = combined_load(loads.values())
    for entry_id in entry_ids if pooled else ():
        sent = gateway.get(entry_id, GATEWAY_LOAD_UNAVAILABLE)
        _replica_drains.vouch(
            entry_id,
            load is not None
            and load.in_flight == 0
            and sent.status == GatewayLoadStatus.KNOWN
            and sent.in_flight == 0,
        )
    released = all(
        [
            loads.get(id) is not None
            and handoffs_are_over(
                backend,
                loads[id],
                quiet=_replica_drains.quiet_seconds(id, loads[id]),
                window=window,
                decodes=[loads.get(decode_id) for decode_id in decode_ids],
            )
            for id, backend in prefills.items()
        ]
    )
    problem = _in_short([f"{names[id]}: {why}" for id, why in problems.items()])
    keeping = {
        entry_id: what_keeps_replica(
            load,
            gateway.get(entry_id, GATEWAY_LOAD_UNAVAILABLE),
            engine_reports=engine_reports,
            withdrawn_at=withdrawn_at,
            problem=problem,
        )
        or ([] if released else [_HANDOFFS_LEFT])
        for entry_id in entry_ids
    }
    proven = [
        _observe(entry_id, load, reasons) for entry_id, reasons in keeping.items()
    ]
    # Mostly the replicas wait for the same.
    reasons = list(dict.fromkeys(itertools.chain(*keeping.values())))
    _report_wait(entry_ids[0], described, reasons)
    return all(proven)


def _observe(instance_id: int, load: Optional[ReplicaLoad], reasons: List[str]) -> bool:
    """Record a reading; return whether the replica has proven idle.

    Adds to ``reasons`` when the reading by itself shows no request, but some
    were finished since the last one.
    """
    proven = _replica_drains.observe(instance_id, load, not reasons)
    if not reasons and _replica_drains.is_moving(instance_id):
        reasons.append("its engine finished requests since the last reading")
    return proven


async def _put_idle_drains_to_sleep(
    session: AsyncSession,
    model: Model,
    intent: dict,
    instances: Sequence[ModelInstance],
    idle_ids: Set[int],
) -> Optional[Set[int]]:
    """Let drained replicas that were found idle sleep instead of stopping.

    Returns:
        The ids that sleep, None when the deployment changed meanwhile.
    """
    from gpustack.server.controllers import _lock_replica_sync_intent

    kept = await _keep_idle_replicas(
        session, model, [i for i in instances if i.id in idle_ids]
    )
    for instance_id in kept:
        _replica_drains.forget(instance_id)
    if not await _lock_replica_sync_intent(session, model, intent):
        return None
    return kept


async def _role_supply(
    session: AsyncSession,
    model: Model,
    intent: dict,
    have: List[ModelInstance],
    generation: List[ModelInstance],
    wanted: int,
    handing_over: bool = False,
) -> Optional[int]:
    """How many places of a role are filled, once members were taken back for it.

    Takes the deployment's lock first. None when the deployment changed.

    Args:
        wanted: Places to fill with members that leave or sleep, zero when no
            member may join.
        handing_over: Whether the group replaces its static router while it
            serves.
    """
    from gpustack.server.controllers import _lock_replica_sync_intent

    if not await _lock_replica_sync_intent(session, model, intent):
        return None
    # A generation leaving as a whole takes no new members: they would join
    # peers that are already stopping.
    if not any(i.draining_since is None for i in generation):
        return len(have)
    supply = sum(fills_place(i) for i in have)
    if handing_over:
        leaving = _still_routed_to(model, have, generation)[: max(0, wanted - supply)]
        if leaving:
            resumed = await _take_back(session, model, intent, leaving)
            if resumed is None:
                return None
            supply += resumed
    woken = await _wake_for(session, model, intent, have, wanted - supply)
    return None if woken is None else supply + woken


def _still_routed_to(
    model: Model, have: Sequence[ModelInstance], generation: Sequence[ModelInstance]
) -> List[ModelInstance]:
    """The leaving members of a role that a static router goes on choosing.

    They hold their GPUs until a router without them serves. While none does,
    they fill a place at once, where a new member would need GPUs of its own
    and another router. The last to leave comes first.

    A role that made room for another deployment has none: its members leave
    for GPUs that are promised already.
    """
    status = model.scaling_status
    leaving = []
    for instance in have:
        own = ((status and status.roles) or {}).get(instance.role)
        if (
            instance.role in DRAINED_ROLES
            and instance.draining_since is not None
            and instance.state == ModelInstanceStateEnum.RUNNING
            and (own is None or own.preempted_at is None)
            and withdrawn_from_routers_at(instance, generation) is None
        ):
            leaving.append(instance)
    return sorted(leaving, key=lambda i: (i.draining_since, i.id), reverse=True)


async def _take_back(
    session: AsyncSession, model: Model, intent: dict, leaving: List[ModelInstance]
) -> Optional[int]:
    """Return leaving members to service unless they were asked to stop.

    Returns:
        How many serve again, None when the deployment changed meanwhile.
    """
    from gpustack.server.controllers import _lock_replica_sync_intent

    resumed = await ModelInstanceService(session).resume_drained(i.id for i in leaving)
    for instance in resumed:
        _replica_drains.forget(instance.id)
    if resumed:
        logger.info(
            f"Keeping {len(resumed)} {resumed[0].role} instance(s) of model "
            f"{model.name} that were leaving; its router still sends them requests"
        )
    if not await _lock_replica_sync_intent(session, model, intent):
        return None
    return len(resumed)


async def _keep_idle_replicas(
    session: AsyncSession, model: Model, idle: Iterable[ModelInstance]
) -> Set[int]:
    """Let the idle replicas sleep that the deployment can use again."""
    if not keeps_engines(model):
        return set()
    usable = [
        i.id
        for i in idle
        if can_fall_asleep(i)
        # An engine whose GPU goes to others must be known to be idle by the
        # gateway's count and its own; one of them is not enough.
        and (not in_pool(model) or _replica_drains.is_vouched_for(i.id))
        and await _runs_current_spec(session, model, i)
    ]
    return set(await put_to_sleep(session, model, usable, held=is_held(model)))


def _with_scale_down(
    status: Optional[ScalingStatus], role: Optional[str], now: datetime
) -> ScalingStatus:
    """The scaling status after a scale-down of the deployment or one role."""
    status = status or ScalingStatus()
    if role is None:
        return status.model_copy(update={"last_scale_down_at": now})
    roles = dict(status.roles or {})
    roles[role] = (roles.get(role) or RoleScalingStatus()).model_copy(
        update={"last_scale_down_at": now}
    )
    return status.model_copy(update={"roles": roles})


async def _drain_surplus_replicas(
    session: AsyncSession,
    model: Model,
    intent: dict,
    role: Optional[RoleSpec] = None,
    generation: Optional[Sequence[ModelInstance]] = None,
) -> bool:
    """Take surplus replicas of an autoscaled deployment out of service.

    Given a role, only its members in ``generation`` are counted and chosen,
    against the role's own replica count. A serving replica is chosen only
    after every one that is not, so the count that is kept stays ready.

    Replicas that never served are deleted at once; serving ones are marked
    and left to finish their requests (see `_advance_replica_drains`). Returns
    False when the deployment changed meanwhile and the pass must start over.
    """
    from gpustack.server.controllers import (
        _lock_replica_sync_intent,
        find_scale_down_candidates,
    )

    role_name = role.name if role is not None else None
    target = role.replicas if role is not None else model.replicas
    members = {i.id for i in generation or () if i.role == role_name}

    def is_active(instance: ModelInstance) -> bool:
        return fills_place(instance) and (role is None or instance.id in members)

    active = [
        instance
        for instance in await ModelInstance.all_by_field(session, "model_id", model.id)
        if is_active(instance)
    ]
    running = [i for i in active if i.state == ModelInstanceStateEnum.RUNNING]
    loads, forwarded = {}, {}
    if len(running) > target:
        targets = await load_scrape_targets(session, running)
        # Reading engines is network I/O; the deployment's row lock must not
        # be held across it.
        await session.commit()
        loads, counts = await asyncio.gather(
            sample_replica_loads(targets), read_source_counts(model.id)
        )
        # It only helps to choose. Whether the chosen one may stop is asked
        # again, and not to know keeps it then.
        forwarded = counts or {}
        if not await _lock_replica_sync_intent(session, model, intent):
            return False

    # Held through the commit below, so a replica that starts serving after
    # this read cannot be deleted as one that never did.
    active = [
        instance
        for instance in await ModelInstance.all_by_field(
            session, "model_id", model.id, for_update=True, refresh=True
        )
        if is_active(instance)
    ]
    excess = len(active) - target
    if excess <= 0:
        return True
    scores = {
        candidate.model_instance.id: candidate.score
        for candidate in await find_scale_down_candidates(
            active, model, peers=generation
        )
    }
    victims = sorted(
        active,
        key=lambda i: (
            removal_cost(
                i, loads.get(i.id), scores.get(i.id, 0.0), forwarded.get(i.id, 0)
            ),
            -i.id,
        ),
    )[:excess]

    service = ModelInstanceService(session)
    serving = [i for i in victims if i.state in SERVING_STATES]
    unserved = [i for i in victims if i.state not in SERVING_STATES]
    now = datetime.now(timezone.utc)
    for instance in serving:
        await instance.update(session, {"draining_since": now}, auto_commit=False)
    await ModelService(session).update(
        model,
        {"scaling_status": _with_scale_down(model.scaling_status, role_name, now)},
        auto_commit=False,
    )
    if unserved:
        # Commits the writes above together with the deletions.
        await service.batch_delete(unserved)
    else:
        await session.commit()
    if serving:
        await service.invalidate_instances(serving)
    logger.info(
        "Scaling down model %s%s: draining %s, deleted %s",
        model.name,
        f" role {role_name}" if role_name else "",
        [i.name for i in serving],
        [i.name for i in unserved],
    )
    return True


async def _measure_replica_drains(
    session: AsyncSession,
    model: Model,
    instances: Sequence[ModelInstance],
    withdrawn_at: Mapping[int, float],
) -> List[int]:
    """Read the load of draining replicas once; return those proven idle.

    Ends the transaction, so the deployment's row lock is not held across the
    network I/O.

    Args:
        session: The reconcile pass's session.
        model: The deployment.
        instances: All of its instances.
        withdrawn_at: The replicas to read, with the Unix time from which on
            no request should reach them.
    """
    from gpustack.server.controllers import get_cluster_registry

    drains = {i.id: i for i in instances if i.id in withdrawn_at}
    prefills = {
        i.id: i.backend for i in drains.values() if i.role == RoleNameEnum.PREFILL.value
    }
    # A router has no engine; the gateway counts what it was sent.
    routers = {i.id for i in drains.values() if i.role == RoleNameEnum.ROUTER.value}
    # What a Decode still has queued may be KV it is about to fetch.
    decodes = [
        i
        for i in instances
        if prefills
        and i.role == RoleNameEnum.DECODE.value
        and i.state in SERVING_STATES
    ]
    decode_ids = [i.id for i in decodes]
    window = handoff_window_seconds(model) if prefills else 0.0
    targets = await load_scrape_targets(
        session,
        [
            i
            for i in {i.id: i for i in [*drains.values(), *decodes]}.values()
            if i.id not in routers
        ],
    )
    # Requests to a cluster with a gateway of its own are counted here by
    # that gateway's name, so this one cannot tell its replicas apart. The
    # Prefill and Decode members of a group get theirs from its router.
    countable = (
        [i.id for i in drains.values() if not i.role or i.id in routers]
        if await get_cluster_registry(session, model.cluster_id) is None
        else []
    )
    model_id, engine_reports = model.id, reports_engine_load(model)
    names = {i.id: _described(model, i) for i in drains.values()}
    problems: Dict[int, str] = {}
    await session.commit()
    loads, gateway = await asyncio.gather(
        sample_replica_loads(targets, problems), read_gateway_loads(model_id, countable)
    )
    finished = []
    for instance_id in drains:
        load = loads.get(instance_id)
        reasons = what_keeps_replica(
            load,
            gateway.get(instance_id, GATEWAY_LOAD_UNAVAILABLE),
            engine_reports=engine_reports and instance_id not in routers,
            withdrawn_at=withdrawn_at[instance_id],
            problem=problems.get(instance_id),
        )
        if instance_id in prefills:
            quiet = _replica_drains.quiet_seconds(instance_id, load)
            if not reasons and not handoffs_are_over(
                prefills[instance_id],
                load,
                quiet=quiet,
                window=window,
                decodes=[loads.get(decode_id) for decode_id in decode_ids],
            ):
                reasons.append(_HANDOFFS_LEFT)
        if _observe(instance_id, load, reasons):
            finished.append(instance_id)
        _report_wait(instance_id, names[instance_id], reasons)
    return finished


def _drain_began_at(
    instance: ModelInstance, instances: Sequence[ModelInstance], handing_over: bool
) -> Optional[datetime]:
    """From when on a draining instance gets no new requests, None if it does."""
    if handing_over and instance.role in DRAINED_ROLES:
        return withdrawn_from_routers_at(instance, instances)
    since = instance.draining_since
    return since if since.tzinfo is not None else since.replace(tzinfo=timezone.utc)


async def _advance_replica_drains(
    session: AsyncSession, model: Model, intent: dict, *, handing_over: bool = False
) -> Optional[float]:
    """Stop the draining replicas that are idle, and book the next look.

    An unreadable load never counts as idle: such a replica is kept until it
    can be read again or its drain times out.

    Args:
        session: The reconcile pass's session.
        model: The deployment.
        intent: What it asked for when the pass began.
        handing_over: Its routers are replaced while they serve. A Prefill or
            Decode then drains from the moment the last router that knows it is
            withdrawn, and serves until then.
    """
    from gpustack.server.controllers import _lock_replica_sync_intent, _next_drain_due

    instances = await ModelInstance.all_by_field(session, "model_id", model.id)
    for instance in instances:
        if instance.draining_since is None:
            # Readings of a drain that was called off say nothing about the next.
            _replica_drains.forget(instance.id)
    drains = [i for i in instances if is_replica_drain(model, i, instances)]
    draining = {i.id for i in drains}
    other = _next_drain_due([i for i in instances if i.id not in draining])
    delays: List[float] = [] if other is None else [other]

    timeout = drain_timeout_seconds(model)
    now = datetime.now(timezone.utc)
    finished: List[int] = []
    idle_ids: Set[int] = set()
    measured: Dict[int, float] = {}
    withdrawn_at: Dict[int, float] = {}
    for instance in drains:
        servers = instance.distributed_servers
        stopping = servers is not None and (
            servers.stop_requested or servers.legacy_stop is not None
        )
        if stopping or instance.state not in SERVING_STATES:
            finished.append(instance.id)
            continue
        since = _drain_began_at(instance, instances, handing_over)
        if since is None:
            continue
        elapsed = (now - since).total_seconds()
        withdrawal = withdrawal_seconds(instance)
        wait = max(
            withdrawal - elapsed,
            _replica_drains.next_sample_in(instance.id),
        )
        if elapsed >= timeout:
            logger.warning(
                "Replica %s of model %s still has requests, or an unreadable "
                "load, after draining for %ds; stopping it now. It waited because "
                "of this: %s",
                instance.name,
                model.name,
                int(elapsed),
                _replica_drains.last_wait(instance.id),
            )
            finished.append(instance.id)
        elif wait > 0:
            delays.append(min(wait, timeout - elapsed))
        else:
            measured[instance.id] = timeout - elapsed
            withdrawn_at[instance.id] = since.timestamp() + withdrawal

    if measured:
        idle = await _measure_replica_drains(session, model, instances, withdrawn_at)
        idle_ids.update(idle)
        finished.extend(idle)
        delays.extend(
            min(DRAIN_SAMPLE_INTERVAL_SECONDS, remaining)
            for instance_id, remaining in measured.items()
            if instance_id not in idle
        )
        if not await _lock_replica_sync_intent(session, model, intent):
            return 0

    if idle_ids and keeps_engines(model):
        kept = await _put_idle_drains_to_sleep(
            session, model, intent, instances, idle_ids
        )
        if kept is None:
            return 0
        finished = [id for id in finished if id not in kept]
    if finished:
        deleted = await ModelInstanceService(session).stop_drained(finished)
        for instance_id in deleted:
            _replica_drains.forget(instance_id)
        if len(deleted) < len(finished):
            # Worker confirmations wake the controller; this covers a missed
            # one, and a Worker that is lost while it owes one.
            delays.append(_STOP_CONFIRMATION_RECHECK_SECONDS)
    return min(delays) if delays else None


async def _remove_role_surplus(
    session: AsyncSession,
    model: Model,
    runtime_model: Model,
    role: RoleSpec,
    have: List[ModelInstance],
    generation: List[ModelInstance],
    *,
    intent: dict,
    bound: bool,
) -> bool:
    """Take a role's surplus out of service by the drain its deployment uses.

    Returns False when the deployment changed meanwhile and the pass must
    start over.
    """
    from gpustack.server.controllers import _scale_down_role

    if model.autoscaling_policy is not None and role.name in DRAINED_ROLES:
        return await _drain_surplus_replicas(session, model, intent, role, generation)
    draining = {"expected_intent": intent} if bound else {}
    return await _scale_down_role(
        session, runtime_model, role, have, generation, **draining
    )


async def _reap_fixed_drains(
    session: AsyncSession, model: Model, generation: List[ModelInstance]
) -> List[ModelInstance]:
    """Reap the members whose drain is a fixed window; return the rest.

    Members whose drain is measured stay until `_advance_replica_drains` has
    proven them idle.
    """
    from gpustack.server.controllers import _reap_drained

    measured = {i.id for i in generation if is_replica_drain(model, i, generation)}
    survivors = await _reap_drained(
        session, [i for i in generation if i.id not in measured]
    )
    return [i for i in generation if i.id in measured or i in survivors]
