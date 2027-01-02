import json
import logging
import asyncio
import re
from dataclasses import replace
from datetime import datetime, timezone
from http import HTTPStatus
from typing import Any, Dict, List, NamedTuple, Tuple, Optional
import aiohttp
from cachetools import TTLCache
from sqlalchemy.exc import IntegrityError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.config.config import (
    Config,
)
from gpustack.gpu_instances import gateway_client
from gpustack.gpu_instances.cluster_apis import ClusterOps
from gpustack.gpu_instances.cluster_apis_util import (
    spec_persistent_volume,
    spec_persistent_volume_type,
    get_persistent_volume_type_name,
    parse_namespace_name,
    principal_namespace_identifier,
)
from gpustack.schemas.gpu_instances import (
    GPUInstance,
    GPUInstancePhase,
    GPUInstanceStatus,
    KUBERES_INSTANCE_ID_LABEL,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
    GPUInstancePersistentVolumeStatus,
    GPUInstancePersistentVolumePhase,
)
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
    GPUInstancePersistentVolumeTypeStatus,
)
from gpustack.schemas.gpu_instance_types import (
    DERIVED_FROM_NODE_LABEL,
    GPUInstanceType,
    GPUInstanceTypeSpec,
    GPUInstanceTypeStatusPublic,
)
from gpustack.schemas.gpu_instance_ssh_public_keys import (
    GPUInstanceSSHPublicKey,
)
from gpustack.schemas.principals import (
    Principal,
    PrincipalType,
    PLATFORM_PRINCIPAL_NAME,
    platform_principal_id,
)
from gpustack.schemas.clusters import (
    Cluster,
    ClusterProvider,
)
from gpustack.schemas.workers import (
    Worker,
    WorkerStateEnum,
)

from gpustack.server.bus import (
    Event,
    EventType,
    event_changed,
    event_field,
    resolve_event_id,
)
from gpustack.server.workqueue import WorkEvent, WorkEventType, WorkQueue
from gpustack import envs
from gpustack.server.db import async_session

logger = logging.getLogger(__name__)

# A USER principal's namespace identifier is ``user-<principal.id>`` (see
# ``principal_namespace_identifier``); the digit IS the owner_principal_id, so
# mechanism X can skip a DB lookup for personal-scope namespaces.
_USER_NAMESPACE_RE = re.compile(r"^user-(\d+)$")

# Backoff before reconnecting the downstream watch stream after it ends/errors.
_WATCH_RECONNECT_INTERVAL = 5.0

# ``phase_message`` stamped when the worker-side CR cannot be read for a
# not-yet-Ready row. Matched (not just written) by ``_unreadable_cr_expired`` to
# recognize its own hold, so the two must stay in sync.
_UNREADABLE_CR_MESSAGE = "Not found in cluster"


# How many holders a blocked-delete reason names before it says "and others".
# Three keeps the message readable; the overflow is stated rather than dropped.
_BLOCKED_REASON_HOLDERS = 3


# The failures that mean "the call never got an answer": the transport gave
# up, not the server. The Kubernetes client speaks aiohttp, so these are what
# a broken link to the cluster looks like — a refused, reset or dropped
# connection, a timeout, a response body that stopped short. ``OSError``
# covers the socket-level failures underneath them.
#
# ``asyncio.TimeoutError`` is the timeout a client raises when the far side
# stops answering. It is the builtin ``TimeoutError`` — and so an
# ``OSError`` — from Python 3.11 on, but a class of its own on 3.10, which
# the project still supports. There, a hung cluster is neither an
# ``OSError`` nor a connection error, and reading it as a fault of this
# server would retry it forever as "an internal error" instead of letting it
# wait out the unreachable tolerance.
_TRANSPORT_ERRORS = (
    aiohttp.ClientConnectionError,
    aiohttp.ClientPayloadError,
    OSError,
    asyncio.TimeoutError,
)


def _describe_holder(name: Optional[str], status: Optional[GPUInstanceStatus]) -> str:
    """``<name> (<phase>)`` for an instance blocking a volume reclaim.

    ``status`` is declared with ``pydantic_column_type``, whose result processor
    validates the JSON into the model — recursively, and including on a tuple
    select like the one this feeds (verified on a cold session, so the identity
    map is not what is doing it). Hence the plain attribute read, here and at
    every other read of such a column.
    """
    phase = status.phase if status is not None else None
    return f"{name} ({phase})" if phase else f"{name}"


async def _cluster_has_ready_worker(session: AsyncSession, cluster: Cluster) -> bool:
    """Whether the cluster has a READY worker.

    The same gate the apiserver proxy applies: it serves the downstream API
    through a READY worker and answers 503 without one. Mirroring it here means
    a controller never issues a remote call the proxy would refuse.
    """
    return await Worker.exist_by_fields(
        session,
        fields={"cluster_id": cluster.id, "state": WorkerStateEnum.READY},
    )


async def _cluster_has_worker(session: AsyncSession, cluster: Cluster) -> bool:
    """Whether the cluster has any worker at all.

    A worker that was removed keeps its (soft-deleted) row, so a cluster that
    lost its workers still counts as "has workers" — it may still hold the
    downstream object. A worker without an ``external_id`` is deleted rather
    than soft-deleted, so it leaves no row behind and the cluster looks like it
    never had one. The caller decides what to make of that.
    """
    return await Worker.exist_by_fields(session, fields={"cluster_id": cluster.id})


# Ceiling for the per-cluster instance-type watch backoff. A cluster with no
# reachable worker fails every attempt (the cluster proxy answers 503), and it
# can sit that way for as long as it has no worker — so its retry decays to this
# instead of polling the proxy every few seconds forever.
_WATCH_BACKOFF_MAX = 60.0

# Kubernetes watch verbs -> work-queue event types. Anything else (notably
# BOOKMARK / ERROR) is absent here and dropped.
_WATCH_VERB_TO_WORK_EVENT = {
    "ADDED": WorkEventType.ADDED,
    "MODIFIED": WorkEventType.MODIFIED,
    "DELETED": WorkEventType.DELETED,
}

_INSTANCE_TYPE_SOURCE = "gpu_instance_type_controller"


class _InstanceAssetsError(Exception):
    """A worker-side asset (SSH / PVT / PV / Instance) create failed.

    Carries the ``*CreateFailed`` phase the caller should record on the row, so
    the granular per-asset failure phase survives the wrapped-method boundary.
    """

    def __init__(self, phase: str, message: str):
        super().__init__(phase, message)
        self.phase = phase
        self.message = message

    def __str__(self) -> str:
        return self.message


class _InstanceOps(NamedTuple):
    """The resolved cluster and the client that reaches it."""

    cluster: Cluster
    """The cluster the instance lives in — its row, soft-deleted or not."""

    ops: ClusterOps
    """The client that talks to the cluster's apiserver through the proxy."""

    principal_identifier: str
    """The owner's namespace identifier, as the downstream API expects it."""


class GPUInstanceController:
    """Reconciles ``GPUInstance`` rows against the worker cluster CRDs.

    The Python row is the source of truth; this controller projects each
    ``GPUInstance`` change onto ``worker.gpustack.ai/v1`` CRs via
    :class:`ClusterOps` and writes back the observed phase.

    Two event sources feed one per-keys-serial work queue, drained by a single
    consumer that runs the phase state machine::

        UPSTREAM (DB bus)                    DOWNSTREAM (operator watch stream)
        CREATED -> ADDED (+row)              MODIFIED / DELETED
        UPDATED -> MODIFIED                  MODIFIED + deletionTimestamp
        (spec / phase edits)                   -> DELETED (delete intent)
              |                              else -> MODIFIED   (id-only stub,
              |                                                  never the object)
              +---------------------+----------------------------+
                                    v
                        +-------------------------------+
                        |  WorkQueue                    |
                        |  per-keys serial              |
                        |  coalesce: DELETED-sticky     |
                        +-------------------------------+
                                    |
                                    v   _dispatch -> _process (backoff on error)
                        _reconcile_instance(iid): branch on the DB phase
                          creating / starting / stopping / deleting / observe
                          (unchanged & transitioning -> add_after re-observe)

    Re-observation of a still-transitioning row is an in-memory ``add_after``
    requeue (no DB write); a settled Ready row is left alone and its drift is
    picked up by the downstream watch.
    """

    PHASE_CREATE_FAILED = GPUInstancePhase.CREATE_FAILED
    PHASE_SSH_KEY_CREATE_FAILED = GPUInstancePhase.SSH_KEY_CREATE_FAILED
    PHASE_PV_TYPE_CREATE_FAILED = GPUInstancePhase.PV_TYPE_CREATE_FAILED
    PHASE_PV_CREATE_FAILED = GPUInstancePhase.PV_CREATE_FAILED
    PHASE_DELETING = GPUInstancePhase.DELETING
    PHASE_STOPPING = GPUInstancePhase.STOPPING
    PHASE_STOPPED = GPUInstancePhase.STOPPED
    PHASE_STARTING = GPUInstancePhase.STARTING
    PHASE_UNKNOWN = GPUInstancePhase.UNKNOWN
    PHASE_READY = GPUInstancePhase.READY

    def __init__(self, cfg: Config):
        self._config = cfg
        # Generic work queue keyed by ``(iid,)``. The default coalescer is
        # latest-wins + DELETED-sticky (the consumer always re-fetches the row,
        # so a superseded event's stale snapshot is harmless). Per-keys backoff
        # (``add_rate_limited`` / ``forget``) is driven from ``_process``.
        self._queue: WorkQueue = WorkQueue(coalesce=self._coalesce_events)
        # In-flight per-keys worker tasks, tracked so shutdown can cancel them.
        # The queue guarantees at most one in-flight task per keys.
        self._inflight: Dict[Any, asyncio.Task] = {}
        # Consumes ``_queue`` and fans out one worker task per keys.
        self._dispatch_task: Optional[asyncio.Task] = None
        # Downstream watcher: consumes the operator's Instance watch stream and
        # pushes changes back onto ``_queue`` (leader-only, like this controller).
        self._watch_task: Optional[asyncio.Task] = None
        # Optional low-frequency Ready-row sweep (see ``_ready_sweep``); only
        # started when the interval env is > 0.
        self._sweep_task: Optional[asyncio.Task] = None
        # Mechanism-X cache: ``namespace -> owner_principal_id`` so the label-absent
        # fallback doesn't hit the DB for every downstream event of a known org.
        self._ns_owner_cache: TTLCache = TTLCache(maxsize=2048, ttl=600)
        # Cadence for re-observing a still-transitioning row via an in-memory
        # requeue (no DB write). Clamped to >= 1s so a misconfigured 0 can't turn
        # ``add_after`` into a busy loop.
        self._transitioning_interval: float = max(
            1, envs.GPU_INSTANCE_TRANSITIONING_REQUEUE_INTERVAL
        )
        # Opt-in fallback: re-observe Ready rows every N seconds (0 disables).
        self._ready_sweep_interval: int = max(0, envs.GPU_INSTANCE_READY_SWEEP_INTERVAL)
        # How long a not-yet-Ready row may be held at Unknown for an unreadable
        # worker-side CR before it settles to Stopped. Unknown is metered, so the
        # hold has to be bounded (see ``_unreadable_cr_expired``). 0 disables.
        self._unreadable_cr_tolerance: int = max(
            0, envs.GPU_INSTANCE_UNREADABLE_CR_TOLERANCE
        )
        # How long a deletion may wait for a cluster it cannot reach before it
        # releases the row anyway. A row that stays in Deleting keeps the
        # instance's name reserved and tells the user nothing, so the wait has
        # to be bounded. 0 gives up at once.
        self._deleting_unreachable_tolerance: int = max(
            0, envs.GPU_INSTANCE_FINALIZING_UNREACHABLE_TOLERANCE
        )
        self._reconcile_semaphore = asyncio.Semaphore(
            max(1, envs.GPU_INSTANCE_RECONCILE_CONCURRENCY)
        )

    async def start(self):
        self._dispatch_task = asyncio.create_task(self._dispatch())
        self._watch_task = asyncio.create_task(self._watch_downstream())
        if self._ready_sweep_interval > 0:
            self._sweep_task = asyncio.create_task(self._ready_sweep())
        try:
            async for event in GPUInstance.subscribe(source="gpu_instance_controller"):
                if event.type == EventType.HEARTBEAT or event.data is None:
                    continue
                # A DB ``DELETED`` means the row is already gone — the deleting
                # branch tears the worker side down before hard-deleting it, so
                # there is nothing left to reconcile. ``CREATED`` (->ADDED) and
                # ``UPDATED`` (->MODIFIED) both run the phase state machine, which
                # re-fetches the row and branches on its phase.
                if event.type == EventType.DELETED:
                    continue
                self._enqueue(event)
        finally:
            tasks: List[asyncio.Task] = []
            for task in (self._dispatch_task, self._watch_task, self._sweep_task):
                if task is not None:
                    task.cancel()
                    tasks.append(task)
            for task in list(self._inflight.values()):
                task.cancel()
                tasks.append(task)
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    # ======================================================================= #
    # Work queue — producers, coalesce policy & consumer (shared)
    # ======================================================================= #

    @staticmethod
    def _coalesce_events(existing: WorkEvent, incoming: WorkEvent) -> WorkEvent:
        """Per-keys slot policy: ``DELETED`` is sticky, otherwise latest wins.

        Only invoked when a pending event already occupies the slot. The consumer
        always re-fetches the row, so a superseded event's stale snapshot never
        matters — the only things worth preserving are terminal delete intent and
        a pending spec/unknown-change signal that triggers SSH key resync.
        """
        winner, other = (
            (existing, incoming)
            if existing.type == WorkEventType.DELETED
            else (incoming, existing)
        )
        winner_ev = winner.object
        other_ev = other.object
        if (
            isinstance(winner_ev, Event)
            and isinstance(other_ev, Event)
            and event_changed(other_ev, "spec")
            and not event_changed(winner_ev, "spec")
        ):
            if "spec" in (other_ev.changed_fields or {}):
                merged_fields = dict(winner_ev.changed_fields or {})
                merged_fields["spec"] = other_ev.changed_fields["spec"]
                merged_ev = replace(winner_ev, changed_fields=merged_fields)
            else:
                merged_ev = replace(winner_ev, changes_unknown=True)
            return WorkEvent(
                keys=winner.keys,
                type=winner.type,
                object=merged_ev,
            )
        return winner

    @staticmethod
    def _to_work_event(iid: Any, event: Event) -> WorkEvent:
        if event.type == EventType.DELETED:
            wtype = WorkEventType.DELETED
        elif event.type == EventType.CREATED:
            wtype = WorkEventType.ADDED
        else:
            wtype = WorkEventType.MODIFIED
        return WorkEvent(keys=(iid,), type=wtype, object=event)

    def _enqueue(self, event: Event):
        """Map a bus event onto the work queue (coalescing happens in the queue)."""
        # resolve_event_id handles both ORM rows and id-only cross-instance payloads.
        iid = resolve_event_id(event)
        if iid is None:
            return
        self._queue.add(self._to_work_event(iid, event))

    def _requeue_after(self, instance: GPUInstance, delay: float) -> None:
        """Re-observe ``instance`` after ``delay`` via an in-memory requeue.

        No DB write, no bus event — just a delayed re-add so a still-transitioning
        row keeps being reconciled until it settles. ``changed_fields`` is empty
        (a re-observation, not a spec change), so it skips the spec-driven SSH
        resync.
        """
        event = Event(type=EventType.UPDATED, data=GPUInstance(id=instance.id))
        self._queue.add_after(self._to_work_event(instance.id, event), delay)

    async def _dispatch(self):
        """Consume the queue and fan out one worker task per keys.

        The queue's per-keys serialization guarantees a keys handed out here is
        not handed out again until ``done`` is called, so distinct keys run
        concurrently while a single keys stays strictly serial.
        """
        while True:
            event = await self._queue.get()
            self._inflight[event.keys] = asyncio.create_task(self._process(event))

    async def _process(self, event: WorkEvent):
        keys = event.keys
        try:
            async with self._reconcile_semaphore:
                await self._reconcile(event.object)
            # Success — reset the per-keys backoff counter.
            self._queue.forget(keys)
        except asyncio.CancelledError:
            # Shutdown/cancel must propagate, not be treated as a failure.
            raise
        except Exception:
            logger.exception(f"Failed to reconcile GPU instance {keys[0]}")
            # Failure — retry with a capped exponential backoff.
            self._queue.add_rate_limited(event)
        finally:
            # done() and the pop run without an intervening await, so the
            # dispatch loop cannot re-hand this keys (and overwrite the entry)
            # between them.
            self._queue.done(keys)
            # Drop the finished task; the returned Task is intentionally discarded.
            _ = self._inflight.pop(keys, None)

    # ======================================================================= #
    # DOWNSTREAM QUEUE — operator watch stream -> upstream trigger
    # ======================================================================= #

    async def _watch_downstream(self):
        """Consume the operator's Instance watch stream and push changes back.

        The reconciler is upstream-driven (DB bus events); this closes the loop
        so a worker-side change (phase drift, CR deleted out of band) flows back
        into the same work queue without a DB-triggered re-read. Runs leader-only
        because the whole controller is. The stream is reconnected on any error.

        Without the operator there is no stream to consume at all, so the watcher
        stops instead of reconnecting forever; upstream reconciles keep working.
        """
        if not gateway_client.is_gateway_configured():
            logger.info(
                "Operator worker gateway is not configured; "
                "GPU instance downstream watch is disabled."
            )
            return
        while True:
            try:
                async for line in gateway_client.watch_instances():
                    await self._on_downstream_event(line)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "GPU instance downstream watch stream failed; reconnecting"
                )
            # Stream ended or errored — back off briefly before reconnecting.
            await asyncio.sleep(_WATCH_RECONNECT_INTERVAL)

    async def _ready_sweep(self):
        """Opt-in low-frequency fallback: re-observe settled Ready rows.

        With the Ready-row reconfirm chain retired, a settled Ready row's
        worker-side drift flows back only via the downstream watch. The watch
        has no resourceVersion resume, so an event that lands during a reconnect
        gap is dropped until the next unrelated event. When enabled
        (``GPU_INSTANCE_READY_SWEEP_INTERVAL`` > 0) this periodically re-enqueues
        Ready rows (id-only stubs) so their drift is eventually re-observed;
        transitioning rows already self-requeue and terminal rows no-op, so only
        Ready rows need it.
        """
        while True:
            await asyncio.sleep(self._ready_sweep_interval)
            try:
                await self._sweep_ready_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("GPU instance ready sweep failed")

    async def _sweep_ready_once(self):
        """One sweep pass: re-enqueue every Ready row (id-only stub) so its
        worker-side drift is re-observed by the phase state machine."""
        async with async_session() as session:
            rows = await GPUInstance.all(session)
        for row in rows:
            if row.id is not None and row.is_ready():
                self._enqueue(
                    Event(type=EventType.UPDATED, data=GPUInstance(id=row.id))
                )

    async def _on_downstream_event(self, line: str):
        """Map one downstream ``WorkerEvent`` line onto an upstream reconcile.

        The downstream object is only a trigger and is never carried (an id-only
        stub is enqueued): the phase-based reconcile re-fetches the row and
        re-reads the worker. A CR that is going away — a ``DELETED`` or a
        ``MODIFIED`` already carrying a ``deletionTimestamp`` — is pushed as an
        upstream ``DELETED`` so the delete intent gets coalesce priority (DELETED
        sticky) over a pending ``MODIFIED``; consumption is still phase-keyed, so
        the type only affects queue ordering.
        """
        try:
            # ``watch_instances`` re-frames each event with a trailing ``\n\n``
            # (see gateway_client._stream); ``json.loads`` strips it.
            event = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            logger.warning("Discarding malformed downstream event: %r", line)
            return
        etype = event.get("type")
        if etype not in ("ADDED", "MODIFIED", "DELETED"):
            # Ignore BOOKMARK / ERROR and anything unexpected.
            return
        cr = event.get("object") or {}
        iid = await self._resolve_instance_id(cr)
        if iid is None:
            logger.debug(
                "Downstream event for unresolvable instance CR %s/%s",
                (cr.get("metadata") or {}).get("namespace"),
                (cr.get("metadata") or {}).get("name"),
            )
            return
        deleting = etype == "DELETED" or bool(
            (cr.get("metadata") or {}).get("deletionTimestamp")
        )
        upstream_type = EventType.DELETED if deleting else EventType.UPDATED
        # A re-observation, not a spec edit — empty changed_fields (mirrors
        # _requeue_after) so the reconcile skips the spec-driven SSH resync.
        self._enqueue(Event(type=upstream_type, data=GPUInstance(id=iid)))

    async def _resolve_instance_id(self, cr: dict) -> Optional[int]:
        """Mechanism X: resolve a downstream Instance CR to its upstream id.

        Label-first (``gpustack.ai/instance-id`` is stamped on every CR we
        create) needs no DB, so it is checked before opening a session. The
        fallback reverse-resolves the namespace to an ``owner_principal_id`` and
        looks the row up by the unique ``(owner_principal_id, name)``.
        """
        metadata = cr.get("metadata") or {}
        label = (metadata.get("labels") or {}).get(KUBERES_INSTANCE_ID_LABEL)
        if label is not None:
            try:
                return int(label)
            except (TypeError, ValueError):
                logger.warning("Ignoring non-integer instance-id label %r", label)

        namespace = metadata.get("namespace")
        name = metadata.get("name")
        if not namespace or not name:
            return None
        async with async_session() as session:
            owner_principal_id = await self._resolve_owner_principal_id(
                session, namespace
            )
            if owner_principal_id is None:
                return None
            row = await GPUInstance.first_by_fields(
                session,
                fields={"owner_principal_id": owner_principal_id, "name": name},
            )
            return row.id if row is not None else None

    async def _resolve_owner_principal_id(
        self, session: AsyncSession, namespace: str
    ) -> Optional[int]:
        """Reverse-resolve a ``gpustack-<identifier>`` namespace to its owner.

        ``default`` is the platform ORG; ``user-<id>`` carries the id directly;
        any other identifier is an ORG name looked up (and cached) in the DB.
        """
        if namespace in self._ns_owner_cache:
            return self._ns_owner_cache[namespace]

        identifier = parse_namespace_name(namespace)
        if not identifier:
            return None

        owner_principal_id: Optional[int] = None
        user_match = _USER_NAMESPACE_RE.match(identifier)
        if identifier == PLATFORM_PRINCIPAL_NAME:
            owner_principal_id = platform_principal_id()
        elif user_match is not None:
            owner_principal_id = int(user_match.group(1))
        else:
            principal = await Principal.first_by_fields(
                session,
                fields={"kind": PrincipalType.ORG, "name": identifier},
            )
            owner_principal_id = principal.id if principal is not None else None

        # Cache the resolution — including ``None`` — so an unresolvable
        # namespace (a foreign system component, a deleted org) does not re-hit
        # the DB on every downstream event. The cache TTL bounds staleness if an
        # org later appears under a name that previously did not resolve.
        self._ns_owner_cache[namespace] = owner_principal_id
        return owner_principal_id

    # ======================================================================= #
    # UPSTREAM QUEUE — DB bus events -> phase state machine
    # ======================================================================= #

    async def _reconcile(self, event: Event):
        iid = resolve_event_id(event)
        if iid is None:
            return
        # The event is only a trigger: the phase state machine re-fetches the row
        # and branches on its phase. ``changed_fields`` (upstream spec edits only;
        # empty for requeue / downstream triggers) drives the SSH resync; when a
        # remote update has ``changes_unknown`` (no cached prior snapshot), resync
        # defensively so spec edits are not missed.
        await self._reconcile_instance(
            iid,
            event.changed_fields or {},
            changes_unknown=event.changes_unknown,
        )

    async def _load_pv_and_pvt(
        self,
        session: Optional[AsyncSession],
        fresh: GPUInstance,
        pv_name: str,
    ) -> Tuple[GPUInstancePersistentVolume, GPUInstancePersistentVolumeType]:
        if session is None:
            async with async_session() as s:
                pv, pvt = await self._load_pv_and_pvt(s, fresh, pv_name)
                s.expunge_all()
                return pv, pvt

        pv = await GPUInstancePersistentVolume.first_by_fields(
            session,
            fields={
                "owner_principal_id": fresh.owner_principal_id,
                "name": pv_name,
            },
        )
        if pv is None or pv.is_deleting():
            logger.error(
                f"No active server-side pv for {fresh.name} with pv name {pv_name}"
            )
            raise _InstanceAssetsError(
                self.PHASE_PV_CREATE_FAILED,
                f"Not found or deleting server-side persistent volume: {pv_name}",
            )

        pvt_name = pv.spec.type_
        pvt = await GPUInstancePersistentVolumeType.one_by_id(
            session, pv.persistent_volume_type_id
        )
        if pvt is None or pvt.is_deleting():
            logger.error(
                f"No active server-side pv type for {fresh.name} with pvt name {pvt_name}"
            )
            raise _InstanceAssetsError(
                self.PHASE_PV_TYPE_CREATE_FAILED,
                f"Not found or deleting server-side persistent volume type: {pvt_name}",
            )
        return pv, pvt

    async def _ops_create_instance_and_assets(  # noqa: C901
        self,
        session: Optional[AsyncSession],
        fresh: GPUInstance,
        ops: ClusterOps,
        principal_identifier: str,
    ) -> None:
        """Provision a brand-new instance's worker-side assets.

        Creates the referenced SSH public key, persistent volume (type), and the
        Instance CR (create is idempotent via ``ignore_existed``). On any failure
        it raises :class:`_InstanceAssetsError` carrying the matching
        ``*CreateFailed`` phase; the caller records that phase and stops.
        """
        # SSH public key. Unconditional, matching the resync path below and
        # ``to_kuberes``, which always writes ``spec.sshPublicKey``: the operator
        # therefore always mounts a secret named after the instance, and an
        # instance that referenced no keys used to leave that mount pointing at
        # a secret nobody ever created — the pod then waits in ContainerCreating
        # forever. An empty body is the right answer; the operator renders it as
        # an empty ``authorized_keys``.
        try:
            data = await self._aggregate_ssh_public_key_data(session, fresh)
            await ops.upsert_ssh_public_key(name=fresh.name, spec={"data": data})
        except Exception as e:
            logger.exception(
                f"Failed to sync worker-side ssh public key for {fresh.name}"
            )
            raise _InstanceAssetsError(
                self.PHASE_SSH_KEY_CREATE_FAILED,
                f"Failed to sync worker-side ssh public key: {e}",
            )

        # Persistent volume (type).
        pv_name: Optional[str] = None
        volume = fresh.spec.volume
        if volume is not None:
            if volume.persistent is not None:
                pv_name = volume.persistent.name
            elif volume.persistent_template is not None:
                pv_name = volume.persistent_template.name
        if pv_name is not None:
            pv, pvt = await self._load_pv_and_pvt(session, fresh, pv_name)
            pvt_name = pv.spec.type_

            pvt_cluster_name = get_persistent_volume_type_name(
                pvt_name,
                principal_identifier=principal_identifier,
            )
            try:
                await ops.create_persistent_volume_type(
                    name=pvt_cluster_name,
                    spec=spec_persistent_volume_type(
                        pvt, ops.cluster_owner_principal_identifier
                    ),
                )
            except Exception as e:
                logger.exception(
                    f"Failed to create worker-side pv type for {fresh.name}"
                )
                raise _InstanceAssetsError(
                    self.PHASE_PV_TYPE_CREATE_FAILED,
                    f"Failed to create worker-side persistent volume type: {e}",
                )

            try:
                pv_spec = spec_persistent_volume(pv)
                # The worker-side PV references the worker-side PVT name
                # (prefixed with the principal name); overwrite the raw type id.
                pv_spec["type"] = pvt_cluster_name
                await ops.create_persistent_volume(name=pv.name, spec=pv_spec)
            except Exception as e:
                logger.exception(f"Failed to create worker-side pv for {fresh.name}")
                raise _InstanceAssetsError(
                    self.PHASE_PV_CREATE_FAILED,
                    f"Failed to create worker-side persistent volume: {e}",
                )

        # Instance CR.
        try:
            await ops.create_instance(fresh.convert_to_kuberes())
        except Exception as e:
            logger.exception(f"Failed to create worker-side instance for {fresh.name}")
            raise _InstanceAssetsError(
                self.PHASE_CREATE_FAILED,
                f"Failed to create worker-side instance: {e}",
            )

    @staticmethod
    async def _ops_delete_instance_and_assets(ops: ClusterOps, name: str) -> None:
        """Delete the instance's worker-side Instance CR and SSH public key
        (both idempotent — a missing object is a no-op)."""
        await ops.delete_instance(name)
        await ops.delete_ssh_public_key(name)

    async def _reconcile_instance(  # noqa: C901
        self,
        iid: Any,
        changed_fields: Dict[str, Tuple[Any, Any]],
        *,
        changes_unknown: bool = False,
    ):
        """Reconcile one GPUInstance by its DB phase (the upstream state machine).

        Re-fetches the row (the trigger event is only a hint), resyncs the SSH
        key on a spec edit, then drives the worker side per phase:

        - creating -> provision assets, then observe
        - starting -> clear ``spec.stop`` (rebuild if the CR is gone), then observe
        - stopping -> issue stop until the worker reports Stopped
        - deleting -> tear the worker side down, then delete the row
        - ready / not-ready / unknown -> observe (read + merge back)
        - stopped / *failed -> settled, nothing to do
        """
        async with async_session() as session:
            fresh = await GPUInstance.one_by_id(session, iid)
            if fresh is None or fresh.deleted_at is not None:
                return

            built = await self._build_ops(session, fresh)
            if built is None:
                if fresh.is_deleting():
                    # The cluster or the owner is gone, so the server can never
                    # reach the downstream custom resource again. The row would
                    # wait in Deleting forever, keeping the instance's name
                    # reserved and telling the user nothing.
                    await self._release_unfinalizable_row(session, fresh)
                return
            session.expunge_all()

        ops = built.ops
        principal_identifier = built.principal_identifier
        async with ops:
            # Update referenced SSH public keys if needed.
            if (
                not fresh.is_deleting()
                and not fresh.is_creating()
                and (changes_unknown or "spec" in changed_fields)
            ):
                try:
                    data = await self._aggregate_ssh_public_key_data(None, fresh)
                    await ops.upsert_ssh_public_key(
                        name=fresh.name,
                        spec={"data": data},
                    )
                except Exception:
                    logger.exception(
                        f"Failed to sync worker-side ssh public key for {fresh.name}"
                    )

            # --- upstream phase state machine ---
            if fresh.is_creating():
                await self._reconcile_creating(
                    None,
                    fresh,
                    ops,
                    principal_identifier,
                )
            elif fresh.is_starting():
                await self._reconcile_starting(
                    None,
                    fresh,
                    ops,
                    principal_identifier,
                )
            elif fresh.is_stopping():
                await self._reconcile_stopping(
                    None,
                    fresh,
                    ops,
                )
            elif fresh.is_deleting():
                await self._reconcile_deleting(
                    None,
                    fresh,
                    ops,
                    built.cluster,
                )
            elif not (fresh.is_stopped() or fresh.is_failed()):
                # Ready / NotReady / Unknown: observe the worker side.
                await self._reconcile_observe(
                    None,
                    fresh,
                    ops,
                )
            # else settled (Stopped / *Failed): nothing to do.

    async def _reconcile_creating(
        self,
        session: Optional[AsyncSession],
        fresh: GPUInstance,
        ops: ClusterOps,
        principal_identifier: str,
    ):
        """Provision a brand-new row's worker-side assets, then observe."""
        logger.debug(
            f"GPUInstance {fresh.name} is new, provisioning worker-side assets"
        )
        try:
            await self._ops_create_instance_and_assets(
                session, fresh, ops, principal_identifier
            )
        except _InstanceAssetsError as e:
            await self._write_status(
                session,
                fresh,
                GPUInstanceStatus(
                    phase=e.phase,
                    phase_message=e.message,
                    namespace=ops.org_namespace,
                ),
            )
            return
        # Created — observe. If the CR is not readable yet, ``_reconcile_observe``
        # writes a synthetic Unknown (a non-None phase, so the next pass leaves
        # ``is_creating``) and keeps observing until the CR appears.
        await self._reconcile_observe(session, fresh, ops)

    async def _reconcile_starting(
        self,
        session: Optional[AsyncSession],
        fresh: GPUInstance,
        ops: ClusterOps,
        principal_identifier: str,
    ):
        """Clear ``spec.stop`` (rebuild if the CR is gone), then observe.

        ``stop`` keeps the CR alive (worker reports Stopped), so /start must
        patch ``spec.stop`` off; without it the observe below would merge the
        worker's Stopped back and revert the row. The full row spec is
        re-applied in the same patch so any config edit made while Stopped takes
        effect on resume.
        """
        read = await ops.read_instance(fresh.name)
        if read is None:
            # No CR (a Stopped row whose CR was removed, or a retry before the
            # initial create) — rebuild from scratch, then re-observe.
            try:
                await self._ops_create_instance_and_assets(
                    session, fresh, ops, principal_identifier
                )
            except _InstanceAssetsError as e:
                await self._write_status(
                    session,
                    fresh,
                    GPUInstanceStatus(
                        phase=e.phase,
                        phase_message=e.message,
                        namespace=ops.org_namespace,
                    ),
                )
                return
            self._requeue_after(fresh, self._transitioning_interval)
            return
        try:
            await ops.start_instance(
                fresh.name, spec=fresh.convert_to_kuberes()["spec"]
            )
        except Exception:
            logger.exception(f"Failed to start worker-side instance for {fresh.name}")
            await self._write_phase_message(
                session,
                fresh,
                "Failed to start worker-side instance, will retry",
            )
            raise
        if fresh.merge_from_kuberes(read).phase == self.PHASE_STOPPED:
            # Worker has not picked up the un-stop yet — hold Starting, re-observe.
            self._requeue_after(fresh, self._transitioning_interval)
            return
        await self._db_update_instance_status(session, fresh, read)

    async def _reconcile_stopping(
        self, session: Optional[AsyncSession], fresh: GPUInstance, ops: ClusterOps
    ):
        """Issue stop until the worker reports Stopped, then settle to Stopped."""
        read = await ops.read_instance(fresh.name)
        if read is None:
            # CR gone — treat as Stopped (a later /start rebuilds it).
            await self._write_status(
                session,
                fresh,
                GPUInstanceStatus(
                    phase=self.PHASE_STOPPED,
                    phase_message="Worker-side instance not found",
                    namespace=ops.org_namespace,
                ),
            )
            return
        worker_phase = fresh.merge_from_kuberes(read).phase
        if worker_phase == self.PHASE_STOPPED:
            # Worker confirmed Stopped — write the merged status through.
            await self._db_update_instance_status(session, fresh, read)
            return
        if worker_phase != self.PHASE_STOPPING:
            # Worker has not begun stopping yet — (re)issue the stop patch.
            try:
                await ops.stop_instance(fresh.name)
            except Exception:
                logger.exception(
                    f"Failed to stop worker-side instance for {fresh.name}"
                )
                await self._write_phase_message(
                    session,
                    fresh,
                    "Failed to stop worker-side instance, will retry",
                )
                raise
        # Still stopping — hold the phase and re-observe.
        self._requeue_after(fresh, self._transitioning_interval)

    async def _reconcile_deleting(
        self,
        session: Optional[AsyncSession],
        fresh: GPUInstance,
        ops: ClusterOps,
        cluster: Cluster,
    ):
        """Tear the worker side down; delete the row once the CR is gone.

        The cluster may be out of reach. The server reaches it through its own
        apiserver proxy, which serves the downstream API through a READY worker
        and answers 503 without one; a broken network to the cluster fails the
        same way. Neither is a fault of the row, and neither may strand it: a
        row that stays in Deleting keeps the instance's name reserved and tells
        the user nothing.

        So the row waits for the cluster to come back instead of failing. What
        this method owns is telling the two apart: "the custom resource is
        gone" ends the deletion, while "the cluster did not answer" only
        pauses it.
        """
        reason = await self._cluster_unreachable_reason(session, cluster)
        if reason is not None:
            await self._hold_deleting_unreachable(session, fresh, cluster, reason)
            return

        try:
            read = await ops.read_instance(fresh.name)
        except Exception as e:
            if self._read_failed_locally(e):
                # Our failure, not the cluster's: the call may never have
                # reached it, and the custom resource may still be sitting
                # there. Releasing the row would leave that resource behind
                # with nobody to clean it up, so the row stays and the
                # failure is retried like any other fault.
                logger.exception(
                    "Failed to read GPU instance %s (id=%s) from cluster '%s' "
                    "(id %s) because of an internal error",
                    fresh.name,
                    fresh.id,
                    cluster.name,
                    cluster.id,
                )
                await self._write_phase_message(
                    session,
                    fresh,
                    f"Failed to read the instance from cluster '{cluster.name}' "
                    f"(id {cluster.id}): an internal error in the server, will "
                    "retry",
                )
                raise
            # Not the "the custom resource is gone" answer: the proxy could not
            # serve the call, so the cluster is out of reach for now. The row
            # waits instead of failing — an unreachable cluster is an expected
            # wait, not a fault.
            await self._hold_deleting_unreachable(
                session,
                fresh,
                cluster,
                self._read_failed_reason(e),
            )
            return
        if read is None:
            # CR gone — release a template PV opted into release_with_instance,
            # then hard-delete the row. The release says so: the other two paths
            # that release a row both warn, and the release that can leave a
            # custom resource behind must not be the silent one.
            logger.info(
                "GPU instance %s (id=%s): its custom resource is gone, releasing "
                "the row",
                fresh.name,
                fresh.id,
            )
            await self._release_row(session, fresh)
            return

        try:
            await self._ops_delete_instance_and_assets(ops, fresh.name)
        except Exception:
            logger.exception(f"Failed to delete worker-side instance for {fresh.name}")
            await self._write_phase_message(
                session,
                fresh,
                "Failed to delete worker-side instance, will retry",
            )
            raise
        # The cluster answered and the delete landed, so the hold — if there was
        # one — is over, and its message with it. Ending the hold here and not
        # after the read keeps the window honest for a cluster that comes back
        # but cannot delete: a hold that every answer could end would restart
        # with the next outage, and the row would wait for a cluster that keeps
        # coming back.
        await self._clear_deleting_unreachable_hold(session, fresh)
        # Still deleting — re-observe until the CR is gone.
        self._requeue_after(fresh, self._transitioning_interval)

    async def _cluster_unreachable_reason(
        self, session: Optional[AsyncSession], cluster: Cluster
    ) -> Optional[str]:
        """Why the cluster cannot serve the instance right now, or None.

        The proxy serves the downstream API through a READY worker and answers
        503 without one, so a cluster without one cannot be reached at all.
        Checking that here means the controller never issues a call the proxy
        would refuse — and a refused call would look like a fault rather than
        the wait it is.

        The cluster is the instance's own: the instance was created through
        this cluster's proxy, so it may well still hold the custom resource
        even when no worker row is left to prove it. That is why an empty
        worker table is no reason to assume the cluster holds nothing.
        """
        if cluster.deleted_at is not None:
            # The proxy refuses a soft-deleted cluster and answers 404, which
            # the read would take for "the custom resource is gone" — a
            # deletion that never happened. The cluster row is still there, so
            # the row waits for it instead of claiming a deletion.
            return "the cluster was deleted"
        if session is None:
            async with async_session() as s:
                return await self._cluster_unreachable_reason(s, cluster)
        if await _cluster_has_ready_worker(session, cluster):
            return None
        if await _cluster_has_worker(session, cluster):
            return "the server cannot reach the cluster (no ready worker)"
        return "the server cannot reach the cluster (no worker)"

    @staticmethod
    def _read_failed_locally(exc: Exception) -> bool:
        """Whether the read failed on our side rather than the cluster's.

        Two things can go wrong with a read, and they must not be confused:
        the cluster did not answer (a broken link, a refused connection), or
        the answer could not be made sense of (a response the client cannot
        parse, a bug in this server). Only the first says anything about the
        cluster being unreachable.

        The difference matters because the unreachable case ends the row: past
        the tolerance the row is released, and the custom resource may still
        be sitting on the cluster. A local failure is no evidence of that —
        the cluster may well be fine, with its custom resource right there — so
        a local failure keeps the row and is retried like any other fault.

        An error carrying an HTTP status is the far side answering: the
        cluster said no, and the row waits for it as before. The Kubernetes
        client also raises with a status of 0 for failures of its own (a
        response body it cannot parse, a body it cannot send), and those are
        local — a status of 0 is not an answer from the cluster.
        """
        status = getattr(exc, "status", None)
        if isinstance(status, int) and status > 0:
            return False
        return not isinstance(exc, _TRANSPORT_ERRORS)

    @staticmethod
    def _read_failed_reason(exc: Exception) -> str:
        """Why the read did not come back with an answer, in one clause.

        A refusal and a silence are different faults, and the message must not
        blame the network for a refusal: the cluster answered, and said no.
        The status code is what tells them apart — an error carrying one came
        back from the far side, while anything else never got an answer at all.

        The clause names the cluster, because it goes into two places that read
        differently: the user's message and the operator's log.
        """
        status = getattr(exc, "status", None)
        if not isinstance(status, int):
            return "the server cannot reach the cluster (no answer came back)"
        if status in (
            HTTPStatus.BAD_GATEWAY,
            HTTPStatus.SERVICE_UNAVAILABLE,
            HTTPStatus.GATEWAY_TIMEOUT,
        ):
            # The proxy answers these for a cluster it cannot serve, so the
            # cluster is the unreachable one — the same fault as a cluster
            # whose worker stopped being ready.
            return "the server cannot reach the cluster (no answer came back)"
        return f"the server reached the cluster, but the request failed (HTTP {status})"

    async def _hold_deleting_unreachable(
        self,
        session: Optional[AsyncSession],
        fresh: GPUInstance,
        cluster: Cluster,
        reason: str,
    ):
        """Keep the row in Deleting while its cluster cannot be reached.

        The hold is clocked on the row itself, so the wait is bounded and an
        unrelated write to the row cannot restart it. Past the bound the row is
        released — see ``_give_up_deleting_unreachable``.

        What this guarantees is that the row waits instead of failing: an
        unreachable cluster is an expected wait, and retrying it as a fault
        leaves the row in Deleting forever.
        """
        base = fresh.status or GPUInstanceStatus()
        now = datetime.now(timezone.utc)
        started = base.deleting_unreachable_since is None
        since = base.deleting_unreachable_since or now
        if self._deleting_unreachable_expired(since, now):
            await self._give_up_deleting_unreachable(
                session,
                fresh,
                cluster,
                reason,
                waited_seconds=self._waited_seconds(since, now),
            )
            return
        await self._write_status(
            session,
            fresh,
            base.model_copy(
                update={
                    "phase": GPUInstancePhase.DELETING,
                    "phase_message": self._deleting_unreachable_message(
                        cluster, reason
                    ),
                    "deleting_unreachable_since": since,
                }
            ),
        )
        if started:
            # Log the wait once, on the transition. The row is re-observed
            # every few seconds, and a line per pass would drown the log. The
            # reason goes in as it is: a refused cluster is not an unreachable
            # one, and an operator must not read one as the other.
            logger.warning(
                "GPU instance %s (id=%s) is holding the deletion: %s; cluster '%s' "
                "(id %s)",
                fresh.name,
                fresh.id,
                reason,
                cluster.name,
                cluster.id,
            )
        self._requeue_after(fresh, self._transitioning_interval)

    async def _release_unfinalizable_row(
        self, session: Optional[AsyncSession], fresh: GPUInstance
    ):
        """Release a row that can never finalize: its cluster or its owner is gone.

        The server can never reach the downstream custom resource again, so the
        row would wait in Deleting forever, keeping the instance's name
        reserved and telling the user nothing. A row that can never finalize is
        worse than a leftover object an operator can clean up — the same
        trade the persistent volume finalizer makes for a missing principal.
        """
        logger.warning(
            "Releasing GPU instance %s (id=%s): its cluster or owner is gone, so "
            "its downstream custom resource can never be reached",
            fresh.name,
            fresh.id,
        )
        await self._release_row(session, fresh)

    async def _release_row(self, session: Optional[AsyncSession], fresh: GPUInstance):
        """Release the row: the template PV it opted into, then the row itself.

        Every release ends the same way — the instance's template PV is
        released with it, and the row goes — so they share the teardown.
        """
        if session is None:
            async with async_session() as s:
                target = await GPUInstance.one_by_id(s, fresh.id)
                if target is None:
                    return
                await self._release_row(s, target)
                return
        await self._release_template_persistent_volume(session, fresh)
        await fresh.delete(session)

    async def _clear_deleting_unreachable_hold(
        self, session: Optional[AsyncSession], fresh: GPUInstance
    ):
        """Drop the hold clock and its message once the delete lands.

        The clock lives exactly as long as the hold: a cluster that recovers
        ends the hold, and the next outage starts its own window. The give-up
        does not need the clock to stick — it releases the row.

        The message goes with the clock. It explains the wait, so once the wait
        is over it is stale — and a row that still says the cluster cannot be
        reached misleads the user about their own instance.
        """
        base = fresh.status or GPUInstanceStatus()
        if base.deleting_unreachable_since is None and base.phase_message is None:
            return
        await self._write_status(
            session,
            fresh,
            base.model_copy(
                update={
                    "phase": GPUInstancePhase.DELETING,
                    "phase_message": None,
                    "deleting_unreachable_since": None,
                }
            ),
        )

    def _deleting_unreachable_message(self, cluster: Cluster, reason: str) -> str:
        """What the user sees while the row waits for its cluster.

        It names the cluster, says why it cannot be reached, says that the wait
        is bounded, and says what happens at the bound. A row that stays in
        Deleting without an explanation is what this whole change is about.
        """
        return (
            f"Waiting for cluster '{cluster.name}' (id {cluster.id}) to finish the "
            f"deletion: {reason}; the row is released after "
            f"{self._deleting_unreachable_tolerance}s anyway"
        )

    @staticmethod
    def _waited_seconds(since: datetime, now: datetime) -> float:
        """How long the row has been waiting, in seconds.

        The clock comes back from the JSON column as an aware datetime, but a
        naive one must not turn the comparison into a TypeError.
        """
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        return (now - since).total_seconds()

    def _deleting_unreachable_expired(self, since: datetime, now: datetime) -> bool:
        """Whether the hold has waited past its tolerance.

        A tolerance of 0 gives up at once: the cluster is not reachable, so the
        row waits no time at all.
        """
        if self._deleting_unreachable_tolerance <= 0:
            return True
        return self._waited_seconds(since, now) >= self._deleting_unreachable_tolerance

    async def _give_up_deleting_unreachable(
        self,
        session: Optional[AsyncSession],
        fresh: GPUInstance,
        cluster: Cluster,
        reason: str,
        *,
        waited_seconds: float = 0.0,
    ):
        """Release the row: the cluster is out of reach and the wait ran out.

        The downstream custom resource may still exist — the cluster may come
        back with the workload still on it — but the row must not stay in
        Deleting forever: it keeps the instance's name reserved and gives the
        user nothing. The operator gets the warning instead, which names the
        cluster that has to be cleaned up by hand.

        The warning says how long the row waited, because the wait is what ended
        it: the cluster may well be reachable again by now, and a warning that
        only said "could not be reached" would send the operator after the
        network instead of after the wait. It carries the reason for the same
        reason: a refused cluster was reached, and only refused.
        """
        logger.warning(
            "Giving up on deleting GPU instance %s (id=%s) after waiting %ds: %s; "
            "the instance's custom resource may still exist on cluster '%s' (id %s)",
            fresh.name,
            fresh.id,
            int(waited_seconds),
            reason,
            cluster.name,
            cluster.id,
        )
        # NOTE: the custom resource may still exist on the cluster — it may come
        # back with the workload still on it. Releasing the row leaves that
        # object behind for an operator to clean up by hand; the warning above
        # names the cluster to clean it up in.
        await self._release_row(session, fresh)

    async def _reconcile_observe(
        self, session: Optional[AsyncSession], fresh: GPUInstance, ops: ClusterOps
    ):
        """Read the worker CR and merge its status back (change-gated).

        A vanished CR settles a fully-Ready row to Stopped (its workload is gone;
        a later /start rebuilds it). A not-yet-Ready row (creating / not-ready /
        unknown) instead keeps observing as Unknown — the CR may simply not be
        visible yet (eventual consistency), so it must not be prematurely
        stopped and stranded once it does appear.

        That tolerance is BOUNDED. ``Unknown`` is a metered phase, so an
        indefinite hold means an instance whose CR is gone for good keeps
        accruing uptime forever — the bulk case being an
        uninstall-and-reinstall upgrade, which deletes every Instance CR at once.
        Past ``GPU_INSTANCE_UNREADABLE_CR_TOLERANCE`` the row settles to Stopped,
        which both stops metering and leaves it restartable.
        """
        read = await ops.read_instance(fresh.name)
        if read is None:
            if fresh.is_ready() or self._unreadable_cr_expired(fresh):
                await self._write_status(
                    session,
                    fresh,
                    GPUInstanceStatus(
                        phase=self.PHASE_STOPPED,
                        phase_message="Worker-side instance not found",
                        namespace=ops.org_namespace,
                    ),
                )
                return
            read = {
                "metadata": {"namespace": ops.org_namespace},
                "status": {
                    "phase": self.PHASE_UNKNOWN,
                    "phaseMessage": _UNREADABLE_CR_MESSAGE,
                    # The hold's own clock, carried forward once stamped so the
                    # synthetic status stays byte-identical across passes — which
                    # is what keeps ``_write_status`` from writing every tick.
                    "unreadableSince": self._unreadable_since(fresh),
                },
            }
        await self._db_update_instance_status(session, fresh, read)

    def _unreadable_since(self, fresh: GPUInstance) -> datetime:
        """When the current unreadable-CR hold began.

        Reuses the stamp already on the row when it is in that hold, so the
        timestamp marks the START of the hold and not the latest observation. A
        row that entered the hold under an older version has none; it gets one on
        the first observation after the upgrade, which restarts its tolerance
        once, at the version boundary only.
        """
        status = fresh.status
        if (
            status is not None
            and status.phase == self.PHASE_UNKNOWN
            and status.phase_message == _UNREADABLE_CR_MESSAGE
            and status.unreadable_since is not None
        ):
            return status.unreadable_since
        return datetime.now(timezone.utc)

    def _unreadable_cr_expired(self, fresh: GPUInstance) -> bool:
        """Whether this row has been held at ``Unknown`` for an unreadable CR
        longer than the tolerance allows.

        The clock is ``status.unreadable_since`` — a field of the hold itself,
        stamped when it begins and carried forward while it lasts. Requeues keep
        re-observing on the transitioning cadence (``Unknown`` is transitioning),
        so this is re-evaluated until it trips.

        It deliberately does NOT use ``updated_at``. That reads correct at first
        glance, because ``_write_status`` writes only on a real change, so the
        row's timestamp does stop advancing once the hold settles. But it is a
        ROW-level timestamp and the hold bounds a METERED phase: ``display_name``
        / ``description`` / ``spec.sshPublicKeys`` are all editable from any phase
        (see the update route), so editing a note on an instance restarted its
        30-minute bound from zero — silently, and repeatably. The one guarantee
        this mechanism exists to give is a ceiling on metered time at Unknown, and
        a clock any unrelated write can reset cannot give it.

        Only the ``Unknown`` + not-found state counts — a row that is
        ``Starting`` or ``NotReady`` for its own reasons is not being held by
        this tolerance and must not be swept up by it.
        """
        if self._unreadable_cr_tolerance <= 0:
            return False
        status = fresh.status
        if status is None or status.phase != self.PHASE_UNKNOWN:
            return False
        if status.phase_message != _UNREADABLE_CR_MESSAGE:
            return False
        since = status.unreadable_since
        if since is None:
            return False
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        held = (datetime.now(timezone.utc) - since).total_seconds()
        if held < self._unreadable_cr_tolerance:
            return False
        logger.warning(
            "GPU instance %s (id=%s) has been Unknown with an unreadable "
            "worker-side CR for %.0fs (> %ss); settling it to Stopped so it stops "
            "accruing metered uptime",
            fresh.name,
            fresh.id,
            held,
            self._unreadable_cr_tolerance,
        )
        return True

    async def _release_template_persistent_volume(
        self, session: AsyncSession, fresh: GPUInstance
    ):
        """Soft-delete the instance's ``persistent_template`` PV when it opted
        into ``release_with_instance`` (its finalizer then reclaims it). Existing
        PV references and non-opted-in templates are left untouched."""
        volume = fresh.spec.volume
        if volume is None or volume.persistent_template is None:
            return
        if not volume.persistent_template.release_with_instance:
            return
        await self._release_persistent_volume(
            session,
            owner_principal_id=fresh.owner_principal_id,
            name=volume.persistent_template.name,
        )

    async def _db_update_instance_status(
        self, session: Optional[AsyncSession], fresh: GPUInstance, downstream: dict
    ):
        """Merge the worker CR status onto the row and write it back — only on a
        real change; a still-transitioning row that did not change is re-observed
        after the transitioning interval. Sole concern: the merge + write."""
        merged = fresh.merge_from_kuberes(downstream)
        await self._write_status(
            session,
            fresh,
            merged,
            requeue_if_transitioning=True,
        )

    async def _write_status(
        self,
        session: Optional[AsyncSession],
        fresh: GPUInstance,
        expected: GPUInstanceStatus,
        *,
        requeue_if_transitioning: bool = False,
    ):
        """Persist ``expected`` onto the row — but only on a real change.

        DELETING is sticky: if /delete landed mid-reconcile the DB now reads
        DELETING, so a stale non-DELETING status from this pass is dropped;
        ``session.refresh`` closes the cross-session race. When unchanged and the
        row is still transitioning, re-observe via an in-memory requeue instead
        of writing (no DB write, no bus event).
        """
        if session is None:
            async with async_session() as s:
                target = await GPUInstance.one_by_id(s, fresh.id)
                if target is None or target.deleted_at is not None:
                    return
                await self._write_status(
                    s,
                    target,
                    expected,
                    requeue_if_transitioning=requeue_if_transitioning,
                )
                return
        await session.refresh(fresh)
        current = fresh.status or GPUInstanceStatus()
        if (
            current.phase == GPUInstancePhase.DELETING
            and expected.phase != GPUInstancePhase.DELETING
        ):
            return
        if self._status_equivalent(current, expected):
            if requeue_if_transitioning and fresh.is_transitioning():
                self._requeue_after(fresh, self._transitioning_interval)
            return
        await fresh.update(
            session,
            source={"status": expected.model_dump(by_alias=True, exclude_none=True)},
        )

    async def _write_phase_message(
        self, session: Optional[AsyncSession], fresh: GPUInstance, message: str
    ):
        """Update only ``phase_message`` (keep the current phase) — for a
        transient action failure that will be retried via backoff."""
        base = fresh.status or GPUInstanceStatus()
        await self._write_status(
            session,
            fresh,
            base.model_copy(update={"phase_message": message}),
        )

    async def _release_persistent_volume(
        self, session: AsyncSession, *, owner_principal_id: int, name: str
    ):
        """Soft-delete a template-created PV so its finalizer tears it down.

        Mirrors the DELETE route's soft delete (``phase=Deleting``): the PV
        finalizer (``GPUInstancePersistentVolumeController``) then deletes the
        downstream CRs across clusters and hard-deletes the row, waiting on any
        other active instance still sharing the volume. No-op if the PV row is
        already gone or already Deleting."""
        pv = await GPUInstancePersistentVolume.first_by_fields(
            session,
            fields={"owner_principal_id": owner_principal_id, "name": name},
        )
        if pv is None or pv.is_deleting():
            return
        base = pv.status or GPUInstancePersistentVolumeStatus()
        updated = base.model_copy(
            update={
                "phase": GPUInstancePersistentVolumePhase.DELETING,
                "phase_message": None,
            }
        )
        await pv.update(session, source={"status": updated})

    # ======================================================================= #
    # Shared helpers
    # ======================================================================= #

    @staticmethod
    def _status_equivalent(a: GPUInstanceStatus, b: GPUInstanceStatus) -> bool:
        """Whether two statuses carry the same observable state."""
        return a.model_dump() == b.model_dump()

    async def _build_ops(
        self,
        session: AsyncSession,
        instance: GPUInstance,
    ) -> Optional[_InstanceOps]:
        """Resolve the cluster + principal and construct a ``ClusterOps``.

        Returns ``None`` when either the cluster or the owning principal has
        gone away. The cluster row comes along with the client because the
        delete path has to know whether the cluster can be reached at all, and
        the row is the only place that says.
        """

        cluster = await Cluster.one_by_id(session, instance.cluster_id)
        if cluster is None:
            logger.warning(
                "GPU instance %s references missing cluster %s",
                instance.name,
                instance.cluster_id,
            )
            return None

        principal = await Principal.one_by_id(session, instance.owner_principal_id)
        if principal is None:
            logger.warning(
                "GPU instance %s references missing principal %s",
                instance.name,
                instance.owner_principal_id,
            )
            return None

        owner_identifier = principal_namespace_identifier(principal)
        ops = ClusterOps(
            server_api_port=self._config.get_api_port(),
            cluster_id=cluster.id,
            cluster_registration_token=cluster.registration_token,
            cluster_owner_principal_identifier=owner_identifier,
        )
        return _InstanceOps(
            cluster=cluster,
            ops=ops,
            principal_identifier=owner_identifier,
        )

    @staticmethod
    async def _aggregate_ssh_public_key_data(
        session: Optional[AsyncSession],
        instance: GPUInstance,
    ) -> str:
        if session is None:
            async with async_session() as s:
                return await GPUInstanceController._aggregate_ssh_public_key_data(
                    s, instance
                )
        parts: List[str] = []
        for ref in instance.spec.ssh_public_keys or []:
            key = await GPUInstanceSSHPublicKey.first_by_fields(
                session,
                fields={
                    "owner_principal_id": instance.owner_principal_id,
                    "name": ref.name,
                },
            )
            if key is None:
                # A deleted key must not block the instance's remaining keys.
                logger.warning(
                    "GPU instance SSH public key '%s' referenced by %s "
                    "not found, skipping it",
                    ref.name,
                    instance.name,
                )
                continue
            parts.append(key.spec.data)
        return "\n".join(parts)


class _ClusterProbe(NamedTuple):
    """The outcome of one finalize round's sweep over the live clusters."""

    finalizing: List[int]
    """Clusters that were reachable and still hold the downstream object."""

    unreachable: List[int]
    """Clusters that may still hold it but cannot be reached right now."""


class _PersistentVolumeFinalizeController:
    """Shared machinery for the PV / PVT soft-delete finalizers.

    A PV / PVT ``DELETE`` is a soft delete (``status.phase = Deleting``); these
    leader-only controllers finalize such rows: they enumerate every live
    Kubernetes cluster, probe the downstream CR, delete it where present, record
    the clusters still holding it in ``status.finalizing``, and hard-delete the
    row once none remain. Steady polling is an in-memory ``add_after`` requeue
    with no DB write, and ``status.finalizing`` is persisted only when it
    changes, so the finalizer adds no write-to-self churn.

    A cluster is judged by its workers, because a worker is what the apiserver
    proxy routes the request through:

    - no worker at all, and the row never recorded the cluster — the cluster
      never held a downstream object (the server creates it through that same
      proxy), so it is skipped;
    - workers, but none ``READY`` — the cluster may still hold the object, so
      the row waits for the connection to come back, for at most
      ``GPU_INSTANCE_PV_FINALIZING_UNREACHABLE_TOLERANCE`` seconds, and is
      released anyway after that;
    - a ``READY`` worker — the cluster is probed, its downstream object deleted,
      and the row waits until the deletion is confirmed.

    A cluster the row already records in ``status.finalizing`` is one a probe
    found holding the object, so it is never skipped on the strength of an
    empty worker table: a worker row can disappear entirely (a worker without
    an ``external_id`` is deleted rather than soft-deleted), and the row's own
    record is the stronger evidence.

    Subclasses bind the model + the downstream probe/delete + the "still
    referenced?" gate; the base owns the queue, the Deleting-only enqueue, the
    Kubernetes cluster finalize loop, the change-only ``status`` write, and the
    hard-delete.
    """

    MODEL: Any = None  # SQLModel table class
    STATUS_CLS: Any = None  # its status BaseModel
    SOURCE: str = ""  # subscribe source label

    def __init__(self, cfg: Config):
        self._config = cfg
        # Generic work queue keyed by ``(row_id,)``. The default coalescer is
        # latest-wins + DELETED-sticky; the consumer always re-fetches the row,
        # so a superseded event's stale snapshot is harmless. Per-keys backoff
        # (``add_rate_limited`` / ``forget``) is driven from ``_process``.
        self._queue: WorkQueue = WorkQueue()
        # In-flight per-keys worker tasks, tracked so shutdown can cancel them.
        # The queue guarantees at most one in-flight task per keys.
        self._inflight: Dict[Any, asyncio.Task] = {}
        # Consumes ``_queue`` and fans out one worker task per keys.
        self._dispatch_task: Optional[asyncio.Task] = None
        # Cadence for re-probing a still-finalizing row via an in-memory requeue
        # (no DB write). Clamped to >= 1s so a misconfigured 0 can't turn
        # ``add_after`` into a busy loop.
        self._finalize_interval: float = max(
            1, envs.GPU_INSTANCE_TRANSITIONING_REQUEUE_INTERVAL
        )
        # How long a cluster that cannot be reached is waited for before the
        # row is released anyway. 0 gives up at once.
        self._unreachable_tolerance: float = max(
            0, envs.GPU_INSTANCE_PV_FINALIZING_UNREACHABLE_TOLERANCE
        )
        self._reconcile_semaphore = asyncio.Semaphore(
            max(1, envs.GPU_INSTANCE_RECONCILE_CONCURRENCY)
        )

    async def start(self):
        self._dispatch_task = asyncio.create_task(self._dispatch())
        try:
            async for event in self.MODEL.subscribe(source=self.SOURCE):
                if event.type == EventType.HEARTBEAT or event.data is None:
                    continue
                # A DELETED bus event means the row is already gone; nothing to
                # finalize. Only rows that entered ``Deleting`` need work.
                if event.type == EventType.DELETED:
                    continue
                row = event.data
                if row.is_deleting():
                    self._enqueue(event)
        finally:
            tasks: List[asyncio.Task] = []
            if self._dispatch_task is not None:
                self._dispatch_task.cancel()
                tasks.append(self._dispatch_task)
            for task in list(self._inflight.values()):
                task.cancel()
                tasks.append(task)
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _to_work_event(row_id: Any, event: Event) -> WorkEvent:
        return WorkEvent(keys=(row_id,), type=WorkEventType.MODIFIED, object=event)

    def _enqueue(self, event: Event):
        """Map a bus event onto the work queue (coalescing happens in the queue)."""
        # See the note on GPUInstanceController._enqueue.
        row_id = resolve_event_id(event)
        if row_id is None:
            return
        self._queue.add(self._to_work_event(row_id, event))

    def _requeue_after(self, row, delay: float) -> None:
        """Re-probe ``row`` after ``delay`` via an in-memory requeue.

        No DB write, no bus event — just a delayed re-add so a still-finalizing
        row keeps being probed until it settles.
        """
        event = Event(type=EventType.UPDATED, data=self.MODEL(id=row.id))
        self._queue.add_after(self._to_work_event(row.id, event), delay)

    async def _dispatch(self):
        while True:
            event = await self._queue.get()
            self._inflight[event.keys] = asyncio.create_task(self._process(event))

    async def _process(self, event: WorkEvent):
        keys = event.keys
        try:
            async with self._reconcile_semaphore:
                await self._reconcile(event.object)
            # Success — reset the per-keys backoff counter.
            self._queue.forget(keys)
        except asyncio.CancelledError:
            # Shutdown/cancel must propagate, not be treated as a failure.
            raise
        except Exception:
            logger.exception("Failed to finalize %s %s", self.SOURCE, keys[0])
            # Failure — retry with a capped exponential backoff.
            self._queue.add_rate_limited(event)
        finally:
            self._queue.done(keys)
            # Drop the finished task; the returned Task is intentionally discarded.
            _ = self._inflight.pop(keys, None)

    async def _reconcile(self, event: Event):
        row_id = resolve_event_id(event)
        if row_id is None:
            return
        await self._finalize(row_id)

    async def _finalize(self, row_id: int):
        async with async_session() as session:
            row = await self.MODEL.one_by_id(session, row_id)
            if row is None or not row.is_deleting():
                # Already hard-deleted, or no longer marked for deletion.
                return

            principal = await Principal.one_by_id(session, row.owner_principal_id)
            if principal is None:
                # No principal -> no namespace -> cluster ops are impossible, so
                # the row can never finalize normally. Hard-delete it rather than
                # strand it in Deleting forever.
                logger.warning(
                    "%s %s references missing principal %s, hard-deleting row",
                    self.SOURCE,
                    row.name,
                    row.owner_principal_id,
                )
                await self._hard_delete(session, row)
                return
            owner_identifier = principal_namespace_identifier(principal)

            clusters = await self._live_clusters(session)

            blocked = await self._blocked_reason(session, row)
            if blocked is not None:
                await self._write_status(
                    session,
                    row,
                    finalizing=self._prune_finalizing(row, clusters),
                    phase_message=blocked,
                    # This path does not probe the clusters, so it cannot tell
                    # whether an unreachable-cluster hold is still running.
                    # Carrying an unverifiable stamp across it would let a stamp
                    # from an earlier hold expire a fresh one — the row would be
                    # released with no wait at all, which is the one thing the
                    # window exists to prevent. The wait restarts when the row
                    # is unblocked and the clusters are observed again.
                    unreachable_since=None,
                )
                self._requeue_after(row, self._finalize_interval)
                return
            session.expunge_all()

        probe = await self._probe_clusters(None, row, owner_identifier, clusters)
        finalizing, phase_message, unreachable_since = self._verdict(row, probe)
        if not finalizing:
            await self._hard_delete(None, row)
            return

        await self._write_status(
            None,
            row,
            finalizing=finalizing,
            phase_message=phase_message,
            unreachable_since=unreachable_since,
        )
        self._requeue_after(row, self._finalize_interval)

    async def _live_clusters(self, session: AsyncSession) -> List[Cluster]:
        """The live Kubernetes clusters — the ones that can hold a downstream object.

        A soft-deleted cluster is gone as far as the downstream CR is concerned:
        the apiserver proxy refuses it, so nothing can be deleted there and
        nothing has to be waited for either.
        """
        return await Cluster.all_by_fields(
            session,
            fields={
                "provider": ClusterProvider.Kubernetes,
                "deleted_at": None,
            },
        )

    @staticmethod
    def _prune_finalizing(row, clusters: List[Cluster]) -> List[int]:
        """Drop the clusters that are no longer live from ``status.finalizing``.

        A cluster that was removed from the database cannot hold the downstream
        object, so keeping it in the list would strand the row in ``Deleting``
        forever — the very symptom this controller exists to prevent.
        """
        status = row.status
        listed = (
            list(status.finalizing) if status is not None and status.finalizing else []
        )
        if not listed:
            return []
        live = {cluster.id for cluster in clusters}
        return sorted(cid for cid in listed if cid in live)

    async def _classify_probe_clusters(
        self,
        session: Optional[AsyncSession],
        row,
        clusters: List[Cluster],
    ) -> Tuple[List[Cluster], List[int], List[int]]:
        if session is None:
            async with async_session() as s:
                return await self._classify_probe_clusters(s, row, clusters)

        reachable: List[Cluster] = []
        finalizing: List[int] = []
        unreachable: List[int] = []
        status = row.status
        listed = status.finalizing if status is not None else None
        recorded = set(listed or [])
        for cluster in clusters:
            try:
                if not await _cluster_has_ready_worker(session, cluster):
                    if (
                        not await _cluster_has_worker(session, cluster)
                        and cluster.id not in recorded
                    ):
                        logger.info(
                            "Skipping cluster %s for %s %s: it has no worker",
                            cluster.id,
                            self.SOURCE,
                            row.name,
                        )
                        continue
                    unreachable.append(cluster.id)
                    continue
                reachable.append(cluster)
            except Exception:
                logger.exception(
                    "Failed checking the workers of cluster %s for %s %s",
                    cluster.id,
                    self.SOURCE,
                    row.name,
                )
                finalizing.append(cluster.id)
        return reachable, finalizing, unreachable

    async def _probe_clusters(
        self,
        session: Optional[AsyncSession],
        row,
        owner_identifier: str,
        clusters: List[Cluster],
    ) -> _ClusterProbe:
        """Probe every live cluster; delete the downstream CR where present.

        Returns the clusters that still hold the object, split into the ones
        that could be reached and the ones that could not (a cluster whose
        workers are all down). A cluster whose probe errored is kept so the
        next round retries it.
        """
        reachable, finalizing, unreachable = await self._classify_probe_clusters(
            session, row, clusters
        )
        for cluster in reachable:
            try:
                ops = self._build_ops(cluster, owner_identifier)
                async with ops:
                    if await self._probe_and_delete(ops, row, owner_identifier):
                        finalizing.append(cluster.id)
            except Exception:
                logger.exception(
                    "Failed probing cluster %s for %s %s",
                    cluster.id,
                    self.SOURCE,
                    row.name,
                )
                finalizing.append(cluster.id)
        # Normalize order: ``Cluster.all_by_fields`` has no ORDER BY, so the
        # same set of ids in a different row order must not trip the
        # change-gated status write (a spurious DB write + bus event every
        # finalize round).
        return _ClusterProbe(
            finalizing=sorted(finalizing),
            unreachable=sorted(unreachable),
        )

    def _verdict(
        self, row, probe: _ClusterProbe
    ) -> Tuple[List[int], Optional[str], Optional[Dict[int, datetime]]]:
        """What the row keeps waiting for after a probe round.

        Returns the clusters the row still waits for, the message to show, and
        the wait clock of the clusters that cannot be reached.
        """
        if not probe.unreachable:
            return probe.finalizing, None, None

        clocks = self._unreachable_clocks(row, probe.unreachable)
        expired = [
            cid for cid, since in clocks.items() if self._unreachable_expired(since)
        ]
        waiting = [cid for cid in clocks if cid not in expired]
        message = self._unreachable_message(waiting, expired)

        if expired:
            # The clusters stayed unreachable for the whole window: release them
            # rather than hold the row forever. The downstream objects may
            # survive in those clusters, but a row that can never finalize is
            # worse than a leftover object an operator can clean up.
            #
            # Their clocks are KEPT, which is what makes the give-up stick: a
            # cleared clock would be re-stamped on the next round, the clusters
            # would go back into ``finalizing``, and the row would wait — and
            # be released — over and over instead of once. A clock is dropped
            # when its cluster recovers, which is when the hold for it ends.
            status = row.status
            previous = status.phase_message if status is not None else None
            if previous != message:
                # On the transition only. The row is re-probed on every
                # requeue, and an unconditional warning would repeat it every
                # few seconds for as long as the row lives.
                logger.warning(
                    "%s %s gives up on unreachable cluster(s) %s after %ss; "
                    "the custom resource may still exist in those clusters",
                    self.SOURCE,
                    row.name,
                    ", ".join(str(cid) for cid in expired),
                    self._unreachable_tolerance,
                )

        return sorted(probe.finalizing + waiting), message, clocks

    def _unreachable_clocks(self, row, unreachable: List[int]) -> Dict[int, datetime]:
        """The wait clock of each cluster that cannot be reached.

        A cluster's clock starts when it is first seen unreachable and is kept
        until it recovers. It is per cluster on purpose: a row-level clock
        would let a fresh outage inherit an expired clock from another
        cluster's outage, and the row would then be released with no wait at
        all — the one thing the window exists to prevent.
        """
        now = datetime.now(timezone.utc)
        status = row.status
        stored = status.unreachable_since if status is not None else None
        stored = stored or {}
        clocks: Dict[int, datetime] = {}
        for cluster_id in unreachable:
            since = stored.get(cluster_id)
            if since is None:
                clocks[cluster_id] = now
            elif since.tzinfo is None:
                clocks[cluster_id] = since.replace(tzinfo=timezone.utc)
            else:
                clocks[cluster_id] = since
        return clocks

    def _unreachable_expired(self, since: datetime) -> bool:
        """Whether a cluster has been unreachable for longer than the window."""
        held = (datetime.now(timezone.utc) - since).total_seconds()
        return held >= self._unreachable_tolerance

    def _unreachable_message(self, waiting: List[int], expired: List[int]) -> str:
        """The message shown while the row waits for unreachable clusters.

        It has to say why the row is waiting, that the wait is bounded, and what
        is left behind if the bound passes — a user watching a row that will not
        move has no other way to learn any of them.
        """
        clauses = []
        if waiting:
            clauses.append(
                "Waiting for cluster(s) "
                + ", ".join(str(cid) for cid in waiting)
                + " to become reachable again (no ready worker) to finish the "
                "deletion"
            )
        if expired:
            clauses.append(
                "gave up on unreachable cluster(s) "
                + ", ".join(str(cid) for cid in expired)
                + ", whose custom resource may still exist"
            )
        if waiting:
            clauses.append(
                f"the row is released after {self._unreachable_tolerance}s anyway"
            )
        return "; ".join(clauses)

    def _build_ops(self, cluster: Cluster, owner_identifier: str) -> ClusterOps:
        return ClusterOps(
            server_api_port=self._config.get_api_port(),
            cluster_id=cluster.id,
            cluster_registration_token=cluster.registration_token,
            cluster_owner_principal_identifier=owner_identifier,
        )

    async def _write_status(
        self,
        session: Optional[AsyncSession],
        row,
        *,
        finalizing: Optional[List[int]] = None,
        phase_message: Optional[str] = None,
        unreachable_since: Optional[Dict[int, datetime]] = None,
    ):
        """Persist ``finalizing`` / ``phase_message`` / ``unreachable_since`` onto
        status — but only on a real change, so a steady wait re-queues without a
        DB write."""
        if session is None:
            async with async_session() as s:
                target = await self.MODEL.one_by_id(s, row.id)
                if target is None or not target.is_deleting():
                    return
                await self._write_status(
                    s,
                    target,
                    finalizing=finalizing,
                    phase_message=phase_message,
                    unreachable_since=unreachable_since,
                )
                return
        base = row.status or self.STATUS_CLS()
        target_finalizing = finalizing if finalizing is not None else base.finalizing
        if (
            base.phase_message == phase_message
            and (base.finalizing or []) == (target_finalizing or [])
            and base.unreachable_since == unreachable_since
        ):
            return
        updated = base.model_copy(
            update={
                "finalizing": target_finalizing,
                "phase_message": phase_message,
                "unreachable_since": unreachable_since,
            }
        )
        await row.update(session, source={"status": updated})

    async def _hard_delete(self, session: Optional[AsyncSession], row):
        if session is None:
            async with async_session() as s:
                target = await self.MODEL.one_by_id(s, row.id)
                if target is None:
                    return
                await self._hard_delete(s, target)
                return
        try:
            await row.delete(session)
        except IntegrityError:
            # RESTRICT backstop (a PVT still referenced by a PV): the reference
            # check above should have caught it, but a concurrent PV create could
            # slip in — wait and retry rather than crash.
            logger.info(
                "Deferring hard-delete of %s %s: still referenced downstream",
                self.SOURCE,
                row.name,
            )
            self._requeue_after(row, self._finalize_interval)
            # The failed transaction leaves the session unusable; roll back to
            # release locks/resources before it is returned to the pool. Done
            # last: rollback expires ``row``, and the log/requeue above still
            # need its attributes.
            await session.rollback()

    # -- subclass hooks ----------------------------------------------------- #

    async def _blocked_reason(self, session: AsyncSession, row) -> Optional[str]:
        """A human-readable reason the row must not be finalized yet, or None."""
        raise NotImplementedError

    async def _probe_and_delete(
        self, ops: ClusterOps, row, owner_identifier: str
    ) -> bool:
        """Whether the downstream CR is present on this cluster; delete it when
        so (it stays 'present' until a later probe confirms it is gone)."""
        raise NotImplementedError


class GPUInstancePersistentVolumeController(_PersistentVolumeFinalizeController):
    """Finalizes soft-deleted ``GPUInstancePersistentVolume`` rows."""

    MODEL = GPUInstancePersistentVolume
    STATUS_CLS = GPUInstancePersistentVolumeStatus
    SOURCE = "gpu_instance_persistent_volume_controller"

    async def _blocked_reason(self, session: AsyncSession, row) -> Optional[str]:
        # GPUInstance -> PV is ON DELETE SET NULL, so a hard-delete would silently
        # detach a volume still mounted by a running instance. Wait until every
        # active reference clears (a deleting instance clears its ref only once
        # its own hard-delete SET NULLs it).
        #
        # The FK is not phase-filtered, so a *Stopped* instance blocks reclaim
        # just as much as a running one. Report the instance name and phase rather
        # than the word "active": the user has to know which instance to release,
        # and calling a Stopped instance "active" is exactly the misleading part.
        #
        # Capped at three names, and fetched one over the cap so the overflow can
        # be STATED. Truncating silently made the message actively misleading: a
        # user who released the three listed instances would find the volume still
        # blocked, with the reason naming nothing new.
        stmt = (
            select(GPUInstance.name, GPUInstance.status)
            .where(GPUInstance.persistent_volume_id == row.id)
            .limit(_BLOCKED_REASON_HOLDERS + 1)
        )
        holders = (await session.exec(stmt)).all()
        if not holders:
            return None
        listed = holders[:_BLOCKED_REASON_HOLDERS]
        described = [_describe_holder(name, status) for name, status in listed]
        if len(holders) > _BLOCKED_REASON_HOLDERS:
            described.append("and others")
        return "waiting for GPU instance(s) to release this volume: " + ", ".join(
            described
        )

    async def _probe_and_delete(
        self, ops: ClusterOps, row, owner_identifier: str
    ) -> bool:
        # PV is namespaced; deleting by name is scoped to our own org_namespace
        # (a same-named PV in another Org's namespace is never touched) and is
        # idempotent. The return reports whether it still existed — i.e. this
        # cluster is still finalizing — in a single O(1) call (no list + scan).
        return await ops.delete_persistent_volume(row.name)


class GPUInstancePersistentVolumeTypeController(_PersistentVolumeFinalizeController):
    """Finalizes soft-deleted ``GPUInstancePersistentVolumeType`` rows."""

    MODEL = GPUInstancePersistentVolumeType
    STATUS_CLS = GPUInstancePersistentVolumeTypeStatus
    SOURCE = "gpu_instance_persistent_volume_type_controller"

    async def _blocked_reason(self, session: AsyncSession, row) -> Optional[str]:
        # PV -> PVT is ON DELETE RESTRICT, so PV before PVT: wait until no PV row
        # references this type before clearing the downstream PVTs and hard-
        # deleting the row (the RESTRICT is a hard-delete backstop).
        stmt = (
            select(GPUInstancePersistentVolume.id)
            .where(GPUInstancePersistentVolume.persistent_volume_type_id == row.id)
            .limit(1)
        )
        if (await session.exec(stmt)).first() is not None:
            return "waiting for referencing persistent volume(s) to be deleted first"
        return None

    async def _probe_and_delete(
        self, ops: ClusterOps, row, owner_identifier: str
    ) -> bool:
        # PVT is cluster-scoped; its downstream name folds in the owner
        # identifier. Deleting by that exact name is idempotent; the return
        # reports whether it still existed — i.e. this cluster is still
        # finalizing — in a single O(1) call (no list + scan).
        cluster_name = get_persistent_volume_type_name(
            row.name, principal_identifier=owner_identifier
        )
        return await ops.delete_persistent_volume_type(cluster_name)


class GPUInstanceTypeController:
    """Projects every Kubernetes cluster's operator InstanceType catalog into the
    ``gpu_instance_types`` table.

    Unlike :class:`GPUInstanceController` there is no DB bus source for the
    catalog itself: one list-then-watch per cluster over :class:`ClusterOps` is
    the sole source of truth, feeding a per-``(cluster_id, name)`` serial work
    queue drained by a single dispatcher. The ``Cluster`` bus is subscribed only
    to decide *which* clusters have a watcher.

    Per cluster rather than through the operator worker-gateway: the gateway
    carries only the clusters that opted into GPU-instance handling
    (``k8s_options.gpu_instance_options`` — see ``gpu_instances/gateway.py``), so
    a model-service cluster would never populate the projection and every
    ``gpu_type_selector`` deployment onto it would be rejected as "no synced GPU
    InstanceTypes". ``ClusterOps`` reaches each cluster's aggregated apiserver
    through ``/v2/clusters/{id}/proxy``, which is the same path the per-cluster
    ``/v2/gpu-instance-types`` route already uses for both cluster families.

    ADDED / MODIFIED upsert a row keyed by its ``snapshot`` — the row's durable
    identity (a content hash that excludes the mutable ``display_name``): the
    same snapshot revives/refreshes its row, a new snapshot inserts a NEW row and
    retires the previous active row for that ``(cluster_id, name)`` (a same-named
    type recreated with different resources is a different type, kept distinct so
    an instance stamped with the old snapshot still resolves). The observed
    ``status.detail`` is projected alongside: the operator backfills it
    asynchronously, so it typically arrives via a MODIFIED event after the ADDED
    (the snapshot hashes the spec only, so the backfill refreshes the same row).
    DELETED retires the active row. The queue keys on ``(cluster_id, name)`` so
    every event for one logical name is serialized (a delete-then-recreate of the
    same name must not race), while the DB identity is the ``snapshot``.

    Each (re)connect starts with a full catalog LIST (list-then-watch): the watch
    only carries *future* events, so without it a fresh table would leave every
    already-existing type unresolvable, and a DELETE missed during a reconnect gap
    would strand a type as permanently active. The resync populates present types
    and retires active rows the cluster's catalog no longer lists. Runs
    leader-only, like the other controllers (by virtue of its
    ``_start_controllers`` call site).
    """

    def __init__(self, config: Config):
        self._config = config
        # Per-``(cluster_id, name)`` serial queue with a LATEST-WINS coalescer.
        # The default coalescer keeps a pending DELETED sticky, which is wrong
        # here: a catalog DELETED is not terminal (a same-name type can be
        # recreated), so a later ADDED must win or the recreate is lost and the
        # type stays wrongly retired. Per-keys backoff (``add_rate_limited`` /
        # ``forget``) is driven from ``_process``.
        self._queue: WorkQueue = WorkQueue(coalesce=self._latest_wins)
        # In-flight per-keys worker tasks, tracked so shutdown can cancel them.
        self._inflight: Dict[Any, asyncio.Task] = {}
        # Consumes ``_queue`` and fans out one worker task per keys.
        self._dispatch_task: Optional[asyncio.Task] = None
        # One catalog watcher task per Kubernetes cluster, tagged with the
        # registration token it was built with: that token authenticates the
        # cluster proxy, so a rotated one invalidates the running watcher.
        self._watchers: Dict[int, Tuple[str, asyncio.Task]] = {}

    @staticmethod
    def _latest_wins(existing: WorkEvent, incoming: WorkEvent) -> WorkEvent:
        """Coalesce policy: the newest event always wins (no DELETED stickiness).

        A DELETED still jumps the ready queue (``WorkQueue`` priority), but it
        must not survive a later ADDED for the same key — that later ADDED is a
        recreate and has to be projected, not dropped."""
        return incoming

    async def start(self):
        self._dispatch_task = asyncio.create_task(self._dispatch())
        try:
            await self._watch_clusters()
        finally:
            tasks: List[asyncio.Task] = []
            if self._dispatch_task is not None:
                self._dispatch_task.cancel()
                tasks.append(self._dispatch_task)
            for task in list(self._inflight.values()):
                task.cancel()
                tasks.append(task)
            for _, task in list(self._watchers.values()):
                task.cancel()
                tasks.append(task)
            self._watchers.clear()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    # ======================================================================= #
    # Cluster set -> per-cluster watchers
    # ======================================================================= #

    async def _watch_clusters(self):
        """Keep exactly one catalog watcher alive per Kubernetes cluster.

        ``Cluster.subscribe`` replays every existing row first, so this both
        bootstraps the watchers at startup and tracks later create / delete /
        token changes. Reachability is deliberately NOT tracked here: an
        unreachable cluster simply fails its watcher's list and is retried with
        backoff, which avoids a second (Worker) subscription just to learn what
        the retry already discovers.
        """
        async for event in Cluster.subscribe(source=_INSTANCE_TYPE_SOURCE):
            try:
                self._reconcile_cluster(event)
            except Exception:
                logger.exception(
                    "Failed to reconcile the GPU instance type watcher set"
                )

    def _reconcile_cluster(self, event: Event):
        """Start / stop / restart one cluster's watcher from a bus event."""
        cluster: Cluster = event.data
        if cluster is None:
            # HEARTBEAT carries no row.
            return

        if (
            event.type == EventType.DELETED
            or event_field(cluster, "provider") != ClusterProvider.Kubernetes
        ):
            # A deleted cluster's rows go with it (``cluster_id`` is ON DELETE
            # CASCADE), so stopping the watcher is the whole cleanup, and the
            # id is all of it. Take that off the event rather than the payload:
            # a cross-instance DELETE arrives id-only (see Event, and the
            # cluster topic is not preloaded into the change-detector cache),
            # and a watcher left running here outlives the process.
            cluster_id = resolve_event_id(event)
            if cluster_id is not None:
                self._stop_watcher(cluster_id)
            return

        existing = self._watchers.get(cluster.id)
        if existing is not None and existing[0] == cluster.registration_token:
            return
        # Either no watcher yet, or the token it authenticates with was rotated
        # — the running one can no longer reach the cluster, so replace it.
        self._stop_watcher(cluster.id)
        self._watchers[cluster.id] = (
            cluster.registration_token,
            asyncio.create_task(
                self._watch_cluster(cluster.id, cluster.registration_token)
            ),
        )

    def _stop_watcher(self, cluster_id: int):
        entry = self._watchers.pop(cluster_id, None)
        if entry is not None:
            entry[1].cancel()

    # ======================================================================= #
    # Watch source -> work queue
    # ======================================================================= #

    async def _watch_cluster(self, cluster_id: int, registration_token: str):
        """List-then-watch one cluster's InstanceType catalog, forever.

        The resync runs on every (re)connect so a fresh table is populated and a
        delete missed during the previous gap is reconciled before the watch
        resumes. Failures back off up to :data:`_WATCH_BACKOFF_MAX` — a cluster
        with no reachable worker fails every attempt and may stay that way — and
        the backoff resets as soon as a resync succeeds.
        """
        delay = _WATCH_RECONNECT_INTERVAL
        while True:
            try:
                ops = ClusterOps(
                    server_api_port=self._config.get_api_port(),
                    cluster_id=cluster_id,
                    cluster_registration_token=registration_token,
                    # InstanceType is cluster-scoped, so the owner identifier —
                    # which only derives the org namespace of *namespaced* CRDs —
                    # never reaches the wire; the constructor requires one anyway.
                    cluster_owner_principal_identifier=PLATFORM_PRINCIPAL_NAME,
                )
                async with ops:
                    resource_version = await self._resync(ops, cluster_id)
                    delay = _WATCH_RECONNECT_INTERVAL
                    async for native in ops.watch_instance_types(resource_version):
                        self._on_watch_event(
                            cluster_id,
                            native.get("type"),
                            native.get("raw_object") or {},
                        )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(
                    "GPU instance type watch for cluster %s failed, "
                    "retrying in %ss: %s",
                    cluster_id,
                    delay,
                    e,
                )
            await asyncio.sleep(delay)
            delay = min(delay * 2, _WATCH_BACKOFF_MAX)

    async def _resync(self, ops: ClusterOps, cluster_id: int) -> Optional[str]:
        """List one cluster's catalog and reconcile it via the queue: enqueue an
        ADDED for every listed type, and a DELETED for every active row of that
        cluster the catalog no longer lists (a delete missed during a watch gap).
        Routing through the queue keeps the per-``(cluster_id, name)``
        serialization, so a concurrent watch event coalesces (latest-wins)
        instead of racing a direct write.

        An empty list is taken at face value — a cluster is allowed to define no
        instance types. Unlike an aggregate over subscriptions, this list either
        answers for the cluster or raises, so "no items" cannot be an outage in
        disguise.

        Returns the list's ``resourceVersion`` so the caller's watch resumes
        exactly where this snapshot ends, leaving no gap between the two.
        """
        result = await ops.list_instance_types()
        items = result.get("items") or []
        seen: set = set()
        for item in items:
            name = (item.get("metadata") or {}).get("name")
            if not name:
                continue
            keys = (cluster_id, name)
            self._queue.add(WorkEvent(keys=keys, type=WorkEventType.ADDED, object=item))
            seen.add(keys)
        async with async_session() as session:
            actives = await GPUInstanceType.all_by_fields(
                session, fields={"cluster_id": cluster_id, "deleted_at": None}
            )
        for row in actives:
            keys = (cluster_id, row.name)
            if keys not in seen:
                self._queue.add(
                    WorkEvent(keys=keys, type=WorkEventType.DELETED, object={})
                )
        return (result.get("metadata") or {}).get("resourceVersion")

    def _on_watch_event(self, cluster_id: int, verb: Optional[str], obj: dict) -> None:
        """Map one native Kubernetes watch event onto a queue event.

        The cluster id comes from the watcher, not the object: a raw CR carries
        no cluster identity. The object itself is carried on the event so the
        reconcile can build the row without a second fetch (the watch is the only
        source). Unexpected verbs and nameless objects are skipped so one odd
        event can't break the stream.
        """
        wtype = _WATCH_VERB_TO_WORK_EVENT.get(verb)
        if wtype is None:
            return
        name = (obj.get("metadata") or {}).get("name")
        if not name:
            return
        self._queue.add(WorkEvent(keys=(cluster_id, name), type=wtype, object=obj))

    # ======================================================================= #
    # Work queue — consumer (mirrors GPUInstanceController)
    # ======================================================================= #

    async def _dispatch(self):
        while True:
            event = await self._queue.get()
            self._inflight[event.keys] = asyncio.create_task(self._process(event))

    async def _process(self, event: WorkEvent):
        keys = event.keys
        try:
            await self._reconcile(event)
            # Success — reset the per-keys backoff counter.
            self._queue.forget(keys)
        except asyncio.CancelledError:
            # Shutdown/cancel must propagate, not be treated as a failure.
            raise
        except Exception:
            logger.exception("Failed to reconcile GPU instance type %s", keys)
            # Failure — retry with a capped exponential backoff.
            self._queue.add_rate_limited(event)
        finally:
            self._queue.done(keys)
            # Drop the finished task; the returned Task is intentionally discarded.
            _ = self._inflight.pop(keys, None)

    # ======================================================================= #
    # Reconcile — project the catalog event onto the DB row
    # ======================================================================= #

    async def _reconcile(self, event: WorkEvent):
        cluster_id, name = event.keys
        async with async_session() as session:
            if event.type == WorkEventType.DELETED:
                await self._retire_active(session, cluster_id, name)
            else:
                await self._upsert(session, cluster_id, name, event.object or {})

    async def _upsert(
        self, session: AsyncSession, cluster_id: int, name: str, obj: dict
    ):
        """Project an ADDED/MODIFIED catalog object onto a row, keyed by the
        ``snapshot`` (the row's durable identity).

        The snapshot excludes the mutable ``display_name`` (and the observed
        ``status.detail``, which lives outside the spec), so:

        - the exact snapshot already exists -> revive it (if soft-deleted) and
          refresh its ``spec`` (a ``display_name`` edit) and ``status`` (the
          operator's asynchronous ``status.detail`` backfill, which arrives via
          MODIFIED without any spec change);
        - a new snapshot -> a genuinely different definition (e.g. a same-named
          type recreated with different resources): retire the current active row
          for this ``(cluster_id, name)`` and insert a NEW row, so an instance
          stamped with the old snapshot still resolves against the old (now
          soft-deleted) row and the two sides never silently diverge.

        A ``snapshot`` unique-constraint ``IntegrityError`` (a concurrent insert
        of the same identity) falls back to re-query-by-snapshot + revive.
        """
        spec = GPUInstanceTypeSpec.model_validate(obj.get("spec") or {})
        # ``status`` absent (never backfilled yet) means "no status information"
        # — it must NOT overwrite an already-persisted detail; a present status
        # is authoritative and always projected.
        status: Optional[GPUInstanceTypeStatusPublic] = None
        if "status" in obj:
            status = GPUInstanceTypeStatusPublic.model_validate(obj.get("status") or {})
        # Provenance marker: the operator stamps this label on the types it
        # derives from node flavors. It is deliberately outside both snapshots,
        # so it cannot ride in on the row's identity — a label that only appears
        # on a later MODIFIED has to be projected by ``_revive`` too.
        labels = (obj.get("metadata") or {}).get("labels") or {}
        derived_from_node = labels.get(DERIVED_FROM_NODE_LABEL) == "true"
        candidate = GPUInstanceType(cluster_id=cluster_id, name=name, spec=spec)
        snapshot = candidate.compute_snapshot()
        definition_snapshot = candidate.compute_definition_snapshot()
        existing = await GPUInstanceType.first_by_fields(
            session, fields={"snapshot": snapshot}
        )
        if existing is not None:
            await self._revive(
                session, existing, spec, status, derived_from_node, definition_snapshot
            )
            return
        # A new definition supersedes the current active row for this name, so at
        # most one snapshot is ever active per ``(cluster_id, name)``. Retire
        # without committing so the retire + insert land as ONE transaction — no
        # window where a concurrent ``_resolve_type_snapshot`` sees zero active
        # rows, and no crash-between-commits leaving the name with no active row.
        await self._retire_active(session, cluster_id, name, auto_commit=False)
        try:
            await GPUInstanceType.create(
                session,
                source={
                    "cluster_id": cluster_id,
                    "name": name,
                    "spec": spec,
                    "status": status,
                    "snapshot": snapshot,
                    "definition_snapshot": definition_snapshot,
                    "derived_from_node": derived_from_node,
                },
            )
        except IntegrityError:
            # ``save`` already rolled the transaction back; a concurrent writer
            # inserted this snapshot -> revive/update that row instead. The
            # rollback also reverted the ``_retire_active`` above, so re-retire
            # before reviving — otherwise the old active row and the revived one
            # would both stay active, breaking "at most one active row per
            # (cluster_id, name)".
            existing = await GPUInstanceType.first_by_fields(
                session, fields={"snapshot": snapshot}
            )
            if existing is not None:
                await self._retire_active(session, cluster_id, name, auto_commit=False)
                await self._revive(
                    session,
                    existing,
                    spec,
                    status,
                    derived_from_node,
                    definition_snapshot,
                )

    @staticmethod
    async def _revive(
        session: AsyncSession,
        existing: GPUInstanceType,
        spec: GPUInstanceTypeSpec,
        status: Optional[GPUInstanceTypeStatusPublic],
        derived_from_node: bool,
        definition_snapshot: Optional[str] = None,
    ):
        """Refresh ``spec`` (a ``display_name`` edit) and ``status`` (the
        operator's ``status.detail`` backfill), and clear ``deleted_at`` —
        reviving a soft-deleted row, skipped when it is already active and
        unchanged so a watch re-LIST does not churn writes. A ``None`` status
        means the event carried no status information, so the persisted status
        is left untouched. The ``snapshot`` is unchanged by definition (it
        identified this row). Mirrors the ``deleted_at`` revive idiom in
        ``server/services.py``.

        That skip is load-bearing: a status rewrite that only moved the
        (unpersisted) resource ledger must not reach the DB, because every row
        write publishes on the internal bus and the list route puts one SSE
        stream per open page on the other end of it. The persisted status fields
        enter the comparison on their own — Pydantic's ``__eq__`` compares every
        field — so widening ``GPUInstanceTypeStatusPublic`` needs no edit here.
        ``derived_from_node`` does need its own clause: it is a real column, not
        a field of ``status``, so without it a marker stamped on a later
        MODIFIED would be swallowed by the skip.

        ``definition_snapshot`` is also written when the row predates that
        column (upgrade backfill): the migration adds it NULL, and the first
        watch re-LIST after the upgrade fills every active row in place. It is a
        pure function of ``(name, spec)``, so writing it never changes identity.
        Soft-deleted rows are never re-LISTed and stay NULL — the metering read
        path derives the value on the fly for those.
        """
        needs_definition_snapshot = (
            definition_snapshot is not None
            and existing.definition_snapshot != definition_snapshot
        )
        if (
            existing.deleted_at is None
            and existing.spec == spec
            and (status is None or existing.status == status)
            and existing.derived_from_node == derived_from_node
            and not needs_definition_snapshot
        ):
            return
        source: Dict[str, Any] = {
            "spec": spec,
            "deleted_at": None,
            "derived_from_node": derived_from_node,
        }
        if status is not None:
            source["status"] = status
        if needs_definition_snapshot:
            source["definition_snapshot"] = definition_snapshot
        await existing.update(session, source=source)

    @staticmethod
    async def _retire_active(
        session: AsyncSession,
        cluster_id: int,
        name: str,
        *,
        auto_commit: bool = True,
    ):
        """Soft-delete the current active row for ``(cluster_id, name)``, if any
        — driven by a DELETED event and by a new snapshot superseding the old
        definition. A no-op when nothing is active. DELETED may be a spec-less
        tombstone, so this keys on ``(cluster_id, name)``, not the snapshot.
        ``auto_commit=False`` defers the commit so a caller can bundle the retire
        with a following insert into one transaction."""
        active = await GPUInstanceType.first_by_fields(
            session,
            fields={"cluster_id": cluster_id, "name": name, "deleted_at": None},
        )
        if active is not None:
            await active.delete(session, soft=True, auto_commit=auto_commit)
