"""Motor member identities and current Conductor telemetry from Prometheus."""

import asyncio
from ipaddress import IPv4Address
import logging
import time
from typing import Dict, Mapping, Optional, Sequence, Tuple

import aiohttp

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.model_metrics import (
    KVConductorInstanceStatus,
    KVConductorPublisherStatus,
    KVConductorStatus,
)
from gpustack.schemas.models import Model, ModelInstance
from gpustack.server.pd.motor_config import HYBRID_FALLBACK_FEATURE
from gpustack.server.pd.motor_membership import (
    desired_sources,
    fingerprint,
    get_motor_state,
)
from gpustack.server.pd.runtime import load_pd_execution_model
from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE, KV_EVENTS_PORT
from .prometheus import prometheus_url, query_instant
from .queries import MetricQueryScope, deduplicate_instant

logger = logging.getLogger(__name__)
MotorPeerIds = Dict[Tuple[int, str, str, str], int]
_SNAPSHOT_MAX_AGE_SECONDS = 45
_SNAPSHOT_CLOCK_SKEW_SECONDS = 5
_SOURCE = {'source_kind': 'kv_conductor', 'source_name': 'kv_conductor'}
_FAMILIES = (
    'health',
    'sampled_at_seconds',
    'index_blocks',
    'publisher_registered',
)


async def motor_upstream_ids(
    session,
    model: Model,
    routers: Sequence[ModelInstance],
    members: Sequence[ModelInstance],
    worker_ips: Mapping[int, str],
) -> MotorPeerIds:
    """Resolve native endpoint IDs through each authorized Router's allocation."""
    peer_ids = {}
    by_job = {f'gpustack-{item.id}': item for item in members}
    projected = {}
    for router in routers:
        if not router.group_id or router.draining_since is not None:
            continue
        try:
            state = get_motor_state(router)
            if state is None or not state.confirmed_fingerprint:
                continue
            revision = router.pd_revision_id
            if revision not in projected:
                projected[revision] = await load_pd_execution_model(
                    session, model, revision
                )
            running_model = projected[revision]
            features = running_model.disaggregation.features
            sources = desired_sources(
                running_model,
                router,
                members,
                worker_ips,
                affinity='kv_event_routing' in features,
                hybrid_fallback=HYBRID_FALLBACK_FEATURE in features,
            )
        except (ValueError, ConflictException):
            logger.debug('Motor member identity unavailable for Router %s', router.id)
            continue
        if fingerprint(sources) != state.confirmed_fingerprint:
            continue
        for identity, source in sources.items():
            native_id = state.identities.get(identity)
            if native_id is None:
                continue
            member = by_job.get(source['job_name'])
            if member is None:
                continue
            for endpoints in source['endpoints'].values():
                for endpoint in endpoints.values():
                    key = (router.id, str(native_id), str(endpoint['id']), member.role)
                    peer_ids[key] = member.id
    return peer_ids


async def _read_snapshot_family(client, url, scope, family, now):
    selector = f'gpustack:kv_conductor_{family}{scope.selector(_SOURCE)}'
    expression = selector
    if family == 'health':
        expression = (
            f'({selector}) and '
            f'(timestamp({selector}) >= time() - {_SNAPSHOT_MAX_AGE_SECONDS})'
        )
    try:
        guarded = scope.guard(expression, latest_scrape_sample=selector)
        rows = await query_instant(client, url, guarded, now)
        return deduplicate_instant(rows)
    except (
        AttributeError,
        TypeError,
        ValueError,
        aiohttp.ClientError,
        OSError,
        asyncio.TimeoutError,
    ):
        logger.debug(
            'KV Conductor %s scrape unavailable for model %s', family, scope.model_id
        )
        return None


def _samples_by_instance(rows, authorized):
    samples = {}
    for row in rows:
        labels = row['metric']
        if labels.get('source_kind') != _SOURCE['source_kind']:
            continue
        instance = authorized.get(labels.get('model_instance_id'))
        if instance is not None:
            samples.setdefault(instance.id, []).append((labels, float(row['value'][1])))
    return samples


def _value(samples, instance_id):
    rows = samples.get(instance_id, ())
    return rows[0][1] if len(rows) == 1 else None


def _event_endpoint(instance, worker_ips):
    band = (instance.named_ports or {}).get(KV_EVENTS_PORT)
    port = getattr(band, 'base', None)
    if not port or not 0 < port <= 65535:
        return None
    try:
        host = IPv4Address(worker_ips.get(instance.worker_id) or '')
    except ValueError:
        return None
    return f'tcp://{host}:{port}'


def _publisher_status(conductor, instances, worker_ips, peers, registrations, engine):
    group = conductor.group_id
    routers = {
        item.id
        for item in instances
        if item.role == 'router'
        and item.group_id == group
        and item.pd_revision_id == conductor.pd_revision_id
    }
    native_ids = {
        peer_id: native_id
        for (router, native_id, rank, role), peer_id in peers.items()
        if router in routers and rank == '0' and role == 'prefill'
    }
    registered = {
        (
            labels.get('native_publisher_id'),
            labels.get('dp_rank'),
            labels.get('event_endpoint'),
        )
        for labels, value in registrations or ()
        if value == 1
    }
    for item in instances:
        if (
            not group
            or item.role != 'prefill'
            or item.group_id != group
            or item.pd_revision_id != conductor.pd_revision_id
            or item.draining_since is not None
        ):
            continue
        endpoint = _event_endpoint(item, worker_ips)
        native_id = native_ids.get(item.id)
        state = 'unknown'
        if registrations is not None and endpoint and native_id and engine:
            key = (f'{engine}-prefill-{native_id}', '0', endpoint)
            state = 'registered' if key in registered else 'unregistered'
        yield KVConductorPublisherStatus(
            upstream_instance_id=item.id,
            instance_name=item.name,
            dp_rank=0,
            event_endpoint=endpoint,
            registration=state,
        )


def _conductor_status(conductor, instances, worker_ips, peers, samples, now, engine):
    sampled_at = _value(samples.get('sampled_at_seconds', {}), conductor.id)
    blocks = _value(samples.get('index_blocks', {}), conductor.id)
    health = _value(samples.get('health', {}), conductor.id)
    status = 'unavailable'
    if sampled_at is not None and 0 < sampled_at <= now + _SNAPSHOT_CLOCK_SKEW_SECONDS:
        if now - sampled_at > _SNAPSHOT_MAX_AGE_SECONDS:
            status = 'stale'
        elif blocks is not None and blocks >= 0 and blocks.is_integer():
            status = 'available'
    publisher_samples = samples.get('publisher_registered')
    registrations = None
    if status == 'available' and publisher_samples is not None:
        registrations = publisher_samples.get(conductor.id, [])
    publishers = list(
        _publisher_status(
            conductor, instances, worker_ips, peers, registrations, engine
        )
    )
    registered = None
    if registrations is not None and all(
        item.registration != 'unknown' for item in publishers
    ):
        registered = sum(item.registration == 'registered' for item in publishers)
    return KVConductorInstanceStatus(
        instance_id=conductor.id,
        instance_name=conductor.name,
        health={0.0: 'unhealthy', 1.0: 'healthy'}.get(health, 'unknown'),
        status=status,
        sampled_at=sampled_at,
        index_blocks=int(blocks) if status == 'available' else None,
        registered_prefills=registered,
        registered_dp=registered,
        publishers=publishers,
    )


async def collect_kv_conductor_status(
    model: Model,
    instances: Sequence[ModelInstance],
    worker_ips: Mapping[int, str],
    peers: MotorPeerIds,
    *,
    client: aiohttp.ClientSession,
    now: Optional[float] = None,
) -> KVConductorStatus:
    """Collect live values for a caller's authorized Conductor and Prefill instances."""
    conductors = [
        instance for instance in instances if instance.role == KV_CONDUCTOR_ROLE
    ]
    if not conductors:
        return KVConductorStatus(model_id=model.id)
    now = now if now is not None else time.time()
    assigned = {str(item.id): item for item in conductors if item.worker_id}
    samples = {}
    url = prometheus_url() if assigned and model.cluster_id is not None else None
    if url:
        scope = MetricQueryScope(
            model.cluster_id,
            model.id,
            tuple(item.id for item in assigned.values()),
            (KV_CONDUCTOR_ROLE,),
            launches=tuple(
                (item.id, item.worker_id, item.restart_count or 0)
                for item in assigned.values()
            ),
        )
        rows = await asyncio.gather(
            *(
                _read_snapshot_family(client, url, scope, family, now)
                for family in _FAMILIES
            )
        )
        samples = {
            key: _samples_by_instance(value, assigned)
            for key, value in zip(_FAMILIES, rows)
            if value is not None
        }
    # The managed Motor plan only admits vLLM Prefill publishers.
    engine = 'vllm'
    return KVConductorStatus(
        model_id=model.id,
        instances=[
            _conductor_status(item, instances, worker_ips, peers, samples, now, engine)
            for item in conductors
        ],
    )
