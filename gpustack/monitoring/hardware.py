"""Authorized history of stable hardware currently associated with a model."""

import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import math
import re
import time
from typing import Collection, Dict, FrozenSet, List, Optional, Sequence

import aiohttp
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import InvalidException
from gpustack.api.tenant import (
    TenantContext,
    tenant_list_conditions,
    tenant_stream_filter,
)
from gpustack.schemas.models import Model, ModelInstance, member_worker_ids
from gpustack.schemas.model_metrics import (
    MetricDimensions,
    MetricSeries,
    MetricSummary,
    ModelMetric,
    ModelResourceMetrics,
    ResourceDevice,
    ResourceWorker,
)
from gpustack.schemas.workers import Worker
from gpustack.utils.hardware_metrics import (
    gpu_identity,
    is_gpu_partition,
    verified_gpu_devices,
)
from gpustack.utils.model_instance_workers import (
    get_model_instance_workloads,
)

from . import prometheus as prometheus_query
from .catalog import (
    HARDWARE_DEFINITIONS as _DEFINITIONS,
    HARDWARE_KEYS,
    HARDWARE_KINDS,
    HARDWARE_QUERY_PROFILES,
    RDMA_COUNTER_SUPPORT_KEY,
    RDMA_HARDWARE_KEYS,
)
from . import config as query_config
from .time_range import MonitoringInterval, monitoring_interval

HISTORY_SCOPE = 'owner_qualified_current_associated_resources'
COLLECTION_TIMEOUT_SECONDS = 12
MAX_RESOURCE_TARGETS = 512
logger = logging.getLogger(__name__)


@dataclass
class _Device:
    public: ResourceDevice
    worker: Worker
    identity: Optional[tuple]


@dataclass(frozen=True)
class _Target:
    labels: Optional[Dict[str, str]]
    dimensions: MetricDimensions
    name: str
    scope: str
    reason: Optional[str] = None


@dataclass(frozen=True)
class RDMAPortTarget:
    """Physical RDMA port inventory entry used for worker-scoped metric matching."""

    adapter: str
    port: str
    link_layer: str
    supported_counters: FrozenSet[str] = frozenset()

    def __post_init__(self):
        object.__setattr__(self, 'port', str(self.port))
        object.__setattr__(
            self,
            'supported_counters',
            frozenset(self.supported_counters or ()),
        )

    @property
    def name(self) -> str:
        return f'{self.adapter}:{self.port}'

    def labels(self, worker_labels: Dict[str, str]) -> Dict[str, str]:
        return {
            **worker_labels,
            'adapter': self.adapter,
            'port': self.port,
            'link_layer': self.link_layer,
        }

    def dimensions(self, worker_id: int) -> MetricDimensions:
        return MetricDimensions(
            worker_id=worker_id,
            adapter=self.adapter,
            port=self.port,
            link_layer=self.link_layer,
        )

    def supports(self, key: str) -> bool:
        support_key = RDMA_COUNTER_SUPPORT_KEY.get(key)
        if support_key is None:
            return True
        return support_key in self.supported_counters


def _number(value, minimum=None, maximum=None):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    if minimum is not None and number < minimum:
        return None
    if maximum is not None and number > maximum:
        return None
    return number


_LABEL_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_REQUIRED_WORKER_LABEL_KEYS = ('worker_id', 'worker_uuid', 'owner_principal_id')


def _worker_identity(worker) -> Optional[Dict[str, str]]:
    worker_id = getattr(worker, 'id', None)
    uuid = worker.worker_uuid
    owner = worker.owner_principal_id
    if type(worker_id) is not int or worker_id <= 0:
        return None
    if not isinstance(uuid, str) or not uuid.strip():
        return None
    if owner is not None and (type(owner) is not int or owner <= 0):
        return None
    return {
        'worker_id': str(worker_id),
        'worker_uuid': uuid,
        'owner_principal_id': str(owner or ''),
    }


def _validate_worker_labels(worker_labels: Dict[str, str]) -> None:
    if not isinstance(worker_labels, dict):
        raise ValueError('Worker labels must be a mapping')
    for required in _REQUIRED_WORKER_LABEL_KEYS:
        if required not in worker_labels or not isinstance(
            worker_labels[required], str
        ):
            raise ValueError(f'Missing or invalid required worker label: {required}')
    if (
        not worker_labels['worker_id'].strip()
        or not worker_labels['worker_uuid'].strip()
    ):
        raise ValueError('Worker identity labels must be non-empty')
    for key, value in worker_labels.items():
        if not isinstance(key, str) or not _LABEL_NAME.fullmatch(key):
            raise ValueError(f'Invalid PromQL label name: {key}')
        if not isinstance(value, str):
            raise ValueError(f'Invalid PromQL label value for {key}')


def _selector(family, labels):
    matchers = ','.join(f'{key}={json.dumps(value)}' for key, value in labels.items())
    return f'gpustack:{family}{{{matchers}}}'


def _fresh(selector, profile='hardware_gauge', *, not_before=None):
    config = query_config.get_query_config()
    expression = config.query(
        profile,
        'gauge',
        'sample',
        scope='hardware',
        selector=selector,
        freshness_seconds=config.time_windows.hardware.freshness_seconds,
    )
    return (
        config.common(
            'sample_since', expression=expression, selector=selector, start=not_before
        )
        if not_before is not None
        else expression
    )


def build_hardware_gauge_query(
    key: str,
    worker_labels: Dict[str, str],
    *,
    not_before: Optional[float] = None,
) -> str:
    """Build a single-vector worker-scoped PromQL expression for a hardware gauge."""
    if key not in _DEFINITIONS or HARDWARE_KINDS[key] != 'gauge':
        raise ValueError(f'Unknown or non-gauge hardware metric: {key}')
    _validate_worker_labels(worker_labels)
    if not_before is not None and (
        isinstance(not_before, bool)
        or not isinstance(not_before, (int, float))
        or not math.isfinite(not_before)
    ):
        raise ValueError('Invalid hardware gauge not_before timestamp')
    selector = _selector(_DEFINITIONS[key][0], worker_labels)
    return _fresh(selector, HARDWARE_QUERY_PROFILES[key], not_before=not_before)


def _hardware_counter_query(
    key: str,
    worker_labels: Dict[str, str],
    operation: str,
    window_seconds: float,
) -> str:
    if key not in _DEFINITIONS or HARDWARE_KINDS[key] != 'counter':
        raise ValueError(f'Unknown or non-counter hardware metric: {key}')
    _validate_worker_labels(worker_labels)
    if (
        isinstance(window_seconds, bool)
        or not math.isfinite(window_seconds)
        or window_seconds <= 0
    ):
        raise ValueError('Invalid hardware counter window')
    selector = _selector(_DEFINITIONS[key][0], worker_labels)
    return query_config.get_query_config().query(
        HARDWARE_QUERY_PROFILES[key],
        'counter',
        operation,
        scope='hardware',
        selector=selector,
        window_seconds=window_seconds,
    )


def build_hardware_counter_increase_query(
    key: str,
    worker_labels: Dict[str, str],
    window_seconds: float,
) -> str:
    """Build a single-vector worker-scoped PromQL increase() query for a counter."""
    return _hardware_counter_query(key, worker_labels, 'increase', window_seconds)


def build_hardware_counter_rate_query(
    key: str,
    worker_labels: Dict[str, str],
    rate_window_seconds: float,
) -> str:
    """Build a single-vector worker-scoped PromQL rate() query for a counter."""
    return _hardware_counter_query(key, worker_labels, 'rate', rate_window_seconds)


def build_hardware_counter_window_rate_query(
    key: str,
    worker_labels: Dict[str, str],
    window_seconds: float,
) -> str:
    """Build a single-vector worker-scoped PromQL window rate query for a counter."""
    increase = build_hardware_counter_increase_query(key, worker_labels, window_seconds)
    return query_config.get_query_config().query(
        HARDWARE_QUERY_PROFILES[key],
        'counter',
        'window_rate',
        scope='hardware',
        expression=increase,
        window_seconds=window_seconds,
    )


def _matches(row, labels):
    actual = row.get('metric', {})
    return all(actual.get(key) == value for key, value in labels.items())


def _current(device):
    partition = device is not None and is_gpu_partition(device)
    values = {
        'gpu_utilization': getattr(
            getattr(device, 'core', None), 'utilization_rate', None
        ),
        'gpu_memory_used': getattr(getattr(device, 'memory', None), 'used', None),
        'gpu_memory_total': getattr(getattr(device, 'memory', None), 'total', None),
        'gpu_power': getattr(device, 'power_used', None),
        'gpu_temperature': getattr(device, 'temperature', None),
    }
    return {
        key: (
            None
            if partition and key in ('gpu_utilization', 'gpu_power', 'gpu_temperature')
            else _number(value, *_DEFINITIONS[key][2:])
        )
        for key, value in values.items()
    }


def _device(worker, index, instance_ids):
    candidates = (
        [d for d in (worker.status.gpu_devices or []) if d.index == index]
        if worker.status
        else []
    )
    device = candidates[0] if len(candidates) == 1 else None
    verified = (
        verified_gpu_devices(worker.status.gpu_devices or []) if worker.status else []
    )
    identity = (
        gpu_identity(device) if device is not None and device in verified else None
    )
    labels = _worker_identity(worker)
    if labels is None:
        identity = None
    key = [
        worker.id,
        worker.worker_uuid,
        worker.owner_principal_id,
        identity or ['unresolved', index],
    ]
    opaque = sha256(json.dumps(key).encode()).hexdigest()[:32]
    heartbeat = getattr(worker, 'heartbeat_time', None)
    reported_at = (
        _number(heartbeat.timestamp())
        if heartbeat is not None and heartbeat.utcoffset() is not None
        else None
    )
    public = ResourceDevice(
        id=opaque,
        worker_id=worker.id,
        worker_name=worker.name,
        name=device.name if device is not None else 'GPU',
        index=index,
        chip_index=device.device_chip_index if device is not None else None,
        scope=(
            'partition'
            if device is not None and is_gpu_partition(device)
            else 'physical_gpu'
        ),
        model_instance_ids=sorted(instance_ids),
        history_available=False,
        reason=('no_samples' if identity else 'device_identity_unresolved'),
        current=_current(device),
        last_reported_at=reported_at,
    )
    return _Device(public, worker, identity)


def _allocated_gpus(instance):
    """Read device allocation independently of listener readiness or ports."""
    allocations = {worker_id: set() for worker_id in member_worker_ids(instance)}
    if instance.worker_id is not None:
        allocations[instance.worker_id].update(instance.gpu_indexes or [])
    servers = instance.distributed_servers
    for member in (servers.subordinate_workers or []) if servers else []:
        if member.worker_id is not None:
            allocations.setdefault(member.worker_id, set()).update(
                member.gpu_indexes or []
            )
    for workload in get_model_instance_workloads(instance) or []:
        indexes = allocations.setdefault(workload.worker_id, set())
        for placement in workload.dp_rank_placements:
            indexes.update(placement.gpu_indexes)
    return allocations


async def _associated_devices(instances, ctx, session):
    associations, worker_ids = {}, set()
    for instance in instances:
        for worker_id, indexes in _allocated_gpus(instance).items():
            worker_ids.add(worker_id)
            for index in indexes:
                associations.setdefault((worker_id, index), set()).add(instance.id)
    if not worker_ids:
        return [], {}, associations, worker_ids
    result = await session.exec(
        select(Worker).where(
            Worker.id.in_(worker_ids),
            Worker.deleted_at.is_(None),
            *tenant_list_conditions(ctx, Worker),
        )
    )
    visible = tenant_stream_filter(ctx, Worker)
    workers = {
        w.id: w
        for w in result.all()
        if w.id in worker_ids and visible(w) and not w.deleted_at
    }
    devices = [
        _device(workers[worker_id], index, ids)
        for (worker_id, index), ids in sorted(associations.items())
        if worker_id in workers
    ]
    return devices, workers, associations, worker_ids


def _empty(key, status, reason, scope='physical_gpu'):
    kind = HARDWARE_KINDS[key]
    return ModelMetric(
        kind=kind,
        unit=_DEFINITIONS[key][1],
        measurement_scope=scope,
        status=status,
        reason=reason,
        supported_statistics=['rate'] if kind == 'counter' else ['current'],
    )


async def _identity_presence(devices, client, url, end, semaphore):
    selectors = {
        _selector('worker_gpu_identity_info', _worker_identity(d.worker))
        for d in devices
        if d.identity is not None
    }
    if not selectors:
        return
    async with semaphore:
        rows = await prometheus_query.query_instant(
            client, url, ' or '.join(_fresh(s) for s in sorted(selectors)), end
        )
    for device in devices:
        if device.identity is None:
            continue
        device.public.reason = 'legacy_history_unavailable'
        labels = {
            **_worker_identity(device.worker),
            'gpu_uuid': device.identity[0],
            'gpu_chip_index': str(device.identity[1]),
            'gpu_index': str(device.public.index),
        }
        if any(
            _matches(row, labels)
            and _number(row.get('value', [None, None])[1], 0) not in (None, 0)
            for row in rows
        ):
            device.public.history_available = True
            device.public.reason = None


def _samples(rows, labels, bounds, field):
    samples = {}
    for row in rows:
        if not _matches(row, labels):
            continue
        values = row.get(field, [])
        if field == 'value':
            values = [values]
        for pair in values:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            timestamp = _number(pair[0], 0)
            if timestamp is None:
                continue
            value = _number(pair[1], *bounds)
            if timestamp not in samples:
                samples[timestamp] = value
            elif samples[timestamp] != value:
                samples[timestamp] = None
    return sorted(samples.items())


async def _query_metric(
    key,
    labels,
    dimensions,
    scope,
    response,
    client,
    url,
    semaphore,
    empty_reason='no_samples',
):
    definition = _DEFINITIONS[key]
    expression = _fresh(_selector(definition[0], labels), HARDWARE_QUERY_PROFILES[key])

    async def query(kind):
        async with semaphore:
            if kind == 'range':
                return await prometheus_query.query_range(
                    client, url, expression, response.start, response.end, response.step
                )
            return await prometheus_query.query_instant(
                client, url, expression, response.end
            )

    try:
        tasks = [asyncio.create_task(query(kind)) for kind in ('range', 'instant')]
        try:
            history, current = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        points = _samples(history, labels, definition[2:], 'values')
        latest = _samples(current, labels, definition[2:], 'value')
        value = latest[-1][1] if latest else None
        has_history = any(value is not None for _, value in points)
        status = (
            'available' if value is not None else 'stale' if has_history else 'no_data'
        )
        reason = (
            None
            if status == 'available'
            else 'no_recent_samples' if has_history else empty_reason
        )
        metric = _empty(key, status, reason, scope)
        metric.series = [
            MetricSeries(
                name=key, statistic='current', dimensions=dimensions, points=points
            )
        ]
        metric.summaries = [
            MetricSummary(statistic='current', dimensions=dimensions, value=value)
        ]
        response.metrics[key] = metric
    except Exception as exc:
        logger.warning('Hardware metric %s query failed (%s)', key, type(exc).__name__)
        response.metrics[key] = _empty(key, 'query_error', 'query_failed', scope)


async def _collect_history(devices, selected, worker, response, client, url):
    semaphore = asyncio.Semaphore(4)
    deadline = asyncio.get_running_loop().time() + COLLECTION_TIMEOUT_SECONDS
    try:
        await asyncio.wait_for(
            _identity_presence(devices, client, url, response.end, semaphore),
            timeout=COLLECTION_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.warning('GPU identity presence query failed (%s)', type(exc).__name__)
        for device in devices:
            if device.identity is not None:
                device.public.reason = 'query_failed'
    jobs = []
    for key in HARDWARE_KEYS:
        gpu = key.startswith('gpu_')
        scope = selected.public.scope if gpu and selected else 'worker'
        if gpu and (selected is None or selected.identity is None):
            response.metrics[key] = _empty(
                key, 'unsupported', 'device_identity_unresolved', scope
            )
            continue
        if (
            gpu
            and selected.public.scope == 'partition'
            and key in ('gpu_power', 'gpu_temperature', 'gpu_utilization')
        ):
            response.metrics[key] = _empty(
                key, 'unsupported', 'metric_not_provided', scope
            )
            continue
        labels = _worker_identity(worker) if worker else None
        if labels is None:
            response.metrics[key] = _empty(
                key, 'unsupported', 'source_identity_unresolved', scope
            )
            continue
        dimensions = MetricDimensions(worker_id=worker.id)
        if gpu:
            labels.update(
                gpu_uuid=selected.identity[0], gpu_chip_index=str(selected.identity[1])
            )
            dimensions.device_id = selected.public.id
        response.metrics[key] = _empty(key, 'query_error', 'query_failed', scope)
        empty_reason = (
            'legacy_history_unavailable'
            if gpu and selected.public.reason == 'legacy_history_unavailable'
            else 'no_samples'
        )
        jobs.append((key, labels, dimensions, scope, empty_reason))
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        logger.warning(
            'Hardware metric collection timed out before queries (selected resource)'
        )
        return
    try:
        await asyncio.wait_for(
            asyncio.gather(
                *(
                    _query_metric(
                        *job[:4],
                        response,
                        client,
                        url,
                        semaphore,
                        empty_reason=job[4],
                    )
                    for job in jobs
                )
            ),
            timeout=remaining,
        )
    except asyncio.TimeoutError:
        logger.warning(
            'Hardware metric collection timed out during queries (selected resource)'
        )


def _device_target(key, device):
    public = device.public
    dimensions = MetricDimensions(worker_id=public.worker_id, device_id=public.id)
    name = f'{public.worker_name} / GPU {public.index}'
    if public.chip_index is not None and public.chip_index > 0:
        name += f' / Chip {public.chip_index}'
    reason = None
    labels = _worker_identity(device.worker)
    if device.identity is None:
        labels, reason = None, 'device_identity_unresolved'
    elif public.scope == 'partition' and key in (
        'gpu_utilization',
        'gpu_power',
        'gpu_temperature',
    ):
        labels, reason = None, 'metric_not_provided'
    else:
        labels.update(
            gpu_uuid=device.identity[0], gpu_chip_index=str(device.identity[1])
        )
        if public.reason == 'legacy_history_unavailable':
            reason = public.reason
    return _Target(labels, dimensions, name, public.scope, reason)


def _resource_targets(key, devices, workers):
    if key.startswith('gpu_'):
        return [_device_target(key, device) for device in devices]
    return [
        _Target(
            _worker_identity(worker),
            MetricDimensions(worker_id=worker.id),
            worker.name,
            'worker',
            'source_identity_unresolved' if _worker_identity(worker) is None else None,
        )
        for _, worker in sorted(workers.items())
    ]


def _target_observation(key, target, history, current, query_failed):
    if target.labels is None:
        return 'unsupported', target.reason, [], None
    if query_failed:
        return 'query_error', 'query_failed', [], None
    bounds = _DEFINITIONS[key][2:]
    points = _samples(history, target.labels, bounds, 'values')
    latest = _samples(current, target.labels, bounds, 'value')
    value = latest[-1][1] if latest else None
    if value is not None:
        return 'available', None, points, value
    if any(v is not None for _, v in points):
        return 'stale', 'no_recent_samples', points, None
    return 'no_data', target.reason or 'no_samples', points, None


def _combined_status(observations):
    statuses = [observation[0] for observation in observations]
    for status in ('available', 'stale'):
        if status in statuses:
            reason = (
                'partial_metric_data'
                if any(value != status for value in statuses)
                else None if status == 'available' else 'no_recent_samples'
            )
            return status, reason
    status = (
        'query_error'
        if 'query_error' in statuses
        else (
            'unsupported'
            if all(value == 'unsupported' for value in statuses)
            else 'no_data'
        )
    )
    reasons = {observation[1] for observation in observations}
    return status, next(iter(reasons)) if len(reasons) == 1 else 'partial_metric_data'


def _all_metric(key, targets, history=(), current=(), *, query_failed=False):
    if not targets:
        return _empty(key, 'not_applicable', 'role_not_applicable')
    observations = [
        _target_observation(key, target, history, current, query_failed)
        for target in targets
    ]
    status, reason = _combined_status(observations)
    scopes = {target.scope for target in targets}
    scope = next(iter(scopes)) if len(scopes) == 1 else 'associated_devices'
    metric = _empty(key, status, reason, scope)
    for target, (_, _, points, value) in zip(targets, observations):
        metric.series.append(
            MetricSeries(
                name=target.name,
                statistic='current',
                dimensions=target.dimensions,
                points=points,
            )
        )
        metric.summaries.append(
            MetricSummary(
                statistic='current', dimensions=target.dimensions, value=value
            )
        )
    return metric


async def _query_all_metric(
    key, targets, response, client, url, semaphore, not_before=None, query_interval=None
):
    selectors = {
        _fresh(
            _selector(_DEFINITIONS[key][0], target.labels),
            HARDWARE_QUERY_PROFILES[key],
            not_before=not_before,
        )
        for target in targets
        if target.labels is not None
    }
    if not selectors:
        response.metrics[key] = _all_metric(key, targets)
        return
    expression = ' or '.join(sorted(selectors))
    start, end = (
        (query_interval.start, query_interval.end)
        if query_interval is not None
        else (response.start, response.end)
    )

    async def query(kind):
        async with semaphore:
            if kind == 'range':
                return await prometheus_query.query_range(
                    client, url, expression, start, end, response.step
                )
            return await prometheus_query.query_instant(client, url, expression, end)

    tasks = [asyncio.create_task(query(kind)) for kind in ('range', 'instant')]
    try:
        history, current = await asyncio.gather(*tasks)
        response.metrics[key] = _all_metric(key, targets, history, current)
    except Exception as exc:
        logger.warning('Hardware metric %s query failed (%s)', key, type(exc).__name__)
        response.metrics[key] = _all_metric(key, targets, query_failed=True)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _collect_all_history(
    devices,
    workers,
    response,
    client,
    url,
    extra_targets=None,
    not_before=None,
    query_interval=None,
):
    semaphore = asyncio.Semaphore(4)
    deadline = asyncio.get_running_loop().time() + COLLECTION_TIMEOUT_SECONDS
    end = query_interval.end if query_interval is not None else response.end
    try:
        await asyncio.wait_for(
            _identity_presence(devices, client, url, end, semaphore),
            timeout=COLLECTION_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.warning('GPU identity presence query failed (%s)', type(exc).__name__)
        for device in devices:
            if device.identity is not None:
                device.public.reason = 'query_failed'
    jobs = []
    for key in HARDWARE_KEYS:
        targets = _resource_targets(key, devices, workers)
        # An empty series keeps an authorized missing device identifiable in the legend.
        response.metrics[key] = _all_metric(key, targets, query_failed=True)
        jobs.append((key, targets))
    for key, targets in (extra_targets or {}).items():
        response.metrics[key] = _all_metric(key, targets, query_failed=True)
        jobs.append((key, targets))
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        logger.warning(
            'Hardware metric collection timed out before queries (associated resources)'
        )
        return
    try:
        await asyncio.wait_for(
            asyncio.gather(
                *(
                    _query_all_metric(
                        key,
                        targets,
                        response,
                        client,
                        url,
                        semaphore,
                        not_before,
                        query_interval,
                    )
                    for key, targets in jobs
                )
            ),
            timeout=remaining,
        )
    except asyncio.TimeoutError:
        logger.warning(
            'Hardware metric collection timed out during queries (associated resources)'
        )


def _update_device_history(devices, response):
    for device in devices:
        if device.identity is None:
            continue
        metrics = [m for key, m in response.metrics.items() if key.startswith('gpu_')]
        history = [
            line
            for metric in metrics
            for line in metric.series
            if line.dimensions.device_id == device.public.id
        ]
        current = [
            summary
            for metric in metrics
            for summary in metric.summaries
            if summary.dimensions.device_id == device.public.id
        ]
        if any(
            value is not None for line in history for _, value in line.points
        ) or any(summary.value is not None for summary in current):
            device.public.history_available, device.public.reason = True, None
        else:
            device.public.history_available = False
            device.public.reason = (
                'query_failed'
                if any(metric.status == 'query_error' for metric in metrics)
                else (
                    'legacy_history_unavailable'
                    if device.public.reason == 'legacy_history_unavailable'
                    else 'no_samples'
                )
            )


async def _run_collection(
    devices, workers, selected, response, client, url, all_devices
):
    if all_devices:
        await _collect_all_history(devices, workers, response, client, url)
    else:
        worker = selected.worker if selected else workers[min(workers)]
        await _collect_history(devices, selected, worker, response, client, url)


def _resource_interval(window_seconds, start, end):
    try:
        return monitoring_interval(window_seconds, start, end, now=time.time())
    except ValueError as exc:
        raise InvalidException(message=str(exc)) from exc


async def collect_model_resource_metrics(
    model: Model,
    instances: List[ModelInstance],
    ctx: TenantContext,
    session: AsyncSession,
    *,
    window_seconds: int,
    start: Optional[float] = None,
    end: Optional[float] = None,
    device_id: Optional[str] = None,
    all_devices: bool = False,
    client: Optional[aiohttp.ClientSession] = None,
) -> ModelResourceMetrics:
    """Query owner-qualified history for current associated resources.

    Args:
        model: Model whose visibility the route has already authorized.
        instances: Authorized instance and role selection for this Model.
        ctx: Caller context used for independent Worker visibility checks.
        session: Database session for the current Worker inventory.
        window_seconds: Selected history interval, from 5 minutes to 7 days.
        start: Optional fixed beginning in whole Unix seconds.
        end: Fixed end, supplied together with start; independent of refresh time.
        device_id: Opaque device identifier from this authorized association set.
        all_devices: Query every associated visible device and Worker together.
        client: Optional shared Prometheus HTTP session.

    Returns:
        Sanitized hardware observations, current inventory and local missing states.
    """
    interval = _resource_interval(window_seconds, start, end)
    start, end, window_seconds = interval.start, interval.end, interval.seconds
    if all_devices and device_id:
        raise InvalidException(message='Select all devices or one device, not both')
    devices, workers, associations, allocated_workers = await _associated_devices(
        instances, ctx, session
    )
    selected = (
        next((d for d in devices if d.public.id == device_id), None)
        if device_id
        else None if all_devices else next(iter(devices), None)
    )
    if all_devices and max(len(devices), len(workers)) > MAX_RESOURCE_TARGETS:
        raise InvalidException(message='Too many associated resources for one query')
    if device_id and selected is None:
        raise InvalidException(message='Device is not associated with this model')
    response = ModelResourceMetrics(
        model_id=model.id,
        start=start,
        end=end,
        step=query_config.get_query_config().time_windows.hardware.step(window_seconds),
        last_refreshed_at=end,
        history_scope=HISTORY_SCOPE,
        allocated_gpu_count=sum(worker_id in workers for worker_id, _ in associations),
        allocated_worker_count=len(workers),
        devices=[d.public for d in devices],
        workers=[
            ResourceWorker(id=worker.id, name=worker.name)
            for _, worker in sorted(workers.items())
        ],
        all_devices=all_devices,
        selected_device_id=selected.public.id if selected else None,
    )
    if not workers:
        response.reason = 'resource_not_visible' if allocated_workers else 'no_samples'
        response.metrics = {
            key: _empty(
                key,
                'restricted' if allocated_workers else 'not_applicable',
                response.reason,
                'worker' if key.startswith('host_') else 'physical_gpu',
            )
            for key in HARDWARE_KEYS
        }
        response.last_refreshed_at = time.time()
        return response
    url = prometheus_query.prometheus_url()
    if url is None:
        response.reason = 'prometheus_unavailable'
        for device in devices:
            if device.identity is not None:
                device.public.reason = response.reason
        response.metrics = {
            key: _empty(
                key,
                'query_error',
                response.reason,
                (
                    'worker'
                    if key.startswith('host_')
                    else selected.public.scope if selected else 'physical_gpu'
                ),
            )
            for key in HARDWARE_KEYS
        }
        if all_devices:
            response.metrics = {
                key: _all_metric(
                    key, _resource_targets(key, devices, workers), query_failed=True
                ).model_copy(update={'reason': response.reason})
                for key in HARDWARE_KEYS
            }
        response.last_refreshed_at = time.time()
        return response
    if client is None:
        async with aiohttp.ClientSession() as owned_client:
            await _run_collection(
                devices, workers, selected, response, owned_client, url, all_devices
            )
    else:
        await _run_collection(
            devices, workers, selected, response, client, url, all_devices
        )
    response.available = any(
        m.status in ('available', 'stale') for m in response.metrics.values()
    )
    if all_devices:
        _update_device_history(devices, response)
    elif selected and selected.identity is not None:
        gpu_metrics = [
            m for key, m in response.metrics.items() if key.startswith('gpu_')
        ]
        if any(m.status in ('available', 'stale') for m in gpu_metrics):
            selected.public.history_available = True
            selected.public.reason = None
        elif selected.public.history_available:
            selected.public.history_available = False
            selected.public.reason = (
                'query_failed'
                if any(m.status == 'query_error' for m in gpu_metrics)
                else 'no_samples'
            )
    response.reason = (
        None
        if response.available
        else (
            'query_failed'
            if any(m.status == 'query_error' for m in response.metrics.values())
            else 'no_samples'
        )
    )
    response.last_refreshed_at = time.time()
    return response


def _rdma_port_observation(
    key,
    port,
    worker_labels,
    history,
    current,
    window_seconds,
):
    bounds = _DEFINITIONS[key][2:]
    labels = port.labels(worker_labels)
    points = _samples(history, labels, bounds, 'values') if history else []
    latest = _samples(current, labels, bounds, 'value') if current else []
    observed = latest[-1][1] if latest else None
    if observed is not None:
        if HARDWARE_KINDS[key] == 'counter':
            rate_value = _number(observed / window_seconds, *bounds)
            return 'available', None, points, rate_value, observed
        return 'available', None, points, observed, None
    if any(value is not None for _, value in points):
        return 'stale', 'no_recent_samples', points, None, None
    return 'no_data', 'no_samples', points, None, None


def _rdma_metric(
    key,
    worker,
    ports,
    worker_labels,
    history=(),
    current=(),
    *,
    include_range=True,
    window_seconds=0.0,
    query_failed=False,
    failure_reason='query_failed',
):
    statistic = 'rate' if HARDWARE_KINDS[key] == 'counter' else 'current'
    supported_ports = [port for port in ports if port.supports(key)]
    if not supported_ports:
        return _empty(key, 'unsupported', 'metric_not_provided', 'rdma_port')
    if query_failed:
        metric = _empty(key, 'query_error', failure_reason, 'rdma_port')
        for port in supported_ports:
            dimensions = port.dimensions(worker.id)
            if include_range:
                metric.series.append(
                    MetricSeries(
                        name=port.name,
                        statistic=statistic,
                        dimensions=dimensions,
                        points=[],
                    )
                )
            metric.summaries.append(
                MetricSummary(
                    statistic=statistic,
                    dimensions=dimensions,
                    value=None,
                )
            )
        return metric
    observations = []
    supported_rows = []
    for port in ports:
        if not port.supports(key):
            observations.append(('unsupported', 'metric_not_provided'))
            continue
        observation = _rdma_port_observation(
            key, port, worker_labels, history, current, window_seconds
        )
        observations.append(observation[:2])
        supported_rows.append((port, observation))
    status, reason = _combined_status(observations)
    metric = _empty(key, status, reason, 'rdma_port')
    for port, (_, _, points, value, sample_count) in supported_rows:
        dimensions = port.dimensions(worker.id)
        if include_range:
            metric.series.append(
                MetricSeries(
                    name=port.name,
                    statistic=statistic,
                    dimensions=dimensions,
                    points=points,
                )
            )
        metric.summaries.append(
            MetricSummary(
                statistic=statistic,
                dimensions=dimensions,
                value=value,
                sample_count=sample_count,
            )
        )
    return metric


async def _query_rdma_metric(
    key,
    worker,
    ports,
    worker_labels,
    results,
    *,
    client,
    url,
    start,
    end,
    step,
    window_seconds,
    rate_window_seconds,
    include_range,
    not_before,
    semaphore,
):
    if HARDWARE_KINDS[key] == 'counter':
        instant_expr = build_hardware_counter_increase_query(
            key, worker_labels, window_seconds
        )
        range_expr = (
            build_hardware_counter_rate_query(key, worker_labels, rate_window_seconds)
            if include_range
            else None
        )
    else:
        instant_expr = build_hardware_gauge_query(
            key, worker_labels, not_before=not_before
        )
        range_expr = instant_expr if include_range else None

    async def query(kind):
        async with semaphore:
            if kind == 'range':
                return await prometheus_query.query_range(
                    client, url, range_expr, start, end, step
                )
            return await prometheus_query.query_instant(client, url, instant_expr, end)

    tasks = [asyncio.create_task(query('instant'))]
    if include_range:
        tasks.append(asyncio.create_task(query('range')))
    try:
        outcomes = await asyncio.gather(*tasks)
        current = outcomes[0]
        history = outcomes[1] if include_range else ()
        results[key] = _rdma_metric(
            key,
            worker,
            ports,
            worker_labels,
            history,
            current,
            include_range=include_range,
            window_seconds=window_seconds,
        )
    except Exception as exc:
        logger.warning('Hardware metric %s query failed (%s)', key, type(exc).__name__)
        results[key] = _rdma_metric(
            key,
            worker,
            ports,
            worker_labels,
            include_range=include_range,
            query_failed=True,
        )
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _run_rdma_jobs(
    jobs,
    worker,
    ports,
    worker_labels,
    results,
    *,
    client,
    url,
    query_start,
    query_end,
    step,
    window_seconds,
    rate_window_seconds,
    not_before,
    semaphore,
    timeout_seconds,
):
    if timeout_seconds <= 0:
        logger.warning(
            'Hardware metric collection timed out before queries (RDMA resources)'
        )
        return
    tasks = [
        asyncio.create_task(
            _query_rdma_metric(
                key,
                worker,
                ports,
                worker_labels,
                results,
                client=client,
                url=url,
                start=query_start,
                end=query_end,
                step=step,
                window_seconds=window_seconds,
                rate_window_seconds=rate_window_seconds,
                include_range=include_range,
                not_before=not_before,
                semaphore=semaphore,
            )
        )
        for key, include_range in jobs
    ]
    try:
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=timeout_seconds)
    except asyncio.TimeoutError:
        logger.warning(
            'Hardware metric collection timed out during queries (RDMA resources)'
        )
    finally:
        pending = [task for task in tasks if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


async def collect_rdma_metrics(
    worker: Worker,
    ports: Sequence[RDMAPortTarget],
    *,
    start: float,
    end: float,
    step: int,
    client: Optional[aiohttp.ClientSession] = None,
    url: Optional[str] = None,
    keys: Sequence[str] = RDMA_HARDWARE_KEYS,
    range_keys: Optional[Collection[str]] = None,
    rate_window_seconds: Optional[float] = None,
    not_before: Optional[float] = None,
    query_interval: Optional[MonitoringInterval] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
    timeout_seconds: float = COLLECTION_TIMEOUT_SECONDS,
) -> Dict[str, ModelMetric]:
    """Collect owner-qualified RDMA link-health metrics via worker-scoped vectors.

    Args:
        worker: Authorized Worker owning the physical RDMA ports.
        ports: Physical RDMA port inventory carrying per-port ``supported_counters``.
        start: Interval start timestamp in Unix seconds.
        end: Interval end timestamp in Unix seconds.
        step: Evaluation step in seconds for range queries.
        client: Optional shared Prometheus HTTP session.
        url: Prometheus base URL, or None when Prometheus is unavailable.
        keys: Hardware RDMA metric keys to collect (defaults to ``RDMA_HARDWARE_KEYS``).
        range_keys: Subset of keys that also fetch range trend series. When None,
            range series are fetched for all requested keys; pass an empty collection
            for summary-only collection.
        rate_window_seconds: Optional rolling window for counter ``rate()`` trends;
            defaults to ``time_windows.hardware.rate_window(step)``.
        not_before: Optional earliest sample timestamp for gauge freshness checks.
        query_interval: Optional adjusted query bounds for half-open exact windows.
        semaphore: Optional concurrency limiter shared with sibling hardware queries.
        timeout_seconds: Deadline budget for the RDMA query batch.

    Returns:
        Mapping of metric key to populated ``ModelMetric``.
    """
    for key in keys:
        if key not in _DEFINITIONS:
            raise ValueError(f'Unknown hardware metric key: {key}')
    if len(ports) > MAX_RESOURCE_TARGETS:
        raise InvalidException(message='Too many RDMA ports for one resource query')
    window_seconds = end - start
    if (
        isinstance(window_seconds, bool)
        or not math.isfinite(window_seconds)
        or window_seconds <= 0
    ):
        raise ValueError('Invalid RDMA monitoring window')
    if type(step) is not int or step <= 0:
        raise ValueError('Invalid RDMA monitoring step')
    resolved_rate_window = (
        rate_window_seconds
        if rate_window_seconds is not None
        else query_config.get_query_config().time_windows.hardware.rate_window(step)
    )
    if (
        isinstance(resolved_rate_window, bool)
        or not isinstance(resolved_rate_window, (int, float))
        or not math.isfinite(resolved_rate_window)
        or resolved_rate_window <= 0
    ):
        raise ValueError('Invalid RDMA counter rate window')
    if not ports:
        return {
            key: _empty(key, 'not_applicable', 'role_not_applicable', 'rdma_port')
            for key in keys
        }
    worker_labels = _worker_identity(worker)
    if worker_labels is None:
        return {
            key: _empty(key, 'unsupported', 'source_identity_unresolved', 'rdma_port')
            for key in keys
        }
    selected_range = frozenset(keys if range_keys is None else range_keys)
    results: Dict[str, ModelMetric] = {}
    jobs = []
    for key in keys:
        include_range = key in selected_range
        if not any(port.supports(key) for port in ports):
            results[key] = _empty(
                key, 'unsupported', 'metric_not_provided', 'rdma_port'
            )
            continue
        if url is None:
            results[key] = _rdma_metric(
                key,
                worker,
                ports,
                worker_labels,
                include_range=include_range,
                query_failed=True,
                failure_reason='prometheus_unavailable',
            )
            continue
        results[key] = _rdma_metric(
            key,
            worker,
            ports,
            worker_labels,
            include_range=include_range,
            query_failed=True,
        )
        jobs.append((key, include_range))
    if not jobs:
        return results
    query_start, query_end = (
        (query_interval.start, query_interval.end)
        if query_interval is not None
        else (start, end)
    )
    limiter = semaphore or asyncio.Semaphore(4)
    kwargs = dict(
        url=url,
        query_start=query_start,
        query_end=query_end,
        step=step,
        window_seconds=window_seconds,
        rate_window_seconds=resolved_rate_window,
        not_before=not_before,
        semaphore=limiter,
        timeout_seconds=timeout_seconds,
    )
    if client is None:
        async with aiohttp.ClientSession() as owned_client:
            await _run_rdma_jobs(
                jobs,
                worker,
                ports,
                worker_labels,
                results,
                client=owned_client,
                **kwargs,
            )
    else:
        await _run_rdma_jobs(
            jobs, worker, ports, worker_labels, results, client=client, **kwargs
        )
    return results
