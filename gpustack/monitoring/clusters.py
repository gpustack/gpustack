"""Cluster-level aggregated hardware monitoring over authorized cluster workers."""

import asyncio
import json
import logging
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import aiohttp

from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_metrics import MetricDimensions
from gpustack.schemas.resource_metrics import (
    ClusterMetric,
    ClusterMetrics,
    ClusterMetricSeries,
    ClusterMetricSummary,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum

from . import config as query_config
from . import hardware
from . import prometheus as prometheus_query
from .resources import resource_interval
from .time_range import measured_query_interval

logger = logging.getLogger(__name__)

CLUSTER_HISTORY_SCOPE = 'owner_qualified_cluster_resources'
_WORKER_CHUNK_SIZE = 200
_COLLECTION_TIMEOUT_SECONDS = 12

_GPU_ENTITY_LABELS = 'worker_id,worker_uuid,owner_principal_id,gpu_uuid,gpu_chip_index'
_HOST_ENTITY_LABELS = 'worker_id,worker_uuid,owner_principal_id'

_CLUSTER_METRIC_SPECS = (
    # (key, unit, scope, kind_mode, is_gpu, bounds)
    ('gpu_utilization', 'percent', 'cluster_gpu', 'avg_max_direct', True, (0, 100)),
    ('vram_utilization', 'percent', 'cluster_gpu', 'avg_max_ratio', True, (0, 100)),
    ('gpu_memory_used', 'bytes', 'cluster_gpu', 'sum_direct', True, (0, None)),
    ('gpu_memory_total', 'bytes', 'cluster_gpu', 'sum_direct', True, (0, None)),
    ('host_cpu', 'percent', 'cluster_host', 'avg_max_direct', False, (0, 100)),
    (
        'host_memory_utilization',
        'percent',
        'cluster_host',
        'avg_max_ratio',
        False,
        (0, 100),
    ),
    ('host_memory_used', 'bytes', 'cluster_host', 'sum_direct', False, (0, None)),
    ('host_memory_total', 'bytes', 'cluster_host', 'sum_direct', False, (0, None)),
)

_DIRECT_FAMILY = {
    'gpu_utilization': 'worker_gpu_utilization_percent',
    'gpu_memory_used': 'worker_gpu_memory_used_bytes',
    'gpu_memory_total': 'worker_gpu_memory_total_bytes',
    'host_cpu': 'worker_host_cpu_utilization_percent',
    'host_memory_used': 'worker_host_memory_used_bytes',
    'host_memory_total': 'worker_host_memory_total_bytes',
}

_RATIO_FAMILIES = {
    'vram_utilization': (
        'worker_gpu_memory_used_bytes',
        'worker_gpu_memory_total_bytes',
        _GPU_ENTITY_LABELS,
    ),
    'host_memory_utilization': (
        'worker_host_memory_used_bytes',
        'worker_host_memory_total_bytes',
        _HOST_ENTITY_LABELS,
    ),
}


def _empty_cluster_metric(
    key: str,
    unit: str,
    scope: str,
    mode: str,
    status: str,
    reason: Optional[str],
) -> ClusterMetric:
    stats = ['avg', 'max'] if mode.startswith('avg_max') else ['current']
    return ClusterMetric(
        kind='gauge',
        unit=unit,
        measurement_scope=scope,
        status=status,
        reason=reason,
        supported_statistics=stats,
    )


def _worker_identities(workers: Sequence[Worker]) -> List[Dict[str, str]]:
    identities: List[Dict[str, str]] = []
    for worker in workers:
        identity = hardware._worker_identity(worker)
        if identity is not None:
            identities.append(identity)
    return identities


def _chunk_identities(
    identities: Sequence[Dict[str, str]],
) -> List[List[Dict[str, str]]]:
    """Group identities by owner_principal_id and split into bounded chunks."""
    by_owner: Dict[str, List[Dict[str, str]]] = {}
    for item in identities:
        by_owner.setdefault(item['owner_principal_id'], []).append(item)

    chunks: List[List[Dict[str, str]]] = []
    for owner in sorted(by_owner):
        group = sorted(
            by_owner[owner],
            key=lambda item: (int(item['worker_id']), item['worker_uuid']),
        )
        for offset in range(0, len(group), _WORKER_CHUNK_SIZE):
            chunks.append(group[offset : offset + _WORKER_CHUNK_SIZE])
    return chunks


def _chunk_selector(family: str, chunk: Sequence[Dict[str, str]]) -> str:
    owner = chunk[0]['owner_principal_id']
    if len(chunk) == 1:
        item = chunk[0]
        return (
            f'gpustack:{family}{{'
            f'worker_id={json.dumps(item["worker_id"])},'
            f'worker_uuid={json.dumps(item["worker_uuid"])},'
            f'owner_principal_id={json.dumps(owner)}}}'
        )
    worker_ids = '|'.join(
        prometheus_query.promql_regex_literal(item['worker_id']) for item in chunk
    )
    worker_uuids = '|'.join(
        prometheus_query.promql_regex_literal(item['worker_uuid']) for item in chunk
    )
    return (
        f'gpustack:{family}{{'
        f'worker_id=~"{worker_ids}",'
        f'worker_uuid=~"{worker_uuids}",'
        f'owner_principal_id={json.dumps(owner)}}}'
    )


def _fresh_dedup(
    family: str,
    chunk: Sequence[Dict[str, str]],
    entity_labels: str,
    *,
    not_before: Optional[float] = None,
) -> str:
    """Apply freshness guard and collapse identical duplicate scrapes per entity."""
    selector = _chunk_selector(family, chunk)
    fresh = hardware._fresh(selector, 'hardware_gauge', not_before=not_before)
    # Collapse duplicate scrape paths per logical entity without amplifying sums.
    return f'(max by ({entity_labels}) ({fresh}))'


def _entity_expression(
    key: str,
    mode: str,
    is_gpu: bool,
    chunk: Sequence[Dict[str, str]],
    *,
    not_before: Optional[float] = None,
) -> str:
    if mode == 'avg_max_ratio':
        used_family, total_family, entity_labels = _RATIO_FAMILIES[key]
        used_expr = _fresh_dedup(
            used_family, chunk, entity_labels, not_before=not_before
        )
        total_expr = _fresh_dedup(
            total_family, chunk, entity_labels, not_before=not_before
        )
        return f'((({used_expr}) / on ({entity_labels}) ({total_expr} > 0)) * 100)'
    entity_labels = _GPU_ENTITY_LABELS if is_gpu else _HOST_ENTITY_LABELS
    return _fresh_dedup(
        _DIRECT_FAMILY[key], chunk, entity_labels, not_before=not_before
    )


def _extract_scalar_points(
    rows: Sequence[dict], bounds: Tuple[Optional[float], Optional[float]]
) -> Dict[float, float]:
    out: Dict[float, float] = {}
    for row in rows:
        values = row.get('values')
        if not isinstance(values, (list, tuple)):
            continue
        for pair in values:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            ts = hardware._number(pair[0], 0)
            val = hardware._number(pair[1], *bounds)
            if ts is not None and val is not None:
                out[ts] = val
    return out


async def _run_promql_range(
    client: aiohttp.ClientSession,
    url: str,
    expression: str,
    start: float,
    end: float,
    step: int,
    semaphore: asyncio.Semaphore,
) -> List[dict]:
    async with semaphore:
        return await prometheus_query.query_range(
            client, url, expression, start, end, step
        )


def _latest_recent_value(
    series_map: Dict[float, float], end: float, step: int
) -> Optional[float]:
    if not series_map:
        return None
    latest_ts = max(series_map)
    freshness = max(step * 2, 120)
    if end - latest_ts > freshness:
        return None
    return series_map[latest_ts]


def _clamp_number(
    value: Optional[float], bounds: Tuple[Optional[float], Optional[float]]
) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    minimum, maximum = bounds
    if minimum is not None and value < minimum:
        return None
    if maximum is not None and value > maximum:
        return maximum
    return value


async def _query_avg_max_metric(
    key: str,
    unit: str,
    scope: str,
    mode: str,
    is_gpu: bool,
    bounds: Tuple[Optional[float], Optional[float]],
    chunks: Sequence[Sequence[Dict[str, str]]],
    start: float,
    end: float,
    step: int,
    client: aiohttp.ClientSession,
    url: str,
    semaphore: asyncio.Semaphore,
    *,
    not_before: Optional[float] = None,
) -> ClusterMetric:
    try:
        if len(chunks) == 1:
            base = _entity_expression(
                key, mode, is_gpu, chunks[0], not_before=not_before
            )
            avg_hist, max_hist = await asyncio.gather(
                _run_promql_range(
                    client, url, f'avg({base})', start, end, step, semaphore
                ),
                _run_promql_range(
                    client, url, f'max({base})', start, end, step, semaphore
                ),
            )
            avg_map = _extract_scalar_points(avg_hist, bounds)
            max_map = _extract_scalar_points(max_hist, bounds)
        else:
            # Exact global average across chunks via sum / count, global max via max.
            sum_by_ts: Dict[float, float] = {}
            cnt_by_ts: Dict[float, float] = {}
            max_map = {}

            async def eval_chunk(chunk: Sequence[Dict[str, str]]):
                base = _entity_expression(
                    key, mode, is_gpu, chunk, not_before=not_before
                )
                return await asyncio.gather(
                    _run_promql_range(
                        client, url, f'sum({base})', start, end, step, semaphore
                    ),
                    _run_promql_range(
                        client, url, f'count({base})', start, end, step, semaphore
                    ),
                    _run_promql_range(
                        client, url, f'max({base})', start, end, step, semaphore
                    ),
                )

            chunk_results = await asyncio.gather(*(eval_chunk(c) for c in chunks))
            unbounded = (0, None)
            for s_hist, c_hist, m_hist in chunk_results:
                s_pts = _extract_scalar_points(s_hist, unbounded)
                c_pts = _extract_scalar_points(c_hist, unbounded)
                m_pts = _extract_scalar_points(m_hist, bounds)
                for ts, s_val in s_pts.items():
                    c_val = c_pts.get(ts)
                    if c_val and c_val > 0:
                        sum_by_ts[ts] = sum_by_ts.get(ts, 0.0) + s_val
                        cnt_by_ts[ts] = cnt_by_ts.get(ts, 0.0) + c_val
                for ts, m_val in m_pts.items():
                    if ts not in max_map or m_val > max_map[ts]:
                        max_map[ts] = m_val

            avg_map = {}
            for ts, total in sum_by_ts.items():
                count = cnt_by_ts.get(ts, 0.0)
                if count > 0:
                    val = _clamp_number(total / count, bounds)
                    if val is not None:
                        avg_map[ts] = val

        avg_cur = _latest_recent_value(avg_map, end, step)
        max_cur = _latest_recent_value(max_map, end, step)
        timestamps = sorted(set(avg_map) | set(max_map))
        avg_points = [(ts, avg_map.get(ts)) for ts in timestamps]
        max_points = [(ts, max_map.get(ts)) for ts in timestamps]
        has_history = bool(avg_map or max_map)
        has_current = avg_cur is not None or max_cur is not None
        status = 'available' if has_current else 'stale' if has_history else 'no_data'
        reason = (
            None
            if status == 'available'
            else 'no_recent_samples' if has_history else 'no_samples'
        )
        metric = _empty_cluster_metric(key, unit, scope, mode, status, reason)
        dims = MetricDimensions()
        metric.series = [
            ClusterMetricSeries(
                name='avg', statistic='avg', dimensions=dims, points=avg_points
            ),
            ClusterMetricSeries(
                name='max', statistic='max', dimensions=dims, points=max_points
            ),
        ]
        metric.summaries = [
            ClusterMetricSummary(statistic='avg', dimensions=dims, value=avg_cur),
            ClusterMetricSummary(statistic='max', dimensions=dims, value=max_cur),
        ]
        return metric
    except Exception as exc:
        logger.warning('Cluster metric %s query failed (%s)', key, type(exc).__name__)
        return _empty_cluster_metric(
            key, unit, scope, mode, 'query_error', 'query_failed'
        )


async def _query_sum_metric(
    key: str,
    unit: str,
    scope: str,
    mode: str,
    is_gpu: bool,
    bounds: Tuple[Optional[float], Optional[float]],
    chunks: Sequence[Sequence[Dict[str, str]]],
    start: float,
    end: float,
    step: int,
    client: aiohttp.ClientSession,
    url: str,
    semaphore: asyncio.Semaphore,
    *,
    not_before: Optional[float] = None,
) -> ClusterMetric:
    try:

        async def eval_chunk(chunk: Sequence[Dict[str, str]]):
            base = _entity_expression(key, mode, is_gpu, chunk, not_before=not_before)
            return await _run_promql_range(
                client, url, f'sum({base})', start, end, step, semaphore
            )

        chunk_results = await asyncio.gather(*(eval_chunk(c) for c in chunks))
        sum_map: Dict[float, float] = {}
        for hist in chunk_results:
            for ts, val in _extract_scalar_points(hist, bounds).items():
                sum_map[ts] = sum_map.get(ts, 0.0) + val

        cur_total = _latest_recent_value(sum_map, end, step)
        points = sorted(sum_map.items())
        has_history = bool(points)
        has_current = cur_total is not None
        status = 'available' if has_current else 'stale' if has_history else 'no_data'
        reason = (
            None
            if status == 'available'
            else 'no_recent_samples' if has_history else 'no_samples'
        )
        metric = _empty_cluster_metric(key, unit, scope, mode, status, reason)
        dims = MetricDimensions()
        metric.series = [
            ClusterMetricSeries(
                name=key, statistic='current', dimensions=dims, points=points
            )
        ]
        metric.summaries = [
            ClusterMetricSummary(statistic='current', dimensions=dims, value=cur_total)
        ]
        return metric
    except Exception as exc:
        logger.warning('Cluster metric %s query failed (%s)', key, type(exc).__name__)
        return _empty_cluster_metric(
            key, unit, scope, mode, 'query_error', 'query_failed'
        )


async def collect_cluster_metrics(
    cluster: Cluster,
    workers: Sequence[Worker],
    *,
    window_seconds: int,
    start: Optional[float] = None,
    end: Optional[float] = None,
    client: Optional[aiohttp.ClientSession] = None,
) -> ClusterMetrics:
    """Collect aggregated hardware metrics across a cluster's workers."""
    interval = resource_interval(window_seconds, start, end)
    query_interval = measured_query_interval(interval) if start is not None else None
    not_before = interval.start if start is not None else None
    query_start = query_interval.start if query_interval is not None else interval.start
    query_end = query_interval.end if query_interval is not None else interval.end

    policies = query_config.get_query_config().time_windows
    step = policies.hardware.step(interval.seconds)
    if start is not None:
        step = max(
            math.ceil(interval.seconds / policies.hardware.target_points),
            min(
                policies.hardware.min_step_seconds,
                policies.benchmark.min_step_seconds,
            ),
        )

    active_workers = [w for w in workers if getattr(w, 'deleted_at', None) is None]
    ready_workers = [w for w in active_workers if w.state == WorkerStateEnum.READY]
    gpu_count = sum(
        len(w.status.gpu_devices or []) for w in active_workers if w.status is not None
    )

    response = ClusterMetrics(
        cluster_id=cluster.id,
        start=interval.start,
        end=interval.end,
        step=step,
        last_refreshed_at=interval.end,
        history_scope=CLUSTER_HISTORY_SCOPE,
        worker_count=len(active_workers),
        ready_worker_count=len(ready_workers),
        gpu_count=gpu_count,
    )

    identities = _worker_identities(active_workers)
    if not active_workers:
        response.reason = 'no_samples'
        response.metrics = {
            key: _empty_cluster_metric(
                key,
                unit,
                scope,
                mode,
                'not_applicable' if is_gpu else 'no_data',
                'role_not_applicable' if is_gpu else 'no_samples',
            )
            for key, unit, scope, mode, is_gpu, _ in _CLUSTER_METRIC_SPECS
        }
        response.last_refreshed_at = time.time()
        return response

    if not identities:
        response.reason = 'source_identity_unresolved'
        response.metrics = {
            key: _empty_cluster_metric(
                key,
                unit,
                scope,
                mode,
                'not_applicable' if (is_gpu and gpu_count == 0) else 'unsupported',
                (
                    'role_not_applicable'
                    if (is_gpu and gpu_count == 0)
                    else 'source_identity_unresolved'
                ),
            )
            for key, unit, scope, mode, is_gpu, _ in _CLUSTER_METRIC_SPECS
        }
        response.last_refreshed_at = time.time()
        return response

    url = prometheus_query.prometheus_url()
    if url is None:
        response.reason = 'prometheus_unavailable'
        response.metrics = {
            key: _empty_cluster_metric(
                key,
                unit,
                scope,
                mode,
                'not_applicable' if (is_gpu and gpu_count == 0) else 'query_error',
                (
                    'role_not_applicable'
                    if (is_gpu and gpu_count == 0)
                    else 'prometheus_unavailable'
                ),
            )
            for key, unit, scope, mode, is_gpu, _ in _CLUSTER_METRIC_SPECS
        }
        response.last_refreshed_at = time.time()
        return response

    chunks = _chunk_identities(identities)

    async def run_all(http_client: aiohttp.ClientSession):
        semaphore = asyncio.Semaphore(6)
        tasks = []
        for key, unit, scope, mode, is_gpu, bounds in _CLUSTER_METRIC_SPECS:
            if is_gpu and gpu_count == 0:
                response.metrics[key] = _empty_cluster_metric(
                    key, unit, scope, mode, 'not_applicable', 'role_not_applicable'
                )
                continue
            response.metrics[key] = _empty_cluster_metric(
                key, unit, scope, mode, 'query_error', 'query_failed'
            )
            if mode.startswith('avg_max'):
                coro = _query_avg_max_metric(
                    key,
                    unit,
                    scope,
                    mode,
                    is_gpu,
                    bounds,
                    chunks,
                    query_start,
                    query_end,
                    step,
                    http_client,
                    url,
                    semaphore,
                    not_before=not_before,
                )
            else:
                coro = _query_sum_metric(
                    key,
                    unit,
                    scope,
                    mode,
                    is_gpu,
                    bounds,
                    chunks,
                    query_start,
                    query_end,
                    step,
                    http_client,
                    url,
                    semaphore,
                    not_before=not_before,
                )
            tasks.append((key, coro))

        if not tasks:
            return
        try:
            timeout_budget = min(
                30, _COLLECTION_TIMEOUT_SECONDS + max(0, len(chunks) - 1) * 4
            )
            results = await asyncio.wait_for(
                asyncio.gather(*(coro for _, coro in tasks)),
                timeout=timeout_budget,
            )
            for (key, _), metric in zip(tasks, results):
                response.metrics[key] = metric
        except asyncio.TimeoutError:
            logger.warning(
                'Cluster metric collection timed out for cluster %s', cluster.id
            )

    if client is None:
        async with aiohttp.ClientSession() as owned:
            await run_all(owned)
    else:
        await run_all(client)

    response.available = any(
        m.status in ('available', 'stale') for m in response.metrics.values()
    )
    if not response.available and response.reason is None:
        response.reason = (
            'query_failed'
            if any(m.status == 'query_error' for m in response.metrics.values())
            else 'no_samples'
        )
    response.last_refreshed_at = time.time()
    return response
