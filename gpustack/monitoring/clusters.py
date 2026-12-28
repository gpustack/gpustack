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
        return (
            f'clamp_max(((({used_expr}) / on ({entity_labels}) ({total_expr} > 0))'
            ' * 100), 100)'
        )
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


_ENDPOINT_TOLERANCE_SECONDS = 0.002


def _needs_endpoint_query(start: float, end: float, step: int) -> bool:
    """Return True when the query_range grid does not land on ``end``."""
    if step <= 0 or end <= start:
        return False
    start_ms = round(start * 1000)
    end_ms = round(end * 1000)
    step_ms = step * 1000
    last_grid_ms = start_ms + ((end_ms - start_ms) // step_ms) * step_ms
    return end_ms > last_grid_ms


async def _gather_strict(coros: Sequence):
    """Run sibling coroutines concurrently and cancel unfinished ones on failure."""
    tasks = [asyncio.create_task(coro) for coro in coros]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _run_promql_range(
    client: aiohttp.ClientSession,
    url: str,
    expression: str,
    start: float,
    end: float,
    step: int,
    semaphore: asyncio.Semaphore,
    endpoint_needed: bool,
) -> Tuple[List[dict], Optional[List[dict]]]:
    async def run_range() -> List[dict]:
        async with semaphore:
            return await prometheus_query.query_range(
                client, url, expression, start, end, step
            )

    if not endpoint_needed:
        return await run_range(), []

    async def run_instant_safe() -> Optional[List[dict]]:
        try:
            async with semaphore:
                return await prometheus_query.query_instant(
                    client, url, expression, end
                )
        except Exception as exc:
            logger.warning(
                'Cluster instant endpoint query failed (%s: %s); '
                'omitting current summary',
                type(exc).__name__,
                exc,
            )
            return None

    range_rows, instant_rows = await _gather_strict([run_range(), run_instant_safe()])
    return range_rows, instant_rows


def _extract_instant_value(
    rows: Optional[Sequence[dict]], bounds: Tuple[Optional[float], Optional[float]]
) -> Optional[float]:
    if rows is None:
        return None
    for row in rows:
        pair = row.get('value')
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        val = hardware._number(pair[1], *bounds)
        if val is not None:
            return val
    return None


def _endpoint_value(series_map: Dict[float, float], end: float) -> Optional[float]:
    """Return the value at the final evaluation slot ``end``, if present."""
    if not series_map:
        return None
    latest_ts = max(series_map)
    if abs(end - latest_ts) > _ENDPOINT_TOLERANCE_SECONDS:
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


def _combine_chunk_instant_avg_max(
    chunk_results: Sequence,
    bounds: Tuple[Optional[float], Optional[float]],
) -> Tuple[Optional[float], Optional[float], bool]:
    """Combine per-chunk endpoint instant values; drop summary if any chunk failed."""
    unbounded = (0, None)
    sum_cur = 0.0
    cnt_cur = 0.0
    max_cur: Optional[float] = None
    avg_failed = False
    max_failed = False

    for (_, s_inst), (_, c_inst), (_, m_inst) in chunk_results:
        if s_inst is None or c_inst is None:
            avg_failed = True
        else:
            s_cur = _extract_instant_value(s_inst, unbounded)
            c_cur = _extract_instant_value(c_inst, unbounded)
            if s_cur is not None and c_cur and c_cur > 0:
                sum_cur += s_cur
                cnt_cur += c_cur
        if m_inst is None:
            max_failed = True
        else:
            m_cur = _extract_instant_value(m_inst, bounds)
            if m_cur is not None and (max_cur is None or m_cur > max_cur):
                max_cur = m_cur

    avg_cur = (
        None if avg_failed or cnt_cur <= 0 else _clamp_number(sum_cur / cnt_cur, bounds)
    )
    return avg_cur, (None if max_failed else max_cur), (avg_failed or max_failed)


async def _eval_multi_chunk_avg_max(
    key: str,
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
    endpoint_needed: bool,
    *,
    not_before: Optional[float] = None,
) -> Tuple[
    Dict[float, float], Dict[float, float], Optional[float], Optional[float], bool
]:
    """Combine chunked sum/count/max queries into exact global avg and max."""
    sum_by_ts: Dict[float, float] = {}
    cnt_by_ts: Dict[float, float] = {}
    max_map: Dict[float, float] = {}

    async def eval_chunk(chunk: Sequence[Dict[str, str]]):
        base = _entity_expression(key, mode, is_gpu, chunk, not_before=not_before)
        return await _gather_strict(
            [
                _run_promql_range(
                    client,
                    url,
                    f'sum({base})',
                    start,
                    end,
                    step,
                    semaphore,
                    endpoint_needed,
                ),
                _run_promql_range(
                    client,
                    url,
                    f'count({base})',
                    start,
                    end,
                    step,
                    semaphore,
                    endpoint_needed,
                ),
                _run_promql_range(
                    client,
                    url,
                    f'max({base})',
                    start,
                    end,
                    step,
                    semaphore,
                    endpoint_needed,
                ),
            ]
        )

    chunk_results = await _gather_strict([eval_chunk(c) for c in chunks])
    unbounded = (0, None)
    for (s_hist, _), (c_hist, _), (m_hist, _) in chunk_results:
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

    avg_map: Dict[float, float] = {}
    for ts, total in sum_by_ts.items():
        count = cnt_by_ts.get(ts, 0.0)
        if count > 0:
            val = _clamp_number(total / count, bounds)
            if val is not None:
                avg_map[ts] = val

    if endpoint_needed:
        avg_cur, max_cur, endpoint_failed = _combine_chunk_instant_avg_max(
            chunk_results, bounds
        )
    else:
        avg_cur = _endpoint_value(avg_map, end)
        max_cur = _endpoint_value(max_map, end)
        endpoint_failed = False
    return avg_map, max_map, avg_cur, max_cur, endpoint_failed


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
        endpoint_needed = _needs_endpoint_query(start, end, step)
        if len(chunks) == 1:
            base = _entity_expression(
                key, mode, is_gpu, chunks[0], not_before=not_before
            )
            (avg_hist, avg_inst), (max_hist, max_inst) = await _gather_strict(
                [
                    _run_promql_range(
                        client,
                        url,
                        f'avg({base})',
                        start,
                        end,
                        step,
                        semaphore,
                        endpoint_needed,
                    ),
                    _run_promql_range(
                        client,
                        url,
                        f'max({base})',
                        start,
                        end,
                        step,
                        semaphore,
                        endpoint_needed,
                    ),
                ]
            )
            avg_map = _extract_scalar_points(avg_hist, bounds)
            max_map = _extract_scalar_points(max_hist, bounds)
            avg_cur = (
                _extract_instant_value(avg_inst, bounds)
                if endpoint_needed
                else _endpoint_value(avg_map, end)
            )
            max_cur = (
                _extract_instant_value(max_inst, bounds)
                if endpoint_needed
                else _endpoint_value(max_map, end)
            )
            endpoint_failed = endpoint_needed and (avg_inst is None or max_inst is None)
        else:
            avg_map, max_map, avg_cur, max_cur, endpoint_failed = (
                await _eval_multi_chunk_avg_max(
                    key,
                    mode,
                    is_gpu,
                    bounds,
                    chunks,
                    start,
                    end,
                    step,
                    client,
                    url,
                    semaphore,
                    endpoint_needed,
                    not_before=not_before,
                )
            )

        timestamps = sorted(set(avg_map) | set(max_map))
        avg_points = [(ts, avg_map.get(ts)) for ts in timestamps]
        max_points = [(ts, max_map.get(ts)) for ts in timestamps]
        has_history = bool(avg_map or max_map)
        has_current = avg_cur is not None or max_cur is not None
        status = 'available' if has_current else 'stale' if has_history else 'no_data'
        reason = (
            None
            if status == 'available'
            else (
                'query_failed'
                if endpoint_failed
                else 'no_recent_samples' if has_history else 'no_samples'
            )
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
        endpoint_needed = _needs_endpoint_query(start, end, step)

        async def eval_chunk(chunk: Sequence[Dict[str, str]]):
            base = _entity_expression(key, mode, is_gpu, chunk, not_before=not_before)
            return await _run_promql_range(
                client,
                url,
                f'sum({base})',
                start,
                end,
                step,
                semaphore,
                endpoint_needed,
            )

        chunk_results = await _gather_strict([eval_chunk(c) for c in chunks])
        sum_map: Dict[float, float] = {}
        cur_inst_total: Optional[float] = None
        inst_failed = False
        for hist, inst in chunk_results:
            for ts, val in _extract_scalar_points(hist, bounds).items():
                sum_map[ts] = sum_map.get(ts, 0.0) + val
            if endpoint_needed:
                if inst is None:
                    inst_failed = True
                else:
                    cur_val = _extract_instant_value(inst, bounds)
                    if cur_val is not None:
                        cur_inst_total = (cur_inst_total or 0.0) + cur_val

        cur_total = (
            (None if inst_failed else cur_inst_total)
            if endpoint_needed
            else _endpoint_value(sum_map, end)
        )
        points = sorted(sum_map.items())
        has_history = bool(points)
        has_current = cur_total is not None
        status = 'available' if has_current else 'stale' if has_history else 'no_data'
        reason = (
            None
            if status == 'available'
            else (
                'query_failed'
                if inst_failed
                else 'no_recent_samples' if has_history else 'no_samples'
            )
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


def _build_unavailable_metrics(
    gpu_count: int, status: str, reason: str, *, all_gpu_na: bool = False
) -> Dict[str, ClusterMetric]:
    return {
        key: _empty_cluster_metric(
            key,
            unit,
            scope,
            mode,
            'not_applicable' if (is_gpu and (all_gpu_na or gpu_count == 0)) else status,
            (
                'role_not_applicable'
                if (is_gpu and (all_gpu_na or gpu_count == 0))
                else reason
            ),
        )
        for key, unit, scope, mode, is_gpu, _ in _CLUSTER_METRIC_SPECS
    }


async def _run_cluster_queries(
    response: ClusterMetrics,
    cluster_id: int,
    gpu_count: int,
    chunks: Sequence[Sequence[Dict[str, str]]],
    query_start: float,
    query_end: float,
    step: int,
    url: str,
    http_client: aiohttp.ClientSession,
    *,
    not_before: Optional[float] = None,
) -> None:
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
        query_fn = (
            _query_avg_max_metric if mode.startswith('avg_max') else _query_sum_metric
        )
        tasks.append(
            (
                key,
                query_fn(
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
                ),
            )
        )

    if not tasks:
        return

    async def run_one(metric_key: str, coro):
        response.metrics[metric_key] = await coro

    timeout_budget = min(30, _COLLECTION_TIMEOUT_SECONDS + max(0, len(chunks) - 1) * 4)
    running = [asyncio.create_task(run_one(key, coro)) for key, coro in tasks]
    try:
        await asyncio.wait_for(asyncio.gather(*running), timeout=timeout_budget)
    except asyncio.TimeoutError:
        for task in running:
            if not task.done():
                task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        logger.warning('Cluster metric collection timed out for cluster %s', cluster_id)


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
        response.metrics = _build_unavailable_metrics(
            gpu_count, 'no_data', 'no_samples', all_gpu_na=True
        )
        response.last_refreshed_at = time.time()
        return response

    if not identities:
        response.reason = 'source_identity_unresolved'
        response.metrics = _build_unavailable_metrics(
            gpu_count, 'unsupported', 'source_identity_unresolved'
        )
        response.last_refreshed_at = time.time()
        return response

    url = prometheus_query.prometheus_url()
    if url is None:
        response.reason = 'prometheus_unavailable'
        response.metrics = _build_unavailable_metrics(
            gpu_count, 'query_error', 'prometheus_unavailable'
        )
        response.last_refreshed_at = time.time()
        return response

    chunks = _chunk_identities(identities)
    if client is None:
        async with aiohttp.ClientSession() as owned:
            await _run_cluster_queries(
                response,
                cluster.id,
                gpu_count,
                chunks,
                query_start,
                query_end,
                step,
                url,
                owned,
                not_before=not_before,
            )
    else:
        await _run_cluster_queries(
            response,
            cluster.id,
            gpu_count,
            chunks,
            query_start,
            query_end,
            step,
            url,
            client,
            not_before=not_before,
        )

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
