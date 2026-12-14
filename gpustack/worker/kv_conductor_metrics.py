"""Convert the native KV Conductor health and registry observations to metrics."""

import json
import logging
import re
from ipaddress import IPv4Address
from time import time
from typing import Optional

from prometheus_client.core import GaugeMetricFamily
from prometheus_client.metrics_core import Metric

logger = logging.getLogger(__name__)

_NATIVE_TENANT = 'default'
_PREFILL_ID = re.compile(r'(?:vllm|sglang)-prefill-([1-9][0-9]{0,9})')
_TCP_ENDPOINT = re.compile(r'tcp://([0-9.]{7,15}):([1-9][0-9]{0,4})')


def is_kv_conductor_ipv4(address: str) -> bool:
    """Accept a literal address of one IPv4 host."""
    if not isinstance(address, str):
        return False
    try:
        ip = IPv4Address(address)
    except ValueError:
        return False
    return not (ip.is_unspecified or ip.is_multicast or ip.is_reserved)


def kv_conductor_health_metrics(healthy: bool) -> dict[str, GaugeMetricFamily]:
    metric = GaugeMetricFamily(
        'gpustack:kv_conductor_health',
        'Whether the assigned KV Conductor returned its native health response.',
        value=int(healthy),
    )
    return {metric.name: metric}


def parse_kv_conductor_workers(
    body: bytes, model_name: str
) -> dict[str, GaugeMetricFamily]:
    """Read the assigned model's registry in the native default tenant."""
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError('Invalid KV Conductor registry')
    workers = _scoped_rows(payload.get('workers'), model_name)
    indexers = _scoped_rows(payload.get('indexer'), model_name)
    blocks = indexers[0].get('total_blocks') if indexers else 0
    if len(indexers) > 1 or type(blocks) is not int or not 0 <= blocks < 2**64:
        raise ValueError('Invalid KV Conductor index size')
    publishers = _registered_publishers(workers)
    metrics = [
        GaugeMetricFamily(
            'gpustack:kv_conductor_index_blocks',
            'KV blocks indexed for the assigned model in the native default tenant.',
            value=blocks,
        ),
        GaugeMetricFamily(
            'gpustack:kv_conductor_sampled_at_seconds',
            'Unix time of the KV Conductor registry observation.',
            value=time(),
        ),
    ]
    if publishers:
        registration = GaugeMetricFamily(
            'gpustack:kv_conductor_publisher_registered',
            'Whether the KV Conductor registry contains this native Prefill publisher.',
            labels=['native_publisher_id', 'dp_rank', 'event_endpoint'],
        )
        for (publisher_id, rank), address in publishers.items():
            registration.add_metric([publisher_id, rank, address], 1)
        metrics.append(registration)
    return {metric.name: metric for metric in metrics}


def add_kv_conductor_metric(
    family: GaugeMetricFamily,
    labels: dict[str, str],
    unified_metrics: dict[str, Metric],
    raw_metrics: dict[str, Metric],
) -> None:
    """Apply Worker-owned identity to the normalized gauge on both exporters."""
    name = family.name
    for metrics in (unified_metrics, raw_metrics):
        if name not in metrics:
            metrics[name] = GaugeMetricFamily(name, family.documentation)
        for sample in family.samples:
            metrics[name].add_sample(name, {**sample.labels, **labels}, sample.value)


def _scoped_rows(rows, model_name: str) -> list[dict]:
    if not isinstance(rows, list):
        raise ValueError('Invalid KV Conductor registry rows')
    scoped = []
    for row in rows:
        if not isinstance(row, dict):
            logger.warning('Skipping invalid KV Conductor registry row')
            continue
        model, tenant = row.get('model_name'), row.get('tenant_id')
        if not isinstance(model, str) or not isinstance(tenant, str):
            logger.warning('Skipping KV Conductor registry row with missing scope')
            continue
        if model == model_name and tenant == _NATIVE_TENANT:
            scoped.append(row)
    return scoped


def _registered_publishers(workers: list[dict]) -> dict[tuple[str, str], str]:
    publishers = {}
    for worker in workers:
        publisher_id = worker.get('instance_id')
        endpoints = worker.get('endpoints')
        if not isinstance(publisher_id, str) or not isinstance(endpoints, dict):
            logger.warning('Skipping invalid KV Conductor worker entry')
            continue
        native_id = _PREFILL_ID.fullmatch(publisher_id)
        if native_id is None or int(native_id[1]) > 2147483647:
            continue
        for rank, endpoint in endpoints.items():
            address = _event_endpoint(rank, endpoint)
            if address is None:
                continue
            if publishers.setdefault((publisher_id, rank), address) != address:
                raise ValueError('Conflicting KV Conductor publisher registration')
    return publishers


def _event_endpoint(rank: str, endpoint) -> Optional[str]:
    if not isinstance(endpoint, dict):
        logger.warning('Skipping invalid KV Conductor rank entry')
        return None
    dp_rank = endpoint.get('dp_rank')
    media = endpoint.get('medium_endpoints')
    if (
        type(dp_rank) is not int
        or not 0 <= dp_rank < 2**32
        or str(dp_rank) != rank
        or not isinstance(media, dict)
    ):
        logger.warning('Skipping invalid KV Conductor rank or storage media')
        return None
    # The registry serializes the native device publisher under the canonical npu key.
    if 'npu' not in media:
        return None
    address = media['npu']
    match = _TCP_ENDPOINT.fullmatch(address) if isinstance(address, str) else None
    if match is None or not is_kv_conductor_ipv4(match[1]) or int(match[2]) > 65535:
        raise ValueError('Invalid KV Conductor event endpoint')
    return address
