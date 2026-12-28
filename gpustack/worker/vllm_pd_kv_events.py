"""Health gate for the native vLLM Prefill KV event discovery contract."""

from contextlib import nullcontext
from typing import Optional
from urllib.parse import urlsplit

import httpx

from gpustack.schemas.models import ModelInstanceBase, PortBand
from gpustack.schemas.pd_modes import matches_vllm_stock_kv_router_version
from gpustack.server.pd.mode_catalog import vllm_stock_kv_router_versions
from gpustack.utils.pd_router_command import router_peer_url_host
from gpustack.utils.pd_router_launch import LEGACY_NATIVE_VLLM_ROUTER_VERSION
from gpustack.worker.runtime_metrics_client import parse_metrics_text


def _matches_endpoint(url: object, host: str, port: int) -> bool:
    if not isinstance(url, str):
        return False
    endpoint = urlsplit(url)
    return (
        endpoint.scheme == "tcp"
        and endpoint.hostname in ("*", "0.0.0.0", "::", host)
        and endpoint.port == port
    )


def _matches_rank(
    source: object, host: str, port: int, replay_port: Optional[int]
) -> bool:
    if (
        not isinstance(source, dict)
        or source.get("publisher") != "zmq"
        or source.get("enable_kv_cache_events") is not True
        or not _matches_endpoint(source.get("endpoint"), host, port)
    ):
        return False
    topic = source.get("topic", "")
    if replay_port is None:
        return topic == ""
    return (
        isinstance(topic, str)
        and bool(topic.strip())
        and _matches_endpoint(source.get("replay_endpoint"), host, replay_port)
    )


def _valid_band(band: Optional[PortBand], api_port: int) -> bool:
    return (
        band is not None
        and band.count > 0
        and 0 < band.base <= band.base + band.count - 1 <= 65535
        and not band.base <= api_port < band.base + band.count
    )


def _model_identity_is_present(value: object) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, list) and any(
        isinstance(name, str) and name.strip() for name in value
    )


def _has_control_cache_identity(http: httpx.Client, url: str) -> bool:
    direct = http.get(f"{url}/get_server_info")
    if direct.status_code == 200:
        data = direct.json()
        if isinstance(data, dict):
            sizes = [
                data.get(key)
                for key in (
                    "effective_attention_block_size",
                    "kv_block_size",
                    "block_size",
                )
            ]
            if any(type(size) is int and size > 0 for size in sizes) and (
                _model_identity_is_present(data.get("model_id"))
                or _model_identity_is_present(data.get("model_path"))
            ):
                return True
    fallback = http.get(f"{url}/server_info?config_format=json")
    fallback.raise_for_status()
    data = fallback.json()
    config = data.get("vllm_config") if isinstance(data, dict) else None
    if not isinstance(config, dict):
        return False
    model = config.get("model_config")
    cache = config.get("cache_config")
    size = cache.get("block_size") if isinstance(cache, dict) else None
    return (
        isinstance(model, dict)
        and _model_identity_is_present(model.get("model"))
        and type(size) is int
        and size > 0
    )


def _parse_metric_uint(value: str) -> Optional[int]:
    if value.isascii() and value.isdecimal():
        number = int(value)
        if number <= 2**32 - 1:
            return number
    return None


def _has_metrics_cache_identity(http: httpx.Client, url: str, rank_count: int) -> bool:
    metrics = http.get(f"{url}/metrics")
    metrics.raise_for_status()
    families = parse_metrics_text(metrics.text, metrics.headers.get("content-type"))
    block_sizes = {}
    for family in families:
        for sample in family.samples:
            if sample.name != "vllm:cache_config_info":
                continue
            labels = sample.labels
            engine = labels.get("engine", "").strip().lower()
            rank = 0 if engine in ("", "none") else _parse_metric_uint(engine)
            if rank is not None:
                size = _parse_metric_uint(
                    labels.get("effective_attention_block_size", "")
                )
                if size is None:
                    size = _parse_metric_uint(labels.get("block_size", ""))
                if not size or (rank in block_sizes and block_sizes[rank] != size):
                    return False
                block_sizes[rank] = size
    # An external DP rank can use a global engine index.
    if len(block_sizes) != rank_count or len(set(block_sizes.values())) != 1:
        return False

    response = http.get(f"{url}/v1/models")
    response.raise_for_status()
    payload = response.json()
    models = payload.get("data") if isinstance(payload, dict) else None
    return isinstance(models, list) and any(
        isinstance(model, dict)
        and model.get("parent") is None
        and isinstance(model.get("id"), str)
        and bool(model["id"].strip())
        for model in models
    )


def _has_cache_identity(
    http: httpx.Client, url: str, *, allow_metrics: bool, rank_count: int
) -> bool:
    try:
        if _has_control_cache_identity(http, url):
            return True
    except (ValueError, httpx.HTTPError):
        pass
    return allow_metrics and _has_metrics_cache_identity(http, url, rank_count)


def _matches_stock_router_version(
    router_version: str, stock_router_versions: Optional[str] = None
) -> bool:
    if stock_router_versions is not None:
        return matches_vllm_stock_kv_router_version(
            router_version, stock_router_versions
        )
    return any(
        matches_vllm_stock_kv_router_version(router_version, spec)
        for spec in vllm_stock_kv_router_versions()
    )


def vllm_kv_events_ready(
    instance: ModelInstanceBase,
    *,
    router_version: Optional[str] = None,
    stock_router_versions: Optional[str] = None,
    timeout: int = 3,
    client: Optional[httpx.Client] = None,
) -> bool:
    """Check the engine and the allocated native KV event publishers."""
    host = instance.worker_ip
    named_ports = instance.named_ports or {}
    band = named_ports.get("kv_events")
    if not host or not instance.port or not _valid_band(band, instance.port):
        return False
    if router_version is None:
        requires_replay = False
    elif _matches_stock_router_version(router_version, stock_router_versions):
        requires_replay = True
    elif router_version == LEGACY_NATIVE_VLLM_ROUTER_VERSION:
        requires_replay = False
    else:
        return False
    replay = named_ports.get("kv_events_replay") if requires_replay else None
    if requires_replay and (
        not _valid_band(replay, instance.port)
        or replay.count != band.count
        or abs(replay.base - band.base) < band.count
    ):
        return False
    url = f"http://{router_peer_url_host(host)}:{instance.port}"
    with (
        nullcontext(client)
        if client is not None
        else httpx.Client(timeout=timeout, trust_env=False)
    ) as http:
        try:
            http.get(f"{url}/health").raise_for_status()
            response = http.get(f"{url}/kv_event_sources")
            response.raise_for_status()
            sources = response.json()
            return (
                isinstance(sources, dict)
                and set(sources) == {str(rank) for rank in range(band.count)}
                and all(
                    _matches_rank(
                        sources[str(rank)],
                        host,
                        band.base + rank,
                        replay.base + rank if replay else None,
                    )
                    for rank in range(band.count)
                )
                and _has_cache_identity(
                    http, url, allow_metrics=requires_replay, rank_count=band.count
                )
            )
        except (ValueError, httpx.HTTPError):
            return False
