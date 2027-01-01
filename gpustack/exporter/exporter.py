import asyncio
from dataclasses import dataclass
import re
import threading
from time import monotonic
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest
from prometheus_client.registry import Collector
from prometheus_client.core import (
    GaugeMetricFamily,
    InfoMetricFamily,
)
import uvicorn
from gpustack.config.config import Config
from gpustack.exporter.bus_metrics import BusMetricsCollector
from gpustack.exporter.gc_metrics import track_full_gc_duration
from gpustack.exporter.proxy_metrics import ProxyMetricsCollector
from gpustack.logging import setup_logging, uvicorn_log_config
from gpustack.mixins.active_record import register_post_commit_hook
from gpustack.schemas.cache_providers import DEFAULT_METRICS_PORT_NAME
from gpustack.schemas.cache_services import (
    CacheService,
    CacheServiceInstance,
    CacheServiceStateEnum,
)
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.models import (
    CategoryEnum,
    Model,
    shared_cache_service_ids_by_role,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.bus import Event, EventType, event_bus
from gpustack.server.cache_provider_catalog import get_cache_providers
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep
from gpustack.utils.grafana import counted_role
from gpustack.utils.name import metric_name
from gpustack.utils.process import create_managed_uvicorn_server
from gpustack.utils.url_security import (
    URLSecurityError,
    validate_host_address,
    validate_port,
)
from gpustack.utils.model_instance_workers import (
    model_instance_metrics_source_inventory,
    model_instance_metrics_placements,
)
import logging
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy.orm import defer, selectinload
from fastapi import FastAPI, Response

logger = logging.getLogger(__name__)

# Prometheus label name pattern
# https://prometheus.io/docs/concepts/data_model/#metric-names-and-labels
label_name_pattern = r'^[a-zA-Z_:][a-zA-Z0-9_:]*$'
_label_name_re = re.compile(label_name_pattern)

DEFAULT_METRICS_PATH = "/metrics"
_RUNTIME_INFO_TTL_SECONDS = 30
_EXPORTER_DEFAULT_INTERVAL_SECONDS = 3.0
_EXPORTER_LARGE_FLEET_INTERVAL_SECONDS = 10.0
_EXPORTER_LARGE_FLEET_MIN_WORKERS = 500
_EXPORTER_THREAD_OFFLOAD_MIN_WORKERS = 100
_WORKER_METRICS_SAFETY_TTL_SECONDS = 60.0
_RUNTIME_INFO_FAMILIES = frozenset(
    ("gpustack:model_instance_source", "gpustack:model_instance_placement")
)
_WORKER_METRIC_FAMILIES = frozenset(
    (metric_name("worker"), metric_name("worker_status"))
)
_WORKER_METRIC_FIELDS = frozenset(
    ("name", "cluster_id", "state", "labels", "deleted_at")
)

_worker_metrics_version = 0


def _bump_worker_metrics_version(event: Any) -> None:
    global _worker_metrics_version
    if (
        isinstance(event, Event)
        and event.type == EventType.UPDATED
        and event.changed_fields
        and not (event.changed_fields.keys() & _WORKER_METRIC_FIELDS)
    ):
        return
    _worker_metrics_version += 1


register_post_commit_hook("worker", _bump_worker_metrics_version)
event_bus.add_remote_event_listener("worker", _bump_worker_metrics_version)


@dataclass(frozen=True)
class _WorkerMetricsCache:
    cached_at: float
    version: int
    cluster_sig: Tuple[Tuple[Any, str], ...]
    worker_info: InfoMetricFamily
    worker_status: GaugeMetricFamily
    worker_names_by_cluster: Dict[Any, Dict[int, str]]
    worker_count: int
    worker_bytes: bytes


class _StaticMetricsCollector:
    """One-shot collector wrapper for pre-rendering MetricFamily sequences."""

    def __init__(self, metrics: Sequence[Any]):
        self._metrics = metrics

    def collect(self):
        return iter(self._metrics)


class _ExcludingRegistryView:
    """Registry view yielding metrics from all collectors except ``exclude``."""

    def __init__(self, registry, exclude: Collector):
        self._registry = registry
        self._exclude = exclude

    def collect(self):
        ti = None
        with self._registry._lock:
            collectors = [
                collector
                for collector in self._registry._collector_to_names
                if collector is not self._exclude
            ]
            if getattr(self._registry, "_target_info", None):
                ti = self._registry._target_info_metric()
        if ti:
            yield ti
        for collector in collectors:
            yield from collector.collect()


def _render_exporter_exposition(
    metrics: Sequence[Any],
    *,
    worker_bytes: Optional[bytes] = None,
) -> Tuple[bytes, bytes]:
    if worker_bytes is not None:
        base_metrics = [
            m
            for m in metrics
            if m.name not in _RUNTIME_INFO_FAMILIES
            and m.name not in _WORKER_METRIC_FAMILIES
        ]
        dynamic_base = (
            generate_latest(_StaticMetricsCollector(base_metrics))
            if base_metrics
            else b""
        )
        base_bytes = worker_bytes + dynamic_base
    else:
        base_metrics = [m for m in metrics if m.name not in _RUNTIME_INFO_FAMILIES]
        base_bytes = (
            generate_latest(_StaticMetricsCollector(base_metrics))
            if base_metrics
            else b""
        )
    runtime_metrics = [m for m in metrics if m.name in _RUNTIME_INFO_FAMILIES]
    runtime_bytes = (
        generate_latest(_StaticMetricsCollector(runtime_metrics))
        if runtime_metrics
        else b""
    )
    return base_bytes, runtime_bytes


def _add_cluster_worker_metrics(
    cluster_id: Any,
    cluster_name: str,
    worker_labels: List[str],
    items: Sequence[Tuple[Any, str, Any, Optional[Dict[str, Any]]]],
    worker_info: InfoMetricFamily,
    worker_status: GaugeMetricFamily,
) -> Dict[int, str]:
    cluster_label_values = [str(cluster_id), cluster_name]
    worker_names_by_id: Dict[int, str] = {}
    for wid, wname, wstate, wlabels in items:
        worker_names_by_id[wid] = wname
        worker_label_values = cluster_label_values + [str(wid), wname, wstate]
        worker_dynamic_label_keys = []
        worker_info_metric_values = {
            "cluster_id": str(cluster_id),
            "cluster_name": cluster_name,
            "worker_id": str(wid),
            "worker_name": wname,
        }
        for k, v in (wlabels or {}).items():
            if not _label_name_re.match(k):
                continue
            worker_dynamic_label_keys.append(k)
            worker_info_metric_values[k] = v

        worker_info.add_metric(
            worker_labels + worker_dynamic_label_keys,
            worker_info_metric_values,
        )
        worker_status.add_metric(worker_label_values, 1)
    return worker_names_by_id


def _build_worker_metrics_sync(
    cluster_sig: Tuple[Tuple[Any, str], ...],
    worker_rows: Sequence[Tuple[Any, ...]],
    worker_labels: List[str],
) -> Tuple[InfoMetricFamily, GaugeMetricFamily, Dict[Any, Dict[int, str]], bytes]:
    """Build worker Prometheus metric families and pre-render them off the loop."""
    worker_info = InfoMetricFamily(metric_name("worker"), "Worker information")
    worker_status = GaugeMetricFamily(
        metric_name("worker_status"),
        "Worker status",
        labels=worker_labels + ["state"],
    )
    workers_by_cluster: Dict[
        Any, List[Tuple[Any, str, Any, Optional[Dict[str, Any]]]]
    ] = {}
    for wid, cid, wname, wstate, wlabels in worker_rows:
        workers_by_cluster.setdefault(cid, []).append((wid, wname, wstate, wlabels))

    worker_names_by_cluster: Dict[Any, Dict[int, str]] = {}
    for cluster_id, cluster_name in cluster_sig:
        worker_names_by_cluster[cluster_id] = _add_cluster_worker_metrics(
            cluster_id,
            cluster_name,
            worker_labels,
            workers_by_cluster.get(cluster_id, ()),
            worker_info,
            worker_status,
        )

    worker_bytes = generate_latest(
        _StaticMetricsCollector((worker_info, worker_status))
    )
    return worker_info, worker_status, worker_names_by_cluster, worker_bytes


def _runtime_source_labels(source) -> dict:
    labels = {"source_kind": source.kind, "source_name": source.name}
    if source.dp_rank is not None:
        labels["endpoint_dp_rank"] = str(source.dp_rank)
    if source.attempt is not None:
        labels["component_attempt"] = str(source.attempt)
    return labels


def _role_instance_counts(model: Model) -> Dict[str, Tuple[int, int]]:
    """Count instances by role in the active execution plan."""
    roles = getattr(model, "roles", None)
    if not roles:
        return {}

    statuses = getattr(model, "role_status", None) or {}
    targets = {name: status.desired or 0 for name, status in statuses.items()}

    # The controller reports every active role, even when none are ready.
    # A resize can precede reconciliation, but a new role needs a restart.
    if not statuses or not getattr(model, "stale", False):
        for role in roles:
            if not statuses or role.name in statuses:
                targets[role.name] = role.replicas or 0

    counts = {}
    for name, target in targets.items():
        status = statuses.get(name)
        counts[name] = (
            target if model.replicas else 0,
            (status.ready or 0) if status else 0,
        )
    return counts


class MetricExporter(Collector):

    def __init__(self, cfg: Config):
        self._cache_metrics = ([], 0.0)
        self._exposition_lock = threading.Lock()
        self._cached_exposition: Tuple[Optional[Sequence[Any]], bytes, bytes] = (
            None,
            b"",
            b"",
        )
        self._worker_metrics_cache: Optional[_WorkerMetricsCache] = None
        self._last_worker_count = 0
        self._port = cfg.metrics_port

    def _cached_exporter_bytes(self) -> bytes:
        metrics, collected_at = self._cache_metrics
        if not metrics:
            return b""
        cached_metrics, base_bytes, runtime_bytes = self._cached_exposition
        if cached_metrics is not metrics:
            with self._exposition_lock:
                cached_metrics, base_bytes, runtime_bytes = self._cached_exposition
                if cached_metrics is not metrics:
                    worker_cache = self._worker_metrics_cache
                    cached_worker_bytes = (
                        worker_cache.worker_bytes
                        if worker_cache is not None
                        and any(m is worker_cache.worker_info for m in metrics)
                        else None
                    )
                    base_bytes, runtime_bytes = _render_exporter_exposition(
                        metrics, worker_bytes=cached_worker_bytes
                    )
                    self._cached_exposition = (metrics, base_bytes, runtime_bytes)
        if runtime_bytes and monotonic() < collected_at + _RUNTIME_INFO_TTL_SECONDS:
            return base_bytes + runtime_bytes
        return base_bytes

    def render_http_metrics(self, registry=REGISTRY) -> bytes:
        """Render the full ``/metrics`` exposition payload, splicing pre-rendered
        worker bytes with lazily cached dynamic exporter bytes so scrapes avoid
        re-formatting unchanged series and unscraped refreshes do no formatting."""
        other_bytes = generate_latest(_ExcludingRegistryView(registry, self))
        return other_bytes + self._cached_exporter_bytes()

    def collect(self):
        metrics, collected_at = self._cache_metrics
        for metric in metrics:
            if (
                metric.name in _RUNTIME_INFO_FAMILIES
                and monotonic() >= collected_at + _RUNTIME_INFO_TTL_SECONDS
            ):
                continue
            yield metric

    async def generate_metrics_cache(self):
        while True:
            try:
                async with async_session() as session:
                    metrics = await self._collect_metrics(session)
                    self._cache_metrics = (metrics, monotonic())
            except asyncio.CancelledError:
                raise
            except Exception:
                # A transient DB error here (e.g. a pool-exhaustion timeout)
                # must not escape the loop -- an unhandled exception propagates
                # through the server's asyncio.gather and takes the whole
                # process down. Keep the last cache, log, and retry next tick.
                logger.exception("Failed to refresh metrics cache")
            interval = (
                _EXPORTER_LARGE_FLEET_INTERVAL_SECONDS
                if self._last_worker_count > _EXPORTER_LARGE_FLEET_MIN_WORKERS
                else _EXPORTER_DEFAULT_INTERVAL_SECONDS
            )
            await asyncio.sleep(interval)

    async def _load_or_build_worker_metrics(
        self,
        session: AsyncSession,
        cluster_sig: Tuple[Tuple[Any, str], ...],
        worker_labels: List[str],
        worker_version: int,
    ) -> Tuple[InfoMetricFamily, GaugeMetricFamily, Dict[Any, Dict[int, str]]]:
        now_mono = monotonic()
        cached = self._worker_metrics_cache
        if (
            cached is not None
            and cached.version == _worker_metrics_version
            and cached.cluster_sig == cluster_sig
            and (now_mono - cached.cached_at) < _WORKER_METRICS_SAFETY_TTL_SECONDS
        ):
            self._last_worker_count = cached.worker_count
            return (
                cached.worker_info,
                cached.worker_status,
                cached.worker_names_by_cluster,
            )

        worker_rows = (
            await session.exec(
                select(
                    Worker.id,
                    Worker.cluster_id,
                    Worker.name,
                    Worker.state,
                    Worker.labels,
                ).execution_options(autoflush=False)
            )
        ).all()
        worker_count = len(worker_rows)
        self._last_worker_count = worker_count

        if worker_count > _EXPORTER_THREAD_OFFLOAD_MIN_WORKERS:
            (
                worker_info,
                worker_status,
                worker_names_by_cluster,
                worker_bytes,
            ) = await asyncio.to_thread(
                _build_worker_metrics_sync, cluster_sig, worker_rows, worker_labels
            )
        else:
            (
                worker_info,
                worker_status,
                worker_names_by_cluster,
                worker_bytes,
            ) = _build_worker_metrics_sync(cluster_sig, worker_rows, worker_labels)

        self._worker_metrics_cache = _WorkerMetricsCache(
            cached_at=now_mono,
            version=worker_version,
            cluster_sig=cluster_sig,
            worker_info=worker_info,
            worker_status=worker_status,
            worker_names_by_cluster=worker_names_by_cluster,
            worker_count=worker_count,
            worker_bytes=worker_bytes,
        )
        return worker_info, worker_status, worker_names_by_cluster

    async def _collect_metrics(self, session: AsyncSession):
        cluster_labels = ["cluster_id", "cluster_name"]
        worker_labels = cluster_labels + ["worker_id", "worker_name"]
        model_labels = cluster_labels + ["model_id", "model_name"]
        model_instance_labels = worker_labels + [
            "model_id",
            "model_name",
            "model_instance_name",
        ]

        # cluster metrics
        cluster_info = InfoMetricFamily(metric_name("cluster"), "Cluster information")
        cluster_status = GaugeMetricFamily(
            metric_name("cluster_status"),
            "Cluster status",
            labels=cluster_labels + ["state"],
        )

        # worker metrics
        worker_info = InfoMetricFamily(metric_name("worker"), "Worker information")
        worker_status = GaugeMetricFamily(
            metric_name("worker_status"),
            "Worker status",
            labels=worker_labels + ["state"],
        )

        # model metrics
        model_info = InfoMetricFamily(metric_name("model"), "Model information")
        model_desired_instances = GaugeMetricFamily(
            metric_name("model_desired_instances"),
            "Desired instances of the model",
            labels=model_labels,
        )
        model_running_instances = GaugeMetricFamily(
            metric_name("model_running_instances"),
            "Running instances of the model",
            labels=model_labels,
        )
        model_unready_instances = GaugeMetricFamily(
            metric_name("model_unready_instances"),
            "Missing ready instances of the model, summed across roles",
            labels=model_labels,
        )
        model_instance_status = GaugeMetricFamily(
            metric_name("model_instance_status"),
            "Model instance status",
            labels=model_instance_labels + ["model_instance_id", "state"],
        )
        model_instance_restart_count = GaugeMetricFamily(
            metric_name("model_instance_restart_count"),
            "Model instance restart count",
            labels=model_instance_labels,
        )
        model_instance_latest_restart_time = GaugeMetricFamily(
            metric_name("model_instance_latest_restart_time"),
            "Model instance latest restart time as Unix timestamp seconds",
            labels=model_instance_labels,
        )
        source_info = InfoMetricFamily(
            metric_name("model_instance_source"),
            "Registered exposition source and manifest readiness, not live health",
        )
        placement_info = InfoMetricFamily(
            metric_name("model_instance_placement"),
            "Allocated devices associated with a source, not per-device execution",
        )

        # Which deployments attach to which shared cache service: the
        # relation joins engine-side series (labeled by model) with
        # cache-service series (labeled by service) in dashboards.
        cache_service_attached_model = GaugeMetricFamily(
            metric_name("cache_service_attached_model"),
            "Model attached to a shared cache service",
            labels=cluster_labels
            + ["cache_service_id", "cache_service_name", "model_id", "model_name"],
        )
        # Degraded attachment is the expensive silent failure of shared
        # caching (the engine runs, hit rate is just forever zero), so
        # it gets a first-class signal: 0 = running without the cache.
        model_instance_cache_attached = GaugeMetricFamily(
            metric_name("model_instance_cache_attached"),
            "Whether a shared-cache instance runs with its cache injected "
            "and the recorded endpoint still served (0 = degraded: "
            "started without the shared KV cache, or the cache has since "
            "gone away)",
            labels=model_instance_labels,
        )

        # Disaggregation. Under PD a replica count says nothing about whether
        # the deployment works: a group can be fully staffed, answering every
        # request, and quietly recomputing every prefill because no KV ever
        # crosses. These are the series that make that visible.
        model_role_desired = GaugeMetricFamily(
            metric_name("model_role_desired_instances"),
            "Desired instances of one role of the model",
            labels=model_labels + ["role"],
        )
        model_role_ready = GaugeMetricFamily(
            metric_name("model_role_ready_instances"),
            "Ready instances of one role of the model. Compared against the "
            "desired series this is the ready ratio versus the configured "
            "ratio (a 3P1D running as 3P0D still reports three replicas up)",
            labels=model_labels + ["role"],
        )
        # Which side of a pair counts KV transfers is a property of the
        # connector -- NIXL pulls so decode counts, SGLang pushes so prefill
        # does -- and reading the wrong side reports "no KV ever moved" on a
        # healthy group. The catalog has always known it; exporting it is what
        # lets a dashboard derive it per model instead of asking the reader,
        # who has no way to know which way their connector moves bytes.
        pd_mode_info = InfoMetricFamily(
            metric_name("pd_mode"), "Disaggregation mode of the model"
        )

        metrics = [
            cluster_info,
            cluster_status,
            worker_info,
            worker_status,
            model_info,
            model_desired_instances,
            model_running_instances,
            model_unready_instances,
            model_instance_status,
            model_instance_restart_count,
            model_instance_latest_restart_time,
            source_info,
            placement_info,
            cache_service_attached_model,
            model_instance_cache_attached,
            model_role_desired,
            model_role_ready,
            pd_mode_info,
        ]

        # Capture the worker metrics version before the first query on this
        # session so REPEATABLE READ snapshots (e.g. MySQL/OceanBase) fixed by
        # earlier reads cannot tag a pre-commit worker row with a newer version.
        worker_version = _worker_metrics_version

        cache_service_names = {
            service.id: service.name
            for service in await CacheService.all_by_fields(
                session,
                fields={},
                extra_conditions=[CacheService.deleted_at.is_(None)],
            )
        }

        # cluster metrics
        use_scalar_workers = hasattr(session, "exec")
        cluster_options = [
            selectinload(Cluster.cluster_models).selectinload(Model.instances),
        ]
        if not use_scalar_workers:
            cluster_options.insert(
                0,
                selectinload(Cluster.cluster_workers)
                .defer(Worker.status)
                .defer(Worker.token),
            )
        clusters = await Cluster.all(session, options=cluster_options)

        worker_names_by_cluster: Optional[Dict[Any, Dict[int, str]]] = None
        if use_scalar_workers:
            cluster_sig = tuple((c.id, c.name) for c in clusters)
            (
                worker_info,
                worker_status,
                worker_names_by_cluster,
            ) = await self._load_or_build_worker_metrics(
                session, cluster_sig, worker_labels, worker_version
            )
            metrics[2] = worker_info
            metrics[3] = worker_status
        else:
            self._worker_metrics_cache = None
            self._last_worker_count = sum(len(c.cluster_workers) for c in clusters)

        for cluster in clusters:
            cluster_label_values = [str(cluster.id), cluster.name]

            cluster_info.add_metric(
                cluster_labels + ["provider"],
                {
                    "cluster_id": str(cluster.id),
                    "cluster_name": cluster.name,
                    "provider": str(cluster.provider),
                },
            )

            cluster_status.add_metric(
                cluster_label_values + [cluster.state],
                1,
            )

            # worker metrics
            if worker_names_by_cluster is not None:
                worker_names_by_id = worker_names_by_cluster.get(cluster.id, {})
            else:
                worker_names_by_id = _add_cluster_worker_metrics(
                    cluster.id,
                    cluster.name,
                    worker_labels,
                    [
                        (w.id, w.name, w.state, w.labels)
                        for w in cluster.cluster_workers
                    ],
                    worker_info,
                    worker_status,
                )

            # model metrics
            models = cluster.cluster_models
            for model in models:
                model_label_values = cluster_label_values + [
                    str(model.id),
                    model.name,
                ]

                # NOTE: Model.categories is a list, but Prometheus labels are
                # scalar. GPUStack currently treats the first entry as the
                # primary category for metrics, so secondary categories are not
                # exposed in gpustack:model_info. This keeps one model_info
                # series per model for model_id joins.
                category = (
                    model.categories[0]
                    if model.categories
                    else CategoryEnum.UNKNOWN.value
                )

                model_info.add_metric(
                    model_labels
                    + [
                        "runtime",
                        "runtime_version",
                        "source",
                        "source_key",
                        "category",
                    ],
                    {
                        "cluster_id": str(cluster.id),
                        "cluster_name": cluster.name,
                        "model_id": str(model.id),
                        "model_name": model.name,
                        "runtime": model.backend or "unknown",
                        "runtime_version": model.backend_version or "unknown",
                        "source": model.source,
                        "source_key": model.model_source_key,
                        "category": category,
                    },
                )

                roles = _role_instance_counts(model)
                running = model.ready_replicas or 0
                counts = roles.values() or [(model.replicas or 0, running)]
                # Surplus instances cannot serve a different role or deployment.
                desired = sum(target for target, _ in counts)
                unready = sum(max(target - ready, 0) for target, ready in counts)
                model_desired_instances.add_metric(model_label_values, desired)
                model_running_instances.add_metric(model_label_values, running)
                model_unready_instances.add_metric(model_label_values, unready)

                for role_name, (target, ready) in roles.items():
                    role_labels = model_label_values + [role_name]
                    model_role_desired.add_metric(role_labels, target)
                    model_role_ready.add_metric(role_labels, ready)

                disaggregation = getattr(model, "disaggregation", None)
                if disaggregation:
                    mode = disaggregation.mode
                    pd_mode_info.add_metric(
                        model_labels + ["mode", "kv_counted_role"],
                        {
                            "cluster_id": str(cluster.id),
                            "cluster_name": cluster.name,
                            "model_id": str(model.id),
                            "model_name": model.name,
                            "mode": getattr(mode, "value", None) or str(mode),
                            # Falls back to `decode` for a mode the catalog
                            # cannot answer for -- `custom` above all, where
                            # the connector is the user's own. One series per
                            # group either way: an absent series would leave
                            # the dashboard's variable empty and blank every
                            # transfer panel, which reads as a broken group.
                            "kv_counted_role": counted_role(model),
                        },
                    )

                cache_services_by_role = shared_cache_service_ids_by_role(model)
                for service_id in sorted(
                    set(cache_services_by_role.values()) & cache_service_names.keys()
                ):
                    cache_service_attached_model.add_metric(
                        cluster_label_values
                        + [
                            str(service_id),
                            cache_service_names[service_id],
                            str(model.id),
                            model.name,
                        ],
                        1,
                    )

                # instance metrics
                instances = model.instances
                for mi in instances:
                    self._collect_instance_runtime_info(
                        mi,
                        {
                            "cluster_id": str(cluster.id),
                            "cluster_name": cluster.name,
                            "model_id": str(model.id),
                            "model_name": model.name,
                        },
                        worker_names_by_id,
                        source_info,
                        placement_info,
                        model=model,
                    )
                    worker_id = str(mi.worker_id) if mi.worker_id else "unknown"
                    worker_name = mi.worker_name if mi.worker_name else "unknown"
                    mi_label_values = cluster_label_values + [
                        worker_id,
                        worker_name,
                        str(model.id),
                        model.name,
                        mi.name,
                    ]
                    model_instance_status.add_metric(
                        mi_label_values + [str(mi.id), mi.state],
                        1,
                    )
                    model_instance_restart_count.add_metric(
                        mi_label_values,
                        mi.restart_count or 0,
                    )
                    model_instance_latest_restart_time.add_metric(
                        mi_label_values,
                        (
                            mi.last_restart_time.timestamp()
                            if mi.last_restart_time
                            else 0
                        ),
                    )
                    if getattr(mi, "role", None) in cache_services_by_role:
                        cache_config = getattr(mi, "cache_config", None)
                        attached = bool(
                            cache_config
                            and cache_config.injected
                            # endpoint_live tracks the present; None means
                            # never evaluated and reads as live
                            and cache_config.endpoint_live is not False
                        )
                        model_instance_cache_attached.add_metric(
                            mi_label_values,
                            1 if attached else 0,
                        )

        # return all metrics
        return metrics

    def _collect_instance_runtime_info(
        self, instance, model_labels, workers, source_info, placement_info, model=None
    ):
        if getattr(instance, "id", None) is None:
            return
        try:
            sources = model_instance_metrics_source_inventory(instance)
            placements = model_instance_metrics_placements(instance, sources, model)
        except (AttributeError, TypeError):
            logger.debug(
                "Skipping incomplete runtime info for instance %s", instance.id
            )
            return
        if not sources:
            return
        common = {
            **model_labels,
            "model_instance_id": str(instance.id),
            "model_instance_name": instance.name,
            "restart_count": str(instance.restart_count or 0),
        }
        if instance.role is not None:
            common["role"] = instance.role
        for source in sources:
            labels = {
                **common,
                **_runtime_source_labels(source),
                "worker_id": str(source.worker_id),
                "workload_name": source.workload_name,
            }
            worker = workers.get(source.worker_id)
            if worker is not None:
                labels["worker_name"] = (
                    worker if isinstance(worker, str) else worker.name
                )
            if source.workload_state is not None:
                labels["workload_state"] = source.workload_state
            if source.ready is not None:
                labels["ready"] = str(source.ready).lower()
            if source.dp_size is not None:
                labels["dp_size"] = str(source.dp_size)
            source_info.add_sample(source_info.name + "_info", labels, 1)
        for placement in placements:
            labels = {
                **common,
                **_runtime_source_labels(placement.source),
                "source_worker_id": str(placement.source.worker_id),
                "placement_worker_id": str(placement.worker_id),
                "workload_name": placement.workload_name,
                "gpu_index": str(placement.gpu_index),
            }
            worker = workers.get(placement.worker_id)
            if worker is not None:
                labels["placement_worker_name"] = (
                    worker if isinstance(worker, str) else worker.name
                )
            if placement.node_rank is not None:
                labels["node_rank"] = str(placement.node_rank)
            placement_info.add_sample(placement_info.name + "_info", labels, 1)

    async def start(self):
        try:
            REGISTRY.register(self)
            REGISTRY.register(BusMetricsCollector())
            REGISTRY.register(ProxyMetricsCollector())

            # Start FastAPI server
            app = FastAPI(
                title="GPUStack Metrics Exporter", response_model_exclude_unset=True
            )

            @app.get("/metrics")
            def metrics():
                data = self.render_http_metrics(REGISTRY)
                return Response(content=data, media_type=CONTENT_TYPE_LATEST)

            @app.get("/metrics/targets")
            async def metrics_targets(session: SessionDep):
                return await _metrics_targets(session, is_proxy=False)

            @app.get("/metrics/proxy-targets")
            async def metrics_proxy_targets(session: SessionDep):
                return await _metrics_targets(session, is_proxy=True)

            config = uvicorn.Config(
                app,
                host="0.0.0.0",
                port=self._port,
                access_log=False,
                log_level="error",
                log_config=uvicorn_log_config(),
            )

            setup_logging()
            logger.info(f"Serving metric exporter on {config.host}:{config.port}.")
            server = create_managed_uvicorn_server(config)
            with track_full_gc_duration(REGISTRY):
                await server.serve()
        except Exception as e:
            logger.error(f"Failed to start metric exporter: {e}")


def _is_valid_scrape_target(address: Optional[str], port: Optional[int]) -> bool:
    if not address or port is None:
        return False
    try:
        validate_host_address(
            address,
            field_name="worker address",
            block_metadata=True,
            block_private=False,
            block_loopback=True,
            block_unspecified=True,
            block_multicast=True,
        )
        validate_port(port, field_name="metrics_port")
    except URLSecurityError:
        return False
    return True


async def _metrics_targets(session: AsyncSession, is_proxy: bool):
    """Prometheus HTTP SD target list. The direct list (is_proxy=False)
    holds targets the Prometheus server reaches on its own network; the
    proxy list holds targets behind the server's tunnel proxy.

    Prometheus tracks the metrics endpoint's health independently of the
    worker's management health check.
    """
    targets = []
    if hasattr(session, "exec"):
        rows = (
            await session.exec(
                select(
                    Worker.id,
                    Worker.name,
                    Worker.cluster_id,
                    Worker.advertise_address,
                    Worker.ip,
                    Worker.state,
                    Worker.metrics_port,
                    Worker.proxy_mode,
                    Worker.deleted_at,
                    Cluster.name,
                )
                .join(Cluster, Worker.cluster_id == Cluster.id)
                .where(Worker.deleted_at.is_(None))
                .execution_options(autoflush=False)
            )
        ).all()
        worker_list = [
            SimpleNamespace(
                id=wid,
                name=wname,
                cluster_id=cid,
                advertise_address=adv_addr,
                ip=ip,
                state=state,
                metrics_port=mport,
                proxy_mode=pmode,
                deleted_at=deleted_at,
                cluster=SimpleNamespace(name=cname),
            )
            for (
                wid,
                wname,
                cid,
                adv_addr,
                ip,
                state,
                mport,
                pmode,
                deleted_at,
                cname,
            ) in rows
        ]
    else:
        worker_list = await Worker.all(
            session=session,
            options=[
                selectinload(Worker.cluster),
                # Target discovery only inspects address/port/proxy/state fields.
                defer(Worker.status),
                defer(Worker.token),
            ],
        )
    cluster_workers = {}
    for worker in worker_list:
        preferred_address = worker.advertise_address if not is_proxy else worker.ip
        if (
            worker.deleted_at is None
            and worker.state in (WorkerStateEnum.READY, WorkerStateEnum.UNREACHABLE)
            and worker.metrics_port
            and worker.metrics_port > 0
            and (is_proxy == (worker.proxy_mode == ModelInstanceProxyModeEnum.TUNNEL))
            and _is_valid_scrape_target(preferred_address, worker.metrics_port)
        ):
            key = (worker.cluster_id, worker.cluster.name)
            if key not in cluster_workers:
                cluster_workers[key] = []
            cluster_workers[key].append(f"{preferred_address}:{worker.metrics_port}")
    for (cluster_id, cluster_name), endpoints in cluster_workers.items():
        targets.append(
            {
                "labels": {
                    "cluster_id": str(cluster_id),
                    "cluster_name": cluster_name,
                },
                "targets": endpoints,
            }
        )

    targets.extend(await _cache_service_targets(session, worker_list, is_proxy))

    return targets


def _normalize_metrics_path(path: Optional[str]) -> str:
    path = path or DEFAULT_METRICS_PATH
    if not path.startswith("/"):
        path = "/" + path
    return path


async def _cache_service_targets(
    session: AsyncSession, workers: List[Worker], is_proxy: bool
) -> List[dict]:
    """HTTP SD target groups for running cache services whose provider
    declares a metrics endpoint. A service is scraped per running
    instance on the instance's worker, so each instance follows its own
    worker's proxy split."""
    services = await CacheService.all_by_fields(
        session,
        fields={"state": CacheServiceStateEnum.RUNNING},
        extra_conditions=[CacheService.deleted_at.is_(None)],
    )
    if not services:
        return []

    workers_by_id = {worker.id: worker for worker in workers}
    clusters = await Cluster.all(session)
    cluster_names = {cluster.id: cluster.name for cluster in clusters}

    instances_by_service: dict = {}
    instances = await CacheServiceInstance.all_by_fields(
        session, fields={"state": CacheServiceStateEnum.RUNNING}
    )
    for instance in instances:
        instances_by_service.setdefault(instance.cache_service_id, []).append(instance)

    # One read per poll: this endpoint is Prometheus HTTP service discovery,
    # scraped on a schedule, and the catalog is the same for every service in
    # the list.
    providers = {
        provider.name.lower(): provider
        for provider in await get_cache_providers(session)
    }

    groups = []
    for service in services:
        provider = providers.get((service.provider_name or "").lower())
        # Fields flagged metrics_target carry extra scrape endpoints (e.g.
        # an L2 storage cluster's exporter); they are independent of the
        # provider's own metrics declaration.
        if not is_proxy:
            groups.extend(
                _extra_metrics_target_groups(service, provider, cluster_names)
            )
        metrics = provider.metrics_for(service.provider_version) if provider else None
        if metrics is None:
            continue

        # Only the component that exposes the declared exposition is
        # scraped, on the port it names for it (a master, say, whose
        # stores serve no Prometheus endpoint). Single-component
        # providers scrape their sole ("") component.
        scraped = {
            name: component.metrics_port
            for name, component in (provider.components.items() if provider else [])
            if component.metrics_port
        } or {"": DEFAULT_METRICS_PORT_NAME}
        groups.extend(
            _managed_cache_service_groups(
                service,
                [
                    (instance, scraped[instance.component or ""])
                    for instance in instances_by_service.get(service.id, [])
                    if (instance.component or "") in scraped
                ],
                workers_by_id,
                is_proxy,
                cluster_names,
            )
        )
    return groups


def _parse_scrape_address(value) -> Optional[Tuple[str, str, str]]:
    """(host:port, metrics path, scheme) parsed from a metrics_target
    field value: a full URL, or host:port with an optional path. The port
    defaults per scheme when omitted.
    Non-HTTP schemes yield None — Prometheus cannot scrape them."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if "//" not in raw:
        raw = f"http://{raw}"
    parsed = urlsplit(raw)
    if not parsed.hostname:
        return None
    scheme = parsed.scheme or "http"
    if scheme not in ("http", "https"):
        return None
    port = parsed.port or (443 if scheme == "https" else 80)
    return (
        f"{parsed.hostname}:{port}",
        _normalize_metrics_path(parsed.path),
        scheme,
    )


def _extra_metrics_target_groups(
    service: CacheService,
    provider,
    cluster_names: dict,
) -> List[dict]:
    """Target groups from provider fields flagged metrics_target: extra
    Prometheus endpoints (e.g. an L2 storage cluster's exporter) the user
    filled into the service config. They live outside the workers'
    networks, so they only appear on the direct target list. Targets fed
    by an L2 backend field carry a cache_l2_backend label."""
    if provider is None:
        return []
    groups: List[dict] = []

    def add_target(value, extra_labels: dict):
        resolved = _parse_scrape_address(value)
        if resolved is None:
            return
        target, path, scheme = resolved
        labels = _cache_service_labels(service, cluster_names)
        labels.update(extra_labels)
        if path != DEFAULT_METRICS_PATH:
            labels["__metrics_path__"] = path
        if scheme != "http":
            labels["__scheme__"] = scheme
        groups.append({"labels": labels, "targets": [target]})

    storages = (service.config.l2_storages if service.config else None) or []
    for storage in storages:
        backend = provider.l2_backends.get(storage.backend)
        if backend is None:
            continue
        for field in backend.fields:
            if field.metrics_target and (storage.params or {}).get(field.name):
                add_target(
                    storage.params[field.name],
                    {"cache_l2_backend": storage.backend},
                )

    return groups


def _managed_cache_service_groups(
    service: CacheService,
    instances: List[Tuple[CacheServiceInstance, str]],
    workers_by_id: dict,
    is_proxy: bool,
    cluster_names: dict,
) -> List[dict]:
    """One target group per running instance with an allocated metrics
    port, scraped through the worker exporter's read-only loopback relay
    so cache-service HTTP frontends never need to listen beyond loopback.
    Each group carries worker_name and cache_service_instance_id labels
    so per-instance series stay distinguishable."""
    groups = []
    for instance, metrics_port_name in instances:
        metrics_port = (instance.ports or {}).get(metrics_port_name)
        if not metrics_port or metrics_port <= 0:
            continue
        worker = workers_by_id.get(instance.worker_id)
        if worker is None:
            continue
        if is_proxy != (worker.proxy_mode == ModelInstanceProxyModeEnum.TUNNEL):
            continue
        if not worker.metrics_port or worker.metrics_port <= 0:
            continue
        address = worker.advertise_address if not is_proxy else worker.ip
        if not _is_valid_scrape_target(address, worker.metrics_port):
            continue
        labels = _cache_service_labels(service, cluster_names)
        labels["worker_name"] = worker.name
        labels["cache_service_instance_id"] = str(instance.id)
        labels["__metrics_path__"] = f"/cache-service-metrics/{instance.id}"
        groups.append(
            {
                "labels": labels,
                "targets": [f"{address}:{worker.metrics_port}"],
            }
        )
    return groups


def _cache_service_labels(service: CacheService, cluster_names: dict) -> dict:
    return {
        "cluster_id": str(service.cluster_id),
        "cluster_name": cluster_names.get(service.cluster_id, "unknown"),
        "cache_service_id": str(service.id),
        "cache_service_name": service.name,
        "provider": service.provider_name,
        "gpustack_target_type": "cache-service",
    }
