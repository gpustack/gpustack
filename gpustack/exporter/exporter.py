import asyncio
import re
from time import monotonic
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple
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
from gpustack.logging import setup_logging, uvicorn_log_config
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
    RoleNameEnum,
    shared_cache_service_ids_by_role,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.cache_provider_catalog import get_cache_providers
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep
from gpustack.utils.grafana import counted_role
from gpustack.utils.name import metric_name
from gpustack.utils.process import create_managed_uvicorn_server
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
_RUNTIME_INFO_FAMILIES = frozenset(
    ("gpustack:model_instance_source", "gpustack:model_instance_placement")
)


def _runtime_source_labels(source) -> dict:
    labels = {"source_kind": source.kind, "source_name": source.name}
    if source.dp_rank is not None:
        labels["endpoint_dp_rank"] = str(source.dp_rank)
    if source.attempt is not None:
        labels["component_attempt"] = str(source.attempt)
    return labels


def _role_instance_counts(model: Model) -> Dict[str, Tuple[int, int]]:
    """Count configured roles and managed members of the bound PD plan."""
    roles = getattr(model, "roles", None)
    if not roles:
        return {}

    # The controller records the effective plan in role_status, including
    # managed roles absent from the spec. Explicit targets take precedence
    # while status catches up with a resize.
    statuses = getattr(model, "role_status", None) or {}
    targets = {role.name: role.replicas or 0 for role in roles}
    for name in (RoleNameEnum.ROUTER.value, RoleNameEnum.KV_CONDUCTOR.value):
        if name not in targets and name in statuses:
            targets[name] = statuses[name].desired or 0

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
        self._port = cfg.metrics_port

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
            await asyncio.sleep(3)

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

        cache_service_names = {
            service.id: service.name
            for service in await CacheService.all_by_fields(
                session,
                fields={},
                extra_conditions=[CacheService.deleted_at.is_(None)],
            )
        }

        # cluster metrics
        cluster_id_to_name = {}
        model_id_to_name = {}
        model_id_to_cluster_id = {}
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

        workers_by_cluster: Optional[Dict[int, List]] = None
        if use_scalar_workers:
            workers_by_cluster = {}
            worker_rows = (
                await session.exec(
                    select(
                        Worker.id,
                        Worker.cluster_id,
                        Worker.name,
                        Worker.state,
                        Worker.labels,
                    )
                )
            ).all()
            for wid, cid, wname, wstate, wlabels in worker_rows:
                workers_by_cluster.setdefault(cid, []).append(
                    SimpleNamespace(
                        id=wid,
                        cluster_id=cid,
                        name=wname,
                        state=wstate,
                        labels=wlabels,
                    )
                )

        for cluster in clusters:
            cluster_id_to_name[str(cluster.id)] = cluster.name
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
            workers = (
                workers_by_cluster.get(cluster.id, [])
                if workers_by_cluster is not None
                else cluster.cluster_workers
            )
            workers_by_id = {worker.id: worker for worker in workers}
            for worker in workers:
                worker_label_values = cluster_label_values + [
                    str(worker.id),
                    worker.name,
                    worker.state,
                ]

                worker_dynamic_label_keys = []
                worker_info_metric_values = {
                    "cluster_id": str(cluster.id),
                    "cluster_name": cluster.name,
                    "worker_id": str(worker.id),
                    "worker_name": worker.name,
                }
                for k, v in (worker.labels or {}).items():
                    if not _label_name_re.match(k):
                        continue
                    worker_dynamic_label_keys.append(k)
                    worker_info_metric_values[k] = v

                worker_info.add_metric(
                    worker_labels + worker_dynamic_label_keys,
                    worker_info_metric_values,
                )

                worker_status.add_metric(
                    worker_label_values,
                    1,
                )

            # model metrics
            models = cluster.cluster_models
            for model in models:
                model_id_to_name[str(model.id)] = model.name
                model_id_to_cluster_id[str(model.id)] = str(cluster.id)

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
                        workers_by_id,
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
                labels["worker_name"] = worker.name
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
                labels["placement_worker_name"] = worker.name
            if placement.node_rank is not None:
                labels["node_rank"] = str(placement.node_rank)
            placement_info.add_sample(placement_info.name + "_info", labels, 1)

    async def start(self):
        try:
            REGISTRY.register(self)
            REGISTRY.register(BusMetricsCollector())

            # Start FastAPI server
            app = FastAPI(
                title="GPUStack Metrics Exporter", response_model_exclude_unset=True
            )

            @app.get("/metrics")
            def metrics():
                data = generate_latest(REGISTRY)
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
                ).join(Cluster, Worker.cluster_id == Cluster.id)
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
        provider_path = _normalize_metrics_path(metrics.path)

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
                provider_path,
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
    provider_path: str,
    cluster_names: dict,
) -> List[dict]:
    """One target group per running instance with an allocated metrics
    port, each paired with the name of the port its component serves the
    exposition on. Each group carries worker_name and
    cache_service_instance_id labels so per-instance series stay
    distinguishable."""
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
        address = worker.advertise_address if not is_proxy else worker.ip
        if not address:
            continue
        labels = _cache_service_labels(service, cluster_names)
        labels["worker_name"] = worker.name
        labels["cache_service_instance_id"] = str(instance.id)
        if provider_path != DEFAULT_METRICS_PATH:
            labels["__metrics_path__"] = provider_path
        groups.append(
            {
                "labels": labels,
                "targets": [f"{address}:{metrics_port}"],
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
