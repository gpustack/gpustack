import asyncio
from functools import partial
import gc
from multiprocessing import Process
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import importlib.util
import aiohttp

import uvicorn
from fastapi import FastAPI
import logging
import secrets
import tenacity
from typing import Any, Awaitable, Callable, Optional
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.gpu_instances import sync_builtin_templates_to_db
from gpustack.schemas.request_priority_classes import (
    default_request_priority_class,
    sync_builtin_request_priority_classes,
)
from gpustack.logging import setup_logging, uvicorn_log_config
from gpustack.schemas.users import (
    User,
    get_default_cluster_principal,
    default_cluster_principal_name,
)
from gpustack.schemas.principals import (
    Principal,
    PrincipalType,
    init_authenticated_principal_id,
    init_platform_principal_id,
    platform_principal_id,
)
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.workers import Worker
from gpustack.schemas.clusters import (
    Cluster,
    ClusterProvider,
    ClusterStateEnum,
    K8sOptions,
    build_data_dir_mount,
)
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget
from gpustack.schemas.model_provider import ModelProvider
from gpustack.security import (
    generate_access_key,
    generate_secret_key,
    generate_secure_password,
    get_secret_hash,
    migrated_token_key_pair,
    new_secret_key_digest,
    API_KEY_PREFIX,
)
from gpustack.server.app import create_app
from gpustack.extension import plugin_needs_instantiation
from gpustack.server.passwords import set_password
from gpustack.server.services import provision_bootstrap_admin_orgs
from gpustack.config.config import Config, set_global_config
from gpustack.schemas.config import GatewayModeEnum
from gpustack.config import registration
from gpustack.server.pd.mode_catalog import load_pd_modes
from gpustack.utils.observation import mark_observation_start
from gpustack.server.controllers import (
    CacheServiceController,
    ModelController,
    ModelFileController,
    ModelInstanceController,
    WorkerController,
    ClusterController,
    WorkerPoolController,
    InferenceBackendController,
    RunnerSourceController,
    RouterSourceController,
    CacheProviderSourceController,
    CatalogSourceController,
    ModelRouteController,
    ModelRouteTargetController,
    ModelProviderController,
)
from gpustack.gpu_instances.controllers import (
    GPUInstanceController,
    GPUInstancePersistentVolumeController,
    GPUInstancePersistentVolumeTypeController,
    GPUInstanceTypeController,
)
from gpustack.schemas.catalog_source import normalize_catalog_yaml
from gpustack.server.catalog import read_builtin_catalog_text
from gpustack.server.db import async_session
from gpustack.server.gateway_auth_reconciler import GatewayAuthReconciler
from gpustack.server.video_model_categories import VideoCategoryReconciler
from gpustack.server.lora_model_routes import (
    lora_route_savepoint,
    reconcile_lora_model_routes,
)
from gpustack.utils.lora_model_source import normalized_lora_list
from gpustack.utils.file import write_credential_file
from gpustack.server.init_db import init_db, get_query_count
from gpustack.scheduler.policy import SchedulingPolicy
from gpustack.scheduler.scheduler import Scheduler
from gpustack.server.settings.container_registry import (
    container_registry,
    effective_registry,
)
from gpustack.server.settings.external_url import resolve_server_address
from gpustack.server.settings.server_logging import server_logging
from gpustack.server.settings.service import suspend_deployment_settings
from gpustack.server.settings.storage import initialize_settings_key
from gpustack.server.system_load import SystemLoadCollector
from gpustack.server.sources.probe import SourceRefresher
from gpustack.server.update_check import UpdateChecker
from gpustack.server.worker_status_buffer import flush_worker_status_to_db
from gpustack.server.metrics_collector import (
    close_gateway_metrics,
    drain_gateway_metrics_flusher,
    flush_gateway_metrics,
    flush_gateway_metrics_to_db,
)
from gpustack.server.usage_details_archiver import UsageDetailsArchiver
from gpustack.server.video_usage_reconciler import VideoUsageReconciler
from gpustack.server.resource_event_logger import ResourceEventLogger
from gpustack.server.resource_usage_collector import ResourceUsageCollector
from gpustack.server.storage_usage_collector import StorageUsageCollector
from gpustack import envs
from gpustack.server.usage_archiver import TableArchiver
from gpustack.schemas.metered_usage import MeteredUsage, MeteredUsageArchive
from gpustack.schemas.resource_events import ResourceEvent, ResourceEventArchive
from gpustack.server.worker_instance_cleaner import WorkerInstanceCleaner
from gpustack.server.revoked_session_cleaner import RevokedSessionCleaner
from gpustack.server.worker_syncer import WorkerSyncer
from gpustack.server.scaling_scheduler import ScalingScheduler
from gpustack.utils.platform import is_inside_kubernetes
from gpustack.utils.process import (
    add_signal_handlers_in_loop,
    create_managed_uvicorn_server,
)
from gpustack.utils.task import run_supervised
from gpustack.config.registration import write_registration_token
from gpustack.exporter.exporter import MetricExporter
from gpustack.gateway.utils import (
    model_ingress_prefix,
    model_route_ingress_prefix,
    model_route_ingress_name,
    fallback_ingress_name,
    route_rule_ingress_names,
    cleanup_ingresses,
    cleanup_model_mapper,
    cleanup_orphaned_fallback_filters,
    cleanup_ai_proxy_config,
    cleanup_generic_proxy_router,
    cleanup_mcpbridge_registry,
    authorize_proxy_request_target,
    keep_upstream_names_tidy,
    resolve_instance_address_from_model_header,
)
from gpustack.gateway import (
    get_async_k8s_config,
    get_gpustack_higress_registry,
    initialize_gateway,
)
from gpustack.gateway.plugin_refresh import refresh_http_wasm_plugins
from gpustack.gateway.plugins import verify_published_plugin_modules
from gpustack.envs import (
    GATEWAY_PORT_CHECK_INTERVAL,
    GATEWAY_PORT_CHECK_RETRY_COUNT,
    DEFAULT_CLUSTER_KUBERNETES,
)
from gpustack.server.coordinator import leadership
from gpustack.server.coordinator import LocalCoordinator
from gpustack.server.replicas.engine_sleep import driver as engine_sleep_driver
from gpustack.server.coordinator.cache import preload_cache
from gpustack.server.coordinator.models import (
    external_topics,
    get_model_for_topic,
    register_topic,
)
from gpustack.server import bus
from gpustack.server import cache as cache_module
from alembic import command
from alembic.config import Config as AlembicConfig

from gpustack.websocket_proxy.proxy_server import HTTPSProxyServer, StallPolicy
from gpustack.utils.stall import stall_error_json, stall_error_sse
from gpustack.api.auth import (
    resolve_proxy_request_auth,
)

from gpustack.gpu_instances import gateway_client
from gpustack.gpu_instances.gateway import OperatorSubscriptionReconciler
from gpustack.gpu_instances.settings import OperatorSettingsReconciler

logger = logging.getLogger(__name__)


class _ExternalSubprocess:
    """Adapter that exposes a ``subprocess.Popen`` as a ``multiprocessing.Process``-like
    handle, so it can live alongside the worker process in ``_sub_processes`` and be
    driven by ``_start_sub_processes`` / ``_monitor_sub_processes``.

    Stdout and stderr are captured and pumped line-by-line into the server logger
    by background daemon threads, so the operator's output shows up in the same
    place as the rest of the server log.
    """

    def __init__(self, args, name="", log=None, on_exit=None):
        self._args = args
        self.name = name or args[0]
        self._popen = None
        self._logger = log or logger
        self._log_threads = []
        self._on_exit = on_exit
        self._exit_callback_invoked = False
        self._exit_lock = threading.Lock()

    def start(self):
        self._popen = subprocess.Popen(
            self._args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._spawn_log_pump(self._popen.stdout, logging.INFO)
        self._spawn_log_pump(self._popen.stderr, logging.INFO)
        if self._on_exit is not None:
            self._spawn_exit_watcher()

    def stop(self):
        if self._popen:
            self._popen.terminate()
            try:
                self._popen.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._popen.kill()

    def _spawn_exit_watcher(self):
        def watch():
            try:
                self._popen.wait()
            finally:
                self._invoke_on_exit()

        t = threading.Thread(
            target=watch,
            name=f"{self.name}-exit-watcher",
            daemon=True,
        )
        t.start()

    def _invoke_on_exit(self):
        with self._exit_lock:
            if self._exit_callback_invoked:
                return
            self._exit_callback_invoked = True
        try:
            self._on_exit()
        except Exception:
            self._logger.exception("[%s] on_exit callback failed", self.name)

    def _spawn_log_pump(self, stream, level):
        def pump():
            try:
                for line in iter(stream.readline, ""):
                    line = line.rstrip()
                    if line:
                        self._logger.log(level, "[%s] %s", self.name, line)
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        t = threading.Thread(
            target=pump,
            name=f"{self.name}-log-{'out' if level == logging.INFO else 'err'}",
            daemon=True,
        )
        t.start()
        self._log_threads.append(t)

    def is_alive(self) -> bool:
        if self._popen is None:
            return False
        return self._popen.poll() is None

    @property
    def exitcode(self):
        if self._popen is None:
            return None
        return self._popen.returncode


# Bounded graceful shutdown timings for the API Server process. Together with
# the 2.0s DB flush budget inside lifespan, the drain fits inside gpustack-stop's
# bounded wait before bundled PostgreSQL stops. Handing back the requests that wait
# for a replica takes its time from what requests in flight have.
_UVICORN_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 2
_UVICORN_SHUTDOWN_WAIT_MARGIN_SECONDS = 2.5
_SERVER_GATEWAY_METRICS_SHUTDOWN_BUDGET_SECONDS = 2.0
_SERVER_TASK_CANCEL_TIMEOUT_SECONDS = 1.0


def _server_pid_file() -> Path:
    run_dir = os.getenv("GPUSTACK_RUN_DIR", "/run/gpustack")
    return Path(run_dir) / "server.pid"


class Server:
    def __init__(self, config: Config, worker_process: Process):
        self._config: Config = config
        self._before_healthy_sub_processes = []
        self._after_healthy_sub_processes = []
        self._async_tasks = []
        self._worker_process = worker_process
        # Coordination components
        self._coordinator = None
        self._leader_election_task = None
        self._leader_ai_proxy_cleanup_task = None
        self._leader_upstream_names_task = None
        self._benchmark_monitoring_archiver_task = None
        self._gateway_metrics_stop: Optional[asyncio.Event] = None
        self._gateway_metrics_flusher_task: Optional[asyncio.Task] = None
        self._gateway_metrics_drain_task: Optional[asyncio.Task] = None
        self._gateway_metrics_deadline = 0.0
        self._uvicorn_server: Optional[uvicorn.Server] = None
        self._uvicorn_serve_task: Optional[asyncio.Task] = None
        self._pid_file: Optional[Path] = None
        self._gateway_plugin_refresh_task: Optional[asyncio.Task] = None

    @property
    def all_processes(self):
        return self._before_healthy_sub_processes + self._after_healthy_sub_processes

    def _create_async_task(self, coro):
        task = asyncio.create_task(coro)
        self._async_tasks.append(task)
        return task

    def _create_supervised_task(
        self, name: str, factory: Callable[[], Awaitable[Any]]
    ) -> asyncio.Task:
        """Start a background loop that is restarted whenever it raises.

        Reconcilers, collectors and flushers go through here: a transient
        error, such as a database blip during a subscription's initial read,
        must neither take the whole server down through the ``gather`` in
        ``start`` nor leave the loop dead while the server keeps serving.
        Listeners whose failure should stop the server use
        ``_create_async_task`` instead.
        """
        return self._create_async_task(run_supervised(name, factory))

    @property
    def config(self):
        return self._config

    async def start(self):
        logger.info("Starting GPUStack server.")
        # Heartbeat-age checks floor at this instant, so the time this process
        # was not running never counts as worker downtime.
        mark_observation_start()

        if self._config.external_auth_insecure_skip_tls_verify:
            logger.warning(
                "external_auth_insecure_skip_tls_verify is enabled: TLS "
                "verification is DISABLED for the external-auth IdP handshake."
            )

        add_signal_handlers_in_loop(
            on_shutdown=self._graceful_shutdown,
            graceful_exit=True,
            gather_timeout=_SERVER_TASK_CANCEL_TIMEOUT_SECONDS,
        )
        self._write_server_pid_file()
        try:
            self._run_migrations()
            await self._prepare_data()

            # Gateway setup owns its own event loop. Resolve its hostname before
            # publishing ingress rules or building the API's trusted host list.
            await asyncio.to_thread(initialize_gateway, self._config)
            await self._cleanup_orphaned_gateway_data()
            async with container_registry(self._config), server_logging(self._config):
                await self._serve()
        finally:
            self._remove_server_pid_file()

    async def _serve(self) -> None:
        # Migrations and data preparation can take longer than the heartbeat
        # grace on a large database. Refresh the window once they are done so a
        # standby node, which never runs the leader tasks below, still gets the
        # full grace period before stored heartbeats count as silence.
        mark_observation_start()

        self._validate_configured_model_catalog()
        # Validate the PD-mode catalog here rather than on first lookup: a
        # mode name or engine set that disagrees with the schema would
        # otherwise surface as a table miss at deploy time, injecting
        # nothing and coming up looking healthy.
        load_pd_modes()

        # it's safe to determine server_role after migration
        if self._config.server_role() == Config.ServerRole.BOTH:
            self._after_healthy_sub_processes.append(self._worker_process)

        self._enqueue_operator_process()

        # Create FastAPI app. Plugin ``__init__(app, cfg)`` runs here and
        # may attach a distributed-mode coordinator to the plugin instance.
        app = create_app(self._config)
        app.state.drain_gateway_metrics = self._drain_gateway_metrics
        self._app = app

        # Initialize coordinator from plugin instances (LocalCoordinator if
        # none supplied). Must run before the event bus goes online so any
        # early publishes are routed correctly.
        await self._init_coordinator(app)

        # Preload change-detection cache after the coordinator is up.
        # Required in distributed mode so the first cross-instance event
        # on each topic carries accurate ``changed_fields``.
        await self._preload_change_detector_cache()

        self._start_sub_processes()

        # Start Leader-Only tasks (includes scheduler and controllers)
        # In single-node mode, they start immediately.
        # In distributed mode, they start only when this node becomes leader.
        await self._start_leader_only_tasks()

        # These tasks can run on all instances
        self._start_benchmark_monitoring_archiver()
        self._start_worker_status_flusher()
        self._start_gateway_metrics_flusher()
        self._start_metrics_exporter()
        self._start_query_count_logger()
        self._start_default_registry_checker()
        self._start_proxy_servers(app)
        self._start_extension_plugins(app)
        self._start_gpustack_operator_subscription()

        serving_host = (
            "127.0.0.1"
            if self._config.gateway_mode == GatewayModeEnum.embedded
            else "0.0.0.0"
        )

        config = uvicorn.Config(
            app,
            host=serving_host,
            port=self._config.get_api_port(),
            access_log=False,
            log_level="error",
            log_config=uvicorn_log_config(),
            backlog=envs.SERVER_UVICORN_BACKLOG,
            timeout_graceful_shutdown=_UVICORN_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
        )

        setup_logging()
        logger.info(f"Gateway mode: {self._config.gateway_mode.value}.")
        serving_api_message = f"Serving GPUStack API on {config.host}:{config.port}."
        if self._config.gateway_mode == GatewayModeEnum.embedded:
            logger.debug(serving_api_message)
            logger.info(
                f"GPUStack Server will serve on 0.0.0.0:{self._config.get_gateway_port()}."
            )
            if self._config.get_tls_secret_name() is not None:
                logger.info(
                    f"GPUStack Server will serve TLS on 0.0.0.0:{self._config.tls_port}."
                )
        else:
            logger.info(serving_api_message)

        # Freeze permanent startup objects (modules, schemas, SQLAlchemy
        # mappers, Pydantic adapters) out of cyclic Gen-2 GC traversal and
        # widen GC thresholds so large-fleet servers avoid multi-second
        # stop-the-world Gen-2 pauses while refcounting and Gen-0/Gen-1
        # continue reclaiming short-lived objects immediately.
        prev_gc_threshold = gc.get_threshold()
        gc_tuned = prev_gc_threshold == (700, 10, 10)
        if gc_tuned:
            gc.collect()
            gc.freeze()
            gc.set_threshold(50000, 25, 150)
        try:
            server = create_managed_uvicorn_server(config)
            self._uvicorn_server = server
            # Tells whoever holds requests that the Server is about to stop.
            app.state.http_server = server
            self._uvicorn_serve_task = self._create_async_task(server.serve())
            self._create_async_task(self._check_gateway_startup(server))
            # Kept outside ``_async_tasks`` so cancelling it at the start of
            # ``_graceful_shutdown`` does not abort ``asyncio.gather`` before
            # waiting requests are handed back and buffered usage is flushed.
            self._gateway_plugin_refresh_task = asyncio.create_task(
                self._refresh_gateway_plugins(server)
            )

            await asyncio.gather(*self._async_tasks)
        finally:
            if gc_tuned:
                gc.unfreeze()
                gc.set_threshold(*prev_gc_threshold)
            await self._cancel_gateway_plugin_refresh()
            await engine_sleep_driver.close()

    async def _cancel_gateway_plugin_refresh(self):
        task = self._gateway_plugin_refresh_task
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _check_gateway_startup(self, server: uvicorn.Server):
        """Confirm the gateway can load its modules and did come up.

        Reports, never raises: this runs alongside a server that is already
        serving and must not be the reason one fails to start. What it finds
        is a gateway problem, and the log is the only place it surfaces --
        Envoy failing this way is silent.
        """
        if self._config.gateway_mode == GatewayModeEnum.disabled:
            return
        try:
            # ``server.started`` flips once uvicorn is accepting, which is
            # when a module served by this process becomes fetchable. It never
            # flips if the bind fails, so give the loop its own way out rather
            # than leaving it to the cancellation that follows.
            while not server.started:
                if server.should_exit:
                    return
                await asyncio.sleep(0.05)
            await verify_published_plugin_modules(self._config)
            await self._wait_for_gateway_ready()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"Gateway startup check failed to complete: {e}")

    async def _refresh_gateway_plugins(self, server: uvicorn.Server):
        """Background refresh for HTTP-fetched WasmPlugins after startup.

        Waits until the local HTTP server is accepting requests, then verifies
        that bundled HTTP plugin URLs return the expected digest consecutively
        before stamping ``spec.sha256`` onto managed WasmPlugin CRs. Never
        blocks or fails server startup, and stops cleanly on shutdown.
        """
        if self._config.gateway_mode not in (
            GatewayModeEnum.external,
            GatewayModeEnum.incluster,
        ):
            return
        try:
            while not server.started:
                if server.should_exit:
                    return
                await asyncio.sleep(0.05)
            await refresh_http_wasm_plugins(self._config)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"Background gateway plugin refresh failed: {e}")

    def _start_default_registry_checker(self):
        registration.determine_default_registry(effective_registry(self._config))

    def _run_migrations(self):
        logger.info("Running database migration.")

        spec = importlib.util.find_spec("gpustack")
        if spec is None:
            raise ImportError("The 'gpustack' package is not found.")

        pkg_path = spec.submodule_search_locations[0]
        alembic_cfg = AlembicConfig()
        alembic_cfg.set_main_option(
            "script_location", os.path.join(pkg_path, "migrations")
        )

        db_url = self._config.get_database_url()
        # Use the pymysql driver to execute migrations to avoid compatibility issues between asynchronous drivers and Alembic.
        if db_url.startswith("mysql://"):
            db_url = re.sub(r'^mysql://', 'mysql+pymysql://', db_url)
        db_url_escaped = db_url.replace("%", "%%")
        alembic_cfg.set_main_option("sqlalchemy.url", db_url_escaped)
        try:
            command.upgrade(alembic_cfg, "head")
        except Exception as e:
            raise RuntimeError(f"Database migration failed: {e}") from e
        logger.info("Database migration completed.")

    async def _prepare_data(self):
        self._setup_data_dir(self._config.data_dir)

        await init_db(self._config.get_database_url())

        async with async_session() as session:
            await self._init_data(session)
            await initialize_settings_key(session, self._config)
            # Removing a deployment override must not reactivate a former IdP
            # or export destination without administrator review.
            await suspend_deployment_settings(session, self._config)
            resolved = await resolve_server_address(session, self._config)
            if resolved is not self._config:
                self._config = set_global_config(resolved)

        logger.debug("Data initialization completed.")

    def _validate_configured_model_catalog(self):
        """Reject a ``--model-catalog-file`` this server cannot read or parse.

        The leader seeds the catalog source from it, but a controller task that
        raises is retried without taking the server down — a typo'd path would
        surface as an empty Model Catalog and ERROR lines. Read here, where a
        start-up failure still stops the process. Only an explicit file is fatal.
        """
        if not self._config.model_catalog_file:
            return
        try:
            normalize_catalog_yaml(
                read_builtin_catalog_text(self._config.model_catalog_file)
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load the configured model catalog "
                f"{self._config.model_catalog_file}: {e}"
            ) from e

    def _start_scheduler(self):
        """Start the scheduler and return the task."""
        scheduler = Scheduler(self._config, policy=self._scheduling_policy())
        task = self._create_supervised_task("Scheduler", scheduler.start)
        logger.debug("Scheduler started.")
        return task

    def _scheduling_policy(self) -> Optional[SchedulingPolicy]:
        """The policy a plugin offers, if any.

        A plugin that fails to build one ends the process like a failing leader
        task: scheduling without it would hand out what it withholds.
        """
        for name, ctx in getattr(self._app.state, "plugin_contexts", {}).items():
            if ctx.plugin_cls is None or plugin_needs_instantiation(ctx.plugin_cls):
                continue
            try:
                policy = ctx.plugin_cls.scheduling_policy(ctx)
            except Exception:
                logger.critical(
                    "Failed to build the scheduling policy of plugin %s, exiting "
                    "for restart",
                    name,
                    exc_info=True,
                )
                os._exit(1)
            if policy is not None:
                return policy
        return None

    def _start_controllers(self):
        """Start all controllers and return the list of tasks."""
        cache_provider_source_controller = CacheProviderSourceController()
        controllers = [
            ModelProviderController(self._config),
            ModelRouteTargetController(self._config),
            ModelRouteController(self._config),
            ModelController(self._config),
            ModelInstanceController(self._config),
            WorkerController(self._config),
            ModelFileController(),
            ClusterController(self._config),
            WorkerPoolController(),
            InferenceBackendController(),
            CatalogSourceController(self._config),
            cache_provider_source_controller,
            # The cache-provider catalog reads the materialized runner
            # overrides, so it is rebuilt once they are written rather than
            # when the source they come from changes: both controllers see
            # that event, and nothing orders two subscribers.
            RunnerSourceController(
                on_materialized=cache_provider_source_controller.rebuild
            ),
            RouterSourceController(),
            GPUInstanceController(self._config),
            GPUInstancePersistentVolumeController(self._config),
            GPUInstancePersistentVolumeTypeController(self._config),
            GPUInstanceTypeController(self._config),
            # Publishes the key tables the gateway authenticates against. Runs
            # regardless of proxy mode, but no-ops when the gateway is disabled.
            GatewayAuthReconciler(self._config),
            CacheServiceController(self._config),
            VideoCategoryReconciler(),
        ]
        tasks = [
            self._create_supervised_task(type(controller).__name__, controller.start)
            for controller in controllers
        ]

        logger.debug("Controllers started.")
        return tasks

    def _start_system_load_collector(self):
        collector = SystemLoadCollector()
        self._create_supervised_task("SystemLoadCollector", collector.start)

        logger.debug("System load collector started.")

    def _start_worker_syncer(self, app: FastAPI):
        worker_syncer = WorkerSyncer(
            lambda: getattr(app.state, "worker_http_client", None)
            or getattr(app.state, "http_client", None),
            lambda: getattr(app.state, "worker_http_client_no_proxy", None)
            or getattr(app.state, "http_client_no_proxy", None),
        )
        self._create_supervised_task("WorkerSyncer", worker_syncer.start)

        logger.debug("Worker syncer started.")

    def _start_worker_status_flusher(self):
        self._create_supervised_task(
            "flush_worker_status_to_db", flush_worker_status_to_db
        )

        logger.debug("Worker status flusher started.")

    def _start_gpustack_operator_subscription(self):
        """Keep the in-process gpustack-operator gateway in sync with Cluster events.

        Runs on every server instance — each server spawns its own
        ``gpustack-operator`` subprocess and must feed it the current cluster
        set, so this cannot be a leader-only task.
        """
        if shutil.which("gpustack-operator") is None:
            return
        reconciler = OperatorSubscriptionReconciler()
        self._create_supervised_task("OperatorSubscriptionReconciler", reconciler.start)

        logger.debug("GPUStack operator subscription started.")

    def _start_gpustack_operator_settings(self):
        """Converge the operator settings each GPU Service cluster is configured
        with onto the cluster itself.

        Leader-only, unlike the subscription above: that one feeds this server's
        own operator subprocess, while this one writes into the cluster, and one
        writer is enough.
        """
        reconciler = OperatorSettingsReconciler(self._config)
        self._create_supervised_task("OperatorSettingsReconciler", reconciler.start)

        logger.debug("GPUStack operator settings reconciler started.")

    def _start_gateway_metrics_flusher(self):
        # Always start — both the gateway report endpoint and the in-process
        # ModelUsageMiddleware feed the same buffer, so the flusher must run
        # even when the external gateway is disabled.
        self._gateway_metrics_stop = asyncio.Event()
        self._gateway_metrics_drain_task = None
        self._gateway_metrics_flusher_task = self._create_supervised_task(
            "flush_gateway_metrics_to_db",
            partial(flush_gateway_metrics_to_db, self._gateway_metrics_stop),
        )

        logger.debug("Gateway metrics flusher started.")

    def _write_server_pid_file(self) -> None:
        pid_file = _server_pid_file()
        try:
            pid_file.parent.mkdir(parents=True, exist_ok=True)
            pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
            self._pid_file = pid_file
        except OSError as e:
            logger.debug("Skipping server PID file write at %s: %s", pid_file, e)

    def _remove_server_pid_file(self) -> None:
        if self._pid_file is None:
            return
        try:
            self._pid_file.unlink(missing_ok=True)
        except OSError:
            pass
        self._pid_file = None

    async def _graceful_shutdown(self) -> None:
        """Hand back waiting requests, end the others, then flush usage."""
        loop = asyncio.get_running_loop()
        requests_end = loop.time() + _UVICORN_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS
        # Written now, so that only the reports of this step are left for its end,
        # and a slow database has more time for the others.
        self._create_async_task(flush_gateway_metrics())
        try:
            await self._cancel_gateway_plugin_refresh()
            if (
                self._uvicorn_server is not None
                and self._uvicorn_serve_task is not None
                and not self._uvicorn_serve_task.done()
            ):
                self._stop_accepting_requests(requests_end)
                wait_timeout = (
                    max(requests_end - loop.time(), 0)
                    + _UVICORN_SHUTDOWN_WAIT_MARGIN_SECONDS
                )
                try:
                    await asyncio.wait_for(
                        asyncio.shield(self._uvicorn_serve_task),
                        timeout=wait_timeout,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "Timed out after %.1fs waiting for API server requests "
                        "to drain during shutdown.",
                        wait_timeout,
                    )
                except Exception:
                    logger.exception("API server exited with error during shutdown")
            await self._drain_gateway_metrics()
            # A request that was cancelled at the end of its time may have reported
            # its usage after the drain. Without time left nothing is written: what
            # the drain had to give up may have reached the database.
            await close_gateway_metrics(self._gateway_metrics_deadline - loop.time())
        finally:
            self._remove_server_pid_file()

    def _stop_accepting_requests(self, until: float) -> None:
        """Close the port, and leave the requests in flight the rest of the time."""
        server = self._uvicorn_server
        if server.should_exit:
            return
        server.config.timeout_graceful_shutdown = max(
            until - asyncio.get_running_loop().time(), 0
        )
        server.should_exit = True

    async def _drain_gateway_metrics(self) -> None:
        """Stop the periodic metrics flusher once and drain buffered rows."""
        if self._gateway_metrics_drain_task is None:
            self._gateway_metrics_deadline = (
                asyncio.get_running_loop().time()
                + _SERVER_GATEWAY_METRICS_SHUTDOWN_BUDGET_SECONDS
            )
            self._gateway_metrics_drain_task = asyncio.create_task(
                drain_gateway_metrics_flusher(
                    self._gateway_metrics_stop,
                    self._gateway_metrics_flusher_task,
                    budget_seconds=_SERVER_GATEWAY_METRICS_SHUTDOWN_BUDGET_SECONDS,
                )
            )
        await asyncio.shield(self._gateway_metrics_drain_task)

    def _start_worker_instance_cleaner(self):
        worker_instance_cleaner = WorkerInstanceCleaner()
        self._create_supervised_task(
            "WorkerInstanceCleaner", worker_instance_cleaner.start
        )

        logger.debug("Worker instance cleaner started.")

    def _start_revoked_session_cleaner(self):
        revoked_session_cleaner = RevokedSessionCleaner()
        self._create_supervised_task(
            "RevokedSessionCleaner", revoked_session_cleaner.start
        )

        logger.debug("Revoked session cleaner started.")

    def _start_scaling_scheduler(self):
        scaling_scheduler = ScalingScheduler()
        self._create_supervised_task("ScalingScheduler", scaling_scheduler.start)

        logger.debug("Scaling scheduler started.")

    def _start_usage_details_archiver(self):
        # Construction can fail on schema drift between hot/archive tables or
        # an invalid cron expression. Surface that loudly and skip launching
        # the loop so the rest of the leader tasks (and the leader-election
        # retry) aren't taken down with it. Without the archiver the
        # model_usage_details hot table will grow unbounded — operators must
        # see this in logs rather than have it buried as "Leader election
        # error" by the outer election handler.
        try:
            archiver = UsageDetailsArchiver()
        except Exception:
            logger.critical(
                "Usage details archiver failed to initialize — archival is "
                "DISABLED. The model_usage_details hot table will grow "
                "unbounded until this is resolved.",
                exc_info=True,
            )
            return
        self._create_supervised_task("UsageDetailsArchiver", archiver.start)

        logger.debug("Usage details archiver started.")

    def _start_video_usage_reconciler(self, app: FastAPI):
        reconciler = VideoUsageReconciler(
            get_proxy_client=lambda: getattr(app.state, "worker_http_client", None)
            or getattr(app.state, "http_client", None),
            get_no_proxy_client=lambda: getattr(
                app.state, "worker_http_client_no_proxy", None
            )
            or getattr(app.state, "http_client_no_proxy", None),
        )
        self._create_supervised_task("VideoUsageReconciler", reconciler.start)

        logger.debug("Video usage reconciler started.")

    def _start_resource_usage(self):
        """Start the resource-metering pipeline: event logger → collectors →
        events archiver. Leader-only — the logger writes one resource_events row
        per lifecycle transition, so concurrent loggers would double-write.

        The events archiver construction can fail on schema drift / bad cron;
        surface that and skip just the archiver, keeping the logger + collectors
        (and the rest of the leader tasks) running.
        """
        # The logger's two subscriptions are supervised apart, so one that fails
        # is restarted alone and never cancels the other, which would drop the
        # events still queued for it.
        event_logger = ResourceEventLogger()
        self._create_supervised_task(
            "ResourceEventLogger(instances)", event_logger.start_instances
        )
        self._create_supervised_task(
            "ResourceEventLogger(volumes)", event_logger.start_volumes
        )
        for collector in (ResourceUsageCollector(), StorageUsageCollector()):
            self._create_supervised_task(type(collector).__name__, collector.start)

        # Hot/cold archivers for metered_usage + resource_events. Construction can
        # fail on schema drift / bad cron; surface that and skip just the failed
        # archiver, keeping the logger + collectors (and other leader tasks).
        for archiver_factory, name in (
            (
                lambda: TableArchiver(
                    MeteredUsage,
                    MeteredUsageArchive,
                    anchor_col="bucket_start",
                    retention_months=envs.METERED_USAGE_RETENTION_MONTHS,
                    cron=envs.METERED_USAGE_ARCHIVE_CRON,
                    batch_size=envs.METERED_USAGE_ARCHIVE_BATCH_SIZE,
                    label="metered_usage",
                ),
                "metered_usage",
            ),
            (
                lambda: TableArchiver(
                    ResourceEvent,
                    ResourceEventArchive,
                    anchor_col="occurred_at",
                    retention_months=envs.USAGE_EVENTS_RETENTION_MONTHS,
                    cron=envs.USAGE_EVENTS_ARCHIVE_CRON,
                    batch_size=envs.USAGE_EVENTS_ARCHIVE_BATCH_SIZE,
                    label="resource_events",
                ),
                "resource_events",
            ),
        ):
            try:
                archiver = archiver_factory()
            except Exception:
                logger.critical(
                    "%s archiver failed to initialize — archival is DISABLED; "
                    "the hot table will grow unbounded until resolved.",
                    name,
                    exc_info=True,
                )
            else:
                self._create_supervised_task(f"TableArchiver({name})", archiver.start)

        logger.debug("Resource usage metering started.")

    def _start_update_checker(self):
        """Start update checker."""
        if self._config.disable_update_check:
            return
        update_checker = UpdateChecker(update_check_url=self._config.update_check_url)
        self._create_supervised_task("UpdateChecker", update_checker.start)
        logger.debug("Update checker started.")

    def _start_source_probe(self):
        """Start the source refresher (leader-only): each OFFICIAL slot tracks
        what the OTA server publishes, and opted-in user URL sources auto-refresh.
        Turning a kind off is per kind, on its OFFICIAL row's
        ``auto_update_hours``.
        """
        source_refresher = SourceRefresher(
            ota_server_url=self._config.ota_server_url,
        )
        # The status API and the manual trigger reach the refresher through app
        # state; its absence tells them this server isn't the one refreshing.
        self._app.state.source_probe = source_refresher
        self._create_supervised_task("SourceRefresher", source_refresher.start)
        logger.debug("Source refresher started.")

    async def _monitor_sub_processes(self):
        while self.all_processes:
            for process in self.all_processes[:]:
                if not process.is_alive():
                    if process.exitcode != 0:
                        raise RuntimeError(
                            f"Sub process {process.name} died with exit code {process.exitcode}"
                        )
                    if process in self._before_healthy_sub_processes:
                        self._before_healthy_sub_processes.remove(process)
                    elif process in self._after_healthy_sub_processes:
                        self._after_healthy_sub_processes.remove(process)
            await asyncio.sleep(5)

    def _enqueue_operator_process(self):
        """Queue the ``gpustack-operator wg`` subprocess for startup.

        Skipped silently when the binary is not on PATH so deployments without
        the operator addon installed don't fail.

        The worker gateway is bound to a process-private unix socket whose
        path is randomized for each server startup. This narrows the
        socket's discoverability so unrelated local processes cannot easily
        target it, and the path is handed to the in-process gateway client
        so other server code can reach the operator's ``/apis/*`` endpoints.
        """
        if shutil.which("gpustack-operator") is None:
            logger.debug("gpustack-operator binary not found on PATH, skipping start.")
            return

        socket_dir = tempfile.mkdtemp(prefix="gpustack-operator-")
        os.chmod(socket_dir, 0o700)

        socket_path = os.path.join(socket_dir, f"{secrets.token_hex(8)}.sock")
        gateway_client.set_gateway_unix_path(socket_path)

        args = [
            "gpustack-operator",
            "wg",
            "--worker-conn-gpustack-api-port",
            str(self._config.get_api_port()),
            "--bind-unix-path",
            socket_path,
        ]
        if self._config.debug:
            args.append("--v=4")

        def _cleanup_socket_dir():
            shutil.rmtree(socket_dir, ignore_errors=True)

        self._before_healthy_sub_processes.append(
            _ExternalSubprocess(
                args, name="gpustack-operator", on_exit=_cleanup_socket_dir
            )
        )

    def _start_sub_processes(self):
        # Start before-healthy subprocesses synchronously so they are guaranteed
        # to be spawned before any leader task (scheduler, controllers, ...) is
        # scheduled. Otherwise the coroutine would only be queued and would not
        # actually run until the first ``await`` in ``start()``, by which time
        # controllers have already been created.
        for process in self._before_healthy_sub_processes:
            process.start()

        async def wait_and_start_after_healthy():
            # Wait for the API to be healthy before starting the rest of the processes,
            # so that they can rely on the API being available when they start.
            api_url = f"http://127.0.0.1:{self._config.api_port}/healthz"
            async with aiohttp.ClientSession() as session:
                while True:
                    try:
                        await asyncio.sleep(2)
                        async with session.get(api_url) as response:
                            if response.status == 200:
                                break
                    except aiohttp.ClientError:
                        pass
                    except asyncio.CancelledError:
                        return

            # Start the rest of the processes after the API is ready.
            for process in self._after_healthy_sub_processes:
                process.start()

            await self._monitor_sub_processes()

        if len(self.all_processes) == 0:
            return

        self._create_async_task(wait_and_start_after_healthy())

    async def _wait_for_gateway_ready(self):
        """Wait for the gateway to actually be listening, and say so if it is not.

        Only ``embedded`` can be observed from here -- that is the one mode
        where Envoy shares this network namespace.

        Failure is reported, never raised: a gateway that never binds its port
        is a total outage, but killing the server on top of it removes the
        only process still able to explain why. Envoy gives no other signal --
        a listener stuck warming just never appears -- so without this the
        whole product is unreachable and nothing says so.
        """
        if self._config.gateway_mode != GatewayModeEnum.embedded:
            return
        # http port is always started
        ports = [self._config.port]
        if self._config.get_tls_secret_name() is not None:
            ports.append(self._config.tls_port)
        logger.info(f"Waiting for ports {ports} of GPUStack to be ready...")
        try:
            # wait for gateway ready for about 60s
            await self._check_ports_ready(*ports)
        except Exception as e:
            logger.error(
                "Gateway port(s) %s never became ready after %ss: %s. Inspect "
                "Envoy on the gateway: a listener reported in `warming_state` "
                "by `curl localhost:15000/config_dump?resource=dynamic_"
                "listeners` is waiting on a Wasm module it could not load.",
                ports,
                GATEWAY_PORT_CHECK_RETRY_COUNT * GATEWAY_PORT_CHECK_INTERVAL,
                e,
            )
            return
        logger.info("GPUStack Server is ready.")

    @tenacity.retry(
        stop=tenacity.stop_after_attempt(GATEWAY_PORT_CHECK_RETRY_COUNT),
        wait=tenacity.wait_fixed(GATEWAY_PORT_CHECK_INTERVAL),
        reraise=True,
        before_sleep=lambda retry_state: logger.debug(
            f"Waiting for ports {retry_state.args[1]} to be healthy (attempt {retry_state.attempt_number}) due to: {retry_state.outcome.exception()}"
        ),
    )
    async def _check_ports_ready(self, *ports: int):
        for port in ports:
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.close()
                await writer.wait_closed()
            except Exception:
                raise RuntimeError(f"Port {port} is not healthy or not listening")

    def _start_metrics_exporter(self):
        if self._config.disable_metrics:
            return

        exporter = MetricExporter(cfg=self._config)
        self._create_supervised_task(
            "MetricExporter.generate_metrics_cache", exporter.generate_metrics_cache
        )
        self._create_async_task(exporter.start())

    def _start_query_count_logger(self):
        """Start a background task to log query count periodically."""

        async def log_query_count():
            while True:
                await asyncio.sleep(60)  # Log every minute
                count = get_query_count()
                logger.debug(f"[DB QUERY COUNT] Total queries since startup: {count}")

        self._create_supervised_task("log_query_count", log_query_count)

    @staticmethod
    def _setup_data_dir(data_dir: str):
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)

    async def _init_data(self, session: AsyncSession):
        # Resolve PLATFORM_PRINCIPAL_ID first: the identity-consolidation
        # migration renumbers the platform principal above
        # MAX(users.id), so every downstream init step that defaults to
        # ``platform_principal_id()`` needs the live value bound.
        await self._init_platform_principal_id(session)
        # ``system/authenticated`` is seeded lazily on first call —
        # bind it at startup so the resolver returns a real id before
        # the first request lands on ``_accessible_clusters``.
        await self._init_authenticated_principal_id(session)

        init_data_funcs = [
            # Before the bootstrap user, which is given the default class.
            sync_builtin_request_priority_classes,
            self._init_user,
            self._init_default_cluster,
            self._migrate_legacy_token,
            self._migrate_legacy_workers,
            self._ensure_registration_token,
            sync_builtin_templates_to_db,
            self._reconcile_lora_model_routes,
        ]
        for init_data_func in init_data_funcs:
            await init_data_func(session)

    async def _reconcile_lora_model_routes(self, session: AsyncSession):
        """Maintain adapter routes without publishing unrouted deployments."""
        all_models = await Model.all_by_fields(session, fields={"deleted_at": None})
        # The last adapter may have been removed while still mounted. Its
        # instance can stop before the controller starts listening.
        bindings = await session.exec(
            select(ModelRouteTarget.model_id)
            .join(ModelRoute, ModelRoute.id == ModelRouteTarget.route_id)
            .where(
                ModelRoute.deleted_at.is_(None),
                ModelRouteTarget.deleted_at.is_(None),
                ModelRouteTarget.model_id == ModelRoute.created_model_id,
                ModelRouteTarget.overridden_model_name.is_not(None),
            )
            .distinct()
        )
        bound_ids = set(bindings.all())
        models_with_lora = [
            m for m in all_models if m.id in bound_ids or normalized_lora_list(m)
        ]
        for model in models_with_lora:
            async with lora_route_savepoint(session, model.id):
                await reconcile_lora_model_routes(session, model)

        await session.commit()
        logger.info("Scanned %d deployments for LoRA routes", len(models_with_lora))

    async def _init_platform_principal_id(self, session: AsyncSession):
        await init_platform_principal_id(session)

    async def _init_authenticated_principal_id(self, session: AsyncSession):
        await init_authenticated_principal_id(session)

    async def _init_user(self, session: AsyncSession):
        # Skip bootstrap when any non-system admin already exists, so that
        # renaming the default "admin" account does not cause a duplicate
        # admin to be regenerated on master restart.
        existing_admin = await User.first_by_fields(
            session=session,
            fields={
                "is_admin": True,
                "kind": PrincipalType.USER,
                "is_active": True,
            },
        )
        if existing_admin:
            return

        # A machine-generated bootstrap password forces a first-login change
        # and surfaces the retrieval guide; an operator-supplied one does not.
        # The machine-generated password lives in the ``initial_admin_password``
        # file under ``data_dir``: in HA the Helm chart mounts a shared Secret
        # there so every replica reads the same value, and single-node installs
        # generate it locally and write it there. An explicit
        # ``--bootstrap-password`` takes precedence and is not force-changed.
        bootstrap_password = self._config.bootstrap_password
        require_password_change = False
        password_file = os.path.join(self._config.data_dir, "initial_admin_password")
        if not bootstrap_password:
            require_password_change = True
            if os.path.exists(password_file):
                try:
                    with open(password_file, encoding="utf-8") as file:
                        bootstrap_password = file.read().strip()
                except (OSError, ValueError) as e:
                    # ValueError covers UnicodeDecodeError on a corrupted /
                    # non-UTF-8 file, which is not an OSError.
                    logger.warning(
                        f"Failed to read initial admin password from {password_file}: {e}"
                    )
            # An empty / whitespace-only / unreadable file (interrupted write,
            # empty Secret mount, permission issue) must never yield an empty
            # admin password — fall back to a freshly generated one.
            if bootstrap_password:
                logger.info(f"Using initial admin password from {password_file}.")
            else:
                bootstrap_password = generate_secure_password()
                try:
                    write_credential_file(password_file, bootstrap_password + "\n")
                    logger.info(
                        "Generated initial admin password. "
                        f"You can get it from {password_file}"
                    )
                except OSError as e:
                    logger.warning(
                        "Generated initial admin password but could not persist it "
                        f"to {password_file}: {e}"
                    )

        # What a user created through the API is given: the default class,
        # so the administrator's own keys may choose one under a policy.
        default_class = await default_request_priority_class(session)
        user = User(
            name="admin",
            display_name="Default System Admin",
            is_admin=True,
            request_priority_class_id=default_class.id if default_class else None,
        )
        user = await User.create(session, user, auto_commit=False)
        await set_password(
            session,
            user.id,
            bootstrap_password,
            require_password_change=require_password_change,
            auto_commit=False,
        )
        await provision_bootstrap_admin_orgs(session, user)
        await session.commit()

    async def _migrate_legacy_token(self, session: AsyncSession):
        if not self._config.token:
            return
        # this should be created from sql migration script.
        cluster_principal = await get_default_cluster_principal(session)
        if cluster_principal is None or cluster_principal.cluster is None:
            logger.debug(
                "Default cluster user not exist, skipping legacy token migration."
            )
            return

        default_cluster = cluster_principal.cluster
        if not default_cluster:
            logger.debug(
                "Default cluster does not exist, skipping legacy token migration."
            )
            return
        if default_cluster.registration_token:
            return
        try:
            default_cluster.registration_token = self._config.token
            await default_cluster.update(session=session, auto_commit=False)

            if default_cluster.system_principal_id is None:
                raise RuntimeError("Default cluster has no system principal.")
            default_cluster_principal = await Principal.one_by_id(
                session=session, id=default_cluster.system_principal_id
            )
            if default_cluster_principal is None:
                raise RuntimeError("Default cluster user does not exist.")
            if len(default_cluster_principal.api_keys) > 0:
                raise RuntimeError(
                    "Default cluster user already has API keys, cannot migrate legacy token."
                )

            # Store the deployment token under the pair authentication
            # resolves it to: its own access key when it is in the standard
            # shape, the reserved deployment-token access key otherwise.
            access_key, secret_key = migrated_token_key_pair(self._config.token)
            new_key = ApiKey(
                name="Legacy Cluster Token",
                access_key=access_key,
                hashed_secret_key=get_secret_hash(secret_key),
                # Routed through the guard for both shapes rather than assumed
                # either way: an opaque deployment token never qualifies (its
                # entropy is not ours to assume), while a standard-shaped one
                # is a generated secret this database can vouch for.
                secret_key_digest=new_secret_key_digest(
                    secret_key=secret_key, is_custom=False, access_key=access_key
                ),
                user_id=default_cluster_principal.id,
                user=default_cluster_principal,
            )
            await ApiKey.create(session, new_key, auto_commit=False)
            await session.commit()
        except Exception as e:
            logger.error(f"Failed to migrate legacy token: {e}")
            await session.rollback()
            raise e

    async def _migrate_legacy_workers(self, session: AsyncSession):
        # Use hardcode cluster 1 to make sure the cluster is created in migration step
        default_cluster = await Cluster.one_by_id(session=session, id=1)
        if not default_cluster:
            logger.debug(
                "Default cluster does not exist, skipping legacy worker migration."
            )
            return
        workers = await Worker.all_by_fields(
            session=session,
            fields={
                "cluster_id": default_cluster.id,
                "token": None,
            },
        )
        if len(workers) == 0:
            return
        system_name_prefix = "system/worker"
        # ``worker.system_principal_id`` is the post-inversion link. For
        # legacy workers it'll be NULL until we provision one below.
        for worker in workers:
            try:
                worker_principal = None
                if worker.system_principal_id is not None:
                    worker_principal = await Principal.one_by_id(
                        session=session, id=worker.system_principal_id
                    )
                if not worker_principal:
                    to_create_principal = Principal(
                        name=f'{system_name_prefix}-{worker.id}',
                        kind=PrincipalType.SYSTEM,
                    )
                    worker_principal = await Principal.create(
                        session, to_create_principal, auto_commit=False
                    )
                    worker.system_principal_id = worker_principal.id
                    await worker.save(session=session, auto_commit=False)
                    access_key = generate_access_key()
                    secret_key = generate_secret_key()
                    to_create_apikey = ApiKey(
                        name=worker_principal.name,
                        access_key=access_key,
                        hashed_secret_key=get_secret_hash(secret_key),
                        secret_key_digest=new_secret_key_digest(
                            secret_key=secret_key,
                            is_custom=False,
                            access_key=access_key,
                        ),
                        user=worker_principal,
                        user_id=worker_principal.id,
                    )
                    await ApiKey.create(session, to_create_apikey, auto_commit=False)
                    await worker.update(
                        session=session,
                        source={"token": f"{API_KEY_PREFIX}_{access_key}_{secret_key}"},
                        auto_commit=False,
                    )
                    await session.commit()
            except Exception as e:
                logger.error(
                    f"Failed to migrate worker {worker.id} ({worker.name}): {e}"
                )
                await session.rollback()
                raise e

    async def _ensure_registration_token(self, session: AsyncSession):
        cluster_principal = await get_default_cluster_principal(session)
        if cluster_principal is None or cluster_principal.cluster is None:
            logger.debug(
                "Default cluster user not exist, skipping registration token generation."
            )
            return
        # Hold a local reference: ``ApiKey.create`` triggers
        # ``ActiveRecordMixin._refresh_related_objects`` which calls
        # ``session.refresh(cluster_principal)``, expiring its eagerly-loaded
        # ``cluster`` attribute. With ``User.cluster`` set to
        # ``lazy="noload"``, accessing ``cluster_principal.cluster``
        # afterwards returns ``None`` and the subsequent update would
        # blow up.
        cluster = cluster_principal.cluster
        token = cluster.registration_token
        if not token:
            try:
                access_key = generate_access_key()
                secret_key = generate_secret_key()
                new_key = ApiKey(
                    name="Default Cluster Token",
                    access_key=access_key,
                    hashed_secret_key=get_secret_hash(secret_key),
                    secret_key_digest=new_secret_key_digest(
                        secret_key=secret_key, is_custom=False, access_key=access_key
                    ),
                    user_id=cluster_principal.id,
                    user=cluster_principal,
                )
                await ApiKey.create(session, new_key, auto_commit=False)
                token = f"{API_KEY_PREFIX}_{access_key}_{secret_key}"
                await cluster.update(
                    session=session,
                    source={"registration_token": token},
                    auto_commit=False,
                )
                await session.commit()
            except Exception as e:
                logger.error(f"Failed to ensure registration token: {e}")
                await session.rollback()
                raise e

        write_registration_token(
            data_dir=self._config.data_dir,
            token=token,
        )

    async def _cleanup_orphaned_gateway_data(self) -> None:
        if self.config.gateway_mode == GatewayModeEnum.disabled:
            return
        # Release the snapshot before making requests to the ready Gateway.
        async with async_session() as session:
            model_routes = await ModelRoute.all_by_field(
                session=session, field="deleted_at", value=None
            )
            route_targets = await ModelRouteTarget.all_by_fields(
                session=session,
                fields={"deleted_at": None},
            )
            providers = await ModelProvider.all_by_fields(
                session=session,
                fields={"deleted_at": None},
            )
            models = await Model.all_by_fields(
                session=session, fields={"deleted_at": None}
            )
            model_instances = await ModelInstance.all_by_fields(
                session=session,
                fields={"deleted_at": None},
            )
            from sqlalchemy.orm import defer

            workers = await Worker.all_by_fields(
                session=session,
                fields={"deleted_at": None},
                options=[defer(Worker.status)],
            )
        fallback_route_ids = [
            ep.route_id
            for ep in route_targets
            if ep.fallback_status_codes is not None
            and len(ep.fallback_status_codes) > 0
        ]
        expected_ingress_names = [
            model_route_ingress_name(model_route.id) for model_route in model_routes
        ]
        expected_names = expected_ingress_names + [
            fallback_ingress_name(model_route_ingress_name(id))
            for id in fallback_route_ids
        ]

        k8s_config = get_async_k8s_config(cfg=self.config)
        await cleanup_ingresses(
            namespace=self.config.get_namespace(),
            expected_names=expected_names,
            config=k8s_config,
            cleanup_prefix=model_route_ingress_prefix,
            reason="orphaned",
        )
        await cleanup_ingresses(
            namespace=self.config.get_namespace(),
            expected_names=expected_names,
            config=k8s_config,
            cleanup_prefix=model_ingress_prefix,
            reason="legacy",
        )
        await cleanup_model_mapper(
            namespace=self.config.gateway_namespace,
            # The mapper prune compares against the ingress names as the
            # match rules store them: Higress qualifies a cross-namespace
            # ingress with "<namespace>/", exactly as the route reconciler
            # writes it. The bare names above are the K8s object names the
            # Ingress/EnvoyFilter cleanups key on; feeding them here would
            # strip every rewrite rule on each start of a deployment whose
            # namespace differs from the gateway's.
            expected_ingresses=route_rule_ingress_names(
                [model_route.id for model_route in model_routes],
                resource_namespace=self.config.get_namespace(),
                gateway_namespace=self.config.gateway_namespace,
            ),
            config=k8s_config,
        )
        await cleanup_orphaned_fallback_filters(
            resource_namespace=self.config.get_namespace(),
            gateway_namespace=self.config.gateway_namespace,
            expected_names=expected_names,
            k8s_config=k8s_config,
        )
        # NOTE: cleanup_ai_proxy_config deliberately does NOT run here.
        # It is version-semantic (it retires legacy per-route entries
        # wholesale), and this pass runs on every server at startup,
        # before leader election — a new-version standby executing it
        # while an old-version leader still serves would strip that
        # leader's routes of their ai-proxy rules. It runs from
        # _start_leader_tasks instead, where leadership guarantees the
        # control plane is already on this version.
        await cleanup_generic_proxy_router(
            routes=model_routes,
            k8s_config=k8s_config,
            namespace=self.config.gateway_namespace,
        )
        await cleanup_mcpbridge_registry(
            providers=providers,
            namespace=self.config.gateway_namespace,
            model_instances=model_instances,
            workers=workers,
            k8s_config=k8s_config,
            model_ids=[model.id for model in models],
            entry_upstream=(
                get_gpustack_higress_registry(self.config)
                if self.config.gateway_mode == GatewayModeEnum.embedded
                else None
            ),
        )

    async def _cleanup_ai_proxy_config(self):
        """Leader-only ai-proxy prune (see the note in
        _cleanup_orphaned_gateway_data for why it does not run on every
        server at startup). This pass is the ONLY thing retiring legacy
        per-route entries, so a transient failure at leader startup must
        not leave them stale forever: the prune is idempotent and
        retried with bounded backoff."""
        if self.config.gateway_mode == GatewayModeEnum.disabled:
            return
        delays = (5, 10, 30, 60, 120)
        for attempt, delay in enumerate((*delays, None)):
            try:
                async with async_session() as session:
                    providers = await ModelProvider.all_by_fields(
                        session=session,
                        fields={"deleted_at": None},
                    )
                    models = await Model.all_by_fields(
                        session=session,
                        fields={"deleted_at": None},
                    )
                await cleanup_ai_proxy_config(
                    namespace=self.config.gateway_namespace,
                    providers=providers,
                    models=models,
                    k8s_config=get_async_k8s_config(cfg=self.config),
                    cfg=self.config,
                )
                return
            except Exception:
                if delay is None:
                    logger.exception(
                        "Leader ai-proxy cleanup failed after all retries; "
                        "legacy entries stay until the next leader restart"
                    )
                    return
                logger.warning(
                    "Leader ai-proxy cleanup failed (attempt %d), retrying in %ss",
                    attempt + 1,
                    delay,
                    exc_info=True,
                )
                await asyncio.sleep(delay)

    def _should_create_default_cluster(self) -> bool:
        # only server or both will get into this logic
        if self._config.server_role() == Config.ServerRole.BOTH:
            return True
        if self._config.token:
            return True
        return False

    async def _init_default_cluster(self, session: AsyncSession):
        if not self._should_create_default_cluster():
            return
        default_cluster_principal = await get_default_cluster_principal(session)
        if default_cluster_principal:
            return
        user_defined_default_cluster = await self.user_defined_default_cluster(session)
        set_default = user_defined_default_cluster is None
        logger.info("Creating default cluster...")
        provider = ClusterProvider.Docker
        k8s_options = None
        if DEFAULT_CLUSTER_KUBERNETES:
            provider = ClusterProvider.Kubernetes
            # The data-dir mount is reserved and server-owned: every write of
            # k8s_options has to carry it at index 0, so a cluster created
            # without it can never be edited through the settings form. The
            # backfill migration cannot seed it here — it runs before this
            # bootstrap, against a table that is still empty on a fresh
            # install — so the row is created with the canonical mount.
            k8s_options = K8sOptions(volume_mounts=[build_data_dir_mount()])
        hashed_suffix = secrets.token_hex(6)
        default_cluster = Cluster(
            name="Default Cluster",
            description="The default cluster for GPUStack",
            provider=provider,
            state=ClusterStateEnum.READY,
            hashed_suffix=hashed_suffix,
            registration_token="",
            is_default=set_default,
            owner_principal_id=platform_principal_id(),
            k8s_options=k8s_options,
        )
        default_cluster = await Cluster.create(
            session, default_cluster, auto_commit=False
        )

        default_cluster_principal = Principal(
            name=default_cluster_principal_name,
            kind=PrincipalType.SYSTEM,
        )
        default_cluster_principal = await Principal.create(
            session, default_cluster_principal, auto_commit=False
        )
        default_cluster.system_principal_id = default_cluster_principal.id
        await default_cluster.save(session=session, auto_commit=False)

        # No cluster_access grant needed: the cluster's `owner_principal_id`
        # already binds it to the platform Org, whose members are
        # implicit USER-level consumers. cluster_access rows are only
        # for cross-Org / group / user borrowing.

        await session.commit()
        logger.debug("Default cluster created.")

    async def user_defined_default_cluster(self, session: AsyncSession) -> Cluster:
        # Used during initial bootstrap to decide whether to create a
        # platform-Org default — only need to check the platform Org slot
        # since per-Org defaults are independent.
        cluster = await Cluster.one_by_fields(
            session=session,
            fields={
                "is_default": True,
                "owner_principal_id": platform_principal_id(),
                "deleted_at": None,
            },
        )
        return cluster

    def _start_proxy_servers(self, app: FastAPI) -> None:
        _proxy_server = HTTPSProxyServer(
            host=self._config.get_proxy_listen_address(),
            port=self._config.get_proxy_port(),
            connection_manager_resolver=app.state.message_server_handler.resolve_connection_manager,
            authenticator=resolve_proxy_request_auth,
            header_router=resolve_instance_address_from_model_header,
            target_authorizer=authorize_proxy_request_target,
            allow_connect=False,
            stall_policy=StallPolicy(
                ttft_timeout=envs.PROXY_TTFT_TIMEOUT,
                idle_timeout=envs.PROXY_STREAM_IDLE_TIMEOUT,
                total_timeout=envs.PROXY_TIMEOUT,
                error_body=stall_error_json(),
                error_sse=stall_error_sse(),
            ),
        )
        self._create_async_task(_proxy_server.start())

    def _start_extension_plugins(self, app: FastAPI) -> None:
        # Static plugins: tasks come from the classmethod hook with
        # the plugin's context (coordinator already injected —
        # ``_init_coordinator`` runs before this).
        #
        # A collection failure refuses startup, matching the rest of
        # the static hook family: these tasks join the main gather, so
        # a task that dies while running aborts the server — a
        # collection failure must be no less fatal.
        for name, ctx in getattr(app.state, "plugin_contexts", {}).items():
            if ctx.plugin_cls is None or plugin_needs_instantiation(ctx.plugin_cls):
                continue
            try:
                for coro in ctx.plugin_cls.async_tasks(ctx):
                    self._create_async_task(coro)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to start async tasks from extension plugin "
                    f"'{name}': {e}"
                ) from e

        # Legacy instance plugins: unchanged.
        for plugin in getattr(app.state, "extension_plugins", []):
            try:
                for coro in plugin.async_tasks():
                    self._create_async_task(coro)
            except Exception:
                logger.exception(
                    "Failed to start async tasks from extension plugin %s",
                    type(plugin).__name__,
                )

    def _start_extension_plugin_leader_tasks(self) -> None:
        """Start ``Plugin.leader_async_tasks`` alongside the server's own
        leader-only tasks (see ``_start_leader_tasks`` for the lifecycle).

        Static plugins only: leader-only tasks are a new capability
        and new capabilities land on the static shape — the legacy
        instance shape is frozen, so a legacy plugin's same-named
        instance method is not dispatched to.

        A collection failure hard-exits the process: this runs from the
        leader-election loop, whose broad ``except`` (there to tolerate
        transient coordinator RPC errors) would swallow a re-raise —
        leaving the leader serving without the plugin's single-writer
        reconciler, its external state drifting with no re-attempt.
        Exiting mirrors the lost-leadership fencing: the container
        restarts and collection is retried. A task that dies while
        running gets the same fencing through ``_leader_task_died``.

        Uses ``self._app`` rather than taking an argument: unlike
        ``_start_extension_plugins``, this runs from the leader-election
        path, which has no app parameter.
        """
        for name, ctx in getattr(self._app.state, "plugin_contexts", {}).items():
            if ctx.plugin_cls is None or plugin_needs_instantiation(ctx.plugin_cls):
                continue
            try:
                for coro in ctx.plugin_cls.leader_async_tasks(ctx):
                    task = self._create_async_task(coro)
                    task.add_done_callback(self._leader_task_died)
            except Exception:
                logger.critical(
                    "Failed to start leader async tasks from extension plugin "
                    "%s, exiting for restart — the leader must run every "
                    "plugin's single-writer reconcilers",
                    name,
                )
                os._exit(1)

    @staticmethod
    def _leader_task_died(task: asyncio.Task) -> None:
        """Fence a dead plugin leader task.

        In distributed mode these tasks start on leadership acquisition —
        after ``start()`` has already called ``asyncio.gather`` on its
        snapshot of ``_async_tasks`` — so an unhandled exception in one
        would otherwise die unobserved while the process keeps serving
        and renewing leadership, blocking standby takeover. Exit for
        restart instead: the leader must run every plugin's
        single-writer reconciler.
        """
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.critical(
                "Extension plugin leader task died: %r; exiting for restart — "
                "the leader must run every plugin's single-writer reconcilers",
                exc,
            )
            os._exit(1)

    async def _init_coordinator(self, app: FastAPI):
        """Pick a coordinator from extension plugins (if any) and start it.

        Static plugins offer one through ``build_coordinator(ctx)``;
        legacy instance plugins attach a ``Coordinator`` to
        ``self.coordinator`` inside their ``__init__(app, cfg)``. Both
        shapes are dispatched in one entry-point-ordered pass over the
        plugin contexts, so the first non-None candidate wins regardless
        of shape and the server owns its lifecycle. If no plugin
        supplies one, we fall back to ``LocalCoordinator``.

        A failing ``build_coordinator`` refuses startup: silently
        falling through to another plugin or ``LocalCoordinator`` could
        leave a multi-instance deployment without leader election and
        cross-instance delivery while the servers still come up.

        The chosen coordinator is injected into every plugin's context
        before any task collection runs, so ``async_tasks`` /
        ``leader_async_tasks`` hooks see ``ctx.coordinator`` populated.
        """
        coordinator = None
        for name, ctx in getattr(app.state, "plugin_contexts", {}).items():
            if ctx.plugin_cls is not None and not plugin_needs_instantiation(
                ctx.plugin_cls
            ):
                try:
                    candidate = ctx.plugin_cls.build_coordinator(ctx)
                except Exception as e:
                    raise RuntimeError(
                        "Failed to build coordinator from extension plugin "
                        f"'{name}': {e}"
                    ) from e
            else:
                # Legacy shape (or a hand-built context): the instance,
                # if any, carries its coordinator as an attribute set in
                # its constructor.
                candidate = getattr(ctx.instance, "coordinator", None)
            if candidate is not None:
                coordinator = candidate
                logger.info(f"Coordinator provided by plugin: {name}")
                break

        if coordinator is None:
            coordinator = LocalCoordinator(self._config)
            logger.debug("Using LocalCoordinator")
        elif self._config.gateway_mode == GatewayModeEnum.embedded:
            self._warn_about_embedded_gateway()

        self._coordinator = coordinator
        await self._coordinator.start()

        for ctx in getattr(app.state, "plugin_contexts", {}).values():
            ctx.coordinator = coordinator

        # Register plugin-owned tables for cross-instance event delivery,
        # before the bus starts. See ``register_topic`` and
        # ``Plugin.event_topics``. Static plugins only, per the
        # one-shape-per-plugin contract. A failure refuses startup: the
        # plugin would otherwise run without cross-instance enrichment,
        # and writes served by another instance would be dropped by the
        # event bus.
        for ctx in getattr(app.state, "plugin_contexts", {}).values():
            if ctx.plugin_cls is None or plugin_needs_instantiation(ctx.plugin_cls):
                continue
            try:
                topics = ctx.plugin_cls.event_topics()
            except Exception as e:
                raise RuntimeError(
                    "Failed to register event topics from extension plugin "
                    f"'{ctx.name}': {e}"
                ) from e
            for topic, model_class in topics.items():
                register_topic(topic, model_class)

        # Set up bus and cache to use coordinator
        bus.set_coordinator(coordinator)
        await bus.event_bus.start()
        cache_module.set_coordinator(coordinator)

        # Orders of the leader carry the term they were given in
        leadership.set_coordinator(coordinator)

        await self._prepare_jwt_secret_key()

    @staticmethod
    def _warn_about_embedded_gateway():
        """Say that servers which share a database need to share a gateway too.

        Every embedded gateway is configured by its own server, and only the
        leader writes routes. Whether there is another server is not known here:
        it may be started at any time.
        """
        logger.warning(
            "This server uses the embedded gateway together with a database that "
            "several servers can share. That is fine for a single server. Do not "
            "run several servers this way: requests sent to a standby server fail "
            "with 503, and a former leader answers 404 for newer deployments. For "
            "several servers, use one gateway for all of them with "
            "--gateway-mode=external, or --gateway-mode=incluster on Kubernetes."
        )

    async def _preload_change_detector_cache(self):
        if isinstance(self._coordinator, LocalCoordinator):
            return

        topics = [
            "worker",
            "model",
            "modelinstance",
            "cacheservice",
            "cacheserviceinstance",
            "gpuinstance",
            "gpuinstancepersistentvolume",
            "modelroute",
            "modelroutetarget",
            "workerpool",
            "inferencebackend",
        ] + external_topics()
        async with async_session() as session:
            for topic in topics:
                model_class = get_model_for_topic(topic)
                if model_class is None:
                    continue
                try:
                    await preload_cache(topic, model_class, session)
                except Exception as e:
                    try:
                        await session.rollback()
                    except Exception as rollback_err:
                        logger.debug(
                            f"Rollback after failed change-detection preload for {topic} raised: {rollback_err}"
                        )
                    logger.warning(
                        f"Failed to preload change-detection cache for {topic}: {e}"
                    )

    async def _prepare_jwt_secret_key(self):
        """Enforce that in-cluster distributed deployments use an explicit JWT secret.

        ``Config`` auto-generates a local ``jwt_secret_key`` file during init
        so early startup paths (e.g. ``initialize_gateway``) have a usable key.
        That auto-generated value is safe only when a single instance owns the
        secret; distributed instances must share the SAME secret or JWTs signed
        by one instance won't verify on another. We rely on the
        ``_jwt_secret_key_user_provided`` flag (set from --jwt-secret-key /
        GPUSTACK_JWT_SECRET_KEY / config file) rather than the current value,
        since the value is always populated by the time this runs.

        A single-container deployment (e.g. a plain ``docker run`` against an
        external database) still selects a distributed coordinator, but it owns
        the secret alone: the persisted ``<data_dir>/jwt_secret_key`` stays
        stable across restarts on a mounted volume, so the auto-generated key is
        safe and we don't force one. Only in-cluster deployments run instances
        that each own an ephemeral ``data_dir``, so the explicit secret is
        required there.
        """
        if self._config._jwt_secret_key_user_provided:
            return

        if isinstance(self._coordinator, LocalCoordinator):
            return

        if not is_inside_kubernetes():
            return

        raise RuntimeError(
            "jwt_secret_key must be explicitly set in distributed mode. "
            "Mount a Kubernetes Secret or pass it via the --jwt-secret-key flag "
            "or set the GPUSTACK_JWT_SECRET_KEY environment variable."
        )

    def _start_benchmark_monitoring_archiver(self):
        task = self._benchmark_monitoring_archiver_task
        if task is not None and not task.done():
            return
        from gpustack.server.benchmark_monitoring_archiver import (
            BenchmarkMonitoringArchiver,
        )

        archiver = BenchmarkMonitoringArchiver(self._config)
        self._benchmark_monitoring_archiver_task = self._create_supervised_task(
            "BenchmarkMonitoringArchiver", archiver.run
        )

    async def _start_leader_only_tasks(self):
        """Start tasks that should only run on the Leader instance."""
        if isinstance(self._coordinator, LocalCoordinator):
            # Local mode: start leader tasks directly (always run)
            self._start_leader_tasks()
            return

        # Distributed mode: start leader election loop
        logger.info("Starting leader election loop...")
        self._leader_election_task = asyncio.create_task(self._leader_election_loop())

    async def _leader_election_loop(self):
        """Main leader election loop using coordinator."""
        server_id = self._config.server_id
        ttl = self._coordinator.leader_election_ttl
        renew_interval = self._coordinator.leader_election_renew_interval
        is_first_attempt = True

        while True:
            try:
                if not self._coordinator.is_leader():
                    # Try to acquire leadership
                    if is_first_attempt:
                        logger.info(
                            f"Server {server_id} attempting to acquire leadership..."
                        )
                    acquired = await self._coordinator.acquire_leadership(ttl)
                    if acquired:
                        logger.info(
                            f"Server {server_id} became leader, starting scheduler and controllers"
                        )
                        # Start leader-only tasks
                        self._start_leader_tasks()
                    elif is_first_attempt:
                        logger.info(
                            f"Server {server_id} is standby, waiting for leadership..."
                        )
                        is_first_attempt = False
                else:
                    # Renew leadership
                    renewed = await self._coordinator.renew_leadership(ttl)
                    if not renewed:
                        logger.error(
                            f"Server {server_id} lost leadership, exiting for restart"
                        )
                        # Hard exit to prevent split-brain: os._exit bypasses
                        # cleanup so the process stops immediately and the
                        # container runtime can restart it as a standby.
                        os._exit(1)

                await asyncio.sleep(renew_interval)
            except Exception as e:
                logger.error(f"Leader election error: {e}")
                await asyncio.sleep(5)

    def _start_leader_tasks(self):
        """Start tasks that run only on the leader.

        The server's own loops are supervised (``_create_supervised_task``):
        one that raises is restarted rather than left dead on a leader that
        keeps renewing its leadership. Plugin tasks are fenced by
        ``_leader_task_died`` instead. If leadership is lost, the process exits
        directly (os._exit), so none of these tasks is cancelled here.
        """
        # A standby that was up for a long time may have missed a full outage.
        # Its observation window starts now, so stored heartbeats get the same
        # grace period as on a fresh process before they count as silence.
        mark_observation_start()

        # Resumes unfinished sleeps and wakes as the controllers meet them.
        engine_sleep_driver.start(self._coordinator)

        # Scheduler
        self._start_scheduler()

        # Controllers
        self._start_controllers()

        # Extension plugins' leader-only tasks (reconcilers that need a
        # single writer). Same lifecycle as the tasks above: started on
        # leadership gain, and a deposed leader exits the process.
        self._start_extension_plugin_leader_tasks()

        # The ai-proxy cleanup is version-semantic (retiring legacy
        # per-route entries wholesale): it must not run on a standby
        # while an old-version leader may still serve. Leadership is
        # the gate — by the time this node runs leader tasks, the
        # control plane is on this version.
        # The event loop holds only a weak reference to a bare task, and
        # this pass (retry loop included) can sleep for minutes — keep a
        # strong reference so it is neither garbage-collected mid-run nor
        # lost track of for shutdown.
        self._leader_ai_proxy_cleanup_task = asyncio.create_task(
            self._cleanup_ai_proxy_config()
        )

        if self._config.gateway_mode != GatewayModeEnum.disabled:
            self._leader_upstream_names_task = asyncio.create_task(
                keep_upstream_names_tidy(self._config)
            )

        # System Load Collector
        self._start_system_load_collector()

        # Cache Service Metrics Collector

        # Update Checker
        self._start_update_checker()

        # Official Source Probe
        self._start_source_probe()

        # Worker Instance Cleaner
        self._start_worker_instance_cleaner()

        # Revoked Session Cleaner
        self._start_revoked_session_cleaner()

        # Usage Details Archiver (move aged rows to archive table)
        self._start_usage_details_archiver()

        # Video Usage Reconciler (reconcile pending async video generation jobs)
        self._start_video_usage_reconciler(self._app)

        # Resource usage metering (event logger → collectors → archiver)
        self._start_resource_usage()

        # Worker Syncer (checks worker reachability and updates states)
        self._start_worker_syncer(self._app)

        # Scaling Scheduler (drives model replicas on a cron timetable)
        self._start_scaling_scheduler()

        # Operator Settings (converges the operator settings GPU Service
        # clusters are configured with)
        self._start_gpustack_operator_settings()
