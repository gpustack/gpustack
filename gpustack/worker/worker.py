import asyncio
from collections import defaultdict
from contextlib import AsyncExitStack, asynccontextmanager, suppress
import logging
from threading import Lock, Thread
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional, Tuple
import json
import os
import uuid
from pathlib import Path

import aiohttp
from fastapi import Depends, FastAPI
import setproctitle
import tenacity
import uvicorn
from urllib.parse import urlparse

from gpustack.api import exceptions
from gpustack.config.config import (
    Config,
    WorkerConfig,
)
from gpustack.schemas.config import (
    GatewayModeEnum,
    ModelInstanceProxyModeEnum,
    PredefinedConfigNoDefaults,
)
from gpustack import envs
from gpustack.routes import config as route_config, debug, probes
from gpustack.routes.worker import (
    logs,
    proxy,
    filesystem,
    cluster_proxy,
    model_instances,
    port_reservations,
)
from gpustack.routes.token import worker_auth
from gpustack.api.auth import worker_auth as worker_request_auth
from gpustack.server import catalog
from gpustack.utils.network import (
    get_first_non_loopback_ip,
    get_ifname_by_ip_hostname,
    host_cidr,
)
from gpustack.client import ClientSet
from gpustack.logging import set_worker_log_identity, setup_logging, uvicorn_log_config
from gpustack_runtime.deployer import list_workloads
from gpustack.observability.alloy import docker_worker_logs
from gpustack.observability.managed_export import worker_log_proxy
from gpustack.observability.trace_proxy import (
    TRACE_TOKEN_HEADER,
    LocalOTLPTraceProxy,
    trace_token,
)
from gpustack.observability.tracing import inference_tracing
from gpustack.utils.process import (
    add_signal_handlers_in_loop,
    create_managed_uvicorn_server,
)
from gpustack.utils.system_check import check_glibc_version
from gpustack.utils.task import run_asyncio, run_periodically_in_thread
from gpustack.worker.benchmark_manager import BenchmarkManager
from gpustack.worker.cache_provider_manager import CacheProviderManager
from gpustack.worker.cache_service_manager import CacheServiceManager
from gpustack.worker.inference_backend_manager import InferenceBackendManager
from gpustack.worker.model_file_manager import ModelFileManager
from gpustack.worker.runtime_metrics_aggregator import RuntimeMetricsAggregator
from gpustack.worker.serve_manager import ServeManager
from gpustack.worker.port_reservations import WorkerPortReservations
from gpustack.worker.exporter import MetricExporter
from gpustack.worker.tools_manager import ToolsManager
from gpustack.worker.worker_manager import WorkerManager
from gpustack.worker.collector import WorkerStatusCollector
from gpustack.config.registration import read_worker_token
from gpustack.config import registration
from gpustack.gateway import init_async_k8s_config
from gpustack.client.generated_http_client import default_versioned_prefix
from gpustack.worker.workload_cleaner import WorkloadCleaner
from gpustack.utils.uuid import get_worker_name, get_legacy_uuid
from gpustack.websocket_proxy.message_client import MessageClient
from gpustack.api.auth import BearerTokenAuthenticator

logger = logging.getLogger(__name__)

_TRACE_PROXY_RETRY_SECONDS = 15
# Covers the websocket close handshake update_cidrs() waits for.
_TUNNEL_CIDRS_UPDATE_TIMEOUT_SECONDS = 30


class _ReadySignalingUvicornServer(uvicorn.Server):
    """Uvicorn server that notifies a callback once sockets are bound and started."""

    def __init__(
        self,
        config: uvicorn.Config,
        on_started: Optional[Callable[[], None]] = None,
    ):
        super().__init__(config)
        self._on_started = on_started

    async def startup(self, sockets=None) -> None:
        await super().startup(sockets=sockets)
        if self.started and self._on_started is not None:
            self._on_started()


class Worker:
    _trace_proxy_stopping = False
    _api_ready: bool = False
    _default_config: PredefinedConfigNoDefaults
    _clientset: ClientSet
    _register_clientset: ClientSet
    _status_collector: WorkerStatusCollector
    _worker_manager: WorkerManager
    _serve_manager: ServeManager
    _benchmark_manager: BenchmarkManager
    _cache_service_manager: CacheServiceManager
    _workload_cleaner: WorkloadCleaner
    _config: Config
    _worker_ip: Optional[str] = None
    _worker_ifname: Optional[str] = None
    _worker_id: Optional[int] = None
    _worker_name: Optional[str] = None
    _worker_uuid: Optional[str] = None
    _cluster_id: Optional[int] = None
    _loop: Optional[asyncio.AbstractEventLoop] = None
    _message_client: Optional[MessageClient] = None
    # Work left over from the last worker IP change, retried in this order by
    # every _check_worker_ip_change run until it succeeds.
    _worker_status_pending = False
    _tunnel_cidrs_pending = False
    _legacy_instances_pending = False

    def worker_ip(self) -> str:
        return self._config.worker_ip or self._worker_ip

    def worker_ifname(self) -> str:
        return self._config.worker_ifname or self._worker_ifname

    def worker_name(self) -> Optional[str]:
        return (
            self._config.worker_name
            or self._worker_name
            or get_worker_name(self._config.data_dir)
        )

    def worker_uuid(self) -> str:
        return self._worker_uuid or get_legacy_uuid(self._config.data_dir) or ""

    def worker_id(self) -> int:
        return self._worker_id

    def clientset(self) -> ClientSet:
        return self._clientset

    def cluster_id(self) -> Optional[int]:
        return self._cluster_id

    def is_api_ready(self) -> bool:
        return self._api_ready

    def __init__(self, cfg: Config):
        self._config = cfg
        self._is_embedded = cfg.server_role() == Config.ServerRole.BOTH
        self._log_dir = cfg.log_dir
        self._address = "0.0.0.0"
        self._exporter_enabled = not cfg.disable_worker_metrics
        self._async_tasks = []
        self._api_ready = False
        self._worker_ip, self._worker_ifname = self._detect_worker_ip_and_ifname()

        self._runtime_metrics_cache = defaultdict()

        self._status_collector = WorkerStatusCollector(
            cfg=cfg,
            worker_ip_getter=self.worker_ip,
            worker_ifname_getter=self.worker_ifname,
            worker_id_getter=self.worker_id,
            worker_uuid_getter=self.worker_uuid,
            proxy_ready_getter=self.is_api_ready,
        )

        self._worker_identity_lock = Lock()
        self._shared_worker_identity: Optional[Tuple[SimpleNamespace, float]] = None

        self._worker_manager = WorkerManager(
            cfg=cfg,
            is_embedded=self._is_embedded,
            collector=self._status_collector,
            on_identity_update=self._on_worker_identity_update,
        )

        port_reservations = WorkerPortReservations()
        self._cache_provider_manager = CacheProviderManager(self.clientset)
        self._cache_service_manager = CacheServiceManager(
            worker_id_getter=self.worker_id,
            worker_ip_getter=self.worker_ip,
            clientset_getter=self.clientset,
            cfg=self._config,
            provider_catalog=self._cache_provider_manager,
            port_reservations=port_reservations,
        )

        self._exporter = MetricExporter(
            cfg=cfg,
            collector=self._status_collector,
            worker_ip_getter=self.worker_ip,
            worker_id_getter=self.worker_id,
            worker_name_getter=self.worker_name,
            clientset_getter=self.clientset,
            cache=self._runtime_metrics_cache,
            worker_uuid_getter=self.worker_uuid,
            cache_service_metrics_target_getter=(
                self._cache_service_manager.get_metrics_scrape_target
            ),
        )

        self._serve_manager = ServeManager(
            worker_id_getter=self.worker_id,
            clientset_getter=self.clientset,
            cfg=self._config,
            port_reservations=port_reservations,
        )

        self._benchmark_manager = BenchmarkManager(
            worker_id_getter=self.worker_id,
            clientset_getter=self.clientset,
            cfg=self._config,
        )

        self._workload_cleaner = WorkloadCleaner(
            worker_id_getter=self.worker_id,
            clientset_getter=self.clientset,
            worker_uuid_getter=self.worker_uuid,
            is_tracked=self._serve_manager.is_tracked,
        )
        self._trace_proxy: Optional[LocalOTLPTraceProxy] = None
        self._trace_proxy_lock = Lock()

        migrate_worker_name(cfg)

    @tenacity.retry(
        stop=tenacity.stop_after_attempt(10),
        wait=tenacity.wait_fixed(3),
        reraise=True,
        before_sleep=lambda retry_state: logger.debug(
            f"Retrying to get worker ID (attempt {retry_state.attempt_number}) due to: {retry_state.outcome.exception()}"
        ),
    )
    async def _register(self):
        self._clientset, self._default_config = (
            await self._worker_manager.register_with_server()
        )
        # Worker ID is available after the worker registration.
        worker_list = self._clientset.workers.list(
            params={"me": 'true'},
        )
        name = self.worker_name() or "<not specified>"
        if len(worker_list.items) != 1:
            raise Exception(f"Worker {name} not registered.")
        self._worker_id = worker_list.items[0].id
        self._cluster_id = worker_list.items[0].cluster_id
        self._worker_name = worker_list.items[0].name
        self._worker_uuid = worker_list.items[0].worker_uuid
        set_worker_log_identity(self._worker_id, self._cluster_id, self._worker_name)

    def _on_worker_identity_update(
        self, worker_payload: Optional[Dict[str, Any]]
    ) -> None:
        """Share the server-verified identity piggybacked on status sync."""
        if worker_payload is None:
            with self._worker_identity_lock:
                self._shared_worker_identity = None
            if self._exporter_enabled:
                self._exporter.refresh_worker_identity()
            return
        if self._exporter_enabled and not self._exporter.update_worker_identity(
            worker_payload
        ):
            with self._worker_identity_lock:
                self._shared_worker_identity = None
            self._exporter.refresh_worker_identity()
            return
        snapshot = SimpleNamespace(
            id=worker_payload.get("id"),
            name=worker_payload.get("name"),
            ip=worker_payload.get("ip"),
            cluster_id=worker_payload.get("cluster_id"),
            owner_principal_id=worker_payload.get("owner_principal_id"),
            system_principal_id=worker_payload.get("system_principal_id"),
            me=worker_payload.get("me"),
        )
        with self._worker_identity_lock:
            self._shared_worker_identity = (snapshot, time.monotonic())

    def _shared_worker_identity_snapshot(
        self,
    ) -> Optional[Tuple[SimpleNamespace, float]]:
        with self._worker_identity_lock:
            return self._shared_worker_identity

    def _start_trace_proxy_if_needed(self) -> None:
        with self._trace_proxy_lock:
            self._start_trace_proxy_locked()

    def _trace_proxy_configured(self) -> bool:
        return not self._config.disable_tracing and bool(
            self._worker_manager.trace_proxy_enabled
            or self._config.trace_otlp_endpoint
            or self._config.use_builtin_tempo()
        )

    def _start_trace_proxy_locked(self) -> None:
        if (
            self._trace_proxy_stopping
            or self._trace_proxy is not None
            or not self._trace_proxy_configured()
        ):
            return
        try:
            proxy = LocalOTLPTraceProxy(
                server_url=self._config.get_worker_trace_url(),
                headers=self._clientset.headers,
                upstream_endpoint=(
                    self._config.trace_otlp_endpoint
                    if not self._worker_manager.trace_proxy_enabled
                    else None
                ),
                tls_dir=self._config.get_trace_tls_dir(),
                can_reallocate=lambda: list_workloads() == [],
                port=self._config.worker_trace_proxy_port or 0,
                port_file=Path(self._config.data_dir) / "otlp-trace-proxy-port",
            )
            endpoint = proxy.start()
            self._config._local_trace_proxy_endpoint = endpoint
            self._trace_proxy = proxy
        except Exception as e:
            # A saved port may belong to another process. Publish the endpoint
            # only after binding succeeds; the proxy retains its port on disk.
            logger.warning("Local OTLP trace proxy unavailable; will retry: %s", e)

    def _stop_trace_proxy(self) -> None:
        with self._trace_proxy_lock:
            self._trace_proxy_stopping = True
            self._config._local_trace_proxy_endpoint = None
            proxy, self._trace_proxy = self._trace_proxy, None
        if proxy is not None:
            proxy.stop()

    def _create_async_task(self, coro):
        self._async_tasks.append(asyncio.create_task(coro))

    def _refresh_default_registry_cache(self) -> None:
        try:
            registration.determine_default_registry(
                self._config.system_default_container_registry
            )
        except Exception as e:
            logger.warning(f"Failed to determine default container registry: {e}")

    def _on_api_server_started(self) -> None:
        if self._api_ready:
            return
        self._api_ready = True
        Thread(
            target=self._worker_manager.sync_worker_status,
            name="worker-api-ready-status-sync",
            daemon=True,
        ).start()

    def start(self):
        setup_logging(self._config.debug)

        if self._is_embedded:
            setproctitle.setproctitle("gpustack_worker")

        check_glibc_version()
        init_async_k8s_config(cfg=self._config)

        tools_manager = ToolsManager(
            tools_download_base_url=self._config.tools_download_base_url,
            pipx_path=self._config.pipx_path,
            data_dir=self._config.data_dir,
            bin_dir=self._config.bin_dir,
        )
        tools_manager.prepare_tools()
        catalog.prepare_chat_templates(self._config.data_dir)

        try:
            run_asyncio(self.start_async())
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        except Exception as e:
            logger.error(f"Error serving worker APIs: {e}")
        finally:
            logger.info("Worker has shut down.")

    def log_worker_config(self):
        fields = {
            k: v
            for k, v in self._config.model_dump(
                exclude_none=True,
                exclude_unset=True,
                exclude_defaults=True,
                exclude={'token'},
            ).items()
            if k in WorkerConfig.model_fields
        }
        hf_token = fields.get("huggingface_token", None)
        if hf_token is not None:
            fields["huggingface_token"] = "*" * len(hf_token)
        logger.info(
            "Worker starting with config: %s",
            json.dumps(fields, indent=2, ensure_ascii=False),
        )

    async def start_async(self):
        """
        Start the worker.
        """

        logger.info("Starting GPUStack worker.")

        # Periodic threads use this loop to run coroutines, e.g. tunnel updates.
        self._loop = asyncio.get_running_loop()
        add_signal_handlers_in_loop()

        # Check version compatibility with server before registration
        await self._worker_manager.check_server_version()

        await self._register()
        self._config.reload_worker_config(self._default_config)
        try:
            await asyncio.to_thread(self._start_trace_proxy_if_needed)
            self.log_worker_config()
            inference_backend_manager = InferenceBackendManager(self._clientset)
            if self._exporter_enabled:
                # Start the runtime metrics cacher.
                _runtime_metrics_aggregator = RuntimeMetricsAggregator(
                    cache=self._runtime_metrics_cache,
                    worker_id_getter=self.worker_id,
                    clientset=self._clientset,
                    inference_backend_manager=inference_backend_manager,
                    worker_identity_getter=self._shared_worker_identity_snapshot,
                )
                run_periodically_in_thread(_runtime_metrics_aggregator.aggregate, 3, 30)
                run_periodically_in_thread(
                    self._exporter.refresh_worker_identity_if_needed, 15
                )

                # Start the metric exporter with retry.
                run_periodically_in_thread(self._exporter.start, 15)

            # Monitor the ip change, if not fixed.
            if self._config.worker_ip is None or self._config.worker_ifname is None:
                # Check worker ip change every 15 seconds.
                run_periodically_in_thread(self._check_worker_ip_change, 15)

            # Send heartbeat to the server every WORKER_HEARTBEAT_INTERVAL seconds.
            run_periodically_in_thread(self._heartbeat, envs.WORKER_HEARTBEAT_INTERVAL)

            # Report the worker node status to the server every WORKER_STATUS_SYNC_INTERVAL seconds.
            run_periodically_in_thread(
                self._worker_manager.sync_worker_status,
                envs.WORKER_STATUS_SYNC_INTERVAL,
            )

            # Start the worker server to expose APIs.
            self._create_async_task(self._serve_apis())

            # Start InferenceBackend listener to cache backend data
            self._create_async_task(inference_backend_manager.start_listener())
            # Warm the default registry cache off the event loop so slow or unreachable
            # registries cannot delay worker API and watch startup.
            Thread(
                target=self._refresh_default_registry_cache,
                name="default-registry-cache-refresh",
                daemon=True,
            ).start()

            self._serve_manager._inference_backend_manager = inference_backend_manager
            run_periodically_in_thread(
                self._serve_manager.sync_model_instances_state,
                envs.MODEL_INSTANCE_HEALTH_CHECK_INTERVAL,
            )
            # Use a short fixed loop interval so that per-model intervals
            # shorter than the global default can still be honoured.
            run_periodically_in_thread(
                self._serve_manager.sync_model_instances_inference_health,
                10,
            )
            run_periodically_in_thread(
                self._workload_cleaner.cleanup_orphan_workloads, 120, 15
            )
            run_periodically_in_thread(
                self._workload_cleaner.cleanup_departed_pool_replicas, 10, 5
            )
            run_periodically_in_thread(
                self._benchmark_manager.sync_benchmark_state, 3, 15
            )
            run_periodically_in_thread(
                self._cache_service_manager.sync_cache_service_instances_state, 3, 3
            )
            # Ahead of the instance loops above by one pass: the catalog decides
            # what those loops launch and probe.
            run_periodically_in_thread(self._cache_provider_manager.sync, 60)

            # Models referenced by locally assigned instances are fetched on demand
            # and cached per worker by ServeManager and RuntimeMetricsAggregator.
            self._create_async_task(self._serve_manager.watch_model_instances_event())
            self._create_async_task(self._serve_manager.watch_model_instances())
            self._create_async_task(self._benchmark_manager.watch_benchmarks_event())
            self._create_async_task(
                self._cache_service_manager.watch_cache_service_instances_event()
            )

            model_file_manager = ModelFileManager(
                worker_id=self._worker_id, clientset=self._clientset, cfg=self._config
            )
            self._create_async_task(model_file_manager.watch_model_files())

            if self._config.proxy_mode == ModelInstanceProxyModeEnum.TUNNEL:
                docker_sock = Path("/var/run/docker.sock")
                sockets = [str(docker_sock)] if docker_sock.exists() else []
                # Start websocket proxy message client to handle CONNECT_REQUEST from server
                self._message_client = MessageClient(
                    server_endpoint=self._config.get_server_url(),
                    client_id=uuid.UUID(self.worker_uuid()),
                    cidrs=[host_cidr(self.worker_ip())] if self.worker_ip() else [],
                    unix_sockets=sockets,
                    authenticator=BearerTokenAuthenticator(
                        headers=self._clientset.headers
                    ),
                )
                self._create_async_task(self._message_client.run())
            else:
                self._message_client = None

            # wait for a while to let other tasks start
            await asyncio.sleep(0.5)
            logger.info("GPUStack worker startup completed.")

            await asyncio.gather(*self._async_tasks)
        finally:
            await asyncio.to_thread(self._stop_trace_proxy)

    async def _set_api_tracer(self, app: FastAPI, stack: AsyncExitStack) -> None:
        local_endpoint = self._config._local_trace_proxy_endpoint
        try:
            app.state.inference_tracer = await stack.enter_async_context(
                inference_tracing(
                    local_endpoint or self._config.effective_trace_otlp_endpoint,
                    "worker",
                    headers=(
                        {TRACE_TOKEN_HEADER: trace_token(self._clientset.headers)}
                        if local_endpoint
                        else None
                    ),
                    tls_dir=(
                        None if local_endpoint else self._config.get_trace_tls_dir()
                    ),
                )
            )
        except OSError:
            logger.exception("Unable to load Worker trace exporter credentials")

    async def _retry_trace_proxy(
        self, app: FastAPI, stack: AsyncExitStack, initial_local_endpoint: Optional[str]
    ) -> None:
        while self._trace_proxy is None and not self._trace_proxy_stopping:
            await asyncio.sleep(_TRACE_PROXY_RETRY_SECONDS)
            await asyncio.to_thread(self._start_trace_proxy_if_needed)
        if (
            not self._trace_proxy_stopping
            and self._config._local_trace_proxy_endpoint != initial_local_endpoint
        ):
            # The lifespan keeps the old tracer alive for in-flight requests.
            await self._set_api_tracer(app, stack)

    async def _serve_apis(self):
        """
        Start the worker server to expose APIs.
        """

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            connector = aiohttp.TCPConnector(
                limit=envs.TCP_CONNECTOR_LIMIT,
                force_close=True,
            )
            app.state.http_client = aiohttp.ClientSession(
                connector=connector, trust_env=True
            )
            app.state.http_client_no_proxy = aiohttp.ClientSession(connector=connector)
            try:
                async with AsyncExitStack() as stack:
                    if docker_worker_logs(self._config):
                        await stack.enter_async_context(
                            worker_log_proxy(self._config, self._clientset)
                        )
                    app.state.inference_tracer = None
                    local_endpoint = self._config._local_trace_proxy_endpoint
                    await self._set_api_tracer(app, stack)
                    retry = None
                    if self._trace_proxy is None and self._trace_proxy_configured():
                        retry = asyncio.create_task(
                            self._retry_trace_proxy(app, stack, local_endpoint)
                        )
                    try:
                        yield
                    finally:
                        app.state.inference_tracer = None
                        if retry is not None:
                            retry.cancel()
                            with suppress(asyncio.CancelledError):
                                await retry
            finally:
                app.state.inference_tracer = None
                await app.state.http_client.close()
                await app.state.http_client_no_proxy.close()
                kube_session = getattr(app.state, "kube_api_session", None)
                if kube_session is not None and not kube_session.closed:
                    await kube_session.close()

        app = FastAPI(
            title="GPUStack Worker",
            response_model_exclude_unset=True,
            lifespan=lifespan,
            docs_url=None if self._config.disable_openapi_docs else "/docs",
            redoc_url=None if self._config.disable_openapi_docs else "/redoc",
            openapi_url=None if self._config.disable_openapi_docs else "/openapi.json",
        )
        app.state.config = self._config
        app.state.token = read_worker_token(self._config.data_dir)
        app.state.worker_ip_getter = self.worker_ip
        app.state.serve_manager = self._serve_manager
        app.state.get_instance_endpoint_by_model_instance_id = (
            self._serve_manager.get_instance_endpoint_by_model_instance_id
        )
        app.state.is_instance_asleep = self._serve_manager.is_instance_asleep
        app.state.record_successful_inference = (
            self._serve_manager.record_successful_inference
        )
        app.add_middleware(proxy.WorkerProxyTracingMiddleware)
        # Starlette executes the last-added middleware first. Resolve the
        # local workload before tracing so every exported span has its identity.
        app.add_middleware(proxy.WorkerProxyRoutingMiddleware)
        app.include_router(
            route_config.router,
            prefix=default_versioned_prefix,
            dependencies=[Depends(worker_request_auth)],
        )
        app.include_router(
            debug.router,
            prefix="/debug",
            dependencies=[Depends(worker_request_auth)],
        )
        app.include_router(probes.router)
        app.include_router(
            logs.router,
            dependencies=[Depends(worker_request_auth)],
        )
        app.include_router(proxy.router)
        app.include_router(filesystem.router)
        app.include_router(cluster_proxy.router)
        app.include_router(port_reservations.router)
        app.include_router(model_instances.router)
        app.add_api_route(
            path="/token-auth",
            endpoint=worker_auth,
            methods=["GET"],
        )
        exceptions.register_handlers(app)

        config = uvicorn.Config(
            app,
            host=self._address,
            port=self._config.get_api_port(self._is_embedded),
            access_log=False,
            log_level="error",
            log_config=uvicorn_log_config(),
        )

        setup_logging()
        worker_api_message = f"Serving worker APIs on {config.host}:{config.port}."
        if not self._is_embedded:
            logger.debug(worker_api_message)
            logger.info(f"Worker gateway mode: {self._config.gateway_mode.value}.")
            if self._config.gateway_mode == GatewayModeEnum.embedded:
                logger.info(f"Serving worker on {self._config.get_gateway_port()}.")
        else:
            logger.info(worker_api_message)
        server = _ReadySignalingUvicornServer(
            config,
            on_started=self._on_api_server_started,
        )

        try:
            await server.serve()
        finally:
            self._api_ready = False

    def _detect_worker_ip_and_ifname(self) -> Tuple[Optional[str], Optional[str]]:
        """
        Detect the worker IP and ifname.
        """
        static_worker_ip = self._config.worker_ip
        static_worker_ifname = self._config.worker_ifname
        detected_ifname = None
        detected_ip = None
        if static_worker_ip is not None and static_worker_ifname is not None:
            pass

        elif static_worker_ip is not None:
            # if ip is set, use it to detect ifname
            detected_ifname = get_ifname_by_ip_hostname(static_worker_ip)

        elif static_worker_ifname is not None:
            # if ifname is set, used it to detect ip
            detected_ip = get_first_non_loopback_ip(
                expected_ifname=static_worker_ifname
            )

        else:
            # detect both ip and ifname

            # detect_ifname may be None if the hostname resolves to a loopback address.
            # This typically happens when the worker and server run on the same host, or for embedded workers.
            detected_ifname = get_ifname_by_ip_hostname(
                urlparse(self._config.get_server_url()).hostname
            )

            try:
                # if the expected_ifname is none, it will scan all interfaces
                detected_ip = get_first_non_loopback_ip(expected_ifname=detected_ifname)
            except Exception:
                logger.warning(
                    f"Failed to detect worker IP from interface {detected_ifname}. Using first non-loopback IP."
                )
                # avoid edge case where the detected_ifname has no valid IPv4 address
                detected_ip = get_first_non_loopback_ip()

            if detected_ifname is None:
                detected_ifname = get_ifname_by_ip_hostname(detected_ip)
        return detected_ip, detected_ifname

    def _check_worker_ip_change(self):
        """
        Detect if the worker IP has changed. If so, wait until the server has
        stored it, then move the tunnel route to the new IP and delete legacy
        model instances so they can be recreated with the new worker IP.

        Each follow-up step stays pending until it succeeds and runs only
        after the previous ones have, so a step that fails (e.g. while the
        network is still settling) is retried on the next run rather than
        lost once the new IP has been recorded.
        """

        new_ip, new_ifname = self._detect_worker_ip_and_ifname()
        old_ip, old_ifname = self._worker_ip, self._worker_ifname
        if new_ip != old_ip or new_ifname != old_ifname:
            logger.info(
                f"Worker IP changed from {old_ip}({old_ifname}) to {new_ip}({new_ifname})"
            )
            old_worker_ip = self.worker_ip()
            self._worker_ip = new_ip
            self._worker_ifname = new_ifname
            self._worker_status_pending = True
            # A statically configured IP keeps its route when only the ifname moves.
            if self.worker_ip() != old_worker_ip:
                self._tunnel_cidrs_pending = True
            self._legacy_instances_pending = True

        if self._worker_status_pending:
            # The server accepts a tunnel route only for the worker's
            # registered IP and schedules replacement instances with the IP in
            # its database, so the other steps wait until it has stored the
            # new one. Status reports are buffered and written every few
            # seconds, so a report is confirmed on the next run and sent again
            # while the stored address is outdated.
            if not self._server_has_current_address():
                self._worker_manager.sync_worker_status()
                return
            self._worker_status_pending = False

        if self._tunnel_cidrs_pending:
            self._update_tunnel_cidrs()
            self._tunnel_cidrs_pending = False

        if self._legacy_instances_pending:
            self._delete_legacy_model_instances()
            self._legacy_instances_pending = False

    def _server_has_current_address(self) -> bool:
        """
        Whether the worker record in the server's database has the current
        worker IP and interface. The list API reads the database directly,
        unlike the client's watch cache and the server's per-worker cache.
        """
        current_address = (self.worker_ip(), self.worker_ifname())
        workers = self._clientset.workers.list(params={"me": "true"}, use_cache=False)
        return any(
            (worker.ip, worker.ifname) == current_address for worker in workers.items
        )

    def _update_tunnel_cidrs(self):
        """
        Advertise the current worker IP over the tunnel. The message client
        runs on the worker's event loop while this runs in a periodic thread,
        so the update is submitted to that loop and awaited to surface errors.
        """
        if self._message_client is None:
            return
        cidrs = [host_cidr(self.worker_ip())] if self.worker_ip() else []
        future = asyncio.run_coroutine_threadsafe(
            self._message_client.update_cidrs(cidrs), self._loop
        )
        try:
            future.result(timeout=_TUNNEL_CIDRS_UPDATE_TIMEOUT_SECONDS)
        except TimeoutError:
            # Stop the stale update so the retry does not run alongside it.
            future.cancel()
            raise TimeoutError(f"Timed out updating tunnel CIDRs to {cidrs}") from None

    def _delete_legacy_model_instances(self):
        """
        Delete the model instances placed on this worker with an outdated IP
        or interface so they are recreated with the current ones. Instances
        already placed with the current address are kept, so neither a late
        run nor a retry deletes instances scheduled after the change. The
        complete list is read from the server, because the watch cache can
        still hold an instance's address from before it was rescheduled.

        Each deletion applies only while the instance keeps the placement it
        was listed with, so an instance the scheduler places again in the
        meantime, on another worker or with the current address, is kept.
        A deletion the server rejects does not hold up the others; the
        failures are raised after all instances were tried, so the cleanup
        is retried. Errors reaching the server end the run immediately.
        """
        current_address = (self.worker_ip(), self.worker_ifname())
        failures = []
        for instance in self._clientset.model_instances.list(
            params={"worker_id": str(self._worker_id), "page": -1},
            use_cache=False,
        ).items:
            if (instance.worker_ip, instance.worker_ifname) == current_address:
                continue
            try:
                self._clientset.model_instances.delete_if_placed(
                    instance.id,
                    worker_id=instance.worker_id,
                    worker_ip=instance.worker_ip,
                    worker_ifname=instance.worker_ifname,
                )
            except (
                exceptions.NotFoundException,
                exceptions.PreconditionFailedException,
            ):
                # Removed or placed again in the meantime: nothing to clean up.
                continue
            except exceptions.HTTPException as e:
                failures.append(f"{instance.name}: {e.message}")
        if failures:
            raise RuntimeError(
                f"Failed to delete legacy model instances: {'; '.join(failures)}"
            )

    def _heartbeat(self):
        """
        Send heartbeat to the server to indicate the worker is alive.
        """
        if self._worker_id is None:
            logger.debug("Worker ID is not set, skipping heartbeat.")
            return
        if envs.WORKER_STATUS_SYNC_INTERVAL <= envs.WORKER_HEARTBEAT_INTERVAL:
            last_status = getattr(
                getattr(self, "_worker_manager", None),
                "last_status_sync_monotonic",
                None,
            )
            if isinstance(last_status, (int, float)):
                skip_window = envs.WORKER_HEARTBEAT_INTERVAL + min(
                    5.0, envs.WORKER_HEARTBEAT_INTERVAL * 0.25
                )
                if (time.monotonic() - last_status) < skip_window:
                    return
        try:
            resp = self._clientset.http_client.get_httpx_client().post(
                "/worker-heartbeat", json={}
            )
            if resp.status_code != 204:
                logger.error(
                    f"Failed to send heartbeat to server, status code: {resp.status_code}"
                )
        except Exception as e:
            logger.error(f"Failed to send heartbeat to server: {e}")


def migrate_worker_name(cfg: Config):
    """
    Based on the situation that registration of worker changed in version v2.0, v2.1, we need to
    recreate the worker_name file doesn't exist. Following are the files involved in the migration:

    |  File Name   | < v0.7 | ~ v0.7 | ~ v2.0 | ~ v2.1 |
    | ------------ | ------ | ------ | ------ | ------ |
    | worker_name  |    Y   |    Y   |   Opt  |   YS   |
    | worker_uuid  |        |    Y   |   Opt  |   YS   |
    | worker_token |        |        |   YS   |   YS   |


    Y means the file must exist and the content is generated locally.
    Opt means the file may exist depends on the startup configuration.
    YS means the file must exist and the content is generated from server.

    When upgrading from v2.0 to v2.1, if the worker_name file doesn't exist, we need to migrate
    the worker_name from configuration to the worker_name file. This is because in v2.0, the worker_name won't be written
    to file if the worker is started with `--worker-name` argument or `GPUSTACK_WORKER_NAME` environment variable.

    In the end, we can generate the worker_name file based on the existance of the worker_token file and the worker_name configuration.
    """
    worker_name_file = os.path.join(cfg.data_dir, "worker_name")
    worker_token_file = os.path.join(cfg.data_dir, "worker_token")
    if not os.path.exists(worker_name_file) and os.path.exists(worker_token_file):
        if cfg.worker_name:
            with open(worker_name_file, "w") as f:
                f.write(cfg.worker_name)
        else:
            raise RuntimeError("worker_name not found for v2.0 upgrade")
