"""Forward managed OTLP batches and index entries after successful delivery."""

import asyncio
from concurrent import futures
from contextlib import asynccontextmanager, suppress
import logging
import hashlib
import hmac
import signal
import ssl
from pathlib import Path
from typing import AsyncIterator, Callable, Mapping, Optional

import aiohttp
import grpc
import httpx
from starlette.datastructures import State
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.config.config import Config
from gpustack.observability.tracing import trace_channel_credentials
from gpustack.ssl_context import make_ssl_context
from gpustack.utils.atomic_file import write_text_atomically
from gpustack.utils.network import use_proxy_env_for_url

logger = logging.getLogger(__name__)

_OTLP_EXPORT_METHOD = "/opentelemetry.proto.collector.trace.v1.TraceService/Export"
_MAX_MESSAGE_BYTES = 4 * 1024 * 1024
_FORWARD_TIMEOUT_SECONDS = 5.0
_DRAIN_TIMEOUT = 5
_HTTP_TO_GRPC_STATUS = {
    400: grpc.StatusCode.INVALID_ARGUMENT,
    401: grpc.StatusCode.PERMISSION_DENIED,
    403: grpc.StatusCode.PERMISSION_DENIED,
    413: grpc.StatusCode.RESOURCE_EXHAUSTED,
    415: grpc.StatusCode.INVALID_ARGUMENT,
}


TRACE_TOKEN_HEADER = "x-gpustack-trace-token"
TRACE_HEADERS_ENV = "OTEL_EXPORTER_OTLP_TRACES_HEADERS"
_PLATFORM_SERVICES = {"gpustack.server", "gpustack.higress", "gpustack.worker"}


def trace_token(
    headers: Mapping[str, str],
    model_id: Optional[int] = None,
    instance_id: Optional[int] = None,
) -> str:
    """Derive a capability without giving engines the Worker's API credential.

    The Worker API key persists across ordinary restarts. Reissuing it invalidates
    capabilities issued to running exporters. Each capability is restricted to
    one instance, and server-side assignment checks revoke it when the instance
    is deleted or moves to another Worker.
    """
    secret = next((v for k, v in headers.items() if k.lower() == "authorization"), "")
    if not isinstance(secret, str) or not secret:
        raise ValueError("Trace proxy requires a Worker credential")
    identity = "worker" if model_id is None else f"{model_id}:{instance_id}"
    signature = hmac.new(
        secret.encode(), f"gpustack-traces:{identity}".encode(), hashlib.sha256
    ).hexdigest()
    return f"{identity}:{signature}"


def configure_engine_trace_proxy_env(
    env: dict[str, str], headers: Mapping[str, str], model_id: int, instance_id: int
) -> None:
    """Configure authentication and plaintext transport for the local trace proxy."""
    env[TRACE_HEADERS_ENV] = (
        f"{TRACE_TOKEN_HEADER}={trace_token(headers, model_id, instance_id)}"
    )
    # LocalOTLPTraceProxy binds a plaintext loopback gRPC port.
    env["OTEL_EXPORTER_OTLP_TRACES_INSECURE"] = "true"


def authorize_local_traces(
    payload: bytes, token: str, headers: Mapping[str, str]
) -> None:
    """Reject anonymous writers and identity claims outside their capability."""
    if not isinstance(token, str) or not token.isascii() or len(token) > 128:
        raise ValueError("Invalid trace capability")
    if hmac.compare_digest(token, trace_token(headers)):
        # Only the trusted Worker API process receives this capability. The
        # Server still checks every instance in its multi-request batches.
        return
    parts = token.split(":")
    if len(parts) != 3 or not all(
        p.isdecimal() and 0 < int(p) < 2**31 for p in parts[:2]
    ):
        raise ValueError("Invalid trace capability")
    model_id, instance_id = map(int, parts[:2])
    if not hmac.compare_digest(token, trace_token(headers, model_id, instance_id)):
        raise ValueError("Invalid trace capability")
    try:
        batch = ExportTraceServiceRequest.FromString(payload)
    except DecodeError:
        raise ValueError("Invalid trace payload") from None
    for group in batch.resource_spans:
        _authorize_engine_group(group, model_id, instance_id)


def _authorize_engine_group(group, model_id: int, instance_id: int) -> None:
    attributes = {}
    for attr in group.resource.attributes:
        if attr.key not in (
            "service.name",
            "gpustack.model_id",
            "gpustack.engine_instance_id",
        ):
            continue
        if attr.key in attributes:
            raise ValueError("Duplicate trace resource attribute")
        attributes[attr.key] = attr.value.string_value
    if attributes.get("service.name") in _PLATFORM_SERVICES:
        raise ValueError("Engine cannot impersonate a platform service")
    if (
        attributes.get("gpustack.model_id"),
        attributes.get("gpustack.engine_instance_id"),
    ) != (str(model_id), str(instance_id)):
        raise ValueError("Trace resource does not match its capability")
    for scope in group.scope_spans:
        for span in scope.spans:
            claims = {}
            for attr in span.attributes:
                if attr.key in ("gpustack.model_id", "gpustack.model_instance_id"):
                    if attr.key in claims:
                        raise ValueError("Duplicate trace identity")
                    claims[attr.key] = attr.value.int_value
            if claims and claims != {
                "gpustack.model_id": model_id,
                "gpustack.model_instance_id": instance_id,
            }:
                raise ValueError("Trace span does not match its capability")


class _RawOTLPTraceHandler(grpc.GenericRpcHandler):
    """Route OTLP TraceService/Export without deserializing protobuf spans."""

    def __init__(self, export_fn):
        self._handler = grpc.unary_unary_rpc_method_handler(
            export_fn,
            request_deserializer=lambda data: data,
            response_serializer=lambda data: data,
        )

    def service(self, handler_call_details):
        if handler_call_details.method == _OTLP_EXPORT_METHOD:
            return self._handler
        return None


class LocalOTLPTraceProxy:
    """Receive local OTLP/gRPC batches on loopback and POST them to the Server."""

    def __init__(
        self,
        server_url: str,
        headers: Mapping[str, str],
        *,
        port: int = 0,
        port_file: Optional[Path] = None,
        client: Optional[httpx.Client] = None,
        upstream_endpoint: Optional[str] = None,
        tls_dir: Optional[str] = None,
        can_reallocate: Optional[Callable[[], bool]] = None,
    ):
        self._upstream_endpoint = upstream_endpoint
        self._tls_dir = tls_dir
        self._can_reallocate = can_reallocate or (lambda: False)
        self._channel = None
        self._forward = None
        self._ingest_url = f"{server_url.rstrip('/')}/v2/traces/otlp"
        self._headers = {**headers, "Content-Type": "application/x-protobuf"}
        self._requested_port = port
        self._port_file = port_file
        self._owns_client = client is None
        self._client = client
        self._executor: Optional[futures.ThreadPoolExecutor] = None
        self._server: Optional[grpc.Server] = None
        self._endpoint: Optional[str] = None

    @property
    def endpoint(self) -> Optional[str]:
        return self._endpoint

    def start(self) -> str:
        if self._server is not None and self._endpoint is not None:
            return self._endpoint
        port = self._saved_port()
        self._executor = futures.ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="otlp-trace-proxy"
        )
        try:
            server = self._server = grpc.server(
                self._executor,
                maximum_concurrent_rpcs=64,
                options=[
                    ("grpc.max_receive_message_length", _MAX_MESSAGE_BYTES),
                    ("grpc.so_reuseport", 0),
                ],
            )
            server.add_generic_rpc_handlers((_RawOTLPTraceHandler(self._export),))
            bound_port = self._bind_port(server, port)
            if self._upstream_endpoint:
                self._channel = (
                    grpc.secure_channel(
                        self._upstream_endpoint,
                        trace_channel_credentials(self._tls_dir),
                    )
                    if self._tls_dir
                    else grpc.insecure_channel(self._upstream_endpoint)
                )
                self._forward = self._channel.unary_unary(_OTLP_EXPORT_METHOD)
            elif self._client is None:
                self._client = httpx.Client(
                    headers=self._headers,
                    verify=make_ssl_context(),
                    trust_env=use_proxy_env_for_url(self._ingest_url),
                    timeout=_FORWARD_TIMEOUT_SECONDS,
                )
            server.start()
            if not self._requested_port and self._port_file is not None:
                write_text_atomically(self._port_file, f"{bound_port}\n")
        except Exception:
            self.stop()
            raise
        self._endpoint = f"127.0.0.1:{bound_port}"
        logger.info("Started local OTLP trace proxy on %s.", self._endpoint)
        return self._endpoint

    def _saved_port(self) -> int:
        port = self._requested_port
        if not port and self._port_file is not None:
            # Running engines keep their OTLP endpoint across Worker restarts.
            try:
                port = int(self._port_file.read_text(encoding="utf-8"))
                if not 0 < port <= 65535:
                    raise ValueError("Invalid saved trace proxy port")
            except FileNotFoundError:
                pass
            except ValueError:
                if not self._can_reallocate():
                    raise
                logger.warning(
                    "Replacing invalid trace proxy port; no workloads depend on it."
                )
                port = 0
        return port

    def _bind_port(self, server, port: int) -> int:
        try:
            bound_port = server.add_insecure_port(f"127.0.0.1:{port}")
            if not bound_port:
                raise RuntimeError("Failed to bind local OTLP trace proxy on loopback")
        except RuntimeError:
            if self._requested_port or not port or not self._can_reallocate():
                raise
            logger.warning("Saved trace proxy port is occupied; selecting a new port.")
            bound_port = server.add_insecure_port("127.0.0.1:0")
            if not bound_port:
                raise RuntimeError("Failed to bind local OTLP trace proxy on loopback")
        return bound_port

    def stop(self) -> None:
        executor, self._executor = self._executor, None
        if executor is None:
            return
        server, self._server = self._server, None
        self._endpoint = None
        try:
            if server is not None:
                server.stop(grace=1).wait()
        finally:
            # Cancelling an RPC does not interrupt a handler's HTTP request.
            executor.shutdown(wait=True, cancel_futures=True)
            if self._channel is not None:
                self._channel.close()
                self._channel = self._forward = None
            client = self._client
            if self._owns_client and client is not None:
                self._client = None
                client.close()

    def _export(self, request_bytes: bytes, context: grpc.ServicerContext) -> bytes:
        if len(request_bytes) > _MAX_MESSAGE_BYTES:
            context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED, "Trace batch exceeds size limit"
            )
        tokens = [
            value
            for key, value in context.invocation_metadata()
            if key == TRACE_TOKEN_HEADER
        ]
        try:
            if len(tokens) != 1:
                raise ValueError("One trace capability is required")
            authorize_local_traces(request_bytes, tokens[0], self._headers)
        except ValueError as exc:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
        if self._forward is not None:
            try:
                return self._forward(request_bytes, timeout=_FORWARD_TIMEOUT_SECONDS)
            except grpc.RpcError as exc:
                context.abort(exc.code(), "Trace receiver rejected export")
        client = self._client
        if client is None:
            context.abort(grpc.StatusCode.UNAVAILABLE, "Trace proxy is not running")
        try:
            response = client.post(
                self._ingest_url,
                content=request_bytes,
                headers=self._headers,
            )
        except httpx.HTTPError as exc:
            logger.debug("Failed to forward OTLP trace batch to Server: %s", exc)
            context.abort(grpc.StatusCode.UNAVAILABLE, "Server trace ingest failed")
        if 200 <= response.status_code < 300:
            return response.content
        logger.debug(
            "Server trace ingest rejected batch with status %s.", response.status_code
        )
        status_code = _HTTP_TO_GRPC_STATUS.get(
            response.status_code, grpc.StatusCode.UNAVAILABLE
        )
        context.abort(
            status_code,
            f"Server trace ingest returned {response.status_code}",
        )


def _tempo_http_client(directory: Optional[str] = None) -> aiohttp.ClientSession:
    context: ssl.SSLContext | bool = True
    if directory:
        path = Path(directory)
        context = ssl.create_default_context(cafile=str(path / "ca.crt"))
        context.load_cert_chain(path / "client.crt", path / "client.key")
    return aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=context))


async def serve_trace_ingest(cfg: Config) -> None:
    """Run the supervised OTLP receiver after the API has migrated the database."""
    from gpustack.server.init_db import connect_db

    await connect_db(cfg.get_database_url())
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, stop.set)
    try:
        async with trace_ingestion(State(), cfg, standalone=True):
            await stop.wait()
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


@asynccontextmanager
async def trace_ingestion(
    state: State, cfg: Config, *, standalone: bool = False
) -> AsyncIterator[None]:
    """The HTTP client, gRPC receiver and writer must have the same owner."""
    if not standalone and cfg.use_trace_ingest_service():
        # Only the API server authenticates Workers and verifies workload
        # ownership. Forward accepted spans through the same receiver as the gateway.
        async with grpc.aio.secure_channel(
            cfg.server_trace_endpoint,
            trace_channel_credentials(cfg.get_trace_receiver_tls_dir()),
        ) as channel:
            state.trace_grpc_export = channel.unary_unary(_OTLP_EXPORT_METHOD)
            try:
                yield
            finally:
                state.trace_grpc_export = None
        return

    client = None
    if cfg.get_trace_ingest_url():
        client = _tempo_http_client(cfg.get_trace_tls_dir())
        state.tempo_ingest_client = client
    try:
        async with trace_receiver(state, cfg, standalone=standalone):
            yield
    finally:
        if client is not None:
            state.tempo_ingest_client = None
            await client.close()


async def forward_trace_batch(
    state: State,
    ingest_url: Optional[str],
    payload: bytes,
    *,
    batch: Optional[ExportTraceServiceRequest] = None,
    encoding: str = "",
) -> tuple[int, bytes, str]:
    """Forward once, then index the same accepted spans for either OTLP transport."""
    media_type = "application/x-protobuf"
    if ingest_url and not getattr(state, "trace_grpc_export", None):
        client = getattr(state, "tempo_ingest_client", None)
        if client is None:
            raise ServiceUnavailableException("Trace ingest client is unavailable")
        headers = {"Content-Type": media_type}
        if encoding:
            headers["Content-Encoding"] = encoding
        async with client.post(
            ingest_url,
            data=payload,
            headers=headers,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=_FORWARD_TIMEOUT_SECONDS),
        ) as response:
            body = await response.read()
            status = response.status
            media_type = (
                response.headers.get("Content-Type", media_type)
                .partition(";")[0]
                .strip()
                or media_type
            )
    else:
        # The Worker API has already decoded and authorized any compressed input.
        if encoding and batch is not None:
            payload = await asyncio.to_thread(batch.SerializeToString)
        # Shutdown can clear the exporter while the batch is being prepared.
        export = getattr(state, "trace_grpc_export", None)
        if export is None:
            raise ServiceUnavailableException("Trace ingest client is unavailable")
        body = await export(payload, timeout=_FORWARD_TIMEOUT_SECONDS)
        status = 200
    if 200 <= status < 300:
        result = ExportTraceServiceResponse.FromString(body)
        index = getattr(state, "trace_index", None)
        if index is not None:
            await index.accept(batch if batch is not None else payload, result)
    return status, body, media_type


def _bind_trace_receiver(cfg: Config, export: Callable) -> Optional[grpc.aio.Server]:
    from gpustack.observability.tempo import prepare_tempo_credentials

    tls = Path(cfg.get_trace_receiver_tls_dir())
    host = cfg.builtin_tempo_otlp_listen_address
    if not cfg.use_builtin_tempo():
        # Only Helm accepts connections from a separate gateway pod.
        host = "0.0.0.0" if cfg.trace_receiver_tls_dir else "127.0.0.1"
        if not cfg.trace_receiver_tls_dir:
            prepare_tempo_credentials(tls, host)
    credentials = grpc.ssl_server_credentials(
        [((tls / "server.key").read_bytes(), (tls / "server.crt").read_bytes())],
        root_certificates=(tls / "ca.crt").read_bytes(),
        require_client_auth=True,
    )
    if ":" in host:
        host = f"[{host}]"
    server = grpc.aio.server(
        maximum_concurrent_rpcs=64, options=[("grpc.so_reuseport", 0)]
    )
    server.add_generic_rpc_handlers((_RawOTLPTraceHandler(export),))
    address = f"{host}:{cfg.trace_receiver_port}"
    try:
        bound_port = server.add_secure_port(address, credentials)
    except RuntimeError:
        bound_port = 0
    if not bound_port:
        logger.warning(
            "Cannot bind OTLP receiver at %s. Trace collection is unavailable.",
            address,
        )
        return None
    return server


@asynccontextmanager
async def trace_receiver(
    state: State, cfg: Config, *, standalone: bool = False
) -> AsyncIterator[None]:
    """Use one index for managed traces, regardless of the upstream receiver."""
    if not cfg.use_trace_index():
        yield
        return

    from gpustack.observability.trace_search import TraceIndex

    ingest_url = cfg.get_trace_ingest_url()

    async def export(payload: bytes, context: grpc.aio.ServicerContext) -> bytes:
        try:
            status, body, _ = await forward_trace_batch(state, ingest_url, payload)
        except grpc.aio.AioRpcError as exc:
            await context.abort(exc.code(), "Trace receiver rejected export")
        except (
            aiohttp.ClientError,
            asyncio.TimeoutError,
            DecodeError,
            ServiceUnavailableException,
        ):
            await context.abort(grpc.StatusCode.UNAVAILABLE, "Tempo export failed")
        if not 200 <= status < 300:
            code = _HTTP_TO_GRPC_STATUS.get(status, grpc.StatusCode.UNAVAILABLE)
            if status == 413:
                code = grpc.StatusCode.INVALID_ARGUMENT
            await context.abort(code, f"Tempo returned {status}")
        return body

    server = _bind_trace_receiver(cfg, export)
    if standalone and server is None:
        # Let s6 retry without interrupting the API or usage accounting.
        raise RuntimeError("Cannot start the trace receiver")
    index = TraceIndex()
    state.trace_index = index
    writer = asyncio.create_task(index.run())
    cleanup = asyncio.create_task(index.cleanup())
    channel = None
    try:
        if not ingest_url:
            upstream_tls = cfg.get_trace_tls_dir()
            channel = (
                grpc.aio.secure_channel(
                    cfg.trace_otlp_endpoint, trace_channel_credentials(upstream_tls)
                )
                if upstream_tls
                else grpc.aio.insecure_channel(cfg.trace_otlp_endpoint)
            )
            state.trace_grpc_export = channel.unary_unary(_OTLP_EXPORT_METHOD)
        if server is not None:
            await server.start()
        yield
    finally:
        if server is not None:
            await server.stop(grace=5)
        if channel is not None:
            state.trace_grpc_export = None
            await channel.close()
        state.trace_index = None
        index.stopped.set()
        cleanup.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup
        try:
            await asyncio.wait_for(writer, timeout=_DRAIN_TIMEOUT)
        except asyncio.TimeoutError:
            logger.warning("Timed out flushing the trace index during shutdown")
