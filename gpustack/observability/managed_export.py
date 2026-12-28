"""Authenticated local OTLP bridges for Server and standalone Worker Alloy."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import hmac
import logging
import os
import ssl
from time import monotonic
from typing import TYPE_CHECKING, AsyncIterator, Awaitable, Callable, Optional

from aiohttp import web
import httpx

from gpustack.config.config import Config
from gpustack.observability.otlp_export import send_batch
from gpustack.server.db import async_session
from gpustack.server.settings.reader import OnlineSettingPoller
from gpustack.ssl_context import resolve_ca_bundle
from gpustack.utils.path_security import resolve_safe_path
from gpustack.utils.url_security import make_ssrf_request_hook, validate_http_url

if TYPE_CHECKING:
    from gpustack.client import ClientSet

logger = logging.getLogger(__name__)

_WARNING_INTERVAL = 60
_MAX_IN_FLIGHT = 4
_MAX_BYTES = 4 * 1024 * 1024
_REFRESH_SECONDS = 5
_PROTOBUF = "application/x-protobuf"
_ROUTES = {"/v1/traces": "trace_export", "/v1/logs": "log_export"}


class _Signal(OnlineSettingPoller[dict]):
    """One revision and bounded in-flight sends. Never queue across destinations."""

    def __init__(self, key: str):
        super().__init__(
            key,
            _REFRESH_SECONDS,
            session_factory=async_session,
            on_stop=self._cancel_sends,
            on_warning=lambda message: self._warn(f"{message} Forwarding stopped."),
        )
        self.sends = set()
        self.receiving = 0
        self.destination = object()
        self._next_warning = {}

    async def _read(self, session, cfg):
        from gpustack.server.settings.service import read_online

        online = await read_online(session, cfg, self.key)
        if online is None:
            return None
        revision, value = online
        return revision, value if value["enabled"] else None

    def _warn(self, message: str) -> None:
        # Collector errors can contain endpoints, credentials and payload data.
        # Log only fixed messages, independently throttled by signal and cause.
        now = monotonic()
        if now >= self._next_warning.get(message, 0):
            self._next_warning[message] = now + _WARNING_INTERVAL
            logger.warning("Managed %s: %s", self.key, message)

    async def _cancel_sends(self) -> None:
        # Invalidate Worker requests still reading or verifying their payload,
        # even if the same revision is reloaded after a settings read failure.
        self.destination = object()
        pending = list(self.sends)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def _send(self, value: dict, payload: bytes) -> None:
        try:
            await send_batch(self.key, value, payload)
        except Exception:
            self._warn("Collector delivery failed. Batch dropped.")

    async def receive(self, request: web.Request) -> web.Response:
        # Acknowledge the local copy only. Never block Tempo on an external
        # collector or cause Alloy to retry stale data after a target switch.
        await self.consume(request.read)
        return web.Response(body=b"", content_type=_PROTOBUF)

    async def consume(self, read: Callable[[], Awaitable[bytes]]) -> None:
        value = self.value
        revision = self.revision
        if not value or not value["enabled"]:
            return
        if len(self.sends) + self.receiving >= _MAX_IN_FLIGHT:
            self._warn("In-flight limit reached. Batch dropped.")
            return
        self.receiving += 1
        try:
            async with asyncio.timeout(5):
                payload = await read()
        finally:
            self.receiving -= 1
        if value is self.value and revision == self.revision and payload:
            if len(payload) > _MAX_BYTES:
                self._warn("Oversized batch dropped.")
                return
            task = asyncio.create_task(self._send(value, payload))
            self.sends.add(task)
            task.add_done_callback(self.sends.discard)


_active = {}


def is_forwarder_available(cfg: Config, key: str) -> bool:
    """Whether this Server has started a local bridge for this signal."""
    return (id(cfg), key) in _active


def log_destination(cfg: Config) -> Optional[object]:
    """Capture the current activation without retaining settings or credentials."""
    signal = _active.get((id(cfg), "log_export"))
    if signal and signal.value and signal.value["enabled"]:
        return signal.destination
    return None


def is_log_forwarding(cfg: Config) -> bool:
    """Report the active local destination, independent of delivery results."""
    return log_destination(cfg) is not None


async def ingest_worker_logs(
    cfg: Config, payload: bytes, *, destination: Optional[object]
) -> bool:
    """Accept an authorized, ownership-checked and redacted Worker batch."""
    signal = _active.get((id(cfg), "log_export"))
    if signal is None:
        return False
    if destination is not signal.destination:
        # Acknowledge stale batches so the Worker won't retry them against a new target.
        return True

    async def read() -> bytes:
        return payload

    await signal.consume(read)
    return True


def _application(signals: dict, token: str) -> web.Application:
    if not token or not token.isascii() or not token.isprintable():
        raise ValueError("Managed telemetry requires a local token")
    expected = f"Bearer {token}".encode()

    async def receive(request: web.Request) -> web.Response:
        supplied = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(supplied, expected):
            raise web.HTTPUnauthorized()
        encoding = request.headers.get("Content-Encoding", "").strip().lower()
        if request.content_type != _PROTOBUF or encoding not in ("", "identity"):
            raise web.HTTPUnsupportedMediaType()
        return await signals[request.path].receive(request)

    app = web.Application(client_max_size=_MAX_BYTES + 1)
    for path in signals:
        app.router.add_post(path, receive)
    return app


@asynccontextmanager
async def managed_exports(
    cfg: Config,
    *,
    port: int,
    token: str,
) -> AsyncIterator[None]:
    """Serve only local Alloy copies of the configured signals."""
    signals = {
        path: _Signal(key)
        for path, key in _ROUTES.items()
        if getattr(cfg, f"managed_{key}")
    }
    if not signals:
        yield
        return
    if _active:
        raise RuntimeError("Managed telemetry is already running")
    runner = web.AppRunner(
        _application(signals, token),
        access_log=None,
        auto_decompress=False,
        shutdown_timeout=5,
    )
    tasks = []
    try:
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        for signal in signals.values():
            _active[(id(cfg), signal.key)] = signal
            tasks.append(asyncio.create_task(signal.run(cfg)))
        yield
    finally:
        _active.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*(signal.stop() for signal in signals.values()))
        await runner.cleanup()


def _deployment_token() -> str:
    run_dir = os.getenv("GPUSTACK_RUN_DIR") or "/run/gpustack"
    directory = resolve_safe_path("logging", run_dir, allow_base_itself=False)
    path = resolve_safe_path("managed-token", directory, allow_base_itself=False)
    if not path.is_file():
        raise ValueError("Missing managed telemetry token")
    with path.open("rb") as stream:
        raw = stream.read(4097)
    if not raw or len(raw) > 4096 or any(c < 33 or c > 126 for c in raw):
        raise ValueError("Invalid managed telemetry token")
    return raw.decode("ascii")


@asynccontextmanager
async def deployment_exports(cfg: Config) -> AsyncIterator[None]:
    """Start only the configured local copies, isolated from primary inference."""
    if not cfg.managed_trace_export and not cfg.managed_log_export:
        yield
        return

    async with AsyncExitStack() as stack:
        try:
            await stack.enter_async_context(
                managed_exports(
                    cfg,
                    port=19318,
                    token=_deployment_token(),
                )
            )
        except (OSError, ValueError):
            logger.error(
                "Managed telemetry bridge unavailable. Check the local token and listener."
            )
        yield


class _LogProxy:
    def __init__(self, client: httpx.AsyncClient, url: str):
        self.client = client
        self.url = url
        self.slots = asyncio.Semaphore(_MAX_IN_FLIGHT)

    async def receive(self, request: web.Request) -> web.Response:
        if self.slots.locked():
            raise web.HTTPTooManyRequests()
        try:
            async with self.slots, asyncio.timeout(5):
                body = await request.read()
                if len(body) > _MAX_BYTES:
                    raise web.HTTPRequestEntityTooLarge(
                        max_size=_MAX_BYTES, actual_size=len(body)
                    )
                # No buffering or retries across changes to the Server destination.
                async with self.client.stream("POST", self.url, content=body) as reply:
                    if reply.status_code != 200:
                        raise web.HTTPBadGateway()
        except (httpx.HTTPError, OSError, ValueError):
            raise web.HTTPBadGateway() from None
        return web.Response(body=b"", content_type=_PROTOBUF)


@asynccontextmanager
async def worker_log_proxy(cfg: Config, clientset: "ClientSet") -> AsyncIterator[None]:
    """Use only the registered Worker identity, never the bootstrap token."""
    async with AsyncExitStack() as stack:
        try:
            server = cfg.server_url
            validate_http_url(
                server,
                allowed_schemes=("https",),
                allow_query=False,
                allow_fragment=False,
            )
            auth = clientset.headers.get("Authorization", "")
            if (
                clientset.base_url != server
                or not auth.startswith("Bearer ")
                or not auth[7:]
            ):
                raise ValueError("Worker client is not bound to this Server")
            token = _deployment_token()
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    headers={"Authorization": auth, "Content-Type": _PROTOBUF},
                    verify=ssl.create_default_context(cafile=resolve_ca_bundle()),
                    follow_redirects=False,
                    trust_env=False,
                    timeout=5,
                    event_hooks={
                        "request": [make_ssrf_request_hook(allowed_schemes=("https",))]
                    },
                )
            )
            proxy = _LogProxy(client, f"{server.rstrip('/')}/v2/logs/otlp")
            app = _application({"/v1/logs": proxy}, token)
            runner = web.AppRunner(
                app, access_log=None, auto_decompress=False, shutdown_timeout=5
            )
            await runner.setup()
            stack.push_async_callback(runner.cleanup)
            await web.TCPSite(runner, "127.0.0.1", 19318).start()
        except (OSError, ValueError):
            await stack.aclose()
            logger.warning(
                "Worker log forwarding unavailable. Check the registered HTTPS Server, "
                "local token and listener."
            )
        yield
