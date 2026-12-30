import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

from aiohttp import web
from aiohttp.test_utils import make_mocked_request
import httpx
import pytest

from gpustack.config.config import Config
from gpustack.observability import managed_export as managed
from gpustack.server.settings import service
from gpustack.utils import url_security


async def _ingest(cfg, payload):
    return await managed.ingest_worker_logs(
        cfg, payload, destination=managed.log_destination(cfg)
    )


@pytest.fixture
def online(monkeypatch):
    read = AsyncMock()
    monkeypatch.setattr(managed, "async_session", AsyncMock)
    monkeypatch.setattr(service, "read_online", read)
    return read


@pytest.mark.asyncio
async def test_bridge_availability_survives_read_failure_and_disable(
    monkeypatch, config, online, caplog
):
    cfg = config.model_copy(
        update={"managed_log_export": True, "managed_trace_export": True}
    )
    monkeypatch.setattr(web, "TCPSite", Mock(return_value=Mock(start=AsyncMock())))
    online.return_value = (3, {"enabled": True})
    async with managed.managed_exports(cfg, port=19318, token="local"):
        assert managed.is_forwarder_available(cfg, "log_export")
        assert not managed.is_forwarder_available(cfg.model_copy(), "log_export")
        assert not managed.is_log_forwarding(cfg)
        await asyncio.sleep(0)
        assert managed.is_log_forwarding(cfg)
        logs = managed._active[id(cfg), "log_export"]
        trace = managed._active[id(cfg), "trace_export"]
        online.side_effect = ValueError("secret")
        await logs.refresh(cfg)
        assert managed.is_forwarder_available(cfg, "log_export")
        assert not managed.is_log_forwarding(cfg)
        assert trace.revision == 3 and trace.value["enabled"]
        assert "secret" not in caplog.text
        online.side_effect = None
        for revision, enabled, forwarding in [
            (2, True, False),
            (3, True, True),
            (4, False, False),
        ]:
            online.return_value = (revision, {"enabled": enabled})
            await logs.refresh(cfg)
            assert managed.is_log_forwarding(cfg) == forwarding
        assert managed.is_forwarder_available(cfg, "log_export")
        online.return_value = None
        await trace.refresh(cfg)
        assert trace.value is None
    assert not managed.is_forwarder_available(cfg, "log_export")


@pytest.mark.asyncio
async def test_send_failures_are_isolated_throttled_and_redacted(
    monkeypatch, config, online, caplog
):
    signal = managed._Signal("log_export")
    monkeypatch.setitem(managed._active, (id(config), signal.key), signal)
    online.return_value = (1, {"enabled": True, "authorization": "secret"})
    await signal.refresh(config)
    clock = Mock(return_value=1)
    monkeypatch.setattr(managed, "monotonic", clock)
    send = AsyncMock(side_effect=ValueError("secret"))
    monkeypatch.setattr(managed, "send_batch", send)
    for now in (1, 2, 1 + managed._WARNING_INTERVAL):
        clock.return_value = now
        assert await _ingest(config, b"sensitive")
        await asyncio.gather(*signal.sends)
    assert send.await_count == 3
    assert caplog.text.count("Collector delivery failed") == 2
    assert "secret" not in caplog.text and "sensitive" not in caplog.text
    assert managed.is_log_forwarding(config)


@pytest.mark.asyncio
async def test_receiving_old_payload_does_not_switch_destinations(
    monkeypatch, config, online
):
    signal = managed._Signal("log_export")
    signal.value = {"enabled": True}
    signal.revision = 1
    online.return_value = (2, {"enabled": True})

    async def read():
        await signal.refresh(config)
        return b"old payload"

    send = AsyncMock()
    monkeypatch.setattr(managed, "send_batch", send)
    await signal.receive(Mock(read=read))
    assert signal.revision == 2 and not signal.sends
    send.assert_not_called()


@pytest.mark.asyncio
async def test_only_authorized_uncompressed_protobuf_reaches_local_bridge():
    signal = Mock(receive=AsyncMock(return_value=web.Response()))
    app = managed._application({"/v1/logs": signal}, "token")
    headers = {"Content-Type": "application/x-protobuf"}

    async def submit():
        request = make_mocked_request("POST", "/v1/logs", headers=headers)
        route = await app.router.resolve(request)
        return await route.handler(request)

    with pytest.raises(web.HTTPUnauthorized):
        await submit()
    headers["Authorization"] = "Bearer token"
    headers["Content-Encoding"] = "gzip"
    with pytest.raises(web.HTTPUnsupportedMediaType):
        await submit()
    headers.pop("Content-Encoding")
    assert (await submit()).status == 200
    signal.receive.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "trace, logs", [(False, False), (True, False), (False, True), (True, True)]
)
async def test_deployment_starts_only_requested_routes(
    monkeypatch, config, online, tmp_path, trace, logs
):
    cfg = config.model_copy(
        update={"managed_trace_export": trace, "managed_log_export": logs}
    )
    token = tmp_path / "logging" / "managed-token"
    token.parent.mkdir()
    token.write_text("fixture-token")
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path))
    listen = Mock(return_value=Mock(start=AsyncMock()))
    monkeypatch.setattr(web, "TCPSite", listen)
    reader = Mock(wraps=managed._deployment_token)
    monkeypatch.setattr(managed, "_deployment_token", reader)
    online.return_value = None
    async with managed.deployment_exports(cfg):
        assert managed.is_forwarder_available(cfg, "log_export") == logs
        assert managed.is_forwarder_available(cfg, "trace_export") == trace
        assert not managed.is_log_forwarding(cfg)
        if not trace and not logs:
            reader.assert_not_called()
            listen.assert_not_called()
            assert not managed._active
            return
        reader.assert_called_once_with()
        runner, host, port = listen.call_args.args
        assert (host, port) == ("127.0.0.1", 19318)
        assert runner._shutdown_timeout == 5
        paths = {route.resource.canonical for route in runner.app.router.routes()}
        assert ("/v1/traces" in paths) == trace
        assert ("/v1/logs" in paths) == logs
        await asyncio.sleep(0)
        assert {(id(cfg), call.args[2]) for call in online.await_args_list} == set(
            managed._active
        )
        assert len(managed._active) == int(trace) + int(logs)
        assert await _ingest(cfg, b"") == logs
    assert not managed._active


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["missing", "escape", "nonascii", "whitespace"])
async def test_unavailable_token_does_not_expose_data_or_open_listener(
    monkeypatch, config, tmp_path, caplog, problem
):
    cfg = config.model_copy(update={"managed_log_export": True})
    run = tmp_path / "run"
    path = run / "logging" / "managed-token"
    path.parent.mkdir(parents=True)
    if problem == "escape":
        outside = tmp_path / "outside"
        outside.write_text("sensitive")
        path.symlink_to(outside)
    elif problem != "missing":
        path.write_bytes(b"sensitive" + (b"\xff" if problem == "nonascii" else b"\n"))
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(run))
    listen = Mock()
    monkeypatch.setattr(web, "TCPSite", listen)
    async with managed.deployment_exports(cfg):
        assert not managed.is_forwarder_available(cfg, "log_export")
        assert not await _ingest(cfg, b"unavailable")
        listen.assert_not_called()
    assert "sensitive" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("transition", ["enable", "disable", "recover", "restart"])
async def test_worker_batch_is_bound_to_one_log_activation(
    monkeypatch, config, online, transition
):
    signal = managed._Signal("log_export")
    key = (id(config), signal.key)
    monkeypatch.setitem(managed._active, key, signal)
    send = AsyncMock()
    monkeypatch.setattr(managed, "send_batch", send)
    online.return_value = (1, {"enabled": transition != "enable"})
    await signal.refresh(config)
    destination = managed.log_destination(config)

    if transition == "restart":
        signal = managed._Signal("log_export")
        monkeypatch.setitem(managed._active, key, signal)
    elif transition == "recover":
        online.side_effect = ValueError()
        await signal.refresh(config)
        assert managed.log_destination(config) is None
        online.side_effect = None
    else:
        online.return_value = (2, {"enabled": transition == "enable"})
    await signal.refresh(config)
    assert managed.log_destination(config) is not destination
    assert await managed.ingest_worker_logs(config, b"stale", destination=destination)
    assert not signal.sends
    send.assert_not_called()
    if transition != "disable":
        assert await _ingest(config, b"fresh")
        await asyncio.gather(*signal.sends)
        send.assert_awaited_once_with("log_export", online.return_value[1], b"fresh")


@pytest.mark.asyncio
@pytest.mark.parametrize("disable", [False, True])
async def test_trusted_worker_logs_share_limits_switch_and_disable(
    monkeypatch, config, online, disable
):
    signal = managed._Signal("log_export")
    monkeypatch.setitem(managed._active, (id(config), signal.key), signal)
    assert not await _ingest(config.model_copy(), b"not-local")
    online.return_value = (1, {"enabled": True, "endpoint": "old"})
    await signal.refresh(config)
    wait = asyncio.Event()

    async def slow(*args):
        await wait.wait()

    send = AsyncMock(side_effect=slow)
    monkeypatch.setattr(managed, "send_batch", send)
    await signal.receive(Mock(read=AsyncMock(return_value=b"local")))
    for _ in range(managed._MAX_IN_FLIGHT):
        assert await _ingest(config, b"worker")
    await asyncio.sleep(0)
    assert send.await_count == managed._MAX_IN_FLIGHT
    pending = list(signal.sends)
    online.return_value = (2, {"enabled": not disable, "endpoint": "next"})
    await signal.refresh(config)
    assert all(task.cancelled() for task in pending)
    if disable:
        assert await _ingest(config, b"disabled")
        assert not signal.sends
        online.return_value = (3, {"enabled": True, "endpoint": "new"})
        await signal.refresh(config)
    wait.set()
    assert await _ingest(config, b"worker-new")
    await asyncio.gather(*signal.sends)
    send.assert_awaited_with("log_export", online.return_value[1], b"worker-new")
    assert await _ingest(config, b"x" * (managed._MAX_BYTES + 1))
    assert not signal.sends
    assert send.await_count == managed._MAX_IN_FLIGHT + 1


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    token = tmp_path / "logging" / "managed-token"
    token.parent.mkdir()
    token.write_text("local-secret")
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        server_url="https://trusted.test/base",
        token="registration-secret",
        managed_log_export=True,
        disable_tracing=True,
        gateway_mode="disabled",
    )
    clientset = SimpleNamespace(
        headers={"Authorization": "Bearer worker-key", "X-Other": "private"},
        base_url=cfg.server_url,
    )
    site = Mock(return_value=Mock(start=AsyncMock()))
    monkeypatch.setattr(web, "TCPSite", site)
    check = AsyncMock()
    monkeypatch.setattr(url_security, "async_check_host_addresses", check)
    calls = []

    def handler(request):
        calls.append(request)
        if request.content == b"redirect":
            return httpx.Response(307, headers={"location": "https://other.test/"})
        return httpx.Response(200)

    clients = []
    client = httpx.AsyncClient

    def make_client(**kwargs):
        result = client(transport=httpx.MockTransport(handler), **kwargs)
        clients.append(result)
        return result

    monkeypatch.setattr(httpx, "AsyncClient", make_client)
    return SimpleNamespace(
        cfg=cfg,
        clientset=clientset,
        site=site,
        calls=calls,
        check=check,
        clients=clients,
    )


async def _submit(app, body, authorization="Bearer local-secret"):
    headers = {"Authorization": authorization, "Content-Type": "application/x-protobuf"}
    request = make_mocked_request("POST", "/v1/logs", headers=headers)
    request.read = AsyncMock(return_value=body)
    route = await app.router.resolve(request)
    return await route.handler(request)


@pytest.mark.asyncio
async def test_local_auth_does_not_cross_server_boundary(deployment):
    d = deployment
    async with managed.worker_log_proxy(d.cfg, d.clientset):
        assert d.site.call_args.args[1:] == ("127.0.0.1", 19318)
        app = d.site.call_args.args[0].app
        with pytest.raises(web.HTTPUnauthorized):
            await _submit(app, b"not allowed", "Bearer registration-secret")
        with pytest.raises(web.HTTPRequestEntityTooLarge):
            await _submit(app, b"x" * (managed._MAX_BYTES + 1))
        assert not d.calls
        with pytest.raises(web.HTTPBadGateway):
            await _submit(app, b"redirect")
        assert (await _submit(app, b"logs")).status == 200
        assert len(d.calls) == 2
        request = d.calls[-1]
        assert str(request.url) == "https://trusted.test/base/v2/logs/otlp"
        assert request.headers["Authorization"] == "Bearer worker-key"
        assert "X-Other" not in request.headers
        assert request.content == b"logs"
        assert d.check.await_count == 2
        assert {route.resource.canonical for route in app.router.routes()} == {
            "/v1/logs"
        }
        d.check.side_effect = ValueError("blocked")
        with pytest.raises(web.HTTPBadGateway):
            await _submit(app, b"blocked")
        assert len(d.calls) == 2
    assert d.clients[0].is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server",
    ["http://trusted.test", "https://other.test", "https://user:password@trusted.test"],
)
async def test_refuse_insecure_or_retargeted_server(deployment, caplog, server):
    d = deployment
    d.cfg.server_url = server
    async with managed.worker_log_proxy(d.cfg, d.clientset):
        d.site.assert_not_called()
    assert not d.clients
    assert "password" not in caplog.text and "worker-key" not in caplog.text


@pytest.mark.asyncio
async def test_bind_error_closes_client_and_does_not_abort_worker(deployment, caplog):
    d = deployment
    d.site.return_value.start.side_effect = OSError("private")
    async with managed.worker_log_proxy(d.cfg, d.clientset):
        assert d.clients[0].is_closed
    assert "private" not in caplog.text


@pytest.mark.asyncio
async def test_worker_lifespan_owns_listener_and_client(deployment, monkeypatch):
    from gpustack.worker import worker as runtime

    d = deployment
    worker = runtime.Worker.__new__(runtime.Worker)
    worker._config = d.cfg
    worker._is_embedded = False
    worker._address = "127.0.0.1"
    worker._serve_manager = MagicMock()
    worker._clientset = d.clientset
    worker._trace_proxy = None
    worker._set_api_tracer = AsyncMock()
    server = MagicMock()
    server.return_value.serve = AsyncMock()
    monkeypatch.setattr(runtime.uvicorn, "Server", server)
    monkeypatch.setattr(runtime, "setup_logging", Mock())
    await worker._serve_apis()
    app = server.call_args.args[0].app
    async with app.router.lifespan_context(app):
        runner = d.site.call_args.args[0]
        assert not d.clients[0].is_closed
        assert runner.server is not None
    assert runner.server is None and d.clients[0].is_closed
