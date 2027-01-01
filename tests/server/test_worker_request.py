import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from yarl import URL

from gpustack.server import worker_request


def _worker():
    return SimpleNamespace(
        id=1,
        ip="10.0.0.5",
        advertise_address=None,
        port=10150,
        token="secret-token",
        get_proxy_address=lambda: None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timeout_in_second", "expected_attempt_timeout"),
    [
        (20, 5),
        (10, 5),
        (3, 3),
    ],
)
async def test_is_worker_reachable_uses_bounded_per_attempt_timeout(
    timeout_in_second, expected_attempt_timeout
):
    captured = {}

    async def fake_request(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(status=200, close=Mock())

    client = SimpleNamespace(request=AsyncMock(side_effect=fake_request))
    reachable = await worker_request.is_worker_reachable(
        worker=_worker(),
        proxy_client=client,
        no_proxy_client=client,
        timeout_in_second=timeout_in_second,
        retry_interval_in_second=0,
    )

    assert reachable is True
    assert captured["timeout"].total == pytest.approx(expected_attempt_timeout, abs=0.2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "timeout_in_second",
        "retry_interval_in_second",
        "expected_attempts",
        "expected_sleeps",
        "expected_elapsed",
    ),
    [
        (10, 3, [5, 2], [3], 10.0),
        (7, 3, [5], [], 5.0),
        (7, 0, [5, 2], [0], 7.0),
    ],
)
async def test_is_worker_reachable_respects_total_timeout_budget(
    monkeypatch,
    timeout_in_second,
    retry_interval_in_second,
    expected_attempts,
    expected_sleeps,
    expected_elapsed,
):
    """Per-attempt timeouts and retry sleeps must stay within the total
    deadline, avoid tail sleeps when no retry fits, and still retry when
    retry_interval_in_second is zero."""
    start = 100.0
    now = start
    attempt_timeouts = []
    sleeps = []

    def fake_monotonic():
        return now

    async def fake_request(**kwargs):
        nonlocal now
        t = kwargs["timeout"].total
        attempt_timeouts.append(t)
        now += t
        raise asyncio.TimeoutError()

    async def fake_sleep(seconds):
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    monkeypatch.setattr(
        worker_request, "time", SimpleNamespace(monotonic=fake_monotonic)
    )
    monkeypatch.setattr(
        worker_request,
        "asyncio",
        SimpleNamespace(sleep=fake_sleep, wait_for=asyncio.wait_for),
    )

    client = SimpleNamespace(request=AsyncMock(side_effect=fake_request))
    reachable = await worker_request.is_worker_reachable(
        worker=_worker(),
        proxy_client=client,
        no_proxy_client=client,
        timeout_in_second=timeout_in_second,
        retry_interval_in_second=retry_interval_in_second,
    )

    assert reachable is False
    assert attempt_timeouts == expected_attempts
    assert sleeps == expected_sleeps
    assert now - start == expected_elapsed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "timeout_in_second", "retry_interval_in_second"),
    [
        (100.7, 5, 3),
        (100.3, 20, 3),
    ],
)
async def test_is_worker_reachable_avoids_aiohttp_timeout_ceil_overshoot(
    monkeypatch, start, timeout_in_second, retry_interval_in_second
):
    """Per-attempt ClientTimeout must not trigger aiohttp's whole-second
    ceiling rounding at the 5-second default threshold, keeping each attempt
    and total elapsed time within the requested deadline."""
    from aiohttp.helpers import TimeoutHandle

    now = start
    attempt_durations = []

    class _FakeLoop:
        def time(self):
            return now

        def call_at(self, when, callback):
            return SimpleNamespace(when=when, callback=callback)

    fake_loop = _FakeLoop()

    async def fake_request(**kwargs):
        nonlocal now
        timeout = kwargs["timeout"]
        before = now
        handle = TimeoutHandle(
            fake_loop, timeout.total, ceil_threshold=timeout.ceil_threshold
        )
        timer_handle = handle.start()
        now = timer_handle.when
        attempt_durations.append((timeout.total, now - before))
        raise asyncio.TimeoutError()

    async def fake_sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(worker_request, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(
        worker_request,
        "asyncio",
        SimpleNamespace(sleep=fake_sleep, wait_for=asyncio.wait_for),
    )

    client = SimpleNamespace(request=AsyncMock(side_effect=fake_request))
    reachable = await worker_request.is_worker_reachable(
        worker=_worker(),
        proxy_client=client,
        no_proxy_client=client,
        timeout_in_second=timeout_in_second,
        retry_interval_in_second=retry_interval_in_second,
    )

    assert reachable is False
    assert now - start == pytest.approx(timeout_in_second)
    for requested, actual in attempt_durations:
        assert actual == pytest.approx(requested)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected_fragment"),
    [
        (asyncio.TimeoutError(), "TimeoutError"),
        (RuntimeError("connection reset"), "RuntimeError: connection reset"),
    ],
)
async def test_worker_request_logs_exception_type_even_when_message_is_empty(
    caplog, exc, expected_fragment
):
    client = SimpleNamespace(request=AsyncMock(side_effect=exc))

    with caplog.at_level("ERROR", logger=worker_request.__name__):
        with pytest.raises(type(exc)):
            await worker_request.request_to_worker(
                worker=_worker(),
                method="GET",
                path="healthz",
                proxy_client=client,
                no_proxy_client=client,
            )

    assert expected_fragment in caplog.text


@pytest.mark.parametrize(
    ("ip", "advertise_address", "proxy_address", "expected"),
    [
        ("10.0.0.5", None, None, "http://10.0.0.5:10150/healthz"),
        ("fd00::10", None, None, "http://[fd00::10]:10150/healthz"),
        ("10.0.0.5", "2001:db8::5", None, "http://[2001:db8::5]:10150/healthz"),
        (
            "10.0.0.5",
            "worker.example.com",
            None,
            "http://worker.example.com:10150/healthz",
        ),
        # A tunneled worker is dialed at its own ip, behind the server's proxy.
        (
            "fd00::10",
            "2001:db8::5",
            "http://10.0.0.1:30079",
            "http://[fd00::10]:10150/healthz",
        ),
    ],
)
def test_build_url_brackets_ipv6_worker_address(
    ip, advertise_address, proxy_address, expected
):
    worker = SimpleNamespace(
        ip=ip,
        advertise_address=advertise_address,
        port=10150,
        get_proxy_address=lambda: proxy_address,
    )

    url = worker_request._build_url(worker, "/healthz")

    assert url == expected
    assert URL(url).port == 10150


@pytest.mark.parametrize(
    ("ip", "advertise_address", "port", "proxy_address"),
    [
        ("10.0.0.5", "127.0.0.1:15000/config_dump#", 10150, None),
        ("10.0.0.5", "127.0.0.1", 15000, None),
        ("127.0.0.1", None, 10150, None),
        ("::1", None, 10150, None),
        ("10.0.0.5", "localhost", 15000, None),
        ("10.0.0.5", "169.254.169.254", 80, None),
        ("10.0.0.5", "::ffff:127.0.0.1", 15000, None),
        ("10.0.0.5", "64:ff9b::169.254.169.254", 80, None),
        ("10.0.0.5", "10.0.0.5/evil#", 10150, None),
        ("10.0.0.5", None, 0, None),
        ("10.0.0.5", None, 70000, None),
        # Tunnel mode still validates the worker IP against injection and loopback.
        ("127.0.0.1:15000/config_dump#", "10.0.0.5", 10150, "http://10.0.0.1:30079"),
        ("127.0.0.1", "10.0.0.5", 10150, "http://10.0.0.1:30079"),
    ],
)
def test_build_url_rejects_disallowed_worker_targets(
    ip, advertise_address, port, proxy_address
):
    from gpustack.utils.url_security import URLSecurityError

    worker = SimpleNamespace(
        ip=ip,
        advertise_address=advertise_address,
        port=port,
        get_proxy_address=lambda: proxy_address,
    )

    with pytest.raises(URLSecurityError):
        worker_request._build_url(worker, "/healthz")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolved_ip",
    ["127.0.0.1", "::1", "169.254.169.254", "::ffff:127.0.0.1"],
)
async def test_request_to_worker_blocks_hostname_resolving_to_disallowed_ip(
    monkeypatch, resolved_ip
):
    import aiohttp

    async def fake_getaddrinfo(host, port):
        return [(0, 0, 0, "", (resolved_ip, 0))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", fake_getaddrinfo)
    client = SimpleNamespace(request=AsyncMock())
    worker = SimpleNamespace(
        id=1,
        ip="10.0.0.5",
        advertise_address="evil.example.com",
        port=15000,
        token="secret-token",
        get_proxy_address=lambda: None,
    )

    with pytest.raises(aiohttp.ClientConnectionError):
        await worker_request.request_to_worker(
            worker=worker,
            method="GET",
            path="config_dump",
            proxy_client=client,
            no_proxy_client=client,
        )

    client.request.assert_not_awaited()


@pytest.mark.asyncio
async def test_request_to_worker_dns_failure_maps_to_worker_unreachable(monkeypatch):
    import socket
    import aiohttp

    async def fail_dns(host, port):
        raise socket.gaierror("temporary failure in name resolution")

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", fail_dns)
    client = SimpleNamespace(request=AsyncMock())
    worker = SimpleNamespace(
        id=1,
        ip="10.0.0.5",
        advertise_address="flaky.example.com",
        port=10150,
        token="secret-token",
        get_proxy_address=lambda: None,
    )

    with pytest.raises(aiohttp.ClientConnectionError) as exc_info:
        await worker_request.request_to_worker(
            worker=worker,
            method="GET",
            path="healthz",
            proxy_client=client,
            no_proxy_client=client,
        )

    classified = worker_request.classify_log_connection_error(exc_info.value)
    assert classified is not None
    assert classified.code == 502
    assert classified.details == {"code": "worker_unreachable"}


@pytest.mark.asyncio
async def test_request_to_worker_dns_lookup_respects_timeout(monkeypatch):
    import aiohttp

    async def slow_dns(host, port):
        await asyncio.sleep(5)
        return [(0, 0, 0, "", ("10.0.0.5", 0))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", slow_dns)
    client = SimpleNamespace(request=AsyncMock())
    worker = SimpleNamespace(
        id=1,
        ip="10.0.0.5",
        advertise_address="slow-dns.example.com",
        port=10150,
        token="secret-token",
        get_proxy_address=lambda: None,
    )

    start = asyncio.get_running_loop().time()
    with pytest.raises(TimeoutError):
        await worker_request.request_to_worker(
            worker=worker,
            method="GET",
            path="healthz",
            proxy_client=client,
            no_proxy_client=client,
            timeout=aiohttp.ClientTimeout(total=0.1),
        )
    assert asyncio.get_running_loop().time() - start < 1.0
    client.request.assert_not_awaited()


@pytest.mark.asyncio
async def test_safe_connector_prevents_dns_rebinding_to_loopback():
    import socket
    import aiohttp
    from aiohttp import web
    from gpustack.utils.url_security import SafeWorkerResolver

    hit = False

    async def handler(_request):
        nonlocal hit
        hit = True
        return web.Response(text="secret")

    app = web.Application()
    app.router.add_get("/healthz", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    loopback_port = site._server.sockets[0].getsockname()[1]

    resolve_calls = 0

    class _RebindingResolver:
        async def resolve(self, host, port=0, family=socket.AF_INET):
            nonlocal resolve_calls
            resolve_calls += 1
            return [
                {
                    "hostname": host,
                    "host": "127.0.0.1",
                    "port": port,
                    "family": socket.AF_INET,
                    "proto": 0,
                    "flags": 0,
                }
            ]

        async def close(self):
            return None

    try:
        connector = aiohttp.TCPConnector(
            resolver=SafeWorkerResolver(resolver=_RebindingResolver()),
            use_dns_cache=False,
        )
        async with aiohttp.ClientSession(connector=connector) as session:
            worker = SimpleNamespace(
                id=1,
                ip="10.0.0.5",
                advertise_address="rebind.example.com",
                port=loopback_port,
                token="secret-token",
                get_proxy_address=lambda: None,
            )
            with pytest.raises(aiohttp.ClientConnectorError):
                await worker_request.request_to_worker(
                    worker=worker,
                    method="GET",
                    path="healthz",
                    proxy_client=session,
                    no_proxy_client=session,
                )
        assert resolve_calls == 1
        assert hit is False
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_worker_filesystem_client_uses_safe_worker_resolver():
    from gpustack.client.worker_filesystem_client import WorkerFilesystemClient
    from gpustack.utils.url_security import uses_safe_worker_resolver

    async with WorkerFilesystemClient() as client:
        assert uses_safe_worker_resolver(client._http_client)
        assert uses_safe_worker_resolver(client._http_client_no_proxy)


@pytest.mark.asyncio
async def test_port_budget_sessions_use_safe_worker_resolver(monkeypatch):
    from gpustack.scheduler import port_budget
    from gpustack.utils.url_security import uses_safe_worker_resolver

    seen = []

    async def fake_request(**kwargs):
        seen.append(
            (
                uses_safe_worker_resolver(kwargs["proxy_client"]),
                uses_safe_worker_resolver(kwargs["no_proxy_client"]),
            )
        )
        return SimpleNamespace(status=200), b'{"reserved": [], "used": []}'

    monkeypatch.setattr(port_budget, "request_to_worker", fake_request)
    await port_budget.worker_port_snapshots([_worker()])

    assert seen == [(True, True)]


@pytest.mark.asyncio
async def test_app_keeps_shared_http_client_open_for_localhost_prometheus(
    monkeypatch, tmp_path
):
    from aiohttp import web
    from gpustack.config.config import Config
    from gpustack.server import app as server_app
    from gpustack.utils.url_security import uses_safe_worker_resolver

    async def prom_handler(_request):
        return web.json_response({"status": "success"})

    prom_app = web.Application()
    prom_app.router.add_get("/api/v1/query", prom_handler)
    runner = web.AppRunner(prom_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    prom_port = site._server.sockets[0].getsockname()[1]

    monkeypatch.setattr(server_app.ui, "register", lambda _: None)
    monkeypatch.setattr(server_app, "patch_docs", lambda *_: None)
    cfg = Config(
        data_dir=str(tmp_path),
        advertise_address="127.0.0.1",
        gateway_mode="disabled",
    )
    app = server_app.create_app(cfg)

    try:
        async with app.router.lifespan_context(app):
            assert not uses_safe_worker_resolver(app.state.http_client)
            assert not uses_safe_worker_resolver(app.state.http_client_no_proxy)
            assert uses_safe_worker_resolver(app.state.worker_http_client)
            assert uses_safe_worker_resolver(app.state.worker_http_client_no_proxy)
            # External Prometheus on localhost remains reachable via the shared client.
            async with app.state.http_client_no_proxy.get(
                f"http://localhost:{prom_port}/api/v1/query"
            ) as resp:
                assert resp.status == 200
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_request_to_worker_disables_http_redirects():
    captured = {}

    async def fake_request(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            status=200, read=AsyncMock(return_value=b"ok"), close=Mock()
        )

    client = SimpleNamespace(request=AsyncMock(side_effect=fake_request))
    resp, body = await worker_request.request_to_worker(
        worker=_worker(),
        method="GET",
        path="healthz",
        proxy_client=client,
        no_proxy_client=client,
    )

    assert resp.status == 200
    assert body == b"ok"
    assert captured["allow_redirects"] is False


@pytest.mark.asyncio
async def test_request_to_worker_rejects_3xx_redirect_when_raise_on_error():
    import aiohttp

    client = SimpleNamespace(
        request=AsyncMock(
            return_value=SimpleNamespace(
                status=307,
                text=AsyncMock(return_value="Temporary Redirect"),
                close=Mock(),
            )
        )
    )

    with pytest.raises(aiohttp.ClientError, match="status=307"):
        await worker_request.request_to_worker(
            worker=_worker(),
            method="GET",
            path="healthz",
            proxy_client=client,
            no_proxy_client=client,
            raise_on_error=True,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ip", "advertise_address"),
    [
        ("127.0.0.1", None),
        ("10.0.0.5", "127.0.0.1:15000/config_dump#"),
        ("169.254.169.254", None),
    ],
)
async def test_request_to_worker_translates_invalid_persisted_host_to_client_error(
    ip, advertise_address
):
    import aiohttp

    client = SimpleNamespace(request=AsyncMock())
    worker = SimpleNamespace(
        id=1,
        ip=ip,
        advertise_address=advertise_address,
        port=10150,
        token="secret-token",
        get_proxy_address=lambda: None,
    )

    with pytest.raises(aiohttp.ClientConnectionError) as exc_info:
        await worker_request.request_to_worker(
            worker=worker,
            method="GET",
            path="serveLogs/1",
            proxy_client=client,
            no_proxy_client=client,
        )

    client.request.assert_not_awaited()
    classified = worker_request.classify_log_connection_error(exc_info.value)
    assert classified is not None
    assert classified.code == 502
    assert classified.details == {"code": "worker_unreachable"}


@pytest.mark.asyncio
async def test_request_to_worker_dns_precheck_shares_single_deadline(monkeypatch):
    import aiohttp

    now = 100.0

    def fake_monotonic():
        return now

    async def slow_resolve(host, **_kwargs):
        nonlocal now
        now += 0.06
        return ("10.0.0.5",)

    captured = {}

    async def fake_request(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            status=200, read=AsyncMock(return_value=b"ok"), close=Mock()
        )

    monkeypatch.setattr(
        worker_request, "time", SimpleNamespace(monotonic=fake_monotonic)
    )
    monkeypatch.setattr(worker_request, "async_resolve_host_addresses", slow_resolve)
    client = SimpleNamespace(request=AsyncMock(side_effect=fake_request))
    worker = SimpleNamespace(
        id=1,
        ip="10.0.0.5",
        advertise_address="worker.internal",
        port=10150,
        token="secret-token",
        get_proxy_address=lambda: None,
    )

    await worker_request.request_to_worker(
        worker=worker,
        method="GET",
        path="healthz",
        proxy_client=client,
        no_proxy_client=client,
        timeout=aiohttp.ClientTimeout(total=0.1, sock_connect=0.1),
    )

    assert captured["timeout"].total == pytest.approx(0.04, abs=1e-6)
    assert captured["timeout"].sock_connect == pytest.approx(0.04, abs=1e-6)


@pytest.mark.asyncio
async def test_request_to_worker_env_proxy_pins_validated_ip_and_honors_no_proxy(
    monkeypatch,
):
    import aiohttp
    from yarl import URL

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8888")
    monkeypatch.setenv("NO_PROXY", "bypass.internal")
    resolve_calls = []

    async def fake_resolve(host, **_kwargs):
        resolve_calls.append(host)
        return ("10.20.30.40",)

    captured = {}

    async def fake_request(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            status=200, read=AsyncMock(return_value=b"ok"), close=Mock()
        )

    monkeypatch.setattr(worker_request, "async_resolve_host_addresses", fake_resolve)
    monkeypatch.setattr(
        worker_request, "uses_safe_worker_resolver", lambda _client: True
    )
    monkeypatch.setattr(
        aiohttp.helpers,
        "get_env_proxy_for_url",
        lambda url: (
            (URL("http://127.0.0.1:8888"), None)
            if url.host == "proxied.internal"
            else (_ for _ in ()).throw(LookupError("no proxy"))
        ),
    )
    proxy_client = SimpleNamespace(
        trust_env=True, request=AsyncMock(side_effect=fake_request)
    )
    no_proxy_captured = {}

    async def fake_no_proxy_request(**kwargs):
        no_proxy_captured.update(kwargs)
        return SimpleNamespace(
            status=200, read=AsyncMock(return_value=b"ok"), close=Mock()
        )

    no_proxy_client = SimpleNamespace(
        trust_env=False, request=AsyncMock(side_effect=fake_no_proxy_request)
    )

    # Proxied hostname is pre-resolved and pinned to the validated IP + Host header.
    proxied_worker = SimpleNamespace(
        id=1,
        ip="10.0.0.5",
        advertise_address="proxied.internal",
        port=10150,
        token="secret-token",
        get_proxy_address=lambda: None,
    )
    await worker_request.request_to_worker(
        worker=proxied_worker,
        method="GET",
        path="healthz",
        proxy_client=proxy_client,
        no_proxy_client=no_proxy_client,
    )
    assert resolve_calls == ["proxied.internal"]
    assert captured["url"] == "http://10.20.30.40:10150/healthz"
    assert captured["proxy"] == "http://127.0.0.1:8888"
    assert captured["headers"]["Host"] == "proxied.internal:10150"
    no_proxy_client.request.assert_not_awaited()

    # NO_PROXY hostname skips the pre-check when SafeWorkerResolver is wired
    # and switches to no_proxy_client so aiohttp does not re-read env proxies.
    resolve_calls.clear()
    proxy_client.request.reset_mock()
    bypass_worker = SimpleNamespace(
        id=2,
        ip="10.0.0.6",
        advertise_address="bypass.internal",
        port=10150,
        token="secret-token",
        get_proxy_address=lambda: None,
    )
    await worker_request.request_to_worker(
        worker=bypass_worker,
        method="GET",
        path="healthz",
        proxy_client=proxy_client,
        no_proxy_client=no_proxy_client,
    )
    assert resolve_calls == []
    proxy_client.request.assert_not_awaited()
    assert no_proxy_captured["url"] == "http://bypass.internal:10150/healthz"
    assert no_proxy_captured["proxy"] is None


@pytest.mark.asyncio
async def test_request_to_worker_preserves_disabled_zero_timeout_with_env_proxy(
    monkeypatch,
):
    import aiohttp
    from yarl import URL

    now = 10.0

    def fake_monotonic():
        nonlocal now
        now += 0.05
        return now

    captured = {}

    async def fake_request(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            status=200, read=AsyncMock(return_value=b"ok"), close=Mock()
        )

    monkeypatch.setattr(
        worker_request, "time", SimpleNamespace(monotonic=fake_monotonic)
    )
    monkeypatch.setattr(
        aiohttp.helpers,
        "get_env_proxy_for_url",
        lambda _url: (URL("http://127.0.0.1:8888"), None),
    )
    client = SimpleNamespace(
        trust_env=True, request=AsyncMock(side_effect=fake_request)
    )

    resp, body = await worker_request.request_to_worker(
        worker=_worker(),
        method="GET",
        path="healthz",
        proxy_client=client,
        no_proxy_client=client,
        timeout=aiohttp.ClientTimeout(total=0, connect=0),
    )

    assert resp.status == 200
    assert body == b"ok"
    assert captured["timeout"].total == 0
    assert captured["timeout"].connect == 0


@pytest.mark.asyncio
async def test_request_to_worker_env_proxy_lookup_runs_in_thread_and_shares_deadline(
    monkeypatch,
):
    import threading
    import aiohttp
    from yarl import URL

    main_thread_id = threading.get_ident()
    lookup_thread_ids = []
    now = 200.0

    def fake_monotonic():
        return now

    def slow_proxy_lookup(_url):
        nonlocal now
        lookup_thread_ids.append(threading.get_ident())
        now += 0.07
        return URL("http://127.0.0.1:8888"), None

    captured = {}

    async def fake_request(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            status=200, read=AsyncMock(return_value=b"ok"), close=Mock()
        )

    monkeypatch.setattr(
        worker_request, "time", SimpleNamespace(monotonic=fake_monotonic)
    )
    monkeypatch.setattr(aiohttp.helpers, "get_env_proxy_for_url", slow_proxy_lookup)
    client = SimpleNamespace(
        trust_env=True, request=AsyncMock(side_effect=fake_request)
    )

    await worker_request.request_to_worker(
        worker=_worker(),
        method="GET",
        path="healthz",
        proxy_client=client,
        no_proxy_client=client,
        timeout=aiohttp.ClientTimeout(total=0.1, sock_connect=0.1),
    )

    assert len(lookup_thread_ids) == 1
    assert lookup_thread_ids[0] != main_thread_id
    assert captured["timeout"].total == pytest.approx(0.03, abs=1e-6)
    assert captured["timeout"].sock_connect == pytest.approx(0.03, abs=1e-6)


@pytest.mark.asyncio
async def test_stream_response_chunks_yields_long_line_before_reading_more():
    prefix = b"data: " + b"x" * 4096
    first_line_consumed = False

    async def chunks(size):
        for start in range(0, len(prefix), 64):
            yield prefix[start : start + 64]
        yield b"\xe2"
        yield b"\x82\xac\r"
        yield b"\n\ndata: next\n\nda"
        assert first_line_consumed
        yield b"ta: [DONE]"

    resp = SimpleNamespace(content=SimpleNamespace(iter_chunked=chunks))
    stream = worker_request._stream_response_chunks(resp)
    assert await anext(stream) == prefix.decode() + "€\n\n"
    first_line_consumed = True
    assert [line async for line in stream] == ["data: next\n\n", "data: [DONE]\n\n"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [b"\n", b""])
async def test_stream_response_chunks_rejects_truncated_utf8(ending):
    async def chunks(size):
        yield b"data: incomplete "
        yield b"\xe2" + ending

    resp = SimpleNamespace(content=SimpleNamespace(iter_chunked=chunks))
    with pytest.raises(UnicodeDecodeError):
        await anext(worker_request._stream_response_chunks(resp))


@pytest.mark.asyncio
async def test_request_to_worker_strips_caller_credentials_and_pins_worker_auth():
    captured = {}

    async def fake_request(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            status=200, read=AsyncMock(return_value=b"ok"), close=Mock()
        )

    client = SimpleNamespace(request=AsyncMock(side_effect=fake_request))
    await worker_request.request_to_worker(
        worker=_worker(),
        method="POST",
        path="v1/chat/completions",
        proxy_client=client,
        no_proxy_client=client,
        headers={
            "authorization": "Bearer caller-token",
            "Cookie": "gpustack_session=admin-jwt",
            "X-API-Key": "gpustack_caller_key",
            "Proxy-Authorization": "Basic proxy",
            "X-GPUStack-Auth-Token": "gateway-token",
            "X-GPUStack-Gateway-Hop": "hop-marker",
            "X-GPUStack-Trace-Token": "trace-secret",
            "X-GPUStack-Request-Priority": "high",
            "X-GPUStack-Future-Internal": "internal-value",
            "Connection": "X-Hop-Only, keep-alive",
            "X-Hop-Only": "drop-me",
            "Keep-Alive": "timeout=5",
            "Upgrade": "websocket",
            "X-GPUStack-Model-Instance": "model-1-1.static",
            "X-GPUStack-Request-Id": "internal-req-1",
            "X-Request-Id": "req-1",
        },
    )

    sent = captured["headers"]
    sent_lower = {k.lower(): v for k, v in sent.items()}
    assert sent["Authorization"] == "Bearer secret-token"
    assert sum(1 for k in sent if k.lower() == "authorization") == 1
    assert sent_lower["x-gpustack-model-instance"] == "model-1-1.static"
    assert sent_lower["x-gpustack-request-id"] == "internal-req-1"
    assert sent_lower["x-request-id"] == "req-1"
    for forbidden in (
        "cookie",
        "x-api-key",
        "proxy-authorization",
        "x-gpustack-auth-token",
        "x-gpustack-gateway-hop",
        "x-gpustack-trace-token",
        "x-gpustack-request-priority",
        "x-gpustack-future-internal",
        "connection",
        "x-hop-only",
        "keep-alive",
        "upgrade",
    ):
        assert forbidden not in sent_lower
