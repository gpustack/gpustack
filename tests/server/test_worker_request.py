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
    monkeypatch.setattr(worker_request, "asyncio", SimpleNamespace(sleep=fake_sleep))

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
    monkeypatch.setattr(worker_request, "asyncio", SimpleNamespace(sleep=fake_sleep))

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
    from gpustack.utils.url_security import URLSecurityError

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

    with pytest.raises(URLSecurityError):
        await worker_request.request_to_worker(
            worker=worker,
            method="GET",
            path="config_dump",
            proxy_client=client,
            no_proxy_client=client,
        )

    client.request.assert_not_awaited()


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
