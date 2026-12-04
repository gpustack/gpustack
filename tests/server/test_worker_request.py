import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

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
