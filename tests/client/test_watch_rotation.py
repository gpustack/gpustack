"""Worker watch streams rotate without ever exposing a cache gap.

The replacement stream is opened while the old one is still live, its replay
is buffered in a private cache, and only the replay-end marker swaps the two.
These tests drive the real ``awatch()`` through ``httpx.MockTransport`` with
hand-controlled streams so each step can be observed.
"""

import asyncio
import json
import time

import httpx
import pytest

from gpustack import envs
from gpustack.client import generated_model_client as model_client
from gpustack.client.generated_http_client import HTTPClient
from gpustack.server.bus import EventType
from gpustack.utils.watch_metrics import (
    reset_watch_rotation_counts,
    watch_rotation_counts,
)

CLIENT = model_client.ModelClient
HEADER = model_client._WATCH_REPLAY_END_HEADER
REPLAY_END = {"type": "REPLAY_END"}


def _created(instance_id, name):
    return {
        "type": EventType.CREATED.value,
        "data": {
            "id": instance_id,
            "name": name,
            "source": "huggingface",
            "huggingface_repo_id": "org/repo",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        },
    }


def _deleted(instance_id):
    return {"type": EventType.DELETED.value, "data": {"id": instance_id}}


class ControlledStream(httpx.AsyncByteStream):
    """An HTTP body whose lines the test feeds in explicitly."""

    def __init__(self):
        self._queue = asyncio.Queue()
        self.closed = False

    def line(self, payload):
        self._queue.put_nowait((json.dumps(payload) + "\n").encode())

    def end(self):
        self._queue.put_nowait(None)

    async def __aiter__(self):
        while True:
            chunk = await self._queue.get()
            if chunk is None:
                break
            yield chunk

    async def aclose(self):
        self.closed = True
        self.end()


class FakeWatchServer:
    """Return queued streams or error responses, recording each request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, httpx.Response):
            return response
        return httpx.Response(200, stream=response)


class BackoffWatchServer:
    """Serve the old stream, then stalled streams until told to serve the
    replacement. Keeps a retry sequence from racing the test's feed."""

    def __init__(self, old, replacement):
        self.old = old
        self.replacement = replacement
        self.requests = []
        self.serve_replacement = False

    def __call__(self, request):
        self.requests.append(request)
        if len(self.requests) == 1:
            return httpx.Response(200, stream=self.old)
        if self.serve_replacement:
            self.serve_replacement = False
            return httpx.Response(200, stream=self.replacement)
        return httpx.Response(200, stream=ControlledStream())


def _client(server, enable_cache=True):
    http_client = HTTPClient(
        base_url="http://server.example",
        httpx_args={"transport": httpx.MockTransport(server)},
    )
    return CLIENT(http_client, enable_cache=enable_cache)


async def _eventually(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("condition was not met before the timeout")


async def _cancel(task):
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass


@pytest.fixture(autouse=True)
def _fast_rotation(monkeypatch):
    reset_watch_rotation_counts()
    monkeypatch.delenv(envs.WATCH_STREAM_MAX_AGE_ENV, raising=False)
    monkeypatch.setattr(envs, "WATCH_STREAM_MAX_AGE_SECONDS", 0.05)
    monkeypatch.setattr(model_client, "watch_reconnect_delay", lambda: 0.005)
    yield
    reset_watch_rotation_counts()


@pytest.mark.asyncio
async def test_rotation_swaps_the_cache_without_a_gap():
    old = ControlledStream()
    new = ControlledStream()
    server = FakeWatchServer([old, new])
    client = _client(server)
    seen = asyncio.Queue()

    async def callback(event):
        await seen.put(event)

    task = asyncio.create_task(client.awatch(callback=callback))
    try:
        await _eventually(lambda: len(server.requests) == 1)
        assert HEADER not in server.requests[0].headers

        old.line(_created(1, "old"))
        await _eventually(lambda: client.get_cached(1) is not None)
        old_cache = client._cache
        assert client._watch_started is True

        await _eventually(lambda: len(server.requests) == 2)
        assert server.requests[1].headers[HEADER] == "1"
        assert client._cache is old_cache
        assert client.get_cached(1).name == "old"
        assert client.list().items[0].name == "old"

        new.line(_created(1, "new"))
        await asyncio.sleep(0)
        # Replay is buffered privately: the live cache still serves the old
        # snapshot until the marker swaps the two.
        assert client.get_cached(1).name == "old"
        assert client._cache is old_cache

        new.line(REPLAY_END)
        await _eventually(lambda: client.get_cached(1).name == "new")
        assert client._cache is not old_cache
        assert client._watch_started is True
        await _eventually(lambda: old.closed)

        new.line(_created(2, "two"))
        await _eventually(lambda: client.get_cached(2) is not None)
        await _eventually(lambda: seen.qsize() == 2)
        assert watch_rotation_counts() == {("models", "swapped"): 1}
    finally:
        await _cancel(task)
    assert client._watch_started is False
    assert client._cache == {}


@pytest.mark.asyncio
async def test_failed_replacement_keeps_the_old_stream_and_retries():
    old = ControlledStream()
    replacement = ControlledStream()
    server = FakeWatchServer(
        [
            old,
            httpx.Response(503, json={"code": 503, "reason": "Unavailable"}),
            replacement,
        ]
    )
    client = _client(server)

    task = asyncio.create_task(client.awatch())
    try:
        await _eventually(lambda: len(server.requests) == 1)
        old.line(_created(1, "old"))
        await _eventually(lambda: client.get_cached(1) is not None)

        await _eventually(lambda: len(server.requests) == 2)
        await _eventually(lambda: watch_rotation_counts() == {("models", "aborted"): 1})
        assert not old.closed
        assert client._watch_started is True
        assert client.get_cached(1).name == "old"

        # The old stream is untouched and still authoritative.
        old.line(_created(1, "old-updated"))
        await _eventually(lambda: client.get_cached(1).name == "old-updated")

        await _eventually(lambda: len(server.requests) == 3)
        replacement.line(_created(1, "replacement"))
        replacement.line(REPLAY_END)
        await _eventually(lambda: client.get_cached(1).name == "replacement")
        assert watch_rotation_counts() == {
            ("models", "aborted"): 1,
            ("models", "swapped"): 1,
        }
    finally:
        await _cancel(task)


@pytest.mark.asyncio
async def test_marker_timeout_aborts_the_replacement(monkeypatch):
    monkeypatch.setattr(model_client, "_WATCH_REPLAY_END_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(model_client, "watch_reconnect_delay", lambda: 0.5)
    old = ControlledStream()
    stalled = ControlledStream()
    server = FakeWatchServer([old, stalled, ControlledStream()])
    client = _client(server)

    task = asyncio.create_task(client.awatch())
    try:
        await _eventually(lambda: len(server.requests) == 1)
        old.line(_created(1, "old"))
        await _eventually(lambda: client.get_cached(1) is not None)

        await _eventually(lambda: len(server.requests) == 2)
        await _eventually(lambda: stalled.closed)
        assert not old.closed
        assert client._watch_started is True
        assert client.get_cached(1).name == "old"
        await _eventually(lambda: watch_rotation_counts() == {("models", "aborted"): 1})
    finally:
        await _cancel(task)


@pytest.mark.asyncio
async def test_consecutive_aborts_back_off_and_a_swap_resets_the_delay(monkeypatch):
    monkeypatch.setattr(model_client, "_WATCH_REPLAY_END_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(model_client, "watch_reconnect_delay", lambda: 0.05)
    monkeypatch.setattr(envs, "WATCH_STREAM_MAX_AGE_SECONDS", 0.5)

    old = ControlledStream()
    replacement = ControlledStream()
    server = BackoffWatchServer(old, replacement)
    client = _client(server)

    task = asyncio.create_task(client.awatch())
    try:
        await _eventually(lambda: len(server.requests) == 1)
        old.line(_created(1, "old"))
        await _eventually(lambda: client.get_cached(1) is not None)

        # 0.05, 0.1, 0.2, still below the 0.5 stream max age.
        for attempt, delay in enumerate([0.05, 0.1, 0.2], start=1):
            await _eventually(
                lambda attempt=attempt, delay=delay: (
                    watch_rotation_counts() == {("models", "aborted"): attempt}
                    and abs(client._rotation_retry_delay - delay) < 1e-9
                )
            )

        server.serve_replacement = True
        replacement.line(_created(1, "new"))
        replacement.line(REPLAY_END)
        await _eventually(lambda: client.get_cached(1).name == "new")
        assert client._rotation_retry_delay == 0.0
        assert watch_rotation_counts() == {
            ("models", "aborted"): 3,
            ("models", "swapped"): 1,
        }
    finally:
        await _cancel(task)

    # A new awatch session starts with a fresh backoff.
    fresh_client = _client(FakeWatchServer([ControlledStream()]))
    fresh_client._rotation_retry_delay = 99.0
    fresh_task = asyncio.create_task(fresh_client.awatch())
    try:
        await _eventually(lambda: fresh_client._rotation_retry_delay == 0.0)
    finally:
        await _cancel(fresh_task)


@pytest.mark.asyncio
async def test_old_stream_disconnect_aborts_the_replacement():
    old = ControlledStream()
    stalled = ControlledStream()
    server = FakeWatchServer([old, stalled])
    client = _client(server)

    task = asyncio.create_task(client.awatch())
    await _eventually(lambda: len(server.requests) == 1)
    old.line(_created(1, "old"))
    await _eventually(lambda: client.get_cached(1) is not None)
    await _eventually(lambda: len(server.requests) == 2)

    old.end()
    with pytest.raises(ConnectionError, match="closed"):
        await asyncio.wait_for(task, timeout=2)

    await _eventually(lambda: stalled.closed)
    assert client._watch_started is False
    assert client._cache == {}
    assert watch_rotation_counts() == {("models", "aborted"): 1}


@pytest.mark.asyncio
async def test_deleted_row_does_not_resurrect_after_the_swap():
    old = ControlledStream()
    new = ControlledStream()
    server = FakeWatchServer([old, new])
    client = _client(server)

    task = asyncio.create_task(client.awatch())
    try:
        await _eventually(lambda: len(server.requests) == 1)
        old.line(_created(7, "before"))
        await _eventually(lambda: client.get_cached(7) is not None)
        await _eventually(lambda: len(server.requests) == 2)

        # The snapshot still contains the row, but the delete happened before
        # the marker. It is queued behind the replay on the new stream.
        new.line(_created(7, "snapshot"))
        old.line(_deleted(7))
        await _eventually(lambda: client.get_cached(7) is None)
        new.line(REPLAY_END)
        new.line(_deleted(7))

        await _eventually(lambda: 7 not in client._cache)
        assert client.get_cached(7) is None
    finally:
        await _cancel(task)


@pytest.mark.asyncio
async def test_zero_max_age_disables_rotation(monkeypatch):
    monkeypatch.setattr(envs, "WATCH_STREAM_MAX_AGE_SECONDS", 0)
    old = ControlledStream()
    server = FakeWatchServer([old])
    client = _client(server)

    task = asyncio.create_task(client.awatch())
    try:
        await _eventually(lambda: len(server.requests) == 1)
        old.line(_created(1, "one"))
        await _eventually(lambda: client.get_cached(1) is not None)
        await asyncio.sleep(0.1)
        assert len(server.requests) == 1
        assert not old.closed

        old.line(_created(2, "two"))
        await _eventually(lambda: client.get_cached(2) is not None)
        assert len(server.requests) == 1
        assert watch_rotation_counts() == {}
    finally:
        await _cancel(task)


@pytest.mark.asyncio
async def test_rotation_without_cache_still_replaces_the_stream():
    old = ControlledStream()
    new = ControlledStream()
    server = FakeWatchServer([old, new])
    client = _client(server, enable_cache=False)
    seen = asyncio.Queue()

    task = asyncio.create_task(client.awatch(callback=seen.put_nowait))
    try:
        await _eventually(lambda: len(server.requests) == 1)
        assert client._watch_started is False
        old.line(_created(1, "old"))
        await _eventually(lambda: seen.qsize() == 1)

        await _eventually(lambda: len(server.requests) == 2)
        new.line(_created(1, "new"))
        new.line(REPLAY_END)
        new.line(_created(2, "two"))

        await _eventually(lambda: seen.qsize() == 2)
        assert client._watch_started is False
        await _eventually(lambda: old.closed)
        assert watch_rotation_counts() == {("models", "swapped"): 1}
    finally:
        await _cancel(task)


def test_rotation_jitter_stays_within_bounds():
    delays = [model_client._rotation_delay_seconds(100) for _ in range(200)]
    assert all(80 <= delay <= 120 for delay in delays)
    assert model_client._rotation_delay_seconds(0) is None
    assert model_client._rotation_delay_seconds(-1) is None


def test_abort_retry_delay_doubles_up_to_the_stream_max_age(monkeypatch):
    monkeypatch.setattr(model_client, "watch_reconnect_delay", lambda: 2.0)
    client = _client(FakeWatchServer([]))

    delays = []
    delay = 0.0
    for _ in range(6):
        delay = client._next_abort_delay(delay, 10.0)
        delays.append(delay)

    assert delays == [2.0, 4.0, 8.0, 10.0, 10.0, 10.0]
    assert client._next_abort_delay(2.0, 0.5) == 2.0
