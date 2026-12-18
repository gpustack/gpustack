from types import SimpleNamespace

import pytest

from gpustack.websocket_proxy import connection
from gpustack.websocket_proxy.connection import IOConnection, relay


class _Clock:
    """Time that only moves when something sleeps on it."""

    def __init__(self):
        self.now = 0.0

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(connection, "asyncio", SimpleNamespace(sleep=clock.sleep))
    return clock


class _Source(IOConnection):
    """Yields scheduled chunks, returning everything already due per read."""

    def __init__(self, clock, schedule):
        self._clock = clock
        # (time, bytes); None bytes is EOF.
        self._schedule = list(schedule)

    async def read(self, n: int = -1, timeout=None) -> bytes:
        if not self._schedule:
            return b""
        due, _ = self._schedule[0]
        self._clock.now = max(self._clock.now, due)
        out = b""
        while self._schedule and self._schedule[0][0] <= self._clock.now:
            _, data = self._schedule.pop(0)
            if data is None:
                self._schedule = []
                break
            out += data
        return out

    async def write(self, data: bytes) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        pass


class _Sink(IOConnection):
    def __init__(self, clock):
        self._clock = clock
        self.writes = []
        self.closed = False

    async def read(self, n: int = -1, timeout=None) -> bytes:
        raise NotImplementedError

    async def write(self, data: bytes) -> None:
        self.writes.append((self._clock.now, data))

    async def close(self) -> None:
        self.closed = True


def _burst():
    # Ten tokens 1 ms apart, a quiet spell, then one more token.
    chunks = [(i * 0.001, b"t%d;" % i) for i in range(10)]
    return chunks + [(0.3, b"late;"), (0.31, None)]


@pytest.mark.asyncio
async def test_coalescing_batches_back_to_back_chunks(clock):
    sink = _Sink(clock)
    await relay(_Source(clock, _burst()), sink, "test", coalesce_seconds=0.02)

    assert b"".join(d for _, d in sink.writes) == (
        b"".join(b"t%d;" % i for i in range(10)) + b"late;"
    )
    assert len(sink.writes) < 6
    assert sink.closed


@pytest.mark.asyncio
async def test_coalescing_never_holds_the_first_chunk_after_quiet(clock):
    sink = _Sink(clock)
    await relay(_Source(clock, _burst()), sink, "test", coalesce_seconds=0.02)

    late_at = next(t for t, d in sink.writes if d.endswith(b"late;"))
    assert late_at == 0.3


@pytest.mark.asyncio
async def test_without_coalescing_every_read_is_forwarded(clock):
    sink = _Sink(clock)
    schedule = [(0, b"a"), (0.01, b"b"), (0.02, b"c"), (0.03, None)]
    await relay(_Source(clock, schedule), sink, "test")

    assert [d for _, d in sink.writes] == [b"a", b"b", b"c"]


class _Full(IOConnection):
    """Always has a full read buffered, until ``reads`` reads were made."""

    def __init__(self, reads):
        self.left = reads

    async def read(self, n: int = -1, timeout=None) -> bytes:
        if not self.left:
            return b""
        self.left -= 1
        return b"x" * n

    async def write(self, data: bytes) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_full_reads_are_not_paused(clock):
    sink = _Sink(clock)
    await relay(_Full(20), sink, "test", coalesce_seconds=0.05)

    assert len(sink.writes) == 20
    assert clock.now == 0
