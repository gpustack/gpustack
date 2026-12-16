import asyncio
import time

import pytest

from gpustack.websocket_proxy.connection import IOConnection, relay


class _Source(IOConnection):
    """Yields scheduled chunks, returning everything already due per read."""

    def __init__(self, schedule):
        # (delay since the relay started, bytes); None bytes is EOF.
        self._schedule = list(schedule)
        self._start = None

    async def read(self, n: int = -1, timeout=None) -> bytes:
        if self._start is None:
            self._start = time.monotonic()
        if not self._schedule:
            return b""
        delay, _ = self._schedule[0]
        wait = self._start + delay - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        now = time.monotonic() - self._start
        out = b""
        while self._schedule and self._schedule[0][0] <= now:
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
    def __init__(self):
        self.writes = []
        self.closed = False
        self._start = time.monotonic()

    async def read(self, n: int = -1, timeout=None) -> bytes:
        raise NotImplementedError

    async def write(self, data: bytes) -> None:
        self.writes.append((time.monotonic() - self._start, data))

    async def close(self) -> None:
        self.closed = True


def _burst():
    # Ten tokens 1 ms apart, a quiet spell, then one more token.
    chunks = [(i * 0.001, b"t%d;" % i) for i in range(10)]
    return chunks + [(0.3, b"late;"), (0.31, None)]


@pytest.mark.asyncio
async def test_coalescing_batches_back_to_back_chunks():
    sink = _Sink()
    await relay(_Source(_burst()), sink, "test", coalesce_seconds=0.02)

    assert b"".join(d for _, d in sink.writes) == (
        b"".join(b"t%d;" % i for i in range(10)) + b"late;"
    )
    assert len(sink.writes) < 6
    assert sink.closed


@pytest.mark.asyncio
async def test_coalescing_never_holds_the_first_chunk_after_quiet():
    sink = _Sink()
    await relay(_Source(_burst()), sink, "test", coalesce_seconds=0.02)

    late_at = next(t for t, d in sink.writes if d.endswith(b"late;"))
    assert late_at < 0.3 + 0.015


@pytest.mark.asyncio
async def test_without_coalescing_every_read_is_forwarded():
    sink = _Sink()
    schedule = [(0, b"a"), (0.01, b"b"), (0.02, b"c"), (0.03, None)]
    await relay(_Source(schedule), sink, "test")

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
async def test_full_reads_are_not_paused():
    sink = _Sink()
    started = time.monotonic()
    await relay(_Full(20), sink, "test", coalesce_seconds=0.05)

    assert len(sink.writes) == 20
    # Twenty pauses would take a second; full reads skip them.
    assert time.monotonic() - started < 0.5
