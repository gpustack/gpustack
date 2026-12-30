"""Unit tests for the HeldStream helper's failure bookkeeping.

A held stream that fails before producing a chunk must surface the
failure promptly — the waiting side depends on the events being set even
when the stream never opened.
"""

import time

import pytest

from e2e.tests.route.helpers import HeldStream


class _RaisingClient:
    """A client whose stream endpoint fails before returning a stream."""

    def chat_completion_stream_chunks(self, **kwargs):
        raise RuntimeError("gateway desync")


class _ChunkingClient:
    """A client yielding a few chunks, then ending."""

    def chat_completion_stream_chunks(self, **kwargs):
        def gen():
            yield {"model": "model-a-0"}
            yield {"model": "model-a-0"}
            time.sleep(0.05)

        return gen()


def test_stream_open_failure_fails_fast_with_the_error():
    held = HeldStream(_RaisingClient(), "route-x")

    with pytest.raises(AssertionError, match="gateway desync"):
        held.wait_target(timeout=5)

    # done must be set too, or wait_holds_done would block for its full
    # budget on a stream that never opened.
    assert held.done.wait(timeout=5)
    assert held.target is None


def test_first_chunk_names_the_target_and_done_follows():
    held = HeldStream(_ChunkingClient(), "route-x")

    assert held.wait_target(timeout=5) == "model-a-0"
    assert held.done.wait(timeout=5)
    assert held.error is None
