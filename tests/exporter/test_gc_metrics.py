import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from prometheus_client import CollectorRegistry

from gpustack.exporter import gc_metrics

METRIC = "gpustack:server_gc_full_duration_seconds"


@pytest.mark.asyncio
async def test_full_gc_duration_excludes_dispatch_delay(monkeypatch):
    registry = CollectorRegistry()
    callbacks = []
    monkeypatch.setattr(gc_metrics, "gc", SimpleNamespace(callbacks=callbacks))
    clock = Mock(side_effect=[0.0, 1.75])
    monkeypatch.setattr(gc_metrics, "perf_counter", clock)

    with gc_metrics.track_full_gc_duration(registry):
        (callback,) = callbacks
        for generation in (0, 1):
            callback("start", {"generation": generation})
            callback("stop", {"generation": generation})
        callback("stop", {"generation": 2})
        clock.assert_not_called()

        callback("start", {"generation": 2})
        callback("stop", {"generation": 2})
        assert registry.get_sample_value(METRIC + "_count") == 0
        await asyncio.sleep(0)
        assert registry.get_sample_value(METRIC + "_count") == 1
        assert registry.get_sample_value(METRIC + "_sum") == 1.75

    assert not callbacks
    assert registry.get_sample_value(METRIC + "_count") is None


@pytest.mark.asyncio
async def test_exporter_cancellation_preserves_other_callbacks(monkeypatch):
    registry = CollectorRegistry()
    other = Mock()
    callbacks = [other]
    monkeypatch.setattr(gc_metrics, "gc", SimpleNamespace(callbacks=callbacks))

    for _ in range(2):
        with pytest.raises(asyncio.CancelledError):
            with gc_metrics.track_full_gc_duration(registry):
                assert len(callbacks) == 2
                raise asyncio.CancelledError
        assert callbacks == [other]
        assert registry.get_sample_value(METRIC + "_count") is None


@pytest.mark.parametrize("closed", [True, False])
def test_gc_callback_only_ignores_dispatch_errors_on_shutdown(monkeypatch, closed):
    callbacks = []
    loop = Mock()
    loop.is_closed.return_value = closed
    loop.call_soon_threadsafe.side_effect = RuntimeError("dispatch failed")
    monkeypatch.setattr(gc_metrics, "gc", SimpleNamespace(callbacks=callbacks))
    monkeypatch.setattr(
        gc_metrics, "asyncio", SimpleNamespace(get_running_loop=lambda: loop)
    )

    with gc_metrics.track_full_gc_duration(CollectorRegistry()):
        (callback,) = callbacks
        callback("start", {"generation": 2})
        if closed:
            callback("stop", {"generation": 2})
        else:
            with pytest.raises(RuntimeError, match="dispatch failed"):
                callback("stop", {"generation": 2})
        loop.call_soon_threadsafe.assert_called_once()
    assert not callbacks
