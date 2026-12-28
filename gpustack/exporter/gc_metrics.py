import asyncio
import gc
from contextlib import contextmanager
from time import perf_counter
from typing import Iterator

from prometheus_client import CollectorRegistry, Histogram

from gpustack.utils.name import metric_name


@contextmanager
def track_full_gc_duration(registry: CollectorRegistry) -> Iterator[None]:
    """Measure full collections for the lifetime of the server exporter."""
    loop = asyncio.get_running_loop()
    duration = Histogram(
        metric_name("server_gc_full_duration_seconds"),
        "Time spent in generation 2 garbage collections on the server.",
        buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 5, 10),
        registry=registry,
    )
    started = None

    def on_gc(phase, info):
        nonlocal started
        if info["generation"] != 2:
            return
        if phase == "start":
            started = perf_counter()
        elif phase == "stop" and started is not None:
            elapsed = perf_counter() - started
            started = None
            # GC can interrupt any thread while it holds a Prometheus lock.
            try:
                loop.call_soon_threadsafe(duration.observe, elapsed)
            except RuntimeError:
                # A collection on another thread can race with loop shutdown.
                if not loop.is_closed():
                    raise

    gc.callbacks.append(on_gc)
    try:
        yield
    finally:
        gc.callbacks.remove(on_gc)
        registry.unregister(duration)
