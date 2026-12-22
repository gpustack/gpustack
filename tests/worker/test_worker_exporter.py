import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import GaugeMetricFamily
import pytest

from gpustack.policies.base import Allocated
from gpustack.utils.task import run_periodically
from gpustack.worker import exporter as exporter_module
from gpustack.worker.exporter import MetricExporter
from tests.utils.model import new_model_instance


def _exporter(cache=None):
    return MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=False),
        collector=None,
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        cache=cache,
    )


def _boom():
    raise RuntimeError("collector exploded")
    yield  # unreachable, but makes this a generator like the real collectors


def test_worker_metric_failure_keeps_runtime_metrics():
    """Both halves are collected independently, so a failure in one must not
    empty the whole /metrics response."""
    exporter = _exporter(
        cache={"unified": {"g": GaugeMetricFamily("g", "d", value=1.0)}}
    )
    exporter.collect_worker_metrics = _boom

    assert [m.name for m in exporter.collect()] == ["g"]


def test_runtime_metric_failure_keeps_worker_metrics():
    exporter = _exporter(cache={})
    exporter.collect_worker_metrics = lambda: iter(
        [GaugeMetricFamily("w", "d", value=1.0)]
    )
    exporter.collect_runtime_metrics = _boom

    assert [m.name for m in exporter.collect()] == ["w"]


def test_worker_metric_families_use_the_gpustack_prefix():
    """Every worker metric family is published under the ``gpustack:``
    namespace the observability docs list, the GPU info family included."""
    gpu = SimpleNamespace(
        index=0,
        name="NVIDIA A100",
        core=None,
        temperature=None,
        power=None,
        power_used=None,
        memory=None,
    )
    status = SimpleNamespace(
        os=None,
        kernel=None,
        uptime=None,
        cpu=None,
        memory=None,
        gpu_devices=[gpu],
        filesystem=None,
    )
    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=False),
        collector=SimpleNamespace(
            timed_collect=lambda clientset=None: SimpleNamespace(status=status)
        ),
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        clientset_getter=lambda: None,
    )

    families = {m.name: m for m in exporter.collect_worker_metrics()}

    assert all(name.startswith("gpustack:") for name in families)
    gpu_info = families["gpustack:worker_node_gpu"]
    assert [s.name for s in gpu_info.samples] == ["gpustack:worker_node_gpu_info"]
    assert gpu_info.samples[0].labels["gpu_name"] == "NVIDIA A100"


def _status_with_gpu():
    gpu = SimpleNamespace(
        index=0,
        name="NVIDIA A100",
        core=None,
        temperature=None,
        power=None,
        power_used=None,
        memory=SimpleNamespace(total=1000, used=400),
    )
    return SimpleNamespace(
        os=None,
        kernel=None,
        uptime=None,
        cpu=SimpleNamespace(total=8, utilization_rate=20),
        memory=SimpleNamespace(total=10000, used=2000),
        gpu_devices=[gpu],
        filesystem=None,
    )


def test_allocated_gpu_memory_is_exported_when_lookup_completes():
    instance = new_model_instance(
        1,
        "instance",
        1,
        worker_id=1,
        gpu_indexes=[0],
        computed_resource_claim=Allocated(ram=0, vram={0: 512}),
    )
    clientset = SimpleNamespace(
        model_instances=SimpleNamespace(list=lambda: SimpleNamespace(items=[instance]))
    )
    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=False),
        collector=SimpleNamespace(
            timed_collect=lambda clientset=None: SimpleNamespace(
                status=_status_with_gpu()
            )
        ),
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        clientset_getter=lambda: clientset,
    )

    families = {m.name: m for m in exporter.collect_worker_metrics()}

    allocated = families["gpustack:worker_node_gram_allocated_bytes"]
    assert [s.value for s in allocated.samples] == [512]


def test_stalled_allocation_lookup_does_not_block_local_metrics(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    calls = []
    instance = new_model_instance(
        1,
        "instance",
        1,
        worker_id=1,
        gpu_indexes=[0],
        computed_resource_claim=Allocated(ram=0, vram={0: 512}),
    )

    def stalled_list():
        calls.append(1)
        started.set()
        release.wait(5)
        return SimpleNamespace(items=[instance])

    clientset = SimpleNamespace(model_instances=SimpleNamespace(list=stalled_list))
    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=False),
        collector=SimpleNamespace(
            timed_collect=lambda clientset=None: SimpleNamespace(
                status=_status_with_gpu()
            )
        ),
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        clientset_getter=lambda: clientset,
    )
    monkeypatch.setattr(exporter_module, "ALLOCATED_VRAM_LOOKUP_TIMEOUT_SECONDS", 0.05)

    try:
        began = time.monotonic()
        families = {m.name: m for m in exporter.collect_worker_metrics()}
        elapsed = time.monotonic() - began
        second_families = {m.name: m for m in exporter.collect_worker_metrics()}
    finally:
        release.set()
        for _ in range(100):
            if not exporter._allocated_vram_lookup_in_flight:
                break
            time.sleep(0.01)

    recovered = {m.name: m for m in exporter.collect_worker_metrics()}

    assert started.is_set()
    assert elapsed < 0.5
    assert len(calls) == 2
    assert families["gpustack:worker_node_cpu_cores"].samples[0].value == 8
    assert families["gpustack:worker_node_gram_used_bytes"].samples[0].value == 400
    assert not families["gpustack:worker_node_gram_allocated_bytes"].samples
    assert not second_families["gpustack:worker_node_gram_allocated_bytes"].samples
    assert [
        s.value for s in recovered["gpustack:worker_node_gram_allocated_bytes"].samples
    ] == [512]


def test_allocated_lookup_thread_start_failure_keeps_local_metrics(monkeypatch):
    def fail_start(*args, **kwargs):
        raise RuntimeError("no threads")

    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=False),
        collector=SimpleNamespace(
            timed_collect=lambda clientset=None: SimpleNamespace(
                status=_status_with_gpu()
            )
        ),
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        clientset_getter=lambda: SimpleNamespace(
            model_instances=SimpleNamespace(list=lambda: SimpleNamespace(items=[]))
        ),
    )
    monkeypatch.setattr(exporter_module, "Thread", fail_start)

    families = {m.name: m for m in exporter.collect_worker_metrics()}

    assert not exporter._allocated_vram_lookup_in_flight
    assert families["gpustack:worker_node_cpu_cores"].samples[0].value == 8
    assert not families["gpustack:worker_node_gram_allocated_bytes"].samples


@pytest.fixture
def served_exporter(monkeypatch):
    """An exporter whose registries are isolated and whose uvicorn server is
    mocked, so start() never binds a port."""
    monkeypatch.setattr(exporter_module, "raw_registry", CollectorRegistry())
    monkeypatch.setattr(exporter_module, "unified_registry", CollectorRegistry())
    monkeypatch.setattr(exporter_module, "setup_logging", lambda: None)
    server = MagicMock()
    monkeypatch.setattr(exporter_module.uvicorn, "Server", server)
    exporter = _exporter(
        cache={
            "unified": {"u": GaugeMetricFamily("unified_sample", "d", value=1)},
            "raw": {"r": GaugeMetricFamily("raw_sample", "d", value=2)},
        }
    )
    exporter.collect_worker_metrics = lambda: iter(())
    return exporter, server.return_value


def test_server_startup_exit_is_retried(served_exporter):
    """uvicorn calls sys.exit() when it cannot start, e.g. when the metrics
    port is already in use. The periodic runner must keep retrying instead of
    letting SystemExit end the exporter thread."""
    exporter, server = served_exporter
    stop = threading.Event()
    outcomes = iter([SystemExit(1), None])

    def run():
        error = next(outcomes)
        if error is not None:
            raise error
        stop.set()

    server.run.side_effect = run

    run_periodically(exporter.start, interval=0, stop_event=stop)

    assert server.run.call_count == 2


def test_repeated_starts_publish_each_sample_once(served_exporter):
    """Retried starts share the module-level registries, so each collector is
    registered once and every sample appears once per scrape."""
    exporter, server = served_exporter

    for _ in range(3):
        exporter.start()

    unified = generate_latest(exporter_module.unified_registry).decode()
    raw = generate_latest(exporter_module.raw_registry).decode()
    assert unified.count("unified_sample 1.0") == 1
    assert raw.count("raw_sample 2.0") == 1
