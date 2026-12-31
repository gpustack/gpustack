import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import GaugeMetricFamily
import pytest

from gpustack.api.exceptions import ServiceUnavailableException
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
    http_list = MagicMock(side_effect=AssertionError("HTTP fallback"))
    clientset = SimpleNamespace(
        model_instances=SimpleNamespace(
            list_cached=lambda: SimpleNamespace(items=[instance]),
            list=http_list,
        )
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
    http_list.assert_not_called()


def test_unsynchronized_cache_omits_allocated_without_http_fallback():
    instance = new_model_instance(
        1,
        "instance",
        1,
        worker_id=1,
        gpu_indexes=[0],
        computed_resource_claim=Allocated(ram=0, vram={0: 512}),
    )
    synced = [False]
    http_list = MagicMock(side_effect=AssertionError("HTTP fallback"))

    def list_cached():
        if not synced[0]:
            raise ServiceUnavailableException(
                message="ModelInstance cache is not synchronized"
            )
        return SimpleNamespace(items=[instance])

    clientset = SimpleNamespace(
        model_instances=SimpleNamespace(list_cached=list_cached, list=http_list)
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

    unavailable = {m.name: m for m in exporter.collect_worker_metrics()}

    assert unavailable["gpustack:worker_node_cpu_cores"].samples[0].value == 8
    assert unavailable["gpustack:worker_node_gram_used_bytes"].samples[0].value == 400
    assert not unavailable["gpustack:worker_node_gram_allocated_bytes"].samples

    synced[0] = True
    recovered = {m.name: m for m in exporter.collect_worker_metrics()}

    assert [
        s.value for s in recovered["gpustack:worker_node_gram_allocated_bytes"].samples
    ] == [512]
    http_list.assert_not_called()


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


def _rdma_port_counter(
    *,
    adapter="mlx5_0",
    port=1,
    link_layer="InfiniBand",
    state="ACTIVE",
    state_code=4,
    rate_gbps=400.0,
    netdev="ib0",
    pci_bdf="0000:07:00.0",
    link_down=2,
    pcs_symbol_errors=5,
    fec_corrected_bits=100,
    fec_corrected_blocks=10,
    fec_uncorrectable_blocks=0,
    port_rcv_errors=1,
    port_xmit_discards=0,
    excessive_buffer_overrun_errors=0,
    np_cnp_sent=None,
    rp_cnp_handled=None,
    out_of_buffer=3,
    rx_bytes=4096,
    tx_bytes=8192,
):
    return SimpleNamespace(
        adapter=adapter,
        port=port,
        link_layer=link_layer,
        state=state,
        state_code=state_code,
        rate_gbps=rate_gbps,
        netdev=netdev,
        pci_bdf=pci_bdf,
        link_down=link_down,
        pcs_symbol_errors=pcs_symbol_errors,
        fec_corrected_bits=fec_corrected_bits,
        fec_corrected_blocks=fec_corrected_blocks,
        fec_uncorrectable_blocks=fec_uncorrectable_blocks,
        port_rcv_errors=port_rcv_errors,
        port_xmit_discards=port_xmit_discards,
        excessive_buffer_overrun_errors=excessive_buffer_overrun_errors,
        np_cnp_sent=np_cnp_sent,
        rp_cnp_handled=rp_cnp_handled,
        out_of_buffer=out_of_buffer,
        rx_bytes=rx_bytes,
        tx_bytes=tx_bytes,
    )


def _rdma_exporter(
    *,
    owner_principal_id=17,
    worker_name="gpu-node-01",
    server_worker_name="gpu-node-01",
    worker_id=7,
    worker_uuid="worker-uuid-7",
):
    payload = {
        "id": worker_id,
        "me": True,
        "owner_principal_id": owner_principal_id,
    }
    if server_worker_name is not None:
        payload["name"] = server_worker_name

    response = MagicMock()
    response.json.return_value = payload
    http = MagicMock()
    http.get.return_value = response
    clientset = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        model_instances=SimpleNamespace(list_cached=lambda: SimpleNamespace(items=[])),
    )
    status = SimpleNamespace(
        os=None,
        kernel=None,
        uptime=None,
        cpu=SimpleNamespace(total=8, utilization_rate=20.0),
        memory=SimpleNamespace(total=10000, used=2000),
        gpu_devices=[],
        filesystem=[],
    )
    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=False),
        collector=SimpleNamespace(
            timed_collect=lambda clientset=None: SimpleNamespace(status=status)
        ),
        worker_name_getter=lambda: worker_name,
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: worker_id,
        worker_uuid_getter=lambda: worker_uuid,
        clientset_getter=lambda: clientset,
    )
    return exporter, status, response


def test_rdma_metrics_exact_names_multi_port_single_family_and_unavailable_omission(
    monkeypatch,
):
    port_active = _rdma_port_counter(
        adapter="mlx5_0",
        port=1,
        link_layer="InfiniBand",
        state="ACTIVE",
        state_code=4,
        rate_gbps=400.0,
        netdev="ib0",
        pci_bdf="0000:07:00.0",
        link_down=2,
        pcs_symbol_errors=5,
        fec_corrected_bits=100,
        fec_corrected_blocks=10,
        fec_uncorrectable_blocks=0,
        port_rcv_errors=1,
        port_xmit_discards=0,
        excessive_buffer_overrun_errors=0,
        np_cnp_sent=None,
        rp_cnp_handled=None,
        out_of_buffer=3,
        rx_bytes=4096,
        tx_bytes=8192,
    )
    port_down = _rdma_port_counter(
        adapter="mlx5_1",
        port=2,
        link_layer="Ethernet",
        state="DOWN",
        state_code=1,
        rate_gbps=None,
        netdev="ens3f1",
        pci_bdf="0000:81:00.1",
        link_down=7,
        pcs_symbol_errors=None,
        fec_corrected_bits=None,
        fec_corrected_blocks=None,
        fec_uncorrectable_blocks=None,
        port_rcv_errors=None,
        port_xmit_discards=None,
        excessive_buffer_overrun_errors=None,
        np_cnp_sent=12,
        rp_cnp_handled=9,
        out_of_buffer=-1,
        rx_bytes=float("nan"),
        tx_bytes=0,
    )
    monkeypatch.setattr(
        exporter_module,
        "gather_rdma_counters",
        lambda: [port_active, port_down],
    )

    exporter, status, _ = _rdma_exporter()
    exporter.refresh_worker_identity()

    emitted = list(exporter._collect_stable_hardware(status))
    # Every metric family name must be emitted at most once (single family across ports).
    family_names = [m.name for m in emitted]
    assert len(family_names) == len(set(family_names))

    samples_by_name = {}
    for family in emitted:
        for sample in family.samples:
            samples_by_name.setdefault(sample.name, []).append(sample)

    # Exact port_info sample name and 10 labels.
    info_samples = samples_by_name["gpustack:worker_rdma_port_info"]
    assert len(info_samples) == 2
    assert all(s.value == 1.0 for s in info_samples)
    assert info_samples[0].labels == {
        "worker_id": "7",
        "worker_uuid": "worker-uuid-7",
        "owner_principal_id": "17",
        "adapter": "mlx5_0",
        "port": "1",
        "link_layer": "InfiniBand",
        "netdev": "ib0",
        "pci_bdf": "0000:07:00.0",
        "rate_gbps": "400",
        "worker_name": "gpu-node-01",
    }
    assert info_samples[1].labels == {
        "worker_id": "7",
        "worker_uuid": "worker-uuid-7",
        "owner_principal_id": "17",
        "adapter": "mlx5_1",
        "port": "2",
        "link_layer": "Ethernet",
        "netdev": "ens3f1",
        "pci_bdf": "0000:81:00.1",
        "rate_gbps": "",
        "worker_name": "gpu-node-01",
    }

    # Exact port_state with strictly immutable 6 labels (DOWN port stays present).
    state_samples = samples_by_name["gpustack:worker_rdma_port_state"]
    assert [
        (s.labels["adapter"], s.labels["port"], s.value) for s in state_samples
    ] == [
        ("mlx5_0", "1", 4.0),
        ("mlx5_1", "2", 1.0),
    ]
    immutable_keys = {
        "worker_id",
        "worker_uuid",
        "owner_principal_id",
        "adapter",
        "port",
        "link_layer",
    }
    assert all(set(s.labels.keys()) == immutable_keys for s in state_samples)

    # All 13 cumulative counters have exact _total sample names (never _total_total).
    expected_counters = {
        "gpustack:worker_rdma_link_down_total": {
            ("mlx5_0", "1"): 2,
            ("mlx5_1", "2"): 7,
        },
        "gpustack:worker_rdma_pcs_symbol_errors_total": {("mlx5_0", "1"): 5},
        "gpustack:worker_rdma_fec_corrected_bits_total": {("mlx5_0", "1"): 100},
        "gpustack:worker_rdma_fec_corrected_blocks_total": {("mlx5_0", "1"): 10},
        "gpustack:worker_rdma_fec_uncorrectable_blocks_total": {("mlx5_0", "1"): 0},
        "gpustack:worker_rdma_port_rcv_errors_total": {("mlx5_0", "1"): 1},
        "gpustack:worker_rdma_port_xmit_discards_total": {("mlx5_0", "1"): 0},
        "gpustack:worker_rdma_excessive_buffer_overrun_errors_total": {
            ("mlx5_0", "1"): 0
        },
        "gpustack:worker_rdma_np_cnp_sent_total": {("mlx5_1", "2"): 12},
        "gpustack:worker_rdma_rp_cnp_handled_total": {("mlx5_1", "2"): 9},
        "gpustack:worker_rdma_out_of_buffer_total": {("mlx5_0", "1"): 3},
        "gpustack:worker_rdma_rx_bytes_total": {("mlx5_0", "1"): 4096},
        "gpustack:worker_rdma_tx_bytes_total": {
            ("mlx5_0", "1"): 8192,
            ("mlx5_1", "2"): 0,
        },
    }
    for name, expected_values in expected_counters.items():
        assert name in samples_by_name, f"missing counter {name}"
        assert f"{name}_total" not in samples_by_name
        samples = samples_by_name[name]
        assert all(set(s.labels.keys()) == immutable_keys for s in samples)
        actual = {(s.labels["adapter"], s.labels["port"]): s.value for s in samples}
        assert actual == expected_values

    # Verify Prometheus text exposition serializes cleanly without duplicate TYPEs.
    reg = CollectorRegistry()
    reg.register(exporter)
    text = generate_latest(reg).decode()
    assert text.count("# TYPE gpustack:worker_rdma_link_down_total counter") == 1
    assert text.count("# TYPE gpustack:worker_rdma_port_info gauge") == 1
    assert text.count("# TYPE gpustack:worker_rdma_port_state gauge") == 1


def test_rdma_counter_labels_stay_immutable_across_netdev_and_worker_name_renames(
    monkeypatch,
):
    current_port = [_rdma_port_counter(netdev="ens3f0", link_down=1)]
    monkeypatch.setattr(
        exporter_module, "gather_rdma_counters", lambda: list(current_port)
    )

    exporter, status, response = _rdma_exporter(
        worker_name="node-before", server_worker_name="node-before"
    )
    exporter.refresh_worker_identity()
    before_samples = {
        s.name: s.labels
        for m in exporter._collect_stable_hardware(status)
        for s in m.samples
        if s.name.startswith("gpustack:worker_rdma_")
    }

    # Rename both netdev and server-verified worker_name.
    current_port[0] = _rdma_port_counter(netdev="eth_rdma_renamed", link_down=4)
    response.json.return_value = {
        "id": 7,
        "me": True,
        "owner_principal_id": 17,
        "name": "node-after",
    }
    exporter.refresh_worker_identity()
    after_samples = {
        s.name: s.labels
        for m in exporter._collect_stable_hardware(status)
        for s in m.samples
        if s.name.startswith("gpustack:worker_rdma_")
    }

    assert before_samples["gpustack:worker_rdma_port_info"]["netdev"] == "ens3f0"
    assert (
        before_samples["gpustack:worker_rdma_port_info"]["worker_name"] == "node-before"
    )
    assert (
        after_samples["gpustack:worker_rdma_port_info"]["netdev"] == "eth_rdma_renamed"
    )
    assert (
        after_samples["gpustack:worker_rdma_port_info"]["worker_name"] == "node-after"
    )

    # State and every cumulative counter label set is 100% unchanged.
    for metric_name_key in before_samples:
        if metric_name_key == "gpustack:worker_rdma_port_info":
            continue
        assert after_samples[metric_name_key] == before_samples[metric_name_key]
        assert "netdev" not in after_samples[metric_name_key]
        assert "worker_name" not in after_samples[metric_name_key]
        assert "rate_gbps" not in after_samples[metric_name_key]


def test_rdma_global_worker_owner_and_expired_identity_suppression(monkeypatch):
    now = [500.0]
    monkeypatch.setattr(exporter_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        exporter_module,
        "gather_rdma_counters",
        lambda: [_rdma_port_counter()],
    )

    exporter, status, _ = _rdma_exporter(owner_principal_id=None)

    # Before identity refresh, no RDMA metrics are emitted.
    assert list(exporter._collect_stable_hardware(status)) == []

    # After refresh for global worker (owner_principal_id=None), owner label is "".
    exporter.refresh_worker_identity()
    rdma_samples = [
        s
        for m in exporter._collect_stable_hardware(status)
        for s in m.samples
        if s.name.startswith("gpustack:worker_rdma_")
    ]
    assert rdma_samples
    assert all(s.labels["owner_principal_id"] == "" for s in rdma_samples)

    # Once identity TTL expires, all RDMA metrics are suppressed.
    now[0] += exporter_module.HARDWARE_IDENTITY_TTL_SECONDS
    assert list(exporter._collect_stable_hardware(status)) == []


def test_rdma_counter_collection_error_does_not_block_host_metrics(monkeypatch):
    from gpustack.detectors.runtime import runtime as runtime_module

    monkeypatch.setattr(
        runtime_module,
        "collect_rdma_port_counters",
        MagicMock(side_effect=RuntimeError("rdma scrape boom")),
    )

    exporter, status, _ = _rdma_exporter()
    exporter.refresh_worker_identity()

    emitted = {m.name: m for m in exporter._collect_stable_hardware(status)}
    assert "gpustack:worker_host_cpu_utilization_percent" in emitted
    assert not any(name.startswith("gpustack:worker_rdma_") for name in emitted)


def test_rdma_port_info_falls_back_to_worker_name_getter_and_keeps_init_port(
    monkeypatch,
):
    monkeypatch.setattr(
        exporter_module,
        "gather_rdma_counters",
        lambda: [
            _rdma_port_counter(
                adapter="mlx5_2",
                port=1,
                link_layer="InfiniBand",
                state="INIT",
                state_code=2,
                netdev=None,
                pci_bdf=None,
                rate_gbps=200.0,
            )
        ],
    )
    exporter, status, _ = _rdma_exporter(
        worker_name="fallback-node", server_worker_name=None
    )
    exporter.refresh_worker_identity()

    samples_by_name = {
        s.name: s
        for m in exporter._collect_stable_hardware(status)
        for s in m.samples
        if s.name.startswith("gpustack:worker_rdma_")
    }
    info = samples_by_name["gpustack:worker_rdma_port_info"]
    assert info.labels["worker_name"] == "fallback-node"
    assert info.labels["netdev"] == ""
    assert info.labels["pci_bdf"] == ""
    assert info.labels["rate_gbps"] == "200"
    assert samples_by_name["gpustack:worker_rdma_port_state"].value == 2.0


def test_cache_service_metrics_proxy_relays_loopback_metrics(monkeypatch):
    from fastapi.testclient import TestClient

    captured = {}

    class _FakeResponse:
        status_code = 200
        headers = {"content-type": "text/plain; version=0.0.4"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_bytes(self):
            yield b"lmcache_mp_l1_usage_ratio 0.5\n"

    class _FakeClient:
        def __init__(self, **kwargs):
            captured["client_kwargs"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, method, url):
            captured["method"] = method
            captured["url"] = url
            return _FakeResponse()

    monkeypatch.setattr(exporter_module.httpx, "Client", _FakeClient)

    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=True),
        collector=None,
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        cache_service_metrics_target_getter=lambda instance_id: (
            (40011, "/metrics") if instance_id == 31 else None
        ),
    )
    client = TestClient(exporter._build_app())

    resp = client.get("/cache-service-metrics/31")
    assert resp.status_code == 200
    assert resp.text == "lmcache_mp_l1_usage_ratio 0.5\n"
    assert captured["method"] == "GET"
    assert captured["url"] == "http://127.0.0.1:40011/metrics"
    assert captured["client_kwargs"]["follow_redirects"] is False
    assert captured["client_kwargs"]["trust_env"] is False

    # Unknown instances return 404 without making any upstream call.
    assert client.get("/cache-service-metrics/999").status_code == 404


@pytest.mark.parametrize(
    "target",
    [
        None,
        (True, "/metrics"),
        (0, "/metrics"),
        (70000, "/metrics"),
        (40011, "/../env"),
        (40011, "/./metrics"),
        (40011, "//metrics"),
        (40011, "/%2e%2e/env"),
        (40011, "/metrics foo"),
        (40011, "/metrics\x7f"),
        (40011, "/metrics?x=1"),
        (40011, "http://127.0.0.1/env"),
    ],
)
def test_cache_service_metrics_proxy_rejects_invalid_targets(target):
    from fastapi.testclient import TestClient

    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=True),
        collector=None,
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        cache_service_metrics_target_getter=lambda _instance_id: target,
    )
    client = TestClient(exporter._build_app())

    assert client.get("/cache-service-metrics/31").status_code == 404


@pytest.mark.parametrize("status_code", [302, 401, 500])
def test_cache_service_metrics_proxy_rejects_non_200_responses(
    monkeypatch, status_code
):
    from fastapi.testclient import TestClient

    class _FakeResponse:
        def __init__(self):
            self.status_code = status_code
            self.headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_bytes(self):
            yield b"secret"

    class _FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, method, url):
            return _FakeResponse()

    monkeypatch.setattr(exporter_module.httpx, "Client", _FakeClient)
    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=True),
        collector=None,
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        cache_service_metrics_target_getter=lambda _id: (40011, "/metrics"),
    )
    client = TestClient(exporter._build_app())

    resp = client.get("/cache-service-metrics/31")
    assert resp.status_code == 502
    assert resp.content == b""


def test_cache_service_metrics_proxy_caps_oversized_responses(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(exporter_module, "MAX_CACHE_SERVICE_METRICS_BYTES", 8)

    class _FakeResponse:
        status_code = 200
        headers = {"content-type": "text/plain"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_bytes(self):
            yield b"0123456789"

    class _FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, method, url):
            return _FakeResponse()

    monkeypatch.setattr(exporter_module.httpx, "Client", _FakeClient)
    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=True),
        collector=None,
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        cache_service_metrics_target_getter=lambda _id: (40011, "/metrics"),
    )
    client = TestClient(exporter._build_app())

    assert client.get("/cache-service-metrics/31").status_code == 502


def test_cache_service_metrics_proxy_returns_503_on_connect_error(monkeypatch):
    from fastapi.testclient import TestClient

    class _FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, method, url):
            raise exporter_module.httpx.ConnectError("connection refused")

    monkeypatch.setattr(exporter_module.httpx, "Client", _FakeClient)
    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=True),
        collector=None,
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        cache_service_metrics_target_getter=lambda _id: (40011, "/metrics"),
    )
    client = TestClient(exporter._build_app())

    assert client.get("/cache-service-metrics/31").status_code == 503


def test_cache_service_metrics_proxy_enforces_overall_deadline(monkeypatch):
    from fastapi.testclient import TestClient

    clock = [100.0]
    monkeypatch.setattr(exporter_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(exporter_module, "CACHE_SERVICE_METRICS_TIMEOUT_SECONDS", 5.0)

    class _FakeResponse:
        status_code = 200
        headers = {"content-type": "text/plain"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_bytes(self):
            yield b"first\n"
            clock[0] += 6.0
            yield b"second\n"

    class _FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, method, url):
            return _FakeResponse()

    monkeypatch.setattr(exporter_module.httpx, "Client", _FakeClient)
    exporter = MetricExporter(
        cfg=SimpleNamespace(worker_metrics_port=10151, disable_openapi_docs=True),
        collector=None,
        worker_name_getter=lambda: "w",
        worker_ip_getter=lambda: "10.0.0.1",
        worker_id_getter=lambda: 1,
        cache_service_metrics_target_getter=lambda _id: (40011, "/metrics"),
    )
    client = TestClient(exporter._build_app())

    assert client.get("/cache-service-metrics/31").status_code == 503
