from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gpustack.detectors.runtime import runtime as runtime_module
from gpustack.schemas.workers import (
    GPUCoreInfo,
    GPUDeviceStatus,
    MemoryInfo,
    RDMAPortStatus,
    TopologyDeviceInfo,
    WorkerStatus,
    WorkerTopology,
)
from gpustack.worker import collector as collector_module
from gpustack.worker.collector import (
    TOPOLOGY_CACHE_TTL_SECONDS,
    WorkerStatusCollector,
)


def _gpu(index=0, uuid="GPU-0", name="NVIDIA H100", device_index=None, chip=0):
    return GPUDeviceStatus(
        vendor="nvidia",
        type="cuda",
        index=index,
        device_index=index if device_index is None else device_index,
        device_chip_index=chip,
        uuid=uuid,
        name=name,
        core=GPUCoreInfo(total=132, utilization_rate=10.0),
        memory=MemoryInfo(total=80 * (1 << 30), used=10 * (1 << 30)),
    )


def _make_collector(gpu_devices_fn=None, custom_gpus=None):
    collector = WorkerStatusCollector(
        cfg=SimpleNamespace(
            get_gpu_devices=lambda: custom_gpus,
            get_system_info=lambda: None,
            get_system_reserved=lambda: {},
            advertise_address=None,
            worker_port=10150,
            worker_metrics_port=10151,
            disable_worker_metrics=False,
            proxy_mode="worker",
            kv_transfer_ifname=None,
        ),
        worker_ip_getter=lambda: "10.0.0.1",
        worker_ifname_getter=lambda: "eth0",
        worker_id_getter=lambda: 1,
        worker_uuid_getter=lambda: "worker-uuid-1",
    )
    collector._detector_factory = SimpleNamespace(
        detect_system_info=lambda: SimpleNamespace(model_dump=lambda: {}),
        detect_gpus=gpu_devices_fn or (lambda: [_gpu(0, "GPU-0"), _gpu(1, "GPU-1")]),
    )
    return collector


def test_worker_status_backward_compatibility_and_rdma_topology_serialization():
    default_status = WorkerStatus.get_default_status()
    assert default_status.rdma_ports is None
    assert default_status.topology is None

    legacy = WorkerStatus.model_validate({"cpu": {"total": 16}, "gpu_devices": []})
    assert legacy.rdma_ports is None
    assert legacy.topology is None

    port = RDMAPortStatus(
        adapter="mlx5_0",
        port=1,
        link_layer="InfiniBand",
        state="ACTIVE",
        state_code=4,
        phys_state="LinkUp",
        rate_gbps=400.0,
        netdev="ib0",
        pci_bdf="0000:07:00.0",
        numa_node=0,
        supported_counters=["link_down", "rx_bytes", "tx_bytes"],
    )
    topo = WorkerTopology(
        manufacturer="nvidia",
        devices=[
            TopologyDeviceInfo(
                index=0,
                bdf="0000:01:00.0",
                uuid="GPU-0",
                name="NVIDIA H100",
                cpu_affinity="0-31",
                numa_affinity="0",
                links_count=18,
                links_active_count=18,
                degraded=False,
            ),
            TopologyDeviceInfo(
                index=1,
                bdf="0000:02:00.0",
                uuid="GPU-1",
                name="NVIDIA H100",
                cpu_affinity="0-31",
                numa_affinity="0",
                links_count=18,
                links_active_count=16,
                degraded=True,
            ),
        ],
        distances=[[0, 5], [5, 0]],
        tiers=[["self", "fast"], ["fast", "self"]],
        labels=[["SELF", "NV16"], ["NV16", "SELF"]],
        cross_cpu_pairs=[],
        degraded_pairs=[[0, 1]],
        gpu_rdma_distances=[[10], [20]],
        gpu_rdma_tiers=[["switch"], ["switch"]],
        gpu_rdma_labels=[["PIX"], ["PXB"]],
        collected_at=1700000000.0,
    )

    status = WorkerStatus(rdma_ports=[port], topology=topo)
    dumped = status.model_dump(mode="json")
    restored = WorkerStatus.model_validate(dumped)
    assert restored.rdma_ports == [port]
    assert restored.topology == topo
    # Static inventory model must not carry volatile counter values.
    assert "link_down" not in RDMAPortStatus.model_fields
    assert "rx_bytes" not in RDMAPortStatus.model_fields


def test_runtime_helpers_degrade_cleanly_on_older_gpustack_runtime(monkeypatch):
    monkeypatch.setattr(runtime_module, "detect_rdma_ports", None)
    monkeypatch.setattr(runtime_module, "collect_rdma_port_counters", None)
    monkeypatch.setattr(runtime_module, "get_devices_topologies", None)
    monkeypatch.setattr(runtime_module, "normalize_topology", None)
    monkeypatch.setattr(runtime_module, "get_gpu_rdma_affinities", None)

    assert runtime_module.gather_rdma_ports() == []
    assert runtime_module.gather_rdma_counters() == []
    assert runtime_module.gather_node_topology() is None


def test_runtime_helpers_degrade_cleanly_on_errors(monkeypatch):
    monkeypatch.setattr(
        runtime_module,
        "detect_rdma_ports",
        MagicMock(side_effect=RuntimeError("sysfs error")),
    )
    monkeypatch.setattr(
        runtime_module,
        "collect_rdma_port_counters",
        MagicMock(side_effect=OSError("netlink error")),
    )
    monkeypatch.setattr(
        runtime_module,
        "get_devices_topologies",
        MagicMock(side_effect=RuntimeError("nvml error")),
    )

    assert runtime_module.gather_rdma_ports() == []
    assert runtime_module.gather_rdma_counters() == []
    assert runtime_module.gather_node_topology() is None


def test_runtime_gather_rdma_ports_and_counters_mapping(monkeypatch):
    raw_ports = [
        SimpleNamespace(
            adapter="mlx5_0",
            port=1,
            link_layer="InfiniBand",
            state="ACTIVE",
            state_code=4,
            phys_state="LinkUp",
            rate_gbps=400.0,
            netdev="ib0",
            pci_bdf="0000:07:00.0",
            numa_node=0,
            supported_counters=["link_down", "rx_bytes"],
        ),
        SimpleNamespace(
            adapter="mlx5_1",
            port=2,
            link_layer="Ethernet",
            state="DOWN",
            state_code=1,
            phys_state="Disabled",
            rate_gbps=None,
            netdev="ens3f1",
            pci_bdf="0000:81:00.1",
            numa_node=1,
            supported_counters=["link_down"],
        ),
    ]
    raw_counters = [SimpleNamespace(adapter="mlx5_0", port=1, link_down=2)]
    monkeypatch.setattr(runtime_module, "detect_rdma_ports", lambda: raw_ports)
    monkeypatch.setattr(
        runtime_module, "collect_rdma_port_counters", lambda: raw_counters
    )

    ports = runtime_module.gather_rdma_ports()
    assert len(ports) == 2
    assert isinstance(ports[0], RDMAPortStatus)
    assert ports[0].adapter == "mlx5_0"
    assert ports[0].supported_counters == ["link_down", "rx_bytes"]
    assert ports[1].state == "DOWN"
    assert ports[1].rate_gbps is None
    assert runtime_module.gather_rdma_counters() == raw_counters


def test_runtime_gather_node_topology_with_real_runtime_topology(monkeypatch):
    if runtime_module.normalize_topology is None:
        pytest.skip("requires gpustack-runtime with normalize_topology support")

    from gpustack_runtime.detector import ManufacturerEnum, Topology
    from gpustack_runtime.detector.__types__ import TopologyDistanceEnum

    topo = Topology(
        manufacturer=ManufacturerEnum.NVIDIA,
        devices_count=2,
        devices_distances=[
            [TopologyDistanceEnum.SELF, TopologyDistanceEnum.LINK],
            [TopologyDistanceEnum.LINK, TopologyDistanceEnum.SELF],
        ],
        devices_cpu_affinities=["0-31", "0-31"],
        devices_numa_affinities=["0", "0"],
        appendices=[
            {
                "index": 0,
                "bdf": "0000:10:00.0",
                "uuid": "GPU-real-0",
                "name": "NVIDIA H100",
                "links_count": 18,
                "links_active_count": 18,
            },
            {
                "index": 1,
                "bdf": "0000:20:00.0",
                "uuid": "GPU-real-1",
                "name": "NVIDIA H100",
                "links_count": 18,
                "links_active_count": 12,
            },
        ],
    )
    monkeypatch.setattr(
        runtime_module, "get_devices_topologies", MagicMock(return_value=[topo])
    )

    result = runtime_module.gather_node_topology()

    assert result is not None
    assert result.manufacturer == "nvidia"
    assert result.tiers == [["self", "fast"], ["fast", "self"]]
    assert result.labels == [["SELF", "NV12"], ["NV12", "SELF"]]
    assert result.devices[1].degraded is True
    assert result.degraded_pairs == [[0, 1]]


def test_runtime_gather_node_topology_degrades_when_unnormalized_legacy_topology(
    monkeypatch,
):
    monkeypatch.setattr(
        runtime_module, "get_devices_topologies", MagicMock(return_value=[object()])
    )
    monkeypatch.setattr(runtime_module, "normalize_topology", None)

    assert runtime_module.gather_node_topology() is None


def test_runtime_gather_node_topology_computes_gpu_rdma_affinities(monkeypatch):
    fake_topo = SimpleNamespace()
    structured = {
        "manufacturer": "nvidia",
        "devices": [
            {
                "index": 0,
                "bdf": "0000:10:00.0",
                "uuid": "GPU-phys-0",
                "parent_uuid": None,
                "name": "NVIDIA H100",
                "cpu_affinity": "0-31",
                "numa_affinity": "0",
                "links_count": 18,
                "links_active_count": 18,
                "degraded": False,
            },
            {
                "index": 1,
                "bdf": "0000:80:00.0",
                "uuid": "GPU-phys-1",
                "parent_uuid": None,
                "name": "NVIDIA H100",
                "cpu_affinity": "32-63",
                "numa_affinity": "1",
                "links_count": 18,
                "links_active_count": 18,
                "degraded": False,
            },
        ],
        "distances": [[0, 50], [50, 0]],
        "tiers": [["self", "cross_cpu"], ["cross_cpu", "self"]],
        "labels": [["SELF", "SYS"], ["SYS", "SELF"]],
        "cross_cpu_pairs": [[0, 1]],
        "degraded_pairs": [],
    }
    rdma_ports = [
        RDMAPortStatus(
            adapter="mlx5_0",
            port=1,
            link_layer="InfiniBand",
            state="ACTIVE",
            state_code=4,
            pci_bdf="0000:11:00.0",
            supported_counters=["link_down"],
        ),
        RDMAPortStatus(
            adapter="mlx5_1",
            port=1,
            link_layer="Ethernet",
            state="DOWN",
            state_code=1,
            pci_bdf="0000:81:00.0",
            supported_counters=[],
        ),
    ]

    get_topo = MagicMock(return_value=[fake_topo])
    norm_topo = MagicMock(return_value=structured)
    affinities = MagicMock(return_value=[[10, 50], [50, 10]])
    monkeypatch.setattr(runtime_module, "get_devices_topologies", get_topo)
    monkeypatch.setattr(runtime_module, "normalize_topology", norm_topo)
    monkeypatch.setattr(runtime_module, "get_gpu_rdma_affinities", affinities)

    result = runtime_module.gather_node_topology(rdma_ports=rdma_ports)

    assert result is not None
    get_topo.assert_called_once_with(fast=False)
    affinities.assert_called_once_with(["0000:10:00.0", "0000:80:00.0"], rdma_ports)
    assert result.manufacturer == "nvidia"
    assert len(result.devices) == 2
    assert result.cross_cpu_pairs == [[0, 1]]
    assert result.gpu_rdma_distances == [[10, 50], [50, 10]]
    assert result.gpu_rdma_tiers == [["switch", "cross_cpu"], ["cross_cpu", "switch"]]
    assert result.gpu_rdma_labels == [["PIX", "SYS"], ["SYS", "PIX"]]
    assert result.collected_at is not None


def test_runtime_gather_node_topology_returns_none_for_single_gpu_without_rdma(
    monkeypatch,
):
    structured = {
        "manufacturer": "nvidia",
        "devices": [
            {
                "index": 0,
                "bdf": "0000:10:00.0",
                "uuid": "GPU-only",
                "parent_uuid": None,
                "name": "NVIDIA L40S",
                "cpu_affinity": "0-15",
                "numa_affinity": "0",
                "links_count": None,
                "links_active_count": None,
                "degraded": False,
            }
        ],
        "distances": [[0]],
        "tiers": [["self"]],
        "labels": [["SELF"]],
        "cross_cpu_pairs": [],
        "degraded_pairs": [],
    }
    monkeypatch.setattr(
        runtime_module, "get_devices_topologies", MagicMock(return_value=[object()])
    )
    monkeypatch.setattr(
        runtime_module, "normalize_topology", MagicMock(return_value=structured)
    )

    assert runtime_module.gather_node_topology(rdma_ports=[]) is None
    assert runtime_module.gather_node_topology(rdma_ports=None) is None


def test_mig_expanded_docker_worker_preserves_physical_bdf_and_parent_uuid(
    monkeypatch,
):
    # On MIG-expanded Docker workers, status.gpu_devices contains synthetic
    # MIG instances (indexes 0..3), while physical topology describes the 2
    # underlying cards keyed by physical BDF, uuid, and parent_uuid.
    structured = {
        "manufacturer": "nvidia",
        "devices": [
            {
                "index": 0,
                "bdf": "0000:10:00.0",
                "uuid": "GPU-card-0",
                "parent_uuid": "GPU-card-0",
                "name": "NVIDIA A100-SXM4-80GB",
                "cpu_affinity": "0-31",
                "numa_affinity": "0",
                "links_count": 12,
                "links_active_count": 12,
                "degraded": False,
            },
            {
                "index": 1,
                "bdf": "0000:20:00.0",
                "uuid": "GPU-card-1",
                "parent_uuid": "GPU-card-1",
                "name": "NVIDIA A100-SXM4-80GB",
                "cpu_affinity": "0-31",
                "numa_affinity": "0",
                "links_count": 12,
                "links_active_count": 12,
                "degraded": False,
            },
        ],
        "distances": [[0, 5], [5, 0]],
        "tiers": [["self", "fast"], ["fast", "self"]],
        "labels": [["SELF", "NV12"], ["NV12", "SELF"]],
        "cross_cpu_pairs": [],
        "degraded_pairs": [],
    }
    monkeypatch.setattr(runtime_module, "_mig_devices_addressable", lambda: True)
    monkeypatch.setattr(
        runtime_module, "get_devices_topologies", MagicMock(return_value=[object()])
    )
    monkeypatch.setattr(
        runtime_module, "normalize_topology", MagicMock(return_value=structured)
    )
    monkeypatch.setattr(runtime_module, "detect_rdma_ports", MagicMock(return_value=[]))

    mig_gpus = [
        _gpu(index=0, uuid="MIG-card0-slice0", device_index=0),
        _gpu(index=1, uuid="MIG-card0-slice1", device_index=0),
        _gpu(index=2, uuid="MIG-card1-slice0", device_index=1),
        _gpu(index=3, uuid="MIG-card1-slice1", device_index=1),
    ]
    collector = _make_collector(gpu_devices_fn=lambda: mig_gpus)

    reported = collector.collect(initial=False)

    assert len(reported.status.gpu_devices) == 4
    assert reported.status.topology is not None
    assert len(reported.status.topology.devices) == 2
    assert [
        (d.bdf, d.uuid, d.parent_uuid) for d in reported.status.topology.devices
    ] == [
        ("0000:10:00.0", "GPU-card-0", "GPU-card-0"),
        ("0000:20:00.0", "GPU-card-1", "GPU-card-1"),
    ]


def test_collector_fingerprint_cache_skips_5s_scrapes_and_refreshes_on_ttl(
    monkeypatch,
):
    assert TOPOLOGY_CACHE_TTL_SECONDS >= 60.0

    now = [1000.0]
    monkeypatch.setattr(collector_module.time, "monotonic", lambda: now[0])

    rdma_port = RDMAPortStatus(
        adapter="mlx5_0",
        port=1,
        link_layer="InfiniBand",
        state="ACTIVE",
        state_code=4,
        pci_bdf="0000:11:00.0",
        supported_counters=["link_down"],
    )
    topo = WorkerTopology(
        manufacturer="nvidia",
        devices=[
            TopologyDeviceInfo(index=0, bdf="0000:10:00.0", uuid="GPU-0"),
            TopologyDeviceInfo(index=1, bdf="0000:20:00.0", uuid="GPU-1"),
        ],
        distances=[[0, 5], [5, 0]],
        tiers=[["self", "fast"], ["fast", "self"]],
        labels=[["SELF", "NV12"], ["NV12", "SELF"]],
        collected_at=1000.0,
    )

    gather_rdma = MagicMock(return_value=[rdma_port])
    gather_topo = MagicMock(return_value=topo)
    monkeypatch.setattr(collector_module, "gather_rdma_ports", gather_rdma)
    monkeypatch.setattr(collector_module, "gather_node_topology", gather_topo)

    current_gpus = [[_gpu(0, "GPU-0"), _gpu(1, "GPU-1")]]
    collector = _make_collector(gpu_devices_fn=lambda: list(current_gpus[0]))

    # First collect populates cache.
    first = collector.collect(initial=False)
    assert first.status.rdma_ports == [rdma_port]
    assert first.status.topology == topo
    assert gather_rdma.call_count == 1
    assert gather_topo.call_count == 1

    # Repeated 5-second scrapes hit the fingerprint cache without re-probing.
    for _ in range(5):
        now[0] += 5.0
        cached = collector.timed_collect(initial=False)
        assert cached.status.rdma_ports == [rdma_port]
        assert cached.status.topology == topo
    assert gather_rdma.call_count == 1
    assert gather_topo.call_count == 1

    # Hardware fingerprint change (e.g. MIG reconfiguration) refreshes immediately.
    current_gpus[0] = [_gpu(0, "MIG-0"), _gpu(1, "MIG-1"), _gpu(2, "MIG-2")]
    now[0] += 5.0
    collector.collect(initial=False)
    assert gather_rdma.call_count == 2
    assert gather_topo.call_count == 2

    # Advancing past TTL refreshes even with the same fingerprint.
    now[0] += TOPOLOGY_CACHE_TTL_SECONDS + 1.0
    collector.collect(initial=False)
    assert gather_rdma.call_count == 3
    assert gather_topo.call_count == 3


@pytest.mark.parametrize("mode", ["initial", "custom_detector"])
def test_collector_skips_topology_and_rdma_on_initial_or_custom_detector(
    mode, monkeypatch
):
    gather_rdma = MagicMock(side_effect=AssertionError("should not probe RDMA"))
    gather_topo = MagicMock(side_effect=AssertionError("should not probe topology"))
    monkeypatch.setattr(collector_module, "gather_rdma_ports", gather_rdma)
    monkeypatch.setattr(collector_module, "gather_node_topology", gather_topo)

    if mode == "initial":
        collector = _make_collector()
        reported = collector.collect(initial=True)
    else:
        custom_gpus = [_gpu(0, "GPU-custom")]
        collector = _make_collector(custom_gpus=custom_gpus)
        reported = collector.collect(initial=False)

    assert reported.status.rdma_ports is None
    assert reported.status.topology is None
    gather_rdma.assert_not_called()
    gather_topo.assert_not_called()


def test_collector_isolates_topology_and_rdma_errors_from_worker_status(
    monkeypatch, caplog
):
    monkeypatch.setattr(
        runtime_module,
        "detect_rdma_ports",
        MagicMock(side_effect=RuntimeError("rdma failure")),
    )
    monkeypatch.setattr(
        runtime_module,
        "get_devices_topologies",
        MagicMock(side_effect=RuntimeError("topology failure")),
    )

    collector = _make_collector()
    with caplog.at_level("WARNING", logger=runtime_module.__name__):
        reported = collector.collect(initial=False)

    assert reported.state_message is None
    assert len(reported.status.gpu_devices) == 2
    assert reported.status.rdma_ports == []
    assert reported.status.topology is None
    assert "Failed to gather RDMA ports" in caplog.text
    assert "Failed to gather node topology" in caplog.text


def test_runtime_gather_node_topology_prefers_discrete_multi_gpu_over_onboard_igpu(
    monkeypatch,
):
    if runtime_module.normalize_topology is None:
        pytest.skip("requires gpustack-runtime with normalize_topology support")

    from gpustack_runtime.detector import ManufacturerEnum, Topology
    from gpustack_runtime.detector.__types__ import TopologyDistanceEnum

    igpu_topo = Topology(manufacturer=ManufacturerEnum.AMD, devices_count=1)
    igpu_topo.appendices[0] = {
        "index": 0,
        "bdf": "0000:00:02.0",
        "uuid": "AMD-IGPU-0",
        "name": "AMD Integrated Graphics",
    }

    nvidia_topo = Topology(manufacturer=ManufacturerEnum.NVIDIA, devices_count=2)
    nvidia_topo.devices_distances = [
        [TopologyDistanceEnum.SELF, TopologyDistanceEnum.LINK],
        [TopologyDistanceEnum.LINK, TopologyDistanceEnum.SELF],
    ]
    nvidia_topo.appendices[0] = {
        "index": 0,
        "bdf": "0000:10:00.0",
        "uuid": "GPU-nv-0",
        "name": "NVIDIA H100",
    }
    nvidia_topo.appendices[1] = {
        "index": 1,
        "bdf": "0000:20:00.0",
        "uuid": "GPU-nv-1",
        "name": "NVIDIA H100",
    }

    seen_fast = []

    def fake_get_topologies(fast=True):
        seen_fast.append(fast)
        return [igpu_topo, nvidia_topo]

    monkeypatch.setattr(runtime_module, "get_devices_topologies", fake_get_topologies)

    result = runtime_module.gather_node_topology(
        gpu_devices=[_gpu(0, "GPU-nv-0"), _gpu(1, "GPU-nv-1")]
    )
    assert seen_fast == [False]
    assert result is not None
    assert result.manufacturer == "nvidia"
    assert [d.uuid for d in result.devices] == ["GPU-nv-0", "GPU-nv-1"]
