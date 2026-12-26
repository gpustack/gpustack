import logging
import time
from typing import Any, List, Optional, Tuple

from gpustack_runtime.deployer import supported_list as supported_deployers
import gpustack_runtime.detector as _runtime_detector
from gpustack_runtime.detector import (
    detect_devices,
    expand_mig_devices,
    manufacturer_to_backend,
    ManufacturerEnum,
)

from gpustack.detectors.base import GPUDetector
from gpustack.schemas import GPUDeviceStatus, GPUDevicesStatus
from gpustack.schemas.workers import (
    GPUCoreInfo,
    MemoryInfo,
    GPUNetworkInfo,
    RDMAPortStatus,
    TopologyDeviceInfo,
    WorkerTopology,
)
from gpustack.utils.convert import safe_int

logger = logging.getLogger(__name__)

try:
    from gpustack_runtime.detector.__types__ import (
        stringify_devices_distance as _types_stringify_devices_distance,
    )
except ImportError:
    _types_stringify_devices_distance = None

get_devices_topologies = getattr(_runtime_detector, "get_devices_topologies", None)
normalize_topology = getattr(_runtime_detector, "normalize_topology", None)
detect_rdma_ports = getattr(_runtime_detector, "detect_rdma_ports", None)
collect_rdma_port_counters = getattr(
    _runtime_detector, "collect_rdma_port_counters", None
)
get_gpu_rdma_affinities = getattr(_runtime_detector, "get_gpu_rdma_affinities", None)
distance_to_topology_tier = getattr(
    _runtime_detector, "distance_to_topology_tier", None
)
stringify_devices_distance = (
    getattr(_runtime_detector, "stringify_devices_distance", None)
    or _types_stringify_devices_distance
)

_FALLBACK_DISTANCE_TIERS = {
    0: "self",
    5: "fast",
    10: "switch",
    20: "switch",
    30: "host",
    40: "cross_cpu",
    50: "cross_cpu",
}

_FALLBACK_DISTANCE_LABELS = {
    0: "X",
    5: "LINK",
    10: "PIX",
    20: "PXB",
    30: "PHB",
    40: "NODE",
    50: "SYS",
}


def _mig_devices_addressable() -> bool:
    """
    Whether a MIG-partitioned card's MIG devices are what this worker deploys
    onto, which is what decides whether they belong in the inventory.

    Detection reports the physical card and carries its MIG devices in the
    ``mig_devices`` appendix. On Kubernetes clusters that is the whole story:
    the operator's device-manager partitions on demand, so the card is the only
    stable inventory item and a model asks for a slice of it through an
    InstanceType. Docker clusters have no such partitioner — MIG instances are
    created out-of-band with ``nvidia-smi mig``, not per workload — so there the
    instances are the allocatable devices, and a MIG-enabled card itself can run
    nothing.

    The deployer that would run the workload owns the answer, so that the
    inventory can never list a device the deploy path cannot address.
    """
    deployers = supported_deployers()
    return bool(deployers) and deployers[0].allowed_mig_devices


def detect_runtime_devices() -> list:
    """The devices of this node with their usage, as deployments address them."""
    devs = detect_devices(fast=False) or []
    # Substitute a MIG-partitioned card with its MIG devices where they are
    # the deployable ones.
    if devs and _mig_devices_addressable():
        devs = expand_mig_devices(devs)
    return devs


class Runtime(GPUDetector):
    """
    Detect GPUs using gpustack-runtime.
    """

    def is_available(self) -> bool:
        return True

    def gather_gpu_info(self) -> GPUDevicesStatus:
        ret: GPUDevicesStatus = []

        # Detect devices.
        devs = detect_runtime_devices()
        if not devs:
            return ret

        # Convert to GPUDevicesInfo.
        for dev in devs:
            gpudev = GPUDeviceStatus(
                vendor=dev.manufacturer.value,
                type=manufacturer_to_backend(dev.manufacturer),
                index=dev.index,
                device_index=dev.index,
                device_chip_index=0,
                name=dev.name,
                uuid=dev.uuid,
                driver_version=dev.driver_version,
                runtime_version=dev.runtime_version,
                compute_capability=dev.compute_capability,
                core=GPUCoreInfo(
                    total=dev.cores or 0,
                    utilization_rate=dev.cores_utilization,
                ),
                memory=MemoryInfo(
                    total=(
                        int(dev.memory * (1 << 20)) if dev.memory is not None else 0
                    ),  # MiB -> Bytes
                    used=(
                        int(dev.memory_used * (1 << 20))
                        if dev.memory_used is not None
                        else 0
                    ),  # MiB -> Bytes
                    utilization_rate=dev.memory_utilization,
                ),
                temperature=dev.temperature,
                power=dev.power,
                power_used=dev.power_used,
            )
            # Correct device_index if possible.
            if "card_id" in dev.appendix and dev.appendix["card_id"] is not None:
                gpudev.device_index = safe_int(dev.appendix["card_id"])
            # Correct device_chip_index if possible.
            if "device_id" in dev.appendix and dev.appendix["device_id"] is not None:
                gpudev.device_chip_index = safe_int(dev.appendix["device_id"])
            # Record architecture if possible.
            if (
                "arch_family" in dev.appendix
                and dev.appendix["arch_family"] is not None
            ):
                gpudev.arch_family = str(dev.appendix["arch_family"])
            # Record network for Ascend devices if possible.
            if dev.manufacturer == ManufacturerEnum.ASCEND:
                gpudev_network = GPUNetworkInfo(
                    inet=dev.appendix["roce_ip"] if "roce_ip" in dev.appendix else "",
                    netmask=(
                        dev.appendix["roce_mask"] if "roce_mask" in dev.appendix else ""
                    ),
                    gateway=(
                        dev.appendix["roce_gateway"]
                        if "roce_gateway" in dev.appendix
                        else ""
                    ),
                )
                if gpudev_network.inet:
                    gpudev_network.status = "up"
                    gpudev.network = gpudev_network

            hints = _topology_hints(dev.appendix or {})
            if hints:
                gpudev.topology_hints = hints

            ret.append(gpudev)

        return ret


# --------------------------------------------------------------------------- #
# Where a device sits beyond the host, as the runtime reports it.             #
# --------------------------------------------------------------------------- #

NVIDIA_CLIQUE_KEY = "nvidia.com/gpu.clique"

_ZERO_UUID = "00000000-0000-0000-0000-000000000000"


def _topology_hints(appendix: dict) -> dict:
    """Translate a device's appendix into topology label keys.

    A single-host HGX (H100/H200 with NVSwitch) reports its fabric as
    COMPLETED with an all-zero cluster UUID and clique 0; passing that through
    would put every HGX in the fleet into one shared domain, so a zero UUID is
    read as "no multi-node domain".
    """
    hints = {}
    cluster_uuid = appendix.get("fabric_cluster_uuid")
    clique = appendix.get("fabric_clique_id")
    if cluster_uuid and cluster_uuid != _ZERO_UUID and clique is not None:
        hints[NVIDIA_CLIQUE_KEY] = f"{cluster_uuid}.{clique}"

    return hints


def _distance_to_tier(distance: int) -> str:
    if distance_to_topology_tier is not None:
        tier = distance_to_topology_tier(distance)
        return tier.value if hasattr(tier, "value") else str(tier)
    return _FALLBACK_DISTANCE_TIERS.get(distance, "unknown")


def _distance_to_label(distance: int) -> str:
    if stringify_devices_distance is not None:
        return str(stringify_devices_distance(distance))
    return _FALLBACK_DISTANCE_LABELS.get(distance, "N/A")


def gather_rdma_ports() -> List[RDMAPortStatus]:
    """Discover physical RDMA port static inventory via gpustack-runtime.

    Returns:
        A list of ``RDMAPortStatus`` entries, or an empty list when RDMA
        discovery is unavailable or encounters an error.
    """
    if detect_rdma_ports is None:
        return []
    try:
        ports = detect_rdma_ports() or []
        return [
            RDMAPortStatus(
                adapter=p.adapter,
                port=p.port,
                link_layer=p.link_layer,
                state=p.state,
                state_code=getattr(p, "state_code", 0),
                phys_state=getattr(p, "phys_state", "") or "",
                rate_gbps=getattr(p, "rate_gbps", None),
                netdev=getattr(p, "netdev", None),
                pci_bdf=getattr(p, "pci_bdf", None),
                numa_node=getattr(p, "numa_node", None),
                supported_counters=list(getattr(p, "supported_counters", None) or []),
            )
            for p in ports
        ]
    except Exception as e:
        logger.warning("Failed to gather RDMA ports: %s", e)
        return []


def gather_rdma_counters() -> List[Any]:
    """Collect live RDMA port counters via gpustack-runtime.

    Returns:
        A list of ``RDMAPortCounters`` objects, or an empty list when RDMA
        counter collection is unavailable or encounters an error.
    """
    if collect_rdma_port_counters is None:
        return []
    try:
        return list(collect_rdma_port_counters() or [])
    except Exception as e:
        logger.debug("Failed to gather RDMA port counters: %s", e)
        return []


def _compute_gpu_rdma_affinity(
    devices: List[TopologyDeviceInfo],
    rdma_ports: Optional[List[RDMAPortStatus]],
) -> Tuple[List[List[int]], List[List[str]], List[List[str]]]:
    if (
        not rdma_ports
        or get_gpu_rdma_affinities is None
        or not any(d.bdf for d in devices)
        or not any(p.pci_bdf for p in rdma_ports)
    ):
        return [], [], []
    try:
        gpu_bdfs = [d.bdf or "" for d in devices]
        distances = get_gpu_rdma_affinities(gpu_bdfs, rdma_ports) or []
        tiers = [[_distance_to_tier(d) for d in row] for row in distances]
        labels = [[_distance_to_label(d) for d in row] for row in distances]
        return distances, tiers, labels
    except Exception as e:
        logger.debug("Failed to compute GPU-to-RDMA affinities: %s", e)
        return [], [], []


def _normalize_single_topology(topo: Any) -> Optional[dict]:
    if normalize_topology is not None:
        structured = normalize_topology(topo)
    elif hasattr(topo, "to_structured_dict"):
        structured = topo.to_structured_dict()
    else:
        return None
    return structured if isinstance(structured, dict) else None


def _select_primary_topology(
    candidates: List[Tuple[dict, List[TopologyDeviceInfo]]],
    gpu_devices: Optional[GPUDevicesStatus],
) -> Tuple[dict, List[TopologyDeviceInfo]]:
    reported_uuids = {d.uuid for d in (gpu_devices or []) if getattr(d, "uuid", None)}
    reported_vendors = {
        str(d.vendor).lower() for d in (gpu_devices or []) if getattr(d, "vendor", None)
    }

    def _score(
        item: Tuple[dict, List[TopologyDeviceInfo]],
    ) -> Tuple[int, int, int, int]:
        structured, devices = item
        uuid_matches = sum(
            1
            for d in devices
            if (d.uuid and d.uuid in reported_uuids)
            or (d.parent_uuid and d.parent_uuid in reported_uuids)
        )
        manufacturer = str(structured.get("manufacturer") or "").lower()
        vendor_match = 1 if manufacturer and manufacturer in reported_vendors else 0
        matched = 1 if uuid_matches > 0 or vendor_match else 0
        return (matched, 1 if len(devices) >= 2 else 0, uuid_matches, len(devices))

    return max(candidates, key=_score)


def gather_node_topology(
    rdma_ports: Optional[List[RDMAPortStatus]] = None,
    gpu_devices: Optional[GPUDevicesStatus] = None,
) -> Optional[WorkerTopology]:
    """Collect normalized single-node GPU and GPU-to-RDMA interconnect topology.

    Runs against physical GPUs across all supported detectors so onboard iGPUs
    do not shadow discrete accelerator topologies and MIG-expanded Docker
    workers retain physical BDF, UUID, and parent UUID correlation keys.

    Args:
        rdma_ports: Optional discovered RDMA port inventory used to compute
            GPU-to-RDMA PCIe affinity matrices.
        gpu_devices: Optional detected worker GPU devices used to prefer the
            matching primary accelerator topology on multi-vendor hosts.

    Returns:
        A ``WorkerTopology`` model, or ``None`` when topology is unavailable.
    """
    if get_devices_topologies is None:
        return None
    try:
        topologies = get_devices_topologies(fast=False) or []
        if not topologies:
            return None

        candidates: List[Tuple[dict, List[TopologyDeviceInfo]]] = []
        for topo in topologies:
            structured = _normalize_single_topology(topo)
            if not structured:
                continue
            devices = [
                TopologyDeviceInfo.model_validate(d)
                for d in (structured.get("devices") or [])
            ]
            if devices:
                candidates.append((structured, devices))

        if not candidates:
            return None

        structured, devices = _select_primary_topology(candidates, gpu_devices)
        gpu_rdma_distances, gpu_rdma_tiers, gpu_rdma_labels = (
            _compute_gpu_rdma_affinity(devices, rdma_ports)
        )
        if len(devices) < 2 and not gpu_rdma_distances:
            return None

        return WorkerTopology(
            manufacturer=str(structured.get("manufacturer") or ""),
            devices=devices,
            distances=structured.get("distances") or [],
            tiers=structured.get("tiers") or [],
            labels=structured.get("labels") or [],
            cross_cpu_pairs=structured.get("cross_cpu_pairs") or [],
            degraded_pairs=structured.get("degraded_pairs") or [],
            gpu_rdma_distances=gpu_rdma_distances,
            gpu_rdma_tiers=gpu_rdma_tiers,
            gpu_rdma_labels=gpu_rdma_labels,
            collected_at=time.time(),
        )
    except Exception as e:
        logger.warning("Failed to gather node topology: %s", e)
        return None
