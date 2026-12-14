from datetime import datetime, timezone
from enum import Enum
from typing import ClassVar, Dict, Optional, Any, TYPE_CHECKING
from typing_extensions import Annotated, deprecated
from pydantic import (
    ConfigDict,
    BaseModel,
    PositiveInt,
    field_validator,
    model_validator,
    Field as PydanticField,
)
from urllib.parse import urlparse
from sqlmodel import (
    Field,
    SQLModel,
    JSON,
    Column,
    Text,
    Relationship,
    Integer,
    ForeignKey,
)
from sqlalchemy import String
from gpustack import envs
from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import (
    ListParams,
    PaginatedList,
    UTCDateTime,
    pydantic_column_type,
)
from typing import List
from sqlalchemy.orm import declarative_base

from gpustack.utils.network import format_url_host, is_heartbeat_offline
from .clusters import ClusterProvider, Cluster, WorkerPool

if TYPE_CHECKING:
    from gpustack.schemas.principals import Principal
from gpustack.schemas.config import (
    PredefinedConfigNoDefaults,
    ModelInstanceProxyModeEnum,
)

Base = declarative_base()


class UtilizationInfo(BaseModel):
    total: int = Field(default=None)
    utilization_rate: Optional[float] = Field(default=None)  # rang from 0 to 100


class MemoryInfo(UtilizationInfo):
    is_unified_memory: bool = Field(default=False)
    used: Optional[int] = Field(default=None)
    # Not written by workers anymore — they neither know nor need to track
    # what's scheduled on them. Persisted DB values stay None going forward.
    # On the /v2/workers response this is populated server-side from current
    # ModelInstance bindings; see policies.resource_view.compute_worker_allocated.
    allocated: Annotated[
        Optional[int],
        deprecated(
            "Allocated is computed server-side on each /v2/workers query "
            "from the current set of ModelInstance bindings; this field "
            "on the worker-reported status is no longer populated and "
            "should not be read directly."
        ),
    ] = Field(default=None)
    allocatable: Optional[int] = Field(
        default=None,
        description=(
            "Bytes the scheduler may still place here, after current claims and "
            "system reservations. Computed by the server for responses."
        ),
    )


class CPUInfo(UtilizationInfo):
    pass


class GPUCoreInfo(UtilizationInfo):
    pass


class GPUNetworkInfo(BaseModel):
    status: str = Field(default="down")  # Network status (up/down)
    inet: str = Field(default="")  # IPv4 address
    netmask: str = Field(default="")  # Subnet mask
    mac: str = Field(default="")  # MAC address
    gateway: str = Field(default="")  # Default gateway
    iface: Optional[str] = Field(default=None)  # Network interface name
    mtu: Optional[int] = Field(default=None)  # Maximum Transmission Unit


class SwapInfo(UtilizationInfo):
    used: Optional[int] = Field(default=None)
    pass


class GPUDeviceInfo(BaseModel):
    vendor: Optional[str] = Field(default="")
    """
    Manufacturer of the GPU device, e.g. nvidia, amd, ascend, etc.
    """
    type: Optional[str] = Field(default="")
    """
    Device runtime backend type, e.g. cuda, rocm, cann, etc.
    """
    index: Optional[int] = Field(default=None)
    """
    GPU index, which is the logic ID of the GPU chip,
    which is a human-readable index and counted from 0 generally.
    It might be recognized as the GPU device ID in some cases, when there is no more than one GPU chip on the same card.
    """
    device_index: Optional[int] = Field(default=0)
    """
    GPU device index, which is the index of the onboard GPU device.
    In Linux, it can be retrieved under the /dev/ path.
    For example, /dev/nvidia0 (the first Nvidia card), /dev/davinci2(the third Ascend card), etc.
    """
    device_chip_index: Optional[int] = Field(default=0)
    """
    GPU device chip index, which is the index of the GPU chip on the card.
    It works with `device_index` to identify a GPU chip uniquely.
    For example, the first chip on the first card is 0, and the second chip on the first card is 1.
    """
    arch_family: Optional[str] = Field(default=None)
    """
    Architecture family of the GPU device.
    """
    name: str = Field(default="")
    """
    GPU name, e.g. NVIDIA A100-SXM4-40GB, NVIDIA RTX 3090, AMD MI100, Ascend 310P, etc.
    """
    uuid: Optional[str] = Field(default="")
    """
    UUID is a unique identifier assigned to each GPU device.
    """
    driver_version: Optional[str] = Field(default=None)
    """
    Driver version of the GPU device, e.g. for NVIDIA GPUs.
    """
    runtime_version: Optional[str] = Field(default=None)
    """
    Runtime version of the GPU device, e.g. CUDA version for NVIDIA GPUs.
    """
    compute_capability: Optional[str] = Field(default=None)
    """
    Compute compatibility version of the GPU device, e.g. for NVIDIA GPUs.
    """


class GPUDeviceStatus(GPUDeviceInfo):
    core: Optional[GPUCoreInfo] = Field(sa_column=Column(JSON), default=None)
    """
    Core information of the GPU device.
    """
    memory: Optional[MemoryInfo] = Field(sa_column=Column(JSON), default=None)
    """
    Memory information of the GPU device.
    """
    temperature: Optional[float] = Field(default=None)
    """
    Temperature of the GPU device in Celsius.
    """
    power: Optional[float] = Field(default=None)
    """
    Power management limit of the GPU device in Watts.
    """
    power_used: Optional[float] = Field(default=None)
    """
    Current power consumption of the GPU device in Watts.
    """
    network: Optional[GPUNetworkInfo] = Field(sa_column=Column(JSON), default=None)
    """
    Network information of the GPU device, mainly for Ascend devices.
    """
    topology_hints: Optional[Dict[str, str]] = Field(
        sa_column=Column(JSON), default=None
    )
    """
    Where this device sits beyond the host, as the device itself reports it:
    today the NVLink domain it belongs to, keyed by topology label key
    (`nvidia.com/gpu.clique`). Per device; the worker-level
    `WorkerStatus.topology_facts` is derived from these and is what the
    scheduler reads.
    """


class GPUMaintenance(BaseModel):
    enabled: bool = False
    message: Optional[str] = None


class GPUDeviceConfig(BaseModel):
    uuid: Optional[str] = None
    type: Optional[str] = None
    index: Optional[int] = None
    labels: Dict[str, str] = Field(default_factory=dict)
    maintenance: Optional[GPUMaintenance] = None


class GPUDeviceStatusPublic(GPUDeviceStatus):
    model_config = ConfigDict(from_attributes=True)

    labels: Dict[str, str] = Field(default_factory=dict)
    maintenance: Optional[GPUMaintenance] = Field(default=None)


GPUDevicesStatus = List[GPUDeviceStatus]


class MountPoint(BaseModel):
    name: str = Field(default="")
    mount_point: str = Field(default="")
    mount_from: str = Field(default="")
    total: int = Field(default=None)  # in bytes
    used: Optional[int] = Field(default=None)
    free: Optional[int] = Field(default=None)
    available: Optional[int] = Field(default=None)


FileSystemInfo = List[MountPoint]


class OperatingSystemInfo(BaseModel):
    name: str = Field(default="")
    version: str = Field(default="")


class KernelInfo(BaseModel):
    name: str = Field(default="")
    release: str = Field(default="")
    version: str = Field(default="")
    architecture: str = Field(default="")


class UptimeInfo(BaseModel):
    uptime: float = Field(default=None)  # in seconds
    boot_time: str = Field(default="")


class SystemReserved(BaseModel):
    ram: Optional[int] = Field(default=None)
    vram: Optional[int] = Field(default=None)


class RPCServer(BaseModel):
    pid: Optional[int] = None
    port: Optional[int] = None
    gpu_index: Optional[int] = None


class WorkerStateEnum(str, Enum):
    r"""
    Enum for Worker State

    State Transition Diagram:

    Phase 1: Provisioning Controller          |  Phase 2: Healthcheck Controller
    ------------------------------------------|------------------------------------
    PENDING > PROVISIONING > INITIALIZING > READY < -----|----------->  UNREACHABLE
                |             |         |      ^         |       (Worker Endpoint Unreachable)
                |             |         |      |         |
                |-------------|---------|------|         └----------->   NOT_READY
                \_____________________________/|                 (Worker Stop Posting Status)
                                   ERROR       | (Provisioning failed)       ^
                                     |         |        |                    |
                                     v         |        v                    |
                                 DELETING  <---┘ (provisioning end)          |
                                               |                             |
                                               |                             |
    Phase 3: Upgrade and Maintain              |                             |
    -------------------------------------------|-----------------------------|-----
                                               v                             |
                                           MAINTENANCE <---------------------┘
                                           (Back to Ready/Not Ready after maintenance completed)
    """

    NOT_READY = "not_ready"
    READY = "ready"
    UNREACHABLE = "unreachable"
    PENDING = "pending"
    PROVISIONING = "provisioning"
    INITIALIZING = "initializing"
    DELETING = "deleting"
    ERROR = "error"
    MAINTENANCE = "maintenance"

    @property
    def is_provisioning(self) -> bool:
        return self in [
            WorkerStateEnum.PENDING,
            WorkerStateEnum.PROVISIONING,
            WorkerStateEnum.INITIALIZING,
            WorkerStateEnum.DELETING,
            WorkerStateEnum.ERROR,
        ]


class SystemInfo(BaseModel):
    cpu: Optional[CPUInfo] = Field(sa_column=Column(JSON), default=None)
    memory: Optional[MemoryInfo] = Field(sa_column=Column(JSON), default=None)
    swap: Optional[SwapInfo] = Field(sa_column=Column(JSON), default=None)
    filesystem: Optional[FileSystemInfo] = Field(sa_column=Column(JSON), default=None)
    os: Optional[OperatingSystemInfo] = Field(sa_column=Column(JSON), default=None)
    kernel: Optional[KernelInfo] = Field(sa_column=Column(JSON), default=None)
    uptime: Optional[UptimeInfo] = Field(sa_column=Column(JSON), default=None)


class Maintenance(BaseModel):
    enabled: bool = False
    message: Optional[str] = None
    worker_proxy_heartbeat_lost: Optional[bool] = PydanticField(
        default=None,
        json_schema_extra={"readOnly": True},
        description=(
            "Server-observed heartbeat loss for a worker inference proxy when "
            "active reachability checks are disabled."
        ),
    )


PD_CONFIGURED_KV_CONDUCTOR = "configured_kv_conductor"
PD_FROZEN_BACKEND_FAMILY = "frozen_backend_family"
PD_SGLANG_TOKENIZER_ONLY = "sglang_tokenizer_only"


class RDMAPortStatus(BaseModel):
    adapter: str
    port: int
    link_layer: str
    state: str
    state_code: int = 0
    phys_state: str = ""
    rate_gbps: Optional[float] = None
    netdev: Optional[str] = None
    pci_bdf: Optional[str] = None
    numa_node: Optional[int] = None
    supported_counters: List[str] = Field(default_factory=list)


class TopologyDeviceInfo(BaseModel):
    index: int
    bdf: Optional[str] = None
    uuid: Optional[str] = None
    parent_uuid: Optional[str] = None
    name: Optional[str] = None
    cpu_affinity: str = ""
    numa_affinity: str = ""
    links_count: Optional[int] = None
    links_active_count: Optional[int] = None
    degraded: bool = False


class WorkerTopology(BaseModel):
    manufacturer: str = ""
    devices: List[TopologyDeviceInfo] = Field(default_factory=list)
    distances: List[List[int]] = Field(default_factory=list)
    tiers: List[List[str]] = Field(default_factory=list)
    labels: List[List[str]] = Field(default_factory=list)
    cross_cpu_pairs: List[List[int]] = Field(default_factory=list)
    degraded_pairs: List[List[int]] = Field(default_factory=list)
    gpu_rdma_distances: List[List[int]] = Field(default_factory=list)
    gpu_rdma_tiers: List[List[str]] = Field(default_factory=list)
    gpu_rdma_labels: List[List[str]] = Field(default_factory=list)
    collected_at: Optional[float] = None


class WorkerStatus(SystemInfo):
    """
    rpc_servers: Deprecated
    """

    pd_execution_versions: List[int] = Field(default_factory=list)
    """Stored PD plan schemas this Worker can execute."""

    pd_execution_features: List[str] = Field(default_factory=list)
    """Optional features supported by the Worker's stored PD plan runtime."""

    gpu_devices: Optional[GPUDevicesStatus] = Field(
        sa_column=Column(JSON), default=None
    )
    supports_router_cpu_recovery: bool = False
    """Whether the Worker can confirm a Router has stopped before reassignment."""
    supports_non_model_workload: bool = False
    """Whether the Worker applies non-model container CPU and memory settings."""
    checks_pod_memory: bool = False
    """Whether the Worker checks the engine Pod's memory before a guarded sleep."""
    rpc_servers: Optional[Dict[int, RPCServer]] = Field(
        sa_column=Column(JSON), default=None
    )
    topology_facts: Optional[Dict[str, str]] = Field(
        sa_column=Column(JSON), default=None
    )
    """
    The worker's discovered position, keyed by topology label key: today the
    NVLink domain its cards agree on. Read under `Worker.labels`, so a
    hand-filled label always wins over a discovered fact.
    """
    rdma_ports: Optional[List[RDMAPortStatus]] = Field(default=None)
    topology: Optional[WorkerTopology] = Field(default=None)

    kv_transfer_ifname: Optional[str] = Field(
        default=None,
        description=(
            "KV transfer interface reported from the Worker's local startup "
            "configuration. Null when unset."
        ),
    )
    proxy_ready: Optional[bool] = Field(
        default=None,
        description=(
            "Whether the Worker Proxy HTTP listener is bound and accepting "
            "connections. Null for legacy workers that do not report it."
        ),
    )
    """
    What this worker was TOLD its KV-transfer NIC is -- `--kv-transfer-ifname`, verbatim,
    and `None` when the operator set nothing.

    Reported so the derivation can be told from the override. The rendered
    `HCCL_SOCKET_IFNAME` on a running member equals `Worker.ifname` both when
    the derivation supplies it (a control-plane recipe takes the management
    NIC) and when an operator hand-fills the same name because a multi-NIC host
    refuses to guess, so the rendered env alone cannot tell the two apart. Null
    here with a non-null `ifname` there means derived; non-null means the
    operator is still typing it in.

    The startup value stays separate from the server's Worker override and
    cluster default.
    """

    model_config = ConfigDict(from_attributes=True)

    @classmethod
    def get_default_status(cls) -> 'WorkerStatus':
        return WorkerStatus(
            cpu=CPUInfo(total=0),
            memory=MemoryInfo(total=0, is_unified_memory=False),
            swap=SwapInfo(total=0),
            filesystem=[],
            os=OperatingSystemInfo(name="", version=""),
            kernel=KernelInfo(name="", release="", version="", architecture=""),
            uptime=UptimeInfo(uptime=0, boot_time=""),
            gpu_devices=[],
        )


class WorkerPublicStatus(WorkerStatus):
    gpu_devices: Optional[List[GPUDeviceStatusPublic]] = Field(default=None)


class WorkerStatusStored(BaseModel):
    advertise_address: Optional[str] = None
    hostname: str
    ip: str
    ifname: str
    port: int
    metrics_port: Optional[int] = None

    @field_validator("port", "metrics_port", mode="before")
    @classmethod
    def _reject_boolean_ports(cls, v):
        if isinstance(v, bool):
            raise ValueError("port must be an integer, not a boolean")
        return v

    system_reserved: Optional[SystemReserved] = Field(
        default=None, sa_column=Column(pydantic_column_type(SystemReserved))
    )
    state_message: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    status: Optional[WorkerStatus] = Field(
        sa_column=Column(pydantic_column_type(WorkerStatus))
    )

    worker_uuid: str = Field(sa_column=Column(String(255), nullable=False))
    machine_id: Optional[str] = Field(
        default=None
    )  # The machine ID of the worker, used for identifying the worker in the cluster

    proxy_mode: Optional[ModelInstanceProxyModeEnum] = Field(
        default=ModelInstanceProxyModeEnum.WORKER,
    )


class WorkerStatusPublic(WorkerStatusStored):
    gateway_endpoint: Optional[str] = None


class WorkerLabelOption(BaseModel):
    """Existing values for one exact worker label key."""

    key: str
    values: List[str]


class WorkerLabelsUpdate(BaseModel):
    """Labels to add or overwrite on every selected worker.

    Unspecified keys are preserved. An empty labels dictionary makes no changes.
    """

    worker_ids: List[PositiveInt] = Field(min_length=1)
    labels: Dict[str, str]


class _WorkerEditableFields(SQLModel):
    name: str = Field(index=True, unique=True)
    labels: Dict[str, str] = Field(sa_column=Column(JSON), default={})
    maintenance: Optional[Maintenance] = Field(
        default=None,
        sa_column=Column(pydantic_column_type(Maintenance), default=None),
    )


class WorkerUpdate(_WorkerEditableFields):
    kv_transfer_ifname: Optional[str] = Field(
        default=None,
        description=(
            "KV transfer interface override for this Worker. Omit to preserve "
            "the current override or supply null to clear it."
        ),
    )


class WorkerCreate(WorkerStatusStored, _WorkerEditableFields):
    cluster_id: Optional[int] = Field(
        sa_column=Column(Integer, ForeignKey("clusters.id"), nullable=False),
        default=None,
    )
    # Denormalized from cluster.owner_principal_id for per-row tenant
    # filtering. NULL = belongs to a global cluster (admin-managed).
    owner_principal_id: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, ForeignKey("principals.id"), nullable=True),
    )
    external_id: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )
    worker_version: Optional[str] = Field(
        default=None, sa_column=Column(String(100), nullable=True)
    )


class WorkerBase(WorkerCreate):
    kv_transfer_ifname: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
        description=(
            "Administrator-set KV transfer interface override for this Worker. "
            "A null value inherits the startup setting, cluster default, or "
            "automatic selection."
        ),
    )
    # Administrator-managed per-GPU control-plane configuration (labels and
    # maintenance), stored separately from worker-reported status so frequent
    # status flushes never overwrite operator changes.
    gpu_device_configs: Optional[Dict[str, GPUDeviceConfig]] = Field(
        default=None,
        sa_column=Column(
            pydantic_column_type(Dict[str, GPUDeviceConfig]), nullable=True
        ),
    )

    state: WorkerStateEnum = WorkerStateEnum.NOT_READY
    heartbeat_time: Optional[datetime] = Field(
        sa_column=Column(UTCDateTime), default=None
    )
    unreachable: bool = False
    # SYSTEM principal that represents this worker's registration
    # token. Mirror of clusters.system_principal_id. Nullable +
    # ON DELETE SET NULL so a re-provisioned principal doesn't drag
    # the worker row down. UNIQUE: at most one worker claims a given
    # SYSTEM principal.
    system_principal_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("principals.id", ondelete="SET NULL"),
            nullable=True,
            unique=True,
        ),
    )

    def compute_state(self):
        if self.maintenance and self.maintenance.enabled:
            self.state = WorkerStateEnum.MAINTENANCE
            self.state_message = self.maintenance.message
            return

        if self.state.is_provisioning:
            return
        if self.state == WorkerStateEnum.NOT_READY and self.state_message is not None:
            return

        is_not_ready_flag, last_heartbeat_str = is_heartbeat_offline(
            self,
            envs.WORKER_HEARTBEAT_GRACE_PERIOD,
            datetime.now(timezone.utc),
        )

        if is_not_ready_flag:
            reschedule_minutes = envs.MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD / 60
            self.state = WorkerStateEnum.NOT_READY
            self.state_message = (
                f"Heartbeat lost (last heartbeat: {last_heartbeat_str}). "
                f"If the worker remains unresponsive for more than {reschedule_minutes:.1f} minutes, "
                "the instances on this worker will be rescheduled automatically. "
                "If this downtime is planned maintenance, please enable maintenance mode. "
                "Otherwise, please <a href='/help/troubleshooting/#view-gpustack-logs'>check the worker logs</a>."
            )
            return

        if self.unreachable:
            address = self.get_dial_address()
            healthz_url = f"http://{format_url_host(address)}:{self.port}/healthz"
            msg = (
                "Server cannot access the "
                f"worker's health check endpoint at {healthz_url}. "
                "Please verify the port requirements in the "
                "<a href='/help/installation/requirements/#port-requirements'>documentation</a>"
            )
            self.state = WorkerStateEnum.UNREACHABLE
            self.state_message = msg
            return

        self.state = WorkerStateEnum.READY
        self.state_message = None

    provider: ClusterProvider = Field(default=ClusterProvider.Docker)
    worker_pool_id: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, ForeignKey("worker_pools.id"), nullable=True),
    )  # The worker pool this worker belongs to

    # Not setting foreign key to manage lifecycle
    ssh_key_id: Optional[int] = Field(
        default=None, sa_column=Column(Integer, nullable=True)
    )
    provider_config: Optional[Dict[str, Any]] = Field(
        default=None, sa_column=Column(JSON, nullable=True)
    )

    # Server side proxy field
    proxy_address: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )

    @field_validator("proxy_address", mode="before")
    def validate_proxy_address(cls, v):
        if v is None:
            return v
        if not isinstance(v, str):
            raise ValueError("proxy_address must be a string or None")
        # proxy address must be in url format, e.g. http://1.2.3.4:8000
        result = urlparse(v)
        if not all([result.scheme, result.netloc]):
            raise ValueError("proxy_address must be a valid URL")
        return v

    def get_proxy_address(self) -> Optional[str]:
        """
        Get the proxy address for the worker. If the worker has a proxy_address, return it.
        Otherwise, return None to indicate that no proxy should be used.
        """
        if self.proxy_mode != ModelInstanceProxyModeEnum.TUNNEL:
            return None
        return self.proxy_address

    def is_worker_proxy_ready(self) -> bool:
        """Whether the worker's HTTP proxy listener is ready to accept traffic.

        Returns ``True`` for non-``WORKER`` proxy modes and for legacy workers
        that do not report ``status.proxy_ready`` (``None``).
        """
        if self.proxy_mode != ModelInstanceProxyModeEnum.WORKER:
            return True
        if self.status is None or self.status.proxy_ready is None:
            return True
        return self.status.proxy_ready

    def get_dial_address(self) -> Optional[str]:
        """The host the SERVER dials to reach this worker directly.

        ``ip`` is what the worker reported about itself, and on a cloud host
        that is routinely an address only that host's own network can route --
        a VPC address such as ``10.0.0.37``. ``advertise_address`` is the one
        the worker was told to publish for outside access, so it wins whenever
        it is set.

        NOT the address for the tunnel path: there the request leaves from the
        worker's own side, where ``ip`` is exactly what resolves.
        """
        return self.advertise_address or self.ip


class Worker(WorkerBase, BaseModelMixin, table=True):
    __tablename__ = 'workers'
    id: Optional[int] = Field(default=None, primary_key=True)

    cluster: Cluster = Relationship(
        back_populates="cluster_workers", sa_relationship_kwargs={"lazy": "noload"}
    )
    worker_pool: Optional[WorkerPool] = Relationship(
        back_populates="pool_workers", sa_relationship_kwargs={"lazy": "noload"}
    )
    # 1:1 to the SYSTEM principal representing this worker, via the
    # UNIQUE ``system_principal_id`` FK above. Back-populated from
    # :attr:`Principal.worker`. ``cascade="delete"`` restores the
    # prior worker→principal cleanup semantic (legacy
    # ``principals.worker_id ON DELETE CASCADE``); see the matching
    # comment on :attr:`Cluster.system_principal`.
    system_principal: Optional["Principal"] = Relationship(
        sa_relationship_kwargs={
            "cascade": "delete",
            "lazy": "noload",
            "uselist": False,
            "foreign_keys": "[Worker.system_principal_id]",
        },
        back_populates="worker",
    )

    # This field should be replaced by x509 credential if mTLS is supported.
    token: Optional[str] = Field(default=None, nullable=True)

    @property
    def provision_progress(self) -> Optional[str]:
        """
        The provisioning progress should have following steps:
        1. create_ssh_key
        2. create_instance with created ssh_key
        3. wait_for_started
        4. wait_for_public_ip
        5. [optional] create_volumes_and_attach
        """
        if self.state == WorkerStateEnum.INITIALIZING:
            return "5/5"
        if (
            self.state != WorkerStateEnum.PROVISIONING
            and self.state != WorkerStateEnum.PENDING
        ):
            return None
        format = "{}/{}"
        total = 5
        current = sum(
            [
                self.state == WorkerStateEnum.PROVISIONING,
                self.ssh_key_id is not None,
                self.external_id is not None,
                self.ip is not None and self.ip != "",
                "volume_ids" in (self.provider_config or {}),
            ]
        )
        return format.format(current, total)

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if super().__eq__(other) and isinstance(other, Worker):
            return self.id == other.id
        return False


class WorkerListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "name",
        "state",
        "ip",
        "status.cpu.utilization_rate",
        "status.memory.utilization_rate",
        "gpus",  # gpu count, the same naming pattern as in Clusters
        "created_at",
        "updated_at",
    ]


class WorkerPublic(
    WorkerBase,
):
    id: int
    created_at: datetime
    updated_at: datetime
    me: Optional[bool] = None  # Indicates if the worker is the current worker
    provision_progress: Optional[str] = None  # Indicates the provisioning progress
    cluster_kv_transfer_ifname: Optional[str] = Field(
        default=None,
        description=(
            "Cluster KV transfer interface default. Populated when an "
            "authenticated Worker reads its own record with GET "
            "/v2/workers/{id}. Null when unset or in other responses."
        ),
    )

    status: Optional[WorkerPublicStatus] = None
    gpu_device_configs: Optional[Dict[str, GPUDeviceConfig]] = Field(
        default=None, exclude=True
    )
    worker_uuid: Optional[str] = Field(default=None, exclude=True)
    machine_id: Optional[str] = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _merge_gpu_device_configs(self) -> "WorkerPublic":
        if (
            self.gpu_device_configs is not None
            and self.status is not None
            and self.status.gpu_devices
        ):
            from gpustack.utils.gpu_config import apply_gpu_configs_to_status_model

            apply_gpu_configs_to_status_model(self.status, self.gpu_device_configs)
        return self


class WorkerRegistrationPublic(WorkerPublic):
    token: str
    worker_uuid: str
    worker_config: Optional["PredefinedConfigNoDefaults"] = None
    trace_proxy_enabled: bool = False


WorkersPublic = PaginatedList[WorkerPublic]
