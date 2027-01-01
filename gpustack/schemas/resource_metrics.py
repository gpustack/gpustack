"""Native hardware details, independent of deployment permissions."""

from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, FiniteFloat

from gpustack.schemas.autoscaling import ModelInstanceSleepStatus
from gpustack.schemas.model_metrics import (
    MetricDimensions,
    MetricStatus,
    ModelMetric,
    ResourceDevice,
)
from gpustack.schemas.workers import RDMAPortStatus, WorkerPublic, WorkerTopology

ClusterMetricStatistic = Literal['current', 'avg', 'max']


class ResourcePlacement(BaseModel):
    worker_id: int
    worker_name: str
    worker_ip: Optional[str] = None
    gpu_indexes: List[int] = Field(default_factory=list)
    is_main: bool = False


class ResourceAssociation(BaseModel):
    id: int
    name: str
    model_id: int
    model_name: str
    state: str
    state_message: Optional[str] = None
    download_progress: Optional[float] = None
    sleep_status: Optional[ModelInstanceSleepStatus] = None
    role: Optional[str] = None
    backend: Optional[str] = None
    backend_version: Optional[str] = None
    gpu_device_ids: List[str] = Field(default_factory=list)
    spans_workers: bool = False
    placements: List[ResourcePlacement] = Field(default_factory=list)
    placements_complete: bool = False


class ResourceDetail(BaseModel):
    worker: WorkerPublic
    can_edit: bool = False
    cluster_name: Optional[str] = None
    selected_device_id: Optional[str] = None
    devices: List[ResourceDevice] = Field(default_factory=list)
    instances: List[ResourceAssociation] = Field(default_factory=list)
    rdma_ports: List[RDMAPortStatus] = Field(default_factory=list)
    topology: Optional[WorkerTopology] = None


class ResourceMetrics(BaseModel):
    worker_id: int
    selected_device_id: Optional[str] = None
    source: Literal['hardware'] = 'hardware'
    available: bool = False
    reason: Optional[str] = None
    start: FiniteFloat
    end: FiniteFloat
    step: int
    last_refreshed_at: FiniteFloat
    history_scope: str = 'owner_qualified_current_resource'
    devices: List[ResourceDevice] = Field(default_factory=list)
    rdma_ports: List[RDMAPortStatus] = Field(default_factory=list)
    metrics: Dict[str, ModelMetric] = Field(default_factory=dict)


class ClusterMetricSeries(BaseModel):
    name: str
    statistic: ClusterMetricStatistic
    dimensions: MetricDimensions = Field(default_factory=MetricDimensions)
    points: List[Tuple[FiniteFloat, Optional[FiniteFloat]]] = Field(
        default_factory=list
    )


class ClusterMetricSummary(BaseModel):
    statistic: ClusterMetricStatistic
    dimensions: MetricDimensions = Field(default_factory=MetricDimensions)
    value: Optional[FiniteFloat]
    sample_count: Optional[FiniteFloat] = None


class ClusterMetric(BaseModel):
    kind: Literal['gauge'] = 'gauge'
    unit: str
    measurement_scope: str
    status: MetricStatus = 'no_data'
    reason: Optional[str] = None
    supported_statistics: List[ClusterMetricStatistic] = Field(default_factory=list)
    series: List[ClusterMetricSeries] = Field(default_factory=list)
    summaries: List[ClusterMetricSummary] = Field(default_factory=list)


class ClusterMetrics(BaseModel):
    cluster_id: int
    source: Literal['hardware'] = 'hardware'
    available: bool = False
    reason: Optional[str] = None
    start: FiniteFloat
    end: FiniteFloat
    step: int
    last_refreshed_at: FiniteFloat
    history_scope: str = 'owner_qualified_cluster_resources'
    worker_count: int = 0
    ready_worker_count: int = 0
    gpu_count: int = 0
    metrics: Dict[str, ClusterMetric] = Field(default_factory=dict)
