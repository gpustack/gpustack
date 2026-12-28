"""Usage-focused dashboard response contracts."""

from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from gpustack.schemas.common import DatabaseId
from gpustack.schemas.dashboard import ModelSummary


class DashboardMetrics(BaseModel):
    input_tokens: int = 0
    input_cached_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    api_requests: int = 0
    active_users: int = 0


class DashboardBucket(DashboardMetrics):
    start: datetime
    end: datetime


class DashboardRank(DashboardMetrics):
    id: Optional[int] = None
    name: str


class DashboardRoute(DashboardMetrics):
    key: str
    id: Optional[int] = None
    name: str
    deleted: bool = False


class DashboardRouteTrend(BaseModel):
    key: str
    total_tokens: List[int] = Field(default_factory=list)
    api_requests: List[int] = Field(default_factory=list)


class DashboardApiKey(DashboardMetrics):
    id: Optional[int] = None
    name: str
    user_name: Optional[str] = None
    deleted: bool = False


class DashboardDeploymentSummary(ModelSummary):
    period_token_count: int = 0


class DashboardOption(BaseModel):
    id: int
    name: str


class DashboardResourceItem(BaseModel):
    id: int
    name: str
    state: str


class DashboardResourceGroup(BaseModel):
    total: int = 0
    unhealthy: int = 0
    states: Dict[str, int] = Field(default_factory=dict)
    unhealthy_items: List[DashboardResourceItem] = Field(default_factory=list)


class DashboardResourceSummary(BaseModel):
    clusters: DashboardResourceGroup = Field(default_factory=DashboardResourceGroup)
    workers: DashboardResourceGroup = Field(default_factory=DashboardResourceGroup)
    gpus: DashboardResourceGroup = Field(default_factory=DashboardResourceGroup)
    deployments: DashboardResourceGroup = Field(default_factory=DashboardResourceGroup)
    replicas: DashboardResourceGroup = Field(default_factory=DashboardResourceGroup)
    gpu_utilization: Optional[float] = None
    vram_utilization: Optional[float] = None
    vram_allocated: Optional[int] = None
    vram_total: Optional[int] = None


class DashboardQuery(BaseModel):
    model_config = ConfigDict(extra='forbid')

    period: Literal['24h', '7d', '30d'] = '7d'
    cluster_id: Optional[DatabaseId] = Field(default=None, gt=0)


class DashboardOverview(BaseModel):
    period: Literal['24h', '7d', '30d']
    timezone: str
    generated_at: datetime
    start: datetime
    end: datetime
    previous_start: datetime
    previous_end: datetime
    current: DashboardMetrics
    previous: DashboardMetrics
    today: DashboardMetrics
    lifetime: DashboardMetrics
    buckets: List[DashboardBucket]
    routes_by_tokens: List[DashboardRoute]
    routes_by_requests: List[DashboardRoute]
    route_trends: List[DashboardRouteTrend] = Field(default_factory=list)
    route_count: int
    users_by_tokens: List[DashboardRank]
    users_by_requests: List[DashboardRank]
    api_keys_by_tokens: List[DashboardApiKey] = Field(default_factory=list)
    api_keys_by_requests: List[DashboardApiKey] = Field(default_factory=list)
    active_models: List[DashboardDeploymentSummary]
    clusters: List[DashboardOption]
    unassigned_cluster_requests: int = 0
    resources: DashboardResourceSummary = Field(
        default_factory=DashboardResourceSummary
    )
