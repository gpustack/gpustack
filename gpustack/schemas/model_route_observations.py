"""Organization management views. Keep these off the model catalog and watch DTOs."""

from datetime import datetime
from typing import Annotated, List, Literal, Optional

from pydantic import BaseModel, BeforeValidator, Field

from gpustack.schemas.model_routes import ModelRoutePublic

RouteId = Annotated[int, Field(gt=0, le=2**31 - 1)]
AttentionKind = Literal["control"]
# Query parameters arrive as strings. Validate their integer values against
# the same choices advertised in OpenAPI.
WindowMinutes = Annotated[Literal[1, 5, 15], BeforeValidator(int)]
DEFAULT_WINDOW_MINUTES: WindowMinutes = 15


class TargetPool(BaseModel):
    local_total: int = 0
    local_ready: int = 0
    external_total: int = 0
    external_enabled: int = 0

    @property
    def total(self) -> int:
        return self.local_total + self.external_total

    @property
    def active(self) -> int:
        return self.local_ready + self.external_enabled


class RouteControl(BaseModel):
    primary: TargetPool = Field(default_factory=TargetPool)
    backup: TargetPool = Field(default_factory=TargetPool)
    flags: List[str] = Field(default_factory=list)


class DeploymentReplicas(BaseModel):
    model_id: int
    ready_replicas: Optional[int]
    replicas: Optional[int]


class ManagedTargetPool(TargetPool):
    # None means the complete deployment set cannot be shown to this caller.
    deployments: Optional[List[DeploymentReplicas]] = None


class ManagedRouteControl(RouteControl):
    """The current deployment projection is independent of target eligibility."""

    primary: ManagedTargetPool = Field(default_factory=ManagedTargetPool)
    backup: ManagedTargetPool = Field(default_factory=ManagedTargetPool)


class UsageEvidence(BaseModel):
    """The interval covers metered reports, not end-to-end HTTP outcomes."""

    status: Literal["available", "partial", "insufficient", "limited"]
    limit_reason: Optional[Literal["volume", "timeout"]] = None
    # A retained failure may be the only report left after ingest deduplication.
    attempts_may_be_missing: bool = False
    start: datetime
    end: datetime
    last_backup_at: Optional[datetime] = None
    last_primary_at: Optional[datetime] = None


class RouteWindow(BaseModel):
    requests: int = 0
    backup_requests: int = 0
    backup_success: int = 0
    primary_success: int = 0
    no_success: int = 0
    # Unattributable groups are excluded from the denominator.
    unknown: int = 0


class RouteMinute(RouteWindow):
    start: datetime


class RouteSummary(BaseModel):
    route_id: int
    control: ManagedRouteControl
    usage: Optional[UsageEvidence] = None


class RouteObservationBatch(BaseModel):
    as_of: datetime
    items: List[RouteSummary]


class TargetResult(BaseModel):
    target_id: int
    name: Optional[str] = None
    role: Literal["primary", "backup"]
    source: Literal["model", "provider"]
    requests: int = 0
    success: int = 0
    model_id: Optional[int] = None
    provider_id: Optional[int] = None


class UsageDetail(BaseModel):
    usage: UsageEvidence
    window: Optional[RouteWindow] = None
    minutes: List[RouteMinute] = Field(default_factory=list)
    targets: List[TargetResult] = Field(default_factory=list)


class RouteObservationDetail(RouteSummary):
    as_of: datetime
    window: Optional[RouteWindow] = None
    minutes: List[RouteMinute] = Field(default_factory=list)
    targets: List[TargetResult] = Field(default_factory=list)


class AttentionCounts(BaseModel):
    total: int = 0
    control: int = 0


class AttentionItem(BaseModel):
    route: ModelRoutePublic
    summary: RouteSummary
    kind: AttentionKind


class AttentionPage(BaseModel):
    as_of: datetime
    counts: AttentionCounts
    items: List[AttentionItem]
    next_cursor: Optional[str] = None


class AttentionQuery(BaseModel):
    kind: Literal[AttentionKind, "all"] = "all"
    route_id: Optional[RouteId] = None
    model_id: Optional[RouteId] = None
    provider_id: Optional[RouteId] = None
    name: Optional[str] = Field(default=None, max_length=255)
    search: Optional[str] = Field(default=None, max_length=255)
    limit: int = Field(default=20, ge=1, le=100)
    cursor: Optional[str] = Field(default=None, max_length=100)
    page: int = Field(default=1, ge=1, le=2**31 - 1)
    perPage: Optional[int] = Field(default=None, ge=1, le=100)
