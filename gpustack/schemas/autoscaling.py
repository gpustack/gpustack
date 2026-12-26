"""Autoscaling of deployments, engines that sleep, and GPUs that take turns.

``gpustack.schemas.models`` offers all of it as well.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field as PydanticField, field_validator
from sqlmodel import Field


class AutoscalingTrigger(BaseModel):
    """One metric that drives a deployment's (or one role's) replica count.

    Total-type metrics compare against ``target_per_replica``; ratio-type
    metrics against ``target_ratio``.
    """

    type: str = Field(min_length=1, max_length=64)
    enabled: bool = True
    target_per_replica: Optional[float] = Field(default=None, gt=0)
    target_ratio: Optional[float] = Field(default=None, gt=0, le=1)
    token_scope: Optional[Literal["total", "output"]] = None
    """Which tokens a throughput metric counts: prompt and generated ones, or
    generated ones only. None counts both."""


class AutoscalingRolePolicy(BaseModel):
    """Replica bounds and triggers of one role of a PD deployment."""

    min_replicas: Optional[int] = Field(default=None, ge=0)
    max_replicas: Optional[int] = Field(default=None, ge=1)
    triggers: List[AutoscalingTrigger] = Field(default_factory=list)


class AutoscalingColdStart(BaseModel):
    """What a request meets while the deployment has no ready replica."""

    mode: Literal["hold_and_forward", "immediate_route_dispatch"] = "hold_and_forward"
    max_hold_sec: int = Field(default=60, ge=0, le=300)


class AutoscalingSleep(BaseModel):
    """Whether scale-down keeps idle engines asleep on their device."""

    enabled: bool = False
    level: Literal["auto", "L1", "L2"] = "auto"
    max_warm_cache_replicas: Optional[int] = Field(default=None, ge=0)


DEFAULT_DRAIN_TIMEOUT_SECONDS = 300
MAX_DRAIN_TIMEOUT_SECONDS = 3600


class AutoscalingPolicy(BaseModel):
    """Autoscaling configuration attached to a Model.

    Only the shape and the per-field ranges live here, because the same class
    reads stored rows back. Rules relating fields to each other or to the
    deployment belong to ``Plugin.validate_model_write``. Response-only keys a
    client echoes back (``benchmark_spec_matched``) are ignored.
    """

    enabled: bool = False
    paused: bool = False
    dry_run: bool = False
    """Whether decisions are only recorded. The replica count is then the user's,
    as while paused, and nothing starts or stops the deployment by itself."""
    preset_profile: Optional[str] = Field(default=None, max_length=64)

    capacity_source: Optional[Literal["benchmark", "manual"]] = None
    benchmark_selection_mode: Optional[Literal["auto", "manual"]] = None
    benchmark_id: Optional[int] = None
    calibrated_spec_digest: Optional[str] = None
    headroom_factor: float = Field(default=0.8, gt=0, le=1)

    min_replicas: Optional[int] = Field(default=None, ge=0)
    max_replicas: Optional[int] = Field(default=None, ge=1)

    scale_up_window_sec: int = Field(default=30, ge=10, le=300)
    scale_down_window_sec: int = Field(default=300, ge=10)
    scale_up_cooldown_sec: int = Field(default=30, ge=0)
    scale_down_peak_percentile: float = Field(default=1.0, ge=0.9, le=1)
    """Which percentile of ``scale_down_window_sec`` counts as its peak. 1.0 is the
    highest value there was; a lower one leaves out short spikes."""

    @field_validator("scale_down_peak_percentile", mode="before")
    @classmethod
    def _reject_bool_scale_down_peak_percentile(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(
                "scale_down_peak_percentile must be a number, not a boolean"
            )
        return value

    scale_down_stabilization_sec: int = Field(default=60, ge=0)
    scale_to_zero_window_sec: int = Field(default=1800, ge=60)
    scale_up_max_step: int = Field(default=4, ge=1)
    drain_timeout_sec: int = Field(
        default=DEFAULT_DRAIN_TIMEOUT_SECONDS, ge=0, le=MAX_DRAIN_TIMEOUT_SECONDS
    )

    qos_tier: Literal["critical", "production", "batch", "legacy_locked"] = (
        "legacy_locked"
    )
    can_preempt: bool = False
    preemption_grace_sec: Optional[int] = Field(default=None, ge=0, le=3600)
    """How long requests in flight may hold a replica that has to make room for
    another deployment. None takes the default of the tier."""

    pool_min_serve_sec: Optional[int] = Field(default=None, ge=15, le=300)
    """How long the deployment may serve on a GPU of a resource pool that others
    wait for. None takes the time slice of the pool. No effect outside a pool."""
    pool_idle_grace_sec: Optional[int] = Field(default=None, ge=0, le=30)
    """How long it may stay idle there before it makes room for others, in case
    another request follows. This applies during its whole stay, also before the
    time above is over. None is the same as 0. No effect outside a pool."""

    cold_start: Optional[AutoscalingColdStart] = None
    triggers: List[AutoscalingTrigger] = Field(default_factory=list)
    role_policies: Optional[Dict[str, AutoscalingRolePolicy]] = None
    allow_router_restart: bool = False
    """Whether the Prefill and Decode of a PD deployment whose router reads its
    peers only at startup may be scaled. Each change starts a router with the
    new peers, then drains the one it replaces."""
    allow_group_scale_to_zero: bool = False
    sleep: Optional[AutoscalingSleep] = None


class ScalingRunIntentEnum(str, Enum):
    """What the deployment is meant to be doing, above any single instance."""

    ACTIVE = "ACTIVE"
    STOPPED = "STOPPED"
    SLEEP_HELD = "SLEEP_HELD"

    def __str__(self):
        return self.value


class ScalingStoppedByEnum(str, Enum):
    """Who took a stopped deployment to zero.

    Only the owner of a stop may lift it: a schedule never starts a deployment
    a user stopped.
    """

    USER = "USER"
    SCHEDULE = "SCHEDULE"

    def __str__(self):
        return self.value


class ScalingDryRun(BaseModel):
    """Where autoscaling would have a deployment, or one role of it, by now if
    its decisions were carried out."""

    replicas: int
    """The count it really had when this began. Another one begins anew."""
    target: int
    """The count it would have. Of a deployment with roles this is, like its
    ``replicas``, only the switch that turns all of them on or off."""
    last_scale_up_at: Optional[datetime] = None
    last_scale_down_at: Optional[datetime] = None


class RoleScalingStatus(BaseModel):
    """What autoscaling last did to one role of a PD deployment."""

    last_scale_up_at: Optional[datetime] = None
    last_scale_down_at: Optional[datetime] = None
    preempted_at: Optional[datetime] = None
    displaced: int = 0
    last_reason_code: Optional[str] = None
    last_reason: Optional[str] = None
    dry_run: Optional[ScalingDryRun] = None


class PoolSleepRefusal(BaseModel):
    """What a deployment of a resource pool was seen not to be able to do."""

    code: str
    """Why its engines stop instead of sleeping, see
    ``gpustack.utils.engine_sleep``."""
    version: Optional[str] = None
    spec: str
    """A digest of what else that depends on. It is forgotten once that, or the
    version, is another one. What depends on the memory of a Pod is tried again
    each time, and forgotten once it works."""


class ScalingStatus(BaseModel):
    """Server-owned runtime state of scaling. NULL on a deployment nothing has
    started, stopped or scaled since the column was introduced."""

    run_intent: ScalingRunIntentEnum = ScalingRunIntentEnum.ACTIVE
    stopped_by: Optional[ScalingStoppedByEnum] = None
    scaled_to_zero_at: Optional[datetime] = None
    """Since when autoscaling holds the deployment at zero for want of requests.
    Nothing else sets it, so it tells that state from every kind of stop."""
    wake_deadline_at: Optional[datetime] = None
    """Until when a deployment that a request started may wait for its place.
    None once it serves."""
    woken_by_user_at: Optional[datetime] = None
    """When a user last ended a hold. A start with a deadline counted from then is
    theirs: requests wait for it, and it is not given up when it fails."""
    wake_backoff_until: Optional[datetime] = None
    """Until when no request starts the deployment after it failed to start."""
    wake_failures: int = 0
    """How many starts in a row failed."""
    pre_sleep_desired: Optional[int] = None
    """While a user holds the deployment asleep, the replica count to restore
    when it is woken."""
    last_wake_seconds: Optional[int] = None
    """How long the last start by a request took until the deployment served.
    Only one in which all replicas were newly made counts."""
    last_resume_seconds: Optional[float] = None
    """The same for the last one in which all replicas woke from sleep."""
    last_start_resumed: bool = False
    """Which of the two was last: whether replicas woke from sleep."""
    resumed_replicas: Optional[Dict[str, datetime]] = None
    """Replicas that woke from sleep in the start that is under way, by id, with
    when each did. Their rows no longer tell."""
    last_scale_up_at: Optional[datetime] = None
    last_scale_down_at: Optional[datetime] = None
    last_active_at: Optional[datetime] = None
    preempted_at: Optional[datetime] = None
    """Since when replicas that made room for another deployment wait for a new
    place. None once all of them have one."""
    displaced: int = 0
    """How many replicas of the target gave their GPUs to another deployment and
    are not to be replaced yet. Of a PD deployment, each role counts its own."""
    reached_replicas: Optional[Dict[str, int]] = None
    """How many replicas of a fixed number have run at the same time since that
    number was last lower, by role; ``*`` stands for a deployment without roles. A
    plugin that makes room for lost replicas records it, to tell them from
    replicas that never had a place."""
    last_reason_code: Optional[str] = None
    last_reason: Optional[str] = None
    roles: Optional[Dict[str, RoleScalingStatus]] = None
    dry_run: Optional[ScalingDryRun] = None
    """While decisions are only recorded, what they would have come to."""
    dry_run_ended_at: Optional[datetime] = None
    """Since when decisions are carried out again. Windows count from then."""
    pool_sleep_refusal: Optional[PoolSleepRefusal] = None
    pool_wake_mismatch: Optional[PoolSleepRefusal] = None
    """That the last engine to wake gave another answer than before its sleep.
    Once can be chance. If the next one does so too, it becomes the refusal."""


class ScalingCondition(BaseModel):
    code: str
    count: Optional[int] = None
    message: str
    details: Optional[Dict[str, Any]] = None
    """What the message names, for a client that words it itself. The keys
    depend on the code."""


class ScalingRouteOutcome(BaseModel):
    """What one route does with a request the deployment cannot serve."""

    route_id: int
    route_name: str
    fallback_configured: bool = False
    fallback_status_codes: List[str] = Field(default_factory=list)
    matches_503: bool = False
    fallback_target_name: Optional[str] = None
    fallback_available: bool = False
    effective_cold_outcome: str


class ScalingRouting(BaseModel):
    mode: str = "DIRECT"
    associated_routes: List[ScalingRouteOutcome] = Field(default_factory=list)


class ScalingCounts(BaseModel):
    """Instances by what they contribute to the desired count."""

    desired: int = 0
    ready: int = 0
    starting: int = 0
    waking: int = 0
    pending: int = 0
    pending_preempted: int = 0
    error: int = 0
    unreachable: int = 0
    draining: int = 0
    sleeping_l1: int = 0
    sleeping_l2: int = 0


class ScalingMetric(BaseModel):
    """One metric a deployment, or one of its roles, is scaled on.

    A value that could not be measured is None, which is not zero load.
    """

    type: str
    unit: Literal["total", "ratio"]
    state: Literal["valid", "unknown", "observe_only", "unsupported"]
    """Of the recent average. ``observe_only`` values are never acted on.
    ``unsupported`` is a metric the engine does not have, not one that is missing
    for now; ``current`` is then the nearest number it reports, if any."""
    target: float
    """What one replica should carry."""
    current: Optional[float] = None
    """Recent average: the sum of all replicas for a total, their mean for a
    ratio."""
    peak: Optional[float] = None
    """Highest value of the scale-down window, in the same terms."""


class ScalingCalibration(BaseModel):
    """Whether a benchmark currently backs the target of one replica."""

    status: Optional[str] = None
    reason_code: str
    benchmark_id: Optional[int] = None


class ScalingEvaluation(BaseModel):
    """What scaling concludes from the current load.

    Everything a client needs to word it in the reader's language.
    """

    role: Optional[str] = None
    """The role of a disaggregated deployment, None for the whole deployment."""
    action: Literal["SCALE_UP", "SCALE_DOWN", "HOLD"]
    reason_code: str
    current_replicas: int
    ready_replicas: int
    min_replicas: int
    max_replicas: int
    suggested_replicas: Optional[int] = None
    """What the load calls for, which may exceed the maximum. None when nothing
    can be concluded."""
    target_replicas: int
    """What the next step sets."""
    wait_seconds: Optional[int] = None
    """How long the suggestion is held back."""
    wait_is_limit: bool = False
    """Whether ``wait_seconds`` is the longest it can take at the current load,
    rather than the exact time left."""
    scale_up_window_seconds: int
    scale_down_window_seconds: int
    back_pressure: bool = False
    """Whether requests held back by full Decodes were left out for Prefill."""
    metrics: List[ScalingMetric] = Field(default_factory=list)
    calibration: Optional[ScalingCalibration] = None


class ScalingSummary(BaseModel):
    """Read-only digest of a deployment's scaling, derived per response."""

    intent: ScalingRunIntentEnum = ScalingRunIntentEnum.ACTIVE
    stopped_by: Optional[ScalingStoppedByEnum] = None
    primary_badge: str
    conditions: List[ScalingCondition] = Field(default_factory=list)
    routing: ScalingRouting = Field(default_factory=ScalingRouting)
    counts: ScalingCounts = Field(default_factory=ScalingCounts)
    evaluations: Optional[List[ScalingEvaluation]] = None
    """One per autoscaled role, or one for the whole deployment. Only a response
    about a single deployment has them."""
    live_evaluation: Optional[str] = None
    reason_code: Optional[str] = None
    reason_message: Optional[str] = None
    last_wake_seconds: Optional[int] = None
    """How long the last start by a request took, None when there was none. Only
    one in which all replicas were newly made counts."""
    last_resume_seconds: Optional[float] = None
    """How long waking from sleep for a request took the last time, None when no
    request did so."""
    last_start_resumed: bool = False
    """Which of the two was last: whether replicas woke from sleep."""
    wake_retry_at: Optional[datetime] = None
    """When a request may start the deployment again after a failed start."""
    restore_replicas: Optional[int] = None
    """While a user holds the deployment asleep, the replica count that waking
    it restores."""
    schedule_floor: Optional[int] = None
    """The replicas a schedule beside autoscaling keeps at the moment, None
    without one."""
    dry_run: bool = False
    """Whether autoscaling only records what it would do."""
    dry_run_target: Optional[int] = None
    """The replica count autoscaling would have set by now, of all roles together
    where there are some. None unless it only records its decisions, and while
    the deployment is stopped or autoscaling is paused."""


class SleepPhaseEnum(str, Enum):
    """What is being done to a sleeping engine.

    The phase is written before the Worker is asked, so a Server that takes over
    knows which request to repeat.
    """

    FALLING_ASLEEP = "falling_asleep"
    ASLEEP = "asleep"
    WAKING = "waking"

    def __str__(self):
        return self.value


class SleepReasonEnum(str, Enum):
    """Who wants the container kept."""

    WARM_CACHE = "WARM_CACHE"
    """A scale-down no longer needed it; it may be removed for other work."""
    HELD = "HELD"
    """The user put the whole deployment to sleep."""
    POOL = "POOL"
    """It let go of its GPU for the other deployments of its resource pool."""

    def __str__(self):
        return self.value


class ModelInstanceSleepStatus(BaseModel):
    """State of an engine that sleeps in its container."""

    phase: SleepPhaseEnum = SleepPhaseEnum.FALLING_ASLEEP
    max_level: Literal["L1", "L2"] = "L1"
    """The lightest sleep that was asked for."""
    current_level: Optional[Literal["L1", "L2"]] = None
    """L1 keeps the weights in host memory, L2 reads them from disk again."""
    reason: SleepReasonEnum = SleepReasonEnum.WARM_CACHE
    residual_vram_bytes: Optional[int] = None
    """GPU memory the engine still holds."""
    locked_ram_bytes: Optional[int] = None
    """Host memory the engine holds the weights in."""
    last_slept_at: Optional[datetime] = None
    phase_since: Optional[datetime] = None
    """When the current phase began."""
    failed: bool = False
    """Whether the engine did not fall asleep or wake as it was asked to. It is
    being removed then, and serves nobody."""


class ModelInstanceLifecycleRequest(BaseModel):
    """What the Server asks the owning Worker to do with an engine."""

    action: Literal["SLEEP", "WAKE", "HOLD"]
    """``HOLD`` has an engine that is being withdrawn refuse new requests while it
    finishes those it has. It ends by itself soon after it was last asked for."""
    sleep_level: Literal["L1", "L2"] = "L1"
    """The lightest sleep wanted. The Worker goes to L2 when host memory is
    short."""
    restart_count: int = PydanticField(default=0, ge=0)
    guarded: bool = False
    """Whether others use the GPU while the engine sleeps. It then has to refuse
    requests and prove to be idle first, let go of the GPU for certain, keep its
    weights in host memory, and answer as before when it wakes. Whatever does
    not go that way costs it its container."""


class ModelInstanceLifecycleResult(BaseModel):
    """How a change ended. Anything that is not an answer may be asked again."""

    outcome: Literal["asleep", "awake", "quiet", "busy", "refused", "no_room", "failed"]
    """``quiet`` and ``busy`` say whether a held engine is done with its requests.
    ``refused`` leaves the engine as it was, and so does ``no_room``: it goes on
    sleeping, since others use the GPU memory it needs to wake. After ``failed``
    its container was removed, because its state is not to be trusted."""
    detail: Optional[str] = None
    code: Optional[str] = None
    """Set where users are to know why the engines of the deployment stop, see
    ``gpustack.utils.engine_sleep``."""
    sleep_level: Optional[Literal["L1", "L2"]] = None
    residual_vram_bytes: Optional[int] = None
    locked_ram_bytes: Optional[int] = None


class DevicePoolClaim(BaseModel):
    """What the operator of a Kubernetes cluster needs to hand out a GPU that is
    set aside for a pool."""

    pool: str
    """The pool as the operator's own records name it."""
    instance_type: str
    """The InstanceType whose queue admits the Pod."""
    shared: bool = False
    """Whether the Pod takes a share of the GPU, because others may sleep there. The
    operator hands out a GPU whole or in shares, never both at a time."""


EVICTION_REFUSED = "Eviction refused"
"""How ``state_message`` begins of a replica that was ordered to stop, and that
the Kubernetes cluster does not let go."""
GPU_MEMORY_NOT_RELEASED = "GPU memory not released"
"""How ``state_message`` begins of a replica that was ordered to stop, and whose
GPUs have no room again although it ended."""
STOP_OBSTACLES = (EVICTION_REFUSED, GPU_MEMORY_NOT_RELEASED)
GPU_SET_ASIDE = (
    "The free GPUs of this Worker belong to a resource pool, which other deployments "
    "cannot use."
)
"""The ``state_message`` of a replica that the Kubernetes cluster refused a GPU that is
set aside."""
POOL_GPU_IN_USE = "The cluster still counts the GPU of the resource pool as in use."
"""The ``state_message`` of a replica of a pool that waits for its GPU."""
POOL_GPU_UNHEALTHY = (
    "The GPUStack operator reports the GPU of the resource pool as unhealthy."
)
"""The ``state_message`` of a replica of a pool whose GPU is out of order."""
