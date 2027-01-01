"""Finite, authorized observations for native model monitoring."""

from typing import Dict, List, Literal, Optional, Set, Tuple

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    model_serializer,
    model_validator,
)

MetricStatistic = Literal['avg', 'p50', 'p95', 'p99', 'rate', 'current']
MetricStatus = Literal[
    'available',
    'no_data',
    'no_observations',
    'unsupported',
    'not_applicable',
    'query_error',
    'restricted',
    'stale',
]
MetricView = Literal['aggregate', 'instances']
MetricRole = Literal['all', 'encoder', 'prefill', 'decode', 'router', 'kv-conductor']
MetricSection = Literal['all', 'llm', 'pd']
TrendStatistic = Literal['avg', 'p50', 'p95', 'p99']


class MonitoringCapabilities(BaseModel):
    min_query_seconds: int = 300
    max_query_seconds: int = 604800
    supports_custom_range: bool = True
    retention_seconds: Optional[int] = None
    retention_size_based: bool = False
    retention_known: bool = False
    retention_source: Literal[
        'prometheus_runtimeinfo', 'prometheus_flags', 'unknown'
    ] = 'unknown'


class ModelMonitoringCapabilities(MonitoringCapabilities):
    model_id: int


class KVConductorPublisherStatus(BaseModel):
    upstream_instance_id: int
    instance_name: str
    dp_rank: int
    event_endpoint: Optional[str]
    registration: Literal['registered', 'unregistered', 'unknown']


class KVConductorInstanceStatus(BaseModel):
    instance_id: int
    instance_name: str
    health: Literal['healthy', 'unhealthy', 'unknown'] = 'unknown'
    status: Literal['available', 'unavailable', 'stale'] = 'unavailable'
    sampled_at: Optional[FiniteFloat] = None
    registered_prefills: Optional[int] = None
    registered_dp: Optional[int] = None
    index_blocks: Optional[int] = None
    publishers: List[KVConductorPublisherStatus] = Field(default_factory=list)


class KVConductorStatus(BaseModel):
    model_id: int
    instances: List[KVConductorInstanceStatus] = Field(default_factory=list)


class MetricDimensions(BaseModel):
    model_config = ConfigDict(extra='forbid')

    role: Optional[str] = None
    model_instance_id: Optional[int] = None
    model_instance_name: Optional[str] = None
    source_name: Optional[str] = None
    endpoint_dp_rank: Optional[str] = None
    dp_rank: Optional[str] = None
    worker_id: Optional[int] = None
    device_id: Optional[str] = None
    mount_point: Optional[str] = None
    upstream_instance_id: Optional[int] = None
    adapter: Optional[str] = None
    port: Optional[str] = None
    link_layer: Optional[str] = None

    @model_serializer(mode='wrap')
    def serialize_dimensions(self, handler):
        return {key: value for key, value in handler(self).items() if value is not None}


class MetricSeries(BaseModel):
    name: str
    statistic: MetricStatistic
    dimensions: MetricDimensions = Field(default_factory=MetricDimensions)
    points: List[Tuple[FiniteFloat, Optional[FiniteFloat]]] = Field(
        default_factory=list
    )
    # A verified quantile outside the histogram's resolution is a null point with
    # a bound: above the last finite bucket, or inside the first one.
    lower_bounds: Optional[List[Tuple[FiniteFloat, FiniteFloat]]] = None
    upper_bounds: Optional[List[Tuple[FiniteFloat, FiniteFloat]]] = None

    @property
    def censored(self) -> Set[float]:
        """Timestamps whose quantile is known only as a bound."""
        return {
            at for at, _ in [*(self.lower_bounds or []), *(self.upper_bounds or [])]
        }

    @model_validator(mode='after')
    def validate_bounds(self):
        bounds = [*(self.lower_bounds or []), *(self.upper_bounds or [])]
        if not bounds:
            return self
        points = dict(self.points)
        for timestamp, bound in bounds:
            if self.statistic not in ('p50', 'p95', 'p99') or bound < 0:
                raise ValueError('Only quantiles may carry nonnegative bounds')
            if timestamp not in points or points[timestamp] is not None:
                raise ValueError('A censored point cannot also be an exact observation')
        return self

    @model_serializer(mode='wrap')
    def serialize_bounds(self, handler):
        result = handler(self)
        for field in ('lower_bounds', 'upper_bounds'):
            if not getattr(self, field):
                result.pop(field, None)
        return result


class MetricSummary(BaseModel):
    statistic: MetricStatistic
    dimensions: MetricDimensions = Field(default_factory=MetricDimensions)
    value: Optional[FiniteFloat]
    sample_count: Optional[FiniteFloat] = None
    lower_bound: Optional[FiniteFloat] = None
    upper_bound: Optional[FiniteFloat] = None

    @property
    def observed(self) -> bool:
        """Whether the summary holds a value or a verified bound."""
        return any(
            value is not None
            for value in (self.value, self.lower_bound, self.upper_bound)
        )

    @model_validator(mode='after')
    def validate_bound(self):
        for bound in (self.lower_bound, self.upper_bound):
            if bound is not None and (
                self.value is not None
                or bound < 0
                or self.statistic not in ('p50', 'p95', 'p99')
            ):
                raise ValueError('A quantile bound cannot be an exact observation')
        return self

    @model_serializer(mode='wrap')
    def serialize_bound(self, handler):
        result = handler(self)
        for field in ('lower_bound', 'upper_bound'):
            if getattr(self, field) is None:
                result.pop(field, None)
        return result


class MetricCoverage(BaseModel):
    expected_instances: int = Field(ge=0)
    observed_instances: int = Field(ge=0)
    partial: bool


class ModelMetric(BaseModel):
    kind: Literal['histogram', 'counter', 'gauge']
    unit: str
    measurement_scope: str
    status: MetricStatus = 'no_data'
    reason: Optional[str] = None
    supported_statistics: List[MetricStatistic] = Field(default_factory=list)
    series: List[MetricSeries] = Field(default_factory=list)
    summaries: List[MetricSummary] = Field(default_factory=list)
    coverage: Optional[MetricCoverage] = None

    @property
    def observed(self) -> bool:
        """Whether any summary or trend point holds a value or a verified bound."""
        return any(summary.observed for summary in self.summaries) or any(
            line.censored or any(value is not None for _, value in line.points)
            for line in self.series
        )

    @property
    def has_lower_bounds(self) -> bool:
        return any(summary.lower_bound is not None for summary in self.summaries) or (
            any(line.lower_bounds for line in self.series)
        )

    @property
    def has_upper_bounds(self) -> bool:
        return any(summary.upper_bound is not None for summary in self.summaries) or (
            any(line.upper_bounds for line in self.series)
        )


class ModelMetrics(BaseModel):
    model_id: int
    source: Literal['engine'] = 'engine'
    available: bool = False
    reason: Optional[str] = None
    start: FiniteFloat
    end: FiniteFloat
    step: int
    rate_window_seconds: int
    last_refreshed_at: FiniteFloat
    history_scope: str
    metrics: Dict[str, ModelMetric] = Field(default_factory=dict)


class ResourceDevice(BaseModel):
    id: str
    worker_id: int
    worker_name: str
    name: str
    index: int
    chip_index: Optional[int] = None
    scope: Literal['physical_gpu', 'partition']
    model_instance_ids: List[int] = Field(default_factory=list)
    history_available: bool
    reason: Optional[str] = None
    current: Dict[str, Optional[FiniteFloat]] = Field(default_factory=dict)
    last_reported_at: Optional[FiniteFloat] = None


class ResourceWorker(BaseModel):
    id: int
    name: str


class ModelResourceMetrics(BaseModel):
    model_id: int
    source: Literal['hardware'] = 'hardware'
    available: bool = False
    reason: Optional[str] = None
    start: FiniteFloat
    end: FiniteFloat
    step: int
    last_refreshed_at: FiniteFloat
    history_scope: str
    allocated_gpu_count: int = 0
    allocated_worker_count: int = 0
    devices: List[ResourceDevice] = Field(default_factory=list)
    workers: List[ResourceWorker] = Field(default_factory=list)
    all_devices: bool = False
    selected_device_id: Optional[str] = None
    metrics: Dict[str, ModelMetric] = Field(default_factory=dict)
