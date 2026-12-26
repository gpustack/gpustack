"""Read bounded, deployment-scoped request observations from Tempo."""

import asyncio
import base64
import json
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import (
    Annotated,
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Tuple,
    TypeVar,
)

from weakref import WeakValueDictionary

import aiohttp
from cachetools import TTLCache
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.observability.tracing import PUBLIC_INFERENCE_PATHS

logger = logging.getLogger(__name__)

TRACE_ID = r"[0-9a-fA-F]{1,32}"
SPAN_ID = r"[0-9a-fA-F]{16}"
RequestOutcome = Literal["success", "error", "cancelled", "unknown"]
EnginePhase = Literal["prefill", "decode"]
ObservationSource = Literal["platform", "router", "engine"]

_GATEWAY = "gpustack.higress"
_SERVER = "gpustack.server"
_CLUSTER_ID = r"[1-9][0-9]{0,18}"
_CLUSTER_PATTERN = (
    r"^outbound[|][0-9]+[|][|]model-{model}-{instance}"
    r"(-dp[0-9]+|-w[0-9]+)?[.](static|dns)$"
)
_GATEWAY_CLUSTER = re.compile(
    _CLUSTER_PATTERN.format(model=f"({_CLUSTER_ID})", instance=f"({_CLUSTER_ID})")
)
_GATEWAY_HTTP_CODE = r"^(0+|0*[1-5][0-9][0-9])$"
_PLATFORM = {_GATEWAY, _SERVER, "gpustack.worker"}
_VLLM_ROUTER = "vllm-router"
_VLLM_MODULE_ATTRIBUTE = "vllm.instrumenting_module_name"
_VLLM_PHASE_ATTRIBUTE = "vllm.request_phase"
_PD_ENGINE_SERVICE = re.compile(r"(?:vllm|sglang)[.](prefill|decode)")
_GATEWAY_ROUTE = re.compile(
    r"router outbound[|][0-9]+[|][|]model-(\d+)-(\d+)"
    r"(?:-dp\d+|-w\d+)?[.](?:static|dns) egress"
)
_ENGINE_TIMES = {
    "ttft_ms": "gen_ai.latency.time_to_first_token",
    "queue_ms": "gen_ai.latency.time_in_queue",
    "prefill_ms": "gen_ai.latency.time_in_model_prefill",
    "decode_ms": "gen_ai.latency.time_in_model_decode",
}
_ENGINE_TOKENS = {
    "input_tokens": "gen_ai.usage.prompt_tokens",
    "output_tokens": "gen_ai.usage.completion_tokens",
}
_ENGINE_FIELDS = {**_ENGINE_TIMES, **_ENGINE_TOKENS}
_SGLANG_REQUEST_MODULE = "sglang::request"
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_MAX_DETAIL_SPANS = 256
_SEARCH_BATCH_SIZE = 100
_IDENTIFIER_SEARCH_BATCH_SIZE = 10
_TRACE_DETAIL_BATCH_SIZE = 10
_TEMPO_QUERY_TIMEOUT = 8
_TRACE_CACHE_TTL = 2
_TRACE_CACHE_BYTES = 16 * 1024 * 1024
_QUERY_CPU_CONCURRENCY = 4
# Bound metadata overfetch independently of the per-page trace detail budget.
_MAX_SEARCH_LIMIT = 10_000
_MAX_SPANS_PER_SET = 100
_MAX_TRACEQL_BYTES = 4096
_NANOSECONDS_PER_SECOND = 1_000_000_000
_T = TypeVar("_T")


class RequestTraceCapabilities(BaseModel):
    tracing_enabled: bool
    trace_query_configured: bool


class RequestTraceMetrics(BaseModel):
    ttft_ms: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


class RequestEngineMetrics(RequestTraceMetrics):
    queue_ms: Optional[float] = None
    prefill_ms: Optional[float] = None
    decode_ms: Optional[float] = None
    tpot_ms: Optional[float] = None


class RequestEngineMetricsByPhase(BaseModel):
    prefill: Optional[RequestEngineMetrics] = None
    decode: Optional[RequestEngineMetrics] = None


class RequestTraceRecord(BaseModel):
    trace_id: str
    entry_span_id: Optional[str] = None
    observation_source: ObservationSource = "platform"
    engine_phase: Optional[EnginePhase] = None
    request_id: Optional[str]
    started_at_ms: int
    duration_ms: float
    observed_by: str
    path: Optional[str]
    status_code: Optional[int]
    response_flags: Optional[str] = None
    outcome: Optional[RequestOutcome]
    stream: Optional[bool]
    instance_id: Optional[int]
    instance_name: Optional[str] = None
    has_engine: Optional[bool]
    engine: Optional[RequestEngineMetrics]
    engine_by_phase: Optional[RequestEngineMetricsByPhase] = None
    request_metrics: Optional[RequestTraceMetrics] = None
    usage_ambiguous: bool = Field(default=False, exclude=True)


class RequestTracePage(BaseModel):
    items: List[RequestTraceRecord]
    cursor: str = ""
    next_cursor: Optional[str] = None


_TraceId = Annotated[str, StringConstraints(pattern=f"^{TRACE_ID}$")]
_SpanId = Annotated[str, StringConstraints(pattern=f"^{SPAN_ID}$")]


class TracePagePosition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int
    before: int
    boundary: Optional[Tuple[int, _TraceId]] = None
    skipped: int = Field(default=0, ge=0)
    partial: Optional[_TraceId] = None
    after_request: Optional[Tuple[int, _SpanId]] = None
    after_entry: Optional[Tuple[int, _TraceId, _SpanId]] = None
    query_hash: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    def encode(self) -> str:
        return base64.urlsafe_b64encode(
            self.model_dump_json(exclude_defaults=True).encode()
        ).decode()


class RequestTraceSpan(BaseModel):
    id: str
    parent_id: Optional[str]
    name: str
    service: str
    role: Literal["gateway", "proxy", "engine", "other"]
    start_offset_ms: float
    duration_ms: float
    status: str
    engine: Optional[RequestEngineMetrics] = None
    reported_service: Optional[str] = None
    phase: Optional[EnginePhase] = None


class RequestTraceDetail(BaseModel):
    request: RequestTraceRecord
    spans: List[RequestTraceSpan]
    span_count: int


@dataclass(frozen=True)
class _Span:
    id: str
    parent_id: Optional[str]
    name: str
    service: str
    start: int
    duration: int
    status: str
    attrs: Dict[str, Any]
    reported_service: Optional[str] = None
    resource: Dict[str, Any] = field(default_factory=dict)
    kind: str = ""

    @property
    def target(self) -> Tuple[Optional[int], Optional[int]]:
        if self.service == _GATEWAY:
            if "upstream_cluster" in self.attrs:
                return gateway_cluster_target(self.attrs["upstream_cluster"]) or (
                    None,
                    None,
                )
            if match := _GATEWAY_ROUTE.fullmatch(self.name):
                return int(match[1]), int(match[2])
        if self.service in _PLATFORM:
            return (
                _positive_int(self.attrs.get("gpustack.model_id")),
                _positive_int(self.attrs.get("gpustack.model_instance_id")),
            )
        return None, None

    @property
    def request_id(self) -> Optional[str]:
        value = self.attrs.get("gpustack.request_id")
        if self.service in _PLATFORM and isinstance(value, str):
            return value or None
        return None

    def matches_request_id(self, identifier: str) -> bool:
        if self.request_id == identifier:
            return True
        if not self.native_source:
            return False
        return identifier == self.attrs.get("gen_ai.request.id") or (
            self.attrs.get("module") == _SGLANG_REQUEST_MODULE
            and identifier == self.attrs.get("rid")
        )

    @property
    def native_target(self) -> Tuple[Optional[int], Optional[int]]:
        if self.service in _PLATFORM:
            return None, None
        model = _resource_id(self.resource.get("gpustack.model_id"))
        instance = _resource_id(self.resource.get("gpustack.engine_instance_id"))
        return (model, instance) if model and instance else (None, None)

    @property
    def native_source(self) -> Optional[Literal["router", "engine"]]:
        if self.native_target[0] is None:
            return None
        role = self.resource.get("gpustack.engine_role")
        if (
            role == "router"
            and self.kind in ("server", "2")
            and self.attrs.get("http.request.method") == "POST"
            and self.path
        ):
            return "router"
        if role in ("engine", "prefill", "decode") and (
            self.name == "llm_request"
            or (
                isinstance(self.attrs.get("rid"), str)
                and self.attrs["rid"]
                and self.attrs.get("module") == _SGLANG_REQUEST_MODULE
            )
        ):
            return "engine"
        return None

    def matches_entry(self, scope: ObservationSource, model_id: int) -> bool:
        """Check the same entry identity in Search and full trace responses."""
        if not self.id or not self.service:
            return False
        if scope == "platform":
            return self.target[0] == model_id and (
                is_server_entry(self)
                or (
                    is_gateway_entry(self)
                    and "upstream_cluster" in self.attrs
                    and gateway_http_status(self) is not None
                )
            )
        return self.native_target[0] == model_id and self.native_source == scope

    @property
    def native_request_id(self) -> Optional[str]:
        """Read the native request identifier from an already verified entry."""
        if self.resource.get("gpustack.engine_role") == "router":
            value = self.attrs.get("request_id")
        elif self.attrs.get("module") == _SGLANG_REQUEST_MODULE:
            value = self.attrs.get("rid")
        else:
            value = None
        if isinstance(value, str) and value:
            return value
        value = self.attrs.get("gen_ai.request.id")
        return value if isinstance(value, str) and value else None

    @property
    def path(self) -> Optional[str]:
        for name in ("http.route", "url.path"):
            value = self.attrs.get(name)
            if isinstance(value, str) and value in PUBLIC_INFERENCE_PATHS:
                return value
        return None

    @property
    def is_engine(self) -> bool:
        return self.service not in _PLATFORM and (
            self.name == "llm_request"
            or any(field in self.attrs for field in _ENGINE_FIELDS.values())
            or self.native_source == "engine"
        )


def gateway_cluster_target(value: object) -> Optional[Tuple[int, int]]:
    """Read the deployed model and instance IDs from a managed cluster name."""
    if isinstance(value, str) and (match := _GATEWAY_CLUSTER.fullmatch(value)):
        return int(match[1]), int(match[2])
    return None


def is_gateway_entry(span: _Span) -> bool:
    """Recognize the ingress span independently of its deployment target."""
    return (
        span.service == _GATEWAY
        and not span.name.startswith("router ")
        and span.attrs.get("http.method") == "POST"
        and bool(span.request_id)
    )


def is_server_entry(span: _Span) -> bool:
    """Recognize the public inference entry emitted in native Server mode."""
    route = span.attrs.get("http.route")
    return (
        span.service == _SERVER
        and span.kind in ("server", "2")
        and span.attrs.get("http.request.method") == "POST"
        and isinstance(route, str)
        and route in PUBLIC_INFERENCE_PATHS
        and bool(span.request_id)
        and span.target[0] is not None
    )


def has_disconnect_flag(flags: Optional[str]) -> bool:
    """Recognize DC as a whole response flag in the comma-separated set."""
    return bool(flags and any(flag.strip() == "DC" for flag in flags.split(",")))


def gateway_http_status(span: _Span) -> Optional[int]:
    """Read the raw HTTP code, including 0 for a missing response header."""
    value = span.attrs.get("http.status_code")
    if type(value) is int and (value == 0 or 100 <= value < 600):
        return value
    if isinstance(value, str) and re.fullmatch(_GATEWAY_HTTP_CODE, value):
        return int(value[-3:])
    return None


def _positive_int(value: Any) -> Optional[int]:
    return value if type(value) is int and value > 0 else None


def _resource_id(value: Any) -> Optional[int]:
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,18}", value):
        value = int(value)
    return _positive_int(value)


def _number(value: Any) -> Optional[float]:
    if type(value) in (int, float) and 0 <= value < math.inf:
        return value
    return None


def _attributes(values: List[dict]) -> Dict[str, Any]:
    result = {}
    for item in values:
        name = item["key"]
        for kind, value in item["value"].items():
            if kind == "intValue":
                result[name] = int(value)
            elif kind == "stringValue" and value != "nil":
                result[name] = value
            elif kind in ("boolValue", "doubleValue"):
                result[name] = value
    return result


def _span_id(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    if re.fullmatch(SPAN_ID, value):
        value = value.lower()
    else:
        value = base64.b64decode(value, validate=True).hex()
        if len(value) != 16:
            raise ValueError("Invalid span ID")
    return value if value != "0000000000000000" else None


def _resource_service(resource: Dict[str, Any]) -> str:
    service = resource.get("service.name", "")
    module = resource.get(_VLLM_MODULE_ATTRIBUTE)
    if (
        (not service or re.match(r"^unknown_service(?::|$)", service))
        and isinstance(module, str)
        and module.startswith("vllm.")
    ):
        return "vllm"
    return service


def _detail_spans(data: dict) -> List[_Span]:
    spans = []
    for batch in data.get("batches", data.get("resourceSpans", [])):
        resource = _attributes(batch.get("resource", {}).get("attributes", []))
        reported_service = resource.get("service.name", "")
        service = _resource_service(resource)
        for scope in batch.get("scopeSpans", []):
            for item in scope.get("spans", []):
                start = int(item["startTimeUnixNano"])
                status = (
                    str(item.get("status", {}).get("code", "unset"))
                    .lower()
                    .removeprefix("status_code_")
                )
                spans.append(
                    _Span(
                        id=_span_id(item["spanId"]) or "",
                        parent_id=_span_id(item.get("parentSpanId")),
                        name=item.get("name", ""),
                        service=service,
                        start=start,
                        duration=max(0, int(item["endTimeUnixNano"]) - start),
                        status={"0": "unset", "1": "ok", "2": "error"}.get(
                            status, status
                        ),
                        attrs=_attributes(item.get("attributes", [])),
                        resource=resource,
                        kind=str(item.get("kind", ""))
                        .lower()
                        .removeprefix("span_kind_"),
                        reported_service=(
                            reported_service if service != reported_service else None
                        ),
                    )
                )
    return spans


def _entry_for(anchor: _Span, by_id: Dict[str, _Span]) -> _Span:
    # Stop at the first known entry. A caller can continue an existing trace
    # across requests, so the Tempo trace root can belong to another exchange.
    current = anchor
    request_id = anchor.request_id
    model_id = anchor.target[0]
    visited = {current.id}
    while current.parent_id and (parent := by_id.get(current.parent_id)):
        if (
            parent.id in visited
            or parent.service not in _PLATFORM
            or parent.target[0] not in (None, model_id)
            or (parent.request_id and request_id and parent.request_id != request_id)
        ):
            break
        current = parent
        visited.add(current.id)
        # Higress attaches the request ID to dispatch spans as well as ingress.
        if (
            current.request_id
            and current.service in (_GATEWAY, _SERVER)
            and not current.name.startswith("router ")
        ):
            break
    return current


def _request_branch(
    entry: _Span,
    anchors: List[_Span],
    children: Dict[Optional[str], List[_Span]],
    model_id: int,
    covered: set[str],
) -> List[_Span]:
    request_id = entry.request_id or next(
        (span.request_id for span in anchors if span.request_id), None
    )
    branch = {}
    pending = [entry, *anchors]
    while pending:
        span = pending.pop()
        if span.id in branch or span.id in covered:
            continue
        resource_model = (
            _resource_id(span.resource.get("gpustack.model_id"))
            if span.service not in _PLATFORM
            else None
        )
        if span.target[0] not in (None, model_id) or resource_model not in (
            None,
            model_id,
        ):
            continue
        if span.request_id and request_id and span.request_id != request_id:
            continue
        branch[span.id] = span
        pending.extend(children[span.id])
    return sorted(branch.values(), key=lambda s: (s.start, s.id))


def _independent_native_entry(
    entry: _Span, by_id: Dict[str, _Span], covered: set[str]
) -> bool:
    visited = {entry.id}
    parent_id = entry.parent_id
    while parent_id:
        parent = by_id.get(parent_id)
        if parent is None:
            return True
        if (
            parent.id in visited
            or parent.id in covered
            or parent.native_source
            or parent.target[0] is not None
        ):
            return False
        visited.add(parent.id)
        parent_id = parent.parent_id
    return True


def _matching_platform_branch(
    root: _Span,
    subtree: List[_Span],
    requests: List[Tuple[_Span, List[_Span], List[_Span]]],
    windows: List[Tuple[int, int]],
) -> Optional[int]:
    containing = [
        index
        for index, (start, end) in enumerate(windows)
        if start <= root.start <= end
    ]
    if not containing:
        sub_start = subtree[0].start
        sub_end = max(span.start + span.duration for span in subtree)
        containing = [
            index
            for index, (start, end) in enumerate(windows)
            if sub_start <= end and sub_end >= start
        ]
    if len(containing) > 1:
        subtree_instances = {
            span.native_target[1] for span in subtree if span.native_target[1]
        }
        if subtree_instances:
            by_instance = [
                index
                for index in containing
                if subtree_instances
                & {
                    anchor.target[1]
                    for anchor in requests[index][1]
                    if anchor.target[1]
                }
            ]
            if by_instance:
                containing = by_instance
    return containing[0] if len(containing) == 1 else None


def _attach_detached_native_subtrees(
    spans: List[_Span],
    by_id: Dict[str, _Span],
    children: Dict[Optional[str], List[_Span]],
    model_id: int,
    requests: List[Tuple[_Span, List[_Span], List[_Span]]],
    covered: set[str],
) -> None:
    """Attach native/router subtrees whose parent span was dropped from the
    trace to their matching platform branch when alignment is unambiguous."""
    if not requests:
        return
    windows = [
        (
            branch[0].start,
            max(span.start + span.duration for span in branch),
        )
        for _, _, branch in requests
    ]
    detached_roots = sorted(
        (
            span
            for span in spans
            if span.id not in covered
            and span.service not in _PLATFORM
            and span.parent_id
            and span.parent_id not in by_id
            and span.native_target[0] in (None, model_id)
        ),
        key=lambda span: (span.start, span.id),
    )
    attached: Dict[int, List[_Span]] = defaultdict(list)
    for root in detached_roots:
        subtree = _request_branch(root, [root], children, model_id, covered)
        if not any(
            span.native_target[0] == model_id and (span.native_source or span.is_engine)
            for span in subtree
        ):
            continue
        target_index = _matching_platform_branch(root, subtree, requests, windows)
        if target_index is None:
            continue
        attached[target_index].extend(subtree)
        covered.update(span.id for span in subtree)
    for index, extra in attached.items():
        entry, anchors, branch = requests[index]
        requests[index] = (
            entry,
            anchors,
            sorted([*branch, *extra], key=lambda span: (span.start, span.id)),
        )


def _requests(
    spans: List[_Span], model_id: int
) -> List[Tuple[_Span, List[_Span], List[_Span]]]:
    by_id = {span.id: span for span in spans}
    children = defaultdict(list)
    entries = {}
    for span in spans:
        children[span.parent_id].append(span)
        if span.target[0] == model_id:
            entry = _entry_for(span, by_id)
            entries.setdefault(entry.id, (entry, []))[1].append(span)
    requests = [
        (entry, anchors, _request_branch(entry, anchors, children, model_id, set()))
        for entry, anchors in entries.values()
    ]
    covered = {span.id for _, _, branch in requests for span in branch}
    _attach_detached_native_subtrees(
        spans, by_id, children, model_id, requests, covered
    )
    for entry in spans:
        if (
            entry.id not in covered
            and entry.native_target[0] == model_id
            and entry.native_source
            and _independent_native_entry(entry, by_id, covered)
        ):
            anchors = [entry]
            branch = _request_branch(entry, anchors, children, model_id, covered)
            requests.append((entry, anchors, branch))
    return requests


def _http_status(span: _Span) -> Optional[int]:
    value = span.attrs.get(
        "http.response.status_code", span.attrs.get("http.status_code")
    )
    if type(value) is int or (
        isinstance(value, str) and value.isascii() and value.isdigit()
    ):
        code = int(value)
        return code if 100 <= code <= 599 else None
    return None


def _span_phase(span: _Span, by_id: Dict[str, _Span]) -> Optional[EnginePhase]:
    phase = _router_phase(by_id.get(span.parent_id or "")) or _engine_phase(span)
    if phase is None and (match := _PD_ENGINE_SERVICE.fullmatch(span.service)):
        return match[1]
    return phase


def _is_sglang_request_span(span: _Span) -> bool:
    return (
        span.service not in _PLATFORM
        and span.attrs.get("module") == _SGLANG_REQUEST_MODULE
        and isinstance(span.attrs.get("rid"), str)
    )


def _is_engine_request_span(span: _Span) -> bool:
    return (
        span.service not in _PLATFORM and span.name == "llm_request"
    ) or _is_sglang_request_span(span)


def _is_sglang_thread_span(span: _Span) -> bool:
    return (
        span.service not in _PLATFORM
        and isinstance(span.attrs.get("thread_label"), str)
        and "module" not in span.attrs
    )


def _under_failed_platform_attempt(
    span: _Span, status: Optional[int], by_id: Dict[str, _Span]
) -> bool:
    if status is None:
        return False
    current = by_id.get(span.parent_id or "")
    visited = {span.id}
    while current is not None and current.id not in visited:
        visited.add(current.id)
        if current.service in _PLATFORM:
            code = _http_status(current)
            if (code is not None and code >= 400 and code != status) or (
                current.status in ("error", "2") and code != status
            ):
                return True
        current = by_id.get(current.parent_id or "")
    return False


def _engine_request_failed(status: Optional[int], spans: List[_Span]) -> bool:
    by_id = {span.id: span for span in spans}
    failed_sglang_roots = {
        span.parent_id
        for span in spans
        if span.parent_id
        and span.status in ("error", "2")
        and _is_sglang_thread_span(span)
    }
    errored_phases = set()
    succeeded_phases = set()
    for span in spans:
        if not _is_engine_request_span(span):
            continue
        if _under_failed_platform_attempt(span, status, by_id):
            continue
        phase = _span_phase(span, by_id)
        failed = span.status in ("error", "2") or (
            _is_sglang_request_span(span) and span.id in failed_sglang_roots
        )
        if failed:
            errored_phases.add(phase)
        else:
            succeeded_phases.add(phase)
    return bool(errored_phases - succeeded_phases)


def _request_outcome(
    status: Optional[int], entry: _Span, spans: List[_Span]
) -> RequestOutcome:
    if status == 499 or entry.attrs.get("gpustack.cancelled") is True:
        return "cancelled"
    if (status is not None and status >= 400) or entry.status in ("error", "2"):
        return "error"
    if any(
        span.attrs.get("gpustack.cancelled") is True
        for span in spans
        if span.service in _PLATFORM
    ):
        return "cancelled"
    if any(
        span.status in ("error", "2") and _http_status(span) == status
        for span in spans
        if span.service in _PLATFORM
    ):
        return "error"
    if _engine_request_failed(status, spans):
        return "error"
    if status is None:
        return "unknown"
    return "success"


def _span_engine_metrics(span: _Span) -> Optional[RequestEngineMetrics]:
    if not span.is_engine:
        return None
    attrs = span.attrs
    values = {}
    for key, attribute in _ENGINE_TIMES.items():
        if (value := _number(attrs.get(attribute))) is not None:
            values[key] = value * 1000
    for key, attribute in _ENGINE_TOKENS.items():
        value = attrs.get(attribute)
        if type(value) is int and value >= 0:
            values[key] = value
    if "decode_ms" in values and values.get("output_tokens", 0) > 1:
        values["tpot_ms"] = values["decode_ms"] / (values["output_tokens"] - 1)
    return RequestEngineMetrics(**values) if values else None


def _router_phase(span: Optional[_Span]) -> Optional[EnginePhase]:
    if span and span.service == _VLLM_ROUTER:
        phase = span.attrs.get(_VLLM_PHASE_ATTRIBUTE)
        if phase in ("prefill", "decode"):
            return phase
    return None


def _engine_phase(span: _Span) -> Optional[EnginePhase]:
    role = span.resource.get("gpustack.engine_role")
    return role if role in ("prefill", "decode") else None


def _engine_metrics(
    spans: List[_Span],
) -> Tuple[Optional[RequestEngineMetrics], Optional[RequestEngineMetricsByPhase]]:
    by_id = {span.id: span for span in spans}
    observations = []
    by_phase = defaultdict(list)
    for span in spans:
        metrics = _span_engine_metrics(span)
        if metrics is None:
            continue
        observations.append(metrics)
        phase = _span_phase(span, by_id)
        if phase:
            by_phase[phase].append(metrics)

    # A retry or multiple choices in one phase have no unique observation.
    phases = {
        phase: values[0] for phase, values in by_phase.items() if len(values) == 1
    }
    return (
        observations[0] if len(observations) == 1 else None,
        RequestEngineMetricsByPhase(**phases) if phases else None,
    )


def _instance_name(
    instance_id: int, anchors: List[_Span], spans: List[_Span]
) -> Optional[str]:
    names = {
        name[:255]
        for span in anchors
        if span.service in _PLATFORM and span.target[1] == instance_id
        if isinstance(name := span.attrs.get("gpustack.model_instance_name"), str)
        and name
    }
    if not names:
        names = {
            name[:255]
            for span in spans
            if _resource_id(span.resource.get("gpustack.engine_instance_id"))
            == instance_id
            if isinstance(
                name := span.resource.get("gpustack.engine_instance_name"), str
            )
            and name
        }
    return next(iter(names)) if len(names) == 1 else None


def _scoped_http(
    entry: _Span, scope: ObservationSource
) -> Tuple[Optional[int], Optional[str]]:
    if scope == "engine":
        return None, None
    if entry.service == _SERVER:
        disconnected = entry.attrs.get("gpustack.cancelled") is True
        return _http_status(entry), "DC" if disconnected else None
    flags = entry.attrs.get("response_flags")
    status = (
        gateway_http_status(entry) if entry.service == _GATEWAY else _http_status(entry)
    )
    return status, flags if isinstance(flags, str) else None


def _summarize(
    trace_id: str,
    entry: _Span,
    anchors: List[_Span],
    spans: List[_Span],
    *,
    scope: Optional[ObservationSource] = None,
) -> RequestTraceRecord:
    targets = [entry, *sorted(anchors, key=lambda span: span.start, reverse=True)]
    request_id = next((span.request_id for span in targets if span.request_id), None)
    if scope in ("router", "engine"):
        request_id = entry.native_request_id
    path = next((span.path for span in targets if span.path), None)
    if scope is None:
        status = next((code for span in targets if (code := _http_status(span))), None)
        response_flags = None
    else:
        status, response_flags = _scoped_http(entry, scope)
    # A gateway retry can select a different instance. Only show a single ID
    # when the observations agree.
    instances = {(span.target[1] or span.native_target[1]) for span in anchors} - {None}
    instance_id = next(iter(instances)) if len(instances) == 1 else None
    stream = next(
        (
            value
            for span in targets
            if type(value := span.attrs.get("gpustack.stream")) is bool
        ),
        None,
    )
    engine, engine_by_phase = _engine_metrics(spans)
    return RequestTraceRecord(
        trace_id=trace_id,
        entry_span_id=entry.id,
        observation_source=entry.native_source or "platform",
        engine_phase=_engine_phase(entry),
        request_id=request_id,
        started_at_ms=entry.start // 1_000_000,
        duration_ms=entry.duration / 1_000_000,
        observed_by=entry.service,
        path=path,
        status_code=status,
        response_flags=response_flags,
        outcome=(
            "cancelled"
            if has_disconnect_flag(response_flags)
            else _request_outcome(status or None, entry, spans)
        ),
        stream=stream,
        instance_id=instance_id,
        instance_name=(
            _instance_name(instance_id, anchors, spans) if instance_id else None
        ),
        has_engine=any(span.is_engine for span in spans),
        engine=engine,
        engine_by_phase=engine_by_phase,
    )


def _identifier_literal(identifier: str) -> str:
    # Tempo's lexer copies Go's scanner during lookahead. Keep literals
    # ASCII so a scanner buffer boundary cannot split a UTF-8 code point.
    return re.sub(
        r"[^\x00-\x7f]",
        lambda char: f"\\U{ord(char[0]):08x}",
        json.dumps(identifier, ensure_ascii=False),
    )


def _search_query(
    model_id: int,
    identifier: Optional[str],
    *,
    outcome: Optional[RequestOutcome] = None,
    instance_id: Optional[int] = None,
) -> str:
    direct = f"router outbound.*[|][|]model-{model_id}-.* egress"
    scope = f'{{span.gpustack.model_id={model_id}||name=~"{direct}"}}'
    native_scope = (
        f'resource.gpustack.model_id="{model_id}"'
        '&&resource.gpustack.engine_instance_id!=nil'
    )
    if identifier:
        value = _identifier_literal(identifier)
        match = (
            f"{{span.gpustack.request_id={value}||span.gen_ai.request.id={value}"
            f'||(span.module="{_SGLANG_REQUEST_MODULE}"&&span.rid={value})}}'
        )
        query = f"({scope}||{{{native_scope}}})&&{match}"
    else:
        paths = "|".join(sorted(PUBLIC_INFERENCE_PATHS))
        native = (
            f'{{{native_scope}'
            f'&&(name="llm_request"||(span.module="{_SGLANG_REQUEST_MODULE}"&&span.rid!=nil)'
            f'||(resource.gpustack.engine_role="router"&&(span:kind=server||span:kind=client)'
            f'&&span.http.request.method="POST"'
            f'&&(span.http.route=~"{paths}"||span.url.path=~"{paths}")))}}'
        )
        query = f"({scope}||{native})"
    # These are trace-wide necessary conditions, not request-row predicates.
    # Retries and other requests can match; _RowFilter still checks each branch.
    base_query = query
    if instance_id is not None:
        route = (
            f"router outbound.*[|][|]model-{model_id}-0*{instance_id}"
            "(-dp[0-9]+|-w[0-9]+)?[.](static|dns) egress"
        )
        query = (
            f"({query})&&{{span.gpustack.model_instance_id={instance_id}"
            f'||resource.gpustack.engine_instance_id="{instance_id}"'
            f"||resource.gpustack.engine_instance_id={instance_id}"
            f'||name=~"{route}"}}'
        )
    if outcome in ("error", "cancelled"):
        conditions = [
            "status=error" if outcome == "error" else "span.gpustack.cancelled=true"
        ]
        code = ">=400" if outcome == "error" else "=499"
        pattern = "0*[45][0-9][0-9]" if outcome == "error" else "0*499"
        for name in ("http.response.status_code", "http.status_code"):
            conditions.extend((f"span.{name}{code}", f'span.{name}=~"{pattern}"'))
        query = f"({query})&&{{{'||'.join(conditions)}}}"
    hint = " with (most_recent=true)"
    if identifier and len((query + hint).encode()) > _MAX_TRACEQL_BYTES:
        query = base_query
        if len((query + hint).encode()) > _MAX_TRACEQL_BYTES:
            # Escaping an identifier three times can exceed Tempo's query limit.
            # Full trace details still supply the exact ID match in _RowFilter.
            query = f"({scope}||{{{native_scope}}})"
    return query + hint


class _TraceResponseTooLarge(ServiceUnavailableException):
    """The response exceeded the bounded Tempo read."""


class TempoQueryClient:
    """Bound query CPU work and briefly reuse raw traces within one receiver client."""

    def __init__(self, http: aiohttp.ClientSession) -> None:
        self.http = http
        self._fill_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._cpu_slots = asyncio.Semaphore(_QUERY_CPU_CONCURRENCY)
        self._read_slots = asyncio.Semaphore(_TRACE_DETAIL_BATCH_SIZE)
        # Cache bytes, not mutable parsed trees or authorization-dependent rows.
        # Charge metadata too, so many tiny responses cannot grow without bound.
        self._responses = TTLCache(
            maxsize=_TRACE_CACHE_BYTES,
            ttl=_TRACE_CACHE_TTL,
            getsizeof=lambda data: len(data) + 1024,
        )

    async def run(self, function: Callable[..., _T], *args, **kwargs) -> _T:
        """Keep a CPU slot until the thread finishes, including after cancellation."""
        async with self._cpu_slots:
            task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                drain = asyncio.gather(task, return_exceptions=True)
                while not drain.done():
                    try:
                        await asyncio.shield(drain)
                    except asyncio.CancelledError:
                        continue
                raise

    async def get_json(self, url: str, params: Optional[dict] = None) -> Optional[dict]:
        try:
            async with asyncio.timeout(_TEMPO_QUERY_TIMEOUT):
                if params is not None:
                    return await self._load_json(url, params)
                data = self._responses.get(url)
                if data is None:
                    # Only one reader fills this URL. Cancellation or a failed
                    # read releases the lock so a waiting request can retry.
                    async with self._fill_locks.setdefault(url, asyncio.Lock()):
                        data = self._responses.get(url)
                        if data is None:
                            return await self._load_json(url, None)
                return await self.run(json.loads, data)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            raise ServiceUnavailableException(
                "Trace query service is unavailable"
            ) from None

    async def _load_json(self, url: str, params: Optional[dict]) -> Optional[dict]:
        data = await self._read_response(url, params)
        if data is None:
            return None
        payload = await self.run(json.loads, data)
        if not isinstance(payload, dict):
            raise ValueError("Invalid trace query response")
        if (
            params is None
            and self._responses.getsizeof(data) <= self._responses.maxsize
        ):
            self._responses[url] = data
        return payload

    async def _read_response(self, url: str, params: Optional[dict]) -> Optional[bytes]:
        # Share the read limit across lists; release it before queued CPU work.
        async with self._read_slots:
            async with self.http.get(
                url,
                params=params,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=_TEMPO_QUERY_TIMEOUT),
                headers={"Accept": "application/json"},
            ) as response:
                if response.status == 404 and params is None:
                    return None
                if response.status != 200:
                    raise ServiceUnavailableException(
                        "Trace query service is unavailable"
                    )
                data = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    data.extend(chunk)
                    if len(data) > _MAX_RESPONSE_BYTES:
                        raise _TraceResponseTooLarge(
                            "Trace query response is too large",
                            details=(
                                {"code": "trace_search_limit"}
                                if params is not None
                                else None
                            ),
                        )
                return bytes(data)

    async def close(self) -> None:
        self._responses.clear()
        await self.http.close()


async def _tempo_get(
    client: TempoQueryClient,
    url: str,
    params: Optional[dict] = None,
) -> Optional[dict]:
    return await client.get_json(url, params)


async def _search_batch(
    client: TempoQueryClient,
    base_url: str,
    query: str,
    start: int,
    end: int,
    limit: int,
    spss: int,
) -> Tuple[dict, Optional[int]]:
    payload = await _tempo_get(
        client,
        f"{base_url}/api/search",
        {"q": query, "start": start, "end": end, "limit": limit, "spss": spss},
    )
    traces = payload.get("traces") or []
    # The lookahead can share a timestamp with other traces beyond the limit.
    cutoff = (
        min(int(trace["startTimeUnixNano"]) for trace in traces)
        if len(traces) >= limit
        else None
    )
    return payload, cutoff


def _span_sets(trace: dict) -> List[dict]:
    # Tempo also returns the first set as spanSet for older clients.
    return trace.get("spanSets") or [trace["spanSet"]]


def _search_limit_error() -> ServiceUnavailableException:
    return ServiceUnavailableException(
        "Trace query reached the search limit, narrow the search filters",
        details={"code": "trace_search_limit"},
    )


class _SearchBudgetExceeded(Exception):
    """No requests left to verify the next batch."""


def _projection_complete(
    payload: dict, traces: List[dict], cutoff: Optional[int]
) -> bool:
    metrics = payload.get("metrics") or {}
    if cutoff is None and metrics.get("completedJobs", 0) < metrics.get("totalJobs", 0):
        raise ServiceUnavailableException("Trace query returned incomplete data")
    return all(
        group["matched"] <= len(group["spans"])
        for trace in traces
        for group in _span_sets(trace)
    )


async def _search_metadata(
    client: TempoQueryClient,
    base_url: str,
    query: str,
    position: TracePagePosition,
    limit: int,
    *,
    projection: Optional[Literal["entries", "overlap"]] = None,
    budget: Optional[Iterator[int]] = None,
) -> Tuple[Dict[str, dict], Optional[int]]:
    # The extra result establishes whether the oldest timestamp group is complete.
    search_limit = min(position.skipped + limit + 1, _MAX_SEARCH_LIMIT)
    spss = 1
    while True:
        if budget is not None and next(budget, None) is None:
            raise _SearchBudgetExceeded
        payload, cutoff = await _search_batch(
            client, base_url, query, position.start, position.before, search_limit, spss
        )
        traces = payload.get("traces") or []
        if projection and not _projection_complete(payload, traces, cutoff):
            if spss >= _MAX_SPANS_PER_SET:
                raise _search_limit_error()
            spss = _MAX_SPANS_PER_SET
            continue
        if projection and cutoff is None:
            # A complete projection only needs the individual span timestamps.
            break
        candidates = {}
        skipped = 0
        for trace in traces:
            started, trace_id = key = _candidate_key(trace)
            if not trace_id:
                continue
            consumed = position.boundary is not None and key >= position.boundary
            skipped += consumed
            if trace_id == position.partial or (
                not consumed and (cutoff is None or started > cutoff)
            ):
                candidates[trace_id] = {**trace, "traceID": trace_id}
        if cutoff is None or (candidates and projection != "overlap"):
            position.skipped = skipped
            if projection:
                break
            return candidates, cutoff
        # Late arrivals can fill the prefix ahead of the cursor. Only metadata
        # is fetched again, and the query remains bounded even for forged cursors.
        if search_limit == _MAX_SEARCH_LIMIT:
            raise _search_limit_error()
        # Overlap needs an unsaturated result: even the oldest trace in the
        # window can contribute a newer entry.
        search_limit = min(search_limit * 2, _MAX_SEARCH_LIMIT)
    # Preserve the lookahead for duplicate IDs and later entries of older traces.
    return {_tempo_trace_id(t["traceID"]): t for t in traces}, cutoff


async def _search_candidates(
    client: TempoQueryClient,
    base_url: str,
    model_id: int,
    position: TracePagePosition,
    identifier: Optional[str],
    *,
    limit: int,
    outcome: Optional[RequestOutcome] = None,
    instance_id: Optional[int] = None,
) -> Tuple[List[dict], bool]:
    query = _search_query(
        model_id, identifier, outcome=outcome, instance_id=instance_id
    )
    search = _search_metadata(client, base_url, query, position, limit)
    trace_id = _tempo_trace_id(identifier or "")
    exact = None
    if trace_id:
        (candidates, cutoff), exact = await asyncio.gather(
            search,
            _exact_trace_candidate(client, base_url, trace_id, model_id=model_id),
        )
        if trace_id in candidates:
            candidates[trace_id].update(
                detail_spans=exact["detail_spans"] if exact else [],
                requests=exact.get("requests") if exact else None,
            )
        elif exact is not None:
            started, _ = key = _candidate_key(exact)
            # An exact lookup must respect both the cursor and any
            # candidates still beyond the search limit.
            if (
                started < position.before * _NANOSECONDS_PER_SECOND
                and (cutoff is None or started > cutoff)
                and (position.boundary is None or key < position.boundary)
            ):
                candidates[trace_id] = exact
    else:
        candidates, cutoff = await search
    partial = position.partial
    if partial and partial not in candidates:
        resumed = (
            exact
            if partial == trace_id
            else await _exact_trace_candidate(
                client, base_url, partial, model_id=model_id
            )
        )
        if resumed:
            candidates[partial] = resumed
    ordered = sorted(
        candidates.values(),
        key=lambda trace: (trace["traceID"] == partial, _candidate_key(trace)),
        reverse=True,
    )
    return ordered[:limit], cutoff is not None or len(ordered) > limit


async def _detail_batches(
    client: TempoQueryClient, base_url: str, candidates: List[dict]
) -> AsyncIterator[Tuple[List[dict], bool]]:
    if not candidates:
        yield [], False
        return
    for index in range(0, len(candidates), _TRACE_DETAIL_BATCH_SIZE):
        end = index + _TRACE_DETAIL_BATCH_SIZE
        batch = candidates[index:end]
        lookups = [trace for trace in batch if "detail_spans" not in trace]
        details = await asyncio.gather(
            *(_exact_trace_candidate(client, base_url, t["traceID"]) for t in lookups)
        )
        for trace, detail in zip(lookups, details):
            # Keep the search timestamp even if the trace has since expired.
            trace["detail_spans"] = detail["detail_spans"] if detail else []
        yield batch, end < len(candidates)


async def _exact_trace_candidate(
    client: TempoQueryClient,
    base_url: str,
    trace_id: str,
    *,
    model_id: Optional[int] = None,
) -> Optional[dict]:
    try:
        detail = await _tempo_get(client, f"{base_url}/api/traces/{trace_id}")
    except _TraceResponseTooLarge:
        logger.warning(
            "Skipping trace %s in request list: detail exceeds %d bytes",
            trace_id,
            _MAX_RESPONSE_BYTES,
        )
        return None
    if detail is None:
        return None
    return await client.run(_trace_candidate, detail, trace_id, model_id)


def _trace_candidate(
    detail: dict, trace_id: str, model_id: Optional[int]
) -> Optional[dict]:
    try:
        spans = _detail_spans(detail)
        if not spans:
            return None
        candidate = {
            "traceID": trace_id,
            "startTimeUnixNano": min(span.start for span in spans),
            "detail_spans": spans,
        }
        # Direct lookups from a query or cursor bypass the model-scoped Tempo
        # search. Require a visible branch before admitting the trace to a page.
        if model_id is not None:
            requests = _requests(spans, model_id)
            if not requests:
                return None
            candidate["requests"] = requests
        return candidate
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ServiceUnavailableException("Trace query returned invalid data") from None


def _request_key(row: RequestTraceRecord) -> Tuple[int, str]:
    return row.started_at_ms, row.entry_span_id or ""


@dataclass
class _RowFilter:
    model_id: int
    start: int
    end: int
    identifier: Optional[str]
    outcome: Optional[RequestOutcome]
    instance_id: Optional[int]
    no_engine: bool

    def rows(self, trace: dict) -> List[RequestTraceRecord]:
        trace_id = _tempo_trace_id(trace["traceID"])
        if not trace_id:
            return []
        identifier = self.identifier
        exact_trace = identifier and _tempo_trace_id(identifier) == trace_id
        requests = trace.get("requests")
        if requests is None:
            requests = _requests(trace["detail_spans"], self.model_id)
        rows = (
            _summarize(trace_id, entry, anchors, spans)
            for entry, anchors, spans in requests
            if not identifier
            or exact_trace
            or any(span.matches_request_id(identifier) for span in spans)
        )
        return sorted(
            (
                row
                for row in rows
                if self.start * 1000 <= row.started_at_ms < self.end * 1000
                and (self.outcome is None or row.outcome == self.outcome)
                and (self.instance_id is None or row.instance_id == self.instance_id)
                and (not self.no_engine or not row.has_engine)
            ),
            key=_request_key,
            reverse=True,
        )


def _tempo_trace_id(value: str) -> str:
    # Match Tempo's search metadata so the same trace has one pagination key.
    return value.lower().lstrip("0") if re.fullmatch(TRACE_ID, value) else ""


def _candidate_key(trace: dict) -> Tuple[int, str]:
    return int(trace["startTimeUnixNano"]), _tempo_trace_id(trace["traceID"])


def _page_from_candidates(
    candidates: List[dict],
    position: TracePagePosition,
    rows_for_trace: Callable[[dict], List[RequestTraceRecord]],
    page_size: int,
    more: bool,
) -> RequestTracePage:
    cursor = position.encode()
    items: List[RequestTraceRecord] = []
    partial = position.partial
    for trace in candidates:
        started, trace_id = key = _candidate_key(trace)
        rows = rows_for_trace(trace)
        if trace_id == partial and position.after_request is not None:
            rows = [row for row in rows if _request_key(row) < position.after_request]
        if trace_id != partial or position.boundary is None:
            before = max(
                position.start + 1,
                min(position.before, started // _NANOSECONDS_PER_SECOND + 1),
            )
            if before != position.before:
                position.before = before
                position.skipped = 0
            position.boundary = key
            position.skipped += 1
        remaining = page_size - len(items)
        items.extend(rows[:remaining])
        if len(rows) > remaining:
            position.partial = trace_id
            position.after_request = _request_key(items[-1]) if remaining else None
            return RequestTracePage(
                items=items, cursor=cursor, next_cursor=position.encode()
            )
    position.partial = None
    position.after_request = None
    return RequestTracePage(
        items=items,
        cursor=cursor,
        next_cursor=position.encode() if more else None,
    )


async def search_request_trace_page(
    client: TempoQueryClient,
    base_url: str,
    model_id: int,
    *,
    position: TracePagePosition,
    page_size: int,
    identifier: Optional[str],
    outcome: Optional[RequestOutcome],
    instance_id: Optional[int],
    no_engine: bool,
) -> RequestTracePage:
    position.partial = _tempo_trace_id(position.partial or "") or None
    if position.boundary is not None:
        boundary_id = _tempo_trace_id(position.boundary[1])
        position.boundary = (position.boundary[0], boundary_id) if boundary_id else None
    filters = _RowFilter(
        model_id,
        position.start,
        position.end,
        identifier,
        outcome,
        instance_id,
        no_engine,
    )
    cursor = position.encode()
    items: List[RequestTraceRecord] = []
    next_cursor = None
    scanned = 0
    try:
        async with asyncio.timeout(_TEMPO_QUERY_TIMEOUT):
            while scanned < _SEARCH_BATCH_SIZE:
                fetch_size = (
                    _IDENTIFIER_SEARCH_BATCH_SIZE
                    if identifier
                    else max(_TRACE_DETAIL_BATCH_SIZE, page_size - len(items))
                )
                limit = min(fetch_size, _SEARCH_BATCH_SIZE - scanned)
                candidates, more = await _search_candidates(
                    client,
                    base_url,
                    model_id,
                    position,
                    identifier,
                    limit=limit,
                    outcome=outcome,
                    instance_id=instance_id,
                )
                scanned += len(candidates)
                async for batch, remaining in _detail_batches(
                    client, base_url, candidates
                ):
                    # A cancelled CPU batch must not consume cursor positions.
                    next_position = position.model_copy(deep=True)
                    page = await client.run(
                        _page_from_candidates,
                        batch,
                        next_position,
                        filters.rows,
                        page_size - len(items),
                        more or remaining,
                    )
                    for name in TracePagePosition.model_fields:
                        setattr(position, name, getattr(next_position, name))
                    items.extend(page.items)
                    next_cursor = page.next_cursor
                    if len(items) == page_size:
                        break
                if next_cursor is None or len(items) == page_size:
                    break
    except TimeoutError:
        # Resume from the last materialized batch, without consuming pending IDs.
        if next_cursor is None or next_cursor == cursor:
            raise ServiceUnavailableException("Trace query timed out") from None
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ServiceUnavailableException("Trace query returned invalid data") from None
    items.sort(key=lambda row: row.started_at_ms, reverse=True)
    return RequestTracePage(items=items, cursor=cursor, next_cursor=next_cursor)


def _display_span(span: _Span, start: int, parent: Optional[_Span]) -> RequestTraceSpan:
    role: Literal["gateway", "proxy", "engine", "other"] = "other"
    name = span.name
    if span.service == _GATEWAY:
        role = "gateway"
        target = gateway_cluster_target(span.attrs.get("upstream_cluster"))
        if target is not None and is_gateway_entry(span):
            # A fallback can inherit the route name from the first attempt.
            authority = name.partition("/")[0]
            cluster, _, port = authority.partition(":")
            named_target = gateway_cluster_target(f"outbound|{port}||{cluster}")
            if named_target is not None and named_target != target:
                name = "Higress inference"
    elif span.service in _PLATFORM:
        role = "proxy"
    elif span.is_engine:
        role = "engine"
    return RequestTraceSpan(
        id=span.id,
        parent_id=parent.id if parent else None,
        name=name[:160],
        service=span.service[:100],
        role=role,
        start_offset_ms=(span.start - start) / 1_000_000,
        duration_ms=span.duration / 1_000_000,
        status=span.status,
        engine=_span_engine_metrics(span),
        reported_service=span.reported_service,
        phase=(
            _router_phase(parent) or _engine_phase(span)
            if role == "engine"
            else _router_phase(span)
        ),
    )


async def get_request_trace(
    client: TempoQueryClient,
    base_url: str,
    model_id: int,
    trace_id: str,
    request_id: Optional[str],
    entry_span_id: Optional[str] = None,
    *,
    scope: Optional[ObservationSource] = None,
) -> Optional[RequestTraceDetail]:
    trace_id = _tempo_trace_id(trace_id)
    if not trace_id or (scope is not None and not entry_span_id):
        return None
    payload = await _tempo_get(client, f"{base_url}/api/traces/{trace_id}")
    if payload is None:
        return None
    return await client.run(
        _trace_detail, payload, model_id, trace_id, request_id, entry_span_id, scope
    )


def _trace_detail(
    payload: dict,
    model_id: int,
    trace_id: str,
    request_id: Optional[str],
    entry_span_id: Optional[str],
    scope: Optional[ObservationSource] = None,
) -> Optional[RequestTraceDetail]:
    try:
        detail_spans = _detail_spans(payload)
        if scope is None:
            requests = _requests(detail_spans, model_id)
            if entry_span_id is not None:
                requests = _matching_entry(requests, entry_span_id, model_id)
        else:
            requests = _scoped_request(detail_spans, model_id, entry_span_id, scope)
        for entry, anchors, spans in requests:
            row = _summarize(trace_id, entry, anchors, spans, scope=scope)
            if request_id and row.request_id != request_id:
                continue
            if row.observation_source == "platform" and row.request_id:
                matching_entries = {
                    span.id
                    for span in detail_spans
                    if span.request_id == row.request_id
                    and span.matches_entry("platform", model_id)
                }
                row.usage_ambiguous = len(matching_entries) > 1
            start = spans[0].start
            by_id = {span.id: span for span in spans}
            return RequestTraceDetail(
                request=row,
                spans=[
                    _display_span(span, start, by_id.get(span.parent_id or ""))
                    for span in spans[:_MAX_DETAIL_SPANS]
                ],
                span_count=len(spans),
            )
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ServiceUnavailableException("Trace query returned invalid data") from None
    return None


def _scoped_request(
    spans: List[_Span],
    model_id: int,
    entry_span_id: Optional[str],
    scope: ObservationSource,
) -> List[Tuple[_Span, List[_Span], List[_Span]]]:
    entry = next((span for span in spans if span.id == entry_span_id), None)
    if entry is None or not entry.matches_entry(scope, model_id):
        return []

    children = defaultdict(list)
    for span in spans:
        children[span.parent_id].append(span)
    # An entry can be nested under another request in a shared trace. Keep
    # dispatches here, but give each independently selectable call its own branch.
    boundaries = {
        span.id
        for span in spans
        if span.id != entry.id
        and (
            is_gateway_entry(span)
            or (
                span.service == _GATEWAY
                and "upstream_cluster" in span.attrs
                and span.target[0] is None
            )
            or (entry.service != _GATEWAY and is_server_entry(span))
            or (scope != "platform" and span.native_source == scope)
        )
    }
    branch = _request_branch(entry, [entry], children, model_id, boundaries)
    anchors = (
        [span for span in branch if span.target[0] == model_id]
        if scope == "platform"
        else [entry]
    )
    return [(entry, anchors, branch)]


def _matching_entry(
    requests: List[Tuple[_Span, List[_Span], List[_Span]]],
    entry_span_id: str,
    model_id: int,
) -> List[Tuple[_Span, List[_Span], List[_Span]]]:
    exact = [request for request in requests if request[0].id == entry_span_id]
    if exact:
        return exact
    # If an upstream span arrived after the list query, the original entry can
    # now be a child of the same request. Resolve only an unambiguous match.
    containing = [
        request
        for request in requests
        if any(
            span.id == entry_span_id
            and (
                span.target[0] == model_id
                or (span.native_source and span.native_target[0] == model_id)
            )
            for span in request[2]
        )
    ]
    return containing if len(containing) == 1 else []
