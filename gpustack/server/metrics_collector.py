import asyncio
import logging
import time
from datetime import date, datetime, timezone, tzinfo
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, field_validator
from sqlalchemy import insert, text
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlmodel import or_
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.gateway.utils import MCP_TOOL_NAMESPACE_SEP, mcp_hub_tool_namespace
from gpustack.server import db
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import (
    USAGE_QUANTITY_MAX,
    ModelUsage,
    OperationEnum,
)
from gpustack.schemas.model_usage_details import (
    USAGE_STATUS_ERROR,
    USAGE_STATUS_OK,
    ModelUsageDetails,
)
from gpustack.schemas.mcp_servers import McpServer
from gpustack.schemas.models import Model, is_embedding_model, is_reranker_model
from gpustack.schemas.principals import (
    Principal,
    PrincipalType,
)
from gpustack.server.db import async_session
from gpustack.utils.rollup_tz import resolve_rollup_tz
from gpustack.utils.usage_snapshots import build_model_usage_snapshot

logger = logging.getLogger(__name__)

FLUSH_INTERVAL_SECONDS = 10
_DETAIL_INSERT_BATCH_SIZE = 500
# The only non-model call type the gateway reports today.
_MCP_TOOL_CALL_TYPE = "mcp_tool"
# Seed nullable, default-less columns with None so every row in a Core
# multi-row INSERT carries the same key set without overriding column
# defaults or server defaults on non-nullable columns.
_DETAIL_NULLABLE_COLUMNS = tuple(
    col.name
    for col in ModelUsageDetails.__table__.columns
    if col.name != "id"
    and col.nullable
    and col.default is None
    and col.server_default is None
)

# Heuristics for partial-stream usage estimation. The proxy never applies
# these ratios itself — they kick in server-side only when an incomplete
# report leaves token fields blank. Tunable via env (see ``gpustack.envs``).

# Raw per-report metrics retained for ``model_usage_details`` audit rows and
# aggregated into ``model_usages`` rollups when the buffer is flushed. The
# buffer is the only source of truth: both writes are derived from the same
# drained batch, so a report cannot be counted by one and missed by the other.
gateway_details_buffer: List["ModelUsageMetrics"] = []
_has_superseded_details = False
# Keep a draining report reserved even if a fallback arrives and is then
# evicted before the write resolves. Both indexes refer to the rows themselves.
gateway_details_by_id: Dict[str, "ModelUsageMetrics"] = {}
_writing_by_id: Dict[str, "ModelUsageMetrics"] = {}
gateway_buffers_lock = asyncio.Lock()

# Throttle state for the "missing model_route_id" warning. A regressed
# gateway can emit many such rows per second; collapse to one warning per
# interval with the suppressed count so logs stay readable without losing
# the signal.
_MISSING_ROUTE_ID_WARN_INTERVAL_SECONDS = 60.0
_missing_route_id_last_warned_at: float = 0.0
_missing_route_id_suppressed: int = 0


class _LogThrottle:
    """Collapse a repeating event to one log line per interval.

    ``hit`` adds ``events`` to the suppressed count and returns the total when
    a line is due, or ``None`` inside the interval. The total includes the
    events that triggered the line, so a caller that drops many reports in one
    batch reports all of them rather than one.
    """

    def __init__(self, interval_seconds: float) -> None:
        self.interval = interval_seconds
        self._last = -float("inf")
        self._suppressed = 0

    def hit(self, events: int = 1) -> Optional[int]:
        self._suppressed += events
        now = time.monotonic()
        if now - self._last < self.interval:
            return None
        self._last = now
        count = self._suppressed
        self._suppressed = 0
        return count

    def reset(self) -> None:
        """Forget the interval and the suppressed count, for tests."""
        self._last = -float("inf")
        self._suppressed = 0


_BATCH_DUPLICATE_REPORT_THROTTLE = _LogThrottle(60.0)
_BUFFER_DUPLICATE_REPORT_THROTTLE = _LogThrottle(60.0)
_DETAILS_OVERFLOW_THROTTLE = _LogThrottle(60.0)


# Maximum UnixMilli representable across all IANA timezone offsets (UTC-12 to
# UTC+14) without overflowing datetime bounds.
_MAX_UNIX_MILLI = int(datetime(9999, 12, 30, tzinfo=timezone.utc).timestamp() * 1000)


class ModelUsageMetrics(BaseModel):
    model: str
    input_token: int = 0
    output_token: int = 0
    total_token: int = 0
    input_cached_token: int = 0
    request_count: int = 1
    # Media generation units (image_generation only; 0 otherwise). Additive
    # like the token fields, so they roll up by ``+=``. A reporter that does
    # not send them (older gateway plugins) yields 0 — no image units are
    # invented server-side because, unlike tokens, there is nothing in the
    # report to estimate them from.
    image_count: int = 0
    image_pixel_count: int = 0
    # ``completed`` is True iff the gateway saw a 2xx response reach its normal
    # terminus. When False, token fields may be 0 (OpenAI/vLLM) or partial
    # (Anthropic message_start carries input_token early). An interrupted
    # report — including one with no reported status — is estimated from the
    # byte/chunk fields below; a report carrying an explicit non-2xx status is
    # a finished failure and is left unestimated.
    completed: bool = False
    output_chunk_count: int = 0
    request_content_bytes: int = 0
    # Wall-clock UnixMilli stamps captured at request entry and report
    # dispatch respectively. ``None`` means the report didn't carry one;
    # legacy payloads sending literal ``0`` are also treated as absent
    # downstream (see ``_unixmilli_to_naive_utc``).
    started_at: Optional[int] = None
    completed_at: Optional[int] = None
    # Milliseconds from request entry to the first response body chunk.
    # Streaming only -- the non-streaming path never sees intermediate
    # chunks -- so ``None`` is the ordinary case, not a degraded one. No
    # duration field beside it: the duration is the two stamps above.
    ttft_ms: Optional[int] = None
    # Request outcome as the gateway saw it: the client-visible HTTP status.
    # A 2xx is stored as ``200``, a 4xx / 5xx is kept as reported. ``None``
    # when the report doesn't carry one, in which case the row is classified
    # from ``completed`` (see ``_resolve_status_code``).
    status_code: Optional[int] = None
    # Envoy's ``x-request-id``, echoed to the caller by the gateway plugin so
    # there is an id to quote. Not unique per row: a fallback pass is an
    # internal redirect of one downstream request and reports twice.
    request_id: Optional[str] = None
    # The request's URI path as the proxy saw it (``/v1/chat/completions``).
    # The fact ``operation`` is classified from: a report carrying a path but
    # no operation gets one derived on ingest, and a path the enum does not
    # know still lands on the row.
    request_path: Optional[str] = None
    # The HTTP method the caller used (``POST``), beside the path.
    request_method: Optional[str] = None
    # Caller-supplied attribution recorded as tags (the plugin's
    # ``attributionHeaders``: user agent, app id, …). Not constrained to str
    # here: a header value that arrived as a JSON number would otherwise fail
    # the whole report and lose the row; ``_bounded_tags`` takes the printed
    # form and bounds it.
    attributes: Optional[Dict[str, Any]] = None
    # The model's own id for the response (``chatcmpl-…`` / ``resp_…`` /
    # ``msg_…``), taken verbatim from the upstream body.
    upstream_response_id: Optional[str] = None
    user_id: Optional[int] = None
    model_id: Optional[int] = None
    model_route_id: Optional[int] = None
    # Captured at request time by middleware (request.state.model.cluster_id).
    # Carried on the metric so the historical cluster id survives even if the
    # model is deleted between request and flush.
    cluster_id: Optional[int] = None
    provider_id: Optional[int] = None
    provider_name: Optional[str] = None
    provider_type: Optional[str] = None
    access_key: Optional[str] = None
    # Inference operation type (chat_completion / embedding / rerank / ...).
    # None when the gateway report doesn't carry it; middleware-fed metrics
    # always populate it so per-operation rollups survive unification.
    operation: Optional[OperationEnum] = None
    # Tenant identifier sourced from the gateway's X-Organization-Id header
    # (configurable via the token-usage plugin's ``organizationIDHeader``).
    organization_id: Optional[str] = None
    # ``model`` for an inference request, ``mcp_tool`` for an MCP tools/call.
    # An absent value on the wire is a model report; the plugin sends
    # ``call_type=mcp_tool`` only for a metered tool call.
    call_type: str = "model"
    mcp_server_id: Optional[int] = None
    # The tool as the provider knows it, namespaced ``provider___tool`` when
    # the call came through the hub.
    tool_name: Optional[str] = None
    mcp_session_id: Optional[str] = None
    # Request and response body sizes for an MCP call. ``None`` on a model
    # report, where the token columns already carry what was consumed.
    input_bytes: Optional[int] = None
    output_bytes: Optional[int] = None
    # True when the MCP response carried a JSON-RPC error object. The plugin
    # also folds that into ``status_code``; this says where the failure came
    # from.
    mcp_error: Optional[bool] = None

    @field_validator("started_at", "completed_at")
    @classmethod
    def _validate_unix_milli(cls, value: Optional[int]) -> Optional[int]:
        if value is None or value <= 0:
            return value
        if value > _MAX_UNIX_MILLI:
            raise ValueError("timestamp out of range")
        try:
            _unixmilli_to_naive_utc(value)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError("timestamp out of range") from exc
        return value


# Width of the two reported-id columns, which ``AutoString`` renders as
# VARCHAR(255) on MySQL and OceanBase. Those two reject an over-long value
# rather than truncating it, and a rejected insert is not one lost row:
# ``flush_gateway_metrics`` re-buffers the whole batch on failure, so a single
# oversized value would fail every later flush too and usage would stop
# persisting for good. PostgreSQL and openGauss render TEXT and would take it,
# which is exactly what would make this show up on one deployment and not
# another.
_MAX_REPORTED_ID_CHARS = 255


_OVERSIZED_REPORTED_ID_WARN_INTERVAL_SECONDS = 60.0
# Per-field throttle state: the same over-long id is examined once per buffer
# pass and once when the row is built, so an unthrottled warning would repeat
# several times for one report.
_oversized_reported_id_warned_at: Dict[str, float] = {}
_oversized_reported_id_suppressed: Dict[str, int] = {}


def _warn_oversized_reported_id(field: str, length: int) -> None:
    """Warn about an over-long reported id at most once per field per interval."""
    now = time.monotonic()
    if now - _oversized_reported_id_warned_at.get(field, -float("inf")) < (
        _OVERSIZED_REPORTED_ID_WARN_INTERVAL_SECONDS
    ):
        _oversized_reported_id_suppressed[field] = (
            _oversized_reported_id_suppressed.get(field, 0) + 1
        )
        return
    total = _oversized_reported_id_suppressed.pop(field, 0) + 1
    _oversized_reported_id_warned_at[field] = now
    logger.warning(
        "Gateway usage report carried a %s of %d characters, over the %d the "
        "column holds; storing it as absent (%d in the last ~%ds).",
        field,
        length,
        _MAX_REPORTED_ID_CHARS,
        total,
        int(_OVERSIZED_REPORTED_ID_WARN_INTERVAL_SECONDS),
    )


def _bounded_reported_id(
    value: Optional[str], field: str, *, warn: bool = True
) -> Optional[str]:
    """A reported id, or ``None`` if it could not be stored.

    ``upstream_response_id`` is copied verbatim out of a third-party response
    body and is bounded by nothing on the way here, so the length has to be
    checked rather than assumed.

    Dropped rather than truncated: both columns are already nullable with a
    documented absent case, and they exist to be looked up by. A truncated id
    is indistinguishable from a real one to whoever is doing the looking, so it
    would answer a question wrongly where absence answers it honestly.

    ``warn`` is off on the read-only passes that only need the stored value:
    the same report is examined while buffering and while flushing, and the
    warning belongs to the write.
    """
    if value is None or len(value) <= _MAX_REPORTED_ID_CHARS:
        return value
    if warn:
        _warn_oversized_reported_id(field, len(value))
    return None


# ``ttft_ms`` is an ``Integer`` column, which is 32-bit on all four supported
# databases. Unlike the reported-id width above this is not a dialect
# difference -- every backend rejects an out-of-range value -- but the cost of
# letting one through is the same and then some: ``store_usage_metrics`` writes
# the daily ``ModelUsage`` rollups and the ``ModelUsageDetails`` audit rows
# under a single commit, so one unstorable TTFT takes the whole flush window's
# usage with it, and the re-buffering makes every later flush fail identically
# until the buffer cap evicts the row.
_TTFT_MS_UPPER_BOUND = 2**31


# Tags are caller-controlled text (a user agent string, an app-id header), so
# the row's size is bounded on ingest rather than trusted: a tag past the
# per-value cap is dropped like an oversized id (a truncated value would
# answer a filter wrongly), and past the per-row cap the extra tags are
# dropped with the rest kept — the row is still attributable.
_MAX_TAG_VALUE_CHARS = 1024
_MAX_TAGS_PER_ROW = 16


def _bounded_tags(tags: Optional[Dict[str, Any]]) -> Optional[Dict[str, str]]:
    if not tags:
        return None
    bounded: Dict[str, str] = {}
    for key, raw in tags.items():
        if len(bounded) >= _MAX_TAGS_PER_ROW:
            logger.warning(
                "Gateway usage report carried %d tags, over the %d kept per row; "
                "the rest are dropped.",
                len(tags),
                _MAX_TAGS_PER_ROW,
            )
            break
        # JSON allows a number or a nested object where a string was meant;
        # the column is text, so the value is taken in its printed form.
        value = None if raw is None else str(raw)
        if value is None or len(value) > _MAX_TAG_VALUE_CHARS:
            logger.warning(
                "Gateway usage report carried tag %r of %s characters, over the "
                "%d the row holds; storing it as absent.",
                key,
                "none" if value is None else len(value),
                _MAX_TAG_VALUE_CHARS,
            )
            continue
        bounded[str(key)] = value
    return bounded or None


def _bounded_ttft_ms(value: Optional[int]) -> Optional[int]:
    """A reported TTFT, or ``None`` if it could not be stored.

    Negative values are refused alongside over-large ones. TTFT is a duration
    measured from request entry, so anything below zero is a clock that moved
    backwards rather than a measurement, and ``None`` already carries the
    "no TTFT observed" meaning that a nonsensical number could not.
    """
    if value is None or 0 <= value < _TTFT_MS_UPPER_BOUND:
        return value
    logger.warning(
        "Gateway usage report carried a ttft_ms of %d, outside the [0, %d) "
        "the column holds; storing it as absent.",
        value,
        _TTFT_MS_UPPER_BOUND,
    )
    return None


def _resolve_status_code(metric: ModelUsageMetrics) -> int:
    """The outcome status stored on the audit row.

    The gateway plugin reports the HTTP status the response carried (``200``,
    ``404``, ``429``, ``503``, …). Any 2xx is normalized to ``200``: the
    column distinguishes "succeeded" from "did not", not the 2xx vocabulary.
    A reported 4xx or 5xx is kept as is, so a missing worker's ``404`` and a
    worker-offline ``503`` stay distinguishable in the audit trail. Any other
    reported code (1xx, 3xx, or outside HTTP's range) cannot be a success and
    is recorded as ``USAGE_STATUS_ERROR`` rather than silently becoming
    ``200``. Only a report without a code is classified by ``completed``, the
    same signal the migration's backfill uses for rows written before the
    plugin reported the field.
    """
    reported = metric.status_code
    if reported is not None:
        if 200 <= reported < 300:
            return USAGE_STATUS_OK
        if 400 <= reported <= 599:
            return reported
        return USAGE_STATUS_ERROR
    return USAGE_STATUS_OK if metric.completed else USAGE_STATUS_ERROR


# ``request_method`` is a short token, and the column is 16 characters.
_MAX_REQUEST_METHOD_CHARS = 16


def _bounded_request_method(value: Optional[str]) -> Optional[str]:
    """The reported method, upper-cased, or ``None`` if it could not be stored.

    The method comes off the wire like the ids beside it, and a long or
    non-standard token would overflow the column and fail the whole row —
    which, since the flush re-buffers the batch, would stop usage
    persisting for good. Dropped rather than truncated: a shortened method
    is not a method anyone called, where an absent one reads as not recorded.
    """
    if not value:
        return None
    method = value.upper()
    return method if len(method) <= _MAX_REQUEST_METHOD_CHARS else None


def _unixmilli_to_naive_utc(ms: Optional[int]) -> Optional[datetime]:
    """Convert a UnixMilli stamp to naive UTC, or None if absent / non-positive.

    Accepts ``None`` (current absence sentinel) and ``<= 0`` (legacy absence
    sentinel that some older gateway payloads still send) — both collapse to
    ``None``. The naive-UTC convention matches ``TimestampsMixin._datetime_func``
    and the ``UTCDateTime`` storage type, which both strip tzinfo.
    """
    if ms is None or ms <= 0:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).replace(tzinfo=None)


# Shared with the dashboard and metered_usage read APIs so daily rollups and
# reads follow the same DST-aware timezone (see ``gpustack.utils.rollup_tz``).
# ``None`` resolves dynamically on every call; tests may monkeypatch this
# attribute to pin a deterministic timezone independent of the host's ``TZ``.
_ROLLUP_TZ: Optional[tzinfo] = None


def _resolve_metric_datetime(
    metric: ModelUsageMetrics,
) -> Tuple[date, datetime]:
    """Resolve (date, naive-UTC datetime) anchored on the metric's wall-clock.

    Prefers ``completed_at`` so a stream that crosses a calendar boundary
    lands in the period it ends in (per the proxy contract). Falls back to
    ``started_at`` and finally to server ``now`` if both are absent.

    The returned ``date`` is bucketed in the rollup timezone — **not** UTC — so
    a request completing at e.g. ``2026-05-27T16:30Z`` (= ``2026-05-28 00:30``
    in Asia/Shanghai) lands in the May-28 bucket instead of being attributed
    to the previous UTC day. The returned ``datetime`` stays naive UTC so
    downstream audit / lifecycle stamps keep matching ``UTCDateTime``.
    """
    dt = (
        _unixmilli_to_naive_utc(metric.completed_at)
        or _unixmilli_to_naive_utc(metric.started_at)
        or datetime.now(timezone.utc).replace(tzinfo=None)
    )
    tz = _ROLLUP_TZ if _ROLLUP_TZ is not None else resolve_rollup_tz()
    bucket_date = dt.replace(tzinfo=timezone.utc).astimezone(tz).date()
    return bucket_date, dt


def _make_buffer_key(metric: ModelUsageMetrics) -> str:
    # Include the completion-anchored date so streams that cross midnight
    # accumulate into the correct billing-period rollup instead of being
    # merged with the next day's traffic. ``organization_id`` is included
    # to match the DB upsert key in ``create_or_update_model_usage`` —
    # otherwise the same user calling from different Org contexts within
    # one flush window would merge in memory but split on write, losing
    # tokens.
    metric_date, _ = _resolve_metric_datetime(metric)
    operation = metric.operation.value if metric.operation else ""
    return ".".join(
        str(part or "")
        for part in [
            # The MCP dimensions lead the key so two calls to the same model
            # name but different servers or tools roll up separately. A model
            # report carries ``model`` and empty values, so its bucket is
            # unchanged.
            metric.call_type,
            metric.mcp_server_id,
            metric.tool_name,
            metric.model_id,
            metric.provider_id,
            metric.model,
            metric.user_id,
            metric.access_key,
            metric.organization_id,
            metric.model_route_id,
            metric.cluster_id,
            operation,
            metric_date.isoformat(),
        ]
    )


def _estimate_partial_usage(metric: ModelUsageMetrics) -> None:
    """Backfill input_token / output_token for incomplete reports in place.

    Only fills slots that are still empty so that legitimate partial values
    (e.g. Anthropic's early ``input_token``) survive untouched. A report with
    a reported non-2xx status is a finished failure, not an interrupted
    stream, so it is left unestimated: estimating it would bill tokens for a
    request the upstream refused. A report with no reported status and
    ``completed=False`` is treated as interrupted — the connection may have
    dropped before any response headers arrived — and is estimated.
    Estimation is intentionally a server-side concern — the proxy never
    applies these ratios itself.
    """
    if metric.completed:
        return
    if metric.status_code is not None and not (200 <= metric.status_code < 300):
        return
    if metric.input_token <= 0 and metric.request_content_bytes > 0:
        metric.input_token = max(
            1,
            metric.request_content_bytes // envs.USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN,
        )
    if metric.output_token <= 0 and metric.output_chunk_count > 0:
        metric.output_token = (
            metric.output_chunk_count * envs.USAGE_ESTIMATED_TOKENS_PER_OUTPUT_CHUNK
        )
    estimated_total = metric.input_token + metric.output_token
    if metric.total_token < estimated_total:
        metric.total_token = estimated_total


def _resolve_usage_tokens(
    metric: ModelUsageMetrics, model: Optional[Model]
) -> tuple[int, int]:
    prompt_tokens = metric.input_token
    completion_tokens = metric.output_token
    if (
        model is not None
        and (is_reranker_model(model) or is_embedding_model(model))
        and metric.total_token > (prompt_tokens + completion_tokens)
    ):
        return metric.total_token - completion_tokens, completion_tokens
    return prompt_tokens, completion_tokens


def _saturating_add(a: int, b: int) -> int:
    """Sum two usage quantities without leaving the BIGINT column range."""
    return min(a + b, USAGE_QUANTITY_MAX)


def _sanitize_image_units(metric: ModelUsageMetrics) -> None:
    """Bound reporter-supplied image units to ``[0, USAGE_QUANTITY_MAX]`` in place.

    Runs before the metric reaches either buffer, so a malformed report can
    neither cancel valid usage it is rolled up with (a negative value) nor
    fail the flush batch (a value the BIGINT columns cannot hold), and the
    rollup and detail rows always carry the same bounded numbers.
    """
    metric.image_count = min(max(metric.image_count, 0), USAGE_QUANTITY_MAX)
    metric.image_pixel_count = min(max(metric.image_pixel_count, 0), USAGE_QUANTITY_MAX)


def _sanitize_mcp_fields(metric: ModelUsageMetrics) -> None:
    """Bound the MCP fields before they reach the buffer or a row.

    The tool and session names are reporter-controlled text and the columns
    are 255 characters, so an over-long value is dropped rather than
    truncating a name a filter would then match wrongly. Byte counts are
    clamped to the BIGINT range like the image units, so one report cannot
    fail the whole flush batch.
    """
    metric.tool_name = _bounded_reported_id(metric.tool_name, "tool_name")
    metric.mcp_session_id = _bounded_reported_id(
        metric.mcp_session_id, "mcp_session_id"
    )
    if metric.input_bytes is not None:
        metric.input_bytes = min(max(metric.input_bytes, 0), USAGE_QUANTITY_MAX)
    if metric.output_bytes is not None:
        metric.output_bytes = min(max(metric.output_bytes, 0), USAGE_QUANTITY_MAX)


def _namespace_mcp_tool_names(
    metrics: List["ModelUsageMetrics"],
    mcp_server_by_id: Optional[Dict[int, Any]],
    owner_names_by_id: Optional[Dict[int, str]] = None,
) -> None:
    """Spell every MCP tool name in a flush in the hub's canonical namespace.

    The gateway namespaces a direct call with the slug it reads from the
    path -- ``{slug}___tool`` -- and reports a hub tools/call bare, because
    the router leaves its ``:path`` on ``/mcp-hub``. Outside the default Org
    the canonical spelling is ``{owner}_{slug}``, so neither reported shape
    is canonical there. The control plane owns the spelling
    (``mcp_hub_tool_namespace``) and has the server row and its owner here,
    so it strips the server's own slug or namespace prefix -- only that; a
    tool name may itself contain the separator -- and writes the canonical
    one. The rollup keys on ``tool_name``, so without this a tool called both
    ways would land on two rows. A deleted server leaves the reported name
    untouched.
    """
    if not mcp_server_by_id:
        return
    for metric in metrics:
        if metric.call_type != _MCP_TOOL_CALL_TYPE or not metric.tool_name:
            continue
        if metric.mcp_server_id is None:
            continue
        server = mcp_server_by_id.get(metric.mcp_server_id)
        slug = getattr(server, "slug", None)
        if not slug:
            continue
        namespace = mcp_hub_tool_namespace(
            (owner_names_by_id or {}).get(server.owner_principal_id), slug
        )
        bare = metric.tool_name
        # The gateway namespaces a direct call with the slug it reads from
        # the path, which outside the default Org is not the canonical
        # spelling; strip either prefix so every entry path lands on one.
        for prefix in (
            f"{namespace}{MCP_TOOL_NAMESPACE_SEP}",
            f"{slug}{MCP_TOOL_NAMESPACE_SEP}",
        ):
            if bare.startswith(prefix):
                bare = bare[len(prefix) :]
                break
        # The ingest bound covered the reported name alone; the namespace is
        # prepended here, so the result is bounded again on the way to the
        # column -- dropped rather than truncated, like every reported id,
        # so the rollup never keys on a name no tool bears.
        metric.tool_name = _bounded_reported_id(
            f"{namespace}{MCP_TOOL_NAMESPACE_SEP}{bare}", "tool_name"
        )


async def _mcp_owner_names(
    session: Any, mcp_server_by_id: Dict[int, Any]
) -> Dict[int, str]:
    """The owning Orgs' names for the MCP servers in a flush.

    Read once per flush, and only for the owners that appear in it, so
    spelling a hub namespace costs one indexed query however many rows the
    batch carries.
    """
    owner_ids = {
        server.owner_principal_id
        for server in mcp_server_by_id.values()
        if getattr(server, "owner_principal_id", None) is not None
    }
    if not owner_ids:
        return {}
    rows = await Principal.all_by_fields(
        session=session,
        fields={},
        extra_conditions=[Principal.id.in_(owner_ids)],
    )
    return {row.id: row.name for row in rows}


# Endpoint path suffix -> operation, longest first so ``/chat/completions``
# is not read as ``/completions``. Same suffix matching as the gateway
# plugins (``enableOnPathSuffix``), so ``/v1``, ``/v1-openai`` and
# ``/model/proxy/...`` prefixes all resolve.
_OPERATION_BY_PATH_SUFFIX = (
    ("/chat/completions", OperationEnum.CHAT_COMPLETION),
    ("/audio/transcriptions", OperationEnum.AUDIO_TRANSCRIPTION),
    ("/images/generations", OperationEnum.IMAGE_GENERATION),
    ("/images/edits", OperationEnum.IMAGE_GENERATION),
    ("/audio/speech", OperationEnum.AUDIO_SPEECH),
    ("/completions", OperationEnum.COMPLETION),
    ("/embeddings", OperationEnum.EMBEDDING),
    ("/rerank", OperationEnum.RERANK),
)


def operation_from_path(
    path: Optional[str], method: Optional[str] = None
) -> Optional[OperationEnum]:
    """The operation a reported endpoint performs, or ``None`` if unknown.

    Every mapped endpoint is a POST; another method on the same path is not
    that operation.
    """
    if not path or (method and method.upper() != "POST"):
        return None
    path = path.rstrip("/")
    for suffix, operation in _OPERATION_BY_PATH_SUFFIX:
        if path.endswith(suffix):
            return operation
    return None


def _dedup_request_id(metric: ModelUsageMetrics) -> Optional[str]:
    """The key a report is deduplicated on, or ``None`` when it has none.

    The reported ``request_id`` as it will be stored, so a report and the row
    it becomes agree on what identifies it. An empty string is not a key: it
    names no request, and every report carrying one would collapse into a
    single buffered report.
    """
    return _bounded_reported_id(metric.request_id, "request_id", warn=False) or None


def _has_final_usage(metric: ModelUsageMetrics) -> bool:
    # A failed connection can look like a completed 200 with no usage.
    # Conversely, an incomplete stream can carry estimated input tokens.
    return (
        metric.completed
        and _resolve_status_code(metric) == USAGE_STATUS_OK
        and (
            metric.input_token > 0
            or metric.output_token > 0
            or metric.total_token > 0
            or metric.image_count > 0
            or metric.image_pixel_count > 0
        )
    )


def _prefer_fallback(current: ModelUsageMetrics, candidate: ModelUsageMetrics) -> bool:
    return (
        current.model_route_id == candidate.model_route_id
        and current.user_id == candidate.user_id
        and current.organization_id == candidate.organization_id
        and current.access_key == candidate.access_key
        and not _has_final_usage(current)
        and _has_final_usage(candidate)
    )


def _still_pending(detail: ModelUsageMetrics) -> bool:
    request_id = _dedup_request_id(detail)
    return request_id is None or gateway_details_by_id.get(request_id) is detail


def _compact_details_buffer_locked() -> None:
    global _has_superseded_details
    if _has_superseded_details:
        gateway_details_buffer[:] = [
            r for r in gateway_details_buffer if _still_pending(r)
        ]
        _has_superseded_details = False


def _buffer_reports_locked(
    prepared: List[Tuple[ModelUsageMetrics, Optional[str]]],
) -> int:
    global _has_superseded_details
    duplicates = 0
    for detail, request_id in prepared:
        if request_id is not None:
            buffered = gateway_details_by_id.get(request_id)
            current = buffered or _writing_by_id.get(request_id)
            if current is not None and not _prefer_fallback(current, detail):
                duplicates += 1
                continue
            # Only a buffered predecessor leaves a stale row in the list.
            if buffered is not None:
                _has_superseded_details = True
            gateway_details_by_id[request_id] = detail
        # Append in arrival order. Superseded rows are filtered at drain or
        # eviction, avoiding a scan of the entire buffer on each fallback.
        gateway_details_buffer.append(detail)
    return duplicates


async def accumulate_gateway_metrics(metrics: List[ModelUsageMetrics]):
    # Validate and normalize the complete batch before mutating shared buffers
    # so a failure on any item cannot leave partial updates behind and cause
    # double-counting on caller retry.
    #
    # Product invariant: every inference request resolves to a route
    # (the gateway can't dispatch otherwise). A NULL model_route_id
    # means an ingest source regressed — the row will pollute the
    # "Untracked" bucket reserved for pre-upgrade legacy data. Tally
    # per-batch and surface via a throttled summary so a regressed
    # gateway doesn't flood logs.
    missing_route_id_count = 0
    missing_route_id_sample: Optional[ModelUsageMetrics] = None
    batch_duplicate_count = 0

    # Deduplication, first layer: a report repeated inside the batch it
    # arrived in.
    batch_positions: Dict[str, int] = {}
    request_ids: List[Optional[str]] = []
    for position, incoming in enumerate(metrics):
        request_id = _dedup_request_id(incoming)
        request_ids.append(request_id)
        if request_id is None:
            continue
        current = batch_positions.get(request_id)
        if current is not None:
            batch_duplicate_count += 1
            if not _prefer_fallback(metrics[current], incoming):
                continue
        batch_positions[request_id] = position

    prepared: List[Tuple[ModelUsageMetrics, Optional[str]]] = []
    for position, incoming in enumerate(metrics):
        request_id = request_ids[position]
        if request_id is not None and batch_positions[request_id] != position:
            continue
        if incoming.model_route_id is None:
            missing_route_id_count += 1
            if missing_route_id_sample is None:
                missing_route_id_sample = incoming
        # Take ownership once per incoming item before any in-place work:
        # ``_estimate_partial_usage`` and tag bounding mutate fields directly,
        # and the caller's instance must remain untouched.
        detail = incoming.model_copy()
        _sanitize_image_units(detail)
        _sanitize_mcp_fields(detail)
        # Tags are caller-controlled text, so they are bounded here, before
        # the buffer holds the row: the details buffer's cap counts
        # rows, not what one row carries, and a failed flush re-queues
        # exactly what is in it — an oversized value would otherwise sit
        # in memory for as long as the database is unreachable.
        detail.attributes = _bounded_tags(detail.attributes)
        if detail.call_type == _MCP_TOOL_CALL_TYPE:
            # The plugin reports no operation; the call type is the
            # classification, and the rollup groups by it.
            detail.operation = OperationEnum.MCP_TOOL_CALL
        elif detail.operation is None:
            detail.operation = operation_from_path(
                detail.request_path, detail.request_method
            )
        # Backfill estimated tokens before the buffer sees the metric: the
        # flush aggregates what is buffered and would otherwise lose the
        # per-row byte/chunk context needed for estimation later on.
        _estimate_partial_usage(detail)
        prepared.append((detail, request_id))

    async with gateway_buffers_lock:
        buffer_duplicate_count = _buffer_reports_locked(prepared)
        _trim_details_buffer_locked()
        _maybe_warn_missing_route_id(missing_route_id_count, missing_route_id_sample)
        _maybe_warn_duplicate_reports(batch_duplicate_count, buffer_duplicate_count)


def _merge_rollup(rollup: ModelUsageMetrics, incoming: ModelUsageMetrics) -> None:
    """Add a report or another rollup from the same bucket in place."""
    rollup.input_token += incoming.input_token
    rollup.output_token += incoming.output_token
    rollup.total_token += incoming.total_token
    rollup.input_cached_token += incoming.input_cached_token
    rollup.request_count += incoming.request_count
    rollup.image_count = _saturating_add(rollup.image_count, incoming.image_count)
    rollup.image_pixel_count = _saturating_add(
        rollup.image_pixel_count, incoming.image_pixel_count
    )


def _rollups_from_details(
    details: List[ModelUsageMetrics],
) -> List[ModelUsageMetrics]:
    """Aggregate a drained batch of audit rows into its rollups.

    The details are the only source of truth: the rollup is derived here, at
    flush time, so a report can never be counted by one write and missed by
    the other. Each bucket is seeded with an independent copy of its first
    detail and merged in place; per-request tags are stripped because a
    rollup covers many requests.
    """
    rollups: Dict[str, ModelUsageMetrics] = {}
    for detail in details:
        key = _make_buffer_key(detail)
        rollup = rollups.get(key)
        if rollup is None:
            rollup = detail.model_copy()
            rollup.attributes = None
            rollups[key] = rollup
        else:
            _merge_rollup(rollup, detail)
    return list(rollups.values())


def _trim_details_buffer_locked() -> int:
    """Cap ``gateway_details_buffer`` to bound memory under persistent flush
    failure.

    The flush failure path restores pending details so transient errors
    don't lose the audit trail, but persistent failures (DB down, schema
    drift, constraint violation) would let the buffer grow unbounded as new
    ingest piles on. Eviction is a drop, not a spill: the audit row and its
    usage contribution go together, and its request id leaves the dedup
    window so a later retry can be accepted again. A retry that raced its own
    eviction in the same batch was dropped while the id was still registered,
    so that report is lost outright rather than counted twice -- the
    deliberate side of trading durability for a bounded buffer.

    Drop oldest entries past the cap and log once per interval so operators
    notice. Returns the number of rows dropped. Caller must hold
    ``gateway_buffers_lock``.
    """
    cap = envs.USAGE_DETAILS_BUFFER_MAX_SIZE
    if len(gateway_details_buffer) <= cap:
        return 0
    _compact_details_buffer_locked()
    overflow = len(gateway_details_buffer) - cap
    if overflow <= 0:
        return 0
    dropped = gateway_details_buffer[:overflow]
    del gateway_details_buffer[:overflow]
    for row in dropped:
        request_id = _dedup_request_id(row)
        if request_id is not None:
            del gateway_details_by_id[request_id]
    if (count := _DETAILS_OVERFLOW_THROTTLE.hit()) is not None:
        logger.warning(
            "gateway_details_buffer exceeded cap (%d) %d time(s) in the last "
            "~%ds; the latest overflow dropped %d oldest detail rows. Likely "
            "cause: persistent flush failure to model_usage_details.",
            cap,
            count,
            int(_DETAILS_OVERFLOW_THROTTLE.interval),
            overflow,
        )
    return overflow


def _maybe_warn_duplicate_reports(
    batch_duplicates: int, buffer_duplicates: int
) -> None:
    """Emit at most one warning per duplicate source per interval.

    A repeat inside one batch and a repeat of something already buffered are
    different signals — the first is a plugin sending the same report twice,
    the second a retry racing the flush — so each gets its own count and line.
    Suppressed counts accumulate and are reported with the next line. Caller
    must hold ``gateway_buffers_lock``.
    """
    if batch_duplicates > 0 and (
        count := _BATCH_DUPLICATE_REPORT_THROTTLE.hit(batch_duplicates)
    ):
        logger.warning(
            "Dropped %d gateway usage report(s) in the last ~%ds that "
            "repeated a request_id already seen in the same batch.",
            count,
            int(_BATCH_DUPLICATE_REPORT_THROTTLE.interval),
        )
    if buffer_duplicates > 0 and (
        count := _BUFFER_DUPLICATE_REPORT_THROTTLE.hit(buffer_duplicates)
    ):
        logger.warning(
            "Dropped %d gateway usage report(s) in the last ~%ds whose "
            "request_id was already buffered or being written.",
            count,
            int(_BUFFER_DUPLICATE_REPORT_THROTTLE.interval),
        )


def _maybe_warn_missing_route_id(
    batch_missing: int, sample: Optional[ModelUsageMetrics]
) -> None:
    """Emit at most one 'missing model_route_id' warning per interval.

    Accumulates the suppressed count across batches and flushes it the next
    time the interval has elapsed, so a regressed gateway shows up as one
    log line per minute with the running total rather than thousands of
    near-identical lines. Caller must hold ``gateway_buffers_lock``.
    """
    global _missing_route_id_last_warned_at, _missing_route_id_suppressed
    if batch_missing <= 0:
        return
    _missing_route_id_suppressed += batch_missing
    now = time.monotonic()
    if now - _missing_route_id_last_warned_at < _MISSING_ROUTE_ID_WARN_INTERVAL_SECONDS:
        return
    total = _missing_route_id_suppressed
    _missing_route_id_last_warned_at = now
    _missing_route_id_suppressed = 0
    if sample is not None:
        logger.warning(
            "Gateway metrics missing model_route_id (%d in the last ~%ds); "
            "rows land in the Untracked bucket. Sample: model=%s user_id=%s "
            "access_key=%s",
            total,
            int(_MISSING_ROUTE_ID_WARN_INTERVAL_SECONDS),
            sample.model,
            sample.user_id,
            sample.access_key,
        )
    else:
        logger.warning(
            "Gateway metrics missing model_route_id (%d in the last ~%ds); "
            "rows land in the Untracked bucket.",
            total,
            int(_MISSING_ROUTE_ID_WARN_INTERVAL_SECONDS),
        )


async def flush_gateway_metrics():
    async with gateway_buffers_lock:
        _compact_details_buffer_locked()
        pending_details = gateway_details_buffer.copy()
        gateway_details_buffer.clear()
        _writing_by_id.update(gateway_details_by_id)
        gateway_details_by_id.clear()

    if not pending_details:
        return

    try:
        # The rollup is derived from the drained audit rows, so the two writes
        # describe the same reports even when the buffer was trimmed in
        # between. Computed inside the try: a bad timestamp must re-buffer the
        # batch, not lose it after the buffer was cleared.
        pending_rollups = _rollups_from_details(pending_details)
        logger.debug(
            "usage ingest flush draining %d rollup + %d detail reports",
            len(pending_rollups),
            len(pending_details),
        )
        await store_usage_metrics(pending_rollups, pending_details)
    except BaseException as e:
        # The buffer was drained above, so whatever happens next has to put
        # the batch back or it is lost -- including a cancellation at shutdown,
        # which does not go through ``except Exception``.
        if isinstance(e, Exception):
            logger.error(f"Error flushing gateway metrics to DB: {e}")
        else:
            logger.warning(
                "Gateway metrics flush was interrupted; re-buffering %d detail "
                "reports.",
                len(pending_details),
            )
        async with gateway_buffers_lock:
            # Prepend the drained rows, except where the buffer already has
            # final usage for the same request.
            restored = []
            for row in pending_details:
                request_id = _dedup_request_id(row)
                if request_id is not None:
                    if _writing_by_id.get(request_id) is not row:
                        continue
                    del _writing_by_id[request_id]
                    if request_id in gateway_details_by_id:
                        continue
                    gateway_details_by_id[request_id] = row
                restored.append(row)
            gateway_details_buffer[:0] = restored
            _trim_details_buffer_locked()
        if not isinstance(e, Exception):
            raise
        return

    async with gateway_buffers_lock:
        for row in pending_details:
            request_id = _dedup_request_id(row)
            if request_id is not None and _writing_by_id.get(request_id) is row:
                del _writing_by_id[request_id]


GATEWAY_METRICS_SHUTDOWN_BUDGET_SECONDS = 2.5


async def flush_gateway_metrics_to_db(stop: Optional[asyncio.Event] = None):
    while True:
        if stop is None:
            await asyncio.sleep(FLUSH_INTERVAL_SECONDS)
        else:
            try:
                await asyncio.wait_for(stop.wait(), timeout=FLUSH_INTERVAL_SECONDS)
                return
            except asyncio.TimeoutError:
                pass
        try:
            await flush_gateway_metrics()
        except asyncio.CancelledError:
            raise
        except Exception:
            # Never let a flush error escape this loop -- an unhandled
            # exception propagates through the server's asyncio.gather and
            # crashes the whole process. Log and retry on the next tick.
            logger.exception("Error in gateway metrics flush loop")


async def drain_gateway_metrics_flusher(
    stop: Optional[asyncio.Event],
    flusher: Optional[asyncio.Task],
    budget_seconds: float = GATEWAY_METRICS_SHUTDOWN_BUDGET_SECONDS,
) -> None:
    """Stop the periodic flusher cleanly and run a bounded final flush.

    Waiting on ``stop`` rather than cancelling lets an in-flight DB write
    finish instead of aborting mid-commit, and the final flush persists any
    reports buffered since the last tick within the shared timeout budget.
    """
    if stop is not None:
        stop.set()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(budget_seconds, 0.0)
    if flusher is not None and not flusher.done():
        try:
            await asyncio.wait_for(
                asyncio.shield(flusher),
                timeout=max(deadline - loop.time(), 0.0),
            )
        except asyncio.TimeoutError:
            flusher.cancel()
            await asyncio.gather(flusher, return_exceptions=True)
            logger.error(
                "Gateway metrics flush did not finish within the shutdown "
                "budget; abandoning it."
            )
        except Exception:
            logger.exception("Gateway metrics flush loop failed on shutdown")

    remaining = deadline - loop.time()
    if remaining <= 0:
        logger.error("No shutdown budget left for the final gateway metrics flush.")
    else:
        try:
            await asyncio.wait_for(flush_gateway_metrics(), timeout=remaining)
        except asyncio.TimeoutError:
            logger.error(
                "Final gateway metrics flush did not finish within the "
                "shutdown budget; abandoning it."
            )
        except Exception:
            logger.exception("Error flushing gateway metrics on shutdown")

    async with gateway_buffers_lock:
        unflushed = len(gateway_details_buffer)
    if unflushed:
        logger.error(
            "Exiting with %d detail usage reports that could not be "
            "written to the database.",
            unflushed,
        )


# Named lock that serializes rollup writes across processes for the duration
# of one flush transaction.
_ROLLUP_LOCK_NAME = "gpustack.model_usage_rollup"
# Kept under the ingest service's shutdown budget so a contended lock at
# shutdown fails the flush (and re-buffers) before the supervisor's deadline.
_MYSQL_LOCK_WAIT_SECONDS = 2


class RollupLockContendedError(Exception):
    """The rollup lock exists but could not be taken in time."""


def _is_missing_function_error(exc: BaseException) -> bool:
    """Whether the database said it has no such function: SQLSTATE 42883 on
    PostgreSQL and openGauss, error 1305 on MySQL and OceanBase."""
    seen = []
    candidate = exc
    while candidate is not None and candidate not in seen:
        seen.append(candidate)
        if getattr(candidate, "sqlstate", None) == "42883":
            return True
        if getattr(candidate, "errno", None) == 1305:
            return True
        args = getattr(candidate, "args", None)
        if args and getattr(args[0], "errno", None) == 1305:
            return True
        candidate = getattr(candidate, "orig", None) or getattr(
            candidate, "__cause__", None
        )
    message = str(exc)
    return "does not exist" in message and "function" in message.lower()


async def acquire_mysql_rollup_lock(
    needs_rollups: bool,
) -> Optional[AsyncConnection]:
    """Take MySQL's named rollup lock on a dedicated connection.

    MySQL's ``GET_LOCK`` belongs to the connection, not the transaction, and
    the session returns its connection to the pool at commit, so a lock taken
    through the session would be released on a different connection and stay
    held. The flush session is instead bound to this connection, which also
    keeps a ``pool_size=1`` database from deadlocking between the lock and
    the session's first query.

    Returns:
        The connection holding the lock for the caller to bind the session
        to and release afterwards; None when no rollups are written or the
        database has no such function (logged, flush proceeds unlocked).

    Raises:
        RollupLockContendedError: The lock was contended for too long.
        Exception: Any other database error. Contention, timeouts and lost
            connections must fail the flush so it is retried, never be
            downgraded to an unlocked write.
    """
    if not needs_rollups or db.engine is None or db.engine.dialect.name != "mysql":
        return None
    lock_connection = await db.engine.connect()
    acquired = False
    try:
        result = await lock_connection.execute(
            text("SELECT GET_LOCK(:name, :wait)"),
            {"name": _ROLLUP_LOCK_NAME, "wait": _MYSQL_LOCK_WAIT_SECONDS},
        )
        acquired = result.scalar() == 1
        if not acquired:
            raise RollupLockContendedError(
                "timed out waiting for the rollup write lock"
            )
        # GET_LOCK left a transaction open on this connection. A session bound
        # to a connection inside a transaction does not own that transaction
        # and its commit would leave the writes uncommitted, so end it here;
        # the named lock survives the commit.
        await lock_connection.commit()
        return lock_connection
    except BaseException as e:
        # A connection that holds the named lock must never go back to the
        # pool, and a cancellation must not leak it: the lock ends with it.
        if acquired:
            await lock_connection.invalidate()
        await lock_connection.close()
        if isinstance(e, Exception) and _is_missing_function_error(e):
            logger.warning(
                "Could not take the rollup write lock on mysql (%s: %s); "
                "flushing without it.",
                type(e).__name__,
                e,
            )
            return None
        raise


async def acquire_session_rollup_lock(session: AsyncSession) -> None:
    """Take the transaction-scoped rollup lock, where the database has one.

    PostgreSQL and openGauss hold ``pg_advisory_xact_lock`` until the
    transaction ends. The other databases have no transaction-scoped named
    lock and are unprotected here; MySQL's is taken separately on its own
    connection by :func:`acquire_mysql_rollup_lock`.

    Only a database without the function falls back to an unlocked flush. A
    lock timeout or a lost connection propagates, so the flush is retried.
    """
    dialect = None
    try:
        dialect = session.get_bind().dialect.name
        if dialect != "postgresql":
            return
        await session.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:name))"),
            {"name": _ROLLUP_LOCK_NAME},
        )
    except Exception as e:
        if not _is_missing_function_error(e):
            raise
        # The rejected statement aborted the transaction, so it is rolled
        # back before the flush continues without the lock.
        await session.rollback()
        logger.warning(
            "Could not take the rollup write lock on %s (%s: %s); flushing "
            "without it.",
            dialect,
            type(e).__name__,
            e,
        )


async def release_rollup_lock(lock_connection: Optional[AsyncConnection]) -> None:
    """Release the MySQL named lock and retire its connection."""
    if lock_connection is None:
        return
    returned = False
    try:
        result = await lock_connection.execute(
            text("SELECT RELEASE_LOCK(:name)"), {"name": _ROLLUP_LOCK_NAME}
        )
        if result.scalar() == 1:
            # Released cleanly: end the statement's transaction and give the
            # connection back to the pool rather than paying for a new one
            # every flush.
            await lock_connection.commit()
            await lock_connection.close()
            returned = True
    except Exception:
        logger.debug("Failed to release the rollup write lock", exc_info=True)
    finally:
        # The lock is still held or unknown -- or a cancellation landed in
        # the middle, which does not go through ``except Exception``: closing
        # ends the lock, and the connection never returns to the pool
        # holding it.
        if not returned:
            await lock_connection.invalidate()
            await lock_connection.close()


def _flush_session(rollup_lock: Optional[AsyncConnection]):
    """Open the flush session, on the MySQL lock connection when there is one."""
    if rollup_lock is None:
        return async_session()
    return async_session(bind=rollup_lock)


async def create_or_update_model_usage(
    session: AsyncSession, metric: ModelUsage, auto_commit: bool = True
):
    # The rollup row is read, incremented and written back. More than one
    # process flushes into it -- the API server and the usage-ingest service
    # each hold their own buffer -- so the read takes the row lock for the
    # transaction; without it two flushes into the same cell lose one side's
    # counts.
    current_usage = await ModelUsage.one_by_fields(
        session=session,
        for_update=True,
        fields={
            "model_id": metric.model_id,
            "user_id": metric.user_id,
            "provider_id": metric.provider_id,
            "provider_name": metric.provider_name,
            "provider_type": metric.provider_type,
            "model_name": metric.model_name,
            "model_route_id": metric.model_route_id,
            "access_key": metric.access_key,
            "operation": metric.operation,
            "call_type": metric.call_type,
            "mcp_server_id": metric.mcp_server_id,
            "tool_name": metric.tool_name,
            "consumer_principal_id": metric.consumer_principal_id,
            "cluster_id": metric.cluster_id,
            "date": metric.date,
        },
    )
    if current_usage is None:
        await metric.save(session=session, auto_commit=auto_commit)
    else:
        current_usage.prompt_token_count += metric.prompt_token_count
        current_usage.completion_token_count += metric.completion_token_count
        current_usage.prompt_cached_token_count += metric.prompt_cached_token_count
        current_usage.request_count += metric.request_count
        current_usage.image_count = _saturating_add(
            current_usage.image_count, metric.image_count
        )
        current_usage.image_pixel_count = _saturating_add(
            current_usage.image_pixel_count, metric.image_pixel_count
        )
        # Refresh route name snapshot to the latest non-NULL value so that
        # a mid-day rename converges to one consistent label per (route_id,
        # date) cell. A NULL incoming name means the route was deleted
        # between dispatch and flush — keep the existing snapshot rather
        # than wiping a still-meaningful audit label.
        if metric.model_route_name is not None:
            current_usage.model_route_name = metric.model_route_name
        await current_usage.save(session=session, auto_commit=auto_commit)


def _validate_usage_metric(
    metric: ModelUsageMetrics,
    models: Dict[int, Model],
    providers: Dict[int, ModelProvider],
    user_ids: Set[int],
    route_name_by_id: Dict[int, str],
    route_base_model_id_by_id: Dict[int, int],
) -> bool:
    if metric.call_type == _MCP_TOOL_CALL_TYPE:
        # An MCP report has no model or provider to bind to; its server and
        # tool are audit dimensions, not entities the row has to resolve. The
        # user still does: the row attributes the call to them.
        if metric.user_id is not None and metric.user_id not in user_ids:
            logger.debug(f"User ID {metric.user_id} not found in database.")
            return False
        return True
    if metric.model_id is None and metric.provider_id is None:
        logger.debug(
            f"Both model_id and provider_id are None for metric: {metric}, skipping."
        )
        return False
    if metric.model_id is not None:
        model = models.get(metric.model_id)
        if not model:
            logger.debug(f"Model ID {metric.model_id} not found in database.")
            return False
        if model.name != metric.model:
            # LoRA requests carry the LoRA route name (e.g. "base:adapter") in
            # `metric.model` since LoRA entries are expanded into ModelRoute
            # names by `lora_route_name_for` and there is no standalone Model
            # row. Accept the mismatch when model_route_id binds to a route
            # whose name == metric.model and whose created_model_id == base.
            route_id = metric.model_route_id
            if (
                route_id is None
                or route_name_by_id.get(route_id) != metric.model
                or route_base_model_id_by_id.get(route_id) != metric.model_id
            ):
                logger.debug(
                    f"Dropping usage metric: model={metric.model!r} does not "
                    f"match base model name {model.name!r} "
                    f"(model_id={metric.model_id}) and no matching LoRA route "
                    f"is bound (model_route_id={route_id})."
                )
                return False
    if metric.provider_id is not None:
        provider = providers.get(metric.provider_id)
        if not provider:
            logger.debug(f"Provider ID {metric.provider_id} not found in database.")
            return False
        if metric.model not in {m.name for m in provider.models}:
            logger.debug(
                f"Model name {metric.model} not found for provider ID "
                f"{metric.provider_id} in database."
            )
            return False
    if metric.user_id is not None and metric.user_id not in user_ids:
        logger.debug(f"User ID {metric.user_id} not found in database.")
        return False
    return True


def _build_metric_snapshot(
    metric: ModelUsageMetrics,
    model_by_id: Dict[int, Model],
    provider_by_id: Dict[int, ModelProvider],
    user_by_id: Dict[int, Principal],
    api_key_by_access_key: Dict[str, ApiKey],
    cluster_names_by_id: Dict[int, str],
    route_name_by_id: Dict[int, str],
    route_owner_by_id: Dict[int, int],
    mcp_server_by_id: Optional[Dict[int, McpServer]] = None,
) -> dict:
    user = user_by_id.get(metric.user_id)
    api_key = api_key_by_access_key.get(metric.access_key)
    model = model_by_id.get(metric.model_id)
    provider = provider_by_id.get(metric.provider_id)
    # Route name is resolved from the live table; falls back to None when
    # the route was deleted between dispatch and flush. The id is always
    # preserved verbatim so audit/breakdown can still attribute the row.
    model_route_id = metric.model_route_id
    model_route_name = (
        route_name_by_id.get(model_route_id) if model_route_id is not None else None
    )
    if model is None:
        # An MCP report names a server and a tool, not a model. The server
        # row is resolved when it still exists so the row carries its display
        # name and owning Org; a deleted server leaves the reported slug and
        # no owner, the same way a deleted model leaves its name and id.
        mcp_server = (
            mcp_server_by_id.get(metric.mcp_server_id)
            if mcp_server_by_id is not None and metric.mcp_server_id is not None
            else None
        )
        snapshot = {
            "model_id": metric.model_id,
            "model_name": getattr(mcp_server, "name", None) or metric.model,
            "cluster_name": None,
        }
        if mcp_server is not None:
            snapshot["owner_principal_id"] = getattr(
                mcp_server, "owner_principal_id", None
            )
        if provider is not None:
            provider_type = getattr(getattr(provider, "config", None), "type", None)
            if provider_type is not None and hasattr(provider_type, "value"):
                provider_type = provider_type.value
            snapshot.update(
                {
                    "provider_id": provider.id,
                    "provider_name": provider.name,
                    "provider_type": provider_type,
                    # MaaS provider targets have no local Model row, so the
                    # tenant scope can't be sourced from model.owner_principal_id.
                    # The provider always belongs to one Org (non-NULL owner),
                    # so it is the authoritative owner for this usage row —
                    # mirroring the model-path's model.owner_principal_id.
                    "owner_principal_id": getattr(provider, "owner_principal_id", None),
                }
            )
        if user is not None:
            snapshot.update(
                {
                    "user_id": user.id,
                    "user_name": user.name,
                }
            )
        if api_key is not None:
            snapshot.update(
                {
                    "api_key_id": api_key.id,
                    "api_key_name": api_key.name,
                    "access_key": api_key.access_key,
                    "api_key_is_custom": api_key.is_custom,
                }
            )
            # A key with a non-NULL owner pins the consumer to that tenant
            # (an Org, or a user's own personal principal). An admin
            # "All"-mode key carries ``owner_principal_id = NULL``; leaving
            # the field unset lets the no-Org fallback below attribute the
            # usage to the caller's personal domain instead of writing a
            # NULL row.
            if api_key.owner_principal_id is not None:
                snapshot["consumer_principal_id"] = api_key.owner_principal_id
        if model_route_id is not None:
            snapshot["model_route_id"] = model_route_id
            snapshot["model_route_name"] = model_route_name
        # ``owner_principal_id`` is the tenant scope of the *consumed
        # resource*, not of the caller — the caller's principal is captured
        # separately as ``consumer_principal_id`` (from api_key.owner above).
        # So the fallback must NOT reuse api_key.owner here: that conflates
        # consumer with owner and only coincides under the same-Org rule.
        #
        # When the model was deleted before flush (provider also absent),
        # source the owner from the route, which has a non-NULL owner and
        # outlives the model. A provider-sourced owner (set above for MaaS
        # provider targets) is authoritative and must not be overwritten.
        if snapshot.get("owner_principal_id") is None and model_route_id is not None:
            route_owner = route_owner_by_id.get(model_route_id)
            if route_owner is not None:
                snapshot["owner_principal_id"] = route_owner
    else:
        snapshot = build_model_usage_snapshot(
            model,
            cluster_name=cluster_names_by_id.get(model.cluster_id),
            user=user,
            api_key=api_key,
            provider=provider,
            model_route_id=model_route_id,
            model_route_name=model_route_name,
        )
    snapshot.setdefault("user_id", metric.user_id)
    snapshot.setdefault("provider_id", metric.provider_id)
    snapshot.setdefault("provider_name", metric.provider_name)
    snapshot.setdefault("provider_type", metric.provider_type)
    snapshot.setdefault("access_key", metric.access_key)
    snapshot.setdefault("api_key_is_custom", None)
    # For cookie-authed traffic (no api_key) the gateway plugin provides the
    # active tenant via the wire-format ``organization_id`` header — parse it
    # back to int so the row carries its Org scope.
    #
    # The raw header is client-controlled, so it must be validated before it
    # becomes an attribution: a spoofed / stale id would silently mis-attribute
    # usage to the wrong (or a non-existent) principal. This branch is therefore
    # gated on ``api_key is None`` — only the direct (cookie) path validates the
    # header against ``get_tenant_context`` before stamping the metric (see
    # ``_resolve_direct_consumer_org`` in ``api/middlewares.py``). The gateway /
    # api_key path never trusts the raw header: a NULL-owner key leaves
    # ``consumer_principal_id`` unset (above) and falls through to the
    # personal-domain fallback below rather than the unvalidated header.
    if (
        "consumer_principal_id" not in snapshot
        and api_key is None
        and metric.organization_id
    ):
        try:
            snapshot["consumer_principal_id"] = int(metric.organization_id)
        except (TypeError, ValueError):
            pass
    # Fallback for no-Org traffic — attribute the usage to the caller's
    # personal domain (their own USER-principal). This is the same rule for
    # everyone, admin included: there is no active Org to bill, so consumption
    # is personal. It covers
    #   * OSS regular users (never in an Org; the OSS UI omits the header),
    #   * cookie-authed Playground traffic with no Org header,
    #   * admin / "All"-scope callers whose api_key has a NULL owner (the
    #     api_key branch above intentionally leaves the field unset for them).
    # Recording to the personal domain keeps NULL off new rows and mirrors the
    # read side's self-scope filter (``consumer_principal_id == user.id OR IS
    # NULL``) so the caller sees their own usage. Enterprise Org traffic is
    # unaffected — either ``organization_id`` or the api_key owner is set, so
    # this branch never runs. SYSTEM callers (worker-proxied inference) are
    # left unattributed.
    if (
        "consumer_principal_id" not in snapshot
        and user is not None
        and user.kind == PrincipalType.USER
    ):
        snapshot["consumer_principal_id"] = user.id
    return snapshot


async def _resolve_consumer_info_by_id(
    session, api_keys, all_metrics, users
) -> Dict[int, tuple]:
    """``consumer_principal_id → (name, kind)`` for every consumer referenced by
    the batch.

    The consumer is the API-key owner Org, a personal USER-principal, or the
    cookie-auth ``X-Organization-Id`` header. Snapshotting the display name +
    kind onto ``ModelUsage`` lets the Organization breakdown keep the real name
    after a hard-delete and tag personal (USER) rows — parity with the other
    ``*_name`` denorms. ``name`` (slug) is used, NOT display_name, so the token
    and resource tabs stay consistent.
    """
    consumer_ids: set = {
        k.owner_principal_id for k in api_keys if k.owner_principal_id is not None
    }
    # ``organization_id`` comes from the ``X-Organization-Id`` wire header, so it
    # may be a non-numeric / empty string — coerce defensively (mirrors the
    # guarded parse in _build_metric_snapshot) rather than crashing the batch.
    for m in all_metrics:
        org = getattr(m, "organization_id", None)
        if not org:
            continue
        try:
            consumer_ids.add(int(org))
        except (TypeError, ValueError):
            continue
    consumer_ids |= {u.id for u in users}
    if not consumer_ids:
        return {}
    consumer_principals = await Principal.all_by_fields(
        session=session,
        fields={},
        extra_conditions=[Principal.id.in_(consumer_ids)],
    )
    return {
        p.id: (p.name, p.kind.value if hasattr(p.kind, "value") else p.kind)
        for p in consumer_principals
    }


async def _load_mcp_servers(
    session: AsyncSession, server_ids: Set[int]
) -> Dict[int, McpServer]:
    """The MCP server rows a batch names, for the name and owner snapshots."""
    if not server_ids:
        return {}
    servers = await McpServer.all_by_fields(
        session=session,
        fields={},
        extra_conditions=[
            McpServer.id.in_(server_ids),
            McpServer.deleted_at.is_(None),
        ],
    )
    return {server.id: server for server in servers}


async def store_usage_metrics(
    metrics: List[ModelUsageMetrics],
    detail_metrics: Optional[List[ModelUsageMetrics]] = None,
):
    detail_metrics = list(detail_metrics or [])
    if not metrics and not detail_metrics:
        return

    all_metrics = list(metrics) + detail_metrics
    dedup_model_names = {m.model for m in all_metrics}
    dedup_model_ids = {m.model_id for m in all_metrics if m.model_id is not None}
    dedup_user_ids = {m.user_id for m in all_metrics if m.user_id is not None}
    dedup_access_keys = {m.access_key for m in all_metrics if m.access_key is not None}
    dedup_provider_ids = {
        m.provider_id for m in all_metrics if m.provider_id is not None
    }
    dedup_route_ids = {
        m.model_route_id for m in all_metrics if m.model_route_id is not None
    }
    dedup_mcp_server_ids = {
        m.mcp_server_id for m in all_metrics if m.mcp_server_id is not None
    }
    # MySQL's named lock lives on the connection the session is bound to, so
    # it is taken before the session exists. A contended lock raises here,
    # before anything is written, and the caller re-buffers the batch.
    rollup_lock = await acquire_mysql_rollup_lock(bool(metrics))
    try:
        async with _flush_session(rollup_lock) as session:
            if metrics:
                await acquire_session_rollup_lock(session)
            try:
                # Load models by name OR id. LoRA requests carry the LoRA route
                # name in `metric.model` (no Model row by that name), so the base
                # model can only be reached via `metric.model_id`.
                model_conditions = []
                if dedup_model_names:
                    model_conditions.append(Model.name.in_(dedup_model_names))
                if dedup_model_ids:
                    model_conditions.append(Model.id.in_(dedup_model_ids))
                models = await Model.all_by_fields(
                    session=session,
                    fields={},
                    extra_conditions=(
                        [or_(*model_conditions)] if model_conditions else []
                    ),
                )
                providers = await ModelProvider.all_by_fields(
                    session=session,
                    fields={},
                    extra_conditions=(
                        [ModelProvider.id.in_(dedup_provider_ids)]
                        if dedup_provider_ids
                        else []
                    ),
                )
                # Generic principal lookup — the caller of a model_usage
                # record can be a USER (human via login + API key) or a
                # SYSTEM principal (worker proxying inference). No kind
                # filter, no User-shape implication.
                users = await Principal.all_by_fields(
                    session=session,
                    fields={},
                    extra_conditions=[Principal.id.in_(dedup_user_ids)],
                )
                api_keys = await ApiKey.all_by_fields(
                    session=session,
                    fields={},
                    extra_conditions=(
                        [ApiKey.access_key.in_(dedup_access_keys)]
                        if dedup_access_keys
                        else []
                    ),
                )
                route_name_by_id: Dict[int, str] = {}
                route_base_model_id_by_id: Dict[int, int] = {}
                route_owner_by_id: Dict[int, int] = {}
                if dedup_route_ids:
                    routes = await ModelRoute.all_by_fields(
                        session=session,
                        fields={},
                        extra_conditions=[ModelRoute.id.in_(dedup_route_ids)],
                    )
                    route_name_by_id = {r.id: r.name for r in routes}
                    route_base_model_id_by_id = {
                        r.id: r.created_model_id
                        for r in routes
                        if r.created_model_id is not None
                    }
                    route_owner_by_id = {
                        r.id: r.owner_principal_id
                        for r in routes
                        if r.owner_principal_id is not None
                    }
                mcp_server_by_id = await _load_mcp_servers(
                    session, dedup_mcp_server_ids
                )
                mcp_owner_names = await _mcp_owner_names(session, mcp_server_by_id)
                _namespace_mcp_tool_names(
                    all_metrics, mcp_server_by_id, mcp_owner_names
                )
                validated_user_ids = {u.id for u in users}
                user_by_id = {u.id: u for u in users}
                api_key_by_access_key = {k.access_key: k for k in api_keys}
                model_by_id = {m.id: m for m in models}
                cluster_ids = {m.cluster_id for m in models if m.cluster_id is not None}
                clusters = await Cluster.all_by_fields(
                    session=session,
                    fields={},
                    extra_conditions=(
                        [Cluster.id.in_(cluster_ids)] if cluster_ids else []
                    ),
                )
                cluster_names_by_id = {c.id: c.name for c in clusters}
                provider_by_id = {p.id: p for p in providers}

                consumer_info_by_id = await _resolve_consumer_info_by_id(
                    session, api_keys, all_metrics, users
                )

                rollup_dropped = 0
                for metric in metrics:
                    if not _validate_usage_metric(
                        metric,
                        model_by_id,
                        provider_by_id,
                        validated_user_ids,
                        route_name_by_id,
                        route_base_model_id_by_id,
                    ):
                        rollup_dropped += 1
                        logger.info(
                            "usage ingest dropped rollup metric: request_id=%s "
                            "upstream_response_id=%s model=%s model_id=%s "
                            "provider_id=%s user_id=%s model_route_id=%s",
                            metric.request_id,
                            metric.upstream_response_id,
                            metric.model,
                            metric.model_id,
                            metric.provider_id,
                            metric.user_id,
                            metric.model_route_id,
                        )
                        continue
                    snapshot = _build_metric_snapshot(
                        metric,
                        model_by_id,
                        provider_by_id,
                        user_by_id,
                        api_key_by_access_key,
                        cluster_names_by_id,
                        route_name_by_id,
                        route_owner_by_id,
                        mcp_server_by_id,
                    )
                    prompt_tokens, completion_tokens = _resolve_usage_tokens(
                        metric, model_by_id.get(metric.model_id)
                    )
                    metric_date, _ = _resolve_metric_datetime(metric)
                    # Capture consumer display attributes alongside the stable
                    # principal ID for historical organization labels.
                    consumer_id = snapshot.get("consumer_principal_id")
                    consumer_info = (
                        consumer_info_by_id.get(consumer_id)
                        if consumer_id is not None
                        else None
                    )
                    model_usage = ModelUsage(
                        date=metric_date,
                        cluster_id=(
                            metric.cluster_id
                            if metric.cluster_id is not None
                            else getattr(
                                model_by_id.get(metric.model_id), "cluster_id", None
                            )
                        ),
                        prompt_token_count=prompt_tokens,
                        completion_token_count=completion_tokens,
                        prompt_cached_token_count=metric.input_cached_token,
                        request_count=metric.request_count,
                        image_count=metric.image_count,
                        image_pixel_count=metric.image_pixel_count,
                        operation=metric.operation,
                        call_type=metric.call_type,
                        mcp_server_id=metric.mcp_server_id,
                        tool_name=metric.tool_name,
                        consumer_name=consumer_info[0] if consumer_info else None,
                        consumer_principal_kind=(
                            consumer_info[1] if consumer_info else None
                        ),
                        **snapshot,
                    )
                    await create_or_update_model_usage(
                        session, model_usage, auto_commit=False
                    )

                detail_rows: List[dict] = []
                detail_dropped = 0
                for metric in detail_metrics:
                    if not _validate_usage_metric(
                        metric,
                        model_by_id,
                        provider_by_id,
                        validated_user_ids,
                        route_name_by_id,
                        route_base_model_id_by_id,
                    ):
                        detail_dropped += 1
                        logger.info(
                            "usage ingest dropped detail metric: request_id=%s "
                            "upstream_response_id=%s model=%s model_id=%s "
                            "provider_id=%s user_id=%s model_route_id=%s",
                            metric.request_id,
                            metric.upstream_response_id,
                            metric.model,
                            metric.model_id,
                            metric.provider_id,
                            metric.user_id,
                            metric.model_route_id,
                        )
                        continue
                    snapshot = _build_metric_snapshot(
                        metric,
                        model_by_id,
                        provider_by_id,
                        user_by_id,
                        api_key_by_access_key,
                        cluster_names_by_id,
                        route_name_by_id,
                        route_owner_by_id,
                        mcp_server_by_id,
                    )
                    prompt_tokens, completion_tokens = _resolve_usage_tokens(
                        metric, model_by_id.get(metric.model_id)
                    )
                    # Prefer the request-time cluster snapshot, which survives model
                    # deletion; fall back to the live model only when the
                    # ingest source didn't carry one (older gateway clients).
                    cluster_id = metric.cluster_id
                    if cluster_id is None:
                        cluster_id = getattr(
                            model_by_id.get(metric.model_id), "cluster_id", None
                        )
                    metric_date, metric_dt = _resolve_metric_datetime(metric)
                    started_dt = _unixmilli_to_naive_utc(metric.started_at)
                    completed_dt = _unixmilli_to_naive_utc(metric.completed_at)
                    consumer_info = consumer_info_by_id.get(
                        snapshot.get("consumer_principal_id"), (None, None)
                    )
                    row = dict.fromkeys(_DETAIL_NULLABLE_COLUMNS)
                    row.update(snapshot)
                    row.update(
                        {
                            "date": metric_date,
                            "consumer_name": consumer_info[0],
                            "consumer_principal_kind": consumer_info[1],
                            "cluster_id": cluster_id,
                            "request_count": metric.request_count,
                            "prompt_token_count": prompt_tokens,
                            "completion_token_count": completion_tokens,
                            "prompt_cached_token_count": metric.input_cached_token,
                            "image_count": metric.image_count,
                            "image_pixel_count": metric.image_pixel_count,
                            # Persist the completion flag so downstream billing
                            # can tell authoritative token counts from estimated
                            # ones, and gate per-request charges (image/tts/stt)
                            # on actual completion.
                            "completed": metric.completed,
                            "status_code": _resolve_status_code(metric),
                            "operation": metric.operation,
                            # The MCP dimensions; every one stays at its
                            # model-row value when the report was a model call.
                            "call_type": metric.call_type,
                            "mcp_server_id": metric.mcp_server_id,
                            "tool_name": _bounded_reported_id(
                                metric.tool_name, "tool_name", warn=False
                            ),
                            "mcp_session_id": _bounded_reported_id(
                                metric.mcp_session_id, "mcp_session_id", warn=False
                            ),
                            "input_bytes": metric.input_bytes,
                            "output_bytes": metric.output_bytes,
                            "mcp_error": metric.mcp_error,
                            # Proxy-reported wall-clock — preserved as NULL when
                            # the report didn't carry it, so reconciliation jobs
                            # can tell estimated rows apart from authoritative
                            # ones.
                            "started_at": started_dt,
                            "completed_at": completed_dt,
                            # Per-request locating data, on the audit row only:
                            # a daily rollup covers many requests, so neither id
                            # nor a single TTFT would mean anything there. The
                            # server has nothing to add to a reported value or to
                            # check it against, so the only handling is the range
                            # bounds below.
                            "ttft_ms": _bounded_ttft_ms(metric.ttft_ms),
                            "request_id": _bounded_reported_id(
                                metric.request_id, "request_id"
                            ),
                            "upstream_response_id": _bounded_reported_id(
                                metric.upstream_response_id, "upstream_response_id"
                            ),
                            "request_path": _bounded_reported_id(
                                metric.request_path, "request_path"
                            ),
                            "request_method": _bounded_request_method(
                                metric.request_method
                            ),
                            "tags": _bounded_tags(metric.attributes),
                            # Audit timestamps still pinned to the request's
                            # wall-clock so the row's lifecycle stamps don't
                            # drift by the flush interval.
                            "created_at": metric_dt,
                            "updated_at": metric_dt,
                        }
                    )
                    detail_rows.append(row)

                for i in range(0, len(detail_rows), _DETAIL_INSERT_BATCH_SIZE):
                    await session.exec(
                        insert(ModelUsageDetails.__table__),
                        params=detail_rows[i : i + _DETAIL_INSERT_BATCH_SIZE],
                    )

                await session.commit()
                # A flush runs on a fixed interval for the life of the process,
                # so an all-clean tally is DEBUG. What an operator wants at
                # INFO is a report that was not written, and that is what the
                # per-row drop lines above already say -- this line only adds
                # the counts of what did land alongside them.
                log_tally = (
                    logger.info if rollup_dropped or detail_dropped else logger.debug
                )
                log_tally(
                    "usage ingest flush stored: rollup %d/%d written (%d dropped), "
                    "detail %d/%d written (%d dropped)",
                    len(metrics) - rollup_dropped,
                    len(metrics),
                    rollup_dropped,
                    len(detail_rows),
                    len(detail_metrics),
                    detail_dropped,
                )
            except Exception as e:
                logger.exception(f"Error storing gateway metrics: {e}")
                await session.rollback()
                # Propagate so flush_gateway_metrics can re-buffer the pending
                # records — without this, a transactional rollback silently
                # drops a flush window's worth of audit rows.
                raise
    finally:
        await release_rollup_lock(rollup_lock)
