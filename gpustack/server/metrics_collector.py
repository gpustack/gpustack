import asyncio
import logging
import time
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from pydantic import BaseModel, field_validator, model_validator
from sqlalchemy import and_, delete, insert, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlmodel import or_
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.server import db
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.deleted_api_keys import DeletedApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget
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
from gpustack.schemas.videos import (
    VIDEO_DIMENSION_MAX,
    VIDEO_JOB_EVENT_COMPLETED,
    VIDEO_JOB_EVENT_CREATED,
    VIDEO_JOB_EVENT_DELIVERED,
    VIDEO_JOB_STATUS_CANCELLED,
    VIDEO_JOB_STATUS_DELIVERED,
    VIDEO_JOB_STATUS_EXPIRED,
    VIDEO_JOB_STATUS_FAILED,
    VIDEO_JOB_STATUS_METERED,
    VIDEO_JOB_STATUS_PENDING,
    VIDEO_REQUESTED_COUNT_MAX,
    VideoUsageJob,
    bounded_video_job_key,
)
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
VIDEO_JOB_CLEANUP_INTERVAL_SECONDS = 3600.0
VIDEO_JOB_RETENTION_DAYS = 7
_video_job_last_cleanup_at: float = 0.0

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
# One write at a time, so that the last one of a process can wait for the one that
# is running instead of cutting it off.
_flush_lock = asyncio.Lock()
_reports_closed = False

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
    # Generic physical-unit media fields, disambiguated by ``operation``:
    # - ``image_generation``: ``media_count`` (images), ``media_pixels`` (pixels)
    # - ``video_generation``: ``media_count`` (clips), ``output_duration_ms``
    #   (total ms or None when unknown), ``media_width`` / ``media_height``
    # - ``audio_speech``: ``input_characters`` (TTS Unicode characters)
    # - ``audio_transcription``: ``input_duration_ms`` (STT ms or None when unknown)
    # A reporter that does not send them (older gateway plugins) yields 0 / None.
    media_count: int = 0
    media_pixels: int = 0
    output_duration_ms: Optional[int] = None
    input_duration_ms: Optional[int] = None
    input_characters: int = 0
    media_width: Optional[int] = None
    media_height: Optional[int] = None
    # Rollup-only counter populated by ``_rollups_from_details`` for successful
    # media requests whose duration could not be measured (``duration_ms IS NULL``).
    unknown_duration_requests: int = 0
    # Async video job coordination (``POST /v1/videos`` creation, supplementary
    # ``completed`` signals from completed ``GET /v1/videos/{id}`` responses,
    # and ``delivered`` markers from full non-preview
    # ``GET /v1/videos/{id}/content`` downloads). Non-success terminal
    # transitions (``failed`` / ``cancelled`` / ``expired``) remain owned
    # exclusively by ``VideoUsageReconciler``; legacy plugin ``failed`` /
    # ``cancelled`` literals remain accepted at schema validation so rolling
    # upgrades never HTTP 422.
    video_job_id: Optional[str] = None
    video_origin_job_id: Optional[str] = None
    video_job_event: Optional[
        Literal["created", "completed", "delivered", "failed", "cancelled"]
    ] = None
    model_instance_id: Optional[int] = None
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
    # The key's row id as resolved at request time, beside ``access_key``.
    # Flush reads the key by these two together: an ``access_key`` can be
    # shared by a deleted key's tombstone and its recreated replacement, and
    # the id says which one the request used. ``None`` on a report from a
    # plugin that does not send it yet, and on cookie traffic, where there is
    # no key at all.
    api_key_id: Optional[int] = None
    access_key: Optional[str] = None
    # Inference operation type (chat_completion / embedding / rerank / ...).
    # None when the gateway report doesn't carry it; middleware-fed metrics
    # always populate it so per-operation rollups survive unification.
    operation: Optional[OperationEnum] = None
    # Tenant identifier sourced from the gateway's X-Organization-Id header
    # (configurable via the token-usage plugin's ``organizationIDHeader``).
    organization_id: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_image_field_aliases(cls, data: Any) -> Any:
        """Accept ``image_count`` / ``image_pixel_count`` from older plugins (e.g. 0.7.0).

        When the generic ``media_count`` / ``media_pixels`` fields are absent,
        map legacy image field names transparently so rolling upgrades and pinned
        gateway plugins continue metering images without regression.
        """
        if not isinstance(data, Mapping):
            return data
        has_legacy_count = data.get("image_count") is not None
        has_legacy_pixels = data.get("image_pixel_count") is not None
        if not has_legacy_count and not has_legacy_pixels:
            return data
        normalized = dict(data)
        if has_legacy_count and normalized.get("media_count") is None:
            normalized["media_count"] = normalized["image_count"]
        if has_legacy_pixels and normalized.get("media_pixels") is None:
            normalized["media_pixels"] = normalized["image_pixel_count"]
        return normalized

    @model_validator(mode="after")
    def _completed_requires_success(self):
        # A non-2xx response is a finished failure regardless of how an
        # individual gateway plugin classified it. Enforce the invariant here
        # at the ingest boundary so every operation's audit row agrees.
        if self.status_code is not None and not (200 <= self.status_code < 300):
            self.completed = False
        return self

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


def _rollup_tz() -> tzinfo:
    return _ROLLUP_TZ if _ROLLUP_TZ is not None else resolve_rollup_tz()


def _resolve_metric_datetime(
    metric: ModelUsageMetrics, tz: Optional[tzinfo] = None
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

    Pass ``tz`` when resolving many metrics: finding the rollup timezone can
    read the file system.
    """
    dt = (
        _unixmilli_to_naive_utc(metric.completed_at)
        or _unixmilli_to_naive_utc(metric.started_at)
        or datetime.now(timezone.utc).replace(tzinfo=None)
    )
    bucket_date = dt.replace(tzinfo=timezone.utc).astimezone(tz or _rollup_tz()).date()
    return bucket_date, dt


def _make_buffer_key(metric: ModelUsageMetrics, tz: Optional[tzinfo] = None) -> str:
    # Include the completion-anchored date so streams that cross midnight
    # accumulate into the correct billing-period rollup instead of being
    # merged with the next day's traffic. ``organization_id`` is included
    # to match the DB upsert key in ``_add_to_daily_rows`` —
    # otherwise the same user calling from different Org contexts within
    # one flush window would merge in memory but split on write, losing
    # tokens.
    metric_date, _ = _resolve_metric_datetime(metric, tz)
    operation = metric.operation.value if metric.operation else ""
    return ".".join(
        str(part or "")
        for part in [
            metric.model_id,
            metric.provider_id,
            metric.model,
            metric.user_id,
            metric.access_key,
            metric.api_key_id,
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


def _bounded_media_dimension(value: Optional[int]) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if 0 < value <= VIDEO_DIMENSION_MAX:
        return value
    return None


def _sanitize_media_units(metric: ModelUsageMetrics) -> None:
    """Bound reporter-supplied generic media quantities and dimensions in place.

    Runs before the metric reaches either buffer, so a malformed report can
    neither cancel valid usage it is rolled up with (a negative value) nor
    fail the flush batch (a value the BIGINT columns cannot hold). Non-positive
    durations normalize to ``None`` (unknown) so unmeasured responses are never
    conflated with a measured 0-second duration.
    """
    metric.media_count = min(max(metric.media_count, 0), USAGE_QUANTITY_MAX)
    metric.media_pixels = min(max(metric.media_pixels, 0), USAGE_QUANTITY_MAX)
    metric.input_characters = min(max(metric.input_characters, 0), USAGE_QUANTITY_MAX)
    metric.unknown_duration_requests = min(
        max(metric.unknown_duration_requests, 0), USAGE_QUANTITY_MAX
    )
    if metric.output_duration_ms is not None:
        if metric.output_duration_ms <= 0:
            metric.output_duration_ms = None
        else:
            metric.output_duration_ms = min(
                metric.output_duration_ms, USAGE_QUANTITY_MAX
            )
    if metric.input_duration_ms is not None:
        if metric.input_duration_ms <= 0:
            metric.input_duration_ms = None
        else:
            metric.input_duration_ms = min(metric.input_duration_ms, USAGE_QUANTITY_MAX)
    width = _bounded_media_dimension(metric.media_width)
    height = _bounded_media_dimension(metric.media_height)
    if width is None or height is None:
        metric.media_width = None
        metric.media_height = None
    else:
        metric.media_width = width
        metric.media_height = height


# Endpoint path suffix -> operation, longest first so ``/chat/completions``
# is not read as ``/completions``. Same suffix matching as the gateway
# plugins (``enableOnPathSuffix``), so ``/v1``, ``/v1-openai`` and
# ``/model/proxy/...`` prefixes all resolve.
_OPERATION_BY_PATH_SUFFIX = (
    ("/chat/completions", OperationEnum.CHAT_COMPLETION),
    ("/audio/transcriptions", OperationEnum.AUDIO_TRANSCRIPTION),
    ("/audio/translations", OperationEnum.AUDIO_TRANSCRIPTION),
    ("/images/generations", OperationEnum.IMAGE_GENERATION),
    ("/images/edits", OperationEnum.IMAGE_GENERATION),
    ("/audio/speech", OperationEnum.AUDIO_SPEECH),
    ("/videos/sync", OperationEnum.VIDEO_GENERATION),
    ("/completions", OperationEnum.COMPLETION),
    ("/embeddings", OperationEnum.EMBEDDING),
    ("/rerank", OperationEnum.RERANK),
    ("/videos", OperationEnum.VIDEO_GENERATION),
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
            or metric.media_count > 0
            or metric.media_pixels > 0
            or (metric.output_duration_ms or 0) > 0
            or metric.input_characters > 0
            or (metric.input_duration_ms or 0) > 0
        )
    )


def _prefer_fallback(current: ModelUsageMetrics, candidate: ModelUsageMetrics) -> bool:
    return (
        current.model_route_id == candidate.model_route_id
        and current.user_id == candidate.user_id
        and current.organization_id == candidate.organization_id
        and current.access_key == candidate.access_key
        and current.api_key_id == candidate.api_key_id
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


class ReportsClosedError(Exception):
    """This process is about to end and would not write the report any more."""


async def accumulate_gateway_metrics(metrics: List[ModelUsageMetrics]):
    """Keep reports until the next flush.

    Raises:
        ReportsClosedError: None of them was taken.
    """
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
        _sanitize_media_units(detail)
        # Tags are caller-controlled text, so they are bounded here, before
        # the buffer holds the row: the details buffer's cap counts
        # rows, not what one row carries, and a failed flush re-queues
        # exactly what is in it — an oversized value would otherwise sit
        # in memory for as long as the database is unreachable.
        detail.attributes = _bounded_tags(detail.attributes)
        if detail.operation is None:
            if detail.video_job_event is not None:
                detail.operation = OperationEnum.VIDEO_GENERATION
            else:
                detail.operation = operation_from_path(
                    detail.request_path, detail.request_method
                )
        # Backfill estimated tokens before the buffer sees the metric: the
        # flush aggregates what is buffered and would otherwise lose the
        # per-row byte/chunk context needed for estimation later on.
        _estimate_partial_usage(detail)
        prepared.append((detail, request_id))

    async with gateway_buffers_lock:
        if _reports_closed:
            raise ReportsClosedError("the server is shutting down")
        buffer_duplicate_count = _buffer_reports_locked(prepared)
        _trim_details_buffer_locked()
        _maybe_warn_missing_route_id(missing_route_id_count, missing_route_id_sample)
        _maybe_warn_duplicate_reports(batch_duplicate_count, buffer_duplicate_count)


def _unknown_duration_count(detail: ModelUsageMetrics) -> int:
    """Return the unknown-duration request increment (0 or 1) for one detail row."""
    if _resolve_status_code(detail) != USAGE_STATUS_OK:
        return 0
    if (
        detail.operation == OperationEnum.VIDEO_GENERATION
        and detail.media_count > 0
        and detail.output_duration_ms is None
    ):
        return 1
    if (
        detail.operation == OperationEnum.AUDIO_TRANSCRIPTION
        and detail.input_duration_ms is None
    ):
        return 1
    return 0


def _merge_rollup(
    rollup: ModelUsageMetrics,
    incoming: ModelUsageMetrics,
    unknown_duration: int = 0,
) -> None:
    """Add a report or another rollup from the same bucket in place."""
    rollup.input_token += incoming.input_token
    rollup.output_token += incoming.output_token
    rollup.total_token += incoming.total_token
    rollup.input_cached_token += incoming.input_cached_token
    rollup.request_count += incoming.request_count
    rollup.media_count = _saturating_add(rollup.media_count, incoming.media_count)
    rollup.media_pixels = _saturating_add(rollup.media_pixels, incoming.media_pixels)
    rollup.output_duration_ms = _saturating_add(
        rollup.output_duration_ms or 0, incoming.output_duration_ms or 0
    )
    rollup.input_duration_ms = _saturating_add(
        rollup.input_duration_ms or 0, incoming.input_duration_ms or 0
    )
    rollup.input_characters = _saturating_add(
        rollup.input_characters, incoming.input_characters
    )
    rollup.unknown_duration_requests = _saturating_add(
        rollup.unknown_duration_requests,
        unknown_duration or incoming.unknown_duration_requests,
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
    tz = _rollup_tz()
    for detail in details:
        key = _make_buffer_key(detail, tz)
        unknown_duration = _unknown_duration_count(detail)
        rollup = rollups.get(key)
        if rollup is None:
            rollup = detail.model_copy()
            rollup.attributes = None
            rollup.output_duration_ms = detail.output_duration_ms or 0
            rollup.input_duration_ms = detail.input_duration_ms or 0
            rollup.unknown_duration_requests = unknown_duration
            rollups[key] = rollup
        else:
            _merge_rollup(rollup, detail, unknown_duration)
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
    async with _flush_lock:
        await _flush_buffered_reports()


async def close_gateway_metrics(budget_seconds: Optional[float] = None) -> None:
    """Take no more reports, and write those that were taken.

    A sender is told that a report was taken, and does not send it again. A write
    that is running is waited for: nobody knows what became of one that was cut
    off, and writing its reports again could count them twice.

    The reports of a write that is cut off at the end of the time are not written
    again, as no other write follows.

    Args:
        budget_seconds: How long the write may take, None for no limit. Nothing is
            written if no time is left.
    """
    global _reports_closed
    # Whoever adds reports looks at this and adds them without a pause in between.
    _reports_closed = True
    try:
        if budget_seconds is None or budget_seconds > 0:
            await asyncio.wait_for(flush_gateway_metrics(), budget_seconds)
    except asyncio.TimeoutError:
        pass
    finally:
        left = len(gateway_details_buffer) + len(_writing_by_id)
        if left:
            logger.error(
                "The server ends with %d usage report(s) that may not have been "
                "written to the database.",
                left,
            )


async def _flush_buffered_reports() -> None:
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
    global _video_job_last_cleanup_at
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

        now = time.monotonic()
        if now - _video_job_last_cleanup_at >= VIDEO_JOB_CLEANUP_INTERVAL_SECONDS:
            try:
                await cleanup_expired_video_usage_jobs()
                _video_job_last_cleanup_at = now
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error cleaning up expired video usage jobs")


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


_USAGE_ROW_FIELDS = (
    "model_id",
    "user_id",
    "provider_id",
    "provider_name",
    "provider_type",
    "model_name",
    "model_route_id",
    "access_key",
    "api_key_id",
    "operation",
    "consumer_principal_id",
    "cluster_id",
    "date",
)
# The key columns a lookup of daily rows filters on. The first two lead the
# index of the table, the others keep it from returning every row an
# organization has that day.
_USAGE_ROW_LOOKUP_FIELDS = ("consumer_principal_id", "date", "model_id", "user_id")
# The daily rows looked up or locked by one statement.
_USAGE_ROW_BATCH_SIZE = 500


def _usage_row_key(row: Any) -> Tuple[Any, ...]:
    return tuple(getattr(row, field) for field in _USAGE_ROW_FIELDS)


def _usage_row_order(metric: ModelUsage) -> Tuple[Tuple[bool, str], ...]:
    """A total order over the daily rows, the same in every Server."""
    values = (getattr(metric, field) for field in _USAGE_ROW_FIELDS)
    return tuple(
        (value is not None, "" if value is None else str(value)) for value in values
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


def _per_clip_requested_duration_ms(
    count: int, reported_duration_ms: Optional[int]
) -> Optional[int]:
    if reported_duration_ms is None or reported_duration_ms <= 0:
        return None
    if count > 1:
        per_clip = reported_duration_ms // count
        return per_clip if per_clip > 0 else None
    return reported_duration_ms


def _terminal_status_code(terminal_status: str) -> int:
    if terminal_status == VIDEO_JOB_STATUS_CANCELLED:
        return 499
    return USAGE_STATUS_ERROR


def _build_metered_video_metric(
    metric: ModelUsageMetrics,
    job: VideoUsageJob,
) -> ModelUsageMetrics:
    """Resolve final video usage quantities and creator attribution for a completed job.

    Duration priority: upstream response actual duration > requested duration > None (unknown).
    """
    actual_count = metric.media_count
    actual_duration_ms = metric.output_duration_ms
    requested_count = max(job.requested_count, 1)

    final_count = actual_count if actual_count > 0 else requested_count
    final_count = min(max(final_count, 1), USAGE_QUANTITY_MAX)

    final_duration_ms: Optional[int]
    if actual_duration_ms is not None and actual_duration_ms > 0:
        if actual_count > 0:
            # Reporter already multiplied by the actual output count.
            final_duration_ms = min(actual_duration_ms, USAGE_QUANTITY_MAX)
        else:
            # Reporter sent per-clip duration without an explicit output count.
            final_duration_ms = min(
                actual_duration_ms * final_count, USAGE_QUANTITY_MAX
            )
    elif job.requested_duration_ms is not None and job.requested_duration_ms > 0:
        final_duration_ms = min(
            job.requested_duration_ms * final_count, USAGE_QUANTITY_MAX
        )
    else:
        final_duration_ms = None

    width = _bounded_media_dimension(metric.media_width)
    height = _bounded_media_dimension(metric.media_height)
    if width is None or height is None:
        width = _bounded_media_dimension(job.requested_width)
        height = _bounded_media_dimension(job.requested_height)
    if width is None or height is None:
        width, height = None, None

    return ModelUsageMetrics(
        model=job.model,
        request_count=1,
        media_count=final_count,
        output_duration_ms=final_duration_ms,
        media_width=width,
        media_height=height,
        completed=True,
        status_code=USAGE_STATUS_OK,
        started_at=job.started_at or metric.started_at,
        completed_at=metric.completed_at,
        request_id=job.request_id or metric.request_id,
        upstream_response_id=metric.upstream_response_id,
        request_path=job.request_path or metric.request_path,
        request_method="POST" if job.request_path else metric.request_method,
        attributes=job.tags if job.tags is not None else metric.attributes,
        user_id=job.user_id,
        model_id=job.model_id,
        model_route_id=job.model_route_id,
        cluster_id=job.cluster_id,
        provider_id=job.provider_id,
        provider_name=job.provider_name,
        provider_type=job.provider_type,
        access_key=job.access_key,
        organization_id=job.organization_id,
        operation=OperationEnum.VIDEO_GENERATION,
    )


def _build_terminal_failed_video_metric(
    job: VideoUsageJob,
    terminal_status: str,
    metric: Optional[ModelUsageMetrics] = None,
) -> ModelUsageMetrics:
    """Build an uncompleted audit metric for a failed/cancelled async video job.

    Persists creator attribution and zero video output so users can inspect
    terminated async jobs in My Requests and Gateway Audit without inflating
    video counts or unknown-duration counters.
    """
    completed_at = (
        metric.completed_at
        if metric is not None and metric.completed_at
        else int(datetime.now(timezone.utc).timestamp() * 1000)
    )
    return ModelUsageMetrics(
        model=job.model,
        request_count=1,
        media_count=0,
        output_duration_ms=None,
        media_width=None,
        media_height=None,
        completed=False,
        status_code=_terminal_status_code(terminal_status),
        started_at=job.started_at or (metric.started_at if metric else None),
        completed_at=completed_at,
        request_id=job.request_id or (metric.request_id if metric else None),
        upstream_response_id=metric.upstream_response_id if metric else None,
        request_path=job.request_path or (metric.request_path if metric else None),
        request_method=(
            "POST" if job.request_path else (metric.request_method if metric else None)
        ),
        attributes=(
            job.tags
            if job.tags is not None
            else (metric.attributes if metric else None)
        ),
        user_id=job.user_id,
        model_id=job.model_id,
        model_route_id=job.model_route_id,
        cluster_id=job.cluster_id,
        provider_id=job.provider_id,
        provider_name=job.provider_name,
        provider_type=job.provider_type,
        access_key=job.access_key,
        organization_id=job.organization_id,
        operation=OperationEnum.VIDEO_GENERATION,
    )


async def _record_video_job_created(
    session: AsyncSession, job_key: str, metric: ModelUsageMetrics
) -> None:
    requested_count = min(max(metric.media_count, 1), VIDEO_REQUESTED_COUNT_MAX)
    requested_per_clip_ms = _per_clip_requested_duration_ms(
        requested_count, metric.output_duration_ms
    )
    job = VideoUsageJob(
        job_key=job_key,
        origin_job_id=_bounded_reported_id(
            metric.video_origin_job_id, "video_origin_job_id"
        ),
        status=VIDEO_JOB_STATUS_PENDING,
        model=metric.model,
        model_id=metric.model_id,
        model_instance_id=metric.model_instance_id,
        model_route_id=metric.model_route_id,
        cluster_id=metric.cluster_id,
        provider_id=metric.provider_id,
        provider_name=metric.provider_name,
        provider_type=metric.provider_type,
        user_id=metric.user_id,
        access_key=metric.access_key,
        organization_id=metric.organization_id,
        request_id=_bounded_reported_id(metric.request_id, "request_id"),
        request_path=_bounded_reported_id(metric.request_path, "request_path"),
        tags=_bounded_tags(metric.attributes),
        requested_count=requested_count,
        requested_duration_ms=requested_per_clip_ms,
        requested_width=metric.media_width,
        requested_height=metric.media_height,
        started_at=metric.started_at,
    )
    session.add(job)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        logger.debug(
            "Video job created event for existing job_key=%s, ignoring", job_key
        )


async def _mark_video_job_delivered(session: AsyncSession, job_key: str) -> bool:
    """Atomically mark a ``pending`` or ``expired`` ledger row as ``delivered``.

    Records that a full non-preview ``GET /v1/videos/{id}/content`` stream was
    delivered without settling immediately, so ``VideoUsageReconciler`` can
    still poll upstream for actual output quantities and only fall back to
    requested parameters if the upstream job is gone/unpollable.
    """
    now = datetime.now(timezone.utc)
    result = await session.exec(
        update(VideoUsageJob)
        .where(
            VideoUsageJob.job_key == job_key,
            VideoUsageJob.status.in_(
                (VIDEO_JOB_STATUS_PENDING, VIDEO_JOB_STATUS_EXPIRED)
            ),
        )
        .values(status=VIDEO_JOB_STATUS_DELIVERED, updated_at=now)
    )
    updated = (result.rowcount or 0) == 1
    await session.commit()
    if not updated:
        logger.debug(
            "Video job delivered event did not match a pending/expired row "
            "(already metered/delivered/terminal or missing key): job_key=%s",
            job_key,
        )
    return updated


async def _complete_video_job(
    session: AsyncSession,
    job_key: str,
    metric: ModelUsageMetrics,
    *,
    eligible_statuses: Tuple[str, ...] = (
        VIDEO_JOB_STATUS_PENDING,
        VIDEO_JOB_STATUS_DELIVERED,
        VIDEO_JOB_STATUS_EXPIRED,
    ),
) -> Optional[ModelUsageMetrics]:
    """Atomically transition an eligible ledger row to ``metered``.

    Enforces at-most-once metering: a row marked ``delivered`` (full ``/content``
    downloaded) or ``expired`` (unknown outcome, no failure row written) can
    still transition cleanly to ``metered`` once. If no eligible row exists
    (already metered, failed, cancelled, unknown, or purged after retention),
    returns ``None`` without creating a fallback row so post-purge polls can
    never double-meter.
    """
    now = datetime.now(timezone.utc)
    result = await session.exec(
        update(VideoUsageJob)
        .where(
            VideoUsageJob.job_key == job_key,
            VideoUsageJob.status.in_(eligible_statuses),
        )
        .values(status=VIDEO_JOB_STATUS_METERED, updated_at=now)
    )
    if (result.rowcount or 0) != 1:
        await session.commit()
        logger.debug(
            "Video job completion did not match an eligible row "
            "(already metered/terminal or missing key): job_key=%s",
            job_key,
        )
        return None

    job = (
        (
            await session.exec(
                select(VideoUsageJob).where(VideoUsageJob.job_key == job_key)
            )
        )
        .scalars()
        .first()
    )
    await session.commit()
    if job is None:
        return None
    return _build_metered_video_metric(metric, job)


async def _terminate_video_job(
    session: AsyncSession,
    job_key: str,
    terminal_status: str,
    metric: Optional[ModelUsageMetrics] = None,
) -> Optional[ModelUsageMetrics]:
    """Atomically transition an active ledger row to a failed/cancelled state.

    Authoritative upstream ``failed`` may also override a ``delivered`` row so
    an upstream that returned a non-media 2xx error body on ``/content`` is not
    billed as a completed video; ``cancelled`` only applies to ``pending`` rows.
    """
    now = datetime.now(timezone.utc)
    eligible_statuses = (
        (VIDEO_JOB_STATUS_PENDING, VIDEO_JOB_STATUS_DELIVERED)
        if terminal_status == VIDEO_JOB_STATUS_FAILED
        else (VIDEO_JOB_STATUS_PENDING,)
    )
    result = await session.exec(
        update(VideoUsageJob)
        .where(
            VideoUsageJob.job_key == job_key,
            VideoUsageJob.status.in_(eligible_statuses),
        )
        .values(status=terminal_status, updated_at=now)
    )
    if (result.rowcount or 0) != 1:
        await session.commit()
        return None

    job = (
        (
            await session.exec(
                select(VideoUsageJob).where(VideoUsageJob.job_key == job_key)
            )
        )
        .scalars()
        .first()
    )
    await session.commit()
    if job is None or terminal_status == VIDEO_JOB_STATUS_EXPIRED:
        return None
    return _build_terminal_failed_video_metric(job, terminal_status, metric)


_expired_video_jobs_total: int = 0


def get_expired_video_jobs_count() -> int:
    """Return total async video usage jobs transitioned to ``expired`` in-process."""
    return _expired_video_jobs_total


def reset_expired_video_jobs_count() -> None:
    """Reset the in-process expired async video job counter (for tests)."""
    global _expired_video_jobs_total
    _expired_video_jobs_total = 0


async def reconcile_video_job_expiry(
    job_key: str,
    reason: str = "expired",
) -> bool:
    """Mark a pending async video job as ``expired`` (outcome unknown).

    Does NOT write a failed audit row so expiry never inflates error rates and
    a late ``completed`` report can still transition ``expired -> metered``
    without leaving duplicate failed + succeeded usage records.
    Emits a warning log and increments the expiry counter whenever a job
    expires unmetered so operators can monitor lost completions.
    """
    global _expired_video_jobs_total
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        result = await session.exec(
            update(VideoUsageJob)
            .where(
                VideoUsageJob.job_key == job_key,
                VideoUsageJob.status == VIDEO_JOB_STATUS_PENDING,
            )
            .values(status=VIDEO_JOB_STATUS_EXPIRED, updated_at=now)
        )
        transitioned = (result.rowcount or 0) == 1
        await session.commit()
    if transitioned:
        _expired_video_jobs_total += 1
        logger.warning(
            "Async video usage job expired unmetered: job_key=%s reason=%s "
            "expired_total=%d",
            job_key,
            reason,
            _expired_video_jobs_total,
        )
    return transitioned


async def reconcile_video_job_completion(
    job_key: str,
    metric: ModelUsageMetrics,
) -> Optional[ModelUsageMetrics]:
    """Complete a pending, delivered, or expired async video job from reconciliation."""
    sanitized = metric.model_copy()
    _sanitize_media_units(sanitized)
    async with async_session() as session:
        resolved = await _complete_video_job(session, job_key, sanitized)
    if resolved is not None:
        await accumulate_gateway_metrics([resolved])
    return resolved


async def reconcile_video_job_delivered_fallback(
    job_key: str,
    reason: str = "delivered_not_found",
    completed_at_ms: Optional[int] = None,
) -> Optional[ModelUsageMetrics]:
    """Settle a ``delivered`` async video job from its requested ledger parameters.

    Only matches ``status == "delivered"`` so a concurrent actual-quantity
    completion can never be double-metered and an unconfirmed ``pending`` job
    is never billed from requested parameters.
    """
    fallback_metric = ModelUsageMetrics(
        model="",
        completed=True,
        completed_at=(
            completed_at_ms
            if completed_at_ms is not None
            else int(datetime.now(timezone.utc).timestamp() * 1000)
        ),
    )
    async with async_session() as session:
        resolved = await _complete_video_job(
            session,
            job_key,
            fallback_metric,
            eligible_statuses=(VIDEO_JOB_STATUS_DELIVERED,),
        )
    if resolved is not None:
        logger.info(
            "Settled delivered async video job via requested-parameter fallback: "
            "job_key=%s reason=%s media_count=%d output_duration_ms=%s",
            job_key,
            reason,
            resolved.media_count,
            resolved.output_duration_ms,
        )
        await accumulate_gateway_metrics([resolved])
    return resolved


async def reconcile_video_job_termination(
    job_key: str,
    terminal_status: str,
    completed_at_ms: Optional[int] = None,
) -> Optional[ModelUsageMetrics]:
    """Terminate a pending async video job discovered by server-side reconciliation."""
    probe_metric = (
        ModelUsageMetrics(model="", completed_at=completed_at_ms)
        if completed_at_ms is not None
        else None
    )
    async with async_session() as session:
        resolved = await _terminate_video_job(
            session, job_key, terminal_status, probe_metric
        )
    if resolved is not None:
        await accumulate_gateway_metrics([resolved])
    return resolved


async def process_video_job_event(
    incoming: ModelUsageMetrics,
) -> Optional[ModelUsageMetrics]:
    """Process a gateway-reported async video ledger event.

    Supported plugin events:
    - ``"created"`` (``POST /v1/videos``): registers a ``pending`` ledger row in
      ``video_usage_jobs``.
    - ``"delivered"`` (full non-preview ``GET /v1/videos/{id}/content``): marks
      ``pending`` or ``expired`` -> ``delivered`` without settling immediately,
      so ``VideoUsageReconciler`` can still poll upstream for actual output
      quantities and only fall back to requested parameters when the job is
      gone or unpollable.
    - ``"completed"`` (supplementary signal from completed ``GET /v1/videos/{id}``
      responses carrying actual output metadata): atomically claims
      ``pending``, ``delivered``, or ``expired`` -> ``metered`` via the same
      conditional update used by ``VideoUsageReconciler``, guaranteeing
      at-most-once metering even when a client deletes the job between polls.

    Non-success terminal events (``"failed"`` / ``"cancelled"``) from gateway
    plugins are always ignored; those states are owned exclusively by
    ``VideoUsageReconciler`` (``DELETE`` never determines billing outcome).
    """
    metric = incoming.model_copy()
    _sanitize_media_units(metric)
    event = metric.video_job_event
    job_key = bounded_video_job_key(metric.video_job_id, metric.model_route_id)
    if not event or not job_key:
        logger.debug(
            "Dropping video job event missing event or job key: event=%s",
            event,
        )
        return None

    if event == VIDEO_JOB_EVENT_CREATED:
        async with async_session() as session:
            await _record_video_job_created(session, job_key, metric)
        return None

    if event == VIDEO_JOB_EVENT_DELIVERED:
        if not metric.completed:
            return None
        async with async_session() as session:
            await _mark_video_job_delivered(session, job_key)
        return None

    if event == VIDEO_JOB_EVENT_COMPLETED:
        if not metric.completed:
            return None
        async with async_session() as session:
            return await _complete_video_job(session, job_key, metric)

    logger.debug(
        "Ignoring gateway-reported video_job_event=%s for job_key=%s; "
        "non-success terminal states are reconciled server-side.",
        event,
        job_key,
    )
    return None


def _is_legacy_async_video_create(item: ModelUsageMetrics) -> bool:
    """Detect an older plugin reporting async ``POST /v1/videos`` without an event."""
    if item.video_job_event is not None:
        return False
    if (item.request_method or "").upper() != "POST":
        return False
    path = (item.request_path or "").rstrip("/")
    return path.endswith("/videos") and not path.endswith("/videos/sync")


async def ingest_gateway_metrics(metrics: List[ModelUsageMetrics]) -> None:
    """Ingest gateway usage reports, routing async video events through the ledger."""
    to_accumulate: List[ModelUsageMetrics] = []
    # Process async video events in lifecycle order within the same batch
    # (``created`` -> ``delivered`` -> ``completed``) so rapid bursts settle
    # deterministically and actual-quantity ``completed`` signals supersede
    # quantity-less ``delivered`` markers.
    created_video_events: List[ModelUsageMetrics] = []
    delivered_video_events: List[ModelUsageMetrics] = []
    other_video_events: List[ModelUsageMetrics] = []
    for item in metrics:
        if item.video_job_event == VIDEO_JOB_EVENT_CREATED:
            created_video_events.append(item)
        elif item.video_job_event == VIDEO_JOB_EVENT_DELIVERED:
            delivered_video_events.append(item)
        elif item.video_job_event is not None:
            other_video_events.append(item)
        elif _is_legacy_async_video_create(item):
            logger.debug(
                "Legacy gateway plugin reported POST %s without video_job_event; "
                "zeroing video output units to avoid mis-metering.",
                item.request_path,
            )
            legacy_copy = item.model_copy()
            legacy_copy.media_count = 0
            legacy_copy.output_duration_ms = None
            legacy_copy.media_width = None
            legacy_copy.media_height = None
            to_accumulate.append(legacy_copy)
        else:
            to_accumulate.append(item)

    for item in created_video_events + delivered_video_events + other_video_events:
        try:
            resolved = await process_video_job_event(item)
            if resolved is not None:
                to_accumulate.append(resolved)
        except Exception:
            logger.exception(
                "Error processing video job event=%s job_id=%s; skipping item",
                item.video_job_event,
                item.video_job_id,
            )
    if to_accumulate:
        await accumulate_gateway_metrics(to_accumulate)


async def cleanup_expired_video_usage_jobs(
    retention_days: int = VIDEO_JOB_RETENTION_DAYS,
    pending_retention_days: Optional[int] = None,
) -> int:
    """Delete aged ``video_usage_jobs`` rows beyond their retention windows.

    Terminal jobs (metered/failed/cancelled/expired) are purged once ``updated_at`` is
    older than ``retention_days``. Still-pending rows are retained for a longer
    safety window (at least 30 days) so slow/late-polled jobs keep original
    creator attribution without letting abandoned jobs accumulate unboundedly.
    """
    now = datetime.now(timezone.utc)
    terminal_cutoff = now - timedelta(days=retention_days)
    effective_pending_days = (
        pending_retention_days
        if pending_retention_days is not None
        else max(retention_days * 4, 30)
    )
    pending_cutoff = now - timedelta(days=effective_pending_days)
    active_statuses = (VIDEO_JOB_STATUS_PENDING, VIDEO_JOB_STATUS_DELIVERED)
    async with async_session() as session:
        result = await session.exec(
            delete(VideoUsageJob).where(
                or_(
                    and_(
                        VideoUsageJob.status.notin_(active_statuses),
                        VideoUsageJob.updated_at < terminal_cutoff,
                    ),
                    and_(
                        VideoUsageJob.status.in_(active_statuses),
                        VideoUsageJob.created_at < pending_cutoff,
                    ),
                )
            )
        )
        deleted = int(result.rowcount or 0)
        await session.commit()
        return deleted


async def _reported_lora_targets(
    session: AsyncSession,
    metrics: List[ModelUsageMetrics],
    models: Dict[int, Model],
    route_names: Dict[int, str],
) -> Set[Tuple[int, int, str]]:
    """Batch-check downstream names only for reports that need an alias lookup."""
    route_ids = {
        metric.model_route_id
        for metric in metrics
        if metric.model_id in models
        and metric.model_route_id in route_names
        and metric.model != models[metric.model_id].name
        and metric.model != route_names[metric.model_route_id]
    }
    if not route_ids:
        return set()
    rows = await session.exec(
        select(
            ModelRouteTarget.route_id,
            ModelRouteTarget.model_id,
            ModelRouteTarget.overridden_model_name,
        )
        .join(ModelRoute, ModelRoute.id == ModelRouteTarget.route_id)
        .where(
            ModelRoute.id.in_(route_ids),
            ModelRoute.deleted_at.is_(None),
            ModelRouteTarget.deleted_at.is_(None),
            ModelRouteTarget.model_id == ModelRoute.created_model_id,
            ModelRouteTarget.overridden_model_name.is_not(None),
        )
    )
    return set(rows.all())


def _validate_usage_metric(
    metric: ModelUsageMetrics,
    models: Dict[int, Model],
    providers: Dict[int, ModelProvider],
    user_ids: Set[int],
    route_name_by_id: Dict[int, str],
    route_base_model_id_by_id: Dict[int, int],
    lora_targets: Optional[Set[Tuple[int, int, str]]] = None,
) -> bool:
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
            # The gateway can report the adapter name after the LB rewrites
            # the request body. Keep its public route name for the snapshot.
            route_id = metric.model_route_id
            if (
                route_id is None
                or route_base_model_id_by_id.get(route_id) != metric.model_id
                or (
                    route_name_by_id.get(route_id) != metric.model
                    and (route_id, metric.model_id, metric.model)
                    not in (lora_targets or ())
                )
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


async def _tombstones_by_access_key(
    session: AsyncSession, access_keys: Set[str]
) -> List[DeletedApiKey]:
    """The tombstones under ``access_keys``, for the same grouping as the
    live rows: a key deleted before the flush must still resolve."""
    if not access_keys:
        return []
    return (
        (
            await session.exec(
                select(DeletedApiKey).where(DeletedApiKey.access_key.in_(access_keys))
            )
        )
        .scalars()
        .all()
    )


def _keys_by_access_key(
    api_keys: Sequence[Union[ApiKey, DeletedApiKey]],
) -> Dict[str, List[Union[ApiKey, DeletedApiKey]]]:
    """The loaded key rows grouped by access key, tombstones kept apart.

    Built from every row the flush loaded: the live ``api_keys`` rows and
    the ``deleted_api_keys`` tombstones. A key deleted before the flush is a
    tombstone, and the report it authenticated must still resolve to it.
    Rows sharing an access key -- a tombstone and the custom key recreated
    under its value -- stay separate so ``_resolve_reported_api_key`` can
    pick by id.
    """
    grouped: Dict[str, List[Union[ApiKey, DeletedApiKey]]] = {}
    for key in api_keys:
        grouped.setdefault(key.access_key, []).append(key)
    return grouped


def _resolve_reported_api_key(
    metric: ModelUsageMetrics,
    api_keys_by_access_key: Dict[str, List[Union[ApiKey, DeletedApiKey]]],
) -> Optional[Union[ApiKey, DeletedApiKey]]:
    """The key row a report was authenticated with, tombstones included.

    Several rows can share an ``access_key``: a deleted key is kept as a
    tombstone (so a report still in flight at flush resolves it) and the same
    custom value may be recreated as a new row beside it. A report naming the
    key by id gets exactly that row, live or tombstone. One without an id (an
    older plugin) gets the live row; with none left, the tombstone with the
    latest ``deleted_at``, and the highest id breaks a tie: MySQL keeps the
    column in whole seconds, so two deletes in one second tie, and the
    higher id is the key created later. The tombstone deleted last is the
    key that was live most recently, which is the one a report still in
    flight came from: the same value can be deleted under one Org, recreated
    under another and deleted again before the flush, and the oldest
    tombstone would bill the second Org's usage to the first. Taking ``max``
    over both makes the choice the same on every flush rather than whichever
    row the database happened to return last.

    ``None`` when the report names no key, or when the row its id points to
    is gone: a tombstone purged past its retention, or a key deleted before
    tombstones existed. Nothing is left to resolve to in either case.
    """
    if metric.access_key is None:
        return None
    rows = api_keys_by_access_key.get(metric.access_key) or []
    if metric.api_key_id is not None:
        for row in rows:
            if row.id == metric.api_key_id:
                return row
        return None
    live = sorted((r for r in rows if r.deleted_at is None), key=lambda r: r.id)
    if live:
        return live[0]
    tombstones = [r for r in rows if r.deleted_at is not None]
    return max(tombstones, key=lambda r: (r.deleted_at, r.id), default=None)


def _build_metric_snapshot(
    metric: ModelUsageMetrics,
    model_by_id: Dict[int, Model],
    provider_by_id: Dict[int, ModelProvider],
    user_by_id: Dict[int, Principal],
    api_keys_by_access_key: Dict[str, List[Union[ApiKey, DeletedApiKey]]],
    cluster_names_by_id: Dict[int, str],
    route_name_by_id: Dict[int, str],
    route_owner_by_id: Dict[int, int],
) -> dict:
    user = user_by_id.get(metric.user_id)
    api_key = _resolve_reported_api_key(metric, api_keys_by_access_key)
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
        snapshot = {
            "model_id": metric.model_id,
            "model_name": metric.model,
            "cluster_name": None,
        }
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
            # NULL row. A tombstone resolves here like a live row: its
            # owner is what the request ran as, and that is what the usage
            # must be billed to.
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
    # gated on the report naming no key at all — neither an ``access_key`` nor
    # an ``api_key_id`` — which is only the direct (cookie) path, where the
    # header was validated against ``get_tenant_context`` before the metric
    # was stamped (see ``_resolve_direct_consumer_org`` in
    # ``api/middlewares.py``). The gateway path never trusts the raw header:
    # a NULL-owner key leaves ``consumer_principal_id`` unset (above), and a
    # key whose row is gone resolves to nothing; both fall through to the
    # personal-domain fallback below rather than the unvalidated header.
    if (
        "consumer_principal_id" not in snapshot
        and metric.access_key is None
        and metric.api_key_id is None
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
    #     api_key branch above intentionally leaves the field unset for them),
    #   * a key with no row and no tombstone: one purged past its retention,
    #     or deleted before tombstones existed. A deleted principal's keys
    #     are tombstoned too, so that case is covered.
    #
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
    and resource tabs stay consistent. ``api_keys`` is every row the flush
    loaded, tombstones included: a report for a deleted key resolves to its
    tombstone's owner, and that owner needs its display info here too.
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


def _add_usage(row: ModelUsage, incoming: ModelUsage) -> None:
    """Add the usage of ``incoming`` to a row of the same key."""
    row.prompt_token_count += incoming.prompt_token_count
    row.completion_token_count += incoming.completion_token_count
    row.prompt_cached_token_count += incoming.prompt_cached_token_count
    row.request_count += incoming.request_count
    for field in (
        "media_count",
        "media_pixels",
        "output_duration_ms",
        "input_duration_ms",
        "input_characters",
        "unknown_duration_requests",
    ):
        total = _saturating_add(getattr(row, field), getattr(incoming, field))
        setattr(row, field, total)
    # Refresh route name snapshot to the latest non-NULL value so that a
    # mid-day rename converges to one consistent label per (route_id, date)
    # cell. A NULL incoming name means the route was deleted between dispatch
    # and flush — keep the existing snapshot rather than wiping a
    # still-meaningful audit label.
    if incoming.model_route_name is not None:
        row.model_route_name = incoming.model_route_name


def _matches_any(column: Any, values: Set[Any]) -> Any:
    condition = column.in_(sorted(v for v in values if v is not None))
    return or_(condition, column.is_(None)) if None in values else condition


async def _find_daily_row_ids(
    session: AsyncSession, usages: List[ModelUsage]
) -> Dict[Tuple[Any, ...], int]:
    """The ids of the stored daily rows with the keys of ``usages``.

    ``api_key_id`` is part of the key: a deleted key's tombstone and its
    same-value recreation resolve to different keys, and their same-day usage
    must not merge into the first key's row. A report without an id matches the
    rows without one, as with ``access_key``.
    """
    wanted = {_usage_row_key(usage) for usage in usages}
    columns = [getattr(ModelUsage, field) for field in _USAGE_ROW_FIELDS]
    statement = (
        select(ModelUsage.id, *columns)
        .where(
            *(
                _matches_any(
                    getattr(ModelUsage, field),
                    {getattr(usage, field) for usage in usages},
                )
                for field in _USAGE_ROW_LOOKUP_FIELDS
            )
        )
        .order_by(ModelUsage.id)
    )
    ids: Dict[Tuple[Any, ...], int] = {}
    for row in (await session.exec(statement)).all():
        key = _usage_row_key(row)
        if key in wanted:
            ids.setdefault(key, row.id)
    return ids


async def _add_to_daily_rows(session: AsyncSession, usages: List[ModelUsage]) -> None:
    """Add usage to the daily rows in the caller's transaction.

    The rows are read, incremented and written back, and more than one process
    flushes into them -- the API server and the usage-ingest service each hold
    their own buffer -- so they stay locked until the transaction ends. They are
    locked in primary-key order: where the database has no rollup lock, two
    flushes that touch the same rows wait for each other instead of deadlocking.
    """
    if not usages:
        return
    pending: Dict[Tuple[Any, ...], ModelUsage] = {}
    for usage in sorted(usages, key=_usage_row_order):
        merged = pending.setdefault(_usage_row_key(usage), usage)
        if merged is not usage:
            _add_usage(merged, usage)

    rows = list(pending.values())
    row_ids: List[int] = []
    for start in range(0, len(rows), _USAGE_ROW_BATCH_SIZE):
        found = await _find_daily_row_ids(
            session, rows[start : start + _USAGE_ROW_BATCH_SIZE]
        )
        row_ids.extend(found.values())

    row_ids.sort()
    for start in range(0, len(row_ids), _USAGE_ROW_BATCH_SIZE):
        statement = (
            select(ModelUsage)
            .where(ModelUsage.id.in_(row_ids[start : start + _USAGE_ROW_BATCH_SIZE]))
            .order_by(ModelUsage.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        for row in (await session.exec(statement)).scalars().all():
            _add_usage(row, pending.pop(_usage_row_key(row)))
    await session.flush()

    # A row deleted since it was found is not in the locked ones and is
    # inserted again.
    new_rows = [usage.model_dump(exclude={"id"}) for usage in pending.values()]
    for start in range(0, len(new_rows), _USAGE_ROW_BATCH_SIZE):
        await session.exec(
            insert(ModelUsage.__table__),
            params=new_rows[start : start + _USAGE_ROW_BATCH_SIZE],
        )


async def store_usage_metrics(
    metrics: List[ModelUsageMetrics],
    detail_metrics: Optional[List[ModelUsageMetrics]] = None,
):
    detail_metrics = list(detail_metrics or [])
    if not metrics and not detail_metrics:
        return

    tz = _rollup_tz()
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
    # MySQL's named lock lives on the connection the session is bound to, so
    # it is taken before the session exists. A contended lock raises here,
    # before anything is written, and the caller re-buffers the batch.
    rollup_lock = await acquire_mysql_rollup_lock(bool(metrics))
    try:
        async with _flush_session(rollup_lock) as session:
            if metrics:
                await acquire_session_rollup_lock(session)
            try:
                # Load models by name OR id. LoRA requests carry an adapter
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
                # Same set, same session as the live rows: both kinds go into
                # the grouping, and a report resolves to whichever it names.
                tombstones = await _tombstones_by_access_key(session, dedup_access_keys)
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
                validated_user_ids = {u.id for u in users}
                user_by_id = {u.id: u for u in users}
                api_keys_by_access_key = _keys_by_access_key([*api_keys, *tombstones])
                model_by_id = {m.id: m for m in models}
                lora_targets = await _reported_lora_targets(
                    session, all_metrics, model_by_id, route_name_by_id
                )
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
                    session, [*api_keys, *tombstones], all_metrics, users
                )

                usages: List[ModelUsage] = []
                rollup_dropped = 0
                for metric in metrics:
                    if not _validate_usage_metric(
                        metric,
                        model_by_id,
                        provider_by_id,
                        validated_user_ids,
                        route_name_by_id,
                        route_base_model_id_by_id,
                        lora_targets,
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
                        api_keys_by_access_key,
                        cluster_names_by_id,
                        route_name_by_id,
                        route_owner_by_id,
                    )
                    prompt_tokens, completion_tokens = _resolve_usage_tokens(
                        metric, model_by_id.get(metric.model_id)
                    )
                    metric_date, _ = _resolve_metric_datetime(metric, tz)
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
                        media_count=metric.media_count,
                        media_pixels=metric.media_pixels,
                        output_duration_ms=metric.output_duration_ms or 0,
                        input_duration_ms=metric.input_duration_ms or 0,
                        input_characters=metric.input_characters,
                        unknown_duration_requests=metric.unknown_duration_requests,
                        operation=metric.operation,
                        consumer_name=consumer_info[0] if consumer_info else None,
                        consumer_principal_kind=(
                            consumer_info[1] if consumer_info else None
                        ),
                        **snapshot,
                    )
                    usages.append(model_usage)
                await _add_to_daily_rows(session, usages)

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
                        lora_targets,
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
                        api_keys_by_access_key,
                        cluster_names_by_id,
                        route_name_by_id,
                        route_owner_by_id,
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
                    metric_date, metric_dt = _resolve_metric_datetime(metric, tz)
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
                            "media_count": metric.media_count,
                            "media_pixels": metric.media_pixels,
                            "output_duration_ms": metric.output_duration_ms,
                            "input_duration_ms": metric.input_duration_ms,
                            "input_characters": metric.input_characters,
                            "media_width": metric.media_width,
                            "media_height": metric.media_height,
                            # Persist the completion flag so downstream billing
                            # can tell authoritative token counts from estimated
                            # ones, and gate per-request charges (image/tts/stt)
                            # on actual completion.
                            "completed": metric.completed,
                            "status_code": _resolve_status_code(metric),
                            "operation": metric.operation,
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
