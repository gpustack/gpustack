import asyncio
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone, tzinfo
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, field_validator
from sqlalchemy import insert, text
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlmodel import or_
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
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

# Heuristics for partial-stream usage estimation. The proxy never applies
# these ratios itself — they kick in server-side only when an incomplete
# report leaves token fields blank. Tunable via env (see ``gpustack.envs``).

# Buffer to accumulate pushed gateway metrics: {key: ModelUsageMetrics}.
# Key format (see ``_make_buffer_key``):
#   "{model_id}.{provider_id}.{model}.{user_id}.{access_key}.{organization_id}."
#   "{model_route_id}.{cluster_id}.{operation}.{date}"
# ``operation`` and ``date`` are part of the key so per-operation rollups
# stay separate and a stream that crosses midnight lands in the period
# it ends in (anchored on completed_at). ``date`` is computed in the
# configured rollup timezone (see ``_ROLLUP_TZ``), not UTC, so midnight here
# means local-calendar midnight.
gateway_metrics_buffer: Dict[str, "ModelUsageMetrics"] = {}
# Raw per-report metrics retained for ``model_usage_details`` audit rows.
# Unlike ``gateway_metrics_buffer``, entries are not aggregated.
gateway_details_buffer: List["ModelUsageMetrics"] = []
# ``request_id`` of every report this process has accepted and not yet seen
# written: the ones held in ``gateway_details_buffer`` plus the ones a flush
# has drained but whose write has not resolved. Kept beside the buffer and
# guarded by the same lock. It is the whole deduplication window — once the
# write resolves the id leaves it, and a report that arrives after that is
# written again. Only reports that carry an id are in it, so a report without
# one costs nothing.
gateway_details_request_ids: Set[str] = set()
# Single lock guarding both rollup and details buffers; ingest writes
# them together, so they must be drained together too.
gateway_buffers_lock = asyncio.Lock()

# Throttle state for the "missing model_route_id" warning. A regressed
# gateway can emit many such rows per second; collapse to one warning per
# interval with the suppressed count so logs stay readable without losing
# the signal.
_MISSING_ROUTE_ID_WARN_INTERVAL_SECONDS = 60.0
_missing_route_id_last_warned_at: float = 0.0
_missing_route_id_suppressed: int = 0

# ---------------------------------------------------------------------------
# Spill of evicted usage-detail rows
# ---------------------------------------------------------------------------
#
# ``gateway_details_buffer`` is capped, and the cap is reached exactly when
# flushes keep failing: the failure path re-buffers what it drained, so new
# ingest piles up on top. Evicted rows used to be dropped, which traded memory
# for a hole in the audit trail. They are now appended to a JSON-lines file
# under the data directory and replayed into ``model_usage_details`` after a
# successful flush.
#
# Replay deliberately bypasses ``accumulate_gateway_metrics``: the rollup
# counted the report when it was first accepted, and routing the replay
# through accumulation would count the request a second time.
#
# Spill is disabled until the process that owns the buffer configures a
# directory; until then trimming falls back to dropping. A write failure
# (full disk, permissions) also falls back to dropping, with a throttled
# critical log, because the buffer cap still has to hold.
#
# The directory is per process in the default deployment. Replicas that share
# a data directory must point ``GPUSTACK_USAGE_DETAILS_SPILL_DIR`` at a
# per-replica path, or they will replay each other's files.
_SPILL_DIR_NAME = "usage-details-spill"
_SPILL_FILE_RE = re.compile(r"^spill-(\d+)\.jsonl$")
_SPILL_TMP_SUFFIX = ".jsonl.tmp"
_SPILL_TMP_RE = re.compile(r"^spill-(\d+)\.jsonl\.tmp$")
_SPILL_OFFSET_SUFFIX = ".offset"
_SPILL_OFFSET_RE = re.compile(r"^spill-(\d+)\.jsonl\.offset$")
_SPILL_OFFSET_TMP_RE = re.compile(r"^spill-(\d+)\.jsonl\.offset\.tmp$")
_SPILL_OFFSET_TMP_SUFFIX = ".tmp"


@dataclass
class _SpillFile:
    seq: int
    path: Path
    size: int
    # Byte offset of the first unconsumed row. Kept in a sidecar file so a
    # restart resumes where the last replay stopped instead of re-reading the
    # file from the top.
    offset: int = 0
    # Set while a replay batch from this file is being written, so the
    # ring-buffer eviction cannot delete it under the write.
    in_use: bool = False
    # A delete attempt failed, so the file is non-evictable until a later
    # retry. The first failure is logged; retries stay quiet.
    delete_failed: bool = False
    delete_warned: bool = False
    delete_retry_at: float = 0.0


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


_SPILL_OVERFLOW_THROTTLE = _LogThrottle(60.0)
_SPILL_WRITE_FAILURE_THROTTLE = _LogThrottle(60.0)
_SPILL_REPLAY_FAILURE_THROTTLE = _LogThrottle(60.0)
_SPILL_BACKLOG_THROTTLE = _LogThrottle(60.0)
_BATCH_DUPLICATE_REPORT_THROTTLE = _LogThrottle(60.0)
_BUFFER_DUPLICATE_REPORT_THROTTLE = _LogThrottle(60.0)

# Configured once by the process that owns ``gateway_details_buffer``. While
# ``None`` the buffer cap drops evicted rows instead of spilling them.
_usage_details_spill_dir: Optional[Path] = None
# Spill files in replay order, oldest seq first.
_spill_files: List[_SpillFile] = []
_spill_next_seq: int = 1
# Serializes the disk side of spill: appends, ring-buffer eviction and offset
# updates all touch the same directory. Held inside worker threads only, so
# the event loop never waits on it.
_spill_disk_lock = threading.Lock()
# Pending spill writes and the single task that owns them. A request only
# enqueues; it never waits on disk, so a cancelled request cannot take an
# already-acknowledged audit row with it. The writer releases the dedup ids
# when the write resolves.
_spill_pending: Optional[asyncio.Queue] = None
_spill_writer_task: Optional[asyncio.Task] = None
_spill_pending_rows: int = 0
_spill_writing_batch: Optional[List["ModelUsageMetrics"]] = None
# Total bytes held by the tracked spill files. Maintained under
# ``_spill_disk_lock`` instead of recomputed from the list on every spill, so
# a large ring does not make each new file pay for every existing one.
_spill_total_bytes: int = 0
# Serializes the running-task check with queue and task replacement so two
# concurrent overflows cannot each create a writer.
_spill_writer_lock: Optional[Tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = None
_SPILL_WRITER_STOP_SECONDS = 1.0
# How long an undeletable spill file waits before its next delete retry.
_SPILL_DELETE_RETRY_SECONDS = 60.0
# Files replayed per flush tick, so a backlog of one-row files cannot hold one
# tick open indefinitely while still draining many of them.
_REPLAY_MAX_FILES_PER_TICK = 100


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
    # ``completed`` is True iff the canonical usage chunk was observed before
    # the stream ended. When False, token fields may be 0 (OpenAI/vLLM) or
    # partial (Anthropic message_start carries input_token early), so the
    # server falls back to estimation from the byte/chunk fields below.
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
    # Request outcome as the gateway saw it: ``200`` or ``500``. ``None`` when
    # the report doesn't carry one, in which case the row is classified from
    # ``completed`` (see ``_resolve_status_code``).
    status_code: Optional[int] = None
    # Envoy's ``x-request-id``, echoed to the caller by the gateway plugin so
    # there is an id to quote. Ingest deduplicates on it while the report is
    # in this process's buffer or write in flight, so a fallback pass — an
    # internal redirect of one downstream request that reports twice — lands
    # one row inside that window. A retry after the window can still add a
    # second row.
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
    """The two-valued outcome stored on the audit row.

    The gateway plugin reports the upstream's own HTTP status (``200``,
    ``429``, ``503``, …) and treats any 2xx as a normally completed request,
    so a 2xx is kept as ``200`` and every other reported value collapses to
    ``500``: the column distinguishes "succeeded" from "did not", and a 4xx,
    a 5xx or a proxy-remapped 502 all mean the request did not succeed. A
    report without a code — the upstream never answered, or an older plugin
    — is classified by whether the canonical usage chunk arrived, so rows
    written before the plugin reported the field and the migration's
    backfill agree on every old row.
    """
    reported = metric.status_code
    if reported is not None:
        return USAGE_STATUS_OK if 200 <= reported < 300 else USAGE_STATUS_ERROR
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
    (e.g. Anthropic's early ``input_token``) survive untouched. Estimation
    is intentionally a server-side concern — the proxy never applies these
    ratios itself.
    """
    if metric.completed:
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
    buffer_duplicate_count = 0

    # Deduplication, first layer: a report repeated inside the batch it
    # arrived in.
    batch_request_ids: Set[str] = set()
    unique: List[Tuple[ModelUsageMetrics, Optional[str]]] = []
    for incoming in metrics:
        request_id = _dedup_request_id(incoming)
        if request_id is not None:
            if request_id in batch_request_ids:
                batch_duplicate_count += 1
                continue
            batch_request_ids.add(request_id)
        unique.append((incoming, request_id))

    prepared: List[Tuple[ModelUsageMetrics, Optional[str], str]] = []
    for incoming, request_id in unique:
        if incoming.model_route_id is None:
            missing_route_id_count += 1
            if missing_route_id_sample is None:
                missing_route_id_sample = incoming
        # Take ownership once per incoming item before any in-place work:
        # ``_estimate_partial_usage`` and tag bounding mutate fields directly,
        # and the caller's instance must remain untouched. Only the first
        # detail in each bucket needs a separate copy for the rollup.
        detail = incoming.model_copy()
        _sanitize_image_units(detail)
        # Tags are caller-controlled text, so they are bounded here, before
        # either buffer holds the row: the details buffer's cap counts
        # rows, not what one row carries, and a failed flush re-queues
        # exactly what is in it — an oversized value would otherwise sit
        # in memory for as long as the database is unreachable.
        detail.attributes = _bounded_tags(detail.attributes)
        if detail.operation is None:
            detail.operation = operation_from_path(
                detail.request_path, detail.request_method
            )
        # Backfill estimated tokens before either buffer sees the metric:
        # the rollup buffer aggregates by += and would otherwise lose the
        # per-row byte/chunk context needed for estimation later on.
        _estimate_partial_usage(detail)
        key = _make_buffer_key(detail)
        prepared.append((detail, request_id, key))

    async with gateway_buffers_lock:
        for detail, request_id, key in prepared:
            if request_id is not None:
                # Second layer: a report this process has accepted and not yet
                # seen written — buffered, or drained by a flush whose write
                # has not resolved. A duplicate is dropped before the rollup
                # aggregates it, so neither buffer counts it twice.
                #
                # The key is a downstream request id, not a report id: a
                # fallback pass is an internal redirect of one downstream
                # request and reports twice under the same id, so the second
                # report is dropped while the first is still in this window.
                # That is the trade this deduplication makes — one row per
                # downstream request within a flush window, instead of one per
                # filter-chain run.
                if request_id in gateway_details_request_ids:
                    buffer_duplicate_count += 1
                    continue
                gateway_details_request_ids.add(request_id)
            gateway_details_buffer.append(detail)
            existing = gateway_metrics_buffer.get(key)
            if existing is None:
                # Independent rollup copy keeps ``+=`` mutations isolated from
                # the detail audit row and strips per-request tags.
                rollup = detail.model_copy()
                rollup.attributes = None
                gateway_metrics_buffer[key] = rollup
            else:
                _merge_rollup(existing, detail)
        dropped = _trim_details_buffer_locked()
        _maybe_warn_missing_route_id(missing_route_id_count, missing_route_id_sample)
        _maybe_warn_duplicate_reports(batch_duplicate_count, buffer_duplicate_count)
    # Disk work waits until the buffers lock is released: a slow fsync must not
    # stall every other ingest batch. The ids of ``dropped`` stay registered
    # until the write resolves.
    await _spill_dropped_rows(dropped)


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


def _trim_details_buffer_locked() -> List["ModelUsageMetrics"]:
    """Cap ``gateway_details_buffer`` to bound memory under persistent flush
    failure.

    The flush failure path restores pending details so transient errors
    don't lose the audit trail, but persistent failures (DB down, schema
    drift, constraint violation) would let the buffer grow unbounded as new
    ingest piles on. Oldest entries past the cap leave the buffer here and are
    returned for the caller to spill outside the lock. The dedup ids stay
    registered until that write resolves, so a retry cannot be accepted while
    its row is neither in memory nor on disk. Caller must hold
    ``gateway_buffers_lock``.
    """
    cap = envs.USAGE_DETAILS_BUFFER_MAX_SIZE
    overflow = len(gateway_details_buffer) - cap
    if overflow <= 0:
        return []
    dropped = gateway_details_buffer[:overflow]
    del gateway_details_buffer[:overflow]
    return dropped


async def _spill_dropped_rows(dropped: List["ModelUsageMetrics"]) -> None:
    """Hand ``dropped`` to the background spill writer.

    The ids stay registered until the writer resolves the write. Afterwards
    they are released whether the write succeeded or not: a spilled row is out
    of this process's dedup window, so a retry that arrives before replay
    completes is accepted and may count the rollup a second time -- the same
    trade a full spill ring makes. Replay only restores the audit row.

    A request only enqueues and returns; it never waits on the write, so a
    cancelled request cannot lose an already-acknowledged row. The pending
    backlog is capped separately from the details buffer: when it is full the
    batch is dropped here and its ids are released, matching the disk-full
    fallback.
    """
    global _spill_pending_rows
    if not dropped:
        return
    if _usage_details_spill_dir is None:
        await asyncio.shield(_release_dropped_ids(dropped))
        if (count := _SPILL_OVERFLOW_THROTTLE.hit()) is not None:
            logger.warning(
                "gateway_details_buffer exceeded cap (%d) %d time(s) in the "
                "last ~%ds; the latest overflow dropped %d oldest detail rows. "
                "Likely cause: persistent flush failure to "
                "model_usage_details.",
                envs.USAGE_DETAILS_BUFFER_MAX_SIZE,
                count,
                int(_SPILL_OVERFLOW_THROTTLE.interval),
                len(dropped),
            )
        return

    try:
        await start_usage_details_spill_writer()
    except asyncio.CancelledError:
        # The rows are already out of the buffer; do not strand their ids if
        # the request disappears before the writer is ready.
        await asyncio.shield(_release_dropped_ids(dropped))
        raise
    if _spill_pending_rows + len(dropped) > envs.USAGE_DETAILS_SPILL_PENDING_MAX_ROWS:
        await asyncio.shield(_release_dropped_ids(dropped))
        if (count := _SPILL_BACKLOG_THROTTLE.hit()) is not None:
            logger.critical(
                "Usage-details spill backlog is full (%d row(s) pending, cap "
                "%d); dropped %d evicted detail row(s) (%d drop(s) in the last "
                "~%ds). Likely cause: a slow or full spill directory during a "
                "database outage.",
                _spill_pending_rows,
                envs.USAGE_DETAILS_SPILL_PENDING_MAX_ROWS,
                len(dropped),
                count,
                int(_SPILL_BACKLOG_THROTTLE.interval),
            )
        return

    _spill_pending_rows += len(dropped)
    _spill_pending.put_nowait(dropped)


async def _release_dropped_ids(dropped: List["ModelUsageMetrics"]) -> None:
    """Stop treating ``dropped`` as inside the dedup window."""
    if not dropped:
        return
    async with gateway_buffers_lock:
        gateway_details_request_ids.difference_update(
            _dedup_request_id(metric) for metric in dropped
        )


def _log_spill_write(
    dropped: List["ModelUsageMetrics"],
    spilled_count: int,
    file_count: int,
    total_bytes: int,
) -> None:
    """Report one resolved spill write: all rows, or how many were dropped."""
    if spilled_count == len(dropped):
        if (count := _SPILL_OVERFLOW_THROTTLE.hit()) is not None:
            logger.warning(
                "gateway_details_buffer exceeded cap (%d) %d time(s) in the "
                "last ~%ds; the latest overflow spilled %d oldest detail rows "
                "to %s (%d file(s), %d bytes). Likely cause: persistent flush "
                "failure to model_usage_details.",
                envs.USAGE_DETAILS_BUFFER_MAX_SIZE,
                count,
                int(_SPILL_OVERFLOW_THROTTLE.interval),
                spilled_count,
                _usage_details_spill_dir,
                file_count,
                total_bytes,
            )
    elif (count := _SPILL_WRITE_FAILURE_THROTTLE.hit()) is not None:
        logger.critical(
            "gateway_details_buffer exceeded cap (%d) and %d of %d evicted "
            "detail rows could not be spilled to %s (%d failures in the last "
            "~%ds); they are dropped. Likely cause: full disk or an "
            "unwritable data directory.",
            envs.USAGE_DETAILS_BUFFER_MAX_SIZE,
            len(dropped) - spilled_count,
            len(dropped),
            _usage_details_spill_dir,
            count,
            int(_SPILL_WRITE_FAILURE_THROTTLE.interval),
        )


async def start_usage_details_spill_writer() -> None:
    """Start this process's single spill writer if it is not running.

    The writer is owned by the collector, not by any request: it is created
    with the flush loop and lazily by the first overflow, and it survives the
    coroutine that enqueued a batch. A task left on a previous event loop, or
    one that stopped with batches still owned, has those ids released before
    the fresh queue replaces it, so an abandoned writer cannot leave ids
    registered forever.
    """
    global _spill_pending, _spill_writer_task, _spill_pending_rows
    global _spill_writing_batch, _spill_writer_lock
    if _usage_details_spill_dir is None:
        return
    loop = asyncio.get_running_loop()
    if _spill_writer_lock is None or _spill_writer_lock[0] is not loop:
        _spill_writer_lock = (loop, asyncio.Lock())
    async with _spill_writer_lock[1]:
        if (
            _spill_writer_task is not None
            and not _spill_writer_task.done()
            and _spill_writer_task.get_loop() is loop
        ):
            return
        await asyncio.shield(_abandon_spill_pending())
        _spill_pending = asyncio.Queue()
        _spill_pending_rows = 0
        _spill_writing_batch = None
        _spill_writer_task = asyncio.create_task(_spill_writer_loop(_spill_pending))


async def stop_usage_details_spill_writer(
    timeout: float = _SPILL_WRITER_STOP_SECONDS,
) -> None:
    """Drain the pending spill writes and stop the writer.

    Bounded so a slow disk cannot hold shutdown open. On timeout or
    cancellation the writer is cancelled and the batches it still owns are
    released here: the writer's own ``finally`` may be interrupted before it
    gets there, and an id left registered would block that request for the
    life of the process.
    """
    global _spill_writer_task, _spill_writer_lock
    loop = asyncio.get_running_loop()
    if _spill_writer_lock is None or _spill_writer_lock[0] is not loop:
        _spill_writer_lock = (loop, asyncio.Lock())
    async with _spill_writer_lock[1]:
        task = _spill_writer_task
        queue = _spill_pending
        if task is None or task.done():
            await asyncio.shield(_abandon_spill_pending())
            return
        if queue is not None:
            queue.put_nowait(None)
        try:
            if queue is not None:
                await asyncio.wait_for(queue.join(), timeout=timeout)
                await asyncio.gather(task, return_exceptions=True)
            else:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except asyncio.TimeoutError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.shield(_abandon_spill_pending())
            logger.error(
                "Usage-details spill writer did not finish within %.1fs; "
                "abandoning it.",
                timeout,
            )
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.shield(_abandon_spill_pending())
            raise


async def _spill_writer_loop(queue: "asyncio.Queue") -> None:
    """Write queued spill batches in order and release their ids afterwards."""
    global _spill_pending_rows, _spill_writing_batch
    while True:
        dropped = await queue.get()
        if dropped is None:
            queue.task_done()
            return
        _spill_writing_batch = dropped
        try:
            try:
                spilled_count, file_count, total_bytes = await asyncio.to_thread(
                    _spill_dropped_details, dropped
                )
            except Exception:
                logger.exception(
                    "Could not write %d evicted usage-detail row(s) to the "
                    "usage-details spill directory; dropping them.",
                    len(dropped),
                )
                spilled_count, file_count, total_bytes = 0, 0, 0
            _log_spill_write(dropped, spilled_count, file_count, total_bytes)
        finally:
            _spill_pending_rows = max(0, _spill_pending_rows - len(dropped))
            await _release_dropped_ids(dropped)
            _spill_writing_batch = None
            queue.task_done()


async def _abandon_spill_pending() -> None:
    """Release the ids an abandoned writer still owns and reset its counters."""
    global _spill_pending_rows, _spill_writing_batch
    batches: List[List["ModelUsageMetrics"]] = []
    if _spill_writing_batch:
        batches.append(_spill_writing_batch)
    queue = _spill_pending
    if queue is not None:
        while True:
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is not None:
                batches.append(item)
            queue.task_done()
    for batch in batches:
        await _release_dropped_ids(batch)
    _spill_pending_rows = 0
    _spill_writing_batch = None


def configure_usage_details_spill(data_dir: Optional[str], process_name: str) -> bool:
    """Point the details-buffer spill at a directory and scan what is there.

    Called once by the process that owns ``gateway_details_buffer``, with its
    data directory and a stable name for itself. The default is a per-process
    subdirectory, because the server and usage-ingest processes share a data
    directory in the embedded deployment and must not scan or overwrite each
    other's files. ``GPUSTACK_USAGE_DETAILS_SPILL_DIR`` overrides the default
    location and is used exactly as given.

    Returns:
        Whether spill is usable. While it is not, the buffer cap drops
        evicted rows instead of writing them.
    """
    global _usage_details_spill_dir, _spill_files, _spill_next_seq
    global _spill_pending, _spill_writer_task, _spill_pending_rows
    global _spill_writing_batch
    global _spill_total_bytes
    _spill_pending = None
    _spill_writer_task = None
    _spill_pending_rows = 0
    _spill_writing_batch = None
    _spill_total_bytes = 0
    configured = envs.USAGE_DETAILS_SPILL_DIR
    if configured:
        spill_dir = Path(configured)
    elif data_dir:
        spill_dir = Path(data_dir) / _SPILL_DIR_NAME / process_name
    else:
        with _spill_disk_lock:
            _usage_details_spill_dir = None
            _spill_files = []
            _spill_next_seq = 1
            _spill_total_bytes = 0
        return False
    try:
        spill_dir.mkdir(parents=True, exist_ok=True)
        files, next_seq = _scan_spill_dir(spill_dir)
    except OSError as e:
        with _spill_disk_lock:
            _usage_details_spill_dir = None
            _spill_files = []
            _spill_total_bytes = 0
        logger.critical(
            "Cannot use the usage-details spill directory %s (%s: %s); "
            "evicted detail rows will be dropped.",
            spill_dir,
            type(e).__name__,
            e,
        )
        return False
    with _spill_disk_lock:
        _usage_details_spill_dir = spill_dir
        _spill_files = files
        _spill_next_seq = next_seq
        _spill_total_bytes = sum(spill_file.size for spill_file in files)
    if files:
        logger.info(
            "Usage-details spill holds %d file(s), %d bytes to replay.",
            len(files),
            sum(spill_file.size for spill_file in files),
        )
    return True


def _scan_spill_dir(spill_dir: Path) -> Tuple[List[_SpillFile], int]:
    """List replayable spill files and their persisted replay offsets.

    Incomplete ``.tmp`` writes and fully consumed files are deleted. An
    empty file is fully consumed by definition, so a crash or a spill of zero
    rows cannot leave a file that blocks the replay queue. The returned
    sequence is past every file the directory still names, including a
    sidecar or tmp file that could not be deleted, so a new spill cannot
    inherit a stale offset.
    """
    spill_files: List[_SpillFile] = []
    offsets: Dict[int, int] = {}
    data_files: List[Path] = []
    max_seq = 0
    for entry in spill_dir.iterdir():
        try:
            if not entry.is_file():
                continue
            name = entry.name
            offset_tmp_match = _SPILL_OFFSET_TMP_RE.match(name)
            if offset_tmp_match is not None:
                max_seq = max(max_seq, int(offset_tmp_match.group(1)))
                _unlink_quietly(entry)
                continue
            if name.endswith(_SPILL_TMP_SUFFIX):
                tmp_match = _SPILL_TMP_RE.match(name)
                if tmp_match is not None:
                    max_seq = max(max_seq, int(tmp_match.group(1)))
                # The write never reached its rename, and the rows were
                # already removed from the buffer, so nothing can be
                # replayed from it.
                _unlink_quietly(entry)
                logger.warning(
                    "Removed an incomplete usage-details spill file: %s", entry
                )
                continue
            offset_match = _SPILL_OFFSET_RE.match(name)
            if offset_match is not None:
                seq = int(offset_match.group(1))
                max_seq = max(max_seq, seq)
                offsets[seq] = _read_spill_offset(entry)
                continue
            if _SPILL_FILE_RE.match(name) is None:
                continue
            data_files.append(entry)
        except OSError:
            logger.warning(
                "Could not inspect usage-details spill entry %s",
                entry,
                exc_info=True,
            )
    # Offsets are collected first: ``iterdir`` gives no ordering guarantee, and
    # a data file may be visited before its own sidecar.
    spill_files, data_max_seq = _load_spill_data_files(data_files, offsets)
    max_seq = max(max_seq, data_max_seq)
    # An offset without its data file is left over from a crash after the
    # data file was removed; nothing can be replayed from it.
    for seq in offsets:
        _unlink_quietly(_spill_offset_path(spill_dir / f"spill-{seq}.jsonl"))
    spill_files.sort(key=lambda spill_file: spill_file.seq)
    return spill_files, max_seq + 1


def _load_spill_data_files(
    data_files: List[Path], offsets: Dict[int, int]
) -> Tuple[List[_SpillFile], int]:
    """Build the replay list, keeping consumed files that could not be deleted."""
    spill_files: List[_SpillFile] = []
    max_seq = 0
    for entry in data_files:
        try:
            match = _SPILL_FILE_RE.match(entry.name)
            if match is None:
                continue
            seq = int(match.group(1))
            max_seq = max(max_seq, seq)
            size = entry.stat().st_size
            offset = min(offsets.pop(seq, 0), size)
            if offset >= size:
                # The data file goes first; its sidecar stays until that
                # succeeds so a later file with the same sequence cannot
                # inherit a stale offset. If the unlink fails, keep the file
                # tracked so its bytes still count against the ring and the
                # cleanup is retried on later replay ticks.
                if _remove_spill_paths(entry, _spill_offset_path(entry)):
                    continue
                spill_files.append(
                    _SpillFile(
                        seq=seq,
                        path=entry,
                        size=size,
                        offset=offset,
                        # The startup unlink already logged the failure; the
                        # next attempt waits so a stuck directory is not
                        # hammered on every replay tick.
                        delete_failed=True,
                        delete_warned=True,
                        delete_retry_at=(
                            time.monotonic() + _SPILL_DELETE_RETRY_SECONDS
                        ),
                    )
                )
                continue
            spill_files.append(
                _SpillFile(
                    seq=seq,
                    path=entry,
                    size=size,
                    offset=offset,
                )
            )
        except OSError:
            logger.warning(
                "Could not inspect usage-details spill entry %s",
                entry,
                exc_info=True,
            )
    return spill_files, max_seq


def _spill_offset_path(path: Path) -> Path:
    """The sidecar that records how much of ``path`` has been replayed."""
    return path.with_name(path.name + _SPILL_OFFSET_SUFFIX)


def _read_spill_offset(path: Path) -> int:
    try:
        return max(0, int(path.read_text().strip()))
    except (OSError, ValueError):
        return 0


def _spill_dropped_details(
    dropped: List[ModelUsageMetrics],
) -> Tuple[int, int, int]:
    """Append ``dropped`` to the spill ring buffer.

    Runs in a worker thread. Returns the number of rows written, the number of
    spill files and their total size after the write. A row that cannot be
    serialized is not written, so the caller counts it as dropped.
    """
    global _spill_next_seq, _spill_total_bytes
    if _usage_details_spill_dir is None or not dropped:
        return 0, 0, 0
    lines: List[bytes] = []
    for metric in dropped:
        try:
            lines.append(metric.model_dump_json().encode("utf-8") + b"\n")
        except Exception:
            logger.warning(
                "Could not serialize an evicted usage-detail row for spill; "
                "dropping it.",
                exc_info=True,
            )
            continue
    if not lines:
        return 0, 0, 0
    payload = b"".join(lines)
    with _spill_disk_lock:
        if not _make_spill_room(len(payload)):
            return 0, 0, 0
        seq = _spill_next_seq
        _spill_next_seq += 1
        final = _usage_details_spill_dir / f"spill-{seq}.jsonl"
        tmp = _usage_details_spill_dir / f"spill-{seq}{_SPILL_TMP_SUFFIX}"
        try:
            with open(tmp, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, final)
            _fsync_dir(_usage_details_spill_dir)
        except OSError:
            _unlink_quietly(tmp)
            return 0, 0, 0
        _spill_files.append(_SpillFile(seq=seq, path=final, size=len(payload)))
        _spill_total_bytes += len(payload)
        file_count = len(_spill_files)
        total_bytes = _spill_total_bytes
    return len(lines), file_count, total_bytes


def _make_spill_room(needed_bytes: int) -> bool:
    """Admit ``needed_bytes`` under the spill cap, evicting only when needed.

    The order is the invariant:

    1. A payload larger than the whole cap never fits.
    2. If the tracked total already has room, admit it without looking at the
       file list: the common case must not pay for a large ring.
    3. Otherwise compute the pinned bytes: a file whose batch is being
       replayed and a file whose unlink keeps failing both keep their bytes.
       If the payload cannot fit beside them, reject it without deleting
       anything, because no eviction can help.
    4. Only then evict, consumed files first (they hold no audit rows), and
       only files that are neither in use nor pending a delete retry. The
       byte total drops only after the data file is actually gone.

    Caller must hold ``_spill_disk_lock``.
    """
    global _spill_total_bytes

    max_bytes = envs.USAGE_DETAILS_SPILL_MAX_BYTES
    if needed_bytes > max_bytes:
        return False
    if _spill_total_bytes + needed_bytes <= max_bytes:
        return True

    pinned_bytes = sum(
        spill_file.size
        for spill_file in _spill_files
        if spill_file.in_use or spill_file.delete_failed
    )
    if pinned_bytes + needed_bytes > max_bytes:
        # No eviction can make room for this payload, so do not delete a
        # retained file for nothing.
        return False

    dropped = _evict_spill_files(needed_bytes, max_bytes, consumed_only=True)
    if _spill_total_bytes + needed_bytes > max_bytes:
        dropped += _evict_spill_files(needed_bytes, max_bytes, consumed_only=False)
    if dropped:
        logger.warning(
            "Usage-details spill reached its %d-byte cap; deleted %d oldest "
            "spill file(s) to make room for %d more bytes.",
            max_bytes,
            dropped,
            needed_bytes,
        )
    return _spill_total_bytes + needed_bytes <= max_bytes


def _evict_spill_files(
    needed_bytes: int, max_bytes: int, *, consumed_only: bool
) -> int:
    """Delete evictable files until the payload fits; return how many went.

    A file is evictable when no replay batch holds it and no earlier unlink
    failed. ``consumed_only`` restricts the pass to fully consumed files, so
    no retained audit row is deleted before admission is known to be
    affordable. A file whose delete fails is left in place and in the byte
    accounting, so the ring cannot outgrow its cap.

    Caller must hold ``_spill_disk_lock``.
    """
    global _spill_total_bytes
    dropped = 0
    index = 0
    while _spill_total_bytes + needed_bytes > max_bytes and index < len(_spill_files):
        spill_file = _spill_files[index]
        consumed = spill_file.offset >= spill_file.size
        if spill_file.in_use or spill_file.delete_failed or consumed != consumed_only:
            index += 1
            continue
        if not _remove_spill_file(spill_file):
            index += 1
            continue
        # Remove by identity: the list cannot change under the lock, but the
        # invariant should not depend on the captured index staying valid.
        for position, candidate in enumerate(_spill_files):
            if candidate is spill_file:
                del _spill_files[position]
                break
        _spill_total_bytes = max(0, _spill_total_bytes - spill_file.size)
        dropped += 1
    return dropped


def _remove_spill_file(spill_file: _SpillFile) -> bool:
    """Delete a spill file and its offset sidecar, retrying at a bounded rate.

    Returns whether the data file is gone. On failure the file stays tracked
    so a later eviction can try again. The first failure is logged; later
    attempts wait out ``_SPILL_DELETE_RETRY_SECONDS`` so a stuck directory is
    not unlinked and logged on every replay tick.
    """
    now = time.monotonic()
    if spill_file.delete_failed and now < spill_file.delete_retry_at:
        return False
    if not _unlink_spill_data(spill_file.path, warn=not spill_file.delete_warned):
        spill_file.delete_failed = True
        spill_file.delete_warned = True
        spill_file.delete_retry_at = now + _SPILL_DELETE_RETRY_SECONDS
        return False
    spill_file.delete_failed = False
    _unlink_quietly(_spill_offset_path(spill_file.path))
    return True


def _remove_spill_paths(data: Path, offset: Path) -> bool:
    if not _unlink_spill_data(data):
        return False
    _unlink_quietly(offset)
    return True


def _unlink_spill_data(path: Path, warn: bool = True) -> bool:
    try:
        path.unlink()
    except FileNotFoundError:
        return True
    except OSError:
        if warn:
            logger.warning(
                "Could not remove usage-details spill file %s",
                path,
                exc_info=True,
            )
        return False
    return True


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning(
            "Could not remove usage-details spill file %s", path, exc_info=True
        )


def _fsync_dir(path: Path) -> None:
    """Persist a rename in ``path`` so a crash cannot lose the file name."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _read_spill_batch(
    path: Path, offset: int, limit: Optional[int] = None
) -> Tuple[List[ModelUsageMetrics], int, int]:
    """Read up to one replay batch starting at ``offset``.

    Returns:
        The parsed rows, the number of malformed lines skipped, and the offset
        of the first unconsumed byte. A bad line is consumed: it cannot be
        replayed, and leaving it in the file would fail the same way forever.
    """
    batch: List[ModelUsageMetrics] = []
    bad_lines = 0
    next_offset = offset
    batch_size = limit if limit is not None else envs.USAGE_DETAILS_REPLAY_BATCH_SIZE
    with open(path, "rb") as handle:
        handle.seek(offset)
        while len(batch) < batch_size:
            line = handle.readline()
            if not line:
                break
            next_offset += len(line)
            if line.strip():
                try:
                    batch.append(ModelUsageMetrics.model_validate_json(line))
                except Exception:
                    bad_lines += 1
    return batch, bad_lines, next_offset


def _persist_spill_offset(spill_file: _SpillFile, offset: int) -> bool:
    """Write the replay-offset sidecar atomically.

    Returns whether the offset is on disk. The caller keeps the data file and
    its sidecar together when this fails, so a restart either sees the old
    offset with the old data or the new offset with no data.
    """
    offset_path = _spill_offset_path(spill_file.path)
    tmp = offset_path.with_name(offset_path.name + _SPILL_OFFSET_TMP_SUFFIX)
    try:
        with open(tmp, "wb") as handle:
            handle.write(str(offset).encode("ascii"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, offset_path)
        _fsync_dir(_usage_details_spill_dir)
        return True
    except OSError:
        _unlink_quietly(tmp)
        logger.warning(
            "Could not persist the replay offset for usage-details spill "
            "file %s; a restart may write its replayed rows again.",
            spill_file.path,
            exc_info=True,
        )
        return False


def _advance_spill_file(spill_file: _SpillFile, next_offset: int) -> bool:
    """Record a replayed batch and drop a fully consumed file.

    The consumed prefix is not rewritten: its end is persisted in the offset
    sidecar, so draining a large backlog costs one small write per batch
    instead of a copy of the whole remainder. Returns whether the file was
    removed. All ``_spill_files`` bookkeeping happens under
    ``_spill_disk_lock``, including the in-use flag that keeps eviction away
    from this file until the write is done.
    """
    global _spill_total_bytes
    if next_offset >= spill_file.size:
        spill_file.offset = next_offset
        # Persist EOF before the delete: if the data unlink fails, the next
        # restart sees offset == size and cleans up instead of replaying the
        # committed batch from the old sidecar.
        _persist_spill_offset(spill_file, next_offset)
        with _spill_disk_lock:
            # Unlink under the same lock as the accounting so a concurrent
            # spill cannot evict another file for bytes this one is freeing.
            removed = _remove_spill_file(spill_file)
            spill_file.in_use = False
            if removed:
                _spill_total_bytes = max(0, _spill_total_bytes - spill_file.size)
                for index, candidate in enumerate(_spill_files):
                    if candidate is spill_file:
                        del _spill_files[index]
                        break
        return removed
    spill_file.offset = next_offset
    _persist_spill_offset(spill_file, next_offset)
    with _spill_disk_lock:
        spill_file.in_use = False
    return False


def _claim_spill_file() -> Optional[_SpillFile]:
    """Take the oldest replayable file and mark it in use.

    Runs in a worker thread. Every ``_spill_files`` read and write goes
    through ``_spill_disk_lock``; the event loop never touches the list, so a
    worker eviction cannot interleave with a replay picking its file. A fully
    consumed file whose delete failed stays tracked and is retried here
    without blocking the files behind it.
    """
    global _spill_total_bytes
    with _spill_disk_lock:
        index = 0
        while index < len(_spill_files):
            spill_file = _spill_files[index]
            if spill_file.offset >= spill_file.size:
                if _remove_spill_file(spill_file):
                    _spill_total_bytes = max(0, _spill_total_bytes - spill_file.size)
                    del _spill_files[index]
                    continue
                index += 1
                continue
            if spill_file.in_use:
                return None
            spill_file.in_use = True
            return spill_file
        return None


def _release_spill_file(spill_file: _SpillFile) -> None:
    """Clear the in-use flag after a replay attempt, resolved or not."""
    with _spill_disk_lock:
        spill_file.in_use = False


async def _claim_spill_file_for_replay() -> Optional[_SpillFile]:
    """Claim the oldest replayable file without tying the claim to the caller.

    The claim runs in its own task. If the flusher is cancelled while the
    claim waits for the disk lock, the claim still completes: a claimed file
    is released in the task's done callback, so an abandoned claim cannot
    leave a file in use for the rest of the process. An empty claim releases
    nothing.
    """
    claim_task = asyncio.create_task(asyncio.to_thread(_claim_spill_file))
    try:
        return await asyncio.shield(claim_task)
    except asyncio.CancelledError:

        def release_claim(task: "asyncio.Task") -> None:
            if task.cancelled():
                return
            exc = task.exception()
            if exc is not None:
                logger.error(
                    "Could not claim a usage-details spill file for replay.",
                    exc_info=exc,
                )
                return
            claimed = task.result()
            if claimed is not None:
                asyncio.get_running_loop().run_in_executor(
                    None, _release_spill_file, claimed
                )

        claim_task.add_done_callback(release_claim)
        raise


async def _read_next_replay_batch(
    spill_file: _SpillFile,
    limit: Optional[int] = None,
) -> Optional[Tuple[List[ModelUsageMetrics], int, int]]:
    """Read one batch off the event loop, or ``None`` when it cannot proceed.

    A file with neither rows nor bad lines left is exhausted, even when it was
    empty to begin with; the caller advances past it. The guard only catches a
    read that consumed nothing while bytes remain, which would otherwise spin
    on the same file.
    """
    try:
        batch, bad_lines, next_offset = await asyncio.to_thread(
            _read_spill_batch, spill_file.path, spill_file.offset, limit
        )
    except OSError:
        logger.error(
            "Could not read usage-details spill file %s; leaving it for the "
            "next pass.",
            spill_file.path,
            exc_info=True,
        )
        return None
    if not batch and bad_lines == 0 and next_offset < spill_file.size:
        logger.error(
            "Usage-details spill file %s made no progress at offset %d; "
            "leaving it for the next pass.",
            spill_file.path,
            spill_file.offset,
        )
        return None
    return batch, bad_lines, next_offset


async def replay_usage_details_spill() -> int:
    """Write spilled detail rows, oldest file first, within a tick budget.

    Called after a successful flush: the database just accepted a write, so
    the batch has a chance, and a failure leaves the file for the next tick.
    Several files are consumed until ``GPUSTACK_USAGE_DETAILS_REPLAY_BATCH_SIZE``
    rows or ``_REPLAY_MAX_FILES_PER_TICK`` files are done, so a backlog of
    one-row files does not take one tick per file. Only
    ``model_usage_details`` is written; the rollup already counted the report
    when it was first accepted.

    Returns:
        The number of rows written.
    """
    if _usage_details_spill_dir is None:
        return 0
    budget = envs.USAGE_DETAILS_REPLAY_BATCH_SIZE
    written = 0
    for _ in range(_REPLAY_MAX_FILES_PER_TICK):
        if written >= budget:
            break
        spill_file = await _claim_spill_file_for_replay()
        if spill_file is None:
            break
        try:
            read = await _read_next_replay_batch(spill_file, budget - written)
            if read is None:
                break
            batch, bad_lines, next_offset = read
            try:
                if batch:
                    await store_usage_metrics([], batch)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if (count := _SPILL_REPLAY_FAILURE_THROTTLE.hit()) is not None:
                    logger.error(
                        "Could not replay usage-details spill file %s (%s: %s); "
                        "retrying after the next flush (%d failures in the last "
                        "~%ds).",
                        spill_file.path,
                        type(e).__name__,
                        e,
                        count,
                        int(_SPILL_REPLAY_FAILURE_THROTTLE.interval),
                    )
                return written
            if bad_lines:
                logger.warning(
                    "Skipped %d malformed line(s) in usage-details spill file %s.",
                    bad_lines,
                    spill_file.path,
                )
            await asyncio.to_thread(_advance_spill_file, spill_file, next_offset)
            written += len(batch)
        finally:
            # The release must survive a second cancellation: the shield
            # keeps the worker job alive even when this await is interrupted.
            await asyncio.shield(asyncio.to_thread(_release_spill_file, spill_file))
    if written:
        logger.debug("Replayed %d usage-detail row(s) from the spill backlog.", written)
    return written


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


async def flush_gateway_metrics():
    async with gateway_buffers_lock:
        pending_rollups = gateway_metrics_buffer.copy()
        pending_details = list(gateway_details_buffer)
        gateway_metrics_buffer.clear()
        gateway_details_buffer.clear()
        pending_request_ids = {_dedup_request_id(metric) for metric in pending_details}

    logger.debug(
        "usage ingest flush draining %d rollup + %d detail reports",
        len(pending_rollups),
        len(pending_details),
    )

    if pending_rollups or pending_details:
        try:
            await store_usage_metrics(list(pending_rollups.values()), pending_details)
        except BaseException as e:
            # The buffers were drained above, so whatever happens next has to
            # put the batch back or it is lost -- including a cancellation at
            # shutdown, which does not go through ``except Exception``.
            if isinstance(e, Exception):
                logger.error(f"Error flushing gateway metrics to DB: {e}")
            else:
                logger.warning(
                    "Gateway metrics flush was interrupted; re-buffering %d "
                    "rollup and %d detail reports.",
                    len(pending_rollups),
                    len(pending_details),
                )
            async with gateway_buffers_lock:
                # Rollups include usage whose audit rows may already have
                # been evicted.
                for key, rollup in pending_rollups.items():
                    newer = gateway_metrics_buffer.get(key)
                    if newer is not None:
                        _merge_rollup(rollup, newer)
                    gateway_metrics_buffer[key] = rollup
                # Reports accepted during the write are newer than the
                # drained batch.
                gateway_details_buffer[:0] = pending_details
                dropped = _trim_details_buffer_locked()
            if dropped:
                await _spill_dropped_rows(dropped)
            if not isinstance(e, Exception):
                raise
            # The database just rejected this write. Replaying the spill
            # backlog now would only add a second failed transaction and its
            # timeout before the next retry; replay runs after a successful
            # flush, or when the buffers were empty at entry.
            return
        else:
            await _release_request_ids(pending_request_ids)
    # A successful flush means the database is accepting writes, so the spill
    # backlog gets one batch before the next tick. An empty buffer still
    # reaches this: after a restart the backlog is the only thing pending.
    await replay_usage_details_spill()


async def _release_request_ids(request_ids: Set[Optional[str]]) -> None:
    """Stop treating ``request_ids`` as buffered by this process.

    Called only after a successful write: the committed rows are what the next
    lookup finds. The ids outlive the drain deliberately -- while the write is
    in flight the row is neither in the buffer nor in the database, and a
    report that arrives again in that window is still a duplicate. A failed
    write leaves them registered, because the failure path restores the
    drained details to the buffer without re-aggregating them.
    """
    if not request_ids:
        return
    async with gateway_buffers_lock:
        gateway_details_request_ids.difference_update(request_ids)


async def flush_gateway_metrics_to_db():
    await start_usage_details_spill_writer()
    try:
        while True:
            await asyncio.sleep(FLUSH_INTERVAL_SECONDS)
            try:
                await flush_gateway_metrics()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Never let a flush error escape this loop -- an unhandled
                # exception propagates through the server's asyncio.gather and
                # crashes the whole process. Log and retry on the next tick.
                logger.exception("Error in gateway metrics flush loop")
    finally:
        await stop_usage_details_spill_writer()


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
                f"Model name {metric.model} not found for provider ID {metric.provider_id} in database."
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
