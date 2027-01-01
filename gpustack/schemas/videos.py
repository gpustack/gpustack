import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Mapping, Optional, Tuple

from pydantic import ConfigDict
from sqlalchemy import JSON, BigInteger, Column, Index, Integer, String
from sqlmodel import Field, SQLModel

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.model_usage import USAGE_QUANTITY_MAX

# Synchronous video generation endpoints (path after ``/v1/``) metered directly.
VIDEO_SYNC_ENDPOINTS = frozenset({"videos/sync"})

VIDEO_JOB_STATUS_PENDING = "pending"
VIDEO_JOB_STATUS_DELIVERED = "delivered"
VIDEO_JOB_STATUS_METERED = "metered"
VIDEO_JOB_STATUS_FAILED = "failed"
VIDEO_JOB_STATUS_CANCELLED = "cancelled"
VIDEO_JOB_STATUS_EXPIRED = "expired"

VIDEO_JOB_EVENT_CREATED = "created"
VIDEO_JOB_EVENT_DELIVERED = "delivered"
VIDEO_JOB_EVENT_COMPLETED = "completed"

# Column width of ``video_usage_jobs.job_key`` across MySQL / OceanBase / PG.
VIDEO_JOB_KEY_MAX_LEN = 255
# Upper bound for 32-bit signed ``Integer`` columns (dimensions and requested_count).
VIDEO_INT32_MAX = 2**31 - 1
VIDEO_DIMENSION_MAX = VIDEO_INT32_MAX
VIDEO_REQUESTED_COUNT_MAX = VIDEO_INT32_MAX
# Cap nested JSON form fields parsed for video parameters.
_MAX_NESTED_JSON_BYTES = 16 * 1024

_VIDEO_SIZE_PATTERN = re.compile(r"^\s*(\d{1,6})\s*[xX*]\s*(\d{1,6})\s*$")
_ASPECT_RATIO_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*$")


class VideoUsageJob(SQLModel, BaseModelMixin, table=True):
    """Lightweight idempotency ledger for asynchronous video generation tasks.

    Tracks the original creator attribution and requested parameters of each
    ``POST /v1/videos`` job so the leader-only ``VideoUsageReconciler`` (with
    supplementary gateway ``completed`` signals from status responses and
    ``delivered`` markers from full non-preview ``/content`` downloads) can
    meter every completed job at most once under its original creator.
    """

    __tablename__: ClassVar[str] = "video_usage_jobs"
    __table_args__ = (
        Index("ix_video_usage_jobs_status_created_at", "status", "created_at"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    job_key: str = Field(
        sa_column=Column(String(VIDEO_JOB_KEY_MAX_LEN), nullable=False, unique=True)
    )
    origin_job_id: Optional[str] = Field(
        default=None, sa_column=Column(String(VIDEO_JOB_KEY_MAX_LEN))
    )
    status: str = Field(
        default=VIDEO_JOB_STATUS_PENDING,
        sa_column=Column(String(16), nullable=False),
    )
    model: str = Field(sa_column=Column(String(255), nullable=False))
    model_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    model_instance_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    model_route_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    cluster_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    provider_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    provider_name: Optional[str] = Field(default=None, sa_column=Column(String(255)))
    provider_type: Optional[str] = Field(default=None, sa_column=Column(String(64)))
    user_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    access_key: Optional[str] = Field(default=None, sa_column=Column(String(255)))
    organization_id: Optional[str] = Field(default=None, sa_column=Column(String(255)))
    request_id: Optional[str] = Field(default=None, sa_column=Column(String(255)))
    request_path: Optional[str] = Field(default=None, sa_column=Column(String(255)))
    tags: Optional[Dict[str, str]] = Field(
        default=None, sa_column=Column(JSON, nullable=True)
    )
    requested_count: int = Field(
        default=1,
        sa_column=Column(Integer, nullable=False, default=1, server_default="1"),
    )
    requested_duration_ms: Optional[int] = Field(
        default=None,
        sa_column=Column(BigInteger, nullable=True),
    )
    requested_width: Optional[int] = Field(default=None, sa_column=Column(Integer))
    requested_height: Optional[int] = Field(default=None, sa_column=Column(Integer))
    started_at: Optional[int] = Field(default=None, sa_column=Column(BigInteger))

    model_config = ConfigDict(protected_namespaces=())


@dataclass(frozen=True)
class VideoRequestParams:
    """Billing-relevant parameters parsed from a video generation request.

    ``duration_ms`` holds the per-clip duration requested (milliseconds), so
    ``compute_video_usage`` multiplies by ``count`` to produce total generated
    video duration.
    """

    count: int = 1
    duration_ms: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None

    @classmethod
    def from_mapping(cls, params: Optional[Mapping[str, Any]]) -> "VideoRequestParams":
        """Build from a JSON body or multipart form, tolerating malformed values.

        Args:
            params: Parsed JSON dict or Starlette form mapping.

        Returns:
            Parsed video parameters with conservative fallbacks (None duration,
            None dimensions) when values are absent or unparseable.
        """
        if not params:
            return cls()
        target = _as_mapping(params.get("target"))
        extra_params = _as_mapping(params.get("extra_params"))

        count = (
            _positive_int(params.get("num_outputs"))
            or _positive_int(params.get("n"))
            or _positive_int(params.get("num_outputs_per_prompt"))
            or 1
        )
        count = min(count, USAGE_QUANTITY_MAX)

        duration_ms = _extract_request_duration_ms(params, target, extra_params)
        width, height = _extract_request_dimensions(params, target, extra_params)
        return cls(
            count=count,
            duration_ms=duration_ms,
            width=width,
            height=height,
        )


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """Coerce a nested dict or bounded JSON string field into a Mapping."""
    if isinstance(value, Mapping):
        return value
    if isinstance(value, str) and value and len(value) <= _MAX_NESTED_JSON_BYTES:
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            return {}
        if isinstance(parsed, Mapping):
            return parsed
    return {}


def _positive_int(value: Any) -> Optional[int]:
    """Return a positive integer from an int/string field, or None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = int(text)
        except ValueError:
            return None
        return number if number > 0 else None
    return None


def _positive_float(value: Any) -> Optional[float]:
    """Return a finite positive float from a number/string field, or None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except (ValueError, OverflowError):
            return None
    else:
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _seconds_to_ms(seconds: float) -> int:
    if not math.isfinite(seconds) or seconds <= 0:
        return 0
    if seconds >= USAGE_QUANTITY_MAX / 1000.0:
        return USAGE_QUANTITY_MAX
    try:
        ms = round(seconds * 1000)
    except (OverflowError, ValueError):
        return USAGE_QUANTITY_MAX
    return min(max(ms, 0), USAGE_QUANTITY_MAX)


def _first_duration_ms(candidates: Tuple[Any, ...]) -> Optional[int]:
    for raw in candidates:
        seconds = _positive_float(raw)
        if seconds is not None:
            return _seconds_to_ms(seconds)
    return None


def _extract_request_duration_ms(
    params: Mapping[str, Any],
    target: Mapping[str, Any],
    extra_params: Mapping[str, Any],
) -> Optional[int]:
    duration_ms = _first_duration_ms(
        (
            params.get("duration_s"),
            params.get("seconds"),
            target.get("duration_seconds"),
            extra_params.get("duration_seconds"),
            extra_params.get("duration"),
            params.get("duration_seconds"),
            params.get("duration"),
        )
    )
    if duration_ms is not None:
        return duration_ms

    num_frames = _positive_float(params.get("num_frames")) or _positive_float(
        extra_params.get("num_frames")
    )
    fps = _positive_float(params.get("fps")) or _positive_float(extra_params.get("fps"))
    if num_frames is not None and fps is not None:
        return _seconds_to_ms(num_frames / fps)
    return None


def parse_video_size(size: Any) -> Optional[Tuple[int, int]]:
    """Parse a ``WIDTHxHEIGHT`` video size string into positive pixel dimensions."""
    if not isinstance(size, str) or not size:
        return None
    match = _VIDEO_SIZE_PATTERN.match(size)
    if not match:
        return None
    width, height = int(match.group(1)), int(match.group(2))
    if not (0 < width <= VIDEO_DIMENSION_MAX and 0 < height <= VIDEO_DIMENSION_MAX):
        return None
    return width, height


def parse_short_edge_aspect_ratio(
    short_edge: Any, aspect_ratio: Any
) -> Optional[Tuple[int, int]]:
    """Derive ``(width, height)`` from H3 ``target.short_edge`` and ``aspect_ratio``."""
    edge = _positive_int(short_edge)
    if edge is None or edge > VIDEO_DIMENSION_MAX:
        return None
    if not isinstance(aspect_ratio, str) or not aspect_ratio:
        return None
    if aspect_ratio.strip().lower() == "auto":
        return None
    match = _ASPECT_RATIO_PATTERN.match(aspect_ratio)
    if not match:
        return None
    ratio_w = float(match.group(1))
    ratio_h = float(match.group(2))
    if (
        not math.isfinite(ratio_w)
        or not math.isfinite(ratio_h)
        or ratio_w <= 0
        or ratio_h <= 0
    ):
        return None
    if ratio_w >= ratio_h:
        height = edge
        val = edge * ratio_w / ratio_h
        if not math.isfinite(val):
            return None
        width = round(val)
    else:
        width = edge
        val = edge * ratio_h / ratio_w
        if not math.isfinite(val):
            return None
        height = round(val)
    if not (0 < width <= VIDEO_DIMENSION_MAX and 0 < height <= VIDEO_DIMENSION_MAX):
        return None
    return width, height


def _valid_dimension(value: Any) -> Optional[int]:
    dim = _positive_int(value)
    if dim is None or dim > VIDEO_DIMENSION_MAX:
        return None
    return dim


def _extract_dimensions_from_mapping(
    mapping: Mapping[str, Any],
) -> Tuple[Optional[int], Optional[int]]:
    parsed = parse_video_size(mapping.get("size"))
    size_w, size_h = parsed if parsed else (None, None)
    width = _valid_dimension(mapping.get("width")) or size_w
    height = _valid_dimension(mapping.get("height")) or size_h
    if width is None or height is None:
        return None, None
    return width, height


def _extract_request_dimensions(
    params: Mapping[str, Any],
    target: Mapping[str, Any],
    extra_params: Mapping[str, Any],
) -> Tuple[Optional[int], Optional[int]]:
    width, height = _extract_dimensions_from_mapping(params)
    if width is not None and height is not None:
        return width, height

    if extra_params:
        width, height = _extract_dimensions_from_mapping(extra_params)
        if width is not None and height is not None:
            return width, height

    if target:
        derived = parse_short_edge_aspect_ratio(
            target.get("short_edge"), target.get("aspect_ratio")
        )
        if derived is not None:
            return derived

    return None, None


def compute_video_usage(
    params: Optional[VideoRequestParams],
) -> Tuple[int, Optional[int], Optional[int], Optional[int]]:
    """Derive ``(video_count, total_duration_ms, width, height)`` for a video request.

    ``total_duration_ms`` is ``None`` when duration was not provided/measured
    so callers distinguish unknown duration from an explicit zero.
    """
    base = params or VideoRequestParams()
    count = min(max(int(base.count), 0), USAGE_QUANTITY_MAX)
    total_duration_ms: Optional[int] = None
    if base.duration_ms is not None:
        per_clip_ms = min(max(int(base.duration_ms), 0), USAGE_QUANTITY_MAX)
        total_duration_ms = min(count * per_clip_ms, USAGE_QUANTITY_MAX)

    width = _valid_dimension(base.width)
    height = _valid_dimension(base.height)
    if width is None or height is None:
        width, height = None, None
    return count, total_duration_ms, width, height


def bounded_video_job_key(
    raw_job_key: Optional[str], model_route_id: Optional[int] = None
) -> Optional[str]:
    """Normalize, route-scope, and bound a video job deduplication key to 255 chars."""
    if not raw_job_key:
        return None
    key = raw_job_key.strip()
    if not key:
        return None
    prefix = f"{model_route_id or 0}:"
    scoped = key if key.startswith(prefix) else f"{prefix}{key}"
    if len(scoped) <= VIDEO_JOB_KEY_MAX_LEN:
        return scoped
    digest = hashlib.sha256(scoped.encode("utf-8")).hexdigest()
    return f"{prefix}sha256:{digest}"


def video_ms_to_seconds(duration_ms: Optional[int]) -> float:
    """Convert stored millisecond video duration to seconds (2 decimal places)."""
    if not duration_ms or duration_ms <= 0:
        return 0.0
    return round(duration_ms / 1000.0, 2)


def video_ms_to_optional_seconds(duration_ms: Optional[int]) -> Optional[float]:
    """Convert nullable per-request millisecond duration to seconds or ``None``."""
    if duration_ms is None:
        return None
    if duration_ms <= 0:
        return 0.0
    return round(duration_ms / 1000.0, 2)
