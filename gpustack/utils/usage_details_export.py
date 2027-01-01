"""Column definitions and row flattening for the usage-details export.

Same contract as ``usage_export``: the file's schema is defined here on the
server and versioned with the API, never derived from whatever columns the
audit table renders. A detail export is one row per request, so every entity
expands to ``<dim>_id`` / ``<dim>_name`` (the ``id`` being the only stable
join key once an entity is renamed or deleted), and every number is written
raw so a reconciliation script can sum it.

The module exposes both ``details_export_row`` (from a :class:`UsageDetailsItem`)
and ``details_export_row_from_record`` (directly from a projected query row
using the same field rules), so streaming exports match the audit list without
per-row Pydantic instantiation.
"""

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from gpustack.schemas.audio import audio_ms_to_optional_seconds
from gpustack.schemas.model_usage import OperationEnum
from gpustack.schemas.usage import (
    USAGE_METRIC_AUDIO_CHARACTERS,
    USAGE_METRIC_AUDIO_SECONDS,
    USAGE_METRIC_IMAGE_COUNT,
    USAGE_METRIC_IMAGE_PIXELS,
    USAGE_METRIC_INPUT_CACHED_TOKENS,
    USAGE_METRIC_INPUT_TOKENS,
    USAGE_METRIC_OUTPUT_TOKENS,
    USAGE_METRIC_TOTAL_TOKENS,
    USAGE_METRIC_VIDEO_COUNT,
    USAGE_METRIC_VIDEO_SECONDS,
)
from gpustack.schemas.usage_details import UsageDetailsItem
from gpustack.schemas.videos import video_ms_to_optional_seconds
from gpustack.utils.usage_export import export_column_title

# Sheet key: names the CSV member / worksheet and matches the family the
# other usage exports use (``usage_by_<key>_<dates>``).
DETAILS_EXPORT_SHEET_KEY = "details"

# Machine key → file header, in file order. Metric titles reuse the token
# export's vocabulary so a reader lines the columns up across both files.
DETAILS_EXPORT_COLUMNS = (
    ("time", "Time"),
    ("request_id", "Request ID"),
    ("upstream_response_id", "Response ID"),
    ("status_code", "Status Code"),
    ("completed", "Completed"),
    ("operation", "Operation"),
    ("request_method", "Method"),
    ("request_path", "Request Path"),
    ("tags", "Tags"),
    ("duration_ms", "Duration (ms)"),
    ("ttft_ms", "TTFT (ms)"),
    ("model_name", "Deployment"),
    ("route_id", "Model ID"),
    ("route_name", "Model"),
    ("organization_id", "Organization ID"),
    ("organization_name", "Organization"),
    ("user_id", "User ID"),
    ("user_name", "User"),
    ("api_key_id", "API Key ID"),
    ("api_key_name", "API Key"),
    (USAGE_METRIC_INPUT_TOKENS, export_column_title(USAGE_METRIC_INPUT_TOKENS)),
    (
        USAGE_METRIC_INPUT_CACHED_TOKENS,
        export_column_title(USAGE_METRIC_INPUT_CACHED_TOKENS),
    ),
    (USAGE_METRIC_OUTPUT_TOKENS, export_column_title(USAGE_METRIC_OUTPUT_TOKENS)),
    (USAGE_METRIC_TOTAL_TOKENS, export_column_title(USAGE_METRIC_TOTAL_TOKENS)),
    # Media requests are metered here instead of in tokens; metric titles
    # reuse the breakdown export's vocabulary so both files line up.
    (USAGE_METRIC_IMAGE_COUNT, export_column_title(USAGE_METRIC_IMAGE_COUNT)),
    (USAGE_METRIC_IMAGE_PIXELS, export_column_title(USAGE_METRIC_IMAGE_PIXELS)),
    (USAGE_METRIC_VIDEO_COUNT, export_column_title(USAGE_METRIC_VIDEO_COUNT)),
    (USAGE_METRIC_VIDEO_SECONDS, export_column_title(USAGE_METRIC_VIDEO_SECONDS)),
    ("video_width", "Video Width"),
    ("video_height", "Video Height"),
    (
        USAGE_METRIC_AUDIO_CHARACTERS,
        export_column_title(USAGE_METRIC_AUDIO_CHARACTERS),
    ),
    (USAGE_METRIC_AUDIO_SECONDS, export_column_title(USAGE_METRIC_AUDIO_SECONDS)),
    ("provider_name", "Provider"),
    ("cluster_name", "Cluster"),
    ("archived", "Archived"),
)


_DETAILS_EXPORT_COLUMN_KEYS = tuple(key for key, _ in DETAILS_EXPORT_COLUMNS)
_OPERATION_BY_LABEL: Dict[str, OperationEnum] = {
    **OperationEnum.__members__,
    **{member.value: member for member in OperationEnum},
}


def operation_from_label(label: Any) -> Optional[OperationEnum]:
    """Resolve a projected operation column value to an ``OperationEnum`` member.

    A row read through a SQL cast carries the member's name as text; one read
    directly carries the enum value or member itself. An unknown label stays
    ``None`` rather than failing the request or export.
    """
    if label is None or isinstance(label, OperationEnum):
        return label
    return _OPERATION_BY_LABEL.get(str(label))


def has_legacy_video_signal(
    media_pixels: int,
    output_duration_ms: Optional[int],
    media_width: Optional[int],
    media_height: Optional[int],
) -> bool:
    """Return True when a legacy ``operation IS NULL`` row carries video signals.

    Shared by per-row mappers and details summary aggregation so legacy
    ``operation IS NULL`` rows are classified consistently across endpoints.
    """
    return media_pixels == 0 and (
        (output_duration_ms is not None and output_duration_ms > 0)
        or (media_width is not None and media_height is not None)
    )


def media_fields_from_row(
    row: Any,
    operation: Optional[OperationEnum],
) -> Tuple[
    int,
    int,
    int,
    Optional[float],
    Optional[int],
    Optional[int],
    int,
    Optional[float],
]:
    """Map generic physical-unit columns on a detail row to semantic API fields.

    Returns ``(image_count, image_pixels, video_count, video_seconds,
    video_width, video_height, audio_characters, audio_seconds)``.
    """
    media_count = int(getattr(row, "media_count", 0) or 0)
    media_pixels = int(getattr(row, "media_pixels", 0) or 0)
    output_duration_ms = getattr(row, "output_duration_ms", None)
    input_duration_ms = getattr(row, "input_duration_ms", None)
    input_characters = int(getattr(row, "input_characters", 0) or 0)
    media_width = getattr(row, "media_width", None)
    media_height = getattr(row, "media_height", None)

    if operation == OperationEnum.IMAGE_GENERATION:
        return (media_count, media_pixels, 0, None, None, None, 0, None)
    if operation == OperationEnum.VIDEO_GENERATION:
        return (
            0,
            0,
            media_count,
            video_ms_to_optional_seconds(output_duration_ms),
            media_width,
            media_height,
            0,
            None,
        )
    if operation == OperationEnum.AUDIO_SPEECH:
        return (0, 0, 0, None, None, None, input_characters, None)
    if operation == OperationEnum.AUDIO_TRANSCRIPTION:
        return (
            0,
            0,
            0,
            None,
            None,
            None,
            0,
            audio_ms_to_optional_seconds(input_duration_ms),
        )
    # Conservative fallback for rows whose operation is NULL/unclassified.
    # Pre-upgrade rows only ever carried image columns (including size=auto
    # rows where media_pixels is 0 while media_count remains authoritative).
    has_video_signal = has_legacy_video_signal(
        media_pixels, output_duration_ms, media_width, media_height
    )
    return (
        0 if has_video_signal else media_count,
        media_pixels,
        media_count if has_video_signal else 0,
        video_ms_to_optional_seconds(output_duration_ms),
        media_width if has_video_signal else None,
        media_height if has_video_signal else None,
        input_characters,
        audio_ms_to_optional_seconds(input_duration_ms),
    )


def duration_ms(started_at: Any, completed_at: Any) -> Optional[int]:
    """Elapsed request time in milliseconds, or ``None`` if either bound is absent."""
    if started_at is None or completed_at is None:
        return None
    return int((completed_at - started_at).total_seconds() * 1000)


def details_export_column_keys() -> List[str]:
    """The machine keys behind the header row, in file order."""
    return list(_DETAILS_EXPORT_COLUMN_KEYS)


def build_details_export_columns() -> List[str]:
    """The header row, in file order."""
    return [title for _, title in DETAILS_EXPORT_COLUMNS]


def _entity_value(item: UsageDetailsItem, entity_attr: str, field: str) -> Any:
    entity = getattr(item, entity_attr, None)
    if entity is None:
        return None
    return getattr(entity, field, None)


def _tags_cell(tags: Dict[str, str]) -> Optional[str]:
    """The tags as one compact JSON document with sorted keys, or an empty
    cell when the request carried none — so two rows with the same tags
    compare equal as text and a consumer parses one cell, not N columns."""
    if not tags:
        return None
    return json.dumps(tags, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def details_export_row(item: UsageDetailsItem) -> Sequence[Any]:
    """Flatten one item into file-column order.

    Datetimes are passed through as datetimes (the writers format them);
    ``operation`` as its enum value so the cell never carries the Python
    ``OperationEnum.`` repr.
    """
    operation = item.operation
    values: Dict[str, Any] = {
        "time": item.time,
        "request_id": item.request_id,
        "upstream_response_id": item.upstream_response_id,
        "status_code": item.status_code,
        "completed": item.completed,
        "operation": getattr(operation, "value", operation),
        "request_path": item.request_path,
        "request_method": item.request_method,
        # One cell holding the whole object: the keys are whatever the
        # operator configured, so a column per key is not possible here, and
        # a JSON document is what a script consuming the file can read.
        "tags": _tags_cell(item.tags),
        "duration_ms": item.duration_ms,
        "ttft_ms": item.ttft_ms,
        "model_name": item.model_name,
        "route_id": _entity_value(item, "route", "id"),
        "route_name": _entity_value(item, "route", "name"),
        "organization_id": _entity_value(item, "organization", "id"),
        "organization_name": _entity_value(item, "organization", "name"),
        "user_id": _entity_value(item, "user", "id"),
        "user_name": _entity_value(item, "user", "name"),
        "api_key_id": _entity_value(item, "api_key", "id"),
        "api_key_name": _entity_value(item, "api_key", "name"),
        USAGE_METRIC_INPUT_TOKENS: item.input_tokens,
        USAGE_METRIC_INPUT_CACHED_TOKENS: item.input_cached_tokens,
        USAGE_METRIC_OUTPUT_TOKENS: item.output_tokens,
        USAGE_METRIC_TOTAL_TOKENS: item.total_tokens,
        USAGE_METRIC_IMAGE_COUNT: item.image_count,
        USAGE_METRIC_IMAGE_PIXELS: item.image_pixels,
        USAGE_METRIC_VIDEO_COUNT: item.video_count,
        USAGE_METRIC_VIDEO_SECONDS: item.video_seconds,
        "video_width": item.video_width,
        "video_height": item.video_height,
        USAGE_METRIC_AUDIO_CHARACTERS: item.audio_characters,
        USAGE_METRIC_AUDIO_SECONDS: item.audio_seconds,
        "provider_name": item.provider_name,
        "cluster_name": item.cluster_name,
        "archived": item.archived,
    }
    return [values[key] for key in _DETAILS_EXPORT_COLUMN_KEYS]


def details_export_row_from_record(
    row: Any, org_info_by_id: Dict[int, tuple]
) -> Tuple[Any, ...]:
    """Flatten one projected usage-detail row directly into export column order.

    Produces the same values as ``details_export_row(_build_item(...))``
    without per-row Pydantic model instantiation or live entity-deletion
    lookups that the export schema does not include.
    """
    prompt_tokens = int(row.prompt_token_count or 0)
    completion_tokens = int(row.completion_token_count or 0)
    operation = operation_from_label(row.operation)
    (
        image_count,
        image_pixels,
        video_count,
        video_seconds,
        video_width,
        video_height,
        audio_characters,
        audio_seconds,
    ) = media_fields_from_row(row, operation)
    route_id = row.model_route_id
    consumer_id = row.consumer_principal_id
    live_org = org_info_by_id.get(consumer_id) if consumer_id is not None else None
    user_id = row.user_id
    api_key_id = row.api_key_id
    return (
        row.request_time,
        row.request_id,
        row.upstream_response_id,
        row.status_code,
        bool(row.completed),
        operation.value if operation is not None else None,
        row.request_method,
        row.request_path,
        _tags_cell(row.tags),
        duration_ms(row.started_at, row.completed_at),
        row.ttft_ms,
        row.model_name,
        route_id,
        row.model_route_name if route_id is not None else None,
        consumer_id,
        live_org[0] if live_org else None,
        user_id,
        row.user_name if user_id is not None else None,
        api_key_id,
        row.api_key_name if api_key_id is not None else None,
        prompt_tokens,
        int(row.prompt_cached_token_count or 0),
        completion_tokens,
        prompt_tokens + completion_tokens,
        image_count,
        image_pixels,
        video_count,
        video_seconds,
        video_width,
        video_height,
        audio_characters,
        audio_seconds,
        row.provider_name,
        row.cluster_name,
        bool(row.archived),
    )
