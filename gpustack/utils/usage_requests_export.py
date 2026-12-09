"""Column definitions and row flattening for a user's own-requests export.

Same contract as ``usage_details_export`` — the file's schema is defined on
the server and versioned with the API — over the own-requests item, so the
file carries exactly what the page shows and nothing the page withholds. It
does not reuse the audit export's columns and strike some out: a column
added there would then reach this file by default.
"""

import json
from typing import Any, Dict, List, Optional, Sequence

from gpustack.schemas.usage import (
    USAGE_METRIC_IMAGE_COUNT,
    USAGE_METRIC_IMAGE_PIXELS,
    USAGE_METRIC_INPUT_CACHED_TOKENS,
    USAGE_METRIC_INPUT_TOKENS,
    USAGE_METRIC_OUTPUT_TOKENS,
    USAGE_METRIC_TOTAL_TOKENS,
)
from gpustack.schemas.usage_requests import UsageRequestItem
from gpustack.utils.usage_export import export_column_title

# Sheet key: names the CSV member / worksheet (``usage_requests_by_<key>``).
REQUESTS_EXPORT_SHEET_KEY = "requests"

# Machine key → file header, in file order. Metric titles are the token
# export's, so a reader lines the columns up across files.
REQUESTS_EXPORT_COLUMNS = (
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
    ("model", "Model"),
    ("api_key_id", "API Key ID"),
    ("api_key_name", "API Key"),
    (USAGE_METRIC_INPUT_TOKENS, export_column_title(USAGE_METRIC_INPUT_TOKENS)),
    (
        USAGE_METRIC_INPUT_CACHED_TOKENS,
        export_column_title(USAGE_METRIC_INPUT_CACHED_TOKENS),
    ),
    (USAGE_METRIC_OUTPUT_TOKENS, export_column_title(USAGE_METRIC_OUTPUT_TOKENS)),
    (USAGE_METRIC_TOTAL_TOKENS, export_column_title(USAGE_METRIC_TOTAL_TOKENS)),
    (USAGE_METRIC_IMAGE_COUNT, export_column_title(USAGE_METRIC_IMAGE_COUNT)),
    (USAGE_METRIC_IMAGE_PIXELS, export_column_title(USAGE_METRIC_IMAGE_PIXELS)),
)


def requests_export_column_keys() -> List[str]:
    """The machine keys behind the header row, in file order."""
    return [key for key, _ in REQUESTS_EXPORT_COLUMNS]


def build_requests_export_columns() -> List[str]:
    """The header row, in file order."""
    return [title for _, title in REQUESTS_EXPORT_COLUMNS]


def _tags_cell(tags: Dict[str, str]) -> Optional[str]:
    """The tags as one compact JSON document with sorted keys — the audit
    export's cell, so a consumer parses the two files the same way."""
    if not tags:
        return None
    return json.dumps(tags, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def requests_export_row(item: UsageRequestItem) -> Sequence[Any]:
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
        "tags": _tags_cell(item.tags),
        "duration_ms": item.duration_ms,
        "ttft_ms": item.ttft_ms,
        "model": item.model,
        "api_key_id": item.api_key.id if item.api_key is not None else None,
        "api_key_name": item.api_key.name if item.api_key is not None else None,
        USAGE_METRIC_INPUT_TOKENS: item.input_tokens,
        USAGE_METRIC_INPUT_CACHED_TOKENS: item.input_cached_tokens,
        USAGE_METRIC_OUTPUT_TOKENS: item.output_tokens,
        USAGE_METRIC_TOTAL_TOKENS: item.total_tokens,
        USAGE_METRIC_IMAGE_COUNT: item.image_count,
        USAGE_METRIC_IMAGE_PIXELS: item.image_pixels,
    }
    return [values[key] for key in requests_export_column_keys()]
