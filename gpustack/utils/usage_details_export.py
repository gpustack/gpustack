"""Column definitions and row flattening for the usage-details export.

Same contract as ``usage_export``: the file's schema is defined here on the
server and versioned with the API, never derived from whatever columns the
audit table renders. A detail export is one row per request, so every entity
expands to ``<dim>_id`` / ``<dim>_name`` (the ``id`` being the only stable
join key once an entity is renamed or deleted), and every number is written
raw so a reconciliation script can sum it.

The row builder takes the same :class:`UsageDetailsItem` the list endpoint
returns, so an exported number is produced by exactly the code that produced
the one on screen.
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
from gpustack.schemas.usage_details import UsageDetailsItem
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
    # An image request is metered here instead of in tokens; the titles are
    # the breakdown export's, so the two files line up.
    (USAGE_METRIC_IMAGE_COUNT, export_column_title(USAGE_METRIC_IMAGE_COUNT)),
    (USAGE_METRIC_IMAGE_PIXELS, export_column_title(USAGE_METRIC_IMAGE_PIXELS)),
    ("provider_name", "Provider"),
    ("cluster_name", "Cluster"),
    ("archived", "Archived"),
)


def details_export_column_keys() -> List[str]:
    """The machine keys behind the header row, in file order."""
    return [key for key, _ in DETAILS_EXPORT_COLUMNS]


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
        "provider_name": item.provider_name,
        "cluster_name": item.cluster_name,
        "archived": item.archived,
    }
    return [values[key] for key in details_export_column_keys()]
