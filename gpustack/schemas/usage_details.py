"""Per-request usage detail (audit) list, meta and export payloads.

The token breakdown (``/usage/breakdown``) aggregates ``model_usages``; these
types describe its sibling — one row per request from
``model_usage_details`` / ``model_usage_details_archive`` — which is what
quota reconciliation and billing audits read. The two share ``scope``
semantics and the date-range validation, but not the filter shape: a detail
row IS the entity, so filters are plain ids rather than the breakdown's
``identity`` snapshots.
"""

from datetime import date as Date, datetime
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

from gpustack.schemas.common import Pagination
from gpustack.schemas.model_usage import OperationEnum
from gpustack.schemas.model_usage_details import USAGE_STATUS_CODES
from gpustack.schemas.usage import (
    USAGE_EXPORT_FORMAT_XLSX,
    USAGE_EXPORT_FORMATS,
    USAGE_EXPORT_SPLITS,
    USAGE_SCOPE_ALL,
    USAGE_SCOPES,
    usage_date_range_error,
)


class UsageDetailsScopeParams(BaseModel):
    """The date range and scope every details endpoint shares.

    ``start_date`` / ``end_date`` bound the ``date`` column on BOTH the hot
    and the archive table, and are required: without a bound a list would
    sort the whole audit history, which grows by one row per request. The
    filter-options endpoint takes these alone — it derives the options, so
    accepting them as inputs would only hide every option but the selected.
    """

    start_date: Date
    end_date: Date
    # Same meaning as the breakdown for those who may read this list —
    # platform admins and Org owners; anyone else is refused. ``all`` is the
    # current Org's rows (every Org's, for a platform admin without a pinned
    # one), ``self`` the caller's own.
    scope: str = USAGE_SCOPE_ALL

    @field_validator("end_date")
    @classmethod
    def validate_date_range(cls, value: Date, info) -> Date:
        if error := usage_date_range_error(info.data.get("start_date"), value):
            raise ValueError(error)
        return value

    @field_validator("scope")
    @classmethod
    def validate_scope(cls, value: str) -> str:
        if value not in USAGE_SCOPES:
            raise ValueError(f"Unsupported scope: {value}")
        return value


class UsageDetailsFilters(UsageDetailsScopeParams):
    """The entity filters the list and the export narrow the rows with."""

    route_id: Optional[int] = None
    api_key_id: Optional[int] = None
    # Only meaningful in ``all`` scope; rejected in ``self`` scope.
    user_id: Optional[int] = None
    # Exact match on the gateway's ``x-request-id`` — the id a user quotes
    # to ask about one request.
    request_id: Optional[str] = None
    operation: Optional[OperationEnum] = None
    status_code: Optional[int] = None

    @field_validator("status_code")
    @classmethod
    def validate_status_code(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and value not in USAGE_STATUS_CODES:
            raise ValueError(
                f"Unsupported status_code: {value}. Expected one of: "
                f"{', '.join(str(code) for code in USAGE_STATUS_CODES)}"
            )
        return value

    @field_validator("request_id")
    @classmethod
    def validate_request_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("request_id must not be blank")
        return value.strip()


class UsageDetailsListParams(UsageDetailsFilters):
    page: int = 1
    perPage: int = 20

    @field_validator("page")
    @classmethod
    def validate_page(cls, value: int) -> int:
        if value < 1:
            raise ValueError("page must be a positive number")
        return value

    @field_validator("perPage")
    @classmethod
    def validate_per_page(cls, value: int) -> int:
        # Rows are per-request, so the abuse ceiling is tighter than the
        # breakdown's, but still generous enough for a dense audit table.
        if value < 1 or value > 1000:
            raise ValueError("perPage must be between 1 and 1000")
        return value


class UsageDetailsEntity(BaseModel):
    """One referenced entity on a detail row.

    ``id`` is the stable key (FK-less, so it survives the entity's deletion);
    ``name`` is the row's display snapshot, or the live name when one still
    resolves. ``deleted`` is resolved live so the client can tag it.
    """

    id: int
    name: Optional[str] = None
    user_id: Optional[int] = None
    user_name: Optional[str] = None
    # API keys only: the key's public identifier (what the bearer presents),
    # carried so the audit page can show the same label the Usage page does.
    # Never the secret.
    access_key: Optional[str] = None
    deleted: bool = False


class UsageDetailsItem(BaseModel):
    id: int
    # When the request finished (``completed_at``), or when the row was
    # written when the proxy reported no completion stamp.
    time: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    # ``completed_at - started_at`` in milliseconds; ``None`` when either
    # stamp is missing rather than a number computed from one of them.
    duration_ms: Optional[int] = None
    status_code: int
    completed: bool
    request_id: Optional[str] = None
    upstream_response_id: Optional[str] = None
    operation: Optional[OperationEnum] = None
    model_id: Optional[int] = None
    model_name: str
    route: Optional[UsageDetailsEntity] = None
    api_key: Optional[UsageDetailsEntity] = None
    user: Optional[UsageDetailsEntity] = None
    # The consumer tenant (the API key's owner Org). ``None`` for keyless
    # direct traffic, which has no consumer to attribute.
    organization: Optional[UsageDetailsEntity] = None
    provider_name: Optional[str] = None
    provider_type: Optional[str] = None
    cluster_name: Optional[str] = None
    input_tokens: int = 0
    input_cached_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    ttft_ms: Optional[int] = None
    # Whether the row was read from the archive table — i.e. it is past the
    # hot-table retention window.
    archived: bool = False


class UsageDetailsSummary(BaseModel):
    """Totals over the whole filtered set (not the current page).

    ``requests`` doubles as the pagination total; ``failed_requests`` is the
    ``status_code != 200`` share, which is the number a billing reconciliation
    wants next to the token sums.
    """

    requests: int = 0
    failed_requests: int = 0
    input_tokens: int = 0
    input_cached_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class UsageDetailsResponse(BaseModel):
    pagination: Pagination
    summary: UsageDetailsSummary
    items: List[UsageDetailsItem]


class UsageDetailsMetaResponse(BaseModel):
    """Filter options for the audit page.

    Derived from the rows the caller can see in the requested date range, so
    an option never promises rows the list would then refuse to show.
    ``users`` is offered in ``all`` scope only, mirroring the breakdown.
    """

    routes: List[UsageDetailsEntity] = Field(default_factory=list)
    api_keys: List[UsageDetailsEntity] = Field(default_factory=list)
    users: List[UsageDetailsEntity] = Field(default_factory=list)
    status_codes: List[int] = Field(default_factory=lambda: list(USAGE_STATUS_CODES))


class UsageDetailsExportRequest(UsageDetailsFilters):
    """``/details/export`` and ``/details/export/estimate`` payload.

    Same filters as the list, so the file and the page come from one
    predicate. ``format`` / ``split`` carry the meaning they have on
    :class:`gpustack.schemas.usage.UsageExportShape`; a detail export is
    always a single table, so the sheet knobs are not repeated here.
    """

    format: str = USAGE_EXPORT_FORMAT_XLSX
    split: Optional[str] = None

    @field_validator("format")
    @classmethod
    def validate_format(cls, value: str) -> str:
        if value not in USAGE_EXPORT_FORMATS:
            raise ValueError(
                f"Unsupported format: {value}. "
                f"Expected one of: {', '.join(sorted(USAGE_EXPORT_FORMATS))}"
            )
        return value

    @field_validator("split")
    @classmethod
    def validate_split(cls, value: Optional[str]) -> Optional[str]:
        # An unrecognized value must not read as "no split": the caller asked
        # for a way around the row limit and would otherwise get a plain
        # over-limit refusal with nothing pointing at the word it sent.
        if value is not None and value not in USAGE_EXPORT_SPLITS:
            raise ValueError(f"Unsupported split: {value}")
        return value
