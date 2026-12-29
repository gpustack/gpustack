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
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from gpustack.schemas.common import DatabaseId, Pagination
from gpustack.schemas.model_usage import OperationEnum
from gpustack.schemas.model_usage_details import (
    USAGE_DETAILS_STATUSES,
    USAGE_STATUS_CODE_MAX,
    USAGE_STATUS_CODE_MIN,
    USAGE_STATUS_OK,
)
from gpustack.schemas.usage import (
    USAGE_EXPORT_FORMAT_XLSX,
    USAGE_EXPORT_FORMATS,
    USAGE_EXPORT_SPLITS,
    USAGE_SCOPE_ALL,
    USAGE_SCOPES,
    usage_date_range_error,
)


class UsageDateRangeParams(BaseModel):
    """The required date range every per-request read is bounded by.

    ``start_date`` / ``end_date`` bound the ``date`` column on BOTH the hot
    and the archive table, and are required: without a bound a list would
    sort the whole audit history, which grows by one row per request. The
    filter-options endpoints take these alone — they derive the options, so
    accepting them as inputs would only hide every option but the selected.

    No ``scope`` here: a reader whose rows are always the caller's own
    inherits this and refuses the parameter, rather than accepting a value
    it would ignore (see ``gpustack.schemas.usage_requests``).
    """

    start_date: Date
    end_date: Date

    @field_validator("end_date")
    @classmethod
    def validate_date_range(cls, value: Date, info) -> Date:
        if error := usage_date_range_error(info.data.get("start_date"), value):
            raise ValueError(error)
        return value


class UsageDetailsScopeParams(UsageDateRangeParams):
    """The date range and the scope every details endpoint shares.

    Same meaning as the breakdown for those who may read this list —
    platform admins and Org owners; anyone else is refused. ``all`` is the
    current Org's rows (every Org's, for a platform admin without a pinned
    one), ``self`` the caller's own.
    """

    scope: str = USAGE_SCOPE_ALL

    @field_validator("scope")
    @classmethod
    def validate_scope(cls, value: str) -> str:
        if value not in USAGE_SCOPES:
            raise ValueError(f"Unsupported scope: {value}")
        return value


class RequestAttributeValidators:
    """Validation for the filters that describe the request itself.

    A plain mixin, so a reader over the same rows offers the same filters
    with the same rules without inheriting the audit list's entity filters.
    See ``gpustack.schemas.usage_requests``.
    """

    @model_validator(mode="after")
    def validate_tag_pair(self) -> "UsageDetailsFilters":
        if (self.tag_key is None) != (self.tag_value is None):
            raise ValueError("tag_key and tag_value must be given together")
        if self.tag_key is not None and not self.tag_key.strip():
            raise ValueError("tag_key must not be blank")
        return self

    @field_validator("status_code")
    @classmethod
    def validate_status_code(cls, value: Optional[int]) -> Optional[int]:
        if (
            value is not None
            and value != USAGE_STATUS_OK
            and not (USAGE_STATUS_CODE_MIN <= value <= USAGE_STATUS_CODE_MAX)
        ):
            raise ValueError(
                f"Unsupported status_code: {value}. Expected "
                f"{USAGE_STATUS_OK} or an HTTP error status between "
                f"{USAGE_STATUS_CODE_MIN} and {USAGE_STATUS_CODE_MAX}."
            )
        return value

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and value not in USAGE_DETAILS_STATUSES:
            raise ValueError(
                f"Unsupported status: {value}. Expected one of: "
                f"{', '.join(USAGE_DETAILS_STATUSES)}"
            )
        return value

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value.strip():
            raise ValueError("model_name must not be blank")
        return value.strip() if value is not None else None

    @field_validator("request_path")
    @classmethod
    def validate_request_path(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        return value.strip()

    @field_validator("request_method")
    @classmethod
    def validate_request_method(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        return value.strip().upper()

    @field_validator("request_id")
    @classmethod
    def validate_request_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("request_id must not be blank")
        return value.strip()


class ExportShapeValidators:
    """Validation for ``format`` / ``split`` on a single-table export."""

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


class UsageDetailsFilters(UsageDetailsScopeParams, RequestAttributeValidators):
    """The entity filters the list and the export narrow the rows with."""

    route_id: Optional[DatabaseId] = None
    api_key_id: Optional[DatabaseId] = None
    # Only meaningful in ``all`` scope; rejected in ``self`` scope.
    user_id: Optional[DatabaseId] = None
    # The deployment that served the request, by its name snapshot. The id
    # is optional on the row (a provider may be served without one), so the
    # name is the key that is always present.
    model_name: Optional[str] = None
    # The external provider, if the route fell through to one.
    provider_id: Optional[DatabaseId] = None
    cluster_id: Optional[DatabaseId] = None
    # Exact match on the gateway's ``x-request-id`` — the id a user quotes
    # to ask about one request.
    request_id: Optional[str] = None
    operation: Optional[List[OperationEnum]] = None

    @field_validator("operation", mode="before")
    @classmethod
    def _coerce_operation_list(cls, value):
        if value is None or isinstance(value, list):
            return value
        if isinstance(value, (tuple, set)):
            return list(value)
        return [value]

    status_code: Optional[int] = None
    # The outcome by class rather than by code: ``success`` is 2xx,
    # ``failure`` anything from 4xx up. Intersects with ``status_code``.
    status: Optional[str] = None
    # The request path. ``*`` and ``?`` are glob wildcards (``/v1/*`` for
    # every version-one endpoint); any other value is an exact match. Covers
    # the endpoints ``operation`` does not classify. Blank means "no filter",
    # so a cleared input box is not a query for the empty path.
    request_path: Optional[str] = None
    # The HTTP method (``POST``), upper-cased here so a lower-case value
    # from the caller matches what the gateway stored.
    request_method: Optional[str] = None
    # One tag to match (``tags[tag_key]`` as text against ``tag_value``), for
    # the configured ``attributionHeaders``. ``*`` and ``?`` in the value are
    # glob wildcards; any other value is an exact match. Flat rather than a
    # nested object so the pair travels in a GET query string; both or neither.
    tag_key: Optional[str] = None
    tag_value: Optional[str] = None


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
    # The key's access key is not here: it is half of a bearer credential,
    # and the page names a key by id and name alone.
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
    # The endpoint that was called (``/v1/chat/completions``). Present even
    # when ``operation`` is not: the operation is derived from the path.
    request_path: Optional[str] = None
    # The HTTP method the caller used (``POST``); null on rows recorded
    # before the method was captured.
    request_method: Optional[str] = None
    # Caller-supplied attribution (the configured ``attributionHeaders``),
    # e.g. ``{"user-agent": "curl/8.4.0"}``. Empty when the request carried
    # none of them.
    tags: Dict[str, str] = Field(default_factory=dict)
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
    # Image generation carries no token block: what it consumed is the
    # images it produced and the pixels they cover (width x height summed
    # over the images). Zero on every other request.
    image_count: int = 0
    image_pixels: int = 0
    # Video generation units (total clips, total duration in seconds, and raw
    # pixel dimensions without baked-in resolution tiers).
    video_count: int = 0
    video_seconds: Optional[float] = None
    video_width: Optional[int] = None
    video_height: Optional[int] = None
    # Audio units (TTS input characters and STT audio duration in seconds).
    audio_characters: int = 0
    audio_seconds: Optional[float] = None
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
    # Media units over the same set, named as the breakdown names them.
    image_count: int = 0
    image_pixels: int = 0
    video_count: int = 0
    video_seconds: float = 0.0
    video_unknown_duration_requests: int = 0
    audio_characters: int = 0
    audio_seconds: float = 0.0
    audio_unknown_duration_requests: int = 0


class UsageDetailsResponse(BaseModel):
    pagination: Pagination
    summary: UsageDetailsSummary
    items: List[UsageDetailsItem]


class UsageDetailsTagOption(BaseModel):
    """One ``key: value`` tag pair that appears in the caller's visible rows."""

    key: str
    value: str


class UsageDetailsMetaResponse(BaseModel):
    """Filter options for the audit page.

    Derived from the rows the caller can see in the requested date range, so
    an option never promises rows the list would then refuse to show.
    ``users`` is offered in ``all`` scope only, mirroring the breakdown.
    """

    routes: List[UsageDetailsEntity] = Field(default_factory=list)
    api_keys: List[UsageDetailsEntity] = Field(default_factory=list)
    users: List[UsageDetailsEntity] = Field(default_factory=list)
    status_codes: List[int] = Field(default_factory=list)
    # Deployment names, providers and clusters that appear in the rows; each
    # is also a filter option.
    models: List[str] = Field(default_factory=list)
    providers: List[UsageDetailsEntity] = Field(default_factory=list)
    clusters: List[UsageDetailsEntity] = Field(default_factory=list)
    tags: List[UsageDetailsTagOption] = Field(default_factory=list)
    # ``tags`` is a bounded subset of the pairs in range: the documents are
    # caller-influenced, so one who varies a header on every request would
    # otherwise make the pick-list as long as the history. True when pairs
    # were left out, so the page can say it offers a subset — a tag filter
    # typed by hand still matches every row, the bound is on the options.
    tags_truncated: bool = False


class UsageDetailsExportRequest(UsageDetailsFilters, ExportShapeValidators):
    """``/details/export`` and ``/details/export/estimate`` payload.

    Same filters as the list, so the file and the page come from one
    predicate. ``format`` / ``split`` carry the meaning they have on
    :class:`gpustack.schemas.usage.UsageExportShape`; a detail export is
    always a single table, so the sheet knobs are not repeated here.
    """

    format: str = USAGE_EXPORT_FORMAT_XLSX
    split: Optional[str] = None
