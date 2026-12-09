"""A user's own requests: the list, its filter options and its export.

The audit list (``/usage/details``) is a management view over every request
an Org made: it names the API key behind each call, the route that was asked
for and the provider or cluster that answered. This is the other reader of
the same rows — the requests a user themselves sent — and it has its own
types on purpose.

Had it reused the audit item and blanked fields at runtime, every field later
added to the audit item would reach every user by default. Here a field
reaches a user only by being written into these models, so the pair of
schemas is the whole definition of what a user may see of their own traffic.
"""

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gpustack.schemas.common import Pagination
from gpustack.schemas.model_usage import OperationEnum
from gpustack.schemas.usage import (
    USAGE_EXPORT_FORMAT_XLSX,
    USAGE_SCOPE_SELF,
)
from gpustack.schemas.usage_details import (
    ExportShapeValidators,
    RequestAttributeValidators,
    UsageDetailsScopeParams,
    UsageDetailsSummary,
    UsageDetailsTagOption,
)


class UsageRequestsParams(UsageDetailsScopeParams):
    """The date range every own-requests endpoint shares.

    ``scope`` is not a choice here: the rows are the caller's own, always, so
    the parameter is pinned to ``self`` and any other value is refused. An
    unknown parameter is refused too — a reader this narrow should not accept
    a filter it then ignores.
    """

    model_config = ConfigDict(extra="forbid")

    scope: str = USAGE_SCOPE_SELF

    @field_validator("scope")
    @classmethod
    def validate_scope_is_self(cls, value: str) -> str:
        if value != USAGE_SCOPE_SELF:
            raise ValueError("scope is always self on this endpoint")
        return value


class UsageRequestsFilters(UsageRequestsParams, RequestAttributeValidators):
    """What a user narrows their own requests with.

    The request's own attributes are the audit list's, validated the same
    way. What is left out is what describes somebody else's request or the
    deployment behind it — another user, the route, the provider, the
    cluster — and ``extra="forbid"`` makes each of those a 422 rather than a
    silently ignored parameter.
    """

    # One of the caller's own keys.
    api_key_id: Optional[int] = None
    # The model as the list shows it: the name the caller addressed, which is
    # the route's for a routed call and the deployment's for a direct one.
    model_name: Optional[str] = None
    # Exact match on the gateway's ``x-request-id``.
    request_id: Optional[str] = None
    operation: Optional[OperationEnum] = None
    status_code: Optional[int] = None
    # The outcome by class: ``success`` is 2xx, ``failure`` anything from 4xx
    # up. Intersects with ``status_code``.
    status: Optional[str] = None
    request_path: Optional[str] = None
    request_method: Optional[str] = None
    # One tag to match, both halves together; the value may be a glob.
    tag_key: Optional[str] = None
    tag_value: Optional[str] = None

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value.strip():
            raise ValueError("model_name must not be blank")
        return value.strip() if value is not None else None


class UsageRequestsListParams(UsageRequestsFilters):
    page: int = Field(default=1, ge=1)
    perPage: int = Field(default=20, ge=1, le=1000)


class UsageRequestKey(BaseModel):
    """The caller's own API key a request was made with.

    Its id and name only: never the access key, which is a credential
    fragment, and not the user it belongs to, who is the caller.
    """

    id: int
    name: Optional[str] = None
    deleted: bool = False


class UsageRequestItem(BaseModel):
    """One of the caller's own requests.

    Everything here the caller sent or was handed back: the ids, the
    endpoint, the outcome, what it consumed. What a row also carries and
    this deliberately leaves out is the serving side (the deployment,
    provider and cluster behind the name that was asked for), the consumer
    tenant and the user, and the key's access key.
    """

    request_id: Optional[str] = None
    upstream_response_id: Optional[str] = None
    # When the request finished, or when the row was written.
    time: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    # ``completed_at - started_at`` in milliseconds; ``None`` when either
    # stamp is missing.
    duration_ms: Optional[int] = None
    # ``200`` succeeded, ``500`` did not.
    status_code: int
    completed: bool
    operation: Optional[OperationEnum] = None
    request_path: Optional[str] = None
    request_method: Optional[str] = None
    # The attribution headers the caller sent (the configured
    # ``attributionHeaders``).
    tags: Dict[str, str] = Field(default_factory=dict)
    # The name the caller addressed, as the list and its filter show it.
    model: str
    api_key: Optional[UsageRequestKey] = None
    input_tokens: int = 0
    input_cached_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    # An image request is metered in these rather than in tokens.
    image_count: int = 0
    image_pixels: int = 0
    # Streaming only; null on the non-streaming path.
    ttft_ms: Optional[int] = None


class UsageRequestsResponse(BaseModel):
    pagination: Pagination
    # Totals are the caller's own; there is nothing in them to mask.
    summary: UsageDetailsSummary
    items: List[UsageRequestItem]


class UsageRequestsMeta(BaseModel):
    """Filter options, derived from the caller's own rows in the date range."""

    api_keys: List[UsageRequestKey] = Field(default_factory=list)
    # The names the list shows, which is what ``model_name`` filters on.
    models: List[str] = Field(default_factory=list)
    status_codes: List[int] = Field(default_factory=list)
    tags: List[UsageDetailsTagOption] = Field(default_factory=list)


class UsageRequestsExportRequest(UsageRequestsFilters, ExportShapeValidators):
    """``/requests/export`` and ``/requests/export/estimate`` payload."""

    format: str = USAGE_EXPORT_FORMAT_XLSX
    split: Optional[str] = None
