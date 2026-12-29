from datetime import date, datetime
from typing import ClassVar, Dict, Optional

from pydantic import ConfigDict
from sqlalchemy import JSON, BigInteger, Boolean, Column, Integer, String, false
from sqlmodel import Field, SQLModel

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import UTCDateTime
from gpustack.schemas.model_usage import OperationEnum

# The success / fallback outcomes on a usage-detail row: ``200`` for a
# request that succeeded (any 2xx the gateway saw is normalized to it), ``500``
# when the outcome had to be derived from ``completed`` or from a reported
# code that is neither 2xx nor 4xx/5xx. A reported failure keeps its own HTTP
# status (4xx / 5xx); see ``metrics_collector._resolve_status_code``.
USAGE_STATUS_OK = 200
USAGE_STATUS_ERROR = 500
# The failure statuses kept from the gateway and accepted by status filters
# alongside ``USAGE_STATUS_OK``: any other value is not stored on a row.
USAGE_STATUS_CODE_MIN = 400
USAGE_STATUS_CODE_MAX = 599

# The outcome classes the audit page filters by: ``success`` is a 2xx response,
# ``failure`` anything from 4xx up (client refused, upstream error, timeout).
USAGE_STATUS_SUCCESS = "success"
USAGE_STATUS_FAILURE = "failure"
USAGE_DETAILS_STATUSES = (USAGE_STATUS_SUCCESS, USAGE_STATUS_FAILURE)


class ModelUsageDetails(SQLModel, BaseModelMixin, table=True):
    """
    Per-request inference usage audit row.

    Reference id columns (``user_id`` / ``model_id`` / ``model_route_id`` /
    ``provider_id`` / ``cluster_id`` / ``api_key_id``) are plain integers,
    not foreign keys. Audit rows must outlive the entities they describe;
    losing the historical id (which ``SET NULL`` would do on parent delete)
    is a worse audit outcome than losing the live join, so ids stay as
    reported and ``*_name`` columns hold mutable display snapshots
    alongside.

    Relationship to ``ModelUsage``: details and rollup are NOT 1:1 — the
    rollup aggregates many requests per (model, user, key, operation, day)
    into one row, while details preserves every report. They are populated
    from the same ingest path but serve different read patterns:
        * ``ModelUsage``    — dashboard / per-day analytics, FK-friendly
        * ``ModelUsageDetails`` — quota reconciliation / per-request audit,
                                  FK-less so historical ids survive deletes

    Both rows are constructed with the same ``build_model_usage_snapshot``
    keys plus table-specific extras; see that helper's docstring for the
    shared-snapshot contract.
    """

    __tablename__: ClassVar[str] = "model_usage_details"
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    user_name: Optional[str] = Field(default=None)
    model_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    model_name: str = Field(default=...)
    model_route_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    model_route_name: Optional[str] = Field(default=None)
    # Tenant scope snapshot. FK-less for the same audit-survival reason
    # as the other id columns — see class docstring.
    owner_principal_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    # Consumer tenant scope snapshot, denormalized from the API key owner.
    consumer_principal_id: Optional[int] = Field(
        default=None, sa_column=Column(Integer)
    )
    consumer_name: Optional[str] = Field(default=None)
    consumer_principal_kind: Optional[str] = Field(default=None)
    provider_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    provider_name: Optional[str] = Field(default=None)
    provider_type: Optional[str] = Field(default=None)
    cluster_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    cluster_name: Optional[str] = Field(default=None)
    api_key_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    api_key_name: Optional[str] = Field(default=None)
    access_key: Optional[str] = Field(default=None)
    api_key_is_custom: Optional[bool] = Field(default=None)
    date: date
    request_count: int = Field(
        default=1, sa_column=Column(BigInteger, nullable=False, server_default='1')
    )
    prompt_token_count: int = Field(
        default=..., sa_column=Column(BigInteger, nullable=False)
    )
    completion_token_count: int = Field(
        default=..., sa_column=Column(BigInteger, nullable=False)
    )
    prompt_cached_token_count: int = Field(
        default=0, sa_column=Column(BigInteger, nullable=False, default=0)
    )
    # Media generation units, same meaning as on ``ModelUsage``.
    image_count: int = Field(
        default=0,
        sa_column=Column(BigInteger, nullable=False, default=0, server_default='0'),
    )
    image_pixel_count: int = Field(
        default=0,
        sa_column=Column(BigInteger, nullable=False, default=0, server_default='0'),
    )
    # True iff the gateway saw a 2xx response reach its normal terminus
    # (token counts above are authoritative). False means the request either
    # failed (a reported non-2xx) or was interrupted; a report with no
    # reported status and completed=False counts as interrupted, and an
    # interrupted response has its token counts estimated server-side (see
    # ``_estimate_partial_usage``), while a reported failure is left
    # unestimated. Billing reads this to gate per-request charges —
    # image / tts / stt are billed per request and have no token fallback,
    # so a failed or interrupted one must not be charged — and to flag
    # estimated token-billed rows for reconciliation / transparency.
    completed: bool = Field(
        default=False,
        sa_column=Column(Boolean, nullable=False, server_default=false()),
    )
    # Per-request outcome: ``USAGE_STATUS_OK`` (200) for a request that
    # succeeded (any 2xx the gateway saw is normalized to it), the reported
    # 4xx / 5xx HTTP status for one that failed, or ``USAGE_STATUS_ERROR``
    # (500) when the outcome had to be derived from ``completed`` or from a
    # reported code that is neither 2xx nor 4xx/5xx. Keeping a
    # failure's own status lets the audit page tell a missing worker (404)
    # from an upstream error (503) while the success/failure split stays a
    # single ``status_code != 200`` test.
    #
    # Nullable in the database, with no server default: during a rolling
    # upgrade a replica on the previous release writes rows without the
    # column, and those hold NULL — "outcome not recorded" — which the reads
    # derive from ``completed``. Ingest always sets the value, and the Python
    # default keeps a row built without it from reading as unknown.
    status_code: Optional[int] = Field(
        default=USAGE_STATUS_ERROR, sa_column=Column(Integer, nullable=True)
    )
    operation: Optional[OperationEnum] = Field(default=None)
    # Wall-clock anchors reported by the proxy (UnixMilli on the wire,
    # stored as naive UTC). Distinct from ``created_at`` so quota
    # reconciliation / cache rebuild can key off the request's actual
    # completion time even after rows are archived or migrated.
    started_at: Optional[datetime] = Field(
        default=None, sa_column=Column(UTCDateTime(), nullable=True)
    )
    completed_at: Optional[datetime] = Field(
        default=None, sa_column=Column(UTCDateTime(), nullable=True)
    )
    # Milliseconds from request entry to the first response body *chunk*, as
    # reported by the proxy. Streaming only — the non-streaming path never
    # sees intermediate chunks. Deliberately the same figure the client is
    # handed as ``usage.time_to_first_token_ms`` rather than a stricter
    # time-to-first-token: for OpenAI the first chunk is usually a role-only
    # delta, so this runs a few milliseconds optimistic, and two numbers under
    # one name that disagree would be worse.
    #
    # There is no ``duration_ms`` beside it on purpose: the duration is
    # ``completed_at - started_at``, both of which are already here, and a
    # third number could only be one that disagrees with them.
    ttft_ms: Optional[int] = Field(default=None, sa_column=Column(Integer))
    # Envoy's ``x-request-id``, which is what makes it the right column to key
    # an audit lookup on: it exists for every tracked request whatever the
    # endpoint or outcome, and it is the value the Envoy access log already
    # carries, so one id quoted by a user resolves in both places. The gateway
    # echoes it downstream under ``X-GPUStack-Request-Id`` so the user has it
    # to quote.
    #
    # Indexed, never constrained unique. It identifies a *downstream* request
    # while a row is written per filter-chain run, and a fallback pass is an
    # internal redirect of the same downstream request — so two rows can
    # legitimately carry one value.
    request_id: Optional[str] = Field(default=None, index=True)
    # The model's own id for this response (``chatcmpl-…``, ``resp_…``,
    # ``msg_…``, ``embd-…``), taken verbatim from whatever the upstream put
    # there. This is the id a caller reads off an SDK response, and the only
    # one a third-party provider can be asked about. NULL when the upstream
    # mints none, when the endpoint returns no JSON at all (TTS, image), and
    # when no response arrived.
    upstream_response_id: Optional[str] = Field(default=None)
    # The request's URI path as the proxy saw it (``/v1/chat/completions``),
    # i.e. the OpenAI-compatible endpoint that was called. The FACT behind
    # ``operation``: the operation is a classification of the path, so it is
    # stored as the raw path and the operation is derived from it at ingest.
    # A new endpoint therefore lands here with a path and no operation rather
    # than as nothing — the row stays attributable while the enum catches up.
    request_path: Optional[str] = Field(default=None)
    # The HTTP method the caller used (``POST``), upper-cased at the gateway.
    # Recorded beside the path: the two together name the endpoint.
    request_method: Optional[str] = Field(default=None)
    # Caller-supplied attribution (the gateway plugin's ``attributionHeaders``:
    # user agent, app id, …) as a JSON object. Free-form on purpose: the
    # operator picks the headers, so the keys are data rather than columns.
    # NULL when the request carried none of the configured headers.
    tags: Optional[Dict[str, str]] = Field(
        default=None, sa_column=Column(JSON, nullable=True)
    )
    # ``model`` for an inference request, ``mcp_tool`` for an MCP tools/call.
    # The MCP rows live in the same table so the same audit API returns both;
    # every column below stays NULL on a model row.
    call_type: str = Field(
        default="model",
        sa_column=Column(String(32), nullable=False, server_default="model"),
    )
    mcp_server_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    # The tool as the provider knows it, namespaced ``provider___tool`` when
    # the call came through the hub.
    tool_name: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )
    mcp_session_id: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )
    # Request and response body sizes for an MCP call. NULL on a model row:
    # the token columns already carry what the model consumed.
    input_bytes: Optional[int] = Field(
        default=None, sa_column=Column(BigInteger, nullable=True)
    )
    output_bytes: Optional[int] = Field(
        default=None, sa_column=Column(BigInteger, nullable=True)
    )
    # True when the MCP response carried a JSON-RPC error object. The plugin
    # also folds that into ``status_code``; this says where the failure came
    # from.
    mcp_error: Optional[bool] = Field(
        default=None, sa_column=Column(Boolean, nullable=True)
    )

    model_config = ConfigDict(protected_namespaces=())


class ModelUsageDetailsArchive(SQLModel, BaseModelMixin, table=True):
    """
    Cold-storage archive for ``model_usage_details``.

    Same column layout as the hot table; ``id`` is a plain primary key with
    no sequence/autoincrement — rows are archived from
    ``model_usage_details`` and reuse the source ``id``.
    """

    __tablename__: ClassVar[str] = "model_usage_details_archive"
    id: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, primary_key=True, autoincrement=False),
    )
    user_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    user_name: Optional[str] = Field(default=None)
    model_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    model_name: str = Field(default=...)
    model_route_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    model_route_name: Optional[str] = Field(default=None)
    # Tenant scope snapshot. FK-less for the same audit-survival reason
    # as the other id columns — see class docstring.
    owner_principal_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    # Consumer tenant scope snapshot, denormalized from the API key owner.
    consumer_principal_id: Optional[int] = Field(
        default=None, sa_column=Column(Integer)
    )
    consumer_name: Optional[str] = Field(default=None)
    consumer_principal_kind: Optional[str] = Field(default=None)
    provider_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    provider_name: Optional[str] = Field(default=None)
    provider_type: Optional[str] = Field(default=None)
    cluster_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    cluster_name: Optional[str] = Field(default=None)
    api_key_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    api_key_name: Optional[str] = Field(default=None)
    access_key: Optional[str] = Field(default=None)
    api_key_is_custom: Optional[bool] = Field(default=None)
    date: date
    request_count: int = Field(
        default=1, sa_column=Column(BigInteger, nullable=False, server_default='1')
    )
    prompt_token_count: int = Field(
        default=..., sa_column=Column(BigInteger, nullable=False)
    )
    completion_token_count: int = Field(
        default=..., sa_column=Column(BigInteger, nullable=False)
    )
    prompt_cached_token_count: int = Field(
        default=0, sa_column=Column(BigInteger, nullable=False, default=0)
    )
    # Media generation units, same meaning as on ``ModelUsage``.
    image_count: int = Field(
        default=0,
        sa_column=Column(BigInteger, nullable=False, default=0, server_default='0'),
    )
    image_pixel_count: int = Field(
        default=0,
        sa_column=Column(BigInteger, nullable=False, default=0, server_default='0'),
    )
    # True iff the gateway saw a 2xx response reach its normal terminus
    # (token counts above are authoritative). False means the request either
    # failed (a reported non-2xx) or was interrupted; a report with no
    # reported status and completed=False counts as interrupted, and an
    # interrupted response has its token counts estimated server-side (see
    # ``_estimate_partial_usage``), while a reported failure is left
    # unestimated. Billing reads this to gate per-request charges —
    # image / tts / stt are billed per request and have no token fallback,
    # so a failed or interrupted one must not be charged — and to flag
    # estimated token-billed rows for reconciliation / transparency.
    completed: bool = Field(
        default=False,
        sa_column=Column(Boolean, nullable=False, server_default=false()),
    )
    # Nullable with no server default, for the reason the hot table's is: an
    # older replica's row arrives by the archiver's ``INSERT ... SELECT`` with
    # NULL, and it is derived from ``completed`` where it is read.
    status_code: Optional[int] = Field(
        default=USAGE_STATUS_ERROR, sa_column=Column(Integer, nullable=True)
    )
    operation: Optional[OperationEnum] = Field(default=None)
    started_at: Optional[datetime] = Field(
        default=None, sa_column=Column(UTCDateTime(), nullable=True)
    )
    completed_at: Optional[datetime] = Field(
        default=None, sa_column=Column(UTCDateTime(), nullable=True)
    )
    ttft_ms: Optional[int] = Field(default=None, sa_column=Column(Integer))
    # Indexed here as well as on the hot table. An id a user quotes is most
    # often one from a request old enough to have been archived, so a lookup
    # that only worked before archival would be the wrong half of the feature.
    request_id: Optional[str] = Field(default=None, index=True)
    upstream_response_id: Optional[str] = Field(default=None)
    # The request's URI path as the proxy saw it (``/v1/chat/completions``),
    # i.e. the OpenAI-compatible endpoint that was called. The FACT behind
    # ``operation``: the operation is a classification of the path, so it is
    # stored as the raw path and the operation is derived from it at ingest.
    # A new endpoint therefore lands here with a path and no operation rather
    # than as nothing — the row stays attributable while the enum catches up.
    request_path: Optional[str] = Field(default=None)
    # The HTTP method the caller used (``POST``), upper-cased at the gateway.
    # Recorded beside the path: the two together name the endpoint.
    request_method: Optional[str] = Field(default=None)
    # Caller-supplied attribution (the gateway plugin's ``attributionHeaders``:
    # user agent, app id, …) as a JSON object. Free-form on purpose: the
    # operator picks the headers, so the keys are data rather than columns.
    # NULL when the request carried none of the configured headers.
    tags: Optional[Dict[str, str]] = Field(
        default=None, sa_column=Column(JSON, nullable=True)
    )
    # Same MCP columns as the hot table; archival is a bulk
    # ``INSERT ... SELECT``, so the two layouts have to stay identical.
    call_type: str = Field(
        default="model",
        sa_column=Column(String(32), nullable=False, server_default="model"),
    )
    mcp_server_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    tool_name: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )
    mcp_session_id: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )
    input_bytes: Optional[int] = Field(
        default=None, sa_column=Column(BigInteger, nullable=True)
    )
    output_bytes: Optional[int] = Field(
        default=None, sa_column=Column(BigInteger, nullable=True)
    )
    mcp_error: Optional[bool] = Field(
        default=None, sa_column=Column(Boolean, nullable=True)
    )

    model_config = ConfigDict(protected_namespaces=())
