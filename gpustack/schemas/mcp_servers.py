import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field as PydanticField, field_validator, model_validator
from sqlalchemy import Boolean, Enum as SQLEnum
from sqlalchemy.exc import IntegrityError
from sqlmodel import (
    col,
    Column,
    Field,
    ForeignKey,
    Integer,
    JSON,
    Relationship,
    SQLModel,
    Text,
    UniqueConstraint,
    select,
)
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import (
    ListParams,
    PaginatedList,
    PublicFields,
    UTCDateTime,
)
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.schemas.principals import PrincipalType, _platform_principal_id

# The public path segment under ``/mcp/{owner_name}/``. Lowercase DNS-label
# style, letter-first, at most 63 characters so the rendered Ingress path
# stays a single readable segment.
slug_pattern = r'^[a-z][a-z0-9-]{0,62}$'

logger = logging.getLogger(__name__)

# The placeholder a client sends to keep a stored secret unchanged on update.
SECRET_MASK = "********"


def validate_mcp_server_slug(slug: str, field_name: str = "slug") -> str:
    """Validate the URL segment a server is exposed under."""
    if not isinstance(slug, str):
        raise ValueError(f"{field_name} must be a string")
    if not re.fullmatch(slug_pattern, slug):
        raise ValueError(
            f"{field_name} must start with a lowercase letter and contain only "
            "lowercase letters, numbers, or hyphens (max 63 characters)"
        )
    return slug


class McpTransportEnum(str, Enum):
    # HTTP+SSE was removed from the MCP specification, and serving it through
    # the gateway would also depend on the path rewrite, the message endpoint
    # routing and the session store, so Streamable HTTP is the only transport.
    STREAMABLE_HTTP = "streamable_http"


class McpAuthTypeEnum(str, Enum):
    NONE = "none"
    BEARER = "bearer"
    BASIC = "basic"
    HEADERS = "headers"


class McpServerAuthzEnum(str, Enum):
    """Who authorizes a server's callers and whose credential reaches it.

    ``governed`` is every registered server: the gateway authenticates the
    caller, enforces the rendered tool table, strips the caller's GPUStack
    credential and injects the server's stored upstream credential.

    ``delegated`` is a server that runs inside GPUStack and authorizes each
    caller itself, with the caller's own credential: the gateway passes the
    credential through and renders no tool table. Only the platform seed sets
    it, so no API write can mark an external endpoint delegated.
    """

    GOVERNED = "governed"
    DELEGATED = "delegated"


class McpToolAccessPolicyEnum(str, Enum):
    """The policy a tool's catalog row carries.

    The first three are the provider policies a tool inherits or narrows to.
    ``owner`` and ``admin`` exist for a delegated provider only: its tools are
    seeded by the platform and the hub filters them by the caller's role, so
    the edge never evaluates them (a delegated server renders no tool table)
    and the management API does not accept them.
    """

    PUBLIC = "public"
    AUTHED = "authed"
    ALLOWED_PRINCIPALS = "allowed_principals"
    OWNER = "owner"
    ADMIN = "admin"


class McpServerStateEnum(str, Enum):
    """What the operator asked for.

    ``disabled`` removes the server from the gateway and the hub entirely;
    ``enabled`` serves it on its own path and aggregates it into the hub;
    ``direct`` serves it on its own path only. The hub is stateless, so a
    session-bound upstream is switched to ``direct`` rather than aggregated.
    """

    DISABLED = "disabled"
    ENABLED = "enabled"
    DIRECT = "direct"


class McpServerStatusEnum(str, Enum):
    """The observed status: a projection of the spec and the last sync.

    ``Ready`` means the last sync succeeded and the route is in place; it is
    not a live health check. The controller owns the gateway-dependent
    transitions, the sync path owns the sync-dependent ones.
    """

    DISABLED = "Disabled"
    NOT_SYNCED = "NotSynced"
    PROGRESSING = "Progressing"
    READY = "Ready"
    ERROR = "Error"
    NOT_READY = "NotReady"


class McpServerStatusReasonEnum(str, Enum):
    """Why the status is what it is, for the UI and for the controller."""

    SYNCING = "syncing"
    ROUTE_PENDING = "route_pending"
    SYNC_FAILED = "sync_failed"
    GATEWAY_RECONCILE_FAILED = "gateway_reconcile_failed"
    SESSION_REQUIRED = "session_required"


# The hint that travels with ``NotReady``: the hub is stateless, so a
# session-bound upstream has to be reached on its own path.
SESSION_REQUIRED_MESSAGE = (
    "the aggregate hub is stateless and cannot serve a session-bound upstream; "
    "switch the server to direct or connect directly to its /mcp path"
)


def mcp_status_after_sync(
    *,
    state: McpServerStateEnum,
    session_required: bool,
    success: bool,
    message: Optional[str] = None,
) -> Tuple[McpServerStatusEnum, Optional[McpServerStatusReasonEnum], Optional[str]]:
    """The status a completed sync leaves the row in, before the route lands.

    A successful sync does not by itself mean ``Ready``: the controller still
    has to render the route, so the row waits in ``Progressing`` with
    ``route_pending`` until a gateway reconcile confirms it.
    """
    if state == McpServerStateEnum.DISABLED:
        return McpServerStatusEnum.DISABLED, None, None
    if not success:
        return (
            McpServerStatusEnum.ERROR,
            McpServerStatusReasonEnum.SYNC_FAILED,
            message,
        )
    if state == McpServerStateEnum.ENABLED and session_required:
        return (
            McpServerStatusEnum.NOT_READY,
            McpServerStatusReasonEnum.SESSION_REQUIRED,
            SESSION_REQUIRED_MESSAGE,
        )
    return (
        McpServerStatusEnum.PROGRESSING,
        McpServerStatusReasonEnum.ROUTE_PENDING,
        None,
    )


def mcp_status_after_gateway(
    *,
    state: McpServerStateEnum,
    status: McpServerStatusEnum,
    status_reason: Optional[McpServerStatusReasonEnum],
    status_message: Optional[str],
    last_synced_at: Optional[datetime],
    gateway_ok: bool,
    message: Optional[str] = None,
) -> Tuple[McpServerStatusEnum, Optional[McpServerStatusReasonEnum], Optional[str]]:
    """Project the status after the controller has reconciled the gateway.

    A failed sync stays the more fundamental error even when the gateway write
    also failed: the route could not have served the server anyway. A gateway
    error, once the route renders again, clears to ``Ready``.
    """
    if state == McpServerStateEnum.DISABLED:
        return McpServerStatusEnum.DISABLED, None, None
    if not gateway_ok:
        if (
            status == McpServerStatusEnum.ERROR
            and status_reason == McpServerStatusReasonEnum.SYNC_FAILED
        ):
            return status, status_reason, status_message
        return (
            McpServerStatusEnum.ERROR,
            McpServerStatusReasonEnum.GATEWAY_RECONCILE_FAILED,
            message,
        )
    if last_synced_at is not None and status_reason in (
        McpServerStatusReasonEnum.ROUTE_PENDING,
        McpServerStatusReasonEnum.GATEWAY_RECONCILE_FAILED,
    ):
        return McpServerStatusEnum.READY, None, None
    return status, status_reason, status_message


class McpServerAuth(BaseModel):
    """Upstream credentials the platform injects on the way to the server.

    Never echoed back verbatim: :func:`mask_mcp_server_auth` replaces every
    secret with ``********`` before a row leaves the API. On update, a masked
    value means "keep the stored one".
    """

    type: McpAuthTypeEnum = McpAuthTypeEnum.NONE
    token: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    headers: Optional[Dict[str, str]] = None

    @field_validator("headers", mode="before")
    @classmethod
    def _validate_headers(cls, value):
        if value is None:
            return value
        if not isinstance(value, dict):
            raise ValueError("headers must be an object of header name to value")
        cleaned: Dict[str, str] = {}
        for name, header_value in value.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("headers keys must be non-empty header names")
            if not isinstance(header_value, str):
                raise ValueError(f"headers[{name!r}] must be a string")
            cleaned[name] = header_value
        return cleaned

    @model_validator(mode="after")
    def _check_credentials_for_type(self):
        """A declared auth type needs the credential that carries it.

        A masked value still counts: an update that keeps the stored secret
        sends ``********``, and rejecting it here would make every edit fail.
        """
        if self.type == McpAuthTypeEnum.BEARER and not self.token:
            raise ValueError("token is required for bearer auth")
        if self.type == McpAuthTypeEnum.BASIC and self.username is None:
            raise ValueError("username is required for basic auth")
        if self.type == McpAuthTypeEnum.HEADERS and not self.headers:
            raise ValueError("headers are required for header auth")
        return self


def mask_mcp_server_auth(auth: Any) -> Optional[Dict[str, Any]]:
    """The API view of a server's upstream credentials, secrets masked.

    Header names and the username stay readable: they are what an operator
    needs to recognise a configuration by. Only the values that authenticate
    are replaced, so the response never carries a credential the caller did
    not already hold.
    """
    if auth is None:
        return None
    if isinstance(auth, McpServerAuth):
        auth = auth.model_dump(exclude_none=True)
    if not isinstance(auth, dict):
        return None
    masked: Dict[str, Any] = {}
    if auth.get("type") is not None:
        masked["type"] = auth["type"]
    if auth.get("token"):
        masked["token"] = SECRET_MASK
    if auth.get("username"):
        masked["username"] = auth["username"]
    if auth.get("password"):
        masked["password"] = SECRET_MASK
    headers = auth.get("headers")
    if isinstance(headers, dict) and headers:
        masked["headers"] = {
            name: SECRET_MASK for name in headers if isinstance(name, str)
        }
    return masked or None


def merge_mcp_server_auth(
    current: Optional[Dict[str, Any]], incoming: Optional[McpServerAuth]
) -> Optional[Dict[str, Any]]:
    """Apply an update's auth block, keeping secrets the caller masked.

    ``********`` in ``token``, ``password`` or a header value means "the
    stored one is still right"; everything else replaces the stored value.
    Omitting ``auth`` from the request leaves the block alone.
    """
    if incoming is None:
        return current
    stored = dict(current or {})
    merged = incoming.model_dump(exclude_none=True)
    for secret_field in ("token", "password"):
        if merged.get(secret_field) == SECRET_MASK:
            if stored.get(secret_field) is None:
                raise ValueError(
                    f"masked {secret_field} has no stored value; re-enter the secret"
                )
            merged[secret_field] = stored[secret_field]
    incoming_headers = incoming.headers
    if incoming_headers is not None:
        stored_headers = stored.get("headers")
        stored_headers = stored_headers if isinstance(stored_headers, dict) else {}
        merged_headers: Dict[str, str] = {}
        for name, value in incoming_headers.items():
            if value == SECRET_MASK:
                if name not in stored_headers:
                    raise ValueError(
                        f"masked value for unknown header {name!r}; re-enter the secret"
                    )
                merged_headers[name] = stored_headers[name]
            else:
                merged_headers[name] = value
        merged["headers"] = merged_headers
    return merged


class McpServerUpdate(SQLModel):
    """A full replacement of a server's mutable fields."""

    name: str = Field(nullable=False, max_length=255)
    description: Optional[str] = Field(default=None, nullable=True)
    endpoint_url: str = Field(nullable=False)
    transport: McpTransportEnum = Field(
        default=McpTransportEnum.STREAMABLE_HTTP,
        nullable=False,
        sa_type=SQLEnum(
            McpTransportEnum,
            native_enum=False,
            values_callable=lambda enums: [e.value for e in enums],
        ),
    )
    auth: Optional[McpServerAuth] = None
    # The operator's intent, in one value: disabled removes the route and the
    # hub entry, enabled keeps both, direct keeps the route but leaves the
    # hub. A partial update that omits it leaves the stored value alone.
    state: McpServerStateEnum = Field(
        default=McpServerStateEnum.ENABLED,
        nullable=False,
        sa_type=SQLEnum(
            McpServerStateEnum,
            native_enum=False,
            values_callable=lambda enums: [e.value for e in enums],
        ),
    )
    access_policy: AccessPolicyEnum = Field(
        default=AccessPolicyEnum.ALLOWED_PRINCIPALS,
        nullable=False,
        sa_type=SQLEnum(
            AccessPolicyEnum,
            native_enum=False,
            values_callable=lambda enums: [e.value for e in enums],
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_authz(cls, value):
        # ``authz`` is seed-only: marking an external endpoint delegated would
        # hand every caller's GPUStack credential to it. Refused by name rather
        # than by forbidding extras, so an older client's unknown fields keep
        # being ignored. The table base and its read projections do declare
        # the field (read-only there), and for them this is a pass-through.
        if (
            "authz" not in cls.model_fields
            and isinstance(value, dict)
            and "authz" in value
        ):
            raise ValueError(
                "authz cannot be set; a server is governed unless the platform "
                "seeds it as delegated"
            )
        return value

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("name must be a non-empty string")
        return value.strip()

    @field_validator("endpoint_url", mode="before")
    @classmethod
    def _validate_endpoint_url(cls, value):
        from gpustack.server.mcp_client import validate_mcp_endpoint_url

        return validate_mcp_endpoint_url(value)

    @field_validator("state", mode="before")
    @classmethod
    def _validate_state(cls, value):
        if isinstance(value, McpServerStateEnum):
            return value
        if not isinstance(value, str):
            raise ValueError("state must be one of disabled, enabled, direct")
        try:
            return McpServerStateEnum(value.strip().lower())
        except ValueError:
            raise ValueError("state must be one of disabled, enabled, direct") from None


class McpPrincipalRef(BaseModel):
    principal_type: PrincipalType
    principal_id: int


class McpPrincipalAccess(McpPrincipalRef):
    principal_name: Optional[str] = None
    principal_display_name: Optional[str] = None


class McpServerCreate(McpServerUpdate):
    slug: str = Field(nullable=False, max_length=63)
    # The initial grant set. Omitting it leaves the policy to decide whether
    # the creator is granted; an explicit list is stored exactly as sent, even
    # when the policy does not evaluate grants.
    principals: Optional[List[McpPrincipalRef]] = None

    @field_validator("slug", mode="before")
    @classmethod
    def _validate_slug(cls, value):
        return validate_mcp_server_slug(value)


class McpServerBase(McpServerUpdate):
    owner_principal_id: int = Field(
        default_factory=_platform_principal_id,
        sa_column=Column(
            Integer,
            ForeignKey("principals.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    # The observed status, projected from the spec and the last sync. Not
    # settable through the API: the sync path and the gateway controller own
    # every transition.
    status: McpServerStatusEnum = Field(
        default=McpServerStatusEnum.NOT_SYNCED,
        nullable=False,
        sa_type=SQLEnum(
            McpServerStatusEnum,
            native_enum=False,
            values_callable=lambda enums: [e.value for e in enums],
        ),
    )
    status_reason: Optional[McpServerStatusReasonEnum] = Field(
        default=None,
        nullable=True,
        sa_type=SQLEnum(
            McpServerStatusReasonEnum,
            native_enum=False,
            values_callable=lambda enums: [e.value for e in enums],
        ),
    )
    status_message: Optional[str] = Field(default=None, nullable=True)
    last_synced_at: Optional[datetime] = Field(
        default=None, sa_type=UTCDateTime, nullable=True
    )
    # A built-in server is seeded by the platform (the in-process assistant at
    # ``/mcp``) and cannot be edited or deleted. It is served through the
    # gateway like any other provider, at ``/mcp/default/gpustack-helper``;
    # the gateway passes the caller's credential through (``delegated``) and
    # the assistant authorizes each call itself. Not settable on
    # create/update — it lives on the base, not on ``McpServerUpdate``.
    builtin: bool = Field(
        default=False,
        sa_column=Column(Boolean, nullable=False, server_default="false"),
    )
    # Seed-only, like ``builtin``: the request models refuse it. Read-only on
    # the public and member projections so the UI can label a delegated
    # server and explain that its tools run as the caller.
    authz: McpServerAuthzEnum = Field(
        default=McpServerAuthzEnum.GOVERNED,
        sa_column=Column(
            SQLEnum(
                McpServerAuthzEnum,
                native_enum=False,
                values_callable=lambda enums: [e.value for e in enums],
            ),
            nullable=False,
            server_default="governed",
        ),
    )
    # Whether the upstream's ``initialize`` response requires a session id.
    # The hub is stateless and cannot join an upstream session, so such a
    # server is excluded from the hub: its tools are not listed and a hub
    # ``tools/call`` is refused with an instruction to connect directly.
    session_required: bool = Field(
        default=False,
        sa_column=Column(Boolean, nullable=False, server_default="false"),
    )
    # The protocol version the upstream selected during discovery, recorded so
    # the UI and the hub can tell a modern from a legacy upstream without
    # another probe.
    protocol_version: Optional[str] = Field(default=None, nullable=True, max_length=64)


class McpServer(McpServerBase, BaseModelMixin, table=True):
    __tablename__: ClassVar[str] = "mcp_servers"
    __table_args__ = (
        UniqueConstraint(
            "owner_principal_id", "slug", name="uix_mcp_server_owner_slug"
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    slug: str = Field(nullable=False, index=True)
    description: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    endpoint_url: str = Field(sa_column=Column(Text, nullable=False))
    auth: Optional[Dict[str, Any]] = Field(
        default=None, sa_column=Column(JSON, nullable=True)
    )
    # Repeated with an explicit column so a fresh schema defaults a new row to
    # enabled, and so the spec state carries the index the old ``enabled``
    # column had.
    state: McpServerStateEnum = Field(
        default=McpServerStateEnum.ENABLED,
        sa_column=Column(
            SQLEnum(
                McpServerStateEnum,
                native_enum=False,
                values_callable=lambda enums: [e.value for e in enums],
            ),
            nullable=False,
            server_default="enabled",
            index=True,
        ),
    )

    principals: List["McpServerPrincipalLink"] = Relationship(
        back_populates="mcp_server",
        sa_relationship_kwargs={"cascade": "delete", "lazy": "noload"},
    )


class McpServerPublic(McpServerBase, PublicFields):
    # The URL segment the server is served under. It is declared on the table
    # and on the create model but on neither of this class's bases, so it has
    # to be repeated here or the row-to-public projection silently drops it.
    slug: str
    # ``auth`` is inherited as the typed request model; every response goes
    # through :func:`mask_mcp_server_auth` before it is returned, so the
    # annotation is widened here to the masked shape.
    auth: Optional[Dict[str, Any]] = None
    # The public gateway path, ``/mcp/{owner_name}/{slug}``, for every server
    # including the built-in assistant. Derived on read from the owning Org's
    # name, so the client never has to assemble it.
    path: Optional[str] = None
    # The grant set the create request produced, so the form can echo it back
    # without a second round trip. Only the create response sets it.
    principals: Optional[List[McpPrincipalRef]] = None


McpServersPublic = PaginatedList[McpServerPublic]


class McpServerMember(SQLModel):
    """The consumption view of an MCP server.

    Deliberately narrower than :class:`McpServerPublic`: a member may call a
    server but has no business reading its upstream address or governance
    policy, so neither travels on this projection. ``authz`` does: it tells a
    consumer whether the server runs as the caller (delegated) or under the
    platform's credential (governed), which is what the client needs to know
    about how its calls are authorized.
    """

    id: int
    slug: str
    name: str
    description: Optional[str] = None
    path: Optional[str] = None
    authz: McpServerAuthzEnum = McpServerAuthzEnum.GOVERNED
    state: McpServerStateEnum = McpServerStateEnum.ENABLED
    status: McpServerStatusEnum = McpServerStatusEnum.NOT_SYNCED
    status_reason: Optional[McpServerStatusReasonEnum] = None
    status_message: Optional[str] = None
    last_synced_at: Optional[datetime] = None
    # A stateful upstream is excluded from the hub, so a consumer has to be
    # told that its tools are only reachable by connecting directly.
    session_required: bool = False
    created_at: datetime


McpServerMembers = PaginatedList[McpServerMember]


class McpServerListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "id",
        "created_at",
        "updated_at",
        "name",
        "slug",
        "state",
        "status",
        "access_policy",
        "last_synced_at",
    ]


class McpServerPrincipalLinkBase(SQLModel):
    mcp_server_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("mcp_servers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    principal_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("principals.id", ondelete="CASCADE"),
            nullable=False,
        ),
    )


class McpServerPrincipalLink(McpServerPrincipalLinkBase, BaseModelMixin, table=True):
    """One principal grant on one MCP server.

    Kind (USER / GROUP / ORG) is read off the joined ``principals`` row at
    evaluation time, the same shape ``model_route_principals`` uses.
    """

    __tablename__: ClassVar[str] = "mcp_server_principals"
    __table_args__ = (
        UniqueConstraint(
            "mcp_server_id", "principal_id", name="uix_mcp_server_principal"
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    mcp_server: Optional[McpServer] = Relationship(
        back_populates="principals",
        sa_relationship_kwargs={"lazy": "noload"},
    )


class McpAuthorizationUpdate(BaseModel):
    access_policy: Optional[AccessPolicyEnum] = None
    # Replaces the server's entire grant set with exactly this list; an
    # empty list clears all grants.
    principals: Optional[List[McpPrincipalRef]] = None


class McpAuthorizationList(BaseModel):
    access_policy: Optional[AccessPolicyEnum] = None
    principals: Optional[List[McpPrincipalAccess]] = None


class McpToolInfo(BaseModel):
    name: str
    description: Optional[str] = None
    input_schema: Optional[Dict[str, Any]] = PydanticField(
        default=None, alias="inputSchema"
    )

    model_config = {"populate_by_name": True}


class McpProbeRequest(BaseModel):
    endpoint_url: str
    transport: McpTransportEnum = McpTransportEnum.STREAMABLE_HTTP
    auth: Optional[McpServerAuth] = None

    @field_validator("endpoint_url", mode="before")
    @classmethod
    def _validate_endpoint_url(cls, value):
        from gpustack.server.mcp_client import validate_mcp_endpoint_url

        return validate_mcp_endpoint_url(value)


class McpProbeResult(BaseModel):
    reachable: bool
    transport: McpTransportEnum
    message: Optional[str] = None
    tools: List[McpToolInfo] = PydanticField(default_factory=list)
    # Reported from the probe so the create form can warn before a
    # session-bound upstream is registered.
    session_required: bool = False
    protocol_version: Optional[str] = None


class McpToolCallRequest(BaseModel):
    name: str = PydanticField(min_length=1, max_length=255)
    arguments: Optional[Dict[str, Any]] = None


class McpToolCallResult(BaseModel):
    # The JSON-RPC ``result`` object, passed through: its shape is the
    # tool's (content blocks, structuredContent, ...), not ours to rewrap.
    result: Dict[str, Any]
    is_error: bool
    duration_ms: int


class McpClientConfig(BaseModel):
    """Ready-to-paste client configurations.

    The API key is always a placeholder. The upstream credential never
    appears here: clients authenticate to GPUStack, and the gateway adds the
    upstream credential itself.
    """

    path: str
    # Placeholder the user replaces with their own GPUStack API key.
    api_key_placeholder: str = "YOUR_GPUSTACK_API_KEY"
    # Preformatted text, ready for the UI's copy button: JSON for Claude and
    # Cursor, TOML for Codex.
    claude: str
    codex: str
    cursor: str


# The built-in assistant's catalog slug. The server serves the in-process
# assistant at ``/mcp``; this row makes it a standard provider entry behind
# the gateway (``/mcp/default/gpustack-helper``) and in the hub, without an
# external upstream. It follows the public slug grammar like every other
# provider, which is what lets the gateway router rewrite a hub call to its
# provider path.
BUILTIN_MCP_SERVER_SLUG = "gpustack-helper"

# The annotations every ``/mcp`` tool advertises. Stored on the seeded rows so
# the hub and the member catalog show the same hints the assistant does.
BUILTIN_TOOL_ANNOTATIONS = {"read_only_hint": True, "destructive_hint": False}


def _builtin_tool_specs() -> Dict[str, Tuple[Any, ...]]:
    """The assistant's non-UI tools as the catalog stores them.

    One entry per tool: description, the ``/mcp`` input schema, the ``/mcp``
    annotation triple, and the role policy the hub filters by (``owner`` for
    the organization-owner tools, ``admin`` for the platform-admin ones, None
    for a tool any caller may use). The UI-only tools are left out: ``/mcp``
    refuses them, so a listed tool would only produce failures.
    """
    from gpustack.server.assistant_tools import (
        ADMIN_ONLY_TOOLS,
        OPEN_WORLD_TOOLS,
        OWNER_ONLY_TOOLS,
        UI_ONLY_TOOLS,
        _TOOLS,
        _tool_schema,
    )

    specs: Dict[str, Tuple[Any, ...]] = {}
    for name, (description, arguments) in _TOOLS.items():
        if name in UI_ONLY_TOOLS:
            continue
        if name in OWNER_ONLY_TOOLS:
            policy: Optional[McpToolAccessPolicyEnum] = McpToolAccessPolicyEnum.OWNER
        elif name in ADMIN_ONLY_TOOLS:
            policy = McpToolAccessPolicyEnum.ADMIN
        else:
            policy = None
        specs[name] = (
            description,
            _tool_schema(arguments),
            {
                **BUILTIN_TOOL_ANNOTATIONS,
                "open_world_hint": name in OPEN_WORLD_TOOLS,
            },
            policy,
        )
    return specs


async def _reconcile_builtin_tools(session: AsyncSession, server: McpServer) -> None:
    """Bring the helper's catalog rows in step with the code-defined tools.

    Keyed by ``(mcp_server_id, name)``. A new tool lands enabled with its
    role policy; a changed description, schema or annotations refresh the
    snapshot while ``enabled`` and ``access_policy`` follow the code, since
    the seed is their only author; a tool removed from code is marked disabled
    rather than deleted, so a reference to it survives for audit.
    """
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    specs = _builtin_tool_specs()
    rows = (
        await session.exec(
            select(McpTool).where(
                McpTool.mcp_server_id == server.id,
                McpTool.deleted_at.is_(None),
            )
        )
    ).all()
    by_name = {row.name: row for row in rows}
    for name, (description, input_schema, annotations, policy) in specs.items():
        schema_hash = compute_mcp_tool_schema_hash(
            name, description, input_schema, annotations
        )
        row = by_name.get(name)
        if row is None:
            session.add(
                McpTool(
                    mcp_server_id=server.id,
                    name=name,
                    description=description,
                    input_schema=input_schema,
                    annotations=annotations,
                    enabled=True,
                    access_policy=policy,
                    schema_hash=schema_hash,
                    last_seen_at=now,
                )
            )
            continue
        changed = False
        if row.schema_hash != schema_hash:
            row.description = description
            row.input_schema = input_schema
            row.annotations = annotations
            row.schema_hash = schema_hash
            changed = True
        if not row.enabled or row.access_policy != policy:
            # The code is the only author of both for the helper: an admin
            # edit is refused by the API, so a difference can only be a seed
            # that ran on an older build.
            row.enabled = True
            row.access_policy = policy
            changed = True
        if changed:
            row.last_seen_at = now
            session.add(row)
    for name, row in by_name.items():
        if name not in specs and row.enabled:
            row.enabled = False
            session.add(row)


async def sync_builtin_mcp_server(
    session: AsyncSession, external_url: Optional[str] = None
) -> None:
    """Seed the built-in assistant MCP server and its catalog, idempotent.

    Run at startup rather than in a migration so a database created by
    ``create_all`` and one upgraded revision by revision arrive at the same
    rows. The owner defaults to the platform principal, whose name is
    ``default``. The endpoint is the assistant's public path, ``/mcp``; the
    row's provider slug namespaces its tools in the hub and addresses it
    through the gateway.

    The row is located by ``builtin`` rather than by slug, so a database seeded
    by an older build is renamed in place instead of duplicated. The same pass
    re-derives its endpoint from the external URL: the endpoint is the
    assistant's public path, so a value an older build wrote, or one left behind
    by a moved external URL, addresses a path the control plane does not serve,
    and the row is not writable through the API to correct by hand. A
    concurrent startup that wins the insert surfaces as an ``IntegrityError``
    on the unique (owner, slug); the row is already there, so the race is
    swallowed.
    """
    base = (external_url or "http://localhost").rstrip("/")
    endpoint_url = f"{base}/mcp"
    existing = (
        await session.exec(
            select(McpServer).where(
                col(McpServer.builtin).is_(True),
                McpServer.deleted_at.is_(None),
            )
        )
    ).first()
    if existing is not None:
        changed = False
        if existing.slug != BUILTIN_MCP_SERVER_SLUG:
            existing.slug = BUILTIN_MCP_SERVER_SLUG
            changed = True
        if existing.endpoint_url != endpoint_url:
            existing.endpoint_url = endpoint_url
            changed = True
        if existing.authz != McpServerAuthzEnum.DELEGATED:
            existing.authz = McpServerAuthzEnum.DELEGATED
            changed = True
        if existing.state != McpServerStateEnum.ENABLED:
            existing.state = McpServerStateEnum.ENABLED
            changed = True
        if existing.status != McpServerStatusEnum.READY:
            existing.status = McpServerStatusEnum.READY
            existing.status_reason = None
            existing.status_message = None
            changed = True
        try:
            await _reconcile_builtin_tools(session, existing)
            if changed:
                session.add(existing)
            await session.commit()
        except IntegrityError:
            # Two concurrent starts seeding the same rows: the other one's
            # write is already in place, and the next start reconciles any
            # remainder. A slug collision (another row holds the new slug)
            # lands here too, and is worth a warning rather than a crash loop.
            await session.rollback()
            logger.warning(
                "Could not finish seeding the built-in MCP server %s; "
                "the next start retries",
                existing.id,
            )
        return
    server = McpServer(
        name="GPUStack Helper",
        slug=BUILTIN_MCP_SERVER_SLUG,
        description=(
            "Built-in read-only GPUStack assistant tools: documentation search, "
            "cluster inspection, deployment planning and diagnostics."
        ),
        endpoint_url=endpoint_url,
        access_policy=AccessPolicyEnum.AUTHED,
        state=McpServerStateEnum.ENABLED,
        status=McpServerStatusEnum.READY,
        builtin=True,
        authz=McpServerAuthzEnum.DELEGATED,
    )
    session.add(server)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        return
    try:
        await session.refresh(server)
        await _reconcile_builtin_tools(session, server)
        await session.commit()
    except IntegrityError:
        await session.rollback()


def compute_mcp_tool_schema_hash(
    name: str,
    description: Optional[str],
    input_schema: Optional[Dict[str, Any]],
    annotations: Optional[Dict[str, Any]] = None,
) -> str:
    """A stable fingerprint of a tool's discovered shape, for drift detection.

    Canonical JSON (sorted keys, no whitespace) so two discoveries of the same
    tool hash identically regardless of key order. Only the upstream-reported
    shape feeds the hash; governance fields (enabled, policy) are ours and must
    not look like drift.
    """
    payload = json.dumps(
        {
            "name": name,
            "description": description,
            "input_schema": input_schema,
            "annotations": annotations,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class McpToolBase(SQLModel):
    mcp_server_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("mcp_servers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    name: str = Field(nullable=False, max_length=255)
    display_name: Optional[str] = Field(default=None, nullable=True, max_length=255)
    description: Optional[str] = Field(default=None, nullable=True)
    input_schema: Optional[Dict[str, Any]] = Field(
        default=None, sa_column=Column(JSON, nullable=True)
    )
    annotations: Optional[Dict[str, Any]] = Field(
        default=None, sa_column=Column(JSON, nullable=True)
    )
    # A discovered tool lands enabled: the provider's policy (allowed_principals
    # by default, granted only to the creator) already decides who can call it,
    # so nothing is exposed platform-wide. An admin can still disable a tool,
    # and that choice survives later syncs.
    enabled: bool = Field(default=True, nullable=False, index=True)
    # NULL inherits the provider's policy; a set value overrides it. The override
    # only narrows access: the provider gate runs first, so a tool can never be
    # reachable by someone the provider itself denies. The role policies
    # (``owner`` / ``admin``) are seeded on a delegated provider's rows only and
    # are evaluated by the hub's listing filter, never at the edge.
    access_policy: Optional[McpToolAccessPolicyEnum] = Field(
        default=None,
        nullable=True,
        sa_type=SQLEnum(
            McpToolAccessPolicyEnum,
            native_enum=False,
            values_callable=lambda enums: [e.value for e in enums],
        ),
    )
    schema_hash: Optional[str] = Field(default=None, nullable=True, max_length=64)
    last_seen_at: Optional[datetime] = Field(
        default=None, sa_type=UTCDateTime, nullable=True
    )


class McpTool(McpToolBase, BaseModelMixin, table=True):
    __tablename__: ClassVar[str] = "mcp_tools"
    __table_args__ = (
        UniqueConstraint("mcp_server_id", "name", name="uix_mcp_tool_server_name"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    description: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )

    principals: List["McpToolPrincipalLink"] = Relationship(
        back_populates="mcp_tool",
        sa_relationship_kwargs={"cascade": "delete", "lazy": "noload"},
    )


class McpToolPublic(McpToolBase, PublicFields):
    # Denormalised provider context so a cross-provider catalog row is readable
    # on its own and the hub can namespace the tool without a second lookup.
    server_slug: Optional[str] = None
    server_name: Optional[str] = None
    # The policy actually evaluated for this tool: its override when set, else
    # the provider's. Surfaced so the UI can show what a caller will hit.
    effective_access_policy: Optional[McpToolAccessPolicyEnum] = None


McpToolsPublic = PaginatedList[McpToolPublic]


class McpToolMember(SQLModel):
    """The consumption view of an MCP tool.

    A tool carries no endpoint of its own, but its effective policy is the
    provider's, so the policy fields stay on the management projection.
    """

    id: int
    mcp_server_id: int
    name: str
    display_name: Optional[str] = None
    description: Optional[str] = None
    input_schema: Optional[Dict[str, Any]] = None
    annotations: Optional[Dict[str, Any]] = None
    enabled: bool = False
    server_slug: Optional[str] = None
    server_name: Optional[str] = None
    last_seen_at: Optional[datetime] = None
    created_at: datetime


McpToolMembers = PaginatedList[McpToolMember]


class McpToolListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "id",
        "created_at",
        "updated_at",
        "name",
        "mcp_server_id",
        "enabled",
    ]


class McpToolPrincipalLinkBase(SQLModel):
    tool_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("mcp_tools.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    principal_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("principals.id", ondelete="CASCADE"),
            nullable=False,
        ),
    )


class McpToolPrincipalLink(McpToolPrincipalLinkBase, BaseModelMixin, table=True):
    """One principal grant on one MCP tool, evaluated like a server grant."""

    __tablename__: ClassVar[str] = "mcp_tool_principals"
    __table_args__ = (
        UniqueConstraint("tool_id", "principal_id", name="uix_mcp_tool_principal"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    mcp_tool: Optional[McpTool] = Relationship(
        back_populates="principals",
        sa_relationship_kwargs={"lazy": "noload"},
    )


class McpToolUpdate(BaseModel):
    """A partial governance edit. Only the fields present are applied.

    ``access_policy`` is special: sending ``null`` explicitly switches the tool
    back to inheriting the provider, while omitting it leaves the override as it
    was. The handler distinguishes the two via ``model_fields_set``.
    """

    display_name: Optional[str] = PydanticField(default=None, max_length=255)
    enabled: Optional[bool] = None
    access_policy: Optional[AccessPolicyEnum] = None


class McpToolAccessUpdate(BaseModel):
    # ``null`` clears the override (inherit the provider); a value sets it.
    access_policy: Optional[AccessPolicyEnum] = None
    principals: Optional[List[McpPrincipalRef]] = None


class McpToolAccessList(BaseModel):
    # A delegated provider's seeded rows carry the role policies, which the
    # request models refuse: they are read back here only.
    access_policy: Optional[McpToolAccessPolicyEnum] = None
    # The provider's policy, shown alongside so an inherited tool reads clearly.
    inherited_access_policy: Optional[AccessPolicyEnum] = None
    principals: Optional[List[McpPrincipalAccess]] = None


class McpToolSyncRequest(BaseModel):
    # dry_run only reports the diff; apply writes it. Defaults to dry_run so a
    # bare POST never mutates the catalog without an explicit confirmation.
    dry_run: bool = True


class McpToolSyncResult(BaseModel):
    dry_run: bool
    status: McpServerStatusEnum
    status_reason: Optional[McpServerStatusReasonEnum] = None
    status_message: Optional[str] = None
    # Set by an apply; a dry run writes nothing and reports no timestamp.
    last_synced_at: Optional[datetime] = None
    added: List[McpToolInfo] = PydanticField(default_factory=list)
    removed: List[str] = PydanticField(default_factory=list)
    schema_changed: List[str] = PydanticField(default_factory=list)
    unchanged: List[str] = PydanticField(default_factory=list)
    # What the successful discovery learned about the upstream. A dry run
    # reports it without persisting it; an apply also writes it to the row.
    session_required: bool = False
    protocol_version: Optional[str] = None
    # True once an apply has written the diff; false for a dry_run preview.
    applied: bool = False
