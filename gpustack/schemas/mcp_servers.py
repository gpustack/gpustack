import hashlib
import json
import re
from datetime import datetime
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional

from pydantic import BaseModel, Field as PydanticField, field_validator, model_validator
from sqlalchemy import Boolean, Enum as SQLEnum
from sqlalchemy.exc import IntegrityError
from sqlmodel import (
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


class McpServerStateEnum(str, Enum):
    PENDING = "pending"
    READY = "ready"
    ERROR = "error"
    UNREACHABLE = "unreachable"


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
                merged.pop(secret_field, None)
            else:
                merged[secret_field] = stored[secret_field]
    incoming_headers = incoming.headers
    if incoming_headers is not None:
        stored_headers = stored.get("headers")
        stored_headers = stored_headers if isinstance(stored_headers, dict) else {}
        merged_headers: Dict[str, str] = {}
        for name, value in incoming_headers.items():
            if value == SECRET_MASK and name in stored_headers:
                merged_headers[name] = stored_headers[name]
            else:
                merged_headers[name] = value
        merged["headers"] = merged_headers
    return merged


class McpServerUpdate(SQLModel):
    """A full replacement of a server's mutable fields."""

    name: str = Field(nullable=False, max_length=255)
    display_name: Optional[str] = Field(default=None, nullable=True, max_length=255)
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
    upstream_path: Optional[str] = Field(default=None, nullable=True, max_length=255)
    auth: Optional[McpServerAuth] = None
    enabled: bool = Field(default=True, nullable=False)
    # Whether the aggregate hub advertises this server's tools. Off by
    # default: a server is callable on its own path as soon as it is enabled,
    # while the hub is an explicit opt-in.
    hub_enabled: bool = Field(default=False, nullable=False)
    access_policy: AccessPolicyEnum = Field(
        default=AccessPolicyEnum.ALLOWED_PRINCIPALS,
        nullable=False,
        sa_type=SQLEnum(
            AccessPolicyEnum,
            native_enum=False,
            values_callable=lambda enums: [e.value for e in enums],
        ),
    )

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

    @field_validator("upstream_path", mode="before")
    @classmethod
    def _validate_upstream_path(cls, value):
        if value is None:
            return value
        if not isinstance(value, str):
            raise ValueError("upstream_path must be a string")
        if value and not value.startswith("/"):
            raise ValueError("upstream_path must start with '/'")
        if "\n" in value or "\r" in value:
            raise ValueError("upstream_path must not contain newlines")
        return value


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
    state: McpServerStateEnum = Field(
        default=McpServerStateEnum.PENDING,
        nullable=False,
        sa_type=SQLEnum(
            McpServerStateEnum,
            native_enum=False,
            values_callable=lambda enums: [e.value for e in enums],
        ),
    )
    state_message: Optional[str] = Field(default=None, nullable=True)
    last_checked_at: Optional[datetime] = Field(
        default=None, sa_type=UTCDateTime, nullable=True
    )
    # A built-in server is seeded by the platform (the in-process assistant at
    # ``/mcp``), served in-process rather than by an external upstream. It
    # cannot be edited or deleted, and the consumption view shows it to
    # platform admins only. Not settable on create/update — it lives on the
    # base, not on ``McpServerUpdate``.
    builtin: bool = Field(
        default=False,
        sa_column=Column(Boolean, nullable=False, server_default="false"),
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
    enabled: bool = Field(default=True, nullable=False, index=True)
    state_message: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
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
    # The public gateway path: ``/mcp`` for the built-in assistant and
    # ``/mcp/{owner_name}/{slug}`` for a registered server. Derived on read
    # from the owning Org's name, so the client never has to assemble it.
    path: Optional[str] = None
    # The grant set the create request produced, so the form can echo it back
    # without a second round trip. Only the create response sets it.
    principals: Optional[List[McpPrincipalRef]] = None


McpServersPublic = PaginatedList[McpServerPublic]


class McpServerMember(SQLModel):
    """The consumption view of an MCP server.

    Deliberately narrower than :class:`McpServerPublic`: a member may call a
    server but has no business reading its upstream address or governance
    policy, so neither travels on this projection.
    """

    id: int
    slug: str
    name: str
    display_name: Optional[str] = None
    description: Optional[str] = None
    path: Optional[str] = None
    enabled: bool = True
    hub_enabled: bool = False
    state: McpServerStateEnum = McpServerStateEnum.PENDING
    state_message: Optional[str] = None
    last_checked_at: Optional[datetime] = None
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
        "access_policy",
        "enabled",
        "hub_enabled",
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


class McpToolsDiscoverResult(BaseModel):
    tools: List[McpToolInfo] = PydanticField(default_factory=list)
    state: McpServerStateEnum
    state_message: Optional[str] = None
    last_checked_at: Optional[datetime] = None
    # Whether the upstream needs an MCP session, and the version it selected.
    session_required: bool = False
    protocol_version: Optional[str] = None


class McpProbeRequest(BaseModel):
    endpoint_url: str
    transport: McpTransportEnum = McpTransportEnum.STREAMABLE_HTTP
    upstream_path: Optional[str] = None
    auth: Optional[McpServerAuth] = None

    @field_validator("endpoint_url", mode="before")
    @classmethod
    def _validate_endpoint_url(cls, value):
        from gpustack.server.mcp_client import validate_mcp_endpoint_url

        return validate_mcp_endpoint_url(value)

    @field_validator("upstream_path", mode="before")
    @classmethod
    def _validate_upstream_path(cls, value):
        if value is None:
            return value
        if not isinstance(value, str):
            raise ValueError("upstream_path must be a string")
        if value and not value.startswith("/"):
            raise ValueError("upstream_path must start with '/'")
        return value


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
# assistant at ``/mcp``; this row makes it a provider entry the hub and
# playground can list, without an external upstream. The slug deliberately
# contains an underscore, which the public server slug grammar rejects: the
# hub's namespace split still resolves it, while the gateway router's slug
# validation leaves its calls on the hub for in-process execution.
BUILTIN_MCP_SERVER_SLUG = "gpustack_helper"


async def sync_builtin_mcp_server(
    session: AsyncSession, external_url: Optional[str] = None
) -> None:
    """Seed the built-in assistant MCP server, idempotent across startups.

    Run at startup rather than in a migration so a database created by
    ``create_all`` and one upgraded revision by revision arrive at the same
    row. The owner defaults to the platform principal, whose name is
    ``default``. The endpoint is the assistant's public path, ``/mcp``; the
    row's provider slug namespaces its tools in the hub. A concurrent startup
    that wins the insert surfaces as an ``IntegrityError`` on the unique
    (owner, slug); the row is already there, so the race is swallowed.
    """
    existing = (
        await session.exec(
            select(McpServer).where(
                McpServer.slug == BUILTIN_MCP_SERVER_SLUG,
                McpServer.deleted_at.is_(None),
            )
        )
    ).first()
    if existing is not None:
        changed = False
        if not existing.builtin:
            existing.builtin = True
            changed = True
        if not existing.hub_enabled:
            existing.hub_enabled = True
            changed = True
        if changed:
            session.add(existing)
            await session.commit()
        return
    base = (external_url or "http://localhost").rstrip("/")
    server = McpServer(
        name="GPUStack Helper",
        display_name="GPUStack Helper",
        slug=BUILTIN_MCP_SERVER_SLUG,
        description=(
            "Built-in read-only GPUStack assistant tools: documentation search, "
            "cluster inspection, deployment planning and diagnostics."
        ),
        endpoint_url=f"{base}/mcp",
        enabled=True,
        access_policy=AccessPolicyEnum.AUTHED,
        state=McpServerStateEnum.READY,
        builtin=True,
        hub_enabled=True,
    )
    session.add(server)
    try:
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
    # New tools wait for an admin: discovered tools land disabled so nothing
    # reaches the hub until the tool is explicitly enabled.
    enabled: bool = Field(default=False, nullable=False, index=True)
    # NULL inherits the provider's policy; a set value overrides it. The override
    # only narrows access: the provider gate runs first, so a tool can never be
    # reachable by someone the provider itself denies.
    access_policy: Optional[AccessPolicyEnum] = Field(
        default=None,
        nullable=True,
        sa_type=SQLEnum(
            AccessPolicyEnum,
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
    effective_access_policy: Optional[AccessPolicyEnum] = None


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
    access_policy: Optional[AccessPolicyEnum] = None
    # The provider's policy, shown alongside so an inherited tool reads clearly.
    inherited_access_policy: Optional[AccessPolicyEnum] = None
    principals: Optional[List[McpPrincipalAccess]] = None


class McpToolSyncRequest(BaseModel):
    # dry_run only reports the diff; apply writes it. Defaults to dry_run so a
    # bare POST never mutates the catalog without an explicit confirmation.
    dry_run: bool = True


class McpToolSyncResult(BaseModel):
    dry_run: bool
    state: McpServerStateEnum
    state_message: Optional[str] = None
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
