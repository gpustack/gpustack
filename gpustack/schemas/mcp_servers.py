import re
from datetime import datetime
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional

from pydantic import BaseModel, Field as PydanticField, field_validator, model_validator
from sqlalchemy import Enum as SQLEnum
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
)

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
    # ``sse`` stays in the enum so a stored row that names it still loads;
    # the request models refuse to accept it.
    SSE = "sse"
    STREAMABLE_HTTP = "streamable_http"


def reject_sse_transport(value: Any) -> Any:
    """Refuse the SSE transport on a request model.

    v1 speaks Streamable HTTP only: HTTP+SSE was removed from the MCP
    specification, and serving it through the gateway would also depend on
    the path rewrite, the message endpoint routing and the session store.
    """
    if isinstance(value, McpTransportEnum):
        value = value.value
    if value == McpTransportEnum.SSE.value:
        raise ValueError(
            "transport 'sse' is not supported: v1 only supports streamable_http"
        )
    return value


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


class McpServerFields(SQLModel):
    """The fields a stored server and an API request have in common."""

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
    access_policy: AccessPolicyEnum = Field(
        default=AccessPolicyEnum.AUTHED,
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


class McpServerUpdate(McpServerFields):
    """A full replacement of a server's mutable fields.

    v1 registers Streamable HTTP servers only, so the transport is checked
    here rather than on :class:`McpServerFields`: the stored row and the
    response models must still load a server whose column names the other
    transport.
    """

    @field_validator("transport", mode="before")
    @classmethod
    def _validate_transport(cls, value):
        return reject_sse_transport(value)


class McpServerCreate(McpServerUpdate):
    slug: str = Field(nullable=False, max_length=63)

    @field_validator("slug", mode="before")
    @classmethod
    def _validate_slug(cls, value):
        return validate_mcp_server_slug(value)


class McpServerBase(McpServerFields):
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
    # The public gateway path, ``/mcp/{owner_name}/{slug}``. Derived on read
    # from the owning Org's name, so the client never has to assemble it.
    path: Optional[str] = None


McpServersPublic = PaginatedList[McpServerPublic]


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


class McpPrincipalRef(BaseModel):
    principal_type: PrincipalType
    principal_id: int


class McpPrincipalAccess(McpPrincipalRef):
    principal_name: Optional[str] = None
    principal_display_name: Optional[str] = None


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


class McpProbeRequest(BaseModel):
    endpoint_url: str
    transport: McpTransportEnum = McpTransportEnum.STREAMABLE_HTTP
    upstream_path: Optional[str] = None
    auth: Optional[McpServerAuth] = None

    @field_validator("transport", mode="before")
    @classmethod
    def _validate_transport(cls, value):
        return reject_sse_transport(value)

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
