from enum import Enum
from datetime import datetime
from typing import ClassVar, Optional, List, TYPE_CHECKING
from sqlalchemy import Column, ForeignKey, Integer, UniqueConstraint
from sqlmodel import Field, SQLModel, Text, JSON, Relationship
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import ListParams, PaginatedList, UTCDateTime

if TYPE_CHECKING:
    from gpustack.schemas.principals import Principal


class PermissionScope(str, Enum):
    """
    Permission scope for API key access control.

    Currently supports coarse-grained scopes. Future extensions may include:
    - management.readonly: Read-only API access (GET requests only)
    - management.write: Full API write access
    - inference.chat: Chat completion endpoints only
    - inference.embeddings: Embeddings endpoints only
    - inference.completions: Completions endpoints only
    """

    ALL = "*"
    MANAGEMENT = "management"
    INFERENCE = "inference"


class ApiKeyUpdate(SQLModel):
    allowed_model_names: Optional[List[str]] = Field(
        default=None,
        sa_column=Column(JSON, nullable=True),
    )
    description: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    scope: List[PermissionScope] = Field(
        default=[PermissionScope.ALL],
        sa_column=Column(JSON, nullable=False),
    )


class ApiKeyBase(ApiKeyUpdate):
    name: str


class ApiKey(ApiKeyBase, BaseModelMixin, table=True):
    __tablename__ = 'api_keys'
    __table_args__ = (
        UniqueConstraint(
            'user_id', 'owner_principal_id', 'name', name='uix_user_org_name'
        ),
    )
    id: Optional[int] = Field(default=None, primary_key=True)
    access_key: str = Field(unique=True, index=True)
    # The inference request priority granted to this key, overriding its
    # owner's default; NULL means no grant, and the key inherits it. Declared
    # here rather than on ``ApiKeyUpdate``, which ``ApiKeyBase`` extends, so
    # that it is outside the key's create and update payloads: a priority is a
    # place in a queue other callers are waiting in, and is granted by an
    # administrator rather than chosen by the key's owner.
    request_priority: Optional[int] = Field(
        default=None, sa_column=Column(Integer, nullable=True)
    )
    hashed_secret_key: str = Field(unique=True)
    # Second verifier for the *same* plaintext, ``sha256$<salt>$<hash>``, issued
    # only for secrets this server generated (see
    # ``security.secret_key_digest_eligible``). Both columns are permanent and
    # neither is legacy: this one is the hot-path verifier, ``hashed_secret_key``
    # keeps its argon2 value forever as the fallback — which is also what lets an
    # older version verify every key after a downgrade.
    #
    # HARD CONSTRAINT: the two columns must always derive from one plaintext.
    # Authentication treats a digest mismatch as an authoritative rejection and
    # does *not* retry against argon2, so anything that writes one column must
    # write both, or set this one back to NULL. Today every writer is a creation
    # path and there is no rotation path; a future rotation feature — or a manual
    # DB fix — that touches ``hashed_secret_key`` alone would lock the key out.
    #
    # Populated at creation for eligible keys. NULL means either a row that
    # predates the column, which the first successful argon2 verification
    # backfills, or a key that is not eligible for a digest at all.
    secret_key_digest: Optional[str] = Field(default=None, nullable=True)
    user_id: int = Field(foreign_key='principals.id', nullable=False)
    # ``owner_principal_id`` is the tenant the key acts as. Nullable
    # because an admin-created "All" mode key (no Org context) must
    # fall through to ``bypass_tenant_filter`` — pinning such keys to
    # any specific principal would leave USER-personal and cross-Org
    # resources outside their reach. ``_resolve_requested_principal_id``
    # only consumes this when non-None, so NULL keys inherit the
    # caller's user-based resolution (admin → None → bypass).
    owner_principal_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("principals.id", ondelete="CASCADE"),
            nullable=True,
        ),
    )
    expires_at: Optional[datetime] = Field(sa_column=Column(UTCDateTime), default=None)
    user: Optional["Principal"] = Relationship(
        back_populates="api_keys",
        sa_relationship_kwargs={
            "lazy": "noload",
            "foreign_keys": "[ApiKey.user_id]",
        },
    )
    is_custom: bool = Field(default=False, nullable=False)

    @property
    def user_name(self) -> Optional[str]:
        return self.user.name if self.user else None

    async def delete(self, session: AsyncSession, soft=False, auto_commit=True):
        """Delete the key and drop its cached authentication lookup.

        ``APIKeyService.get_by_access_key`` is cached process-globally for
        ``SERVER_CACHE_TTL_SECONDS``, so a delete that doesn't invalidate it
        leaves the credential authenticating on ``/token-auth``'s fallback path
        for the rest of the TTL. Invalidating here rather than only in
        ``APIKeyService.delete`` means any caller reaching for the row's own
        ``delete`` converges too, instead of the guarantee depending on going
        through the service.

        ``auto_commit=False`` is the caller's to finish. The entry is left alone
        in that case, because dropping it while the row is still live to every
        other session invites a concurrent read to put it straight back -- and
        the stale value would then outlive the commit by a full TTL, which is
        worse than not dropping it. Such a caller owns the invalidation too, and
        has to do it after its own commit.
        """
        # Imported here because the service layer imports this module.
        from gpustack.server.cache import build_cache_key, delete_cache_by_key
        from gpustack.server.services import APIKeyService

        result = await super().delete(session, soft=soft, auto_commit=auto_commit)
        if auto_commit:
            await delete_cache_by_key(
                _key=build_cache_key(APIKeyService.get_by_access_key, self.access_key)
            )
        return result


class ApiKeyListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "name",
        "expires_at",
        "created_at",
        "updated_at",
    ]


class ApiKeyCreate(ApiKeyBase):
    expires_in: Optional[int] = None
    custom: Optional[str] = None


class ApiKeyPublic(ApiKeyBase):
    id: int
    user_name: Optional[str] = None
    value: Optional[str] = None  # only available when creating
    masked_value: Optional[str] = None  # partial characters for identification
    is_custom: bool
    # The owning Org. Server-set on create from the caller's tenant
    # context, intentionally outside ApiKeyCreate / Update. ``None``
    # marks an admin-created "All" mode key with no tenant pinning —
    # the wire/UI typically renders this as "Global" or "All
    # Organizations".
    owner_principal_id: Optional[int] = None
    # The priority granted to the key, ``None`` when it inherits its owner's
    # default. Read with the key, like ``owner_principal_id``; the only way
    # to change it is the administrator-only request-priority endpoint.
    request_priority: Optional[int] = None
    created_at: datetime
    updated_at: datetime
    expires_at: Optional[datetime] = None


ApiKeysPublic = PaginatedList[ApiKeyPublic]
