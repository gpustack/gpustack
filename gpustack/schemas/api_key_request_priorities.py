"""The inference request priority granted to a single API key.

A grant is its own row behind its own endpoint rather than a column on the
key: ``ApiKeyCreate`` / ``ApiKeyUpdate`` then have no such field at all, so
there is exactly one way to give a key a priority, and who may use it is one
route tier instead of a rule restated in every handler that writes a key.

A granted priority overrides the owner's ``Principal.request_priority`` for
requests made with that key. Without a row, the key inherits that default.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import Column, ForeignKey, Integer, UniqueConstraint
from sqlmodel import Field, SQLModel

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.principals import REQUEST_PRIORITY_MAX


class APIKeyRequestPriorityBase(SQLModel):
    api_key_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("api_keys.id", ondelete="CASCADE"),
            nullable=False,
        ),
    )
    # The Org the key belongs to, copied from the key when the grant is
    # made. The key's tenant is fixed at creation, so the copy cannot drift.
    # Carried here so a listing can be scoped without joining every key, and
    # deliberately not a foreign key: the grant's life is the key's, which
    # the cascade above already ties together.
    owner_principal_id: Optional[int] = Field(
        default=None, sa_column=Column(Integer, nullable=True)
    )
    priority: int = Field(
        sa_column=Column(Integer, nullable=False), ge=0, le=REQUEST_PRIORITY_MAX
    )
    # The admin who granted it. Cleared, not cascaded, if that principal is
    # deleted: who holds the grant matters less than that the grant itself
    # survives as a fact.
    granted_by: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("principals.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )


class APIKeyRequestPriority(APIKeyRequestPriorityBase, BaseModelMixin, table=True):
    __tablename__ = 'api_key_request_priorities'
    __table_args__ = (
        UniqueConstraint('api_key_id', name='uix_api_key_request_priority_key'),
    )

    id: Optional[int] = Field(default=None, primary_key=True)


class APIKeyRequestPriorityUpdate(SQLModel):
    """What a grant carries: the priority and nothing else.

    The key is the path, and the grantor is the caller.
    """

    priority: int = Field(ge=0, le=REQUEST_PRIORITY_MAX)


class APIKeyRequestPriorityPublic(SQLModel):
    id: int
    api_key_id: int
    owner_principal_id: Optional[int] = None
    priority: int
    granted_by: Optional[int] = None
    created_at: datetime
    updated_at: datetime
