"""Deleted API keys: the identity a deleted key keeps for usage reports.

A key deleted while a usage report is still in flight (the gateway batches
token usage for a few hundred milliseconds; the direct middleware path
flushes on its own schedule) used to be gone by the time the flush resolved
it, and an Org's usage fell back to the caller's personal principal. The
key still leaves ``api_keys`` -- its uniques stay global and none of its read
paths change -- and its identity is copied here first.

The rows are FK-less on purpose. Deleting a principal or an Org cascades
``api_keys`` at the database level, and nothing may cascade into the
tombstones, which is what lets them cover that case too. The attribute names
match ``ApiKey`` so the flush reads a live row and a tombstone through the
same code.
"""

from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import Column, Integer
from sqlmodel import Field, SQLModel

from gpustack.schemas.common import UTCDateTime

# How long a tombstone is kept. A report reaches its flush within seconds; a
# month leaves room for a buffered backlog or a restored backup without the
# table growing with every key ever deleted. Purged on every write by
# ``DeletedApiKeyService.record``.
DELETED_API_KEY_RETENTION = timedelta(days=30)


class DeletedApiKey(SQLModel, table=True):
    __tablename__ = 'deleted_api_keys'

    # The key's own id, so a report naming ``api_key_id`` resolves to it.
    id: Optional[int] = Field(
        default=None, sa_column=Column(Integer, primary_key=True, autoincrement=False)
    )
    access_key: str = Field(index=True)
    name: str
    is_custom: bool = Field(default=False, nullable=False)
    # Plain integers, no foreign key: the cascade must stop at api_keys.
    user_id: int = Field(sa_column=Column(Integer, nullable=False))
    owner_principal_id: Optional[int] = Field(
        default=None, sa_column=Column(Integer, nullable=True)
    )
    deleted_at: datetime = Field(sa_column=Column(UTCDateTime, nullable=False))
