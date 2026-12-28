"""Revoked session identifiers recorded on logout."""

from datetime import datetime

from sqlalchemy import Column, String
from sqlmodel import Field, SQLModel

from gpustack.schemas.common import UTCDateTime


class RevokedSession(SQLModel, table=True):
    __tablename__ = "revoked_sessions"

    sid: str = Field(sa_column=Column(String(64), primary_key=True))
    expires_at: datetime = Field(
        sa_column=Column(UTCDateTime, nullable=False, index=True)
    )
