"""Shared custom metrics configuration."""

from datetime import datetime, timezone
from typing import Any, Dict

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel

from gpustack.schemas.common import UTCDateTime


class MetricsConfig(SQLModel, table=True):
    """Singleton row holding the custom metrics mapping configuration."""

    __tablename__ = "metrics_configs"

    id: int = Field(default=1, primary_key=True)
    config: Dict[str, Any] = Field(sa_column=Column(JSON, nullable=False))
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(UTCDateTime, nullable=False),
    )
