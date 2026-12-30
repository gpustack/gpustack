from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy import JSON, Column, String, Text
from sqlalchemy.dialects import mysql
from sqlmodel import Field as SQLField, SQLModel

from gpustack.api.exceptions import ClientFacingValidationError
from gpustack.schemas.common import UTCDateTime


class SystemSetting(SQLModel, table=True):
    """Internal platform data. Never serialize this row into responses or events."""

    __tablename__ = "system_settings"

    key: str = SQLField(sa_column=Column(String(64), primary_key=True))
    format_version: int
    revision: int
    value: dict = SQLField(sa_column=Column(JSON, nullable=False), repr=False)
    encrypted_secrets: Optional[str] = SQLField(
        sa_column=Column(Text().with_variant(mysql.MEDIUMTEXT(), "mysql")), repr=False
    )
    suspended: bool
    updated_by: Optional[int]
    updated_at: datetime = SQLField(sa_type=UTCDateTime)


class SettingDescriptor(BaseModel):
    key: str
    fields: list[str]
    supports_test: bool


class SettingsDirectory(BaseModel):
    items: list[SettingDescriptor]


class SettingUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    expected_revision: int = Field(ge=0)
    changes: dict[str, object] = Field(repr=False)

    @model_validator(mode="wrap")
    @classmethod
    def _validate_request(cls, data, handler):
        try:
            return handler(data)
        except ValidationError:
            # Even an unknown field name can contain confidential input.
            raise ClientFacingValidationError("Invalid settings request") from None


class SettingPublic(BaseModel):
    key: str
    revision: int
    source: Literal["default", "deployment", "settings"]
    editable: bool
    value: dict
    secrets_set: list[str]
    locked_by: list[str] = Field(default_factory=list)
    key_ready: bool = False
    managed_export_enabled: Optional[bool] = None
    hint: Optional[
        Literal[
            "review_required",
            "setup_required",
            "forwarder_unavailable",
            "restart_required",
        ]
    ] = None


class SettingTestResult(BaseModel):
    ok: bool
    message: str
