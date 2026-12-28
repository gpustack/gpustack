"""Private persistent state for the Motor i32 identity allocator."""

from ipaddress import IPv4Address
from typing import Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MotorConductorEndpoint(BaseModel):
    host: IPv4Address
    port: int = Field(gt=0, le=65535)


class MotorMembershipState(BaseModel):
    model_config = ConfigDict(extra='forbid')
    schema_version: Literal[1] = 1
    next_id: int = Field(default=1, ge=1, le=2147483648)
    identities: Dict[str, int] = Field(default_factory=dict)
    confirmed_fingerprint: Optional[str] = None
    conductor_endpoint: Optional[str] = None

    @model_validator(mode='after')
    def validate_identities(self):
        ids = list(self.identities.values())
        if len(ids) != len(set(ids)) or any(not 0 < i < self.next_id for i in ids):
            raise ValueError('Motor identities must be unique reserved i32 values')
        return self
