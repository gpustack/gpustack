import json
from typing import Optional

from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel
from sqlalchemy.dialects import sqlite

from gpustack.schemas.common import pydantic_column_type


def test_pydantic_column_type_preserves_subclass_fields():
    class BasePayload(BaseModel):
        a: int = 1

    class SubPayload(BasePayload):
        b: str = "extra"

    col_type = pydantic_column_type(BasePayload)()
    bind = col_type.bind_processor(sqlite.dialect())
    encoded = json.loads(bind(SubPayload(a=2, b="kept")))
    assert encoded == {"a": 2, "b": "kept"}


def test_pydantic_column_type_exclude_none_matches_jsonable_encoder():
    class Artifact(BaseModel):
        name: str
        digest: Optional[str] = None
        note: Optional[str] = None

    item = Artifact(name="v1", digest=None)
    col_type = pydantic_column_type(Artifact, exclude_none=True)()
    bind = col_type.bind_processor(sqlite.dialect())
    assert json.loads(bind(item)) == jsonable_encoder(item, exclude_none=True)
