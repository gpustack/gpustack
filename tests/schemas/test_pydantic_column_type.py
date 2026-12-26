import json
from typing import Optional

from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel
from sqlalchemy.dialects import sqlite

import gpustack.schemas.common as common_schemas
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


class _SamplePayload(BaseModel):
    name: str
    count: int = 0


def test_pydantic_column_type_reuses_type_adapter(monkeypatch):
    """Decoding many rows with a Pydantic JSON column constructs one TypeAdapter."""
    created = 0
    real_adapter = common_schemas.TypeAdapter

    def counting_adapter(tp):
        nonlocal created
        created += 1
        return real_adapter(tp)

    monkeypatch.setattr(common_schemas, "TypeAdapter", counting_adapter)
    col_type = common_schemas.pydantic_column_type(_SamplePayload)()
    processor = col_type.result_processor(dialect=sqlite.dialect(), coltype=None)

    rows = [processor(json.dumps({"name": f"m-{i}", "count": i})) for i in range(50)]
    assert len(rows) == 50
    assert rows[0] == _SamplePayload(name="m-0", count=0)
    assert rows[-1] == _SamplePayload(name="m-49", count=49)
    assert processor(None) is None
    assert created == 1
