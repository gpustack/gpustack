import json
from typing import Optional

import pytest
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ValidationError
from sqlalchemy.dialects import sqlite

import gpustack.schemas.common as common_schemas
from gpustack.schemas.common import pydantic_column_type
from gpustack.schemas.inference_backend import InferenceBackendCreate, VersionConfigDict


@pytest.mark.parametrize("raw", [None, "null"], ids=["sql-null", "json-null"])
def test_only_backend_version_column_defaults_to_a_fresh_map(
    read_backend_version_configs, raw
):
    first = read_backend_version_configs(raw)
    second = read_backend_version_configs(raw)
    assert first == second == VersionConfigDict()
    assert first.root is not second.root

    other = pydantic_column_type(VersionConfigDict)()
    assert other.result_processor(sqlite.dialect(), None)(raw) is None


def test_version_map_still_validates_non_null_data_and_new_input(
    read_backend_version_configs,
):
    with pytest.raises(ValidationError):
        read_backend_version_configs("[]")
    with pytest.raises(ValidationError, match="version_configs"):
        InferenceBackendCreate(backend_name="vendor-custom", version_configs=None)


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
