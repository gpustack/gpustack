import json
from typing import Optional

import pytest
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ValidationError
from sqlalchemy.dialects import sqlite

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
