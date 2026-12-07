from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from gpustack.schemas.common import PaginatedList, Pagination
from gpustack.schemas.models import ModelCreate, ModelPublic


def _model_payload(**overrides):
    now = datetime.now(timezone.utc)
    payload = {
        "id": 1,
        "name": "model",
        "source": "huggingface",
        "huggingface_repo_id": "org/model",
        "created_at": now,
        "updated_at": now,
        "categories": None,
    }
    payload.update(overrides)
    return payload


def test_model_public_normalizes_null_categories_in_paginated_response():
    model = ModelPublic.model_validate(_model_payload())
    response = PaginatedList[ModelPublic].model_validate(
        {
            "items": [_model_payload()],
            "pagination": Pagination(page=1, perPage=100, total=1, totalPage=1),
        }
    )

    assert model.categories == []
    assert response.items[0].categories == []


def test_model_create_still_rejects_null_categories():
    with pytest.raises(ValidationError, match="categories"):
        ModelCreate.model_validate(
            {"name": "model", "source": "huggingface", "categories": None}
        )
