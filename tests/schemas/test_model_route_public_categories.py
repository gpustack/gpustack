from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from gpustack.schemas.common import PaginatedList, Pagination
from gpustack.schemas.model_routes import (
    ModelRouteCreate,
    ModelRoutePublic,
    ModelRouteUpdate,
    MyModelPublic,
)


def _model_route_payload(**overrides):
    now = datetime.now(timezone.utc)
    payload = {
        "id": 1,
        "name": "route",
        "created_at": now,
        "updated_at": now,
        "categories": None,
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize("schema", [ModelRoutePublic, MyModelPublic])
def test_model_route_public_normalizes_null_categories(schema):
    route = schema.model_validate(_model_route_payload())

    assert route.categories == []


@pytest.mark.parametrize("schema", [ModelRoutePublic, MyModelPublic])
def test_model_route_public_normalizes_null_categories_in_paginated_response(schema):
    response = PaginatedList[schema].model_validate(
        {
            "items": [_model_route_payload()],
            "pagination": Pagination(page=1, perPage=100, total=1, totalPage=1),
        }
    )

    assert response.items[0].categories == []


@pytest.mark.parametrize("schema", [ModelRouteCreate, ModelRouteUpdate])
def test_model_route_write_schema_still_rejects_null_categories(schema):
    with pytest.raises(ValidationError, match="categories"):
        schema.model_validate({"name": "route", "categories": None})
