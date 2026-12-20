import re
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Response
from fastapi.openapi.utils import get_openapi
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes.routes import management_router
from gpustack.schemas.principals import PrincipalType
from gpustack.server.db import get_session

DATES = {"start_date": "2026-01-01", "end_date": "2026-01-02"}

# Conditional deletion compares the locked instance's placement. Logs check
# membership first, Motor compares generations, and traces filter Tempo spans.
NON_SQL_FILTERS = {
    ("delete", "/v2/model-instances/{id}", "worker_id"),
    ("get", "/v2/model-instances/{id}/logs", "worker_id"),
    ("get", "/v2/model-instances/{id}/logs/download", "worker_id"),
    ("get", "/v2/model-instances/{id}/router-launch-config", "pd_revision_id"),
    ("get", "/v2/models/{id}/request-traces", "instance_id"),
}


def _integer_id_query(param):
    if param["in"] != "query" or not re.search(r"(^|_)ids?$", param["name"]):
        return False
    schema = param["schema"]
    return any(
        variant.get("items", variant).get("type") == "integer"
        for variant in schema.get("anyOf", [schema])
    )


def _database_id_queries():
    # OpenAPI includes parameters declared via Depends and query models.
    schema = get_openapi(
        title="Management", version="2", routes=management_router.routes
    )
    for path, operations in schema["paths"].items():
        for method, operation in operations.items():
            for param in operation.get("parameters", []):
                name = param["name"]
                if (
                    _integer_id_query(param)
                    and (method, path, name) not in NON_SQL_FILTERS
                ):
                    yield method.upper(), re.sub(r"\{[^}]+\}", "1", path), name


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    register_handlers(app)
    app.include_router(management_router)
    user = SimpleNamespace(id=1, is_admin=True, kind=PrincipalType.USER)
    ctx = TenantContext(
        user, is_platform_admin=True, current_principal_id=None, org_role=None
    )
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_tenant_context] = lambda: ctx
    app.dependency_overrides[get_session] = lambda: None

    # Keep FastAPI's request validation and stop at the handler boundary.
    async def accepted(**kwargs):
        return Response(status_code=204)

    for route in app.routes:
        if isinstance(route, APIRoute):
            route.dependant.call = accepted
    with TestClient(app) as api:
        yield api


def _assert_invalid_id(response, name):
    assert response.status_code == 422, response.text
    error = response.json()
    assert error["reason"] == "Invalid"
    assert re.search(rf"\b{re.escape(name)}\b", error["message"]), error


@pytest.mark.parametrize("method,path,name", list(_database_id_queries()))
def test_database_id_query_range(client, method, path, name):
    params = DATES if path in ("/v2/usage/details", "/v2/usage/requests") else {}
    body = None
    if path == "/v2/gpu-instance-types" and method in ("POST", "PUT"):
        body = {"name": "gpu", "spec": {}}

    def request(value):
        # A bad element must invalidate the entire repeated parameter.
        values = [1, value] if name.endswith("_ids") else value
        return client.request(method, path, params={**params, name: values}, json=body)

    assert request(2**31 - 1).status_code == 204
    _assert_invalid_id(request(2**31), name)
    if path != "/v2/inference-backends/list":
        _assert_invalid_id(request(-(2**31) - 1), name)


@pytest.mark.parametrize(
    "path,filters",
    [
        ("/v2/model-instances", ["id", "model_id", "worker_id", "cluster_id"]),
        ("/v2/cache-services", ["id", "worker_id", "cluster_id"]),
        ("/v2/benchmarks", ["model_id", "worker_id"]),
    ],
)
def test_combined_filters_identify_the_invalid_id(client, path, filters):
    params = dict.fromkeys(filters, 1)
    assert client.get(path, params=params).status_code == 204
    for name in filters:
        response = client.get(path, params={**params, name: 2**31})
        _assert_invalid_id(response, name)


@pytest.mark.parametrize(
    "path,params,expected",
    [
        ("/v2/workers", {}, 204),
        ("/v2/workers", {"cluster_id": -(2**31)}, 204),
        ("/v2/model-sets/1/specs", {"cluster_id": 0}, 204),
        ("/v2/gpu-instance-type-flavors", {}, 422),
        ("/v2/dashboard/overview", {"cluster_id": 0}, 422),
        ("/v2/benchmarks", {"model_id": 0}, 422),
    ],
)
def test_database_id_query_contract(client, path, params, expected):
    assert client.get(path, params=params).status_code == expected


@pytest.mark.parametrize(
    "resource,name",
    [
        ("details", "cluster_id"),
        ("details", "route_id"),
        ("details", "api_key_id"),
        ("details", "provider_id"),
        ("details", "user_id"),
        ("requests", "api_key_id"),
    ],
)
@pytest.mark.parametrize("endpoint", ["export", "export/estimate"])
@pytest.mark.parametrize(
    "value,expected", [(2**31 - 1, 204), (2**31, 422), (-(2**31) - 1, 422)]
)
def test_usage_export_id_range(client, resource, name, endpoint, value, expected):
    path = f"/v2/usage/{resource}/{endpoint}"
    response = client.post(path, json={**DATES, name: value})
    if expected == 422:
        _assert_invalid_id(response, name)
    else:
        assert response.status_code == expected
