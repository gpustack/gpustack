import re
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Response
from fastapi.dependencies.utils import get_flat_params
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes.routes import management_router
from gpustack.schemas.principals import PrincipalType
from gpustack.server.db import get_session

DATES = {"start_date": "2026-01-01", "end_date": "2026-01-02"}


def _cluster_id_queries():
    # Flatten query models as well as individual parameters.
    for route in management_router.routes:
        if not isinstance(route, APIRoute) or "cluster_id" in route.param_convertors:
            continue
        if any(p.alias == "cluster_id" for p in get_flat_params(route.dependant)):
            for method in sorted(route.methods):
                yield method, re.sub(r"\{[^}]+\}", "1", route.path)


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


@pytest.mark.parametrize("method,path", list(_cluster_id_queries()))
def test_cluster_id_query_range(client, method, path):
    params = DATES if path == "/v2/usage/details" else {}
    body = None
    if path == "/v2/gpu-instance-types" and method in ("POST", "PUT"):
        body = {"name": "gpu", "spec": {}}

    def request(value):
        return client.request(
            method, path, params={**params, "cluster_id": value}, json=body
        )

    assert request(2**31 - 1).status_code == 204
    assert request(2**31).status_code == 422
    if path != "/v2/inference-backends/list":
        assert request(-(2**31) - 1).status_code == 422


@pytest.mark.parametrize(
    "path,params,expected",
    [
        ("/v2/workers", {}, 204),
        ("/v2/workers", {"cluster_id": -(2**31)}, 204),
        ("/v2/model-sets/1/specs", {"cluster_id": 0}, 204),
        ("/v2/gpu-instance-type-flavors", {}, 422),
        ("/v2/dashboard/overview", {"cluster_id": 0}, 422),
    ],
)
def test_cluster_id_query_contract(client, path, params, expected):
    assert client.get(path, params=params).status_code == expected


@pytest.mark.parametrize("endpoint", ["export", "export/estimate"])
@pytest.mark.parametrize(
    "cluster_id,expected", [(2**31 - 1, 204), (2**31, 422), (-(2**31) - 1, 422)]
)
def test_usage_export_cluster_id_range(client, endpoint, cluster_id, expected):
    path = f"/v2/usage/details/{endpoint}"
    response = client.post(path, json={**DATES, "cluster_id": cluster_id})
    assert response.status_code == expected
