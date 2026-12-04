from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient

from gpustack.api.auth import (
    OptionalCaller,
    UnauthorizedException,
    credentials_exception,
    get_optional_caller,
)
from gpustack.api.exceptions import (
    BadRequestException,
    NotFoundException,
    openai_api_error_responses,
    register_handlers,
)
from gpustack.routes import openai as openai_route
from gpustack.routes import rerank as rerank_route
from gpustack.routes import routes as routes_module
from gpustack.schemas.api_keys import PermissionScope
from gpustack.schemas.models import AccessPolicyEnum
from gpustack.server.db import get_session
from gpustack.server.services import RouteTargetResolution, UserService
from tests.utils.mock import mock_async_session


@pytest.fixture(autouse=True)
def _restore_exception_bases():
    orig_bad = BadRequestException.__bases__
    orig_not_found = NotFoundException.__bases__
    try:
        yield
    finally:
        BadRequestException.__bases__ = orig_bad
        NotFoundException.__bases__ = orig_not_found


class _FakeSession:
    def __init__(self, exec_results=None):
        self._exec_results = list(exec_results or [])

    async def exec(self, statement):
        if not self._exec_results:
            return MagicMock(all=MagicMock(return_value=[]))
        result = self._exec_results.pop(0)
        return MagicMock(all=MagicMock(return_value=result))


def _build_app(
    monkeypatch,
    *,
    caller: OptionalCaller,
    public_access: bool = True,
    route_obj=None,
    allowed_for_user: bool = True,
    session_exec_results=None,
):
    app = FastAPI()
    register_handlers(app)
    app.state.server_config = SimpleNamespace(openai_public_access=public_access)
    app.state.http_client = None
    app.state.http_client_no_proxy = None
    app.include_router(
        openai_route.get_legacy_api_router(),
        prefix="/v1-openai",
        responses=openai_api_error_responses,
    )
    app.include_router(
        openai_route.get_api_router(),
        prefix="/v1",
        responses=openai_api_error_responses,
    )
    app.include_router(rerank_route.router, prefix="/v1")

    captured_state = {}

    async def _override_optional_caller(request: Request) -> OptionalCaller:
        if caller.user is not None:
            request.state.user = caller.user
        if caller.api_key is not None:
            request.state.api_key = caller.api_key
        request.state.auth_error = caller.error
        captured_state["request"] = request
        return caller

    fake_session = _FakeSession(session_exec_results)
    app.dependency_overrides[get_optional_caller] = _override_optional_caller
    app.dependency_overrides[get_session] = lambda: fake_session

    monkeypatch.setattr(openai_route, "async_session", lambda: mock_async_session())
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "get_by_name",
        AsyncMock(return_value=route_obj),
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "resolve_route_targets",
        AsyncMock(
            return_value=[
                RouteTargetResolution(
                    model_id=1, overridden_model_name=None, weight=100
                )
            ]
        ),
    )
    monkeypatch.setattr(
        UserService,
        "model_allowed_for_user",
        AsyncMock(return_value=allowed_for_user),
    )
    monkeypatch.setattr(
        openai_route.ModelService,
        "get_by_id",
        AsyncMock(
            return_value=SimpleNamespace(id=1, name="qwen3", cluster_id=1, env=None)
        ),
    )
    monkeypatch.setattr(
        openai_route,
        "get_running_instance",
        AsyncMock(
            return_value=SimpleNamespace(
                id=10,
                name="qwen3-instance",
                model_id=1,
                worker_id=2,
                worker_ip="127.0.0.1",
                port=40000,
                distributed_servers=None,
            )
        ),
    )
    monkeypatch.setattr(
        openai_route.WorkerService,
        "get_by_id",
        AsyncMock(
            return_value=SimpleNamespace(
                id=2, name="worker-1", ip="127.0.0.1", port=10150
            )
        ),
    )
    monkeypatch.setattr(
        openai_route,
        "request_to_worker",
        AsyncMock(
            return_value=(
                SimpleNamespace(
                    status=200, headers={"content-type": "application/json"}
                ),
                json.dumps(
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion",
                        "choices": [],
                    }
                ).encode(),
            )
        ),
    )
    return app, captured_state


def _route(policy: AccessPolicyEnum):
    return SimpleNamespace(
        id=9,
        name="qwen3",
        access_policy=policy,
        owner_principal_id=None,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        meta=None,
    )


def _active_user(user_id: int = 7, is_admin: bool = False):
    return SimpleNamespace(id=user_id, is_admin=is_admin, is_active=True)


def _api_key(scopes=None, allowed_model_names=None):
    return SimpleNamespace(
        id=3,
        access_key="ak123",
        scope=scopes or [PermissionScope.INFERENCE],
        allowed_model_names=allowed_model_names,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_kind,public_access,policy,allowed_for_user,expected_status",
    [
        ("anon", True, AccessPolicyEnum.PUBLIC, False, 200),
        ("invalid_bearer", True, AccessPolicyEnum.PUBLIC, False, 200),
        ("deactivated", True, AccessPolicyEnum.PUBLIC, False, 200),
        ("valid_no_scope", True, AccessPolicyEnum.PUBLIC, False, 200),
        ("valid_not_in_allowlist", True, AccessPolicyEnum.PUBLIC, False, 200),
        ("valid_full", True, AccessPolicyEnum.PUBLIC, True, 200),
        ("anon", False, AccessPolicyEnum.PUBLIC, False, 401),
        ("anon", True, AccessPolicyEnum.AUTHED, False, 401),
        ("invalid_bearer", True, AccessPolicyEnum.AUTHED, False, 401),
        ("deactivated", True, AccessPolicyEnum.AUTHED, False, 401),
        ("valid_no_scope", True, AccessPolicyEnum.AUTHED, True, 403),
        ("valid_not_in_allowlist", True, AccessPolicyEnum.AUTHED, False, 404),
        ("valid_full", True, AccessPolicyEnum.AUTHED, True, 200),
        ("anon", True, AccessPolicyEnum.ALLOWED_PRINCIPALS, False, 401),
        ("invalid_bearer", True, AccessPolicyEnum.ALLOWED_PRINCIPALS, False, 401),
        ("valid_no_scope", True, AccessPolicyEnum.ALLOWED_PRINCIPALS, True, 403),
        (
            "valid_not_in_allowlist",
            True,
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            False,
            404,
        ),
        ("valid_full", True, AccessPolicyEnum.ALLOWED_PRINCIPALS, True, 200),
        ("anon", True, None, False, 401),
        ("invalid_bearer", True, None, False, 401),
        ("valid_no_scope", True, None, True, 403),
        ("valid_full", True, None, True, 404),
    ],
)
async def test_proxy_access_matrix(
    monkeypatch,
    caller_kind,
    public_access,
    policy,
    allowed_for_user,
    expected_status,
):
    callers = {
        "anon": OptionalCaller(user=None, api_key=None, has_credentials=False),
        "invalid_bearer": OptionalCaller(
            user=None,
            api_key=None,
            has_credentials=True,
            error=credentials_exception(),
        ),
        "deactivated": OptionalCaller(
            user=None,
            api_key=None,
            has_credentials=True,
            error=UnauthorizedException(message="User account is deactivated"),
        ),
        "valid_no_scope": OptionalCaller(
            user=_active_user(),
            api_key=_api_key(scopes=[PermissionScope.MANAGEMENT]),
            has_credentials=True,
        ),
        "valid_not_in_allowlist": OptionalCaller(
            user=_active_user(),
            api_key=_api_key(allowed_model_names=["other-model"]),
            has_credentials=True,
        ),
        "valid_full": OptionalCaller(
            user=_active_user(),
            api_key=_api_key(),
            has_credentials=True,
        ),
    }
    caller = callers[caller_kind]
    route_obj = _route(policy) if policy is not None else None
    app, captured = _build_app(
        monkeypatch,
        caller=caller,
        public_access=public_access,
        route_obj=route_obj,
        allowed_for_user=allowed_for_user,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions", json={"model": "qwen3", "messages": []}
        )

    assert response.status_code == expected_status
    if caller_kind == "deactivated" and expected_status == 401:
        assert response.json()["message"] == "User account is deactivated"
    if (
        caller_kind in ("anon", "invalid_bearer", "deactivated")
        and expected_status == 200
    ):
        req = captured["request"]
        assert getattr(req.state, "user", None) is None
        assert getattr(req.state, "api_key", None) is None
    if caller_kind.startswith("valid_") and expected_status == 200:
        req = captured["request"]
        assert req.state.user.id == 7
        assert req.state.api_key.access_key == "ak123"


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [b"", b"{not-json", json.dumps({}).encode()])
async def test_unauthenticated_invalid_body_returns_401(monkeypatch, payload):
    caller = OptionalCaller(user=None, api_key=None, has_credentials=False)
    app, _ = _build_app(
        monkeypatch,
        caller=caller,
        public_access=True,
        route_obj=_route(AccessPolicyEnum.PUBLIC),
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            content=payload,
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_authenticated_missing_model_keeps_400(monkeypatch):
    caller = OptionalCaller(
        user=_active_user(), api_key=_api_key(), has_credentials=True
    )
    app, _ = _build_app(
        monkeypatch,
        caller=caller,
        public_access=True,
        route_obj=_route(AccessPolicyEnum.PUBLIC),
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/v1/chat/completions", json={})

    assert response.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/rerank", "/v1-openai/chat/completions"])
@pytest.mark.parametrize(
    "public_access,policy,expected_status",
    [
        (True, AccessPolicyEnum.PUBLIC, 200),
        (True, AccessPolicyEnum.AUTHED, 401),
        (False, AccessPolicyEnum.PUBLIC, 401),
    ],
)
async def test_rerank_and_legacy_share_policy_gate(
    monkeypatch, path, public_access, policy, expected_status
):
    caller = OptionalCaller(user=None, api_key=None, has_credentials=False)
    app, _ = _build_app(
        monkeypatch,
        caller=caller,
        public_access=public_access,
        route_obj=_route(policy),
    )

    body = (
        {"model": "qwen3", "query": "hi", "documents": ["a"]}
        if path.endswith("/rerank")
        else {"model": "qwen3", "messages": []}
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(path, json=body)

    assert response.status_code == expected_status


@pytest.mark.asyncio
async def test_list_models_anonymous_lists_only_public(monkeypatch):
    public_routes = [
        SimpleNamespace(
            name="qwen3",
            owner_principal_id=42,
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            meta=None,
        )
    ]
    owners = [SimpleNamespace(id=42, name="team-a")]
    caller = OptionalCaller(user=None, api_key=None, has_credentials=False)
    app, _ = _build_app(
        monkeypatch,
        caller=caller,
        public_access=True,
        session_exec_results=[public_routes, owners],
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/v1/models")

    assert response.status_code == 200
    assert [m["id"] for m in response.json()["data"]] == ["team-a/qwen3"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller,public_access",
    [
        (
            OptionalCaller(
                user=None,
                api_key=None,
                has_credentials=True,
                error=credentials_exception(),
            ),
            True,
        ),
        (
            OptionalCaller(user=None, api_key=None, has_credentials=False),
            False,
        ),
    ],
)
async def test_list_models_rejects_invalid_credentials_or_disabled_flag(
    monkeypatch, caller, public_access
):
    app, _ = _build_app(
        monkeypatch,
        caller=caller,
        public_access=public_access,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/v1/models")

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_list_models_forwards_org_header_and_session_to_tenant_context(
    monkeypatch,
):
    caller = OptionalCaller(
        user=_active_user(is_admin=True), api_key=None, has_credentials=True
    )
    recorded = {}

    async def _fake_resolve(request, user, x_organization_id=None, session=None):
        recorded["x_organization_id"] = x_organization_id
        recorded["session"] = session
        return SimpleNamespace(
            user=user,
            is_platform_admin=True,
            current_principal_id=42,
            org_role=None,
        )

    monkeypatch.setattr(openai_route, "resolve_tenant_context", _fake_resolve)
    app, _ = _build_app(
        monkeypatch,
        caller=caller,
        public_access=True,
        session_exec_results=[[], []],
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/v1/models", headers={"X-Organization-Id": "42"})

    assert response.status_code == 200
    assert recorded["x_organization_id"] == "42"
    assert isinstance(recorded["session"], _FakeSession)


def test_inference_router_endpoint_guard():
    allowed_endpoints = {
        openai_route.list_models,
        openai_route.proxy_request_by_model,
    }
    for route in openai_route.get_api_router().routes:
        assert route.endpoint in allowed_endpoints
    for route in openai_route.get_legacy_api_router().routes:
        assert route.endpoint in allowed_endpoints

    rerank_routes = [r for r in rerank_route.router.routes if r.path == "/rerank"]
    assert len(rerank_routes) == 1
    assert rerank_routes[0].endpoint is rerank_route.rerank
    dep_calls = {d.call for d in rerank_routes[0].dependant.dependencies}
    assert get_optional_caller in dep_calls
    assert routes_module.inference_router.dependencies == []
