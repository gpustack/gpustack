"""Every route exposed on api_router must enforce authentication or be explicitly public."""

from types import SimpleNamespace
from typing import Callable, Iterable, Set, Tuple
from unittest.mock import AsyncMock

from fastapi import APIRouter, Depends, FastAPI, WebSocket
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from gpustack.api.auth import (
    gateway_token_auth,
    get_admin_user,
    get_cluster_principal,
    get_current_user,
    get_worker_principal,
    inference_scope,
    management_scope,
)
from gpustack.routes.routes import (
    api_router,
    benchmark_proxy_router,
    inference_router,
    management_router,
)
from gpustack.websocket_proxy.message_server import (
    authenticator_getter,
    handler_getter,
)


CORE_AUTH_DEPENDENCIES: frozenset[Callable] = frozenset(
    {
        get_current_user,
        get_admin_user,
        get_cluster_principal,
        get_worker_principal,
        gateway_token_auth,
    }
)

# FastAPI HTTP auth dependencies require a Request object and cannot authenticate
# WebSocket routes. Keep WebSocket-compatible auth dependencies separate; until one
# exists, every WebSocket route on api_router must be behaviorally verified via
# HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES.
WEBSOCKET_AUTH_DEPENDENCIES: frozenset[Callable] = frozenset()

# Auditable allowlist of intentionally unauthenticated HTTP endpoints on api_router.
# Adding a new public endpoint requires an explicit entry here and security review.
PUBLIC_HTTP_ROUTES: frozenset[Tuple[str, str]] = frozenset(
    {
        # Liveness, readiness, and version probes.
        ("GET", "/healthz"),
        ("GET", "/readyz"),
        ("GET", "/version"),
        # Pre-auth worker TLS trust bootstrap.
        ("GET", "/v2/cacerts"),
        # Interactive login, logout, auth discovery, and SSO callbacks.
        ("POST", "/auth/login"),
        ("POST", "/auth/logout"),
        ("GET", "/auth/config"),
        ("GET", "/auth/oidc/login"),
        ("GET", "/auth/oidc/callback"),
        ("GET", "/auth/saml/login"),
        ("GET", "/auth/saml/callback"),
        ("POST", "/auth/saml/callback"),
        ("GET", "/auth/saml/logout/callback"),
        ("POST", "/auth/saml/logout/callback"),
        ("GET", "/auth/cas/login"),
        ("GET", "/auth/cas/callback"),
        # Higress ext_auth handler (performs bearer/API-key auth inside the handler).
        ("GET", "/token-auth"),
        # Bundled public agent skill documentation (no cluster or tenant data).
        ("GET", "/llms.txt"),
        ("GET", "/skills/{name}/{file_path:path}.md"),
        # Higress WASM plugin bundle download endpoint.
        ("GET", "/wasm-plugins/{plugin_name}/{version}/{filename}"),
    }
)

# Auditable allowlist of WebSocket routes on api_router that enforce authentication
# inside the handler itself rather than via a FastAPI auth dependency. Each entry
# must be covered by a behavioral rejection test below.
HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES: frozenset[str] = frozenset({"/connect"})


def _collect_dependency_callables(dependant: Dependant) -> Set[Callable]:
    calls: Set[Callable] = set()
    stack = list(dependant.dependencies)
    visited: Set[int] = {id(dep) for dep in stack}
    while stack:
        dep = stack.pop()
        if dep.call is not None:
            calls.add(dep.call)
        for sub_dep in dep.dependencies:
            sub_id = id(sub_dep)
            if sub_id not in visited:
                visited.add(sub_id)
                stack.append(sub_dep)
    return calls


def _find_unauthenticated_http_routes(
    routes: Iterable[object],
) -> Set[Tuple[str, str]]:
    unauthenticated: Set[Tuple[str, str]] = set()
    for route in routes:
        if not isinstance(route, APIRoute):
            continue
        deps = _collect_dependency_callables(route.dependant)
        if not (deps & CORE_AUTH_DEPENDENCIES):
            for method in route.methods:
                unauthenticated.add((method, route.path))
    return unauthenticated


def _find_unauthenticated_websocket_routes(
    routes: Iterable[object],
    auth_dependencies: frozenset[Callable] = WEBSOCKET_AUTH_DEPENDENCIES,
) -> Set[str]:
    unauthenticated: Set[str] = set()
    for route in routes:
        if not isinstance(route, APIWebSocketRoute):
            continue
        deps = _collect_dependency_callables(route.dependant)
        if not (deps & auth_dependencies):
            unauthenticated.add(route.path)
    return unauthenticated


def test_every_api_http_route_requires_auth_or_is_explicitly_public():
    unauthenticated = _find_unauthenticated_http_routes(api_router.routes)

    unexpected = sorted(unauthenticated - PUBLIC_HTTP_ROUTES)
    assert not unexpected, (
        "New HTTP route(s) registered on api_router without an authentication "
        f"dependency: {unexpected}. Wire the route into its intended auth tier in "
        "gpustack/routes/routes.py or, if intentionally public, document it in "
        "PUBLIC_HTTP_ROUTES."
    )

    stale = sorted(PUBLIC_HTTP_ROUTES - unauthenticated)
    assert not stale, (
        "Remove stale entries from PUBLIC_HTTP_ROUTES (route removed or now "
        f"authenticated): {stale}"
    )


def test_every_api_websocket_route_requires_auth_or_is_behaviorally_verified():
    unexpected_route_types = [
        type(route).__name__
        for route in api_router.routes
        if not isinstance(route, (APIRoute, APIWebSocketRoute))
    ]
    assert (
        not unexpected_route_types
    ), f"Unexpected route types mounted on api_router: {unexpected_route_types}"

    unauthenticated_ws = _find_unauthenticated_websocket_routes(api_router.routes)

    unexpected = sorted(unauthenticated_ws - HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES)
    assert not unexpected, (
        "WebSocket route(s) registered on api_router without a WebSocket authentication "
        f"dependency: {unexpected}. Enforce auth via a WebSocket-compatible FastAPI "
        "dependency or add a behavioral rejection test and list it in "
        "HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES."
    )

    stale = sorted(HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES - unauthenticated_ws)
    assert not stale, (
        "Remove stale entries from HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES "
        f"(route removed or now dependency-authenticated): {stale}"
    )


@pytest.mark.parametrize("ws_path", sorted(HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES))
def test_handler_authenticated_websocket_routes_reject_unauthenticated_connections(
    ws_path,
):
    authenticator = SimpleNamespace(authenticate=AsyncMock(return_value=False))
    handler = SimpleNamespace(
        _server_info_getter=lambda _ws: None,
        _client_info_getter=lambda _ws: SimpleNamespace(client_id="c1"),
        handle_server_federation=AsyncMock(
            side_effect=AssertionError("Unexpected federation connection")
        ),
        handle_client_connection=AsyncMock(
            side_effect=AssertionError("Unexpected client connection")
        ),
    )

    app = FastAPI()
    app.include_router(api_router)
    app.dependency_overrides[authenticator_getter] = lambda: authenticator
    app.dependency_overrides[handler_getter] = lambda: handler

    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(ws_path):
                pytest.fail(
                    f"WebSocket route {ws_path} accepted an unauthenticated connection"
                )

    assert exc_info.value.code == 4001
    authenticator.authenticate.assert_awaited_once()
    handler.handle_client_connection.assert_not_awaited()
    handler.handle_server_federation.assert_not_awaited()


def test_router_tiers_carry_expected_auth_and_scope_dependencies():
    for route in management_router.routes:
        if isinstance(route, (APIRoute, APIWebSocketRoute)):
            deps = _collect_dependency_callables(route.dependant)
            route_desc = (
                f"{sorted(route.methods)} {route.path}"
                if isinstance(route, APIRoute)
                else f"WS {route.path}"
            )
            assert (
                management_scope in deps
            ), f"management_router route {route_desc} must enforce management_scope"
            required_auth = (
                CORE_AUTH_DEPENDENCIES
                if isinstance(route, APIRoute)
                else WEBSOCKET_AUTH_DEPENDENCIES
            )
            assert deps & required_auth, (
                f"management_router route {route_desc} "
                "must enforce an authentication dependency"
            )

    for route in inference_router.routes:
        if isinstance(route, (APIRoute, APIWebSocketRoute)):
            deps = _collect_dependency_callables(route.dependant)
            route_desc = (
                f"{sorted(route.methods)} {route.path}"
                if isinstance(route, APIRoute)
                else f"WS {route.path}"
            )
            assert {inference_scope, get_current_user} <= deps, (
                f"inference_router route {route_desc} "
                "must enforce inference_scope and get_current_user"
            )

    for route in benchmark_proxy_router.routes:
        if isinstance(route, (APIRoute, APIWebSocketRoute)):
            deps = _collect_dependency_callables(route.dependant)
            route_desc = (
                f"{sorted(route.methods)} {route.path}"
                if isinstance(route, APIRoute)
                else f"WS {route.path}"
            )
            assert get_worker_principal in deps, (
                f"benchmark_proxy_router route {route_desc} "
                "must enforce get_worker_principal"
            )


def test_route_auth_helpers_catch_unauthenticated_http_and_websocket_routes():
    router = APIRouter()

    @router.get("/unprotected")
    async def unprotected():
        return {"ok": True}

    @router.get("/protected", dependencies=[Depends(get_current_user)])
    async def protected():
        return {"ok": True}

    @router.websocket("/ws-unprotected")
    async def ws_unprotected(websocket: WebSocket):
        await websocket.close()

    @router.websocket("/ws-getter-only")
    async def ws_getter_only(
        websocket: WebSocket,
        _=Depends(authenticator_getter),
    ):
        await websocket.close()

    @router.websocket("/ws-http-auth", dependencies=[Depends(get_current_user)])
    async def ws_http_auth(websocket: WebSocket):
        await websocket.close()

    async def ws_auth(websocket: WebSocket):
        return websocket

    @router.websocket("/ws-protected", dependencies=[Depends(ws_auth)])
    async def ws_protected(websocket: WebSocket):
        await websocket.close()

    assert _find_unauthenticated_http_routes(router.routes) == {("GET", "/unprotected")}
    assert _find_unauthenticated_websocket_routes(
        router.routes, auth_dependencies=frozenset({ws_auth})
    ) == {
        "/ws-unprotected",
        "/ws-getter-only",
        "/ws-http-auth",
    }
