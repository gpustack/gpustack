"""Authentication and authorization invariants across server and worker routes."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Counter as CounterType, FrozenSet, Iterable, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import APIRouter, Depends, FastAPI, Request, WebSocket
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.testclient import TestClient
import httpx
import pytest
from starlette.routing import Route
from starlette.websockets import WebSocketDisconnect

from gpustack.api.auth import (
    gateway_token_auth,
    get_admin_user,
    get_cluster_principal,
    get_current_user,
    get_worker_principal,
    inference_scope,
    management_scope,
    worker_auth as worker_request_auth,
    worker_proxy_auth,
)
from gpustack.api.exceptions import register_handlers
from gpustack.api.route_invariants import (
    HttpRouteKey,
    RouteSignature,
    collect_dependency_callables,
    find_broad_management_write_routes,
    find_extra_routes,
    find_routes_with_dependency,
    find_unauthenticated_http_routes,
    find_unauthenticated_websocket_routes,
    find_unexpected_route_types,
    route_signature,
)
from gpustack.api.tenant import require_org_role, require_platform_admin
from gpustack.config.config import Config
from gpustack.gateway.utils import MCP_HUB_PATH
from gpustack.routes import ui as ui_routes
from gpustack.routes.routes import (
    CLUSTER_SYSTEM_ROUTES,
    SYSTEM_ROUTES,
    api_router,
    benchmark_proxy_router,
    inference_router,
    management_router,
)
from gpustack.schemas.api_keys import PermissionScope
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server import app as server_app
from gpustack.server.db import get_session
from gpustack.websocket_proxy.message_server import (
    authenticator_getter,
    handler_getter,
)
from gpustack.worker import worker as worker_module

CORE_AUTH_DEPENDENCIES: FrozenSet[Callable] = frozenset(
    {
        get_current_user,
        get_admin_user,
        get_cluster_principal,
        get_worker_principal,
        gateway_token_auth,
    }
)

# Router-level dependencies that restrict a management write endpoint to
# platform admins or dedicated worker/cluster system principals.
PRIVILEGED_WRITE_DEPENDENCIES: FrozenSet[Callable] = frozenset(
    {
        get_admin_user,
        require_platform_admin,
        get_worker_principal,
        get_cluster_principal,
    }
)

# FastAPI HTTP auth dependencies require a Request object and cannot authenticate
# WebSocket routes. Keep WebSocket-compatible auth dependencies separate; until one
# exists, every WebSocket route on api_router must be behaviorally verified via
# HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES.
WEBSOCKET_AUTH_DEPENDENCIES: FrozenSet[Callable] = frozenset()

# Auditable allowlist of intentionally unauthenticated HTTP endpoints on api_router.
# Adding a new public endpoint requires an explicit entry here and security review.
PUBLIC_HTTP_ROUTES: FrozenSet[HttpRouteKey] = frozenset(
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
HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES: FrozenSet[str] = frozenset({"/connect"})

# Auditable allowlist of mutating/POST routes on management_router that do not
# carry a router-level admin, system-principal, or OrgRole.OWNER dependency.
# Every entry here either serves self-service / read-only POST queries or
# enforces role and ownership authorization inside its handler.
HANDLER_AUTHORIZED_OR_USER_WRITE_ROUTES: FrozenSet[HttpRouteKey] = frozenset(
    {
        # Caller self-service (own profile and own API keys).
        ("PUT", "/v2/users/me"),
        ("POST", "/v2/api-keys"),
        ("PUT", "/v2/api-keys/{id}"),
        ("DELETE", "/v2/api-keys/{id}"),
        # Read-only POST query / export endpoints (tenant-scoped inside handlers).
        ("POST", "/v2/clusters/{id}/topology/preview"),
        # Read-only: fetches tools/list live from the upstream MCP server.
        ("POST", "/v2/mcp-servers/{id}/tools/discover"),
        # The consumer's test panel: the handler admits anyone who passes the
        # /my-mcp-servers consumption predicate for the server.
        ("POST", "/v2/mcp-servers/{id}/tools/call"),
        ("POST", "/v2/usage/breakdown"),
        ("POST", "/v2/usage/breakdown/export"),
        ("POST", "/v2/usage/breakdown/export/estimate"),
        ("POST", "/v2/usage/details/export"),
        ("POST", "/v2/usage/details/export/estimate"),
        ("POST", "/v2/usage/gpu-instances/breakdown"),
        ("POST", "/v2/usage/gpu-instances/breakdown/export"),
        ("POST", "/v2/usage/gpu-instances/breakdown/export/estimate"),
        ("POST", "/v2/usage/requests/export"),
        ("POST", "/v2/usage/requests/export/estimate"),
        ("POST", "/v2/usage/resource/breakdown"),
        ("POST", "/v2/usage/storage/breakdown"),
        ("POST", "/v2/usage/storage/breakdown/export"),
        ("POST", "/v2/usage/storage/breakdown/export/estimate"),
        # Role-aware assistant endpoints (gated by caller tenant context).
        ("POST", "/v2/assistant/chat"),
        ("POST", "/v2/assistant/chat/stream"),
        ("POST", "/v2/assistant/test"),
        # Allowlisted server-side proxy (enforces URL/method rules and token gating).
        ("DELETE", "/proxy"),
        ("POST", "/proxy"),
        ("PUT", "/proxy"),
        # Handler-enforced org/cluster/infra write authorization.
        ("POST", "/v2/organizations/{org_id}/members"),
        ("PUT", "/v2/organizations/{org_id}/members/{principal_id}"),
        ("DELETE", "/v2/organizations/{org_id}/members/{principal_id}"),
        ("POST", "/v2/cloud-credentials"),
        ("PUT", "/v2/cloud-credentials/{id}"),
        ("DELETE", "/v2/cloud-credentials/{id}"),
        ("POST", "/v2/clusters"),
        ("PUT", "/v2/clusters/{id}"),
        ("DELETE", "/v2/clusters/{id}"),
        ("POST", "/v2/clusters/{id}/set-default"),
        ("POST", "/v2/clusters/{id}/worker-pools"),
        ("POST", "/v2/clusters/{id}/topology/locations"),
        ("DELETE", "/v2/clusters/{id}/proxy/{path:path}"),
        ("PATCH", "/v2/clusters/{id}/proxy/{path:path}"),
        ("POST", "/v2/clusters/{id}/proxy/{path:path}"),
        ("PUT", "/v2/clusters/{id}/proxy/{path:path}"),
        ("POST", "/v2/clusters/{cluster_id}/access"),
        ("DELETE", "/v2/clusters/{cluster_id}/access/{principal_id}"),
        ("PUT", "/v2/worker-pools/{id}"),
        ("DELETE", "/v2/worker-pools/{id}"),
        ("POST", "/v2/workers"),
        ("POST", "/v2/workers/labels"),
        ("PUT", "/v2/workers/{id}"),
        ("DELETE", "/v2/workers/{id}"),
        ("POST", "/v2/gpu-devices/labels"),
        ("PUT", "/v2/gpu-devices/{id}"),
        ("POST", "/v2/inference-backends"),
        ("PUT", "/v2/inference-backends/{id}"),
        ("DELETE", "/v2/inference-backends/{id}"),
        ("POST", "/v2/inference-backends/from-yaml"),
        ("PUT", "/v2/inference-backends/{id}/from-yaml"),
        # GPU Service routes (handler-enforced ownership and role checks).
        ("POST", "/v2/gpu-instance-persistent-volume-types"),
        ("PUT", "/v2/gpu-instance-persistent-volume-types/{id}"),
        ("DELETE", "/v2/gpu-instance-persistent-volume-types/{id}"),
        ("POST", "/v2/gpu-instance-persistent-volumes"),
        ("PUT", "/v2/gpu-instance-persistent-volumes/{id}"),
        ("DELETE", "/v2/gpu-instance-persistent-volumes/{id}"),
        ("POST", "/v2/gpu-instance-ssh-public-keys"),
        ("PUT", "/v2/gpu-instance-ssh-public-keys/{id}"),
        ("DELETE", "/v2/gpu-instance-ssh-public-keys/{id}"),
        ("POST", "/v2/gpu-instance-templates"),
        ("PUT", "/v2/gpu-instance-templates/{id}"),
        ("DELETE", "/v2/gpu-instance-templates/{id}"),
        ("POST", "/v2/gpu-instance-types"),
        ("PUT", "/v2/gpu-instance-types"),
        ("DELETE", "/v2/gpu-instance-types/{name}"),
        ("PUT", "/v2/gpu-instance-types/{name}/activate"),
        ("PUT", "/v2/gpu-instance-types/{name}/deactivate"),
        ("POST", "/v2/gpu-instances"),
        ("PUT", "/v2/gpu-instances/{id}"),
        ("DELETE", "/v2/gpu-instances/{id}"),
        ("PUT", "/v2/gpu-instances/{id}/start"),
        ("PUT", "/v2/gpu-instances/{id}/stop"),
    }
)

# Auditable allowlist of worker HTTP routes not gated by worker_request_auth.
WORKER_PUBLIC_HTTP_ROUTES: FrozenSet[HttpRouteKey] = frozenset(
    {
        ("GET", "/healthz"),
        ("GET", "/readyz"),
        ("GET", "/version"),
        # Worker ext_auth handler (verifies worker/registration token in handler).
        ("GET", "/token-auth"),
    }
)

# Worker inference proxy routes are the only worker endpoints permitted to use
# worker_proxy_auth instead of direct worker_request_auth.
WORKER_PROXY_AUTH_ROUTES: FrozenSet[HttpRouteKey] = frozenset(
    {
        ("DELETE", "/proxy/{path:path}"),
        ("GET", "/proxy/{path:path}"),
        ("HEAD", "/proxy/{path:path}"),
        ("OPTIONS", "/proxy/{path:path}"),
        ("POST", "/proxy/{path:path}"),
    }
)

# OpenAPI documentation routes automatically mounted by FastAPI when enabled.
FASTAPI_DOCS_ROUTES: FrozenSet[RouteSignature] = frozenset(
    {
        ("Route", "/openapi.json", ("GET", "HEAD")),
        ("Route", "/docs", ("GET", "HEAD")),
        ("Route", "/docs/oauth2-redirect", ("GET", "HEAD")),
        ("Route", "/redoc", ("GET", "HEAD")),
    }
)

# Auditable allowlist of routes mounted directly on the server FastAPI app
# outside api_router (OpenAPI docs, handler-authenticated /mcp, and UI static
# asset mounts).
SERVER_APP_BASE_DIRECT_ROUTES: FrozenSet[RouteSignature] = FASTAPI_DOCS_ROUTES | {
    # The built-in assistant's own endpoint, self-authenticating per request.
    ("Route", "/mcp", ()),
    # The aggregate MCP hub; authenticates every request inside McpHub.
    ("Route", MCP_HUB_PATH, ()),
    # Static UI assets and SPA entrypoint mounted by gpustack.routes.ui.register.
    ("Mount", "/css", ()),
    ("Mount", "/js", ()),
    ("Mount", "/static", ()),
    ("APIRoute", "/", ("GET",)),
}
SERVER_APP_BUNDLED_HELP_ROUTES: FrozenSet[RouteSignature] = frozenset(
    {
        ("Mount", "/help", ()),
    }
)
SERVER_APP_ONLINE_HELP_ROUTES: FrozenSet[RouteSignature] = frozenset(
    {
        ("APIRoute", "/help", ("GET",)),
        ("APIRoute", "/help/{path:path}", ("GET",)),
    }
)


def _create_temp_ui_tree(root: Path, *, with_help: bool) -> None:
    """Materialize a minimal UI package tree for real ui.register() inspection."""
    ui_dir = root / "ui"
    for subdir in ("css", "js", "static"):
        (ui_dir / subdir).mkdir(parents=True, exist_ok=True)
    (ui_dir / "index.html").write_text("<html>console</html>", encoding="utf-8")
    if with_help:
        help_dir = root / "help"
        help_dir.mkdir(parents=True, exist_ok=True)
        (help_dir / "index.html").write_text("<html>docs</html>", encoding="utf-8")


def _classify_worker_http_routes(
    routes: Iterable[object],
) -> Tuple[CounterType[HttpRouteKey], CounterType[HttpRouteKey]]:
    """Classify each worker APIRoute individually by its auth dependency.

    Evaluates each route independently and preserves registration counts so a
    duplicate unauthenticated registration sharing an allowlisted path cannot
    be masked by another route with the same signature.

    Returns:
        Tuple of ``(proxy_auth_counts, unauthenticated_counts)``.
    """
    proxy_auth_counts: CounterType[HttpRouteKey] = Counter()
    unauthenticated_counts: CounterType[HttpRouteKey] = Counter()
    for route in routes:
        if not isinstance(route, APIRoute):
            continue
        deps = collect_dependency_callables(route.dependant)
        if worker_proxy_auth in deps:
            for method in route.methods:
                proxy_auth_counts[(method, route.path)] += 1
        elif worker_request_auth not in deps:
            for method in route.methods:
                unauthenticated_counts[(method, route.path)] += 1
    return proxy_auth_counts, unauthenticated_counts


def test_every_api_http_route_requires_auth_or_is_explicitly_public():
    unauthenticated = find_unauthenticated_http_routes(
        api_router.routes, CORE_AUTH_DEPENDENCIES
    )
    expected = Counter(PUBLIC_HTTP_ROUTES)

    unexpected = unauthenticated - expected
    assert not unexpected, (
        "New or duplicate HTTP route(s) registered on api_router without an "
        f"authentication dependency: {sorted(unexpected.items())}. Wire the "
        "route into its intended auth tier in gpustack/routes/routes.py or, "
        "if intentionally public, document it in PUBLIC_HTTP_ROUTES."
    )

    stale = expected - unauthenticated
    assert not stale, (
        "Remove stale entries from PUBLIC_HTTP_ROUTES (route removed or now "
        f"authenticated): {sorted(stale.items())}"
    )


def test_every_api_websocket_route_requires_auth_or_is_behaviorally_verified():
    unexpected_route_types = find_unexpected_route_types(api_router.routes)
    assert (
        not unexpected_route_types
    ), f"Unexpected route types mounted on api_router: {unexpected_route_types}"

    unauthenticated_ws = find_unauthenticated_websocket_routes(
        api_router.routes, WEBSOCKET_AUTH_DEPENDENCIES
    )
    expected = Counter(HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES)

    unexpected = unauthenticated_ws - expected
    assert not unexpected, (
        "WebSocket route(s) registered on api_router without a WebSocket "
        f"authentication dependency: {sorted(unexpected.items())}. Enforce "
        "auth via a WebSocket-compatible FastAPI dependency or add a "
        "behavioral rejection test and list it in "
        "HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES."
    )

    stale = expected - unauthenticated_ws
    assert not stale, (
        "Remove stale entries from HANDLER_AUTHENTICATED_WEBSOCKET_ROUTES "
        f"(route removed or now dependency-authenticated): {sorted(stale.items())}"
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
            deps = collect_dependency_callables(route.dependant)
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
            deps = collect_dependency_callables(route.dependant)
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
            deps = collect_dependency_callables(route.dependant)
            route_desc = (
                f"{sorted(route.methods)} {route.path}"
                if isinstance(route, APIRoute)
                else f"WS {route.path}"
            )
            assert get_worker_principal in deps, (
                f"benchmark_proxy_router route {route_desc} "
                "must enforce get_worker_principal"
            )


def test_management_write_routes_enforce_privileged_authz_or_are_explicitly_listed():
    broad_writes = find_broad_management_write_routes(
        management_router.routes,
        privileged_dependencies=PRIVILEGED_WRITE_DEPENDENCIES,
        allowed_org_roles=frozenset({OrgRole.OWNER}),
    )
    expected = Counter(HANDLER_AUTHORIZED_OR_USER_WRITE_ROUTES)

    unexpected = broad_writes - expected
    assert not unexpected, (
        "Management write route(s) lack router-level admin, system-principal, or "
        f"OrgRole.OWNER authorization: {sorted(unexpected.items())}. Gate the "
        "router/route with get_admin_user or require_org_role(OrgRole.OWNER), "
        "or—if handler-level authorization or member access is deliberate—"
        "document it in HANDLER_AUTHORIZED_OR_USER_WRITE_ROUTES."
    )

    stale = expected - broad_writes
    assert not stale, (
        "Remove stale entries from HANDLER_AUTHORIZED_OR_USER_WRITE_ROUTES "
        f"(route removed or now gated at router level): {sorted(stale.items())}"
    )


@pytest.mark.asyncio
async def test_worker_routes_enforce_worker_auth_and_isolate_proxy_auth(
    monkeypatch, tmp_path
):
    worker = worker_module.Worker.__new__(worker_module.Worker)
    worker._config = SimpleNamespace(
        data_dir=tmp_path,
        disable_openapi_docs=False,
        token="registration-token",
        get_api_port=lambda embedded: 10150,
    )
    worker._address = "127.0.0.1"
    worker._is_embedded = True
    worker._serve_manager = MagicMock()

    server = MagicMock()
    server.return_value.serve = AsyncMock()
    monkeypatch.setattr(worker_module.uvicorn, "Server", server)
    monkeypatch.setattr(worker_module, "read_worker_token", lambda _: "worker-token")
    monkeypatch.setattr(worker_module, "setup_logging", lambda: None)

    await worker._serve_apis()
    app = server.call_args.args[0].app

    # Non-FastAPI routes on the worker app may only be FastAPI's OpenAPI docs.
    non_api_routes = Counter(
        route_signature(route)
        for route in app.routes
        if not isinstance(route, (APIRoute, APIWebSocketRoute))
    )
    expected_docs_counts = Counter(FASTAPI_DOCS_ROUTES)
    unexpected_non_api = non_api_routes - expected_docs_counts
    assert not unexpected_non_api, (
        "Unexpected non-API route(s) mounted on worker app: "
        f"{sorted(unexpected_non_api.items())}"
    )
    stale_non_api = expected_docs_counts - non_api_routes
    assert not stale_non_api, (
        "Missing expected FastAPI docs route(s) on worker app: "
        f"{sorted(stale_non_api.items())}"
    )

    unauthenticated_ws = find_unauthenticated_websocket_routes(
        app.routes, WEBSOCKET_AUTH_DEPENDENCIES
    )
    assert not unauthenticated_ws, (
        "Worker WebSocket route(s) registered without WebSocket authentication: "
        f"{sorted(unauthenticated_ws.items())}"
    )

    # Evaluate each worker APIRoute individually with exact registration counts
    # so duplicate unauthenticated or proxy-auth routes cannot be masked.
    proxy_auth_counts, unauthenticated_counts = _classify_worker_http_routes(app.routes)
    expected_proxy = Counter(WORKER_PROXY_AUTH_ROUTES)
    expected_public = Counter(WORKER_PUBLIC_HTTP_ROUTES)

    unexpected_proxy = proxy_auth_counts - expected_proxy
    assert not unexpected_proxy, (
        "Worker route(s) outside the inference proxy unexpectedly use "
        f"worker_proxy_auth: {sorted(unexpected_proxy.items())}. Management "
        "routes must require worker_request_auth."
    )
    stale_proxy = expected_proxy - proxy_auth_counts
    assert not stale_proxy, (
        "Remove stale entries from WORKER_PROXY_AUTH_ROUTES: "
        f"{sorted(stale_proxy.items())}"
    )

    unexpected_public = unauthenticated_counts - expected_public
    assert not unexpected_public, (
        "Worker HTTP route(s) missing worker_request_auth: "
        f"{sorted(unexpected_public.items())}. Attach Depends(worker_auth) or "
        "document public endpoints in WORKER_PUBLIC_HTTP_ROUTES."
    )
    stale_public = expected_public - unauthenticated_counts
    assert not stale_public, (
        "Remove stale entries from WORKER_PUBLIC_HTTP_ROUTES: "
        f"{sorted(stale_public.items())}"
    )


@pytest.mark.parametrize("with_help", [False, True])
def test_server_create_app_direct_routes_outside_api_router_are_auditable(
    monkeypatch, tmp_path, with_help
):
    _create_temp_ui_tree(tmp_path, with_help=with_help)
    monkeypatch.setattr(ui_routes, "PACKAGE_DIR", str(tmp_path))

    cfg = Config(
        data_dir=str(tmp_path / "data"),
        disable_openapi_docs=False,
        disable_tracing=True,
        jwt_secret_key="test-secret-key-for-route-invariants",
    )
    with (
        patch.object(server_app, "patch_docs"),
        patch.object(server_app, "_load_extension_plugins"),
    ):
        app = server_app.create_app(cfg)

    extra_counts = find_extra_routes(app.routes, api_router.routes)
    expected_routes = SERVER_APP_BASE_DIRECT_ROUTES | (
        SERVER_APP_BUNDLED_HELP_ROUTES if with_help else SERVER_APP_ONLINE_HELP_ROUTES
    )
    expected_counts = Counter(expected_routes)

    unexpected = extra_counts - expected_counts
    assert not unexpected, (
        "Route(s) mounted directly on the server FastAPI app outside api_router: "
        f"{sorted(unexpected.items())}. Register endpoints on api_router or "
        "document audited app-level mounts in SERVER_APP_BASE_DIRECT_ROUTES."
    )
    stale = expected_counts - extra_counts
    assert not stale, (
        "Remove stale entries from server direct-route allowlist: "
        f"{sorted(stale.items())}"
    )

    with TestClient(app) as client:
        response = client.post(
            MCP_HUB_PATH, json={"jsonrpc": "2.0", "id": 1, "method": "ping"}
        )
    assert response.status_code == 401


def test_route_invariant_helpers_catch_unauthenticated_and_duplicate_routes():
    router = APIRouter()

    @router.get("/unprotected")
    async def unprotected():
        return {"ok": True}

    @router.get("/protected", dependencies=[Depends(get_current_user)])
    async def protected():
        return {"ok": True}

    @router.post("/proxy-scoped-mgmt", dependencies=[Depends(worker_proxy_auth)])
    async def proxy_scoped_mgmt():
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

    assert find_unauthenticated_http_routes(
        router.routes, CORE_AUTH_DEPENDENCIES
    ) == Counter(
        {
            ("GET", "/unprotected"): 1,
            ("POST", "/proxy-scoped-mgmt"): 1,
        }
    )
    assert find_unauthenticated_websocket_routes(
        router.routes, frozenset({ws_auth})
    ) == Counter(
        {
            "/ws-unprotected": 1,
            "/ws-getter-only": 1,
            "/ws-http-auth": 1,
        }
    )
    assert find_routes_with_dependency(router.routes, worker_proxy_auth) == Counter(
        {("POST", "/proxy-scoped-mgmt"): 1}
    )
    assert find_unexpected_route_types([Route("/raw", endpoint=lambda req: None)]) == [
        "Route"
    ]

    # Duplicate registration sharing an existing baseline signature must be detected.
    base_router = APIRouter()

    @base_router.post("/v2/workers")
    async def base_worker():
        return {"ok": True}

    duplicate_app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    duplicate_app.include_router(base_router)

    @duplicate_app.post("/v2/workers")
    async def shadowed_worker():
        return {"ok": True}

    assert find_extra_routes(duplicate_app.routes, base_router.routes) == Counter(
        {("APIRoute", "/v2/workers", ("POST",)): 1}
    )

    # Duplicate unauthenticated worker proxy route must not be masked by the
    # authenticated proxy route sharing the same (method, path).
    worker_router = APIRouter()

    @worker_router.get("/proxy/{path:path}", dependencies=[Depends(worker_proxy_auth)])
    async def authed_proxy(path: str):
        return {"path": path}

    @worker_router.get("/proxy/{path:path}")
    async def unauthed_proxy_shadow(path: str):
        return {"path": path}

    proxy_counts, unauthed_counts = _classify_worker_http_routes(worker_router.routes)
    assert proxy_counts == Counter({("GET", "/proxy/{path:path}"): 1})
    assert unauthed_counts == Counter({("GET", "/proxy/{path:path}"): 1})


def test_route_invariant_helpers_catch_underprivileged_write_and_system_routes():
    router = APIRouter()

    @router.post("/member-write", dependencies=[Depends(get_current_user)])
    async def member_write():
        return {"ok": True}

    @router.post("/member-write", dependencies=[Depends(get_current_user)])
    async def duplicate_member_write():
        return {"ok": True}

    @router.post(
        "/explicit-member-role-write",
        dependencies=[Depends(require_org_role(OrgRole.MEMBER))],
    )
    async def explicit_member_role_write():
        return {"ok": True}

    @router.post(
        "/member-with-system-write",
        dependencies=[Depends(require_org_role(OrgRole.MEMBER, allow_system=True))],
    )
    async def member_with_system_write():
        return {"ok": True}

    @router.post(
        "/owner-write",
        dependencies=[Depends(require_org_role(OrgRole.OWNER))],
    )
    async def owner_write():
        return {"ok": True}

    @router.post(
        "/owner-with-system-write",
        dependencies=[Depends(require_org_role(OrgRole.OWNER, allow_system=True))],
    )
    async def owner_with_system_write():
        return {"ok": True}

    @router.post(
        "/system-only-role-write",
        dependencies=[Depends(require_org_role(allow_system=True))],
    )
    async def system_only_role_write():
        return {"ok": True}

    @router.post("/admin-write", dependencies=[Depends(get_admin_user)])
    async def admin_write():
        return {"ok": True}

    @router.post(
        "/platform-admin-write", dependencies=[Depends(require_platform_admin)]
    )
    async def platform_admin_write():
        return {"ok": True}

    @router.post("/worker-write", dependencies=[Depends(get_worker_principal)])
    async def worker_write():
        return {"ok": True}

    assert find_broad_management_write_routes(
        router.routes,
        privileged_dependencies=PRIVILEGED_WRITE_DEPENDENCIES,
        allowed_org_roles=frozenset({OrgRole.OWNER}),
    ) == Counter(
        {
            ("POST", "/member-write"): 2,
            ("POST", "/explicit-member-role-write"): 1,
            ("POST", "/member-with-system-write"): 1,
        }
    )
    assert find_broad_management_write_routes(
        router.routes,
        privileged_dependencies=PRIVILEGED_WRITE_DEPENDENCIES,
        allowed_org_roles=frozenset({OrgRole.OWNER}),
        allow_system=False,
    ) == Counter(
        {
            ("POST", "/member-write"): 2,
            ("POST", "/explicit-member-role-write"): 1,
            ("POST", "/member-with-system-write"): 1,
            ("POST", "/owner-with-system-write"): 1,
            ("POST", "/system-only-role-write"): 1,
        }
    )


SYSTEM_FORBIDDEN_MANAGEMENT_PREFIXES: Tuple[str, ...] = (
    "/proxy",
    "/v2/api-keys",
    "/v2/cloud-credentials",
    "/v2/users",
    "/v2/user-directory",
    "/v2/organizations",
    "/v2/organization-directory",
    "/v2/groups",
    "/v2/config",
    "/debug",
    "/update",
    "/grafana",
    "/prometheus",
)


def test_system_route_allowlists_are_mounted_and_exclude_admin_and_org_mgmt():
    """SYSTEM_ROUTES and CLUSTER_SYSTEM_ROUTES must stay mounted and narrowly scoped."""
    overlap = SYSTEM_ROUTES & CLUSTER_SYSTEM_ROUTES
    assert not overlap, (
        "SYSTEM_ROUTES and CLUSTER_SYSTEM_ROUTES must be disjoint so worker "
        f"service accounts cannot reach cluster-only endpoints: {overlap}"
    )

    mounted = {}
    for route in management_router.routes:
        if not isinstance(route, APIRoute):
            continue
        for method in route.methods:
            mounted.setdefault((method, route.endpoint), []).append(route)

    missing_system = [k for k in SYSTEM_ROUTES if k not in mounted]
    assert not missing_system, (
        "Remove stale SYSTEM_ROUTES entries not mounted on management_router: "
        f"{missing_system}"
    )
    missing_cluster = [k for k in CLUSTER_SYSTEM_ROUTES if k not in mounted]
    assert not missing_cluster, (
        "Remove stale CLUSTER_SYSTEM_ROUTES entries not mounted on management_router: "
        f"{missing_cluster}"
    )

    all_system_entries = SYSTEM_ROUTES | CLUSTER_SYSTEM_ROUTES
    violations = []
    for key in all_system_entries:
        method, _ = key
        for route in mounted[key]:
            deps = collect_dependency_callables(route.dependant)
            if get_admin_user in deps or require_platform_admin in deps:
                violations.append(("admin-only", method, route.path))
            for dep in deps:
                if getattr(dep, "required_org_roles", None) is not None and not getattr(
                    dep, "allow_system", False
                ):
                    violations.append(("org-management-only", method, route.path))
            if any(
                route.path == prefix or route.path.startswith(prefix + "/")
                for prefix in SYSTEM_FORBIDDEN_MANAGEMENT_PREFIXES
            ):
                violations.append(("forbidden-prefix", method, route.path))

    assert not violations, (
        "SYSTEM_ROUTES / CLUSTER_SYSTEM_ROUTES must never include admin, "
        f"org-management-only, or sensitive credential/proxy routes: {violations}"
    )


@pytest.fixture(scope="module")
def api_boundary_app() -> FastAPI:
    app = FastAPI()
    register_handlers(app)
    app.include_router(api_router)
    return app


@pytest.fixture(autouse=True)
def _reset_api_boundary_overrides(api_boundary_app: FastAPI):
    yield
    api_boundary_app.dependency_overrides.clear()


def _fail_session_dependency():
    raise AssertionError("Route bypassed authentication or scope boundary")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope,method,path,payload",
    [
        # Inference-only API key must be blocked across all management router tiers.
        (PermissionScope.INFERENCE, "GET", "/v2/users/me", None),
        (PermissionScope.INFERENCE, "GET", "/v2/api-keys", None),
        (PermissionScope.INFERENCE, "POST", "/v2/api-keys", {"name": "k"}),
        (PermissionScope.INFERENCE, "GET", "/v2/clusters", None),
        (PermissionScope.INFERENCE, "GET", "/v2/cloud-credentials", None),
        (PermissionScope.INFERENCE, "GET", "/v2/models", None),
        (PermissionScope.INFERENCE, "GET", "/v2/model-providers", None),
        (PermissionScope.INFERENCE, "GET", "/v2/model-routes", None),
        (PermissionScope.INFERENCE, "GET", "/v2/workers", None),
        (PermissionScope.INFERENCE, "GET", "/v2/organizations", None),
        (PermissionScope.INFERENCE, "GET", "/proxy?url=http://example.com", None),
        # Management-only API key must be blocked across all inference endpoints.
        (PermissionScope.MANAGEMENT, "GET", "/v1/models", None),
        (
            PermissionScope.MANAGEMENT,
            "POST",
            "/v1/chat/completions",
            {"model": "m", "messages": []},
        ),
        (
            PermissionScope.MANAGEMENT,
            "POST",
            "/v1/embeddings",
            {"model": "m", "input": "hi"},
        ),
        (
            PermissionScope.MANAGEMENT,
            "POST",
            "/v1/rerank",
            {"model": "m", "query": "q", "documents": ["d"]},
        ),
        (PermissionScope.MANAGEMENT, "GET", "/v1-openai/models", None),
    ],
    ids=lambda val: str(val),
)
async def test_api_key_scope_boundaries_isolate_management_and_inference_routers(
    api_boundary_app, scope, method, path, payload
):
    """Inference-only keys cannot reach management routes and vice versa."""
    user = SimpleNamespace(
        id=42,
        username="scoped-user",
        name="scoped-user",
        kind=PrincipalType.USER,
        is_admin=False,
        is_active=True,
        worker=None,
        cluster=None,
    )

    async def fake_current_user(request: Request):
        request.state.api_key = SimpleNamespace(scope=[scope], owner_principal_id=101)
        return user

    api_boundary_app.dependency_overrides[get_current_user] = fake_current_user
    api_boundary_app.dependency_overrides[get_session] = _fail_session_dependency

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(api_boundary_app), base_url="http://server"
    ) as client:
        response = await client.request(method, path, json=payload)

    assert (
        response.status_code == 403
    ), f"{scope} API key {method} {path} returned {response.status_code}: {response.text}"
    body = response.json()
    assert body.get("code") == 403
    assert "does not have permission to access" in body.get("message", "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "principal_kind,method,path,payload",
    [
        # Worker SYSTEM principal cannot access cluster-only, org-mgmt, proxy, or admin routes.
        ("worker", "GET", "/v2/clusters/1/manifests", None),
        ("worker", "GET", "/v2/clusters/1/proxy/api/v1/nodes", None),
        ("worker", "GET", "/v2/model-providers", None),
        ("worker", "POST", "/v2/model-providers", {"name": "p"}),
        ("worker", "GET", "/v2/model-routes", None),
        ("worker", "POST", "/v2/model-routes", {"name": "r"}),
        ("worker", "GET", "/v2/custom-recipes", None),
        ("worker", "GET", "/v2/api-keys", None),
        ("worker", "GET", "/v2/cloud-credentials", None),
        ("worker", "GET", "/v2/users", None),
        ("worker", "GET", "/v2/organizations", None),
        ("worker", "GET", "/v2/config", None),
        ("worker", "GET", "/proxy?url=http://example.com", None),
        # Cluster SYSTEM principal cannot access worker-only, org-mgmt, proxy, or admin routes.
        ("cluster", "POST", "/v2/worker-status", {}),
        ("cluster", "POST", "/v2/worker-heartbeat", {}),
        ("cluster", "GET", "/v2/runner-override-entries", None),
        ("cluster", "POST", "/v2/traces/otlp", {}),
        ("cluster", "GET", "/v2/benchmark-proxy/health", None),
        ("cluster", "GET", "/v2/model-providers", None),
        ("cluster", "GET", "/v2/model-routes", None),
        ("cluster", "GET", "/v2/api-keys", None),
        ("cluster", "GET", "/v2/cloud-credentials", None),
        ("cluster", "GET", "/v2/users", None),
        ("cluster", "GET", "/v2/organizations", None),
        ("cluster", "GET", "/v2/config", None),
        ("cluster", "GET", "/proxy?url=http://example.com", None),
        # Non-admin USER cannot access worker, benchmark-proxy, or admin routes.
        ("user", "POST", "/v2/worker-status", {}),
        ("user", "POST", "/v2/worker-heartbeat", {}),
        ("user", "GET", "/v2/benchmark-proxy/health", None),
        ("user", "GET", "/v2/users", None),
        ("user", "GET", "/v2/organizations", None),
        ("user", "GET", "/v2/ota-sources/catalog", None),
        ("user", "GET", "/v2/config", None),
        ("user", "GET", "/debug/log_level", None),
        ("user", "GET", "/update/", None),
        ("user", "GET", "/grafana/dashboards", None),
        ("user", "GET", "/prometheus/api/v1/query", None),
    ],
)
async def test_principal_tiers_are_confined_to_their_route_boundaries(
    api_boundary_app, principal_kind, method, path, payload
):
    """Worker, cluster, and regular user principals cannot cross into disallowed route tiers."""
    if principal_kind == "worker":
        principal = SimpleNamespace(
            id=7,
            username="system/worker/w1",
            name="system/worker/w1",
            kind=PrincipalType.SYSTEM,
            is_admin=False,
            is_active=True,
            worker=SimpleNamespace(cluster_id=1, owner_principal_id=101),
            cluster=None,
        )
    elif principal_kind == "cluster":
        principal = SimpleNamespace(
            id=8,
            username="system/cluster/c1",
            name="system/cluster/c1",
            kind=PrincipalType.SYSTEM,
            is_admin=False,
            is_active=True,
            worker=None,
            cluster=SimpleNamespace(id=1, owner_principal_id=101),
        )
    else:
        principal = SimpleNamespace(
            id=42,
            username="regular-user",
            name="regular-user",
            kind=PrincipalType.USER,
            is_admin=False,
            is_active=True,
            worker=None,
            cluster=None,
        )

    api_boundary_app.dependency_overrides[get_current_user] = lambda: principal
    api_boundary_app.dependency_overrides[get_session] = _fail_session_dependency

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(api_boundary_app), base_url="http://server"
    ) as client:
        response = await client.request(method, path, json=payload)

    assert response.status_code == 403, (
        f"{principal_kind} {method} {path} returned "
        f"{response.status_code}: {response.text}"
    )
    assert response.json().get("code") == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer gpustack_user_inference_api_key_secret"},
        {"X-API-Key": "gpustack_user_inference_api_key_secret"},
        {"Authorization": "Bearer wrong-token"},
    ],
    ids=["missing", "bearer-api-key", "x-api-key", "wrong-bearer"],
)
@pytest.mark.parametrize("auth_dep", [worker_request_auth, worker_proxy_auth])
async def test_worker_auth_rejects_arbitrary_api_keys_and_missing_credentials(
    auth_dep, headers
):
    """Worker auth dependencies accept only the worker or registration token."""
    app = FastAPI()
    register_handlers(app)
    app.state.token = "worker-secret-token"
    app.state.config = SimpleNamespace(token="registration-secret-token")

    @app.get("/check", dependencies=[Depends(auth_dep)])
    async def _check():
        return {"ok": True}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://worker"
    ) as client:
        denied = await client.get("/check", headers=headers)
        assert denied.status_code == 401

        allowed_worker = await client.get(
            "/check", headers={"Authorization": "Bearer worker-secret-token"}
        )
        assert allowed_worker.status_code == 200

        allowed_reg = await client.get(
            "/check", headers={"X-API-Key": "registration-secret-token"}
        )
        assert allowed_reg.status_code == 200
