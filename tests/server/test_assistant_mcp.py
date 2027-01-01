import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import httpx
import httpx2
import pytest
from fastapi import APIRouter, Depends, Request
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from gpustack.api import auth, tenant
from gpustack.schemas.api_keys import ApiKey, PermissionScope
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
from gpustack.security import new_secret_key_digest
from gpustack.server import (
    app as server_app,
    assistant_config,
    assistant_docs,
    assistant_source,
)
from gpustack.server.assistant_deployment import DeploymentPlanner
from gpustack.server.assistant_tools import (
    ADMIN_ONLY_TOOLS,
    UI_ONLY_TOOLS,
    _TOOLS,
)
from gpustack.server.deps import TenantContextDep
from gpustack.server.model_revisions import build_rollback_preview

_BASE_URL = "http://testserver"
_SECRET = "a" * 32
_ACCEPT = {"accept": "application/json, text/event-stream"}
_MODEL = {
    "id": 5,
    "name": "running-model",
    "source": "huggingface",
    "huggingface_repo_id": "Qwen/Qwen3-0.6B",
    "cluster_id": 1,
    "categories": ["llm"],
    "state": "running",
    "backend": "vLLM",
    "created_at": "2026-01-01T00:00:00Z",
    "updated_at": "2026-01-01T00:00:00Z",
    "replicas": 1,
    "ready_replicas": 1,
}


def _access_key(name):
    return name.encode().hex().ljust(16, "0")


def _api_key(name, secret=_SECRET):
    return f"gpustack_{_access_key(name)}_{secret}"


def _bearer(name, secret=_SECRET):
    return {"authorization": f"Bearer {_api_key(name, secret)}"}


def _page(*items):
    return {"items": items, "pagination": {"total": len(items), "totalPage": 1}}


@pytest.fixture
def app_factory(config, monkeypatch):
    active_sessions = set()
    users = {
        11: Principal(id=11, name="owner"),
        12: Principal(id=12, name="member"),
        13: Principal(id=13, name="admin", is_admin=True),
        14: Principal(id=14, name="system/worker/test", kind=PrincipalType.SYSTEM),
    }
    keys = {
        _access_key(name): ApiKey(
            name=name,
            access_key=_access_key(name),
            hashed_secret_key="fixture",
            secret_key_digest=new_secret_key_digest(
                secret_key=_SECRET, is_custom=False, access_key=_access_key(name)
            ),
            user_id=user_id,
            owner_principal_id=org_id,
            scope=[scope],
        )
        for name, user_id, org_id, scope in [
            ("owner", 11, None, PermissionScope.MANAGEMENT),
            ("member", 12, 72, PermissionScope.MANAGEMENT),
            ("admin", 13, None, PermissionScope.ALL),
            ("system", 14, None, PermissionScope.ALL),
            ("inference", 11, 71, PermissionScope.INFERENCE),
            ("revoked", 11, 71, PermissionScope.MANAGEMENT),
        ]
    }

    @asynccontextmanager
    async def session():
        db = AsyncMock()
        active_sessions.add(db)
        try:
            yield db
        finally:
            active_sessions.remove(db)

    async def role(_session, user_id, org_id):
        return {
            (11, 71): OrgRole.OWNER,
            (12, 72): OrgRole.MEMBER,
        }.get((user_id, org_id))

    monkeypatch.setattr(auth, "async_session", session)
    for module in (
        "assistant_config",
        "assistant_deployment",
        "assistant_optimization",
    ):
        monkeypatch.setattr(f"gpustack.server.{module}.async_session", session)
    monkeypatch.setattr(
        auth.APIKeyService, "get_by_access_key", AsyncMock(side_effect=keys.get)
    )
    monkeypatch.setattr(
        auth.UserService,
        "get_by_id",
        AsyncMock(side_effect=lambda user_id: users.get(user_id)),
    )
    monkeypatch.setattr(
        auth.UserService,
        "get_by_username",
        AsyncMock(side_effect={user.name: user for user in users.values()}.get),
    )
    monkeypatch.setattr(
        auth.RevokedSessionService,
        "is_revoked",
        AsyncMock(return_value=False),
    )
    monkeypatch.setattr(tenant, "_resolve_effective_org_role", role)
    monkeypatch.setattr(tenant, "_user_group_principal_ids", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        tenant, "_accessible_clusters", AsyncMock(return_value=({1}, {71, 72}))
    )
    monkeypatch.setattr(
        Principal,
        "first_by_field",
        AsyncMock(
            side_effect=lambda _session, _field, org_id: Principal(
                id=org_id, name=f"org-{org_id}", kind=PrincipalType.ORG
            )
        ),
    )
    monkeypatch.setattr(server_app.ui, "register", lambda _app: None)
    monkeypatch.setattr(server_app, "patch_docs", lambda _app, _path: None)
    monkeypatch.setattr(server_app, "iter_plugin_classes", lambda: ())

    router = APIRouter(prefix="/v2", dependencies=[Depends(auth.management_scope)])
    cluster = {"id": 1, "name": "test-cluster", "owner_principal_id": 71}
    responses = {
        "clusters": _page(cluster),
        "clusters/1": cluster,
        "models": _page(_MODEL),
        "model-instances": _page({"id": 6, "name": "replica", "state": "running"}),
        **{
            name: _page()
            for name in ("model-sets", "model-files", "benchmarks", "model-routes")
        },
    }

    @router.get("/{path:path}")
    async def read(path: str, request: Request, ctx: TenantContextDep):
        assert not active_sessions
        assert "x-gpustack-access-key" not in request.headers
        assert "x-unrelated" not in request.headers
        if path == "model-sets" and not request.query_params.get("search"):
            return _page({"id": 1, "name": f"catalog-{ctx.current_principal_id}"})
        if path == "models/5":
            return {
                **_MODEL,
                "name": f"running-model-{ctx.current_principal_id}",
                "configuration_fingerprint": "a" * 64,
            }
        return responses[path]

    @router.post("/model-evaluations")
    async def evaluate(body: dict, ctx: TenantContextDep):
        assert not active_sessions
        assert ctx.current_principal_id == 71
        assert body["cluster_id"] == 1
        return {"results": [{"compatible": True} for _ in body["model_specs"]]}

    def create(*, real_routes=False, **overrides):
        cfg = config.model_copy(
            update={"jwt_secret_key": "test-secret" * 4, **overrides}
        )
        with monkeypatch.context() as mount:
            if not real_routes:
                mount.setattr(server_app, "api_router", router)
            return server_app.create_app(cfg)

    return create, keys


def _http(app, **kwargs):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=_BASE_URL, **kwargs
    )


@asynccontextmanager
async def _sdk(app, headers):
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), headers=headers
    ) as client:
        async with streamable_http_client(f"{_BASE_URL}/mcp", http_client=client) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


async def _rpc(client, method, params=None, headers=None):
    return await client.post(
        "/mcp",
        headers={**_ACCEPT, **(headers or {})},
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
    )


async def _tool(session, tool_name, **arguments):
    result = await session.call_tool(tool_name, arguments)
    assert not result.is_error, result.content
    assert json.loads(result.content[0].text) == result.structured_content
    return result.structured_content


@pytest.mark.asyncio
async def test_direct_initialize_and_lifespan(app_factory):
    create, _ = app_factory
    app = create()
    for _ in range(2):
        async with app.router.lifespan_context(app), _http(app) as client:
            response = await _rpc(
                client,
                "initialize",
                {
                    "protocolVersion": "2025-11-25",
                    "clientInfo": {"name": "test", "version": "1"},
                    "capabilities": {},
                },
                _bearer("admin"),
            )
            assert response.status_code == 200, response.text
            assert response.json()["result"]["serverInfo"]["name"] == "GPUStack"
            assert "mcp-session-id" not in response.headers
        assert app.state.http_client.closed
        assert app.state.http_client_no_proxy.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "headers", "status"),
    [
        ("POST", {}, 401),
        ("GET", {}, 401),
        ("DELETE", {}, 401),
        ("POST", _bearer("admin", "wrong"), 401),
        ("POST", _bearer("inference"), 403),
        ("POST", _bearer("system"), 403),
        ("POST", {**_bearer("owner"), "x-organization-id": "72"}, 403),
        ("POST", {**_bearer("admin"), "x-organization-id": "invalid"}, 422),
    ],
)
async def test_authentication_matrix(app_factory, method, headers, status):
    create, _ = app_factory
    app = create()
    async with app.router.lifespan_context(app), _http(app) as client:
        response = await client.request(
            method, "/mcp", headers={**_ACCEPT, **headers}, json={}
        )
    assert response.status_code == status, response.text


@pytest.mark.asyncio
async def test_revocation_takes_effect_on_next_request(app_factory):
    create, keys = app_factory
    app = create()
    async with (
        app.router.lifespan_context(app),
        _http(app, headers=_bearer("revoked")) as client,
    ):
        assert (await _rpc(client, "tools/list")).status_code == 200
        del keys[_access_key("revoked")]
        assert (await _rpc(client, "tools/list")).status_code == 401


@pytest.mark.asyncio
async def test_stateless_role_visibility_and_tenant_loopback(app_factory):
    create, _ = app_factory
    owner_app, member_app = create(), create()
    owner_headers = {
        **_bearer("owner"),
        "x-organization-id": "71",
        "x-gpustack-access-key": "ignored",
        "x-unrelated": "ignored",
    }
    member_headers = {
        "x-api-key": _api_key("member"),
        "x-organization-id": "71",
    }
    async with (
        owner_app.router.lifespan_context(owner_app),
        member_app.router.lifespan_context(member_app),
        _sdk(owner_app, owner_headers) as owner,
        _sdk(owner_app, _bearer("admin")) as admin,
        _http(member_app, headers=member_headers) as member,
    ):
        owner_list, admin_list, member_list = await asyncio.gather(
            owner.list_tools(), admin.list_tools(), _rpc(member, "tools/list")
        )
        exposed = set(_TOOLS) - UI_ONLY_TOOLS
        owner_names = {tool.name for tool in owner_list.tools}
        admin_names = {tool.name for tool in admin_list.tools}
        model_observability = {
            "inspect_request_trace",
            "lookup_request_traces",
            "get_model_metrics",
        }
        system_diagnostics = {
            "inspect_system_health",
            "query_system_logs",
            "inspect_gpustack_source",
        }
        assert admin_names == exposed
        assert owner_names == exposed - ADMIN_ONLY_TOOLS
        assert model_observability <= owner_names
        assert system_diagnostics <= admin_names
        assert system_diagnostics.isdisjoint(owner_names)
        open_world = {
            "plan_deployment",
            "evaluate_deployment",
            "propose_model_change",
            "query_system_logs",
            "get_model_metrics",
            "get_resource_metrics",
            "get_benchmarks",
            "inspect_model_diagnostics",
            "inspect_request_trace",
            "lookup_request_traces",
        }
        for listing in (owner_list, admin_list):
            for tool in listing.tools:
                assert tool.annotations.read_only_hint is True
                assert tool.annotations.destructive_hint is False
                assert tool.annotations.open_world_hint is (tool.name in open_world)
                assert tool.input_schema["type"] == "object"
        assert member_list.status_code == 200, member_list.text
        assert "mcp-session-id" not in member_list.headers
        member_names = {tool["name"] for tool in member_list.json()["result"]["tools"]}
        assert member_names == {
            "search_docs",
            "read_doc",
            "lookup_runtime_config",
            "get_deployment_guide",
            "get_resources",
            "get_resource_metrics",
            "inspect_cluster_context",
            "search_catalog",
            "get_catalog_specs",
            "get_inference_backends",
            "get_cluster_topology",
            "resolve_pd_modes",
        }
        assert (model_observability | system_diagnostics).isdisjoint(member_names)
        assert "enable_capabilities" not in admin_names | owner_names | member_names

        owner_result, member_result = await asyncio.gather(
            _tool(owner, "get_deployments", model_id=5),
            _rpc(member, "tools/call", {"name": "search_catalog"}),
        )
        assert owner_result["models"]["name"] == "running-model-71"
        (entry,) = member_result.json()["result"]["structuredContent"]["items"]
        assert entry["name"] == "catalog-72"
        owner_on_second_app = await _rpc(member, "tools/list", headers=owner_headers)
        assert {
            tool["name"] for tool in owner_on_second_app.json()["result"]["tools"]
        } == owner_names
        for name in sorted(system_diagnostics):
            result = await owner.call_tool(name, {})
            assert result.is_error
            assert "platform administrator" in result.structured_content["error"]
        for denied in ("plan_deployment", "propose_deployment", "create_model"):
            response = await _rpc(member, "tools/call", {"name": denied})
            assert response.json()["result"]["isError"] is True


@pytest.mark.asyncio
async def test_member_tool_permissions_match_management_routes(app_factory):
    create, _ = app_factory
    app = create(real_routes=True)
    paths = {
        "get_deployments": "/models",
        "inspect_model_diagnostics": "/models/5",
        "inspect_model_instance": "/model-instances/6",
        "get_model_instance_logs": "/model-instances/6/logs",
        "get_benchmarks": "/benchmarks",
        "get_cache_services": "/cache-services",
        "get_model_files": "/model-files",
    }
    async with (
        app.router.lifespan_context(app),
        _http(app, headers=_bearer("member")) as member,
    ):
        listing = await _rpc(member, "tools/list")
        names = {tool["name"] for tool in listing.json()["result"]["tools"]}
        for name, path in paths.items():
            response = await member.get(f"/v2{path}")
            assert response.status_code == 403, (path, response.text)
            assert response.json()["message"] == "Insufficient organization role"
            assert name not in names
            response = await _rpc(member, "tools/call", {"name": name})
            result = response.json()["result"]
            assert result["isError"]
            assert "organization owner" in result["structuredContent"]["error"]


@pytest.mark.asyncio
async def test_host_and_origin_checked_before_authentication(app_factory):
    create, _ = app_factory
    app = create(server_external_url="https://stack.example")
    lookup = auth.APIKeyService.get_by_access_key
    async with (
        app.router.lifespan_context(app),
        _http(app, headers=_bearer("admin")) as client,
    ):
        headers = {"host": "Stack.Example:8443", "origin": "https://evil.example"}
        assert (await _rpc(client, "tools/list", headers=headers)).status_code == 403
        assert (await _rpc(client, "tools/list")).status_code == 421
        lookup.assert_not_awaited()
        headers["origin"] = "https://stack.example"
        assert (await _rpc(client, "tools/list", headers=headers)).status_code == 200
        lookup.assert_awaited_once()


@pytest.mark.asyncio
async def test_mcp_diagnostics_and_source_tools(app_factory, monkeypatch):
    from gpustack.server import assistant_optimization

    create, _ = app_factory
    app = create()
    lookup = AsyncMock(return_value={"available": True, "total_matches": 1})
    source = AsyncMock(return_value={"available": True, "matches": []})
    metrics = AsyncMock(return_value={"available": True})
    monkeypatch.setattr(assistant_source, "lookup_runtime_config", lookup)
    monkeypatch.setattr(assistant_source, "inspect_gpustack_source", source)
    monkeypatch.setattr(assistant_optimization, "fetch_model_metrics", metrics)
    async with (
        app.router.lifespan_context(app),
        _sdk(app, _bearer("member")) as member,
        _sdk(app, _bearer("admin")) as admin,
    ):
        config = await _tool(member, "lookup_runtime_config", query="port", kind="cli")
        assert config["total_matches"] == 1
        diagnosis = await member.call_tool(
            "inspect_model_diagnostics", {"model_id": 5, "include_logs": False}
        )
        assert diagnosis.is_error
        assert "organization owner" in diagnosis.structured_content["error"]
        metrics.assert_not_awaited()
        denied = await member.call_tool(
            "inspect_gpustack_source", {"mode": "keyword", "keyword": "worker"}
        )
        assert denied.is_error
        assert "platform administrator" in denied.structured_content["error"]
        source.assert_not_awaited()
        inspected = await _tool(
            admin, "inspect_gpustack_source", mode="keyword", keyword="worker"
        )
        assert inspected == source.return_value
        ui_only = await admin.call_tool("enable_capabilities", {"domains": ["deploy"]})
        assert ui_only.is_error
        assert "Web UI" in ui_only.structured_content["error"]
    lookup.assert_awaited_once_with(query="port", kind="cli", limit=8)
    source.assert_awaited_once()


@pytest.mark.asyncio
async def test_cookie_and_reverse_proxy_headers(app_factory):
    create, _ = app_factory
    app = create(server_external_url="https://stack.example")
    cookie = app.state.jwt_manager.create_jwt_token("owner", user_id=11)
    async with (
        app.router.lifespan_context(app),
        _http(app, cookies={auth.SESSION_COOKIE_NAME: cookie}) as client,
    ):
        headers = {
            "x-forwarded-host": "stack.example",
            "origin": "https://stack.example",
            "x-organization-id": "71",
        }
        result = await _rpc(
            client,
            "tools/call",
            {"name": "get_deployments", "arguments": {"model_id": 5}},
            headers,
        )
        assert result.status_code == 200, result.text
        assert result.json()["result"]["structuredContent"]["models"]["name"] == (
            "running-model-71"
        )
        assert (
            await _rpc(
                client,
                "tools/list",
                headers={**headers, "origin": "https://evil.example"},
            )
        ).status_code == 403
        assert (await _rpc(client, "tools/list")).status_code == 421


@pytest.mark.asyncio
async def test_stateless_plans(app_factory, monkeypatch):
    monkeypatch.setattr(DeploymentPlanner, "_validate_deployment", AsyncMock())
    create, _ = app_factory
    app = create()
    async with (
        app.router.lifespan_context(app),
        _sdk(app, {**_bearer("owner"), "x-organization-id": "71"}) as session,
    ):
        deployment = await _tool(
            session,
            "plan_deployment",
            model_query="Qwen/Qwen3-0.6B",
            name="new-deployment",
        )
        assert deployment["status"] == "ready", deployment
        (plan,) = deployment["plans"]
        assert plan["payload"]["huggingface_repo_id"] == "Qwen/Qwen3-0.6B"
        assert plan["compatible"] is True
        assert "plan_id" not in plan

        model = Model(**_MODEL, owner_principal_id=71)
        endpoint = ModelInstance(
            id=6, name="replica", state="running", model_id=model.id
        )
        monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
        monkeypatch.setattr(
            ModelInstance, "all_by_field", AsyncMock(return_value=[endpoint])
        )
        benchmark = await _tool(session, "plan_benchmark", model_id=5, goal="latency")
        assert benchmark["status"] == "ready"
        assert benchmark["payload"]["model_instance_name"] == "replica"
        assert benchmark["payload"]["profile"] == "Custom"
        assert benchmark["payload"]["auto_tune"] is False
        assert "plan_id" not in benchmark


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "arguments", "after", "evaluated"),
    [
        ("scale", {"replicas": 2}, {"replicas": 2}, True),
        (
            "update",
            {"config": {"parameters": {"--max-model-len": "4096"}}},
            {"backend_parameters": ["--max-model-len=4096"]},
            True,
        ),
        ("restart", {}, {}, False),
        ("delete", {}, {}, False),
        ("rollback", {"revision": 1}, {"backend_version": "0.15.1"}, True),
    ],
)
async def test_stateless_model_change_previews(
    app_factory, monkeypatch, operation, arguments, after, evaluated
):
    create, _ = app_factory
    app = create()
    monkeypatch.setattr(
        assistant_config,
        "_model_revision",
        AsyncMock(
            side_effect=lambda model, revision: build_rollback_preview(
                model,
                ModelRevision(model_id=model.id, revision=2, spec={}),
                ModelRevision(
                    model_id=model.id,
                    revision=revision,
                    spec={"backend_version": "0.15.1"},
                ),
                None,
            )
        ),
    )
    async with (
        app.router.lifespan_context(app),
        _sdk(app, {**_bearer("owner"), "x-organization-id": "71"}) as session,
    ):
        result = await _tool(
            session,
            "propose_model_change",
            model_id=5,
            operation=operation,
            **arguments,
        )
        assert result["type"] == f"{operation}_model"
        assert result["before"]["replicas"] == 1
        assert result["after"] == after
        if operation == "delete":
            assert result["configuration_fingerprint"] == "a" * 64
        if operation == "rollback":
            assert result["rollback_context"] == {
                "expected_saved_revision": 2,
                "expected_running_revision": None,
                "expected_target_revision": None,
            }
        assert result["evaluation"] == ({"compatible": True} if evaluated else None)
        assert result["requires_confirmation"] is True


@pytest.mark.asyncio
async def test_member_can_search_and_read_offline_docs(
    app_factory, monkeypatch, tmp_path
):
    create, _ = app_factory
    app = create()
    index = tmp_path / "search" / "search_index.json"
    index.parent.mkdir()
    index.write_text(
        json.dumps(
            {
                "docs": [
                    {
                        "location": "user-guide/tuning/",
                        "title": "Latency tuning",
                        "text": "Latency and throughput trade-offs. " * 240,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(assistant_docs, "_HELP_DIR", tmp_path)
    async with (
        app.router.lifespan_context(app),
        _sdk(app, _bearer("member")) as session,
    ):
        hits = await _tool(session, "search_docs", query="latency tuning")
        (hit,) = hits["results"]
        section = await _tool(session, "read_doc", location=hit["location"])
        assert section["title"] == "Latency tuning"
        assert section["truncated"] is True
        assert 3072 < len(section["content"].encode("utf-8")) <= 6144


@pytest.mark.parametrize(
    "schedule, policy, owned",
    [
        (None, None, False),
        ({"enabled": True}, None, True),
        ({"enabled": True}, {"enabled": False}, True),
        ({"enabled": True}, {"enabled": True}, False),
        ({"enabled": False}, None, False),
    ],
)
def test_who_sets_the_count(schedule, policy, owned):
    row = {"scaling_schedule": schedule, "autoscaling_policy": policy}
    assert assistant_config._schedule_owns_replicas(row) is owned
