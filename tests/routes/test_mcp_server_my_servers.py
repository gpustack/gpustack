"""The member consumption view for MCP servers and the tightened management reads.

The list predicate is the SQL mirror of the data-plane rule
``mcp_server_allowed_for_user``: live, enabled, and either PUBLIC/AUTHED or
covered by a live grant naming one of the caller's principal ids. The tests
run the real query against an in-memory SQLite database so pagination and
the EXISTS subquery are exercised rather than mocked.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Optional, Set
from unittest.mock import AsyncMock

from fastapi import FastAPI
import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import mcp_servers
from gpustack.schemas.mcp_servers import (
    McpServer,
    McpServerListParams,
    McpServerPrincipalLink,
)
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
    platform_principal_id,
)
from gpustack.server.db import get_session
from gpustack.server.mcp_client import McpClientError

ORG_A_ID = 101
ORG_B_ID = 202
MEMBER_ID = 1001
OWNER_ID = 1002
OUTSIDER_ID = 2002
GROUP_ID = 300
ADMIN_ID = 900


def _ctx(
    user_id: int,
    *,
    is_admin: bool = False,
    current_principal_id: Optional[int] = ORG_A_ID,
    org_role: Optional[OrgRole] = OrgRole.MEMBER,
) -> TenantContext:
    user = SimpleNamespace(id=user_id, is_admin=is_admin, kind=PrincipalType.USER)
    return TenantContext(
        user=user,
        is_platform_admin=is_admin,
        current_principal_id=current_principal_id,
        org_role=org_role,
    )


def _member_ctx() -> TenantContext:
    return _ctx(MEMBER_ID, current_principal_id=ORG_A_ID, org_role=OrgRole.MEMBER)


def _owner_ctx() -> TenantContext:
    return _ctx(OWNER_ID, current_principal_id=ORG_A_ID, org_role=OrgRole.OWNER)


def _outsider_ctx() -> TenantContext:
    return _ctx(OUTSIDER_ID, current_principal_id=ORG_B_ID, org_role=OrgRole.MEMBER)


def _admin_all_ctx() -> TenantContext:
    return _ctx(ADMIN_ID, is_admin=True, current_principal_id=None, org_role=None)


def _admin_act_as_ctx() -> TenantContext:
    return _ctx(ADMIN_ID, is_admin=True, current_principal_id=ORG_A_ID)


def _server(
    slug: str,
    policy: AccessPolicyEnum = AccessPolicyEnum.AUTHED,
    *,
    enabled: bool = True,
    owner_principal_id: int = ORG_A_ID,
) -> McpServer:
    return McpServer(
        name=slug,
        slug=slug,
        endpoint_url="https://mcp.example.com/mcp",
        access_policy=policy,
        enabled=enabled,
        owner_principal_id=owner_principal_id,
    )


async def _add(session: AsyncSession, row):
    session.add(row)
    await session.commit()
    await session.refresh(row)
    return row


async def _grant(session: AsyncSession, server_id: int, principal_id: int):
    return await _add(
        session,
        McpServerPrincipalLink(mcp_server_id=server_id, principal_id=principal_id),
    )


async def _seed_principals(session: AsyncSession) -> None:
    session.add_all(
        [
            Principal(
                id=platform_principal_id(),
                name="default",
                kind=PrincipalType.ORG,
            ),
            Principal(id=ORG_A_ID, name="org-a", kind=PrincipalType.ORG),
            Principal(id=ORG_B_ID, name="org-b", kind=PrincipalType.ORG),
            Principal(id=MEMBER_ID, name="member", kind=PrincipalType.USER),
            Principal(id=OWNER_ID, name="owner", kind=PrincipalType.USER),
            Principal(id=OUTSIDER_ID, name="outsider", kind=PrincipalType.USER),
            Principal(id=GROUP_ID, name="group-a", kind=PrincipalType.GROUP),
            Principal(
                id=ADMIN_ID,
                name="admin",
                kind=PrincipalType.USER,
                is_admin=True,
            ),
        ]
    )
    await session.commit()
    session.add_all(
        [
            PrincipalMembership(
                parent_principal_id=ORG_A_ID,
                member_principal_id=MEMBER_ID,
                role=OrgRole.MEMBER,
            ),
            PrincipalMembership(
                parent_principal_id=ORG_A_ID,
                member_principal_id=OWNER_ID,
                role=OrgRole.OWNER,
            ),
            PrincipalMembership(
                parent_principal_id=ORG_B_ID,
                member_principal_id=OUTSIDER_ID,
                role=OrgRole.MEMBER,
            ),
            PrincipalMembership(
                parent_principal_id=GROUP_ID,
                member_principal_id=MEMBER_ID,
            ),
            PrincipalMembership(
                parent_principal_id=ORG_A_ID,
                member_principal_id=GROUP_ID,
                role=OrgRole.MEMBER,
            ),
        ]
    )
    await session.commit()


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all,
            tables=[
                Principal.__table__,
                PrincipalMembership.__table__,
                McpServer.__table__,
                McpServerPrincipalLink.__table__,
            ],
        )
    async with AsyncSession(engine, expire_on_commit=False) as s:
        await _seed_principals(s)
        yield s
    await engine.dispose()


@pytest.fixture
def app() -> FastAPI:
    application = FastAPI()
    register_handlers(application)
    application.include_router(
        mcp_servers.my_mcp_servers_router, prefix="/my-mcp-servers"
    )
    application.include_router(mcp_servers.router, prefix="/mcp-servers")
    return application


def _client(
    app: FastAPI, session: AsyncSession, ctx: TenantContext
) -> httpx.AsyncClient:
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = lambda: ctx
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://server"
    )


async def _page(session: AsyncSession, ctx: TenantContext):
    return await mcp_servers._paginated_my_mcp_servers(
        session, ctx, McpServerListParams(page=1, perPage=100), None
    )


async def _slugs(session: AsyncSession, ctx: TenantContext) -> Set[str]:
    result = await _page(session, ctx)
    return {item.slug for item in result.items}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy", list(AccessPolicyEnum), ids=lambda policy: policy.value
)
@pytest.mark.parametrize("grant", [None, "user", "group", "org"])
@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "disabled"])
async def test_my_server_membership_mirrors_the_data_plane_rule(
    session, policy, grant, enabled
):
    slug = f"srv-{policy.value}-{grant}-{enabled}"
    server = await _add(session, _server(slug, policy, enabled=enabled))
    if grant == "user":
        await _grant(session, server.id, MEMBER_ID)
    elif grant == "group":
        await _grant(session, server.id, GROUP_ID)
    elif grant == "org":
        await _grant(session, server.id, ORG_A_ID)

    member_allowed = enabled and await mcp_servers.mcp_server_allowed_for_user(
        session, server, SimpleNamespace(id=MEMBER_ID, is_admin=False)
    )
    owner_allowed = enabled and await mcp_servers.mcp_server_allowed_for_user(
        session, server, SimpleNamespace(id=OWNER_ID, is_admin=False)
    )

    member_slugs = await _slugs(session, _member_ctx())
    owner_slugs = await _slugs(session, _owner_ctx())
    admin_slugs = await _slugs(session, _admin_all_ctx())
    act_as_slugs = await _slugs(session, _admin_act_as_ctx())

    assert (slug in member_slugs) is member_allowed
    assert (slug in owner_slugs) is owner_allowed
    assert (slug in admin_slugs) is enabled
    assert (slug in act_as_slugs) is (
        enabled
        and (
            policy in (AccessPolicyEnum.PUBLIC, AccessPolicyEnum.AUTHED)
            or grant == "org"
        )
    )


@pytest.mark.asyncio
async def test_a_cross_org_authed_server_is_visible_to_a_member(session):
    server = await _add(
        session,
        _server(
            "other-org-authed", AccessPolicyEnum.AUTHED, owner_principal_id=ORG_B_ID
        ),
    )

    assert "other-org-authed" in await _slugs(session, _member_ctx())
    assert server.id in {
        item.id for item in (await _page(session, _member_ctx())).items
    }


@pytest.mark.asyncio
async def test_disabled_and_ungranted_rows_never_appear(session):
    await _add(session, _server("disabled", AccessPolicyEnum.PUBLIC, enabled=False))
    await _add(session, _server("ungranted", AccessPolicyEnum.ALLOWED_PRINCIPALS))
    deleted = _server("deleted", AccessPolicyEnum.PUBLIC)
    deleted.deleted_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    await _add(session, deleted)

    assert await _slugs(session, _member_ctx()) == set()
    assert "disabled" not in await _slugs(session, _admin_all_ctx())
    assert "ungranted" in await _slugs(session, _admin_all_ctx())
    assert "deleted" not in await _slugs(session, _admin_all_ctx())


@pytest.mark.asyncio
async def test_pagination_has_no_holes(session):
    for index in range(5):
        await _add(session, _server(f"qual-{index}", AccessPolicyEnum.PUBLIC))
    for index in range(10):
        await _add(
            session,
            _server(f"skip-{index}", AccessPolicyEnum.PUBLIC, enabled=False),
        )

    page = await mcp_servers._paginated_my_mcp_servers(
        session, _member_ctx(), McpServerListParams(page=1, perPage=10), None
    )

    assert page.pagination.total == 5
    assert sorted(item.slug for item in page.items) == [
        f"qual-{index}" for index in range(5)
    ]


@pytest.mark.asyncio
async def test_management_list_is_unchanged_for_owners_and_admins(session, monkeypatch):
    await _add(session, _server("disabled", AccessPolicyEnum.PUBLIC, enabled=False))
    await _add(session, _server("ungranted", AccessPolicyEnum.ALLOWED_PRINCIPALS))
    await _add(
        session,
        _server(
            "other-org",
            AccessPolicyEnum.AUTHED,
            owner_principal_id=ORG_B_ID,
        ),
    )

    @asynccontextmanager
    async def _fake_async_session():
        yield session

    monkeypatch.setattr(mcp_servers, "async_session", _fake_async_session)

    owner_page = await mcp_servers.get_mcp_servers(
        _owner_ctx(), McpServerListParams(page=1, perPage=100)
    )
    admin_page = await mcp_servers.get_mcp_servers(
        _admin_all_ctx(), McpServerListParams(page=1, perPage=100)
    )

    assert {item.slug for item in owner_page.items} == {
        "disabled",
        "ungranted",
    }
    assert {item.slug for item in admin_page.items} == {
        "disabled",
        "ungranted",
        "other-org",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ctx_factory,slug,management_status,consumption_status",
    [
        (_member_ctx, "hidden", 404, 404),
        (_outsider_ctx, "hidden", 404, 404),
        (_member_ctx, "granted", 200, 200),
        (_owner_ctx, "hidden", 200, 404),
        (_admin_all_ctx, "hidden", 200, 200),
        (_admin_act_as_ctx, "hidden", 200, 404),
    ],
    ids=[
        "member-without-grant",
        "other-org-member-without-grant",
        "member-with-grant",
        "owner-without-grant",
        "admin-all",
        "admin-act-as",
    ],
)
async def test_management_reads_and_consumption_detail(
    app, session, monkeypatch, ctx_factory, slug, management_status, consumption_status
):
    hidden = await _add(session, _server("hidden", AccessPolicyEnum.ALLOWED_PRINCIPALS))
    granted = await _add(
        session, _server("granted", AccessPolicyEnum.ALLOWED_PRINCIPALS)
    )
    await _grant(session, granted.id, MEMBER_ID)
    server = hidden if slug == "hidden" else granted

    discover = AsyncMock(
        return_value=SimpleNamespace(
            tools=[], session_required=False, protocol_version=None
        )
    )
    monkeypatch.setattr(mcp_servers, "discover_tools", discover)
    monkeypatch.setattr(mcp_servers, "_record_discovery", AsyncMock())

    async with _client(app, session, ctx_factory()) as client:
        detail = await client.get(f"/mcp-servers/{server.id}")
        tools = await client.post(f"/mcp-servers/{server.id}/tools/discover")
        config = await client.get(f"/mcp-servers/{server.id}/client-config")
        mine = await client.get(f"/my-mcp-servers/{server.id}")

    assert detail.status_code == management_status
    assert tools.status_code == management_status
    assert config.status_code == management_status
    assert mine.status_code == consumption_status

    if management_status == 200:
        discover.assert_awaited_once()
    else:
        discover.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "external_url,expected_base",
    [
        ("https://mcp.example.io/", "https://mcp.example.io"),
        (None, "http://server"),
    ],
    ids=["configured-external-url-wins", "falls-back-to-request"],
)
async def test_client_config_base_url_prefers_server_external_url(
    app, session, monkeypatch, external_url, expected_base
):
    server = await _add(session, _server("clientcfg", AccessPolicyEnum.AUTHED))
    monkeypatch.setattr(
        mcp_servers,
        "get_global_config",
        lambda: SimpleNamespace(server_external_url=external_url),
    )

    async with _client(app, session, _owner_ctx()) as client:
        config = await client.get(f"/mcp-servers/{server.id}/client-config")

    assert config.status_code == 200
    assert config.json()["path"] == "/mcp/org-a/clientcfg"
    claude = json.loads(config.json()["claude"])
    assert claude["mcpServers"]["clientcfg"]["url"] == (
        f"{expected_base}/mcp/org-a/clientcfg"
    )


@pytest.mark.asyncio
async def test_a_denied_management_read_has_the_unknown_id_shape(app, session):
    hidden = await _add(session, _server("hidden", AccessPolicyEnum.ALLOWED_PRINCIPALS))

    async with _client(app, session, _member_ctx()) as client:
        denied = await client.get(f"/mcp-servers/{hidden.id}")
        unknown = await client.get("/mcp-servers/999999")

    assert denied.status_code == unknown.status_code == 404
    assert denied.json()["code"] == unknown.json()["code"] == 404
    assert denied.json()["reason"] == unknown.json()["reason"]
    assert denied.json()["message"] == f"MCP server {hidden.id} not found"


@pytest.mark.asyncio
async def test_a_disabled_server_is_hidden_from_members_but_not_managers(
    app, session, monkeypatch
):
    disabled = await _add(
        session, _server("disabled", AccessPolicyEnum.PUBLIC, enabled=False)
    )
    monkeypatch.setattr(mcp_servers, "_record_discovery", AsyncMock())
    monkeypatch.setattr(
        mcp_servers,
        "discover_tools",
        AsyncMock(
            return_value=SimpleNamespace(
                tools=[], session_required=False, protocol_version=None
            )
        ),
    )

    async with _client(app, session, _member_ctx()) as client:
        assert (await client.get(f"/mcp-servers/{disabled.id}")).status_code == 404
        assert (await client.get(f"/my-mcp-servers/{disabled.id}")).status_code == 404

    async with _client(app, session, _owner_ctx()) as client:
        assert (await client.get(f"/mcp-servers/{disabled.id}")).status_code == 200
        assert (
            await client.post(f"/mcp-servers/{disabled.id}/tools/discover")
        ).status_code == 200
        assert (
            await client.get(f"/mcp-servers/{disabled.id}/client-config")
        ).status_code == 200


@pytest.mark.asyncio
async def test_the_member_projection_hides_the_endpoint_and_policy(
    app, session, monkeypatch
):
    """A member can call the server, not manage it: the consumption view
    carries no upstream address, policy or credential block."""
    server = _server("member-view", AccessPolicyEnum.AUTHED)
    server.auth = {"type": "bearer", "token": "stored-secret"}
    server.upstream_path = "/mcp"
    server = await _add(session, server)

    @asynccontextmanager
    async def _fake_async_session():
        yield session

    monkeypatch.setattr(mcp_servers, "async_session", _fake_async_session)

    async with _client(app, session, _member_ctx()) as client:
        listing = await client.get("/my-mcp-servers")
        detail = await client.get(f"/my-mcp-servers/{server.id}")

    assert listing.status_code == detail.status_code == 200
    item = listing.json()["items"][0]
    assert detail.json() == item
    assert set(item) <= {
        "id",
        "slug",
        "name",
        "display_name",
        "description",
        "path",
        "enabled",
        "hub_enabled",
        "state",
        "state_message",
        "last_checked_at",
        "created_at",
    }
    for field in ("endpoint_url", "upstream_path", "access_policy", "auth"):
        assert field not in item
    assert item["path"] == "/mcp/org-a/member-view"

    async with _client(app, session, _owner_ctx()) as client:
        management = await client.get(f"/mcp-servers/{server.id}")

    assert management.status_code == 200
    body = management.json()
    assert body["endpoint_url"] == "https://mcp.example.com/mcp"
    assert body["upstream_path"] == "/mcp"
    assert body["access_policy"] == "authed"
    assert body["auth"] == {"type": "bearer", "token": "********"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ctx_factory,status",
    [
        (_member_ctx, 404),
        (_outsider_ctx, 404),
        (_owner_ctx, 200),
        (_admin_all_ctx, 200),
    ],
    ids=["member-without-grant", "outsider", "owner", "admin"],
)
async def test_tool_call_follows_the_consumption_predicate(
    app, session, monkeypatch, ctx_factory, status
):
    server = await _add(session, _server("hidden", AccessPolicyEnum.ALLOWED_PRINCIPALS))
    call = AsyncMock(return_value={"content": [{"type": "text", "text": "ok"}]})
    monkeypatch.setattr(mcp_servers, "call_tool", call)

    async with _client(app, session, ctx_factory()) as client:
        response = await client.post(
            f"/mcp-servers/{server.id}/tools/call",
            json={"name": "lookup", "arguments": {"query": "fixture-arg"}},
        )

    assert response.status_code == status
    if status == 200:
        call.assert_awaited_once()
        assert call.await_args.args[4] == "lookup"
        assert call.await_args.args[5] == {"query": "fixture-arg"}
        body = response.json()
        assert body["result"] == {"content": [{"type": "text", "text": "ok"}]}
        assert body["is_error"] is False
    else:
        call.assert_not_awaited()


@pytest.mark.asyncio
async def test_tool_call_audits_the_tool_name_and_outcome_not_the_arguments(
    app, session, monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger="gpustack.api.management_audit")
    server = await _add(
        session, _server("granted", AccessPolicyEnum.ALLOWED_PRINCIPALS)
    )
    await _grant(session, server.id, MEMBER_ID)
    call = AsyncMock(return_value={"content": [], "isError": True})
    monkeypatch.setattr(mcp_servers, "call_tool", call)

    async with _client(app, session, _member_ctx()) as client:
        ok = await client.post(
            f"/mcp-servers/{server.id}/tools/call",
            json={"name": "lookup", "arguments": {"query": "fixture-arg"}},
        )

    assert ok.status_code == 200
    assert ok.json()["is_error"] is True
    event = json.loads(caplog.records[-1].getMessage())
    assert event["action"] == "mcp_server.call_tool"
    assert event["tool_name"] == "lookup"
    assert event["result"] == "failed"
    assert "fixture-arg" not in caplog.text


@pytest.mark.asyncio
async def test_a_tool_call_connection_failure_is_a_400(app, session, monkeypatch):
    server = await _add(
        session, _server("granted", AccessPolicyEnum.ALLOWED_PRINCIPALS)
    )
    await _grant(session, server.id, MEMBER_ID)
    monkeypatch.setattr(
        mcp_servers,
        "call_tool",
        AsyncMock(side_effect=McpClientError("could not connect")),
    )

    async with _client(app, session, _member_ctx()) as client:
        response = await client.post(
            f"/mcp-servers/{server.id}/tools/call", json={"name": "lookup"}
        )

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_probe_and_discover_are_audited(app, session, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="gpustack.api.management_audit")
    server = await _add(
        session, _server("granted", AccessPolicyEnum.ALLOWED_PRINCIPALS)
    )
    await _grant(session, server.id, MEMBER_ID)
    monkeypatch.setattr(
        mcp_servers,
        "discover_tools",
        AsyncMock(
            return_value=SimpleNamespace(
                tools=[], session_required=False, protocol_version=None
            )
        ),
    )
    monkeypatch.setattr(mcp_servers, "_record_discovery", AsyncMock())

    async with _client(app, session, _member_ctx()) as client:
        discover = await client.post(f"/mcp-servers/{server.id}/tools/discover")
    async with _client(app, session, _owner_ctx()) as client:
        probe = await client.post(
            "/mcp-servers/probe",
            json={"endpoint_url": "https://mcp.example.com/mcp"},
        )

    assert discover.status_code == probe.status_code == 200
    actions = [
        json.loads(record.getMessage())["action"]
        for record in caplog.records
        if record.name == "gpustack.api.management_audit"
    ]
    assert actions == ["mcp_server.discover_tools", "mcp_server.probe"]
    for record in caplog.records:
        if record.name == "gpustack.api.management_audit":
            event = json.loads(record.getMessage())
            assert event["result"] == "success"
    assert "mcp.example.com" not in caplog.text


@pytest.mark.asyncio
async def test_probe_reports_the_upstream_session_and_protocol(
    app, session, monkeypatch
):
    monkeypatch.setattr(
        mcp_servers,
        "discover_tools",
        AsyncMock(
            return_value=SimpleNamespace(
                tools=[], session_required=True, protocol_version="2025-03-26"
            )
        ),
    )

    async with _client(app, session, _owner_ctx()) as client:
        response = await client.post(
            "/mcp-servers/probe",
            json={"endpoint_url": "https://mcp.example.com/mcp"},
        )

    assert response.status_code == 200
    assert response.json()["session_required"] is True
    assert response.json()["protocol_version"] == "2025-03-26"


def _builtin_server(slug: str = "gpustack_helper") -> McpServer:
    return McpServer(
        name=slug,
        slug=slug,
        endpoint_url="https://mcp.example.com/mcp",
        access_policy=AccessPolicyEnum.AUTHED,
        enabled=True,
        owner_principal_id=platform_principal_id(),
        builtin=True,
    )


@pytest.mark.asyncio
async def test_builtin_server_is_admin_only_in_the_consumption_view(session):
    await _add(session, _builtin_server())
    # Members and owners do not see the built-in assistant; only a platform
    # admin in All mode does, matching the management scope its endpoint asks.
    assert "gpustack_helper" not in await _slugs(session, _member_ctx())
    assert "gpustack_helper" not in await _slugs(session, _owner_ctx())
    assert "gpustack_helper" in await _slugs(session, _admin_all_ctx())


@pytest.mark.asyncio
async def test_a_builtin_server_cannot_be_modified_or_deleted(session):
    from gpustack.api.exceptions import BadRequestException

    builtin = await _add(session, _builtin_server())
    with pytest.raises(BadRequestException):
        mcp_servers._assert_not_builtin(builtin)
    # An ordinary server is writable.
    normal = await _add(session, _server("ordinary"))
    mcp_servers._assert_not_builtin(normal)


@pytest.mark.asyncio
async def test_sync_builtin_mcp_server_seeds_once_and_is_idempotent(session):
    from sqlmodel import select

    from gpustack.schemas.mcp_servers import (
        BUILTIN_MCP_SERVER_SLUG,
        McpServerStateEnum,
        sync_builtin_mcp_server,
    )

    await sync_builtin_mcp_server(session, "https://gpustack.example.com")
    await sync_builtin_mcp_server(session, "https://gpustack.example.com")
    rows = (
        await session.exec(
            select(McpServer).where(McpServer.slug == BUILTIN_MCP_SERVER_SLUG)
        )
    ).all()
    assert len(rows) == 1
    assert rows[0].builtin is True
    assert rows[0].hub_enabled is True
    assert rows[0].state == McpServerStateEnum.READY
    assert rows[0].endpoint_url == "https://gpustack.example.com/mcp"
