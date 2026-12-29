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
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import mcp_servers
from gpustack.schemas.mcp_servers import (
    McpServer,
    McpServerAuthzEnum,
    McpServerListParams,
    McpServerPrincipalLink,
    McpServerStateEnum,
    McpServerStatusEnum,
    McpTool,
    McpToolPrincipalLink,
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
        state=(McpServerStateEnum.ENABLED if enabled else McpServerStateEnum.DISABLED),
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


async def _tool(
    session: AsyncSession,
    server_id: int,
    name: str = "lookup",
    *,
    enabled: bool = True,
    access_policy: Optional[AccessPolicyEnum] = None,
) -> McpTool:
    return await _add(
        session,
        McpTool(
            mcp_server_id=server_id,
            name=name,
            enabled=enabled,
            access_policy=access_policy,
        ),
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
                McpTool.__table__,
                McpToolPrincipalLink.__table__,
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
    "ctx_factory,slug,management_status,consumption_status,config_status",
    [
        (_member_ctx, "hidden", 200, 404, 404),
        (_outsider_ctx, "hidden", 404, 404, 404),
        (_member_ctx, "granted", 200, 200, 200),
        (_owner_ctx, "hidden", 200, 404, 200),
        (_admin_all_ctx, "hidden", 200, 200, 200),
        (_admin_act_as_ctx, "hidden", 200, 404, 200),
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
    app,
    session,
    ctx_factory,
    slug,
    management_status,
    consumption_status,
    config_status,
):
    """The single-server reads follow the two views. The management detail is
    readable at the list's visibility, the owning Org's members and a platform
    admin, so a member opens what the list already shows and an outsider gets
    the unknown-id shape. A consumer's single-server read is the narrow
    ``/my-mcp-servers/{id}`` projection, and the client config stays on the
    consumption rule, which is what a consumer needs to connect."""
    hidden = await _add(session, _server("hidden", AccessPolicyEnum.ALLOWED_PRINCIPALS))
    granted = await _add(
        session, _server("granted", AccessPolicyEnum.ALLOWED_PRINCIPALS)
    )
    await _grant(session, granted.id, MEMBER_ID)
    server = hidden if slug == "hidden" else granted

    async with _client(app, session, ctx_factory()) as client:
        detail = await client.get(f"/mcp-servers/{server.id}")
        config = await client.get(f"/mcp-servers/{server.id}/client-config")
        mine = await client.get(f"/my-mcp-servers/{server.id}")

    assert detail.status_code == management_status
    assert config.status_code == config_status
    assert mine.status_code == consumption_status

    # The live discover endpoint is gone: nothing dials the upstream on a
    # detail-page read, and the path answers like any unknown one.
    async with _client(app, session, _owner_ctx()) as client:
        gone = await client.post(f"/mcp-servers/{server.id}/tools/discover")
    assert gone.status_code == 404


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
async def test_a_cross_org_management_read_has_the_unknown_id_shape(app, session):
    hidden = await _add(session, _server("hidden", AccessPolicyEnum.ALLOWED_PRINCIPALS))

    async with _client(app, session, _outsider_ctx()) as client:
        denied = await client.get(f"/mcp-servers/{hidden.id}")
        unknown = await client.get("/mcp-servers/999999")

    assert denied.status_code == unknown.status_code == 404
    assert denied.json()["code"] == unknown.json()["code"] == 404
    assert denied.json()["reason"] == unknown.json()["reason"]
    assert denied.json()["message"] == f"MCP server {hidden.id} not found"


@pytest.mark.asyncio
async def test_a_disabled_server_leaves_the_consumption_view_only(
    app, session, monkeypatch
):
    """Disabling takes the server out of what a member may call, while the
    management view -- the list and its detail -- keeps showing it to the
    Org's members, who manage nothing but see the row they are listed."""
    disabled = await _add(
        session, _server("disabled", AccessPolicyEnum.PUBLIC, enabled=False)
    )

    @asynccontextmanager
    async def _fake_async_session():
        yield session

    monkeypatch.setattr(mcp_servers, "async_session", _fake_async_session)

    async with _client(app, session, _member_ctx()) as client:
        listing = await client.get("/mcp-servers")
        assert [item["slug"] for item in listing.json()["items"]] == ["disabled"]
        assert (await client.get(f"/mcp-servers/{disabled.id}")).status_code == 200
        assert (await client.get(f"/my-mcp-servers/{disabled.id}")).status_code == 404

    async with _client(app, session, _owner_ctx()) as client:
        assert (await client.get(f"/mcp-servers/{disabled.id}")).status_code == 200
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
        "description",
        "path",
        "authz",
        "state",
        "status",
        "status_reason",
        "status_message",
        "last_synced_at",
        "session_required",
        "created_at",
    }
    for field in (
        "endpoint_url",
        "access_policy",
        "auth",
        "display_name",
    ):
        assert field not in item
    assert item["path"] == "/mcp/org-a/member-view"
    assert item["authz"] == "governed"
    assert item["session_required"] is False
    assert item["name"] == server.name

    async with _client(app, session, _owner_ctx()) as client:
        management = await client.get(f"/mcp-servers/{server.id}")

    assert management.status_code == 200
    body = management.json()
    assert body["endpoint_url"] == "https://mcp.example.com/mcp"
    assert "upstream_path" not in body
    assert body["access_policy"] == "authed"
    assert body["auth"] == {"type": "bearer", "token": "********"}
    assert "display_name" not in body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_required", [True, False], ids=["stateful", "stateless"]
)
async def test_the_member_projection_carries_session_required(
    app, session, monkeypatch, session_required
):
    """A stateful upstream is absent from the hub tool picker, and the hint
    explaining that absence needs the flag on the consumption view."""
    server = _server(f"state-{session_required}", AccessPolicyEnum.AUTHED)
    server.session_required = session_required
    server = await _add(session, server)

    @asynccontextmanager
    async def _fake_async_session():
        yield session

    monkeypatch.setattr(mcp_servers, "async_session", _fake_async_session)

    async with _client(app, session, _member_ctx()) as client:
        listing = await client.get("/my-mcp-servers")
        detail = await client.get(f"/my-mcp-servers/{server.id}")

    assert listing.status_code == detail.status_code == 200
    item = next(i for i in listing.json()["items"] if i["id"] == server.id)
    assert item["session_required"] is session_required
    assert detail.json()["session_required"] is session_required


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
    await _tool(session, server.id)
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
        assert call.await_args.args[3] == "lookup"
        assert call.await_args.args[4] == {"query": "fixture-arg"}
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
    await _tool(session, server.id)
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
    await _tool(session, server.id)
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
async def test_tool_call_rejects_an_unsynced_tool(app, session, monkeypatch):
    server = await _add(
        session, _server("granted", AccessPolicyEnum.ALLOWED_PRINCIPALS)
    )
    await _grant(session, server.id, MEMBER_ID)
    call = AsyncMock(return_value={"content": []})
    monkeypatch.setattr(mcp_servers, "call_tool", call)

    async with _client(app, session, _member_ctx()) as client:
        response = await client.post(
            f"/mcp-servers/{server.id}/tools/call", json={"name": "lookup"}
        )

    assert response.status_code == 404
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_tool_call_rejects_a_disabled_tool(app, session, monkeypatch):
    server = await _add(
        session, _server("granted", AccessPolicyEnum.ALLOWED_PRINCIPALS)
    )
    await _grant(session, server.id, MEMBER_ID)
    await _tool(session, server.id, enabled=False)
    call = AsyncMock(return_value={"content": []})
    monkeypatch.setattr(mcp_servers, "call_tool", call)

    async with _client(app, session, _member_ctx()) as client:
        response = await client.post(
            f"/mcp-servers/{server.id}/tools/call", json={"name": "lookup"}
        )

    assert response.status_code == 403
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_tool_call_rejects_a_narrower_tool_override(app, session, monkeypatch):
    # The provider admits any authenticated user (AUTHED), but the tool narrows
    # to ALLOWED_PRINCIPALS with no grant naming the caller: the test panel must
    # not dial it with the platform's credentials.
    server = await _add(session, _server("open", AccessPolicyEnum.AUTHED))
    await _tool(session, server.id, access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS)
    call = AsyncMock(return_value={"content": []})
    monkeypatch.setattr(mcp_servers, "call_tool", call)

    async with _client(app, session, _member_ctx()) as client:
        response = await client.post(
            f"/mcp-servers/{server.id}/tools/call", json={"name": "lookup"}
        )

    assert response.status_code == 403
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_tool_call_allows_a_granted_tool_override(app, session, monkeypatch):
    server = await _add(session, _server("open", AccessPolicyEnum.AUTHED))
    tool = await _tool(
        session, server.id, access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS
    )
    await _add(
        session,
        McpToolPrincipalLink(tool_id=tool.id, principal_id=MEMBER_ID),
    )
    call = AsyncMock(return_value={"content": [{"type": "text", "text": "ok"}]})
    monkeypatch.setattr(mcp_servers, "call_tool", call)

    async with _client(app, session, _member_ctx()) as client:
        response = await client.post(
            f"/mcp-servers/{server.id}/tools/call", json={"name": "lookup"}
        )

    assert response.status_code == 200
    call.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ctx_factory,status",
    [
        (_outsider_ctx, 404),
        (_member_ctx, 200),
        (_owner_ctx, 200),
        (_admin_all_ctx, 200),
    ],
    ids=["consumption-outsider", "org-member", "org-owner", "admin"],
)
async def test_server_tools_catalog_is_management_scoped(
    app, session, ctx_factory, status
):
    # Governance state (enabled, policy override) is the management view: a
    # consumption-only caller from another Org must not read it, while the
    # owning Org's members and admins can.
    server = await _add(session, _server("catalog", AccessPolicyEnum.AUTHED))
    await _tool(session, server.id)

    async with _client(app, session, ctx_factory()) as client:
        response = await client.get(f"/mcp-servers/{server.id}/tools")

    assert response.status_code == status


@pytest.mark.asyncio
async def test_probe_is_audited(app, session, monkeypatch, caplog):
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

    async with _client(app, session, _owner_ctx()) as client:
        probe = await client.post(
            "/mcp-servers/probe",
            json={"endpoint_url": "https://mcp.example.com/mcp"},
        )

    # It dials an operator-supplied address with an operator-supplied
    # credential and is OWNER-gated; the audit records the outcome and never
    # the address.
    assert probe.status_code == 200
    actions = [
        json.loads(record.getMessage())["action"]
        for record in caplog.records
        if record.name == "gpustack.api.management_audit"
    ]
    assert actions == ["mcp_server.probe"]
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


def _builtin_server(slug: str = "gpustack-helper") -> McpServer:
    return McpServer(
        name=slug,
        slug=slug,
        endpoint_url="https://mcp.example.com/mcp",
        access_policy=AccessPolicyEnum.AUTHED,
        state=McpServerStateEnum.ENABLED,
        owner_principal_id=platform_principal_id(),
        builtin=True,
        authz=McpServerAuthzEnum.DELEGATED,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy", list(AccessPolicyEnum), ids=lambda policy: policy.value
)
async def test_a_delegated_server_is_visible_to_every_authenticated_user(
    session, policy
):
    """A delegated server authorizes each caller itself with the caller's own
    credential, so the consumption view offers it to every authenticated
    caller whatever policy and grants the row carries. Disabled and deleted
    rows stay hidden like any other server's."""
    await _add(session, _builtin_server())
    ungranted = McpServer(
        name="ungranted",
        slug="ungranted",
        endpoint_url="https://mcp.example.com/mcp",
        access_policy=policy,
        state=McpServerStateEnum.ENABLED,
        owner_principal_id=ORG_B_ID,
        builtin=True,
        authz=McpServerAuthzEnum.DELEGATED,
    )
    await _add(session, ungranted)
    disabled = _builtin_server("disabled-helper")
    disabled.state = McpServerStateEnum.DISABLED
    await _add(session, disabled)
    deleted = _builtin_server("deleted-helper")
    deleted.deleted_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    await _add(session, deleted)

    for ctx in (_member_ctx(), _owner_ctx(), _outsider_ctx(), _admin_act_as_ctx()):
        slugs = await _slugs(session, ctx)
        assert {"gpustack-helper", "ungranted"} <= slugs
        assert "disabled-helper" not in slugs
        assert "deleted-helper" not in slugs
    admin_slugs = await _slugs(session, _admin_all_ctx())
    assert {"gpustack-helper", "ungranted"} <= admin_slugs

    # The single-row read follows the same predicate.
    conditions = await mcp_servers._consumption_conditions(session, _member_ctx())
    assert (
        await session.exec(
            select(McpServer.id).where(McpServer.slug == "ungranted", *conditions)
        )
    ).first() is not None


@pytest.mark.asyncio
async def test_a_governed_server_keeps_the_policy_filter(session):
    """Only the delegated branch changed: a governed server without a grant
    is still hidden from a member, and a granted one is still shown."""
    hidden = await _add(session, _server("hidden", AccessPolicyEnum.ALLOWED_PRINCIPALS))
    granted = await _add(
        session, _server("granted", AccessPolicyEnum.ALLOWED_PRINCIPALS)
    )
    await _grant(session, granted.id, MEMBER_ID)

    slugs = await _slugs(session, _member_ctx())
    assert hidden.slug not in slugs
    assert granted.slug in slugs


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
        McpServerAuthzEnum,
        McpTool,
        McpToolAccessPolicyEnum,
        sync_builtin_mcp_server,
    )
    from gpustack.server.assistant_tools import (
        ADMIN_ONLY_TOOLS,
        OPEN_WORLD_TOOLS,
        OWNER_ONLY_TOOLS,
        UI_ONLY_TOOLS,
        _TOOLS,
    )

    await sync_builtin_mcp_server(session, "https://gpustack.example.com")
    await sync_builtin_mcp_server(session, "https://gpustack.example.com")
    rows = (
        await session.exec(select(McpServer).where(McpServer.builtin.is_(True)))
    ).all()
    assert len(rows) == 1
    helper = rows[0]
    assert helper.slug == BUILTIN_MCP_SERVER_SLUG == "gpustack-helper"
    assert rows[0].builtin is True
    assert helper.authz == McpServerAuthzEnum.DELEGATED
    assert rows[0].state == McpServerStateEnum.ENABLED
    assert rows[0].status == McpServerStatusEnum.READY
    assert rows[0].endpoint_url == "https://gpustack.example.com/mcp"

    # The catalog carries every tool /mcp advertises: the 34 code-defined
    # ones minus the UI-only set, with the role policy /mcp gates them by.
    tools = (
        await session.exec(select(McpTool).where(McpTool.mcp_server_id == helper.id))
    ).all()
    by_name = {tool.name: tool for tool in tools}
    visible = set(_TOOLS) - UI_ONLY_TOOLS
    assert set(by_name) == visible
    assert len(tools) == 30
    owner_only = {name for name in visible if name in OWNER_ONLY_TOOLS}
    admin_only = {name for name in visible if name in ADMIN_ONLY_TOOLS}
    assert owner_only.isdisjoint(admin_only)
    for name, tool in by_name.items():
        assert tool.enabled is True
        assert tool.input_schema["type"] == "object"
        assert tool.annotations == {
            "read_only_hint": True,
            "destructive_hint": False,
            "open_world_hint": name in OPEN_WORLD_TOOLS,
        }
        expected = (
            McpToolAccessPolicyEnum.OWNER
            if name in owner_only
            else McpToolAccessPolicyEnum.ADMIN if name in admin_only else None
        )
        assert tool.access_policy == expected


@pytest.mark.asyncio
async def test_a_second_seed_rewrites_nothing(session, monkeypatch):
    from sqlmodel import select

    from gpustack.schemas.mcp_servers import sync_builtin_mcp_server

    await sync_builtin_mcp_server(session)
    before = (
        await session.exec(
            select(McpTool.updated_at, McpTool.schema_hash).order_by(McpTool.id)
        )
    ).all()
    commits: list = []
    original_commit = session.commit

    async def _counting_commit():
        commits.append(True)
        await original_commit()

    monkeypatch.setattr(session, "commit", _counting_commit)
    await sync_builtin_mcp_server(session)

    after = (
        await session.exec(
            select(McpTool.updated_at, McpTool.schema_hash).order_by(McpTool.id)
        )
    ).all()
    assert after == before
    # The seed commits its (empty) unit of work once; no row was rewritten.
    assert commits == [True]
    assert (
        await session.exec(select(McpServer).where(McpServer.builtin.is_(True)))
    ).first() is not None


@pytest.mark.asyncio
async def test_a_seeded_endpoint_follows_the_external_url(session):
    """A row an older build addressed elsewhere, or one left behind by a moved
    external URL, is pointed back at the assistant's public path: the endpoint
    is the server's own, not a user's setting, and nothing else may write it."""
    from sqlmodel import select

    from gpustack.schemas.mcp_servers import sync_builtin_mcp_server

    await sync_builtin_mcp_server(session, "https://gpustack.example.com")
    helper = (
        await session.exec(select(McpServer).where(McpServer.builtin.is_(True)))
    ).first()
    assert helper.endpoint_url == "https://gpustack.example.com/mcp"

    # The shape an older build seeded, naming a path the control plane does
    # not serve.
    helper.endpoint_url = "https://gpustack.example.com/mcp/default/gpustack_helper"
    session.add(helper)
    await session.commit()

    await sync_builtin_mcp_server(session, "https://gpustack.example.com")
    await session.refresh(helper)
    assert helper.endpoint_url == "https://gpustack.example.com/mcp"

    # A moved external URL moves the endpoint with it.
    await sync_builtin_mcp_server(session, "https://moved.example.com")
    await session.refresh(helper)
    assert helper.endpoint_url == "https://moved.example.com/mcp"


@pytest.mark.asyncio
async def test_a_tool_removed_from_code_is_disabled_and_returned_tools_revive(
    session, monkeypatch
):
    import gpustack.schemas.mcp_servers as schemas
    from sqlmodel import select

    full = schemas._builtin_tool_specs()
    assert "search_docs" in full

    async def _seed_without(name: str):
        reduced = {key: value for key, value in full.items() if key != name}
        monkeypatch.setattr(schemas, "_builtin_tool_specs", lambda: reduced)
        await schemas.sync_builtin_mcp_server(session)

    await schemas.sync_builtin_mcp_server(session)
    await _seed_without("search_docs")

    helper = (
        await session.exec(select(McpServer).where(McpServer.builtin.is_(True)))
    ).first()
    rows = (
        await session.exec(select(McpTool).where(McpTool.mcp_server_id == helper.id))
    ).all()
    by_name = {tool.name: tool for tool in rows}
    # Never deleted: the row stays, disabled, for audit.
    assert len(rows) == 30
    assert by_name["search_docs"].enabled is False
    assert by_name["read_doc"].enabled is True

    monkeypatch.setattr(schemas, "_builtin_tool_specs", lambda: full)
    await schemas.sync_builtin_mcp_server(session)
    revived = (
        await session.exec(
            select(McpTool).where(
                McpTool.mcp_server_id == helper.id, McpTool.name == "search_docs"
            )
        )
    ).one()
    assert revived.enabled is True
    assert revived.id == by_name["search_docs"].id


@pytest.mark.asyncio
async def test_the_seed_renames_the_old_underscore_slug_in_place(session):
    """The row is found by ``builtin``, never by slug, so a database seeded by
    an older build gets its slug and ``authz`` moved rather than a duplicate."""
    from sqlmodel import select

    from gpustack.schemas.mcp_servers import (
        BUILTIN_MCP_SERVER_SLUG,
        McpServerAuthzEnum,
        McpTool,
        sync_builtin_mcp_server,
    )

    legacy = _builtin_server("gpustack_helper")
    legacy.authz = McpServerAuthzEnum.GOVERNED
    legacy = await _add(session, legacy)
    legacy_id = legacy.id

    await sync_builtin_mcp_server(session)

    rows = (
        await session.exec(select(McpServer).where(McpServer.builtin.is_(True)))
    ).all()
    assert [row.id for row in rows] == [legacy_id]
    assert rows[0].slug == BUILTIN_MCP_SERVER_SLUG
    assert rows[0].authz == McpServerAuthzEnum.DELEGATED
    tools = (
        await session.exec(select(McpTool).where(McpTool.mcp_server_id == legacy_id))
    ).all()
    assert len(tools) == 30
