"""The governed MCP tool catalog: sync, governance, access and the layered rule.

Like the server consumption tests, these run the real queries against an
in-memory SQLite database so the EXISTS subqueries and pagination are exercised
rather than mocked. The upstream client is mocked at its boundary for sync.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock

from fastapi import FastAPI
import httpx
import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import BadRequestException, register_handlers
from gpustack.api.streaming import tenant_streaming
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import mcp_servers, mcp_tools
from gpustack.schemas.mcp_servers import (
    McpPrincipalRef,
    McpServer,
    McpServerAuthzEnum,
    McpServerCreate,
    McpServerPrincipalLink,
    McpServerStateEnum,
    McpServerStatusEnum,
    McpServerStatusReasonEnum,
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
from gpustack.server import mcp_tool_service as service
from gpustack.server.bus import Event, EventType
from gpustack.server.db import get_session
from gpustack.server.mcp_client import (
    DiscoveredTool,
    McpClientError,
    McpDiscoveryResult,
)

ORG_A_ID = 101
ORG_B_ID = 202
MEMBER_ID = 1001
OWNER_ID = 1002
OUTSIDER_ID = 2002
ADMIN_ID = 900
# A regular user with no membership row anywhere, the shape most users have
# in the platform Org.
LONE_ID = 3001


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
    return _ctx(MEMBER_ID, org_role=OrgRole.MEMBER)


def _owner_ctx() -> TenantContext:
    return _ctx(OWNER_ID, org_role=OrgRole.OWNER)


def _outsider_ctx() -> TenantContext:
    return _ctx(OUTSIDER_ID, current_principal_id=ORG_B_ID)


def _admin_all_ctx() -> TenantContext:
    return _ctx(ADMIN_ID, is_admin=True, current_principal_id=None, org_role=None)


def _server(
    slug: str,
    policy: AccessPolicyEnum = AccessPolicyEnum.AUTHED,
    *,
    enabled: bool = True,
    owner_principal_id: int = ORG_A_ID,
    builtin: bool = False,
) -> McpServer:
    return McpServer(
        name=slug,
        slug=slug,
        endpoint_url="https://mcp.example.com/mcp",
        access_policy=policy,
        state=(McpServerStateEnum.ENABLED if enabled else McpServerStateEnum.DISABLED),
        owner_principal_id=owner_principal_id,
        builtin=builtin,
    )


def _tool(
    server_id: int,
    name: str,
    *,
    enabled: bool = True,
    access_policy: Optional[AccessPolicyEnum] = None,
) -> McpTool:
    return McpTool(
        mcp_server_id=server_id,
        name=name,
        enabled=enabled,
        access_policy=access_policy,
    )


async def _add(session: AsyncSession, row):
    session.add(row)
    await session.commit()
    await session.refresh(row)
    return row


async def _seed_principals(session: AsyncSession) -> None:
    session.add_all(
        [
            Principal(
                id=platform_principal_id(), name="default", kind=PrincipalType.ORG
            ),
            Principal(id=ORG_A_ID, name="org-a", kind=PrincipalType.ORG),
            Principal(id=ORG_B_ID, name="org-b", kind=PrincipalType.ORG),
            Principal(id=MEMBER_ID, name="member", kind=PrincipalType.USER),
            Principal(id=OWNER_ID, name="owner", kind=PrincipalType.USER),
            Principal(id=OUTSIDER_ID, name="outsider", kind=PrincipalType.USER),
            Principal(id=LONE_ID, name="lone", kind=PrincipalType.USER),
            Principal(
                id=ADMIN_ID, name="admin", kind=PrincipalType.USER, is_admin=True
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
    application.include_router(mcp_servers.router, prefix="/mcp-servers")
    application.include_router(mcp_tools.router, prefix="/mcp-tools")
    application.include_router(mcp_tools.my_mcp_tools_router, prefix="/my-mcp-tools")
    return application


def _client(
    app: FastAPI, session: AsyncSession, ctx: TenantContext
) -> httpx.AsyncClient:
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = lambda: ctx
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://server"
    )


def _mock_discover(monkeypatch, tools):
    monkeypatch.setattr(
        service,
        "discover_tools",
        AsyncMock(return_value=McpDiscoveryResult(tools=tools)),
    )


async def _tools_of(session: AsyncSession, server_id: int):
    return (
        await session.exec(select(McpTool).where(McpTool.mcp_server_id == server_id))
    ).all()


async def _grants_of(session: AsyncSession, server_id: int):
    return (
        await session.exec(
            select(McpServerPrincipalLink).where(
                McpServerPrincipalLink.mcp_server_id == server_id
            )
        )
    ).all()


@pytest.mark.asyncio
async def test_sync_dry_run_writes_nothing_then_apply_seeds_enabled(
    session, monkeypatch
):
    server = await _add(session, _server("context7"))
    _mock_discover(
        monkeypatch,
        [DiscoveredTool(name="resolve", description="d", input_schema={"a": 1})],
    )

    dry = await service.sync_mcp_tools(session, server, dry_run=True)
    assert dry.dry_run is True and dry.applied is False
    assert [t.name for t in dry.added] == ["resolve"]
    assert len(await _tools_of(session, server.id)) == 0

    applied = await service.sync_mcp_tools(session, server, dry_run=False)
    assert applied.applied is True
    rows = await _tools_of(session, server.id)
    assert len(rows) == 1
    # The provider's policy gates the tool, so a new tool needs no extra
    # opt-in before the provider's own callers can use it.
    assert rows[0].enabled is True


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "disabled"])
async def test_sync_detects_schema_change_and_keeps_governance(
    session, monkeypatch, enabled
):
    server = await _add(session, _server("context7"))
    _mock_discover(monkeypatch, [DiscoveredTool(name="resolve", input_schema={"a": 1})])
    await service.sync_mcp_tools(session, server, dry_run=False)
    row = (await _tools_of(session, server.id))[0]
    row.enabled = enabled
    await _add(session, row)

    # Upstream changes the schema; the admin's enablement choice must survive
    # the refresh in either direction.
    _mock_discover(monkeypatch, [DiscoveredTool(name="resolve", input_schema={"a": 2})])
    result = await service.sync_mcp_tools(session, server, dry_run=False)
    assert result.schema_changed == ["resolve"]
    assert result.added == [] and result.removed == []
    refreshed = (await _tools_of(session, server.id))[0]
    assert refreshed.enabled is enabled
    assert refreshed.input_schema == {"a": 2}


@pytest.mark.asyncio
async def test_sync_records_the_upstream_session_and_protocol(session, monkeypatch):
    """A dry run reports what discovery learned without writing it; an apply
    persists it on the server row."""
    server = await _add(session, _server("context7"))
    monkeypatch.setattr(
        service,
        "discover_tools",
        AsyncMock(
            return_value=McpDiscoveryResult(
                tools=[],
                session_required=True,
                protocol_version="2025-03-26",
            )
        ),
    )

    dry = await service.sync_mcp_tools(session, server, dry_run=True)
    assert dry.session_required is True
    assert dry.protocol_version == "2025-03-26"
    await session.refresh(server)
    assert server.session_required is False
    assert server.protocol_version is None

    applied = await service.sync_mcp_tools(session, server, dry_run=False)
    assert applied.session_required is True
    assert applied.protocol_version == "2025-03-26"
    await session.refresh(server)
    assert server.session_required is True
    assert server.protocol_version == "2025-03-26"


@pytest.mark.asyncio
async def test_sync_marks_vanished_tools_disabled_not_deleted(session, monkeypatch):
    server = await _add(session, _server("context7"))
    _mock_discover(
        monkeypatch, [DiscoveredTool(name="keep"), DiscoveredTool(name="gone")]
    )
    await service.sync_mcp_tools(session, server, dry_run=False)
    rows = {t.name: t for t in await _tools_of(session, server.id)}
    rows["gone"].enabled = True
    await _add(session, rows["gone"])

    _mock_discover(monkeypatch, [DiscoveredTool(name="keep")])
    result = await service.sync_mcp_tools(session, server, dry_run=False)
    assert result.removed == ["gone"]
    refreshed = {t.name: t for t in await _tools_of(session, server.id)}["gone"]
    assert refreshed.deleted_at is None
    assert refreshed.enabled is False

    # The tool comes back upstream: it is not new, and a disabled row is not
    # switched back on by a sync.
    _mock_discover(
        monkeypatch, [DiscoveredTool(name="keep"), DiscoveredTool(name="gone")]
    )
    result = await service.sync_mcp_tools(session, server, dry_run=False)
    assert result.added == [] and result.removed == []
    assert "gone" in result.unchanged
    returned = {t.name: t for t in await _tools_of(session, server.id)}["gone"]
    assert returned.enabled is False


@pytest.mark.asyncio
async def test_sync_rejects_the_builtin_server(session):
    server = await _add(session, _server("gpustack_helper", builtin=True))
    with pytest.raises(BadRequestException):
        await service.sync_mcp_tools(session, server, dry_run=True)


def test_effective_policy_and_schema_hash():
    server = _server("s", AccessPolicyEnum.AUTHED)
    inherited = _tool(1, "t", access_policy=None)
    override = _tool(1, "t", access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS)
    assert service.effective_tool_policy(inherited, server) == AccessPolicyEnum.AUTHED
    assert (
        service.effective_tool_policy(override, server)
        == AccessPolicyEnum.ALLOWED_PRINCIPALS
    )
    # Key order does not change the fingerprint; governance fields are excluded.
    from gpustack.schemas.mcp_servers import compute_mcp_tool_schema_hash

    a = compute_mcp_tool_schema_hash("t", "d", {"x": 1, "y": 2})
    b = compute_mcp_tool_schema_hash("t", "d", {"y": 2, "x": 1})
    assert a == b


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_policy,provider_grant,tool_policy,tool_grant,enabled,expected",
    [
        # Inherit rides the provider gate.
        (AccessPolicyEnum.AUTHED, False, None, False, True, True),
        (AccessPolicyEnum.AUTHED, False, None, False, False, False),
        (AccessPolicyEnum.ALLOWED_PRINCIPALS, False, None, False, True, False),
        (AccessPolicyEnum.ALLOWED_PRINCIPALS, True, None, False, True, True),
        # An override narrows within the provider gate.
        (
            AccessPolicyEnum.AUTHED,
            False,
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            False,
            True,
            False,
        ),
        (
            AccessPolicyEnum.AUTHED,
            False,
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            True,
            True,
            True,
        ),
        (
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            True,
            AccessPolicyEnum.PUBLIC,
            False,
            True,
            True,
        ),
        # The provider gate is the ceiling: a PUBLIC tool cannot widen a denied provider.
        (
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            False,
            AccessPolicyEnum.PUBLIC,
            False,
            True,
            False,
        ),
    ],
)
async def test_tool_allowed_layers_provider_gate_and_tool_policy(
    session, provider_policy, provider_grant, tool_policy, tool_grant, enabled, expected
):
    server = await _add(session, _server("srv", provider_policy))
    if provider_grant:
        await _add(
            session,
            McpServerPrincipalLink(mcp_server_id=server.id, principal_id=MEMBER_ID),
        )
    tool = await _add(
        session, _tool(server.id, "t", enabled=enabled, access_policy=tool_policy)
    )
    if tool_grant:
        await _add(
            session, McpToolPrincipalLink(tool_id=tool.id, principal_id=MEMBER_ID)
        )
    member = SimpleNamespace(id=MEMBER_ID, is_admin=False)
    assert (
        await service.tool_allowed_for_user(session, tool, server, member)
    ) is expected


@pytest.mark.asyncio
async def test_management_catalog_is_scoped_to_the_provider_org(app, session):
    server_a = await _add(session, _server("a", owner_principal_id=ORG_A_ID))
    server_b = await _add(session, _server("b", owner_principal_id=ORG_B_ID))
    await _add(session, _tool(server_a.id, "ta", enabled=False))
    await _add(session, _tool(server_b.id, "tb"))

    async with _client(app, session, _owner_ctx()) as c:
        names = {t["name"] for t in (await c.get("/mcp-tools")).json()["items"]}
    assert names == {"ta"}  # a disabled tool is still visible to the manager

    async with _client(app, session, _outsider_ctx()) as c:
        names = {t["name"] for t in (await c.get("/mcp-tools")).json()["items"]}
    assert names == {"tb"}

    async with _client(app, session, _admin_all_ctx()) as c:
        names = {t["name"] for t in (await c.get("/mcp-tools")).json()["items"]}
    assert names == {"ta", "tb"}


@pytest.mark.asyncio
async def test_consumption_catalog_applies_the_layered_rule(app, session):
    server = await _add(session, _server("authed", AccessPolicyEnum.AUTHED))
    await _add(session, _tool(server.id, "visible"))
    await _add(session, _tool(server.id, "disabled", enabled=False))
    await _add(
        session,
        _tool(
            server.id,
            "restricted",
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
        ),
    )
    # A denied provider's tools never surface, even if the tool itself is public.
    closed = await _add(session, _server("closed", AccessPolicyEnum.ALLOWED_PRINCIPALS))
    await _add(session, _tool(closed.id, "leak", access_policy=AccessPolicyEnum.PUBLIC))

    async with _client(app, session, _member_ctx()) as c:
        names = {t["name"] for t in (await c.get("/my-mcp-tools")).json()["items"]}
    assert names == {"visible"}


@pytest.mark.asyncio
async def test_the_member_tool_projection_hides_the_policy(app, session):
    """The consumption catalog says what a tool is, not how it is governed:
    no policy override, no effective policy inherited from the provider."""
    server = await _add(session, _server("authed", AccessPolicyEnum.AUTHED))
    await _add(
        session,
        _tool(
            server.id,
            "visible",
            access_policy=AccessPolicyEnum.AUTHED,
        ),
    )

    async with _client(app, session, _member_ctx()) as c:
        item = (await c.get("/my-mcp-tools")).json()["items"][0]

    assert set(item) <= {
        "id",
        "mcp_server_id",
        "name",
        "display_name",
        "description",
        "input_schema",
        "annotations",
        "enabled",
        "server_slug",
        "server_name",
        "last_seen_at",
        "created_at",
    }
    for field in ("access_policy", "effective_access_policy", "endpoint_url", "auth"):
        assert field not in item
    assert item["server_slug"] == "authed"

    async with _client(app, session, _owner_ctx()) as c:
        managed = (await c.get("/mcp-tools")).json()["items"][0]

    assert managed["access_policy"] == "authed"
    assert managed["effective_access_policy"] == "authed"


@pytest.mark.asyncio
async def test_patch_governs_and_null_policy_inherits(app, session):
    server = await _add(session, _server("srv"))
    tool = await _add(session, _tool(server.id, "t", enabled=False))

    async with _client(app, session, _owner_ctx()) as c:
        r = await c.patch(
            f"/mcp-tools/{tool.id}",
            json={
                "enabled": True,
                "access_policy": "allowed_principals",
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["enabled"] is True
        assert body["access_policy"] == "allowed_principals"
        assert body["effective_access_policy"] == "allowed_principals"

        # An explicit null clears the override back to the provider's policy.
        r = await c.patch(f"/mcp-tools/{tool.id}", json={"access_policy": None})
        assert r.status_code == 200
        assert r.json()["effective_access_policy"] == "authed"

        # Omitting access_policy leaves the (now inherited) state alone.
        r = await c.patch(f"/mcp-tools/{tool.id}", json={"display_name": "Alias"})
        assert r.json()["display_name"] == "Alias"
        assert r.json()["effective_access_policy"] == "authed"


@pytest.mark.asyncio
async def test_tool_access_grants_round_trip(app, session):
    server = await _add(session, _server("srv"))
    tool = await _add(
        session,
        _tool(server.id, "t", access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS),
    )
    async with _client(app, session, _owner_ctx()) as c:
        r = await c.put(
            f"/mcp-tools/{tool.id}/access",
            json={
                "access_policy": "allowed_principals",
                "principals": [{"principal_type": "user", "principal_id": MEMBER_ID}],
            },
        )
        assert r.status_code == 200
        assert r.json()["inherited_access_policy"] == "authed"
        got = (await c.get(f"/mcp-tools/{tool.id}/access")).json()
        assert [p["principal_id"] for p in got["principals"]] == [MEMBER_ID]


@pytest.mark.asyncio
async def test_cross_org_and_member_writes_are_refused(app, session):
    server = await _add(session, _server("srv", owner_principal_id=ORG_A_ID))
    tool = await _add(session, _tool(server.id, "t"))

    # An OWNER of another Org passes the role gate but cannot see this Org's
    # provider, so the write is reported as an unknown tool (404).
    outsider_owner = _ctx(
        OUTSIDER_ID, current_principal_id=ORG_B_ID, org_role=OrgRole.OWNER
    )
    async with _client(app, session, outsider_owner) as c:
        r = await c.patch(f"/mcp-tools/{tool.id}", json={"enabled": False})
        assert r.status_code == 404

    # A member of the owning Org reads but cannot govern (OWNER role required).
    async with _client(app, session, _member_ctx()) as c:
        r = await c.patch(f"/mcp-tools/{tool.id}", json={"enabled": False})
        assert r.status_code == 403


@pytest.mark.asyncio
async def test_expand_grant_user_ids_flattens_org_and_user(session):
    # An Org grant covers its member users; a USER grant is itself.
    assert await service.expand_grant_user_ids(session, [ORG_A_ID]) == [
        MEMBER_ID,
        OWNER_ID,
    ]
    assert await service.expand_grant_user_ids(session, [MEMBER_ID]) == [MEMBER_ID]
    assert await service.expand_grant_user_ids(session, []) == []


@pytest.mark.asyncio
async def test_provider_tool_table_renders_policy_and_users(session):
    server = await _add(session, _server("srv", AccessPolicyEnum.AUTHED))
    await _add(session, _tool(server.id, "inherit-tool", enabled=True))
    override = await _add(
        session,
        _tool(
            server.id,
            "override-tool",
            enabled=True,
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
        ),
    )
    await _add(
        session, McpToolPrincipalLink(tool_id=override.id, principal_id=MEMBER_ID)
    )
    await _add(session, _tool(server.id, "disabled-tool", enabled=False))

    table = {
        row["name"]: row for row in await service.provider_tool_table(session, server)
    }
    assert table["inherit-tool"] == {
        "name": "inherit-tool",
        "enabled": True,
        "policy": "authed",
        "users": [],
    }
    assert table["override-tool"]["policy"] == "allowed_principals"
    assert table["override-tool"]["users"] == [ADMIN_ID, MEMBER_ID]
    assert table["disabled-tool"]["enabled"] is False


@pytest.mark.asyncio
async def test_provider_tool_table_inherit_uses_server_grants(session):
    server = await _add(session, _server("srv", AccessPolicyEnum.ALLOWED_PRINCIPALS))
    await _add(
        session, McpServerPrincipalLink(mcp_server_id=server.id, principal_id=ORG_A_ID)
    )
    await _add(session, _tool(server.id, "t", enabled=True))

    (row,) = await service.provider_tool_table(session, server)
    assert row["policy"] == "allowed_principals"
    assert row["users"] == [ADMIN_ID, MEMBER_ID, OWNER_ID]


@pytest.mark.asyncio
async def test_provider_tool_table_admits_platform_admins_without_grants(session):
    """A platform admin is admitted at the edge even when the server has no
    grant row at all: the plugin only sees the rendered user list."""
    server = await _add(session, _server("srv", AccessPolicyEnum.ALLOWED_PRINCIPALS))
    await _add(session, _tool(server.id, "t", enabled=True))

    (row,) = await service.provider_tool_table(session, server)
    assert row["users"] == [ADMIN_ID]


@pytest.mark.asyncio
async def test_provider_tool_table_renders_nothing_for_a_delegated_server(session):
    """The edge never evaluates a delegated server's rows: its rule carries
    no tools table, and the plugin that honours the rule skips the verdict."""
    server = _server("gpustack-helper", builtin=True)
    server.authz = McpServerAuthzEnum.DELEGATED
    server = await _add(session, server)
    await _add(session, _tool(server.id, "plain"))
    await _add(session, _tool(server.id, "owner", access_policy="owner"))

    assert await service.provider_tool_table(session, server) == []


@pytest.mark.asyncio
async def test_the_catalog_filters_a_delegated_providers_rows_by_role(session):
    """A delegated provider's seeded rows are offered by the role policy on
    the row -- the SQL mirror of the hub's by-name gate: a member sees the
    plain tools, an Org owner the owner tools too, a platform admin all of
    them. A disabled row is hidden from everyone."""
    helper = _server("gpustack-helper", builtin=True)
    helper.authz = McpServerAuthzEnum.DELEGATED
    helper = await _add(session, helper)
    await _add(session, _tool(helper.id, "plain"))
    await _add(session, _tool(helper.id, "owner", access_policy="owner"))
    await _add(session, _tool(helper.id, "admin", access_policy="admin"))
    await _add(session, _tool(helper.id, "off", enabled=False))

    async def _names(ctx):
        pairs = await service.hub_listed_tools(session, ctx)
        return sorted(tool.name for tool, server in pairs if server.id == helper.id)

    assert await _names(_member_ctx()) == ["plain"]
    assert await _names(_owner_ctx()) == ["owner", "plain"]
    assert await _names(_admin_all_ctx()) == ["admin", "owner", "plain"]


@pytest.mark.asyncio
async def test_the_tool_write_models_refuse_the_role_policies():
    """``owner`` / ``admin`` are seeded on a delegated provider's rows only;
    a tool edit cannot set them, so an external provider's rows never reach
    the edge with a policy the plugin cannot evaluate."""
    from pydantic import ValidationError

    from gpustack.schemas.mcp_servers import McpToolAccessUpdate, McpToolUpdate

    for model in (McpToolUpdate, McpToolAccessUpdate):
        with pytest.raises(ValidationError):
            model(access_policy="owner")
        with pytest.raises(ValidationError):
            model(access_policy="admin")


@pytest.mark.asyncio
async def test_provider_tool_table_reads_tool_grants_in_one_query(session):
    """The provider table is rebuilt on every reconcile, so the tools that
    carry their own override share one grant query instead of a SELECT per
    tool."""
    server = await _add(session, _server("srv", AccessPolicyEnum.AUTHED))
    for index in range(3):
        tool = await _add(
            session,
            _tool(
                server.id,
                f"t{index}",
                enabled=True,
                access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
            ),
        )
        await _add(
            session, McpToolPrincipalLink(tool_id=tool.id, principal_id=MEMBER_ID)
        )

    statements: list = []
    engine = session.bind.sync_engine

    def _record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", _record)
    try:
        table = await service.provider_tool_table(session, server)
    finally:
        event.remove(engine, "before_cursor_execute", _record)

    grants_table = McpToolPrincipalLink.__table__.name
    grant_reads = [s for s in statements if grants_table in s]
    assert len(grant_reads) == 1
    assert [row["users"] for row in table] == [[ADMIN_ID, MEMBER_ID]] * 3


@pytest.mark.asyncio
async def test_sync_writes_the_server_through_active_record(session, monkeypatch):
    """The status write goes through ``update()``: that is what publishes the
    server UPDATED event after the commit, so the controller re-renders the
    provider rule and the watch streams see the new status without waiting for
    a resync."""
    server = await _add(session, _server("srv"))
    _mock_discover(
        monkeypatch, [DiscoveredTool(name="t", description="d", input_schema={})]
    )
    writes = []
    original = McpServer.update

    async def _spy(self, session_, source=None, auto_commit=True):
        writes.append((self.id, dict(source or {}), auto_commit))
        return await original(self, session_, source=source, auto_commit=auto_commit)

    monkeypatch.setattr(McpServer, "update", _spy)

    await service.sync_mcp_tools(session, server, dry_run=False)

    (write,) = [w for w in writes if w[0] == server.id]
    _id, source, auto_commit = write
    # One commit carries the tool rows and the status together.
    assert auto_commit is False
    assert source["last_synced_at"] is not None
    assert {"status", "status_reason", "status_message"} <= set(source)


@pytest.mark.asyncio
async def test_a_deleted_server_frees_its_slug_for_reuse(app, session):
    """Deletion removes the row rather than leaving a tombstone under the plain
    (owner, slug) constraint, so the public path can be registered again at
    once. MySQL and OceanBase have no partial unique index to scope that
    constraint to live rows, so the hard delete is what holds the invariant on
    every supported database."""
    retired = await _add(session, _server("docs"))

    async with _client(app, session, _owner_ctx()) as client:
        response = await client.delete(f"/mcp-servers/{retired.id}")

    assert response.status_code == 200
    # SQLite reuses the id of the removed row, so the proof is that the same
    # (owner, slug) can be inserted again without the constraint firing.
    recreated = await _add(session, _server("docs"))
    assert recreated.slug == "docs"
    assert recreated.deleted_at is None


@pytest.mark.asyncio
async def test_tool_write_queues_a_server_gateway_refresh(session):
    from gpustack.server.bus import EventType

    server = await _add(session, _server("srv"))
    service.queue_server_gateway_refresh(session, server)
    pending = session.info.get("pending_events", [])
    assert any(
        event.name == "mcpserver"
        and event.event.type == EventType.UPDATED
        and event.data.id == server.id
        for event in pending
    )


def _patch_auto_sync_session(monkeypatch, session):
    """Point the create handler's isolated auto-sync session at the test DB."""

    @asynccontextmanager
    async def _ctx():
        yield session

    monkeypatch.setattr(mcp_servers, "async_session", lambda: _ctx())


@pytest.mark.asyncio
async def test_create_seeds_the_catalog_enabled(session, monkeypatch):
    """A freshly added server shows its tools at once: create auto-syncs the
    catalog, and every tool lands enabled behind the provider's policy."""
    _mock_discover(
        monkeypatch,
        [DiscoveredTool(name="resolve", description="d", input_schema={"a": 1})],
    )
    _patch_auto_sync_session(monkeypatch, session)

    created = await mcp_servers.create_mcp_server(
        session=session,
        ctx=_owner_ctx(),
        input=McpServerCreate(
            name="context7",
            slug="context7",
            endpoint_url="https://mcp.example.com/mcp",
        ),
        request=None,
    )

    rows = await _tools_of(session, created.id)
    assert len(rows) == 1
    assert rows[0].enabled is True
    fresh = await McpServer.one_by_id(session, created.id)
    assert fresh.status == McpServerStatusEnum.PROGRESSING
    assert fresh.status_reason == McpServerStatusReasonEnum.ROUTE_PENDING


@pytest.mark.asyncio
async def test_server_create_and_update_expose_state(app, session, monkeypatch):
    """``state`` is part of the server's create, update and public shape."""
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)

    async with _client(app, session, _owner_ctx()) as c:
        created = await c.post(
            "/mcp-servers",
            json={
                "name": "context7",
                "slug": "context7",
                "endpoint_url": "https://mcp.example.com/mcp",
                "state": "direct",
            },
        )
        assert created.status_code == 200
        assert created.json()["state"] == "direct"

        updated = await c.put(
            f"/mcp-servers/{created.json()['id']}",
            json={
                "name": "context7",
                "endpoint_url": "https://mcp.example.com/mcp",
                "state": "enabled",
            },
        )
        assert updated.status_code == 200
        assert updated.json()["state"] == "enabled"


@pytest.mark.asyncio
async def test_create_and_update_ignore_a_retired_upstream_path(
    app, session, monkeypatch
):
    """The upstream path is derived from the endpoint URL, so a client that
    still sends the retired field cannot store one."""
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)

    payload = {
        "name": "context7",
        "slug": "context7",
        "endpoint_url": "https://mcp.example.com/mcp",
        "upstream_path": "/custom/mcp",
    }

    async with _client(app, session, _owner_ctx()) as c:
        created = await c.post("/mcp-servers", json=payload)
        assert created.status_code == 200
        assert "upstream_path" not in created.json()

        updated = await c.put(f"/mcp-servers/{created.json()['id']}", json=payload)
        assert updated.status_code == 200
        assert "upstream_path" not in updated.json()


@pytest.mark.asyncio
async def test_create_defaults_to_allowed_principals_and_grants_the_creator(
    session, monkeypatch
):
    """Without an explicit policy or grant list, the creator is the only
    grant: the owning Org is never granted implicitly."""
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)

    created = await mcp_servers.create_mcp_server(
        session=session,
        ctx=_owner_ctx(),
        input=McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="https://mcp.example.com/mcp",
        ),
        request=None,
    )

    assert created.access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
    assert [p.principal_id for p in created.principals] == [OWNER_ID]
    grants = [row.principal_id for row in await _grants_of(session, created.id)]
    assert grants == [OWNER_ID]
    assert ORG_A_ID not in grants


@pytest.mark.asyncio
async def test_create_response_echoes_access_policy_and_principals(
    app, session, monkeypatch
):
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)

    async with _client(app, session, _owner_ctx()) as c:
        response = await c.post(
            "/mcp-servers",
            json={
                "name": "docs",
                "slug": "docs",
                "endpoint_url": "https://mcp.example.com/mcp",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["access_policy"] == "allowed_principals"
    assert body["principals"] == [{"principal_type": "user", "principal_id": OWNER_ID}]


@pytest.mark.asyncio
async def test_create_with_principals_uses_exactly_the_requested_set(
    session, monkeypatch
):
    """An explicit grant list replaces the implicit creator grant."""
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)

    created = await mcp_servers.create_mcp_server(
        session=session,
        ctx=_owner_ctx(),
        input=McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="https://mcp.example.com/mcp",
            principals=[
                McpPrincipalRef(
                    principal_type=PrincipalType.USER, principal_id=MEMBER_ID
                )
            ],
        ),
        request=None,
    )

    assert [p.principal_id for p in created.principals] == [MEMBER_ID]
    grants = [row.principal_id for row in await _grants_of(session, created.id)]
    assert grants == [MEMBER_ID]
    assert OWNER_ID not in grants
    assert ORG_A_ID not in grants


@pytest.mark.asyncio
async def test_a_grant_cannot_name_a_principal_outside_the_org(
    app, session, monkeypatch
):
    """The data plane honors a grant through the granted principal's own
    closure, whichever Org it belongs to, so a grant naming another Org's
    user, group or Org would hand that Org's callers this Org's server. Such
    a principal is refused on every grant-writing path of a tenant-owned
    server (the owner here is Org A, not the platform Org), reported like an
    unknown one; the owning Org itself and its members are granted."""
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)
    server = await _add(session, _server("srv", AccessPolicyEnum.ALLOWED_PRINCIPALS))
    tool = await _add(
        session,
        _tool(server.id, "t", access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS),
    )
    outsider = {"principal_type": "user", "principal_id": OUTSIDER_ID}
    foreign_org = {"principal_type": "org", "principal_id": ORG_B_ID}

    with pytest.raises(BadRequestException) as raised:
        await mcp_servers.create_mcp_server(
            session=session,
            ctx=_owner_ctx(),
            input=McpServerCreate(
                name="docs",
                slug="docs",
                endpoint_url="https://mcp.example.com/mcp",
                principals=[
                    McpPrincipalRef(
                        principal_type=PrincipalType.USER, principal_id=OUTSIDER_ID
                    )
                ],
            ),
            request=None,
        )
    assert "not found" in raised.value.message

    async with _client(app, session, _owner_ctx()) as c:
        for path, principal in (
            (f"/mcp-servers/{server.id}/access", outsider),
            (f"/mcp-servers/{server.id}/access", foreign_org),
            (f"/mcp-tools/{tool.id}/access", outsider),
        ):
            r = await c.put(path, json={"principals": [principal]})
            assert r.status_code == 400, path
            assert "not found" in r.json()["message"]

    assert await _grants_of(session, server.id) == []

    async with _client(app, session, _owner_ctx()) as c:
        r = await c.put(
            f"/mcp-servers/{server.id}/access",
            json={
                "principals": [
                    {"principal_type": "org", "principal_id": ORG_A_ID},
                    {"principal_type": "user", "principal_id": MEMBER_ID},
                ]
            },
        )
    assert r.status_code == 200
    assert sorted(row.principal_id for row in await _grants_of(session, server.id)) == [
        ORG_A_ID,
        MEMBER_ID,
    ]


@pytest.mark.asyncio
async def test_the_platform_org_grants_any_live_principal(app, session, monkeypatch):
    """The platform Org is not a tenant: regular users have no membership row
    in it, so an administrator granting under it may name any live principal.
    Every grant-writing path shares the rule: create, server access and tool
    access."""
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)
    lone = McpPrincipalRef(principal_type=PrincipalType.USER, principal_id=LONE_ID)

    created = await mcp_servers.create_mcp_server(
        session=session,
        ctx=_admin_all_ctx(),
        input=McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="https://mcp.example.com/mcp",
            principals=[lone],
        ),
        request=None,
    )

    assert created.owner_principal_id == platform_principal_id()
    assert [p.principal_id for p in created.principals] == [LONE_ID]

    server = await _add(
        session,
        _server(
            "srv",
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            owner_principal_id=platform_principal_id(),
        ),
    )
    tool = await _add(
        session,
        _tool(server.id, "t", access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS),
    )
    async with _client(app, session, _admin_all_ctx()) as c:
        for path in (
            f"/mcp-servers/{server.id}/access",
            f"/mcp-tools/{tool.id}/access",
        ):
            r = await c.put(path, json={"principals": [lone.model_dump()]})
            assert r.status_code == 200, path

    assert [row.principal_id for row in await _grants_of(session, server.id)] == [
        LONE_ID
    ]


@pytest.mark.asyncio
async def test_create_with_authed_policy_writes_no_grant(session, monkeypatch):
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)

    created = await mcp_servers.create_mcp_server(
        session=session,
        ctx=_owner_ctx(),
        input=McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="https://mcp.example.com/mcp",
            access_policy=AccessPolicyEnum.AUTHED,
        ),
        request=None,
    )

    assert created.access_policy == AccessPolicyEnum.AUTHED
    assert created.principals == []
    assert await _grants_of(session, created.id) == []


@pytest.mark.asyncio
async def test_create_stores_explicit_principals_under_authed(session, monkeypatch):
    """The access endpoint stores grants regardless of policy; create does
    the same so a later policy change can evaluate them."""
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)

    created = await mcp_servers.create_mcp_server(
        session=session,
        ctx=_owner_ctx(),
        input=McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="https://mcp.example.com/mcp",
            access_policy=AccessPolicyEnum.AUTHED,
            principals=[
                McpPrincipalRef(
                    principal_type=PrincipalType.USER, principal_id=MEMBER_ID
                )
            ],
        ),
        request=None,
    )

    assert created.access_policy == AccessPolicyEnum.AUTHED
    assert [p.principal_id for p in created.principals] == [MEMBER_ID]
    assert [row.principal_id for row in await _grants_of(session, created.id)] == [
        MEMBER_ID
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ctx_factory,owner_id,creator_id",
    [
        (_owner_ctx, ORG_A_ID, OWNER_ID),
        (_admin_all_ctx, platform_principal_id(), ADMIN_ID),
    ],
    ids=["org", "platform"],
)
async def test_create_default_is_the_same_in_the_platform_org(
    session, monkeypatch, ctx_factory, owner_id, creator_id
):
    """The platform Org follows the same default as any other Org: the policy
    is ALLOWED_PRINCIPALS and the creating user, not the Org, is granted."""
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)

    created = await mcp_servers.create_mcp_server(
        session=session,
        ctx=ctx_factory(),
        input=McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="https://mcp.example.com/mcp",
        ),
        request=None,
    )

    assert created.owner_principal_id == owner_id
    assert created.access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
    assert [p.principal_id for p in created.principals] == [creator_id]
    grants = [row.principal_id for row in await _grants_of(session, created.id)]
    assert grants == [creator_id]
    assert owner_id not in grants


@pytest.mark.asyncio
async def test_create_does_not_grant_a_non_user_actor(session, monkeypatch):
    """A SYSTEM caller has no user id for the gateway to match, so a default
    ALLOWED_PRINCIPALS server is created without an implicit grant."""
    _mock_discover(monkeypatch, [])
    _patch_auto_sync_session(monkeypatch, session)
    ctx = TenantContext(
        user=SimpleNamespace(id=7777, is_admin=False, kind=PrincipalType.SYSTEM),
        is_platform_admin=False,
        current_principal_id=ORG_A_ID,
        org_role=OrgRole.OWNER,
    )

    created = await mcp_servers.create_mcp_server(
        session=session,
        ctx=ctx,
        input=McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="https://mcp.example.com/mcp",
        ),
        request=None,
    )

    assert created.access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
    assert await _grants_of(session, created.id) == []


@pytest.mark.asyncio
async def test_hub_lists_only_tools_of_hub_enabled_servers(session):
    hub_server = await _add(session, _server("hub"))
    hub_server.state = McpServerStateEnum.ENABLED
    await _add(session, hub_server)
    private_server = await _add(session, _server("private"))
    private_server.state = McpServerStateEnum.DIRECT
    await _add(session, private_server)
    await _add(session, _tool(hub_server.id, "listed"))
    await _add(session, _tool(private_server.id, "hidden"))

    pairs = await service.hub_listed_tools(session, _member_ctx())

    assert [(tool.name, server.slug) for tool, server in pairs] == [("listed", "hub")]


@pytest.mark.asyncio
async def test_hub_lists_a_tool_fresh_from_sync(session, monkeypatch):
    """A tool the sync just added is reachable on the hub at once: the sync
    leaves it enabled, and the provider's policy is the only gate."""
    server = await _add(session, _server("context7"))
    _mock_discover(monkeypatch, [DiscoveredTool(name="resolve")])
    await service.sync_mcp_tools(session, server, dry_run=False)

    pairs = await service.hub_listed_tools(session, _member_ctx())

    assert [(tool.name, tool.enabled, server.slug) for tool, server in pairs] == [
        ("resolve", True, "context7")
    ]


@pytest.mark.asyncio
async def test_create_succeeds_when_upstream_unreachable(session, monkeypatch):
    """An unreachable upstream must not fail the create: the server is stored
    with status=Error and an empty catalog, ready for a later sync."""
    monkeypatch.setattr(
        service, "discover_tools", AsyncMock(side_effect=McpClientError("down"))
    )
    _patch_auto_sync_session(monkeypatch, session)

    created = await mcp_servers.create_mcp_server(
        session=session,
        ctx=_owner_ctx(),
        input=McpServerCreate(
            name="context7",
            slug="context7",
            endpoint_url="https://mcp.example.com/mcp",
        ),
        request=None,
    )

    assert created.id is not None
    assert await _tools_of(session, created.id) == []
    fresh = await McpServer.one_by_id(session, created.id)
    assert fresh.status == McpServerStatusEnum.ERROR
    assert fresh.status_reason == McpServerStatusReasonEnum.SYNC_FAILED


@pytest.mark.asyncio
async def test_watch_projects_the_public_shape(session, monkeypatch):
    """A watch frame matches the REST projection: the credential is masked and
    the public path derived, so a live update never leaks the upstream secret
    nor drops the path a client connects to."""
    server = _server("context7")
    server.auth = {"type": "bearer", "token": "upstream-secret"}
    server = await _add(session, server)
    _patch_auto_sync_session(monkeypatch, session)

    async def fake_subscribe(*args, **kwargs):
        yield Event(type=EventType.CREATED, data=server)

    monkeypatch.setattr(McpServer, "subscribe", fake_subscribe)

    frames = [
        json.loads(frame)
        async for frame in tenant_streaming(
            McpServer,
            _owner_ctx(),
            fields={"deleted_at": None},
            event_transform=mcp_servers._mcp_server_public_event,
        )
    ]

    assert len(frames) == 1
    data = frames[0]["data"]
    assert data["path"] == "/mcp/org-a/context7"
    assert data["auth"] == {"type": "bearer", "token": "********"}
    assert "upstream-secret" not in json.dumps(frames[0])


@pytest.mark.asyncio
async def test_watch_is_owner_scoped(session, monkeypatch):
    """An outsider Org receives no frames for another Org's server, mirroring
    the REST list's tenant scoping on the streaming path."""
    server = await _add(session, _server("context7", owner_principal_id=ORG_A_ID))
    _patch_auto_sync_session(monkeypatch, session)

    async def fake_subscribe(*args, **kwargs):
        yield Event(type=EventType.CREATED, data=server)

    monkeypatch.setattr(McpServer, "subscribe", fake_subscribe)

    frames = [
        json.loads(frame)
        async for frame in tenant_streaming(
            McpServer,
            _outsider_ctx(),
            fields={"deleted_at": None},
            event_transform=mcp_servers._mcp_server_public_event,
        )
    ]

    assert frames == []
