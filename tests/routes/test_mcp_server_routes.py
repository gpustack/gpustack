"""Error handling and event publication on the MCP server routes.

The database error text is not safe for a caller: a failed insert or update
carries the bound parameters, and the auth block is one of them. Every failure
 answers with a fixed message. The one exception is the unique-slug race, which
 is a conflict the caller can act on and is reported as 409.
"""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from gpustack.api.exceptions import (
    AlreadyExistsException,
    ForbiddenException,
    InternalServerErrorException,
    InvalidException,
    register_handlers,
)
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import mcp_servers
from gpustack.routes.mcp_servers import (
    create_mcp_server,
    delete_mcp_server,
    update_mcp_server,
    update_mcp_server_access,
)
from gpustack.schemas.mcp_servers import (
    McpAuthorizationUpdate,
    McpPrincipalRef,
    McpServer,
    McpServerCreate,
    McpServerStateEnum,
    McpServerUpdate,
)
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.db import get_session


class _FakeSession:
    def __init__(self):
        self.rolled_back = False
        self.committed = False

    async def rollback(self):
        self.rolled_back = True

    async def commit(self):
        self.committed = True

    async def refresh(self, obj):
        return None


def _ctx():
    """An Org owner who is not a platform admin, acting as Org 1."""
    return TenantContext(
        user=SimpleNamespace(id=1, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=1,
        org_role=OrgRole.OWNER,
    )


def _create_input():
    return McpServerCreate(
        name="docs",
        slug="docs",
        endpoint_url="https://mcp.example.com/mcp",
    )


@pytest.mark.asyncio
async def test_a_unique_slug_race_is_reported_as_a_409(monkeypatch):
    monkeypatch.setattr(McpServer, "one_by_fields", AsyncMock(return_value=None))

    async def _create(*args, **kwargs):
        raise IntegrityError(
            "INSERT INTO mcp_servers",
            {"auth": '{"token": "upstream-secret"}'},
            Exception("duplicate key"),
        )

    monkeypatch.setattr(McpServer, "create", _create)
    session = _FakeSession()

    with pytest.raises(AlreadyExistsException) as raised:
        await create_mcp_server(
            session=session, ctx=_ctx(), input=_create_input(), request=None
        )

    assert "already exists" in raised.value.message
    assert session.rolled_back is True


@pytest.mark.asyncio
async def test_an_unexpected_create_failure_hides_the_database_error(monkeypatch):
    monkeypatch.setattr(McpServer, "one_by_fields", AsyncMock(return_value=None))

    async def _create(*args, **kwargs):
        raise RuntimeError("bound auth token: upstream-secret")

    monkeypatch.setattr(McpServer, "create", _create)
    session = _FakeSession()

    with pytest.raises(InternalServerErrorException) as raised:
        await create_mcp_server(
            session=session, ctx=_ctx(), input=_create_input(), request=None
        )

    assert "upstream-secret" not in raised.value.message
    assert raised.value.message == "Failed to create MCP server 'docs'"


@pytest.mark.asyncio
async def test_an_update_failure_hides_the_database_error(monkeypatch):
    server = SimpleNamespace(id=7, owner_principal_id=1, builtin=False)

    async def _update(session, source=None, auto_commit=True):
        raise RuntimeError("bound auth token: upstream-secret")

    server.update = _update
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._visible_server", AsyncMock(return_value=server)
    )
    session = _FakeSession()

    with pytest.raises(InternalServerErrorException) as raised:
        await update_mcp_server(
            session=session,
            ctx=_ctx(),
            id=7,
            input=McpServerUpdate(
                name="docs", endpoint_url="https://m.example.com/mcp"
            ),
            request=None,
        )

    assert "upstream-secret" not in raised.value.message
    assert raised.value.message == "Failed to update MCP server 7"


def _server_with_stored_token() -> McpServer:
    return McpServer(
        id=7,
        slug="docs",
        name="docs",
        endpoint_url="https://old.example.com/mcp",
        owner_principal_id=1,
        auth={"type": "bearer", "token": "stored-secret"},
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


async def _update_server(monkeypatch, **input_kwargs):
    server = _server_with_stored_token()
    update = AsyncMock()
    monkeypatch.setattr(McpServer, "update", update)
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._visible_server", AsyncMock(return_value=server)
    )
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._owner_names",
        AsyncMock(return_value={1: "org-a"}),
    )
    result = await update_mcp_server(
        session=_FakeSession(),
        ctx=_ctx(),
        id=7,
        input=McpServerUpdate(**input_kwargs),
        request=None,
    )
    return server, update, result


@pytest.mark.asyncio
async def test_a_new_endpoint_refuses_a_masked_credential(monkeypatch):
    """A stored secret must not travel to a new address. The mask means
    "unchanged" only while the host is unchanged."""
    with pytest.raises(InvalidException) as raised:
        await _update_server(
            monkeypatch,
            name="docs",
            endpoint_url="https://new.example.com/mcp",
            auth={"type": "bearer", "token": "********"},
        )

    assert "re-entering the upstream credentials" in raised.value.message
    assert raised.value.status_code == 422


@pytest.mark.asyncio
async def test_a_new_endpoint_requires_an_auth_block(monkeypatch):
    """Omitting auth is not "keep the old one" when the address changes."""
    with pytest.raises(InvalidException) as raised:
        await _update_server(
            monkeypatch,
            name="docs",
            endpoint_url="https://new.example.com/mcp",
        )

    assert "re-entering the upstream credentials" in raised.value.message


@pytest.mark.asyncio
async def test_a_new_endpoint_accepts_a_reentered_credential(monkeypatch):
    _, update, _ = await _update_server(
        monkeypatch,
        name="docs",
        endpoint_url="https://new.example.com/mcp",
        auth={"type": "bearer", "token": "new-secret"},
    )

    update.assert_awaited_once()
    source = update.await_args.kwargs["source"]
    assert source["auth"]["token"] == "new-secret"
    assert source["state"] == McpServerStateEnum.PENDING


@pytest.mark.asyncio
async def test_the_same_endpoint_keeps_a_masked_credential(monkeypatch):
    """With the host unchanged the mask still means "keep the stored one"."""
    _, update, _ = await _update_server(
        monkeypatch,
        name="docs-renamed",
        endpoint_url="https://old.example.com/mcp",
        auth={"type": "bearer", "token": "********"},
    )

    update.assert_awaited_once()
    source = update.await_args.kwargs["source"]
    assert source["name"] == "docs-renamed"
    assert source["auth"]["token"] == "stored-secret"


@pytest.mark.asyncio
async def test_set_access_saves_through_active_record(monkeypatch):
    """A direct column assignment commits without an update event, so a
    tightening such as PUBLIC -> ALLOWED_PRINCIPALS would only reach the auth
    reconciler on its periodic pass. The write has to go through update()."""
    server = SimpleNamespace(
        id=7,
        owner_principal_id=1,
        access_policy=AccessPolicyEnum.PUBLIC,
        builtin=False,
        update=AsyncMock(),
    )
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._visible_server", AsyncMock(return_value=server)
    )
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._list_server_principals",
        AsyncMock(return_value=[]),
    )
    session = _FakeSession()

    await update_mcp_server_access(
        session=session,
        ctx=_ctx(),
        id=7,
        access_request=McpAuthorizationUpdate(
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS
        ),
        request=None,
    )

    server.update.assert_awaited_once_with(
        session,
        source={"access_policy": AccessPolicyEnum.ALLOWED_PRINCIPALS},
        auto_commit=False,
    )
    assert session.committed is True


@pytest.mark.asyncio
async def test_a_principals_only_change_still_publishes_an_update_event(monkeypatch):
    server = SimpleNamespace(
        id=7,
        owner_principal_id=1,
        access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
        builtin=False,
        update=AsyncMock(),
    )
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._visible_server", AsyncMock(return_value=server)
    )
    monkeypatch.setattr("gpustack.routes.mcp_servers._validate_principals", AsyncMock())
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._replace_server_principals", AsyncMock()
    )
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._list_server_principals",
        AsyncMock(return_value=[]),
    )
    session = _FakeSession()

    await update_mcp_server_access(
        session=session,
        ctx=_ctx(),
        id=7,
        access_request=McpAuthorizationUpdate(
            principals=[
                McpPrincipalRef(principal_type=PrincipalType.USER, principal_id=5)
            ]
        ),
        request=None,
    )

    server.update.assert_awaited_once_with(session, source={}, auto_commit=False)
    assert session.committed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutate",
    [
        lambda session, ctx: update_mcp_server(
            session=session,
            ctx=ctx,
            id=7,
            input=McpServerUpdate(
                name="docs", endpoint_url="https://m.example.com/mcp"
            ),
            request=None,
        ),
        lambda session, ctx: delete_mcp_server(
            session=session, ctx=ctx, id=7, request=None
        ),
        lambda session, ctx: update_mcp_server_access(
            session=session,
            ctx=ctx,
            id=7,
            access_request=McpAuthorizationUpdate(
                access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS
            ),
            request=None,
        ),
    ],
    ids=["update", "delete", "access"],
)
async def test_a_global_row_is_not_writable_by_an_org_owner(monkeypatch, mutate):
    """A Global row (``owner_principal_id=None``) is visible to every Org and
    belongs to none, so an Org owner must not update, delete, or change the
    access policy of one: the visibility check alone would let the write
    through, and only a platform admin may mutate a Global row."""
    server = SimpleNamespace(
        id=7,
        owner_principal_id=None,
        access_policy=AccessPolicyEnum.PUBLIC,
        update=AsyncMock(),
        delete=AsyncMock(),
    )
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._visible_server", AsyncMock(return_value=server)
    )
    session = _FakeSession()

    with pytest.raises(ForbiddenException):
        await mutate(session, _ctx())

    server.update.assert_not_awaited()
    server.delete.assert_not_awaited()
    assert session.committed is False


def _validation_client():
    """The real router with its auth and session dependencies stubbed out, so
    a request is answered by request validation alone."""
    app = FastAPI()
    register_handlers(app)
    app.include_router(mcp_servers.router, prefix="/mcp-servers")
    app.dependency_overrides[mcp_servers._write_gate[0].dependency] = lambda: None
    app.dependency_overrides[get_tenant_context] = lambda: _ctx()
    app.dependency_overrides[get_session] = lambda: None
    return TestClient(app)


@pytest.mark.parametrize(
    "method,path,body",
    [
        (
            "POST",
            "/mcp-servers",
            {
                "name": "docs",
                "slug": "docs",
                "endpoint_url": "https://mcp.example.com/mcp",
                "transport": "sse",
            },
        ),
        (
            "PUT",
            "/mcp-servers/7",
            {
                "name": "docs",
                "endpoint_url": "https://mcp.example.com/mcp",
                "transport": "sse",
            },
        ),
        (
            "POST",
            "/mcp-servers/probe",
            {"endpoint_url": "https://mcp.example.com/mcp", "transport": "sse"},
        ),
    ],
    ids=["create", "update", "probe"],
)
def test_an_sse_request_is_refused_before_it_reaches_the_handler(method, path, body):
    """Streamable HTTP is the only transport, so a request naming another one
    never reaches a handler: the enum turns it into a 422."""
    response = _validation_client().request(method, path, json=body)

    assert response.status_code == 422
    message = response.json()["message"]
    assert "transport" in message
    assert "streamable_http" in message


def test_the_client_config_is_streamable_http_in_every_variant():
    server = McpServer(
        id=7,
        slug="docs",
        name="docs",
        endpoint_url="https://mcp.example.com/mcp",
        owner_principal_id=1,
    )

    configs = mcp_servers._client_configs(
        "https://gpustack.example.com", server, "/mcp/default/docs"
    )

    url = "https://gpustack.example.com/mcp/default/docs"
    claude = json.loads(configs["claude"])["mcpServers"]["docs"]
    assert claude["type"] == "http"
    assert claude["url"] == url
    assert f'url = "{url}"' in configs["codex"]
    assert json.loads(configs["cursor"])["mcpServers"]["docs"]["url"] == url
