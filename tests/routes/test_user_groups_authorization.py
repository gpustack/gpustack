"""Authorization tests for user group read and membership endpoints."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
import httpx
import pytest

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import user_groups as user_groups_route
from gpustack.routes.routes import management_router
from gpustack.schemas.common import PaginatedList, Pagination
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
)
from gpustack.schemas.users import AuthProviderEnum
from gpustack.server.db import get_session

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
GROUP_ID = 9


def _context(kind: str) -> TenantContext:
    user = SimpleNamespace(
        id=1 if kind.startswith("admin") else 42,
        name=f"test-{kind}",
        username=f"test-{kind}",
        kind=(
            PrincipalType.SYSTEM
            if kind in ("worker", "cluster")
            else PrincipalType.USER
        ),
        is_admin=kind.startswith("admin"),
        is_active=True,
        worker=(
            SimpleNamespace(cluster_id=1, owner_principal_id=4)
            if kind == "worker"
            else None
        ),
        cluster=(
            SimpleNamespace(id=1, owner_principal_id=4) if kind == "cluster" else None
        ),
    )
    if kind == "admin_all":
        return TenantContext(
            user=user,
            is_platform_admin=True,
            current_principal_id=None,
            org_role=None,
        )
    if kind == "admin_org":
        return TenantContext(
            user=user,
            is_platform_admin=True,
            current_principal_id=4,
            org_role=OrgRole.OWNER,
        )
    if kind == "org_owner":
        return TenantContext(
            user=user,
            is_platform_admin=False,
            current_principal_id=4,
            org_role=OrgRole.OWNER,
        )
    if kind == "org_member":
        return TenantContext(
            user=user,
            is_platform_admin=False,
            current_principal_id=5,
            org_role=OrgRole.MEMBER,
        )
    if kind == "personal":
        return TenantContext(
            user=user,
            is_platform_admin=False,
            current_principal_id=user.id,
            org_role=None,
            current_is_personal_scope=True,
        )
    if kind in ("worker", "cluster"):
        return TenantContext(
            user=user,
            is_platform_admin=False,
            current_principal_id=None,
            org_role=None,
            scoped_cluster_id=1,
            scoped_cluster_owner_id=4,
        )
    raise ValueError(f"Unknown context kind: {kind}")


def _sample_group() -> Principal:
    return Principal(
        id=GROUP_ID,
        kind=PrincipalType.GROUP,
        name="acme-finance",
        description="Finance team",
        source=AuthProviderEnum.OIDC,
        created_at=NOW,
        updated_at=NOW,
    )


def _sample_user() -> Principal:
    return Principal(
        id=6,
        kind=PrincipalType.USER,
        name="alice@acme.example",
        display_name="Alice Example",
        source=AuthProviderEnum.OIDC,
        created_at=NOW,
        updated_at=NOW,
    )


def _session_with_results(*result_sets) -> MagicMock:
    session = MagicMock()
    responses = []
    for rows in result_sets:
        res = MagicMock()
        res.all.return_value = list(rows)
        responses.append(res)
    session.exec = AsyncMock(side_effect=responses)
    session.commit = AsyncMock()
    return session


@pytest.fixture(scope="module")
def groups_app() -> FastAPI:
    app = FastAPI()
    register_handlers(app)
    app.include_router(management_router)
    return app


@pytest.fixture(autouse=True)
def _reset_overrides(groups_app: FastAPI):
    yield
    groups_app.dependency_overrides.clear()


def _authenticate(app: FastAPI, kind: str, session: MagicMock) -> None:
    ctx = _context(kind)
    app.dependency_overrides[get_current_user] = lambda: ctx.user
    app.dependency_overrides[get_tenant_context] = lambda: ctx
    app.dependency_overrides[get_session] = lambda: session


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    ["org_owner", "org_member", "personal", "worker", "cluster"],
)
async def test_list_group_members_requires_platform_admin(
    groups_app: FastAPI, kind: str, monkeypatch
):
    """Non-admin callers cannot list members of any user group."""
    load_group = AsyncMock(return_value=_sample_group())
    monkeypatch.setattr(user_groups_route.Principal, "one_by_id", load_group)
    session = _session_with_results()
    _authenticate(groups_app, kind, session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(groups_app), base_url="http://server"
    ) as client:
        response = await client.get(f"/v2/groups/{GROUP_ID}/members")

    assert response.status_code == 403
    assert response.json().get("code") == 403
    load_group.assert_not_awaited()
    session.exec.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["admin_all", "admin_org"])
async def test_list_group_members_allows_platform_admin(
    groups_app: FastAPI, kind: str, monkeypatch
):
    """Platform admins can list members of a user group in any admin view."""
    group = _sample_group()
    member = _sample_user()
    membership = PrincipalMembership(
        id=10,
        parent_principal_id=group.id,
        member_principal_id=member.id,
        created_at=NOW,
    )
    monkeypatch.setattr(
        user_groups_route.Principal, "one_by_id", AsyncMock(return_value=group)
    )
    session = _session_with_results([membership], [member])
    _authenticate(groups_app, kind, session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(groups_app), base_url="http://server"
    ) as client:
        response = await client.get(f"/v2/groups/{GROUP_ID}/members")

    assert response.status_code == 200
    assert response.json() == [
        {
            "user_id": member.id,
            "group_id": group.id,
            "created_at": NOW.isoformat().replace("+00:00", "Z"),
            "username": member.name,
            "full_name": member.display_name,
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v2/groups", f"/v2/groups/{GROUP_ID}"])
@pytest.mark.parametrize("kind", ["org_member", "personal", "worker", "cluster"])
async def test_group_directory_reads_reject_non_owners(
    groups_app: FastAPI, path: str, kind: str, monkeypatch
):
    """Plain Org members, personal-scope users, and service accounts cannot read groups."""
    paginated = AsyncMock()
    load_group = AsyncMock(return_value=_sample_group())
    monkeypatch.setattr(user_groups_route.Principal, "paginated_by_query", paginated)
    monkeypatch.setattr(user_groups_route.Principal, "one_by_id", load_group)
    session = _session_with_results()
    _authenticate(groups_app, kind, session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(groups_app), base_url="http://server"
    ) as client:
        response = await client.get(path)

    assert response.status_code == 403
    assert response.json().get("code") == 403
    paginated.assert_not_awaited()
    load_group.assert_not_awaited()
    session.exec.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["admin_all", "admin_org", "org_owner"])
async def test_list_groups_allows_platform_admin_and_org_owner(
    groups_app: FastAPI, kind: str, monkeypatch
):
    """Platform admins and Org owners can enumerate groups for ACL and member pickers."""
    group = _sample_group()
    page = PaginatedList(
        items=[group],
        pagination=Pagination(page=1, perPage=10, total=1, totalPage=1),
    )
    monkeypatch.setattr(
        user_groups_route.Principal,
        "paginated_by_query",
        AsyncMock(return_value=page),
    )
    session = _session_with_results([(group.id, 2)])
    _authenticate(groups_app, kind, session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(groups_app), base_url="http://server"
    ) as client:
        response = await client.get("/v2/groups")

    assert response.status_code == 200
    body = response.json()
    assert len(body["items"]) == 1
    assert body["items"][0]["id"] == group.id
    assert body["items"][0]["name"] == group.name
    assert body["items"][0]["member_count"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["admin_all", "admin_org", "org_owner"])
async def test_get_group_allows_platform_admin_and_org_owner(
    groups_app: FastAPI, kind: str, monkeypatch
):
    """Platform admins and Org owners can fetch individual group metadata."""
    group = _sample_group()
    monkeypatch.setattr(
        user_groups_route.Principal, "one_by_id", AsyncMock(return_value=group)
    )
    session = _session_with_results([(group.id, 2)])
    _authenticate(groups_app, kind, session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(groups_app), base_url="http://server"
    ) as client:
        response = await client.get(f"/v2/groups/{GROUP_ID}")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == group.id
    assert body["name"] == group.name
    assert body["member_count"] == 2
