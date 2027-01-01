"""API keys stay bound to their owning principal across model listing and inference.

An API key's ``owner_principal_id`` pins the tenant context it acts as: an
Org-scoped key sees and may invoke only routes visible to that Org, a
Personal-scoped key sees and may invoke only Personal (USER/GROUP) and
PUBLIC/AUTHED routes, and an admin All-mode key (``owner_principal_id=None``)
retains cross-Org access. ``GET /v1/models``, ``POST /v1/chat/completions``,
and ``/token-auth`` must agree on the exact set of routes admitted for a key.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Optional

import pytest
import pytest_asyncio
from fastapi import APIRouter, Depends, FastAPI, Request
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.datastructures import Headers

import gpustack.schemas  # noqa: F401  (registers every table)
from gpustack.api.auth import get_current_user, inference_scope
from gpustack.api.exceptions import ForbiddenException, register_handlers
from gpustack.api.tenant import get_tenant_context, resolve_tenant_context
from gpustack.routes import openai as openai_route
from gpustack.routes import token as token_route
from gpustack.schemas.api_keys import ApiKey, PermissionScope
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.links import ModelRoutePrincipalLink
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    ModelRouteTarget,
    TargetStateEnum,
)
from gpustack.schemas.models import Model, SourceEnum
from gpustack.schemas.principals import (
    AUTHENTICATED_PRINCIPAL_NAME,
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
    platform_principal_id,
)
from gpustack.schemas.stmt import (
    model_user_after_create_view_stmt,
    principal_users_after_create_view_stmt,
)
from gpustack.security import JWTManager
from gpustack.server.cache import cache
from gpustack.server.db import get_session
from gpustack.server.services import UserService, delete_accessible_model_cache

PLATFORM = platform_principal_id()
AUTHENTICATED_GROUP = 30
ORG_A = 40
ORG_B = 50
ORG_C = 55
GROUP_G = 60
ALICE = 100
ADMIN = 101

ALL_ROUTE_NAMES = (
    "pub-global",
    "authed-global",
    "org-a/priv",
    "org-b/priv",
    "org-b/shared-to-a",
    "direct-user",
    "via-group",
    "org-a/admin-only",
    "admin-personal",
)


async def _add_route(
    session: AsyncSession,
    route_id: int,
    name: str,
    owner: int,
    policy: AccessPolicyEnum,
    grants=(),
) -> None:
    session.add(
        Model(
            id=route_id,
            name=f"backend-{route_id}",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            owner_principal_id=owner,
            cluster_id=1,
        )
    )
    session.add(
        ModelRoute(
            id=route_id,
            name=name,
            owner_principal_id=owner,
            access_policy=policy,
            ready_targets=1,
            targets=1,
        )
    )
    await session.commit()
    session.add(
        ModelRouteTarget(
            name=f"t{route_id}",
            route_name=name,
            route_id=route_id,
            model_id=route_id,
            weight=100,
            state=TargetStateEnum.UNAVAILABLE,
        )
    )
    for principal_id in grants:
        session.add(
            ModelRoutePrincipalLink(route_id=route_id, principal_id=principal_id)
        )
    await session.commit()


@pytest_asyncio.fixture
async def multi_org_session():
    await cache.clear()
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
        await conn.execute(text("DROP TABLE IF EXISTS non_admin_user_models"))
        await conn.execute(text(principal_users_after_create_view_stmt()))
        await conn.execute(text(model_user_after_create_view_stmt("sqlite")))

    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add(Principal(id=PLATFORM, name="default", kind=PrincipalType.ORG))
        session.add(
            Principal(
                id=AUTHENTICATED_GROUP,
                name=AUTHENTICATED_PRINCIPAL_NAME,
                kind=PrincipalType.GROUP,
            )
        )
        session.add(Principal(id=ORG_A, name="org-a", kind=PrincipalType.ORG))
        session.add(Principal(id=ORG_B, name="org-b", kind=PrincipalType.ORG))
        session.add(Principal(id=GROUP_G, name="group-g", kind=PrincipalType.GROUP))
        session.add(
            Principal(id=ALICE, name="alice", kind=PrincipalType.USER, is_admin=False)
        )
        session.add(
            Principal(id=ADMIN, name="admin", kind=PrincipalType.USER, is_admin=True)
        )
        await session.commit()

        session.add(
            PrincipalMembership(
                parent_principal_id=ORG_A,
                member_principal_id=ALICE,
                role=OrgRole.OWNER,
            )
        )
        session.add(
            PrincipalMembership(
                parent_principal_id=ORG_B,
                member_principal_id=ALICE,
                role=OrgRole.MEMBER,
            )
        )
        session.add(
            PrincipalMembership(
                parent_principal_id=GROUP_G,
                member_principal_id=ALICE,
                role=OrgRole.MEMBER,
            )
        )
        session.add(
            Cluster(
                id=1,
                name="c",
                provider=ClusterProvider.Docker,
                owner_principal_id=PLATFORM,
                registration_token="cluster-token",
            )
        )
        await session.commit()

        await _add_route(session, 1, "pub-global", PLATFORM, AccessPolicyEnum.PUBLIC)
        await _add_route(session, 2, "authed-global", PLATFORM, AccessPolicyEnum.AUTHED)
        await _add_route(
            session,
            3,
            "priv",
            ORG_A,
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            grants=[ORG_A],
        )
        await _add_route(
            session,
            4,
            "priv",
            ORG_B,
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            grants=[ORG_B],
        )
        await _add_route(
            session,
            5,
            "shared-to-a",
            ORG_B,
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            grants=[ORG_A, ORG_B],
        )
        await _add_route(
            session,
            6,
            "direct-user",
            PLATFORM,
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            grants=[ALICE],
        )
        await _add_route(
            session,
            7,
            "via-group",
            PLATFORM,
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            grants=[GROUP_G],
        )
        await _add_route(
            session,
            8,
            "admin-only",
            ORG_A,
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            grants=[],
        )
        await _add_route(
            session,
            9,
            "admin-personal",
            PLATFORM,
            AccessPolicyEnum.ALLOWED_PRINCIPALS,
            grants=[ADMIN],
        )
        yield session

    await engine.dispose()
    await cache.clear()


def _make_api_key(
    user_id: int,
    owner_principal_id: Optional[int],
    allowed_model_names=None,
) -> ApiKey:
    return ApiKey(
        id=1,
        name="k",
        access_key="ak",
        hashed_secret_key="hash",
        user_id=user_id,
        owner_principal_id=owner_principal_id,
        allowed_model_names=allowed_model_names,
        scope=[PermissionScope.INFERENCE],
    )


async def _token_auth_admits(
    monkeypatch,
    session: AsyncSession,
    user: Principal,
    api_key: Optional[ApiKey],
    model_name: str,
) -> bool:
    async def _resolve_caller(request, _session):
        request.state.api_key = api_key
        return user, api_key, f"gpustack-{user.id}", True

    async def _allow_scope(request, _user):
        return None

    async def _no_priority(*args, **kwargs):
        return None

    monkeypatch.setattr(token_route, "_resolve_caller", _resolve_caller)
    monkeypatch.setattr(token_route, "gateway_token_auth", lambda request: None)
    monkeypatch.setattr(token_route, "inference_scope", _allow_scope)
    monkeypatch.setattr(token_route, "_caller_priority", _no_priority)

    request = SimpleNamespace(
        state=SimpleNamespace(),
        headers=Headers({"x-higress-llm-model": model_name}),
        cookies={},
        app=SimpleNamespace(state=SimpleNamespace(jwt_manager=JWTManager("k" * 32))),
    )
    try:
        response = await token_route.server_auth(request, session)
    except ForbiddenException:
        return False
    return response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_id, owner_principal_id, allowed_model_names, expected",
    [
        # Non-admin Org-A key: sees PUBLIC/AUTHED and Org-A grants only.
        (
            ALICE,
            ORG_A,
            None,
            {"pub-global", "authed-global", "org-a/priv", "org-b/shared-to-a"},
        ),
        # Non-admin Org-B key: sees PUBLIC/AUTHED and Org-B grants only.
        (
            ALICE,
            ORG_B,
            None,
            {"pub-global", "authed-global", "org-b/priv", "org-b/shared-to-a"},
        ),
        # Non-admin Personal key: sees PUBLIC/AUTHED plus USER and GROUP grants.
        (
            ALICE,
            ALICE,
            None,
            {"pub-global", "authed-global", "direct-user", "via-group"},
        ),
        # Explicit allowed_model_names still cannot cross the key's Org boundary.
        (
            ALICE,
            ORG_A,
            ["org-a/priv", "org-b/priv", "direct-user"],
            {"org-a/priv"},
        ),
        # Admin Org-A key: matches admin act-as visibility (PUBLIC/AUTHED,
        # Org-A owned routes, and routes granted to Org-A).
        (
            ADMIN,
            ORG_A,
            None,
            {
                "pub-global",
                "authed-global",
                "org-a/priv",
                "org-b/shared-to-a",
                "org-a/admin-only",
            },
        ),
        # Admin Personal key: restricted to PUBLIC/AUTHED and ADMIN grants.
        (
            ADMIN,
            ADMIN,
            None,
            {"pub-global", "authed-global", "admin-personal"},
        ),
        # Admin All-mode key (owner_principal_id=None): sees every route.
        (
            ADMIN,
            None,
            None,
            set(ALL_ROUTE_NAMES),
        ),
    ],
)
async def test_list_models_and_inference_admission_agree_for_every_api_key(
    monkeypatch,
    multi_org_session,
    user_id,
    owner_principal_id,
    allowed_model_names,
    expected,
):
    session = multi_org_session
    user = await UserService(session).get_by_id(user_id)
    api_key = _make_api_key(user_id, owner_principal_id, allowed_model_names)

    @asynccontextmanager
    async def _use_test_session():
        yield session

    monkeypatch.setattr(openai_route, "async_session", _use_test_session)

    async def current_user(request: Request):
        request.state.api_key = api_key
        return user

    async def tenant_ctx(request: Request):
        request.state.api_key = api_key
        return await resolve_tenant_context(
            request,
            user,
            x_organization_id=request.headers.get("x-organization-id"),
            session=session,
        )

    app = FastAPI()
    register_handlers(app)
    router = APIRouter(dependencies=[Depends(inference_scope)])
    router.include_router(openai_route.get_api_router(), prefix="/v1")
    app.include_router(router)
    app.dependency_overrides[get_current_user] = current_user
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = tenant_ctx

    conflicting_org = ORG_A if owner_principal_id == ORG_B else ORG_B
    headers = (
        {"X-Organization-Id": str(conflicting_org)}
        if owner_principal_id is not None
        else {}
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Send a conflicting X-Organization-Id header for scoped keys to verify
        # API key pinning overrides the header.
        list_resp = await client.get("/v1/models", headers=headers)
        assert list_resp.status_code == 200
        listed_ids = {m["id"] for m in list_resp.json()["data"]}
        assert listed_ids == expected

        chat_admitted = set()
        for name in ALL_ROUTE_NAMES:
            resp = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": name, "messages": [{"role": "user", "content": "hi"}]},
            )
            # Targets are UNAVAILABLE: admitted requests reach dispatch (503),
            # while denied requests are rejected before dispatch (404).
            if resp.status_code == 503:
                chat_admitted.add(name)
            else:
                assert resp.status_code == 404, (name, resp.status_code, resp.text)
        assert chat_admitted == expected

    service = UserService(session)
    service_admitted = {
        name
        for name in ALL_ROUTE_NAMES
        if await service.model_allowed_for_user(name, user.id, api_key)
    }
    assert service_admitted == expected

    # /token-auth skips model_allowed_for_user on PUBLIC routes (open to all).
    token_checked = set(ALL_ROUTE_NAMES) - {"pub-global"}
    token_admitted = {
        name
        for name in token_checked
        if await _token_auth_admits(monkeypatch, session, user, api_key, name)
    }
    assert token_admitted == expected - {"pub-global"}


@pytest.mark.asyncio
async def test_session_without_api_key_keeps_user_union_access(multi_org_session):
    service = UserService(multi_org_session)
    alice_allowed = {
        name
        for name in ALL_ROUTE_NAMES
        if await service.model_allowed_for_user(name, ALICE, None)
    }
    assert alice_allowed == {
        "pub-global",
        "authed-global",
        "org-a/priv",
        "org-b/priv",
        "org-b/shared-to-a",
        "direct-user",
        "via-group",
    }

    admin_allowed = {
        name
        for name in ALL_ROUTE_NAMES
        if await service.model_allowed_for_user(name, ADMIN, None)
    }
    assert admin_allowed == set(ALL_ROUTE_NAMES)


@pytest.mark.asyncio
async def test_cache_invalidation_clears_all_scoped_views_for_user(multi_org_session):
    session = multi_org_session
    service = UserService(session)
    alice_org_a = _make_api_key(ALICE, ORG_A)
    alice_org_b = _make_api_key(ALICE, ORG_B)
    admin_org_a = _make_api_key(ADMIN, ORG_A)

    # Populate the per-user scope cache across multiple principals.
    assert await service.model_allowed_for_user("org-b/shared-to-a", ALICE, alice_org_a)
    assert await service.model_allowed_for_user("org-b/shared-to-a", ALICE, alice_org_b)
    assert await service.model_allowed_for_user("org-b/shared-to-a", ADMIN, admin_org_a)

    # Soft-delete Org-A's grant on org-b/shared-to-a (route_id=5).
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    link = await ModelRoutePrincipalLink.one_by_fields(
        session, {"route_id": 5, "principal_id": ORG_A}
    )
    assert link is not None
    link.deleted_at = now
    session.add(link)
    await session.commit()

    # Single-key per-user invalidation refreshes every principal scope.
    await delete_accessible_model_cache(ALICE, ADMIN)

    assert not await service.model_allowed_for_user(
        "org-b/shared-to-a", ALICE, alice_org_a
    )
    assert await service.model_allowed_for_user("org-b/shared-to-a", ALICE, alice_org_b)
    assert not await service.model_allowed_for_user(
        "org-b/shared-to-a", ADMIN, admin_org_a
    )

    # UserService.invalidate_cache also drops the cached scope partition.
    alice_user = await service.get_by_id(ALICE)
    link.deleted_at = None
    session.add(link)
    await session.commit()
    await service.invalidate_cache(alice_user)
    assert await service.model_allowed_for_user("org-b/shared-to-a", ALICE, alice_org_a)


async def _add_transitive_org_c(session: AsyncSession) -> None:
    session.add(Principal(id=ORG_C, name="org-c", kind=PrincipalType.ORG))
    await session.commit()
    session.add(
        PrincipalMembership(
            parent_principal_id=ORG_C,
            member_principal_id=GROUP_G,
            role=OrgRole.MEMBER,
        )
    )
    await session.commit()
    await _add_route(
        session,
        10,
        "priv",
        ORG_C,
        AccessPolicyEnum.ALLOWED_PRINCIPALS,
        grants=[ORG_C],
    )


@pytest.mark.asyncio
async def test_transitive_group_to_org_membership_scopes_grants_to_target_org(
    monkeypatch, multi_org_session
):
    session = multi_org_session
    await _add_transitive_org_c(session)

    service = UserService(session)
    alice = await service.get_by_id(ALICE)
    alice_org_c = _make_api_key(ALICE, ORG_C)
    alice_personal = _make_api_key(ALICE, ALICE)
    alice_org_a = _make_api_key(ALICE, ORG_A)

    # An Org route reached via Group->Org membership belongs to that Org's
    # scope, not Personal scope or another Org's scope.
    assert await service.model_allowed_for_user("org-c/priv", ALICE, alice_org_c)
    assert await _token_auth_admits(
        monkeypatch, session, alice, alice_org_c, "org-c/priv"
    )

    assert not await service.model_allowed_for_user("org-c/priv", ALICE, alice_personal)
    assert not await _token_auth_admits(
        monkeypatch, session, alice, alice_personal, "org-c/priv"
    )
    assert await service.model_allowed_for_user("via-group", ALICE, alice_personal)

    assert not await service.model_allowed_for_user("org-c/priv", ALICE, alice_org_a)
    assert not await _token_auth_admits(
        monkeypatch, session, alice, alice_org_a, "org-c/priv"
    )


@pytest.mark.asyncio
async def test_org_key_loses_private_route_access_when_transitive_membership_removed(
    monkeypatch, multi_org_session
):
    session = multi_org_session
    await _add_transitive_org_c(session)

    service = UserService(session)
    alice = await service.get_by_id(ALICE)
    alice_org_c = _make_api_key(ALICE, ORG_C)
    alice_org_a = _make_api_key(ALICE, ORG_A)

    # Warm the cache while Alice still inherits Org-C membership via Group-G.
    assert await service.model_allowed_for_user("org-c/priv", ALICE, alice_org_c)
    assert await _token_auth_admits(
        monkeypatch, session, alice, alice_org_c, "org-c/priv"
    )

    # Removing Alice from Group-G revokes her transitive Org-C membership even
    # while the Org-C API key row still exists.
    membership = await PrincipalMembership.one_by_fields(
        session,
        {"parent_principal_id": GROUP_G, "member_principal_id": ALICE},
    )
    assert membership is not None
    membership.deleted_at = datetime.now(timezone.utc).replace(tzinfo=None)
    session.add(membership)
    await session.commit()
    await delete_accessible_model_cache(ALICE)

    assert not await service.model_allowed_for_user("org-c/priv", ALICE, alice_org_c)
    assert not await _token_auth_admits(
        monkeypatch, session, alice, alice_org_c, "org-c/priv"
    )
    assert await service.model_allowed_for_user("org-a/priv", ALICE, alice_org_a)
