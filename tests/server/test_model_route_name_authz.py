"""Inference authorization resolves a model name to the route it is routed to.

The gateway dispatches on ``effective_route_name``: ``<org>/<route>`` reaches
that Org's route, and any other name, including one whose prefix is no Org,
reaches the platform Org's route of that literal name. ``/token-auth`` must
take the access policy and the caller's grants from that same route, never
from a same-named route of another Org.
"""

from types import SimpleNamespace
from typing import Optional

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.datastructures import Headers

import gpustack.schemas  # noqa: F401  (registers every table)
from gpustack.api.auth import GATEWAY_ROUTE_NAME_HEADER
from gpustack.api.exceptions import ForbiddenException, UnauthorizedException
from gpustack.routes import token as token_route
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.links import ModelRoutePrincipalLink
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    ModelRouteTarget,
)
from gpustack.schemas.models import Model, SourceEnum
from gpustack.schemas.principals import (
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
from gpustack.server.services import ModelRouteService, UserService

PLATFORM = platform_principal_id()
ORG_B = 50
ORG_B_MEMBER = 100
PLATFORM_GRANTEE = 101
VENDOR_ORG = 60


@pytest_asyncio.fixture
async def session():
    await cache.clear()
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
        # ``MyModel`` maps the view as a table; replace it with the real views.
        await conn.execute(text("DROP TABLE IF EXISTS non_admin_user_models"))
        await conn.execute(text(principal_users_after_create_view_stmt()))
        await conn.execute(text(model_user_after_create_view_stmt("sqlite")))
    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add(Principal(id=PLATFORM, name="default", kind=PrincipalType.ORG))
        s.add(Principal(id=ORG_B, name="orgb", kind=PrincipalType.ORG))
        s.add(Principal(id=ORG_B_MEMBER, name="mallory", kind=PrincipalType.USER))
        s.add(Principal(id=PLATFORM_GRANTEE, name="alice", kind=PrincipalType.USER))
        await s.commit()
        s.add(
            PrincipalMembership(
                parent_principal_id=ORG_B,
                member_principal_id=ORG_B_MEMBER,
                role=OrgRole.MEMBER,
            )
        )
        s.add(
            Cluster(
                id=1,
                name="c",
                provider=ClusterProvider.Docker,
                owner_principal_id=PLATFORM,
                registration_token="cluster-token",
            )
        )
        await s.commit()
        yield s
    await engine.dispose()
    await cache.clear()


async def _add_route(
    s: AsyncSession,
    route_id: int,
    name: str,
    owner: int,
    policy: AccessPolicyEnum,
    grants=(),
) -> None:
    s.add(
        Model(
            id=route_id,
            name=f"backend-{route_id}",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="o/r",
            owner_principal_id=owner,
            cluster_id=1,
        )
    )
    s.add(
        ModelRoute(
            id=route_id, name=name, owner_principal_id=owner, access_policy=policy
        )
    )
    await s.commit()
    s.add(
        ModelRouteTarget(
            name=f"t{route_id}",
            route_name=name,
            route_id=route_id,
            model_id=route_id,
            weight=100,
        )
    )
    for principal_id in grants:
        s.add(ModelRoutePrincipalLink(route_id=route_id, principal_id=principal_id))
    await s.commit()


@pytest_asyncio.fixture
async def same_named_private_routes(session):
    """Platform ``foo`` granted to one user, and Org B's own ``foo`` granted
    to Org B, as a new Org route is by default."""
    await _add_route(
        session,
        1,
        "foo",
        PLATFORM,
        AccessPolicyEnum.ALLOWED_PRINCIPALS,
        grants=[PLATFORM_GRANTEE],
    )
    await _add_route(
        session, 2, "foo", ORG_B, AccessPolicyEnum.ALLOWED_PRINCIPALS, grants=[ORG_B]
    )
    return session


@pytest_asyncio.fixture
async def org_public_shadows_platform_route(session):
    """Org B's PUBLIC ``bar`` is stored before the platform's restricted
    ``bar``, plus an unrelated platform PUBLIC route."""
    await _add_route(session, 10, "bar", ORG_B, AccessPolicyEnum.PUBLIC)
    await _add_route(
        session,
        11,
        "bar",
        PLATFORM,
        AccessPolicyEnum.ALLOWED_PRINCIPALS,
        grants=[PLATFORM_GRANTEE],
    )
    await _add_route(session, 12, "open", PLATFORM, AccessPolicyEnum.PUBLIC)
    return session


@pytest.fixture
def caller(monkeypatch):
    """Stand in for caller authentication only; authorization runs for real."""
    state = {"user": None}

    async def _resolve_caller(request, session):
        user = state["user"]
        if user is None:
            return None, None, "none", False
        return user, None, f"gpustack-{user.id}", True

    async def _no_priority(*args, **kwargs):
        return None

    async def _allow_scope(request, user):
        return None

    monkeypatch.setattr(token_route, "_resolve_caller", _resolve_caller)
    monkeypatch.setattr(token_route, "gateway_token_auth", lambda request: None)
    monkeypatch.setattr(token_route, "inference_scope", _allow_scope)
    monkeypatch.setattr(token_route, "_caller_priority", _no_priority)
    return state


async def _token_auth(session, caller, user_id: Optional[int], model: str):
    caller["user"] = (
        await UserService(session).get_by_id(user_id) if user_id is not None else None
    )
    request = SimpleNamespace(
        state=SimpleNamespace(),
        headers=Headers({"x-higress-llm-model": model}),
        cookies={},
        app=SimpleNamespace(state=SimpleNamespace(jwt_manager=JWTManager("k"))),
    )
    return await token_route.server_auth(request, session)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_id, model, allowed",
    [
        # The bare name reaches the platform route, which Org B was not granted.
        (ORG_B_MEMBER, "foo", False),
        (ORG_B_MEMBER, "orgb/foo", True),
        (PLATFORM_GRANTEE, "foo", True),
        (PLATFORM_GRANTEE, "orgb/foo", False),
    ],
)
async def test_grants_follow_the_route_the_name_addresses(
    same_named_private_routes, caller, user_id, model, allowed
):
    session = same_named_private_routes
    if allowed:
        response = await _token_auth(session, caller, user_id, model)
        assert response.status_code == 200
    else:
        with pytest.raises(ForbiddenException):
            await _token_auth(session, caller, user_id, model)


@pytest.mark.asyncio
async def test_accessible_names_are_effective_names_only(same_named_private_routes):
    users = UserService(same_named_private_routes)
    assert await users.get_user_accessible_model_names(ORG_B_MEMBER) == {"orgb/foo"}
    assert await users.get_user_accessible_model_names(PLATFORM_GRANTEE) == {"foo"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, served",
    [
        # Org B's PUBLIC policy must not open the platform's restricted route.
        ("bar", False),
        ("orgb/bar", True),
        ("open", True),
    ],
)
async def test_anonymous_access_follows_the_addressed_routes_policy(
    org_public_shadows_platform_route, caller, model, served
):
    session = org_public_shadows_platform_route
    if served:
        response = await _token_auth(session, caller, None, model)
        assert response.status_code == 200
        assert response.headers["X-Mse-Consumer"] == "none"
    else:
        with pytest.raises(UnauthorizedException):
            await _token_auth(session, caller, None, model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "routes, name, expected_policy",
    [
        # An unprefixed name never resolves to another Org's route.
        ([(2, "foo", ORG_B)], "foo", None),
        ([(1, "foo", PLATFORM), (2, "foo", ORG_B)], "foo", AccessPolicyEnum.AUTHED),
        (
            [(1, "foo", PLATFORM), (2, "foo", ORG_B)],
            "orgb/foo",
            AccessPolicyEnum.PUBLIC,
        ),
        ([(1, "foo", PLATFORM)], "orgb/foo", None),
        ([(1, "foo", PLATFORM)], "nonexistent/foo", None),
        ([(2, "foo", ORG_B)], "orgb/", None),
    ],
)
async def test_auth_info_resolves_within_the_addressed_org(
    session, routes, name, expected_policy
):
    for route_id, route_name, owner in routes:
        policy = AccessPolicyEnum.PUBLIC if owner == ORG_B else AccessPolicyEnum.AUTHED
        await _add_route(session, route_id, route_name, owner, policy)

    info = await ModelRouteService(session).get_model_auth_info_by_name(name)

    assert (info[0] if info else None) == expected_policy


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "routes, expected_route_id",
    [
        # A platform route whose own name contains ``/`` is addressed by that
        # literal name while no Org owns the prefix.
        ([(20, "vendor/model", PLATFORM)], 20),
        # Once an Org owns the prefix, the name addresses that Org's route,
        # whichever Org holds a route literally named ``vendor/model``.
        ([(21, "model", VENDOR_ORG), (22, "vendor/model", PLATFORM)], 21),
        ([(21, "model", VENDOR_ORG), (22, "vendor/model", ORG_B)], 21),
        # A literal ``vendor/model`` outside the platform Org is never
        # addressed by that name.
        ([(23, "vendor/model", ORG_B)], None),
    ],
)
async def test_slash_names_resolve_to_the_routed_route(
    session, routes, expected_route_id
):
    if any(owner == VENDOR_ORG for _, _, owner in routes):
        session.add(Principal(id=VENDOR_ORG, name="vendor", kind=PrincipalType.ORG))
        await session.commit()
    for route_id, route_name, owner in routes:
        policy = (
            AccessPolicyEnum.PUBLIC
            if route_id == expected_route_id
            else AccessPolicyEnum.AUTHED
        )
        await _add_route(session, route_id, route_name, owner, policy)
    service = ModelRouteService(session)

    route = await service.get_by_name("vendor/model")
    info = await service.get_model_auth_info_by_name("vendor/model")
    targets = await service.resolve_route_targets("vendor/model")

    assert (route.id if route else None) == expected_route_id
    # Each route's only target serves the model sharing the route's id.
    assert [t.model_id for t in targets] == (
        [expected_route_id] if expected_route_id else []
    )
    assert (info[0] if info else None) == (
        AccessPolicyEnum.PUBLIC if expected_route_id else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_id, allowed", [(PLATFORM_GRANTEE, True), (ORG_B_MEMBER, False)]
)
async def test_slash_named_platform_route_authorizes_its_grantees(
    session, caller, user_id, allowed
):
    await _add_route(
        session,
        30,
        "vendor/model",
        PLATFORM,
        AccessPolicyEnum.ALLOWED_PRINCIPALS,
        grants=[PLATFORM_GRANTEE],
    )
    if allowed:
        response = await _token_auth(session, caller, user_id, "vendor/model")
        assert response.status_code == 200
    else:
        with pytest.raises(ForbiddenException):
            await _token_auth(session, caller, user_id, "vendor/model")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_id, route_id, allowed",
    [
        # Route 1 is platform-owned "foo" (granted to PLATFORM_GRANTEE);
        # Route 2 is Org B's "foo" (effective name "orgb/foo", granted to ORG_B).
        (ORG_B_MEMBER, 1, False),
        (ORG_B_MEMBER, 2, True),
        (PLATFORM_GRANTEE, 1, True),
        (PLATFORM_GRANTEE, 2, False),
    ],
)
async def test_route_name_header_authorizes_by_route_id_across_orgs(
    same_named_private_routes, caller, user_id, route_id, allowed
):
    session = same_named_private_routes
    caller["user"] = await UserService(session).get_by_id(user_id)
    request = SimpleNamespace(
        state=SimpleNamespace(),
        headers=Headers(
            {
                GATEWAY_ROUTE_NAME_HEADER: (
                    f"gpustack-system/ai-route-route-{route_id}.internal"
                )
            }
        ),
        cookies={},
        app=SimpleNamespace(state=SimpleNamespace(jwt_manager=JWTManager("k" * 32))),
    )
    if allowed:
        response = await token_route.server_auth(request, session)
        assert response.status_code == 200
    else:
        with pytest.raises(ForbiddenException):
            await token_route.server_auth(request, session)


@pytest.mark.asyncio
async def test_get_model_auth_info_by_id_resolves_policy_and_effective_name(session):
    await _add_route(session, 10, "foo", PLATFORM, AccessPolicyEnum.AUTHED)
    await _add_route(session, 11, "foo", ORG_B, AccessPolicyEnum.PUBLIC)
    # Route without targets returns None, matching get_model_auth_info_by_name.
    session.add(
        ModelRoute(
            id=12,
            name="empty",
            owner_principal_id=PLATFORM,
            access_policy=AccessPolicyEnum.PUBLIC,
        )
    )
    await session.commit()

    service = ModelRouteService(session)
    assert await service.get_model_auth_info_by_id(10) == (
        AccessPolicyEnum.AUTHED,
        "foo",
    )
    assert await service.get_model_auth_info_by_id(11) == (
        AccessPolicyEnum.PUBLIC,
        "orgb/foo",
    )
    assert await service.get_model_auth_info_by_id(12) is None
    assert await service.get_model_auth_info_by_id(999) is None
