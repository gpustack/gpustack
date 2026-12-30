"""LoRA child routes belong to the Org of the deployment that creates them.

Route names are unique within their owning Org, so a LoRA child route is
created in, listed under and checked for name collisions against the base
model's Org, exactly as the base model's own route is.
"""

from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import update
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401  (registers every table)
from gpustack.api.exceptions import BadRequestException
from gpustack.api.tenant import (
    TenantContext,
    assert_resource_visible,
    tenant_list_conditions,
)
from gpustack.schemas.links import ModelRoutePrincipalLink
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    ModelRouteTarget,
    TargetStateEnum,
)
from gpustack.schemas.models import (
    LoraListEntry,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    SourceEnum,
)
from gpustack.schemas.principals import (
    Principal,
    PrincipalType,
    platform_principal_id,
)
from gpustack.server.cache import get_cache_by_key_sync, set_cache_by_key_sync
from gpustack.server.lora_model_routes import (
    cleanup_orphan_lora_routes,
    create_lora_model_routes,
)
from gpustack.server.services import ModelRouteService

PLATFORM_ID = platform_principal_id()
ORG_A_ID = PLATFORM_ID + 1
ORG_B_ID = PLATFORM_ID + 2
ORG_ADMIN_ID = PLATFORM_ID + 3
LORA_ROUTE_NAME = "qwen3:adapter1"


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add_all(
            [
                Principal(id=PLATFORM_ID, name="default", kind=PrincipalType.ORG),
                Principal(id=ORG_A_ID, name="org-a", kind=PrincipalType.ORG),
                Principal(id=ORG_B_ID, name="org-b", kind=PrincipalType.ORG),
            ]
        )
        await s.commit()
        yield s
    await engine.dispose()


async def _deploy_with_lora(
    session: AsyncSession,
    owner_id: int,
    access_policy: AccessPolicyEnum = AccessPolicyEnum.ALLOWED_PRINCIPALS,
    *,
    adapter_name: str = LORA_ROUTE_NAME,
) -> Model:
    model = await Model.create(
        session,
        source=Model(
            name="qwen3",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="Qwen/Qwen3-0.6B",
            owner_principal_id=owner_id,
            access_policy=access_policy,
            lora_list=[
                LoraListEntry(lora_name=adapter_name, lora_repo_name="org/adapter1")
            ],
        ),
    )
    await create_lora_model_routes(
        session, model, access_policy=access_policy, generic_proxy=False
    )
    await session.commit()
    return model


async def _lora_route(session: AsyncSession, model: Model) -> ModelRoute:
    return (
        await session.exec(
            select(ModelRoute).where(
                ModelRoute.created_model_id == model.id,
                ModelRoute.name == LORA_ROUTE_NAME,
            )
        )
    ).one()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "owner_id, access_policy",
    [
        (PLATFORM_ID, AccessPolicyEnum.AUTHED),
        (ORG_A_ID, AccessPolicyEnum.ALLOWED_PRINCIPALS),
        (ORG_A_ID, AccessPolicyEnum.AUTHED),
    ],
)
async def test_lora_route_is_owned_by_the_model_org(session, owner_id, access_policy):
    model = await _deploy_with_lora(session, owner_id, access_policy)

    route = await _lora_route(session, model)
    assert route.owner_principal_id == owner_id
    assert route.access_policy == access_policy


@pytest.mark.asyncio
async def test_owning_org_manages_its_lora_route(session):
    model = await _deploy_with_lora(session, ORG_A_ID)
    route = await _lora_route(session, model)
    ctx = TenantContext(
        user=Principal(id=ORG_ADMIN_ID, name="alice", kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=ORG_A_ID,
        org_role=None,
    )

    listed = (
        await session.exec(
            select(ModelRoute.name).where(*tenant_list_conditions(ctx, ModelRoute))
        )
    ).all()
    assert LORA_ROUTE_NAME in listed
    assert_resource_visible(ctx, route)
    # Members reach an ALLOWED_PRINCIPALS route through a grant, which
    # ownership alone does not give them.
    grants = (
        await session.exec(
            select(ModelRoutePrincipalLink.principal_id).where(
                ModelRoutePrincipalLink.route_id == route.id
            )
        )
    ).all()
    assert grants == [ORG_A_ID]


@pytest.mark.asyncio
async def test_orgs_deploy_the_same_model_and_lora_names(session):
    model_a = await _deploy_with_lora(session, ORG_A_ID)
    model_b = await _deploy_with_lora(session, ORG_B_ID)

    route_a = await _lora_route(session, model_a)
    route_b = await _lora_route(session, model_b)
    assert route_a.id != route_b.id
    assert route_a.owner_principal_id == ORG_A_ID
    assert route_b.owner_principal_id == ORG_B_ID


@pytest.mark.asyncio
async def test_lora_route_name_taken_in_the_same_org_is_rejected(session):
    await ModelRoute.create(
        session,
        source=ModelRoute(name=LORA_ROUTE_NAME, owner_principal_id=ORG_A_ID),
    )

    with pytest.raises(BadRequestException) as exc_info:
        await _deploy_with_lora(session, ORG_A_ID)
    assert "conflicts with existing" in exc_info.value.message


async def _add_primary(
    session: AsyncSession, model: Model, name: str = "primary:v1"
) -> ModelRoute:
    primary = await ModelRoute.create(
        session,
        ModelRoute(
            name=name,
            created_model_id=model.id,
            owner_principal_id=model.owner_principal_id,
        ),
        auto_commit=False,
    )
    session.add(
        ModelRouteTarget(
            name="primary",
            route_id=primary.id,
            route_name=primary.name,
            model_id=model.id,
        )
    )
    return primary


@pytest.mark.asyncio
@pytest.mark.parametrize("address", [LORA_ROUTE_NAME, "alias", "custom:alias"])
async def test_reconcile_preserves_primary_and_adapter_across_renames(session, address):
    from gpustack.server.server import Server

    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    target = await ModelRouteTarget.one_by_field(session, "route_id", child.id)
    child.name = target.route_name = address
    child.description = "operator description"
    child.meta = {**child.meta, "lb_mode": "weighted"}
    child_id, target_id = child.id, target.id
    primary = await _add_primary(session, model)
    model.name = "new:v2"
    model.lora_list = [
        LoraListEntry(lora_name="new:v2:adapter1", lora_repo_name="org/adapter1")
    ]
    await session.commit()

    server = Server.__new__(Server)
    await server._reconcile_lora_model_routes(session)
    await server._reconcile_lora_model_routes(session)
    expected = "new:v2:adapter1" if address == LORA_ROUTE_NAME else address
    routes = await ModelRoute.all_by_fields(session)
    assert {r.id: r.name for r in routes} == {
        primary.id: "primary:v1",
        child_id: expected,
    }
    child = await ModelRoute.one_by_id(session, child_id)
    target = await ModelRouteTarget.one_by_id(session, target_id)
    assert child.description == "operator description"
    assert child.meta["lb_mode"] == "weighted"
    assert child.meta["lora_name"] == target.overridden_model_name == "new:v2:adapter1"
    assert target.route_name == child.name


@pytest.mark.asyncio
async def test_rename_preserves_short_adapter_metadata(session):
    model = await _deploy_with_lora(session, ORG_A_ID, adapter_name="adapter1")
    child = await _lora_route(session, model)
    model.name = "new:v2"
    await session.commit()
    assert await cleanup_orphan_lora_routes(session, model)
    await session.commit()
    assert child.name == "new:v2:adapter1"
    assert child.meta["lora_name"] == "adapter1"
    assert child.description == "LoRA adapter 'adapter1' for base model new:v2"


@pytest.mark.asyncio
async def test_case_insensitive_lookup_allows_renaming_the_same_route(
    session, monkeypatch
):
    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    model.name = "QWEN3"
    model.lora_list = [LoraListEntry(lora_name="QWEN3:adapter1")]
    await session.commit()

    # A case-insensitive collation matches the old spelling of this address.
    lookup = AsyncMock(return_value=child)
    monkeypatch.setattr(ModelRoute, "one_by_fields", lookup)
    assert await cleanup_orphan_lora_routes(session, model)
    await session.commit()
    lookup.assert_awaited_once_with(
        session, {"name": "QWEN3:adapter1", "owner_principal_id": ORG_A_ID}
    )
    assert child.name == "QWEN3:adapter1"


@pytest.mark.asyncio
@pytest.mark.parametrize("conflicting_org", [ORG_A_ID, ORG_B_ID])
async def test_startup_isolates_an_adapter_name_conflict(session, conflicting_org):
    from gpustack.server.server import Server

    for owner in (ORG_A_ID, ORG_B_ID):
        model = await _deploy_with_lora(session, owner)
        if owner == conflicting_org:
            taken = await _add_primary(session, model, name="new:adapter1")
        else:
            await _add_primary(session, model)
        model.name = "new"
        # Creating the extra adapter and renaming the retained one must be
        # atomic for each deployment, regardless of reconciliation order.
        model.lora_list = [
            LoraListEntry(lora_name="new:adapter1"),
            LoraListEntry(lora_name="new:extra"),
        ]
    await session.commit()

    await Server.__new__(Server)._reconcile_lora_model_routes(session)

    for owner in (ORG_A_ID, ORG_B_ID):
        routes = await ModelRoute.all_by_fields(session, {"owner_principal_id": owner})
        by_name = {r.name: r.id for r in routes}
        if owner == conflicting_org:
            assert set(by_name) == {LORA_ROUTE_NAME, "new:adapter1"}
            assert by_name["new:adapter1"] == taken.id
        else:
            assert set(by_name) == {"primary:v1", "new:adapter1", "new:extra"}


@pytest.mark.asyncio
async def test_startup_does_not_publish_adapters_for_an_unrouted_model(session):
    from gpustack.server.server import Server

    session.add(
        Model(
            name="private",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/base",
            owner_principal_id=PLATFORM_ID,
            lora_list=[LoraListEntry(lora_name="private:sql")],
        )
    )
    await session.commit()
    await Server.__new__(Server)._reconcile_lora_model_routes(session)
    assert await ModelRoute.all_by_fields(session) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("rename", [False, True])
async def test_cleanup_respects_the_mounted_adapter_behind_an_alias(session, rename):
    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    target = await ModelRouteTarget.one_by_field(session, "route_id", child.id)
    child.name = target.route_name = "alias"
    instance = ModelInstance(
        name="instance",
        model_id=model.id,
        model_name=model.name,
        source=model.source,
        huggingface_repo_id=model.huggingface_repo_id,
        state=ModelInstanceStateEnum.RUNNING,
        mounted_loras=model.lora_list,
    )
    if rename:
        model.name = "new"
        model.lora_list = [LoraListEntry(lora_name="new:adapter1")]
    else:
        model.lora_list = []
    session.add(instance)
    await session.commit()

    await create_lora_model_routes(
        session, model, access_policy=model.access_policy, generic_proxy=False
    )
    assert not await cleanup_orphan_lora_routes(session, model)
    assert target.overridden_model_name == LORA_ROUTE_NAME
    instance.state = ModelInstanceStateEnum.ERROR
    await session.commit()
    assert await cleanup_orphan_lora_routes(session, model)
    await session.commit()
    if rename:
        assert target.overridden_model_name == "new:adapter1"
        assert child.name == target.route_name == "alias"
        assert len(await ModelRoute.all_by_fields(session)) == 1
    else:
        assert await ModelRoute.all_by_fields(session) == []


async def _share_route(session: AsyncSession, child: ModelRoute) -> ModelRouteTarget:
    other = await Model.create(
        session,
        Model(
            name="other",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/other",
            owner_principal_id=child.owner_principal_id,
        ),
    )
    return await ModelRouteTarget.create(
        session,
        ModelRouteTarget(
            name="other",
            route_name=child.name,
            route_id=child.id,
            model_id=other.id,
        ),
    )


@pytest.mark.asyncio
async def test_cleanup_keeps_an_adapter_route_serving_other_targets(session):
    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    other = await _share_route(session, child)
    model.lora_list = []
    await session.commit()

    assert not await cleanup_orphan_lora_routes(session, model)
    assert await ModelRoute.one_by_id(session, child.id)
    assert await ModelRouteTarget.one_by_id(session, other.id)


@pytest.mark.asyncio
async def test_renamed_lora_evicts_lookups_cached_during_the_write(session):
    model = await _deploy_with_lora(session, ORG_A_ID)
    target = await ModelRouteTarget.one_by_field(session, "model_id", model.id)
    target.state = TargetStateEnum.ACTIVE
    model.name = "new"
    new_name = "new:adapter1"
    model.lora_list = [LoraListEntry(lora_name=new_name, lora_repo_name="org/adapter1")]
    assert await cleanup_orphan_lora_routes(session, model)
    # Releasing a savepoint leaves the outer write invisible to other sessions.
    async with session.begin_nested():
        await session.exec(select(ModelRoute.id))
    # Readers can still see the old committed state until the rename commits.
    lookups = [
        (method, prefix + name)
        for method in (
            ModelRouteService.resolve_route_targets,
            ModelRouteService.get_model_auth_info_by_name,
            ModelRouteService.get_by_name,
        )
        for prefix in ("", "org-a/")
        for name in (LORA_ROUTE_NAME, new_name)
    ]
    for method, name in lookups:
        assert set_cache_by_key_sync(method, name, value="stale")
        assert get_cache_by_key_sync(method, name) == "stale"
    await session.commit()

    for method, name in lookups:
        assert get_cache_by_key_sync(method, name) is None
    child = await ModelRoute.one_by_field(session, "name", new_name)
    assert child.description == "LoRA adapter 'new:adapter1' for base model new"
    service = ModelRouteService(session)
    try:
        assert await service.resolve_route_targets(f"org-a/{LORA_ROUTE_NAME}") == []
        (resolved,) = await service.resolve_route_targets(f"org-a/{new_name}")
        assert resolved.model_id == model.id
        assert resolved.overridden_model_name == new_name
    finally:
        await service.evict_route_caches(child, LORA_ROUTE_NAME)


@pytest.mark.asyncio
async def test_platform_owned_adapter_is_not_republished_in_the_deployment_org(session):
    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    # A shared adapter can remain in the platform Org while the deployment
    # belongs to another Org. Only its owner may change that route.
    child_id = child.id
    await session.exec(
        update(ModelRoute)
        .where(ModelRoute.id == child_id)
        .values(owner_principal_id=PLATFORM_ID)
    )
    await _share_route(session, child)
    model.name = "new"
    model.lora_list = [LoraListEntry(lora_name="new:adapter1")]
    await session.commit()

    await create_lora_model_routes(
        session, model, access_policy=AccessPolicyEnum.AUTHED, generic_proxy=False
    )
    await session.commit()
    (route,) = await ModelRoute.all_by_fields(session)
    assert (route.id, route.name, route.owner_principal_id) == (
        child_id,
        LORA_ROUTE_NAME,
        PLATFORM_ID,
    )
    assert route.access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
    target = await ModelRouteTarget.one_by_field(session, "model_id", model.id)
    assert target.overridden_model_name == LORA_ROUTE_NAME
