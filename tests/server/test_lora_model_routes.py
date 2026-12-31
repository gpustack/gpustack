"""LoRA child routes belong to the Org of the deployment that creates them.

Route names are unique within their owning Org, so a LoRA child route is
created in, listed under and checked for name collisions against the base
model's Org, exactly as the base model's own route is.
"""

from types import SimpleNamespace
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
    _require_route_name,
    cleanup_orphan_lora_routes,
    lora_route_savepoint,
    create_lora_model_routes,
    is_primary_route,
    reconcile_lora_model_routes,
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


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_name", ["qwen3:a=b", "qwen3:a b", "qwen3:a,b"])
@pytest.mark.asyncio
async def test_an_adapter_name_the_route_schema_cannot_hold_is_refused(
    session, adapter_name
):
    # The route name is '<base>:<lora>'; a name the schema cannot hold used to
    # fail deep in the write and come back as a generic 500.
    with pytest.raises(BadRequestException) as exc_info:
        await _deploy_with_lora(session, ORG_A_ID, adapter_name=adapter_name)

    assert "cannot be used as a model route" in exc_info.value.message


@pytest.mark.asyncio
async def test_an_ordinary_adapter_name_gets_its_route(session):
    model = await _deploy_with_lora(session, ORG_A_ID)

    assert await _lora_route(session, model) is not None


@pytest.mark.asyncio
async def test_adding_an_adapter_the_route_schema_cannot_hold_is_refused(session):
    # An update reaches the same function when the deployment has a route, so
    # the name is judged there rather than on the request.
    model = await _deploy_with_lora(session, ORG_A_ID)
    model.lora_list = [
        *model.lora_list,
        LoraListEntry(lora_name="qwen3:a=b", lora_repo_name="org/adapter2"),
    ]
    await model.save(session)

    # reconcile_lora_model_routes reaches the same function for an added
    # adapter; calling it directly keeps this about the name, not the route
    # the deployment happens to have.
    with pytest.raises(BadRequestException) as exc_info:
        await create_lora_model_routes(
            session, model, access_policy=model.access_policy, generic_proxy=False
        )

    assert "cannot be used as a model route" in exc_info.value.message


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
async def test_a_background_savepoint_skips_a_name_it_cannot_route(session, caplog):
    # A row written before this check existed keeps a name no route can hold.
    # The scan wraps each deployment in a savepoint, so it has to be skipped
    # and logged there instead of aborting every other deployment.
    with caplog.at_level("WARNING"):
        async with lora_route_savepoint(session, 7):
            _require_route_name("qwen3:a=b")

    assert "qwen3:a=b" in caplog.text


@pytest.mark.asyncio
async def test_a_background_savepoint_still_raises_anything_else(session):
    with pytest.raises(ValueError):
        async with lora_route_savepoint(session, 7):
            raise ValueError("a real failure")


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


async def _other_model(session: AsyncSession, owner_id: int) -> Model:
    return await Model.create(
        session,
        Model(
            name="other",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/other",
            owner_principal_id=owner_id,
        ),
    )


async def _share_route(session: AsyncSession, child: ModelRoute) -> ModelRouteTarget:
    other = await _other_model(session, child.owner_principal_id)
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
@pytest.mark.parametrize("shared", [False, True])
async def test_adapter_cleanup_notifies_plugins_for_the_removed_object(
    session, monkeypatch, shared
):
    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    target = await ModelRouteTarget.one_by_field(session, "route_id", child.id)
    if shared:
        await _share_route(session, child)
    model.lora_list = []
    await session.commit()

    plugin = SimpleNamespace(
        name="probe", on_route_write=AsyncMock(), on_target_write=AsyncMock()
    )
    monkeypatch.setattr(
        "gpustack.routes.plugins.registry.route_plugins", lambda: [plugin]
    )
    assert await cleanup_orphan_lora_routes(session, model)
    await session.commit()

    if shared:
        plugin.on_target_write.assert_awaited_once_with(
            "delete", target, None, session, removed=False
        )
        plugin.on_route_write.assert_not_awaited()
    else:
        plugin.on_route_write.assert_awaited_once_with(
            "delete", child, None, session, removed=False
        )
        plugin.on_target_write.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("remaining", ["base", "adapter", "other", "replacement"])
async def test_target_delete_event_preserves_a_live_creator_binding(
    session, monkeypatch, remaining
):
    from gpustack.server import controllers

    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    sibling = ModelRouteTarget(
        name="sibling",
        route_id=child.id,
        route_name=child.name,
        model_id=model.id,
        state=TargetStateEnum.UNAVAILABLE,
    )
    model.lora_list = []
    if remaining == "adapter":
        await _add_primary(session, model)
        sibling.overridden_model_name = "qwen3:extra"
        model.lora_list = [LoraListEntry(lora_name="extra")]
    elif remaining in ("other", "replacement"):
        await _share_route(session, child)
        if remaining == "other":
            # A soft-deleted sibling does not keep the creator attached.
            sibling.deleted_at = child.created_at
    if remaining != "replacement":
        session.add(sibling)
    await session.commit()

    published = AsyncMock()
    monkeypatch.setattr(controllers.event_bus, "publish", published)
    assert await cleanup_orphan_lora_routes(session, model)
    await session.commit()
    (event,) = [
        call.args[1]
        for call in published.call_args_list
        if call.args[0] == ModelRouteTarget.__name__.lower()
        and call.args[1].type == controllers.EventType.DELETED
    ]
    if remaining == "replacement":
        # A new binding can commit while the deletion is queued.
        session.add(sibling)
        await session.commit()
    monkeypatch.setattr(
        controllers,
        "async_session",
        lambda: AsyncSession(session.bind, expire_on_commit=False),
    )
    await controllers.ModelRouteTargetController(None)._reconcile(event)
    await session.refresh(child)
    assert child.created_model_id == (None if remaining == "other" else model.id)

    if remaining == "adapter":
        model.name = "new"
        await reconcile_lora_model_routes(session, model)
        await session.commit()
        await session.refresh(sibling)
        assert sibling.overridden_model_name == "new:extra"
        assert await ModelRoute.one_by_field(session, "name", "new:extra") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("startup", [False, True])
async def test_cleanup_keeps_an_adapter_route_serving_other_targets(session, startup):
    from gpustack.server.server import Server

    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    other = await _share_route(session, child)
    model.lora_list = []
    await session.commit()

    if startup:
        # The final mounted adapter can disappear while the server is down.
        await Server.__new__(Server)._reconcile_lora_model_routes(session)
    else:
        assert await cleanup_orphan_lora_routes(session, model)
        await session.commit()
    route = await ModelRoute.one_by_id(session, child.id)
    assert (route.targets, route.ready_targets) == (1, 1)
    remaining = await ModelRouteTarget.all_by_field(session, "route_id", child.id)
    assert [target.id for target in remaining] == [other.id]
    assert await ModelRoutePrincipalLink.one_by_field(session, "route_id", child.id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "owner_id, prefix", [(ORG_A_ID, "org-a/"), (PLATFORM_ID, "default/")]
)
@pytest.mark.parametrize("remove", [False, True])
async def test_lora_evicts_lookups_cached_during_the_write(
    session, owner_id, prefix, remove
):
    model = await _deploy_with_lora(session, owner_id)
    target = await ModelRouteTarget.one_by_field(session, "model_id", model.id)
    target.state = TargetStateEnum.ACTIVE
    new_name = "new:adapter1"
    names = [LORA_ROUTE_NAME]
    if remove:
        model.lora_list = []
    else:
        model.name = "new"
        model.lora_list = [
            LoraListEntry(lora_name=new_name, lora_repo_name="org/adapter1")
        ]
        names.append(new_name)
    assert await cleanup_orphan_lora_routes(session, model)
    # Releasing a savepoint leaves the outer write invisible to other sessions.
    async with session.begin_nested():
        await session.exec(select(ModelRoute.id))
    # Readers can still see the old committed state until the outer write commits.
    lookups = [
        (method, address + name)
        for method in (
            ModelRouteService.resolve_route_targets,
            ModelRouteService.get_model_auth_info_by_name,
            ModelRouteService.get_by_name,
        )
        for address in ("", prefix)
        for name in names
    ]
    lookups.append((ModelRouteService.get_live_target_model_ids, target.route_id))
    for method, name in lookups:
        assert set_cache_by_key_sync(method, name, value="stale")
        assert get_cache_by_key_sync(method, name) == "stale"
    await session.commit()

    for method, name in lookups:
        assert get_cache_by_key_sync(method, name) is None
    if remove:
        assert await ModelRoute.one_by_field(session, "name", LORA_ROUTE_NAME) is None
        return
    child = await ModelRoute.one_by_field(session, "name", new_name)
    assert child.description == "LoRA adapter 'new:adapter1' for base model new"
    service = ModelRouteService(session)
    try:
        assert await service.resolve_route_targets(prefix + LORA_ROUTE_NAME) == []
        (resolved,) = await service.resolve_route_targets(prefix + new_name)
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
    await reconcile_lora_model_routes(session, model)
    await session.commit()
    (route,) = await ModelRoute.all_by_fields(session)
    assert (route.id, route.name, route.owner_principal_id) == (
        child_id,
        LORA_ROUTE_NAME,
        PLATFORM_ID,
    )
    assert route.access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
    assert target.overridden_model_name == "new:adapter1"
    assert target.route_name == LORA_ROUTE_NAME


@pytest.mark.asyncio
async def test_mixed_route_serves_both_base_and_adapter(session):
    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    adapter = await ModelRouteTarget.one_by_field(session, "route_id", child.id)
    base = ModelRouteTarget(
        name="base", route_id=child.id, route_name=child.name, model_id=model.id
    )
    session.add(base)
    model.lora_list = [*model.lora_list, LoraListEntry(lora_name="extra")]
    await session.commit()

    await reconcile_lora_model_routes(session, model)
    await session.commit()
    extra = await ModelRoute.one_by_field(session, "name", "qwen3:extra")
    assert extra
    model.name = "new"
    model.lora_list = [LoraListEntry(lora_name="new:adapter1")]
    await reconcile_lora_model_routes(session, model)
    await session.commit()
    assert adapter.overridden_model_name == "new:adapter1"
    assert child.name == adapter.route_name == base.route_name == LORA_ROUTE_NAME
    assert base.overridden_model_name is None
    model.lora_list = []
    await reconcile_lora_model_routes(session, model)
    await session.commit()
    (target,) = await ModelRouteTarget.all_by_fields(session)
    assert target.id == base.id


@pytest.mark.asyncio
@pytest.mark.parametrize("primary_kind", ["missing", "manual", "unrelated"])
async def test_startup_updates_existing_children_but_only_publishes_with_a_primary(
    session, primary_kind
):
    from gpustack.server.server import Server

    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    model.name = "new"
    model.lora_list = [
        LoraListEntry(lora_name="new:adapter1"),
        LoraListEntry(lora_name="new:extra"),
    ]
    if primary_kind == "manual":
        primary = await _add_primary(session, model, name=model.name)
        primary.created_model_id = None
    elif primary_kind == "unrelated":
        other_model = await _other_model(session, model.owner_principal_id)
        unrelated = await _add_primary(session, other_model, name=model.name)
        unrelated.created_model_id = None
    await session.commit()

    await Server.__new__(Server)._reconcile_lora_model_routes(session)
    assert child.name == "new:adapter1"
    extra = await ModelRoute.one_by_field(session, "name", "new:extra")
    assert (extra is not None) == (primary_kind == "manual")
    if primary_kind == "manual":
        assert primary.created_model_id is None
        assert not is_primary_route(model, primary)


@pytest.mark.asyncio
async def test_startup_retires_duplicate_only_after_its_instance_stops(session):
    from gpustack.server.server import Server

    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    await _add_primary(session, model)
    instance = ModelInstance(
        name="running",
        model_id=model.id,
        model_name=model.name,
        source=model.source,
        huggingface_repo_id=model.huggingface_repo_id,
        state=ModelInstanceStateEnum.RUNNING,
        mounted_loras=model.lora_list,
    )
    session.add(instance)
    model.name = "new"
    model.lora_list = [LoraListEntry(lora_name="new:adapter1")]
    current = await ModelRoute.create(
        session,
        ModelRoute(
            name="new:adapter1",
            created_model_id=model.id,
            owner_principal_id=ORG_A_ID,
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
        ),
        auto_commit=False,
    )
    target = ModelRouteTarget(
        name="current",
        route_id=current.id,
        route_name=current.name,
        model_id=model.id,
        overridden_model_name=current.name,
    )
    grant = ModelRoutePrincipalLink(route_id=current.id, principal_id=ORG_B_ID)
    session.add_all([target, grant])
    await session.commit()

    server = Server.__new__(Server)
    await server._reconcile_lora_model_routes(session)
    assert await ModelRoute.one_by_id(session, child.id)
    instance.state = ModelInstanceStateEnum.ERROR
    await session.commit()
    await server._reconcile_lora_model_routes(session)
    assert await ModelRoute.one_by_id(session, child.id) is None
    assert await ModelRouteTarget.one_by_id(session, target.id)
    assert await ModelRoutePrincipalLink.one_by_id(session, grant.id)
    assert (await ModelRoute.one_by_id(session, current.id)).name == "new:adapter1"


@pytest.mark.asyncio
async def test_retargeted_alias_does_not_claim_the_creators_adapter(session):
    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    await _add_primary(session, model)
    other = await _share_route(session, child)
    own = await ModelRouteTarget.one_by_fields(
        session, {"route_id": child.id, "model_id": model.id}
    )
    await own.delete(session, auto_commit=False)
    child.name = other.route_name = "alias:adapter1"
    await session.commit()
    await reconcile_lora_model_routes(session, model)
    await session.commit()
    replacement = await _lora_route(session, model)
    assert replacement.id != child.id
    assert (
        await ModelRouteTarget.one_by_id(session, other.id)
    ).route_name == child.name


@pytest.mark.asyncio
async def test_deferred_rename_conflict_does_not_skip_instance_status(
    session, monkeypatch
):
    from gpustack.server import controllers

    model = await _deploy_with_lora(session, ORG_A_ID)
    child = await _lora_route(session, model)
    model.name = "new"
    model.lora_list = [LoraListEntry(lora_name="new:adapter1")]
    instance = ModelInstance(
        name="failed",
        model_id=model.id,
        model_name=model.name,
        source=model.source,
        huggingface_repo_id=model.huggingface_repo_id,
        state=ModelInstanceStateEnum.ERROR,
    )
    session.add_all(
        [instance, ModelRoute(name="new:adapter1", owner_principal_id=ORG_A_ID)]
    )
    await session.commit()
    sync, notify = AsyncMock(), AsyncMock()
    monkeypatch.setattr(
        controllers,
        "async_session",
        lambda: AsyncSession(session.bind, expire_on_commit=False),
    )
    monkeypatch.setattr(controllers, "sync_model_status", sync)
    monkeypatch.setattr(controllers, "_notify_model_instance_endpoints", notify)
    monkeypatch.setattr(
        controllers, "requires_group_recovery_for_model", AsyncMock(return_value=False)
    )
    event = controllers.Event(
        type=controllers.EventType.UPDATED,
        data=instance,
        changed_fields={"state": (ModelInstanceStateEnum.RUNNING, instance.state)},
    )
    await controllers.ModelInstanceController(None)._reconcile(event)
    sync.assert_awaited_once()
    notify.assert_awaited_once()
    await session.refresh(child)
    assert child.name == LORA_ROUTE_NAME
