"""LoRA child routes belong to the Org of the deployment that creates them.

Route names are unique within their owning Org, so a LoRA child route is
created in, listed under and checked for name collisions against the base
model's Org, exactly as the base model's own route is.
"""

import pytest
import pytest_asyncio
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
from gpustack.schemas.model_routes import AccessPolicyEnum, ModelRoute
from gpustack.schemas.models import LoraListEntry, Model, SourceEnum
from gpustack.schemas.principals import (
    Principal,
    PrincipalType,
    platform_principal_id,
)
from gpustack.server.lora_model_routes import create_lora_model_routes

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
                LoraListEntry(lora_name=LORA_ROUTE_NAME, lora_repo_name="org/adapter1")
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
