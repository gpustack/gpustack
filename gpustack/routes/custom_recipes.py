from typing import List, Optional

from fastapi import APIRouter

from gpustack.api.exceptions import (
    AlreadyExistsException,
    BadRequestException,
    NotFoundException,
)
from gpustack.api.tenant import (
    TenantContext,
    assert_org_owned_writable,
    bypass_tenant_filter,
    cluster_visibility_conditions,
    validate_owner_principal,
)
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.custom_recipes import (
    CustomRecipe,
    CustomRecipeImportRequest,
    CustomRecipeImportResult,
    CustomRecipeIn,
    CustomRecipePublic,
    CustomRecipesPublic,
)
from gpustack.schemas.models import SourceEnum
from gpustack.schemas.workers import Worker
from gpustack.server.catalog_recipes import reconcile_recipe_entries
from gpustack.server.custom_recipes import (
    custom_recipes_of,
    merge_recipe_import,
    prepare_custom_recipe,
    read_recipe_import,
)
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.recipes import cluster_workers

router = APIRouter()

_LABEL = "custom recipe"


def _public(row: CustomRecipe) -> CustomRecipePublic:
    return CustomRecipePublic(
        id=row.id,
        name=row.name,
        owner_principal_id=row.owner_principal_id,
        recipe=row.recipe,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _visible(ctx: TenantContext, row: CustomRecipe) -> bool:
    """An Org's own, to the Org; every one, to an admin acting in none."""
    return bypass_tenant_filter(ctx) or (
        row.owner_principal_id == ctx.current_principal_id
    )


async def _row_or_404(session, ctx: TenantContext, id: int) -> CustomRecipe:
    row = await CustomRecipe.one_by_id(session, id)
    if row is None or not _visible(ctx, row):
        raise NotFoundException(message="Custom recipe not found")
    return row


def _new_owner(ctx: TenantContext) -> Optional[int]:
    """The Org a custom recipe the caller adds is of: the one it acts in;
    for an admin acting in none, the platform's, which every Org sees."""
    owner = ctx.current_principal_id
    validate_owner_principal(owner, ctx, resource_label=_LABEL)
    return owner


async def _visible_workers(session, ctx: TenantContext) -> List[Worker]:
    """The workers of every cluster the caller sees."""
    workers = await cluster_workers(session)
    if bypass_tenant_filter(ctx):
        return workers
    clusters = await Cluster.all_by_fields(
        session, {}, extra_conditions=cluster_visibility_conditions(ctx, Cluster)
    )
    visible = {cluster.id for cluster in clusters}
    return [worker for worker in workers if worker.cluster_id in visible]


async def _stored(
    session, ctx: TenantContext, recipe_in: CustomRecipeIn, label: str = ""
) -> dict:
    # A checkpoint's local path may be on any worker of a cluster the caller
    # sees; it is named on the checkpoint or by a configuration deploying
    # from it.
    local = any(m.local_path for m in recipe_in.models) or any(
        v.source == SourceEnum.LOCAL_PATH for v in recipe_in.variants
    )
    workers = await _visible_workers(session, ctx) if local else []
    try:
        recipe = await prepare_custom_recipe(recipe_in, workers)
    except ValueError as e:
        raise BadRequestException(message=f"{label}{e}")
    return recipe.model_dump(mode="json", exclude_defaults=True)


async def _published(session, owner: Optional[int]) -> None:
    """Bring what reads recipes up to a write to ``owner``'s: the platform's
    are written into the recipe rows; an Org's join them when the Org reads
    them, and need nothing more."""
    if owner is None:
        await reconcile_recipe_entries(session)


@router.get("", response_model=CustomRecipesPublic)
async def list_custom_recipes(session: SessionDep, ctx: TenantContextDep):
    """The caller's Org's custom recipes; every Org's and the platform's for
    an admin acting in none."""
    if bypass_tenant_filter(ctx):
        rows = await CustomRecipe.all(session)
    else:
        rows = await custom_recipes_of(session, ctx.current_principal_id)
    rows = sorted(rows, key=lambda r: (r.name, r.owner_principal_id or 0))
    return CustomRecipesPublic(items=[_public(r) for r in rows])


@router.post("/import", response_model=CustomRecipeImportResult)
async def import_custom_recipes(
    session: SessionDep, ctx: TenantContextDep, import_in: CustomRecipeImportRequest
):
    """Add a recipe document's configurations to the custom recipes of their
    models in the caller's Org: one of a name a custom recipe has replaces
    it. Every recipe is checked before any is written."""
    owner = _new_owner(ctx)
    try:
        incoming = read_recipe_import(import_in.content)
    except ValueError as e:
        raise BadRequestException(message=str(e))
    rows = {r.name: r for r in await custom_recipes_of(session, owner)}
    merged = {}
    for recipe_in in incoming:
        name = recipe_in.name
        base = merged.get(name)
        if base is None and name in rows:
            base = CustomRecipeIn(**rows[name].recipe)
        merged[name] = merge_recipe_import(base, recipe_in)
    stored = {
        name: await _stored(session, ctx, recipe_in, f"{name}: ")
        for name, recipe_in in merged.items()
    }
    # All of them or none: committed once, together.
    for name, recipe in stored.items():
        if name in rows:
            await rows[name].update(session, {"recipe": recipe}, auto_commit=False)
        else:
            await CustomRecipe.create(
                session,
                CustomRecipe(name=name, recipe=recipe, owner_principal_id=owner),
                auto_commit=False,
            )
    await session.commit()
    await _published(session, owner)
    return CustomRecipeImportResult(
        created=[n for n in stored if n not in rows],
        updated=[n for n in stored if n in rows],
        variants=sum(len(r.variants) for r in incoming),
    )


@router.get("/{id}", response_model=CustomRecipePublic)
async def get_custom_recipe(session: SessionDep, ctx: TenantContextDep, id: int):
    return _public(await _row_or_404(session, ctx, id))


@router.post("", response_model=CustomRecipePublic)
async def create_custom_recipe(
    session: SessionDep, ctx: TenantContextDep, recipe_in: CustomRecipeIn
):
    owner = _new_owner(ctx)
    if any(r.name == recipe_in.name for r in await custom_recipes_of(session, owner)):
        raise AlreadyExistsException(
            message=f"A custom recipe for {recipe_in.name} already exists."
        )
    row = await CustomRecipe.create(
        session,
        CustomRecipe(
            name=recipe_in.name,
            recipe=await _stored(session, ctx, recipe_in),
            owner_principal_id=owner,
        ),
    )
    await _published(session, owner)
    return _public(row)


@router.put("/{id}", response_model=CustomRecipePublic)
async def update_custom_recipe(
    session: SessionDep, ctx: TenantContextDep, id: int, recipe_in: CustomRecipeIn
):
    row = await _row_or_404(session, ctx, id)
    assert_org_owned_writable(ctx, row, resource_label=_LABEL)
    # The model is what a custom recipe is of; another model is another one.
    if recipe_in.name != row.name:
        raise BadRequestException(message="A custom recipe's model cannot change.")
    await row.update(session, {"recipe": await _stored(session, ctx, recipe_in)})
    await _published(session, row.owner_principal_id)
    return _public(row)


@router.delete("/{id}")
async def delete_custom_recipe(session: SessionDep, ctx: TenantContextDep, id: int):
    row = await _row_or_404(session, ctx, id)
    assert_org_owned_writable(ctx, row, resource_label=_LABEL)
    owner = row.owner_principal_id
    await row.delete(session)
    await _published(session, owner)
