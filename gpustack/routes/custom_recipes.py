from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import APIRouter
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.exc import StaleDataError

from gpustack.api.exceptions import (
    ConflictException,
    BadRequestException,
    NotFoundException,
)
from gpustack.api.tenant import (
    TenantContext,
    assert_org_owned_writable,
    bypass_tenant_filter,
    cluster_scoped_system,
    tenant_list_conditions,
    validate_owner_principal,
)
from gpustack.schemas.custom_recipes import (
    CustomRecipe,
    CustomRecipeImportRequest,
    CustomRecipeImportResult,
    CustomRecipeIn,
    CustomRecipePublic,
    CustomRecipesPublic,
    model_key,
    recipe_scope_key,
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
        revision=row.revision,
        name=row.name,
        owner_principal_id=row.owner_principal_id,
        recipe=row.recipe,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


async def _row_for_name(
    session, owner: Optional[int], name: str
) -> Optional[CustomRecipe]:
    return await CustomRecipe.one_by_fields(
        session,
        {
            "owner_principal_id": owner,
            "scope_key": recipe_scope_key(owner, name),
        },
    )


async def _row_or_404(session, ctx: TenantContext, id: int) -> CustomRecipe:
    row = await CustomRecipe.one_by_fields(
        session, {"id": id, "owner_principal_id": _active_owner(ctx)}
    )
    if row is None:
        raise NotFoundException(message="Custom recipe not found")
    return row


def _active_owner(ctx: TenantContext) -> Optional[int]:
    """The Org a custom recipe the caller adds is of: the one it acts in;
    for an admin acting in none, the platform's, which every Org sees."""
    owner = ctx.current_principal_id
    validate_owner_principal(owner, ctx, resource_label=_LABEL)
    return owner


async def _visible_workers(session, ctx: TenantContext) -> List[Worker]:
    """The workers owned by the caller's active Org, or all eligible workers
    for an unscoped platform admin. Shared-cluster visibility alone does not
    grant access to probe another tenant's workers."""
    if (
        not bypass_tenant_filter(ctx)
        and not cluster_scoped_system(ctx)
        and ctx.current_principal_id is None
    ):
        return []
    return await cluster_workers(
        session, extra_conditions=tenant_list_conditions(ctx, Worker)
    )


async def _stored(
    session, ctx: TenantContext, recipe_in: CustomRecipeIn, label: str = ""
) -> dict:
    # A checkpoint's local path may be on a worker owned by the caller's Org;
    # it is named on the checkpoint or by a configuration deploying from it.
    local = any(m.local_path for m in recipe_in.models) or any(
        v.source == SourceEnum.LOCAL_PATH for v in recipe_in.variants
    )
    workers = await _visible_workers(session, ctx) if local else []
    try:
        recipe = await prepare_custom_recipe(
            recipe_in,
            workers,
            allow_server_local_path=ctx.is_platform_admin,
        )
    except ValueError as e:
        raise BadRequestException(message=f"{label}{e}")
    return recipe.model_dump(mode="json", exclude_defaults=True)


@router.get("", response_model=CustomRecipesPublic)
async def list_custom_recipes(session: SessionDep, ctx: TenantContextDep):
    """Only rows writable in the active view. All means platform for admins."""
    rows = await custom_recipes_of(session, _active_owner(ctx))
    rows = sorted(rows, key=lambda r: (r.name, r.owner_principal_id or 0))
    return CustomRecipesPublic(items=[_public(r) for r in rows])


@asynccontextmanager
async def _write(session, owner: Optional[int]):
    """Commit platform writes together with their published rows. Org
    recipes join the index at read time and need no publication."""
    try:
        yield
        if owner is None:
            await session.flush()
            await reconcile_recipe_entries(session, pending_write=True)
        else:
            await session.commit()
    except (IntegrityError, StaleDataError) as exc:
        await session.rollback()
        raise ConflictException(
            message="Recipe changed. Refresh and try again."
        ) from exc
    except Exception:
        await session.rollback()
        raise


def _check_revision(row: CustomRecipe, revision: int) -> None:
    if row.revision != revision:
        raise ConflictException(message="Recipe changed. Refresh and try again.")


def _merge_base(row: CustomRecipe) -> CustomRecipeIn:
    """Reject an incompatible stored document without exposing its contents."""
    try:
        return CustomRecipeIn.model_validate(row.recipe)
    except ValueError:
        raise ConflictException(
            message="The stored recipe is invalid. Replace it before merging configurations."
        ) from None


@router.post("/import", response_model=CustomRecipeImportResult)
async def import_custom_recipes(
    session: SessionDep, ctx: TenantContextDep, import_in: CustomRecipeImportRequest
):
    """Add a recipe document's configurations to the custom recipes of their
    models in the caller's Org: one of a name a custom recipe has replaces
    it. Every recipe is checked before any is written."""
    owner = _active_owner(ctx)
    try:
        incoming = read_recipe_import(import_in.content)
    except ValueError as e:
        raise BadRequestException(message=str(e))
    rows = {r.name: r for r in await custom_recipes_of(session, owner)}
    merged = {}
    names = {model_key(name): name for name in rows}
    for recipe_in in incoming:
        name = names.setdefault(model_key(recipe_in.name), recipe_in.name)
        recipe_in.name = name
        base = merged.get(name)
        if base is None and name in rows:
            base = _merge_base(rows[name])
        merged[name] = merge_recipe_import(base, recipe_in)
    stored = {
        name: await _stored(session, ctx, recipe_in, f"{name}: ")
        for name, recipe_in in merged.items()
    }
    # All of them or none: committed once, together.
    async with _write(session, owner):
        for name, recipe in stored.items():
            if name in rows:
                await rows[name].update(session, {"recipe": recipe}, auto_commit=False)
            else:
                await CustomRecipe.create(
                    session,
                    CustomRecipe(name=name, recipe=recipe, owner_principal_id=owner),
                    auto_commit=False,
                )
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
    owner = _active_owner(ctx)
    if await _row_for_name(session, owner, recipe_in.name):
        raise ConflictException(
            message=f"A custom recipe for {recipe_in.name} already exists."
        )
    async with _write(session, owner):
        row = await CustomRecipe.create(
            session,
            CustomRecipe(
                name=recipe_in.name,
                recipe=await _stored(session, ctx, recipe_in),
                owner_principal_id=owner,
            ),
            auto_commit=False,
        )
    return _public(row)


@router.post("/variants", response_model=CustomRecipePublic)
async def add_custom_variant(
    session: SessionDep, ctx: TenantContextDep, recipe_in: CustomRecipeIn
):
    """Append a named variant in the active scope without replacing siblings."""
    if len(recipe_in.variants) != 1:
        raise BadRequestException(message="Expected one configuration.")
    row = await _row_for_name(session, _active_owner(ctx), recipe_in.name)
    if row is None:
        return await create_custom_recipe(session, ctx, recipe_in)
    base = _merge_base(row)
    if any(v.name == recipe_in.variants[0].name.strip() for v in base.variants):
        raise ConflictException(
            message="A configuration with this name already exists."
        )
    merged = merge_recipe_import(base, recipe_in)
    return await update_custom_recipe(session, ctx, row.id, merged, row.revision)


@router.put("/{id}", response_model=CustomRecipePublic)
async def update_custom_recipe(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    recipe_in: CustomRecipeIn,
    revision: int,
):
    row = await _row_or_404(session, ctx, id)
    assert_org_owned_writable(ctx, row, resource_label=_LABEL)
    _check_revision(row, revision)
    # The model is what a custom recipe is of; another model is another one.
    if recipe_in.name != row.name:
        raise BadRequestException(message="A custom recipe's model cannot change.")
    async with _write(session, row.owner_principal_id):
        await row.update(
            session,
            {"recipe": await _stored(session, ctx, recipe_in)},
            auto_commit=False,
        )
    return _public(row)


@router.delete("/{id}")
async def delete_custom_recipe(
    session: SessionDep, ctx: TenantContextDep, id: int, revision: int
):
    row = await _row_or_404(session, ctx, id)
    assert_org_owned_writable(ctx, row, resource_label=_LABEL)
    _check_revision(row, revision)
    async with _write(session, row.owner_principal_id):
        await row.delete(session, auto_commit=False)
