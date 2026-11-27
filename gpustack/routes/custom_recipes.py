from fastapi import APIRouter

from gpustack.api.exceptions import (
    AlreadyExistsException,
    BadRequestException,
    NotFoundException,
)
from gpustack.schemas.custom_recipes import (
    CustomRecipe,
    CustomRecipeIn,
    CustomRecipePublic,
    CustomRecipesPublic,
)
from gpustack.server.catalog_recipes import reconcile_recipe_entries
from gpustack.server.custom_recipes import prepare_custom_recipe
from gpustack.server.deps import SessionDep
from gpustack.server.recipes import cluster_workers

router = APIRouter()


def _public(row: CustomRecipe) -> CustomRecipePublic:
    return CustomRecipePublic(
        id=row.id,
        name=row.name,
        recipe=row.recipe,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


async def _row_or_404(session, id: int) -> CustomRecipe:
    row = await CustomRecipe.one_by_id(session, id)
    if row is None:
        raise NotFoundException(message="Custom recipe not found")
    return row


async def _stored(session, recipe_in: CustomRecipeIn) -> dict:
    # A checkpoint's local path may be on any worker, of any cluster.
    workers = (
        await cluster_workers(session)
        if any(m.local_path for m in recipe_in.models)
        else []
    )
    try:
        recipe = await prepare_custom_recipe(recipe_in, workers)
    except ValueError as e:
        raise BadRequestException(message=str(e))
    return recipe.model_dump(mode="json", exclude_defaults=True)


@router.get("", response_model=CustomRecipesPublic)
async def list_custom_recipes(session: SessionDep):
    rows = await CustomRecipe.all(session)
    return CustomRecipesPublic(
        items=[_public(r) for r in sorted(rows, key=lambda r: r.name)]
    )


@router.get("/{id}", response_model=CustomRecipePublic)
async def get_custom_recipe(session: SessionDep, id: int):
    return _public(await _row_or_404(session, id))


@router.post("", response_model=CustomRecipePublic)
async def create_custom_recipe(session: SessionDep, recipe_in: CustomRecipeIn):
    if await CustomRecipe.one_by_field(session, "name", recipe_in.name):
        raise AlreadyExistsException(
            message=f"A custom recipe for {recipe_in.name} already exists."
        )
    row = await CustomRecipe.create(
        session,
        CustomRecipe(name=recipe_in.name, recipe=await _stored(session, recipe_in)),
    )
    await reconcile_recipe_entries(session)
    return _public(row)


@router.put("/{id}", response_model=CustomRecipePublic)
async def update_custom_recipe(session: SessionDep, id: int, recipe_in: CustomRecipeIn):
    row = await _row_or_404(session, id)
    # The model is what a custom recipe is of; another model is another one.
    if recipe_in.name != row.name:
        raise BadRequestException(message="A custom recipe's model cannot change.")
    await row.update(session, {"recipe": await _stored(session, recipe_in)})
    await reconcile_recipe_entries(session)
    return _public(row)


@router.delete("/{id}")
async def delete_custom_recipe(session: SessionDep, id: int):
    row = await _row_or_404(session, id)
    await row.delete(session)
    await reconcile_recipe_entries(session)
