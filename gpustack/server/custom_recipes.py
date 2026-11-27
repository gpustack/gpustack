"""The recipes managed in the UI, an Org's or the platform's: what the server
fills in before storing one, and how one joins the recipe of the same model."""

import json
import logging
from typing import Dict, Iterable, List, Optional

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.custom_recipes import (
    CUSTOM_RECIPE_SOURCE,
    CustomRecipe,
    CustomRecipeIn,
)
from gpustack.schemas.models import ModelSource, SourceEnum
from gpustack.schemas.recipes import (
    ROUTER_ROLE,
    Recipe,
    RecipeModel,
    RecipeOrigin,
    RecipeVariant,
    RecipeVerificationEnum,
)
from gpustack.schemas.workers import Worker
from gpustack.server.pd_mode_catalog import get_pd_mode
from gpustack.server.recipes import (
    GENERIC_RECIPE_NAME,
    read_model_config,
    recipe_repos,
)
from gpustack.server.sources.core import sha256_of
from gpustack.utils.recipes import model_fingerprint, quantization_key

logger = logging.getLogger(__name__)


def _checkpoint_source(variant: RecipeVariant, model: RecipeModel) -> ModelSource:
    if model.local_path:
        return ModelSource(source=SourceEnum.LOCAL_PATH, local_path=model.local_path)
    return variant.model_source()


async def _describe_checkpoints(recipe: Recipe, workers: List[Worker]) -> None:
    """Fill in what identifies each checkpoint the configurations deploy: its
    fingerprint and quantization, read off its ``config.json`` at its local
    path if it names one, else on its hub. A checkpoint whose hub cannot be
    read is matched by repository alone; one known by its local copy alone
    is at the path it is named by.

    Raises:
        ValueError: a checkpoint's local path holds no readable config.
    """
    deployed = {v.repo_id for v in recipe.variants}
    # A checkpoint no configuration deploys any longer identifies nothing.
    recipe.models = [m for m in recipe.models if m.repo_id in deployed]
    known = {m.repo_id: m for m in recipe.models}
    for variant in recipe.variants:
        model = known.get(variant.repo_id)
        if model is None:
            model = known[variant.repo_id] = RecipeModel(repo_id=variant.repo_id)
            recipe.models.append(model)
        if variant.source == SourceEnum.LOCAL_PATH:
            model.local_path = variant.repo_id
        if model.fingerprint:
            continue
        config = await read_model_config(_checkpoint_source(variant, model), workers)
        if config is None and model.local_path:
            raise ValueError(
                f"{variant.repo_id}: no config.json could be read at "
                f"{model.local_path} on the server or any worker."
            )
        if config is None:
            continue
        model.fingerprint = model_fingerprint(config)
        model.quantization_key = quantization_key(config)
    for variant in recipe.variants:
        variant.quantization_key = (
            variant.quantization_key or known[variant.repo_id].quantization_key
        )


def _check_disaggregation(variant: RecipeVariant) -> None:
    """A disaggregated configuration names a PD mode GPUStack has, and one
    prefill and one decode role, as a deployment must, and at most a router
    beside them."""
    pd = variant.disaggregation
    if pd is None:
        return
    if get_pd_mode(pd.mode) is None:
        raise ValueError(f"{variant.name}: unknown PD mode {pd.mode}.")
    names = sorted(r.name for r in pd.roles)
    if names not in (["decode", "prefill"], ["decode", "prefill", ROUTER_ROLE]):
        raise ValueError(
            f"{variant.name}: needs one prefill and one decode role, "
            "and at most one router."
        )


async def prepare_custom_recipe(
    recipe_in: CustomRecipeIn, workers: Optional[List[Worker]] = None
) -> Recipe:
    """A recipe as submitted, as it is stored: every configuration from the
    UI, shown as custom, and its checkpoints identifiable.

    The recipe named ``*`` holds configurations for any model: they name no
    checkpoint, and no feature, as features are a model's.

    Raises:
        ValueError: it names no model or title, or no configuration; two
            configurations share a name, one of a model's names no
            checkpoint, one disaggregates in a way GPUStack does not deploy,
            or a checkpoint's local path cannot be read.
    """
    if not recipe_in.name.strip():
        raise ValueError("A custom recipe names no model.")
    if not recipe_in.title.strip():
        raise ValueError(f"{recipe_in.name}: has no title.")
    if not recipe_in.variants:
        raise ValueError(f"{recipe_in.name}: has no configuration.")
    names = [v.name for v in recipe_in.variants]
    duplicate = next((n for n in names if names.count(n) > 1), None)
    if duplicate:
        raise ValueError(f"Two configurations are named {duplicate}.")
    generic = recipe_in.name == GENERIC_RECIPE_NAME
    for variant in recipe_in.variants:
        _check_disaggregation(variant)
        if not generic and not variant.repo_id.strip():
            raise ValueError(f"{variant.name}: names no model to deploy.")
    data = recipe_in.model_dump()
    data["generic"] = generic
    if generic:
        data.update(models=[], modelscope_ids={}, features=[])
    for variant in data["variants"]:
        variant["origin"] = variant.get("origin") or {"source": CUSTOM_RECIPE_SOURCE}
        variant["verification"] = RecipeVerificationEnum.CUSTOM_PROVIDED
        if generic:
            variant.update(repo_id="", features=[], default_features=[])
    recipe = Recipe(**data)
    if not generic:
        await _describe_checkpoints(recipe, workers or [])
    return recipe


def joined_recipe(custom: Recipe, recipes: Dict[str, Recipe]) -> str:
    """The name of the recipe among ``recipes`` a custom one adds its
    configurations to: the one of its name, else one that lists a checkpoint
    it deploys, as a model's recipe lists its quantized checkpoints. With
    neither it is a recipe of its own, under its name. A fingerprint says
    only that two checkpoints are built alike, as a model and its reranker
    are, so it joins nothing."""
    if custom.name in recipes or custom.generic:
        return custom.name
    repos = recipe_repos(custom)
    return next(
        (name for name, recipe in recipes.items() if repos & recipe_repos(recipe)),
        custom.name,
    )


def merge_custom_recipe(base: Optional[Recipe], custom: Recipe) -> Recipe:
    """The recipe a model's custom one makes of the recipe it already has: its
    configurations added, a same-named one replaced, and what the base lacks
    taken from it. Without a base it is the recipe as it is."""
    for variant in custom.variants:
        variant.verification = RecipeVerificationEnum.CUSTOM_PROVIDED
        variant.origin = variant.origin or RecipeOrigin(source=CUSTOM_RECIPE_SOURCE)
    if base is None:
        return custom
    merged = base.model_copy(deep=True)
    names = {v.name for v in custom.variants}
    merged.variants = [v for v in merged.variants if v.name not in names]
    merged.variants.extend(custom.variants)
    known = {m.repo_id: m for m in merged.models}
    for model in custom.models:
        base_model = known.get(model.repo_id)
        if base_model is None:
            merged.models.append(model)
        elif not base_model.fingerprint and model.fingerprint:
            # Read from the admin's local copy where the base's checkpoint
            # never was, as an offline cluster leaves it.
            base_model.fingerprint = model.fingerprint
            base_model.quantization_key = model.quantization_key
    for repo, modelscope_id in custom.modelscope_ids.items():
        merged.modelscope_ids.setdefault(repo, modelscope_id)
    declared = {(f.name, f.backend) for f in merged.features}
    merged.features.extend(
        f for f in custom.features if (f.name, f.backend) not in declared
    )
    for strategy, description in custom.strategies.items():
        merged.strategies.setdefault(strategy, description)
    merged.notes.extend(n for n in custom.notes if n not in merged.notes)
    return merged


async def custom_recipes_of(
    session: AsyncSession, owner_principal_id: Optional[int]
) -> List[CustomRecipe]:
    """The custom recipes of an Org, or with None the platform's."""
    owner = CustomRecipe.owner_principal_id
    return await CustomRecipe.all_by_fields(
        session,
        {},
        extra_conditions=[
            (
                owner.is_(None)
                if owner_principal_id is None
                else owner == owner_principal_id
            )
        ],
    )


def custom_recipe_digest(row: CustomRecipe) -> str:
    """What tells a stored custom recipe's content apart: unlike its
    ``updated_at``, which MySQL keeps to the second, it moves with every
    change."""
    return sha256_of(json.dumps(row.recipe, sort_keys=True, default=str))


def merge_custom_recipes(
    recipes: Dict[str, Recipe], rows: Iterable[CustomRecipe]
) -> Dict[str, Recipe]:
    """``recipes``, by name, with the custom recipes of ``rows`` joined to
    them: each adds its configurations to the recipe it joins (see
    ``joined_recipe``), or is a recipe of its own. By name, so two joining the
    same recipe add theirs in one order; one that no longer reads as a recipe
    is skipped. ``recipes`` itself is left as it was."""
    merged = dict(recipes)
    for row in sorted(rows, key=lambda r: (r.name or "", r.id or 0)):
        try:
            custom = Recipe(**row.recipe)
        except Exception as e:
            logger.warning(f"Skipping unreadable custom recipe {row.name}: {e}")
            continue
        name = joined_recipe(custom, merged)
        merged[name] = merge_custom_recipe(merged.get(name), custom)
    return merged
