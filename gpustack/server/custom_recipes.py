"""The recipes managed in the UI, an Org's or the platform's: what the server
fills in before storing one, and how one joins the recipe of the same model."""

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.custom_recipes import (
    CUSTOM_RECIPE_SOURCE,
    CustomRecipe,
    CustomRecipeIn,
    RecipeVariantRef,
    model_key,
)
from gpustack.schemas.models import ModelSource, SourceEnum
from gpustack.schemas.recipes import (
    Recipe,
    RecipeModel,
    RecipeOrigin,
    RecipeVariant,
    RecipeVerificationEnum,
)
from gpustack.schemas.workers import Worker
from gpustack.server.recipes import (
    GENERIC_RECIPE_NAME,
    RecipeIndex,
    read_model_file,
    recipe_repos,
)
from gpustack.server.sources.core import sha256_of
from gpustack.validation.recipe_disaggregation import (
    validate_custom_backend,
    validate_recipe_disaggregation,
)
from gpustack.utils.recipes import (
    MODELSLIM_DESCRIPTION,
    declares_quantization,
    external_repos,
    model_fingerprint,
    quantization_key,
)

logger = logging.getLogger(__name__)


def _checkpoint_source(variant: RecipeVariant, model: RecipeModel) -> ModelSource:
    if model.local_path:
        return ModelSource(source=SourceEnum.LOCAL_PATH, local_path=model.local_path)
    return variant.model_source()


async def _describe_checkpoints(
    recipe: Recipe,
    workers: List[Worker],
    *,
    allow_server_local_path: bool = False,
) -> None:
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
    read_kwargs = {"allow_server_local_path": True} if allow_server_local_path else {}
    for variant in recipe.variants:
        model = known.get(variant.repo_id)
        if model is None:
            model = known[variant.repo_id] = RecipeModel(repo_id=variant.repo_id)
            recipe.models.append(model)
        if variant.source == SourceEnum.LOCAL_PATH:
            model.local_path = variant.repo_id
        if model.fingerprint:
            continue
        source = _checkpoint_source(variant, model)
        config = await read_model_file(source, workers, **read_kwargs)
        if config is None and model.local_path:
            location = (
                "on the server or any worker"
                if allow_server_local_path
                else "on any worker"
            )
            raise ValueError(
                f"{variant.repo_id}: no config.json could be read at "
                f"{model.local_path} {location}."
            )
        if config is None:
            continue
        model.fingerprint = model_fingerprint(config)
        # A ModelSlim checkpoint's config reads as unquantized; its
        # description beside it says how it is stored.
        description = (
            None
            if declares_quantization(config)
            else await read_model_file(
                source, workers, MODELSLIM_DESCRIPTION, **read_kwargs
            )
        )
        model.quantization_key = quantization_key(config, description)
    for variant in recipe.variants:
        variant.quantization_key = (
            variant.quantization_key or known[variant.repo_id].quantization_key
        )


def _check_features(recipe: CustomRecipeIn, variant: RecipeVariant) -> None:
    declared = {f.name: f for f in recipe.features if f.backend == variant.backend}
    selected = set(variant.features)
    if not selected.issubset(declared) or not set(
        variant.default_features or []
    ).issubset(selected):
        raise ValueError(f"{variant.name}: unknown feature.")
    for name in selected:
        feature = declared[name]
        if feature.default_mode is not None and feature.default_mode not in {
            m.name for m in feature.modes
        }:
            raise ValueError(f"{variant.name}: unknown default mode for {name}.")
    for name, mode in variant.default_modes.items():
        if name not in selected or mode not in {m.name for m in declared[name].modes}:
            raise ValueError(f"{variant.name}: unknown mode for {name}.")


def validate_custom_recipe(recipe_in: CustomRecipeIn) -> None:
    """Check the configuration structure without resolving any checkpoint paths."""
    if not recipe_in.name.strip():
        raise ValueError("A custom recipe names no model.")
    if not recipe_in.title.strip():
        raise ValueError(f"{recipe_in.name}: has no title.")
    if not recipe_in.variants:
        raise ValueError(f"{recipe_in.name}: has no configuration.")
    names = [v.name.strip() for v in recipe_in.variants]
    duplicate = next((n for n in names if names.count(n) > 1), None)
    if duplicate:
        raise ValueError(f"Two configurations are named {duplicate}.")
    generic = recipe_in.name == GENERIC_RECIPE_NAME
    for variant in recipe_in.variants:
        if not variant.name.strip() or not variant.backend.strip():
            raise ValueError("A configuration needs a name and backend.")
        if not generic:
            _check_features(recipe_in, variant)
        validate_custom_backend(variant)
        validate_recipe_disaggregation(variant)
        if not generic and not variant.repo_id.strip():
            raise ValueError(f"{variant.name}: names no model to deploy.")


async def prepare_custom_recipe(
    recipe_in: CustomRecipeIn,
    workers: Optional[List[Worker]] = None,
    *,
    allow_server_local_path: bool = False,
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
    validate_custom_recipe(recipe_in)
    generic = recipe_in.name == GENERIC_RECIPE_NAME
    data = recipe_in.model_dump()
    data["generic"] = generic
    if generic:
        data.update(models=[], modelscope_ids={}, features=[])
    for variant in data["variants"]:
        variant["name"] = variant["name"].strip()
        variant["origin"] = {"source": CUSTOM_RECIPE_SOURCE}
        variant["verification"] = RecipeVerificationEnum.CUSTOM_PROVIDED
        if generic:
            variant.update(
                repo_id="", features=[], default_features=[], default_modes={}
            )
    recipe = Recipe(**data)
    if not generic:
        await _describe_checkpoints(
            recipe,
            workers or [],
            allow_server_local_path=allow_server_local_path,
        )
    return recipe


def joined_recipe(custom: Recipe, recipes: Dict[str, Recipe]) -> str:
    """The name of the recipe among ``recipes`` a custom one adds its
    configurations to: the one of its name, else one that lists a checkpoint
    it deploys, as a model's recipe lists its quantized checkpoints. With
    neither it is a recipe of its own, under its name. A fingerprint says
    only that two checkpoints are built alike, as a model and its reranker
    are, so it joins nothing."""
    if custom.generic:
        return custom.name
    for name in recipes:
        if model_key(name) == model_key(custom.name):
            return name
    repos = recipe_repos(custom)
    matches = [name for name, recipe in recipes.items() if repos & recipe_repos(recipe)]
    return matches[0] if len(matches) == 1 else custom.name


def _isolate_features(base: Recipe, custom: Recipe) -> None:
    """Keep different implementations of a feature private to their variants."""
    known = {(f.backend, f.name): f for f in base.features}
    used = set(known) | {(f.backend, f.name) for f in custom.features}
    for feature in custom.features:
        other = known.get((feature.backend, feature.name))
        if other is None or other == feature:
            continue
        old = feature.name
        feature.name = f"custom:{old}"
        while (feature.backend, feature.name) in used:
            feature.name = "custom:" + feature.name
        used.add((feature.backend, feature.name))
        for variant in custom.variants:
            if variant.backend != feature.backend:
                continue
            variant.features = [
                feature.name if n == old else n for n in variant.features
            ]
            variant.default_features = [
                feature.name if n == old else n for n in variant.default_features or []
            ]
            if old in variant.default_modes:
                variant.default_modes[feature.name] = variant.default_modes.pop(old)


def merge_custom_recipe(base: Optional[Recipe], custom: Recipe) -> Recipe:
    """The recipe a model's custom one makes of the recipe it already has: its
    configurations added, a same-named one replaced, and what the base lacks
    taken from it. Without a base it is the recipe as it is."""
    for variant in custom.variants:
        variant.verification = RecipeVerificationEnum.CUSTOM_PROVIDED
        variant.origin = variant.origin or RecipeOrigin(source=CUSTOM_RECIPE_SOURCE)
    if base is None:
        return custom
    custom = custom.model_copy(deep=True)
    _isolate_features(base, custom)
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
    # The visible origin includes the revision even if a write restores
    # an earlier configuration between two reads.
    return sha256_of(
        json.dumps(
            (getattr(row, "revision", None), row.recipe), sort_keys=True, default=str
        )
    )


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
        for variant in custom.variants:
            variant.origin = RecipeOrigin(
                source=CUSTOM_RECIPE_SOURCE,
                custom_recipe_id=row.id,
                revision=getattr(row, "revision", None),
                owner_principal_id=getattr(row, "owner_principal_id", None),
            )
        name = joined_recipe(custom, merged)
        merged[name] = merge_custom_recipe(merged.get(name), custom)
    return merged


# What the server works out for a configuration itself: an import is told it
# again, so a document leaves it out.
_DERIVED_VARIANT_FIELDS = {
    "origin",
    "verification",
    "title",
    "title_publisher",
    "title_qualifier",
}

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _exported_recipe(
    recipe: Recipe, variants: List[RecipeVariant], name: str
) -> Dict[str, Any]:
    """``recipe`` as a document holds it for ``variants``, under ``name``:
    the checkpoints, features and strategies they use, plus the model title
    and fallback categories needed when the destination has no catalog."""
    repos = {v.repo_id for v in variants}
    used = {(name, v.backend) for v in variants for name in v.features}
    downloads = set(repos)
    for variant in variants:
        downloads.update(external_repos(variant.backend_parameters))
        for role in variant.disaggregation.roles if variant.disaggregation else []:
            downloads.update(external_repos(role.backend_parameters))
    for feature in recipe.features:
        if (feature.name, feature.backend) in used:
            downloads.update(external_repos(feature.args))
            for mode in feature.modes:
                downloads.update(external_repos(mode.args))
    downloads = {model_key(repo) for repo in downloads}
    strategies = {v.strategy for v in variants}
    entry = {
        "name": name,
        "title": recipe.title,
        "categories": recipe.categories,
        "models": [
            m.model_dump(mode="json", exclude_defaults=True)
            for m in recipe.models
            if m.repo_id in repos
        ],
        "modelscope_ids": {
            repo: ms
            for repo, ms in recipe.modelscope_ids.items()
            if model_key(repo) in downloads or model_key(ms) in downloads
        },
        "features": [
            f.model_dump(mode="json", exclude_defaults=True)
            for f in recipe.features
            if (f.name, f.backend) in used
        ],
        "strategies": {k: v for k, v in recipe.strategies.items() if k in strategies},
        "variants": [
            v.model_dump(
                mode="json", exclude_defaults=True, exclude=_DERIVED_VARIANT_FIELDS
            )
            for v in variants
        ],
    }
    return {k: v for k, v in entry.items() if v or k in ("name", "title")}


def export_recipe_document(
    index: RecipeIndex,
    refs: Optional[List[RecipeVariantRef]],
    custom_names: Optional[Dict[int, str]] = None,
    exported_at: Optional[datetime] = None,
) -> Tuple[str, int]:
    """Export the selected configurations as an importable recipe document.

    With ``refs`` omitted, export only the caller's own UI configurations.
    The index may also contain platform configurations visible to the Org.
    Return the document and the number of configurations it holds.

    One made in the UI is written under the name of the custom recipe that
    holds it, ``custom_names`` by its stored row ID, so an import
    returns it there: a custom recipe of one checkpoint may join the recipe
    of another. Any other is written under its recipe's name.

    Raises:
        ValueError: a configuration ``refs`` names is not one.
    """
    custom_names = custom_names or {}
    if refs is None:
        refs = [
            RecipeVariantRef(recipe_id=rid, name=v.name)
            for rid, recipe in index.recipes.items()
            for v in recipe.variants
            if v.origin.source == CUSTOM_RECIPE_SOURCE
            and v.origin.custom_recipe_id in custom_names
        ]
    # (recipe id, name written) -> its configurations, in the order asked.
    chosen: Dict[Tuple[str, str], List[RecipeVariant]] = {}
    for ref in refs:
        recipe = index.recipes.get(ref.recipe_id)
        variant = next(
            (v for v in (recipe.variants if recipe else []) if v.name == ref.name),
            None,
        )
        if variant is None:
            raise ValueError(f"{ref.recipe_id} has no configuration {ref.name}.")
        name = GENERIC_RECIPE_NAME if recipe.generic else recipe.name
        if variant.origin.source == CUSTOM_RECIPE_SOURCE:
            name = custom_names.get(variant.origin.custom_recipe_id, name)
        written = chosen.setdefault((ref.recipe_id, name), [])
        if variant not in written:
            written.append(variant)
    # Lazy import: gpustack.extension pulls in the server stack.
    from gpustack.extension import resolve_version_info

    exported_at = exported_at or datetime.now(timezone.utc)
    header = (
        f"# Exported from GPUStack {resolve_version_info()[0]} "
        f"at {exported_at:%Y-%m-%dT%H:%M:%SZ}\n"
    )
    document = {
        "schema_version": 1,
        "recipes": [
            _exported_recipe(index.recipes[rid], variants, name)
            for (rid, name), variants in chosen.items()
        ],
    }
    content = header + yaml.safe_dump(document, sort_keys=False, allow_unicode=True)
    return content, sum(len(v) for v in chosen.values())


def read_recipe_import(raw: str) -> List[CustomRecipeIn]:
    """The recipes a document to import holds, as the UI would submit them:
    every configuration the admin's own, whoever wrote it.

    Raises:
        ValueError: it is not a recipe document, or a recipe in it is not one.
    """
    try:
        data = yaml.load(raw or "", Loader=_LOADER)
    except Exception as e:
        # PyYAML lets the errors of the values it converts through as they are.
        raise ValueError("The document is not valid YAML.") from e
    if isinstance(data, dict) and data.get("schema_version", 1) != 1:
        raise ValueError("Unsupported recipe schema_version.")
    recipes = data.get("recipes") if isinstance(data, dict) else None
    if not isinstance(recipes, list) or not recipes:
        raise ValueError("The document lists no recipes under recipes.")
    imported = []
    for i, entry in enumerate(recipes):
        name = entry.get("name") if isinstance(entry, dict) else None
        label = f"recipes[{i}] ({name})" if name else f"recipes[{i}]"
        try:
            for variant in entry.get("variants") or []:
                for key in ("origin", "verification"):
                    variant.pop(key, None)
            imported.append(CustomRecipeIn(**entry))
        except Exception as e:
            raise ValueError(f"{label} is not a recipe.") from e
    return imported


def merge_recipe_import(
    base: Optional[CustomRecipeIn], incoming: CustomRecipeIn
) -> CustomRecipeIn:
    """The custom recipe ``base`` with what a document holds for its model:
    a configuration of a name it has takes the place of its own, the others
    are added, as are checkpoints, features and strategies, the document's
    winning. Its title stays its own."""
    if base is None:
        return incoming

    def merged(own: list, theirs: list, key) -> list:
        keys = {key(x) for x in theirs}
        return [x for x in own if key(x) not in keys] + list(theirs)

    incoming = incoming.model_copy(deep=True)
    _isolate_features(base, incoming)
    return base.model_copy(
        update={
            "categories": base.categories or incoming.categories,
            "variants": merged(base.variants, incoming.variants, lambda v: v.name),
            "models": merged(base.models, incoming.models, lambda m: m.repo_id),
            "features": merged(
                base.features, incoming.features, lambda f: (f.name, f.backend)
            ),
            "modelscope_ids": {**base.modelscope_ids, **incoming.modelscope_ids},
            "strategies": {**base.strategies, **incoming.strategies},
        }
    )


def custom_recipe_names(rows: Iterable[CustomRecipe]) -> Dict[int, str]:
    """Map writable origin IDs to their model names in the export document."""
    return {row.id: row.name for row in rows if row.id is not None}
