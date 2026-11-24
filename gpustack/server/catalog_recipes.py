"""The deployment recipes a catalog source carries.

The platform's recipes are a document of their own beside its catalog, under a
name the platform knows: packaged as ``model-recipes.yaml`` beside the packaged
catalog, and published so beside the official one, each fetched only when it
moves. A catalog of an admin's own lists its recipes inline instead. Each
catalog source keeps its recipe document beside the catalog
(``recipe_content``).

A catalog of an admin's own replaces the platform's catalog and recipes, or,
including the platform's entries, joins them; ``catalog_source_contents`` and
``recipe_layers`` put the platform's beneath it then.
"""

import asyncio
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import yaml
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.catalog_source import (
    KIND_RECIPE,
    CatalogModelEntry,
    CatalogSource,
    layers_on_platform,
    payload_digest,
)
from gpustack.schemas.recipes import RecipeDocument, RecipeVerificationEnum
from gpustack.schemas.source import SourceContent, SourceTypeEnum
from gpustack.server.sources.core import order_source_contents, sha256_of
from gpustack.utils.compat_importlib import pkg_resources

# The recipe document beside the platform's catalog, packaged and published.
RECIPES_FILENAME = "model-recipes.yaml"

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

NO_RECIPES: Dict[str, Optional[str]] = {
    "recipe_content": None,
    "recipe_content_hash": None,
    "recipe_remote_hash": None,
}


def load_recipe_document(raw: str) -> RecipeDocument:
    """Parse and validate a recipe document; ``ValueError`` when it is not one."""
    try:
        data = yaml.load(raw or "", Loader=_LOADER)
    except yaml.YAMLError as e:
        raise ValueError(f"the recipe document is not valid YAML: {e}")
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("the recipe document must be a YAML mapping with recipes")
    try:
        return RecipeDocument(**data)
    except Exception as e:
        raise ValueError(f"the recipe document is unreadable: {e}")


def recipe_fields(raw: Optional[str], remote: bool = False) -> Dict[str, Optional[str]]:
    """The recipe columns holding the recipe document ``raw``; ``remote`` when
    it was fetched, so its hash also decides whether to fetch it again."""
    if raw is None:
        return dict(NO_RECIPES)
    digest = sha256_of(raw)
    return {
        "recipe_content": raw,
        "recipe_content_hash": digest,
        "recipe_remote_hash": digest if remote else None,
    }


def _inline_recipe_fields(content: Optional[str]) -> Dict[str, Optional[str]]:
    data = yaml.load(content or "", Loader=_LOADER) or {}
    recipes = data.get("recipes") if isinstance(data, dict) else None
    if recipes is None:
        return dict(NO_RECIPES)
    return recipe_fields(
        yaml.safe_dump({"recipes": recipes}, sort_keys=False, allow_unicode=True)
    )


async def inline_recipe_fields(content: Optional[str]) -> Dict[str, Optional[str]]:
    """The recipe columns of a source whose (normalized) catalog ``content``
    lists recipes inline; none when it lists none. Parsed and dumped again
    in a thread: a catalog runs to megabytes, and this runs in request
    handlers and the refresh loop alike."""
    return await asyncio.to_thread(_inline_recipe_fields, content)


def read_packaged_recipes() -> str:
    """The packaged recipe document, validated. Blocking I/O."""
    path = pkg_resources.files("gpustack.assets").joinpath(RECIPES_FILENAME)
    raw = path.read_text()
    load_recipe_document(raw)
    return raw


def _custom_sources(sources: Iterable[CatalogSource]) -> List[CatalogSource]:
    """The admin's own documents in service, in the order the merge takes them."""
    return sorted(
        (
            s
            for s in sources
            if s.enabled and s.source_type in (SourceTypeEnum.FILE, SourceTypeEnum.URL)
        ),
        key=lambda s: (s.name or "", s.id or 0),
    )


def _platform_source(
    sources: List[CatalogSource], has: Callable[[CatalogSource], bool]
) -> Optional[CatalogSource]:
    """The platform's source of something ``has`` tells it carries: the
    official one while remote content is in service, else the packaged one.

    ``enabled`` on the official and packaged rows records which catalog serves
    — an admin's own masks both — so only the remote-content switch is read.
    """
    custom = [
        s for s in sources if s.source_type in (SourceTypeEnum.FILE, SourceTypeEnum.URL)
    ]
    official = next(
        (s for s in sources if s.source_type == SourceTypeEnum.OFFICIAL), None
    )
    builtin = next(
        (s for s in sources if s.source_type == SourceTypeEnum.BUILTIN), None
    )
    if custom:
        remote_on = any(s.enabled for s in custom)
    else:
        remote_on = official.enabled if official is not None else True
    candidates = [official] if official is not None and remote_on else []
    candidates += [builtin] if builtin is not None else []
    return next((s for s in candidates if has(s)), None)


# A catalog's content hash -> whether it joins the platform's entries. Keyed
# by what it was read from, so it never goes stale; read once per content.
_layered_by_content: Dict[str, bool] = {}


async def _layered(custom: List[CatalogSource]) -> bool:
    """Whether one of an admin's catalogs joins the platform's entries. Read
    in a thread, and once per content: a catalog runs to megabytes."""
    for source in custom:
        digest = source.content_hash or sha256_of(source.content or "")
        if digest not in _layered_by_content:
            _layered_by_content[digest] = await asyncio.to_thread(
                layers_on_platform, source.content
            )
        if _layered_by_content[digest]:
            return True
    return False


async def catalog_source_contents(
    sources: Iterable[CatalogSource],
) -> List[SourceContent]:
    """The catalog sources' contents in the order the merge takes them.

    As every kind orders them, but for an admin's own catalog that includes
    the platform's entries: the platform's catalog then goes in first, so the
    admin's join it by name and win where both name the same.
    """
    sources = list(sources)
    contents = order_source_contents(s for s in sources if s.enabled)
    custom = _custom_sources(sources)
    if not await _layered(custom):
        return contents
    platform = _platform_source(sources, lambda s: bool(s.content))
    if platform is None:
        return contents
    return [SourceContent(platform.name, platform.source_type, platform.content)] + [
        c for c in contents if c.name != platform.name
    ]


async def recipe_layers(sources: Iterable[CatalogSource]) -> List[CatalogSource]:
    """The sources whose recipe documents are in service, bottom first.

    An admin's catalog listing recipes replaces the platform's, unless it
    includes the platform's entries, when its recipes join them by name. One
    listing none leaves the platform's serving: the official ones while remote
    content is in service, else the packaged ones.
    """
    sources = list(sources)
    custom = _custom_sources(sources)
    own = [s for s in custom if s.recipe_content is not None]
    if own and not await _layered(custom):
        return own
    platform = _platform_source(sources, lambda s: s.recipe_content is not None)
    return ([platform] if platform is not None else []) + own


# What the recipe rows were last rewritten from: each layer's source and its
# document's hash. Leader-local, so a start parses the documents once and a
# catalog change that leaves them alone costs nothing.
_reconciled: Dict[str, Any] = {}


async def reconcile_recipe_entries(session: AsyncSession) -> None:
    """Rewrite the recipe rows of ``CatalogModelEntry`` from the recipe
    documents in service: one row per recipe, by name, an upper layer's
    winning. A row whose recipe did not change is left untouched. No document
    in service clears them.
    """
    layers = await recipe_layers(await CatalogSource.all(session))
    key = tuple((s.name, s.source_type, s.recipe_content_hash) for s in layers)
    if "key" in _reconciled and _reconciled["key"] == key:
        return

    desired: Dict[str, Tuple[Dict[str, Any], CatalogSource]] = {}
    for source in layers:
        document = await asyncio.to_thread(load_recipe_document, source.recipe_content)
        own = source.source_type in (SourceTypeEnum.FILE, SourceTypeEnum.URL)
        for recipe in document.recipes:
            # Only the platform's recipes vouch for themselves; an admin's are
            # shown as theirs, as a custom catalog's specs are.
            if own:
                for variant in recipe.variants:
                    variant.verification = RecipeVerificationEnum.CUSTOM_PROVIDED
            desired[recipe.name] = (
                recipe.model_dump(mode="json", exclude_defaults=True),
                source,
            )
    existing = {
        row.name: row
        for row in await CatalogModelEntry.all_by_field(session, "kind", KIND_RECIPE)
    }
    for name, (payload, source) in desired.items():
        fields = {
            "payload": payload,
            "payload_hash": payload_digest(payload),
            "source_name": source.name,
            "source_type": source.source_type,
        }
        row = existing.get(name)
        if row is None:
            await CatalogModelEntry.create(
                session,
                CatalogModelEntry(kind=KIND_RECIPE, name=name, **fields),
                auto_commit=False,
            )
        # By its hash, which a row written before it had one lacks: that row
        # takes one now.
        elif any(getattr(row, k) != v for k, v in fields.items() if k != "payload"):
            await row.update(session, fields, auto_commit=False)
    for name, row in existing.items():
        if name not in desired:
            await row.delete(session, auto_commit=False)
    await session.commit()
    _reconciled["key"] = key
