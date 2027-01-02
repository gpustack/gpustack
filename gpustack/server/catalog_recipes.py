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
import logging
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import yaml
from sqlalchemy.exc import IntegrityError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.catalog_source import (
    KIND_RECIPE,
    CatalogModelEntry,
    CatalogSource,
    catalog_hubs,
    layers_on_platform,
    payload_digest,
)
from gpustack.schemas.custom_recipes import CustomRecipe, model_key
from gpustack.schemas.models import SourceEnum
from gpustack.schemas.recipes import Recipe, RecipeDocument, RecipeVerificationEnum
from gpustack.schemas.source import SourceContent, SourceTypeEnum
from gpustack.server.catalog import configured_catalog_hub
from gpustack.server.custom_recipes import (
    custom_recipe_digest,
    custom_recipes_of,
    merge_custom_recipes,
)
from gpustack.server.sources.core import order_source_contents, sha256_of
from gpustack.utils.compat_importlib import pkg_resources
from gpustack.validation.recipe_disaggregation import validate_recipe_document

logger = logging.getLogger(__name__)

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
        return validate_recipe_document(data, strict_custom_backend=False)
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
    validate_recipe_document({"recipes": recipes})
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


_hubs_by_content: Dict[str, Set[SourceEnum]] = {}


async def _matches_hub(source: CatalogSource, hub: SourceEnum) -> bool:
    """Check the official catalog once per content, off the event loop."""
    if source.source_type != SourceTypeEnum.OFFICIAL or not source.content:
        return True
    digest = source.content_hash or sha256_of(source.content)
    if digest not in _hubs_by_content:
        try:
            _hubs_by_content[digest] = await asyncio.to_thread(
                catalog_hubs, source.content
            )
        except ValueError as e:
            logger.warning("Skipping unreadable official catalog: %s", e)
            return False
    return _hubs_by_content[digest] <= {hub}


async def catalog_source_contents(
    sources: Iterable[CatalogSource],
) -> List[SourceContent]:
    """The catalog sources' contents in the order the merge takes them.

    As every kind orders them, but for an admin's own catalog that includes
    the platform's entries: the platform's catalog then goes in first, so the
    admin's join it by name and win where both name the same.
    """
    sources = list(sources)
    hub = configured_catalog_hub()
    if hub is not None:
        # A restart can change hubs while the mirror is unavailable. Exclude
        # the stale row from both merge paths, leaving it in place to refresh.
        sources = [s for s in sources if await _matches_hub(s, hub)]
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


async def draws_on_platform(sources: Iterable[CatalogSource]) -> bool:
    """Whether the platform's catalog serves beside the admin's own in
    service: one of theirs includes the platform's entries, or none lists
    recipes of its own, so the platform's recipes serve. True with none of
    theirs in service."""
    custom = _custom_sources(sources)
    if not custom or all(s.recipe_content is None for s in custom):
        return True
    return await _layered(custom)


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


# How the rows of recipes managed in the UI alone are stamped.
CUSTOM_RECIPES_SOURCE_NAME = "custom-recipes"

# What the recipe rows were last rewritten from — each layer's source and its
# document's hash, and the recipes managed in the UI — and the rows as that
# left them. Process-local, so a start parses the documents once and a catalog
# change that leaves them alone costs nothing; the rows, so one another server
# rewrote since is rewritten again.
_reconciled: Dict[str, Any] = {}
# One rewrite at a time in this process: the controller and the custom recipe
# routes both rewrite the rows.
_reconcile_lock = asyncio.Lock()


async def _recipe_rows(session: AsyncSession) -> Tuple:
    """The recipe rows as they stand: each one's name and payload hash."""
    rows = await session.exec(
        select(CatalogModelEntry.name, CatalogModelEntry.payload_hash).where(
            CatalogModelEntry.kind == KIND_RECIPE
        )
    )
    return tuple(sorted((name, digest or "") for name, digest in rows.all()))


async def reconcile_recipe_entries(
    session: AsyncSession, *, pending_write: bool = False
) -> None:
    """Rewrite the recipe rows of ``CatalogModelEntry`` from the recipe
    documents in service, and the platform's recipes managed in the UI above
    them: one row per recipe, by name. A document's recipe replaces a lower
    one's of the same name; one managed in the UI adds its configurations to
    it, or to the recipe of a checkpoint it deploys (see ``joined_recipe``).
    An Org's own are not written here: they join these when the Org reads
    recipes (see ``load_recipe_index``). A row whose recipe did not change is
    left untouched. Nothing in service clears them.
    """
    async with _reconcile_lock:
        try:
            await _rewrite_recipe_entries(session)
        except IntegrityError:
            # Retrying just publication after rollback would silently discard
            # the caller's custom recipe. The entire request must be retried.
            if pending_write:
                raise
            # Another server created a row of the same name meanwhile; it is
            # read back now, and rewritten over.
            await session.rollback()
            await _rewrite_recipe_entries(session)


# The recipe documents of the layers in service, parsed, by content hash: a
# write of a recipe managed in the UI rewrites the rows from them again.
_documents: Dict[str, RecipeDocument] = {}


async def _layer_documents(layers: List[CatalogSource]) -> List[RecipeDocument]:
    """Each layer's recipe document, parsed in a thread the first time its
    content is seen; the documents no layer serves any more are let go."""
    documents: List[Tuple[str, RecipeDocument]] = []
    for source in layers:
        digest = source.recipe_content_hash or sha256_of(source.recipe_content or "")
        if digest not in _documents:
            _documents[digest] = await asyncio.to_thread(
                load_recipe_document, source.recipe_content
            )
        documents.append((digest, _documents[digest]))
    for digest in set(_documents) - {d for d, _ in documents}:
        del _documents[digest]
    return [document for _, document in documents]


# A desired recipe row: its payload, payload hash, and the source it is
# stamped with.
_DesiredRow = Tuple[Dict[str, Any], str, str, SourceTypeEnum]


def _desired_rows(
    layers: List[CatalogSource],
    documents: List[RecipeDocument],
    customs: List[CustomRecipe],
) -> Dict[str, _DesiredRow]:
    """The recipe rows the layers and the recipes managed in the UI make, by
    name. Reads the parsed ``documents`` without changing them: they are
    kept for the next rewrite."""
    unvouched = {"verification": RecipeVerificationEnum.CUSTOM_PROVIDED}
    desired: Dict[str, Tuple[Recipe, str, SourceTypeEnum]] = {}
    for source, document in zip(layers, documents):
        own = source.source_type in (SourceTypeEnum.FILE, SourceTypeEnum.URL)
        for recipe in document.recipes:
            # Only the platform's recipes vouch for themselves; an admin's are
            # shown as theirs, as a custom catalog's specs are.
            if own:
                variants = [v.model_copy(update=unvouched) for v in recipe.variants]
                recipe = recipe.model_copy(update={"variants": variants})
            desired[recipe.name] = (recipe, source.name, source.source_type)
    merged = merge_custom_recipes({n: d[0] for n, d in desired.items()}, customs)
    rows: Dict[str, _DesiredRow] = {}
    taken: Dict[str, str] = {}
    for name, recipe in merged.items():
        key = model_key(name)
        if key in taken:
            logger.warning(f"Skipping recipe {name}: same model as {taken[key]}")
            continue
        taken[key] = name
        # One of a model no document has is stamped as the UI's own.
        source_name, source_type = (
            desired[name][1:]
            if name in desired
            else (CUSTOM_RECIPES_SOURCE_NAME, SourceTypeEnum.FILE)
        )
        payload = recipe.model_dump(mode="json", exclude_defaults=True)
        # MySQL can compare names case-insensitively. Keep the exact local
        # path in the payload and use a distinct, bounded key for its row.
        row_name = f"/{sha256_of(key)}" if key.startswith("/") else name
        rows[row_name] = (payload, payload_digest(payload), source_name, source_type)
    return rows


async def _rewrite_recipe_entries(session: AsyncSession) -> None:
    layers = await recipe_layers(await CatalogSource.all(session))
    customs = sorted(
        await custom_recipes_of(session, None), key=lambda c: (c.name or "", c.id or 0)
    )
    sources = (
        tuple((s.name, s.source_type, s.recipe_content_hash) for s in layers),
        tuple((c.id, custom_recipe_digest(c)) for c in customs),
    )
    if _reconciled.get("key") == (sources, await _recipe_rows(session)):
        await session.commit()
        return

    documents = await _layer_documents(layers)
    # Off the loop: every recipe is merged and dumped, and they run to
    # megabytes.
    desired = await asyncio.to_thread(_desired_rows, layers, documents, customs)
    existing = {
        row.name: row
        for row in await CatalogModelEntry.all_by_field(session, "kind", KIND_RECIPE)
    }
    # The rows going away go first: a recipe renamed only by case is a new
    # name to the rows here, and the same one to MySQL's unique key.
    for name, row in existing.items():
        if name not in desired:
            await row.delete(session, auto_commit=False)
    await session.flush()
    written = []
    for name, (payload, digest, source_name, source_type) in desired.items():
        fields = {
            "payload": payload,
            "payload_hash": digest,
            "source_name": source_name,
            "source_type": source_type,
        }
        written.append((name, digest))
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
    await session.commit()
    _reconciled["key"] = (sources, tuple(sorted(written)))
