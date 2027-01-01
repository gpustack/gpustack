import asyncio
import hashlib
import json
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml
from pydantic import ValidationError
from sqlalchemy import JSON, Column, Text, UniqueConstraint
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlmodel import SQLModel, Field as SQLField
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.mixins import BaseModelMixin
from gpustack.server.cache import delete_cache_by_key, evaluation_defaults_revision
from gpustack.utils.yaml_error import describe_yaml_error
from .models import Model, SourceEnum
from .model_sets import Catalog, DraftModel, ModelSet, ModelSpec
from .recipes import Recipe, RecipeDocument, RecipeVariant
from .source import (
    SourceContent,
    SourceMixin,
    SourceTypeEnum,
    unknown_keys,
    validate_icon,
)

logger = logging.getLogger(__name__)

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

# The single BUILTIN CatalogSource seeded from the packaged model-catalog.yaml;
# content refreshed on every leader start, the user's enabled toggle preserved.
BUILTIN_CATALOG_SOURCE_NAME = "builtin"

# The single custom CatalogSource an admin configures via ``/v2/ota-sources/catalog``
# (the table holds many rows, so multiple sources later need no schema change).
CUSTOM_CATALOG_SOURCE_NAME = "custom"

# ``CatalogModelEntry.kind`` discriminates the two record types sharing the
# table: model sets (carry specs) and speculative-decoding draft models.
KIND_MODEL_SET = "model_set"
KIND_DRAFT = "draft"
# A deployment recipe, one per model, from the recipe document in service.
KIND_RECIPE = "recipe"


class CatalogSource(SourceMixin, BaseModelMixin, table=True):
    """A source of model-catalog content (FILE or URL); the leader reconciles all
    enabled rows into ``CatalogModelEntry``. ``normalize_catalog_yaml`` validates
    and canonicalizes the stored text.
    """

    __tablename__ = "catalog_sources"
    id: Optional[int] = SQLField(default=None, primary_key=True)

    # The recipe document the catalog declares, inline or at its
    # ``recipes_url``; None when it declares none. Kept beside the catalog so
    # each is fetched only when it moves. The hashes mirror ``content_hash`` and
    # ``remote_hash``.
    recipe_content: Optional[str] = SQLField(
        default=None, sa_type=Text().with_variant(LONGTEXT(), "mysql")
    )
    recipe_content_hash: Optional[str] = SQLField(default=None)
    recipe_remote_hash: Optional[str] = SQLField(default=None)


class CatalogModelEntryBase(SQLModel):
    """A single materialized catalog record (a model set or draft model). The
    full object is stored as a JSON ``payload``; only the query keys and
    source-origin columns are promoted to real columns.
    """

    kind: str = SQLField(index=True)
    name: str = SQLField(index=True)
    payload: Dict[str, Any] = SQLField(sa_column=Column(JSON), default_factory=dict)
    # Source-origin display: which source produced this record (last writer wins
    # a key). BUILTIN records carry it too; the UI shows no badge for built-in.
    source_name: str = SQLField(default="")
    source_type: SourceTypeEnum = SQLField(default=SourceTypeEnum.BUILTIN)
    # ``payload_digest`` of the payload, written with it: what tells a changed
    # row apart, as ``updated_at`` cannot within a second on MySQL.
    payload_hash: Optional[str] = SQLField(default=None)
    # Reserved for future multi-tenancy; excluded from serialized responses.
    owner_principal_id: Optional[int] = SQLField(default=None, exclude=True)


class CatalogModelEntry(CatalogModelEntryBase, BaseModelMixin, table=True):
    __tablename__ = "catalog_model_entries"
    # ``(kind, name)`` is the upsert key; named explicitly so the constraint the
    # migration creates is droppable by name on every dialect.
    __table_args__ = (
        UniqueConstraint("kind", "name", name="uix_catalog_model_entries_kind_name"),
    )
    id: Optional[int] = SQLField(default=None, primary_key=True)


def payload_digest(payload: Dict[str, Any]) -> str:
    """The ``payload_hash`` of a ``CatalogModelEntry`` payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _string_keys_only(raw: Any) -> Any:
    """Drop non-string keys, which ``**`` rejects; a non-mapping passes through."""
    if not isinstance(raw, dict):
        return raw
    return {key: value for key, value in raw.items() if isinstance(key, str)}


def _load_model_set(
    raw: Any, strict: bool, unknown_fields: Set[str]
) -> Optional[ModelSet]:
    """One model set, with the specs this version cannot read dropped. ``None``
    when the card itself is unreadable, or when every spec it carried was.

    Unknown field names land in ``unknown_fields``; ``strict`` raises instead.
    """
    name = raw.get("name") if isinstance(raw, dict) else None
    try:
        raw_specs = raw["specs"] if isinstance(raw, dict) and "specs" in raw else []
        # Iterating a string would report one unreadable spec per character.
        if not isinstance(raw_specs, list):
            raise ValueError("specs must be a list")
        card_unknown_fields: Set[str] = (
            unknown_keys(raw, ModelSet) if isinstance(raw, dict) else set()
        )
        specs: List[ModelSpec] = []
        for raw_spec in raw_specs:
            try:
                specs.append(ModelSpec(**_string_keys_only(raw_spec)))
                card_unknown_fields.update(unknown_keys(raw_spec, ModelSpec))
            except (ValidationError, TypeError, ValueError) as e:
                if strict:
                    raise  # bare: the outer handler names the card once
                logger.warning(f"Skipping an unreadable spec of model set {name}: {e}")
        if raw_specs and not specs:
            logger.warning(f"Skipping model set {name}: none of its specs is readable")
            return None
        model_set = ModelSet(**{**_string_keys_only(raw), "specs": specs})
        # A dropped card already warned; naming its fields too would mislead.
        unknown_fields.update(card_unknown_fields)
        return model_set
    # Narrow: a bare ``except`` would report a validator bug as a newer record.
    except (ValidationError, TypeError, ValueError) as e:
        if strict:
            raise ValueError(f"model set {name} is unreadable: {e}")
        logger.warning(f"Skipping unreadable model set {name}: {e}")
        return None


def _load_recipes(
    raw_recipes: List[Any], strict: bool, unknown_fields: Set[str]
) -> Optional[List[Dict[str, Any]]]:
    """The recipes a catalog lists, each checked against the recipe schema; an
    unreadable one is dropped, or named with ``strict``. Unknown field names of
    a recipe and its variants land in ``unknown_fields``.

    Return None when all listed recipes are unreadable so the platform
    recipes remain available. An explicit empty list disables them."""
    recipes: List[Recipe] = []
    for raw in raw_recipes:
        name = raw.get("name") if isinstance(raw, dict) else None
        try:
            recipes.append(Recipe(**_string_keys_only(raw)))
        except (ValidationError, TypeError, ValueError) as e:
            if strict:
                raise ValueError(f"recipe {name} is unreadable: {e}")
            logger.warning(f"Skipping unreadable recipe {name}: {e}")
            continue
        unknown_fields.update(unknown_keys(raw, Recipe))
        for raw_variant in raw.get("variants") or []:
            if isinstance(raw_variant, dict):
                unknown_fields.update(unknown_keys(raw_variant, RecipeVariant))
    if raw_recipes and not recipes:
        logger.warning("Ignoring the catalog's recipes because none are readable")
        return None
    # Publication reads the whole document. Reject an invalid layer before
    # it can replace the source that serves all platform recipes.
    document = RecipeDocument(recipes=recipes)
    return [
        recipe.model_dump(mode="json", exclude_defaults=True)
        for recipe in document.recipes
    ]


def _load_catalog(raw: Optional[str], strict: bool = False) -> Catalog:
    """Parse a catalog document. Missing ``model_sets``/``draft_models`` default
    to empty; raises ``ValueError`` (→ HTTP 400) on malformed YAML or a document
    whose shape is wrong.

    A record this version cannot read is dropped so the rest still serves. A
    document that kept none of the records it carried raises instead: downstream
    that reads as "no model sets" and clears the materialized table.

    ``strict`` raises on anything it would drop (see ``normalize_catalog_yaml``).
    """
    try:
        data = yaml.safe_load(raw or "")
    except Exception as e:
        raise ValueError(f"content is not valid YAML: {describe_yaml_error(e)}")
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(
            "content must be a YAML mapping with model_sets / draft_models"
        )
    raw_model_sets = data.get("model_sets")
    raw_draft_models = data.get("draft_models")
    raw_recipes = data.get("recipes")
    if raw_recipes is not None and not isinstance(raw_recipes, list):
        raise ValueError("recipes must be a list")
    # ``or []`` would read ``model_sets: {}`` as empty and clear the table.
    raw_model_sets = [] if raw_model_sets is None else raw_model_sets
    raw_draft_models = [] if raw_draft_models is None else raw_draft_models
    if not isinstance(raw_model_sets, list) or not isinstance(raw_draft_models, list):
        raise ValueError("model_sets and draft_models must be lists")

    unknown_fields = unknown_keys(data, Catalog)
    # None when the document lists no recipes, so the platform's serve.
    recipes = (
        None
        if raw_recipes is None
        else _load_recipes(raw_recipes, strict, unknown_fields)
    )

    draft_models: List[DraftModel] = []
    for raw_draft in raw_draft_models:
        try:
            draft_models.append(DraftModel(**_string_keys_only(raw_draft)))
            unknown_fields.update(unknown_keys(raw_draft, DraftModel))
        except (ValidationError, TypeError, ValueError) as e:
            name = raw_draft.get("name") if isinstance(raw_draft, dict) else None
            if strict:
                raise ValueError(f"draft model {name} is unreadable: {e}")
            logger.warning(f"Skipping unreadable draft model {name}: {e}")

    model_sets = [
        _load_model_set(item, strict, unknown_fields) for item in raw_model_sets
    ]
    readable_model_sets = [
        model_set for model_set in model_sets if model_set is not None
    ]

    # One added key lands on every record, so report the whole set once.
    if unknown_fields:
        listed = ", ".join(sorted(unknown_fields))
        if strict:
            raise ValueError(f"unknown catalog field(s): {listed}")
        logger.warning(
            f"Ignoring catalog field(s) this version does not know: {listed}. "
            f"The document was published for a newer GPUStack."
        )

    # Nothing surviving is not an empty catalog; the caller would clear the table.
    carried_records = (
        len(raw_model_sets) + len(raw_draft_models) + len(raw_recipes or [])
    )
    readable_records = len(readable_model_sets) + len(draft_models) + len(recipes or [])
    if carried_records and not readable_records:
        raise ValueError("none of the records this document carries is readable")
    include_platform_entries = data.get("include_platform_entries", False)
    if not isinstance(include_platform_entries, bool):
        raise ValueError("include_platform_entries must be true or false")
    return Catalog(
        model_sets=readable_model_sets,
        draft_models=draft_models,
        recipes=recipes,
        include_platform_entries=include_platform_entries,
    )


def normalize_catalog_yaml(raw: Optional[str], strict: bool = False) -> str:
    """Validate raw catalog YAML and return the canonical text stored in a
    source's ``content`` (the ``normalize`` for ``CATALOG_SOURCE_SPEC``). Raises
    ``ValueError`` on malformed input; otherwise re-serializes to a stable form.

    ``strict`` names what would be dropped instead of dropping it — for the
    configuration API only (see ``SourceConfigSpec.normalize``).
    """
    catalog = _load_catalog(raw, strict)
    for model_set in catalog.model_sets:
        model_set.icon = validate_icon(model_set.icon)
    # ``exclude_none``: a field left out of the document round-trips to None
    # either way, so dumping it back as an explicit null adds nothing a reader or
    # a reconcile can use — and it is 37% of the stored text.
    return yaml.safe_dump(
        catalog.model_dump(
            mode="json",
            exclude_none=True,
            # Written only when set: a catalog that replaces the platform's
            # does not name it, in its text or its content hash.
            exclude=(
                {"include_platform_entries"}
                if not catalog.include_platform_entries
                else None
            ),
        ),
        sort_keys=True,
        allow_unicode=True,
    )


def catalog_hubs(content: str) -> Set[SourceEnum]:
    """Remote hubs used by the readable model specs and drafts in a catalog."""
    catalog = _load_catalog(content)
    sources = {spec.source for card in catalog.model_sets for spec in card.specs}
    sources.update(draft.source for draft in catalog.draft_models)
    return sources - {SourceEnum.LOCAL_PATH}


def layers_on_platform(content: Optional[str]) -> bool:
    """Whether a stored (normalized) catalog joins the platform's entries rather
    than replacing them."""
    data = yaml.load(content or "", Loader=_LOADER) or {}
    return isinstance(data, dict) and data.get("include_platform_entries") is True


def _spec_identity(spec: ModelSpec) -> Tuple:
    """Full identity of a spec within a model set, for cross-source dedup."""
    gpu_filters = spec.gpu_filters.model_dump() if spec.gpu_filters else None
    return (
        spec.model_source_key,
        spec.mode,
        spec.quantization,
        json.dumps(gpu_filters, sort_keys=True),
    )


def _dedup_specs(specs: List[ModelSpec]) -> List[ModelSpec]:
    """Dedup specs by full identity, keeping the last occurrence (later source
    wins on a shared spec)."""
    by_identity: Dict[Tuple, ModelSpec] = {}
    for spec in specs:
        by_identity[_spec_identity(spec)] = spec
    return list(by_identity.values())


def _model_set_entry(
    existing: Optional[CatalogModelEntry], model_set: ModelSet, source: SourceContent
) -> CatalogModelEntry:
    """Build (or merge into) the entry for a model set: same-named sets union
    their specs (deduped by identity); metadata and source stamp from the last
    writer.
    """
    specs = model_set.specs
    if existing is not None:
        previous = ModelSet(**existing.payload)
        specs = _dedup_specs(previous.specs + model_set.specs)
    merged = model_set.model_copy(update={"specs": specs})
    payload = merged.model_dump(mode="json")
    return CatalogModelEntry(
        kind=KIND_MODEL_SET,
        name=model_set.name,
        payload=payload,
        payload_hash=payload_digest(payload),
        source_name=source.name,
        source_type=source.source_type,
    )


def _draft_entry(draft: DraftModel, source: SourceContent) -> CatalogModelEntry:
    payload = draft.model_dump(mode="json")
    return CatalogModelEntry(
        kind=KIND_DRAFT,
        name=draft.name,
        payload=payload,
        payload_hash=payload_digest(payload),
        source_name=source.name,
        source_type=source.source_type,
    )


def build_catalog_entries(sources: List[SourceContent]) -> List[CatalogModelEntry]:
    """Merge the ordered sources into the desired ``CatalogModelEntry`` set. Pure
    function keyed by ``(kind, name)`` (later source wins; model sets union their
    specs), split from ``reconcile_catalog`` to be testable without a session.

    An unparseable source is skipped, not fatal to the kind — the others still
    serve. All of them unreadable raises instead: an empty result is what a
    document deliberately carrying nothing looks like, and the caller would clear
    the materialized table over it.
    """
    merged: Dict[Tuple[str, str], CatalogModelEntry] = {}
    skipped: List[str] = []
    for source in sources:
        try:
            catalog = _load_catalog(source.content)
        except ValueError as e:
            logger.error(f"Skipping unreadable catalog source {source.name}: {e}")
            skipped.append(source.name)
            continue
        for model_set in catalog.model_sets:
            key = (KIND_MODEL_SET, model_set.name)
            merged[key] = _model_set_entry(merged.get(key), model_set, source)
        for draft in catalog.draft_models:
            merged[(KIND_DRAFT, draft.name)] = _draft_entry(draft, source)
    if skipped and len(skipped) == len(sources):
        raise ValueError(f"no catalog source could be read: {', '.join(skipped)}")
    return list(merged.values())


async def _pinned_draft_names(session: AsyncSession) -> Dict[str, List[str]]:
    """Every draft model name a live deployment pins, to the models pinning it. A
    model stores the name, not a resolved source, so the catalog entry is what
    turns it into a repository (``get_draft_model_source``).

    ``speculative_config`` is a per-role override, and a *role* pinning a draft
    model pins it exactly as hard as the deployment does — the two sides of a
    disaggregated pair are expected to differ here, so the role is where a draft
    model is most likely to be named at all. Reading only the Model's value let
    this answer "nobody pins it" about a name a running decode was about to
    download, and the reconcile then deleted the catalog entry underneath it.
    The loss is silent by design downstream: ``get_draft_model_source`` falls
    back to reading the name as a repository id, so the operator gets a 404
    naming a repository nobody published and no mention of the catalog.
    """
    pinned: Dict[str, List[str]] = {}
    for model in await Model.all(session):
        if model.replicas <= 0:
            continue
        configs = [model.speculative_config]
        configs.extend(role.speculative_config for role in model.roles or [])
        for speculative_config in configs:
            if not speculative_config or not speculative_config.draft_model:
                continue
            # One deployment named once however many of its roles pin the same
            # name: the list is read out into a sentence an operator acts on.
            pinning = pinned.setdefault(speculative_config.draft_model, [])
            if model.name not in pinning:
                pinning.append(model.name)
    return pinned


async def reconcile_catalog(
    session: AsyncSession, sources: List[SourceContent]
) -> None:
    """Full-rewrite ``CatalogModelEntry`` from the ordered sources, upserting by
    ``(kind, name)`` so an entry's ``id`` stays stable (``/model-sets/{id}/specs``
    depends on it); vanished keys are deleted, empty input clears the table.

    A draft model a live deployment pins is kept even when no source carries it
    any more, and released on the first reconcile after that deployment goes.
    Losing one does not fail loudly: ``get_draft_model_source`` reads the name as
    a repository id instead, so it becomes a 404 naming a repository nobody
    published, with the catalog never mentioned. ``model_sets`` needs no guard —
    ``set_default_spec`` only fills fields a model left empty.

    Nothing readable raises before any write, so the table keeps serving.
    """
    # Off the loop: parsing every source's YAML runs into hundreds of ms, and a
    # request handler awaiting the database during a reconcile would wait it out.
    entries = await asyncio.to_thread(build_catalog_entries, sources)
    desired = {(entry.kind, entry.name): entry for entry in entries}
    # Recipes share the table but come from the recipe document in service,
    # reconciled on their own.
    existing = {
        (row.kind, row.name): row
        for row in await CatalogModelEntry.all(session)
        if row.kind in (KIND_MODEL_SET, KIND_DRAFT)
    }

    for key, entry in desired.items():
        row = existing.get(key)
        if row is not None:
            await row.update(
                session,
                {
                    "payload": entry.payload,
                    "payload_hash": entry.payload_hash,
                    "source_name": entry.source_name,
                    "source_type": entry.source_type,
                },
                auto_commit=False,
            )
        else:
            await CatalogModelEntry.create(session, entry, auto_commit=False)

    vanished = [key for key in existing if key not in desired]
    pinned = (
        await _pinned_draft_names(session)
        if any(kind == KIND_DRAFT for kind, _ in vanished)
        else {}
    )
    for key in vanished:
        kind, name = key
        if kind == KIND_DRAFT and name in pinned:
            logger.warning(
                f"No catalog source carries draft model {name} any more, kept "
                f"because it is deployed by: {', '.join(sorted(pinned[name]))}. "
                f"Migrate those models off it; it goes away once they are gone."
            )
            continue
        await existing[key].delete(session, auto_commit=False)

    await session.commit()
    await delete_cache_by_key(evaluation_defaults_revision)
