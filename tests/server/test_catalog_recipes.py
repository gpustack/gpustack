from contextlib import asynccontextmanager

import httpx
import pytest
import pytest_asyncio
import yaml
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.routes.model_sets import CATALOG_SOURCE_SPEC
from gpustack.schemas.catalog_source import (
    KIND_MODEL_SET,
    KIND_RECIPE,
    CatalogModelEntry,
    CatalogSource,
    normalize_catalog_yaml,
)
from gpustack.schemas.custom_recipes import CustomRecipe
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.runner_source import RunnerOverrideEntry
from gpustack.schemas.source import SourceTypeEnum
from gpustack.server import catalog_recipes
from gpustack.server import recipes as recipe_service
from gpustack.server.sources import core as core_module
from gpustack.server.sources.core import sha256_of
from gpustack.server.sources.routes import (
    CustomSourceUpsert,
    OfficialSourceUpsert,
    SourceConfigUpsert,
    update_source_config,
)

_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _recipes(*names) -> str:
    return yaml.safe_dump(
        {"recipes": [{"name": f"org/{name}", "title": name} for name in names]}
    )


def _catalog(**fields) -> str:
    return yaml.safe_dump({"model_sets": [], **fields})


@pytest.fixture(autouse=True)
def forget_reconciled():
    catalog_recipes._reconciled.clear()
    recipe_service._index_cache.clear()
    yield
    catalog_recipes._reconciled.clear()
    recipe_service._index_cache.clear()


@pytest.fixture
def remote(monkeypatch):
    """Serve documents by URL in place of the network."""
    documents = {}

    def make_client(**kwargs):
        def handle(request):
            text = documents.get(str(request.url))
            if text is None:
                return httpx.Response(404)
            return httpx.Response(200, text=text)

        return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handle), **kwargs)

    async def resolve_nothing(request):
        pass

    monkeypatch.setattr(core_module.httpx, "AsyncClient", make_client)
    monkeypatch.setattr(core_module, "reject_a_forbidden_address", resolve_nothing)
    return documents


@asynccontextmanager
async def _session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all,
            tables=[
                CatalogSource.__table__,
                CustomRecipe.__table__,
                CatalogModelEntry.__table__,
                InferenceBackend.__table__,
                RunnerOverrideEntry.__table__,
            ],
        )
    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session
    await engine.dispose()


@pytest_asyncio.fixture
async def session():
    async with _session() as open_session:
        yield open_session


# --- documents --------------------------------------------------------------------


def test_a_catalog_of_one_s_own_lists_its_recipes_inline():
    listed = yaml.safe_load(
        normalize_catalog_yaml(_catalog(recipes=[{"name": "org/A", "title": "A"}]))
    )
    assert listed["recipes"] == [{"name": "org/A", "title": "A"}]
    # What an admin writes is held to the recipe schema.
    with pytest.raises(ValueError, match="recipe org/A is unreadable"):
        normalize_catalog_yaml(
            _catalog(recipes=[{"name": "org/A", "variants": "x"}]), strict=True
        )


def test_a_catalog_says_whether_it_includes_the_platform_s_entries():
    from gpustack.schemas.catalog_source import layers_on_platform

    assert layers_on_platform(LAYERED)
    # Left out, it replaces them, and normalizes as before the field existed.
    replacing = normalize_catalog_yaml(_catalog())
    assert not layers_on_platform(replacing)
    assert "include_platform_entries" not in replacing
    with pytest.raises(ValueError, match="true or false"):
        normalize_catalog_yaml(_catalog(include_platform_entries="yes"))


@pytest.mark.asyncio
async def test_a_source_keeps_the_recipes_its_catalog_lists():
    content = normalize_catalog_yaml(
        _catalog(recipes=[{"name": "org/A", "title": "A"}])
    )
    fields = await catalog_recipes.inline_recipe_fields(content)
    document = catalog_recipes.load_recipe_document(fields["recipe_content"])
    assert [r.name for r in document.recipes] == ["org/A"]
    assert fields["recipe_content_hash"] == sha256_of(fields["recipe_content"])
    # A catalog listing none carries none, and the platform's serve.
    assert (
        await catalog_recipes.inline_recipe_fields(normalize_catalog_yaml(_catalog()))
        == catalog_recipes.NO_RECIPES
    )


def test_the_packaged_recipe_document_is_a_valid_one():
    document = catalog_recipes.load_recipe_document(
        catalog_recipes.read_packaged_recipes()
    )
    assert document.recipes


# --- which documents serve -----------------------------------------------------


def _source(name, source_type, recipes=None, enabled=True, content=None):
    return CatalogSource(
        name=name,
        source_type=source_type,
        enabled=enabled,
        content=content,
        recipe_content=recipes,
        recipe_content_hash=sha256_of(recipes) if recipes else None,
    )


LAYERED = normalize_catalog_yaml(_catalog(include_platform_entries=True))


def _masked(name, source_type, recipes=None):
    return _source(name, source_type, recipes, enabled=False, content="x")


@pytest.mark.parametrize(
    "sources, expected",
    [
        # Nothing remote: the packaged recipes.
        ([_source("builtin", SourceTypeEnum.BUILTIN, "builtin")], ["builtin"]),
        # The official catalog serving, and its recipes with it.
        (
            [
                _source("builtin", SourceTypeEnum.BUILTIN, "builtin"),
                _source("official", SourceTypeEnum.OFFICIAL, "official"),
            ],
            ["official"],
        ),
        # No recipes published beside the official catalog: the packaged ones.
        (
            [
                _source("builtin", SourceTypeEnum.BUILTIN, "builtin"),
                _source("official", SourceTypeEnum.OFFICIAL),
            ],
            ["builtin"],
        ),
        # A custom catalog listing recipes replaces the platform's.
        (
            [
                _masked("builtin", SourceTypeEnum.BUILTIN, "builtin"),
                _masked("official", SourceTypeEnum.OFFICIAL, "official"),
                _source("custom", SourceTypeEnum.URL, "custom"),
            ],
            ["custom"],
        ),
        # One listing none masks the official catalog, not its recipes.
        (
            [
                _masked("builtin", SourceTypeEnum.BUILTIN, "builtin"),
                _masked("official", SourceTypeEnum.OFFICIAL, "official"),
                _source("custom", SourceTypeEnum.FILE),
            ],
            ["official"],
        ),
        # One including the platform's entries joins its recipes to them.
        (
            [
                _masked("builtin", SourceTypeEnum.BUILTIN, "builtin"),
                _masked("official", SourceTypeEnum.OFFICIAL, "official"),
                _source("custom", SourceTypeEnum.FILE, "custom", content=LAYERED),
            ],
            ["official", "custom"],
        ),
        # Remote content switched off: the packaged recipes alone.
        (
            [
                _source("builtin", SourceTypeEnum.BUILTIN, "builtin"),
                _source("official", SourceTypeEnum.OFFICIAL, "official", enabled=False),
                _source("custom", SourceTypeEnum.URL, "custom", enabled=False),
            ],
            ["builtin"],
        ),
    ],
)
def test_the_recipes_in_service_follow_the_catalog_s_order(sources, expected):
    layers = catalog_recipes.recipe_layers(sources)
    assert [s.recipe_content for s in layers] == expected


def test_a_catalog_including_the_platform_s_entries_is_merged_over_it():
    def catalog(name):
        return normalize_catalog_yaml(_catalog(model_sets=[{"name": name}]))

    # An admin's catalog masks both platform rows, whichever way it goes.
    builtin = _source(
        "builtin", SourceTypeEnum.BUILTIN, enabled=False, content=catalog("B")
    )
    official = _source(
        "official", SourceTypeEnum.OFFICIAL, enabled=False, content=catalog("O")
    )
    unfetched = _source("official", SourceTypeEnum.OFFICIAL, enabled=False)
    replacing = _source(
        "custom", SourceTypeEnum.FILE, content=normalize_catalog_yaml(_catalog())
    )
    layered = _source("custom", SourceTypeEnum.FILE, content=LAYERED)

    def merged(*sources):
        return [c.name for c in catalog_recipes.catalog_source_contents(sources)]

    assert merged(builtin, official, replacing) == ["custom"]
    # Beneath one including the platform's entries, the official catalog...
    assert merged(builtin, official, layered) == ["official", "custom"]
    # ... or the packaged one, while no official catalog has been fetched.
    assert merged(builtin, unfetched, layered) == ["builtin", "custom"]


# --- materializing -----------------------------------------------------------------


async def _recipe_rows(session):
    return {
        row.name: row
        for row in await CatalogModelEntry.all_by_field(session, "kind", KIND_RECIPE)
    }


@pytest.mark.asyncio
async def test_the_recipes_in_service_are_materialized_one_row_each(session):
    builtin = await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, _recipes("A", "B"))
    )
    # A model set beside them is not the recipes' to touch.
    await CatalogModelEntry.create(
        session, CatalogModelEntry(kind=KIND_MODEL_SET, name="Set", payload={})
    )

    await catalog_recipes.reconcile_recipe_entries(session)
    rows = await _recipe_rows(session)
    assert set(rows) == {"org/A", "org/B"}
    kept = rows["org/A"].updated_at

    await builtin.update(
        session,
        {
            "recipe_content": _recipes("A", "C"),
            "recipe_content_hash": sha256_of(_recipes("A", "C")),
        },
    )
    await catalog_recipes.reconcile_recipe_entries(session)
    rows = await _recipe_rows(session)
    assert set(rows) == {"org/A", "org/C"}
    # An unchanged recipe keeps its row as it was: the index is cached by it.
    assert rows["org/A"].updated_at == kept
    assert await CatalogModelEntry.one_by_field(session, "name", "Set") is not None


@pytest.mark.asyncio
async def test_an_admin_s_recipes_are_shown_as_theirs(session):
    claimed = yaml.safe_dump(
        {
            "recipes": [
                {
                    "name": "org/A",
                    "title": "A",
                    "variants": [
                        {
                            "name": "vllm:default",
                            "backend": "vLLM",
                            "repo_id": "org/A",
                            "verification": "gpustack-verified",
                            "origin": {"source": "mine"},
                        }
                    ],
                }
            ]
        }
    )
    await CatalogSource.create(session, _source("custom", SourceTypeEnum.FILE, claimed))

    await catalog_recipes.reconcile_recipe_entries(session)

    (variant,) = (await _recipe_rows(session))["org/A"].payload["variants"]
    assert variant["verification"] == "custom-provided"


@pytest.mark.asyncio
async def test_an_admin_s_recipes_join_the_platform_s_by_name(session):
    def recipes(*pairs):
        return yaml.safe_dump(
            {"recipes": [{"name": name, "title": title} for name, title in pairs]}
        )

    await CatalogSource.create(
        session,
        _source(
            "builtin",
            SourceTypeEnum.BUILTIN,
            recipes(("org/A", "Platform A"), ("org/B", "Platform B")),
            enabled=False,
        ),
    )
    await CatalogSource.create(
        session,
        _source(
            "custom",
            SourceTypeEnum.FILE,
            recipes(("org/B", "Mine B"), ("org/C", "Mine C")),
            content=LAYERED,
        ),
    )

    await catalog_recipes.reconcile_recipe_entries(session)

    rows = await _recipe_rows(session)
    assert {name: row.payload["title"] for name, row in rows.items()} == {
        "org/A": "Platform A",
        "org/B": "Mine B",
        "org/C": "Mine C",
    }
    assert {name: row.source_name for name, row in rows.items()} == {
        "org/A": "builtin",
        "org/B": "custom",
        "org/C": "custom",
    }


@pytest.mark.asyncio
async def test_an_admin_s_model_sets_join_the_official_catalog(session):
    from gpustack.schemas.catalog_source import reconcile_catalog

    def spec(repo):
        return {"source": "huggingface", "huggingface_repo_id": repo}

    official = normalize_catalog_yaml(
        _catalog(model_sets=[{"name": "Shared", "specs": [spec("org/Shared")]}])
    )
    mine = normalize_catalog_yaml(
        _catalog(
            include_platform_entries=True,
            model_sets=[
                {"name": "Shared", "specs": [spec("org/Shared-FP8")]},
                {"name": "Mine", "specs": [spec("org/Mine")]},
            ],
        )
    )
    sources = [
        _source("official", SourceTypeEnum.OFFICIAL, enabled=False, content=official),
        _source("custom", SourceTypeEnum.FILE, content=mine),
    ]

    await reconcile_catalog(session, catalog_recipes.catalog_source_contents(sources))

    rows = {
        row.name: row
        for row in await CatalogModelEntry.all_by_field(session, "kind", KIND_MODEL_SET)
    }
    assert set(rows) == {"Shared", "Mine"}
    assert {s["huggingface_repo_id"] for s in rows["Shared"].payload["specs"]} == {
        "org/Shared",
        "org/Shared-FP8",
    }


@pytest.mark.asyncio
async def test_the_recipe_index_serves_the_materialized_recipes(session):
    document = yaml.safe_dump(
        {
            "recipes": [
                {
                    "name": "org/A",
                    "title": "A",
                    "variants": [
                        {
                            "name": "vllm:default",
                            "backend": "vLLM",
                            "repo_id": "org/A",
                            "origin": {"source": "vllm-recipes"},
                        }
                    ],
                }
            ]
        }
    )
    await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, document)
    )
    await catalog_recipes.reconcile_recipe_entries(session)

    index = await recipe_service.load_recipe_index(session)

    assert index.upstream_only == ["org--a"]


# --- configuring ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_custom_catalog_brings_the_recipes_it_lists(session, remote):
    upsert = SourceConfigUpsert(
        custom=CustomSourceUpsert(
            source_type=SourceTypeEnum.URL, url="https://mine.test/catalog.yaml"
        ),
        official=OfficialSourceUpsert(auto_update_hours=0),
    )
    remote["https://mine.test/catalog.yaml"] = _catalog(
        recipes=[{"name": "org/Mine", "title": "Mine"}]
    )

    config = await update_source_config(session, CATALOG_SOURCE_SPEC, upsert)

    assert config.changed is True
    custom = await CatalogSource.one_by_field(session, "name", "custom")
    document = catalog_recipes.load_recipe_document(custom.recipe_content)
    assert [r.name for r in document.recipes] == ["org/Mine"]

    # Dropping them from the catalog hands the recipes back to the platform.
    remote["https://mine.test/catalog.yaml"] = _catalog()
    config = await update_source_config(session, CATALOG_SOURCE_SPEC, upsert)
    assert config.changed is True
    custom = await CatalogSource.one_by_field(session, "name", "custom")
    assert custom.recipe_content is None


# --- managed in the UI --------------------------------------------------------------


def _variant(name, repo="org/A", **fields):
    return {
        "name": name,
        "backend": "vLLM",
        "repo_id": repo,
        "origin": {"source": "vllm-recipes"},
        **fields,
    }


@pytest.mark.asyncio
async def test_a_recipe_managed_in_the_ui_adds_its_configurations_to_the_models(
    session,
):
    platform = yaml.safe_dump(
        {
            "recipes": [
                {
                    "name": "org/A",
                    "title": "A",
                    "variants": [_variant("vllm:tp"), _variant("vllm:dep")],
                }
            ]
        }
    )
    await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, platform)
    )
    mine = {
        "name": "org/A",
        "title": "A",
        "variants": [
            _variant("vllm:dep", backend_parameters=["--max-num-seqs=64"]),
            _variant("mine:h20", origin={"source": "custom"}),
        ],
    }
    await CustomRecipe.create(session, CustomRecipe(name="org/A", recipe=mine))
    await CustomRecipe.create(
        session,
        CustomRecipe(
            name="org/B",
            recipe={
                "name": "org/B",
                "title": "B",
                "variants": [_variant("mine", "org/B")],
            },
        ),
    )

    await catalog_recipes.reconcile_recipe_entries(session)

    rows = {
        r.name: r
        for r in await CatalogModelEntry.all_by_field(session, "kind", KIND_RECIPE)
    }
    variants = {v["name"]: v for v in rows["org/A"].payload["variants"]}
    # The platform's configuration it does not name stays; one it names is its.
    assert set(variants) == {"vllm:tp", "vllm:dep", "mine:h20"}
    assert variants["vllm:dep"]["backend_parameters"] == ["--max-num-seqs=64"]
    assert variants["vllm:dep"]["verification"] == "custom-provided"
    assert "verification" not in variants["vllm:tp"]
    assert rows["org/A"].source_name == "builtin"
    # A model no other recipe has is a recipe of its own.
    assert rows["org/B"].source_name == catalog_recipes.CUSTOM_RECIPES_SOURCE_NAME


@pytest.mark.asyncio
async def test_a_recipe_managed_in_the_ui_joins_the_recipe_listing_its_checkpoint(
    session,
):
    platform = yaml.safe_dump(
        {
            "recipes": [
                {
                    "name": "org/A",
                    "title": "A",
                    "models": [{"repo_id": "org/A"}, {"repo_id": "org/A-FP8"}],
                    "variants": [_variant("vllm:tp")],
                }
            ]
        }
    )
    await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, platform)
    )
    await CustomRecipe.create(
        session,
        CustomRecipe(
            name="org/A-FP8",
            recipe={
                "name": "org/A-FP8",
                "title": "A-FP8",
                "variants": [_variant("mine", "org/A-FP8")],
            },
        ),
    )

    await catalog_recipes.reconcile_recipe_entries(session)

    (row,) = await CatalogModelEntry.all_by_field(session, "kind", KIND_RECIPE)
    assert row.name == "org/A"
    assert row.payload["title"] == "A"
    assert [v["name"] for v in row.payload["variants"]] == ["vllm:tp", "mine"]


@pytest.mark.asyncio
async def test_removing_a_recipe_managed_in_the_ui_restores_the_platforms(session):
    platform = yaml.safe_dump(
        {
            "recipes": [
                {"name": "org/A", "title": "A", "variants": [_variant("vllm:tp")]}
            ]
        }
    )
    await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, platform)
    )
    mine = await CustomRecipe.create(
        session,
        CustomRecipe(
            name="org/A",
            recipe={"name": "org/A", "title": "A", "variants": [_variant("mine")]},
        ),
    )
    await catalog_recipes.reconcile_recipe_entries(session)

    await mine.delete(session)
    await catalog_recipes.reconcile_recipe_entries(session)

    (row,) = await CatalogModelEntry.all_by_field(session, "kind", KIND_RECIPE)
    assert [v["name"] for v in row.payload["variants"]] == ["vllm:tp"]
