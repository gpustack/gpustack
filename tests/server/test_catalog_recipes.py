import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest
import pytest_asyncio
import yaml
from sqlalchemy import text, update as sa_update
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.routes.model_sets import CATALOG_SOURCE_SPEC
from gpustack.schemas.catalog_source import (
    KIND_MODEL_SET,
    KIND_RECIPE,
    CatalogModelEntry,
    CatalogSource,
    layers_on_platform,
    normalize_catalog_yaml,
    payload_digest,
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
    catalog_recipes._documents.clear()
    recipe_service._index_cache.clear()
    recipe_service._org_indexes.clear()
    yield
    catalog_recipes._reconciled.clear()
    catalog_recipes._documents.clear()
    recipe_service._index_cache.clear()
    recipe_service._org_indexes.clear()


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


def test_a_catalog_holds_its_recipes_to_their_schema():
    # Strict, a field the schema does not know is named, a variant's too.
    for recipe in (
        {"name": "org/A", "title": "A", "titel": "A"},
        {
            "name": "org/A",
            "title": "A",
            "variants": [
                {
                    "name": "v",
                    "backend": "vLLM",
                    "repo_id": "org/A",
                    "origin": {"source": "vllm-recipes"},
                    "bakend": "vLLM",
                }
            ],
        },
    ):
        with pytest.raises(ValueError, match="unknown catalog field"):
            normalize_catalog_yaml(_catalog(recipes=[recipe]), strict=True)
    # A document whose recipes are all unreadable is not one listing none.
    with pytest.raises(ValueError, match="none of the records"):
        normalize_catalog_yaml(yaml.safe_dump({"recipes": [{"name": "org/A"}]}))
    # An icon is shown as an image: one that can carry script is refused.
    with pytest.raises(ValueError, match="active content"):
        normalize_catalog_yaml(
            _catalog(recipes=[{"name": "org/A", "title": "A", "icon": "javascript:x"}]),
            strict=True,
        )


@pytest.mark.parametrize("strict", [True, False])
def test_a_catalog_must_publish_a_valid_recipe_document(strict):
    recipe = {"name": "org/A", "title": "A", "variants": [_variant("x")]}
    with pytest.raises(ValueError, match="unique"):
        normalize_catalog_yaml(_catalog(recipes=[recipe, recipe]), strict=strict)

    recipe["variants"].append(_variant("x"))
    with pytest.raises(ValueError, match="duplicate configuration"):
        normalize_catalog_yaml(_catalog(recipes=[recipe]), strict=strict)


def _pd_document(vendors):
    variant = _variant(
        "pd",
        disaggregation={
            "mode": "vllm-ascend-mooncake",
            "roles": [{"name": "prefill"}, {"name": "decode"}],
        },
        gpu_filters={"vendor": vendors},
    )
    return _catalog(recipes=[{"name": "org/A", "title": "A", "variants": [variant]}])


@pytest.mark.asyncio
async def test_inline_and_standalone_recipes_must_share_a_vendor_with_the_mode():
    incompatible = normalize_catalog_yaml(_pd_document(["nvidia"]), strict=True)
    with pytest.raises(ValueError, match="vendor"):
        await catalog_recipes.inline_recipe_fields(incompatible)
    with pytest.raises(ValueError, match="vendor"):
        catalog_recipes.load_recipe_document(incompatible)

    compatible = normalize_catalog_yaml(_pd_document(["nvidia", "Ascend"]), strict=True)
    fields = await catalog_recipes.inline_recipe_fields(compatible)
    assert catalog_recipes.load_recipe_document(fields["recipe_content"]).recipes


def test_parsing_a_recipe_does_not_require_the_deployment_catalog(monkeypatch):
    from gpustack.validation import recipe_disaggregation

    def unavailable():
        raise recipe_disaggregation.PDModeCatalogError("missing")

    monkeypatch.setattr(recipe_disaggregation, "load_pd_mode_catalog", unavailable)
    content = normalize_catalog_yaml(_pd_document("ascend"), strict=True)
    with pytest.raises(ValueError, match="PD mode catalog is unavailable"):
        catalog_recipes.load_recipe_document(content)


def test_a_catalog_whose_recipes_are_all_unreadable_lists_none():
    content = normalize_catalog_yaml(
        _catalog(model_sets=[{"name": "Set"}], recipes=[{"name": "org/A"}])
    )

    # None listed, rather than an empty list replacing the platform's.
    assert "recipes" not in yaml.safe_load(content)


def test_a_catalog_says_whether_it_includes_the_platform_s_entries():
    assert layers_on_platform(LAYERED)
    # Left out, it replaces them, and the normalized text does not name it.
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
    raw = catalog_recipes.read_packaged_recipes()
    assert len(raw.encode("utf-8")) <= core_module.MAX_SOURCE_BYTES
    assert catalog_recipes.load_recipe_document(raw).recipes


@pytest.mark.asyncio
async def test_a_start_unable_to_read_the_packaged_recipes_keeps_the_ones_it_had(
    session, monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from gpustack.server import controllers

    @asynccontextmanager
    async def this_session():
        yield session

    monkeypatch.setattr(controllers, "async_session", this_session)
    catalog_file = tmp_path / "model-catalog.yaml"
    catalog_file.write_text(_catalog())
    controller = controllers.CatalogSourceController(
        SimpleNamespace(model_catalog_file=str(catalog_file))
    )
    await controller._seed_builtin_source()
    had = (await CatalogSource.one_by_field(session, "name", "builtin")).recipe_content

    def unreadable():
        raise ValueError("unreadable")

    # An upgrade ships a catalog that moved, beside recipes it cannot read.
    catalog_file.write_text(_catalog(model_sets=[{"name": "New"}]))
    monkeypatch.setattr(controllers, "read_packaged_recipes", unreadable)
    await controller._seed_builtin_source()

    seeded = await CatalogSource.one_by_field(session, "name", "builtin")
    assert "New" in seeded.content
    assert had and seeded.recipe_content == had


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
@pytest.mark.asyncio
async def test_the_recipes_in_service_follow_the_catalog_s_order(sources, expected):
    layers = await catalog_recipes.recipe_layers(sources)
    assert [s.recipe_content for s in layers] == expected


@pytest.mark.asyncio
async def test_a_catalog_including_the_platform_s_entries_is_merged_over_it():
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

    async def merged(*sources):
        return [c.name for c in await catalog_recipes.catalog_source_contents(sources)]

    assert await merged(builtin, official, replacing) == ["custom"]
    # Beneath one including the platform's entries, the official catalog...
    assert await merged(builtin, official, layered) == ["official", "custom"]
    # ... or the packaged one, while no official catalog has been fetched.
    assert await merged(builtin, unfetched, layered) == ["builtin", "custom"]


@pytest.mark.asyncio
async def test_a_catalog_is_read_for_the_platform_s_entries_once_per_content(
    monkeypatch,
):
    catalog_recipes._layered_by_content.clear()
    reads = []

    def counted(content):
        reads.append(content)
        return layers_on_platform(content)

    monkeypatch.setattr(catalog_recipes, "layers_on_platform", counted)
    layered = _source("custom", SourceTypeEnum.FILE, content=LAYERED)

    for _ in range(3):
        await catalog_recipes.catalog_source_contents([layered])
    assert len(reads) == 1

    replacing = _source(
        "custom", SourceTypeEnum.FILE, content=normalize_catalog_yaml(_catalog())
    )
    await catalog_recipes.catalog_source_contents([replacing])
    assert len(reads) == 2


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

    await reconcile_catalog(
        session, await catalog_recipes.catalog_source_contents(sources)
    )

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


@pytest.mark.asyncio
async def test_the_recipe_index_reads_the_catalog_again_only_once_it_changed(
    session, monkeypatch
):
    await CatalogModelEntry.create(
        session,
        CatalogModelEntry(kind=KIND_MODEL_SET, name="Set", payload={"name": "Set"}),
    )
    read = CatalogModelEntry.all_by_fields
    reads = []

    async def counted(session, fields):
        reads.append(fields)
        return await read(session, fields)

    monkeypatch.setattr(CatalogModelEntry, "all_by_fields", counted)

    first = await recipe_service.load_recipe_index(session)
    assert await recipe_service.load_recipe_index(session) is first
    assert len(reads) == 1

    await CatalogModelEntry.create(
        session,
        CatalogModelEntry(kind=KIND_MODEL_SET, name="Other", payload={"name": "Other"}),
    )
    assert await recipe_service.load_recipe_index(session) is not first
    assert len(reads) == 2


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


async def _org_scenario(session):
    """The platform's recipe of org/A, beside Org 7's own configuration for
    it and its own recipe of org/B."""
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
    for name, variant in (
        ("org/A", _variant("mine")),
        ("org/B", _variant("b", "org/B")),
    ):
        await CustomRecipe.create(
            session,
            CustomRecipe(
                name=name,
                recipe={"name": name, "title": name, "variants": [variant]},
                owner_principal_id=7,
            ),
        )
    await catalog_recipes.reconcile_recipe_entries(session)


def _variant_names(index, rid):
    recipe = index.recipes.get(rid)
    return [v.name for v in recipe.variants] if recipe else None


@pytest.mark.asyncio
async def test_an_org_s_recipes_are_seen_by_the_org_alone(session):
    await _org_scenario(session)

    platform = await recipe_service.load_recipe_index(session)
    mine = await recipe_service.load_recipe_index(session, 7)
    other = await recipe_service.load_recipe_index(session, 8)

    assert _variant_names(mine, "org--a") == ["vllm:tp", "mine"]
    assert _variant_names(mine, "org--b") == ["b"]
    # The platform's, and so every other Org's, are as the documents have them.
    assert _variant_names(platform, "org--a") == ["vllm:tp"]
    assert "org--b" not in platform.recipes
    assert other is platform
    # Nothing of an Org's is written where every Org reads.
    assert set(await _recipe_rows(session)) == {"org/A"}


@pytest.mark.asyncio
async def test_an_org_s_view_follows_its_recipes(session):
    await _org_scenario(session)
    first = await recipe_service.load_recipe_index(session, 7)
    assert await recipe_service.load_recipe_index(session, 7) is first

    mine, _ = sorted(
        await CustomRecipe.all_by_field(session, "owner_principal_id", 7),
        key=lambda r: r.name,
    )
    await mine.update(
        session,
        {"recipe": {"name": "org/A", "title": "A", "variants": [_variant("again")]}},
    )

    assert _variant_names(
        await recipe_service.load_recipe_index(session, 7), "org--a"
    ) == ["vllm:tp", "again"]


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


@pytest.mark.asyncio
async def test_the_recipe_index_follows_a_record_another_catalog_now_carries(session):
    payload = {"name": "Set"}
    entry = await CatalogModelEntry.create(
        session,
        CatalogModelEntry(
            kind=KIND_MODEL_SET,
            name="Set",
            payload=payload,
            payload_hash=payload_digest(payload),
        ),
    )
    first = await recipe_service.load_recipe_index(session)

    # An admin's catalog carries the same set: the row keeps its payload.
    await entry.update(
        session, {"source_name": "custom", "source_type": SourceTypeEnum.FILE}
    )

    assert await recipe_service.load_recipe_index(session) is not first


@pytest.mark.asyncio
async def test_the_recipe_index_reads_the_backends_again_only_once_they_changed(
    session, monkeypatch
):
    revision = ["a"]

    async def current_revision():
        return revision[0]

    monkeypatch.setattr(
        recipe_service, "evaluation_defaults_revision", current_revision
    )
    load = recipe_service.load_backend_catalog
    loads = []

    async def counted(session, owner):
        loads.append(owner)
        return await load(session, owner)

    monkeypatch.setattr(recipe_service, "load_backend_catalog", counted)

    first = await recipe_service.load_recipe_index(session)
    assert await recipe_service.load_recipe_index(session) is first
    assert len(loads) == 1

    # A backend written, here or on another server.
    revision[0] = "b"
    await recipe_service.load_recipe_index(session)
    assert len(loads) == 2

    # The runner overrides a source refresh replaced.
    await RunnerOverrideEntry.create(
        session,
        RunnerOverrideEntry(
            backend="cuda",
            service="vllm",
            service_version="0.99.0",
            docker_image="gpustack/runner:cuda-vllm0.99.0",
        ),
    )
    await recipe_service.load_recipe_index(session)
    assert len(loads) == 3


@pytest.mark.asyncio
async def test_the_recipe_index_tells_a_changed_row_by_its_payload_not_its_time(
    session,
):
    entry = await CatalogModelEntry.create(
        session,
        CatalogModelEntry(kind=KIND_MODEL_SET, name="Set", payload={"name": "Set"}),
    )
    first = await recipe_service.load_recipe_index(session)
    saved = entry.updated_at

    payload = {"name": "Set", "description": "Changed"}
    await entry.update(
        session, {"payload": payload, "payload_hash": payload_digest(payload)}
    )
    # Changed within the second: MySQL keeps its updated_at as it was.
    await session.exec(
        sa_update(CatalogModelEntry)
        .where(CatalogModelEntry.id == entry.id)
        .values(updated_at=saved)
    )
    await session.commit()

    assert await recipe_service.load_recipe_index(session) is not first


@pytest.mark.asyncio
async def test_a_recipe_moving_to_a_source_of_another_kind_is_restamped(session):
    await CatalogSource.create(
        session, _source("catalog", SourceTypeEnum.BUILTIN, _recipes("A"))
    )
    await catalog_recipes.reconcile_recipe_entries(session)
    source = await CatalogSource.one_by_field(session, "name", "catalog")
    await source.update(session, {"source_type": SourceTypeEnum.OFFICIAL})

    await catalog_recipes.reconcile_recipe_entries(session)

    (row,) = (await _recipe_rows(session)).values()
    assert row.source_type == SourceTypeEnum.OFFICIAL


@pytest.mark.asyncio
async def test_a_recipe_row_another_server_wrote_meanwhile_is_rewritten(
    session, monkeypatch
):
    await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, _recipes("A"))
    )
    # Written by another server between this one's read and its write.
    await CatalogModelEntry.create(
        session, CatalogModelEntry(kind=KIND_RECIPE, name="org/A", payload={})
    )
    read = CatalogModelEntry.all_by_field
    reads = []

    async def unseen_once(session, field, value):
        reads.append(value)
        return [] if len(reads) == 1 else await read(session, field, value)

    monkeypatch.setattr(CatalogModelEntry, "all_by_field", unseen_once)

    await catalog_recipes.reconcile_recipe_entries(session)

    monkeypatch.setattr(CatalogModelEntry, "all_by_field", read)
    (row,) = (await _recipe_rows(session)).values()
    assert row.payload == {"name": "org/A", "title": "A"}


@pytest.mark.asyncio
async def test_rows_another_server_rewrote_are_rewritten_by_this_one(session):
    await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, _recipes("A"))
    )
    await catalog_recipes.reconcile_recipe_entries(session)
    as_this_server_left_them = dict(catalog_recipes._reconciled)

    # Another server adds a recipe managed in the UI, and rewrites the rows.
    mine = await CustomRecipe.create(
        session,
        CustomRecipe(
            name="org/X",
            recipe={
                "name": "org/X",
                "title": "X",
                "variants": [_variant("x", "org/X")],
            },
        ),
    )
    await catalog_recipes.reconcile_recipe_entries(session)
    # This one, which last saw it absent, takes it out again.
    catalog_recipes._reconciled.update(as_this_server_left_them)
    await mine.delete(session)
    await catalog_recipes.reconcile_recipe_entries(session)

    assert set(await _recipe_rows(session)) == {"org/A"}


@pytest.mark.asyncio
async def test_concurrent_rewrites_in_one_server_take_turns(session, monkeypatch):
    await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, _recipes("A"))
    )
    rewrite = catalog_recipes._rewrite_recipe_entries
    running = []

    async def watched(session):
        assert not running
        running.append(True)
        await asyncio.sleep(0)
        await rewrite(session)
        running.pop()

    monkeypatch.setattr(catalog_recipes, "_rewrite_recipe_entries", watched)

    async with _session() as other:
        await CatalogSource.create(
            other, _source("builtin", SourceTypeEnum.BUILTIN, _recipes("A"))
        )
        await asyncio.gather(
            catalog_recipes.reconcile_recipe_entries(session),
            catalog_recipes.reconcile_recipe_entries(other),
        )


@pytest.mark.asyncio
async def test_a_recipe_managed_in_the_ui_is_told_changed_by_what_it_holds(session):
    mine = await CustomRecipe.create(
        session,
        CustomRecipe(
            name="org/A",
            recipe={"name": "org/A", "title": "A", "variants": [_variant("one")]},
        ),
    )
    await catalog_recipes.reconcile_recipe_entries(session)
    saved = mine.updated_at

    # Saved again within the second: MySQL keeps its updated_at as it was.
    await mine.update(
        session,
        {"recipe": {"name": "org/A", "title": "A", "variants": [_variant("two")]}},
    )
    await session.exec(
        sa_update(CustomRecipe)
        .where(CustomRecipe.id == mine.id)
        .values(updated_at=saved)
    )
    await session.commit()
    await catalog_recipes.reconcile_recipe_entries(session)

    (row,) = (await _recipe_rows(session)).values()
    assert [v["name"] for v in row.payload["variants"]] == ["two"]


@pytest.mark.asyncio
async def test_recipes_managed_in_the_ui_join_one_recipe_in_the_order_of_their_names(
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
    for name in ("org/Z", "org/A-FP8"):
        await CustomRecipe.create(
            session,
            CustomRecipe(
                name=name,
                recipe={
                    "name": name,
                    "title": name,
                    "variants": [_variant(name, "org/A-FP8")],
                },
            ),
        )

    await catalog_recipes.reconcile_recipe_entries(session)

    (row,) = (await _recipe_rows(session)).values()
    assert [v["name"] for v in row.payload["variants"]] == [
        "vllm:tp",
        "org/A-FP8",
        "org/Z",
    ]


async def _names_ignore_case(session):
    """Compare recipe names as MySQL's unique key does, case-insensitively."""
    await session.exec(
        text(
            "CREATE UNIQUE INDEX uix_recipe_name_nocase "
            "ON catalog_model_entries (kind, name COLLATE NOCASE)"
        )
    )
    await session.commit()


@pytest.mark.asyncio
async def test_a_recipe_renamed_by_case_is_rewritten_where_names_ignore_case(session):
    await _names_ignore_case(session)
    builtin = await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, _recipes("deepseek-v3"))
    )
    await catalog_recipes.reconcile_recipe_entries(session)

    renamed = _recipes("DeepSeek-V3")
    await builtin.update(
        session,
        {"recipe_content": renamed, "recipe_content_hash": sha256_of(renamed)},
    )
    await catalog_recipes.reconcile_recipe_entries(session)

    assert set(await _recipe_rows(session)) == {"org/DeepSeek-V3"}


@pytest.mark.asyncio
async def test_local_paths_are_distinct_even_where_row_names_ignore_case(session):
    await _names_ignore_case(session)
    paths = {"/models/Alpha", "/models/alpha"}
    for path in paths:
        recipe = {
            "name": path,
            "title": "Alpha",
            "variants": [
                _variant(
                    "local", path, source="local_path", origin={"source": "custom"}
                )
            ],
        }
        await CustomRecipe.create(session, CustomRecipe(name=path, recipe=recipe))
        await catalog_recipes.reconcile_recipe_entries(session)

    rows = await _recipe_rows(session)
    assert {row.payload["name"] for row in rows.values()} == paths
    index = await recipe_service.load_recipe_index(session)
    for path in paths:
        assert index.recipes[recipe_service.recipe_id(path)].name == path


@pytest.mark.asyncio
async def test_of_recipes_named_alike_but_for_case_the_first_is_kept(session):
    await _names_ignore_case(session)
    await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, _recipes("A"))
    )
    await CustomRecipe.create(
        session,
        CustomRecipe(
            name="org/a",
            recipe={
                "name": "org/a",
                "title": "a",
                "variants": [_variant("x", "org/X")],
            },
        ),
    )

    await catalog_recipes.reconcile_recipe_entries(session)

    assert set(await _recipe_rows(session)) == {"org/A"}


@pytest.mark.asyncio
async def test_a_recipe_document_is_parsed_once_however_often_the_rows_are_rewritten(
    session, monkeypatch
):
    load = catalog_recipes.load_recipe_document
    parsed = []

    def counted(raw):
        parsed.append(raw)
        return load(raw)

    monkeypatch.setattr(catalog_recipes, "load_recipe_document", counted)
    await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, _recipes("A"))
    )
    await catalog_recipes.reconcile_recipe_entries(session)

    # A recipe managed in the UI written: the rows are rewritten.
    await CustomRecipe.create(
        session,
        CustomRecipe(
            name="org/X",
            recipe={
                "name": "org/X",
                "title": "X",
                "variants": [_variant("x", "org/X")],
            },
        ),
    )
    await catalog_recipes.reconcile_recipe_entries(session)

    assert set(await _recipe_rows(session)) == {"org/A", "org/X"}
    assert len(parsed) == 1


@pytest.mark.asyncio
async def test_legacy_stored_inline_custom_recipe_does_not_block_reconcile(session):
    legacy_raw = yaml.safe_dump(
        {
            "recipes": [
                {
                    "name": "org/Legacy",
                    "title": "Legacy",
                    "variants": [
                        {
                            "name": "legacy-custom",
                            "backend": "Custom",
                            "repo_id": "org/Legacy",
                            "deployment": {"image_name": "repo/custom:v1"},
                            "origin": {"source": "custom-catalog"},
                        }
                    ],
                }
            ]
        },
        sort_keys=False,
    )
    await CatalogSource.create(
        session, _source("legacy", SourceTypeEnum.FILE, legacy_raw)
    )
    await CustomRecipe.create(
        session,
        CustomRecipe(
            name="org/New",
            recipe={
                "name": "org/New",
                "title": "New",
                "variants": [_variant("v", "org/New")],
            },
        ),
    )
    await catalog_recipes.reconcile_recipe_entries(session, pending_write=True)
    rows = await _recipe_rows(session)
    assert {"org/Legacy", "org/New"}.issubset(rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", [None, 7])
async def test_one_s_own_configuration_is_offered_whatever_version_it_names(
    session, owner
):
    # As one for a backend of an Org's own, or a version GPUStack deprecated:
    # no backend version of the platform's satisfies it.
    pinned = _variant(
        "pinned",
        "org/B",
        backend_version="==b5000",
        hardware={"id": "h200", "label": "H200", "vendor": "nvidia"},
    )
    await CustomRecipe.create(
        session,
        CustomRecipe(
            name="org/B",
            recipe={"name": "org/B", "title": "B", "variants": [pinned]},
            owner_principal_id=owner,
        ),
    )
    await catalog_recipes.reconcile_recipe_entries(session)

    index = await recipe_service.load_recipe_index(session, owner)

    assert _variant_names(index, "org--b") == ["pinned"]


@pytest.mark.asyncio
async def test_an_org_s_view_leaves_the_titles_every_org_sees_as_they_are(session):
    # A catalog model of two checkpoints alike but for their publisher: the
    # platform's recipe of one, and an Org's own of the other, join it.
    specs = [
        {"source": "huggingface", "huggingface_repo_id": repo, "mode": "standard"}
        for repo in ("org/A", "mirror/A")
    ]
    payload = {"name": "A", "specs": specs}
    await CatalogModelEntry.create(
        session,
        CatalogModelEntry(
            kind=KIND_MODEL_SET,
            name="A",
            payload=payload,
            payload_hash=payload_digest(payload),
        ),
    )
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
    await catalog_recipes.reconcile_recipe_entries(session)
    await CustomRecipe.create(
        session,
        CustomRecipe(
            name="mirror/A",
            recipe={
                "name": "mirror/A",
                "title": "A",
                "variants": [_variant("mirror", "mirror/A")],
            },
            owner_principal_id=7,
        ),
    )

    def titles(index):
        return [(v.name, v.title) for v in index.recipes["a"].variants]

    seen = titles(await recipe_service.load_recipe_index(session))
    mine = titles(await recipe_service.load_recipe_index(session, 7))

    # The Org's view tells the two apart; every other view is as it was.
    assert len({title for _, title in mine}) == len(mine)
    assert titles(await recipe_service.load_recipe_index(session)) == seen


@pytest.mark.asyncio
async def test_reads_arriving_while_the_index_is_built_wait_for_it(
    session, monkeypatch
):
    read = recipe_service._read_recipes
    reads = []

    def counted_read(payloads):
        reads.append(payloads)
        return read(payloads)

    monkeypatch.setattr(recipe_service, "_read_recipes", counted_read)
    build = recipe_service.RecipeIndex.build
    builds = []

    def counted(*args):
        builds.append(args)
        return build(*args)

    monkeypatch.setattr(recipe_service.RecipeIndex, "build", counted)
    await CatalogSource.create(
        session, _source("builtin", SourceTypeEnum.BUILTIN, _recipes("A"))
    )
    await catalog_recipes.reconcile_recipe_entries(session)

    async with _session() as other:
        await CatalogSource.create(
            other, _source("builtin", SourceTypeEnum.BUILTIN, _recipes("A"))
        )
        await catalog_recipes.reconcile_recipe_entries(other)
        first, second = await asyncio.gather(
            recipe_service.load_recipe_index(session),
            recipe_service.load_recipe_index(other),
        )

    assert first is second
    assert len(reads) == 1
    assert len(builds) == 1
