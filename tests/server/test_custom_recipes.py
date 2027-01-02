from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
import yaml

from gpustack.api.tenant import TenantContext
from gpustack.schemas.catalog_source import CatalogModelEntry, CatalogSource
from gpustack.schemas.custom_recipes import (
    CustomRecipe,
    CustomRecipeImportRequest,
    CustomRecipeIn,
    RecipeVariantRef,
)
from gpustack.schemas.models import SourceEnum
from gpustack.schemas.recipes import (
    Recipe,
    RecipeNote,
    RecipeVariant,
    RecipeVerificationEnum,
)
from gpustack.server import custom_recipes as service
from gpustack.server.recipes import RecipeIndex, render_variant
from gpustack.utils.recipes import model_fingerprint

CONFIG = {
    "architectures": ["NewForCausalLM"],
    "model_type": "new",
    "hidden_size": 4096,
    "num_hidden_layers": 32,
}

FP8_CONFIG = {**CONFIG, "quantization_config": {"quant_method": "fp8"}}


def variant(name, repo="org/New-8B", **fields):
    return {"name": name, "backend": "vLLM", "repo_id": repo, **fields}


def recipe_in(*variants, name="org/New-8B"):
    return CustomRecipeIn(name=name, title="New-8B", variants=list(variants))


def tenant(org=None, admin=False):
    """The context of an Org's owner, or of an admin acting in ``org``, or
    in none."""
    from gpustack.schemas.principals import OrgRole, PrincipalType

    user = MagicMock(id=99, is_admin=admin, kind=PrincipalType.USER)
    return TenantContext(
        user=user,
        is_platform_admin=admin,
        current_principal_id=org,
        org_role=None if admin else OrgRole.OWNER,
    )


@pytest.fixture(autouse=True)
def configs(monkeypatch):
    """``config.json`` as the hub would answer, per repository, and the
    server's or a worker's disk, per directory; another file by its path in
    the repository or directory."""
    served = {"org/New-8B": CONFIG, "/models/new-8b-fp8": FP8_CONFIG}

    async def read(
        source, workers, filename="config.json", *, allow_server_local_path=False
    ):
        where = source.local_path or source.huggingface_repo_id
        return served.get(where if filename == "config.json" else f"{where}/{filename}")

    monkeypatch.setattr(service, "read_model_file", read)
    return served


@pytest.mark.asyncio
async def test_a_local_copy_modelslim_quantized_is_stored_as_quantized(configs):
    configs["/models/new-8b-w8a8"] = CONFIG
    configs["/models/new-8b-w8a8/quant_model_description.json"] = {
        "model_quant_type": "W8A8_DYNAMIC"
    }

    recipe = await service.prepare_custom_recipe(
        recipe_in(variant("mine:w8a8", repo="/models/new-8b-w8a8", source="local_path"))
    )

    (model,) = recipe.models
    assert model.quantization_key == "modelslim:w8a8_dynamic"
    assert recipe.variants[0].quantization_key == "modelslim:w8a8_dynamic"


@pytest.mark.asyncio
async def test_a_submitted_recipe_is_stored_as_custom_and_identifiable():
    recipe = await service.prepare_custom_recipe(
        recipe_in(variant("mine:h20"), variant("mine:fp8", repo="org/New-8B-FP8"))
    )

    assert {v.origin.source for v in recipe.variants} == {"custom"}
    assert {v.verification for v in recipe.variants} == {
        RecipeVerificationEnum.CUSTOM_PROVIDED
    }
    models = {m.repo_id: m for m in recipe.models}
    assert models["org/New-8B"].fingerprint == model_fingerprint(CONFIG)
    # Unreadable: matched by repository alone.
    assert models["org/New-8B-FP8"].fingerprint is None


@pytest.mark.asyncio
async def test_a_checkpoint_is_identified_from_its_local_path_where_one_is_given():
    recipe_in_ = recipe_in(variant("mine:fp8", repo="org/New-8B-FP8"))
    recipe_in_.models = [
        {"repo_id": "org/New-8B-FP8", "local_path": "/models/new-8b-fp8"}
    ]

    recipe = await service.prepare_custom_recipe(recipe_in_)

    (model,) = recipe.models
    assert model.fingerprint == model_fingerprint(FP8_CONFIG)
    assert model.local_path == "/models/new-8b-fp8"


@pytest.mark.asyncio
async def test_a_checkpoint_known_by_its_local_copy_alone_is_read_where_it_is():
    local = variant("mine", repo="/models/new-8b-fp8", source="local_path")

    recipe = await service.prepare_custom_recipe(
        recipe_in(local, name="/models/new-8b-fp8")
    )

    (model,) = recipe.models
    assert model.repo_id == model.local_path == "/models/new-8b-fp8"
    assert model.fingerprint == model_fingerprint(FP8_CONFIG)
    assert recipe.variants[0].quantization_key == "fp8"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "repo, source, models",
    [
        (
            "org/New-8B",
            "huggingface",
            [{"repo_id": "org/New-8B", "local_path": "/models/absent"}],
        ),
        ("/models/absent", "local_path", []),
    ],
)
async def test_a_local_path_that_cannot_be_read_is_refused(repo, source, models):
    recipe_in_ = recipe_in(variant("mine", repo=repo, source=source))
    recipe_in_.models = models

    with pytest.raises(
        ValueError, match="no config.json could be read at /models/absent"
    ):
        await service.prepare_custom_recipe(recipe_in_)


@pytest.mark.asyncio
async def test_a_checkpoint_no_configuration_deploys_is_dropped():
    recipe_in_ = recipe_in(variant("mine"))
    recipe_in_.models = [{"repo_id": "/models/old", "local_path": "/models/old"}]

    recipe = await service.prepare_custom_recipe(recipe_in_)

    assert [m.repo_id for m in recipe.models] == ["org/New-8B"]


@pytest.mark.parametrize(
    "variants, message",
    [
        ([variant("a"), variant("a")], "Two configurations are named a."),
        (
            [variant("pd", disaggregation={"mode": "nope", "roles": []})],
            "pd: unknown PD mode nope.",
        ),
        (
            [
                variant(
                    "pd",
                    disaggregation={
                        "mode": "vllm-nixl",
                        "roles": [{"name": "prefill"}],
                    },
                )
            ],
            "pd: needs one prefill and one decode role",
        ),
        (
            [
                variant(
                    "pd",
                    disaggregation={
                        "mode": "vllm-nixl",
                        "roles": [
                            {"name": "prefill"},
                            {"name": "decode"},
                            {"name": "router"},
                            {"name": "router"},
                        ],
                    },
                )
            ],
            "and at most one router",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_recipe_gpustack_could_not_deploy_as_written_is_refused(
    variants, message
):
    with pytest.raises(ValueError, match=message):
        await service.prepare_custom_recipe(recipe_in(*variants))


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"name": " "}, "names no model"),
        ({"title": " "}, "has no title"),
        ({"variants": []}, "has no configuration"),
    ],
)
@pytest.mark.asyncio
async def test_a_recipe_naming_no_model_title_or_configuration_is_refused(
    fields, message
):
    submitted = recipe_in(variant("mine")).model_copy(update=fields)
    with pytest.raises(ValueError, match=message):
        await service.prepare_custom_recipe(submitted)


@pytest.mark.asyncio
async def test_an_import_writes_all_of_its_recipes_or_none(monkeypatch, tmp_path):
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.routes import custom_recipes as routes
    from gpustack.schemas.custom_recipes import CustomRecipeImportRequest

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/db.sqlite")
    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all, tables=[CustomRecipe.__table__]
        )
    create = CustomRecipe.create

    async def failing_on_b(session, source, *args, **kwargs):
        if source.name == "org/B":
            raise RuntimeError("the database went away")
        return await create(session, source, *args, **kwargs)

    monkeypatch.setattr(CustomRecipe, "create", failing_on_b)
    monkeypatch.setattr(routes, "reconcile_recipe_entries", AsyncMock())
    content = yaml.safe_dump(
        {
            "recipes": [
                {"name": name, "title": name, "variants": [variant("v", name)]}
                for name in ("org/A", "org/B")
            ]
        }
    )

    async with AsyncSession(engine) as session:
        with pytest.raises(RuntimeError):
            await routes.import_custom_recipes(
                session,
                tenant(admin=True),
                CustomRecipeImportRequest(content=content),
            )
    async with AsyncSession(engine) as session:
        assert await CustomRecipe.all(session) == []
    await engine.dispose()


@pytest.mark.asyncio
async def test_a_disaggregated_recipe_may_add_to_the_router():
    roles = [
        {"name": "prefill"},
        {"name": "decode"},
        {"name": "router", "backend_parameters": ["--policy cache_aware"]},
    ]
    recipe = await service.prepare_custom_recipe(
        recipe_in(variant("pd", disaggregation={"mode": "vllm-nixl", "roles": roles}))
    )

    pd = recipe.variants[0].disaggregation
    assert [r.name for r in pd.members] == ["prefill", "decode"]
    assert pd.router.backend_parameters == ["--policy cache_aware"]


def platform_recipe():
    return Recipe(
        name="org/New-8B",
        title="New-8B",
        icon="/static/new.png",
        models=[{"repo_id": "org/New-8B"}],
        variants=[
            variant("vllm:tp", origin={"source": "vllm-recipes"}),
            variant("vllm:dep", origin={"source": "vllm-recipes"}),
        ],
    )


def recipe(name, *models, repo=None):
    return Recipe(
        name=name,
        title=name,
        models=list(models),
        variants=[variant("v", repo=repo or name, origin={"source": "custom"})],
    )


PLATFORM = {
    "org/New-8B": recipe(
        "org/New-8B",
        {"repo_id": "org/New-8B", "fingerprint": "base"},
        {"repo_id": "org/New-8B-FP8", "fingerprint": "base"},
    ),
    "org/New-8B-Reranker": recipe(
        "org/New-8B-Reranker",
        {"repo_id": "org/New-8B-Reranker", "fingerprint": "small"},
    ),
}


@pytest.mark.parametrize(
    "custom, expected",
    [
        # Of its name.
        (recipe("org/New-8B-Reranker"), "org/New-8B-Reranker"),
        # A checkpoint the model's recipe lists, under the checkpoint's name.
        (recipe("org/New-8B-FP8"), "org/New-8B"),
        # Built as the reranker is, as the model it was trained from is: not
        # the reranker.
        (
            recipe("org/Small", {"repo_id": "org/Small", "fingerprint": "small"}),
            "org/Small",
        ),
        (
            recipe("/data/v2", {"repo_id": "/data/v2", "fingerprint": "small"}),
            "/data/v2",
        ),
        # A model no recipe has.
        (recipe("org/Unknown"), "org/Unknown"),
    ],
)
def test_a_custom_recipe_joins_the_recipe_of_a_checkpoint_it_deploys(custom, expected):
    assert service.joined_recipe(custom, PLATFORM) == expected


def test_a_custom_recipe_joins_the_models_recipe_by_configuration():
    custom = Recipe(
        name="org/New-8B",
        title="Mine",
        models=[{"repo_id": "org/New-8B-FP8"}],
        variants=[
            variant("vllm:dep", origin={"source": "custom"}, env={"A": "1"}),
            variant("mine:h20", origin={"source": "custom"}),
        ],
    )

    merged = service.merge_custom_recipe(platform_recipe(), custom)

    assert [v.name for v in merged.variants] == ["vllm:tp", "vllm:dep", "mine:h20"]
    assert merged.variants[1].env == {"A": "1"}
    assert [m.repo_id for m in merged.models] == ["org/New-8B", "org/New-8B-FP8"]
    # The model's own details stay the recipe's.
    assert (merged.title, merged.icon) == ("New-8B", "/static/new.png")


def test_a_custom_recipe_adds_only_the_notes_its_recipe_lacks():
    shared = {"title": "Shared", "body": "Both say it."}
    base = platform_recipe().model_copy(update={"notes": [RecipeNote(**shared)]})
    custom = Recipe(
        name="org/New-8B",
        title="Mine",
        notes=[shared, {"title": "Mine", "body": "Only mine says it."}],
        variants=[variant("mine", origin={"source": "custom"})],
    )

    merged = service.merge_custom_recipe(base, custom)

    assert [n.title for n in merged.notes] == ["Shared", "Mine"]


def test_a_custom_recipe_identifies_a_checkpoint_its_base_could_not():
    custom = Recipe(
        name="org/New-8B",
        title="Mine",
        models=[
            {
                "repo_id": "org/New-8B",
                "local_path": "/models/new-8b",
                "fingerprint": "f",
                "quantization_key": "none",
            }
        ],
        variants=[variant("mine", origin={"source": "custom"})],
    )

    merged = service.merge_custom_recipe(platform_recipe(), custom)

    (model,) = merged.models
    assert (model.fingerprint, model.quantization_key) == ("f", "none")


def test_a_custom_recipe_of_a_model_without_one_is_its_recipe():
    custom = Recipe(
        name="org/Other",
        title="Other",
        variants=[variant("mine", repo="org/Other", origin={"source": "custom"})],
    )
    merged = service.merge_custom_recipe(None, custom)
    assert merged.name == "org/Other"
    assert merged.variants[0].verification == RecipeVerificationEnum.CUSTOM_PROVIDED


def test_custom_recipes_are_managed_by_org_owners():
    from gpustack.routes import custom_recipes as routes
    from gpustack.routes.routes import _org_management_only, tenant_routers

    (mount,) = [m for m in tenant_routers if m["router"] is routes.router]
    assert mount["dependencies"] == _org_management_only


@pytest.mark.asyncio
async def test_configurations_for_any_model_name_no_checkpoint_or_feature(configs):
    configs.clear()
    recipe = await service.prepare_custom_recipe(
        CustomRecipeIn(
            name="*",
            title="Any model",
            variants=[
                variant(
                    "team:h200",
                    repo="org/Ignored",
                    features=["tool_calling"],
                    default_features=["tool_calling"],
                )
            ],
        )
    )

    assert recipe.generic
    assert recipe.models == []
    (stored,) = recipe.variants
    assert (stored.repo_id, stored.features, stored.default_features) == ("", [], [])


@pytest.mark.asyncio
async def test_a_models_configuration_must_name_its_checkpoint():
    with pytest.raises(ValueError, match="mine: names no model to deploy."):
        await service.prepare_custom_recipe(recipe_in(variant("mine", repo=" ")))


def exportable_recipe():
    return Recipe(
        name="org/New-8B",
        title="New-8B",
        icon="/static/new.png",
        models=[
            {"repo_id": "org/New-8B", "fingerprint": "f"},
            {"repo_id": "org/New-8B-FP8", "local_path": "/models/new-8b-fp8"},
        ],
        features=[
            {"name": "tool_calling", "backend": "vLLM", "args": ["--tool"]},
            {"name": "reasoning", "backend": "SGLang", "args": ["--reason"]},
        ],
        strategies={"single_node_tp": "Tensor parallel", "dep": "Data parallel"},
        variants=[
            variant(
                "vllm:tp",
                origin={"source": "vllm-recipes"},
                verification="upstream-verified",
                title="New-8B · vLLM",
                strategy="single_node_tp",
                features=["tool_calling"],
            ),
            variant(
                "mine:fp8",
                repo="org/New-8B-FP8",
                origin={"source": "custom", "custom_recipe_id": 7},
            ),
            variant("sglang", backend="SGLang", origin={"source": "sgl-cookbook"}),
        ],
    )


def exported(refs, custom_names=None):
    index = RecipeIndex(recipes={"org/New-8B": exportable_recipe()})
    content, count = service.export_recipe_document(index, refs, custom_names)
    return yaml.safe_load(content), count


def test_configurations_export_with_what_they_use_and_nothing_the_server_derives():
    document, count = exported(
        [RecipeVariantRef(recipe_id="org/New-8B", name="vllm:tp")]
    )

    assert count == 1
    (recipe,) = document["recipes"]
    assert recipe == {
        "name": "org/New-8B",
        "title": "New-8B",
        "models": [{"repo_id": "org/New-8B", "fingerprint": "f"}],
        "features": [{"name": "tool_calling", "backend": "vLLM", "args": ["--tool"]}],
        "strategies": {"single_node_tp": "Tensor parallel"},
        "variants": [
            {
                "name": "vllm:tp",
                "backend": "vLLM",
                "repo_id": "org/New-8B",
                "strategy": "single_node_tp",
                "features": ["tool_calling"],
                # Its feature's default, written out: it named none of its own.
                "default_features": ["tool_calling"],
            }
        ],
    }


def test_default_export_includes_only_the_orgs_own_ui_configurations():
    recipe = exportable_recipe()
    # The platform's, made in the UI, which the Org sees beside its own.
    recipe.variants.append(
        RecipeVariant(
            **variant(
                "theirs:fp8",
                repo="org/New-8B-FP8",
                origin={"source": "custom", "custom_recipe_id": 8},
            )
        )
    )
    rows = [
        CustomRecipe(
            id=7,
            name="org/New-8B",
            # A name can also match an upstream variant in the visible index.
            recipe={
                "variants": [
                    variant("mine:fp8", repo="org/New-8B-FP8"),
                    variant("vllm:tp"),
                    variant("theirs:fp8", repo="org/New-8B-FP8"),
                ]
            },
        )
    ]
    index = RecipeIndex(recipes={"org/New-8B": recipe})
    content, count = service.export_recipe_document(
        index, None, service.custom_recipe_names(rows)
    )
    document = yaml.safe_load(content)

    assert count == 1
    (recipe,) = document["recipes"]
    assert [v["name"] for v in recipe["variants"]] == ["mine:fp8"]
    assert recipe["models"] == [
        {"repo_id": "org/New-8B-FP8", "local_path": "/models/new-8b-fp8"}
    ]


def test_one_made_in_the_ui_exports_under_the_custom_recipe_holding_it():
    rows = [
        CustomRecipe(
            id=7,
            name="org/New-8B-FP8",
            recipe={"variants": [variant("mine:fp8", repo="org/New-8B-FP8")]},
        )
    ]

    document, _ = exported(
        [
            RecipeVariantRef(recipe_id="org/New-8B", name="vllm:tp"),
            RecipeVariantRef(recipe_id="org/New-8B", name="mine:fp8"),
        ],
        service.custom_recipe_names(rows),
    )

    assert [
        (r["name"], [v["name"] for v in r["variants"]]) for r in document["recipes"]
    ] == [
        ("org/New-8B", ["vllm:tp"]),
        ("org/New-8B-FP8", ["mine:fp8"]),
    ]


def test_an_export_of_a_configuration_there_is_not_is_refused():
    with pytest.raises(ValueError, match="org/New-8B has no configuration gone."):
        exported([RecipeVariantRef(recipe_id="org/New-8B", name="gone")])


@pytest.mark.asyncio
async def test_an_exported_configuration_imports_as_ones_own():
    document, _ = exported(
        [
            RecipeVariantRef(recipe_id="org/New-8B", name="vllm:tp"),
            RecipeVariantRef(recipe_id="org/New-8B", name="mine:fp8"),
        ]
    )

    (recipe_in,) = service.read_recipe_import(yaml.safe_dump(document))
    recipe = await service.prepare_custom_recipe(recipe_in)

    assert [v.name for v in recipe.variants] == ["vllm:tp", "mine:fp8"]
    assert {v.origin.source for v in recipe.variants} == {"custom"}
    assert {v.verification for v in recipe.variants} == {
        RecipeVerificationEnum.CUSTOM_PROVIDED
    }


@pytest.mark.parametrize(
    "content, message",
    [
        ("recipes: [", "The document is not valid YAML"),
        ("name: !!int QAMARKER", "^The document is not valid YAML.$"),
        ("name: !!bool QAMARKER", "^The document is not valid YAML.$"),
        ("name: 2026-99-99", "^The document is not valid YAML.$"),
        ("schema_version: 1", "The document lists no recipes under recipes."),
        ("- name: org/New-8B", "The document lists no recipes under recipes."),
        (
            "recipes:\n- name: org/New-8B\n  variants: []",
            r"recipes\[0\] \(org/New-8B\) is not a recipe",
        ),
    ],
)
def test_a_document_that_is_not_one_of_recipes_is_refused(content, message):
    with pytest.raises(ValueError, match=message):
        service.read_recipe_import(content)


def test_an_import_replaces_configurations_of_the_same_name_and_adds_the_rest():
    base = CustomRecipeIn(
        name="org/New-8B",
        title="Mine",
        models=[{"repo_id": "org/New-8B", "local_path": "/old"}],
        variants=[variant("a", env={"A": "1"}), variant("b")],
    )
    incoming = CustomRecipeIn(
        name="org/New-8B",
        title="Theirs",
        models=[{"repo_id": "org/New-8B", "local_path": "/new"}],
        variants=[variant("b", env={"B": "2"}), variant("c")],
    )

    merged = service.merge_recipe_import(base, incoming)

    assert [(v.name, v.env) for v in merged.variants] == [
        ("a", {"A": "1"}),
        ("b", {"B": "2"}),
        ("c", {}),
    ]
    assert [m.local_path for m in merged.models] == ["/new"]
    assert merged.title == "Mine"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "models, source, reads_workers",
    [
        ([{"repo_id": "/models/mine", "local_path": "/models/mine"}], None, True),
        ([], SourceEnum.LOCAL_PATH, True),
        ([], None, False),
    ],
)
async def test_a_local_checkpoint_is_looked_for_on_the_workers(
    monkeypatch, models, source, reads_workers
):
    from gpustack.routes import custom_recipes as routes
    from gpustack.schemas.custom_recipes import CustomRecipeIn

    workers = AsyncMock(return_value=["worker"])
    prepare = AsyncMock(
        side_effect=lambda recipe, workers, allow_server_local_path=False: recipe
    )
    monkeypatch.setattr(routes, "cluster_workers", workers)
    monkeypatch.setattr(routes, "prepare_custom_recipe", prepare)
    fields = {"source": source} if source else {}
    recipe_in = CustomRecipeIn(
        name="mine",
        title="mine",
        models=models,
        variants=[
            {"name": "v", "backend": "vLLM", "repo_id": "/models/mine", **fields}
        ],
    )

    await routes._stored(None, tenant(admin=True), recipe_in)

    assert workers.await_count == int(reads_workers)
    assert prepare.await_args.args[1] == (["worker"] if reads_workers else [])
    assert prepare.await_args.kwargs["allow_server_local_path"] is True

    await routes._stored(None, tenant(7), recipe_in)
    assert prepare.await_args.kwargs["allow_server_local_path"] is False


@pytest_asyncio.fixture
async def db(tmp_path):
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/db.sqlite")
    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all,
            tables=[
                CustomRecipe.__table__,
                CatalogSource.__table__,
                CatalogModelEntry.__table__,
            ],
        )
    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session
    await engine.dispose()


@pytest.mark.asyncio
async def test_unreadable_source_leaves_platform_create_retryable(db):
    from gpustack.routes import custom_recipes as routes

    admin = tenant(admin=True)
    incoming = recipe_in(variant("shared"))
    await CatalogSource.create(
        db,
        CatalogSource(name="custom", enabled=True, recipe_content="recipes: invalid"),
    )
    with pytest.raises(ValueError, match="unreadable"):
        await routes.create_custom_recipe(db, admin, incoming)
    assert await CustomRecipe.all(db) == []
    assert await CatalogModelEntry.all(db) == []

    (source,) = await CatalogSource.all(db)
    await source.delete(db)
    created = await routes.create_custom_recipe(db, admin, incoming)
    (published,) = await CatalogModelEntry.all(db)
    assert published.payload["variants"][0]["origin"]["custom_recipe_id"] == created.id


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "update", "delete", "import"])
async def test_platform_write_rolls_back_on_publication_conflict(
    db, monkeypatch, operation
):
    from sqlalchemy.exc import IntegrityError
    from gpustack.api.exceptions import ConflictException
    from gpustack.routes import custom_recipes as routes

    admin = tenant(admin=True)
    incoming = recipe_in(variant("incoming"))
    if operation in ("update", "delete"):
        row = await routes.create_custom_recipe(
            db, admin, recipe_in(variant("original"))
        )

    # A competing publisher can cause a unique key conflict. Retrying
    # publication alone would acknowledge a rolled-back recipe write.
    conflict = AsyncMock(side_effect=IntegrityError("insert", {}, ValueError()))
    monkeypatch.setattr(
        CatalogModelEntry,
        "create" if operation in ("create", "import") else operation,
        conflict,
    )
    with pytest.raises(ConflictException):
        if operation == "create":
            await routes.create_custom_recipe(db, admin, incoming)
        elif operation == "update":
            await routes.update_custom_recipe(db, admin, row.id, incoming, row.revision)
        elif operation == "delete":
            await routes.delete_custom_recipe(db, admin, row.id, row.revision)
        else:
            content = yaml.safe_dump({"recipes": [incoming.model_dump(mode="json")]})
            await routes.import_custom_recipes(
                db, admin, CustomRecipeImportRequest(content=content)
            )

    conflict.assert_awaited_once()
    expected = ["original"] if operation in ("update", "delete") else []
    stored = await CustomRecipe.all(db)
    published = await CatalogModelEntry.all(db)
    assert [r.recipe["variants"][0]["name"] for r in stored] == expected
    assert [r.payload["variants"][0]["name"] for r in published] == expected


@pytest.mark.asyncio
async def test_an_org_owner_manages_the_org_s_recipes_alone(db, monkeypatch):
    from gpustack.api.exceptions import NotFoundException
    from gpustack.routes import custom_recipes as routes

    reconcile = AsyncMock()
    monkeypatch.setattr(routes, "reconcile_recipe_entries", reconcile)
    ours, theirs = tenant(7), tenant(8)

    mine = await routes.create_custom_recipe(db, ours, recipe_in(variant("mine")))
    # Another Org may write one of the same model: it is its own.
    await routes.create_custom_recipe(db, theirs, recipe_in(variant("theirs")))

    assert mine.owner_principal_id == 7
    assert [r.id for r in (await routes.list_custom_recipes(db, ours)).items] == [
        mine.id
    ]
    for act in (
        routes.get_custom_recipe(db, theirs, mine.id),
        routes.update_custom_recipe(
            db, theirs, mine.id, recipe_in(variant("x")), mine.revision
        ),
        routes.delete_custom_recipe(db, theirs, mine.id, mine.revision),
    ):
        with pytest.raises(NotFoundException):
            await act
    # An Org's join the platform's when it reads them: nothing is rewritten.
    reconcile.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_admin_acting_in_no_org_manages_the_platform_s_alone(db):
    from gpustack.routes import custom_recipes as routes

    await routes.create_custom_recipe(db, tenant(7), recipe_in(variant("org")))

    platform = await routes.create_custom_recipe(
        db, tenant(admin=True), recipe_in(variant("platform"))
    )

    assert platform.owner_principal_id is None
    assert await CatalogModelEntry.count(db) == 1
    listed = await routes.list_custom_recipes(db, tenant(admin=True))
    assert sorted(r.owner_principal_id or 0 for r in listed.items) == [0]
    # Acting in an Org, an admin manages that Org's.
    acting = await routes.list_custom_recipes(db, tenant(7, admin=True))
    assert [r.owner_principal_id for r in acting.items] == [7]


@pytest.mark.asyncio
async def test_a_local_checkpoint_is_looked_for_on_the_org_s_clusters_alone(tmp_path):
    """Workers on clusters shared with the Org via ClusterAccess are excluded
    from local-path checkpoint probing; only the Org's own workers are queried."""
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.routes import custom_recipes as routes
    from gpustack.schemas.workers import Worker, WorkerStateEnum

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/workers.sqlite")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all, tables=[Worker.__table__])

    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add_all(
            [
                Worker(
                    id=1,
                    name="org7-worker",
                    hostname="org7-host",
                    ip="10.0.0.1",
                    ifname="eth0",
                    port=10150,
                    worker_uuid="uuid-1",
                    cluster_id=10,
                    owner_principal_id=7,
                    state=WorkerStateEnum.READY,
                ),
                Worker(
                    id=2,
                    name="shared-platform-worker",
                    hostname="shared-platform-host",
                    ip="10.0.0.2",
                    ifname="eth0",
                    port=10150,
                    worker_uuid="uuid-2",
                    cluster_id=20,
                    owner_principal_id=1,
                    state=WorkerStateEnum.READY,
                ),
                Worker(
                    id=3,
                    name="other-org-shared-worker",
                    hostname="other-org-host",
                    ip="10.0.0.3",
                    ifname="eth0",
                    port=10150,
                    worker_uuid="uuid-3",
                    cluster_id=30,
                    owner_principal_id=8,
                    state=WorkerStateEnum.READY,
                ),
            ]
        )
        await session.commit()

        # Org 7 has ClusterAccess visibility on clusters 20 and 30, but only owns
        # cluster 10's worker.
        org7_ctx = tenant(7)
        org7_ctx.accessible_cluster_ids = {10, 20, 30}
        assert [w.id for w in await routes._visible_workers(session, org7_ctx)] == [1]

        # Platform admin acting in Org 7 is scoped to Org 7's workers; unscoped
        # platform admin sees all eligible workers.
        assert [
            w.id for w in await routes._visible_workers(session, tenant(7, admin=True))
        ] == [1]
        assert sorted(
            w.id for w in await routes._visible_workers(session, tenant(admin=True))
        ) == [1, 2, 3]

    await engine.dispose()


@pytest.mark.asyncio
async def test_non_admin_cannot_probe_server_local_path_in_custom_recipe(
    monkeypatch, tmp_path
):
    """Server-host local paths are readable only by platform admins; Org owners
    cannot probe local directories on the server host."""
    import json

    from gpustack.api.exceptions import BadRequestException
    from gpustack.routes import custom_recipes as routes
    from gpustack.server.recipes import read_model_file as real_read_model_file

    model_dir = tmp_path / "server-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")

    monkeypatch.setattr(service, "read_model_file", real_read_model_file)
    monkeypatch.setattr(routes, "cluster_workers", AsyncMock(return_value=[]))

    submitted = recipe_in(
        variant("local", repo=str(model_dir), source=SourceEnum.LOCAL_PATH),
        name=str(model_dir),
    )

    with pytest.raises(BadRequestException) as exc_info:
        await routes._stored(None, tenant(7), submitted)
    assert "no config.json could be read" in exc_info.value.message

    admin_stored = await routes._stored(None, tenant(admin=True), submitted)
    assert admin_stored["models"][0]["fingerprint"] == model_fingerprint(CONFIG)


@pytest.mark.asyncio
async def test_custom_variants_are_scoped_and_require_a_current_revision(db):
    from gpustack.api.exceptions import ConflictException, NotFoundException
    from gpustack.routes import custom_recipes as routes

    admin = tenant(admin=True)
    original = recipe_in(variant("shared"))
    for org in [7, 8]:
        await routes.add_custom_variant(db, tenant(org), original)
    first = await routes.add_custom_variant(db, admin, original)
    with pytest.raises(ConflictException):
        await routes.add_custom_variant(db, admin, original)
    second = await routes.add_custom_variant(db, admin, recipe_in(variant("extra")))
    assert second.revision == first.revision + 1
    assert [v.name for v in second.recipe.variants] == ["shared", "extra"]
    with pytest.raises(ConflictException):
        await routes.update_custom_recipe(db, admin, first.id, original, first.revision)
    with pytest.raises(ConflictException):
        await routes.delete_custom_recipe(db, admin, first.id, first.revision)
    await routes.delete_custom_recipe(db, admin, second.id, second.revision)
    assert not (await routes.list_custom_recipes(db, admin)).items
    for org in [7, 8]:
        (own,) = (await routes.list_custom_recipes(db, tenant(org))).items
        assert [v.name for v in own.recipe.variants] == ["shared"]
        with pytest.raises(NotFoundException):
            await routes.delete_custom_recipe(db, admin, own.id, own.revision)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["import", "append"])
@pytest.mark.parametrize("invalid", [{"variants": "private-value"}, ["private-value"]])
async def test_invalid_stored_recipe_blocks_merge_without_partial_writes(
    db, operation, invalid
):
    from gpustack.api.exceptions import ConflictException
    from gpustack.routes import custom_recipes as routes

    incoming = recipe_in(variant("extra"))
    row = CustomRecipe(name=incoming.name, owner_principal_id=7, recipe=invalid)
    db.add(row)
    await db.commit()
    revision = row.revision
    with pytest.raises(ConflictException) as error:
        if operation == "append":
            await routes.add_custom_variant(db, tenant(7), incoming)
        else:
            document = {
                "schema_version": 1,
                "recipes": [
                    recipe_in(variant("first"), name="org/Other").model_dump(
                        mode="json"
                    ),
                    incoming.model_dump(mode="json"),
                ],
            }
            await routes.import_custom_recipes(
                db,
                tenant(7),
                CustomRecipeImportRequest(content=yaml.safe_dump(document)),
            )

    assert error.value.status_code == 409
    assert "private-value" not in error.value.message
    (stored,) = await service.custom_recipes_of(db, 7)
    assert stored.revision == revision
    assert stored.recipe == invalid


@pytest.mark.asyncio
async def test_platform_key_and_concurrent_updates_are_enforced_at_flush(db):
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm.exc import StaleDataError
    from sqlmodel.ext.asyncio.session import AsyncSession

    row = CustomRecipe(name="Org/A", recipe={})
    db.add(row)
    await db.commit()
    async with AsyncSession(db.bind) as other:
        stale = await other.get(CustomRecipe, row.id)
        await row.update(db, {"recipe": {"title": "current"}})
        with pytest.raises(StaleDataError):
            await stale.update(other, {"recipe": {"title": "stale"}})
        other.add(CustomRecipe(name="org/a", recipe={}))
        with pytest.raises(IntegrityError):
            await other.commit()


@pytest.mark.parametrize(
    "payload",
    [
        {"deployment": {"owner_principal_id": 1}},
        {"deployment": {"categories": "llm"}},
        {"hardware": {"id": "a", "vendor": "nvidia", "label": "A", "gpu_count": -1}},
        {"env": {"HF_TOKEN": "fake"}},
        {
            "disaggregation": {
                "mode": "x",
                "roles": [{"name": "decode", "env": {"API_KEY": "fake"}}],
            }
        },
    ],
)
def test_invalid_or_sensitive_configuration_is_rejected(payload):
    with pytest.raises(ValueError):
        recipe_in(variant("one", **payload))


@pytest.mark.asyncio
async def test_origin_is_server_owned_and_unknown_features_are_rejected():
    result = await service.prepare_custom_recipe(
        recipe_in(
            variant("mine", origin={"source": "vllm-recipes", "custom_recipe_id": 8})
        )
    )
    assert result.variants[0].origin.source == "custom"
    assert result.variants[0].origin.custom_recipe_id is None
    with pytest.raises(ValueError, match="unknown feature"):
        await service.prepare_custom_recipe(
            recipe_in(variant("mine", features=["missing"]))
        )


@pytest.mark.asyncio
async def test_export_import_preserves_the_dotted_draft_model_mapping():
    recipe = exportable_recipe()
    recipe.modelscope_ids = {"org/Draft": "OrgCN/Draft"}
    variant = recipe.variants[0]
    variant.backend_parameters = [
        "--speculative-config.method=eagle3",
        "--speculative-config.model=org/Draft",
    ]
    index = RecipeIndex(recipes={"org/New-8B": recipe})
    content, _ = service.export_recipe_document(
        index, [RecipeVariantRef(recipe_id="org/New-8B", name=variant.name)]
    )
    (incoming,) = service.read_recipe_import(content)
    imported = await service.prepare_custom_recipe(incoming)

    for entry in (recipe, imported):
        rendered = render_variant(
            entry, entry.variants[0], {}, source=SourceEnum.MODEL_SCOPE
        )
        assert rendered.fields["speculative_config"]["draft_model"] == "OrgCN/Draft"


def test_export_keeps_downloads_from_all_feature_modes():
    recipe = exportable_recipe()
    recipe.modelscope_ids = {"org/Draft": "mirror/Draft", "org/Unused": "mirror/Unused"}
    from gpustack.schemas.recipes import RecipeFeatureMode

    recipe.features[0].modes = [
        RecipeFeatureMode(
            name="eagle", args=["--speculative-draft-model-path=org/Draft"]
        )
    ]
    exported = service._exported_recipe(recipe, recipe.variants[:1], recipe.name)
    assert exported["modelscope_ids"] == {"org/Draft": "mirror/Draft"}


def test_unsupported_recipe_documents_are_rejected():
    from gpustack.server.catalog_recipes import load_recipe_document

    for raw in ("{}", "schema_version: 2\nrecipes: []"):
        with pytest.raises(ValueError):
            load_recipe_document(raw)
        with pytest.raises(ValueError):
            service.read_recipe_import(raw)
    assert not load_recipe_document("recipes: []").recipes


@pytest.mark.asyncio
async def test_export_to_empty_catalog_keeps_fallback_categories():
    from gpustack.server.recipes import render_variant

    recipe = exportable_recipe()
    recipe.categories = ["llm"]
    entry = service._exported_recipe(recipe, recipe.variants[:1], recipe.name)
    imported = await service.prepare_custom_recipe(CustomRecipeIn(**entry))
    assert render_variant(imported, imported.variants[0], {}) == render_variant(
        recipe, recipe.variants[0], {}
    )


def test_separate_definitions_of_the_same_feature_do_not_change_other_variants():
    from gpustack.server.recipes import render_variant

    base = exportable_recipe()
    custom = base.model_copy(deep=True)
    custom.variants = custom.variants[:1]
    custom.variants[0].name = "other"
    custom.features[0].args = ["--other"]
    merged = service.merge_custom_recipe(base, custom)
    assert render_variant(merged, merged.variants[0], {}).backend_parameters == [
        "--tool"
    ]
    assert render_variant(merged, merged.variants[-1], {}).backend_parameters == [
        "--other"
    ]


def test_rejected_environments_do_not_echo_credentials():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from gpustack.api.exceptions import register_handlers
    from gpustack.routes import custom_recipes as routes
    from gpustack.server.deps import get_session, get_tenant_context

    app = FastAPI()
    register_handlers(app)
    app.include_router(routes.router, prefix="/custom-recipes")
    app.dependency_overrides[get_session] = lambda: object()
    app.dependency_overrides[get_tenant_context] = lambda: tenant(admin=True)
    doc = {
        "name": "*",
        "title": "Any",
        "variants": [
            variant("one", env={"API_KEY": "fake-secret"}),
            variant("two", env={"HF_TOKEN": "fake-secret"}),
        ],
    }
    client = TestClient(app)
    response = client.post("/custom-recipes/variants", json=doc)
    assert response.status_code == 422
    assert "fake-secret" not in response.text
    response = client.post(
        "/custom-recipes/import", json={"content": yaml.safe_dump({"recipes": [doc]})}
    )
    assert response.status_code == 400
    assert "fake-secret" not in response.text


def test_cached_origins_track_revisions_even_when_content_is_restored():
    row = CustomRecipe(id=7, name="org/model", recipe={}, revision=1)
    digest = service.custom_recipe_digest(row)
    row.revision = 3
    assert service.custom_recipe_digest(row) != digest


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,mode,router",
    [
        ("vLLM", "vllm-nixl", "vLLM Router"),
        ("SGLang", "sglang-mooncake", "SGLang Model Gateway"),
        ("SGLang", "sglang-nixl", "SGLang Model Gateway"),
    ],
)
async def test_epd_export_import_renders_the_same_deployment(backend, mode, router):
    from gpustack.server.recipes import evaluation_spec, spanned_workers
    from gpustack.validation.pd.roles import validate_roles

    intent = {
        "mode": mode,
        "topology": "epd",
        "vendor": "nvidia",
        "readiness": "all",
    }
    if backend == "vLLM":
        intent.update(features=["kv_event_routing"], kv_load_failure_policy="recompute")
    roles = [
        {
            "name": "encoder",
            "replicas": 2,
            "gpu_count": 4,
            "worker_count": 2,
            "env": {"ENGINE": "vision"},
            "backend_parameters": ["--tp", "4"],
            "default_suppressions": {"env": ["OPTIONAL"]},
        },
        {
            "name": "prefill",
            "backend_version": "0.32.0",
            "extended_kv_cache": {"enabled": True, "ram_size": 32},
        },
        {"name": "decode"},
        {"name": "router", "backend": router, "resources": {"cpu": 3}},
    ]
    item = variant(
        "vision",
        disaggregation={**intent, "roles": roles},
        backend_parameters=["--trust-remote-code"],
        env={"ENGINE": "text"},
    )
    item["backend"] = backend
    if backend == "SGLang":
        roles[1]["backend_version"] = "0.5.9"
    recipe = await service.prepare_custom_recipe(recipe_in(item))
    index = RecipeIndex(recipes={recipe.name: recipe})
    raw, count = service.export_recipe_document(
        index, [RecipeVariantRef(recipe_id=recipe.name, name="vision")]
    )
    assert count == 1
    (incoming,) = service.read_recipe_import(raw)
    restored = await service.prepare_custom_recipe(incoming)
    assert restored.variants[0].disaggregation == recipe.variants[0].disaggregation
    selected = restored.variants[0]
    assert spanned_workers(selected) == 6
    assert render_variant(restored, selected, {}).fields["disaggregation"] == intent
    spec = evaluation_spec(restored, selected, None, None, 11, 1)
    validate_roles(spec)
    assert spec.distributed_inference_across_workers
    encoder, prefill, decode, proxy = spec.roles
    assert encoder.name == "encoder" and encoder.replicas == 2
    assert encoder.backend_parameters == ["--trust-remote-code", "--tp", "4"]
    assert encoder.default_suppressions.env == ["OPTIONAL"]
    assert encoder.env == {"ENGINE": "vision"}
    assert prefill.env == decode.env == {"ENGINE": "text"}
    assert prefill.backend_version == roles[1]["backend_version"]
    assert prefill.extended_kv_cache.ram_size == 32
    assert proxy.backend == router and proxy.resources.cpu == 3
    assert not proxy.backend_parameters and not proxy.env


@pytest.mark.parametrize(
    "changes,extra,reason",
    [
        ({"topology": "epd"}, [], "encoder"),
        ({}, [{"name": "encoder"}], "prefill"),
        ({"topology": "epd"}, [{"name": "encoder"}] * 2, "unique"),
        (
            {"topology": "epd"},
            [
                {
                    "name": "encoder",
                    "backend_parameters": ["--speculative-algorithm=EAGLE"],
                }
            ],
            "speculative",
        ),
        ({"features": ["unsupported"]}, [], "feature"),
        ({"vendor": "ascend"}, [], "vendor"),
        ({}, [{"name": "router", "extended_kv_cache": {"enabled": True}}], "local KV"),
        ({"mode": "custom"}, [], "managed PD mode"),
        ({"mode": "sglang-nixl"}, [], "backend"),
        ({}, [{"name": "router", "backend": "MindIE-Motor"}], "router"),
        ({}, [{"name": "kv-conductor"}], "KV Conductor"),
        ({}, [{"name": "router", "resources": {"memory": 0}}], "positive"),
        ({}, [{"name": "router", "replicas": 2}], "one replica"),
        (
            {"mode": "vllm-ascend-mooncake", "kv_load_failure_policy": "recompute"},
            [],
            "recompute",
        ),
    ],
)
def test_disaggregation_requires_a_deployable_role_set(changes, extra, reason):
    pd = {
        "mode": "vllm-nixl",
        "roles": [{"name": "prefill"}, {"name": "decode"}, *extra],
        **changes,
    }
    with pytest.raises(ValueError, match=reason):
        service.validate_custom_recipe(
            recipe_in(variant("incompatible", disaggregation=pd))
        )


@pytest.mark.asyncio
async def test_motor_conductor_does_not_inherit_engine_settings_or_claim_a_gpu():
    from gpustack.server.recipes import spanned_workers

    roles = [
        {"name": "prefill"},
        {"name": "decode"},
        {"name": "router", "backend": "MindIE-Motor"},
        {
            "name": "kv-conductor",
            "env": {"OMP_NUM_THREADS": "2"},
            "resources": {"cpu": 1, "memory": 536870912},
        },
    ]
    pd = {
        "mode": "vllm-ascend-mooncake",
        "features": ["kv_event_routing"],
        "roles": roles,
    }
    item = variant(
        "motor",
        disaggregation=pd,
        env={"ENGINE": "text"},
        backend_parameters=["--tp=8"],
    )
    recipe = await service.prepare_custom_recipe(recipe_in(item))
    selected = recipe.variants[0]
    assert spanned_workers(selected) == 2
    assert [r.name for r in selected.disaggregation.members] == ["prefill", "decode"]
    rendered = render_variant(recipe, selected, {})
    assert rendered.fields["roles"][-1] == {
        **roles[-1],
        "replicas": 1,
        "backend_parameters": [],
    }


def test_role_cache_service_ids_are_not_portable():
    from pydantic import ValidationError
    from gpustack.schemas.recipes import RecipeRole

    with pytest.raises(ValidationError):
        RecipeRole(
            name="prefill",
            extended_kv_cache={
                "mode": "shared",
                "enabled": True,
                "cache_service_id": 19,
            },
        )


@pytest.mark.parametrize(
    "backend,deployment,reason",
    [
        ("Custom", {}, "image_name"),
        (
            "custom",
            {"image_name": "   ", "run_command": "serve {{model_path}}"},
            "image_name",
        ),
        ("CUSTOM", {"image_name": "repo/custom:v1"}, "run_command"),
        (
            " Custom ",
            {"image_name": "repo/custom:v1", "run_command": "   "},
            "run_command",
        ),
    ],
)
def test_custom_backend_variant_requires_image_and_run_command(
    backend, deployment, reason
):
    from gpustack.validation.recipe_disaggregation import validate_recipe_document

    submitted = recipe_in(
        variant("custom-engine", backend=backend, deployment=deployment)
    )
    with pytest.raises(ValueError, match=reason):
        service.validate_custom_recipe(submitted)
    with pytest.raises(ValueError, match=reason):
        validate_recipe_document(
            {
                "recipes": [
                    {
                        "name": "org/New-8B",
                        "title": "New-8B",
                        "variants": [
                            {
                                **variant(
                                    "custom-engine",
                                    backend=backend,
                                    deployment=deployment,
                                ),
                                "origin": {"source": "custom"},
                            }
                        ],
                    }
                ]
            }
        )


def test_existing_incomplete_custom_recipes_and_catalog_specs_remain_readable():
    from gpustack.schemas.custom_recipes import CustomRecipePublic
    from gpustack.schemas.model_sets import ModelSpec
    from gpustack.schemas.recipes import RecipeOrigin, RecipeVerificationEnum
    from gpustack.server.recipes import RecipeIndex, catalog_variant

    stored = CustomRecipePublic.model_validate(
        {
            "id": 1,
            "revision": 1,
            "name": "org/Legacy",
            "recipe": {
                "name": "org/Legacy",
                "title": "Legacy",
                "variants": [
                    {
                        "name": "legacy-custom",
                        "backend": "Custom",
                        "repo_id": "org/Legacy",
                        "deployment": {"image_name": "repo/custom:v1"},
                        "origin": {"source": "custom"},
                    }
                ],
            },
        }
    )
    assert stored.recipe.variants[0].backend == "Custom"

    spec = ModelSpec(
        source="huggingface",
        huggingface_repo_id="org/Catalog-Custom",
        backend="Custom",
        image_name="repo/custom:v1",
        mode="standard",
    )
    converted = catalog_variant(
        spec,
        RecipeVerificationEnum.CUSTOM_PROVIDED,
        RecipeOrigin(source="custom-catalog"),
    )
    assert converted is not None
    index = RecipeIndex.build(
        [
            stored.recipe.model_copy(
                update={
                    "name": "org/Catalog-Custom",
                    "variants": [converted],
                }
            )
        ]
    )
    assert len(index.recipes) == 1


@pytest.mark.asyncio
async def test_custom_backend_and_custom_image_variants_render_without_version():
    from gpustack.schemas.recipes import RecipeFitEnum
    from gpustack.server.recipes import BackendCatalog, static_fit

    custom_item = variant(
        "custom-engine",
        backend="Custom",
        deployment={
            "image_name": "registry.example.com/custom:v1",
            "run_command": "serve {{model_path}} --port {{port}}",
        },
    )
    custom_recipe = await service.prepare_custom_recipe(recipe_in(custom_item))
    custom_variant = custom_recipe.variants[0]
    fit = static_fit(custom_variant, [], BackendCatalog([], []))
    assert fit.fit == RecipeFitEnum.MATCHED
    assert fit.version is None
    rendered_custom = render_variant(
        custom_recipe, custom_variant, {}, backend_version="0.1.0"
    )
    assert rendered_custom.backend == "Custom"
    assert rendered_custom.backend_version is None
    assert rendered_custom.fields["image_name"] == "registry.example.com/custom:v1"
    assert (
        rendered_custom.fields["run_command"] == "serve {{model_path}} --port {{port}}"
    )

    image_item = variant(
        "vllm-nightly",
        backend="vLLM",
        deployment={"image_name": "vllm/vllm-openai:nightly"},
    )
    image_recipe = await service.prepare_custom_recipe(recipe_in(image_item))
    image_variant = image_recipe.variants[0]
    image_fit = static_fit(image_variant, [], BackendCatalog([], []))
    assert image_fit.fit == RecipeFitEnum.MATCHED
    assert image_fit.version is None
    rendered_image = render_variant(
        image_recipe, image_variant, {}, backend_version="0.12.0"
    )
    assert rendered_image.backend == "vLLM"
    assert rendered_image.backend_version is None
    assert rendered_image.fields["image_name"] == "vllm/vllm-openai:nightly"


@pytest.mark.asyncio
async def test_disaggregated_role_custom_image_blocks_version_inheritance_in_pd_resolution():
    from gpustack.schemas.model_sets import ModelSpec
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.server.pd.role_resolution import resolve_engine_role

    pd = {
        "mode": "vllm-nixl",
        "roles": [
            {
                "name": "prefill",
                "backend_version": "0.12.0",
                "image_name": "registry.example.com/vllm-prefill:custom",
                "run_command": "vllm serve {{model_path}}",
            },
            {"name": "decode"},
        ],
    }
    recipe = await service.prepare_custom_recipe(
        recipe_in(variant("pd-custom-img", disaggregation=pd))
    )
    rendered = render_variant(recipe, recipe.variants[0], {}, backend_version="0.33.0")
    prefill_data = next(r for r in rendered.fields["roles"] if r["name"] == "prefill")
    assert prefill_data["backend"] == "vLLM"
    assert prefill_data["image_name"] == "registry.example.com/vllm-prefill:custom"
    assert prefill_data["run_command"] == "vllm serve {{model_path}}"
    assert "backend_version" not in prefill_data

    # Verify PD role resolution accepts the rendered prefill role without
    # conflicting with the cluster-selected model backend_version.
    spec = ModelSpec(
        name="pd-custom-img",
        source=rendered.model_source.source,
        huggingface_repo_id=rendered.model_source.huggingface_repo_id,
        backend=rendered.backend,
        backend_version=rendered.backend_version,
        disaggregation=rendered.fields["disaggregation"],
        roles=rendered.fields["roles"],
    )
    pd_recipe = next(
        r
        for r in load_pd_mode_catalog().recipes["vllm-nixl"]
        if r.topology == "pd" and r.default
    )
    prefill_role = next(r for r in spec.roles if r.name == "prefill")
    resolved, _ = resolve_engine_role(spec, prefill_role, pd_recipe, None, {})
    assert resolved.artifact is not None
    assert resolved.artifact.image_name == "registry.example.com/vllm-prefill:custom"


def test_conductor_role_rejects_custom_image():
    pd = {
        "mode": "vllm-ascend-mooncake",
        "features": ["kv_event_routing"],
        "roles": [
            {"name": "prefill"},
            {"name": "decode"},
            {"name": "router", "backend": "MindIE-Motor"},
            {"name": "kv-conductor", "image_name": "custom:latest"},
        ],
    }
    with pytest.raises(ValueError, match="KV Conductor"):
        service.validate_custom_recipe(
            recipe_in(variant("bad-conductor", disaggregation=pd))
        )


@pytest.mark.asyncio
async def test_static_fit_skips_version_check_only_when_all_pd_engines_pin_images():
    from gpustack.schemas.recipes import RecipeFitEnum
    from gpustack.schemas.workers import (
        GPUDeviceStatus,
        MemoryInfo,
        Worker,
        WorkerStatus,
    )
    from gpustack.server.recipes import BackendCatalog, static_fit

    workers = [
        Worker(
            id=i,
            name=f"w{i}",
            status=WorkerStatus(
                gpu_devices=[
                    GPUDeviceStatus(
                        index=0,
                        name="NVIDIA H200",
                        vendor="nvidia",
                        memory=MemoryInfo(total=140 * 1024**3),
                    )
                ]
            ),
        )
        for i in (1, 2)
    ]

    all_pinned = await service.prepare_custom_recipe(
        recipe_in(
            variant(
                "pd-all-images",
                disaggregation={
                    "mode": "vllm-nixl",
                    "roles": [
                        {
                            "name": "prefill",
                            "image_name": "registry.example.com/vllm:p1",
                        },
                        {
                            "name": "decode",
                            "image_name": "registry.example.com/vllm:d1",
                        },
                        {
                            "name": "router",
                            "image_name": "registry.example.com/router:r1",
                        },
                    ],
                },
            )
        )
    )
    fit = static_fit(all_pinned.variants[0], workers, BackendCatalog([], []))
    assert fit.fit == RecipeFitEnum.MATCHED
    assert fit.version is None

    mixed = await service.prepare_custom_recipe(
        recipe_in(
            variant(
                "pd-mixed",
                disaggregation={
                    "mode": "vllm-nixl",
                    "roles": [
                        {
                            "name": "prefill",
                            "image_name": "registry.example.com/vllm:p1",
                        },
                        {"name": "decode"},
                    ],
                },
            )
        )
    )
    mixed_fit = static_fit(mixed.variants[0], workers, BackendCatalog([], []))
    assert mixed_fit.fit == RecipeFitEnum.INCOMPATIBLE
    assert mixed_fit.missing_version == ""
