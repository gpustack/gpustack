import pytest
import yaml

from gpustack.schemas.custom_recipes import (
    CustomRecipe,
    CustomRecipeIn,
    RecipeVariantRef,
)
from gpustack.schemas.recipes import Recipe, RecipeVerificationEnum
from gpustack.server import custom_recipes as service
from gpustack.server.recipes import RecipeIndex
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


@pytest.fixture(autouse=True)
def configs(monkeypatch):
    """``config.json`` as the hub would answer, per repository, and the
    server's or a worker's disk, per directory; another file by its path in
    the repository or directory."""
    served = {"org/New-8B": CONFIG, "/models/new-8b-fp8": FP8_CONFIG}

    async def read(source, workers, filename="config.json"):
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


def test_custom_recipes_are_managed_by_platform_admins():
    from gpustack.routes import custom_recipes as routes
    from gpustack.routes.routes import admin_routers

    assert any(m["router"] is routes.router for m in admin_routers)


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
            variant("mine:fp8", repo="org/New-8B-FP8", origin={"source": "custom"}),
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
            }
        ],
    }


def test_an_export_names_no_configuration_but_those_made_in_the_ui():
    document, count = exported(None)

    assert count == 1
    (recipe,) = document["recipes"]
    assert [v["name"] for v in recipe["variants"]] == ["mine:fp8"]
    assert recipe["models"] == [
        {"repo_id": "org/New-8B-FP8", "local_path": "/models/new-8b-fp8"}
    ]


def test_one_made_in_the_ui_exports_under_the_custom_recipe_holding_it():
    rows = [
        CustomRecipe(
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
