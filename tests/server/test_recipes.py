import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.model_evaluations import ModelEvaluationResult
from gpustack.schemas.model_sets import ModelSet, ModelSetPublic, ModelSpec
from gpustack.schemas.models import ModelSource, SourceEnum
from gpustack.schemas.recipes import (
    Recipe,
    RecipeDisaggregation,
    RecipeFeatureChoice,
    RecipeFitEnum,
    RecipeHardware,
    RecipeMatchedByEnum,
    RecipeModel,
    RecipeRole,
    RecipeVariant,
    RecipeVariantListParams,
    RecipeVariantRow,
    RecipeVerificationEnum,
)
from gpustack.schemas.runner_source import RunnerOverrideEntry
from gpustack.schemas.source import SourceTypeEnum
from gpustack.server import recipes as service
from gpustack.utils.recipes import model_fingerprint
from tests.fixtures.workers.fixtures import (
    linux_ascend_1_910b_64gx8,
    linux_nvidia_22_H100_80gx8,
    linux_nvidia_26_H200_141gx8,
)

CONFIG = {
    "architectures": ["NewForCausalLM"],
    "model_type": "new",
    "hidden_size": 4096,
    "num_hidden_layers": 32,
}
FINGERPRINT = model_fingerprint(CONFIG)

H200 = {"id": "h200", "label": "H200", "vendor": "nvidia", "gpu_names": ["H200*"]}


def variant(name, backend="vLLM", repo="org/New-8B", hardware=None, **fields):
    return {
        "name": name,
        "backend": backend,
        "backend_version": ">=0.30.0",
        "repo_id": repo,
        "quantization_key": "none",
        "hardware": {**H200, "gpu_count": 8, **(hardware or {})},
        "backend_parameters": ["--tensor-parallel-size=8"],
        "features": ["tool_calling", "spec_decoding"],
        "default_features": ["tool_calling"],
        "origin": {"source": "vllm-recipes"},
        **fields,
    }


RECIPE = Recipe(
    name="org/New-8B",
    title="New-8B",
    categories=["llm"],
    models=[
        {
            "repo_id": "org/New-8B",
            "fingerprint": FINGERPRINT,
            "quantization_key": "none",
        },
        {
            "repo_id": "org/New-8B-FP8",
            "fingerprint": FINGERPRINT,
            "quantization_key": "fp8",
        },
    ],
    features=[
        {
            "name": "tool_calling",
            "backend": "vLLM",
            "args": ["--tool-call-parser=new", "--enable-auto-tool-choice"],
        },
        {
            "name": "spec_decoding",
            "backend": "vLLM",
            "default": False,
            "requires_hf_access": True,
            "modes": [
                {"name": "mtp", "args": ['--speculative-config={"method":"mtp"}']},
                {"name": "eagle3", "args": ['--speculative-config={"method":"e3"}']},
            ],
            "default_mode": "mtp",
        },
    ],
    variants=[
        variant("vllm:default:h200:single_node_tp"),
        variant(
            "vllm:fp8:h200:single_node_tp",
            repo="org/New-8B-FP8",
            quantization_key="fp8",
        ),
        variant(
            "sglang:h200:default",
            backend="SGLang",
            backend_version=">=0.5.10",
            features=[],
            default_features=[],
        ),
    ],
)


@pytest.fixture(autouse=True)
def fresh_evaluations():
    from gpustack.scheduler.evaluator import evaluate_cache

    evaluate_cache.clear()
    yield
    evaluate_cache.clear()


@pytest.fixture(autouse=True)
def recipe_index(monkeypatch):
    index = service.RecipeIndex.build([RECIPE])
    monkeypatch.setattr(service, "load_recipe_index", AsyncMock(return_value=index))
    return index


def model_set(name="New-8B", specs=None, **fields):
    return ModelSet(
        name=name,
        categories=["llm"],
        release_date="2026-01-01",
        specs=specs
        or [
            {
                "mode": "standard",
                "quantization": "BF16",
                "source": "huggingface",
                "huggingface_repo_id": "org/New-8B",
                "backend": "vLLM",
                "backend_parameters": ["--max-model-len=32768"],
            }
        ],
        **fields,
    )


OTHER = Recipe(
    name="org/Other-1B",
    title="Other-1B",
    model_created_at="2026-10-01",
    icon="/static/catalog_icons/providers/org.png",
    size=1,
    capabilities=["tools"],
    models=[{"repo_id": "org/Other-1B"}],
    variants=[variant("vllm:default:h200:single_node_tp", repo="org/Other-1B")],
)


def runners(*entries):
    return [
        RunnerOverrideEntry(
            backend=backend,
            service=name,
            service_version=version,
            platform="linux/amd64",
            docker_image=f"gpustack/runner:{backend}-{name}{version}",
        )
        for backend, name, version in entries
    ]


def catalog(*entries):
    return service.BackendCatalog(inference_backends=[], overrides=runners(*entries))


CUDA_VERSIONS = catalog(
    ("cuda", "vllm", "0.29.0"),
    ("cuda", "vllm", "0.31.0"),
    ("cuda", "vllm", "0.33.0"),
    ("cuda", "sglang", "0.5.9"),
)


# --- identification -----------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    [
        ModelSource(
            source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/New-8B-FP8"
        ),
        ModelSource(
            source=SourceEnum.MODEL_SCOPE, model_scope_model_id="ORG/new-8b-fp8"
        ),
    ],
)
async def test_a_repository_matches_only_the_variants_written_for_it(source):
    response = await service.identify(None, source, [])

    (match,) = response.matches
    assert match.matched_by == RecipeMatchedByEnum.REPO_ID
    assert match.variants == ["vllm:fp8:h200:single_node_tp"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "quantization, expected",
    [
        (None, ["vllm:default:h200:single_node_tp", "sglang:h200:default"]),
        ({"quant_method": "fp8"}, ["vllm:fp8:h200:single_node_tp"]),
        ({"quant_method": "awq", "bits": 4}, []),
    ],
)
async def test_a_local_copy_is_matched_by_fingerprint_and_its_quantization(
    monkeypatch, quantization, expected
):
    config = dict(CONFIG, quantization_config=quantization) if quantization else CONFIG
    monkeypatch.setattr(service, "read_model_file", AsyncMock(return_value=config))
    source = ModelSource(source=SourceEnum.LOCAL_PATH, local_path="/data/whatever")

    response = await service.identify(None, source, [])

    if not expected:
        assert not response.matches
        return
    (match,) = response.matches
    assert match.matched_by == RecipeMatchedByEnum.FINGERPRINT
    assert match.variants == expected


@pytest.mark.asyncio
async def test_a_checkpoint_is_offered_its_recipes_configurations_stored_alike(
    monkeypatch,
):
    bf16 = Recipe(
        **{
            **RECIPE.model_dump(),
            "models": [
                *RECIPE.model_dump()["models"],
                {"repo_id": "org/New-8B-BF16", "quantization_key": "none"},
            ],
            "variants": [
                *RECIPE.model_dump()["variants"],
                variant("mine", repo="org/New-8B-BF16", origin={"source": "custom"}),
            ],
        }
    )
    index = service.RecipeIndex.build([bf16])
    monkeypatch.setattr(service, "load_recipe_index", AsyncMock(return_value=index))
    source = ModelSource(
        source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/New-8B-BF16"
    )

    (match,) = (await service.identify(None, source, [])).matches

    # Its own first; the FP8 checkpoint's are stored otherwise.
    assert match.variants == [
        "mine",
        "vllm:default:h200:single_node_tp",
        "sglang:h200:default",
    ]


def test_a_catalog_spec_is_stored_as_its_checkpoint_is():
    recipe = Recipe(
        **{
            **RECIPE.model_dump(),
            "models": [
                *RECIPE.model_dump()["models"],
                {"repo_id": "org/New-8B-Tuned", "quantization_key": "none"},
            ],
            "variants": [
                variant("mine", repo="org/New-8B-Tuned", origin={"source": "custom"}),
                variant(
                    "catalog-standard",
                    quantization_key=None,
                    origin={"source": "gpustack-catalog"},
                ),
                variant(
                    "catalog-fp8",
                    repo="org/New-8B-FP8",
                    quantization_key=None,
                    origin={"source": "gpustack-catalog"},
                ),
            ],
        }
    )

    assert service.variants_for_repo(recipe, "org/New-8B-Tuned") == [
        "mine",
        "catalog-standard",
    ]


@pytest.mark.asyncio
async def test_a_local_copy_a_custom_recipe_names_is_matched_by_its_path(
    monkeypatch,
):
    mine = Recipe(
        name="/models/mine",
        title="Mine",
        models=[{"repo_id": "/models/mine", "local_path": "/models/mine"}],
        variants=[
            variant("mine", repo="/models/mine", source=SourceEnum.LOCAL_PATH),
        ],
    )
    index = service.RecipeIndex.build([RECIPE, mine])
    monkeypatch.setattr(service, "load_recipe_index", AsyncMock(return_value=index))
    source = ModelSource(source=SourceEnum.LOCAL_PATH, local_path="/models/mine/")

    response = await service.identify(None, source, [])

    (match,) = response.matches
    assert match.matched_by == RecipeMatchedByEnum.REPO_ID
    assert match.variants == ["mine"]


def test_a_checkpoint_known_by_its_local_copy_deploys_from_its_path():
    mine = Recipe(
        name="/models/mine",
        title="Mine",
        variants=[variant("mine", repo="/models/mine", source=SourceEnum.LOCAL_PATH)],
    )

    rendered = service.render_variant(mine, mine.variants[0], {})

    assert rendered.model_source == ModelSource(
        source=SourceEnum.LOCAL_PATH, local_path="/models/mine"
    )


W8A8 = RECIPE.model_copy(
    update={
        "models": RECIPE.models
        + [
            RecipeModel(
                repo_id="OrgCN/New-8B-w8a8",
                fingerprint=FINGERPRINT,
                quantization_key="modelslim:w8a8_dynamic",
            )
        ],
        "variants": RECIPE.variants
        + [
            RecipeVariant(
                **variant(
                    "vllm:w8a8:ascend_910b:single_node_tp",
                    repo="OrgCN/New-8B-w8a8",
                    source=SourceEnum.MODEL_SCOPE,
                    quantization_key="modelslim:w8a8_dynamic",
                )
            )
        ],
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "description, expected",
    [
        (
            {"model_quant_type": "W8A8_DYNAMIC"},
            ["vllm:w8a8:ascend_910b:single_node_tp"],
        ),
        (None, ["vllm:default:h200:single_node_tp", "sglang:h200:default"]),
    ],
)
async def test_a_local_copy_modelslim_quantized_is_offered_its_configurations(
    monkeypatch, description, expected
):
    monkeypatch.setattr(
        service,
        "load_recipe_index",
        AsyncMock(return_value=service.RecipeIndex.build([W8A8])),
    )
    files = {"config.json": CONFIG, "quant_model_description.json": description}

    async def read(source, workers, filename="config.json"):
        return files[filename]

    monkeypatch.setattr(service, "read_model_file", read)
    source = ModelSource(source=SourceEnum.LOCAL_PATH, local_path="/data/w8a8")

    response = await service.identify(None, source, [])

    (match,) = response.matches
    assert match.variants == expected


@pytest.mark.asyncio
async def test_a_recipe_without_modelslim_configurations_reads_only_the_config(
    monkeypatch,
):
    read = AsyncMock(return_value=CONFIG)
    monkeypatch.setattr(service, "read_model_file", read)
    source = ModelSource(source=SourceEnum.LOCAL_PATH, local_path="/data/whatever")

    await service.identify(None, source, [])

    read.assert_awaited_once_with(source, [])


@pytest.mark.asyncio
async def test_an_unknown_model_matches_nothing(monkeypatch):
    other = dict(CONFIG, num_hidden_layers=64)
    monkeypatch.setattr(service, "read_model_file", AsyncMock(return_value=other))
    source = ModelSource(source=SourceEnum.HUGGING_FACE, huggingface_repo_id="x/y")

    assert (await service.identify(None, source, [])).matches == []


# --- catalog --------------------------------------------------------------------


def test_a_catalog_set_is_deployed_through_a_recipe_its_upstream_recipes_join():
    index = service.RecipeIndex.build(
        [RECIPE, OTHER], [(model_set(), SourceTypeEnum.BUILTIN, "")]
    )

    assert index.model_sets == {"New-8B": "new-8b"}
    recipe = index.recipes["new-8b"]
    # The upstream variants, written for named cards, come before the
    # catalog's spec.
    *upstream, catalog_variant = recipe.variants
    assert catalog_variant.verification == RecipeVerificationEnum.GPUSTACK_VERIFIED
    assert catalog_variant.hardware is None
    assert [v.name for v in upstream] == [v.name for v in RECIPE.variants]
    assert recipe.features == RECIPE.features
    # The upstream recipe no catalog set names is served on its own.
    assert index.upstream_only == ["org--other-1b"]
    assert index.by_repo["org/new-8b-fp8"] == ["new-8b"]


def test_a_catalog_model_is_identified_by_its_upstream_checkpoints_fingerprint():
    index = service.RecipeIndex.build(
        [RECIPE], [(model_set(), SourceTypeEnum.BUILTIN, "")]
    )

    (rid,) = index.recipes
    assert index.by_fingerprint[FINGERPRINT] == [rid]


@pytest.mark.asyncio
@pytest.mark.parametrize("quantization, offered", [(None, True), ("fp8", False)])
async def test_fingerprint_matches_use_the_catalog_checkpoints_quantization(
    monkeypatch, quantization, offered
):
    index = service.RecipeIndex.build(
        [RECIPE], [(model_set(), SourceTypeEnum.BUILTIN, "")]
    )
    config = dict(CONFIG)
    if quantization:
        config["quantization_config"] = {"quant_method": quantization}
    monkeypatch.setattr(service, "load_recipe_index", AsyncMock(return_value=index))
    monkeypatch.setattr(service, "read_model_file", AsyncMock(return_value=config))
    source = ModelSource(source="local_path", local_path="/models/copy")
    (match,) = (await service.identify(None, source, [])).matches
    assert match.matched_by == RecipeMatchedByEnum.FINGERPRINT
    assert ("catalog-standard-bf16-vllm" in match.variants) is offered


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True])
async def test_role_based_catalog_cards_keep_their_spec_deployment(monkeypatch, mixed):
    spec = model_set().specs[0]
    pd = ModelSpec(
        source="huggingface",
        huggingface_repo_id="org/New-8B",
        backend="vLLM",
        mode="throughput",
        roles=[{"name": name} for name in ("prefill", "decode", "router")],
        disaggregation={"mode": "vllm-nixl"},
    )
    grouped = model_set(specs=[pd, spec] if mixed else [pd])
    ordinary = model_set("Other", specs=[dict(source="local_path", local_path="/x")])
    index = service.RecipeIndex.build(
        [RECIPE], [(m, SourceTypeEnum.BUILTIN, "") for m in (grouped, ordinary)]
    )
    monkeypatch.setattr(service, "load_recipe_index", AsyncMock(return_value=index))
    cards = await service.catalog_with_recipes(
        None,
        [ModelSetPublic(id=1, name=grouped.name), ModelSetPublic(id=2, name="Other")],
    )
    assert {card.id: card.recipe_id for card in cards} == {1: None, 2: "other"}
    names = [v.name for v in index.recipes["new-8b"].variants]
    assert names == [v.name for v in RECIPE.variants] + (
        ["catalog-standard-bf16-vllm"] if mixed else []
    )


@pytest.mark.parametrize("name", ["New-8B", "new-8b"])
def test_a_custom_recipe_cannot_join_different_weights_by_title(name):
    mine = Recipe(
        name=name,
        title="New-8B",
        models=[{"repo_id": "org/New-8B-Tuned"}],
        variants=[
            variant("mine", repo="org/New-8B-Tuned", origin={"source": "custom"})
        ],
    )

    index = service.RecipeIndex.build(
        [mine], [(model_set(), SourceTypeEnum.BUILTIN, "")]
    )

    (rid,) = index.by_repo["org/new-8b-tuned"]
    assert [v.name for v in index.recipes[rid].variants] == ["mine"]
    assert rid != index.model_sets["New-8B"]
    assert index.upstream_only == []


@pytest.mark.parametrize("modelscope", [False, True])
@pytest.mark.asyncio
async def test_a_card_only_deploys_its_release_and_its_quantizations(
    monkeypatch, modelscope
):
    old, new = "org/Flash-1017", "org/Flash-1214"
    quant, other = "alt/Flash-1017-W4A8", "alt/Compressed"
    repos = [old, new, quant, other]
    mirrors = {repo: repo.replace("org/", "mirror/") for repo in repos}
    bundled = Recipe(
        name=old,
        title="Flash-1017",
        models=[
            RecipeModel(
                repo_id=repo,
                fingerprint=FINGERPRINT,
                base_repo_id=new if repo == other else None,
            )
            for repo in repos
        ],
        modelscope_ids=mirrors,
        variants=[variant(repo, repo=repo) for repo in repos],
    )
    spec = (
        dict(source="model_scope", model_scope_model_id=mirrors[new])
        if modelscope
        else dict(source="huggingface", huggingface_repo_id=new)
    )
    card = model_set("Flash-1214", specs=[spec])
    index = service.RecipeIndex.build([bundled], [(card, SourceTypeEnum.BUILTIN, "")])
    current = index.recipes["flash-1214"]
    target = mirrors[new] if modelscope else new
    assert {m.repo_id for m in current.models} == {target, other}
    assert [v.repo_id for v in current.variants] == [target, other, target]
    assert index.upstream_only == []
    (rid,) = index.by_repo[old.lower()]
    assert index.by_repo[mirrors[old].lower()] == [rid]
    assert {
        row.variant.name for row in service.variant_rows(index) if row.recipe_id == rid
    } == {old, quant}
    previous = index.recipes[rid]
    assert service.render_variant(
        previous, previous.variants[0], {}
    ).model_source.model_source_key == (mirrors[old] if modelscope else old)

    # A local fine-tune can reuse either release without switching weights.
    monkeypatch.setattr(service, "load_recipe_index", AsyncMock(return_value=index))
    monkeypatch.setattr(service, "read_model_file", AsyncMock(return_value=CONFIG))
    model = ModelSource(source="local_path", local_path="/models/mine")
    matches = (await service.identify(None, model, [])).matches
    assert {match.recipe.id for match in matches} == {"flash-1214", rid}
    for match in matches:
        recipe = index.recipes[match.recipe.id]
        candidate = service.find_variant(recipe, match.variants[0])
        assert (
            service.render_variant(recipe, candidate, {}, model=model).model_source
            == model
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_each_card_claims_its_exact_checkpoint_before_sibling_quantizations(reverse):
    base = model_set()
    fp8 = model_set(
        "New-8B-FP8",
        specs=[dict(source="huggingface", huggingface_repo_id="org/New-8B-FP8")],
    )
    voice = model_set(
        "Voice",
        specs=[dict(source="huggingface", huggingface_repo_id="org/New-8B-Voice")],
    )
    cards = [base, fp8, voice]
    recipe = RECIPE.model_copy(deep=True)
    recipe.variants.append(RecipeVariant(**variant("voice", repo="org/New-8B-Voice")))
    if reverse:
        cards.reverse()
    index = service.RecipeIndex.build(
        [recipe], [(card, SourceTypeEnum.BUILTIN, "") for card in cards]
    )
    assert set(index.recipes) == {"new-8b", "new-8b-fp8", "voice"}
    for card in cards:
        repo = card.specs[0].model_source_key
        rid = index.model_sets[card.name]
        assert index.by_repo[repo.lower()] == [rid]
        assert len(index.recipes[rid].variants) > 1
        assert {v.repo_id for v in index.recipes[rid].variants} == {repo}


def test_a_card_only_naming_fp8_can_offer_other_formats_of_the_same_weights():
    spec = dict(source="huggingface", huggingface_repo_id="org/New-8B-FP8")
    card = model_set(specs=[spec])
    index = service.RecipeIndex.build([RECIPE], [(card, SourceTypeEnum.BUILTIN, "")])
    (recipe,) = index.recipes.values()
    assert len(recipe.variants) == len(RECIPE.variants) + 1


def test_deployable_card_weights_precede_a_better_hardware_match():
    exact = RecipeVariant(**variant("exact"))
    quant = RecipeVariant(
        **variant("quant", repo="org/New-8B-FP8", origin={"source": "custom"})
    )
    repos = {"org/new-8b"}
    assert (
        service.preference(exact, RecipeFitEnum.COMPATIBLE, repos)
        < service.preference(quant, RecipeFitEnum.MATCHED, repos)
        < service.preference(exact, RecipeFitEnum.INCOMPATIBLE, repos)
    )


def test_a_separate_document_for_a_split_checkpoint_keeps_both_profiles():
    extra = "org/Other-1B"
    bundle = RECIPE.model_copy(deep=True)
    bundle.variants.append(RecipeVariant(**variant("extra", repo=extra)))
    index = service.RecipeIndex.build(
        [bundle, OTHER], [(model_set(), SourceTypeEnum.BUILTIN, "")]
    )
    (rid,) = index.by_repo[extra.lower()]
    assert index.upstream_only == [rid]
    assert {v.name for v in index.recipes[rid].variants} == {
        "extra",
        *(v.name for v in OTHER.variants),
    }
    assert len(OTHER.variants) == 1


@pytest.mark.parametrize("standalone", [False, True])
def test_split_modelscope_quantization_uses_the_original_checkpoint_name(standalone):
    repo = "org/Other-1B"
    quant = repo + "-FP8"
    mirrors = {"org/New-8B": "ms/New", repo: "ms/Other", quant: "ms/Quant"}
    bundle = Recipe(
        name="org/New-8B",
        title="New-8B",
        modelscope_ids=mirrors,
        variants=[
            variant("main"),
            variant("fp8", repo=quant),
            variant("base", repo=repo),
        ],
    )
    recipes = [bundle]
    if standalone:
        recipes.append(OTHER.model_copy(update={"modelscope_ids": mirrors}))
    card = model_set(specs=[dict(source="model_scope", model_scope_model_id="ms/New")])
    index = service.RecipeIndex.build(recipes, [(card, SourceTypeEnum.BUILTIN, "")])
    (rid,) = index.by_repo["ms/other"]
    assert rid == service.recipe_id(repo)
    assert index.by_repo["ms/quant"] == [rid]
    assert index.recipes[rid].title == "Other-1B"
    assert [v.repo_id for v in index.recipes[rid].variants] == (
        ["ms/Quant", "ms/Other"] + (["ms/Other"] if standalone else [])
    )


def test_quantized_intermediate_resolves_to_the_card_but_cycles_stay_separate():
    base, bf16, quant = "org/New-8B", "org/New-8B-BF16", "alt/Compressed"
    recipe = Recipe(
        name=base,
        title="New",
        models=[
            RecipeModel(repo_id=base),
            RecipeModel(repo_id=bf16),
            RecipeModel(repo_id=quant, base_repo_id=bf16),
        ],
        variants=[
            variant("base"),
            variant("bf16", repo=bf16),
            variant("quant", repo=quant),
        ],
    )
    catalog = [(model_set(), SourceTypeEnum.BUILTIN, "")]
    index = service.RecipeIndex.build([recipe], catalog)
    assert index.by_repo[quant.lower()] == ["new-8b"]
    recipe.models[0].base_repo_id = bf16
    index = service.RecipeIndex.build([recipe], catalog)
    assert index.by_repo[base.lower()] == ["new-8b"]
    assert index.by_repo[bf16.lower()] == [service.recipe_id(bf16)]
    assert index.by_repo[quant.lower()] == [service.recipe_id(quant)]


def test_split_documents_with_repeated_variant_names_render_distinct_settings():
    shared = "org/Shared"
    recipes = [
        Recipe(
            name=f"org/{n}",
            title=str(n),
            variants=[
                variant("primary", repo=f"org/{n}"),
                variant("default", repo=shared, backend_parameters=[f"--tp={n}"]),
            ],
        )
        for n in range(1, 4)
    ]
    index = service.RecipeIndex.build(recipes)
    (rid,) = index.by_repo[shared.lower()]
    recipe = index.recipes[rid]
    assert len({v.name for v in recipe.variants}) == 3
    for v in recipe.variants:
        selected = service.find_variant(recipe, v.name)
        assert (
            service.render_variant(recipe, selected, {}).backend_parameters
            == v.backend_parameters
        )


def test_duplicate_catalog_id_cannot_consume_another_recipe(caplog):
    other = model_set(
        name="new-8b",
        specs=[dict(source="huggingface", huggingface_repo_id="org/Other-1B")],
    )
    index = service.RecipeIndex.build(
        [OTHER],
        [(m, SourceTypeEnum.BUILTIN, "") for m in (model_set(), other)],
    )

    assert index.model_sets == {"New-8B": "new-8b"}
    assert index.upstream_only == ["org--other-1b"]
    assert "new-8b" in caplog.text and "New-8B" in caplog.text


def test_a_catalog_sets_standard_mode_comes_first():
    specs = [
        {"mode": mode, "source": "huggingface", "huggingface_repo_id": repo}
        for mode, repo in [("throughput", "org/New-8B-FP8"), ("standard", "org/New-8B")]
    ]
    recipe = service.catalog_recipe(model_set(specs=specs), SourceTypeEnum.BUILTIN)
    assert [v.mode for v in recipe.variants] == ["standard", "throughput"]


def test_a_custom_catalog_is_not_marked_verified_by_gpustack():
    index = service.RecipeIndex.build([], [(model_set(), SourceTypeEnum.URL, "mine")])
    (variant,) = index.recipes["new-8b"].variants
    assert variant.verification == RecipeVerificationEnum.CUSTOM_PROVIDED
    assert variant.origin.ref == "mine"


ON_MODELSCOPE = Recipe(
    **{
        **RECIPE.model_dump(),
        "home": "https://huggingface.co/org/New-8B",
        "modelscope_ids": {
            "org/New-8B-FP8": "OrgCN/New-8B-FP8",
            "org/New-Draft": "OrgCN/New-Draft",
        },
        "features": [
            *RECIPE.model_dump()["features"],
            {
                "name": "draft",
                "backend": "SGLang",
                "args": ['--speculative-config={"model":"org/New-Draft"}'],
            },
            {
                "name": "other_draft",
                "backend": "SGLang",
                "args": ['--speculative-config={"model":"org/Gone"}'],
            },
        ],
        "variants": [
            *RECIPE.model_dump()["variants"],
            dict(
                **variant(
                    "sglang:new-8b-fp8:h200:low-latency",
                    backend="SGLang",
                    repo="org/New-8B-FP8",
                    backend_parameters=[
                        "--tp=8",
                        "--speculative-draft-model-path=org/New-Draft",
                    ],
                    features=["draft", "other_draft"],
                    default_features=["draft", "other_draft"],
                )
            ),
        ],
    }
)


@pytest.mark.parametrize(
    "source, repo",
    [
        (SourceEnum.LOCAL_PATH, "/models/mine"),
        (SourceEnum.MODEL_SCOPE, "OrgCN/Mine"),
    ],
)
def test_a_checkpoint_needing_no_hugging_face_is_deployed_as_it_is(source, repo):
    mine = Recipe(
        name=repo,
        title="Mine",
        models=[{"repo_id": repo}],
        variants=[
            variant("mine", repo=repo, source=source, origin={"source": "custom"})
        ],
    )

    recipe = service.on_modelscope(mine)

    assert [(v.source, v.repo_id) for v in recipe.variants] == [(source, repo)]
    assert [m.repo_id for m in recipe.models] == [repo]


def test_a_checkpoint_one_variant_deploys_from_modelscope_converts_the_others():
    both = Recipe(
        name="org/Both-8B",
        title="Both-8B",
        models=[{"repo_id": "org/Both-8B"}],
        modelscope_ids={"org/Both-8B": "org/Both-8B"},
        variants=[
            variant("nvidia", repo="org/Both-8B"),
            variant("ascend", repo="org/Both-8B", source=SourceEnum.MODEL_SCOPE),
        ],
    )

    recipe = service.on_modelscope(both)

    assert [(v.name, v.source) for v in recipe.variants] == [
        ("nvidia", SourceEnum.MODEL_SCOPE),
        ("ascend", SourceEnum.MODEL_SCOPE),
    ]
    assert [m.repo_id for m in recipe.models] == ["org/Both-8B"]


def test_a_recipe_deploys_from_modelscope_what_modelscope_has():
    recipe = service.on_modelscope(ON_MODELSCOPE)

    # The BF16 checkpoint has no ModelScope copy; the FP8 one goes by its id.
    assert [(v.name, v.source, v.repo_id) for v in recipe.variants] == [
        ("vllm:fp8:h200:single_node_tp", SourceEnum.MODEL_SCOPE, "OrgCN/New-8B-FP8"),
        (
            "sglang:new-8b-fp8:h200:low-latency",
            SourceEnum.MODEL_SCOPE,
            "OrgCN/New-8B-FP8",
        ),
    ]
    sglang = recipe.variants[1]
    # The form may still choose a different hub for these downloads.
    assert sglang.backend_parameters == ON_MODELSCOPE.variants[-1].backend_parameters
    assert sglang.env == {}
    # A feature downloading what ModelScope lacks is not offered.
    draft = next(f for f in recipe.features if f.name == "draft")
    assert draft.args == ['--speculative-config={"model":"org/New-Draft"}']
    assert draft.env == {}
    assert "other_draft" not in {f.name for f in recipe.features}
    assert sglang.features == ["draft"]
    assert recipe.home == "https://modelscope.cn/models/OrgCN/New-8B-FP8"
    assert service.on_modelscope(RECIPE) is None


def test_a_recipe_is_found_by_the_modelscope_id_of_its_checkpoint():
    index = service.RecipeIndex.build([ON_MODELSCOPE])
    assert index.by_repo["orgcn/new-8b-fp8"] == ["org--new-8b"]


def test_a_deployment_from_modelscope_downloads_what_its_variant_names_there():
    variant = service.find_variant(ON_MODELSCOPE, "sglang:new-8b-fp8:h200:low-latency")
    off = {
        "draft": RecipeFeatureChoice(enabled=False),
        "other_draft": RecipeFeatureChoice(enabled=False),
    }

    rendered = service.render_variant(
        ON_MODELSCOPE, variant, off, source=SourceEnum.MODEL_SCOPE
    )

    assert rendered.backend_parameters == [
        "--tp=8",
        "--speculative-draft-model-path=OrgCN/New-Draft",
    ]
    assert rendered.env == {"SGLANG_USE_MODELSCOPE": "true"}
    # From Hugging Face, it is left as written.
    rendered = service.render_variant(ON_MODELSCOPE, variant, off)
    assert "--speculative-draft-model-path=org/New-Draft" in rendered.backend_parameters
    assert rendered.env == {}
    # A feature downloading what ModelScope has no copy of cannot be turned on.
    with pytest.raises(ValueError, match="org/Gone"):
        service.render_variant(
            ON_MODELSCOPE,
            variant,
            {**off, "other_draft": RecipeFeatureChoice(enabled=True)},
            source=SourceEnum.MODEL_SCOPE,
        )


def test_a_variant_already_on_modelscope_renders_unchanged():
    recipe = service.on_modelscope(ON_MODELSCOPE)
    variant = service.find_variant(recipe, "sglang:new-8b-fp8:h200:low-latency")

    rendered = service.render_variant(
        recipe, variant, {"draft": RecipeFeatureChoice(enabled=False)}
    )

    assert "--speculative-draft-model-path=OrgCN/New-Draft" in (
        rendered.backend_parameters
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker, missing_vendors, version",
    [
        (linux_nvidia_26_H200_141gx8, [], "0.5.9"),
        (linux_ascend_1_910b_64gx8, ["nvidia"], None),
    ],
)
async def test_modelscope_gaps_preserve_static_diagnostics_and_version(
    worker, missing_vendors, version
):
    recipe = Recipe(
        **{
            **ON_MODELSCOPE.model_dump(),
            "variants": [
                variant(
                    "sglang:gone",
                    backend="SGLang",
                    backend_version=">=0.5.9",
                    backend_parameters=["--speculative-draft-model-path=org/Gone"],
                    features=[],
                    default_features=[],
                )
            ],
        }
    )

    response = await service.evaluate_recipe(
        None,
        None,
        recipe,
        ModelSource(source=SourceEnum.MODEL_SCOPE, model_scope_model_id="OrgCN/X"),
        [worker()],
        CUDA_VERSIONS,
        backend="SGLang",
        quick=True,
    )

    (fit,) = response.variants
    assert fit.fit == RecipeFitEnum.INCOMPATIBLE
    assert fit.missing_modelscope == ["org/Gone"]
    assert fit.backend_version == version
    assert fit.missing_vendors == missing_vendors
    assert len(fit.messages) == 1 + bool(missing_vendors)


def _downloading_gone(where):
    """An SGLang variant that, by ``where`` in it, downloads a draft model
    ModelScope has no copy of."""
    params = ["--speculative-draft-model-path=org/Gone"]
    fields = {"features": [], "default_features": []}
    if where == "feature":
        fields = {"features": ["other_draft"], "default_features": ["other_draft"]}
    elif where == "role":
        fields["disaggregation"] = {
            "mode": "sglang-mooncake",
            "roles": [
                {"name": "prefill"},
                {"name": "decode", "backend_parameters": params},
            ],
        }
    return variant("sglang:gone", backend="SGLang", backend_version=">=0.5.9", **fields)


@pytest.mark.parametrize("where", ["feature", "role"])
@pytest.mark.asyncio
async def test_what_a_variant_s_features_or_roles_download_counts_on_modelscope(where):
    recipe = Recipe(
        **{**ON_MODELSCOPE.model_dump(), "variants": [_downloading_gone(where)]}
    )

    response = await service.evaluate_recipe(
        None,
        None,
        recipe,
        ModelSource(source=SourceEnum.MODEL_SCOPE, model_scope_model_id="OrgCN/X"),
        [linux_nvidia_26_H200_141gx8()],
        CUDA_VERSIONS,
        backend="SGLang",
        quick=True,
    )

    assert response.backends[0].fit == RecipeFitEnum.INCOMPATIBLE
    (fit,) = response.variants
    assert fit.missing_modelscope == ["org/Gone"]


def test_a_modelscope_catalog_takes_the_upstream_recipes_modelscope_has():
    specs = [
        {
            "mode": "standard",
            "source": "model_scope",
            "model_scope_model_id": "OrgCN/New-8B-FP8",
            "backend": "vLLM",
        }
    ]
    other = OTHER.model_copy(
        update={"modelscope_ids": {"org/Other-1B": "org/Other-1B"}}
    )
    gone = OTHER.model_copy(update={"name": "org/Gone-1B", "title": "Gone-1B"})
    index = service.RecipeIndex.build(
        [ON_MODELSCOPE, other, gone],
        [(model_set(specs=specs), SourceTypeEnum.BUILTIN, "")],
    )

    # The set joins the recipe by the ModelScope id of its checkpoint.
    *upstream, _ = index.recipes["new-8b"].variants
    assert {v.source for v in upstream} == {SourceEnum.MODEL_SCOPE}
    # A model only upstream is listed where ModelScope has it.
    assert index.upstream_only == ["org--other-1b"]
    (listed,) = index.recipes["org--other-1b"].variants
    assert (listed.source, listed.repo_id) == (SourceEnum.MODEL_SCOPE, "org/Other-1B")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "home,upstream,visible",
    [
        (None, False, False),
        ("https://huggingface.co/org/New-8B", False, True),
        (None, True, True),
    ],
)
async def test_custom_configurations_remain_identifiable_without_creating_a_card(
    monkeypatch, home, upstream, visible
):
    variants = [
        variant("maintained", origin={"source": service.MAINTAINED_RECIPE_SOURCE}),
        variant("mine", origin={"source": "custom"}),
    ]
    if upstream:
        variants.append(variant("upstream"))
    recipe = Recipe(
        name="org/New-8B",
        title="New-8B",
        home=home,
        models=[{"repo_id": "org/New-8B"}],
        variants=variants,
    )
    index = service.RecipeIndex.build([recipe])
    monkeypatch.setattr(service, "load_recipe_index", AsyncMock(return_value=index))

    source = ModelSource(source="huggingface", huggingface_repo_id=recipe.name)
    (match,) = (await service.identify(None, source, [])).matches
    assert match.matched_by == RecipeMatchedByEnum.REPO_ID
    assert "mine" in match.variants
    cards = await service.catalog_with_recipes(None, [])
    assert [card.name for card in cards] == ([recipe.title] if visible else [])


@pytest.mark.asyncio
async def test_the_catalog_lists_its_sets_with_their_recipes_and_the_upstream_models(
    recipe_index, monkeypatch
):
    # A model whose configurations are an admin's alone has nothing to show.
    mine = Recipe(
        name="org/Mine",
        title="Mine",
        variants=[variant("mine", repo="org/Mine", origin={"source": "custom"})],
    )
    index = service.RecipeIndex.build(
        [RECIPE, OTHER, mine], [(model_set(), SourceTypeEnum.BUILTIN, "")]
    )
    monkeypatch.setattr(service, "load_recipe_index", AsyncMock(return_value=index))
    listed = ModelSetPublic(id=7, name="New-8B", release_date="2026-01-01")

    items = await service.catalog_with_recipes(None, [listed])

    assert [(i.id, i.name, i.recipe_id) for i in items] == [
        (None, "Other-1B", "org--other-1b"),
        (7, "New-8B", "new-8b"),
    ]
    assert "org--mine" in index.recipes
    # A model only upstream is shown as a catalog card is.
    assert (items[0].icon, items[0].size, items[0].capabilities) == (
        "/static/catalog_icons/providers/org.png",
        1,
        ["tools"],
    )


@pytest.mark.asyncio
async def test_the_catalog_is_listed_without_recipes_it_cannot_read(monkeypatch):
    monkeypatch.setattr(
        service, "load_recipe_index", AsyncMock(side_effect=ValueError("unreadable"))
    )
    listed = ModelSetPublic(id=7, name="New-8B", release_date="2026-01-01")

    assert await service.catalog_with_recipes(None, [listed]) == [listed]


def test_a_recipe_sizes_its_model_in_the_units_a_catalog_card_shows():
    with pytest.raises(ValueError):
        Recipe(name="org/A", title="A", size=8, size_unit="b")


# --- hardware -------------------------------------------------------------------


def gpu(name="NVIDIA H200", vendor="nvidia", arch_family=None):
    device = linux_nvidia_26_H200_141gx8().status.gpu_devices[0]
    return device.model_copy(
        update={"name": name, "vendor": vendor, "arch_family": arch_family}
    )


@pytest.mark.parametrize(
    "hardware, device, expected",
    [
        (H200, gpu("NVIDIA H200"), True),
        (H200, gpu("H200 SXM5"), True),
        (H200, gpu("NVIDIA H200 NVL"), True),
        (H200, gpu("NVIDIA GH200 480GB"), False),
        (H200, gpu("NVIDIA H100 80GB HBM3"), False),
        (H200, gpu("H200", vendor="amd"), False),
        # Written with the vendor, as the device reports it.
        (
            {**H200, "gpu_names": ["NVIDIA H200*"]},
            gpu("H200 SXM5"),
            True,
        ),
        (
            {"id": "b200", "label": "B200", "vendor": "nvidia", "gpu_names": ["B200*"]},
            gpu("NVIDIA GB200"),
            False,
        ),
        (
            {
                "id": "mi300x",
                "label": "MI300X",
                "vendor": "amd",
                "gpu_names": ["MI300X*"],
            },
            gpu("AMD Instinct MI300X", vendor="amd"),
            True,
        ),
        (
            {
                "id": "ascend_910c",
                "label": "910C",
                "vendor": "ascend",
                "vendor_variant": "a3",
            },
            gpu("910B1", vendor="ascend", arch_family="Ascend910B1"),
            False,
        ),
        (
            {
                "id": "ascend_910b",
                "label": "910B",
                "vendor": "ascend",
                "vendor_variant": "910b",
            },
            gpu("910B1", vendor="ascend", arch_family="Ascend910B1"),
            True,
        ),
    ],
)
def test_a_card_matches_the_hardware_a_variant_names(hardware, device, expected):
    assert service.gpu_matches(RecipeHardware(**hardware), device) is expected


H20 = {**H200, "label": "H20", "gpu_names": ["H20", "H20 *", "H20-*"]}


@pytest.mark.parametrize(
    "device, expected",
    [
        ("NVIDIA H20", True),
        ("NVIDIA H20-3e", True),
        ("H20 96GB", True),
        ("NVIDIA H200", False),
    ],
)
def test_a_model_written_in_the_console_takes_its_editions_not_longer_models(
    device, expected
):
    assert service.gpu_matches(RecipeHardware(**H20), gpu(device)) is expected


@pytest.mark.parametrize(
    "gpu_count, worker_count, expected",
    [(8, 1, True), (16, 1, False), (8, 2, True), (4, 2, True), (8, 3, False)],
)
def test_the_shape_needs_as_many_workers_as_it_spans_with_enough_matching_cards(
    gpu_count, worker_count, expected
):
    workers = [linux_nvidia_26_H200_141gx8(), linux_nvidia_26_H200_141gx8()]
    hardware = RecipeHardware(**H200, gpu_count=gpu_count, worker_count=worker_count)
    assert service.shape_matches(hardware, workers) is expected


@pytest.mark.parametrize(
    "specifier, available, expected",
    [
        (None, {"b4000", "b5000"}, "b5000"),
        ("==b4000", {"b4000", "b5000"}, "b4000"),
        # Not written as Python's are: nothing to compare it with.
        (">=b4000", {"b5000"}, None),
        # One that can be compared goes first.
        (None, {"latest", "1.2.0"}, "1.2.0"),
    ],
)
def test_a_custom_backends_version_is_taken_as_written(specifier, available, expected):
    assert service.resolve_version(specifier, available) == expected


@pytest.mark.parametrize(
    "specifier, expected",
    [
        (">=0.30.0", "0.33.0"),
        (">=0.30.0,<0.33", "0.31.0"),
        (">=0.40.0", None),
        (None, "0.33.0"),
        (">=0.32.0rc1", "0.33.0"),
    ],
)
def test_the_highest_available_version_the_variant_admits_is_chosen(
    specifier, expected
):
    available = {"0.29.0", "0.31.0", "0.33.0", "not-a-version"}
    assert service.resolve_version(specifier, available) == expected


def test_recipe_versions_match_declared_frameworks():
    backend = InferenceBackend.model_validate(
        {
            "backend_name": "vendor-custom",
            "version_configs": {
                "v1-custom": {"custom_framework": " CUDA "},
                "v2-custom": {"built_in_frameworks": ["RoCm", "CuDa"]},
                "v3-custom": {"built_in_frameworks": [" CPU "]},
                "v4-custom": {"custom_framework": "rocm"},
                "v5-custom": {},
            },
        }
    )
    backends = service.BackendCatalog([backend], runners(("cuda", "vllm", "0.31.0")))

    assert backends.versions(backend.backend_name, [gpu()]) == {
        "v1-custom",
        "v2-custom",
        "v3-custom",
    }
    assert backends.versions(backend.backend_name, []) == {"v3-custom"}


def test_versions_are_read_for_the_cards_the_variant_runs_on():
    ascend = linux_ascend_1_910b_64gx8()
    for device in ascend.status.gpu_devices:
        device.arch_family = "Ascend910B1"
    mixed = catalog(
        ("cuda", "vllm", "0.33.0"),
        ("cann", "vllm", "0.32.0"),
    )
    mixed.overrides[1].backend_variant = "910b"

    assert mixed.versions("vLLM", ascend.status.gpu_devices) == {"0.32.0"}


# --- fit ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "workers, name, fit",
    [
        (
            [linux_nvidia_26_H200_141gx8()],
            "vllm:default:h200:single_node_tp",
            RecipeFitEnum.MATCHED,
        ),
        (
            [linux_nvidia_22_H100_80gx8()],
            "vllm:default:h200:single_node_tp",
            RecipeFitEnum.COMPATIBLE,
        ),
        (
            [linux_ascend_1_910b_64gx8()],
            "vllm:default:h200:single_node_tp",
            RecipeFitEnum.INCOMPATIBLE,
        ),
        # SGLang >=0.5.10 has no runner here.
        (
            [linux_nvidia_26_H200_141gx8()],
            "sglang:h200:default",
            RecipeFitEnum.INCOMPATIBLE,
        ),
    ],
)
def test_static_fit_is_judged_on_vendor_version_and_shape(workers, name, fit):
    result = service.static_fit(
        service.find_variant(RECIPE, name), workers, CUDA_VERSIONS
    )
    assert result.fit == fit
    if fit == RecipeFitEnum.INCOMPATIBLE:
        assert result.messages


def test_a_variant_no_available_version_satisfies_names_the_version_it_needs():
    result = service.static_fit(
        service.find_variant(RECIPE, "sglang:h200:default"),
        [linux_nvidia_26_H200_141gx8()],
        CUDA_VERSIONS,
    )
    # Only SGLang 0.5.9 runs here.
    assert (result.fit, result.missing_version) == (
        RecipeFitEnum.INCOMPATIBLE,
        ">=0.5.10",
    )


def test_a_variant_upstream_sizes_beyond_the_largest_worker_does_not_fit():
    huge = service.find_variant(RECIPE, "vllm:default:h200:single_node_tp").model_copy(
        update={"vram_gb": 4096}
    )
    result = service.static_fit(huge, [linux_nvidia_26_H200_141gx8()], CUDA_VERSIONS)
    assert result.fit == RecipeFitEnum.INCOMPATIBLE
    assert result.required_vram_gb == 4096
    assert 0 < result.available_vram_gb < 4096


def test_a_variant_for_a_vendor_the_cluster_lacks_names_the_vendor_not_a_version():
    result = service.static_fit(
        service.find_variant(RECIPE, "vllm:default:h200:single_node_tp"),
        [linux_ascend_1_910b_64gx8()],
        CUDA_VERSIONS,
    )
    assert (result.fit, result.missing_vendors, result.missing_version) == (
        RecipeFitEnum.INCOMPATIBLE,
        ["nvidia"],
        None,
    )


VIDEO = Recipe(
    name="org/Video-14B",
    title="Video-14B",
    categories=["video"],
    models=[{"repo_id": "org/Video-14B"}],
    variants=[
        {
            "name": "vllm:default:any:t2v",
            "backend": "vLLM",
            "backend_version": ">=0.29.0",
            "repo_id": "org/Video-14B",
            "vram_gb": 40,
            "backend_parameters": ["--vae-use-tiling", "--omni"],
            "origin": {"source": "vllm-omni"},
        }
    ],
)


@pytest.mark.parametrize(
    "vram_gb, fit", [(40, RecipeFitEnum.MATCHED), (4096, RecipeFitEnum.INCOMPATIBLE)]
)
def test_an_upstream_configuration_for_any_hardware_is_sized_by_its_memory(
    vram_gb, fit
):
    video = VIDEO.variants[0].model_copy(update={"vram_gb": vram_gb})

    result = service.static_fit(video, [linux_nvidia_26_H200_141gx8()], CUDA_VERSIONS)

    assert result.fit == fit


def test_an_image_or_video_configuration_deploys_as_its_category():
    rendered = service.render_variant(VIDEO, VIDEO.variants[0], {}, "0.33.0")

    assert rendered.categories == ["video"]
    assert rendered.backend_parameters == ["--vae-use-tiling", "--omni"]


def disaggregated_variant(prefill_workers=1, **fields):
    """The H200 variant with prefill and decode on a worker of eight cards
    each, prefill spread over ``prefill_workers`` of them."""
    return service.find_variant(RECIPE, "vllm:default:h200:single_node_tp").model_copy(
        update={
            "name": "vllm:default:h200:pd_cluster",
            "hardware": RecipeHardware(
                **H200, gpu_count=8, worker_count=prefill_workers + 1
            ),
            "backend_parameters": ["--data-parallel-size=8"],
            "disaggregation": RecipeDisaggregation(
                mode="vllm-nixl",
                roles=[
                    RecipeRole(
                        name="prefill",
                        gpu_count=8,
                        worker_count=prefill_workers,
                        backend_parameters=["--max-num-batched-tokens=16384"],
                    ),
                    RecipeRole(
                        name="decode",
                        gpu_count=8,
                        backend_parameters=["--max-num-seqs=64"],
                        env={"NCCL_NVLS_ENABLE": "1"},
                    ),
                ],
            ),
            **fields,
        }
    )


def test_feature_mode_and_role_parameters_preserve_repeated_values():
    recipe = RECIPE.model_copy(deep=True)
    base = ["--tensor-parallel-size", "2"]
    feature = ["--pipeline-parallel-size", "2"]
    mode = ["--data-parallel-size", "2"]
    role = ["--max-num-seqs", "2"]
    variant = disaggregated_variant(
        backend_parameters=base, default_features=["spec_decoding"]
    )
    recipe.features[1].args = feature
    recipe.features[1].modes[0].args = mode
    prefill, decode = variant.disaggregation.members
    prefill.backend_parameters = role

    rendered = service.render_variant(recipe, variant, {})

    assert rendered.backend_parameters == base + feature + mode
    assert (
        rendered.fields["roles"][0]["backend_parameters"]
        == base + feature + mode + role
    )
    assert service.launched_parameters(recipe, variant) == (
        base + feature + mode + role + decode.backend_parameters
    )


def test_a_disaggregated_variant_renders_each_role_whole_and_a_managed_router():
    rendered = service.render_variant(RECIPE, disaggregated_variant(), {}, "0.33.0")
    roles = {role["name"]: role for role in rendered.fields["roles"]}

    assert rendered.fields["disaggregation"] == {"mode": "vllm-nixl"}
    # A role's parameters replace the model's, so each carries the shared
    # ones and the features too.
    assert roles["prefill"]["backend_parameters"] == [
        "--data-parallel-size=8",
        "--tool-call-parser=new",
        "--enable-auto-tool-choice",
        "--max-num-batched-tokens=16384",
    ]
    assert roles["decode"]["backend_parameters"][-1] == "--max-num-seqs=64"
    assert roles["decode"]["env"] == {"NCCL_NVLS_ENABLE": "1"}
    assert roles["router"] == {"name": "router", "replicas": 1}
    # Each member sits on one worker of its own: nothing is distributed.
    assert rendered.distributed_inference_across_workers is False


def test_a_disaggregated_variant_adds_its_own_to_the_managed_router():
    variant = disaggregated_variant()
    variant.disaggregation.roles.append(
        RecipeRole(
            name="router",
            backend_parameters=["--policy cache_aware"],
            env={"RUST_LOG": "info"},
        )
    )

    rendered = service.render_variant(RECIPE, variant, {}, "0.33.0")

    (router,) = [r for r in rendered.fields["roles"] if r["name"] == "router"]
    # Only its own: the model's parameters are an engine's, not a proxy's.
    assert router == {
        "name": "router",
        "replicas": 1,
        "backend_parameters": ["--policy cache_aware"],
        "env": {"RUST_LOG": "info"},
    }


def test_each_disaggregated_role_runs_its_own_speculative_decoding():
    variant = disaggregated_variant(
        backend_parameters=[
            '--speculative-config={"method":"mtp","num_speculative_tokens":3}'
        ]
    )
    variant.disaggregation.roles[0].backend_parameters.append(
        "--speculative-config.num_speculative_tokens=1"
    )

    rendered = service.render_variant(RECIPE, variant, {}, "0.33.0")
    roles = {role["name"]: role for role in rendered.fields["roles"]}

    assert rendered.fields["speculative_config"]["num_draft_tokens"] == 3
    assert roles["prefill"]["speculative_config"] == {
        "enabled": True,
        "algorithm": "mtp",
        "num_draft_tokens": 1,
    }
    assert roles["decode"]["speculative_config"]["num_draft_tokens"] == 3
    for role in ("prefill", "decode"):
        assert not any(
            p.startswith("--speculative") for p in roles[role]["backend_parameters"]
        )


def drafting(draft):
    return RecipeVariant(
        **variant(
            "vllm:new-8b-fp8:h200:eagle3",
            repo="org/New-8B-FP8",
            backend_parameters=[
                "--tp=8",
                '--speculative-config={"method":"eagle3","model":"%s"}' % draft,
            ],
            features=[],
            default_features=[],
        )
    )


@pytest.mark.parametrize(
    "source, draft_model",
    [
        (None, "org/New-Draft"),
        (SourceEnum.HUGGING_FACE, "org/New-Draft"),
        (SourceEnum.MODEL_SCOPE, "OrgCN/New-Draft"),
    ],
)
def test_a_draft_model_is_downloaded_by_gpustack_from_the_deployment_source(
    source, draft_model
):
    rendered = service.render_variant(
        ON_MODELSCOPE, drafting("org/New-Draft"), {}, "0.33.0", source=source
    )

    assert rendered.backend_parameters == ["--tp=8"]
    assert rendered.fields["speculative_config"]["draft_model"] == draft_model
    # GPUStack downloads it; the backend downloads nothing itself.
    assert "VLLM_USE_MODELSCOPE" not in rendered.env


@pytest.mark.parametrize(
    "model, draft",
    [
        (
            ModelSource(
                source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/New-8B-FP8"
            ),
            "org/New-Draft",
        ),
        (
            ModelSource(
                source=SourceEnum.MODEL_SCOPE, model_scope_model_id="OrgCN/New-8B-FP8"
            ),
            "OrgCN/New-Draft",
        ),
        (
            ModelSource(source=SourceEnum.LOCAL_PATH, local_path="/models/FP8"),
            "OrgCN/New-Draft",
        ),
    ],
)
def test_indexed_draft_uses_the_final_hub_for_the_model_and_pd_roles(model, draft):
    upstream = ON_MODELSCOPE.model_copy(deep=True)
    upstream.features[1].modes[1].args = [
        '--speculative-config={"method":"eagle3","model":"org/New-Draft"}'
    ]
    upstream.variants = [disaggregated_variant(repo_id="org/New-8B-FP8")]
    spec = {
        "mode": "standard",
        "source": "model_scope",
        "model_scope_model_id": "OrgCN/New-8B-FP8",
        "backend": "vLLM",
    }
    index = service.RecipeIndex.build(
        [upstream], [(model_set(specs=[spec]), SourceTypeEnum.BUILTIN, "")]
    )
    recipe = index.recipes["new-8b"]
    variant = recipe.variants[0]
    assert variant.source == SourceEnum.MODEL_SCOPE
    choices = {"spec_decoding": RecipeFeatureChoice(enabled=True, mode="eagle3")}

    rendered = service.render_variant(recipe, variant, choices, model=model)

    assert rendered.fields["speculative_config"]["draft_model"] == draft
    assert "VLLM_USE_MODELSCOPE" not in rendered.env
    for role in rendered.fields["roles"][:2]:
        assert role["speculative_config"]["draft_model"] == draft
        assert "VLLM_USE_MODELSCOPE" not in role["env"]


def test_backend_downloads_use_the_final_hub_without_mutating_explicit_env():
    recipe = service.on_modelscope(ON_MODELSCOPE)
    variant = recipe.variants[1].model_copy(
        update={
            "backend_parameters": ["--speculative-draft-model-path", "org/New-Draft"],
            "env": {"SGLANG_USE_MODELSCOPE": "false"},
        }
    )
    off = {"draft": RecipeFeatureChoice(enabled=False)}
    ms = service.render_variant(recipe, variant, off)
    assert ms.backend_parameters == ["--speculative-draft-model-path=OrgCN/New-Draft"]
    assert ms.env == {"SGLANG_USE_MODELSCOPE": "true"}
    hf = service.render_variant(recipe, variant, off, source=SourceEnum.HUGGING_FACE)
    assert hf.backend_parameters == variant.backend_parameters
    assert hf.env == {"SGLANG_USE_MODELSCOPE": "false"}


def test_a_draft_model_modelscope_has_no_copy_of_is_not_deployed_from_there():
    with pytest.raises(ValueError, match="org/Gone"):
        service.render_variant(
            ON_MODELSCOPE,
            drafting("org/Gone"),
            {},
            "0.33.0",
            source=SourceEnum.MODEL_SCOPE,
        )


def test_a_variant_is_evaluated_as_it_deploys_from_the_forms_source():
    spec = service.evaluation_spec(
        ON_MODELSCOPE,
        drafting("org/New-Draft"),
        ModelSource(source=SourceEnum.MODEL_SCOPE, model_scope_model_id="OrgCN/Mine"),
        "0.33.0",
        None,
        1,
    )

    assert spec.speculative_config.draft_model == "OrgCN/New-Draft"


def test_a_variant_modelscope_cannot_serve_is_not_evaluated_from_there():
    with pytest.raises(ValueError, match="org/Gone"):
        service.evaluation_spec(
            ON_MODELSCOPE,
            drafting("org/Gone"),
            ModelSource(
                source=SourceEnum.MODEL_SCOPE, model_scope_model_id="OrgCN/Mine"
            ),
            "0.33.0",
            None,
            1,
        )


def test_a_draft_model_deploying_a_local_path_is_downloaded_by_gpustack():
    rendered = service.render_variant(
        ON_MODELSCOPE,
        drafting("org/New-Draft"),
        {},
        "0.33.0",
        source=SourceEnum.LOCAL_PATH,
    )

    # The catalog's hub, which the recipe already names it on, supplies it.
    assert rendered.backend_parameters == ["--tp=8"]
    assert rendered.fields["speculative_config"]["draft_model"] == "org/New-Draft"


def test_a_disaggregated_member_spanning_workers_deploys_distributed():
    rendered = service.render_variant(
        RECIPE, disaggregated_variant(prefill_workers=2), {}, "0.33.0"
    )
    assert rendered.distributed_inference_across_workers is True


def test_a_rendered_disaggregated_variant_is_a_deployment_the_api_takes():
    spec = service.evaluation_spec(
        RECIPE, disaggregated_variant(), None, "0.33.0", None, 1
    )
    assert spec.disaggregation.mode == "vllm-nixl"
    assert [role.name for role in spec.roles] == ["prefill", "decode", "router"]


def test_both_roles_of_a_disaggregated_variant_need_the_model_in_memory():
    workers = [linux_nvidia_26_H200_141gx8(), linux_nvidia_26_H200_141gx8()]
    # Within two workers once, not twice.
    result = service.static_fit(
        disaggregated_variant(vram_gb=1500), workers, CUDA_VERSIONS
    )
    assert result.fit == RecipeFitEnum.INCOMPATIBLE
    assert result.required_vram_gb == 3000


def spanning_variant(**fields):
    """The H200 variant spread over two workers of eight cards."""
    return service.find_variant(RECIPE, "vllm:default:h200:single_node_tp").model_copy(
        update={
            "name": "vllm:default:h200:multi_node_tp",
            "hardware": RecipeHardware(**H200, gpu_count=8, worker_count=2),
            "backend_parameters": ["--tensor-parallel-size=16"],
            **fields,
        }
    )


def test_a_variant_spanning_more_workers_than_the_cluster_has_does_not_fit():
    result = service.static_fit(
        spanning_variant(), [linux_nvidia_26_H200_141gx8()], CUDA_VERSIONS
    )
    assert (result.fit, result.required_workers, result.available_workers) == (
        RecipeFitEnum.INCOMPATIBLE,
        2,
        1,
    )


def test_a_variant_needs_its_card_count_on_a_worker_whatever_the_memory():
    worker = linux_nvidia_26_H200_141gx8()
    worker.status.gpu_devices = worker.status.gpu_devices[:4]
    variant = service.find_variant(RECIPE, "vllm:default:h200:single_node_tp")

    result = service.static_fit(variant, [worker], CUDA_VERSIONS)

    # Written for eight cards, it is no launch for four, sized or not.
    assert variant.vram_gb is None
    assert (
        result.fit,
        result.required_workers,
        result.available_workers,
        result.gpus_per_worker,
    ) == (RecipeFitEnum.INCOMPATIBLE, 1, 0, 8)


def test_a_worker_contributes_the_memory_of_the_cards_one_replica_takes():
    worker = linux_nvidia_26_H200_141gx8()
    eight = service.largest_worker_vram_gb(
        service.find_variant(RECIPE, "vllm:default:h200:single_node_tp"), [worker]
    )
    worker.status.gpu_devices = worker.status.gpu_devices * 2

    # Sixteen cards on the worker; the variant takes eight of them.
    assert (
        service.largest_worker_vram_gb(
            service.find_variant(RECIPE, "vllm:default:h200:single_node_tp"),
            [worker],
        )
        == eight
    )


@pytest.mark.parametrize("vram_gb, fit", [(2000, RecipeFitEnum.MATCHED), (4096, None)])
def test_a_spanning_variant_is_sized_against_the_workers_it_spans(vram_gb, fit):
    workers = [linux_nvidia_26_H200_141gx8(), linux_nvidia_26_H200_141gx8()]
    one_worker = service.largest_worker_vram_gb(
        service.find_variant(RECIPE, "vllm:default:h200:single_node_tp"), workers
    )

    result = service.static_fit(
        spanning_variant(vram_gb=vram_gb), workers, CUDA_VERSIONS
    )

    # 2000 GB is beyond one worker but within two.
    assert one_worker < 2000
    assert result.fit == (fit or RecipeFitEnum.INCOMPATIBLE)
    if fit is None:
        assert result.required_vram_gb == 4096
        assert 2 * one_worker <= result.available_vram_gb < 4096


def test_a_spanning_variant_deploys_distributed_across_workers():
    rendered = service.render_variant(RECIPE, spanning_variant(), {}, "0.33.0")
    assert rendered.distributed_inference_across_workers is True
    assert rendered.backend_parameters[0] == "--tensor-parallel-size=16"


def test_a_variant_saying_nothing_of_spanning_workers_leaves_it_to_the_backend():
    unsaid = service.find_variant(
        RECIPE, "vllm:default:h200:single_node_tp"
    ).model_copy(update={"hardware": None})
    spec = service.evaluation_spec(RECIPE, unsaid, None, None, None, 1)
    assert "distributed_inference_across_workers" not in spec.model_fields_set

    spec = service.evaluation_spec(RECIPE, spanning_variant(), None, None, None, 1)
    assert spec.distributed_inference_across_workers is True


@pytest.mark.parametrize("prefill_workers, spanned", [(1, 2), (2, 3)])
def test_a_disaggregated_variant_for_any_hardware_spans_its_roles_workers(
    prefill_workers, spanned
):
    pd = disaggregated_variant(prefill_workers, hardware=None)
    assert service.spanned_workers(pd) == spanned


@pytest.mark.parametrize(
    "counts, shortage",
    [
        ([1, 1, 1, 1], (8, 2, 0)),
        ([8, 2, 2, 2], (8, 2, 1)),
        ([8, 8, 2, 1], None),
        ([2, 8, 2, 8], None),
    ],
)
@pytest.mark.parametrize("named_hardware", [False, True])
def test_pd_checks_each_roles_worker_and_replica_counts(
    counts, shortage, named_hardware
):
    pd = disaggregated_variant(prefill_workers=2)
    if named_hardware:
        pd.hardware.worker_count = 4
    else:
        pd.hardware = None
    decode = pd.disaggregation.members[1]
    decode.gpu_count = 2
    decode.replicas = 2
    pd.disaggregation.roles.append(RecipeRole(name="router", replicas=2))
    workers = []
    for count in counts:
        worker = linux_nvidia_26_H200_141gx8()
        worker.status.gpu_devices = worker.status.gpu_devices[:count]
        workers.append(worker)

    result = service.static_fit(pd, workers, CUDA_VERSIONS)
    if shortage:
        assert result.fit == RecipeFitEnum.INCOMPATIBLE
        assert (
            result.gpus_per_worker,
            result.required_workers,
            result.available_workers,
        ) == shortage
    else:
        expected = RecipeFitEnum.MATCHED
        if named_hardware and counts == [8, 8, 2, 1]:
            expected = RecipeFitEnum.COMPATIBLE
        assert result.fit == expected


def test_pd_roles_can_share_an_explicit_single_worker_layout():
    pd = disaggregated_variant()
    pd.hardware.worker_count = 1
    for role in pd.disaggregation.members:
        role.gpu_count = 4
    result = service.static_fit(pd, [linux_nvidia_26_H200_141gx8()], CUDA_VERSIONS)
    assert result.fit == RecipeFitEnum.MATCHED


def epd_shared_worker_variant(synthesized_hardware):
    epd = disaggregated_variant(hardware=None, vram_gb=None)
    epd.disaggregation.topology = "epd"
    epd.disaggregation.roles = [
        RecipeRole(name="encoder"),
        RecipeRole(name="prefill", replicas=2),
        RecipeRole(name="decode"),
    ]
    if synthesized_hardware:
        epd.hardware = RecipeHardware(**H200, gpu_count=1, worker_count=4)
    return epd


@pytest.mark.parametrize("synthesized_hardware", [False, True])
def test_epd_group_members_can_share_one_workers_cards(synthesized_hardware):
    epd = epd_shared_worker_variant(synthesized_hardware)
    worker = linux_nvidia_26_H200_141gx8()
    worker.status.gpu_devices = worker.status.gpu_devices[:2]

    result = service.static_fit(epd, [worker], CUDA_VERSIONS)
    assert service.declared_hardware_met(epd, [worker]) is not synthesized_hardware
    assert result.fit == (
        RecipeFitEnum.COMPATIBLE if synthesized_hardware else RecipeFitEnum.MATCHED
    )
    assert (
        result.required_workers,
        result.available_workers,
        result.gpus_per_worker,
    ) == (None, None, None)
    rendered = service.render_variant(RECIPE, epd, {})
    assert rendered.distributed_inference_across_workers is False


@pytest.mark.asyncio
async def test_epd_group_members_sharing_cards_are_still_scheduled(monkeypatch):
    from gpustack.scheduler import scheduler

    epd = epd_shared_worker_variant(synthesized_hardware=True)
    recipe = RECIPE.model_copy(update={"variants": [epd]})
    worker = linux_nvidia_26_H200_141gx8()
    worker.status.gpu_devices = worker.status.gpu_devices[:2]
    evaluate = AsyncMock(return_value=ModelEvaluationResult(compatible=True))
    monkeypatch.setattr("gpustack.scheduler.evaluator.evaluate_model", evaluate)
    monkeypatch.setattr(
        scheduler,
        "resolve_scheduling_backend_families",
        AsyncMock(return_value={None: {}}),
    )

    response = await service.evaluate_recipe(
        None, None, recipe, None, [worker], CUDA_VERSIONS, backend="vLLM"
    )

    assert evaluate.await_count == 1
    spec = evaluate.await_args.args[2]
    assert {
        role.name: role.replicas for role in spec.roles if role.name != "router"
    } == {
        "encoder": 1,
        "prefill": 2,
        "decode": 1,
    }
    (fit,) = response.variants
    assert fit.fit == RecipeFitEnum.COMPATIBLE


def test_pd_vram_counts_each_replica_and_its_own_cards():
    pd = disaggregated_variant(hardware=None, vram_gb=600)
    decode = pd.disaggregation.members[1]
    decode.gpu_count = 2
    decode.replicas = 2
    workers = [linux_nvidia_26_H200_141gx8() for _ in range(3)]
    for worker in workers:
        for gpu in worker.status.gpu_devices:
            gpu.memory.total = 100 * 1024**3
    result = service.static_fit(pd, workers, CUDA_VERSIONS)
    assert result.fit == RecipeFitEnum.INCOMPATIBLE
    assert result.required_vram_gb == 1800
    assert result.available_vram_gb == 1200
    assert "largest 2 workers" in result.messages[0]


def test_epd_does_not_budget_a_full_language_model_for_the_encoder():
    epd = disaggregated_variant(hardware=None, vram_gb=10000)
    epd.disaggregation.topology = "epd"
    epd.disaggregation.roles.append(RecipeRole(name="encoder", replicas=2))
    workers = [linux_nvidia_26_H200_141gx8() for _ in range(4)]
    result = service.static_fit(epd, workers, CUDA_VERSIONS)
    assert result.required_vram_gb == 20000


@pytest.mark.parametrize("declare_hardware", [True, False])
def test_epd_encoder_cards_cannot_satisfy_checkpoint_memory(declare_hardware):
    epd = disaggregated_variant(vram_gb=100)
    epd.disaggregation.topology = "epd"
    epd.disaggregation.roles.append(RecipeRole(name="encoder", replicas=2))
    for role in epd.disaggregation.members:
        role.gpu_count = 4
    if declare_hardware:
        epd.hardware.worker_count = epd.hardware.gpu_count = 4
    else:
        epd.hardware = None
    workers = [linux_nvidia_26_H200_141gx8() for _ in range(4)]
    for worker in workers:
        worker.status.gpu_devices = worker.status.gpu_devices[:4]
        for gpu in worker.status.gpu_devices:
            gpu.memory.total = 16 * 1024**3
    short = service.static_fit(epd, workers[:3], CUDA_VERSIONS)
    assert short.fit == RecipeFitEnum.INCOMPATIBLE
    assert short.required_vram_gb == 200
    result = service.static_fit(epd, workers, CUDA_VERSIONS)
    assert result.fit == RecipeFitEnum.INCOMPATIBLE
    assert result.required_vram_gb == 200
    assert result.available_vram_gb == 128
    assert "largest 2 workers" in result.messages[0]


@pytest.mark.parametrize("workers,encoders", [(1, 1), (2, 5)])
def test_epd_shared_workers_reserve_encoder_cards_for_the_vision_tower(
    workers, encoders
):
    epd = disaggregated_variant(vram_gb=500)
    epd.disaggregation.topology = "epd"
    epd.disaggregation.roles.append(RecipeRole(name="encoder", gpu_count=2))
    for role in epd.disaggregation.members[:2]:
        role.gpu_count = 3
    epd.hardware.worker_count = workers
    epd.disaggregation.members[-1].replicas = encoders
    worker = linux_nvidia_26_H200_141gx8()
    for gpu in worker.status.gpu_devices:
        gpu.memory.total = 100 * 1024**3
    result = service.static_fit(epd, [worker] * workers, CUDA_VERSIONS)
    assert result.available_vram_gb == 600


def test_disaggregated_group_needs_enough_workers_for_each_roles_cards():
    pd = disaggregated_variant(hardware=None)
    prefill = pd.disaggregation.members[0]
    decode = pd.disaggregation.members[1]
    prefill.gpu_count = 8
    prefill.worker_count = 1
    decode.gpu_count = 2
    decode.worker_count = 3
    whole = linux_nvidia_26_H200_141gx8()
    small = linux_nvidia_26_H200_141gx8()
    small.status.gpu_devices = small.status.gpu_devices[:2]

    result = service.static_fit(pd, [whole, small], CUDA_VERSIONS)

    assert result.fit == RecipeFitEnum.INCOMPATIBLE
    assert (
        result.gpus_per_worker,
        result.required_workers,
        result.available_workers,
    ) == (2, 3, 2)


@pytest.mark.parametrize("cards, expected", [(1, "short"), (2, "fit")])
def test_epd_checkpoint_memory_can_share_cards_on_one_worker(cards, expected):
    epd = epd_shared_worker_variant(synthesized_hardware=True).model_copy(
        update={"vram_gb": 20}
    )
    worker = linux_nvidia_26_H200_141gx8()
    worker.status.gpu_devices = worker.status.gpu_devices[:cards]
    for gpu in worker.status.gpu_devices:
        gpu.memory.total = 48 * 1024**3

    result = service.static_fit(epd, [worker], CUDA_VERSIONS)

    assert service.largest_worker_vram_gb(epd, [worker]) == 48 * cards
    if expected == "short":
        assert result.fit == RecipeFitEnum.INCOMPATIBLE
        assert result.required_vram_gb == 60
        assert result.available_vram_gb == 48
        assert "largest worker has 48 GB" in result.messages[0]
    else:
        assert result.fit == RecipeFitEnum.COMPATIBLE
        assert result.required_vram_gb is None
        assert result.available_vram_gb is None


@pytest.mark.parametrize("synthesized_hardware", [False, True])
def test_pd_checkpoint_memory_allows_replicas_to_share_one_workers_cards(
    synthesized_hardware,
):
    pd = disaggregated_variant(vram_gb=60)
    pd.disaggregation.roles = [
        RecipeRole(name="prefill", gpu_count=1, replicas=2),
        RecipeRole(name="decode", gpu_count=1, replicas=2),
    ]
    if synthesized_hardware:
        pd.hardware = RecipeHardware(**H200, gpu_count=1, worker_count=4)
    else:
        pd.hardware = None
    worker = linux_nvidia_26_H200_141gx8()
    worker.status.gpu_devices = worker.status.gpu_devices[:2]

    result = service.static_fit(pd, [worker], CUDA_VERSIONS)

    assert service.largest_worker_vram_gb(pd, [worker]) == 282
    assert result.fit == (
        RecipeFitEnum.COMPATIBLE if synthesized_hardware else RecipeFitEnum.MATCHED
    )
    assert result.required_vram_gb is None


def test_pd_checkpoint_memory_fits_a_declared_two_worker_layout_on_one_worker():
    pd = disaggregated_variant(hardware=None, vram_gb=403)
    for role in pd.disaggregation.members:
        role.gpu_count = 4
    pd.hardware = RecipeHardware(**H200, gpu_count=4, worker_count=2)
    worker = linux_nvidia_26_H200_141gx8()
    for gpu in worker.status.gpu_devices:
        gpu.memory.total = 192 * 1024**3

    result = service.static_fit(pd, [worker], CUDA_VERSIONS)

    assert service.largest_worker_vram_gb(pd, [worker]) == 1536
    assert result.fit == RecipeFitEnum.COMPATIBLE
    assert result.required_vram_gb is None


def catalog_spec_variant(**spec):
    data = {
        "mode": "standard",
        "source": "huggingface",
        "huggingface_repo_id": "org/New-8B",
        "backend": "vLLM",
        **spec,
    }
    recipe = service.catalog_recipe(model_set(specs=[data]), SourceTypeEnum.BUILTIN)
    return recipe, recipe.variants[0]


@pytest.mark.parametrize(
    "gpu_filters, workers, fit",
    [
        (None, [linux_nvidia_26_H200_141gx8()], RecipeFitEnum.MATCHED),
        ({"vendor": "nvidia"}, [linux_nvidia_26_H200_141gx8()], RecipeFitEnum.MATCHED),
        (
            {"vendor": "nvidia", "compute_capability": ">=10.0"},
            [linux_nvidia_26_H200_141gx8()],
            RecipeFitEnum.INCOMPATIBLE,
        ),
        (
            {"vendor": "ascend"},
            [linux_nvidia_26_H200_141gx8()],
            RecipeFitEnum.INCOMPATIBLE,
        ),
    ],
)
def test_a_catalog_spec_is_matched_when_the_cluster_meets_its_gpu_filters(
    gpu_filters, workers, fit
):
    _, catalog_variant = catalog_spec_variant(gpu_filters=gpu_filters)
    assert service.static_fit(catalog_variant, workers, CUDA_VERSIONS).fit == fit


@pytest.mark.parametrize(
    "backend_version, fit, version",
    [
        ("0.31.0", RecipeFitEnum.MATCHED, "0.31.0"),
        ("0.30.0", RecipeFitEnum.INCOMPATIBLE, None),
    ],
)
def test_a_catalog_spec_version_is_the_one_version_it_runs(
    backend_version, fit, version
):
    _, catalog_variant = catalog_spec_variant(backend_version=backend_version)
    result = service.static_fit(
        catalog_variant, [linux_nvidia_26_H200_141gx8()], CUDA_VERSIONS
    )
    assert (result.fit, result.version) == (fit, version)


def test_an_unavailable_backend_cannot_be_selected_by_default():
    _, catalog_variant = catalog_spec_variant(backend="Unreleased")
    result = service.static_fit(
        catalog_variant, [linux_nvidia_26_H200_141gx8()], catalog()
    )
    assert (result.fit, result.version) == (RecipeFitEnum.INCOMPATIBLE, None)


def test_upstream_variants_no_version_gpustack_runs_satisfies_are_not_offered():
    newer = RECIPE.model_copy(
        update={
            "name": "org/Newer-8B",
            "variants": [
                v.model_copy(update={"backend_version": ">=0.40.0"})
                for v in RECIPE.variants
            ],
        }
    )
    platforms = {
        p: CUDA_VERSIONS.platform_versions(*p)
        for r in (RECIPE, newer)
        for v in r.variants
        if (p := service._platform(v))
    }

    kept = service.runnable_upstream([RECIPE, newer], platforms)

    # A model needing a newer engine than GPUStack ships is left out, and of
    # one it can run, only what a shipped version satisfies (SGLang needs
    # 0.5.10, 0.5.9 ships).
    (recipe,) = kept
    assert recipe.name == RECIPE.name
    assert [v.backend for v in recipe.variants] == ["vLLM", "vLLM"]


def test_unconstrained_maintained_profile_requires_an_available_runner():
    profile = variant(
        "maintained",
        backend_version=None,
        origin={"source": service.MAINTAINED_RECIPE_SOURCE},
    )
    recipe = Recipe.model_validate({**RECIPE.model_dump(), "variants": [profile]})
    assert service.runnable_upstream([recipe], {}) == []
    versions = {("vLLM", "nvidia", None): {"0.30.0"}}
    assert service.runnable_upstream([recipe], versions) == [recipe]


def test_ones_own_configurations_are_kept_whatever_version_they_name():
    # For a backend of an Org's own, or a version GPUStack deprecated.
    own = RECIPE.model_copy(
        update={
            "variants": [
                v.model_copy(
                    update={
                        "backend_version": "==b5000",
                        "verification": RecipeVerificationEnum.CUSTOM_PROVIDED,
                    }
                )
                for v in RECIPE.variants
            ]
        }
    )
    platforms = {
        p: CUDA_VERSIONS.platform_versions(*p)
        for v in own.variants
        if (p := service._platform(v))
    }

    (recipe,) = service.runnable_upstream([own], platforms)

    assert recipe.variants == own.variants


@pytest.mark.asyncio
async def test_backends_are_ranked_without_evaluating_variants(monkeypatch):
    evaluate = AsyncMock()
    monkeypatch.setattr("gpustack.scheduler.evaluator.evaluate_model", evaluate)

    response = await service.evaluate_recipe(
        None,
        None,
        RECIPE,
        ModelSource(source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/New-8B"),
        [linux_nvidia_26_H200_141gx8()],
        CUDA_VERSIONS,
    )

    assert [(b.backend, b.fit) for b in response.backends] == [
        ("vLLM", RecipeFitEnum.MATCHED),
        ("SGLang", RecipeFitEnum.INCOMPATIBLE),
    ]
    assert response.variants == []
    evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_variants_are_evaluated_on_hardware_alone(monkeypatch):
    results = {
        "8": ModelEvaluationResult(compatible=True),
    }
    evaluate = AsyncMock(
        side_effect=lambda config, session, spec, *args, **kwargs: results.get(
            spec.backend_parameters[0].rsplit("=", 1)[1],
            ModelEvaluationResult(
                compatible=False, compatibility_messages=["does not fit"]
            ),
        )
    )
    monkeypatch.setattr("gpustack.scheduler.evaluator.evaluate_model", evaluate)

    response = await service.evaluate_recipe(
        None,
        None,
        RECIPE,
        ModelSource(source=SourceEnum.LOCAL_PATH, local_path="/data/new"),
        [linux_nvidia_26_H200_141gx8()],
        CUDA_VERSIONS,
        cluster_id=1,
        backend="vLLM",
    )

    assert {v.name: v.fit for v in response.variants} == {
        "vllm:default:h200:single_node_tp": RecipeFitEnum.MATCHED,
        "vllm:fp8:h200:single_node_tp": RecipeFitEnum.MATCHED,
    }
    for call in evaluate.await_args_list:
        spec, workers, model_instances = call.args[2:5]
        # No running instance is counted: the fit describes the cards.
        assert model_instances == []
        assert call.kwargs["cache_instances"] == []
        view = call.kwargs["resource_view"]
        assert view.reservation_key() == {}
        assert all(not view.allocated(worker.id).vram for worker in workers)
        # The user's own source is evaluated, not the recipe's repository.
        assert spec.local_path == "/data/new"
        assert spec.backend_version == "0.33.0"


@pytest.mark.asyncio
async def test_variants_are_scheduled_one_at_a_time_over_the_request_s_session(
    monkeypatch,
):
    from gpustack.scheduler import scheduler

    running = []

    async def one_at_a_time(config, session, spec, *args, **kwargs):
        assert not running, "two evaluations shared the session at once"
        running.append(spec)
        await asyncio.sleep(0)
        running.pop()
        return ModelEvaluationResult(compatible=True)

    resolve = AsyncMock(return_value={None: {}})
    monkeypatch.setattr("gpustack.scheduler.evaluator.evaluate_model", one_at_a_time)
    monkeypatch.setattr(scheduler, "resolve_scheduling_backend_families", resolve)

    response = await service.evaluate_recipe(
        None,
        None,
        RECIPE,
        None,
        [linux_nvidia_26_H200_141gx8()],
        CUDA_VERSIONS,
        cluster_id=1,
        backend="vLLM",
    )

    assert {v.fit for v in response.variants} == {RecipeFitEnum.MATCHED}
    # The backends' families are resolved once, for every variant.
    assert resolve.await_count == 1


@pytest.mark.asyncio
async def test_a_verdict_is_kept_while_the_defaults_it_was_made_with_are(monkeypatch):
    evaluate = AsyncMock(return_value=ModelEvaluationResult(compatible=True))
    monkeypatch.setattr("gpustack.scheduler.evaluator.evaluate_model", evaluate)
    revision = ["a"]

    async def current_revision():
        return revision[0]

    monkeypatch.setattr(service, "evaluation_defaults_revision", current_revision)

    async def judge():
        await service.evaluate_recipe(
            None,
            None,
            RECIPE,
            None,
            [linux_nvidia_26_H200_141gx8()],
            CUDA_VERSIONS,
            cluster_id=1,
            backend="vLLM",
        )

    await judge()
    scheduled = evaluate.await_count
    await judge()
    assert evaluate.await_count == scheduled
    # A backend or the catalog changed what a spec is completed with.
    revision[0] = "b"
    await judge()
    assert evaluate.await_count == 2 * scheduled > 0


@pytest.mark.asyncio
async def test_without_a_model_each_variant_is_evaluated_on_its_checkpoint(
    monkeypatch,
):
    evaluate = AsyncMock(return_value=ModelEvaluationResult(compatible=True))
    monkeypatch.setattr("gpustack.scheduler.evaluator.evaluate_model", evaluate)

    await service.evaluate_recipe(
        None,
        None,
        RECIPE,
        None,
        [linux_nvidia_26_H200_141gx8()],
        CUDA_VERSIONS,
        backend="vLLM",
    )

    assert sorted(
        call.args[2].huggingface_repo_id for call in evaluate.await_args_list
    ) == [
        "org/New-8B",
        "org/New-8B-FP8",
    ]


@pytest.mark.asyncio
async def test_a_quick_evaluation_judges_every_variant_unscheduled(monkeypatch):
    evaluate = AsyncMock()
    monkeypatch.setattr("gpustack.scheduler.evaluator.evaluate_model", evaluate)

    response = await service.evaluate_recipe(
        None,
        None,
        RECIPE,
        None,
        [linux_nvidia_26_H200_141gx8()],
        CUDA_VERSIONS,
        backend="vLLM",
        quick=True,
    )

    assert {v.name: v.fit for v in response.variants} == {
        "vllm:default:h200:single_node_tp": RecipeFitEnum.MATCHED,
        "vllm:fp8:h200:single_node_tp": RecipeFitEnum.MATCHED,
    }
    assert {v.backend_version for v in response.variants} == {"0.33.0"}
    evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_variants_come_deployable_then_own_then_single_worker_first():
    pd = RecipeDisaggregation(
        mode="vllm-nixl",
        roles=[
            RecipeRole(name="prefill", gpu_count=4),
            RecipeRole(name="decode", gpu_count=4),
        ],
    )
    b200 = {"id": "b200", "label": "B200", "gpu_names": ["B200*"]}
    recipe = Recipe(
        **{
            **RECIPE.model_dump(),
            "variants": [
                variant("vllm:b200:tp", hardware=b200),
                variant("vllm:h200:pd", disaggregation=pd),
                variant("vllm:h200:tp"),
                variant("sglang:h200", backend="SGLang", backend_version=">=0.5.9"),
                variant(
                    "sglang:mine",
                    backend="SGLang",
                    backend_version=">=0.5.9",
                    origin={"source": "custom"},
                ),
            ],
        }
    )

    response = await service.evaluate_recipe(
        None,
        None,
        recipe,
        None,
        [linux_nvidia_26_H200_141gx8()],
        CUDA_VERSIONS,
        quick=True,
    )

    assert [(v.name, v.fit) for v in response.variants] == [
        # An admin's own ahead of the platform's, whatever its backend.
        ("sglang:mine", RecipeFitEnum.MATCHED),
        # One worker serving it ahead of prefill and decode apart.
        ("vllm:h200:tp", RecipeFitEnum.MATCHED),
        ("sglang:h200", RecipeFitEnum.MATCHED),
        ("vllm:h200:pd", RecipeFitEnum.MATCHED),
        # Written for cards the cluster lacks: deployable, but last.
        ("vllm:b200:tp", RecipeFitEnum.COMPATIBLE),
    ]


@pytest.mark.parametrize(
    "name, variants, expected",
    [
        # A catalog card is for the checkpoints its own specs deploy.
        (
            "org/New-8B-0528",
            [
                variant("vllm:old", repo="org/New-8B"),
                variant("vllm:new", repo="org/New-8B-0528"),
                variant(
                    "catalog-standard",
                    repo="org/New-8B-0528",
                    origin={"source": "gpustack-catalog"},
                ),
            ],
            ["vllm:new", "catalog-standard", "vllm:old"],
        ),
        # A card only upstream recipes make is for the model it is named by.
        (
            "org/New-8B",
            [
                variant("vllm:nvfp4", repo="nvidia/New-8B-NVFP4"),
                variant("vllm:bf16", repo="org/New-8B"),
            ],
            ["vllm:bf16", "vllm:nvfp4"],
        ),
    ],
)
@pytest.mark.asyncio
async def test_from_its_card_a_recipe_offers_the_cards_checkpoint_first(
    name, variants, expected
):
    recipe = Recipe(**{**RECIPE.model_dump(), "name": name, "variants": variants})

    async def order(source=None):
        response = await service.evaluate_recipe(
            None,
            None,
            recipe,
            source,
            [linux_nvidia_26_H200_141gx8()],
            CUDA_VERSIONS,
            quick=True,
        )
        return [v.name for v in response.variants]

    assert await order() == expected
    # Deploying a model of its own, the form offers the recipe as written.
    assert await order(
        ModelSource(source=SourceEnum.HUGGING_FACE, huggingface_repo_id="x/y")
    ) == [v["name"] for v in variants]


@pytest.mark.asyncio
async def test_the_form_offers_those_written_for_its_checkpoint_first():
    recipe = Recipe(
        **{
            **RECIPE.model_dump(),
            "variants": [
                variant("vllm:base", repo="org/New-8B"),
                variant("vllm:tuned", repo="org/New-8B-Tuned"),
            ],
        }
    )
    source = ModelSource(
        source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/New-8B-Tuned"
    )

    response = await service.evaluate_recipe(
        None,
        None,
        recipe,
        source,
        [linux_nvidia_26_H200_141gx8()],
        CUDA_VERSIONS,
        quick=True,
    )

    assert [v.name for v in response.variants] == ["vllm:tuned", "vllm:base"]


@pytest.mark.asyncio
async def test_an_evaluation_failure_is_reported_with_its_reasons(monkeypatch):
    evaluate = AsyncMock(
        return_value=ModelEvaluationResult(
            compatible=False,
            compatibility_messages=["not enough memory"],
            scheduling_messages=["worker-1: 2 GPUs free"],
        )
    )
    monkeypatch.setattr("gpustack.scheduler.evaluator.evaluate_model", evaluate)

    response = await service.evaluate_recipe(
        None,
        None,
        RECIPE,
        ModelSource(source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/New-8B"),
        [linux_nvidia_26_H200_141gx8()],
        CUDA_VERSIONS,
        backend="vLLM",
        names=["vllm:default:h200:single_node_tp"],
    )

    (fit,) = response.variants
    assert fit.fit == RecipeFitEnum.INCOMPATIBLE
    assert fit.messages == ["not enough memory", "worker-1: 2 GPUs free"]


# --- rendering ------------------------------------------------------------------


def render(choices=None):
    variant = service.find_variant(RECIPE, "vllm:default:h200:single_node_tp")
    return service.render_variant(RECIPE, variant, choices or {}, "0.33.0")


def test_a_variant_renders_with_its_default_features():
    rendered = render()

    assert rendered.backend_parameters == [
        "--tensor-parallel-size=8",
        "--tool-call-parser=new",
        "--enable-auto-tool-choice",
    ]
    assert rendered.backend_version == "0.33.0"
    assert rendered.categories == ["llm"]
    assert rendered.distributed_inference_across_workers is False
    assert rendered.requires_hf_access is False


def test_a_feature_can_be_turned_off_and_another_on_in_a_mode():
    rendered = render(
        {
            "tool_calling": RecipeFeatureChoice(enabled=False),
            "spec_decoding": RecipeFeatureChoice(enabled=True, mode="eagle3"),
        }
    )

    assert rendered.backend_parameters == ["--tensor-parallel-size=8"]
    assert rendered.fields["speculative_config"] == {
        "enabled": True,
        "algorithm": "e3",
    }
    # Its draft model comes from Hugging Face, which the workers need.
    assert rendered.requires_hf_access is True


def test_a_moded_feature_turned_on_without_a_mode_takes_the_default_mode():
    rendered = render({"spec_decoding": RecipeFeatureChoice(enabled=True)})
    assert rendered.fields["speculative_config"]["algorithm"] == "mtp"


@pytest.mark.parametrize(
    "model",
    [
        ModelSource(source="local_path", local_path="/models/mine"),
        ModelSource(
            source="huggingface",
            huggingface_repo_id="org/Mine",
            huggingface_filename="mine.gguf",
        ),
        ModelSource(
            source="model_scope",
            model_scope_model_id="OrgCN/Mine",
            model_scope_file_path="weights/mine.gguf",
        ),
    ],
)
def test_render_preserves_the_requested_checkpoint_without_catalog_fields(model):
    recipe, variant = catalog_spec_variant(huggingface_filename="catalog.gguf")
    rendered = service.render_variant(recipe, variant, {}, model=model)

    assert rendered.model_source == model
    assert not set(ModelSource.model_fields).intersection(rendered.fields)


def test_a_catalog_spec_renders_its_own_checkpoint_and_deployment_fields():
    recipe, catalog_variant = catalog_spec_variant(
        source="model_scope",
        model_scope_model_id="org/New-8B",
        model_scope_file_path="weights/catalog.gguf",
        huggingface_repo_id=None,
        quantization="FP8",
        image_name="example/vllm:custom",
        categories=["embedding"],
        env={"A": "1"},
    )

    rendered = service.render_variant(recipe, catalog_variant, {})

    assert rendered.model_source == ModelSource(
        source=SourceEnum.MODEL_SCOPE,
        model_scope_model_id="org/New-8B",
        model_scope_file_path="weights/catalog.gguf",
    )
    assert rendered.quantization == "FP8"
    assert rendered.fields == {"image_name": "example/vllm:custom"}
    assert rendered.categories == ["embedding"]
    assert rendered.env == {"A": "1"}
    # Unset in the spec, so vLLM's default.
    assert rendered.distributed_inference_across_workers is True


def test_a_stored_catalog_spec_carries_only_what_it_sets():
    # The catalog table stores each spec with every field written out.
    stored = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/New-8B",
        backend="vLLM",
        image_name="example/vllm:custom",
    ).model_dump()
    recipe = service.catalog_recipe(model_set(specs=[stored]), SourceTypeEnum.BUILTIN)

    assert recipe.variants[0].deployment == {
        "image_name": "example/vllm:custom",
        "distributed_inference_across_workers": True,
    }


def test_route_is_mounted_at_the_tier_that_deploys_models():
    from gpustack.routes import recipes as recipe_routes
    from gpustack.routes.routes import _org_owner_only, tenant_routers

    (mount,) = [m for m in tenant_routers if m["router"] is recipe_routes.router]
    assert mount["dependencies"] is _org_owner_only


# --- for any model ------------------------------------------------------------------

GENERIC = Recipe(
    name=service.GENERIC_RECIPE_NAME,
    title="Any model",
    generic=True,
    variants=[
        variant(
            "team:h200:throughput",
            repo="",
            features=[],
            default_features=[],
            backend_parameters=["--max-num-seqs=256"],
            verification="custom-provided",
            origin={"source": "custom"},
        )
    ],
)


def test_configurations_for_any_model_join_no_model_and_are_no_card():
    index = service.RecipeIndex.build(
        [RECIPE, GENERIC], [(model_set(), SourceTypeEnum.BUILTIN, "")]
    )

    generic = index.recipes[service.GENERIC_RECIPE_ID]
    assert generic.name == GENERIC.name
    assert [v.name for v in generic.variants] == [v.name for v in GENERIC.variants]
    assert service.GENERIC_RECIPE_ID not in index.upstream_only
    assert all(service.GENERIC_RECIPE_ID not in ids for ids in index.by_repo.values())
    assert "team:h200:throughput" not in [
        v.name for v in index.recipes["new-8b"].variants
    ]


def test_a_configuration_for_any_model_deploys_the_forms_model():
    model = ModelSource(source="huggingface", huggingface_repo_id="org/Mine-7B")
    rendered = service.render_variant(
        GENERIC, GENERIC.variants[0], {}, "0.33.0", model=model
    )
    assert rendered.model_source == model
    assert rendered.backend_parameters == ["--max-num-seqs=256"]


@pytest.mark.parametrize(
    "filters, expected",
    [
        ({}, ["team:h200:throughput", *[v.name for v in RECIPE.variants]]),
        ({"source": "generic"}, ["team:h200:throughput"]),
        ({"source": "custom"}, ["team:h200:throughput"]),
        ({"source": "platform"}, [v.name for v in RECIPE.variants]),
        ({"backend": "SGLang"}, ["sglang:h200:default"]),
        ({"vendor": "amd"}, []),
        ({"search": "throughput"}, ["team:h200:throughput"]),
        ({"search": "new-8b", "verified": True}, []),
    ],
)
def test_every_configuration_is_listed_flat_and_filtered(filters, expected):
    index = service.RecipeIndex.build([RECIPE, GENERIC])

    rows = service.variant_rows(index, **filters)

    assert [r.variant.name for r in rows] == expected


def test_custom_configurations_mix_model_scopes_ahead_of_catalogs():
    recipe = RECIPE.model_copy(deep=True)
    for name in ["Zeta", "Alpha"]:
        recipe.variants.append(
            RecipeVariant(**variant(name, origin={"source": "custom"}))
        )
    index = service.RecipeIndex.build([recipe, GENERIC])

    assert [r.variant.name for r in service.variant_rows(index)] == [
        "Alpha",
        "team:h200:throughput",
        "Zeta",
        *[v.name for v in RECIPE.variants],
    ]


@pytest.mark.parametrize(
    "filters, expected",
    [
        ({"source": "gpustack"}, ["maintained", "builtin"]),
        ({"source": "vllm"}, ["vllm", "omni"]),
        ({"source": "sglang"}, ["sglang"]),
        ({"source": "community"}, ["anonymous", "credited"]),
        ({"source": "vllm", "origin": "vllm-omni"}, ["omni"]),
        ({"origin": "gpustack-recipes"}, ["maintained"]),
        ({"origin": "community"}, ["anonymous", "credited"]),
        ({"origin": "custom"}, ["specific", "team:h200:throughput"]),
        ({"origin": "custom-catalog"}, ["catalog"]),
        ({"origin": "custom", "source": "generic"}, ["team:h200:throughput"]),
        ({"source": "custom"}, ["specific", "team:h200:throughput", "catalog"]),
    ],
)
def test_source_groups_and_exact_origins_filter_the_listing(filters, expected):
    recipe = RECIPE.model_copy(deep=True)
    recipe.variants = [
        RecipeVariant(**variant(name, origin=origin))
        for name, origin in [
            ("maintained", {"source": "gpustack-recipes"}),
            ("builtin", {"source": "gpustack-catalog"}),
            ("vllm", {"source": "vllm-recipes"}),
            ("omni", {"source": "vllm-omni"}),
            ("sglang", {"source": "sgl-cookbook"}),
            ("anonymous", {"source": "gpustack-recipes", "community": True}),
            ("credited", {"source": "gpustack-recipes", "contributor": "tester"}),
            ("catalog", {"source": "custom-catalog"}),
            ("specific", {"source": "custom"}),
        ]
    ]
    index = service.RecipeIndex.build([recipe, GENERIC])
    assert [r.variant.name for r in service.variant_rows(index, **filters)] == expected


def row(title, model="New-8B", version=None, source="vllm-recipes", generic=False):
    return RecipeVariantRow(
        recipe_id=model,
        recipe_name=model,
        recipe_title=model,
        generic=generic,
        variant=RecipeVariant(
            name=title,
            title=title,
            backend="vLLM",
            backend_version=version,
            repo_id=model,
            origin={"source": source},
        ),
    )


def test_source_sort_keeps_each_display_group_together_in_listing_order():
    community = row("community", source="gpustack-recipes")
    community.variant.origin.community = True
    rows = [
        row("omni", source="vllm-omni"),
        row("maintained", source="gpustack-recipes"),
        row("catalog", source="custom-catalog"),
        row("vllm", source="vllm-recipes"),
        row("builtin", source="gpustack-catalog"),
        row("custom", source="custom"),
        community,
        row("sglang", source="sgl-cookbook"),
    ]
    ordered = service.sort_variant_rows(rows, [("source", "asc")])
    assert [r.variant.name for r in ordered] == [
        "community",
        "catalog",
        "custom",
        "maintained",
        "builtin",
        "sglang",
        "omni",
        "vllm",
    ]


SORTABLE_ROWS = [
    row("b", version=">=0.10.0", source="sgl-cookbook"),
    row("A", model="Zeta", version="==0.9.2"),
    row("c", model="Any", generic=True),
    row("d", model="alpha", version=">=0.10.0.post1", source="custom"),
]


@pytest.mark.parametrize(
    "sort_by, expected",
    [
        (None, ["b", "A", "c", "d"]),
        ("title", ["A", "b", "c", "d"]),
        ("-title", ["d", "c", "b", "A"]),
        ("model", ["d", "c", "b", "A"]),
        # By version, any version first; alike, as listed.
        ("backend_version", ["c", "A", "b", "d"]),
        ("-backend_version", ["d", "b", "A", "c"]),
        ("source,-title", ["d", "b", "c", "A"]),
    ],
)
def test_configurations_are_listed_in_the_order_asked_for(sort_by, expected):
    params = RecipeVariantListParams(sort_by=sort_by)

    rows = service.sort_variant_rows(SORTABLE_ROWS, params.order_by)

    assert [r.variant.title for r in rows] == expected


def test_configurations_can_be_ordered_by_each_field_the_listing_names():
    assert set(RecipeVariantListParams.sortable_fields) == set(service._ROW_ORDER)


def test_a_variant_naming_no_default_features_takes_its_features_defaults():
    recipe = Recipe(
        name="org/Hand",
        title="Hand",
        features=[
            {"name": "on", "backend": "vLLM", "args": ["--on"]},
            {"name": "off", "backend": "vLLM", "args": ["--off"], "default": False},
        ],
        variants=[
            {
                k: v
                for k, v in variant("unnamed", features=["on", "off"]).items()
                if k != "default_features"
            },
            variant("none", features=["on", "off"], default_features=[]),
        ],
    )

    assert [v.default_features for v in recipe.variants] == [["on"], []]
    rendered = service.render_variant(recipe, recipe.variants[0], {}, "0.33.0")
    assert "--on" in rendered.backend_parameters
    assert "--off" not in rendered.backend_parameters


def test_a_variant_turning_its_default_features_off_keeps_them_off_once_stored():
    recipe = Recipe(
        **{
            **RECIPE.model_dump(),
            "variants": [
                variant("none", features=["tool_calling"], default_features=[])
            ],
        }
    )

    stored = Recipe(**recipe.model_dump(mode="json", exclude_defaults=True))

    assert stored.variants[0].default_features == []


@pytest.mark.asyncio
@pytest.mark.parametrize("page, per_page", [(0, 20), (1, 0)])
async def test_the_configuration_list_without_a_page_returns_every_row(
    monkeypatch, page, per_page
):
    from gpustack.routes import recipes as recipe_routes
    from gpustack.schemas.recipes import RecipeVariantListParams

    index = service.RecipeIndex.build([RECIPE])
    monkeypatch.setattr(
        recipe_routes.recipe_service,
        "load_recipe_index",
        AsyncMock(return_value=index),
    )

    listed = await recipe_routes.list_recipe_variants(
        session=None,
        ctx=MagicMock(current_principal_id=None, scoped_cluster_id=None, user=None),
        params=RecipeVariantListParams(page=page, perPage=per_page),
    )

    assert len(listed.items) == len(RECIPE.variants)
    assert listed.pagination.totalPage == 1


def test_recipe_ids_keep_reserved_names_and_paths_distinct():
    names = ["Org/ABC", "Org--ABC", "*", "any-model", "variants", "/data/A", "/data/a"]
    ids = {service.recipe_id(name) for name in names}
    assert len(ids) == len(names)
    assert "variants" not in ids
    assert all("/" not in rid for rid in ids)
    assert service.recipe_id("ORG/abc") == service.recipe_id("org/ABC")


def test_local_catalog_specs_keep_their_checkpoint_and_runtime():
    local = dict(
        source="local_path",
        local_path="/data/A",
        backend="vLLM",
        backend_version="b5000",
        backend_parameters=["--tp=2"],
    )
    for specs in [[local], [local, model_set().specs[0]]]:
        recipe = service.catalog_recipe(model_set(specs=specs), SourceTypeEnum.BUILTIN)
        assert len(recipe.variants) == len(specs)
        variant = recipe.variants[0]
        assert variant.backend_version == "==b5000"
        result = service.render_variant(recipe, variant, {})
        assert result.model_source.local_path == "/data/A"
        assert result.backend_parameters == ["--tp=2"]


def test_checkpoint_aliases_exclude_auxiliary_downloads():
    recipe = OTHER.model_copy(
        update={
            "modelscope_ids": {
                "org/Other-1B": "mirror/Other",
                "org/Draft": "mirror/Draft",
            }
        }
    )
    index = service.RecipeIndex.build([recipe])
    assert "mirror/draft" not in index.by_repo
    assert index.by_repo["mirror/other"] == index.by_repo["org/other-1b"]
    assert service.variants_for_repo(recipe, "mirror/Other") == [
        recipe.variants[0].name
    ]


def test_an_imported_catalog_configuration_overrides_its_spec():
    catalog = service.catalog_recipe(model_set(), SourceTypeEnum.BUILTIN)
    imported = catalog.model_copy(deep=True)
    imported.variants[0].origin.source = "custom"
    imported.variants[0].backend_parameters = ["--changed"]
    service.join_upstream(catalog, imported)
    (only,) = catalog.variants
    assert only.name == imported.variants[0].name
    assert only.backend_parameters == ["--changed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("visible, status", [(False, 404), (True, 403)])
async def test_foreign_cluster_cannot_supply_recipe_workers(
    monkeypatch, visible, status
):
    from types import SimpleNamespace
    from gpustack.api.exceptions import HTTPException
    from gpustack.routes import recipes as routes
    from tests.server.test_custom_recipes import tenant

    ctx = tenant(org=1)
    cluster = SimpleNamespace(id=25, owner_principal_id=2, deleted_at=None)
    if visible:
        ctx.accessible_cluster_ids.add(cluster.id)
    monkeypatch.setattr(routes.Cluster, "one_by_id", AsyncMock(return_value=cluster))
    workers = AsyncMock()
    monkeypatch.setattr(service, "cluster_workers", workers)

    with pytest.raises(HTTPException) as error:
        await routes._cluster_scope(object(), ctx, cluster.id)
    assert error.value.status_code == status
    workers.assert_not_awaited()


@pytest.mark.parametrize("org", [None, 2])
def test_detail_and_render_use_the_same_cluster_owner(monkeypatch, org):
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from gpustack.routes import recipes as routes
    from gpustack.server.deps import get_session, get_tenant_context
    from tests.server.test_custom_recipes import tenant

    from gpustack.api.exceptions import register_handlers

    app = FastAPI()
    register_handlers(app)
    app.include_router(routes.router, prefix="/recipes")
    app.dependency_overrides[get_session] = lambda: object()
    app.dependency_overrides[get_tenant_context] = lambda: tenant(
        org, admin=org is None
    )
    cluster = SimpleNamespace(id=25, owner_principal_id=2, deleted_at=None)
    monkeypatch.setattr(routes.Cluster, "one_by_id", AsyncMock(return_value=cluster))
    monkeypatch.setattr(service, "cluster_workers", AsyncMock(return_value=[]))
    getter = AsyncMock(return_value=OTHER)
    monkeypatch.setattr(service, "get_recipe", getter)
    client = TestClient(app)
    path = "/recipes/org--other-1b"
    detail = client.get(path, params={"cluster_id": 25})
    assert detail.status_code == 200
    data = {
        "cluster_id": 25,
        "variant": OTHER.variants[0].name,
        "revision": detail.json()["revision"],
    }
    assert client.post(path + "/render", json=data).status_code == 200
    assert [call.args[-1] for call in getter.await_args_list] == [2, 2]
    model = ModelSource(source="local_path", local_path="/models/custom")
    response = client.post(path + "/render", json={**data, **model.model_dump()})
    assert response.status_code == 200
    assert response.json()["model_source"] == model.model_dump(mode="json")
    assert (
        client.post(path + "/render", json={**data, "revision": "stale"}).status_code
        == 409
    )
    assert (
        client.post(path + "/evaluate", json={"source": "model_scope"}).status_code
        == 422
    )


@pytest.mark.parametrize(
    "backend,params",
    [
        (
            "vLLM",
            [
                "--speculative-config",
                '{"method":"mtp"}',
                "--speculative-config.num_speculative_tokens=3",
            ],
        ),
        ("vLLM", ["  --speculative_config", '{"method":"mtp"}']),
        ("SGLang", ["--speculative-algorithm=EAGLE", "  --speculative-num-steps", "3"]),
    ],
)
def test_encoder_omits_speculative_settings_shared_by_prefill_and_decode(
    backend, params
):
    variant = disaggregated_variant(
        backend=backend,
        default_features=[],
        backend_parameters=["--tp", "2", *params, "--seed=1"],
        hardware=None,
    )
    pd = variant.disaggregation
    pd.mode = "vllm-nixl" if backend == "vLLM" else "sglang-nixl"
    pd.topology = "epd"
    pd.roles.insert(0, RecipeRole(name="encoder", gpu_count=2))
    assert service._worker_requirements(variant) == [(8, 2), (2, 3)]
    rendered = service.render_variant(RECIPE, variant, {})
    encoder, prefill, decode, router = rendered.fields["roles"]
    assert encoder["backend_parameters"] == ["--tp", "2", "--seed=1"]
    assert (
        encoder["speculative_config"]
        == encoder["extended_kv_cache"]
        == {"enabled": False}
    )
    assert (
        prefill["speculative_config"]["enabled"]
        and decode["speculative_config"]["enabled"]
    )
    assert router == {"name": "router", "replicas": 1}
