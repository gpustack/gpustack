import json
from copy import deepcopy
from datetime import date
from functools import lru_cache
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator
import yaml

from gpustack.schemas.model_sets import ModelSet
from gpustack.schemas.recipes import RecipeDocument, RecipeHardware
from gpustack.schemas.source import SourceTypeEnum
from gpustack.server import recipes as service
from hack import import_recipes as importer


@pytest.mark.parametrize(
    "backend,flags,count,strategy,label,short",
    [
        ("vLLM", "--tensor-parallel-size=1", 1, "single_gpu", "Single GPU", None),
        (
            "vLLM",
            "--tensor-parallel-size=4",
            4,
            "single_node_tp",
            "Tensor Parallel",
            "TP=4",
        ),
        (
            "vLLM",
            "--pipeline-parallel-size=2",
            2,
            "single_node_pp",
            "Pipeline Parallel",
            "PP=2",
        ),
        (
            "vLLM",
            "--tensor-parallel-size=2 --data-parallel-size=4 --enable-expert-parallel",
            8,
            "single_node_tp_dp_ep",
            "Tensor Parallel + Data Parallel + Expert Parallel",
            "TP=2, DP=4, EP",
        ),
        (
            "SGLang",
            "--tp-size=4 --dp-size=2 --enable-dp-attention --ep-size=4",
            4,
            "single_node_tp_dpa_ep",
            "Tensor Parallel + Data Parallel Attention + Expert Parallel",
            "TP=4, DPA=2, EP=4",
        ),
    ],
)
def test_maintained_strategy(backend, flags, count, strategy, label, short):
    params = flags.split()
    assert importer.required_gpus(backend, params) == count
    fields = importer.maintained_strategy(backend, params)
    assert fields["strategy"] == strategy
    assert fields["strategy_label"] == label
    assert fields.get("strategy_short") == short


@pytest.mark.parametrize(
    "config,card,count",
    [
        ("glm_image", "m890", 2),
        ("glm_image", "ascend_910c", 4),
        ("qwen3_tts", "810e", 1),
    ],
)
def test_omni_stage_devices_determine_count_and_strategy(config, card, count):
    params = ["--omni", f"--deploy-config={config}.yaml"]
    profile = importer.MaintainedProfile(
        backend="vLLM",
        backend_version=">=0.33.0",
        hardware=[card],
        gpu_count=count,
        backend_parameters=params,
    )
    entry = importer.load_hardware()[card]
    importer._validate_gpu_count(profile, entry)
    strategy = importer.maintained_strategy("vLLM", params, count)
    assert strategy["strategy"] == ("multi_stage" if count > 1 else "single_gpu")
    with pytest.raises(ValueError, match="gpu_count"):
        importer._validate_gpu_count(
            profile.model_copy(update={"gpu_count": count + 1}), entry
        )


def check_omni_runner(variant, version):
    from gpustack_runner import list_runners
    from gpustack_runtime.detector import ManufacturerEnum, manufacturer_to_backend

    hardware = variant.hardware
    runners = list_runners(
        service="vllm",
        backend=manufacturer_to_backend(ManufacturerEnum(hardware.vendor)),
        with_deprecated=False,
    )
    matches = [
        r
        for r in runners
        if r.service_version == version
        and (
            not hardware.vendor_variant or r.backend_variant == hardware.vendor_variant
        )
    ]
    assert matches and all(
        "vllm-omni" in (r.dependencies or {}) for r in matches
    ), variant.name


@pytest.mark.parametrize("build_only", [False, True])
def test_default_builds_refresh_the_schema_but_custom_outputs_leave_it_alone(
    tmp_path, monkeypatch, build_only
):
    default = tmp_path / "model-recipes.yaml"
    schema = tmp_path / "schema.json"
    monkeypatch.setattr(importer, "DEFAULT_OUTPUT", default)
    monkeypatch.setattr(importer, "MAINTAINED_DIR", tmp_path)
    monkeypatch.setattr(
        importer, "import_recipes", lambda *args: ({"recipes": []}, importer.Report())
    )
    monkeypatch.setattr(importer, "add_maintained", lambda *args, **kwargs: None)
    args = ["--build-only"] if build_only else []
    default.write_text("recipes: []")
    schema.write_text("{}")
    assert importer.main(args) == 0
    assert json.loads(schema.read_text()) == importer.profile_schema()

    schema.write_text("{}")
    custom = tmp_path / "preview.yaml"
    custom.write_text("recipes: []")
    assert importer.main([*args, "--output", str(custom)]) == 0
    assert schema.read_text() == "{}"


def test_editor_schema_matches_the_build_and_all_profiles():
    directory = importer.MAINTAINED_DIR
    schema = json.loads((directory / "schema.json").read_text())
    assert schema == importer.profile_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for path in directory.glob("*/*.yaml"):
        validator.validate(yaml.safe_load(path.read_text()))


def test_editor_schema_accepts_standalone_profiles_and_checks_hardware(profile):
    validator = Draft202012Validator(importer.profile_schema())
    data = standalone_data(profile)
    validator.validate(data)
    assert not validator.is_valid([])
    assert not validator.is_valid({**data, "profiles": []})
    for devices in (["invalid-card"], ["bw", "bw"]):
        data["profiles"][0]["hardware"] = devices
        assert not validator.is_valid(data)
        assert not validator.is_valid(data["profiles"])


def test_contribution_example_matches_the_packaged_launch():
    directory = importer.MAINTAINED_DIR
    guide = (directory / "CONTRIBUTING.md").read_text()
    example = guide.split("```yaml\n", 1)[1].split("```", 1)[0]
    actual = (directory / "qwen/qwen3-coder-next.yaml").read_text()
    assert yaml.safe_load(example) == yaml.safe_load(actual)


@pytest.mark.parametrize(
    "name", ["model.yaml", "org/model.yml", "Org/Model.yaml", "org/sub/model.yaml"]
)
def test_misplaced_profile_fails_the_build(tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[]")
    with pytest.raises(ValueError, match="expected lowercase"):
        list(importer._profile_files(tmp_path))


@pytest.mark.parametrize("size", ["27b", "122b-a10b", "397b-a17b"])
def test_qwen35_gptq_ppu_chat_defaults(size):
    path = importer.MAINTAINED_DIR / "qwen" / f"qwen3.5-{size}-gptq-int4.yaml"
    launches = {
        card: profile["backend_parameters"]
        for profile in yaml.safe_load(path.read_text())
        if profile["backend"] == "vLLM"
        for card in profile["hardware"]
    }
    for card in ("810e", "m890"):
        args = launches[card]
        assert args.count("--enable-auto-tool-choice") == 1
        assert args.count("--tool-call-parser=qwen3_coder") == 1
        assert args.count("--reasoning-parser=qwen3") == 1


def test_packaged_profiles_rebuild_and_render_on_both_hubs():
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    packaged = yaml.load(importer.DEFAULT_OUTPUT.read_bytes(), Loader=loader)
    snapshot = deepcopy(packaged)
    importer.strip_maintained(snapshot)
    upstream = RecipeDocument.model_validate(snapshot)
    importer.add_maintained(snapshot)
    assert snapshot == packaged

    document = RecipeDocument.model_validate(snapshot)
    standalone = {
        service.recipe_id(r.name)
        for r in document.recipes
        if r.home
        and r.variants
        and all(v.origin.source == importer.SOURCE_GPUSTACK for v in r.variants)
    }
    assert service.RecipeIndex.build(document.recipes).recipes.keys() == (
        service.RecipeIndex.build(upstream.recipes).recipes.keys() | standalone
    )
    versions = lru_cache(None)(service.BackendCatalog([], []).platform_versions)
    for path in importer.DEFAULT_CATALOGS:
        cards = yaml.load(path.read_bytes(), Loader=loader)["model_sets"]
        catalog = [
            (ModelSet.model_validate(card), SourceTypeEnum.BUILTIN, "")
            for card in cards
        ]
        base = service.RecipeIndex.build(upstream.recipes, catalog)
        built = service.RecipeIndex.build(document.recipes, catalog)
        assert (
            base.recipes.keys()
            <= built.recipes.keys()
            <= base.recipes.keys() | standalone
        )
        assert built.model_sets == base.model_sets
        assert set(built.upstream_only) - standalone == set(base.upstream_only)
        expected = {
            v.name
            for r in document.recipes
            for v in r.variants
            if v.origin.source == importer.SOURCE_GPUSTACK
            and (
                path == importer.HF_CATALOG
                or v.source == "model_scope"
                or v.repo_id in r.modelscope_ids
            )
        }
        actual = set()
        for recipe in built.recipes.values():
            for variant in recipe.variants:
                if variant.origin.source != importer.SOURCE_GPUSTACK:
                    continue
                actual.add(variant.name)
                hw = variant.hardware
                available = versions(variant.backend, hw.vendor, hw.vendor_variant)
                version = service.resolve_version(variant.backend_version, available)
                assert version, variant.name
                rendered = service.render_variant(recipe, variant, {}, version)
                assert rendered.model_source == variant.model_source()
                assert rendered.backend_parameters == variant.backend_parameters
                if "--omni" in variant.backend_parameters:
                    assert variant.backend == "vLLM"
                    assert rendered.backend_parameters.count("--omni") == 1
                    check_omni_runner(variant, version)
                assert variant.verification == importer.PROVIDED
        assert actual == expected


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setattr(importer, "catalog_checkpoints", lambda: {})
    path = tmp_path / "org/model.yaml"
    path.parent.mkdir()
    path.write_text(
        """\
- backend: vLLM
  backend_version: '>=0.18.1'
  hardware: [k100_ai, bw]
  gpu_count: 2
  backend_parameters: [--tensor-parallel-size=2]
"""
    )
    return path


@pytest.mark.parametrize(
    "credit,expected_url",
    [
        ({}, None),
        ({"issue": 1234}, "https://github.com/gpustack/gpustack/issues/1234"),
        (
            {"issue": 1234, "contribution_url": "https://example.org/run#metrics"},
            "https://example.org/run#metrics",
        ),
        ({"contribution_url": "https://example.org/pr/1"}, "https://example.org/pr/1"),
    ],
)
def test_community_credit_is_scoped_to_the_contributed_profile(
    tmp_path, profile, credit, expected_url
):
    entry = yaml.safe_load(profile.read_text())[0]
    profiles = [
        dict(entry, hardware=["bw"], contributor="Example-Dev", **credit),
        dict(entry, hardware=["k100_ai"]),
    ]
    Draft202012Validator(importer.profile_schema()).validate(profiles)
    profile.write_text(yaml.safe_dump(profiles))
    recipe = {
        "name": "Org/Model",
        "title": "Model",
        "models": [{"repo_id": "Org/Model"}],
        "variants": [],
    }
    document = {"recipes": [recipe]}
    importer.add_maintained(document, tmp_path)
    community, default = RecipeDocument.model_validate(document).recipes[0].variants
    assert community.origin.source == default.origin.source == importer.SOURCE_GPUSTACK
    assert community.origin.community
    assert not default.origin.community
    assert community.origin.contributor == "Example-Dev"
    assert community.origin.url == expected_url
    assert default.origin.contributor is None
    assert default.origin.url is None
    assert {"contributor", "issue", "contribution_url"}.isdisjoint(
        recipe["variants"][0]
    )


def test_uncredited_community_profile_publishes_no_identifying_link(profile):
    entry = yaml.safe_load(profile.read_text())[0]
    entry["issue"] = 1234
    Draft202012Validator(importer.profile_schema()).validate([entry])
    origin = importer.MaintainedProfile.model_validate(entry).origin()
    assert origin.model_dump(exclude_defaults=True) == {
        "source": importer.SOURCE_GPUSTACK,
        "community": True,
    }


def test_unconstrained_launch_still_requires_a_runner(tmp_path, profile, monkeypatch):
    entries = yaml.safe_load(profile.read_text())
    del entries[0]["backend_version"]
    Draft202012Validator(importer.profile_schema()).validate(entries)
    profile.write_text(yaml.safe_dump(entries))
    recipe = {
        "name": "Org/Model",
        "title": "Model",
        "models": [{"repo_id": "Org/Model"}],
        "variants": [],
    }
    versions = {"0.18.1"}
    monkeypatch.setattr(
        service.BackendCatalog, "platform_versions", lambda *args: versions
    )
    importer.add_maintained({"recipes": [recipe]}, tmp_path)
    assert len(recipe["variants"]) == 2
    assert all("backend_version" not in v for v in recipe["variants"])

    recipe["variants"].clear()
    versions.clear()
    with pytest.raises(ValueError, match="no runner"):
        importer.add_maintained({"recipes": [recipe]}, tmp_path)


def test_upstream_takes_precedence_and_deleting_a_file_withdraws_its_profiles(
    tmp_path, profile
):
    variant = {
        "name": "upstream",
        "repo_id": "Org/Model",
        "backend": "vLLM",
        "hardware": importer.hardware_entry(importer.load_hardware(), "k100_ai", 1),
        "origin": {"source": importer.SOURCE_VLLM},
    }
    recipe = {
        "name": "Org/Model",
        "title": "Model",
        "models": [{"repo_id": "Org/Model"}],
        "variants": [variant],
    }
    original = deepcopy(recipe)
    document = {"recipes": [recipe]}
    importer.add_maintained(document, tmp_path)
    first, second = recipe["variants"]
    assert first == variant
    assert second["repo_id"] == "Org/Model"
    assert second["hardware"]["id"] == "bw"
    assert second["hardware"]["gpu_count"] == 2
    profile.unlink()
    importer.strip_maintained(document)
    importer.add_maintained(document, tmp_path)
    assert document["recipes"] == [original]


def test_a_bare_profile_cannot_introduce_a_checkpoint(tmp_path, profile):
    with pytest.raises(ValueError, match="unknown checkpoint"):
        importer.add_maintained({"recipes": []}, tmp_path)


@pytest.mark.parametrize(
    "override",
    [
        {"gpu_count": 4},
        {"backend": "Other"},
        {"contributor": "@someone"},
        {"contributor": "org/repo"},
        {"contribution_url": "https://example.org/pr/1"},
        {"contributor": "example", "issue": 0},
        {"contributor": "example", "contribution_url": "file:///report"},
        {"contributor": "example", "contribution_url": "https://user@example.org"},
        {"backend_version": "latest"},
        {"backend_version": " "},
        {"backend_parameters": ["--port=8000"]},
        {"backend_parameters": ["--omni", "--deploy-config=unknown.yaml"]},
        {
            "backend_parameters": [
                "--omni",
                "--deploy-config=glm_image.yaml",
                "--tensor-parallel-size=4",
            ]
        },
        {"backend_parameters": ["--speculative-config.model=org/draft"]},
        {"env": {"VLLM_USE_MODELSCOPE": "true"}},
        {"env": {"HF_TOKEN": "example"}},
        {"image": "example"},
    ],
)
def test_invalid_launch_fails_before_publication(profile, tmp_path, override):
    entries = yaml.safe_load(profile.read_text())
    entries[0].update(gpu_count=1, backend_parameters=[])
    entries[0].update(override)
    profile.write_text(yaml.safe_dump(entries))
    doc = {
        "recipes": [
            {
                "name": "Org/Model",
                "title": "Model",
                "models": [{"repo_id": "Org/Model"}],
                "variants": [],
            }
        ]
    }
    with pytest.raises(ValueError):
        importer.add_maintained(doc, tmp_path)


@pytest.mark.parametrize(
    "card,name", [("k100_ai", "K100_AI"), ("bw", "BW-100"), ("z100", "Z100")]
)
def test_hygon_names_only_match_their_own_profile(card, name):
    hw = importer.load_hardware()
    gpu = SimpleNamespace(vendor="hygon", name=name)
    assert [
        key
        for key in hw
        if service.gpu_matches(
            RecipeHardware(**importer.hardware_entry(hw, key, 1)), gpu
        )
    ] == [card]


def standalone_data(profile, source="huggingface"):
    return {
        "model": {
            "repo_id": "Org/Model",
            "category": "llm",
            "source": source,
            "created_at": "2025-04-15",
            "first_synced_at": "2026-12-01",
            "fingerprint": "0123456789abcdef",
            "quantization_key": "none",
            "parameters": 4_000_000_000,
        },
        "profiles": yaml.safe_load(profile.read_text()),
    }


@pytest.mark.parametrize("source", ["huggingface", "model_scope"])
def test_standalone_model_survives_offline_rebuild_and_is_removed_with_file(
    tmp_path, profile, source
):
    data = standalone_data(profile, source)
    profile.write_text(yaml.safe_dump(data))
    doc = {"recipes": []}
    importer.add_maintained(doc, tmp_path)
    original = deepcopy(doc)
    importer.strip_maintained(doc)
    importer.add_maintained(doc, tmp_path)
    assert doc == original
    recipes = RecipeDocument.model_validate(doc).recipes
    index = service.RecipeIndex.build(recipes)
    (rid,) = index.upstream_only
    card = index.recipes[rid]
    assert card.title == "Model"
    assert card.size == 4
    assert card.models[0].fingerprint == data["model"]["fingerprint"]
    assert len(card.variants) == 2
    assert card.variants[0].source == source
    assert (
        service.render_variant(card, card.variants[0], {}).model_source.source == source
    )
    if source == "model_scope":
        assert card.home == "https://modelscope.cn/models/Org/Model"
        assert service.on_modelscope(card).variants[0].repo_id == "Org/Model"
    else:
        assert card.home == "https://huggingface.co/Org/Model"
        assert service.on_modelscope(card) is None
    profile.unlink()
    importer.strip_maintained(doc)
    importer.add_maintained(doc, tmp_path)
    assert doc == {"recipes": []}


def test_upstream_owns_a_standalone_checkpoint_when_it_gains_coverage(
    tmp_path, profile
):
    profile.write_text(yaml.safe_dump(standalone_data(profile)))
    doc = {
        "recipes": [
            {
                "name": "Org/Base",
                "title": "Base",
                "models": [{"repo_id": "Org/Model"}],
                "variants": [
                    {
                        "name": "upstream",
                        "repo_id": "Org/Model",
                        "backend": "vLLM",
                        "origin": {"source": importer.SOURCE_VLLM},
                        "hardware": importer.hardware_entry(
                            importer.load_hardware(), "bw", 1
                        ),
                    }
                ],
            }
        ]
    }
    importer.add_maintained(doc, tmp_path)
    (owner,) = doc["recipes"]
    assert owner["name"] == "Org/Base"
    assert [v["hardware"]["id"] for v in owner["variants"]] == ["bw", "k100_ai"]


def test_standalone_models_require_a_matching_path_and_runner(tmp_path, profile):
    data = standalone_data(profile)
    data["model"]["repo_id"] = "Other/Model"
    profile.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="profile path"):
        importer.add_maintained({"recipes": []}, tmp_path)
    data["model"]["repo_id"] = "Org/Model"
    data["profiles"][0]["backend_version"] = "==9876.5.4"
    profile.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="no runner"):
        importer.add_maintained({"recipes": []}, tmp_path)


@pytest.fixture
def public_hubs():
    from unittest.mock import Mock

    config = {"architectures": ["Qwen3ForCausalLM"], "hidden_size": 2048}
    hf, ms = importer.HF_ENDPOINT, importer.MODELSCOPE_ENDPOINT
    ms_meta = f"{ms}/api/v1/models/MS/Model"
    responses = {
        f"{hf}/api/models/Org/Model": {
            "id": "Org/Model",
            "createdAt": "2025-04-15",
            "siblings": [{"rfilename": "model.safetensors"}],
        },
        f"{hf}/Org/Model/resolve/main/config.json": config,
        ms_meta: {
            "Data": {
                "IsAccessible": 1,
                "Path": "MS",
                "Name": "Model",
                "CreatedTime": 1745834942,
            }
        },
        ms_meta
        + "/repo/files?Revision=master&Recursive=true": {
            "Data": {"Files": [{"Path": "model-00001-of-00002.safetensors"}]}
        },
        f"{ms}/models/MS/Model/resolve/master/config.json": dict(config),
    }
    fetcher = Mock()
    fetcher.get_json.side_effect = responses.get
    return fetcher, responses


@pytest.mark.parametrize(
    "change",
    [
        {"gated": "manual"},
        {"private": True},
        {"id": "Elsewhere/Model"},
        {"siblings": [{"rfilename": "adapter_model.safetensors"}]},
    ],
)
def test_an_inaccessible_or_unconfirmed_checkpoint_is_not_proposed(public_hubs, change):
    fetcher, responses = public_hubs
    responses[f"{importer.HF_ENDPOINT}/api/models/Org/Model"].update(change)
    with pytest.raises(ValueError):
        importer.inspect_model(fetcher, "Org/Model", "huggingface", date(2026, 12, 1))


def test_hub_metadata_and_mirror_must_identify_the_same_checkpoint(public_hubs):
    fetcher, responses = public_hubs
    args = (fetcher, "Org/Model", "huggingface", date(2026, 12, 1), "MS/Model")
    card = importer.inspect_model(*args)
    assert card.category == "llm"
    assert card.created_at == date(2025, 4, 15)
    assert card.recipe({})["modelscope_ids"] == {"Org/Model": "MS/Model"}
    responses[
        f"{importer.MODELSCOPE_ENDPOINT}/models/MS/Model/resolve/master/config.json"
    ]["hidden_size"] = 4096
    with pytest.raises(ValueError, match="mismatch"):
        importer.inspect_model(*args)


def test_bare_profiles_follow_the_checkpoint_hub(tmp_path, profile):
    recipe = {
        "name": "Org/Model",
        "title": "Model",
        "models": [{"repo_id": "Org/Model"}],
        "variants": [
            {
                "name": "upstream",
                "repo_id": "Org/Model",
                "source": "model_scope",
                "backend": "vLLM",
                "origin": {"source": importer.SOURCE_VLLM},
            }
        ],
    }
    importer.add_maintained({"recipes": [recipe]}, tmp_path)
    assert len(recipe["variants"]) == 3
    assert all(v["source"] == "model_scope" for v in recipe["variants"])


def test_inspection_emits_a_template_without_changing_the_snapshot(
    public_hubs, monkeypatch, capsys, tmp_path
):
    fetcher, _ = public_hubs
    monkeypatch.setattr(importer, "Fetcher", lambda *args: fetcher)
    path = tmp_path / "unused.yaml"
    assert (
        importer.main(
            [
                "--inspect-model",
                "MS/Model",
                "--model-source",
                "model_scope",
                "--today",
                "2026-12-01",
                "--output",
                str(path),
            ]
        )
        == 0
    )
    data = yaml.safe_load(capsys.readouterr().out)
    assert data["profiles"] == []
    model = importer.StandaloneModel.model_validate(data["model"])
    assert model.source == "model_scope"
    assert model.first_synced_at == date(2026, 12, 1)
    assert not path.exists()


def test_inspection_builds_a_card_from_public_checkpoint_metadata(public_hubs):
    fetcher, responses = public_hubs
    hf = importer.HF_ENDPOINT
    repo = "Org/Model-30B-A3B"
    responses[f"{hf}/api/models/{repo}"] = {
        **responses[f"{hf}/api/models/Org/Model"],
        "id": repo,
        "safetensors": {"total": 30_500_000_000},
    }
    responses[f"{hf}/{repo}/resolve/main/config.json"] = {
        "architectures": ["Qwen3ForCausalLM"],
        "max_position_embeddings": 1024,
        "text_config": {
            "hidden_size": 2048,
            "max_position_embeddings": 32768,
            "rope_scaling": {"rope_type": "linear", "factor": 4},
        },
        "vision_config": {"hidden_size": 128},
    }
    model = importer.inspect_model(fetcher, repo, "huggingface", date(2026, 12, 1))
    card = model.recipe({})
    assert card["capabilities"] == ["context/128K", "vision"]
    assert card["size"] == 30
    assert card["activated_size"] == 3
    assert "Model-30B-A3B" in card["description"]


@pytest.mark.parametrize(
    "config, expected",
    [
        ({}, []),
        ({"model_max_length": 10**30}, []),
        ({"max_position_embeddings": 512}, ["context/512"]),
        ({"llm_config": {"seq_length": 8192}}, ["context/8K"]),
        ({"text_config": {"hidden_size": 256}, "max_seq_len": 4096}, ["context/4K"]),
        (
            {
                "max_position_embeddings": 8192,
                "rope_scaling": {"rope_type": "llama3", "factor": 8},
            },
            ["context/8K"],
        ),
    ],
)
def test_only_declared_context_limits_reach_the_card(public_hubs, config, expected):
    fetcher, responses = public_hubs
    hf = importer.HF_ENDPOINT
    responses[f"{hf}/Org/Model/resolve/main/config.json"].update(config)
    responses[f"{hf}/api/models/Org/Model"]["safetensors"] = {"total": 135_000_000}
    model = importer.inspect_model(
        fetcher, "Org/Model", "huggingface", date(2026, 12, 1)
    )
    card = model.recipe({})
    assert card["capabilities"] == expected
    assert card["size"] == 135 and card["size_unit"] == "M"


def test_modelscope_card_uses_a_public_parameter_count(public_hubs):
    fetcher, responses = public_hubs
    meta = responses[f"{importer.MODELSCOPE_ENDPOINT}/api/v1/models/MS/Model"]["Data"]
    meta["ModelInfos"] = {"safetensor": {"model_size": "4000000000"}}
    card = importer.inspect_model(fetcher, "MS/Model", "model_scope", date(2026, 12, 1))
    assert card.parameters == 4_000_000_000


def test_reviewed_metadata_reaches_the_catalog_offline(tmp_path, profile):
    data = standalone_data(profile)
    data["model"].update(
        title="Model Chat",
        description="A vision model.",
        active_parameters=1_000_000_000,
        context_length=262144,
        capabilities=["vision", "tools", "vision"],
        icon="/static/catalog_icons/providers/Org.png",
    )
    profile.write_text(yaml.safe_dump(data))
    document = {"recipes": []}
    with pytest.raises(ValueError, match="missing catalog icon"):
        importer.add_maintained(document, tmp_path, tmp_path)
    icon = tmp_path / "providers/Org.png"
    icon.parent.mkdir()
    icon.write_bytes(b"\x89PNG")
    importer.add_maintained(document, tmp_path, tmp_path)
    index = service.RecipeIndex.build(RecipeDocument.model_validate(document).recipes)
    (rid,) = index.upstream_only
    card = service.upstream_model_set(index.recipes[rid], rid)
    assert (card.name, card.description) == ("Model Chat", "A vision model.")
    assert card.icon == data["model"]["icon"]
    assert (card.size, card.activated_size) == (4, 1)
    assert card.capabilities == ["context/256K", "vision", "tools"]


@pytest.mark.parametrize(
    "fields",
    [
        {"active_parameters": 5_000_000_000},
        {"capabilities": ["context/128K"]},
        {"context_length": 0},
        {"icon": "https://example.org/org.png"},
        {"icon": "/static/catalog_icons/../other.png"},
    ],
)
def test_invalid_metadata_is_rejected(profile, fields):
    data = standalone_data(profile)
    data["model"].update(fields)
    with pytest.raises(ValueError):
        importer.StandaloneProfiles.model_validate(data)


def test_inspection_stages_missing_icons_only_on_request(
    public_hubs, tmp_path, monkeypatch, capsys
):
    fetcher, _ = public_hubs
    fetcher.get_bytes.return_value = b"\x89PNG"
    monkeypatch.setattr(importer, "Fetcher", lambda *args: fetcher)
    args = ["--inspect-model", "Org/Model"]
    assert importer.main(args) == 0
    assert "icon" not in yaml.safe_load(capsys.readouterr().out)["model"]
    fetcher.get_bytes.assert_not_called()
    assert importer.main([*args, "--icon-dir", str(tmp_path)]) == 0
    model = yaml.safe_load(capsys.readouterr().out)["model"]
    assert model["icon"] == "/static/catalog_icons/providers/Org.png"
    assert (tmp_path / "providers/Org.png").is_file()


def test_publishers_with_multiple_logos_need_a_matching_family(tmp_path):
    catalog = tmp_path / "catalog.yaml"
    cards = [
        {
            "icon": f"/static/catalog_icons/{family}.png",
            "specs": [{"model_scope_model_id": f"Org/{family}-Base"}],
        }
        for family in ["Alpha", "Beta"]
    ]
    catalog.write_text(yaml.safe_dump({"model_sets": cards}))
    icons = importer.load_catalog_icons([catalog], by_family=True)
    provider = importer.ProviderIcons(None, icons, None)
    assert provider.checkpoint_icon("org/Alpha-Chat") == cards[0]["icon"]
    assert provider.checkpoint_icon("Org/Beta-7B") == cards[1]["icon"]
    assert provider.checkpoint_icon("Org/Gamma-7B") is None
