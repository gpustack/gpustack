from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace

import pytest
import yaml

from gpustack.schemas.model_sets import ModelSet
from gpustack.schemas.recipes import RecipeDocument, RecipeHardware
from gpustack.schemas.source import SourceTypeEnum
from gpustack.server import recipes as service
from hack import import_recipes as importer


def test_packaged_profiles_rebuild_and_render_on_both_hubs():
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    packaged = yaml.load(importer.DEFAULT_OUTPUT.read_bytes(), Loader=loader)
    snapshot = deepcopy(packaged)
    importer.strip_maintained(snapshot)
    upstream = RecipeDocument.model_validate(snapshot)
    importer.add_maintained(snapshot)
    assert snapshot == packaged

    document = RecipeDocument.model_validate(snapshot)
    assert service.RecipeIndex.build(document.recipes).recipes.keys() == (
        service.RecipeIndex.build(upstream.recipes).recipes.keys()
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
        assert built.recipes.keys() == base.recipes.keys()
        assert built.model_sets == base.model_sets
        assert built.upstream_only == base.upstream_only
        expected = {
            v.name
            for r in document.recipes
            for v in r.variants
            if v.origin.source == importer.SOURCE_GPUSTACK
            and (path == importer.DEFAULT_CATALOGS[0] or v.repo_id in r.modelscope_ids)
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


def test_a_profile_cannot_introduce_a_checkpoint(tmp_path, profile):
    with pytest.raises(ValueError, match="unknown checkpoint"):
        importer.add_maintained({"recipes": []}, tmp_path)


@pytest.mark.parametrize(
    "override",
    [
        {"gpu_count": 4},
        {"backend": "Other"},
        {"backend_version": "latest"},
        {"backend_parameters": ["--port=8000"]},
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
