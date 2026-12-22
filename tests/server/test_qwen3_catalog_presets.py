import pytest

from gpustack.schemas.catalog_source import (
    KIND_MODEL_SET,
    build_catalog_entries,
    normalize_catalog_yaml,
)
from gpustack.schemas.model_sets import ModelSet
from gpustack.schemas.source import SourceContent, SourceTypeEnum
from gpustack.server.catalog import read_builtin_catalog_text
from gpustack.utils.command import find_parameter
from gpustack.utils.compat_importlib import pkg_resources


@pytest.fixture(
    scope="module", params=["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def model_sets(request):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(request.param)
    text = read_builtin_catalog_text(str(catalog_path))
    content = normalize_catalog_yaml(text)
    entries = build_catalog_entries(
        [SourceContent("builtin", SourceTypeEnum.BUILTIN, content)]
    )
    return {
        entry.name: ModelSet(**entry.payload)
        for entry in entries
        if entry.kind == KIND_MODEL_SET
    }


@pytest.mark.parametrize(
    "model_name",
    [
        "Qwen3-0.6B",
        "Qwen3-8B",
        "Qwen3-14B",
        "Qwen3-32B",
        "Qwen3-30B-A3B-Thinking-2507",
        "Qwen3-235B-A22B-Thinking-2507",
    ],
)
def test_qwen3_presets_use_qwen3_reasoning_parser(model_sets, model_name):
    model_set = model_sets[model_name]
    specs = [spec for spec in model_set.specs if spec.backend in ("vLLM", "SGLang")]
    assert specs
    for spec in specs:
        assert find_parameter(spec.backend_parameters, ["reasoning-parser"]) == "qwen3"


def test_falcon_h1r_preset_uses_qwen3_reasoning_parser(model_sets):
    model_set = model_sets["Falcon-H1R-7B"]
    specs = [spec for spec in model_set.specs if spec.backend == "vLLM"]
    assert specs
    for spec in specs:
        assert find_parameter(spec.backend_parameters, ["reasoning-parser"]) == "qwen3"
