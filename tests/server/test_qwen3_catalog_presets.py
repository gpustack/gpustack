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
    ],
)
def test_qwen3_vllm_presets_use_qwen3_reasoning_parser(model_sets, model_name):
    model_set = model_sets[model_name]
    specs = [spec for spec in model_set.specs if spec.backend == "vLLM"]
    assert specs
    for spec in specs:
        assert find_parameter(spec.backend_parameters, ["reasoning-parser"]) == "qwen3"


@pytest.mark.parametrize(
    "model_name,expected_template",
    [
        ("Qwen3-Reranker-0.6B", "qwen3_reranker.jinja"),
        ("Qwen3-Reranker-4B", "qwen3_reranker.jinja"),
        ("Qwen3-Reranker-8B", "qwen3_reranker.jinja"),
        ("Qwen3-VL-Reranker-2B", "qwen3_vl_reranker.jinja"),
        ("Qwen3-VL-Reranker-8B", "qwen3_vl_reranker.jinja"),
    ],
)
def test_qwen3_reranker_presets_use_vllm_chat_template(
    model_sets, model_name, expected_template
):
    model_set = model_sets[model_name]
    specs = [spec for spec in model_set.specs if spec.backend == "vLLM"]
    assert specs
    for spec in specs:
        assert (
            find_parameter(spec.backend_parameters, ["chat-template"])
            == f"{{data_dir}}/chat_templates/{expected_template}"
        )
        assert not (spec.env or {}).get("GPUSTACK_APPLY_QWEN3_RERANKER_TEMPLATES")


@pytest.mark.parametrize(
    "template_name,expected_tail",
    [
        ("qwen3_reranker.jinja", "<|im_start|>assistant\n<think>\n\n</think>\n"),
        ("qwen3_vl_reranker.jinja", "<|im_start|>assistant\n"),
    ],
)
def test_bundled_qwen3_reranker_templates_render(template_name, expected_tail):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    template_path = pkg_resources.files("gpustack").joinpath(
        "assets/chat_templates", template_name
    )
    template_text = template_path.read_text(encoding="utf-8")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    rendered = env.from_string(template_text).render(
        messages=[
            {"role": "query", "content": "What is a panda?"},
            {"role": "document", "content": "A panda is a bear."},
        ]
    )
    assert "What is a panda?" in rendered
    assert "A panda is a bear." in rendered
    assert rendered.endswith(expected_tail)
