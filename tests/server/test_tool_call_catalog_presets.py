from functools import lru_cache

import pytest

from gpustack.schemas.catalog_source import (
    KIND_MODEL_SET,
    build_catalog_entries,
    normalize_catalog_yaml,
)
from gpustack.schemas.model_sets import ModelSet
from gpustack.schemas.source import SourceContent, SourceTypeEnum
from gpustack.server.catalog import read_builtin_catalog_text
from gpustack.utils.command import find_bool_parameter, find_parameter
from gpustack.utils.compat_importlib import pkg_resources
from gpustack.utils.version import version_in_range


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def test_vllm_presets_with_a_tool_parser_enable_auto_tool_choice(catalog_file):
    # vLLM extracts tool calls for requests whose tool_choice is "auto", the
    # default when tools are sent, only with --enable-auto-tool-choice. A tool
    # parser without it returns the model's tool calls unparsed.
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    content = normalize_catalog_yaml(read_builtin_catalog_text(str(catalog_path)))
    entries = build_catalog_entries(
        [SourceContent("builtin", SourceTypeEnum.BUILTIN, content)]
    )

    missing = []
    for entry in entries:
        if entry.kind != KIND_MODEL_SET:
            continue
        for spec in ModelSet(**entry.payload).specs:
            parameters = spec.backend_parameters or []
            if (
                spec.backend == "vLLM"
                and find_parameter(parameters, ["tool-call-parser"])
                and not find_bool_parameter(parameters, ["enable-auto-tool-choice"])
            ):
                missing.append(f"{entry.name} ({spec.mode})")

    assert missing == []


@lru_cache(maxsize=None)
def _sglang_specs(catalog_file):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    content = normalize_catalog_yaml(read_builtin_catalog_text(str(catalog_path)))
    entries = build_catalog_entries(
        [SourceContent("builtin", SourceTypeEnum.BUILTIN, content)]
    )
    return [
        (entry.name, spec)
        for entry in entries
        if entry.kind == KIND_MODEL_SET
        for spec in ModelSet(**entry.payload).specs
        if spec.backend == "SGLang"
    ]


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def test_sglang_presets_do_not_pass_vllm_auto_tool_choice(catalog_file):
    # --enable-auto-tool-choice is a vLLM argument. SGLang parses tool calls
    # whenever --tool-call-parser is set and refuses to start on the flag.
    flagged = [
        f"{name} ({spec.mode})"
        for name, spec in _sglang_specs(catalog_file)
        if find_bool_parameter(
            spec.backend_parameters or [], ["enable-auto-tool-choice"]
        )
    ]

    assert flagged == []


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def test_sglang_presets_for_auto_or_v1_omit_removed_arguments(catalog_file):
    # Auto can select SGLang 1.0 even when the preset declares no version.
    for name, spec in _sglang_specs(catalog_file):
        if spec.image_name or (
            spec.backend_version and version_in_range(spec.backend_version, "<1.0.0")
        ):
            continue
        parameters = spec.backend_parameters or []
        assert not find_bool_parameter(parameters, ["enable-dp-attention"]), name
        parser = find_parameter(parameters, ["tool-call-parser"])
        assert parser not in {"qwen25", "glm45"}, name


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
@pytest.mark.parametrize(
    "model_name,tool_call_parser,reasoning_parser",
    [
        ("Qwen3-30B-A3B-Instruct-2507", "qwen", None),
        ("Qwen3-30B-A3B-Thinking-2507", "qwen", "deepseek-r1"),
        ("GLM-5.2", "glm47", "glm45"),
        ("Deepseek-V3.2", "deepseekv32", "deepseek-v3"),
        ("MiniMax-M2.7", "minimax-m2", "minimax-append-think"),
    ],
)
def test_sglang_presets_use_sglang_parser_names(
    catalog_file, model_name, tool_call_parser, reasoning_parser
):
    # SGLang refuses to start on a parser name outside its own registry.
    specs = [spec for name, spec in _sglang_specs(catalog_file) if name == model_name]
    assert specs
    for spec in specs:
        parameters = spec.backend_parameters or []
        assert find_parameter(parameters, ["tool-call-parser"]) == tool_call_parser
        assert find_parameter(parameters, ["reasoning-parser"]) == reasoning_parser


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def test_sglang_deepseek_v32_preset_keeps_native_encoding(catalog_file):
    # A --chat-template turns off SGLang's DSML tool prompts for DeepSeek V3.2.
    specs = [
        spec for name, spec in _sglang_specs(catalog_file) if name == "Deepseek-V3.2"
    ]
    assert specs
    for spec in specs:
        assert find_parameter(spec.backend_parameters or [], ["chat-template"]) is None
