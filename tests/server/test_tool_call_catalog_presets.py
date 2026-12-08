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
