import json
import os
import time
from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from tenacity import retry, stop_after_attempt, wait_fixed
from gpustack.routes.model_sets import filter_specs_by_gpu
from gpustack.schemas.catalog_source import (
    KIND_MODEL_SET,
    build_catalog_entries,
    normalize_catalog_yaml,
)
from gpustack.schemas.model_sets import ModelSet
from gpustack.schemas.gpu_devices import GPUDevice
from gpustack.schemas.models import CategoryEnum, ModelCreate, SourceEnum
from gpustack.scheduler.model_registry import detect_model_type
from gpustack.scheduler.scheduler import get_vllm_override_architectures
from gpustack.server.catalog import read_builtin_catalog_text
from gpustack.schemas.source import SourceContent, SourceTypeEnum
from gpustack.utils.hub import match_hugging_face_files, match_model_scope_file_paths
from gpustack.utils.compat_importlib import pkg_resources
from gpustack.utils.command import find_parameter, resolve_executor_backend
from gpustack.utils.vllm_topology import (
    parse_user_parallelism,
    validate_multinode_topology,
)
from huggingface_hub import HfApi
from modelscope.hub.api import HubApi


def _packaged_model_sets(catalog_file=None):
    # Each caller owns its models even though the packaged YAML is parsed once.
    return deepcopy(_load_packaged_model_sets(catalog_file))


@lru_cache(maxsize=None)
def _load_packaged_model_sets(catalog_file):
    """Model set name -> model set, loaded from the packaged catalog via the source
    pipeline (no DB). Mirrors what CatalogSourceController materializes."""
    content = normalize_catalog_yaml(read_builtin_catalog_text(catalog_file))
    entries = build_catalog_entries(
        [SourceContent("builtin", SourceTypeEnum.BUILTIN, content)]
    )
    return {
        entry.name: ModelSet(**entry.payload)
        for entry in entries
        if entry.kind == KIND_MODEL_SET
    }


@pytest.fixture(scope="module", autouse=True)
def catalog_cache():
    yield
    _load_packaged_model_sets.cache_clear()


def _packaged_model_set_specs(catalog_file=None):
    return {
        name: model_set.specs
        for name, model_set in _packaged_model_sets(catalog_file).items()
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
@pytest.mark.parametrize("backend", ["vLLM", "SGLang"])
async def test_wan22_standard_recipe_matches_the_selected_backend(
    monkeypatch, catalog_file, backend
):
    from gpustack.server import catalog

    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    model_set = _packaged_model_sets(str(catalog_path))["Wan2.2-TI2V-5B-Diffusers"]
    assert {spec.mode for spec in model_set.specs} == {"standard"}
    monkeypatch.setattr(
        catalog,
        "_model_set_entries",
        AsyncMock(return_value=[SimpleNamespace(id=1, payload=model_set.model_dump())]),
    )
    selected = await catalog.get_catalog_spec_by_source_key(
        None,
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        [GPUDevice(vendor="nvidia", compute_capability="8.6")],
        backend,
    )
    assert selected is not None and selected.backend == backend
    assert selected.mode == "standard"
    assert selected.meta == {"default_width": 1280, "default_height": 704}
    expected = "--omni" if backend == "vLLM" else "--dit-layerwise-offload=true"
    assert expected in selected.backend_parameters


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def test_packaged_catalog_architecture_overrides(catalog_file):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    for model_set in _packaged_model_sets(str(catalog_path)).values():
        for spec in model_set.specs:
            architectures = get_vllm_override_architectures(spec)
            if architectures:
                categories = spec.categories or model_set.categories
                assert (
                    detect_model_type(architectures) in categories
                ), f"{model_set.name}: {architectures} must match {categories}"


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def test_packaged_catalog_model_release_dates(catalog_file):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    model_sets = _packaged_model_sets(str(catalog_path))
    # Dates identify the open-weight releases of these specific checkpoints.
    release_dates = {
        "Kimi-K3.1-Pro": "2026-11-04",
        "Mistral-Large-4-1T-A52B": "2026-10-29",
        "Kimi-K3": "2026-07-27",
        "DeepSeek-V4.1-Flash-1214": "2026-12-14",
        "GLM-5.3": "2026-08-28",
        "GLM-5.3-Flash": "2026-08-26",
        "Muse-Glimmer-30B": "2026-08-10",
        "Qwen3.8-27B": "2026-08-14",
        "MiMo-V2.6-Pro-MOPD": "2026-09-27",
    }
    for name, expected in release_dates.items():
        assert model_sets[name].release_date is not None
        assert model_sets[name].release_date.isoformat() == expected


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def test_packaged_catalog_excludes_minimax31(catalog_file):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    assert "MiniMax-M3.1-Flash" not in _packaged_model_sets(str(catalog_path))


@pytest.mark.parametrize(
    "catalog_file,source,repo_field,organizations",
    [
        (
            "model-catalog.yaml",
            SourceEnum.HUGGING_FACE,
            "huggingface_repo_id",
            ["moonshotai", "deepseek-ai", "zai-org", "meta-models"],
        ),
        (
            "model-catalog-modelscope.yaml",
            SourceEnum.MODEL_SCOPE,
            "model_scope_model_id",
            ["MoonshotAI", "deepseek-ai", "ZhipuAI", "meta-models"],
        ),
    ],
)
def test_packaged_agentic_model_specs(catalog_file, source, repo_field, organizations):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    model_sets = _packaged_model_sets(str(catalog_path))
    models = [
        ("Kimi-K3", "kimi_k3", "MXFP4"),
        ("DeepSeek-V4.1-Flash-1214", "deepseek_v41", "MXFP4"),
        ("GLM-5.3", "glm47", "FP8"),
        ("Muse-Glimmer-30B", "muse_glimmer", "BF16"),
    ]
    for (name, parser, quantization), organization in zip(models, organizations):
        model_set = model_sets[name]
        assert model_set.categories == [CategoryEnum.LLM]
        assert "reasoning" not in model_set.capabilities
        specs = filter_specs_by_gpu(
            [GPUDevice(vendor="nvidia", compute_capability="10.0")], model_set.specs
        )
        assert specs
        for spec in specs:
            assert spec.source == source
            assert getattr(spec, repo_field) == f"{organization}/{name}"
            assert spec.quantization == quantization
            assert spec.backend == "vLLM"
            assert spec.backend_version is None
            assert f"--tool-call-parser={parser}" in spec.backend_parameters
            assert f"--reasoning-parser={parser}" in spec.backend_parameters
            assert "--enable-auto-tool-choice" in spec.backend_parameters
            if name.startswith("DeepSeek"):
                assert "--tokenizer-mode=deepseek_v41" in spec.backend_parameters
            elif name == "GLM-5.3":
                assert "--kv-cache-dtype=fp8" in spec.backend_parameters

    deepseek = model_sets["DeepSeek-V4.1-Flash-1214"]
    assert "vision" in deepseek.capabilities
    assert deepseek.size == 552
    assert deepseek.activated_size == 16
    assert model_sets["GLM-5.3"].size == 743
    assert model_sets["Muse-Glimmer-30B"].size == 30
    assert not filter_specs_by_gpu(
        [GPUDevice(vendor="ascend", arch_family="Ascend910_9391")],
        model_sets["Muse-Glimmer-30B"].specs,
    )
    assert "DeepSeek-V4-Flash-0731" not in model_sets
    assert "DeepSeek-V4-Pro-0813" not in model_sets


@pytest.mark.parametrize(
    "catalog_file,source,repo_field,glm_organization",
    [
        (
            "model-catalog.yaml",
            SourceEnum.HUGGING_FACE,
            "huggingface_repo_id",
            "zai-org",
        ),
        (
            "model-catalog-modelscope.yaml",
            SourceEnum.MODEL_SCOPE,
            "model_scope_model_id",
            "ZhipuAI",
        ),
    ],
)
@pytest.mark.parametrize(
    "name,organization,size,size_unit,activated_size,quantization,context,vision,reasoning,tools",
    [
        (
            "GLM-5.3-Flash",
            None,
            320,
            None,
            18,
            "FP8",
            "1M",
            True,
            "glm47",
            "glm47",
        ),
        (
            "Qwen3.8-27B",
            "Qwen",
            27,
            None,
            None,
            "BF16",
            "256K",
            True,
            "qwen3",
            "qwen3_coder",
        ),
        (
            "MiMo-V2.6-Pro-MOPD",
            "XiaomiMiMo",
            1.02,
            "T",
            42,
            "FP8",
            "1M",
            True,
            "mimo",
            "mimo",
        ),
    ],
)
def test_packaged_additional_model_specs(
    catalog_file,
    source,
    repo_field,
    glm_organization,
    name,
    organization,
    size,
    size_unit,
    activated_size,
    quantization,
    context,
    vision,
    reasoning,
    tools,
):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    model_set = _packaged_model_sets(str(catalog_path))[name]
    assert model_set.size == size
    assert model_set.size_unit == size_unit
    assert model_set.activated_size == activated_size
    assert model_set.categories == [CategoryEnum.LLM]
    assert f"context/{context}" in model_set.capabilities
    assert ("vision" in model_set.capabilities) is vision
    assert "tools" in model_set.capabilities
    assert "reasoning" not in model_set.capabilities
    specs = filter_specs_by_gpu(
        [GPUDevice(vendor="nvidia", compute_capability="10.0")], model_set.specs
    )
    assert specs
    for spec in specs:
        assert spec.source == source
        assert getattr(spec, repo_field) == f"{organization or glm_organization}/{name}"
        assert spec.quantization == quantization
        assert spec.backend == "vLLM"
        assert spec.backend_version is None
        assert not spec.gpu_filters.vendor_variant
        assert "--max-model-len=65536" in spec.backend_parameters
        assert f"--reasoning-parser={reasoning}" in spec.backend_parameters
        assert f"--tool-call-parser={tools}" in spec.backend_parameters
        assert "--enable-auto-tool-choice" in spec.backend_parameters
        assert not any("parallel-size" in arg for arg in spec.backend_parameters)
        if name == "MiMo-V2.6-Pro-MOPD":
            assert "--trust-remote-code" in spec.backend_parameters
            assert "--gpu-memory-utilization=0.95" in spec.backend_parameters
            assert "--generation-config=vllm" in spec.backend_parameters


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
@pytest.mark.parametrize("compute_capability", ["8.0", "9.0", "10.0"])
def test_packaged_glm53_flash_hardware_spec(catalog_file, compute_capability):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    model_set = _packaged_model_sets(str(catalog_path))["GLM-5.3-Flash"]
    specs = filter_specs_by_gpu(
        [GPUDevice(vendor="nvidia", compute_capability=compute_capability)],
        model_set.specs,
    )
    if compute_capability == "8.0":
        assert not specs
        return
    assert len(specs) == 1
    parameters = specs[0].backend_parameters
    if compute_capability == "9.0":
        assert "--no-enable-flashinfer-autotune" in parameters
        assert not any(arg.startswith("--kv-cache-dtype") for arg in parameters)
    else:
        assert "--kv-cache-dtype=fp8" in parameters


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
@pytest.mark.parametrize("compute_capability", ["8.0", "9.0", "10.0"])
def test_packaged_kimi_k3_hardware_spec(catalog_file, compute_capability):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    model_set = _packaged_model_sets(str(catalog_path))["Kimi-K3"]
    specs = filter_specs_by_gpu(
        [GPUDevice(vendor="nvidia", compute_capability=compute_capability)],
        model_set.specs,
    )
    if compute_capability == "8.0":
        assert not specs
        return

    assert len(specs) == 1
    spec = specs[0]
    assert spec.quantization == "MXFP4"
    assert spec.backend_version is None
    assert not any(
        arg.startswith("--tokenizer-mode") for arg in spec.backend_parameters
    )
    assert not any("parallel-size" in arg for arg in spec.backend_parameters)
    assert "--max-model-len=65536" in spec.backend_parameters
    assert not any(
        arg.startswith(("--max-num-seqs", "--max-num-batched-tokens"))
        for arg in spec.backend_parameters
    )
    if compute_capability == "9.0":
        assert "--moe-backend=marlin" in spec.backend_parameters
        assert "--attention-backend=FLASHMLA" in spec.backend_parameters
        assert "--gpu-memory-utilization=0.95" in spec.backend_parameters
        assert "--tool-call-parser=kimi_k3" in spec.backend_parameters
        assert "--reasoning-parser=kimi_k3" in spec.backend_parameters
        assert "--enable-auto-tool-choice" in spec.backend_parameters
    else:
        assert "--moe-backend=marlin" not in spec.backend_parameters


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
@pytest.mark.parametrize(
    "name,image,quantization,minimum_cc",
    [
        ("Kimi-K3.1-Pro", "vllm/vllm-openai:kimi-k31", "MXFP4", 10),
        ("Mistral-Large-4-1T-A52B", "vllm/vllm-openai:mistral-large-4", "FP8", 9),
    ],
)
@pytest.mark.parametrize("cc", ["8.0", "9.0", "10.0", "10.3", "12.0"])
def test_official_image_catalog_recipes(
    catalog_file, name, image, quantization, minimum_cc, cc
):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    model_set = _packaged_model_sets(str(catalog_path))[name]
    specs = filter_specs_by_gpu(
        [GPUDevice(vendor="nvidia", compute_capability=cc)], model_set.specs
    )
    if not minimum_cc <= float(cc) < 11:
        assert not specs
        return
    assert len(specs) == 1
    spec = specs[0]
    model = ModelCreate(name=name, **spec.model_dump(exclude={"name"}))
    assert model.image_name == image
    assert model.backend_version is None
    assert spec.quantization == quantization
    assert not spec.huggingface_filename and not spec.model_scope_file_path
    assert (
        resolve_executor_backend(
            model.backend_parameters, model.backend_version, model.image_name
        )
        == "mp"
    )
    assert not filter_specs_by_gpu(
        [GPUDevice(vendor="ascend", arch_family="Ascend910B3")], model_set.specs
    )


@pytest.mark.parametrize("arch_family", [None, "Ascend910B3"])
def test_packaged_glm53_ascend_spec(arch_family):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(
        "model-catalog-modelscope.yaml"
    )
    model_set = _packaged_model_sets(str(catalog_path))["GLM-5.3"]
    specs = filter_specs_by_gpu(
        [GPUDevice(vendor="ascend", arch_family=arch_family)], model_set.specs
    )
    assert len(specs) == 1
    spec = specs[0]
    assert spec.gpu_filters.vendor == ["ascend"]
    assert not spec.gpu_filters.vendor_variant
    assert spec.source == SourceEnum.MODEL_SCOPE
    assert spec.model_scope_model_id == "Eco-Tech/GLM-5.3-w8a8c8"
    assert spec.quantization == "W8A8"
    assert spec.backend == "vLLM"
    assert spec.backend_version is None
    assert spec.image_name is None
    assert "--quantization=ascend" in spec.backend_parameters
    assert "--enable-expert-parallel" in spec.backend_parameters
    assert not any("parallel-size" in arg for arg in spec.backend_parameters)
    assert "--enable-auto-tool-choice" in spec.backend_parameters
    assert not any("fp8" in arg for arg in spec.backend_parameters)
    assert find_parameter(spec.backend_parameters, ["kv-cache-dtype"]) == "int8"
    attention_config = json.loads(
        find_parameter(spec.backend_parameters, ["attention-config"])
    )
    assert attention_config == {"indexer_kv_dtype": "int8"}
    assert find_parameter(spec.backend_parameters, ["additional-config"]) is None
    assert "--reasoning-parser=glm47" in spec.backend_parameters
    assert "--tool-call-parser=glm47" in spec.backend_parameters


@pytest.mark.parametrize(
    "vendor,backend,version,omni",
    [
        ("ascend", "vLLM", None, True),
        ("nvidia", "SGLang", "0.5.6.post2", False),
    ],
)
@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def test_packaged_qwen_image_edit_covers_ascend_and_nvidia(
    catalog_file, vendor, backend, version, omni
):
    """Ascend resolves to the omni vLLM spec; NVIDIA keeps its SGLang spec.

    Adding Ascend support must not migrate existing NVIDIA users off SGLang.
    """
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    model_set = _packaged_model_sets(str(catalog_path))["Qwen-Image-Edit"]
    specs = filter_specs_by_gpu([GPUDevice(vendor=vendor)], model_set.specs)

    assert len(specs) == 1
    spec = specs[0]
    assert spec.backend == backend
    assert spec.backend_version == version
    assert ("--omni" in (spec.backend_parameters or [])) is omni
    assert spec.gpu_filters.vendor == [vendor]


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def test_packaged_vllm_omni_specs_version_pins(catalog_file):
    """vLLM omni specs use automatic runner selection except Ascend Z-Image pins."""
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    pinned = {}
    for name, model_set in _packaged_model_sets(str(catalog_path)).items():
        for spec in model_set.specs:
            if spec.backend != "vLLM":
                continue
            if "--omni" not in (spec.backend_parameters or []):
                continue
            if spec.backend_version is not None:
                vendors = tuple(
                    (spec.gpu_filters.vendor if spec.gpu_filters else None) or ()
                )
                pinned[(name, vendors)] = spec.backend_version
    assert pinned == {
        ("Z-Image", ("ascend",)): "0.30.0",
        ("Z-Image-Turbo", ("ascend",)): "0.30.0",
    }


@pytest.mark.parametrize(
    "name,repo_id,quantization,reasoning",
    [
        (
            "Qwen3.8-27B",
            "Qwen3.8-27B-w8a8",
            "W8A8",
            "qwen3",
        ),
        (
            "GLM-5.3-Flash",
            "GLM-5.3-Flash-w8a8",
            "W8A8",
            "glm45",
        ),
        (
            "GLM-5.3",
            "GLM-5.3-w8a8c8",
            "W8A8",
            "glm47",
        ),
        (
            "DeepSeek-V4.1-Flash-1214",
            "DeepSeek-V4.1-Flash-1214-w4a8",
            "W4A8",
            "deepseek_v41",
        ),
    ],
)
def test_packaged_a2_quantized_deployment(name, repo_id, quantization, reasoning):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(
        "model-catalog-modelscope.yaml"
    )
    model_set = _packaged_model_sets(str(catalog_path))[name]
    specs = filter_specs_by_gpu(
        [GPUDevice(vendor="ascend", arch_family="Ascend910B3")], model_set.specs
    )
    assert len(specs) == 1
    spec = specs[0]
    assert not spec.gpu_filters.vendor_variant
    assert spec.quantization == quantization

    # The deployment preserves quantized weights and uses automatic runner selection.
    model = ModelCreate(**{**spec.model_dump(), "name": "a2-model"})
    assert model.source == SourceEnum.MODEL_SCOPE
    assert model.model_scope_model_id == f"Eco-Tech/{repo_id}"
    assert model.backend == "vLLM"
    assert model.backend_version is None
    assert model.image_name is None
    parameters = model.backend_parameters
    assert "--quantization=ascend" in parameters
    assert "--max-model-len=65536" in parameters
    assert f"--reasoning-parser={reasoning}" in parameters
    assert "--enable-auto-tool-choice" in parameters
    assert not any("parallel-size" in arg for arg in parameters)
    assert not any("fp8" in arg or "flashinfer" in arg for arg in parameters)
    assert not any(arg.startswith("--speculative-config") for arg in parameters)
    if name == "GLM-5.3-Flash":
        assert model.env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    if name == "DeepSeek-V4.1-Flash-1214":
        assert "VLLM_USE_V2_MODEL_RUNNER" not in (model.env or {})
        # Engram storage and offload use the image defaults.
        additional_config = json.loads(
            find_parameter(parameters, ["additional-config"])
        )
        assert "engram_storage" not in additional_config
        assert find_parameter(parameters, ["engram-config"]) is None

    if name != "Qwen3.8-27B":
        # Native MP derives the topology; EP shards MoE weights across DP ranks.
        assert model.distributed_inference_across_workers
        assert "--enable-expert-parallel" in parameters
        assert (
            resolve_executor_backend(
                parameters, model.backend_version, model.image_name
            )
            == "mp"
        )
        nodes = 4 if name == "GLM-5.3" else 2
        topology = validate_multinode_topology(
            [8] * nodes, parse_user_parallelism(parameters)
        )
        assert topology.tp == 8
        assert topology.dp == nodes
        assert topology.dpl_per_node == [1] * nodes


def test_packaged_qwen38_huggingface_a2_deployment():
    catalog_path = pkg_resources.files("gpustack.assets").joinpath("model-catalog.yaml")
    model_set = _packaged_model_sets(str(catalog_path))["Qwen3.8-27B"]
    specs = filter_specs_by_gpu(
        [GPUDevice(vendor="ascend", arch_family="Ascend910B3")], model_set.specs
    )
    assert len(specs) == 1
    spec = specs[0]
    assert spec.source == SourceEnum.HUGGING_FACE
    assert spec.huggingface_repo_id == "Qwen/Qwen3.8-27B"
    assert spec.quantization == "BF16"
    assert spec.image_name is None
    assert spec.backend_version is None
    assert "--quantization=ascend" not in spec.backend_parameters


@pytest.mark.parametrize(
    "catalog_file", ["model-catalog.yaml", "model-catalog-modelscope.yaml"]
)
def test_packaged_models_without_a2_recipe(catalog_file):
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(catalog_file)
    model_sets = _packaged_model_sets(str(catalog_path))
    for name in ("Kimi-K3", "MiMo-V2.6-Pro-MOPD", "Muse-Glimmer-30B"):
        assert not filter_specs_by_gpu(
            [GPUDevice(vendor="ascend", arch_family="Ascend910B3")],
            model_sets[name].specs,
        )


# Publisher namespaces ModelScope serves under a dedicated mirror org instead of the
# upstream one. An id under the upstream namespace resolves to
# `{"Code": 10010205001, "Message": "... record not found"}`. Confirm with
# `GET https://modelscope.cn/api/v1/models/<org>/<repo>/repo/files?Revision=master`.
MODELSCOPE_MIRROR_ORGS = {
    "openai": "openai-mirror",
}


def test_packaged_modelscope_catalog_ids_match_the_hub():
    catalog_path = pkg_resources.files("gpustack.assets").joinpath(
        "model-catalog-modelscope.yaml"
    )
    model_set_specs = _packaged_model_set_specs(str(catalog_path))
    assert model_set_specs

    wrong_org = []
    for model_set_name, model_specs in model_set_specs.items():
        assert model_specs, f"{model_set_name}: no specs"
        for model_spec in model_specs:
            assert (
                model_spec.source == SourceEnum.MODEL_SCOPE
            ), f"{model_set_name}: {model_spec.source} in the ModelScope catalog"
            assert not model_spec.huggingface_repo_id, (
                f"{model_set_name}: Hugging Face repo id "
                f"{model_spec.huggingface_repo_id} in the ModelScope catalog"
            )
            repo_id = model_spec.model_scope_model_id
            assert repo_id, f"{model_set_name}: model_scope source without an id"
            org, _, repo_name = repo_id.partition("/")
            mirror_org = MODELSCOPE_MIRROR_ORGS.get(org)
            if mirror_org is not None:
                wrong_org.append(
                    f"{model_set_name}: {repo_id} -> {mirror_org}/{repo_name}"
                )

    if wrong_org:
        detail = "\n".join(wrong_org)
        pytest.fail(f"ModelScope ids must use the org ModelScope serves:\n{detail}")


@pytest.mark.skipif(
    os.getenv("HF_TOKEN") is None,
    reason="Skipped by default unless HF_TOKEN is set. Unauthed requests are rate limited.",
)
def test_model_catalog():
    model_set_specs = _packaged_model_set_specs()

    Hfapi = HfApi()

    model_name_filter = os.getenv("TEST_CATALOG_MODEL_NAME_FILTER")
    for model_set_name, model_specs in model_set_specs.items():
        assert model_set_name
        assert len(model_specs) > 0
        for model_spec in model_specs:
            assert (
                model_spec.source == SourceEnum.HUGGING_FACE
            ), f"Expected huggingface source but got: {model_spec.source}"

            if (
                model_name_filter is not None
                and model_name_filter not in model_spec.huggingface_repo_id
            ):
                continue

            time.sleep(0.01)  # mitigate rate limit

            print(model_spec.huggingface_repo_id, model_spec.huggingface_filename)
            if model_spec.huggingface_filename is None:
                model_info = Hfapi.model_info(model_spec.huggingface_repo_id)
                assert model_info is not None
            else:
                match_files = match_hugging_face_files(
                    model_spec.huggingface_repo_id, model_spec.huggingface_filename
                )
                assert (
                    len(match_files) > 0
                ), f"Failed to find model files: {model_spec.huggingface_repo_id}, {model_spec.huggingface_filename}"


@pytest.mark.skipif(
    os.getenv("HF_TOKEN") is None,
    reason="Skipped by default unless HF_TOKEN is set. Unauthed requests are rate limited.",
)
def test_model_catalog_modelscope():
    modelscope_catalog_file = pkg_resources.files("gpustack.assets").joinpath(
        "model-catalog-modelscope.yaml"
    )

    model_set_specs = _packaged_model_set_specs(str(modelscope_catalog_file))

    Msapi = HubApi()

    model_name_filter = os.getenv("TEST_CATALOG_MODEL_NAME_FILTER")
    for model_set_name, model_specs in model_set_specs.items():
        assert model_set_name
        assert len(model_specs) > 0
        for model_spec in model_specs:
            assert (
                model_spec.source == SourceEnum.MODEL_SCOPE
            ), f"Expected modelscope source but got: {model_spec.source}"

            if (
                model_name_filter is not None
                and model_name_filter not in model_spec.model_scope_model_id
            ):
                continue

            print(model_spec.model_scope_model_id, model_spec.model_scope_file_path)
            if model_spec.model_scope_file_path is None:
                model_info = Msapi.get_model(model_spec.model_scope_model_id)
                assert model_info is not None
            else:
                match_files = match_model_scope_file_paths_with_retry(
                    model_spec.model_scope_model_id,
                    model_spec.model_scope_file_path,
                )
                assert (
                    len(match_files) > 0
                ), f"Failed to find model files: {model_spec.model_scope_model_id}, {model_spec.model_scope_file_path}"


@retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
def match_model_scope_file_paths_with_retry(
    model_scope_model_id, model_scope_file_path
):
    return match_model_scope_file_paths(model_scope_model_id, model_scope_file_path)
