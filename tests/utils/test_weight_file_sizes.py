import json
import os
from unittest.mock import AsyncMock, patch

import pytest
from transformers import PretrainedConfig

from gpustack.policies.candidate_selectors import VLLMResourceFitSelector
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler.calculator import (
    calculate_diffusion_model_weight_size,
    calculate_llm_model_weight_size,
)
from gpustack.schemas.models import BackendEnum, CategoryEnum, Model, SourceEnum
from gpustack.utils.hub import get_diffusion_model_weight_size, get_model_weight_size
from tests.fixtures.workers.fixtures import linux_nvidia_1_4090_24gx1
from tests.utils.model import new_model

# The (file name, size) pairs of a repository's root directory, and the size of one
# copy of its weights.
WEIGHT_FILE_CASES = [
    pytest.param(
        {"model.safetensors": 100, "pytorch_model.bin": 110},
        100,
        id="safetensors-win-over-bin",
    ),
    pytest.param(
        {"pytorch_model-1.bin": 50, "pytorch_model-2.bin": 60},
        110,
        id="bin-only",
    ),
    pytest.param(
        {"model.safetensors": 100, "training_args.bin": 7},
        100,
        id="bin-beside-safetensors-is-not-weights",
    ),
    pytest.param(
        {"consolidated.safetensors": 100, "model-1.safetensors": 60},
        60,
        id="consolidated-duplicates-other-weights",
    ),
    pytest.param(
        {"consolidated.safetensors": 100, "params.json": 1},
        100,
        id="consolidated-is-the-only-copy",
    ),
    pytest.param(
        {"consolidated.safetensors": 100, "training_args.bin": 7},
        100,
        id="consolidated-beside-a-non-weight-bin",
    ),
    pytest.param(
        {"flow.pt": 30, "llm.pt": 40, "config.json": 1},
        70,
        id="pt-only",
    ),
    pytest.param(
        {"t3.safetensors": 30, "s3gen.pt": 40},
        70,
        id="pt-beside-safetensors-still-counts",
    ),
    pytest.param(
        {
            "model.safetensors": 100,
            "optimizer.pt": 200,
            "rng_state.pth": 1,
            "scaler.pt": 1,
            "scheduler.pt": 1,
            "training_args.bin": 1,
        },
        100,
        id="training-checkpoint-counts-only-the-weights",
    ),
    pytest.param(
        {
            "pytorch_model.bin": 100,
            "optimizer.bin": 200,
            "rng_state_0.pth": 1,
            "rng_state_1.pth": 1,
            "training_args.bin": 1,
        },
        100,
        id="bin-training-checkpoint-counts-only-the-weights",
    ),
]


@pytest.mark.parametrize("files, expected", WEIGHT_FILE_CASES)
def test_hub_model_weight_size_counts_one_copy(files, expected):
    model = Model(source=SourceEnum.HUGGING_FACE, huggingface_repo_id="test/repo")
    listing = [{"name": name, "size": size} for name, size in files.items()]

    with patch("gpustack.utils.hub.list_repo", return_value=listing):
        assert get_model_weight_size(model) == expected


@pytest.mark.parametrize("files, expected", WEIGHT_FILE_CASES)
def test_local_model_weight_size_counts_one_copy(tmp_path, files, expected):
    for name, size in files.items():
        with open(tmp_path / name, "wb") as f:
            os.ftruncate(f.fileno(), size)

    assert calculate_llm_model_weight_size(str(tmp_path)) == expected


@pytest.mark.asyncio
async def test_model_with_both_formats_fits_the_gpu_its_weights_fit(config):
    # 14.5 GB of weights, shipped as both safetensors and bin, on a 24 GiB card.
    listing = [
        {"name": "model.safetensors", "size": 14_483_498_040},
        {"name": "pytorch_model.bin", "size": 15_007_851_703},
    ]
    model = new_model(
        1,
        "both-formats",
        huggingface_repo_id="test/both-formats",
        backend=BackendEnum.VLLM.value,
        cpu_offloading=False,
    )
    selector = VLLMResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    pretrained = PretrainedConfig(
        num_hidden_layers=2, num_attention_heads=8, hidden_size=64
    )
    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=pretrained),
        ),
        patch("gpustack.utils.hub.list_repo", return_value=listing),
    ):
        candidates = await selector.select_candidates([linux_nvidia_1_4090_24gx1()])

    assert [c.gpu_indexes for c in candidates] == [[0]]


DIFFUSION_MODEL_INDEX = {
    "_class_name": "Pipeline",
    "unet": ["diffusers", "UNet"],
    "vae": ["diffusers", "AutoencoderKL"],
}

# The (path, size) pairs of a diffusers repository whose model_index.json lists the
# "unet" and "vae" components, and the size of the one copy of the weights the
# pipeline loads.
DIFFUSION_WEIGHT_FILE_CASES = [
    pytest.param(
        {
            "unet/diffusion_pytorch_model.safetensors": 100,
            "unet/diffusion_pytorch_model.fp16.safetensors": 50,
            "unet/openvino_model.bin": 100,
            "unet/onnx/model.onnx_data": 100,
            "unet/openvino/openvino_model.bin": 100,
            "unet/onnx/model.safetensors": 100,
        },
        100,
        id="variant-and-openvino-copies",
    ),
    pytest.param(
        {
            "unet/diffusion_pytorch_model.safetensors": 100,
            "unet/diffusion_pytorch_model.bin": 100,
            "unet/diffusion_pytorch_model.fp16.safetensors": 50,
            "unet/diffusion_pytorch_model.non_ema.safetensors": 100,
        },
        100,
        id="safetensors-bin-fp16-non-ema",
    ),
    pytest.param(
        {
            "unet/model-00001-of-00002.safetensors": 60,
            "unet/model-00002-of-00002.safetensors": 40,
            "unet/model.fp16-00001-of-00002.safetensors": 30,
            "unet/model.fp16-00002-of-00002.safetensors": 20,
            "unet/model.safetensors.index.json": 1,
        },
        100,
        id="sharded-default-beside-sharded-variant",
    ),
    pytest.param(
        {
            "unet/diffusion_pytorch_model.bin": 100,
            "unet/diffusion_pytorch_model.fp16.bin": 50,
            "unet/openvino_model.bin": 100,
            "unet/openvino_model_fp16.bin": 50,
            "unet/training_args.bin": 1,
        },
        100,
        id="bin-only",
    ),
    pytest.param(
        {
            "unet/diffusion_pytorch_model.fp16.safetensors": 50,
            "unet/diffusion_pytorch_model.non_ema.safetensors": 90,
            "unet/openvino_model.bin": 100,
            "unet/training_args.bin": 1,
        },
        90,
        id="variant-only-counts-the-largest",
    ),
    pytest.param(
        {
            "unet/diffusion_pytorch_model.fp16.safetensors": 50,
            "unet/optimizer.pt": 200,
            "unet/rng_state_0.pth": 1,
            "unet/scaler.pt": 1,
            "unet/scheduler.pt": 1,
            "vae/diffusion_pytorch_model.fp16.bin": 5,
            "vae/optimizer.bin": 10,
        },
        55,
        id="variant-only-beside-training-state",
    ),
    pytest.param(
        {
            "unet/diffusion_pytorch_model.fp16.safetensors": 50,
            "unet/diffusion_pytorch_model.non_ema.fp16.safetensors": 45,
        },
        50,
        id="multi-dot-variant-is-its-own-variant",
    ),
    pytest.param(
        {
            "unet/model-00001-of-00002.fp16.safetensors": 30,
            "unet/model-00002-of-00002.fp16.safetensors": 20,
            "unet/model-00001-of-00002.non_ema.safetensors": 50,
            "unet/model-00002-of-00002.non_ema.safetensors": 40,
        },
        90,
        id="shard-before-variant",
    ),
    pytest.param(
        {
            "unet/diffusion_pytorch_model.safetensors": 100,
            "unet/diffusion_pytorch_model.fp16.safetensors": 50,
            "vae/diffusion_pytorch_model.safetensors": 10,
            "vae/diffusion_pytorch_model.fp16.safetensors": 5,
            "safety_checker/model.safetensors": 1000,
            "sd_xl_base_1.0.safetensors": 1000,
        },
        110,
        id="listed-components-only",
    ),
]


@pytest.mark.parametrize("files, expected", DIFFUSION_WEIGHT_FILE_CASES)
def test_hub_diffusion_weight_size_counts_one_copy_per_component(files, expected):
    model = Model(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/repo",
        categories=[CategoryEnum.IMAGE],
    )
    listing = [{"name": name, "size": size} for name, size in files.items()]
    listing.append({"name": "model_index.json", "size": 1})

    with (
        patch(
            "gpustack.utils.hub.read_repo_file_content",
            return_value=DIFFUSION_MODEL_INDEX,
        ),
        patch("gpustack.utils.hub.list_repo", return_value=listing),
    ):
        assert get_diffusion_model_weight_size(model) == expected


@pytest.mark.parametrize("files, expected", DIFFUSION_WEIGHT_FILE_CASES)
def test_local_diffusion_weight_size_counts_one_copy_per_component(
    tmp_path, files, expected
):
    (tmp_path / "model_index.json").write_text(json.dumps(DIFFUSION_MODEL_INDEX))
    for name, size in files.items():
        file_path = tmp_path / name
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "wb") as f:
            os.ftruncate(f.fileno(), size)

    assert calculate_diffusion_model_weight_size(str(tmp_path)) == expected


def test_local_diffusion_weight_size_skips_escaping_component_paths(tmp_path):
    model_dir = tmp_path / "model"
    outside_dir = tmp_path / "outside"
    (model_dir / "unet").mkdir(parents=True)
    outside_dir.mkdir()

    with open(model_dir / "unet" / "model.safetensors", "wb") as f:
        os.ftruncate(f.fileno(), 1234)
    with open(outside_dir / "model.safetensors", "wb") as f:
        os.ftruncate(f.fileno(), 99_999)
    os.symlink(outside_dir, model_dir / "linked_outside")

    model_index = {
        "_class_name": "StableDiffusionPipeline",
        "unet": ["diffusers", "UNet2DConditionModel"],
        "../outside": ["diffusers", "FakeComponent"],
        str(outside_dir): ["diffusers", "FakeAbsComponent"],
        "linked_outside": ["diffusers", "FakeSymlinkComponent"],
    }
    (model_dir / "model_index.json").write_text(json.dumps(model_index))

    assert calculate_diffusion_model_weight_size(str(model_dir)) == 1234
