import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.policies import lookup_table, utils as policy_utils
from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
    SGLangResourceFitSelector,
)
from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
    VLLMResourceFitSelector,
)
from gpustack.policies.utils import (
    ENCODER_TENSOR_PATTERN,
    _CACHED_ESTIMATE_VRAM,
    estimate_model_vram,
    is_encoder_only_model,
)
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    DisaggregationSpec,
    Model,
    PDModeEnum,
    RoleSpec,
    SourceEnum,
    role_effective_model,
)
from gpustack.utils.hub import MAX_SAFETENSORS_PATTERN_LENGTH

GIB = 1024**3
MIB = 1024**2


def _vl_model(**kwargs) -> Model:
    defaults = {
        "name": "qwen-vl",
        "source": SourceEnum.HUGGING_FACE,
        "huggingface_repo_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "backend": BackendEnum.VLLM.value,
        "categories": [CategoryEnum.LLM],
    }
    defaults.update(kwargs)
    return Model(**defaults)


def _qwen25_vl_7b_config():
    return SimpleNamespace(
        architectures=["Qwen2_5_VLForConditionalGeneration"],
        hidden_size=3584,
        torch_dtype="bfloat16",
        vision_config=SimpleNamespace(
            depth=32,
            hidden_size=1280,
            intermediate_size=3420,
            num_heads=16,
            hidden_act="silu",
            in_chans=3,
            patch_size=14,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=3584,
        ),
    )


def test_encoder_tensor_pattern_valid_and_bounded():
    assert len(ENCODER_TENSOR_PATTERN) <= MAX_SAFETENSORS_PATTERN_LENGTH
    compiled = re.compile(ENCODER_TENSOR_PATTERN)
    for matching in (
        "visual.patch_embed.proj.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "thinker.audio_tower.layers.0.weight",
        "vision_tower.vision_model.encoder.layers.0.weight",
        "multi_modal_projector.linear_1.weight",
        "mlp1.0.weight",
        "embed_vision.embedding_weight",
        "vision.blocks.0.weight",
        "model.vision_embed_tokens.img_processor.weight",
        "transformer.vision.layers.0.weight",
    ):
        assert compiled.search(matching), matching
    for non_matching in (
        "model.layers.0.self_attn.q_proj.weight",
        "lm_head.weight",
        "model.embed_tokens.weight",
        "visual_metadata.scale",
    ):
        assert not compiled.search(non_matching), non_matching


@pytest.mark.parametrize(
    "role_name,expected",
    [
        ("encoder", True),
        ("prefill", False),
        ("decode", False),
        ("router", False),
    ],
)
def test_is_encoder_only_model_from_role_projection(role_name, expected):
    model = _vl_model(
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL, topology="epd"),
        roles=[
            RoleSpec(name="encoder", replicas=1),
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
    )
    projected = role_effective_model(model, role_name)
    assert is_encoder_only_model(projected) is expected


@pytest.mark.parametrize(
    "backend_parameters,expected",
    [
        (None, False),
        ([], False),
        (["--encoder-only"], True),
        (["--mm-encoder-only"], True),
        (["--mm-encoder-only=false"], False),
        (["--mm-encoder-only", "--mm-encoder-only=false"], False),
        (["--encoder-only", "--no-encoder-only"], False),
        (["--mm-encoder-only", "--no-mm-encoder-only"], False),
        (["--encoder-only", "--no-mm-encoder-only"], True),
        (['--ec-transfer-config={"ec_role":"ec_producer"}'], True),
        (['--ec-transfer-config={"ec_role":"ec_consumer"}'], False),
        (["--ec-transfer-config.ec_role=ec_producer"], True),
        (["--ec-transfer_config.ec_role=ec_producer"], True),
        (["--ec_transfer-config.ec-role=ec_producer"], False),
        (
            [
                "--ec-transfer-config.ec_role=ec_producer",
                "--ec-transfer-config.ec_role",
            ],
            False,
        ),
        (
            [
                "--ec-transfer-config.ec_role=ec_producer",
                '--ec-transfer-config={"ec_role":"ec_consumer"}',
            ],
            True,
        ),
        (
            [
                "--other-flag=--ec-transfer-config.ec_connector=foo",
                '--ec-transfer-config={"ec_role":"ec_producer"}',
            ],
            True,
        ),
        (
            [
                '--ec-transfer-config={"ec_role":"ec_producer"}',
                "--ec-transfer-config.ec_connector=ECExampleConnector",
            ],
            False,
        ),
        (["--ec-transfer-config={not-json"], False),
    ],
)
def test_is_encoder_only_model_from_cli_parameters(backend_parameters, expected):
    model = _vl_model(backend_parameters=backend_parameters)
    assert is_encoder_only_model(model) is expected


@pytest.mark.asyncio
async def test_estimate_model_vram_encoder_uses_safetensors_headers():
    model = _vl_model(backend_parameters=["--mm-encoder-only"])
    encoder_bytes = int(1.3 * GIB)
    tensors = {
        "visual.patch_embed.weight": {"dtype": "BF16", "data_offsets": [0, 300 * MIB]},
        "visual.blocks.0.weight": {
            "dtype": "BF16",
            "data_offsets": [300 * MIB, 300 * MIB + encoder_bytes],
        },
    }
    reader = AsyncMock(return_value=(tensors, None))
    full_weight = AsyncMock(return_value=16 * GIB)
    with (
        patch.object(lookup_table, "try_read_safetensors_tensors", reader),
        patch.object(policy_utils, "_get_remote_model_weight_size", full_weight),
    ):
        vram = await estimate_model_vram(
            model, pretrained_config=_qwen25_vl_7b_config()
        )
    expected_bytes = encoder_bytes + 300 * MIB
    assert vram == int(expected_bytes * 1.2) + 512 * MIB
    full_weight.assert_not_awaited()
    assert reader.await_args.args[1] == ENCODER_TENSOR_PATTERN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config,min_gib,max_gib",
    [
        (_qwen25_vl_7b_config(), 1.8, 2.3),
        (
            SimpleNamespace(
                text_config=SimpleNamespace(hidden_size=4096),
                vision_config=SimpleNamespace(
                    depth=27,
                    hidden_size=1152,
                    intermediate_size=4304,
                    hidden_act="gelu_pytorch_tanh",
                    patch_size=16,
                    temporal_patch_size=2,
                    spatial_merge_size=2,
                    out_hidden_size=4096,
                ),
                torch_dtype="bfloat16",
            ),
            1.2,
            2.2,
        ),
        (
            SimpleNamespace(
                text_config=SimpleNamespace(hidden_size=2560),
                vision_config=SimpleNamespace(
                    num_hidden_layers=27,
                    hidden_size=1152,
                    intermediate_size=4304,
                    hidden_activation="gelu_pytorch_tanh",
                    num_channels=3,
                    patch_size=14,
                ),
                torch_dtype="bfloat16",
            ),
            1.2,
            1.8,
        ),
        (
            SimpleNamespace(
                text_config=SimpleNamespace(hidden_size=3584),
                vision_config=SimpleNamespace(
                    num_hidden_layers=24,
                    hidden_size=1024,
                    mlp_ratio=4.0,
                    patch_size=14,
                ),
                dtype="bfloat16",
            ),
            0.9,
            1.4,
        ),
        (
            SimpleNamespace(
                thinker_config=SimpleNamespace(
                    vision_config=SimpleNamespace(
                        depth=32,
                        hidden_size=1280,
                        intermediate_size=3420,
                        hidden_act="silu",
                        patch_size=14,
                        temporal_patch_size=2,
                        spatial_merge_size=2,
                        out_hidden_size=3584,
                    )
                ),
                torch_dtype="bfloat16",
            ),
            1.8,
            2.3,
        ),
        (
            SimpleNamespace(
                audio_config=SimpleNamespace(
                    encoder_layers=32,
                    d_model=1280,
                    encoder_ffn_dim=5120,
                    num_mel_bins=128,
                    output_dim=4096,
                    torch_dtype="bfloat16",
                ),
            ),
            1.7,
            2.2,
        ),
        (
            SimpleNamespace(
                thinker_config=SimpleNamespace(
                    vision_config=SimpleNamespace(
                        depth=32,
                        hidden_size=1280,
                        intermediate_size=3420,
                        hidden_act="silu",
                        patch_size=14,
                        temporal_patch_size=2,
                        spatial_merge_size=2,
                        out_hidden_size=3584,
                    ),
                    audio_config=SimpleNamespace(
                        encoder_layers=32,
                        d_model=1280,
                        encoder_ffn_dim=5120,
                        num_mel_bins=128,
                        output_dim=4096,
                        torch_dtype="bfloat16",
                    ),
                ),
                torch_dtype="bfloat16",
            ),
            3.2,
            4.2,
        ),
        (
            SimpleNamespace(
                vision_config=SimpleNamespace(
                    depth=32,
                    hidden_size=1280,
                    intermediate_size=3420,
                    hidden_act="silu",
                    patch_size=14,
                    temporal_patch_size=2,
                    spatial_merge_size=2,
                    out_hidden_size=3584,
                ),
                audio_config=SimpleNamespace(
                    encoder_layers=32,
                    d_model=1280,
                    encoder_ffn_dim=-5120,
                    num_mel_bins=-128,
                    output_dim=-4096,
                    torch_dtype="bfloat16",
                ),
                torch_dtype="bfloat16",
            ),
            3.2,
            4.2,
        ),
        (
            SimpleNamespace(
                audio_tower_config=SimpleNamespace(
                    encoder_layers=12,
                    d_model=768,
                    encoder_ffn_dim=3072,
                    torch_dtype="float32",
                ),
            ),
            0.8,
            1.1,
        ),
    ],
)
async def test_estimate_model_vram_encoder_falls_back_to_config(
    config, min_gib, max_gib
):
    model = _vl_model(backend_parameters=["--encoder-only"])
    reader = AsyncMock(return_value=(None, FileNotFoundError("no headers")))
    full_weight = AsyncMock(return_value=16 * GIB)
    with (
        patch.object(lookup_table, "try_read_safetensors_tensors", reader),
        patch.object(policy_utils, "_get_remote_model_weight_size", full_weight),
    ):
        vram = await estimate_model_vram(model, pretrained_config=config)
    assert min_gib * GIB <= vram <= max_gib * GIB
    full_weight.assert_not_awaited()


@pytest.mark.asyncio
async def test_estimate_model_vram_encoder_falls_back_to_full_weight_when_unknown():
    model = _vl_model(backend_parameters=["--mm-encoder-only"])
    reader = AsyncMock(return_value=({}, None))
    full_weight = AsyncMock(return_value=15 * GIB)
    with (
        patch.object(lookup_table, "try_read_safetensors_tensors", reader),
        patch.object(policy_utils, "_get_remote_model_weight_size", full_weight),
    ):
        vram = await estimate_model_vram(model, pretrained_config=SimpleNamespace())
    assert vram == int(15 * GIB * 1.2) + 2 * GIB
    full_weight.assert_awaited_once()


@pytest.mark.asyncio
async def test_estimate_model_vram_encoder_respects_env_override_and_skips_cache():
    override = 3 * GIB
    model_with_override = _vl_model(
        backend_parameters=["--mm-encoder-only"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(override)},
    )
    reader = AsyncMock(return_value=(None, RuntimeError("should not read")))
    with patch.object(lookup_table, "try_read_safetensors_tensors", reader):
        assert (
            await estimate_model_vram(
                model_with_override, pretrained_config=_qwen25_vl_7b_config()
            )
            == override
        )
    reader.assert_not_awaited()

    encoder = _vl_model(backend_parameters=["--mm-encoder-only"])
    source_key = encoder.model_source_key
    token = _CACHED_ESTIMATE_VRAM.set((source_key, 20 * GIB))
    try:
        with patch.object(
            lookup_table,
            "try_read_safetensors_tensors",
            AsyncMock(return_value=(None, FileNotFoundError("no headers"))),
        ):
            vram = await estimate_model_vram(
                encoder, pretrained_config=_qwen25_vl_7b_config()
            )
    finally:
        _CACHED_ESTIMATE_VRAM.reset(token)
    assert vram < 3 * GIB


@pytest.mark.asyncio
async def test_lookup_tables_skipped_for_encoder_only_models():
    model = _vl_model(backend_parameters=["--mm-encoder-only"])
    cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            ple_layer_ids=[1, 2],
            engram_layer_ids=[3],
            hidden_size=3584,
        )
    )
    assert lookup_table.estimate_offloaded_lookup_from_config(model, cfg) == (
        lookup_table.LookupTableEstimate()
    )
    reader = AsyncMock(side_effect=AssertionError("header read should be skipped"))
    with patch.object(lookup_table, "try_read_safetensors_tensors", reader):
        result = await lookup_table.estimate_offloaded_lookup_tables(model, cfg)
    assert result == lookup_table.LookupTableEstimate()
    reader.assert_not_awaited()


def test_encoder_tp_divisibility_skips_language_backbone_constraints():
    for selector_cls in (VLLMResourceFitSelector, SGLangResourceFitSelector):
        selector = selector_cls.__new__(selector_cls)
        selector._model = _vl_model(backend_parameters=["--mm-encoder-only"])
        selector._model_params = SimpleNamespace(
            is_attention_free=lambda: True,
            num_attention_heads_per_layer=[28],
            vocab_size=152064,
            intermediate_size=18944,
            model_type="mamba2",
            num_heads=28,
            n_groups=4,
        )
        selector._num_attention_heads = 28
        selector._vision_num_attention_heads = 16
        selector._backend_family = (
            BackendEnum.SGLANG
            if selector_cls is SGLangResourceFitSelector
            else BackendEnum.VLLM
        )
        if selector_cls is SGLangResourceFitSelector:
            selector._attention_sizes = (28, 4)

        assert selector._check_tp_size_divisibility(2) is None
        assert selector._check_tp_size_divisibility(4) is None
        err = selector._check_tp_size_divisibility(3)
        assert err is not None and "vision attention heads" in err
        selector._model_params.is_attention_free = lambda: False
        selector._model_params.num_attention_heads_per_layer = [None]
        selector._num_attention_heads = None
        assert selector._missing_attention_heads() is False


@pytest.mark.asyncio
async def test_estimate_model_vram_for_projected_encoder_role():
    model = _vl_model(
        owner_principal_id=1,
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL, topology="epd"),
        roles=[
            RoleSpec(name="encoder", replicas=1),
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
    )
    projected = role_effective_model(model, "encoder")
    reader = AsyncMock(return_value=(None, FileNotFoundError("no headers")))
    full_weight = AsyncMock(return_value=16 * GIB)
    with (
        patch.object(lookup_table, "try_read_safetensors_tensors", reader),
        patch.object(policy_utils, "_get_remote_model_weight_size", full_weight),
    ):
        vram = await estimate_model_vram(
            projected, pretrained_config=_qwen25_vl_7b_config()
        )
    assert 1.8 * GIB <= vram <= 2.3 * GIB
    full_weight.assert_not_awaited()


@pytest.mark.asyncio
async def test_estimate_model_vram_encoder_reads_local_safetensors_file(tmp_path):
    import json
    import struct

    enc_bytes = 64 * MIB
    header = {
        "visual.patch_embed.weight": {
            "dtype": "BF16",
            "shape": [1],
            "data_offsets": [0, enc_bytes],
        },
        "model.layers.0.self_attn.q_proj.weight": {
            "dtype": "BF16",
            "shape": [1],
            "data_offsets": [enc_bytes, enc_bytes + 128 * MIB],
        },
    }
    raw_header = json.dumps(header).encode("utf-8")
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header)

    model = _vl_model(
        source=SourceEnum.LOCAL_PATH,
        huggingface_repo_id=None,
        local_path=str(tmp_path),
        backend_parameters=["--mm-encoder-only"],
    )
    vram = await estimate_model_vram(model)
    assert vram == int(enc_bytes * 1.2) + 512 * MIB
