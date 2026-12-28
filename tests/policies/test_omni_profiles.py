from types import SimpleNamespace
import pytest

from gpustack.policies.omni_profiles import (
    DEFAULT_OMNI_LLM_GPU_MEMORY_UTILIZATION,
    DEFAULT_OMNI_TTS_GPU_MEMORY_UTILIZATION,
    has_advanced_omni_parallel_flags,
    load_omni_deploy_configs,
    load_omni_profiles,
    match_omni_profile,
    resolve_omni_memory_plan,
    resolve_omni_platform,
)
from gpustack.schemas.models import BackendEnum, CategoryEnum, Model, SourceEnum


def _make_omni_model(
    repo_id: str,
    categories=None,
    backend_parameters=None,
    env=None,
) -> Model:
    return Model(
        id=1,
        name=repo_id.split("/")[-1],
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id=repo_id,
        backend=BackendEnum.VLLM,
        categories=categories or [],
        backend_parameters=backend_parameters or ["--omni"],
        env=env,
        replicas=1,
    )


def test_load_bundled_omni_profiles_contains_key_models():
    profiles = load_omni_profiles(reload=True)
    for key in (
        "qwen3_tts",
        "cosyvoice3",
        "voxtral_tts",
        "bagel",
        "glm_image",
        "qwen2_5_omni",
        "qwen3_omni_moe",
        "wan2_2",
        "wan2_2_ti2v",
        "step_audio_2_asr",
        "minicpmo_4_5",
    ):
        assert key in profiles, f"Expected bundled profile for {key}"


@pytest.mark.parametrize(
    "repo_id,pretrained_cfg,model_index,expected_key",
    [
        # Direct model_type match
        (
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            SimpleNamespace(
                model_type="qwen3_tts",
                architectures=["Qwen3TTSForConditionalGeneration"],
            ),
            None,
            "qwen3_tts",
        ),
        # Architecture collision disambiguation (model_type is generic qwen2)
        (
            "XiaomiMiMo/MiMo-Audio-7B",
            SimpleNamespace(model_type="qwen2", architectures=["MiMoAudioModel"]),
            None,
            "mimo_audio",
        ),
        # Pipeline model_arch fallback
        (
            "mistralai/Voxtral-4B-TTS-2603",
            SimpleNamespace(
                model_type="mistral",
                architectures=["VoxtralTTSForConditionalGeneration"],
            ),
            None,
            "voxtral_tts",
        ),
        # Diffusers model_index.json _class_name match (no root config.json)
        (
            "zai-org/GLM-Image",
            None,
            {"_class_name": "GlmImagePipeline"},
            "glm_image",
        ),
        # Basename fallback when repo has no root config.json
        (
            "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
            None,
            None,
            "cosyvoice3",
        ),
        (
            "Qwen/Qwen2.5-Omni-7B",
            None,
            None,
            "qwen2_5_omni",
        ),
        (
            "ByteDance-Seed/BAGEL-7B-MoT",
            None,
            None,
            "bagel",
        ),
        # Non-omni / pure single-stage diffusion models must not falsely match
        (
            "Qwen/Qwen3-8B",
            SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForCausalLM"]),
            None,
            None,
        ),
        ("black-forest-labs/FLUX.2-dev", None, {"_class_name": "Flux2Pipeline"}, None),
        ("Qwen/Qwen-Image", None, {"_class_name": "QwenImagePipeline"}, None),
        ("Tongyi-MAI/Z-Image-Turbo", None, {"_class_name": "ZImagePipeline"}, None),
    ],
)
def test_match_omni_profile(repo_id, pretrained_cfg, model_index, expected_key):
    model = _make_omni_model(repo_id)
    matched = match_omni_profile(
        model, pretrained_config=pretrained_cfg, model_index=model_index
    )
    assert (matched.model_type if matched else None) == expected_key


@pytest.mark.parametrize(
    "profile_key,platform,expected_slots",
    [
        ("qwen3_tts", "cuda", (0.6,)),
        ("cosyvoice3", "cuda", (0.6,)),
        ("voxtral_tts", "cuda", (0.9,)),
        ("voxtral_tts", "xpu", (0.98,)),
        ("bagel", "cuda", (0.48,)),
        ("glm_image", "cuda", (0.6, 0.0)),
        ("glm_image", "npu", (0.6, 0.6, 0.6, 0.6)),
        ("qwen2_5_omni", "cuda", (0.95, 0.8)),
        ("qwen2_5_omni", "npu", (0.8, 0.8, 0.15)),
        ("qwen3_omni_moe", "cuda", (0.9, 0.7)),
        ("qwen3_omni_moe", "npu", (0.6, 0.6, 0.9)),
        ("wan2_2_ti2v", "cuda", (0.0,)),
        # Logical device order: stage 0 (0.7 on 0,1) + stage 1 (0.2 on 1) -> (0.7, 0.9)
        ("step_audio_2", "cuda", (0.7, 0.9)),
        # Diffusion stage with explicit gpu_memory_utilization is preserved
        ("hunyuan_image3_dit", "cuda", (0.9, 0.9, 0.9, 0.9)),
        ("hunyuan_image3_dit", "npu", (0.65, 0.65, 0.65, 0.65)),
        # MiniMax-H3 disaggregated decode stage 1 is diffusion (no default 0.9)
        ("minimax_h3_disaggregated_decode", "cuda", (0.3, 0.3, 0.0, 0.0)),
        # Duplicate device slot "0,0" counts both replicas on GPU 0 (0.55 + 0.15 + 2*0.15 = 1.0)
        ("minicpmo_4_5", "cuda", (1.0,)),
    ],
)
def test_resolve_profile_platform_slot_fractions(profile_key, platform, expected_slots):
    profiles = load_omni_profiles()
    model = _make_omni_model(f"org/{profile_key}")
    plan = resolve_omni_memory_plan(model, profiles[profile_key], platform=platform)
    assert plan.slot_fractions == expected_slots


def test_stage_overrides_update_fractions_and_device_topology():
    profiles = load_omni_profiles()
    qwen_tts = profiles["qwen3_tts"]

    # Partial override merges with unoverridden stage default (0.15 + 0.3 = 0.45)
    model_partial = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            '--stage-overrides={"0": {"gpu_memory_utilization": 0.15}}',
        ],
    )
    plan_partial = resolve_omni_memory_plan(
        model_partial, qwen_tts, declared_arguments=model_partial.backend_parameters
    )
    assert plan_partial.slot_fractions == (0.45,)

    # Full override on both stages
    model_both = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            "--stage-overrides",
            '{"0": {"gpu_memory_utilization": 0.15}, "1": {"gpu_memory_utilization": 0.15}}',
        ],
    )
    plan_both = resolve_omni_memory_plan(
        model_both, qwen_tts, declared_arguments=model_both.backend_parameters
    )
    assert plan_both.slot_fractions == (0.3,)

    # Splitting stage 1 onto GPU 1 changes topology to 2 GPUs
    model_split = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            '--stage-overrides={"1": {"devices": "1"}}',
        ],
    )
    plan_split = resolve_omni_memory_plan(
        model_split, qwen_tts, declared_arguments=model_split.backend_parameters
    )
    assert plan_split.slot_fractions == (0.3, 0.3)
    assert plan_split.required_gpus == 2


def test_stage_id_filter_and_flat_gmu():
    profiles = load_omni_profiles()
    model = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            "--stage-id",
            "0",
            "--gpu-memory-utilization=0.4",
        ],
    )
    plan = resolve_omni_memory_plan(
        model, profiles["qwen3_tts"], declared_arguments=model.backend_parameters
    )
    assert plan.slot_fractions == (0.4,)


def test_env_vram_claim_disables_default_fraction_without_cli_override():
    profiles = load_omni_profiles()
    model = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(12 * 1024**3)},
    )
    plan = resolve_omni_memory_plan(
        model, profiles["qwen3_tts"], declared_arguments=model.backend_parameters
    )
    assert plan.slot_fractions == (0.0,)
    assert not plan.uses_card_fraction
    assert plan.source == "env-vram-claim"

    # Multi-GPU topology is preserved even when GPUSTACK_MODEL_VRAM_CLAIM is set.
    omni_model = _make_omni_model(
        "Qwen/Qwen2.5-Omni-7B",
        categories=[CategoryEnum.LLM],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(24 * 1024**3)},
    )
    omni_plan = resolve_omni_memory_plan(
        omni_model,
        profiles["qwen2_5_omni"],
        declared_arguments=omni_model.backend_parameters,
    )
    assert omni_plan.slot_fractions == (0.0, 0.0)
    assert omni_plan.required_gpus == 2


def test_explicit_deploy_config_overrides_default_profile():
    deploy_configs = load_omni_deploy_configs()
    assert "qwen3_tts_high_concurrency" in deploy_configs
    assert "qwen3_tts_high_concurrency_mrv2" in deploy_configs
    assert "qwen3_tts_high_concurrency_mrv2_single_gpu" in deploy_configs

    profiles = load_omni_profiles()
    model = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", "--deploy-config", "qwen3_tts_high_concurrency"],
    )
    plan = resolve_omni_memory_plan(
        model, profiles["qwen3_tts"], declared_arguments=model.backend_parameters
    )
    assert plan.slot_fractions == (0.3, 0.3)
    assert plan.required_gpus == 2
    assert plan.stage_count == 2

    # Inherited base_config chain (1-level and 2-level)
    mrv2_model = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            "--deploy-config",
            "qwen3_tts_high_concurrency_mrv2",
        ],
    )
    mrv2_plan = resolve_omni_memory_plan(
        mrv2_model,
        profiles["qwen3_tts"],
        declared_arguments=mrv2_model.backend_parameters,
    )
    assert mrv2_plan.slot_fractions == (0.3, 0.3)
    assert mrv2_plan.required_gpus == 2
    assert mrv2_plan.stage_count == 2

    mrv2_single = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            "--deploy-config",
            "qwen3_tts_high_concurrency_mrv2_single_gpu",
        ],
    )
    mrv2_single_plan = resolve_omni_memory_plan(
        mrv2_single,
        profiles["qwen3_tts"],
        declared_arguments=mrv2_single.backend_parameters,
    )
    assert mrv2_single_plan.slot_fractions == (0.6,)
    assert mrv2_single_plan.required_gpus == 1
    assert not mrv2_single_plan.has_overcommitted_slot


def test_sparse_logical_device_indices_preserve_gap_slots():
    profiles = load_omni_profiles()
    model = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", '--stage-overrides={"1": {"devices": "2"}}'],
    )
    plan = resolve_omni_memory_plan(
        model, profiles["qwen3_tts"], declared_arguments=model.backend_parameters
    )
    assert plan.slot_fractions == (0.3, 0.0, 0.3)
    assert plan.active_slot_flags == (True, False, True)
    assert plan.required_gpus == 3
    assert plan.active_slot_count == 2


def test_config_variant_selects_single_stage_when_audio_disabled():
    profiles = load_omni_profiles()
    model = _make_omni_model(
        "Qwen/Qwen3-Omni-30B-A3B-Captioner",
        categories=[CategoryEnum.LLM],
    )
    captioner_cfg = SimpleNamespace(
        model_type="qwen3_omni_moe",
        architectures=["Qwen3OmniMoeForConditionalGeneration"],
        enable_audio_output=False,
    )
    plan = resolve_omni_memory_plan(
        model,
        profiles["qwen3_omni_moe"],
        platform="cuda",
        declared_arguments=model.backend_parameters,
        pretrained_config=captioner_cfg,
    )
    assert plan.slot_fractions == (0.9,)
    assert plan.required_gpus == 1
    assert plan.stage_count == 1


def test_non_device_stage_overrides_preserves_diffusion_modality_and_open_topology():
    model = _make_omni_model(
        "black-forest-labs/FLUX.2-dev",
        categories=[CategoryEnum.IMAGE],
        backend_parameters=[
            "--omni",
            "--tensor-parallel-size=2",
            '--stage-overrides={"0": {"max_num_seqs": 1}}',
        ],
    )
    plan = resolve_omni_memory_plan(
        model, profile=None, declared_arguments=model.backend_parameters
    )
    assert plan.slot_fractions == (0.0,)
    assert plan.has_diffusion_stage is True
    assert plan.has_explicit_topology is False


def test_device_strings_with_leading_zeros_accumulate_on_same_slot():
    profiles = load_omni_profiles()
    model = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            '--stage-overrides={"1": {"devices": "00"}}',
        ],
    )
    plan = resolve_omni_memory_plan(
        model, profiles["qwen3_tts"], declared_arguments=model.backend_parameters
    )
    assert plan.slot_fractions == (0.6,)
    assert plan.required_gpus == 1


@pytest.mark.parametrize(
    "params",
    [
        ["--omni", "--ulysses-degree=2"],
        ["--omni", "--ring-degree=2"],
        ["--omni", "--allgather-degree=2"],
        ["--omni", "--cfg-parallel-size=2"],
        ["--omni", "--use-hsdp", "--hsdp-shard-size=4"],
        ["--omni", "--deploy-config=/custom/my_stage_config.yaml"],
    ],
)
def test_unmodeled_advanced_omni_configs_skip_auto_tp_and_flag_approximate(params):
    from gpustack.policies.omni_profiles import (
        has_unmodeled_omni_config,
        should_skip_auto_omni_tp,
    )

    model = _make_omni_model(
        "black-forest-labs/FLUX.2-dev",
        categories=[CategoryEnum.IMAGE],
        backend_parameters=params,
    )
    assert has_unmodeled_omni_config(model.backend_parameters) is True
    assert should_skip_auto_omni_tp(model, model.backend_parameters) is True


@pytest.mark.parametrize(
    "deploy_flag",
    [
        "--deploy-config=/custom/wan22_2gpu.yaml",
        "--deploy-config=/settings/wan2_2.yaml",
        "--stage-configs-path=wan2_2.yaml",
    ],
)
def test_custom_unbundled_deploy_config_bypasses_default_profile_topology(deploy_flag):
    profiles = load_omni_profiles()
    model = _make_omni_model(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        categories=[CategoryEnum.VIDEO],
        backend_parameters=[
            "--omni",
            deploy_flag,
            "--tensor-parallel-size=2",
        ],
    )
    plan = resolve_omni_memory_plan(
        model, profiles["wan2_2_ti2v"], declared_arguments=model.backend_parameters
    )
    assert plan.has_explicit_topology is False
    assert plan.slot_fractions == (0.0,)


@pytest.mark.parametrize(
    "override_json,expected_slots",
    [
        ('{"0": {"devices": "0"}}', (0.0,)),
        ('{"0": {"max_num_seqs": 4}}', (0.0,)),
        ('{"0": {"gpu_memory_utilization": 0.5}}', (0.8,)),
    ],
)
def test_non_gmu_stage_overrides_preserve_env_vram_claim(override_json, expected_slots):
    profiles = load_omni_profiles()
    model = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", f"--stage-overrides={override_json}"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(12 * 1024**3)},
    )
    plan = resolve_omni_memory_plan(
        model, profiles["qwen3_tts"], declared_arguments=model.backend_parameters
    )
    assert plan.slot_fractions == expected_slots


def test_flat_gmu_overrides_diffusion_stage_with_declared_utilization():
    profiles = load_omni_profiles()
    model = _make_omni_model(
        "tencent/HunyuanImage-3-DiT",
        categories=[CategoryEnum.IMAGE],
        backend_parameters=["--omni", "--gpu-memory-utilization=0.7"],
    )
    plan = resolve_omni_memory_plan(
        model,
        profiles["hunyuan_image3_dit"],
        platform="cuda",
        declared_arguments=model.backend_parameters,
    )
    assert plan.slot_fractions == (0.7, 0.7, 0.7, 0.7)


def test_overcommitted_slot_above_one_is_not_capped():
    profiles = load_omni_profiles()
    model = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            '--stage-overrides='
            '{"0": {"gpu_memory_utilization": 0.7}, '
            '"1": {"gpu_memory_utilization": 0.5}}',
        ],
    )
    plan = resolve_omni_memory_plan(
        model, profiles["qwen3_tts"], declared_arguments=model.backend_parameters
    )
    assert plan.slot_fractions == (1.2,)
    assert plan.has_overcommitted_slot is True


def test_architecture_disambiguation_uses_basename():
    from gpustack.policies.omni_profiles import OmniProfileEntry, OmniStageSpec

    synthetic = {
        "alpha_multi": OmniProfileEntry(
            model_type="alpha_multi",
            deploy_config="alpha_multi.yaml",
            stages=(
                OmniStageSpec(0, "llm", "0", 0.5),
                OmniStageSpec(1, "diffusion", "0", None),
            ),
            hf_architectures=("SharedOmniArch",),
        ),
        "alpha_single_stage": OmniProfileEntry(
            model_type="alpha_single_stage",
            deploy_config="alpha_single_stage.yaml",
            stages=(OmniStageSpec(0, "diffusion", "0", None),),
            hf_architectures=("SharedOmniArch",),
        ),
    }
    model = _make_omni_model("org/alpha-single-stage", categories=[CategoryEnum.IMAGE])
    cfg = SimpleNamespace(architectures=["SharedOmniArch"])
    matched = match_omni_profile(model, pretrained_config=cfg, profiles=synthetic)
    assert matched is not None
    assert matched.model_type == "alpha_single_stage"


@pytest.mark.parametrize(
    "categories,expected_slots",
    [
        ([CategoryEnum.TEXT_TO_SPEECH], (DEFAULT_OMNI_TTS_GPU_MEMORY_UTILIZATION,)),
        ([CategoryEnum.LLM], (DEFAULT_OMNI_LLM_GPU_MEMORY_UTILIZATION,)),
        ([CategoryEnum.SPEECH_TO_TEXT], (DEFAULT_OMNI_LLM_GPU_MEMORY_UTILIZATION,)),
        ([CategoryEnum.IMAGE], (0.0,)),
        ([CategoryEnum.VIDEO], (0.0,)),
    ],
)
def test_modality_fallback_for_unknown_omni_models(categories, expected_slots):
    model = _make_omni_model("org/Unknown-Future-Omni-Model", categories=categories)
    plan = resolve_omni_memory_plan(model, profile=None)
    assert plan.slot_fractions == expected_slots


@pytest.mark.parametrize(
    "vendor,gpu_type,expected",
    [
        ("nvidia", "cuda", "cuda"),
        ("ascend", "cann", "npu"),
        ("amd", "rocm", "rocm"),
        ("mthreads", "musa", "musa"),
        ("intel", "xpu", "xpu"),
        ("", "", "cuda"),
    ],
)
def test_resolve_omni_platform(vendor, gpu_type, expected):
    dev = SimpleNamespace(vendor=vendor, type=gpu_type)
    assert resolve_omni_platform(dev) == expected


@pytest.mark.parametrize(
    "repo_id,model_type,architecture",
    [
        ("Qwen/Qwen3-VL-8B-Instruct", "qwen3_vl", "Qwen3VLForConditionalGeneration"),
        ("Qwen/Qwen3-ASR-1.7B", "qwen3_asr", "Qwen3ASRForConditionalGeneration"),
    ],
)
def test_generic_base_architectures_do_not_falsely_match_specialized_omni_profiles(
    repo_id, model_type, architecture
):
    """Generic HF base architectures reused as stage 0 must not hijack standard models."""
    model = _make_omni_model(repo_id, categories=[CategoryEnum.LLM])
    cfg = SimpleNamespace(model_type=model_type, architectures=[architecture])
    assert match_omni_profile(model, pretrained_config=cfg) is None


@pytest.mark.parametrize(
    "flags,expected",
    [
        (["--use-hsdp"], True),
        (["--use-hsdp", "--no-use-hsdp"], False),
        (["--use-hsdp", "--no-use-hsdp", "--use-hsdp"], True),
        (["--use-hsdp", "--no_use_hsdp"], False),
        (["--no-use-hsdp", "--use_hsdp"], True),
    ],
)
def test_advanced_bool_flag_respects_last_wins_negation(flags, expected):
    assert has_advanced_omni_parallel_flags(flags) is expected


@pytest.mark.parametrize(
    "profile_key,categories,env,expected_capped",
    [
        ("qwen3_tts", [CategoryEnum.TEXT_TO_SPEECH], None, True),
        ("qwen2_5_omni", [CategoryEnum.LLM], None, True),
        ("mammoth_moda2", [CategoryEnum.IMAGE], None, True),
        ("bagel", [CategoryEnum.IMAGE], None, False),
        ("glm_image", [CategoryEnum.IMAGE], None, False),
        ("wan2_2", [CategoryEnum.VIDEO], None, False),
        (
            "qwen3_tts",
            [CategoryEnum.TEXT_TO_SPEECH],
            {"GPUSTACK_MODEL_VRAM_CLAIM": str(12 * 1024**3)},
            False,
        ),
    ],
)
def test_plan_is_fraction_capped(profile_key, categories, env, expected_capped):
    """Only plans where every active stage has a card-fraction cap enforce budget."""
    profiles = load_omni_profiles()
    profile = profiles[profile_key]
    model = _make_omni_model(f"org/{profile_key}", categories=categories, env=env)
    plan = resolve_omni_memory_plan(model, profile=profile)
    assert plan.is_fraction_capped is expected_capped


def test_stage_id_partial_filter_disables_full_model_budget_cap():
    """Filtering a multi-stage profile with --stage-id marks the plan partial."""
    profile = load_omni_profiles()["qwen3_tts"]
    model = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", "--stage-id=1"],
    )
    plan = resolve_omni_memory_plan(
        model, profile=profile, declared_arguments=model.backend_parameters
    )
    assert plan.slot_fractions == (0.3,)
    assert plan.is_partial_stage is True
    assert plan.is_fraction_capped is False

    # When an explicit VRAM claim override is paired with an explicit utilization,
    # the operator-supplied claim applies directly to the filtered stage.
    model_with_claim = _make_omni_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        categories=[CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", "--stage-id=1", "--gpu-memory-utilization=0.3"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(2 * 1024**3)},
    )
    plan_with_claim = resolve_omni_memory_plan(
        model_with_claim,
        profile=profile,
        declared_arguments=model_with_claim.backend_parameters,
    )
    assert plan_with_claim.is_partial_stage is False
    assert plan_with_claim.is_fraction_capped is True
