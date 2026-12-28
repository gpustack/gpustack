import pytest

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.models import (
    DisaggregationSpec,
    ModelCreate,
    ModelSpecBase,
    RoleSpec,
    SourceEnum,
)
from gpustack.validation.pd.pairing import validate_role_pairing
from gpustack.validation.pd.roles import validate_roles


def _epd(*, mode="vllm-nixl", topology="epd", roles=None, **kwargs):
    return ModelCreate(
        name="vision",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/vision",
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode=mode, topology=topology),
        roles=roles
        or [RoleSpec(name=role) for role in ("encoder", "prefill", "decode", "router")],
        **kwargs,
    )


def _refusal(call, model, expected, **kwargs):
    with pytest.raises(BadRequestException) as error:
        call(model, **kwargs)
    assert expected in error.value.message


def test_epd_admits_independently_scaled_encoder_and_requires_the_role():
    subject = _epd()
    subject.roles[0].replicas = 2
    validate_roles(subject)
    subject.roles.pop(0)
    _refusal(validate_roles, subject, "exactly one Encoder")
    subject.roles.insert(0, RoleSpec(name="encoder"))
    subject.disaggregation.topology = "pd"
    _refusal(validate_roles, subject, "Encoder requires E/P/D")


def test_epd_limits_the_transport(monkeypatch):
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog

    catalog = load_pd_mode_catalog().model_copy(deep=True)
    catalog.recipes["vllm-nixl"] = [
        recipe for recipe in catalog.recipes["vllm-nixl"] if recipe.topology == "pd"
    ]
    monkeypatch.setattr(
        "gpustack.validation.pd.roles.load_pd_mode_catalog", lambda: catalog
    )
    _refusal(validate_roles, _epd(), "no E/P/D recipe")


def test_epd_accepts_disabled_performance_settings_inherited_from_the_form():
    validate_roles(
        _epd(
            extended_kv_cache={"enabled": False},
            speculative_config={"enabled": False},
        )
    )


@pytest.mark.parametrize("field", ["extended_kv_cache", "speculative_config"])
def test_epd_refuses_enabled_performance_settings_on_the_encoder(field):
    _refusal(
        validate_roles,
        _epd(**{field: {"enabled": True}}),
        "Encoder does not accept extended KV cache or speculative decoding",
    )


@pytest.mark.parametrize(
    "index,parameters",
    [
        (0, ["--tp=2"]),
        (0, ["--pipeline-parallel-size", "2"]),
        (1, ["--data_parallel_size=2"]),
        (2, ["--tensor-parallel-size=2", "--dp", "2"]),
    ],
)
def test_epd_admits_parallelism_requested_by_each_engine_role(index, parameters):
    subject = _epd()
    subject.roles[index].backend_parameters = parameters
    validate_roles(subject)


@pytest.mark.parametrize(
    "index,parameters",
    [
        (
            0,
            ["--ec-transfer-config={\"ec_role\":\"ec_consumer\"}"],
        ),
        (3, ["--epd-config={}"]),
    ],
)
def test_epd_admission_accepts_recipe_argument_edits(index, parameters):
    subject = _epd()
    subject.roles[index].backend_parameters = parameters
    validate_roles(subject)


def test_epd_rejects_encoder_and_prefill_version_mismatch():
    subject = _epd()
    subject.roles[0].backend_version = "0.30.0"
    subject.roles[1].backend_version = "0.33.0"
    _refusal(
        validate_role_pairing,
        subject,
        "Encoder and Prefill must run the same vLLM version",
    )


@pytest.mark.parametrize(
    "config,expected",
    [
        ({"input_modalities": ["image", "text"]}, True),
        ({"input_modalities": ["text", "audio"]}, False),
        ({"vision_config": {"model_type": "clip_vision"}}, True),
        ({"architectures": ["Qwen3VLForConditionalGeneration"]}, True),
        ({"architectures": ["LlamaForCausalLM"]}, False),
        ({"architectures": ["UnknownCustomModel"]}, None),
    ],
)
def test_epd_image_input_support_is_tristate(config, expected):
    from gpustack.validation.pd.pairing import epd_image_input_supported

    assert epd_image_input_supported(config) is expected


@pytest.mark.parametrize(
    "meta,pretrained_config",
    [({"input_modalities": ["text"]}, None), ({}, {"input_modalities": ["text"]})],
)
def test_epd_pairing_accepts_model_with_negative_image_input_detection(
    meta, pretrained_config
):
    subject = _epd(meta=meta)
    validate_role_pairing(subject, pretrained_config=pretrained_config)


def test_encoder_replicas_follow_the_gpu_selector():
    from gpustack.schemas.models import GPUSelector

    subject = _epd()
    subject.roles[0].replicas = 2
    subject.roles[0].gpu_selector = GPUSelector(
        gpu_ids=["worker-1:cuda:0", "worker-1:cuda:1"],
        gpus_per_replica=2,
    )
    validate_roles(subject)


def test_epd_allows_ec_override_in_engine_command():
    subject = _epd()
    subject.roles[0].run_command = "vllm serve /model --ec-transfer-config '{}'"
    validate_roles(subject)


def test_sglang_epd_rejects_encoder_and_prefill_version_mismatch():
    subject = ModelCreate(
        name="vision",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/vision",
        backend="SGLang",
        disaggregation=DisaggregationSpec(mode="sglang-mooncake", topology="epd"),
        roles=[
            RoleSpec(name=role) for role in ("encoder", "prefill", "decode", "router")
        ],
    )
    subject.roles[0].backend_version = "0.5.18"
    subject.roles[1].backend_version = "0.5.19"
    _refusal(
        validate_role_pairing,
        subject,
        "Encoder and Prefill must run the same SGLang version for encoder transfer",
    )


def test_epd_rejects_unset_backend_defaulting_to_wrong_family():
    subject = ModelSpecBase(
        name="vision",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/vision",
        backend=None,
        disaggregation=DisaggregationSpec(mode="sglang-mooncake", topology="epd"),
        roles=[
            RoleSpec(name=role) for role in ("encoder", "prefill", "decode", "router")
        ],
    )
    _refusal(
        validate_roles,
        subject,
        "requires one of SGLang for E/P/D",
    )


def test_custom_epd_allows_different_encoder_and_prefill_versions():
    subject = ModelCreate(
        name="vision-custom",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/vision",
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode="custom", topology="epd"),
        roles=[
            RoleSpec(name="encoder", backend="SGLang", backend_version="0.5.18"),
            RoleSpec(name="prefill", backend="vLLM", backend_version="0.28.0"),
            RoleSpec(name="decode", backend="vLLM", backend_version="0.28.0"),
            RoleSpec(name="router"),
        ],
    )
    validate_role_pairing(subject)

    same_engine_diff_version = ModelCreate(
        name="vision-custom-versions",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/vision",
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode="custom", topology="epd"),
        roles=[
            RoleSpec(name="encoder", backend_version="0.27.0"),
            RoleSpec(name="prefill", backend_version="0.28.0"),
            RoleSpec(name="decode", backend_version="0.28.0"),
            RoleSpec(name="router"),
        ],
    )
    validate_role_pairing(same_engine_diff_version)
