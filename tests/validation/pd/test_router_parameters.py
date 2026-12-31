"""Validate user Router parameters against the selected protocol."""

import pytest

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    ModelCreate,
    ModelUpdate,
    PDModeEnum,
    RoleSpec,
    SourceEnum,
)
from gpustack.server.pd import mode_catalog
from gpustack.validation.pd import validate_pd_config
from gpustack.validation.pd.roles import validate_roles


def _roles(router_params):
    return [
        RoleSpec(name="prefill", replicas=1),
        RoleSpec(name="decode", replicas=1),
        RoleSpec(name="router", replicas=1, backend_parameters=router_params),
    ]


@pytest.mark.parametrize(
    "parameters",
    [
        None,
        [],
        ["--prefill http://other:8000"],
        ["--host 0.0.0.0 --port 9000 --decode http://other:8001"],
        ["--decode=http://other:8001", "--kv-connector nixl"],
        ["--cb-failure-threshold", "21"],
    ],
)
def test_router_defaults_are_editable(parameters):
    validate_roles(_policy_model(PDModeEnum.VLLM_NIXL, parameters))


def _policy_model(mode, parameters, *, backend="vLLM", **launch):
    return ModelCreate(
        name="policy",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/policy",
        backend=backend,
        disaggregation=DisaggregationSpec(mode=mode),
        roles=_roles(parameters),
        **launch,
    )


@pytest.mark.parametrize("mode", [PDModeEnum.SGLANG_MOONCAKE, PDModeEnum.SGLANG_NIXL])
@pytest.mark.parametrize(
    "launch,prefill_version,expected",
    [
        ({"backend_version": "1.0.0"}, None, "NATIVE_ROUTER"),
        ({"backend_version": "0.5.23"}, None, "LEGACY_ROUTER"),
        ({}, None, "NATIVE_ROUTER"),
        ({"image_name": "test/runner:cuda13.0-sglang1.0.0"}, None, "NATIVE_ROUTER"),
        ({"image_name": "test/runner:cuda12.8-sglang0.5.23"}, None, "LEGACY_ROUTER"),
        ({}, "0.5.23", "LEGACY_ROUTER"),
    ],
)
def test_planless_sglang_router_validation_uses_selected_environment(
    monkeypatch, mode, launch, prefill_version, expected
):
    catalog_mode = mode_catalog.get_pd_mode(mode.value).model_copy(deep=True)
    catalog_mode.router_for_version("1.0.0").env["NATIVE_ROUTER"] = "native"
    catalog_mode.router_for_version("0.5.23").env["LEGACY_ROUTER"] = "legacy"
    monkeypatch.setattr(mode_catalog, "get_pd_mode", lambda _: catalog_mode)

    model = _policy_model(mode, None, backend="SGLang", **launch)
    model.roles[0].backend_version = prefill_version
    model.roles[-1].run_command = "router --tag {{" + expected + "}}"
    validate_roles(model)

    stored = Model.model_validate(model.model_dump())
    update = ModelUpdate(
        name=model.name,
        source=model.source,
        local_path=model.local_path,
        replicas=0,
    )
    validate_roles(update, stored=stored)

    wrong = "NATIVE_ROUTER" if expected == "LEGACY_ROUTER" else "LEGACY_ROUTER"
    model.roles[-1].run_command = "router --tag {{" + wrong + "}}"
    with pytest.raises(BadRequestException) as error:
        validate_roles(model)
    assert f"Unknown Router template value '{wrong}'" in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [PDModeEnum.SGLANG_MOONCAKE, PDModeEnum.SGLANG_NIXL])
@pytest.mark.parametrize("version", [None, "1.0.0", "0.5.23"])
async def test_planless_sglang_admission_accepts_automatic_router(mode, version):
    model = _policy_model(
        mode,
        None,
        backend="SGLang",
        backend_version=version,
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"},
    )
    await validate_pd_config(None, model)


@pytest.mark.parametrize(
    "mode", [PDModeEnum.VLLM_NIXL, PDModeEnum.VLLM_ASCEND_MOONCAKE]
)
@pytest.mark.parametrize(
    "parameters", [["--prefill-policy=cache_aware"], ["--decode-policy", "round_robin"]]
)
def test_new_igw_models_reject_ineffective_stage_policies(mode, parameters):
    with pytest.raises(BadRequestException) as error:
        validate_roles(_policy_model(mode, parameters))

    assert "--policy" in error.value.message
    assert parameters[0].partition("=")[0] in error.value.message
    validate_roles(_policy_model(mode, ["--policy=consistent_hash"]))
    validate_roles(_policy_model(PDModeEnum.VLLM_MOONCAKE, parameters))


def test_existing_igw_stage_policies_survive_updates_until_changed():
    original = _policy_model(PDModeEnum.VLLM_NIXL, ["--decode-policy=round_robin"])
    stored = Model.model_validate(original.model_dump())
    unchanged = _policy_model(PDModeEnum.VLLM_NIXL, ["--decode-policy", "round_robin"])
    unchanged.replicas = 0
    validate_roles(unchanged, stored=stored)
    changed = _policy_model(PDModeEnum.VLLM_NIXL, ["--decode-policy=cache_aware"])
    with pytest.raises(BadRequestException) as error:
        validate_roles(changed, stored=stored)
    assert "--decode-policy" in error.value.message


@pytest.mark.parametrize(
    "mode", [PDModeEnum.VLLM_NIXL, PDModeEnum.VLLM_ASCEND_MOONCAKE]
)
def test_static_epd_allows_independent_stage_policies(mode):
    model = _policy_model(
        mode, ["--prefill-policy=cache_aware", "--decode-policy", "random"]
    )
    model.disaggregation.topology = "epd"
    model.roles.insert(0, RoleSpec(name="encoder", replicas=1))
    validate_roles(model)
