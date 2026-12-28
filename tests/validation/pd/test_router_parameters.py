"""Validate user Router parameters against the selected protocol."""

import pytest

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.models import DisaggregationSpec, PDModeEnum, RoleSpec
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


def _policy_model(mode, parameters):
    from gpustack.schemas.models import ModelCreate, SourceEnum

    return ModelCreate(
        name="policy",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/policy",
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode=mode),
        roles=_roles(parameters),
    )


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
    from gpustack.schemas.models import Model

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
