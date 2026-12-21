from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.api.exceptions import BadRequestException
from gpustack.routes.models import validate_model_in
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import (
    DisaggregationSpec,
    GPUSelector,
    GPUTypeSelector,
    Model,
    ModelCreate,
    ModelUpdate,
    RoleSpec,
)
from gpustack.validation.non_model_workload import validate_non_model_workload


@pytest.fixture(autouse=True)
def independent_backend(monkeypatch):
    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))


def deployment(**kwargs):
    return ModelCreate(
        name="frontend",
        source="local_path",
        local_path="/models/tokenizer",
        **{
            "backend": "custom-frontend",
            "env": {"GPUSTACK_NON_MODEL_WORKLOAD": "true"},
            **kwargs,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["custom-frontend", "Custom"])
async def test_custom_and_direct_image_deployments_are_valid(backend):
    await validate_model_in(
        MagicMock(),
        deployment(
            backend=backend, image_name="test:frontend", run_command="python -m service"
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "clear", "enable", "saved", "backend"])
@pytest.mark.parametrize(
    "missing",
    [
        {"image_name": None},
        {"image_name": ""},
        {"image_name": "   "},
        {"run_command": None},
        {"run_command": ""},
        {"run_command": "   "},
        {"image_name": None, "run_command": None},
    ],
)
async def test_direct_custom_requires_image_and_command_at_admission(
    operation, missing
):
    fields = {
        "backend": "Custom",
        "image_name": "test:frontend",
        "run_command": "python -m service",
    }
    stored = None
    if operation == "create":
        incoming = deployment(**{**fields, **missing})
    else:
        stored_fields = {**fields, **missing} if operation != "clear" else fields
        if operation == "enable":
            stored_fields["env"] = {}
        elif operation == "backend":
            stored_fields["backend"] = "custom-frontend"
        stored = Model(**deployment(**stored_fields).model_dump())
        patch = {
            "name": "frontend",
            "source": "local_path",
            "local_path": "/models/tokenizer",
        }
        if operation == "clear":
            patch.update(missing)
        elif operation == "enable":
            patch["env"] = {"GPUSTACK_NON_MODEL_WORKLOAD": "true"}
        elif operation == "backend":
            patch["backend"] = "Custom"
        incoming = ModelUpdate.model_validate(patch)

    with pytest.raises(BadRequestException) as exc:
        await validate_model_in(MagicMock(), incoming, stored=stored)

    assert exc.value.status_code == 400
    assert "image_name and run_command" in exc.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("repair", [False, True])
async def test_direct_custom_update_uses_saved_or_supplied_required_fields(repair):
    stored = Model(
        **deployment(
            backend="Custom",
            image_name="test:frontend",
            run_command=None if repair else "python -m service",
        ).model_dump()
    )
    patch = {
        "name": "frontend",
        "source": "local_path",
        "local_path": "/models/tokenizer",
    }
    if repair:
        patch["run_command"] = "python -m service"

    await validate_model_in(
        MagicMock(), ModelUpdate.model_validate(patch), stored=stored
    )


@pytest.mark.asyncio
async def test_named_custom_backend_does_not_require_direct_image_or_command():
    await validate_model_in(MagicMock(), deployment())


@pytest.mark.parametrize("flag", [None, "false"])
def test_direct_custom_without_non_model_opt_in_keeps_existing_validation(flag):
    env = {} if flag is None else {"GPUSTACK_NON_MODEL_WORKLOAD": flag}
    validate_non_model_workload(deployment(backend="Custom", env=env))


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "update", "saved"])
@pytest.mark.parametrize(
    "key,value",
    [
        ("GPUSTACK_MODEL_RAM_CLAIM", value)
        for value in ("0", "-1", "1048576", "67108863", "bad", "", "1.5")
    ]
    + [
        ("GPUSTACK_MODEL_CPU_CLAIM", value)
        for value in ("0", "-0.5", "bad", "", "nan", "inf", "-inf")
    ],
)
async def test_invalid_resources_are_rejected_at_admission(operation, key, value):
    env = {"GPUSTACK_NON_MODEL_WORKLOAD": "true", key: value}
    stored = None
    incoming = deployment(env=env)
    if operation != "create":
        stored = Model(
            **deployment(env=env if operation == "saved" else {}).model_dump()
        )
        fields = {
            "name": "frontend",
            "source": "local_path",
            "local_path": "/models/tokenizer",
        }
        if operation == "update":
            fields["env"] = env
        incoming = ModelUpdate.model_validate(fields)
    with pytest.raises(BadRequestException) as exc:
        await validate_model_in(MagicMock(), incoming, stored=stored)
    assert exc.value.status_code == 400
    assert key in exc.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "declarations",
    [
        {},
        {"GPUSTACK_MODEL_RAM_CLAIM": "67108864"},
        {"GPUSTACK_MODEL_CPU_CLAIM": "0.25"},
        {"GPUSTACK_MODEL_CPU_CLAIM": "1.5", "GPUSTACK_MODEL_RAM_CLAIM": "4294967296"},
    ],
)
async def test_optional_resource_limits_are_valid_on_create_and_update(declarations):
    incoming = deployment(env={"GPUSTACK_NON_MODEL_WORKLOAD": "true", **declarations})
    await validate_model_in(MagicMock(), incoming)
    stored = Model(**incoming.model_dump())
    update = ModelUpdate.model_validate(
        {"name": "frontend", "source": "local_path", "local_path": "/models/tokenizer"}
    )
    await validate_model_in(MagicMock(), update, stored=stored)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.parametrize(
    "fields,message",
    [
        ({"gpu_selector": GPUSelector(gpu_ids=["missing-worker:cuda:0"])}, "gpu_ids"),
        (
            {"gpu_type_selector": GPUTypeSelector(type="test-slice")},
            "gpu_type_selector",
        ),
        ({"backend": "vLLM"}, "custom backend"),
        ({"roles": [RoleSpec(name="router")]}, "standalone"),
        ({"disaggregation": DisaggregationSpec(mode="vllm-nixl")}, "standalone"),
        *[
            (
                {"gpu_selector": GPUSelector(gpus_per_replica=count)},
                "gpu_selector.gpus_per_replica",
            )
            for count in (0, -1, 2)
        ],
        *[
            (
                {
                    "env": {
                        "GPUSTACK_NON_MODEL_WORKLOAD": "true",
                        "GPUSTACK_MODEL_VRAM_CLAIM": value,
                    }
                },
                "GPUSTACK_MODEL_VRAM_CLAIM",
            )
            for value in ("0", "1048576", "bad", "")
        ],
        (
            {"distributed_inference_across_workers": True},
            "distributed_inference_across_workers",
        ),
    ],
)
async def test_conflicts_are_rejected_at_admission(operation, fields, message):
    stored = None
    incoming = deployment(**fields)
    if operation == "update":
        stored = Model(**deployment().model_dump())
        incoming = ModelUpdate.model_validate(
            {
                "name": "frontend",
                "source": "local_path",
                "local_path": "/models/tokenizer",
                "backend": "custom-frontend",
                **fields,
            }
        )
    with pytest.raises(BadRequestException) as exc:
        await validate_model_in(MagicMock(), incoming, stored=stored)
    assert exc.value.status_code == 400
    assert message in exc.value.message


def test_role_local_flag_cannot_enter_group_resource_policy():
    with pytest.raises(ValueError, match="standalone"):
        validate_non_model_workload(
            deployment(
                env={},
                roles=[
                    RoleSpec(name="decode", env={"GPUSTACK_NON_MODEL_WORKLOAD": "true"})
                ],
            )
        )


@pytest.mark.parametrize("enabled", [None, "false"])
def test_absent_or_disabled_flag_does_not_restrict_existing_gpu_or_pd_config(enabled):
    env = {} if enabled is None else {"GPUSTACK_NON_MODEL_WORKLOAD": enabled}
    env.update(
        {
            "GPUSTACK_MODEL_RAM_CLAIM": "0",
            "GPUSTACK_MODEL_CPU_CLAIM": "bad",
            "GPUSTACK_MODEL_VRAM_CLAIM": "1048576",
        }
    )
    validate_non_model_workload(
        deployment(
            backend="vLLM",
            env=env,
            roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
            gpu_selector=GPUSelector(gpu_ids=["worker:cuda:0"], gpus_per_replica=1),
            distributed_inference_across_workers=True,
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["gpu_selector", "gpu_type_selector"])
@pytest.mark.parametrize("update_flag", [False, True])
async def test_sparse_update_checks_saved_settings(field, update_flag):
    selector = (
        GPUSelector(gpu_ids=["worker:cuda:0"])
        if field == "gpu_selector"
        else GPUTypeSelector(type="test-slice")
    )
    base = deployment(
        env={} if update_flag else {"GPUSTACK_NON_MODEL_WORKLOAD": "true"}
    )
    stored = Model(**base.model_dump())
    if update_flag:
        setattr(stored, field, selector)
        update = {"env": {"GPUSTACK_NON_MODEL_WORKLOAD": "true"}}
    else:
        update = {field: selector}
    sparse = ModelUpdate.model_validate(
        {
            "name": "frontend",
            "source": "local_path",
            "local_path": "/models/tokenizer",
            **update,
        }
    )
    with pytest.raises(BadRequestException) as exc:
        await validate_model_in(MagicMock(), sparse, stored=stored)
    assert "not supported" in exc.value.message


@pytest.mark.asyncio
async def test_sparse_update_can_clear_a_conflicting_selector():
    stored = Model(**deployment().model_dump())
    stored.gpu_type_selector = GPUTypeSelector(type="test-slice")
    update = ModelUpdate.model_validate(
        {
            "name": "frontend",
            "source": "local_path",
            "local_path": "/models/tokenizer",
            "backend": "custom-frontend",
            "gpu_type_selector": None,
        }
    )
    await validate_model_in(MagicMock(), update, stored=stored)


@pytest.mark.asyncio
@pytest.mark.parametrize("selector", [None, GPUSelector(), GPUSelector(gpu_ids=[])])
async def test_empty_gpu_settings_are_valid(selector):
    await validate_model_in(
        MagicMock(),
        deployment(gpu_selector=selector, distributed_inference_across_workers=False),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields,cleared,message",
    [
        (
            {"gpu_selector": GPUSelector(gpus_per_replica=2)},
            {"gpu_selector": None},
            "gpus_per_replica",
        ),
        (
            {
                "env": {
                    "GPUSTACK_NON_MODEL_WORKLOAD": "true",
                    "GPUSTACK_MODEL_VRAM_CLAIM": "0",
                }
            },
            {"env": {"GPUSTACK_NON_MODEL_WORKLOAD": "true"}},
            "GPUSTACK_MODEL_VRAM_CLAIM",
        ),
    ],
)
async def test_sparse_update_checks_and_can_clear_saved_gpu_declarations(
    fields, cleared, message
):
    stored = Model.model_validate(deployment(**fields).model_dump())
    update = {
        "name": "frontend",
        "source": "local_path",
        "local_path": "/models/tokenizer",
        "backend": "custom-frontend",
    }
    with pytest.raises(BadRequestException) as exc:
        await validate_model_in(
            MagicMock(), ModelUpdate.model_validate(update), stored=stored
        )
    assert message in exc.value.message
    await validate_model_in(
        MagicMock(), ModelUpdate.model_validate({**update, **cleared}), stored=stored
    )


@pytest.mark.asyncio
async def test_update_can_explicitly_disable_distributed_inference():
    stored = Model(**deployment(distributed_inference_across_workers=True).model_dump())
    update = ModelUpdate.model_validate(
        {
            "name": "frontend",
            "source": "local_path",
            "local_path": "/models/tokenizer",
            "backend": "custom-frontend",
            "distributed_inference_across_workers": False,
        }
    )
    await validate_model_in(MagicMock(), update, stored=stored)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [None, "custom-frontend"])
@pytest.mark.parametrize("stored_distributed", [False, True])
async def test_sparse_update_preserves_saved_distributed_inference(
    backend, stored_distributed
):
    stored = Model(
        **deployment(
            distributed_inference_across_workers=stored_distributed
        ).model_dump()
    )
    fields = {
        "name": "frontend",
        "source": "local_path",
        "local_path": "/models/tokenizer",
    }
    if backend is not None:
        fields["backend"] = backend
    update = ModelUpdate.model_validate(fields)
    assert "distributed_inference_across_workers" not in update.model_fields_set
    if stored_distributed:
        with pytest.raises(BadRequestException) as exc:
            await validate_model_in(MagicMock(), update, stored=stored)
        assert "distributed_inference_across_workers" in exc.value.message
    else:
        await validate_model_in(MagicMock(), update, stored=stored)
    assert "distributed_inference_across_workers" not in update.model_dump(
        exclude_unset=True
    )
