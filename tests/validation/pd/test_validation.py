"""Every PD deployment passes through the same configuration validation gate."""

import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.models import (
    BackendEnum,
    DisaggregationSpec,
    Model,
    ModelCreate,
    ModelUpdate,
    PDModeEnum,
    RoleSpec,
    SourceEnum,
    GatherSpec,
)
from gpustack.schemas.clusters import Cluster, GatherStrategyEnum


@pytest.mark.asyncio
@pytest.mark.parametrize("sparse_update", [False, True])
async def test_pairing_metadata_uses_prefill_backend_and_overrides(
    monkeypatch, sparse_update
):
    from gpustack.scheduler import calculator
    from gpustack.validation.pd import runtime

    model = ModelCreate(
        name="pairing",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/pd",
        backend="Custom",
        worker_selector={"zone": "deployment"},
        roles=[
            RoleSpec(
                name="prefill",
                backend="vendor-vllm",
                worker_selector={"zone": "prefill"},
            ),
            RoleSpec(name="decode", backend=BackendEnum.VLLM),
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
    )
    spec, stored = model, None
    if sparse_update:
        stored = Model.model_validate(model.model_dump())
        spec = ModelUpdate(
            name=model.name, source=model.source, local_path=model.local_path
        )
    monkeypatch.setattr(
        runtime, "environment_pairing_needs_config", lambda *a, **kw: True
    )
    fetch = AsyncMock(return_value={"architectures": ["LlamaForCausalLM"]})
    monkeypatch.setattr(calculator, "get_pretrained_config_with_workers", fetch)

    result = await runtime.resolve_pairing_model_config(
        spec, stored=stored, backend_families={"vendor-vllm": BackendEnum.VLLM}
    )

    assert result == fetch.return_value
    fetch.assert_awaited_once()
    (projected,) = fetch.await_args.args
    assert projected.backend == "vendor-vllm"
    assert projected.worker_selector == {"zone": "prefill"}
    assert fetch.await_args.kwargs["backend_family"] == BackendEnum.VLLM


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "roles,mode,policy,message",
    [
        ([RoleSpec(name="decode")], PDModeEnum.VLLM_NIXL, "fail", "prefill role"),
        (
            [
                RoleSpec(name="prefill", backend_parameters=["--max-model-len=8192"]),
                RoleSpec(name="decode", backend_parameters=["--max-model-len=4096"]),
            ],
            PDModeEnum.VLLM_NIXL,
            "fail",
            "context lengths",
        ),
        (
            [
                RoleSpec(name="prefill", env={"VLLM_SSM_CONV_STATE_LAYOUT": "SD"}),
                RoleSpec(name="decode", env={"VLLM_SSM_CONV_STATE_LAYOUT": "DS"}),
            ],
            PDModeEnum.VLLM_NIXL,
            "fail",
            "VLLM_SSM_CONV_STATE_LAYOUT",
        ),
        (
            [RoleSpec(name="prefill"), RoleSpec(name="decode")],
            PDModeEnum.VLLM_ASCEND_MOONCAKE,
            "recompute",
            "kv_load_failure_policy",
        ),
    ],
)
async def test_unified_entry_rejects_incompatible_pd_configuration(
    monkeypatch, roles, mode, policy, message
):
    from gpustack.scheduler import calculator
    from gpustack.validation.pd import validate_pd_config

    monkeypatch.setattr(
        calculator,
        "get_pretrained_config_with_workers",
        AsyncMock(return_value={"layer_types": ["linear_attention", "full_attention"]}),
    )
    model = ModelCreate(
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="vLLM",
        backend_version="0.29.0",
        backend_parameters=["--tensor-parallel-size=1", "--max-model-len=4096"],
        roles=roles,
        disaggregation=DisaggregationSpec(mode=mode, kv_load_failure_policy=policy),
    )

    with pytest.raises(BadRequestException) as error:
        await validate_pd_config(None, model)
    assert error.value.status_code == 400
    assert message in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", list(PDModeEnum))
async def test_pd_admission_skips_compatibility_for_all_modes(monkeypatch, mode):
    from gpustack.validation.pd import runtime, validate_pd_config

    resolve_config = AsyncMock()
    probe_vendors = AsyncMock(return_value={"amd"})
    monkeypatch.setattr(runtime, "resolve_pairing_model_config", resolve_config)
    monkeypatch.setattr(runtime, "cluster_vendors", probe_vendors)
    if mode in (PDModeEnum.SGLANG_MOONCAKE, PDModeEnum.SGLANG_NIXL):
        backend = BackendEnum.SGLANG
    elif mode == PDModeEnum.DYNAMO_NIXL:
        backend = BackendEnum.DYNAMO
    else:
        backend = BackendEnum.VLLM
    env = {"GPUSTACK_SKIP_MODEL_EVALUATION": "1"}
    decode_env = {"GPUSTACK_SKIP_MODEL_EVALUATION": "0"}
    if mode == PDModeEnum.DYNAMO_NIXL:
        env["ETCD_ENDPOINTS"] = "http://etcd:2379"
        decode_env["ETCD_ENDPOINTS"] = "http://etcd:2379"
    model = ModelCreate(
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend=backend,
        env=env,
        roles=[
            RoleSpec(name="prefill", backend_parameters=["--max-model-len=8192"]),
            RoleSpec(
                name="decode",
                backend_parameters=["--max-model-len=4096"],
                env=decode_env,
            ),
        ],
        disaggregation=DisaggregationSpec(mode=mode),
    )

    await validate_pd_config(None, model, cluster_id=1)

    resolve_config.assert_not_awaited()
    probe_vendors.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "env_fields,skips",
    [
        ({}, True),
        ({"env": None}, False),
        ({"env": {}}, False),
        ({"env": {"GPUSTACK_SKIP_MODEL_EVALUATION": ""}}, False),
        ({"env": {"GPUSTACK_SKIP_MODEL_EVALUATION": "0"}}, True),
        ({"env": {"GPUSTACK_SKIP_MODEL_EVALUATION": "false"}}, True),
    ],
)
async def test_pd_admission_reads_effective_deployment_env_on_update(env_fields, skips):
    from gpustack.validation.pd import validate_pd_config

    source = dict(
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
    )
    stored = Model(
        id=1,
        **source,
        backend="vLLM",
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"},
        roles=[
            RoleSpec(
                name="prefill",
                backend_parameters=["--max-model-len=8192"],
                env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"},
            ),
            RoleSpec(name="decode", backend_parameters=["--max-model-len=4096"]),
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
    )
    update = ModelUpdate(**source, **env_fields)

    if skips:
        await validate_pd_config(None, update, stored=stored)
    else:
        with pytest.raises(BadRequestException) as error:
            await validate_pd_config(None, update, stored=stored)
        assert "context lengths" in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "roles,mode,gather,message",
    [
        (
            [RoleSpec(name="decode")],
            PDModeEnum.VLLM_NIXL,
            None,
            "prefill role",
        ),
        (
            [
                RoleSpec(
                    name="prefill", backend_parameters=["--kv-transfer-config=[]"]
                ),
                RoleSpec(name="decode"),
            ],
            PDModeEnum.VLLM_NIXL,
            None,
            "must be a JSON object",
        ),
        (
            [RoleSpec(name=role) for role in ("prefill", "decode", "router")],
            PDModeEnum.CUSTOM,
            None,
            "Router requires a command",
        ),
        (
            [RoleSpec(name="prefill"), RoleSpec(name="decode")],
            PDModeEnum.VLLM_NIXL,
            GatherSpec(strategy=GatherStrategyEnum.MUST_GATHER, layer="missing-layer"),
            "not a layer of this cluster",
        ),
    ],
)
async def test_pd_admission_preserves_platform_checks_when_evaluation_is_skipped(
    monkeypatch, roles, mode, gather, message
):
    from gpustack.validation.pd import runtime, validate_pd_config

    monkeypatch.setattr(runtime, "cluster_vendors", AsyncMock(return_value={"nvidia"}))
    monkeypatch.setattr(
        Cluster, "one_by_id", AsyncMock(return_value=SimpleNamespace(topology=None))
    )
    model = ModelCreate(
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="vLLM",
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"},
        roles=roles,
        disaggregation=DisaggregationSpec(mode=mode),
        gather=gather,
    )

    with pytest.raises(BadRequestException) as error:
        await validate_pd_config(None, model, cluster_id=1)
    assert message in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("reset_backend", [False, True])
async def test_runtime_backend_reset_uses_default_instead_of_stored_backend(
    monkeypatch, reset_backend
):
    from gpustack.schemas.models import Model, ModelUpdate
    from gpustack.validation.pd import runtime

    monkeypatch.setattr(runtime, "cluster_vendors", AsyncMock(return_value={"nvidia"}))
    stored = Model(
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="SGLang",
        disaggregation=DisaggregationSpec(mode=PDModeEnum.SGLANG_NIXL),
    )
    update = ModelUpdate(
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        **({"backend": None} if reset_backend else {}),
    )
    if reset_backend:
        with pytest.raises(BadRequestException) as error:
            await runtime.validate_pd_mode_runtime(
                None, update, stored=stored, cluster_id=1
            )
        assert "selected engine is vLLM" in error.value.message
    else:
        await runtime.validate_pd_mode_runtime(
            None, update, stored=stored, cluster_id=1
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_backend", ["vLLM", "Custom", "vendor-vllm"])
@pytest.mark.parametrize("vendor", ["nvidia", "amd"])
async def test_runtime_mode_uses_effective_engine_roles_not_unused_parent(
    monkeypatch, engine_backend, vendor
):
    from gpustack.validation.pd import runtime

    monkeypatch.setattr(runtime, "cluster_vendors", AsyncMock(return_value={vendor}))
    model = ModelCreate(
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="SGLang",
        roles=[
            RoleSpec(
                name=name,
                backend=engine_backend,
                image_name="custom:image" if engine_backend == "Custom" else None,
                run_command="serve" if engine_backend == "Custom" else None,
            )
            for name in ("prefill", "decode")
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
    )
    backend_families = {"vendor-vllm": BackendEnum.VLLM}
    if vendor == "nvidia":
        await runtime.validate_pd_mode_runtime(
            None, model, cluster_id=1, backend_families=backend_families
        )
    else:
        with pytest.raises(BadRequestException) as error:
            await runtime.validate_pd_mode_runtime(
                None, model, cluster_id=1, backend_families=backend_families
            )
        assert "Requires nvidia" in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vendors,gather,message",
    [
        ({"ascend"}, None, "cannot run here"),
        (
            {"nvidia"},
            GatherSpec(strategy=GatherStrategyEnum.MUST_GATHER, layer="missing-layer"),
            "not a layer of this cluster",
        ),
    ],
)
async def test_unified_entry_enforces_cluster_constraints(
    monkeypatch, vendors, gather, message
):
    from gpustack.validation.pd import validate_pd_config, runtime

    monkeypatch.setattr(runtime, "cluster_vendors", AsyncMock(return_value=vendors))
    monkeypatch.setattr(
        Cluster,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(topology=None)),
    )
    model = ModelCreate(
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="vLLM",
        backend_version="0.29.0",
        backend_parameters=["--tensor-parallel-size=1", "--max-model-len=4096"],
        roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
        gather=gather,
    )
    with pytest.raises(BadRequestException) as error:
        await validate_pd_config(None, model, cluster_id=1)
    assert error.value.status_code == 400
    assert message in error.value.message


@pytest.mark.parametrize(
    'mode,lb,allowed,message',
    [
        ('vllm-mooncake', 'external', True, ''),
        ('vllm-nixl', 'multi-port-external', True, ''),
        ('vllm-mooncake', 'multi-port-external', False, 'bootstrap'),
        ('vllm-ascend-mooncake', 'multi-port-external', False, 'Ascend'),
        ('custom', 'multi-port-external', False, 'not supported'),
    ],
)
def test_managed_pd_lb_admission_is_specific_to_the_transport(
    mode, lb, allowed, message
):
    from gpustack.validation.pd.roles import validate_external_pd_membership

    parameters = [f'--data-parallel-{lb}-lb', '--dp=4', '--dpl=2']
    if allowed:
        validate_external_pd_membership(mode, 'vLLM', parameters)
    else:
        with pytest.raises(BadRequestException) as error:
            validate_external_pd_membership(mode, 'vLLM', parameters)
        assert message in error.value.message
        if mode == 'vllm-mooncake':
            assert '51531' in error.value.message


@pytest.mark.parametrize(
    'changes',
    [
        dict(description='updated'),
        dict(backend_parameters=['--data-parallel-external-lb', '--dp=4', '--tp=1']),
    ],
)
def test_static_external_mooncake_pd_accepts_new_and_updated_deployments(changes):
    from gpustack.schemas.models import Model, ModelUpdate
    from gpustack.validation.pd.roles import validate_roles

    values = dict(
        name='pd',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/model',
        backend='vLLM',
        backend_parameters=['--data-parallel-external-lb', '--dp=2', '--tp=1'],
        roles=[RoleSpec(name=n, replicas=1) for n in ['prefill', 'decode', 'router']],
        disaggregation=DisaggregationSpec(mode='vllm-mooncake'),
    )
    validate_roles(ModelCreate(**values))
    validate_roles(
        ModelUpdate(
            name='pd',
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id='org/model',
            **changes,
        ),
        stored=Model(id=1, **values),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('role_name', [None, 'prefill', 'decode'])
@pytest.mark.parametrize(
    'other', ['--data-parallel-multi-port-external-lb', '--data-parallel-hybrid-lb']
)
async def test_pd_conflicting_lb_flags_are_bad_requests(role_name, other):
    from gpustack.routes.models import validate_model_in

    parameters = ['--data-parallel-external-lb', other]
    model = ModelCreate(
        name='pd',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/model',
        backend='vLLM',
        backend_parameters=parameters if role_name is None else [],
        roles=[
            RoleSpec(
                name=name,
                backend_parameters=parameters if name == role_name else None,
            )
            for name in ['prefill', 'decode', 'router']
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
    )
    with pytest.raises(BadRequestException) as error:
        await validate_model_in(None, model)
    assert error.value.status_code == 400
    assert 'load balancing' in error.value.message


def test_non_vllm_pd_does_not_validate_vllm_lb_flags():
    from gpustack.validation.pd.roles import validate_external_pd_membership

    validate_external_pd_membership(
        'custom', 'SGLang', ['--data-parallel-multi-port-external-lb']
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'vendors,vendor,eligible',
    [
        ({'nvidia'}, None, True),
        ({'amd'}, None, False),
        ({'nvidia', 'amd'}, 'nvidia', True),
        ({'nvidia', 'amd'}, 'amd', False),
    ],
)
async def test_custom_images_validate_the_recipe_without_assuming_an_engine(
    monkeypatch, vendors, vendor, eligible
):
    from unittest.mock import Mock
    from gpustack.server.pd import mode_resolver as pd_mode_resolver
    from gpustack.validation.pd import runtime

    mode = runtime.get_pd_mode('vllm-nixl').model_copy(deep=True)
    mode.backends = ['vLLM', 'SGLang']
    monkeypatch.setattr(runtime, 'get_pd_mode', lambda _: mode)
    monkeypatch.setattr(pd_mode_resolver, 'get_pd_modes', lambda: [mode])
    monkeypatch.setattr(runtime, 'cluster_vendors', AsyncMock(return_value=vendors))
    resolve = Mock(wraps=pd_mode_resolver.resolve_pd_mode)
    monkeypatch.setattr(runtime, 'resolve_pd_mode', resolve)
    model = ModelCreate(
        name='pd',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/model',
        backend='SGLang',
        roles=[
            RoleSpec(
                name=name,
                backend='Custom',
                image_name='custom:engine',
                run_command='serve',
            )
            for name in ('prefill', 'decode')
        ],
        disaggregation=DisaggregationSpec(mode='vllm-nixl', vendor=vendor),
    )
    if eligible:
        await runtime.validate_pd_mode_runtime(None, model, cluster_id=1)
    else:
        with pytest.raises(BadRequestException) as exc:
            await runtime.validate_pd_mode_runtime(None, model, cluster_id=1)
        assert 'Requires nvidia' in exc.value.message
    resolve.assert_called_once_with(None, vendors, vendor=vendor)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "disaggregation,role_settings",
    [
        ({"topology": "epd"}, {}),
        ({"features": ["kv_event_routing"]}, {}),
        ({}, {"default_suppressions": {"backend_parameters": ["--flag"]}}),
        ({}, {"default_suppressions": {"env": ["OPTIONAL_ENV"]}}),
        (
            {},
            {
                "name": "router",
                "backend": "vLLM Router",
                "image_name": "vllm/vllm-router:v0.1.17",
            },
        ),
    ],
)
async def test_versioned_only_options_require_bound_execution(
    disaggregation, role_settings
):
    from gpustack.validation.pd import validate_pd_config

    model = ModelCreate(
        name="pd",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/example",
        backend=BackendEnum.VLLM,
        roles=[
            RoleSpec(**{"name": "prefill", **role_settings}),
            RoleSpec(name="decode"),
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL, **disaggregation),
    )
    with pytest.raises(BadRequestException) as error:
        await validate_pd_config(None, model)
    assert "requires a versioned execution plan" in error.value.message


@pytest.mark.asyncio
async def test_read_only_validation_does_not_require_a_plan_commit():
    from gpustack.validation.pd import validate_pd_config

    model = ModelCreate(
        name="pd",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/example",
        backend=BackendEnum.VLLM,
        roles=[RoleSpec(name=name) for name in ("prefill", "decode", "router")],
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "true"},
        disaggregation=DisaggregationSpec(
            mode=PDModeEnum.VLLM_NIXL, features=["kv_event_routing"]
        ),
    )
    await validate_pd_config(None, model, for_evaluation=True)
    with pytest.raises(BadRequestException) as error:
        await validate_pd_config(None, model)
    assert "requires a versioned execution plan" in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "router_role, changed_router_role",
    [
        (
            RoleSpec(name="router", backend="sgl-router"),
            RoleSpec(name="router", backend="sgl-router", backend_version="0.2.0"),
        ),
        (
            RoleSpec(
                name="router",
                backend="vLLM Router",
                image_name="vllm/vllm-router:v0.1.17",
            ),
            RoleSpec(
                name="router",
                backend="vLLM Router",
                image_name="vllm/vllm-router:v0.1.18",
            ),
        ),
        (
            RoleSpec(name="router", backend="MindIE-Motor"),
            RoleSpec(name="router", backend="MindIE-Motor", backend_version="3.3.0"),
        ),
    ],
)
async def test_legacy_update_preserves_unchanged_stored_router_selection(
    router_role, changed_router_role
):
    from gpustack.validation.pd import _validate_legacy_pd_options

    stored = ModelCreate(
        name="pd",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/example",
        backend=BackendEnum.VLLM,
        replicas=1,
        roles=[RoleSpec(name="prefill"), RoleSpec(name="decode"), router_role],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
    )
    unchanged_update = stored.model_copy(deep=True, update={"replicas": 2})
    _validate_legacy_pd_options(unchanged_update, stored=stored)

    changed_update = stored.model_copy(
        deep=True,
        update={
            "roles": [
                RoleSpec(name="prefill"),
                RoleSpec(name="decode"),
                changed_router_role,
            ]
        },
    )
    with pytest.raises(BadRequestException) as error:
        _validate_legacy_pd_options(changed_update, stored=stored)
    assert "requires a versioned execution plan" in error.value.message
