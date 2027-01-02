import json
from importlib.resources import files
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.models import (
    DisaggregationSpec,
    ModelSpecBase,
    RoleDefaultSuppressions,
)
from gpustack.server.pd.mode_catalog import parse_pd_mode_catalog
from tests.pd_role_catalog import use_test_role_catalog  # noqa: F401

pytestmark = pytest.mark.usefixtures('use_test_role_catalog')


@pytest.mark.asyncio
async def test_pd_backend_lookup_batches_shared_and_owned_rows(monkeypatch):
    from gpustack.server.pd.mode_resolver import _visible_pd_backends

    shared = InferenceBackend(backend_name="engine", default_run_command="shared")
    owned = InferenceBackend(
        backend_name="engine", owner_principal_id=7, default_run_command="owned"
    )
    foreign = InferenceBackend(backend_name="hidden", owner_principal_id=8)
    read = AsyncMock(return_value=[shared, owned, foreign])
    monkeypatch.setattr(InferenceBackend, "all_by_fields", read)

    result = await _visible_pd_backends(object(), 7, {"engine", "hidden"})

    assert list(result) == ["engine"]
    assert result["engine"].default_run_command == "owned"
    read.assert_awaited_once()


def deployment(**router):
    return ModelSpecBase(
        name='model',
        source='local_path',
        local_path='/model',
        backend='vLLM',
        image_name='example/engine:latest',
        disaggregation={'mode': 'vllm-nixl', 'topology': 'pd'},
        roles=[{'name': 'prefill'}, {'name': 'decode'}, {'name': 'router', **router}],
    )


def test_router_worker_placement_ignores_engine_gpu_pins():
    from gpustack.schemas.models import GPUSelector
    from gpustack.server.pd.mode_resolver import _workers_for_role

    draft = deployment(worker_selector={"pool": "router"})
    draft.gpu_selector = GPUSelector(gpu_ids=["engine-node:cuda:0"])
    [prefill, _, router] = draft.roles
    engine = SimpleNamespace(name="engine-node", labels={"pool": "engine"})
    cpu = SimpleNamespace(name="cpu-node", labels={"pool": "router"})
    other = SimpleNamespace(name="other-node", labels={})

    assert _workers_for_role(draft, router, [engine, cpu, other]) == [cpu]
    prefill.worker_selector = {"pool": "engine"}
    assert _workers_for_role(draft, prefill, [engine, cpu, other]) == [engine]


def test_explicit_unknown_version_never_selects_auto():
    backend = InferenceBackend(
        backend_name='test-custom',
        default_version='new',
        version_configs=VersionConfigDict(root={'new': {'image_name': 'example:new'}}),
    )
    assert backend.resolve_target_version() == 'new'
    with pytest.raises(KeyError, match='missing'):
        backend.get_version_config('missing')


def test_vllm_plan_keeps_entrypoint_with_role_command():
    from gpustack.server.pd.role_resolution import resolve_engine_role
    from gpustack.utils.context_length import vllm_launch_arguments
    from gpustack.utils.vllm_topology import parse_user_parallelism

    draft = deployment()
    draft.image_name = None
    draft.backend_version = '0.31.0'
    role = draft.roles[0]
    role.run_command = '--tp=2 --data_parallel_size={{DP}}'
    role.backend_parameters = ['--tp=1']
    role.env = {'DP': '3'}
    backend = InferenceBackend(
        backend_name='vLLM',
        version_configs=VersionConfigDict(
            root={
                '0.31.0': {
                    'image_name': 'example/engine:0.31.0',
                    'entrypoint': 'vllm serve --pipeline_parallel_size=4 --tp=6',
                    'run_command': '--dp=8',
                }
            }
        ),
    )
    raw = yaml.safe_load(files('gpustack.assets').joinpath('pd-modes.yaml').read_text())
    recipe = parse_pd_mode_catalog(raw).recipes['vllm-nixl'][0]
    resolved, _ = resolve_engine_role(draft, role, recipe, backend, {})

    assert resolved.run_command == role.run_command
    assert resolved.entrypoint == [
        'vllm',
        'serve',
        '--pipeline_parallel_size=4',
        '--tp=6',
    ]
    argv = vllm_launch_arguments(
        resolved.backend_parameters,
        resolved.entrypoint,
        resolved.run_command,
        resolved.env,
        tokenized=True,
    )
    parallelism = parse_user_parallelism(argv, last_wins=True, tokenized=True)
    assert (parallelism.tp, parallelism.pp, parallelism.dp) == (1, 4, 3)


@pytest.mark.parametrize(
    "options,parameters,error",
    [
        ("--dpe", [], "load balancing mode in backend_parameters"),
        ("--dph", [], "load balancing mode in backend_parameters"),
        ("--dpm", [], "load balancing mode in backend_parameters"),
        (
            "--tp=2",
            ["--dpe", "--dp=2"],
            "cannot use --tensor-parallel-size from the entrypoint or run command",
        ),
        ("--tp=2", ["--dpe", "--tp=1", "--dp=2"], None),
    ],
)
@pytest.mark.parametrize("source", ["entrypoint", "run_command"])
def test_vllm_pd_resolution_validates_managed_launch(
    options, parameters, error, source
):
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    draft = deployment()
    draft.image_name = None
    draft.backend_version = "0.31.0"
    draft.roles[0].backend_parameters = parameters
    definition = InferenceBackend(
        backend_name="vLLM",
        version_configs=VersionConfigDict(
            root={
                "0.31.0": {
                    "image_name": "example/engine:0.31.0",
                    source: (
                        f"vllm serve {options}" if source == "entrypoint" else options
                    ),
                }
            }
        ),
    )
    resolution = resolve_pd_deployment(draft, {"nvidia"}, {"vLLM": definition}, {})
    if error is None:
        assert resolution.plan is not None, resolution.reasons
        return
    assert not resolution_can_commit(resolution)
    assert any(
        reason.role == "prefill" and error in reason.message
        for candidate in resolution.candidates
        for reason in candidate.reasons
    ), resolution


def test_epd_encoder_default_preserves_tensor_parallelism_from_entrypoint():
    from gpustack.schemas.models import RoleSpec
    from gpustack.schemas.pd_mode_resolution import PDResolvedRole
    from gpustack.server.pd.mode_resolver import _default_encoder_parallelism

    resolved = PDResolvedRole(
        command_source='image_entrypoint',
        entrypoint=['vllm', 'serve', '--tensor_parallel_size=2'],
    )

    _default_encoder_parallelism(deployment(), RoleSpec(name='encoder'), resolved)

    assert resolved.backend_parameters == []


def test_catalog_has_published_pd_recipes_and_preserves_flat_modes():
    raw = yaml.safe_load(files('gpustack.assets').joinpath('pd-modes.yaml').read_text())
    catalog = parse_pd_mode_catalog(raw)
    nixl = catalog.mode('vllm-nixl')
    recipe = catalog.recipes['vllm-nixl'][0]
    assert (recipe.topology, recipe.router) == ('pd', 'vLLM Router')
    assert recipe.status == 'active'
    assert recipe.mode_spec.router == nixl.router
    assert 'recipes' not in nixl.model_dump()


_ASCEND_030_MANIFEST = (
    'sha256:10731d1957583e22312f0f18d9d6a6a9192f3d8adc1ccc6be518a510cc2b3811'
)


def _ascend_030_runner(manifest):
    return SimpleNamespace(
        backend='cann',
        backend_variant='910b',
        service_version='0.30.0',
        docker_image='docker.io/gpustack/runner:cann9.2-910b-vllm0.30.0',
        platform='linux/arm64',
        image_manifest_digest=manifest,
        dependencies={'mooncake-transfer-engine': '0.3.11.post1'},
        bundles=[
            {
                'name': 'vllm-router',
                'version': '0.1.17',
                'entrypoint': '/usr/local/python3.12.16/bin/vllm-router',
                'args': [],
                'launch_mode': 'python_launcher',
                'cli_flags': ['--enable-igw'],
            }
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source_type,parameters,connector,edit_decode",
    [
        ("qwen3", [], "MooncakeConnectorV1", False),
        ("qwen3", [], "MooncakeConnectorV1", True),
        ("deepseek_v4", [], "MooncakeHybridConnector", False),
        (
            "qwen3",
            ['--hf-overrides={"layer_types":["full_attention","linear_attention"]}'],
            "MooncakeHybridConnector",
            False,
        ),
        (None, [], "MooncakeHybridConnector", False),
    ],
)
async def test_ascend_motor_preview_freezes_the_model_connector(
    monkeypatch, source_type, parameters, connector, edit_decode
):
    from unittest.mock import AsyncMock

    from gpustack.scheduler import scheduler
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan
    from gpustack.server.pd import mode_resolver as pd_mode_resolver
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from tests.pd_role_catalog import role_catalog

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.meta = {"pd_connector_variant": "hybrid"}
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd"
    )
    draft.roles[0].worker_selector = {"pool": "prefill"}
    draft.roles[0].backend_parameters = parameters
    override = [
        '--kv-transfer-config',
        '{"kv_connector":"{{pd_connector}}","kv_connector_extra_config":{"custom_timeout":45}}',
    ]
    if edit_decode:
        draft.roles[1].backend_parameters = override
        draft.roles[0].default_suppressions = RoleDefaultSuppressions(
            backend_parameters=['--kv-transfer-config']
        )
    workers = [
        SimpleNamespace(
            name=f"{pool}-worker",
            worker_version=pd_mode_resolver.__version__,
            labels={"pool": pool},
            status=SimpleNamespace(
                gpu_devices=[SimpleNamespace(vendor="Ascend")],
                kernel=SimpleNamespace(name="Linux", architecture="aarch64"),
                pd_execution_versions=[1],
            ),
        )
        for pool in ("prefill", "decode")
    ]
    monkeypatch.setattr(
        pd_mode_resolver.Worker, "all_by_fields", AsyncMock(return_value=workers)
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        "all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        pd_mode_resolver, "_visible_pd_backends", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        pd_mode_resolver, 'active_role_images', AsyncMock(return_value=role_catalog())
    )
    monkeypatch.setattr(
        pd_mode_resolver,
        "_worker_runners",
        lambda *args: {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    loader = AsyncMock(
        return_value=SimpleNamespace(model_type=source_type),
        side_effect=(
            ValueError("model config unavailable") if source_type is None else None
        ),
    )
    monkeypatch.setattr(scheduler, "get_pretrained_config_with_workers", loader)

    result = await pd_mode_resolver.load_pd_deployment_resolution(
        None, draft, owner_principal_id=12, cluster_id=1
    )

    assert result.status == "satisfied", result.reasons
    plan = PDDeploymentPlan.model_validate_json(result.plan.model_dump_json())
    assert plan.router == "MindIE-Motor"
    for role in ("prefill", "decode"):
        assert plan.mode_spec.role(role).connector["kv_connector"] == connector
        assert (
            get_pd_mode(plan.mode).role(role).connector["kv_connector"]
            == "{{pd_connector}}"
        )
    if edit_decode:
        assert plan.roles['decode'].backend_parameters == override
        assert plan.roles['decode'].parameter_sources['--kv-transfer-config'] == 'role'
        assert '--kv-transfer-config' not in plan.roles['prefill'].parameter_sources
    loader.assert_awaited_once()
    model = loader.await_args.args[0]
    assert model.local_path == "/model"
    assert model.owner_principal_id == 12
    assert model.worker_selector == {"pool": "prefill"}
    assert loader.await_args.kwargs["workers"] == [workers[0]]
    assert draft.meta == {"pd_connector_variant": "hybrid"}


def test_ascend_vllm_router_uses_single_active_recipe():
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    draft = deployment()
    draft.image_name = None
    draft.backend_version = '0.30.0'
    draft.disaggregation = DisaggregationSpec(
        mode='vllm-ascend-mooncake', topology='pd'
    )
    measured = _ascend_030_runner(_ASCEND_030_MANIFEST)
    runners = {'prefill': [measured], 'decode': [measured]}

    automatic = resolve_pd_deployment(draft, {'ascend'}, {}, runners)
    assert automatic.status == 'satisfied', automatic.reasons
    assert automatic.plan.router == 'vLLM Router'
    assert (
        automatic.plan.mode_spec.connector_variants['hybrid']
        == 'MooncakeHybridConnector'
    )
    assert [
        candidate.router
        for candidate in automatic.candidates
        if candidate.router == 'vLLM Router'
    ] == ['vLLM Router']


def test_auto_prefers_satisfied_recipe_over_unconfirmed(monkeypatch):
    from gpustack.server.pd import mode_resolver as pd_mode_resolver

    resolve = pd_mode_resolver._resolve_recipe

    def with_confirmed_fallback(model, recipe, *args, **kwargs):
        candidate, plan = resolve(model, recipe, *args, **kwargs)
        candidate.status = (
            'satisfied'
            if recipe.router == 'SGLang Model Gateway'
            else 'needs_confirmation'
        )
        return candidate, plan

    monkeypatch.setattr(pd_mode_resolver, '_resolve_recipe', with_confirmed_fallback)
    sglang_draft = deployment()
    sglang_draft.backend = 'SGLang'
    sglang_draft.disaggregation = DisaggregationSpec(
        mode='sglang-mooncake', topology='pd'
    )
    result = pd_mode_resolver.resolve_pd_deployment(sglang_draft, {'nvidia'}, {}, {})
    assert result.status == 'satisfied'
    assert result.plan.router == 'SGLang Model Gateway'
    assert result.candidates[0].router == 'sgl-router'
    assert result.candidates[0].status == 'needs_confirmation'


def test_worker_requires_reported_execution_schema_and_role_platform():
    from gpustack.schemas.pd_mode_resolution import PDImageArtifact
    from gpustack.server.pd.mode_resolver import (
        _check_execution_workers,
        resolve_pd_deployment,
    )

    model = deployment()
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {})
    result.status = 'satisfied'
    result.reasons = []
    result.plan.roles['router'].artifact = PDImageArtifact(
        image_name='registry/router:1',
        manifest_digest='sha256:' + '0' * 64,
        platform='linux/arm64',
    )
    worker = SimpleNamespace(
        name='cuda-host',
        worker_version='0.0.0',
        labels={},
        status=SimpleNamespace(
            gpu_devices=[SimpleNamespace(vendor='NVIDIA')],
            kernel=SimpleNamespace(name='Linux', architecture='x86_64'),
            pd_execution_versions=[],
        ),
    )
    _check_execution_workers(model, result, [worker])
    assert result.status == 'needs_confirmation'
    assert {reason.role for reason in result.reasons} == {'prefill', 'decode', 'router'}

    worker.status.pd_execution_versions = [1]
    result.status = 'satisfied'
    result.reasons = []
    _check_execution_workers(model, result, [worker])
    assert result.status == 'needs_confirmation'
    assert [reason.role for reason in result.reasons] == ['router']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'worker_version, schemas, router_version, expected_error',
    [
        ('v0.0.0', [], None, 'worker_unconfirmed'),
        ('v2.3.1', [1], None, 'worker_unconfirmed'),
        ('v0.0.0', [1], '9.9.9', 'router_catalog_image_unavailable'),
        ('v0.0.0', [1], None, None),
    ],
)
async def test_router_preview_distinguishes_worker_and_image_compatibility(
    monkeypatch, worker_version, schemas, router_version, expected_error
):
    from gpustack.schemas.workers import KernelInfo
    from gpustack.server.pd import mode_resolver
    from tests.fixtures.workers.fixtures import linux_nvidia_22_H100_80gx8
    from tests.pd_role_catalog import role_catalog

    monkeypatch.setattr(mode_resolver, '__version__', 'v0.0.0')
    worker = linux_nvidia_22_H100_80gx8()
    worker.worker_version = worker_version
    worker.status.kernel = KernelInfo(name='Linux', architecture='x86_64')
    worker.status.pd_execution_versions = schemas
    context = mode_resolver.PDResolutionContext(
        workers_by_cluster={1: [worker]},
        backends_by_scope={},
        overrides=[],
        role_catalog=role_catalog(),
    )
    result = await mode_resolver.load_pd_deployment_resolution(
        None,
        deployment(backend='vLLM Router', backend_version=router_version),
        owner_principal_id=1,
        cluster_id=1,
        resolution_context=context,
        skip_remote_probes=True,
    )

    if expected_error is None:
        assert result.plan is not None, result.reasons
        assert result.plan.roles['router'].artifact.platform == 'linux/amd64'
        return
    assert result.status == 'mismatch'
    assert result.plan is None
    reason = result.reasons[0]
    assert (reason.code, reason.role) == (expected_error, 'router')
    if expected_error == 'worker_unconfirmed':
        assert reason.setting is None
    assert result.candidates[0].reasons[0] == reason


def test_preview_suppression_preserves_user_values_and_catalog_defaults():
    from gpustack.schemas.pd_mode_resolution import PDImageArtifact
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    model = deployment(
        default_suppressions={'backend_parameters': ['retry-max-retries']},
        backend_parameters=['--policy=random'],
    )
    catalog = RoleImageCatalog(schema_version=1, images=[])
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {}, role_catalog=catalog)
    router = result.plan.roles['router']
    assert '--retry-max-retries' not in router.parameter_sources
    assert router.parameter_sources['--policy'] == 'role'
    assert router.artifact == PDImageArtifact(image_name='example/engine:latest')

    model.roles[-1].default_suppressions.backend_parameters.append('--port')
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {}, role_catalog=catalog)
    router = result.plan.roles['router']
    assert '--port' not in router.parameter_sources
    assert '--port' in router.required_args


def test_nixl_preview_preserves_recipe_templates_with_editable_connector_and_env():
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    model = deployment()
    prefill = model.roles[0]
    prefill.backend_parameters = [
        '--kv-transfer-config',
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer",'
        '"kv_load_failure_policy":"{{kv_load_failure_policy}}"}',
    ]
    prefill.env = {
        'VLLM_NIXL_SIDE_CHANNEL_PORT': '{{ports.kv_side_channel}}',
        'UCX_NET_DEVICES': 'my-nic',
    }
    prefill.default_suppressions = RoleDefaultSuppressions(env=['UCX_NET_DEVICES'])
    model.roles[1].default_suppressions = RoleDefaultSuppressions(
        env=['UCX_NET_DEVICES']
    )
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {})

    assert result.plan is not None, result.reasons
    effective = result.plan.roles['prefill']
    assert effective.parameter_sources['--kv-transfer-config'] == 'role'
    assert effective.env_sources['UCX_NET_DEVICES'] == 'role'
    assert effective.env['UCX_NET_DEVICES'] == 'my-nic'
    assert effective.required_env['UCX_NET_DEVICES'] == '{{net_device}}'
    assert (
        result.plan.mode_spec.role('prefill').env['UCX_NET_DEVICES'] == '{{net_device}}'
    )
    assert 'UCX_NET_DEVICES' not in result.plan.roles['decode'].env_sources


@pytest.mark.parametrize(
    'descriptor,setting',
    [
        ({'kv_connector': 'Different', 'kv_role': 'kv_producer'}, 'kv_connector'),
        ({'kv_connector': 'NixlConnector', 'kv_role': 'kv_consumer'}, 'kv_role'),
    ],
)
@pytest.mark.parametrize('legacy_skip', [False, True])
def test_nixl_connector_override_cannot_change_transport_or_role(
    descriptor, setting, legacy_skip
):
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    model = deployment()
    if legacy_skip:
        model.env = {"GPUSTACK_SKIP_MODEL_EVALUATION": "1"}
    model.roles[0].backend_parameters = ['--kv-transfer-config', json.dumps(descriptor)]
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {})

    assert result.plan is None
    assert result.reasons[0].code == 'invalid_connector_override'
    assert setting in result.reasons[0].message


def test_recipe_features_remove_before_add_and_protect_platform_flags():
    from gpustack.schemas.pd_modes import PDRecipe
    from gpustack.server.pd.recipe_features import apply_pd_recipe_features

    raw = yaml.safe_load(files('gpustack.assets').joinpath('pd-modes.yaml').read_text())
    base_recipe = parse_pd_mode_catalog(raw).recipes['vllm-nixl'][0]
    mode = base_recipe.mode_spec.model_dump()
    mode['roles']['prefill']['env']['FEATURE_FLAG'] = 'old'
    recipe = PDRecipe.model_validate(
        {
            'topology': 'pd',
            'router': 'vLLM Router',
            'mode_spec': mode,
            'features': {
                'replace': {
                    'remove': {'roles': {'prefill': {'env': ['FEATURE_FLAG']}}},
                    'add': {'roles': {'prefill': {'env': {'FEATURE_FLAG': 'new'}}}},
                },
                'protected': {
                    'remove': {'roles': {'router': {'connection_args': ['--port']}}}
                },
                'collision': {
                    'add': {'roles': {'prefill': {'env': {'FEATURE_FLAG': 'new'}}}}
                },
            },
        }
    )
    effective = apply_pd_recipe_features(recipe, ['replace'])
    assert effective.roles['prefill'].env['FEATURE_FLAG'] == 'new'
    assert recipe.mode_spec.roles['prefill'].env['FEATURE_FLAG'] == 'old'
    with pytest.raises(ValueError, match='platform setting'):
        apply_pd_recipe_features(recipe, ['protected'])
    with pytest.raises(ValueError, match='cannot overwrite'):
        apply_pd_recipe_features(recipe, ['collision'])


def test_preview_token_is_bound_to_scope_facts_and_input(config, monkeypatch):
    from gpustack.server.pd import mode_resolver as resolver
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan

    monkeypatch.setattr(resolver.time, 'time', lambda: 1000)
    model = deployment()
    model.env = {'USER_CREDENTIAL': 'secret-value'}
    resolved = resolver.resolve_pd_deployment(model, {'nvidia'}, {}, {})
    plan = PDDeploymentPlan.model_validate(resolved.plan.model_dump(mode='json'))
    scope = dict(owner_principal_id=1, cluster_id=2, model_id=3, resolution=resolved)
    token = resolver.prepare_pd_preview_token(model, plan, **scope)
    assert 'secret-value' not in token
    assert resolver.verify_pd_preview_token(token, model, plan, **scope)
    assert not resolver.verify_pd_preview_token(
        token, model, plan, **{**scope, 'model_id': 4}
    )
    new_plan = plan.model_copy(update={'catalog_digest': 'new'})
    assert not resolver.verify_pd_preview_token(token, model, new_plan, **scope)
    assert not resolver.verify_pd_preview_token(
        token, model.model_copy(update={'env': {}}), plan, **scope
    )
    monkeypatch.setattr(resolver.time, 'time', lambda: 1000 + 15 * 60)
    assert not resolver.verify_pd_preview_token(token, model, plan, **scope)


def test_preview_token_binds_resolution_status_and_reason_codes(config, monkeypatch):
    from gpustack.schemas.pd_mode_resolution import (
        PDDeploymentResolution,
        PDResolutionReason,
    )
    from gpustack.server.pd import mode_resolver as resolver

    monkeypatch.setattr(resolver.time, 'time', lambda: 1000)
    model = deployment()
    plan = resolver.resolve_pd_deployment(model, {'nvidia'}, {}, {}).plan
    scope = dict(owner_principal_id=1, cluster_id=2, model_id=3)

    satisfied = PDDeploymentResolution(status='satisfied', plan=plan, reasons=[])
    token = resolver.prepare_pd_preview_token(
        model, plan, resolution=satisfied, **scope
    )
    assert resolver.verify_pd_preview_token(
        token, model, plan, resolution=satisfied, **scope
    )

    needs_confirm = PDDeploymentResolution(
        status='needs_confirmation',
        plan=plan,
        reasons=[
            PDResolutionReason(
                code='image_identity_unconfirmed',
                role='prefill',
                message='unconfirmed',
            ),
            PDResolutionReason(
                code='connector_dependency_unconfirmed',
                role='prefill',
                message='unconfirmed',
            ),
        ],
    )
    assert not resolver.verify_pd_preview_token(
        token, model, plan, resolution=needs_confirm, **scope
    )

    confirm_token = resolver.prepare_pd_preview_token(
        model, plan, resolution=needs_confirm, **scope
    )
    reordered = needs_confirm.model_copy(
        update={'reasons': list(reversed(needs_confirm.reasons))}
    )
    assert resolver.verify_pd_preview_token(
        confirm_token, model, plan, resolution=reordered, **scope
    )
    different_reasons = needs_confirm.model_copy(
        update={'reasons': needs_confirm.reasons[:1]}
    )
    assert not resolver.verify_pd_preview_token(
        confirm_token, model, plan, resolution=different_reasons, **scope
    )


@pytest.mark.parametrize(
    'image, expected',
    [
        ('example/component:release', 'satisfied'),
        ('example/component@sha256:' + '1' * 64, 'satisfied'),
        ('example:5000/component', 'needs_confirmation'),
        ('example/component:release@sha256:bad', 'needs_confirmation'),
    ],
)
def test_custom_pd_accepts_explicit_role_pull_references(image, expected):
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    draft = deployment(
        backend='Custom', image_name=image, run_command='router --port {{port}}'
    )
    draft.image_name = image
    draft.disaggregation = DisaggregationSpec(mode='custom', topology='pd')

    result = resolve_pd_deployment(draft, {'nvidia'}, {}, {})
    assert result.status == expected, result.reasons
    assert {role.image_name for role in result.plan.roles.values()} == {image}


def test_native_standalone_router_ignores_a_same_name_author_definition():
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )
    from gpustack.utils.pd_router_launch import (
        NATIVE_VLLM_ROUTER_AMD64_IMAGE,
        NATIVE_VLLM_ROUTER_IMAGE,
    )

    draft = deployment(backend='vLLM Router', image_name=NATIVE_VLLM_ROUTER_IMAGE)
    draft.image_name = None
    draft.backend_version = '0.33.0'
    backend = InferenceBackend(
        backend_name='vLLM Router',
        default_run_command='--host wrong',
        default_backend_param=['--not-a-native-flag'],
    )
    runner = SimpleNamespace(
        service_version='0.33.0',
        docker_image='example/verified-engine:0.33.0',
        platform='linux/amd64',
        image_manifest_digest='sha256:' + '2' * 64,
        dependencies={'nixl-cu12': '1'},
        bundles=[],
    )
    result = resolve_pd_deployment(
        draft, {'nvidia'}, {backend.backend_name: backend}, {'vLLM': [runner]}
    )
    assert result.status == 'satisfied', result.reasons
    assert resolution_can_commit(result)
    router = result.plan.roles['router']
    assert router.image_name == NATIVE_VLLM_ROUTER_IMAGE
    assert router.artifact.manifest_digest is None
    assert router.entrypoint == ['/usr/local/bin/vllm-router']
    assert router.run_command is None
    assert '--not-a-native-flag' not in router.backend_parameters

    pinned = deployment(
        backend='vLLM Router', image_name=NATIVE_VLLM_ROUTER_AMD64_IMAGE
    )
    pinned.image_name = None
    pinned.backend_version = '0.33.0'
    pinned_result = resolve_pd_deployment(
        pinned, {'nvidia'}, {backend.backend_name: backend}, {'vLLM': [runner]}
    )
    assert pinned_result.status == 'satisfied', pinned_result.reasons
    assert pinned_result.plan.roles['router'].artifact.platform == 'linux/amd64'


def test_runner_bundle_matches_launched_binary_and_cli_without_guessing_package_version():
    from gpustack.schemas.inference_backend import get_built_in_backend
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    model = deployment()
    model.image_name = None
    launcher = dict(
        name='vllm-router',
        version='0.1.16',
        entrypoint='/opt/python/bin/vllm-router',
        args=[],
        launch_mode='python_launcher',
        cli_flags=['--port'],
    )
    native = dict(
        name='vllm-router',
        version='0.1.17',
        entrypoint='/usr/bin/vllm-router',
        args=[],
        launch_mode='native_binary',
        cli_flags=['--port', '--enable-igw'],
    )
    runner = SimpleNamespace(
        service_version='0.30.0',
        docker_image='example/runner:latest',
        platform='linux/amd64',
        image_manifest_digest='sha256:' + '0' * 64,
        dependencies={'vllm-router': '0.1.16', 'nixl-cu12': '1'},
        bundles=[launcher, native],
    )
    backends = {backend.backend_name: backend for backend in get_built_in_backend()}
    catalog = RoleImageCatalog(schema_version=1, images=[])
    result = resolve_pd_deployment(
        model, {'nvidia'}, backends, {'vLLM': [runner]}, role_catalog=catalog
    )
    assert result.status == 'satisfied'
    router = result.plan.roles['router']
    assert router.backend_version == '0.1.17'
    assert router.entrypoint == ['/usr/bin/vllm-router']
    assert router.bundle.launch_mode == 'native_binary'
    assert router.image_name == runner.docker_image
    assert result.plan.roles['prefill'].image_name == runner.docker_image
    assert result.plan.roles['decode'].image_name == runner.docker_image
    assert router.artifact.manifest_digest == runner.image_manifest_digest

    manual_image = model.model_copy(update={'image_name': runner.docker_image})
    with_bundle = resolve_pd_deployment(
        manual_image, {'nvidia'}, backends, {'vLLM': [runner]}, role_catalog=catalog
    )
    assert with_bundle.status == 'satisfied', with_bundle.reasons
    assert with_bundle.plan.roles['router'].image_name == runner.docker_image
    assert with_bundle.plan.roles['router'].bundle.version == '0.1.17'

    for pin in (None, '0.1.17', '0.1.18'):
        standalone = model.model_copy(deep=True)
        standalone.roles[-1].backend = 'vLLM Router'
        standalone.roles[-1].backend_version = pin
        explicit = resolve_pd_deployment(
            standalone, {'nvidia'}, backends, {'vLLM': [runner]}
        )
        assert explicit.status == 'satisfied'
        expected_tag = 'v0.1.17' if pin == '0.1.17' else 'v0.1.18-x86_64'
        assert (
            explicit.plan.roles['router'].image_name
            == f'gpustack/mirrored-vllm-router:{expected_tag}'
        )
        assert explicit.plan.roles['router'].entrypoint == [
            '/usr/local/bin/vllm-router'
        ]

    runner.bundles = [launcher]
    result = resolve_pd_deployment(
        model, {'nvidia'}, backends, {'vLLM': [runner]}, role_catalog=catalog
    )
    assert result.status == 'mismatch'
    assert result.plan is not None
    assert result.reasons[0].code == 'router_entrypoint_unverified'


@pytest.mark.parametrize('name', ['vLLM Router', 'sgl-router', 'SGLang Model Gateway'])
def test_packaged_router_names_cannot_be_engine_selections(name):
    from gpustack.api.exceptions import BadRequestException
    from gpustack.validation.pd.roles import validate_roles

    draft = deployment()
    draft.roles[0].backend = name
    with pytest.raises(BadRequestException) as err:
        validate_roles(draft)
    assert "cannot use a built-in Router" in err.value.message

    draft.roles = None
    draft.disaggregation = None
    draft.backend = name
    with pytest.raises(BadRequestException) as err:
        validate_roles(draft)
    assert "only be used in the Router role" in err.value.message


def test_connector_absence_requires_complete_matching_probe():
    from gpustack.schemas.pd_mode_resolution import (
        PDDependencyProbe,
        PDImageArtifact,
        PDResolvedRole,
    )
    from gpustack.server.pd.role_resolution import connector_dependencies_confirmed

    artifact = PDImageArtifact(
        image_name='example/runner:release',
        platform='linux/amd64',
        manifest_digest='sha256:' + '1' * 64,
    )
    role = PDResolvedRole(command_source='image_entrypoint', artifact=artifact)
    assert connector_dependencies_confirmed(role, 'NIXL') is None
    artifact.dependency_probe = PDDependencyProbe(
        schema_version=1,
        status='complete',
        checked=['nixl', 'nixl-cu12', 'nixl-cu13'],
        image_manifest_digest='sha256:' + '2' * 64,
        platform='linux/arm64',
        mapping_digest='fixture',
        source_revision='fixture',
    )
    assert connector_dependencies_confirmed(role, 'NIXL') is None
    artifact.dependency_probe.platform = artifact.platform
    assert connector_dependencies_confirmed(role, 'NIXL') is False
    artifact.dependencies['nixl-cu13'] = '1'
    assert connector_dependencies_confirmed(role, 'NIXL') is True


@pytest.mark.parametrize('registry', ['', 'docker.io/', 'registry.example/'])
def test_explicit_engine_image_uses_only_exact_scoped_runner_evidence(registry):
    from gpustack.schemas.inference_backend import get_built_in_backend
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    runner_image = 'gpustack/runner:cuda13.0-vllm0.34.0'
    explicit = registry + runner_image
    draft = deployment(backend='vLLM Router')
    draft.image_name = explicit
    runner = SimpleNamespace(
        service_version='0.34.0',
        docker_image=runner_image,
        platform='linux/amd64',
        image_manifest_digest=None,
        dependencies={},
        bundles=None,
    )
    earlier_candidate = SimpleNamespace(
        **{
            **vars(runner),
            'service_version': '0.35.0',
            'docker_image': 'different/engine:0.35.0',
        }
    )
    backends = {backend.backend_name: backend for backend in get_built_in_backend()}
    result = resolve_pd_deployment(
        draft, {'nvidia'}, backends, {'vLLM': [earlier_candidate, runner]}
    )
    assert result.plan
    assert result.plan.roles['prefill'].pull_reference == explicit
    assert result.plan.roles['decode'].pull_reference == explicit
    if registry == 'registry.example/':
        assert result.status == 'needs_confirmation'
        assert resolution_can_commit(result)
        assert any(reason.code == 'version_unconfirmed' for reason in result.reasons)
        assert result.plan.roles['prefill'].artifact.platform is None
        return
    assert resolution_can_commit(result), result.reasons
    for role in ('prefill', 'decode'):
        resolved = result.plan.roles[role]
        assert resolved.backend_version == '0.34.0'
        assert resolved.image_source == 'deployment'
        assert resolved.artifact.platform == 'linux/amd64'
        assert resolved.artifact.manifest_digest is None
    assert result.plan.roles['router'].backend_version == '0.1.18'
    assert result.plan.roles['router'].artifact.platform == 'linux/amd64'


@pytest.mark.asyncio
async def test_pd_resolution_reads_active_ota_catalog_without_workers(monkeypatch):
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolution
    from gpustack.schemas.router_source import RouterOverrideEntry, _parse_router_json
    from gpustack.server.pd import mode_resolver as pd_mode_resolver

    session = object()
    digest = 'sha256:' + 'a' * 64
    router_overrides = _parse_router_json(
        json.dumps(
            [
                {
                    'service': 'vllm-router',
                    'service_version': '0.1.17',
                    'platform': 'linux/amd64',
                    'docker_image': 'vllm/vllm-router:v0.1.17',
                    'image_manifest_digest': digest,
                }
            ]
        )
    )
    read_runners = AsyncMock(return_value=[])
    read_routers = AsyncMock(return_value=router_overrides)
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry, 'all_by_fields', read_runners
    )
    monkeypatch.setattr(RouterOverrideEntry, 'all', read_routers)
    monkeypatch.setattr(
        pd_mode_resolver, '_visible_pd_backends', AsyncMock(return_value={})
    )

    def resolve(*args, role_catalog, **kwargs):
        [image] = role_catalog.images
        assert image.manifest_digest == digest
        return PDDeploymentResolution(status='mismatch')

    monkeypatch.setattr(pd_mode_resolver, 'resolve_pd_deployment', resolve)
    result = await pd_mode_resolver.load_pd_deployment_resolution(
        session, deployment(), owner_principal_id=12, cluster_id=None
    )
    assert result.plan is None
    read_runners.assert_awaited_once_with(session, {'owner_principal_id': None})
    read_routers.assert_awaited_once_with(session)


@pytest.mark.asyncio
@pytest.mark.parametrize('narrow_router', [False, True])
async def test_standalone_router_without_engine_platform_uses_scoped_workers(
    monkeypatch, narrow_router
):
    from unittest.mock import AsyncMock

    from gpustack.server.pd import mode_resolver as pd_mode_resolver
    from gpustack.utils.pd_router_launch import LEGACY_NATIVE_VLLM_ROUTER_IMAGE

    draft = deployment(
        backend='vLLM Router', image_name=LEGACY_NATIVE_VLLM_ROUTER_IMAGE
    )
    if narrow_router:
        draft.roles[-1].worker_selector = {'platform': 'amd64'}
    workers = [
        SimpleNamespace(
            name=platform + '-worker',
            worker_version=pd_mode_resolver.__version__,
            labels={'platform': platform},
            status=SimpleNamespace(
                gpu_devices=[SimpleNamespace(vendor='NVIDIA')],
                kernel=SimpleNamespace(name='Linux', architecture=platform),
                pd_execution_versions=[1],
            ),
        )
        for platform in ['amd64', 'arm64']
    ]
    monkeypatch.setattr(
        pd_mode_resolver.Worker, 'all_by_fields', AsyncMock(return_value=workers)
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        'all_by_fields',
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        pd_mode_resolver, '_visible_pd_backends', AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        pd_mode_resolver, 'active_role_images', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(pd_mode_resolver, '_worker_runners', lambda *args: {})
    result = await pd_mode_resolver.load_pd_deployment_resolution(
        None, draft, owner_principal_id=12, cluster_id=1
    )
    assert result.plan
    assert result.plan.roles['prefill'].artifact.platform is None
    assert any(reason.code == 'version_unconfirmed' for reason in result.reasons)
    router = result.plan.roles['router']
    if narrow_router:
        assert router.artifact.platform == 'linux/amd64'
        assert router.bundle.version == '0.1.17'
    else:
        assert router.artifact.platform is None
        assert router.bundle is None


@pytest.mark.parametrize("pin", [None, "0.30.0", "missing"])
def test_pd_runner_selection_with_legacy_version_map(read_backend_version_configs, pin):
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = pin
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    backend = InferenceBackend(
        backend_name="vLLM",
        is_built_in=True,
        default_run_command="serve {{model_path}}",
    )
    backend.version_configs = read_backend_version_configs("null")
    runner = _ascend_030_runner(_ASCEND_030_MANIFEST)
    result = resolve_pd_deployment(
        draft, {"ascend"}, {"vLLM": backend}, {"vLLM": [runner]}
    )
    if pin == "missing":
        assert result.plan is None
        assert result.reasons[0].code == "version_not_found"
        return

    assert result.plan, result.reasons
    for role in ("prefill", "decode"):
        resolved = result.plan.roles[role]
        assert resolved.backend_version == runner.service_version
        assert resolved.image_source == "runner"
        assert resolved.run_command == backend.default_run_command


@pytest.mark.parametrize("image", [None, "example/custom-motor:dev"])
@pytest.mark.parametrize(
    "parameters, invalid_flag",
    [
        (['--log-level="INFO --kv-affinity-hit-rate-threshold=0.7"'], "--log-level"),
        (
            ['--kv-affinity-hit-rate-threshold="0.7 --log-level=INFO"'],
            "--kv-affinity-hit-rate-threshold",
        ),
        (["--log-level=INFO --kv-affinity-hit-rate-threshold=0.7"], None),
        (["--log-level=INFO", "--kv-affinity-hit-rate-threshold=0.7"], None),
    ],
)
def test_motor_router_respects_quoted_parameter_values(image, parameters, invalid_flag):
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    draft = deployment(
        backend="MindIE-Motor", image_name=image, backend_parameters=parameters
    )
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd"
    )
    result = resolve_pd_deployment(
        draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )

    if invalid_flag:
        assert result.plan is None
        assert any(
            reason.code == "invalid_configuration" and invalid_flag in reason.message
            for reason in result.reasons
        )
        return
    assert result.plan, result.reasons
    assert result.plan.roles["router"].backend_parameters == [
        "--log-level=INFO",
        "--kv-affinity-hit-rate-threshold=0.7",
    ]


def test_motor_plan_resolves_independent_conductor_settings():
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.env = {"ENGINE_ONLY": "value"}
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    draft.roles.append(
        RoleSpec(
            name="kv-conductor",
            image_name="example/conductor:2",
            run_command="/usr/local/bin/kv-conductor --handler motor",
            backend_parameters=["--maintenance-interval-secs 20"],
            env={"RUST_LOG": "debug"},
            resources={"cpu": 2, "memory": 768 << 20},
        )
    )
    result = resolve_pd_deployment(
        draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    assert result.plan, result.reasons
    role = result.plan.roles["kv-conductor"]
    assert role.backend == "Custom"
    assert role.backend_version is None
    assert role.image_source == "role"
    assert role.artifact.platform is None
    assert role.pull_reference == "example/conductor:2"
    assert role.entrypoint == [
        "/usr/local/bin/kv-conductor",
        "--handler",
        "motor",
    ]
    assert role.backend_parameters == ["--maintenance-interval-secs", "20"]
    assert role.env == {"RUST_LOG": "debug"}
    assert role.resources.cpu == 2
    assert role.resources.memory == 768 << 20


def test_motor_custom_router_image_inherits_for_kv_conductor():
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.roles[2].image_name = "example/custom-motor:dev"
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    result = resolve_pd_deployment(
        draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    assert result.plan, result.reasons
    router = result.plan.roles["router"]
    conductor = result.plan.roles["kv-conductor"]
    assert conductor.image_name == router.image_name == "example/custom-motor:dev"
    assert conductor.image_source == router.image_source == "role"
    assert conductor.entrypoint == ["python3", "-m", "motor.kv_conductor"]
    assert conductor.health_check_path == "/health"


@pytest.mark.parametrize(
    ("role_kwargs", "expected_code"),
    [
        ({"backend": "KV Conductor"}, "conductor_backend_unsupported"),
        ({"backend": "vLLM"}, "conductor_backend_unsupported"),
        ({"backend": "Custom"}, "conductor_image_invalid"),
        ({"backend_version": "0.1.0"}, "conductor_version_unsupported"),
        (
            {"image_name": "example/conductor:1", "backend_version": "0.1.0"},
            "conductor_version_unsupported",
        ),
    ],
)
def test_conductor_rejects_standalone_backend_or_version(role_kwargs, expected_code):
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd.conductor_resolution import configured_conductor_plan
    from gpustack.validation.pd.effective import PDRoleConflict

    role = RoleSpec(name="kv-conductor", **role_kwargs)
    with pytest.raises(PDRoleConflict) as conflict:
        configured_conductor_plan(deployment(), role)
    assert conflict.value.reason.code == expected_code


def test_raw_conductor_image_preserves_custom_override_without_inventing_platform():
    from gpustack.schemas.inference_backend import KV_CONDUCTOR_TUNING
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd.conductor_resolution import configured_conductor_plan

    role = RoleSpec(
        name="kv-conductor",
        backend="Custom",
        image_name="example/conductor:override",
        backend_parameters=["--maintenance-interval-secs 21", "--custom-flag foo"],
    )

    plan = configured_conductor_plan(deployment(), role)

    assert plan.backend == "Custom"
    assert plan.backend_version is None
    assert plan.image_source == "role"
    assert plan.pull_reference == role.image_name
    assert plan.artifact.platform is None
    assert plan.entrypoint == ["python3", "-m", "motor.kv_conductor"]
    assert plan.health_check_path == "/health"
    assert "--custom-flag" in plan.backend_parameters
    assert "21" in plan.backend_parameters
    assert set(plan.common_parameters) == set(KV_CONDUCTOR_TUNING)


@pytest.mark.asyncio
async def test_automatic_conductor_uses_tuning_defaults_without_standalone_backend(
    monkeypatch,
):
    from gpustack.schemas.inference_backend import KV_CONDUCTOR_TUNING
    from gpustack.server.pd import mode_resolver as pd_mode_resolver
    from tests.pd_role_catalog import role_catalog

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.env = {"ENGINE_ONLY": "value"}
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    worker = SimpleNamespace(
        name="ascend-worker",
        ip="10.20.30.1",
        labels={},
        worker_version=pd_mode_resolver.__version__,
        status=SimpleNamespace(
            gpu_devices=[SimpleNamespace(vendor="Ascend")],
            kernel=SimpleNamespace(name="Linux", architecture="aarch64"),
            pd_execution_versions=[1],
        ),
    )
    monkeypatch.setattr(
        pd_mode_resolver.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        "all_by_fields",
        AsyncMock(return_value=[]),
    )
    queried_names = []

    async def _lookup(session, owner, names):
        queried_names.extend(names)
        return {}

    monkeypatch.setattr(pd_mode_resolver, "_visible_pd_backends", _lookup)
    monkeypatch.setattr(
        pd_mode_resolver, "active_role_images", AsyncMock(return_value=role_catalog())
    )
    monkeypatch.setattr(
        pd_mode_resolver,
        "_worker_runners",
        lambda *args: {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    monkeypatch.setattr(pd_mode_resolver, "_freeze_model_connector", AsyncMock())
    result = await pd_mode_resolver.load_pd_deployment_resolution(
        None, draft, owner_principal_id=12, cluster_id=1
    )

    assert result.plan, result.reasons
    assert "KV Conductor" not in queried_names
    role = result.plan.roles["kv-conductor"]
    assert role.backend == "MindIE-Motor"
    assert role.image_source == "role_catalog"
    assert role.env == {}
    assert set(role.common_parameters) == set(KV_CONDUCTOR_TUNING)
    for flag, value in KV_CONDUCTOR_TUNING.items():
        assert flag in role.backend_parameters
        assert value in role.backend_parameters


@pytest.mark.parametrize('router_version', ['0.1.18', '0.1.19'])
@pytest.mark.parametrize('legacy', [False, True])
def test_pack_catalog_router_uses_recipe_ports(router_version, legacy):
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.schemas.runner_source import _parse_runner_json, merged_runners
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    bundle = {
        'name': 'vllm-router',
        'version': router_version,
        'entrypoint': '/usr/local/bin/vllm-router',
    }
    if legacy:
        bundle.update(
            launch_mode='native_binary',
            cli_flags=[
                '--decode',
                '--enable-igw',
                '--epd-config',
                '--pd-kv-events',
                '--prefill',
            ],
            ports=[
                {'name': 'prometheus', 'count': 2, 'inject_to': 'args'},
                {'name': 'diagnostics', 'inject_to': 'env'},
            ],
        )
    engine = {
        'backend': 'cuda',
        'service': 'vllm',
        'service_version': '0.30.0',
        'platform': 'linux/amd64',
        'docker_image': 'example/runner:cuda13.0-vllm0.30.0',
        'image_manifest_digest': 'sha256:' + 'a' * 64,
        'image_index_digest': 'sha256:' + 'b' * 64,
        'dependencies': {'vllm-router-native': router_version, 'nixl-cu12': '1'},
        'bundles': [bundle],
    }
    [runner] = merged_runners(_parse_runner_json(json.dumps([engine]), strict=True))

    model = deployment(backend='vLLM Router', backend_version=router_version)
    model.image_name = None
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    assert result.status == 'satisfied', result.reasons
    router = result.plan.roles['router']
    assert router.bundle.version == router_version
    assert router.image_name == engine['docker_image']
    assert [(port.name, port.count) for port in router.ports] == [('prometheus', 1)]
    if legacy:
        assert router.bundle.ports[0].count == 2

    engine['bundles'] = []
    [runner] = merged_runners(_parse_runner_json(json.dumps([engine]), strict=True))
    unverified = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    assert unverified.plan is None
    assert unverified.reasons[0].code == 'version_not_found'


@pytest.mark.parametrize(
    ('cpu_platform', 'router_version', 'expected_version', 'expected_source'),
    [
        ('linux/amd64', None, '0.1.18', 'role_catalog'),
        ('linux/arm64', None, '0.1.17', 'role_catalog'),
        ('linux/arm64', '0.1.18', '0.1.18', 'engine'),
    ],
)
def test_auto_router_prefers_standalone_platform_version(
    cpu_platform, router_version, expected_version, expected_source
):
    from gpustack.schemas.router_source import role_images_from_router_json
    from gpustack.schemas.runner_source import (
        _parse_runner_json,
        merged_runners,
    )
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    executable = '/usr/local/bin/vllm-router'
    images = role_images_from_router_json(
        json.dumps(
            [
                {
                    'service': 'vllm-router',
                    'service_version': version,
                    'docker_image': f'gpustack/mirrored-vllm-router:v{version}',
                    'platform': platform,
                    'image_manifest_digest': 'sha256:' + digit * 64,
                }
                for platform, version, digit in (
                    ('linux/amd64', '0.1.18', 'c'),
                    ('linux/arm64', '0.1.17', 'd'),
                )
            ]
        )
    )
    row = {
        'backend': 'cuda',
        'service': 'vllm',
        'service_version': '0.30.0',
        'platform': cpu_platform,
        'docker_image': 'example/runner:cuda13.0-vllm0.30.0',
        'image_manifest_digest': 'sha256:' + 'a' * 64,
        'image_index_digest': 'sha256:' + 'b' * 64,
        'dependencies': {'vllm-router-native': '0.1.18', 'nixl-cu12': '1'},
        'bundles': [
            {'name': 'vllm-router', 'version': '0.1.18', 'entrypoint': executable}
        ],
    }
    [engine] = merged_runners(_parse_runner_json(json.dumps([row]), strict=True))
    model = deployment(backend='vLLM Router', backend_version=router_version)
    model.image_name = None
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'vLLM': [engine]},
        role_catalog=images,
        router_platforms={cpu_platform},
    )
    assert result.status == 'satisfied', result.reasons
    router = result.plan.roles['router']
    assert router.backend_version == expected_version
    assert router.image_source == expected_source
    assert router.artifact.platform == cpu_platform
    if expected_source == 'role_catalog':
        assert router.image_name == f'gpustack/mirrored-vllm-router:v{expected_version}'
        assert router.entrypoint == [executable]
        assert router.artifact.manifest_digest
        assert router.pull_reference == router.image_name
    else:
        assert router.image_name == row['docker_image']


@pytest.mark.parametrize('invalid', ['platform', 'dependency', 'executable', 'prefix'])
def test_compact_pack_router_requires_matching_artifact_evidence(invalid):
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.schemas.runner_source import _parse_runner_json, merged_runners
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    bundle = {
        'name': 'vllm-router',
        'version': '0.1.18',
        'entrypoint': '/usr/local/bin/vllm-router',
    }
    engine = {
        'backend': 'cuda',
        'service': 'vllm',
        'service_version': '0.30.0',
        'platform': 'linux/amd64',
        'docker_image': 'example/runner:cuda13.0-vllm0.30.0',
        'dependencies': {'vllm-router-native': '0.1.18'},
        'bundles': [bundle],
    }
    if invalid == 'platform':
        engine['platform'] = 'windows/amd64'
    elif invalid == 'dependency':
        engine['dependencies']['vllm-router-native'] = '0.1.19'
    elif invalid == 'executable':
        bundle['entrypoint'] = '/opt/bin/vllm-router'
    else:
        bundle['args'] = ['--custom-wrapper']

    [runner] = merged_runners(_parse_runner_json(json.dumps([engine]), strict=True))
    model = deployment(backend='vLLM Router', backend_version='0.1.18')
    model.image_name = None
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    assert result.plan is None


def test_compact_pack_router_accepts_missing_manifest_and_index_digests():
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.schemas.runner_source import _parse_runner_json, merged_runners
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    engine = {
        'backend': 'cuda',
        'service': 'vllm',
        'service_version': '0.30.0',
        'platform': 'linux/amd64',
        'docker_image': 'example/runner:cuda13.0-vllm0.30.0',
        'dependencies': {'vllm-router-native': '0.1.18', 'nixl-cu12': '1'},
        'bundles': [
            {
                'name': 'vllm-router',
                'version': '0.1.18',
                'entrypoint': '/usr/local/bin/vllm-router',
            }
        ],
    }
    [runner] = merged_runners(_parse_runner_json(json.dumps([engine]), strict=True))
    model = deployment(backend='vLLM Router', backend_version='0.1.18')
    model.image_name = None
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    assert result.status == 'satisfied', result.reasons
    assert result.plan is not None
    assert result.plan.roles['router'].bundle.version == '0.1.18'


@pytest.mark.parametrize('coordinator_supports_conductor', [None, False, True])
def test_motor_catalog_binds_distinct_cpu_manifests_for_verified_engine_variant(
    coordinator_supports_conductor,
):
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    images = [
        {
            'image': f'example/motor:3.3.0b1-vllm_ascend0.32.0rc1-{chip}-ubuntu22.04-py3.12',
            'platform': platform,
            'manifest_digest': 'sha256:' + marker * 64,
            'release': '3.3.0b1',
            'motor': {
                'engine': 'vllm-ascend',
                'engine_version': '0.32.0rc1',
                'chip': chip,
                'os': 'ubuntu22.04',
                'python': 'py3.12',
            },
            'compatibility': [
                {'engine': 'vllm-ascend', 'engine_versions': ['0.30.0'], 'chip': chip}
            ],
            'programs': [
                {
                    'name': 'MindIE-Motor',
                    'version': '3.3.0',
                    'entrypoint': ['python3', '-m', 'motor.coordinator.main'],
                    'ports': [
                        {'name': 'management', 'inject_to': 'files'},
                        {'name': 'prometheus', 'inject_to': 'files'},
                        {'name': f'diagnostics_{marker}', 'inject_to': 'files'},
                    ],
                },
                {
                    'name': 'KV Conductor',
                    'version': '0.1.0',
                    'entrypoint': ['python3', '-m', 'motor.kv_conductor'],
                    'capabilities': ['kv_index'],
                },
            ],
        }
        for platform, marker, chip in (
            ('linux/arm64', 'a', 'a2'),
            ('linux/arm64', 'b', 'a3'),
            ('linux/amd64', 'c', 'a2'),
        )
    ]
    if coordinator_supports_conductor is not None:
        for image in images:
            image['programs'][0]['capabilities'] = (
                ['conductor_query'] if coordinator_supports_conductor else []
            )
    draft = deployment(backend='MindIE-Motor')
    draft.image_name = None
    draft.backend_version = '0.30.0'
    draft.disaggregation = DisaggregationSpec(
        mode='vllm-ascend-mooncake', topology='pd', features=['kv_event_routing']
    )
    result = resolve_pd_deployment(
        draft,
        {'ascend'},
        {},
        {'vLLM': [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        role_catalog=RoleImageCatalog.model_validate(
            {'schema_version': 1, 'images': images}
        ),
        router_platforms={'linux/arm64'},
        conductor_platforms={'linux/amd64'},
    )
    if coordinator_supports_conductor is False:
        assert result.status == 'mismatch'
        assert result.plan is not None
        assert any('conductor_query' in reason.message for reason in result.reasons)
        return
    assert result.plan, result.reasons
    assert result.status == 'satisfied', result.reasons
    assert result.plan.roles['router'].image_source == 'role_catalog'
    assert (
        result.plan.roles['router'].pull_reference
        == 'example/motor:3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12'
    )
    assert result.plan.roles['router'].artifact.manifest_digest == 'sha256:' + 'a' * 64
    assert [port.name for port in result.plan.roles['router'].ports] == [
        'management',
        'prometheus',
    ]
    assert (
        result.plan.roles['kv-conductor'].pull_reference
        == 'example/motor:3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12'
    )
    assert (
        result.plan.roles['kv-conductor'].artifact.manifest_digest
        == 'sha256:' + 'c' * 64
    )
    assert result.plan.roles['kv-conductor'].ports == []


def test_published_catalog_withdrawal_does_not_revive_old_motor_image():
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    draft = deployment(backend='MindIE-Motor')
    draft.image_name = None
    draft.backend_version = '0.30.0'
    draft.disaggregation = DisaggregationSpec(
        mode='vllm-ascend-mooncake', topology='pd'
    )
    result = resolve_pd_deployment(
        draft,
        {'ascend'},
        {},
        {'vLLM': [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
        router_platforms={'linux/arm64'},
    )
    assert result.plan is None
    assert result.reasons[0].code == 'router_catalog_image_unavailable'


def test_stock_conductor_applies_role_overrides_without_engine_defaults():
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd.conductor_resolution import configured_conductor_plan
    from tests.pd_role_catalog import role_catalog

    draft = deployment(backend="MindIE-Motor")
    draft.backend_parameters = ["--engine-only"]
    draft.env = {"ENGINE_ONLY": "value"}
    role = RoleSpec(
        name="kv-conductor",
        backend_parameters=["--maintenance-interval-secs=20", "--host {{worker_ip}}"],
        env={"RUST_LOG": "debug"},
        default_suppressions=RoleDefaultSuppressions(
            backend_parameters=["--offload-ttl-secs"]
        ),
    )

    [selection] = role_catalog().programs('KV Conductor')
    plan = configured_conductor_plan(draft, role, selection=selection)

    assert plan.entrypoint == ["python3", "-m", "motor.kv_conductor"]
    assert plan.resources.cpu == 1
    assert plan.resources.memory == 512 << 20
    assert plan.backend_parameters == [
        "--pending-ttl-secs",
        "60",
        "--content-ttl-secs",
        "300",
        "--maintenance-interval-secs=20",
    ]
    assert plan.parameter_sources["--maintenance-interval-secs"] == "role"
    assert plan.env == {"RUST_LOG": "debug"}


@pytest.mark.parametrize(
    "updates, reason",
    [
        ({"backend_parameters": ["-p80"]}, "conductor_binding_managed"),
        ({"run_command": "/opt/conductor -p80"}, "conductor_binding_managed"),
        ({"backend_parameters": ["--host 0.0.0.0"]}, "conductor_binding_managed"),
        ({"env": {"ASCEND_VISIBLE_DEVICES": "0"}}, "conductor_env_invalid"),
    ],
)
def test_custom_conductor_cannot_override_managed_resources(updates, reason):
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd.conductor_resolution import configured_conductor_plan
    from gpustack.validation.pd.effective import PDRoleConflict

    role = RoleSpec(
        name="kv-conductor",
        backend="Custom",
        image_name="example/conductor:1",
        **updates,
    )
    with pytest.raises(PDRoleConflict) as conflict:
        configured_conductor_plan(deployment(), role)
    assert conflict.value.reason.code == reason


@pytest.mark.parametrize('configured', [True, False])
def test_conductor_preview_needs_eligible_cpu_worker(configured):
    from gpustack.schemas.models import RoleSpec
    from gpustack.schemas.workers import PD_CONFIGURED_KV_CONDUCTOR
    from gpustack.server.pd import mode_resolver as pd_mode_resolver
    from tests.pd_role_catalog import role_catalog

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.worker_selector = {"pool": "engines"}
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    if configured:
        draft.roles.append(
            RoleSpec(name="kv-conductor", worker_selector={"pool": "cpu"})
        )
    result = pd_mode_resolver.resolve_pd_deployment(
        draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        role_catalog=role_catalog(),
    )
    assert result.status == "satisfied", result.reasons
    workers = [
        SimpleNamespace(
            name=pool,
            ip=f"10.20.30.{index}" if configured else "127.0.0.1",
            labels={"pool": pool},
            worker_version=pd_mode_resolver.__version__,
            status=SimpleNamespace(
                kernel=SimpleNamespace(name="Linux", architecture="aarch64"),
                gpu_devices=(
                    [SimpleNamespace(vendor="ascend")] if pool == "engines" else []
                ),
                pd_execution_versions=[1],
                pd_execution_features=[],
            ),
        )
        for index, pool in enumerate(("engines", "cpu"), 1)
    ]

    unmet = result.model_copy(deep=True)
    pd_mode_resolver._check_execution_workers(draft, unmet, workers)
    assert [(r.role, r.code) for r in unmet.reasons] == [
        ('kv-conductor', 'worker_unconfirmed')
    ]

    workers[1].status.pd_execution_features = [PD_CONFIGURED_KV_CONDUCTOR]
    workers[1].ip = "10.20.30.2"
    pd_mode_resolver._check_execution_workers(draft, result, workers)
    assert result.status == "satisfied", result.reasons


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "distributed_patch,expected_distributed",
    [({}, False), ({"distributed_inference_across_workers": None}, True)],
)
async def test_sparse_preview_to_commit_preserves_omitted_distributed_inference_flag(
    config, monkeypatch, distributed_patch, expected_distributed
):
    from gpustack.api.tenant import TenantContext
    from gpustack.routes import models, pd_modes
    from gpustack.schemas.models import Model, ModelUpdate, PDCommitContext
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolveRequest
    from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
    from gpustack.server.pd import plan_commit as pd_plan_commit
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from tests.pd_role_catalog import role_catalog

    draft = {
        "name": "qwen-sparse",
        "source": "local_path",
        "local_path": "/model",
        "replicas": 0,
        "backend": "vLLM",
        "backend_version": "0.30.0",
        "disaggregation": {
            "mode": "vllm-ascend-mooncake",
            "topology": "pd",
            "features": ["kv_event_routing"],
        },
        "roles": [
            {"name": "prefill"},
            {"name": "decode"},
            {"name": "router", "backend": "MindIE-Motor"},
        ],
        **distributed_patch,
    }
    stored = Model.model_validate(
        {
            **draft,
            "id": 11,
            "cluster_id": 3,
            "owner_principal_id": 12,
            "distributed_inference_across_workers": False,
        }
    )
    cluster = SimpleNamespace(id=3, owner_principal_id=12, deleted_at=None)
    ctx = TenantContext(
        user=Principal(id=22, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=12,
        org_role=OrgRole.OWNER,
    )
    engine = SimpleNamespace(
        backend="cann",
        backend_variant="910b",
        service_version="0.30.0",
        platform="linux/arm64",
        docker_image="example/runner:cann-vllm0.30.0",
        image_manifest_digest="sha256:" + "b" * 64,
        dependencies={"mooncake-transfer-engine": "0.3.11.post1"},
    )
    seen_distributed = []

    async def resolve(_session, spec, *, owner_principal_id, cluster_id, **_kwargs):
        assert (owner_principal_id, cluster_id) == (12, 3)
        seen_distributed.append(spec.distributed_inference_across_workers)
        return resolve_pd_deployment(
            spec, {"ascend"}, {}, {"vLLM": [engine]}, role_catalog=role_catalog()
        )

    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=stored))
    monkeypatch.setattr(pd_modes.Cluster, "one_by_id", AsyncMock(return_value=cluster))
    monkeypatch.setattr(pd_modes, "load_pd_deployment_resolution", resolve)
    monkeypatch.setattr(pd_plan_commit, "load_pd_deployment_resolution", resolve)
    context = PDCommitContext(expected_saved_revision=1)
    monkeypatch.setattr(pd_modes, "pd_commit_context", AsyncMock(return_value=context))
    monkeypatch.setattr(models, "pd_commit_context", AsyncMock(return_value=context))

    request = PDDeploymentResolveRequest.model_validate(
        {"model_id": 11, "deployment": draft}
    )
    if not distributed_patch:
        assert (
            "distributed_inference_across_workers"
            not in request.deployment.model_fields_set
        )
        assert request.deployment.distributed_inference_across_workers is None

    preview = await pd_modes.resolve_pd_deployment(None, ctx, request)
    assert preview.status == "satisfied", preview.reasons
    assert preview.preview_token

    update = ModelUpdate.model_validate(
        {
            **draft,
            "pd_plan_commit": {
                **preview.commit_context.model_dump(),
                "preview_token": preview.preview_token,
            },
        }
    )
    plan = await models._confirm_pd_model_update(None, ctx, stored, update)
    assert plan.router == "MindIE-Motor"
    assert seen_distributed == [expected_distributed, expected_distributed]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'family,mode,command',
    [('vLLM', 'vllm-nixl', 'vllm serve'), ('SGLang', 'sglang-nixl', 'sglang serve')],
)
@pytest.mark.parametrize('independent', [False, True])
async def test_pd_recipe_uses_declared_family_and_keeps_backend_identity(
    family, mode, command, independent
):
    from gpustack.server.pd.launch_preview import build_role_launch_preview
    from gpustack.server.pd.mode_resolver import (
        PDResolutionContext,
        load_pd_deployment_resolution,
        resolution_can_commit,
    )
    from tests.pd_role_catalog import role_catalog

    draft = deployment()
    draft.disaggregation = DisaggregationSpec(mode=mode, topology='pd', vendor='nvidia')
    draft.image_name = None
    draft.backend = family if independent else 'vendor'
    if independent:
        for role in draft.roles[:2]:
            role.backend = 'vendor'
            role.backend_version = '99.0.0'
    backend = InferenceBackend(
        backend_name='vendor',
        backend_family=family,
        default_version='0.0.1',
        default_entrypoint=command,
        version_configs=VersionConfigDict(
            root={
                '0.0.1': {
                    'image_name': 'example/vendor:nightly',
                    'custom_framework': 'cuda',
                },
                '99.0.0': {
                    'image_name': 'example/vendor:pinned',
                    'custom_framework': 'cuda',
                },
            }
        ),
    )
    context = PDResolutionContext(
        workers_by_cluster={1: []},
        backends_by_scope={
            ('vendor', 7): backend,
            ('vendor', 8): InferenceBackend(backend_name='vendor'),
        },
        overrides=[],
        role_catalog=role_catalog(),
    )
    result = await load_pd_deployment_resolution(
        object(), draft, owner_principal_id=7, cluster_id=1, resolution_context=context
    )
    assert result.plan is not None, result.reasons
    assert resolution_can_commit(result)
    for name in ('prefill', 'decode'):
        resolved = result.plan.roles[name]
        assert resolved.backend == 'vendor'
        assert resolved.backend_version == ('99.0.0' if independent else '0.0.1')
        assert resolved.image_name == (
            'example/vendor:pinned' if independent else 'example/vendor:nightly'
        )
        assert '--enable-prompt-tokens-details' not in resolved.launch_preview
        assert '--enable-cache-report' not in resolved.launch_preview
        assert resolved.launch_preview[:2] == command.split()
        assert '--served-model-name' in resolved.launch_preview
        assert build_role_launch_preview(name, resolved, result.plan, draft) == (
            resolved.launch_preview
        )
        assert any(
            r.role == name and r.code == 'version_unconfirmed' for r in result.reasons
        )


@pytest.mark.asyncio
async def test_ascend_independent_prefill_probes_same_layout_before_save(monkeypatch):
    from gpustack.scheduler import scheduler
    from gpustack.server.pd import mode_resolver as resolver
    from tests.pd_role_catalog import role_catalog

    draft = deployment()
    draft.image_name = None
    draft.disaggregation = DisaggregationSpec(
        mode='vllm-ascend-mooncake', topology='pd', vendor='ascend'
    )
    for role in draft.roles[:2]:
        role.backend = 'vendor'
    backend = InferenceBackend(
        backend_name='vendor',
        owner_principal_id=7,
        backend_family='vLLM',
        version_configs=VersionConfigDict(
            root={'build': {'image_name': 'example/vendor:build'}}
        ),
    )
    context = resolver.PDResolutionContext(
        workers_by_cluster={},
        backends_by_scope={('vendor', 7): backend},
        overrides=[],
        role_catalog=role_catalog(),
    )
    monkeypatch.setattr(
        InferenceBackend, 'all_by_fields', AsyncMock(return_value=[backend])
    )
    read = AsyncMock(return_value=SimpleNamespace(model_type='qwen3'))
    monkeypatch.setattr(scheduler, 'get_pretrained_config_with_workers', read)
    scope = dict(owner_principal_id=7, cluster_id=None)
    preview = await resolver.load_pd_deployment_resolution(
        None, draft, resolution_context=context, **scope
    )
    assert preview.plan is not None, preview.reasons
    connector = preview.plan.mode_spec.role('prefill').connector
    assert connector['kv_connector'] == 'MooncakeConnectorV1'
    probe = await resolver.prepare_pd_plan_probe(None, draft, **scope)
    assert probe.layout_config is read.return_value
    assert [call.kwargs['backend_family'] for call in read.await_args_list] == [
        'vLLM',
        'vLLM',
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'pin,available,second_vendor,expected',
    [
        (None, ['amd', 'nv'], 'AMD', ('nv', 'nv')),
        ('nv', ['amd', 'nv'], 'AMD', ('nv', 'nv')),
        ('amd', ['amd', 'nv'], 'AMD', None),
        (None, ['amd'], 'AMD', None),
        (None, ['amd', 'nv'], 'NVIDIA', ('amd', 'nv')),
    ],
)
async def test_pd_independent_versions_follow_role_frameworks(
    pin, available, second_vendor, expected
):
    from gpustack.server.pd import mode_resolver as resolver
    from tests.pd_role_catalog import role_catalog

    draft = deployment()
    draft.image_name = None
    draft.backend = 'vendor-custom'
    draft.roles[1].backend_version = pin
    draft.roles[1].worker_selector = {'pool': 'nv'}
    configs = {
        'amd': {'image_name': 'example/engine:amd', 'custom_framework': 'rocm'},
        'nv': {'image_name': 'example/engine:nv', 'built_in_frameworks': ['cuda']},
    }
    backend = InferenceBackend(
        backend_name=draft.backend,
        backend_family='vLLM',
        default_version='amd',
        version_configs=VersionConfigDict(
            root={key: configs[key] for key in available}
        ),
    )
    workers = [
        SimpleNamespace(
            name=pool,
            worker_version=resolver.__version__,
            labels={'pool': pool},
            status=SimpleNamespace(
                gpu_devices=[
                    SimpleNamespace(vendor=vendor, type=framework, runtime_version=None)
                ],
                kernel=SimpleNamespace(name='Linux', architecture='x86_64'),
                pd_execution_versions=[1],
                pd_execution_features=['frozen_backend_family'],
            ),
        )
        for pool, vendor, framework in [
            ('nv', 'NVIDIA', 'cuda'),
            ('amd', second_vendor, 'rocm'),
        ]
    ]
    context = resolver.PDResolutionContext(
        workers_by_cluster={1: workers},
        backends_by_scope={(draft.backend, 7): backend},
        overrides=[],
        role_catalog=role_catalog(),
    )
    result = await resolver.load_pd_deployment_resolution(
        object(), draft, owner_principal_id=7, cluster_id=1, resolution_context=context
    )
    assert backend.default_version == 'amd'
    assert list(backend.version_configs.root) == available
    assert draft.backend_version is None
    if expected is None:
        assert result.plan is None
        assert result.status == 'mismatch'
        assert not resolver.resolution_can_commit(result)
        if pin:
            assert result.reasons[0].role == 'decode'
            assert result.reasons[0].code == 'version_not_found'
        return
    assert result.plan is not None, result.reasons
    assert resolver.resolution_can_commit(result)
    for name, version in zip(('prefill', 'decode'), expected):
        assert result.plan.roles[name].backend_version == version
        assert result.plan.roles[name].image_name == configs[version]['image_name']


@pytest.mark.parametrize('family', [None, 'SGLang'])
def test_pd_recipe_rejects_missing_or_incompatible_engine_family(family):
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    draft = deployment()
    draft.roles[1].backend = 'vendor'
    backend = InferenceBackend(backend_name='vendor', backend_family=family)
    result = resolve_pd_deployment(draft, {'nvidia'}, {'vendor': backend}, {})
    assert result.plan is None
    assert result.reasons[0].code == 'invalid_roles'
    assert 'vendor' in result.reasons[0].message
    assert 'backend_families is required' not in result.reasons[0].message


def test_compatible_vllm_role_cannot_override_the_nixl_transport():
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    draft = deployment()
    draft.backend = 'vendor'
    draft.roles[0].backend_parameters = [
        '--kv-transfer-config',
        '{"kv_connector":"Different","kv_role":"kv_producer"}',
    ]
    backend = InferenceBackend(backend_name='vendor', backend_family='vLLM')
    result = resolve_pd_deployment(draft, {'nvidia'}, {'vendor': backend}, {})
    assert result.plan is None
    assert result.reasons[0].code == 'invalid_connector_override'


def test_custom_image_needs_confirmation_and_can_commit():
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    draft = deployment()
    draft.image_name = "registry.example/custom-vllm:dev"

    result = resolve_pd_deployment(draft, {"nvidia"}, {}, {})
    assert result.status == "needs_confirmation", result.reasons
    assert result.plan is not None
    assert resolution_can_commit(result)
    version_reasons = [r for r in result.reasons if r.code == "version_unconfirmed"]
    assert version_reasons
    for reason in version_reasons:
        assert "revision" not in reason.message.lower()


def test_version_above_closed_upper_bound_needs_confirmation():
    from gpustack.schemas.models import ModelSpecBase
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    # sgl-router 0.2.0 against a closed "0.1.0" router requirement produces version_unverified_range.
    closed_sglang_catalog = load_pd_mode_catalog().model_copy(deep=True)
    sglang_recipe = next(
        recipe
        for recipe in closed_sglang_catalog.recipes["sglang-mooncake"]
        if recipe.topology == "pd" and recipe.router == "sgl-router"
    )
    sglang_recipe.requires["router"] = "0.1.0"
    sglang_draft = ModelSpecBase.model_validate(
        {
            "name": "sglang-newer",
            "source": "local_path",
            "local_path": "/model",
            "backend": "SGLang",
            "backend_version": "0.5.24",
            "disaggregation": {"mode": "sglang-mooncake", "topology": "pd"},
            "roles": [
                {"name": "prefill"},
                {"name": "decode"},
                {"name": "router", "backend": "sgl-router"},
            ],
        }
    )
    runner = SimpleNamespace(
        service_version="0.5.24",
        platform="linux/amd64",
        docker_image="example/sglang:0.5.24",
        image_manifest_digest="sha256:" + "b" * 64,
        dependencies={"mooncake-transfer-engine": "1.0.0", "sgl-router": "0.2.0"},
        bundles=[
            {
                "name": "sgl-router",
                "version": "0.2.0",
                "entrypoint": "/usr/local/bin/sgl-router",
                "launch_mode": "native_binary",
                "args": [],
                "cli_flags": [
                    "--host",
                    "--port",
                    "--model-id",
                    "--no-tokenizer",
                    "--worker-urls",
                ],
            }
        ],
    )
    result = resolve_pd_deployment(
        sglang_draft,
        {"nvidia"},
        {},
        {"SGLang": [runner]},
        catalog=closed_sglang_catalog,
    )
    assert result.status == "needs_confirmation", result.reasons
    assert result.plan is not None
    assert resolution_can_commit(result)
    upper_reasons = [r for r in result.reasons if r.code == "version_unverified_range"]
    assert upper_reasons
    for reason in upper_reasons:
        assert "revision" not in reason.message.lower()

    # Closed range on vLLM recipe: version exceeding upper bound produces version_unverified_range.
    catalog = load_pd_mode_catalog().model_copy(deep=True)
    vllm_recipe = next(
        recipe
        for recipe in catalog.recipes["vllm-nixl"]
        if recipe.topology == "pd" and recipe.router == "vLLM Router"
    )
    vllm_recipe.requires = {
        "prefill": ">=0.30.0,<=0.32.0",
        "decode": ">=0.30.0,<=0.32.0",
    }
    vllm_draft = deployment()
    vllm_draft.image_name = None
    vllm_draft.backend_version = "0.33.0"
    vllm_runner = SimpleNamespace(
        service_version="0.33.0",
        docker_image="example/vllm:0.33.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "c" * 64,
        dependencies={"nixl-cu12": "1", "vllm-router": "0.1.17"},
        bundles=[
            {
                "name": "vllm-router",
                "version": "0.1.17",
                "entrypoint": "/usr/local/bin/vllm-router",
                "args": [],
                "launch_mode": "native_binary",
                "cli_flags": ["--enable-igw"],
            }
        ],
    )
    multi = resolve_pd_deployment(
        vllm_draft, {"nvidia"}, {}, {"vLLM": [vllm_runner]}, catalog=catalog
    )
    assert multi.status == "needs_confirmation", multi.reasons
    assert multi.plan is not None
    assert resolution_can_commit(multi)
    assert any(r.code == "version_unverified_range" for r in multi.reasons)


def test_version_below_lower_bound_needs_confirmation_and_missing_connector_mismatches():
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    draft = deployment()
    draft.image_name = None
    draft.backend_version = "0.25.0"
    old_runner = SimpleNamespace(
        service_version="0.25.0",
        docker_image="example/vllm:0.25.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "d" * 64,
        dependencies={"nixl-cu12": "1", "vllm-router": "0.1.17"},
        bundles=[
            {
                "name": "vllm-router",
                "version": "0.1.17",
                "entrypoint": "/usr/local/bin/vllm-router",
                "args": [],
                "launch_mode": "native_binary",
                "cli_flags": ["--enable-igw"],
            }
        ],
    )
    result = resolve_pd_deployment(draft, {"nvidia"}, {}, {"vLLM": [old_runner]})
    # L3 non-blocking: version below lower bound produces needs_confirmation with a runnable plan.
    assert result.status == "needs_confirmation"
    assert result.plan is not None
    assert resolution_can_commit(result)
    assert any(r.code == "version_mismatch" for r in result.reasons)

    # Connector dependency missing yields a runnable plan with mismatch + can_commit=True.
    draft.backend_version = "0.33.0"
    missing_dep_runner = SimpleNamespace(
        service_version="0.33.0",
        docker_image="example/vllm:0.33.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "e" * 64,
        dependencies={"vllm-router": "0.1.17"},
        dependency_probe={
            "schema_version": 1,
            "status": "complete",
            "checked": ["nixl", "nixl-cu12", "nixl-cu13"],
            "image_manifest_digest": "sha256:" + "e" * 64,
            "platform": "linux/amd64",
            "mapping_digest": "fixture",
            "source_revision": "fixture",
        },
        bundles=[
            {
                "name": "vllm-router",
                "version": "0.1.17",
                "entrypoint": "/usr/local/bin/vllm-router",
                "args": [],
                "launch_mode": "native_binary",
                "cli_flags": ["--enable-igw"],
            }
        ],
    )
    dep_result = resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [missing_dep_runner]}
    )
    assert dep_result.status == "mismatch"
    assert dep_result.plan is not None
    assert resolution_can_commit(dep_result)
    assert any(r.code == "connector_dependency_missing" for r in dep_result.reasons)


def test_physical_impossibility_blocks_commit_with_no_plan():
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    # No engine runner and no custom image -> artifact is None -> plan=None, can_commit=False.
    no_engine = deployment()
    no_engine.image_name = None
    result = resolve_pd_deployment(no_engine, {"nvidia"}, {}, {})
    assert result.plan is None
    assert result.status == "mismatch"
    assert not resolution_can_commit(result)
    assert any(r.code == "image_unresolved" for r in result.reasons)

    # MindIE-Motor without any compatible published image and no custom image -> plan=None.
    motor_draft = deployment(backend="MindIE-Motor")
    motor_draft.image_name = None
    motor_draft.backend_version = "0.30.0"
    motor_draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd"
    )
    motor_result = resolve_pd_deployment(
        motor_draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
        router_platforms={"linux/arm64"},
    )
    assert motor_result.plan is None
    assert motor_result.status == "mismatch"
    assert not resolution_can_commit(motor_result)
    assert motor_result.reasons[0].code == "router_catalog_image_unavailable"


def test_available_features_reflects_actual_catalog_and_router_support():
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    # vllm-nixl with no published vLLM Router 0.1.18 image cannot enable kv_event_routing.
    empty_catalog = RoleImageCatalog(schema_version=1, images=[])
    nixl_draft = deployment()
    nixl_draft.image_name = None
    nixl_draft.backend_version = "0.32.0"
    nixl_res = resolve_pd_deployment(
        nixl_draft,
        {"nvidia"},
        {},
        {
            "vLLM": [
                SimpleNamespace(
                    backend="cuda",
                    backend_version="12.8",
                    service="vllm",
                    service_version="0.32.0",
                    platform="linux/amd64",
                    docker_image="gpustack/runner:cuda12.8-vllm0.32.0",
                    deprecated=False,
                    dependencies={"vllm-router": "0.1.17"},
                    bundles=None,
                    image_manifest_digest="sha256:" + "a" * 64,
                    image_index_digest=None,
                )
            ]
        },
        role_catalog=empty_catalog,
        router_platforms={"linux/amd64"},
    )
    assert nixl_res.plan is not None
    assert nixl_res.available_features == []

    # Ascend Mooncake with verified 0.30.0 runner + MindIE-Motor catalog supports kv_event_routing.
    ascend_draft = deployment()
    ascend_draft.image_name = None
    ascend_draft.backend_version = "0.30.0"
    ascend_draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd"
    )
    ascend_res = resolve_pd_deployment(
        ascend_draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        router_platforms={"linux/arm64"},
        conductor_platforms={"linux/arm64"},
    )
    assert ascend_res.plan is not None
    assert ascend_res.available_features == ["kv_event_routing"]


def test_preview_token_requires_explicit_resolution_without_global_fallback(
    config, monkeypatch
):
    from gpustack.server.pd import mode_resolver as resolver

    assert not hasattr(resolver, "_PLAN_RESOLUTIONS")
    monkeypatch.setattr(resolver.time, "time", lambda: 1000)
    model = deployment()
    resolved = resolver.resolve_pd_deployment(model, {"nvidia"}, {}, {})
    plan = resolved.plan

    with pytest.raises(TypeError):
        resolver.prepare_pd_preview_token(
            model, plan, owner_principal_id=1, cluster_id=2
        )
    with pytest.raises(ValueError, match="resolution is required"):
        resolver.prepare_pd_preview_token(
            model, plan, owner_principal_id=1, cluster_id=2, resolution=None
        )
    token = resolver.prepare_pd_preview_token(
        model, plan, owner_principal_id=1, cluster_id=2, resolution=resolved
    )
    with pytest.raises(ValueError, match="resolution is required"):
        resolver.verify_pd_preview_token(
            token, model, plan, owner_principal_id=1, cluster_id=2, resolution=None
        )


@pytest.mark.asyncio
async def test_load_pd_deployment_resolution_handles_invalid_conductor_selector(
    monkeypatch,
):
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd import mode_resolver as resolver

    draft = deployment()
    draft.roles.append(RoleSpec(name="kv-conductor", replicas=1))
    monkeypatch.setattr(resolver.Worker, "all_by_fields", AsyncMock(return_value=[]))
    monkeypatch.setattr(resolver, "_visible_pd_backends", AsyncMock(return_value={}))
    monkeypatch.setattr(
        resolver.RunnerOverrideEntry, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        resolver,
        "active_role_images",
        AsyncMock(return_value=SimpleNamespace(images=[])),
    )

    real_workers_for_role = resolver._workers_for_role

    def fail_on_conductor(model_spec, role, workers):
        if role.name == "kv-conductor":
            raise ValueError("Invalid GPU selector on kv-conductor")
        return real_workers_for_role(model_spec, role, workers)

    monkeypatch.setattr(resolver, "_workers_for_role", fail_on_conductor)

    result = await resolver.load_pd_deployment_resolution(
        None, draft, owner_principal_id=1, cluster_id=2
    )
    assert result.plan is None
    assert result.status == "mismatch"
    assert result.reasons[0].code == "invalid_gpu_selector"
    assert "kv-conductor" in result.reasons[0].message


def test_motor_in_memory_definition_provides_common_parameters_without_db_rows():
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from tests.pd_role_catalog import role_catalog

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd"
    )
    result = resolve_pd_deployment(
        draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        role_catalog=role_catalog(),
        router_platforms={"linux/arm64"},
        conductor_platforms={"linux/arm64"},
    )
    assert result.status == "satisfied", result.reasons
    flags = set(result.plan.roles["router"].common_parameters)
    assert {"--log-level", "--kv-affinity-hit-rate-threshold"} <= flags


def test_custom_router_image_across_vllm_pd_epd_and_kv_events():
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    runner = SimpleNamespace(
        service_version="0.33.0",
        docker_image="example/vllm-runner:0.33.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "1" * 64,
        dependencies={"nixl-cu12": "1", "mooncake-transfer-engine": "0.3.9"},
        bundles=[],
    )

    # 1. vLLM P/D with custom Router image -> needs_confirmation + kv_event_routing available
    pd_draft = deployment(
        backend="vLLM Router", image_name="example/custom-vllm-router:dev"
    )
    pd_draft.image_name = None
    pd_draft.backend_version = "0.33.0"
    pd_res = resolve_pd_deployment(pd_draft, {"nvidia"}, {}, {"vLLM": [runner]})
    assert pd_res.status == "needs_confirmation", pd_res.reasons
    assert pd_res.plan is not None
    assert resolution_can_commit(pd_res)
    assert "kv_event_routing" in pd_res.available_features
    assert pd_res.plan.roles["router"].image_name == "example/custom-vllm-router:dev"
    assert pd_res.plan.roles["router"].image_source == "role"

    # 2. vLLM P/D KV Events with custom Router image -> stock discovery + needs_confirmation
    pd_ev_draft = pd_draft.model_copy(
        update={
            "disaggregation": DisaggregationSpec(
                mode="vllm-nixl", topology="pd", features=["kv_event_routing"]
            )
        }
    )
    pd_ev_res = resolve_pd_deployment(pd_ev_draft, {"nvidia"}, {}, {"vLLM": [runner]})
    assert pd_ev_res.status == "needs_confirmation", pd_ev_res.reasons
    assert pd_ev_res.plan is not None
    assert not any(r.code == "router_kv_events_unverified" for r in pd_ev_res.reasons)
    assert "kv_event_routing" in pd_ev_res.plan.roles["router"].capabilities
    prefill = pd_ev_res.plan.roles["prefill"]
    assert "--enable-scale-out" in prefill.required_args
    assert "sha256_cbor" in prefill.required_args
    assert prefill.required_env.get("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES") == "0"
    assert "kv_events_replay" in {p.name for p in prefill.ports}

    # 3. vLLM E/P/D KV Events with custom Router image -> stock discovery + needs_confirmation
    epd_ev_draft = pd_draft.model_copy(
        update={
            "meta": {"input_modalities": ["image"]},
            "roles": [RoleSpec(name="encoder"), *pd_draft.roles],
            "disaggregation": DisaggregationSpec(
                mode="vllm-nixl", topology="epd", features=["kv_event_routing"]
            ),
        }
    )
    epd_ev_res = resolve_pd_deployment(epd_ev_draft, {"nvidia"}, {}, {"vLLM": [runner]})
    assert epd_ev_res.status == "needs_confirmation", epd_ev_res.reasons
    assert epd_ev_res.plan is not None
    codes = {r.code for r in epd_ev_res.reasons}
    assert "epd_native_router_required" not in codes
    assert "router_kv_events_unverified" not in codes
    assert "--enable-scale-out" in epd_ev_res.plan.roles["prefill"].required_args


@pytest.mark.parametrize("mode", ["sglang-mooncake", "sglang-nixl"])
def test_custom_router_image_sgl_router_pd_and_kv_events_and_smg(mode):
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    dep = "mooncake-transfer-engine" if mode == "sglang-mooncake" else "nixl-cu12"
    runner = SimpleNamespace(
        service_version="0.5.23",
        docker_image="example/sglang-runner:0.5.23",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "3" * 64,
        dependencies={dep: "1"},
        bundles=[],
    )
    draft = deployment(backend="sgl-router", image_name="example/custom-sgl-router:dev")
    draft.backend = "SGLang"
    draft.image_name = None
    draft.backend_version = "0.5.23"
    draft.disaggregation = DisaggregationSpec(mode=mode, topology="pd")

    res = resolve_pd_deployment(draft, {"nvidia"}, {}, {"SGLang": [runner]})
    assert res.status == "needs_confirmation", res.reasons
    assert res.plan is not None
    assert resolution_can_commit(res)
    assert res.plan.router == "sgl-router"
    assert not any(r.code == "sglang_router_bundle_unverified" for r in res.reasons)
    assert "kv_event_routing" in res.available_features

    ev_draft = draft.model_copy(
        update={
            "disaggregation": DisaggregationSpec(
                mode=mode, topology="pd", features=["kv_event_routing"]
            )
        }
    )
    ev_res = resolve_pd_deployment(ev_draft, {"nvidia"}, {}, {"SGLang": [runner]})
    assert ev_res.status == "needs_confirmation", ev_res.reasons
    assert ev_res.plan is not None
    assert ev_res.plan.router == "sgl-router"
    assert "kv_event_routing" in ev_res.plan.roles["router"].capabilities
    assert "--tokenizer-path" in ev_res.plan.roles["router"].required_args
    assert (
        "--cache-affinity-min-matched-tokens"
        not in ev_res.plan.roles["router"].required_args
    )

    smg_draft = deployment(
        backend="SGLang Model Gateway", image_name="example/custom-smg:dev"
    )
    smg_draft.backend = "SGLang"
    smg_draft.image_name = None
    smg_draft.backend_version = "0.5.23"
    smg_draft.disaggregation = DisaggregationSpec(mode=mode, topology="pd")
    smg_res = resolve_pd_deployment(smg_draft, {"nvidia"}, {}, {"SGLang": [runner]})
    assert smg_res.status == "needs_confirmation", smg_res.reasons
    assert smg_res.plan is not None
    assert smg_res.plan.router == "SGLang Model Gateway"


def test_custom_router_image_mindie_motor_pd_kv_events_and_optional_run_command():
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )
    from tests.pd_role_catalog import role_catalog

    runner = _ascend_030_runner(_ASCEND_030_MANIFEST)
    draft = deployment(
        backend="MindIE-Motor",
        image_name="example/custom-motor:dev",
        run_command="python3 -m my_motor.coordinator --verbose",
    )
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd"
    )

    res = resolve_pd_deployment(
        draft,
        {"ascend"},
        {},
        {"vLLM": [runner]},
        role_catalog=role_catalog(),
        router_platforms={"linux/arm64"},
        conductor_platforms={"linux/arm64"},
    )
    assert res.status == "needs_confirmation", res.reasons
    assert res.plan is not None
    assert resolution_can_commit(res)
    assert not any(r.code == "motor_artifact_unverified" for r in res.reasons)
    assert "kv_event_routing" in res.available_features
    router = res.plan.roles["router"]
    assert router.entrypoint == ["python3", "-m", "my_motor.coordinator", "--verbose"]
    assert router.run_command == "python3 -m my_motor.coordinator --verbose"
    assert router.command_source == "role"
    assert router.launch_preview[:4] == [
        "python3",
        "-m",
        "my_motor.coordinator",
        "--verbose",
    ]

    # KV Events enabled with custom MindIE-Motor image + run_command
    ev_draft = draft.model_copy(
        update={
            "disaggregation": DisaggregationSpec(
                mode="vllm-ascend-mooncake",
                topology="pd",
                features=["kv_event_routing"],
            )
        }
    )
    ev_res = resolve_pd_deployment(
        ev_draft,
        {"ascend"},
        {},
        {"vLLM": [runner]},
        role_catalog=role_catalog(),
        router_platforms={"linux/arm64"},
        conductor_platforms={"linux/arm64"},
    )
    assert ev_res.status == "needs_confirmation", ev_res.reasons
    assert ev_res.plan is not None
    assert ev_res.plan.roles["kv-conductor"].image_name == "example/custom-motor:dev"
    assert ev_res.plan.roles["kv-conductor"].image_source == "role"

    # Without custom image_name, run_command on managed MindIE-Motor is still rejected
    managed_draft = deployment(
        backend="MindIE-Motor", run_command="python3 -m my_motor.coordinator"
    )
    managed_draft.image_name = None
    managed_draft.backend_version = "0.30.0"
    managed_draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd"
    )
    rejected = resolve_pd_deployment(
        managed_draft,
        {"ascend"},
        {},
        {"vLLM": [runner]},
        role_catalog=role_catalog(),
        router_platforms={"linux/arm64"},
    )
    assert rejected.plan is None
    assert rejected.reasons[0].code == "motor_command_managed"


def test_custom_managed_router_accepts_optional_run_command_and_rejects_without_image():
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    runner = SimpleNamespace(
        service_version="0.33.0",
        docker_image="example/vllm-runner:0.33.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "1" * 64,
        dependencies={"nixl-cu12": "1"},
        bundles=[],
    )
    command = (
        "/opt/bin/my-vllm-router --custom-flag 42 "
        "--label=\"it's\" --template=\"text --host other\""
    )
    draft = deployment(
        backend="vLLM Router",
        image_name="example/custom-vllm-router:dev",
        run_command=command,
    )
    draft.image_name = None
    draft.backend_version = "0.33.0"
    res = resolve_pd_deployment(draft, {"nvidia"}, {}, {"vLLM": [runner]})
    assert res.status == "needs_confirmation", res.reasons
    assert res.plan is not None
    router = res.plan.roles["router"]
    assert router.entrypoint is None
    assert router.run_command == command
    assert router.command_source == "role"
    assert "--vllm-pd-disaggregation" in router.required_args
    assert router.launch_preview[:5] == [
        "/opt/bin/my-vllm-router",
        "--custom-flag",
        "42",
        "--label=it's",
        "--template=text --host other",
    ]
    assert "--vllm-pd-disaggregation" in router.launch_preview

    # Conflicting platform flag is rejected
    bad = deployment(
        backend="vLLM Router",
        image_name="example/custom-vllm-router:dev",
        run_command="/opt/bin/my-vllm-router --host 0.0.0.0",
    )
    bad.image_name = None
    bad.backend_version = "0.33.0"
    bad_res = resolve_pd_deployment(bad, {"nvidia"}, {}, {"vLLM": [runner]})
    assert bad_res.plan is None
    assert bad_res.reasons[0].code == "router_command_conflict"

    # Without custom image_name, run_command on managed router is still rejected
    no_img = deployment(
        backend="vLLM Router",
        run_command="/opt/bin/my-vllm-router --custom-flag 42",
    )
    no_img.image_name = None
    no_img.backend_version = "0.33.0"
    no_img_res = resolve_pd_deployment(no_img, {"nvidia"}, {}, {"vLLM": [runner]})
    assert no_img_res.plan is None
    assert no_img_res.reasons[0].code == "managed_router_command_override"


def test_conductor_custom_run_command_with_bind_placeholders_and_env():
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd.conductor_resolution import configured_conductor_plan
    from gpustack.validation.pd.effective import PDRoleConflict

    role = RoleSpec(
        name="kv-conductor",
        backend="Custom",
        image_name="example/conductor:custom",
        run_command="my-conductor --listen {{worker_ip}}:{{port}} --verbose",
        backend_parameters=["--custom-opt", "99"],
        env={"BIND_ADDR": "{{worker_ip}}:{{port}}", "RUST_LOG": "debug"},
    )
    plan = configured_conductor_plan(deployment(), role)
    assert plan.entrypoint == [
        "my-conductor",
        "--listen",
        "{{worker_ip}}:{{port}}",
        "--verbose",
    ]
    assert plan.run_command == "my-conductor --listen {{worker_ip}}:{{port}} --verbose"
    assert plan.command_source == "role"
    assert plan.backend_parameters == ["--custom-opt", "99"]
    assert plan.env == {"BIND_ADDR": "{{worker_ip}}:{{port}}", "RUST_LOG": "debug"}

    # Disallowed placeholders in command or env are still rejected
    bad_cmd = role.model_copy(
        update={"run_command": "my-conductor --model {{model_path}}"}
    )
    with pytest.raises(PDRoleConflict) as exc:
        configured_conductor_plan(deployment(), bad_cmd)
    assert exc.value.reason.code == "conductor_argument_invalid"

    bad_env = role.model_copy(update={"env": {"MODEL": "{{model_path}}"}})
    with pytest.raises(PDRoleConflict) as exc:
        configured_conductor_plan(deployment(), bad_env)
    assert exc.value.reason.code == "conductor_env_invalid"


def test_custom_transport_with_mindie_motor_and_kv_conductor():
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    draft = deployment(
        backend="MindIE-Motor",
        image_name="example/custom-motor:dev",
    )
    draft.image_name = "example/vllm-engine:dev"
    draft.disaggregation = DisaggregationSpec(mode="custom", topology="pd")
    draft.roles.append(
        RoleSpec(
            name="kv-conductor",
            run_command="my-conductor --listen {{worker_ip}}:{{port}} --mode custom",
            backend_parameters=["--custom-limit", "10"],
            env={"CONDUCTOR_BIND": "{{worker_ip}}:{{port}}"},
            resources={"cpu": 2, "memory": 1 << 30},
            worker_selector={"pool": "cpu"},
        )
    )

    result = resolve_pd_deployment(draft, {"ascend"}, {}, {})
    assert result.status == "satisfied", result.reasons
    assert result.plan is not None
    router = result.plan.roles["router"]
    assert router.backend == "MindIE-Motor"
    assert router.image_name == "example/custom-motor:dev"
    assert router.entrypoint == ["python3", "-m", "motor.coordinator.main"]
    assert router.launch_preview == ["python3", "-m", "motor.coordinator.main"]

    conductor = result.plan.roles["kv-conductor"]
    assert conductor.image_name == "example/custom-motor:dev"
    assert conductor.entrypoint == [
        "my-conductor",
        "--listen",
        "{{worker_ip}}:{{port}}",
        "--mode",
        "custom",
    ]
    assert conductor.backend_parameters == ["--custom-limit", "10"]
    assert conductor.env == {"CONDUCTOR_BIND": "{{worker_ip}}:{{port}}"}
    assert conductor.resources.cpu == 2
    assert conductor.resources.memory == 1 << 30
    assert conductor.launch_preview == [
        "my-conductor",
        "--mode",
        "custom",
        "--custom-limit",
        "10",
    ]

    # Non-MindIE-Motor router in custom mode rejects kv-conductor
    rejected_draft = deployment(
        backend="Custom",
        image_name="example/other-router:dev",
        run_command="other-router --port {{port}}",
    )
    rejected_draft.image_name = "example/vllm-engine:dev"
    rejected_draft.disaggregation = DisaggregationSpec(mode="custom", topology="pd")
    rejected_draft.roles.append(RoleSpec(name="kv-conductor"))
    rejected = resolve_pd_deployment(rejected_draft, {"ascend"}, {}, {})
    assert rejected.plan is None
    assert rejected.status == "mismatch"


def test_resolution_reasons_populate_structured_params():
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd.conductor_resolution import configured_conductor_plan
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from gpustack.validation.pd.effective import PDRoleConflict

    # 1. version_mismatch
    draft = deployment()
    draft.image_name = None
    draft.backend_version = "0.25.0"
    old_runner = SimpleNamespace(
        service_version="0.25.0",
        docker_image="example/vllm:0.25.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "d" * 64,
        dependencies={"nixl-cu12": "1", "vllm-router": "0.1.17"},
        bundles=[
            {
                "name": "vllm-router",
                "version": "0.1.17",
                "entrypoint": "/usr/local/bin/vllm-router",
                "args": [],
                "launch_mode": "native_binary",
                "cli_flags": ["--enable-igw"],
            }
        ],
    )
    mismatch_res = resolve_pd_deployment(draft, {"nvidia"}, {}, {"vLLM": [old_runner]})
    vm_reason = next(r for r in mismatch_res.reasons if r.code == "version_mismatch")
    assert vm_reason.params == {"version": "0.25.0", "constraint": ">=0.27.1"}

    # 2. version_unverified_range
    catalog = load_pd_mode_catalog().model_copy(deep=True)
    vllm_recipe = next(
        recipe
        for recipe in catalog.recipes["vllm-nixl"]
        if recipe.topology == "pd" and recipe.router == "vLLM Router"
    )
    vllm_recipe.requires = {
        "prefill": ">=0.30.0,<=0.32.0",
        "decode": ">=0.30.0,<=0.32.0",
    }
    upper_draft = deployment()
    upper_draft.image_name = None
    upper_draft.backend_version = "0.33.0"
    upper_runner = SimpleNamespace(
        service_version="0.33.0",
        docker_image="example/vllm:0.33.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "c" * 64,
        dependencies={"nixl-cu12": "1", "vllm-router": "0.1.17"},
        bundles=[
            {
                "name": "vllm-router",
                "version": "0.1.17",
                "entrypoint": "/usr/local/bin/vllm-router",
                "args": [],
                "launch_mode": "native_binary",
                "cli_flags": ["--enable-igw"],
            }
        ],
    )
    upper_res = resolve_pd_deployment(
        upper_draft, {"nvidia"}, {}, {"vLLM": [upper_runner]}, catalog=catalog
    )
    uv_reason = next(
        r for r in upper_res.reasons if r.code == "version_unverified_range"
    )
    assert uv_reason.params == {
        "version": "0.33.0",
        "constraint": ">=0.30.0,<=0.32.0",
    }

    # 3. connector_dependency_missing & connector_dependency_unconfirmed
    dep_draft = deployment()
    dep_draft.image_name = None
    dep_draft.backend_version = "0.33.0"
    missing_dep_runner = SimpleNamespace(
        service_version="0.33.0",
        docker_image="example/vllm:0.33.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "e" * 64,
        dependencies={"vllm-router": "0.1.17"},
        dependency_probe={
            "schema_version": 1,
            "status": "complete",
            "checked": ["nixl", "nixl-cu12", "nixl-cu13"],
            "image_manifest_digest": "sha256:" + "e" * 64,
            "platform": "linux/amd64",
            "mapping_digest": "fixture",
            "source_revision": "fixture",
        },
        bundles=[
            {
                "name": "vllm-router",
                "version": "0.1.17",
                "entrypoint": "/usr/local/bin/vllm-router",
                "args": [],
                "launch_mode": "native_binary",
                "cli_flags": ["--enable-igw"],
            }
        ],
    )
    dep_res = resolve_pd_deployment(
        dep_draft, {"nvidia"}, {}, {"vLLM": [missing_dep_runner]}
    )
    dep_reason = next(
        r for r in dep_res.reasons if r.code == "connector_dependency_missing"
    )
    assert dep_reason.params == {"transport": "NIXL"}

    unconfirmed_runner = SimpleNamespace(
        service_version="0.33.0",
        docker_image="example/vllm:0.33.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "f" * 64,
        dependencies={"vllm-router": "0.1.17"},
        bundles=[],
    )
    unconf_res = resolve_pd_deployment(
        dep_draft, {"nvidia"}, {}, {"vLLM": [unconfirmed_runner]}
    )
    unconf_reason = next(
        r for r in unconf_res.reasons if r.code == "connector_dependency_unconfirmed"
    )
    assert unconf_reason.params == {"transport": "NIXL"}

    # 5. feature_unavailable
    feat_draft = deployment()
    feat_draft.disaggregation = DisaggregationSpec(
        mode="vllm-nixl",
        topology="pd",
        features=["unknown_b", "unknown_a"],
    )
    feat_res = resolve_pd_deployment(
        feat_draft, {"nvidia"}, {}, {"vLLM": [upper_runner]}
    )
    feat_reason = next(r for r in feat_res.reasons if r.code == "feature_unavailable")
    assert feat_reason.params == {"features": "unknown_a, unknown_b"}

    # 6. conductor_argument_invalid & PDRoleConflict params forwarding
    bad_cmd_role = RoleSpec(
        name="kv-conductor",
        backend="Custom",
        image_name="example/conductor:custom",
        run_command="my-conductor --model {{model_path}}",
    )
    with pytest.raises(PDRoleConflict) as exc:
        configured_conductor_plan(deployment(), bad_cmd_role)
    assert exc.value.reason.code == "conductor_argument_invalid"
    assert exc.value.reason.params == {"variant": "placeholders"}

    # 7. conductor_feature_required variants and motor_events_engine_unverified re-wrap
    from gpustack.schemas.pd_mode_resolution import PDResolvedRole
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd.recipe_features import resolve_motor_conductor

    custom_recipe = load_pd_mode_catalog().recipes["custom"][0]
    with pytest.raises(PDRoleConflict) as custom_exc:
        resolve_motor_conductor(
            custom_recipe,
            [],
            {
                "router": PDResolvedRole(
                    backend="Custom",
                    command_source="role",
                )
            },
            deployment(),
            RoleSpec(name="kv-conductor"),
            role_catalog=RoleImageCatalog(schema_version=1, images=[]),
        )
    assert custom_exc.value.reason.code == "conductor_feature_required"
    assert custom_exc.value.reason.params == {"variant": "custom_transport"}

    motor_recipe = next(
        recipe
        for recipe in load_pd_mode_catalog().recipes["vllm-ascend-mooncake"]
        if recipe.topology == "pd" and recipe.router == "MindIE-Motor"
    )
    with pytest.raises(PDRoleConflict) as managed_exc:
        resolve_motor_conductor(
            motor_recipe,
            [],
            {},
            deployment(),
            RoleSpec(name="kv-conductor"),
            role_catalog=RoleImageCatalog(schema_version=1, images=[]),
        )
    assert managed_exc.value.reason.code == "conductor_feature_required"
    assert managed_exc.value.reason.params == {"variant": "managed"}

    with pytest.raises(PDRoleConflict) as motor_exc:
        resolve_motor_conductor(
            motor_recipe,
            ["kv_event_routing"],
            {
                "prefill": PDResolvedRole(
                    backend="vLLM",
                    backend_version="0.30.0",
                    command_source="recipe",
                    image_source="role",
                    artifact={"image_name": "example/custom-ascend:dev"},
                ),
                "decode": PDResolvedRole(
                    backend="vLLM",
                    backend_version="0.30.0",
                    command_source="recipe",
                    image_source="role",
                    artifact={"image_name": "example/custom-ascend:dev"},
                ),
            },
            deployment(),
            None,
            role_catalog=RoleImageCatalog(schema_version=1, images=[]),
            issues=None,
        )
    assert motor_exc.value.reason.code == "motor_events_engine_unverified"
    assert motor_exc.value.reason.params == {"variant": "official_image"}


def test_remaining_pd_reason_codes_populate_structured_params():
    from gpustack.schemas.models import RoleSpec
    from gpustack.schemas.pd_mode_resolution import PDResolvedRole
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd.conductor_resolution import (
        configured_conductor_plan,
        validate_conductor_role_inputs,
    )
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from gpustack.server.pd.recipe_features import _select_conductor_image
    from gpustack.server.pd.role_resolution import (
        _select_catalog_router_image,
        resolve_router_role,
    )
    from gpustack.validation.pd.effective import PDRoleConflict
    from tests.pd_role_catalog import role_catalog

    catalog = role_catalog()
    empty_catalog = RoleImageCatalog(schema_version=1, images=[])
    vllm_rev = load_pd_mode_catalog().recipes["vllm-nixl"][0]
    router_role = RoleSpec(name="router")

    # 1. router_catalog_image_unavailable (no_compatible, no_standalone, multiple)
    with pytest.raises(PDRoleConflict) as exc:
        _select_catalog_router_image(
            catalog,
            router_role,
            "vLLM Router",
            vllm_rev,
            "9.9.9",
            None,
            {"linux/amd64"},
            None,
            require_image=True,
            allow_bundle_fallback=False,
            preferred_platform=None,
            version_matches=None,
        )
    assert exc.value.reason.code == "router_catalog_image_unavailable"
    assert exc.value.reason.params == {
        "variant": "no_compatible",
        "router": "vLLM Router",
    }

    with pytest.raises(PDRoleConflict) as exc:
        _select_catalog_router_image(
            empty_catalog,
            router_role,
            "vLLM Router",
            vllm_rev,
            None,
            None,
            {"linux/amd64"},
            None,
            require_image=True,
            allow_bundle_fallback=False,
            preferred_platform=None,
            version_matches=None,
        )
    assert exc.value.reason.code == "router_catalog_image_unavailable"
    assert exc.value.reason.params == {
        "variant": "no_standalone",
        "router": "vLLM Router",
    }

    with pytest.raises(PDRoleConflict) as exc:
        _select_catalog_router_image(
            catalog,
            router_role,
            "vLLM Router",
            vllm_rev,
            "0.1.17",
            None,
            {"linux/amd64", "linux/arm64"},
            None,
            require_image=True,
            allow_bundle_fallback=False,
            preferred_platform=None,
            version_matches=None,
        )
    assert exc.value.reason.code == "router_catalog_image_unavailable"
    assert exc.value.reason.params == {
        "variant": "multiple",
        "router": "vLLM Router",
    }

    # 2. router_command_invalid (parse_error)
    bad_router_cmd = deployment(
        image_name="example/router:custom",
        run_command='vllm-router "unterminated',
    )
    with pytest.raises(PDRoleConflict) as exc:
        resolve_router_role(
            bad_router_cmd,
            bad_router_cmd.roles[-1],
            vllm_rev,
            "vLLM Router",
            PDResolvedRole(backend="vLLM", command_source="recipe"),
            issues=[],
            role_catalog=catalog,
        )
    assert exc.value.reason.code == "router_command_invalid"
    assert exc.value.reason.params == {
        "variant": "parse_error",
        "detail": exc.value.reason.message,
    }

    # 3. conductor_catalog_image_unavailable (no_compatible, no_published, multiple)
    motor_engine = [("vllm-ascend", "0.30.0", "a2")]
    with pytest.raises(PDRoleConflict) as exc:
        _select_conductor_image(catalog, None, {"linux/amd64"}, motor_engine)
    assert exc.value.reason.code == "conductor_catalog_image_unavailable"
    assert exc.value.reason.params == {"variant": "no_compatible"}

    with pytest.raises(PDRoleConflict) as exc:
        _select_conductor_image(empty_catalog, None, {"linux/arm64"}, motor_engine)
    assert exc.value.reason.code == "conductor_catalog_image_unavailable"
    assert exc.value.reason.params == {"variant": "no_published"}

    motor_img = next(img for img in catalog.images if img.motor is not None)
    second_motor_img = motor_img.model_copy(
        update={
            "platform": "linux/amd64",
            "manifest_digest": "sha256:" + "a" * 64,
        }
    )
    multi_conductor_catalog = RoleImageCatalog(
        schema_version=1, images=[motor_img, second_motor_img]
    )
    with pytest.raises(PDRoleConflict) as exc:
        _select_conductor_image(
            multi_conductor_catalog,
            None,
            {"linux/arm64", "linux/amd64"},
            motor_engine,
        )
    assert exc.value.reason.code == "conductor_catalog_image_unavailable"
    assert exc.value.reason.params == {"variant": "multiple"}

    # 4. conductor_image_invalid (blank, required)
    with pytest.raises(PDRoleConflict) as exc:
        validate_conductor_role_inputs(RoleSpec(name="kv-conductor", image_name="   "))
    assert exc.value.reason.code == "conductor_image_invalid"
    assert exc.value.reason.params == {"variant": "blank"}

    with pytest.raises(PDRoleConflict) as exc:
        validate_conductor_role_inputs(RoleSpec(name="kv-conductor", backend="Custom"))
    assert exc.value.reason.code == "conductor_image_invalid"
    assert exc.value.reason.params == {"variant": "required"}

    # 5. conductor_command_invalid (parse_error, executable_required)
    with pytest.raises(PDRoleConflict) as exc:
        configured_conductor_plan(
            deployment(),
            RoleSpec(
                name="kv-conductor",
                backend="Custom",
                image_name="example/conductor:custom",
                run_command='my-conductor "unterminated',
            ),
        )
    assert exc.value.reason.code == "conductor_command_invalid"
    assert exc.value.reason.params == {
        "variant": "parse_error",
        "detail": exc.value.reason.message,
    }

    with pytest.raises(PDRoleConflict) as exc:
        configured_conductor_plan(
            deployment(),
            RoleSpec(
                name="kv-conductor",
                backend="Custom",
                image_name="example/conductor:custom",
                run_command="--flag value",
            ),
        )
    assert exc.value.reason.code == "conductor_command_invalid"
    assert exc.value.reason.params == {"variant": "executable_required"}

    # 6. conductor_image_unavailable (router_image_required, missing)
    with pytest.raises(PDRoleConflict) as exc:
        configured_conductor_plan(
            deployment(),
            RoleSpec(name="kv-conductor"),
            inherited_router=PDResolvedRole(
                backend="MindIE-Motor", command_source="recipe"
            ),
        )
    assert exc.value.reason.code == "conductor_image_unavailable"
    assert exc.value.reason.params == {"variant": "router_image_required"}

    with pytest.raises(PDRoleConflict) as exc:
        configured_conductor_plan(deployment(), RoleSpec(name="kv-conductor"))
    assert exc.value.reason.code == "conductor_image_unavailable"
    assert exc.value.reason.params == {"variant": "missing"}

    # 7. invalid_roles (detail)
    bad_roles_draft = deployment()
    bad_roles_draft.roles = [RoleSpec(name="prefill")]
    bad_roles_res = resolve_pd_deployment(bad_roles_draft, {"nvidia"}, {}, {})
    invalid_roles_reason = next(
        r for r in bad_roles_res.reasons if r.code == "invalid_roles"
    )
    assert invalid_roles_reason.params == {"detail": invalid_roles_reason.message}


@pytest.mark.asyncio
async def test_invalid_gpu_selector_populates_detail_param():
    from gpustack.schemas.models import GPUSelector
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd.mode_resolver import (
        PDResolutionContext,
        load_pd_deployment_resolution,
    )

    draft = deployment()
    draft.gpu_selector = GPUSelector(gpu_ids=["invalid-gpu-id"])
    ctx = PDResolutionContext(
        workers_by_cluster={1: []},
        backends_by_scope={},
        overrides=[],
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    res = await load_pd_deployment_resolution(
        object(),
        draft,
        owner_principal_id=1,
        cluster_id=1,
        resolution_context=ctx,
    )
    reason = next(r for r in res.reasons if r.code == "invalid_gpu_selector")
    assert reason.params == {"detail": reason.message}
    assert reason.params["detail"]


def test_resolve_pd_deployment_skips_feature_probing_when_base_plan_is_none(
    monkeypatch,
):
    from gpustack.server.pd import mode_resolver as resolver

    real_resolve = resolver.resolve_pd_deployment
    calls = []

    def spy_resolve(*args, **kwargs):
        calls.append(kwargs)
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(resolver, "resolve_pd_deployment", spy_resolve)

    draft = deployment()
    draft.image_name = None
    draft.backend_version = "0.1.0"
    res = resolver.resolve_pd_deployment(draft, {"nvidia"}, {}, {"vLLM": []})

    assert res.plan is None
    assert res.available_features == []
    assert len(calls) == 1


@pytest.mark.parametrize(
    "legacy_skip,server,model,prefill,expected_reason",
    [
        (False, None, None, None, "invalid_configuration"),
        (False, None, "warn", None, "engine_validation_warning"),
        (False, "strict", "warn", None, "invalid_configuration"),
        (True, None, None, None, None),
        (True, "strict", None, None, "invalid_configuration"),
        (True, None, "strict", None, "invalid_configuration"),
        (True, None, None, "strict", "invalid_configuration"),
        (True, None, "warn", None, "engine_validation_warning"),
    ],
)
def test_resolved_pairing_respects_legacy_skip_and_explicit_policies(
    config, monkeypatch, legacy_skip, server, model, prefill, expected_reason
):
    from gpustack.server.pd.mode_resolver import (
        resolve_pd_deployment,
        resolution_can_commit,
    )

    monkeypatch.setattr(config, "scheduler_validation", server)
    draft = deployment()
    if legacy_skip:
        draft.env = {"GPUSTACK_SKIP_MODEL_EVALUATION": "1"}
    draft.roles[0].backend_parameters = ["--dtype=float16"]
    draft.roles[1].backend_parameters = ["--dtype=bfloat16"]
    draft.scheduler_validation = model
    draft.roles[0].scheduler_validation = prefill
    result = resolve_pd_deployment(draft, {"nvidia"}, {}, {})
    assert resolution_can_commit(result) is (expected_reason != "invalid_configuration")
    dtype_reasons = [
        reason.code for reason in result.reasons if "different dtype" in reason.message
    ]
    assert dtype_reasons == ([expected_reason] if expected_reason else [])
