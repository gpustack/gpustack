from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import BadRequestException, ConflictException
from gpustack.schemas.models import (
    ModelCreate,
    ModelSpecBase,
    PDCommitContext,
    PDModeEnum,
    PDPlanCommit,
)
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan
from gpustack.schemas.role_images import RoleImageCatalog
from gpustack.server.pd import (
    mode_resolver as pd_mode_resolver,
    plan_commit as pd_plan_commit,
)
from gpustack.server.pd.mode_resolver import (
    resolution_can_commit,
    resolve_pd_deployment,
)
from gpustack.validation.pd import _validate_legacy_pd_options


@pytest.fixture(autouse=True)
def _isolate_embedded_role_images(monkeypatch):
    # Bundled-router recipe tests exercise engine-image fallback when no
    # standalone router catalog is supplied; tests covering standalone router
    # images pass role_catalog explicitly.
    monkeypatch.setattr(
        'gpustack.schemas.role_images.embedded_role_images', lambda: None
    )


def _deployment(router=None):
    return ModelSpecBase.model_validate(
        {
            'name': 'model',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'SGLang',
            'backend_version': '0.5.23',
            'disaggregation': {'mode': 'sglang-nixl', 'topology': 'pd'},
            'roles': [
                {'name': 'prefill'},
                {'name': 'decode'},
                {'name': 'router', 'backend': router},
            ],
        }
    )


def _engine(**changes):
    return SimpleNamespace(
        **{
            'service_version': '0.5.23',
            'platform': 'linux/amd64',
            'docker_image': 'example/sglang:0.5.23',
            'image_manifest_digest': 'sha256:' + 'b' * 64,
            'dependencies': {
                'nixl': '1.0.0',
                'sgl-router': '0.1.0',
                'sglang-router': '0.5.23',
            },
            'bundles': [
                {
                    'name': 'sgl-router',
                    'version': '0.1.0',
                    'entrypoint': '/usr/local/bin/sgl-router',
                    'launch_mode': 'native_binary',
                    'args': [],
                    'cli_flags': [
                        '--host',
                        '--port',
                        '--model-id',
                        '--no-tokenizer',
                        '--worker-urls',
                    ],
                }
            ],
            **changes,
        }
    )


@pytest.mark.parametrize(
    "image_source,policy",
    [("runner", "strict"), ("runner", "warn"), ("role", "strict")],
)
@pytest.mark.parametrize(
    "version,categories,parameters,diagnostic",
    [
        ("0.5.21", ["llm"], ["--attn-dp-size=2", "--tp=2"], "0.5.22"),
        ("0.5.4", ["image"], [], "0.5.5"),
        (
            "0.5.23",
            ["llm"],
            ["--tp=2", "--dp=4", "--enable-dp-attention"],
            "must be divisible",
        ),
        ("1.0.0", ["llm"], ["--tp=2", "--dp=2", "--attn-dp-size=2"], "cannot combine"),
        ("1.0.0", ["llm"], ["--tp=2", "--attn-dp-size=4"], "must be divisible"),
    ],
    ids=["dpa", "diffusion", "legacy-attention", "dp-with-dpa", "attention-width"],
)
def test_bound_sglang_checks_only_runner_images(
    config, image_source, policy, version, categories, parameters, diagnostic
):
    from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
        SGLangResourceFitSelector,
    )
    from gpustack.policies.resource_view import ResourceView
    from gpustack.schemas.model_revisions import PDExecutionConfig
    from gpustack.schemas.models import ModelPublic, role_effective_model
    from gpustack.validation.scheduler import EngineCompatibilityError
    from gpustack.worker.pd_execution import project_pd_execution_model

    model = _deployment('SGLang Router')
    model.backend_version = version
    model.categories = categories
    model.roles[0].backend_parameters = parameters
    model.roles[0].scheduler_validation = 'warn'
    engine = _engine(service_version=version, docker_image=f'example/sglang:{version}')
    resolution = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert resolution_can_commit(resolution), resolution.reasons
    plan = resolution.plan
    # A user can explicitly select the same image as the Decode Runner.
    assert plan.roles['decode'].image_source == 'runner'
    assert plan.roles['prefill'].image_source == 'runner'
    plan.roles['prefill'].image_source = image_source
    execution = PDExecutionConfig(revision=1, spec=model.model_dump(), plan=plan)
    live = ModelPublic.model_validate(
        model,
        update={'id': 1, 'created_at': '2026-01-01', 'updated_at': '2026-01-01'},
    )
    live.roles[0].scheduler_validation = policy
    bound = project_pd_execution_model(live, execution)
    prefill = role_effective_model(bound, 'prefill')
    assert prefill.image_name == plan.roles['decode'].pull_reference
    selector = SGLangResourceFitSelector(
        config, prefill, [], resource_view=ResourceView([])
    )
    if image_source == 'runner' and policy == 'strict':
        with pytest.raises(EngineCompatibilityError, match=diagnostic):
            selector._validate_and_set_arguments()
    else:
        selector._validate_and_set_arguments()
        if image_source == 'runner':
            assert len(selector._validation.warnings) == 1
            assert diagnostic in selector._validation.warnings[0]
        else:
            assert not selector._validation.warnings


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize(
    "parameters",
    [
        ['--chat-template="it\'s"'],
        ['--chat-template="some --dp=2 --attn-dp-size=2"'],
        ["--chat-template", "it's"],
    ],
)
def test_sglang_admission_preserves_bound_role_values(role, parameters):
    from gpustack.routes.models import _validate_sglang_smg_policy

    model = _deployment('SGLang Router')
    engine = next(r for r in model.roles if r.name == role)
    engine.backend_parameters = parameters
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [_engine()]})
    assert resolution_can_commit(result), result.reasons
    warnings = []
    _validate_sglang_smg_policy(
        model, pd_plan=result.plan, validation_warnings=warnings
    )
    assert not warnings


@pytest.mark.parametrize(
    "override,diagnostic",
    [("--tp=2", "must be divisible"), ("--dp=2", "cannot combine")],
)
def test_sglang_admission_preserves_real_parallelism_overrides(override, diagnostic):
    from gpustack.routes.models import _validate_sglang_smg_policy

    model = _deployment('SGLang Router')
    model.roles[0].backend_parameters = [f'--chat-template="it\'s" {override}']
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [_engine()]})
    assert resolution_can_commit(result), result.reasons
    prefill = result.plan.roles['prefill']
    prefill.entrypoint = ['sglang', 'serve', '--attn-dp-size=4']
    prefill.run_command = '--tp=4'
    with pytest.raises(BadRequestException) as error:
        _validate_sglang_smg_policy(model, pd_plan=result.plan)
    assert diagnostic in error.value.message

    model.roles[0].scheduler_validation = 'warn'
    warnings = []
    _validate_sglang_smg_policy(
        model, pd_plan=result.plan, validation_warnings=warnings
    )
    assert len(warnings) == 1
    assert warnings[0].startswith('prefill: ') and diagnostic in warnings[0]


def test_sglang_admission_uses_bound_role_command_and_entrypoint():
    from gpustack.api.exceptions import BadRequestException
    from gpustack.routes.models import _validate_sglang_smg_policy

    model = _deployment('SGLang Router')
    model.backend_version = '1.0.0'
    result = resolve_pd_deployment(
        model, {'nvidia'}, {}, {'SGLang': [_engine(service_version='1.0.0')]}
    )
    assert resolution_can_commit(result), result.reasons
    plan = result.plan
    prefill = plan.roles['prefill']
    prefill.entrypoint = ['sglang', 'serve', '--attn-dp-size=2']
    prefill.run_command = '--tp=1'
    prefill.backend_parameters = []
    with pytest.raises(BadRequestException) as error:
        _validate_sglang_smg_policy(model, pd_plan=plan)
    assert 'must be divisible' in error.value.message
    prefill.backend_parameters = ['--tp-size=2']
    _validate_sglang_smg_policy(model, pd_plan=plan)
    prefill.backend_parameters = ['--dp=2']
    with pytest.raises(BadRequestException) as error:
        _validate_sglang_smg_policy(model, pd_plan=plan)
    assert 'cannot combine' in error.value.message
    prefill.run_command = '--enable-dp-attention'
    prefill.backend_parameters = []
    model.roles[0].scheduler_validation = 'warn'
    warnings = []
    _validate_sglang_smg_policy(model, pd_plan=plan, validation_warnings=warnings)
    assert len(warnings) == 1
    assert (
        warnings[0].startswith('prefill: ') and '--enable-dp-attention' in warnings[0]
    )
    prefill.image_source = 'role'
    model.roles[0].scheduler_validation = 'strict'
    _validate_sglang_smg_policy(model, pd_plan=plan)


def test_sglang_native_only_runner_uses_the_packaged_router_version():
    engine = _engine(
        bundles=None,
        image_manifest_digest=None,
        dependencies={'nixl': '1.0.0', 'sgl-router': '0.1.0'},
    )
    model = _deployment('SGLang Router')
    model.disaggregation.mode = PDModeEnum('sglang-mooncake')
    resolved = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert resolved.plan is not None, resolved.reasons
    assert resolved.plan.router == 'sgl-router'
    router = resolved.plan.roles['router']
    assert router.entrypoint == ['sgl-router']
    assert router.backend_version == '0.1.0'

    model.roles[-1].backend = 'SGLang Model Gateway'
    legacy = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert legacy.status == 'mismatch'
    assert legacy.plan is not None
    assert resolution_can_commit(legacy)
    assert any(reason.code == 'sglang_gateway_missing' for reason in legacy.reasons)


@pytest.mark.parametrize('router', [None, 'SGLang Router', 'SGLang Model Gateway'])
def test_a_runner_that_lists_no_gateway_package_does_not_launch_the_gateway(router):
    """A catalog Runner lists what it ships. SGLang images from 1.0.0 carry only
    the native sgl-router and list no Router package at all; a Router launched
    as the Python Gateway there exits at once and the group never serves."""
    engine = _engine(
        service_version='1.0.0',
        bundles=None,
        image_manifest_digest=None,
        dependencies={'sglang': '1.0.0', 'mooncake-transfer-engine': '0.3.14'},
    )
    model = _deployment(router)
    model.backend_version = '1.0.0'
    resolved = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert resolved.plan is not None, resolved.reasons
    if router == 'SGLang Model Gateway':
        assert resolved.plan.router == 'SGLang Model Gateway'
        assert any(r.code == 'sglang_gateway_missing' for r in resolved.reasons)
    else:
        assert resolved.plan.router == 'sgl-router'
        assert resolved.plan.roles['router'].entrypoint == ['sgl-router']


@pytest.mark.parametrize(
    ('mode', 'expected', 'fallback'),
    [
        ('sglang-mooncake', 'sgl-router', 'SGLang Model Gateway'),
        ('sglang-nixl', 'sgl-router', 'SGLang Model Gateway'),
    ],
)
def test_sglang_auto_tries_the_mode_default_router_first(mode, expected, fallback):
    model = _deployment('SGLang Router')
    model.disaggregation.mode = PDModeEnum(mode)
    engine = _engine(
        bundles=[
            {
                'name': 'sglang-router',
                'version': '0.3.2',
                'entrypoint': 'python3',
                'args': ['-m', 'sglang_router.launch_router'],
                'launch_mode': 'python_module',
                'cli_flags': [],
            },
            *_engine().bundles,
        ],
        dependencies={
            'nixl': '1.0.0',
            'mooncake-transfer-engine': '0.3.10',
            'sgl-router': '0.1.0',
            'sglang-router': '0.3.2',
        },
    )
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert result.status == 'satisfied', result.reasons
    assert result.plan.router == expected
    assert [candidate.router for candidate in result.candidates][-1] == fallback


@pytest.mark.parametrize('backend', [None, 'SGLang Router'])
def test_sglang_auto_prefers_probed_native_router(backend):
    model = _deployment(backend)
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [_engine()]})
    assert result.status == 'satisfied'
    assert model.roles[-1].backend == backend
    assert result.plan.router == 'sgl-router'
    assert result.plan.roles['router'].backend == 'sgl-router'
    assert result.plan.roles['router'].entrypoint == ['/usr/local/bin/sgl-router']
    assert result.plan.roles['router'].health_check_path == '/readyz'
    assert result.plan.mode_spec.router.membership_update == 'restart'
    assert result.plan.mode_spec.router.peers.required_roles == ['prefill', 'decode']


@pytest.mark.parametrize('backend', [None, 'SGLang Router'])
@pytest.mark.parametrize('missing', ['package', 'cli_flags'])
def test_sglang_auto_keeps_gateway_without_supported_native_router(backend, missing):
    engine = _engine()
    if missing == 'cli_flags':
        engine.bundles[0]['cli_flags'] = ['--host', '--port']
    else:
        engine.bundles = None
        del engine.dependencies['sgl-router']
    result = resolve_pd_deployment(
        _deployment(backend), {'nvidia'}, {}, {'SGLang': [engine]}
    )
    assert result.plan.router == 'SGLang Model Gateway'
    assert result.plan.roles['router'].backend == 'SGLang Model Gateway'
    assert result.candidates[0].router == 'sgl-router'
    assert result.candidates[0].status == 'mismatch'


def test_sglang_explicit_gateway_preserves_its_published_entrypoint():
    result = resolve_pd_deployment(
        _deployment('SGLang Model Gateway'), {'nvidia'}, {}, {'SGLang': [_engine()]}
    )
    assert result.plan.router == 'SGLang Model Gateway'
    assert result.plan.roles['router'].entrypoint == [
        'python3',
        '-m',
        'sglang_router.launch_router',
    ]


@pytest.mark.parametrize('bundles', [None, []])
def test_sglang_family_auto_modes_and_concrete_gateway_version(bundles):
    model = _deployment('SGLang Router')
    model.disaggregation.mode = PDModeEnum('sglang-mooncake')
    engine = _engine(
        bundles=bundles,
        dependencies={'mooncake-transfer-engine': '0.3.10', 'sglang-router': '0.3.2'},
    )
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert result.plan.roles['router'].backend == 'SGLang Model Gateway'
    assert result.plan.roles['router'].backend_version == '0.3.2'

    model.roles[-1].backend = 'SGLang Model Gateway'
    model.roles[-1].backend_version = '0.3.2'
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert result.plan.roles['router'].backend_version == '0.3.2'
    assert result.status == 'needs_confirmation'
    assert any(reason.code == 'router_bundle_unconfirmed' for reason in result.reasons)

    model.roles[-1].backend_version = '0.9.0'
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert result.plan is None
    assert result.reasons[0].code == 'version_not_found'


def test_sglang_family_cannot_pin_an_ambiguous_version():
    model = _deployment('SGLang Router')
    model.roles[-1].backend_version = '0.1.0'
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [_engine()]})
    assert result.plan is None
    assert result.reasons[0].code == 'invalid_roles'


def test_sglang_family_auto_is_scoped_to_sglang_recipes_and_router_role():
    model = _deployment('SGLang Router')
    model.disaggregation.mode = PDModeEnum('vllm-nixl')
    assert (
        resolve_pd_deployment(model, {'nvidia'}, {}, {}).reasons[0].code
        == 'recipe_unavailable'
    )

    model = _deployment('SGLang Router')
    model.roles[0].backend = 'SGLang Router'
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [_engine()]})
    assert result.reasons[0].code == 'invalid_roles'


@pytest.mark.asyncio
async def test_sglang_family_auto_confirms_and_freezes_concrete_program(monkeypatch):
    model = ModelCreate.model_validate(
        {**_deployment('SGLang Router').model_dump(), 'cluster_id': 2}
    )
    monkeypatch.setattr(
        pd_mode_resolver,
        'get_global_config',
        lambda: SimpleNamespace(jwt_secret_key='fixture'),
    )
    resolution = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [_engine()]})
    scope = {'owner_principal_id': 5, 'cluster_id': 2}
    context = PDCommitContext()
    model.pd_plan_commit = PDPlanCommit(
        preview_token=pd_mode_resolver.prepare_pd_preview_token(
            model, resolution.plan, context=context, resolution=resolution, **scope
        )
    )
    monkeypatch.setattr(
        pd_plan_commit,
        'load_pd_deployment_resolution',
        AsyncMock(return_value=resolution),
    )
    plan = await pd_plan_commit.confirm_pd_plan(None, model, context, **scope)
    assert model.model_dump()['roles'][-1]['backend'] == 'SGLang Router'
    stored_plan = PDDeploymentPlan.model_validate(plan.model_dump(mode='json'))
    assert stored_plan.roles['router'].backend == 'sgl-router'
    assert stored_plan.roles['router'].backend_version == '0.1.0'
    with pytest.raises(BadRequestException) as unversioned:
        _validate_legacy_pd_options(model)
    assert 'requires a versioned execution plan' in unversioned.value.message

    model.roles[-1].backend = 'sgl-router'
    with pytest.raises(ConflictException):
        await pd_plan_commit.confirm_pd_plan(None, model, context, **scope)


def test_sglang_catalog_backend_uses_the_engine_image_and_native_readiness():
    model = _deployment('sgl-router')
    model.roles[-1].backend_version = '0.1.0'
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'SGLang': [_engine()]},
    )
    assert result.status == 'satisfied'
    assert result.plan.roles['router'].health_check_path == '/readyz'
    assert result.plan.roles['router'].image_source == 'engine'
    missing = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'SGLang': [_engine(bundles=None, dependencies={'nixl': '1.0.0'})]},
    )
    assert missing.plan is None
    assert any(
        reason.code == 'sglang_router_bundle_unverified' for reason in missing.reasons
    )
    assert missing.reasons[0].code == 'version_not_found'


@pytest.mark.parametrize('mode', ['sglang-mooncake', 'sglang-nixl'])
@pytest.mark.parametrize(
    'command,parameters,ranks,attention',
    [
        (None, ['--tp=2'], 1, False),
        (None, ['--tp=1 --dp=2'], 2, False),
        (None, ['--tp=2', '--attn-dp-size=2'], 2, True),
        (None, ['--tp=2', '--dp-size=2 --enable-dp-attention'], 2, True),
        ('--attention-data-parallel-size={{DPA}}', ['--tp=2'], 2, True),
        ('--tp={{gpu_count}} --ep={{gpu_count}}', ['--attn-dp-size=2'], 2, True),
        ('--attn-dp-size={{gpu_count}}', ['--attention-data-parallel-size=2'], 2, True),
        ('--attn-dp-size=4', ['--attn-dp-size=1', '--tp=2'], 1, False),
        ("--name='text --dp=3'", ["--name2='text --dp=3'"], 1, False),
    ],
)
def test_sglang_kv_events_plan_matches_worker_ports(
    mode, command, parameters, ranks, attention
):
    from gpustack.scheduler.port_budget import member_port_demand
    from gpustack.schemas.model_revisions import PDExecutionConfig
    from gpustack.schemas.models import ModelPublic, role_effective_model
    from gpustack.utils.model_ports import model_port_requests
    from gpustack.worker.pd_execution import project_pd_execution_model

    model = _deployment('SGLang Router')
    model.disaggregation.mode = PDModeEnum(mode)
    model.disaggregation.features = ['kv_event_routing']
    prefill = model.roles[0]
    prefill.run_command = command
    prefill.env = {'DPA': '2'}
    prefill.backend_parameters = parameters
    engine = _engine()
    engine.bundles[0]['cli_flags'] += [
        '--tokenizer-path',
        '--chat-routing',
        '--policy',
        '--dp-aware',
    ]
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert resolution_can_commit(result), result.reasons
    plan = result.plan
    for role in (plan.roles['prefill'], plan.mode_spec.role('prefill')):
        assert [p.count for p in role.ports if p.name == 'kv_events'] == [ranks]
    router = plan.roles['router']
    assert router.required_args.count('--dp-aware') == int(ranks > 1)
    assert router.launch_preview.count('--dp-aware') == int(ranks > 1)
    assert not any(p.name == 'kv_events' for p in plan.roles['decode'].ports)
    assert prefill.backend_parameters == parameters

    live = ModelPublic.model_validate(
        model, update={'id': 1, 'created_at': '2026-01-01', 'updated_at': '2026-01-01'}
    )
    config = PDExecutionConfig(revision=1, spec=model.model_dump(), plan=plan)
    config = PDExecutionConfig.model_validate_json(config.model_dump_json())
    bound = project_pd_execution_model(live, config)
    assert bound._frozen_pd_mode.router.connection_args.count('--dp-aware') == int(
        ranks > 1
    )
    role = role_effective_model(bound, 'prefill')
    bands = {key: count for key, count, _ in model_port_requests(role, 'prefill', [2])}
    assert bands['kv_events'] == ranks
    assert bands.get('_sglang_connecting', 0) == (14 if attention else 0)
    assert member_port_demand(role, 'prefill', 2) == sum(bands.values())


@pytest.mark.parametrize(
    'explicit_image,kv_flags', [(False, True), (True, True), (True, False)]
)
def test_sglang_kv_events_requires_rank_aware_router_only_for_multiple_ranks(
    explicit_image, kv_flags
):
    model = _deployment('SGLang Router')
    model.disaggregation.features = ['kv_event_routing']
    model.roles[0].backend_parameters = ['--tp=2', '--attn-dp-size=2']
    engine = _engine()
    if kv_flags:
        engine.bundles[0]['cli_flags'] += [
            '--tokenizer-path',
            '--chat-routing',
            '--policy',
        ]
    if explicit_image:
        model.roles[-1].image_name = engine.docker_image
        model.roles[-1].backend_parameters = ['--dp-aware']
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert not resolution_can_commit(result)
    assert result.reasons[0].code == 'feature_capability_unavailable'
    assert result.reasons[0].setting == '--dp-aware'
    assert 'Router image' in result.reasons[0].message
    model.roles[0].backend_parameters = ['--tp=2']
    model.roles[-1].backend_parameters = []
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert result.plan and '--dp-aware' not in result.plan.roles['router'].required_args


@pytest.mark.parametrize('mode', ['sglang-mooncake', 'sglang-nixl'])
@pytest.mark.parametrize('source', ['recipe', 'parameters', 'command'])
def test_sglang_kv_events_preserves_unverified_router_image(mode, source):
    model = _deployment('sgl-router')
    model.disaggregation.mode = PDModeEnum(mode)
    model.disaggregation.features = ['kv_event_routing']
    model.roles[0].backend_parameters = ['--dp=2']
    router = model.roles[-1]
    router.image_name = 'example/custom-sgl-router:dev'
    if source == 'parameters':
        router.backend_parameters = ['--dp-aware']
    elif source == 'command':
        router.run_command = '/opt/sgl-router --dp-aware'
    engine = _engine()
    engine.dependencies['mooncake-transfer-engine'] = '1.0.0'
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})

    assert result.status == 'needs_confirmation', result.reasons
    assert resolution_can_commit(result)
    assert any(reason.code == 'router_bundle_unconfirmed' for reason in result.reasons)
    resolved = result.plan.roles['router']
    assert resolved.image_name == router.image_name
    assert resolved.bundle is None
    assert resolved.launch_preview.count('--dp-aware') == 1
    assert '--cache-affinity-min-matched-tokens' not in resolved.launch_preview
    ports = result.plan.roles['prefill'].ports
    assert [p.count for p in ports if p.name == 'kv_events'] == [2]


@pytest.mark.parametrize(
    'override',
    [
        '--dp-aware',
        '--dp-aware=false',
        '--dp-aware=true',
        '--dp-aware=typo',
        '--dp-aware true',
        '--dp-aware --dp-aware',
        '--dp_aware',
        'suppress',
    ],
)
def test_sglang_kv_events_respects_explicit_rank_routing(override):
    from gpustack.schemas.models import RoleDefaultSuppressions

    model = _deployment('SGLang Router')
    model.disaggregation.features = ['kv_event_routing']
    model.roles[0].backend_parameters = ['--dp=2']
    router = model.roles[-1]
    if override == 'suppress':
        router.default_suppressions = RoleDefaultSuppressions(
            backend_parameters=['--dp-aware']
        )
    else:
        router.backend_parameters = [override]
    result = resolve_pd_deployment(
        model, {'nvidia'}, {}, {'SGLang': [_engine(bundles=None)]}
    )
    if override == '--dp-aware':
        assert result.plan.roles['router'].launch_preview.count('--dp-aware') == 1
    else:
        assert not resolution_can_commit(result)
        reason = result.reasons[0]
        assert reason.setting == '--dp-aware'
        expected = 'suppression' if override == 'suppress' else 'once without a value'
        assert expected in reason.message


@pytest.mark.parametrize('option', ['--dp-aware=true', '--dp-aware --dp-aware'])
def test_sglang_kv_events_checks_custom_router_command(option):
    model = _deployment('sgl-router')
    model.disaggregation.features = ['kv_event_routing']
    model.roles[0].backend_parameters = ['--dp=2']
    router = model.roles[-1]
    router.image_name = 'example/custom-sgl-router:dev'
    router.run_command = f'/opt/sgl-router {option}'
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [_engine()]})
    assert not resolution_can_commit(result)
    assert result.reasons[0].setting == '--dp-aware'
    assert 'once without a value' in result.reasons[0].message


@pytest.mark.parametrize('enabled', [True, False])
def test_sglang_kv_events_version_entrypoint_and_command_precedence(enabled):
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict

    model = _deployment('SGLang Router')
    model.backend_version = '1.0.0'
    model.disaggregation.features = ['kv_event_routing'] if enabled else []
    model.roles[0].backend_parameters = ['--tp=2']
    definition = InferenceBackend(
        backend_name='SGLang',
        is_built_in=True,
        version_configs=VersionConfigDict(
            root={
                '1.0.0': {
                    'entrypoint': 'sglang serve --attn-dp-size=4',
                    'run_command': (
                        '--model-path {{model_path}} '
                        '--attention-data-parallel-size=2'
                    ),
                }
            }
        ),
    )
    engine = _engine(service_version='1.0.0', bundles=None)
    result = resolve_pd_deployment(
        model, {'nvidia'}, {'SGLang': definition}, {'SGLang': [engine]}
    )
    assert resolution_can_commit(result), result.reasons
    ports = result.plan.roles['prefill'].ports
    assert [p.count for p in ports if p.name == 'kv_events'] == ([2] if enabled else [])
    assert ('--dp-aware' in result.plan.roles['router'].required_args) == enabled


@pytest.mark.parametrize('pp,allowed', [(1, False), (2, True)])
def test_sglang_kv_events_requires_all_publishers_on_the_head_node(pp, allowed):
    model = _deployment('SGLang Router')
    model.disaggregation.features = ['kv_event_routing']
    model.roles[0].backend_parameters = [
        '--tp=4',
        '--attn-dp-size=2',
        '--nnodes=2',
        f'--pp-size={pp}',
    ]
    engine = _engine(bundles=None)
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert resolution_can_commit(result) == allowed, result.reasons
    if allowed:
        assert '--dp-aware' in result.plan.roles['router'].required_args
    else:
        assert 'KV Events' in str(result.reasons)
        assert 'node' in str(result.reasons)


def test_sglang_events_reserves_publisher_and_enables_native_cache_policy():
    model = _deployment()
    model.disaggregation.features = ['kv_event_routing']
    engine = _engine()
    engine.bundles[0]['cli_flags'] += ['--tokenizer-path', '--chat-routing', '--policy']
    resolved = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert resolved.status == 'satisfied'
    prefill = resolved.plan.roles['prefill']
    assert 'kv_events' in [port.name for port in prefill.ports]
    assert '--kv-events-config' in prefill.required_args
    assert ['--page-size', '128'] == resolved.plan.roles['decode'].required_args[-2:]
    router = resolved.plan.roles['router']
    assert '--no-tokenizer' not in router.required_args
    assert '--tokenizer-path' in router.required_args
    assert router.required_args[-2:] == ['--policy', 'cache_aware']


@pytest.mark.parametrize('kv_events', [False, True])
def test_sglang_epd_selects_an_event_capable_router_when_requested(kv_events):
    model = ModelCreate(
        name='vision',
        source='local_path',
        local_path='/models/vision',
        backend='SGLang',
        roles=[
            {'name': 'encoder', 'backend_parameters': ['--disable-radix-cache']},
            {'name': 'prefill'},
            {'name': 'decode'},
            {'name': 'router'},
        ],
        disaggregation={
            'mode': 'sglang-nixl',
            'topology': 'epd',
            'features': ['kv_event_routing'] if kv_events else [],
        },
        meta={'input_modalities': ['image']},
    )
    engine = _engine(dependencies={'nixl': '1.0.0', 'sglang-router': '0.3.2'})
    engine.bundles[0]['cli_flags'] += ['--tokenizer-path', '--chat-routing', '--policy']
    engine.bundles.append(
        {
            'name': 'sglang-router',
            'version': '0.3.2',
            'entrypoint': '/usr/bin/python3',
            'launch_mode': 'python_module',
            'args': ['-m', 'sglang_router.launch_router'],
            'cli_flags': ['--pd-disaggregation', '--prefill', '--decode'],
        }
    )

    resolved = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert resolved.status == 'satisfied', resolved.reasons
    plan = resolved.plan
    encoder, prefill, decode, router = (
        plan.roles[name] for name in ('encoder', 'prefill', 'decode', 'router')
    )
    assert '--encoder-only' in encoder.required_args
    assert encoder.backend_parameters == ['--disable-radix-cache']
    assert '--kv-events-config' not in encoder.required_args
    assert 'kv_events' not in {port.name for port in encoder.ports}
    assert '--language-only' in prefill.required_args
    assert 'encoder_bootstrap' in {port.name for port in prefill.ports}
    assert ('kv_events' in {port.name for port in prefill.ports}) == kv_events
    assert ('--kv-events-config' in prefill.required_args) == kv_events
    if kv_events:
        page_size_index = prefill.required_args.index('--page-size')
        assert prefill.required_args[page_size_index + 1] == '128'
        assert decode.required_args[-2:] == ['--page-size', '128']
        assert plan.router == 'sgl-router'
        assert router.required_args[-2:] == ['--policy', 'cache_aware']
        assert '--tokenizer-path' in router.required_args
        assert '--no-tokenizer' not in router.required_args
    else:
        assert plan.router == 'sgl-router'
        assert router.backend_version == '0.1.0'
        assert '--no-tokenizer' in router.required_args


@pytest.mark.parametrize('kv_events', [False, True])
def test_sglang_auto_uses_compact_standalone_catalog_image(kv_events):
    image = 'gpustack/mirrored-sgl-router:v0.1.0'
    digest = 'sha256:' + 'f' * 64
    roles = RoleImageCatalog.model_validate(
        {
            'schema_version': 1,
            'images': [
                {
                    'image': image,
                    'platform': 'linux/arm64',
                    'manifest_digest': digest,
                    'release': '0.1.0',
                    'programs': [
                        {
                            'name': 'sgl-router',
                            'version': '0.1.0',
                            'entrypoint': ['/usr/local/bin/sgl-router'],
                        }
                    ],
                }
            ],
        }
    )
    model = _deployment()
    if kv_events:
        model.disaggregation.features = ['kv_event_routing']
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'SGLang': [_engine()]},
        role_catalog=roles,
        router_platforms={'linux/arm64'},
    )
    assert result.status == 'satisfied', result.reasons
    router = result.plan.roles['router']
    assert router.image_source == 'role_catalog'
    assert router.artifact.platform == 'linux/arm64'
    assert router.artifact.manifest_digest == digest
    assert router.pull_reference == image
    assert router.entrypoint == ['/usr/local/bin/sgl-router']
    assert ('--tokenizer-path' in router.required_args) == kv_events
    assert ('--no-tokenizer' in router.required_args) != kv_events


def test_sglang_events_does_not_assume_cache_policy_cli_support():
    model = _deployment()
    model.disaggregation.features = ['kv_event_routing']
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [_engine()]})
    assert result.status == 'mismatch'
    assert result.plan is not None
    assert resolution_can_commit(result)
    assert any(
        reason.code == 'router_entrypoint_unverified'
        for candidate in result.candidates
        for reason in candidate.reasons
    )


@pytest.mark.parametrize(
    'version,has_digest,expected',
    [
        ('0.5.23', True, None),
        ('0.5.24', True, None),
        ('0.5.24', False, None),
        ('0.5.22', True, 'version_mismatch'),
    ],
)
def test_sglang_events_resolves_supported_engine_range(version, has_digest, expected):
    model = _deployment('SGLang Router')
    model.backend_version = version
    model.disaggregation.features = ['kv_event_routing']
    engine = _engine(
        backend='cuda',
        service_version=version,
        image_manifest_digest=('sha256:' + 'b' * 64) if has_digest else None,
        dependencies={'nixl': '1.5.2'},
    )
    engine.bundles[0]['cli_flags'].extend(
        [
            '--tokenizer-path',
            '--chat-routing',
            '--policy',
            '--cache-affinity-min-matched-tokens',
        ]
    )
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'SGLang': [engine]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
        router_platforms={'linux/amd64'},
    )
    if expected is not None:
        assert result.status == 'needs_confirmation'
        assert result.plan is not None
        assert resolution_can_commit(result)
        assert result.reasons[0].code == expected
        return
    assert result.status == 'satisfied', result.reasons
    assert result.plan.roles['prefill'].backend_version == version
    assert '--kv-events-config' in result.plan.roles['prefill'].required_args


def test_packaged_sglang_router_runs_checked_kv_events_cli_without_generic_probe():
    model = _deployment()
    model.disaggregation.features = ['kv_event_routing']
    engine = _engine(
        bundles=None,
        image_manifest_digest=None,
        dependencies={'nixl': '1.0.0', 'sgl-router': '0.1.0'},
    )
    resolved = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert resolved.plan is not None, resolved.reasons
    router = resolved.plan.roles['router']
    assert router.required_args[-2:] == ['--cache-affinity-min-matched-tokens', '64']


def test_compact_pack_sglang_router_supports_kv_events():
    model = _deployment()
    model.disaggregation.features = ['kv_event_routing']
    engine = _engine(
        backend='cuda',
        image_index_digest='sha256:' + 'c' * 64,
        bundles=[
            {
                'name': 'sgl-router',
                'version': '0.1.0',
                'entrypoint': '/opt/venv/bin/sgl-router',
            }
        ],
    )
    resolved = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert resolved.status == 'satisfied', resolved.reasons
    router = resolved.plan.roles['router']
    assert router.entrypoint == ['/opt/venv/bin/sgl-router']
    assert router.required_args[-2:] == ['--cache-affinity-min-matched-tokens', '64']


def test_sglang_event_affinity_improvement_requires_the_observed_cli_flag():
    model = _deployment()
    model.disaggregation.features = ['kv_event_routing']
    engine = _engine()
    engine.bundles[0]['cli_flags'] += [
        '--tokenizer-path',
        '--chat-routing',
        '--policy',
        '--cache-affinity-min-matched-tokens',
    ]
    resolved = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert resolved.status == 'satisfied'
    args = resolved.plan.roles['router'].required_args
    assert args[-2:] == ['--cache-affinity-min-matched-tokens', '64']

    engine_without_affinity = _engine()
    engine_without_affinity.bundles[0]['cli_flags'] += [
        '--tokenizer-path',
        '--chat-routing',
        '--policy',
    ]
    without_flag = resolve_pd_deployment(
        model, {'nvidia'}, {}, {'SGLang': [engine_without_affinity]}
    )
    assert without_flag.status == 'satisfied'
    assert (
        '--cache-affinity-min-matched-tokens'
        not in without_flag.plan.roles['router'].required_args
    )
    assert '--tokenizer-path' in without_flag.plan.roles['router'].required_args


def test_catalog_sglang_model_gateway_sets_role_catalog_image_source():
    digest = 'sha256:' + 'a' * 64
    roles = RoleImageCatalog.model_validate(
        {
            'schema_version': 1,
            'images': [
                {
                    'image': 'lmsysorg/sglang-gateway:v0.3.2',
                    'platform': 'linux/amd64',
                    'manifest_digest': digest,
                    'release': '0.3.2',
                    'programs': [
                        {
                            'name': 'SGLang Model Gateway',
                            'version': '0.3.2',
                            'entrypoint': [
                                'python3',
                                '-m',
                                'sglang_router.launch_router',
                            ],
                            'cli_flags': [
                                '--host',
                                '--port',
                                '--pd-disaggregation',
                                '--prefill',
                                '--decode',
                                '--prometheus-port',
                            ],
                        }
                    ],
                }
            ],
        }
    )
    model = _deployment('SGLang Model Gateway')
    engine = _engine(bundles=[], dependencies={'nixl': '1.0.0'})
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'SGLang': [engine]},
        role_catalog=roles,
        router_platforms={'linux/amd64'},
    )
    assert result.status == 'satisfied', result.reasons
    router = result.plan.roles['router']
    assert router.backend == 'SGLang Model Gateway'
    assert router.image_source == 'role_catalog'
    assert router.artifact.manifest_digest == digest
    assert router.pull_reference == 'lmsysorg/sglang-gateway:v0.3.2'


def test_catalog_sgl_router_without_kv_event_capability_is_rejected():
    digest = 'sha256:' + 'e' * 64
    roles = RoleImageCatalog.model_validate(
        {
            'schema_version': 1,
            'images': [
                {
                    'image': 'lmsysorg/sgl-router:v0.1.0',
                    'platform': 'linux/amd64',
                    'manifest_digest': digest,
                    'release': '0.1.0',
                    'programs': [
                        {
                            'name': 'sgl-router',
                            'version': '0.1.0',
                            'entrypoint': ['/usr/local/bin/sgl-router'],
                            'capabilities': [],
                        }
                    ],
                }
            ],
        }
    )
    model = _deployment('sgl-router')
    model.disaggregation.features = ['kv_event_routing']
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'SGLang': [_engine()]},
        role_catalog=roles,
        router_platforms={'linux/amd64'},
    )
    assert result.status == 'mismatch'
    assert result.plan is not None
    assert resolution_can_commit(result)
    assert any(
        reason.code == 'feature_capability_unavailable' and reason.role == 'router'
        for candidate in result.candidates
        for reason in candidate.reasons
    )


@pytest.mark.parametrize('source', ['engine', 'role_catalog'])
def test_sglang_affinity_flag_is_omitted_without_advertised_flag(source):
    kv_only_flags = [
        '--host',
        '--port',
        '--model-id',
        '--no-tokenizer',
        '--worker-urls',
        '--tokenizer-path',
        '--chat-routing',
        '--policy',
    ]
    engine = _engine()
    roles = RoleImageCatalog(schema_version=1, images=[])
    if source == 'engine':
        engine.bundles[0]['cli_flags'] = list(kv_only_flags)
    else:
        roles = RoleImageCatalog.model_validate(
            {
                'schema_version': 1,
                'images': [
                    {
                        'image': 'lmsysorg/sgl-router:v0.1.0',
                        'platform': 'linux/amd64',
                        'manifest_digest': 'sha256:' + 'd' * 64,
                        'release': '0.1.0',
                        'programs': [
                            {
                                'name': 'sgl-router',
                                'version': '0.1.0',
                                'entrypoint': ['/usr/local/bin/sgl-router'],
                                'capabilities': ['kv_event_routing'],
                                'cli_flags': list(kv_only_flags),
                            }
                        ],
                    }
                ],
            }
        )

    auto = _deployment('sgl-router')
    auto.disaggregation.features = ['kv_event_routing']
    fallback = resolve_pd_deployment(
        auto,
        {'nvidia'},
        {},
        {'SGLang': [engine]},
        role_catalog=roles,
        router_platforms={'linux/amd64'},
    )
    assert fallback.status == 'satisfied', fallback.reasons
    assert '--tokenizer-path' in fallback.plan.roles['router'].required_args
    assert (
        '--cache-affinity-min-matched-tokens'
        not in fallback.plan.roles['router'].required_args
    )

    plain = _deployment('sgl-router')
    without_feature = resolve_pd_deployment(
        plain,
        {'nvidia'},
        {},
        {'SGLang': [engine]},
        role_catalog=roles,
        router_platforms={'linux/amd64'},
    )
    assert without_feature.status == 'satisfied', without_feature.reasons
    assert (
        '--cache-affinity-min-matched-tokens'
        not in without_feature.plan.roles['router'].required_args
    )


@pytest.mark.parametrize('mode', ['sglang-mooncake', 'sglang-nixl'])
@pytest.mark.parametrize('topology', ['pd', 'epd'])
def test_sgl_router_accepts_versions_newer_than_0_1_0(mode, topology):
    digest = 'sha256:' + 'f' * 64
    roles = RoleImageCatalog.model_validate(
        {
            'schema_version': 1,
            'images': [
                {
                    'image': 'lmsysorg/sgl-router:v0.2.0',
                    'platform': 'linux/amd64',
                    'manifest_digest': digest,
                    'release': '0.2.0',
                    'programs': [
                        {
                            'name': 'sgl-router',
                            'version': '0.2.0',
                            'entrypoint': ['/usr/local/bin/sgl-router'],
                            'capabilities': ['kv_event_routing'],
                        }
                    ],
                }
            ],
        }
    )
    model = _deployment('sgl-router')
    model.disaggregation.mode = PDModeEnum(mode)
    model.disaggregation.topology = topology
    if topology == 'epd':
        model = ModelSpecBase.model_validate(
            {
                **model.model_dump(),
                'roles': [{'name': 'encoder'}]
                + [role.model_dump() for role in model.roles],
            }
        )
    engine = _engine(
        dependencies={'nixl': '1.0.0', 'mooncake-transfer-engine': '0.3.9'},
        bundles=[],
    )
    resolved = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'SGLang': [engine]},
        role_catalog=roles,
        router_platforms={'linux/amd64'},
    )
    assert resolved.status == 'satisfied', resolved.reasons
    assert resolved.plan is not None
    assert resolved.plan.router == 'sgl-router'
    assert resolved.plan.roles['router'].backend_version == '0.2.0'
