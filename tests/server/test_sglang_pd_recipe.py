from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.inference_backend import InferenceBackend, get_built_in_backend
from gpustack.api.exceptions import BadRequestException, ConflictException
from gpustack.schemas.models import (
    ModelCreate,
    ModelSpecBase,
    PDCommitContext,
    PDModeEnum,
    PDPlanCommit,
)
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan
from gpustack.server import pd_mode_resolver, pd_plan_commit
from gpustack.server.pd_mode_resolver import (
    resolution_can_commit,
    resolve_pd_deployment,
)
from gpustack.server.pd_role_resolution import built_in_router_version_configs
from gpustack.validation.pd import _validate_legacy_pd_options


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
    assert legacy.plan is None
    assert legacy.reasons[0].code == 'sglang_gateway_missing'


def test_sglang_native_router_is_listed_from_the_standard_dependencies():
    engine = _engine(
        backend='cuda',
        bundles=None,
        image_manifest_digest=None,
        dependencies={'sgl-router': '0.1.0'},
    )
    versions = built_in_router_version_configs('sgl-router', [engine])
    assert versions['0.1.0'].built_in_frameworks == ['cuda']
    assert (
        built_in_router_version_configs(
            'SGLang Model Gateway', [engine], include_gateway_dependencies=True
        )
        == {}
    )


@pytest.mark.parametrize(
    ('topology', 'router', 'version', 'entrypoint'),
    [
        ('pd', 'sgl-router', '0.1.0', 'sgl-router'),
        (
            'pd',
            'SGLang Model Gateway',
            '0.3.2',
            'python3 -m sglang_router.launch_router',
        ),
        (
            'epd',
            'SGLang Model Gateway',
            '0.3.2',
            'python3 -m sglang_router.launch_router',
        ),
    ],
)
def test_sglang_explicit_backend_can_select_a_separate_tagged_router(
    topology, router, version, entrypoint
):
    backend = InferenceBackend.model_validate(
        {
            'backend_name': 'Selected Router',
            'version_configs': {
                '1-custom': {
                    'image_name': 'example/old-sglang:released',
                    'entrypoint': entrypoint,
                    'pd_router': {
                        'compatible_with': router,
                        'upstream_version': version,
                    },
                }
            },
            'default_version': '1-custom',
        }
    )
    model = _deployment(backend.backend_name)
    model.roles[-1].backend_version = '1-custom'
    if topology == 'epd':
        model = ModelSpecBase.model_validate(
            {
                **model.model_dump(),
                'disaggregation': {'mode': 'sglang-nixl', 'topology': 'epd'},
                'roles': [{'name': 'encoder'}]
                + [role.model_dump() for role in model.roles],
            }
        )
    engine = _engine(dependencies={'nixl': '1.0.0', 'sgl-router': '0.1.0'})
    resolved = resolve_pd_deployment(
        model, {'nvidia'}, {backend.backend_name: backend}, {'SGLang': [engine]}
    )
    assert resolved.plan is not None, resolved.reasons
    assert resolution_can_commit(resolved), resolved.reasons
    assert resolved.plan.router == router
    role = resolved.plan.roles['router']
    assert role.image_name == 'example/old-sglang:released'
    assert role.entrypoint == entrypoint.split()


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


@pytest.mark.parametrize('pinned', [False, True])
def test_sglang_builtin_edits_compose_defaults_without_changing_bundle(pinned):
    model = _deployment('sgl-router' if pinned else 'SGLang Router')
    if pinned:
        model.roles[-1].backend_version = '0.1.0'
    engine = _engine()
    backend = next(
        row for row in get_built_in_backend() if row.backend_name == 'sgl-router'
    )
    backend.default_backend_param = ['--policy random', '--host reserved']
    backend.default_env = {'RUST_LOG': 'info'}
    backend.common_parameters = ['--policy']
    backend.default_entrypoint = '/other'
    backend.health_check_path = '/other'
    original = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    edited = resolve_pd_deployment(
        model, {'nvidia'}, {backend.backend_name: backend}, {'SGLang': [engine]}
    )
    assert edited.status == 'satisfied'
    before = original.plan.roles['router']
    after = edited.plan.roles['router']
    assert after.backend_version == before.backend_version == '0.1.0'
    assert after.entrypoint == before.entrypoint == ['/usr/local/bin/sgl-router']
    assert after.health_check_path == before.health_check_path == '/readyz'
    assert after.image_name == before.image_name
    assert after.required_args == before.required_args
    assert after.backend_parameters == ['--policy', 'random']
    assert after.parameter_sources['--policy'] == 'backend_default'
    assert after.env['RUST_LOG'] == 'info'
    assert after.common_parameters == ['--policy']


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
            model, resolution.plan, context=context, **scope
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
    backend = next(
        backend
        for backend in get_built_in_backend()
        if backend.backend_name == 'sgl-router'
    )
    model = _deployment('sgl-router')
    model.roles[-1].backend_version = '0.1.0'
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {'sgl-router': backend},
        {'SGLang': [_engine()]},
    )
    assert result.status == 'satisfied'
    assert result.plan.roles['router'].health_check_path == '/readyz'
    assert result.plan.roles['router'].image_source == 'engine'
    missing = resolve_pd_deployment(
        model,
        {'nvidia'},
        {'sgl-router': backend},
        {'SGLang': [_engine(bundles=None, dependencies={'nixl': '1.0.0'})]},
    )
    assert missing.plan is None
    assert missing.reasons[0].code == 'sglang_router_bundle_unverified'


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
    assert resolved.plan.recipe_revision == 1


def test_sglang_events_does_not_assume_cache_policy_cli_support():
    model = _deployment()
    model.disaggregation.features = ['kv_event_routing']
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [_engine()]})
    assert result.status == 'mismatch'
    assert result.plan is None
    assert any(
        reason.code == 'router_entrypoint_unverified'
        for candidate in result.candidates
        for reason in candidate.reasons
    )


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
    assert resolved.plan.recipe_revision == 2
    router = resolved.plan.roles['router']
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
    assert resolved.plan.recipe_revision == 2
    args = resolved.plan.roles['router'].required_args
    assert args[-2:] == ['--cache-affinity-min-matched-tokens', '64']

    model.disaggregation.recipe_revision = 1
    pinned = resolve_pd_deployment(model, {'nvidia'}, {}, {'SGLang': [engine]})
    assert pinned.status == 'satisfied'
    assert pinned.plan.recipe_revision == 1
    assert (
        '--cache-affinity-min-matched-tokens'
        not in pinned.plan.roles['router'].required_args
    )
