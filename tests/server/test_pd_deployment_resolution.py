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
from gpustack.server.pd_mode_catalog import (
    PDModeCatalogError,
    parse_pd_mode_catalog,
    pd_catalog_lock,
    related_pd_verifications,
    validate_pd_catalog_lock,
)


@pytest.mark.asyncio
async def test_pd_backend_lookup_batches_shared_and_owned_rows(monkeypatch):
    from gpustack.server.pd_mode_resolver import _visible_pd_backends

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


def test_explicit_unknown_version_never_selects_auto():
    backend = InferenceBackend(
        backend_name='test-custom',
        default_version='new',
        version_configs=VersionConfigDict(root={'new': {'image_name': 'example:new'}}),
    )
    assert backend.resolve_target_version() == 'new'
    with pytest.raises(KeyError, match='missing'):
        backend.get_version_config('missing')


def test_backend_source_round_trips_version_contract_and_parameter_hints():
    from gpustack.schemas.inference_backend_source import normalize_backend_yaml

    source = [
        {
            'backend_name': 'test-custom',
            'common_parameters': ['--foo', {'flag': '--bar', 'options': ['x', 'y']}],
            'version_configs': {
                'v1': {
                    'ports': [{'name': 'metrics'}],
                    'capabilities': ['metrics'],
                    'pd_router': {
                        'compatible_with': 'vLLM Router',
                        'upstream_version': '0.1.17',
                    },
                    'default_backend_param': ['--bar', 'x'],
                    'bundles': {
                        'vLLM Router': {
                            'version': '0.1.17',
                            'entrypoint': '/opt/router',
                        }
                    },
                }
            },
        }
    ]
    assert (
        yaml.safe_load(normalize_backend_yaml(yaml.safe_dump(source), strict=True))
        == source
    )


def test_catalog_has_published_pd_revisions_and_preserves_flat_modes():
    raw = yaml.safe_load(files('gpustack.assets').joinpath('pd-modes.yaml').read_text())
    catalog = parse_pd_mode_catalog(raw)
    nixl = catalog.mode('vllm-nixl')
    recipe = catalog.recipes['vllm-nixl'][0]
    assert (recipe.topology, recipe.router) == ('pd', 'vLLM Router')
    assert recipe.revisions[0].revision == 1
    assert recipe.revisions[0].mode_spec.router == nixl.router
    assert 'recipes' not in nixl.model_dump()


def test_related_verification_does_not_apply_event_observations_without_events():
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan

    plan = PDDeploymentPlan(
        mode='vllm-nixl',
        topology='pd',
        recipe_revision=2,
        router='vLLM Router',
        catalog_digest='fixture',
        mode_spec={'name': 'vllm-nixl'},
        roles={},
    )
    [baseline] = related_pd_verifications(plan)
    assert baseline.recipe_revision == 1
    assert baseline.results == [
        "OpenAI JSON HTTP 200 with answer 42",
        "OpenAI SSE HTTP 200 and DONE",
    ]

    enabled = plan.model_copy(update={'features': ['kv_event_routing']})
    [related] = related_pd_verifications(enabled)
    assert related.recipe_revision == 2
    assert related.platform == 'linux/amd64'
    assert related.model == 'Qwen3-0.6B'
    assert related.results


def test_related_verification_reports_a_failure_without_inventing_a_revision():
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan

    plan = PDDeploymentPlan(
        mode='vllm-ascend-mooncake',
        topology='pd',
        recipe_revision=1,
        router='vLLM Router',
        catalog_digest='fixture',
        mode_spec={'name': 'vllm-ascend-mooncake'},
        roles={},
    )
    [observation] = [
        item for item in related_pd_verifications(plan) if item.outcome == 'failed'
    ]
    assert observation.outcome == 'failed'
    assert observation.recipe_revision is None
    assert observation.platform == 'linux/arm64'
    assert observation.model == 'Qwen3.5-0.8B'
    assert not related_pd_verifications(
        plan.model_copy(update={'features': ['kv_event_routing']})
    )


_ASCEND_030_MANIFEST = (
    'sha256:10731d1957583e22312f0f18d9d6a6a9192f3d8adc1ccc6be518a510cc2b3811'
)


def _ascend_030_runner(manifest):
    return SimpleNamespace(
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
    from gpustack.server import pd_mode_resolver
    from gpustack.server.pd_mode_catalog import get_pd_mode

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


def test_ascend_v1_hybrid_is_opt_in_for_the_measured_images():
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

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
    assert automatic.plan.recipe_revision == 2
    assert (
        automatic.plan.mode_spec.connector_variants['hybrid']
        == 'MooncakeHybridConnector'
    )
    assert all(candidate.recipe_revision != 3 for candidate in automatic.candidates)

    draft.disaggregation.recipe_revision = 3
    explicit = resolve_pd_deployment(draft, {'ascend'}, {}, runners)
    assert explicit.status == 'satisfied', explicit.reasons
    assert explicit.plan.recipe_revision == 3
    assert explicit.plan.mode_spec.connector_variants['hybrid'] == 'MooncakeConnectorV1'
    for role in ('prefill', 'decode'):
        assert (
            '--no-disable-hybrid-kv-cache-manager'
            in explicit.plan.roles[role].required_args
        )

    for other_manifest in (None, 'sha256:' + '0' * 64):
        different = {**runners, 'decode': [_ascend_030_runner(other_manifest)]}
        refused = resolve_pd_deployment(draft, {'ascend'}, {}, different)
        assert refused.plan is None
        assert any(
            reason.code == 'required_image_manifest_mismatch'
            and reason.role == 'decode'
            for reason in refused.reasons
        )

    next(role for role in draft.roles if role.name == 'prefill').backend_parameters = [
        '--disable-hybrid-kv-cache-manager'
    ]
    conflict = resolve_pd_deployment(draft, {'ascend'}, {}, runners)
    assert conflict.plan is None
    assert any(
        reason.code == 'hybrid_cache_manager_required' for reason in conflict.reasons
    )


def test_auto_prefers_highest_satisfied_revision_over_unconfirmed(monkeypatch):
    from gpustack.server import pd_mode_resolver

    resolve = pd_mode_resolver._resolve_revision

    def with_confirmed_old_revision(model, recipe, revision, *args, **kwargs):
        candidate, plan = resolve(model, recipe, revision, *args, **kwargs)
        candidate.status = (
            'satisfied' if revision.revision == 1 else 'needs_confirmation'
        )
        return candidate, plan

    monkeypatch.setattr(
        pd_mode_resolver, '_resolve_revision', with_confirmed_old_revision
    )
    result = pd_mode_resolver.resolve_pd_deployment(deployment(), {'nvidia'}, {}, {})
    assert result.status == 'satisfied'
    assert result.plan.recipe_revision == 1
    assert result.candidates[0].recipe_revision == 2
    assert result.candidates[0].status == 'needs_confirmation'


def test_worker_requires_reported_execution_schema_and_role_platform():
    from gpustack.schemas.pd_mode_resolution import PDImageArtifact
    from gpustack.server.pd_mode_resolver import (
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


def test_preview_suppression_preserves_user_values_and_catalog_defaults():
    from gpustack.schemas.pd_mode_resolution import PDImageArtifact
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    model = deployment(
        default_suppressions={'backend_parameters': ['retry-max-retries']},
        backend_parameters=['--policy=random'],
    )
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {})
    router = result.plan.roles['router']
    assert '--retry-max-retries' not in router.parameter_sources
    assert router.parameter_sources['--policy'] == 'role'
    assert router.artifact == PDImageArtifact(image_name='example/engine:latest')

    model.roles[-1].default_suppressions.backend_parameters.append('--port')
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {})
    router = result.plan.roles['router']
    assert '--port' not in router.parameter_sources
    assert '--port' in router.required_args


def test_nixl_preview_preserves_recipe_templates_with_editable_connector_and_env():
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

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
def test_nixl_connector_override_cannot_change_transport_or_role(descriptor, setting):
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    model = deployment()
    model.roles[0].backend_parameters = ['--kv-transfer-config', json.dumps(descriptor)]
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {})

    assert result.plan is None
    assert result.reasons[0].code == 'invalid_connector_override'
    assert setting in result.reasons[0].message


def test_packaged_catalog_preserves_published_revision_digests():
    assets = files('gpustack.assets')
    baseline = json.loads(assets.joinpath('pd-modes.lock.json').read_text())
    catalog = parse_pd_mode_catalog(
        yaml.safe_load(assets.joinpath('pd-modes.yaml').read_text())
    )
    validate_pd_catalog_lock(catalog, baseline)
    assert pd_catalog_lock(catalog) == baseline


def test_catalog_lock_rejects_changes_to_a_published_revision():
    path = files('gpustack.assets').joinpath('pd-modes.yaml')
    raw = yaml.safe_load(path.read_text())
    baseline = pd_catalog_lock(parse_pd_mode_catalog(raw))
    nixl = next(item for item in raw['modes'] if item['name'] == 'vllm-nixl')
    nixl['display_name'] = 'NIXL deployment'
    validate_pd_catalog_lock(parse_pd_mode_catalog(raw), baseline)

    nixl['recipes'][0]['revisions'].clear()
    nixl['recipes'].clear()
    with pytest.raises(PDModeCatalogError, match='vllm-nixl/pd/vLLM Router@1'):
        validate_pd_catalog_lock(parse_pd_mode_catalog(raw), baseline)


def test_recipe_features_remove_before_add_and_protect_platform_flags():
    from gpustack.schemas.pd_modes import PDRecipeRevision
    from gpustack.server.pd_recipe_features import apply_pd_recipe_features

    raw = yaml.safe_load(files('gpustack.assets').joinpath('pd-modes.yaml').read_text())
    recipe = parse_pd_mode_catalog(raw).recipes['vllm-nixl'][0]
    mode = recipe.revisions[0].mode_spec.model_dump()
    mode['roles']['prefill']['env']['FEATURE_FLAG'] = 'old'
    revision = PDRecipeRevision.model_validate(
        {
            'revision': 1,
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
    effective = apply_pd_recipe_features(revision, ['replace'])
    assert effective.roles['prefill'].env['FEATURE_FLAG'] == 'new'
    assert revision.mode_spec.roles['prefill'].env['FEATURE_FLAG'] == 'old'
    with pytest.raises(ValueError, match='platform setting'):
        apply_pd_recipe_features(revision, ['protected'])
    with pytest.raises(ValueError, match='cannot overwrite'):
        apply_pd_recipe_features(revision, ['collision'])


def test_preview_token_is_bound_to_scope_facts_and_input(config, monkeypatch):
    from gpustack.server import pd_mode_resolver as resolver
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan

    monkeypatch.setattr(resolver.time, 'time', lambda: 1000)
    model = deployment()
    model.env = {'USER_CREDENTIAL': 'secret-value'}
    plan = resolver.resolve_pd_deployment(model, {'nvidia'}, {}, {}).plan
    plan = PDDeploymentPlan.model_validate(plan.model_dump(mode='json'))
    scope = dict(owner_principal_id=1, cluster_id=2, model_id=3)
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


def test_independent_router_auto_uses_version_defaults_and_version_port():
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    router = InferenceBackend(
        backend_name='team-router-custom',
        default_version='team-rocks',
        default_backend_param=['--backend-default', 'fallback'],
        default_env={'SUPPRESS': 'remove this', 'PRECEDENCE': 'backend'},
        version_configs=VersionConfigDict(
            root={
                'team-rocks': {
                    'image_name': 'example/router:team',
                    'entrypoint': '/bin/vllm-router',
                    'run_command': '--host {{worker_ip}} --extra-port={{ports.extra}}',
                    'pd_router': {
                        'compatible_with': 'vLLM Router',
                        'upstream_version': '0.1.17',
                    },
                    'default_backend_param': [],
                    'env': {'PRECEDENCE': 'version'},
                    'ports': [{'name': 'extra'}],
                },
            }
        ),
    )
    model = deployment(
        backend=router.backend_name,
        env={'USER': 'role'},
        env_mode='merge',
        default_suppressions={'env': ['SUPPRESS']},
    )
    model.env = {'USER': 'deployment'}
    backends = {router.backend_name: router}
    result = resolve_pd_deployment(model, {'nvidia'}, backends, {})
    resolved = result.plan.roles['router']
    assert resolved.backend_version == 'team-rocks'
    assert resolved.image_name == 'example/router:team'
    assert resolved.entrypoint == ['/bin/vllm-router']
    assert resolved.backend_parameters == []
    assert resolved.env == {'USER': 'role', 'PRECEDENCE': 'version'}
    assert resolved.env_sources['PRECEDENCE'] == 'backend_version'
    assert resolved.parameter_sources['--host'] == 'backend_command'
    assert '--host' not in resolved.required_args
    assert {port.name for port in resolved.ports} == {'prometheus', 'extra'}

    model.roles[-1].backend_version = 'missing'
    result = resolve_pd_deployment(model, {'nvidia'}, backends, {})
    assert result.plan is None
    assert result.reasons[0].code == 'version_not_found'


@pytest.mark.parametrize(
    'image, expected',
    [
        ('example/router@sha256:' + '1' * 64, 'satisfied'),
        ('example/router:release', 'satisfied'),
        ('example:5000/router:release', 'satisfied'),
        ('example/router@sha256:bad', 'needs_confirmation'),
        ('example/router:release@sha256:bad', 'needs_confirmation'),
        ('example:5000/router', 'needs_confirmation'),
        ('example/router:bad tag', 'needs_confirmation'),
    ],
)
def test_declared_compatible_pd_router_accepts_an_explicit_pull_reference(
    image, expected
):
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    router = InferenceBackend(
        backend_name='team-vllm',
        default_version='stable',
        version_configs=VersionConfigDict(
            root={
                'stable': {
                    'image_name': image,
                    'entrypoint': '/opt/team/vllm-router',
                    'pd_router': {
                        'compatible_with': 'vLLM Router',
                        'upstream_version': '0.1.17',
                    },
                },
            }
        ),
    )
    runner = SimpleNamespace(
        service_version='0.33.0',
        docker_image='example/verified-engine',
        platform='linux/amd64',
        image_manifest_digest='sha256:' + '2' * 64,
        dependencies={'nixl-cu12': '1'},
        bundles=[],
    )
    draft = deployment(backend=router.backend_name)
    draft.image_name = None
    draft.backend_version = runner.service_version
    result = resolve_pd_deployment(
        draft, {'nvidia'}, {router.backend_name: router}, {'vLLM': [runner]}
    )
    assert result.status == expected, result.reasons
    resolved = result.plan.roles['router']
    assert resolved.image_name == image
    assert resolved.entrypoint == ['/opt/team/vllm-router']
    assert resolved.artifact.manifest_digest is None
    assert resolved.bundle is None
    codes = {reason.code for reason in result.reasons}
    assert ('router_compatibility_declared' in codes) == (expected == 'satisfied')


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
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    draft = deployment(
        backend='Custom', image_name=image, run_command='router --port {{port}}'
    )
    draft.image_name = image
    draft.disaggregation = DisaggregationSpec(mode='custom', topology='pd')

    result = resolve_pd_deployment(draft, {'nvidia'}, {}, {})
    assert result.status == expected, result.reasons
    assert {role.image_name for role in result.plan.roles.values()} == {image}


def test_native_standalone_router_ignores_a_same_name_author_definition():
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment
    from gpustack.utils.pd_router_launch import NATIVE_VLLM_ROUTER_IMAGE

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
        docker_image='example/verified-engine',
        platform='linux/amd64',
        image_manifest_digest='sha256:' + '2' * 64,
        dependencies={'nixl-cu12': '1'},
        bundles=[],
    )
    result = resolve_pd_deployment(
        draft, {'nvidia'}, {backend.backend_name: backend}, {'vLLM': [runner]}
    )
    assert result.status == 'satisfied', result.reasons
    router = result.plan.roles['router']
    assert router.image_name == NATIVE_VLLM_ROUTER_IMAGE
    assert router.artifact.manifest_digest is None
    assert router.entrypoint == ['/usr/local/bin/vllm-router']
    assert router.run_command is None
    assert '--not-a-native-flag' not in router.backend_parameters


def test_runner_bundle_matches_launched_binary_and_cli_without_guessing_package_version():
    from gpustack.schemas.inference_backend import get_built_in_backend
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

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
    result = resolve_pd_deployment(model, {'nvidia'}, backends, {'vLLM': [runner]})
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
        manual_image, {'nvidia'}, backends, {'vLLM': [runner]}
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
        assert explicit.plan.roles['router'].image_name == (
            f"vllm/vllm-router:v{pin or '0.1.18'}"
        )
        assert explicit.plan.roles['router'].entrypoint == [
            '/usr/local/bin/vllm-router'
        ]

    runner.bundles = [launcher]
    result = resolve_pd_deployment(model, {'nvidia'}, backends, {'vLLM': [runner]})
    assert result.plan is None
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
    from gpustack.server.pd_role_resolution import connector_dependencies_confirmed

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
        platform='linux/amd64',
        mapping_digest='fixture',
        source_revision='fixture',
    )
    assert connector_dependencies_confirmed(role, 'NIXL') is None
    artifact.dependency_probe.image_manifest_digest = artifact.manifest_digest
    assert connector_dependencies_confirmed(role, 'NIXL') is False
    artifact.dependencies['nixl-cu13'] = '1'
    assert connector_dependencies_confirmed(role, 'NIXL') is True


@pytest.mark.parametrize('registry', ['', 'docker.io/', 'registry.example/'])
def test_explicit_engine_image_uses_only_exact_scoped_runner_evidence(registry):
    from gpustack.schemas.inference_backend import get_built_in_backend
    from gpustack.server.pd_mode_resolver import (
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
        assert not resolution_can_commit(result)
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
    assert result.plan.roles['router'].artifact.manifest_digest is None


@pytest.mark.asyncio
@pytest.mark.parametrize('narrow_router', [False, True])
async def test_standalone_router_without_engine_platform_uses_scoped_workers(
    monkeypatch, narrow_router
):
    from unittest.mock import AsyncMock

    from gpustack.server import pd_mode_resolver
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


def test_motor_plan_resolves_independent_conductor_settings():
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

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
            backend="Test Conductor",
            backend_version="2",
            backend_parameters=["--maintenance-interval-secs 20"],
            env={"RUST_LOG": "debug"},
            resources={"cpu": 2, "memory": 768 << 20},
        )
    )
    backend = InferenceBackend(
        backend_name="Test Conductor",
        default_run_command="/usr/local/bin/kv-conductor",
        version_configs=VersionConfigDict(
            root={
                "2": {
                    "image_name": "example/conductor:2",
                    "kv_conductor": {"platform": "linux/amd64"},
                }
            }
        ),
    )
    result = resolve_pd_deployment(
        draft,
        {"ascend"},
        {backend.backend_name: backend},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    assert result.plan, result.reasons
    role = result.plan.roles["kv-conductor"]
    assert role.backend == "Test Conductor"
    assert role.backend_version == "2"
    assert role.artifact.platform == "linux/amd64"
    assert role.pull_reference == "example/conductor:2"
    assert role.entrypoint == ["/usr/local/bin/kv-conductor"]
    assert role.backend_parameters == ["--maintenance-interval-secs", "20"]
    assert role.env == {"RUST_LOG": "debug"}
    assert role.resources.cpu == 2
    assert role.resources.memory == 768 << 20


def test_stock_conductor_applies_role_overrides_without_engine_defaults():
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd_conductor_resolution import configured_conductor_plan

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

    plan = configured_conductor_plan(draft, role, {})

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
    from gpustack.server.pd_conductor_resolution import configured_conductor_plan
    from gpustack.validation.pd.effective import PDRoleConflict

    role = RoleSpec(
        name="kv-conductor",
        backend="Custom",
        image_name="example/conductor:1",
        **updates,
    )
    with pytest.raises(PDRoleConflict) as conflict:
        configured_conductor_plan(deployment(), role, {})
    assert conflict.value.reason.code == reason


def test_configured_conductor_preview_needs_capable_cpu_worker():
    from gpustack.schemas.models import RoleSpec
    from gpustack.schemas.workers import PD_CONFIGURED_KV_CONDUCTOR
    from gpustack.server import pd_mode_resolver

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.worker_selector = {"pool": "engines"}
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    draft.roles.append(RoleSpec(name="kv-conductor", worker_selector={"pool": "cpu"}))
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"ascend"}, {}, {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]}
    )
    assert result.status == "satisfied", result.reasons
    workers = [
        SimpleNamespace(
            name=pool,
            ip=f"10.20.30.{index}",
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
    pd_mode_resolver._check_execution_workers(draft, result, workers)
    assert result.status == "satisfied", result.reasons
