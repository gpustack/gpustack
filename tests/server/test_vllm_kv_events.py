import json
from types import SimpleNamespace

import pytest

from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import (
    ModelCreate,
    ModelPublic,
    PortBand,
    role_effective_model,
)
from gpustack.schemas.role_images import RoleImageCatalog
from gpustack.server.pd.mode_resolver import (
    resolution_can_commit,
    resolve_pd_deployment,
)
from gpustack.utils.pd_router_launch import (
    LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
)
from gpustack.utils.template import deployment_variables
from gpustack.worker.pd_execution import (
    _freeze_managed_router,
    project_pd_execution_model,
)
from gpustack.worker.pd_injection import render_pd_injection
from gpustack.worker.pd_router import PeerAddress, render_router
from tests.pd_role_catalog import use_test_role_catalog  # noqa: F401

pytestmark = pytest.mark.usefixtures('use_test_role_catalog')


def _draft(**router):
    return ModelCreate.model_validate(
        {
            "name": "warm-model",
            "source": "local_path",
            "local_path": "/models/warm",
            "backend": "vLLM",
            "disaggregation": {"mode": "vllm-nixl", "features": ["kv_event_routing"]},
            "roles": [
                {"name": "prefill"},
                {"name": "decode"},
                {"name": "router", **router},
            ],
        }
    )


def _runner(*, digest=None, bundle=None, version="0.33.0", discovery=True):
    manifest = digest or "sha256:" + "1" * 64
    dependencies = {"nixl-cu12": "1"}
    probe = None
    if discovery:
        dependencies["gpustack-kv-event-sources"] = "1.0.0"
        probe = {
            "schema_version": 1,
            "status": "complete",
            "checked": ["gpustack-kv-event-sources"],
            "mapping_digest": "fixture",
            "image_manifest_digest": manifest,
            "platform": "linux/amd64",
            "source_revision": "fixture",
        }
    return SimpleNamespace(
        service_version=version,
        docker_image=f"example/pinned-vllm-engine:{version}",
        platform="linux/amd64",
        image_manifest_digest=manifest,
        dependencies=dependencies,
        dependency_probe=probe,
        bundles=bundle or [],
    )


def test_known_engine_and_native_binary_resolve_kv_event_launch():
    model = _draft(backend='vLLM Router', image_name=LEGACY_NATIVE_VLLM_ROUTER_IMAGE)
    result = resolve_pd_deployment(model, {"nvidia"}, {}, {"vLLM": [_runner()]})
    assert result.status == "satisfied", result.reasons
    assert result.plan.features == ["kv_event_routing"]
    prefill = result.plan.roles["prefill"]
    assert {"kv_events", "kv_event_discovery"} <= set(prefill.capabilities)
    assert prefill.entrypoint == ["gpustack-vllm-kv-events", "serve"]
    assert result.plan.roles["decode"].entrypoint is None
    assert any(port.name == "kv_events" for port in prefill.ports)
    assert "--kv-events-config" in prefill.required_args
    assert "--kv-events-config" not in result.plan.roles["decode"].required_args
    router = result.plan.roles["router"]
    assert router.bundle.launch_mode == "native_binary"
    assert router.entrypoint == ["/usr/local/bin/vllm-router"]
    assert (
        router.required_args[router.required_args.index("--policy") + 1] == "kv_aware"
    )
    assert "--policy" not in router.backend_parameters


def test_packaged_native_router_and_event_wrapper_use_standard_runner():
    runner = _runner(digest=None)
    runner.docker_image = "example/vllm:0.33.0"
    runner.image_manifest_digest = None
    runner.dependency_probe = None
    runner.bundles = None
    runner.dependencies["vllm-router-native"] = "0.1.17"
    result = resolve_pd_deployment(
        _draft(),
        {"nvidia"},
        {},
        {"vLLM": [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    assert result.plan is not None, result.reasons
    assert result.plan.roles["prefill"].entrypoint == [
        "gpustack-vllm-kv-events",
        "serve",
    ]
    router = result.plan.roles["router"]
    assert router.image_name == "example/vllm:0.33.0"
    assert router.entrypoint == ["/usr/local/bin/vllm-router"]
    assert router.image_source == "engine"


@pytest.mark.parametrize('version', ['0.31.0', '0.32.0', '0.33.0'])
@pytest.mark.parametrize(
    ('router_version', 'compact'), [('0.1.18', False), ('0.1.19', True)]
)
def test_packaged_router_uses_stock_prefill_discovery(version, router_version, compact):
    runner = _runner(discovery=False, version=version)
    runner.dependencies['vllm-router-native'] = router_version
    if compact:
        runner.image_index_digest = 'sha256:' + 'c' * 64
        runner.bundles = [
            {
                'name': 'vllm-router',
                'version': router_version,
                'entrypoint': '/usr/local/bin/vllm-router',
            }
        ]
    else:
        runner.bundles = None
    result = resolve_pd_deployment(
        _draft(),
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    assert result.status == 'satisfied', result.reasons
    plan = result.plan
    assert plan.roles['router'].bundle.version == router_version
    assert plan.roles['router'].image_name == runner.docker_image
    assert plan.roles['prefill'].entrypoint is None
    assert '--enable-scale-out' in plan.roles['prefill'].required_args
    assert '--enable-scale-out' in plan.mode_spec.role('prefill').args
    assert '--enable-scale-out' not in plan.mode_spec.role('decode').args
    ports = {port.name: port.count for port in plan.roles['prefill'].ports}
    assert ports['kv_events_replay'] == ports['kv_events']


@pytest.mark.parametrize('platform', ['linux/amd64', 'linux/arm64'])
def test_standalone_router_kv_events_prefers_matching_discovery_protocol(platform):
    from tests.pd_role_catalog import role_catalog

    images = role_catalog()
    for image in images.images:
        for program in image.programs:
            if program.name == 'vLLM Router':
                program.cli_flags = None
    runner = _runner(discovery=False)
    runner.platform = platform
    runner.bundles = None
    runner.dependencies['vllm-router-native'] = '0.1.18'
    result = resolve_pd_deployment(
        _draft(),
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=images,
        router_platforms={platform},
    )
    assert result.status == 'satisfied', result.reasons
    router = result.plan.roles['router']
    assert router.bundle.version == '0.1.18'
    assert router.image_source == (
        'role_catalog' if platform == 'linux/amd64' else 'engine'
    )
    assert '--enable-scale-out' in result.plan.roles['prefill'].required_args


def _router_catalog(*versions, platform='linux/amd64'):
    return RoleImageCatalog.model_validate(
        {
            'schema_version': 1,
            'images': [
                {
                    'image': f'vllm/vllm-router:v{version}',
                    'platform': platform,
                    'manifest_digest': 'sha256:' + str(index) * 64,
                    'release': version,
                    'programs': [
                        {
                            'name': 'vLLM Router',
                            'version': version,
                            'entrypoint': ['/usr/local/bin/vllm-router'],
                        },
                    ],
                }
                for index, version in enumerate(versions, start=1)
            ],
        }
    )


@pytest.mark.parametrize(
    ('mode', 'vendor'),
    [('vllm-nixl', 'nvidia'), ('vllm-ascend-mooncake', 'ascend')],
)
@pytest.mark.parametrize('router_version', ['0.1.17', '0.1.18'])
def test_epd_kv_events_preserve_ec_handoff_and_use_static_router(
    mode, vendor, router_version
):
    draft = _draft(backend='vLLM Router', backend_version=router_version).model_dump()
    draft['disaggregation'].update(mode=mode, topology='epd')
    draft['roles'].insert(0, {'name': 'encoder'})
    draft['meta'] = {'input_modalities': ['image']}
    runner = _runner(discovery=router_version == '0.1.17')
    runner.dependencies['mooncake-transfer-engine'] = '0.3.14'
    runner.platform = 'linux/arm64' if vendor == 'ascend' else 'linux/amd64'
    if runner.dependency_probe:
        runner.dependency_probe['platform'] = runner.platform

    result = resolve_pd_deployment(
        ModelCreate.model_validate(draft),
        {vendor},
        {},
        {'vLLM': [runner]},
        role_catalog=_router_catalog(router_version, platform=runner.platform),
    )

    assert result.status == 'satisfied', result.reasons
    plan = result.plan
    assert plan.topology == 'epd'
    assert plan.features == ['kv_event_routing']
    assert '--ec-transfer-config' in plan.roles['encoder'].required_args
    assert '--kv-events-config' not in plan.roles['encoder'].required_args
    assert '--kv-events-config' not in plan.roles['decode'].required_args
    prefill = plan.roles['prefill']
    assert '--ec-transfer-config' in prefill.required_args
    assert '--kv-events-config' in prefill.required_args
    assert {port.name for port in prefill.ports} >= {'ec_control', 'kv_events'}
    if router_version == '0.1.18':
        assert '--enable-scale-out' in prefill.required_args
        assert 'kv_events_replay' in {port.name for port in prefill.ports}
    else:
        assert prefill.entrypoint == ['gpustack-vllm-kv-events', 'serve']

    router = plan.roles['router']
    _freeze_managed_router(plan.mode_spec.router, router)
    command = render_router(
        plan.mode_spec,
        {'worker_ip': '10.0.0.4', 'port': 8000, 'ports.prometheus': 8001},
        {
            'encoder': [PeerAddress('10.0.0.1', 8000)],
            'prefill': [PeerAddress('10.0.0.2', 8000, {'ec_control': 8002})],
            'decode': [PeerAddress('10.0.0.3', 8000)],
        },
        parameters=router.backend_parameters,
    ).command
    assert '--enable-igw' not in command
    assert command.count('--prefill-policy') == 1
    assert command[command.index('--prefill-policy') + 1] == 'kv_aware'
    assert json.loads(command[command.index('--epd-config') + 1]) == {
        'encoder_urls': ['http://10.0.0.1:8000'],
        'consumer_zmq_addrs': {'http://10.0.0.2:8000': 'tcp://10.0.0.2:8002'},
    }


@pytest.mark.parametrize(
    ('versions', 'pin', 'expected'),
    [
        (('0.1.19',), None, '0.1.19'),
        (('0.1.18', '0.1.19', '0.1.20rc1', '0.2.0rc1', '0.2.0'), None, '0.1.19'),
        (('0.1.18', '0.1.19'), '0.1.18', '0.1.18'),
        (('0.1.18', '0.1.19'), '0.1.19', '0.1.19'),
    ],
)
def test_stock_prefill_discovery_selects_a_compatible_router_version(
    versions, pin, expected
):
    result = resolve_pd_deployment(
        _draft(backend='vLLM Router', backend_version=pin),
        {'nvidia'},
        {},
        {'vLLM': [_runner(discovery=False)]},
        role_catalog=_router_catalog(*versions),
    )

    assert result.status == 'satisfied', result.reasons
    assert result.plan.roles['router'].bundle.version == expected
    assert '--enable-scale-out' in result.plan.roles['prefill'].required_args


@pytest.mark.parametrize('version', ['0.1.18rc1', '0.2.0rc1', '0.2.0'])
def test_unsupported_router_version_does_not_use_legacy_discovery(version):
    result = resolve_pd_deployment(
        _draft(backend='vLLM Router', backend_version=version),
        {'nvidia'},
        {},
        {'vLLM': [_runner(version='0.30.0')]},
        role_catalog=_router_catalog(version),
    )

    assert result.status == 'mismatch'
    assert result.plan is not None
    assert result.plan.roles['prefill'].entrypoint is None
    assert resolution_can_commit(result)
    assert result.reasons[0].code == 'feature_capability_unavailable'


@pytest.mark.parametrize('explicit_scale_out', [False, True])
def test_worker_launch_renders_scale_out_once_on_stock_prefill(explicit_scale_out):
    runner = _runner(discovery=False)
    runner.dependencies['vllm-router-native'] = '0.1.18'
    draft = _draft()
    if explicit_scale_out:
        draft.roles[0].backend_parameters = ['--enable-scale-out']
    result = resolve_pd_deployment(draft, {'nvidia'}, {}, {'vLLM': [runner]})
    assert result.status == 'satisfied', result.reasons
    spec = draft.model_dump(mode='json')
    model = ModelPublic.model_validate(
        {
            **spec,
            'id': 1,
            'created_at': '2026-11-01T00:00:00Z',
            'updated_at': '2026-11-01T00:00:00Z',
        }
    )
    frozen = project_pd_execution_model(
        model, PDExecutionConfig(revision=1, spec=spec, plan=result.plan)
    )
    instance = SimpleNamespace(
        id=20,
        restart_count=1,
        role='prefill',
        port=40000,
        group_id='warm-group',
        named_ports={
            'kv_side_channel': PortBand(base=5600, count=1),
            'kv_events': PortBand(base=5601, count=1),
            'kv_events_replay': PortBand(base=5602, count=1),
        },
    )
    variables = deployment_variables(
        model_path='/models/warm',
        port=40000,
        worker_ip='10.0.0.1',
        role='prefill',
        gpu_count=1,
    )
    injection = render_pd_injection(
        frozen, instance, {**variables, 'net_device': 'eth0'}
    )
    parameters = role_effective_model(frozen, 'prefill').backend_parameters
    argv = injection.args + parameters
    assert argv.count('--enable-scale-out') == 1
    assert argv[argv.index('--prefix-caching-hash-algo') + 1] == 'sha256_cbor'
    assert injection.env['VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES'] == '0'
    publisher = json.loads(argv[argv.index('--kv-events-config') + 1])
    assert publisher['endpoint'] == 'tcp://*:5601'
    assert publisher['replay_endpoint'] == 'tcp://*:5602'
    assert publisher['topic'] and '{{' not in publisher['topic']


@pytest.mark.parametrize(
    'parameters',
    [
        ['--disable-log-stats'],
        ['--enable-scale-out=false'],
        ['--prefix-caching-hash-algo=sha256'],
        ['--kv-events-config', '{"topic":"static"}'],
    ],
)
def test_stock_prefill_rejects_disabled_discovery(parameters):
    runner = _runner(discovery=False)
    runner.dependencies['vllm-router-native'] = '0.1.18'
    draft = _draft()
    draft.roles[0].backend_parameters = parameters
    result = resolve_pd_deployment(draft, {'nvidia'}, {}, {'vLLM': [runner]})
    assert result.plan is None
    assert result.reasons[0].code == 'vllm_events_engine_settings_unsupported'


@pytest.mark.parametrize(
    'image',
    [
        'gpustack/mirrored-vllm-router:v0.1.18-x86_64',
        'vllm/vllm-router:v0.1.18-x86_64',
    ],
)
@pytest.mark.parametrize('platform', ['linux/amd64', 'linux/arm64'])
def test_explicit_018_amd64_router_image_enforces_platform(platform, image):
    runner = _runner(discovery=False)
    runner.platform = platform
    result = resolve_pd_deployment(
        _draft(backend='vLLM Router', image_name=image),
        {'nvidia'},
        {},
        {'vLLM': [runner]},
    )
    if platform == 'linux/arm64':
        assert not result.plan
        return
    assert resolution_can_commit(result), result.reasons
    router = result.plan.roles['router']
    assert router.bundle.version == '0.1.18'
    assert router.artifact.platform == platform
    assert router.image_name == image
    assert router.pull_reference == image


@pytest.mark.parametrize(
    ('dependency', 'version', 'entrypoint', 'launch_mode'),
    [
        ('vllm-router', '0.1.17', 'vllm-router', None),
        ('vllm-router-native', '0.1.17', '/usr/local/bin/vllm-router', 'native_binary'),
        ('vllm-router-native', '0.1.18', '/usr/local/bin/vllm-router', 'native_binary'),
    ],
)
def test_ordinary_vllm_pd_accepts_the_runner_packaged_launcher(
    dependency, version, entrypoint, launch_mode
):
    model = _draft()
    model.disaggregation.features = []
    runner = _runner(discovery=False)
    runner.docker_image = "example/vllm:0.33.0"
    runner.image_manifest_digest = None
    runner.bundles = None
    runner.dependencies[dependency] = version
    result = resolve_pd_deployment(
        model,
        {"nvidia"},
        {},
        {"vLLM": [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    assert resolution_can_commit(result), result.reasons
    router = result.plan.roles["router"]
    assert router.image_name == "example/vllm:0.33.0"
    assert router.backend_version == version
    assert router.entrypoint == [entrypoint]
    assert (router.bundle.launch_mode if router.bundle else None) == launch_mode


def test_bare_version_cannot_claim_engine_discovery():
    result = resolve_pd_deployment(
        _draft(),
        {"nvidia"},
        {},
        {
            "vLLM": [
                _runner(
                    digest="sha256:d47b96db42eb295adb5e7ea6f3fcf6c7e15ae6b3c6906b6284ede284656c2840",
                    version='0.30.0',
                    discovery=False,
                ),
            ],
        },
    )
    assert result.status == "mismatch"
    assert result.plan is not None
    assert "kv_event_discovery" not in result.plan.roles["prefill"].capabilities
    assert resolution_can_commit(result)
    assert any(
        reason.code == "feature_capability_unavailable" and reason.role == "prefill"
        for candidate in result.candidates
        for reason in candidate.reasons
    )


def test_legacy_030_auto_uses_017_with_verified_shim():
    runner = _runner(version='0.30.0')
    result = resolve_pd_deployment(_draft(), {'nvidia'}, {}, {'vLLM': [runner]})
    assert result.status == 'satisfied', result.reasons
    assert result.plan.roles['router'].backend_version == '0.1.17'
    assert result.plan.roles['prefill'].entrypoint == [
        'gpustack-vllm-kv-events',
        'serve',
    ]


def test_stock_prefill_does_not_trust_unknown_image():
    model = _draft()
    model.roles[0].image_name = 'example/custom:0.33.0'
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {'vLLM': [_runner()]})
    assert result.status == 'mismatch'
    assert result.plan is not None
    assert '--enable-scale-out' not in result.plan.roles['prefill'].required_args
    assert resolution_can_commit(result)
    assert any(
        reason.code == 'feature_capability_unavailable' for reason in result.reasons
    )


def test_python_launcher_cannot_claim_native_kv_event_support():
    wrong = [
        {
            "name": "vllm-router",
            "version": "0.1.17",
            "entrypoint": "/usr/local/bin/vllm-router",
            "args": [],
            "launch_mode": "python_launcher",
            "cli_flags": ["--enable-igw", "--pd-kv-events"],
        }
    ]
    runner = _runner(bundle=wrong)
    result = resolve_pd_deployment(
        _draft(image_name=runner.docker_image),
        {"nvidia"},
        {},
        {"vLLM": [runner]},
    )
    assert result.status == "mismatch"
    assert result.plan is not None
    assert resolution_can_commit(result)
    assert any(
        reason.code == "router_kv_events_unverified"
        for candidate in result.candidates
        for reason in candidate.reasons
    )


def test_shim_proof_is_platform_bound_and_digest_change_does_not_invalidate():
    runner = _runner()
    model = _draft(backend='vLLM Router', image_name=LEGACY_NATIVE_VLLM_ROUTER_IMAGE)

    result = resolve_pd_deployment(model, {"nvidia"}, {}, {"vLLM": [runner]})
    assert result.status == "satisfied", result.reasons
    assert "kv_event_discovery" in result.plan.roles["prefill"].capabilities
    assert result.plan.roles["router"].bundle.launch_mode == "native_binary"

    # A changed or missing manifest digest does not invalidate a tagged image's probe.
    runner.dependency_probe["image_manifest_digest"] = "sha256:" + "2" * 64
    result = resolve_pd_deployment(model, {"nvidia"}, {}, {"vLLM": [runner]})
    assert result.status == "satisfied", result.reasons
    assert "kv_event_discovery" in result.plan.roles["prefill"].capabilities

    # A platform mismatch still invalidates the probe.
    runner.dependency_probe["platform"] = "linux/arm64"
    result = resolve_pd_deployment(model, {"nvidia"}, {}, {"vLLM": [runner]})
    assert result.status == "mismatch"
    assert result.plan is not None
    assert "kv_event_discovery" not in result.plan.roles["prefill"].capabilities
    assert resolution_can_commit(result)
    assert result.reasons[0].code == "feature_capability_unavailable"


def test_custom_prefill_command_cannot_skip_the_verified_wrapper():
    model = _draft()
    model.roles[0].run_command = "vllm serve custom"
    result = resolve_pd_deployment(model, {"nvidia"}, {}, {"vLLM": [_runner()]})
    assert result.plan is None
    assert result.reasons[0].code == "vllm_events_managed_command_required"


def test_catalog_vllm_router_without_kv_event_capability_is_rejected():
    catalog = RoleImageCatalog.model_validate(
        {
            "schema_version": 1,
            "images": [
                {
                    "image": "vllm/vllm-router:v0.1.18-x86_64",
                    "platform": "linux/amd64",
                    "release": "0.1.18",
                    "programs": [
                        {
                            "name": "vLLM Router",
                            "version": "0.1.18",
                            "entrypoint": ["/usr/local/bin/vllm-router"],
                            "cli_flags": [
                                "--decode",
                                "--enable-igw",
                                "--epd-config",
                                "--pd-kv-events",
                                "--prefill",
                            ],
                            "capabilities": [],
                        }
                    ],
                }
            ],
        }
    )
    result = resolve_pd_deployment(
        _draft(backend="vLLM Router"),
        {"nvidia"},
        {},
        {"vLLM": [_runner(discovery=False)]},
        role_catalog=catalog,
    )
    assert result.status == "mismatch"
    assert result.plan is not None
    assert resolution_can_commit(result)
    assert result.reasons[0].code == "feature_capability_unavailable"
    assert result.reasons[0].role == "router"


@pytest.mark.parametrize(
    ("image", "expected_version"),
    [
        ("gpustack/mirrored-vllm-router:v0.1.17", "0.1.17"),
        ("docker.io/gpustack/mirrored-vllm-router:v0.1.17", "0.1.17"),
        ("vllm/vllm-router:v0.1.17", "0.1.17"),
        ("docker.io/vllm/vllm-router:v0.1.17", "0.1.17"),
        ("gpustack/mirrored-vllm-router:v0.1.18", "0.1.18"),
        ("gpustack/mirrored-vllm-router:v0.1.18-x86_64", "0.1.18"),
        ("vllm/vllm-router:v0.1.18", "0.1.18"),
        ("vllm/vllm-router:v0.1.18-x86_64", "0.1.18"),
        ("custom/vllm-router:v0.1.17", None),
        ("gpustack/mirrored-vllm-router:v0.1.99", None),
    ],
)
def test_native_vllm_router_version_recognizes_mirrored_and_upstream_references(
    image, expected_version
):
    from gpustack.utils.pd_router_launch import native_vllm_router_image_version

    assert native_vllm_router_image_version(image) == expected_version
