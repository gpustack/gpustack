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
from gpustack.server.pd_mode_resolver import (
    resolution_can_commit,
    resolve_pd_deployment,
)
from gpustack.utils.pd_router_launch import (
    LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
    NATIVE_VLLM_ROUTER_AMD64_MANIFEST,
    NATIVE_VLLM_ROUTER_REPOSITORY,
)
from gpustack.utils.template import deployment_variables
from gpustack.worker.pd_execution import project_pd_execution_model
from gpustack.worker.pd_injection import render_pd_injection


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
        docker_image="example/pinned-vllm-engine",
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
    result = resolve_pd_deployment(_draft(), {"nvidia"}, {}, {"vLLM": [runner]})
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
def test_native_router_018_uses_stock_prefill_discovery(version):
    runner = _runner(discovery=False, version=version)
    runner.dependencies['vllm-router-native'] = '0.1.18'
    result = resolve_pd_deployment(_draft(), {'nvidia'}, {}, {'vLLM': [runner]})
    assert result.status == 'satisfied', result.reasons
    plan = result.plan
    assert plan.roles['router'].bundle.version == '0.1.18'
    assert plan.roles['router'].image_name == runner.docker_image
    assert plan.roles['prefill'].entrypoint is None
    assert '--enable-scale-out' in plan.roles['prefill'].required_args
    assert '--enable-scale-out' in plan.mode_spec.role('prefill').args
    assert '--enable-scale-out' not in plan.mode_spec.role('decode').args
    ports = {port.name: port.count for port in plan.roles['prefill'].ports}
    assert ports['kv_events_replay'] == ports['kv_events']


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


@pytest.mark.parametrize('platform', ['linux/amd64', 'linux/arm64'])
def test_explicit_018_amd64_router_image_enforces_platform(platform):
    runner = _runner(discovery=False)
    runner.platform = platform
    image = 'vllm/vllm-router:v0.1.18-x86_64'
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
    assert (
        router.pull_reference
        == f'{NATIVE_VLLM_ROUTER_REPOSITORY}@{NATIVE_VLLM_ROUTER_AMD64_MANIFEST}'
    )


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
    result = resolve_pd_deployment(model, {"nvidia"}, {}, {"vLLM": [runner]})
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
    assert not result.plan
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
    assert result.plan is None
    assert result.reasons[0].code == 'feature_capability_unavailable'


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
    result = resolve_pd_deployment(
        _draft(backend_version="0.1.17"),
        {"nvidia"},
        {},
        {"vLLM": [_runner(bundle=wrong)]},
    )
    assert result.plan is None
    assert any(
        reason.code == "router_kv_events_unverified"
        for candidate in result.candidates
        for reason in candidate.reasons
    )


def test_shim_proof_is_digest_bound_and_cpu_plan_has_native_router():
    runner = _runner()
    model = _draft(backend='vLLM Router', image_name=LEGACY_NATIVE_VLLM_ROUTER_IMAGE)

    result = resolve_pd_deployment(model, {"nvidia"}, {}, {"vLLM": [runner]})
    assert result.status == "satisfied", result.reasons
    assert "kv_event_discovery" in result.plan.roles["prefill"].capabilities
    assert result.plan.roles["router"].bundle.launch_mode == "native_binary"

    runner.dependency_probe["image_manifest_digest"] = "sha256:" + "2" * 64
    result = resolve_pd_deployment(model, {"nvidia"}, {}, {"vLLM": [runner]})
    assert result.plan is None
    assert result.reasons[0].code == "feature_capability_unavailable"


def test_custom_prefill_command_cannot_skip_the_verified_wrapper():
    model = _draft()
    model.roles[0].run_command = "vllm serve custom"
    result = resolve_pd_deployment(model, {"nvidia"}, {}, {"vLLM": [_runner()]})
    assert result.plan is None
    assert result.reasons[0].code == "vllm_events_managed_command_required"
