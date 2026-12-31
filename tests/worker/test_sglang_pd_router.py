import shlex
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from gpustack.schemas.models import (
    DisaggregationSpec,
    PortBand,
    RoleSpec,
    role_effective_model,
)
from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
from gpustack.server.pd.recipe_features import apply_pd_recipe_features
from gpustack.worker.backends.base import InferenceServer, _refuse_unrendered_router
from gpustack.worker.pd_injection import PDInjectionError
from gpustack.worker.pd_router import (
    PeerAddress,
    RouterPeersUnavailable,
    group_peer_addresses,
    managed_router_health_path,
    render_router,
)
from gpustack.worker.sglang_pd_router import (
    SGLangPeerNotReady,
    TOKENIZER_TEMPLATE,
    bind_sglang_tokenizer,
    render_sglang_worker_urls,
    validate_sglang_peer_readiness,
)
from tests.utils.model import new_model, new_model_instance


def _peers():
    return {
        'prefill': [PeerAddress('2001:db8::1', 31001, {'bootstrap': 19000})],
        'decode': [PeerAddress('127.0.0.1', 31002, {})],
    }


def test_native_sgl_router_uses_one_variadic_worker_list():
    peers = _peers()
    peers['prefill'].append(PeerAddress('127.0.0.2', 31003, {'bootstrap': 19001}))
    args = render_sglang_worker_urls(peers)
    assert args[0] == '--worker-urls'
    assert args.count('--worker-urls') == 1
    assert set(args[1:]) == {
        'http://[2001:db8::1]:31001',
        'http://127.0.0.2:31003',
        'http://127.0.0.1:31002',
    }


def test_catalog_renders_router_with_static_workers_and_model_id():
    recipe = next(
        recipe
        for recipe in load_pd_mode_catalog().recipes['sglang-nixl']
        if recipe.router == 'sgl-router'
    )
    args = render_router(
        recipe.mode_spec,
        {
            'worker_ip': '192.0.2.1',
            'port': 30000,
            'model_name': 'qwen',
            'runner_image': 'example/sglang:0.5.23',
        },
        _peers(),
    )
    assert args.health_path == '/readyz'
    assert args.metrics
    assert args.command == [
        'sgl-router',
        '--model-id',
        'qwen',
        '--no-tokenizer',
        '--host',
        '192.0.2.1',
        '--port',
        '30000',
        '--worker-urls',
        'http://[2001:db8::1]:31001',
        'http://127.0.0.1:31002',
    ]


def _planless_model(mode, *, roles=None, **options):
    roles = roles or {}
    return new_model(
        1,
        'Qwen model',
        huggingface_repo_id='Qwen/Qwen3-0.6B',
        backend='SGLang',
        disaggregation=DisaggregationSpec(mode=mode),
        roles=[
            RoleSpec(name=name, **roles.get(name, {}))
            for name in ('prefill', 'decode', 'router')
        ],
        **options,
    )


def _planless_router_server(model):
    def member(id, role, named_ports=None):
        instance = new_model_instance(id, role, model.id, worker_id=id, state='running')
        instance.group_id = 'g'
        instance.role = role
        instance.port = 31000 + id
        instance.named_ports = named_ports
        return instance

    prefill = member(1, 'prefill', {'bootstrap': PortBand(base=19000)})
    decode = member(2, 'decode')
    router = member(3, 'router', {'prometheus': PortBand(base=29000)})
    server = SimpleNamespace(
        _model_spec=model,
        _model=role_effective_model(model, 'router'),
        _model_instance=router,
        _worker=SimpleNamespace(ifname='eno1', name='node-a'),
        _config=SimpleNamespace(kv_transfer_ifname=None),
        _clientset=SimpleNamespace(
            model_instances=SimpleNamespace(list=lambda **_: [prefill, decode, router]),
            workers=SimpleNamespace(get=lambda id: SimpleNamespace(ip=f'10.0.0.{id}')),
        ),
        _template_variables=lambda **kwargs: {
            **kwargs,
            'worker_ip': '10.0.0.3',
            'port': router.port,
            'model_name': model.name,
        },
        _net_device_plane=lambda: InferenceServer._net_device_plane(server),
        _engine_inference_backend=lambda _: None,
        _resolve_image=lambda *, backend, spec, inference_backend: (
            spec.image_name
            or f'gpustack/runner:cuda13.0-sglang{spec.backend_version or "1.0.0"}',
            spec.backend_version,
        ),
        _pd_template_variables=lambda: InferenceServer._pd_template_variables(server),
        _update_model_instance=Mock(),
    )
    return server


@pytest.mark.parametrize('mode', ['sglang-mooncake', 'sglang-nixl'])
@pytest.mark.parametrize(
    'options,image,health_path',
    [
        (
            {'backend_version': '1.0.0'},
            'gpustack/runner:cuda13.0-sglang1.0.0',
            '/readyz',
        ),
        (
            {'backend_version': '0.5.23'},
            'gpustack/runner:cuda13.0-sglang0.5.23',
            '/health',
        ),
        ({}, 'gpustack/runner:cuda13.0-sglang1.0.0', '/readyz'),
        (
            {'image_name': 'mirror/team/runner:cuda13.0-sglang1.0.0'},
            'mirror/team/runner:cuda13.0-sglang1.0.0',
            '/readyz',
        ),
        (
            {'image_name': 'mirror/team/sglang:internal'},
            'mirror/team/sglang:internal',
            '/readyz',
        ),
        (
            {'roles': {'decode': {'backend_version': '0.5.23'}}},
            'gpustack/runner:cuda13.0-sglang0.5.23',
            '/health',
        ),
        (
            {
                'roles': {
                    'prefill': {'image_name': 'mirror/runner:cuda12.8-sglang0.5.23'}
                }
            },
            'mirror/runner:cuda12.8-sglang0.5.23',
            '/health',
        ),
        (
            {'backend_version': '0.5.23', 'roles': {'router': {'backend': 'SGLang'}}},
            'gpustack/runner:cuda13.0-sglang1.0.0',
            '/readyz',
        ),
        (
            {
                'image_name': 'gpustack/runner:cuda12.8-sglang0.5.23',
                'roles': {'router': {'backend': 'SGLang', 'backend_version': '1.0.0'}},
            },
            'gpustack/runner:cuda13.0-sglang1.0.0',
            '/readyz',
        ),
        (
            {
                'image_name': 'gpustack/runner:cuda13.0-sglang1.0.0',
                'roles': {'router': {'backend': 'SGLang', 'backend_version': '0.5.23'}},
            },
            'gpustack/runner:cuda13.0-sglang0.5.23',
            '/health',
        ),
    ],
)
def test_planless_sglang_router_worker_launch(
    monkeypatch, mode, options, image, health_path
):
    model = _planless_model(mode, **options)
    server = _planless_router_server(model)
    probe = Mock()
    monkeypatch.setattr(
        'gpustack.worker.sglang_pd_router.validate_sglang_peer_readiness', probe
    )

    launch = InferenceServer._apply_managed_router(server, server._model)

    assert launch.image_name == image
    assert managed_router_health_path(launch, 'router') == health_path
    args = shlex.split(launch.run_command)
    if health_path == '/readyz':
        assert args[0] == 'sgl-router'
        assert args[args.index('--model-id') + 1] == model.name
        assert args[args.index('--worker-urls') + 1 :] == [
            'http://10.0.0.1:31001',
            'http://10.0.0.2:31002',
        ]
        assert '--prometheus-port' not in args
        probe.assert_called_once()
    else:
        assert args[:3] == ['python3', '-m', 'sglang_router.launch_router']
        assert args[args.index('--prometheus-port') + 1] == '29000'
        assert args[args.index('--prefill') + 1 : args.index('--prefill') + 3] == [
            'http://10.0.0.1:31001',
            '19000',
        ]
        probe.assert_not_called()


@pytest.mark.parametrize(
    'parameters',
    [
        ['--tokenizer-path=/models/tokenizer.json'],
        ['--tokenizer-path', '/models/tokenizer.json'],
    ],
)
def test_native_sglang_router_tokenizer_override_removes_default(
    monkeypatch, parameters
):
    model = _planless_model(
        'sglang-mooncake', roles={'router': {'backend_parameters': parameters}}
    )
    server = _planless_router_server(model)
    monkeypatch.setattr(
        'gpustack.worker.sglang_pd_router.validate_sglang_peer_readiness', Mock()
    )

    launch = InferenceServer._apply_managed_router(server, server._model)

    assert '--no-tokenizer' not in shlex.split(launch.run_command)
    assert launch._rendered_router_parameters == parameters


def test_native_sglang_router_preflight_reports_unavailable_peers(monkeypatch):
    model = _planless_model('sglang-nixl')
    server = _planless_router_server(model)
    monkeypatch.setattr(
        'gpustack.worker.sglang_pd_router.validate_sglang_peer_readiness',
        Mock(side_effect=SGLangPeerNotReady('SGLang prefill is not ready')),
    )

    with pytest.raises(RouterPeersUnavailable, match='prefill is not ready'):
        InferenceServer._apply_managed_router(server, server._model)

    server._update_model_instance.assert_not_called()


@pytest.mark.parametrize('mode', ['sglang-mooncake', 'sglang-nixl'])
def test_sglang_router_role_command_skips_native_preflight(monkeypatch, mode):
    command = 'custom-router --listen=31003'
    model = _planless_model(
        mode, backend_version='1.0.0', roles={'router': {'run_command': command}}
    )
    server = _planless_router_server(model)
    probe = Mock()
    monkeypatch.setattr(
        'gpustack.worker.sglang_pd_router.validate_sglang_peer_readiness', probe
    )

    launch = InferenceServer._apply_managed_router(server, server._model)

    assert launch.run_command == command
    probe.assert_not_called()


@pytest.mark.parametrize(
    'kwargs,expected_fragment',
    [
        pytest.param(
            {'backend_version': 'legacy-custom'},
            "Could not parse backend version 'legacy-custom'",
            id='unparseable-version',
        ),
        pytest.param(
            {'image_name': 'registry.example.com/team/sglang:custom'},
            "Could not derive SGLang version from custom image 'registry.example.com/team/sglang:custom'",
            id='opaque-image',
        ),
        pytest.param({'backend_version': '1.0.0'}, None, id='known-native'),
        pytest.param({'backend_version': '0.5.23'}, None, id='known-legacy'),
    ],
)
def test_sglang_router_launch_warns_when_version_falls_back(
    monkeypatch, caplog, kwargs, expected_fragment
):
    model = _planless_model('sglang-mooncake', **kwargs)
    server = _planless_router_server(model)
    monkeypatch.setattr(
        'gpustack.worker.sglang_pd_router.validate_sglang_peer_readiness', Mock()
    )

    with caplog.at_level('WARNING', logger='gpustack.worker.pd_router'):
        InferenceServer._apply_managed_router(server, server._model)

    router_records = [
        record
        for record in caplog.records
        if record.name == 'gpustack.worker.pd_router'
    ]
    if expected_fragment is None:
        assert router_records == []
    else:
        assert any(expected_fragment in record.message for record in router_records)


def test_native_sglang_router_render_reports_missing_peers():
    recipe = next(
        recipe
        for recipe in load_pd_mode_catalog().recipes['sglang-nixl']
        if recipe.router == 'sgl-router'
    )
    with pytest.raises(RouterPeersUnavailable, match='decode endpoint'):
        render_router(recipe.mode_spec, {}, {'prefill': _peers()['prefill']})


def test_events_router_leaves_tokenizer_path_for_the_serving_child():
    recipe = next(
        recipe
        for recipe in load_pd_mode_catalog().recipes['sglang-nixl']
        if recipe.router == 'sgl-router'
    )
    mode = apply_pd_recipe_features(recipe, ['kv_event_routing'])
    plan = render_router(
        mode,
        {
            'worker_ip': '192.0.2.1',
            'port': 30000,
            'model_name': 'qwen',
            'model_path': '',
            'runner_image': 'example/sglang:0.5.23',
        },
        _peers(),
    )
    assert (
        plan.command[plan.command.index('--tokenizer-path') + 1] == TOKENIZER_TEMPLATE
    )


@pytest.mark.parametrize(
    'problem', [None, 'warmup', 'wrong-role', 'wrong-bootstrap', 'bad-server-info']
)
def test_native_sgl_router_requires_ready_and_classified_pd_peers(problem):
    def handle(request):
        prefill = request.url.port == 31001
        if request.url.path == '/health':
            return httpx.Response(503 if prefill and problem == 'warmup' else 200)
        if prefill and problem == 'bad-server-info':
            return httpx.Response(200, content=b'<!doctype html>')
        assert request.url.path == '/server_info'
        role = 'prefill' if prefill and problem != 'wrong-role' else 'decode'
        return httpx.Response(
            200,
            json={
                'disaggregation_mode': role,
                'disaggregation_bootstrap_port': (
                    19001 if prefill and problem == 'wrong-bootstrap' else 19000
                ),
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        if problem:
            with pytest.raises(SGLangPeerNotReady, match='prefill'):
                validate_sglang_peer_readiness(_peers(), client)
        else:
            validate_sglang_peer_readiness(_peers(), client)


@pytest.mark.parametrize('publisher_port', [18801, None, 18802])
def test_sglang_events_router_verifies_the_prefillers_publisher(publisher_port):
    peers = _peers()
    peers['prefill'][0].ports['kv_events'] = 18801

    def handle(request):
        if request.url.path == '/health':
            return httpx.Response(200)
        prefill = request.url.port == 31001
        return httpx.Response(
            200,
            json={
                'disaggregation_mode': 'prefill' if prefill else 'decode',
                'disaggregation_bootstrap_port': 19000,
                'kv_events': (
                    {
                        'publisher': 'zmq',
                        'endpoint_host': '*',
                        'endpoint_port_base': publisher_port,
                        'block_size': 128,
                        'dp_size': 1,
                        'topic': '',
                    }
                    if prefill and publisher_port
                    else None
                ),
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        if publisher_port == 18801:
            validate_sglang_peer_readiness(peers, client, require_kv_events=True)
        else:
            with pytest.raises(SGLangPeerNotReady, match='KV Events publisher'):
                validate_sglang_peer_readiness(peers, client, require_kv_events=True)


@pytest.mark.parametrize(
    'dp,attention,advertised,count,valid',
    [
        (2, 1, 2, 2, True),
        (1, 2, 2, 2, True),
        (2, None, 2, 2, True),
        (None, 2, 2, 2, True),
        (None, None, 1, 1, True),
        (None, None, 2, 2, False),
        (1, 1, None, 1, False),
        (False, 2, 2, 2, False),
        (2, 0, 2, 2, False),
        (2, 1, 2, 1, False),
        (1, 2, 1, 2, False),
        (1, 1, 2, 2, False),
        (1, 2, 1, 1, False),
        (0, 1, 0, 0, False),
        (1, '2', 2, 2, False),
    ],
)
def test_sglang_kv_events_ranks_match_reserved_band(
    dp, attention, advertised, count, valid
):
    from gpustack.schemas.models import PortBand

    instance = SimpleNamespace(
        group_id='g',
        worker_id=1,
        role='prefill',
        state='running',
        port=31001,
        named_ports={
            'bootstrap': PortBand(base=19000),
            'kv_events': PortBand(base=18801, count=count),
        },
    )
    peers = group_peer_addresses([instance], 'g', {1: '127.0.0.1'})
    peers['decode'] = _peers()['decode']
    assert len(render_sglang_worker_urls(peers)) == 3

    def handle(request):
        if request.url.path == '/health':
            return httpx.Response(200)
        if request.url.port == 31002:
            return httpx.Response(200, json={'disaggregation_mode': 'decode'})
        return httpx.Response(
            200,
            json={
                'disaggregation_mode': 'prefill',
                'disaggregation_bootstrap_port': 19000,
                'dp_size': dp,
                'attn_dp_size': attention,
                'kv_events': {
                    'publisher': 'zmq',
                    'endpoint_host': '*',
                    'endpoint_port_base': 18801,
                    'block_size': 128,
                    'dp_size': advertised,
                    'topic': '',
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        if valid:
            validate_sglang_peer_readiness(peers, client, require_kv_events=True)
        else:
            with pytest.raises(SGLangPeerNotReady, match='KV Events publisher'):
                validate_sglang_peer_readiness(peers, client, require_kv_events=True)
            validate_sglang_peer_readiness(peers, client)


def test_late_native_sglang_tokenizer_uses_the_deployment_artifact(tmp_path):
    args = ['sgl-router', '--tokenizer-path', TOKENIZER_TEMPLATE]
    with pytest.raises(SGLangPeerNotReady, match='local tokenizer assets'):
        bind_sglang_tokenizer(args, str(tmp_path))

    (tmp_path / 'tokenizer.json').write_text('{}')
    (tmp_path / 'tokenizer_config.json').write_text('{}')
    assert bind_sglang_tokenizer(args, str(tmp_path)) == [
        'sgl-router',
        '--tokenizer-path',
        str(tmp_path / 'tokenizer.json'),
    ]
    with pytest.raises(SGLangPeerNotReady, match='deployment tokenizer path'):
        bind_sglang_tokenizer(
            ['--tokenizer-path', '/another/tokenizer.json'], str(tmp_path)
        )


def test_early_router_validation_allows_only_the_late_tokenizer_argument():
    model = SimpleNamespace(
        image_name='example/sglang:0.5.23',
        run_command=f'sgl-router --tokenizer-path {TOKENIZER_TEMPLATE}',
    )
    instance = SimpleNamespace(name='router')
    with pytest.raises(PDInjectionError, match='unrendered'):
        _refuse_unrendered_router(model, instance)
    _refuse_unrendered_router(model, instance, allow_sglang_tokenizer=True)

    model.run_command += ' --host {{worker_ip}}'
    with pytest.raises(PDInjectionError, match='worker_ip'):
        _refuse_unrendered_router(model, instance, allow_sglang_tokenizer=True)


def test_native_sgl_router_rejects_prefill_without_allocated_bootstrap_port():
    peers = {
        'prefill': [PeerAddress('2001:db8::1', 31001, {})],
        'decode': [PeerAddress('127.0.0.1', 31002, {})],
    }

    def handle(request):
        if request.url.path == '/health':
            return httpx.Response(200)
        prefill = request.url.port == 31001
        return httpx.Response(
            200,
            json={
                'disaggregation_mode': 'prefill' if prefill else 'decode',
                'disaggregation_bootstrap_port': 19000,
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(SGLangPeerNotReady, match='invalid bootstrap port'):
            validate_sglang_peer_readiness(peers, client)
