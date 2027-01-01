from types import SimpleNamespace

import httpx
import pytest

from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
from gpustack.server.pd.recipe_features import apply_pd_recipe_features
from gpustack.worker.backends.base import _refuse_unrendered_router
from gpustack.worker.pd_injection import PDInjectionError
from gpustack.worker.pd_router import PeerAddress, group_peer_addresses, render_router
from gpustack.worker.sglang_pd_router import (
    SGLangPeerNotReady,
    TOKENIZER_TEMPLATE,
    bind_sglang_tokenizer,
    render_sglang_worker_urls,
    validate_sglang_peer_readiness,
)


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
