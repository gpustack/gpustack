import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    ModelInstanceStateEnum,
)
from gpustack.utils.redaction import redact_parameters
from gpustack.worker.serve_manager import (
    _probe_rank_health,
    _probe_sglang_component_health,
    is_inference_ready,
    is_ready,
)
from tests.utils.engine_requests import patch_engine_request
from tests.utils.model import new_model, new_model_instance


class _RecordingSession:
    created = []

    def __init__(self):
        self.trust_env = True
        self.calls = []
        _RecordingSession.created.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, self.trust_env, kwargs))
        body = {'dp_size': 1, 'attn_dp_size': 1}
        return SimpleNamespace(
            status_code=200,
            json=lambda: body,
            close=lambda: None,
        )


def test_local_engine_probes_bypass_environment_proxy():
    _RecordingSession.created.clear()
    model = new_model(
        1,
        'qwen',
        1,
        huggingface_repo_id='org/qwen',
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
    )
    mi = new_model_instance(
        1,
        model.name,
        model.id,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
    )
    mi.worker_ip = '10.0.0.12'
    mi.port = 40010

    with patch('gpustack.worker.serve_manager.requests.Session', _RecordingSession):
        assert is_ready(BackendEnum.VLLM, mi, model=model, timeout=2) is True
        assert is_inference_ready(mi, model, timeout=5, allow_redirects=False) is True
        healthy, _ = _probe_rank_health(mi, model, '/health', 'get', 3)
        assert healthy is True
        sg_ok, _ = _probe_sglang_component_health(
            mi, 'sglang_engine', 1, 'http://10.0.0.12:40010', 5.0
        )
        assert sg_ok is True

    assert len(_RecordingSession.created) >= 5
    assert all(session.trust_env is False for session in _RecordingSession.created)
    assert all(
        trust_env is False
        for session in _RecordingSession.created
        for _, _, trust_env, _ in session.calls
    )


@pytest.mark.parametrize(
    'backend_params,injected_params,env,expected_model,expected_key',
    [
        (
            ['--served-model-name=qwen-served', '--api-key=cli-secret'],
            [],
            {},
            'qwen-served',
            'cli-secret',
        ),
        (
            [],
            ['--served-model-name', 'injected-alias'],
            {'VLLM_API_KEY': 'env-secret'},
            'injected-alias',
            'env-secret',
        ),
    ],
)
def test_inference_probe_uses_served_model_name_and_engine_api_key(
    backend_params,
    injected_params,
    env,
    expected_model,
    expected_key,
):
    model = new_model(
        1,
        'internal-model-name',
        1,
        huggingface_repo_id='org/qwen',
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=backend_params,
        env=env,
    )
    mi = new_model_instance(
        1,
        model.name,
        model.id,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
    )
    mi.worker_ip = '10.0.0.12'
    mi.port = 40010
    mi.injected_backend_parameters = injected_params

    with patch_engine_request('POST') as post:
        post.return_value = SimpleNamespace(status_code=200)
        assert is_inference_ready(mi, model, timeout=7) is True

    post.assert_called_once()
    _, kwargs = post.call_args
    assert kwargs['json']['model'] == expected_model
    assert kwargs['headers'] == {'Authorization': f'Bearer {expected_key}'}
    assert kwargs['allow_redirects'] is False


def test_health_and_sglang_probes_attach_api_key_only_on_protected_routes():
    vllm_model = new_model(
        1,
        'qwen',
        1,
        huggingface_repo_id='org/qwen',
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=['--api-key=vllm-secret'],
    )
    mi = new_model_instance(
        1,
        vllm_model.name,
        vllm_model.id,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
    )
    mi.worker_ip = '10.0.0.12'
    mi.port = 40010

    with patch_engine_request('GET') as get:
        get.return_value = SimpleNamespace(status_code=200, close=lambda: None)
        assert is_ready(BackendEnum.VLLM, mi, '/health', model=vllm_model) is True
        assert 'headers' not in get.call_args.kwargs

        get.reset_mock()
        get.return_value = SimpleNamespace(status_code=200, close=lambda: None)
        assert is_ready(BackendEnum.VLLM, mi, '/v1/models', model=vllm_model) is True
        assert get.call_args.kwargs['headers'] == {
            'Authorization': 'Bearer vllm-secret'
        }
        assert get.call_args.kwargs['allow_redirects'] is False

    sglang_model = new_model(
        2,
        'sgl',
        1,
        huggingface_repo_id='org/sgl',
        backend=BackendEnum.SGLANG,
        categories=[CategoryEnum.LLM],
        backend_parameters=['--api-key=sgl-secret'],
    )
    with patch_engine_request('GET') as get:
        get.side_effect = [
            SimpleNamespace(status_code=200, close=lambda: None),
            SimpleNamespace(
                status_code=200,
                json=lambda: {'dp_size': 1, 'attn_dp_size': 1},
                close=lambda: None,
            ),
        ]
        ok, reason = _probe_sglang_component_health(
            mi,
            'sglang_engine',
            1,
            'http://10.0.0.12:40010',
            5.0,
            model=sglang_model,
        )
        assert ok is True, reason
        assert len(get.call_args_list) == 2
        assert 'headers' not in get.call_args_list[0].kwargs
        assert get.call_args_list[1].kwargs['headers'] == {
            'Authorization': 'Bearer sgl-secret'
        }


def _instance(model):
    mi = new_model_instance(
        1, model.name, model.id, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    mi.worker_ip, mi.port = '10.0.0.12', 40010
    return mi


@pytest.mark.parametrize(
    'config,expected_headers',
    [
        # The run command is the deployment's own text, so its key is readable.
        (
            {'run_command': 'vllm serve /m --api-key run-secret'},
            {'Authorization': 'Bearer run-secret'},
        ),
        # Backend parameters follow the run command, and argparse keeps the last.
        (
            {
                'run_command': 'vllm serve /m --api-key run-secret',
                'backend_parameters': ['--api-key=param-secret'],
            },
            {'Authorization': 'Bearer param-secret'},
        ),
        # Nothing but the masked record mentions the key, or its text is a
        # template: there is no usable key, and the probe goes without one.
        ({}, None),
        ({'run_command': 'vllm serve /m --api-key {{ENGINE_KEY}}'}, None),
        ({'run_command': "vllm serve '/m --api-key unbalanced"}, None),
    ],
)
@pytest.mark.parametrize('backend', [BackendEnum.VLLM, BackendEnum.SGLANG])
def test_probe_never_sends_the_masked_key_of_injected_parameters(
    backend, config, expected_headers
):
    model = new_model(
        1,
        'qwen',
        1,
        huggingface_repo_id='org/qwen',
        backend=backend,
        categories=[CategoryEnum.LLM],
        **config,
    )
    mi = _instance(model)
    mi.injected_backend_parameters = redact_parameters(
        ['--api-key=run-secret'], tokenized=True
    )
    assert 'run-secret' not in mi.injected_backend_parameters[0]

    with patch_engine_request('GET') as get:
        get.return_value = SimpleNamespace(status_code=200, close=lambda: None)
        assert is_ready(backend, mi, '/v1/models', model=model) is True

    assert get.call_args.kwargs.get('headers') == expected_headers


def test_probe_failure_does_not_log_the_api_key(caplog):
    """An API key that is no valid header value is quoted by the HTTP client."""
    model = new_model(
        1,
        'qwen',
        1,
        huggingface_repo_id='org/qwen',
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        env={'VLLM_API_KEY': 'sk-secret\n'},
    )
    mi = _instance(model)

    with caplog.at_level(logging.DEBUG, logger='gpustack.worker.serve_manager'):
        assert is_ready(BackendEnum.VLLM, mi, '/v1/models', model=model) is False
        assert is_inference_ready(mi, model) is False

    assert 'InvalidHeader' in caplog.text
    assert 'sk-secret' not in caplog.text
