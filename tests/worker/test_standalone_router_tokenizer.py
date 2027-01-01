from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import ModelPublic, role_effective_model
from gpustack.worker.tokenizer_assets import SGLANG_TOKENIZER_DIR

_IMAGE = 'lmsysorg/sgl-router:v0.1.0'
_DIGEST = 'sha256:907d2519d4224a4d12c19214631b4b56bb8e7717b33cad0a90160a27e3f7c749'


def _frozen_sgl_router(*, kv_events, parameters=(), env=None):
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.server.pd.recipe_features import apply_pd_recipe_features
    from gpustack.worker.pd_execution import project_pd_execution_model

    mode = 'sglang-nixl'
    recipe = next(
        item
        for item in load_pd_mode_catalog().recipes[mode]
        if item.router == 'sgl-router'
    )
    mode_spec = apply_pd_recipe_features(
        recipe, ['kv_event_routing'] if kv_events else []
    )
    spec = {
        'id': 8,
        'name': 'qwen',
        'source': 'huggingface',
        'huggingface_repo_id': 'Qwen/Qwen3-0.6B',
        'created_at': '2026-11-01T00:00:00Z',
        'updated_at': '2026-11-01T00:00:00Z',
        'backend': 'SGLang',
        'disaggregation': {'mode': mode, 'topology': 'pd'},
        'gpu_type_selector': {'type': 'vgpu-pool'},
        'roles': [{'name': name} for name in ('prefill', 'decode', 'router')],
    }
    return project_pd_execution_model(
        ModelPublic.model_validate(spec),
        PDExecutionConfig(
            revision=1,
            spec=spec,
            plan={
                'mode': mode,
                'topology': 'pd',
                'router': 'sgl-router',
                'recipe_revision': 1,
                'catalog_digest': 'test',
                'mode_spec': mode_spec,
                'roles': {
                    'prefill': {'backend': 'SGLang', 'command_source': 'recipe'},
                    'decode': {'backend': 'SGLang', 'command_source': 'recipe'},
                    'router': {
                        'backend': 'sgl-router',
                        'backend_version': '0.1.0',
                        'image_name': _IMAGE,
                        'image_source': 'role_catalog',
                        'entrypoint': ['/usr/local/bin/sgl-router'],
                        'command_source': 'recipe',
                        'required_args': mode_spec.router.connection_args,
                        'backend_parameters': list(parameters),
                        'env': env or {},
                        'artifact': {
                            'image_name': _IMAGE,
                            'platform': 'linux/amd64',
                            'manifest_digest': _DIGEST,
                        },
                    },
                },
            },
        ),
    )


def _start_router(monkeypatch, tmp_path, frozen, *, model_path):
    from gpustack.utils.pd_router_launch import resolve_router_launch
    from gpustack.worker.backends.custom import CustomServer
    from gpustack.worker.pd_router import PeerAddress, apply_managed_router

    rendered = apply_managed_router(
        role_effective_model(frozen, 'router'),
        'router',
        peers={
            'prefill': [PeerAddress('10.0.0.1', 8101)],
            'decode': [PeerAddress('10.0.0.2', 8201)],
        },
        # The launch is rendered before the Worker resolves the model path.
        variables={
            'worker_ip': '10.0.0.3',
            'port': 8301,
            'model_name': 'qwen',
            'model_path': '',
        },
    )
    server = object.__new__(CustomServer)
    server._config = SimpleNamespace(system_default_container_registry='')
    server._fallback_registry = None
    server._model_spec = frozen
    server._model = rendered
    server._model_path = model_path
    server._router_launch = resolve_router_launch(frozen)
    server._model_instance = SimpleNamespace(
        id=9,
        name='router',
        role='router',
        pd_revision_id=1,
        ports=[8301],
        distributed_servers=None,
    )
    server._worker = SimpleNamespace(id=1)
    server.inference_backend = None
    server._get_deployment_metadata = Mock(
        return_value=SimpleNamespace(name='router', distributed=False)
    )
    server._get_configured_env = Mock(return_value={})
    server._get_configured_mounts = Mock()
    server._update_model_instance = Mock()
    deployer = Mock()
    factory = Mock(return_value=deployer)
    create_legacy_workload = Mock()
    monkeypatch.setattr(
        'gpustack.worker.backends.custom.create_workload', create_legacy_workload
    )
    monkeypatch.setattr('gpustack.worker.backends.custom.private_cpu_deployer', factory)
    monkeypatch.setattr(
        'gpustack.worker.backends.base.transform_workload_plan',
        lambda _config, workload, _registry: workload,
    )

    server._start()

    create_legacy_workload.assert_not_called()
    server._get_configured_mounts.assert_not_called()
    [container] = deployer.create.call_args.kwargs['workload'].containers
    assert not container.mounts
    injected = server._update_model_instance.call_args.kwargs[
        'injected_backend_parameters'
    ]
    return factory, container.execution.args, injected


def _tokenizer_directory(tmp_path):
    directory = tmp_path / '_tokenizers' / 'cache-key'
    directory.mkdir(parents=True, mode=0o755)
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        path = directory / name
        path.write_text('{}')
        path.chmod(0o644)
    return directory


@pytest.mark.parametrize(
    'kv_events, parameters, expected',
    [
        (
            False,
            ['--tokenizer-path={{model_path}}/tokenizer.json'],
            [f'--tokenizer-path={SGLANG_TOKENIZER_DIR}/tokenizer.json'],
        ),
        (
            True,
            ['--chat-template', '{{model_path}}/chat_template.jinja'],
            [
                '--tokenizer-path',
                f'{SGLANG_TOKENIZER_DIR}/tokenizer.json',
                '--chat-template',
                f'{SGLANG_TOKENIZER_DIR}/chat_template.jinja',
            ],
        ),
    ],
)
def test_standalone_router_maps_model_path_overrides_to_tokenizer_mount(
    monkeypatch, tmp_path, kv_events, parameters, expected
):
    from gpustack.utils.pd_router_launch import standalone_router_model_files

    frozen = _frozen_sgl_router(kv_events=kv_events, parameters=parameters)
    assert standalone_router_model_files(frozen, 'router') == 'tokenizer'
    directory = _tokenizer_directory(tmp_path)

    factory, args, injected = _start_router(
        monkeypatch, tmp_path, frozen, model_path=str(directory)
    )

    factory.assert_called_once_with(
        {'HOME': '/tmp', 'TMPDIR': '/tmp'}, tokenizer_directory=directory.resolve()
    )
    assert all(token in args for token in expected)
    assert not any('{{' in token or str(directory) in token for token in args)
    assert '{{' not in (injected or '')


def test_standalone_router_hub_tokenizer_override_needs_no_model_files(
    monkeypatch, tmp_path
):
    from gpustack.utils.pd_router_launch import standalone_router_model_files

    frozen = _frozen_sgl_router(
        kv_events=True, parameters=['--tokenizer-path', 'Qwen/Qwen3-0.6B']
    )
    assert standalone_router_model_files(frozen, 'router') == 'none'

    factory, args, _ = _start_router(monkeypatch, tmp_path, frozen, model_path=None)

    factory.assert_called_once_with(
        {'HOME': '/tmp', 'TMPDIR': '/tmp'}, tokenizer_directory=None
    )
    assert args[args.index('--tokenizer-path') + 1] == 'Qwen/Qwen3-0.6B'
    assert args.count('--tokenizer-path') == 1


@pytest.mark.parametrize(
    'kv_events, model_id, expected',
    [
        (False, "--model-id=it's", 'none'),
        (True, '--model-id=two words --tokenizer-path=hub', 'tokenizer'),
    ],
)
def test_standalone_router_keeps_resolved_model_id_intact(
    monkeypatch, tmp_path, kv_events, model_id, expected
):
    from gpustack.utils.pd_router_launch import standalone_router_model_files

    frozen = _frozen_sgl_router(kv_events=kv_events, parameters=[model_id])
    assert standalone_router_model_files(frozen, 'router') == expected

    path = str(_tokenizer_directory(tmp_path)) if expected == 'tokenizer' else None
    _, args, _ = _start_router(monkeypatch, tmp_path, frozen, model_path=path)
    assert model_id in args
    assert '--tokenizer-path=hub' not in args


def test_standalone_router_model_path_env_needs_tokenizer_files():
    from gpustack.utils.pd_router_launch import standalone_router_model_files

    frozen = _frozen_sgl_router(
        kv_events=False, env={'SGL_CHAT_TEMPLATE': '{{model_path}}/x.jinja'}
    )
    assert standalone_router_model_files(frozen, 'router') == 'tokenizer'
    assert standalone_router_model_files(frozen, 'prefill') is None


def _router_model(
    *, adapter=None, image_source='role_catalog', roles=('router',), parameters=()
):
    from gpustack.schemas.pd_modes import PDRouterProtocolEnum

    router = SimpleNamespace(
        adapter=adapter,
        protocol=PDRouterProtocolEnum.TWO_HOP,
        command=['/usr/local/bin/vllm-router', '--host', '{{worker_ip}}'],
        env={},
    )
    return SimpleNamespace(
        roles=[SimpleNamespace(name=name, default_suppressions=None) for name in roles],
        _frozen_pd_mode=SimpleNamespace(router=router),
        _frozen_pd_router=SimpleNamespace(
            image_source=image_source,
            backend_parameters=list(parameters),
            run_command=None,
            env={},
        ),
    )


@pytest.mark.parametrize(
    'model, expected',
    [
        (_router_model(), 'none'),
        (_router_model(image_source='engine'), None),
        (_router_model(image_source='role'), None),
        (_router_model(parameters=['--tokenizer', '{{model_path}}']), 'tokenizer'),
        (_router_model(adapter='motor_v1', image_source='recipe'), 'none'),
        (
            _router_model(adapter='motor_v1', roles=('router', 'kv-conductor')),
            'tokenizer',
        ),
    ],
)
def test_standalone_router_model_files_by_router_family(model, expected):
    from gpustack.utils.pd_router_launch import standalone_router_model_files

    assert standalone_router_model_files(model, 'router') == expected


@pytest.mark.parametrize(
    ('mode', 'router_backend', 'entrypoint'),
    [
        ('vllm-nixl', 'vLLM Router', ['/usr/local/bin/vllm-router']),
        (
            'sglang-nixl',
            'SGLang Model Gateway',
            ['python3', '-m', 'sglang_router.launch_router'],
        ),
    ],
)
@pytest.mark.parametrize('reads_tokenizer', [False, True])
def test_standalone_non_motor_catalog_routers_use_cpu_isolation_and_tokenizer_mount(
    monkeypatch, tmp_path, mode, router_backend, entrypoint, reads_tokenizer
):
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.utils.pd_router_launch import is_isolated_catalog_router
    from gpustack.worker.pd_execution import project_pd_execution_model

    recipe = next(
        item
        for item in load_pd_mode_catalog().recipes[mode]
        if item.router == router_backend
    )
    mode_spec = recipe.mode_spec
    engine_backend = 'vLLM' if mode == 'vllm-nixl' else 'SGLang'
    parameters = (
        ['--tokenizer-path={{model_path}}/tokenizer.json'] if reads_tokenizer else []
    )
    spec = {
        'id': 8,
        'name': 'qwen',
        'source': 'huggingface',
        'huggingface_repo_id': 'Qwen/Qwen3-0.6B',
        'created_at': '2026-11-01T00:00:00Z',
        'updated_at': '2026-11-01T00:00:00Z',
        'backend': engine_backend,
        'disaggregation': {'mode': mode, 'topology': 'pd'},
        'roles': [{'name': name} for name in ('prefill', 'decode', 'router')],
    }
    frozen = project_pd_execution_model(
        ModelPublic.model_validate(spec),
        PDExecutionConfig(
            revision=1,
            spec=spec,
            plan={
                'mode': mode,
                'topology': 'pd',
                'router': router_backend,
                'recipe_revision': 1,
                'catalog_digest': 'test',
                'mode_spec': mode_spec,
                'roles': {
                    'prefill': {'backend': engine_backend, 'command_source': 'recipe'},
                    'decode': {'backend': engine_backend, 'command_source': 'recipe'},
                    'router': {
                        'backend': router_backend,
                        'backend_version': '0.1.18',
                        'image_name': 'example/standalone-router:v1',
                        'image_source': 'role_catalog',
                        'entrypoint': entrypoint,
                        'command_source': 'recipe',
                        'required_args': mode_spec.router.connection_args,
                        'backend_parameters': parameters,
                        'artifact': {
                            'image_name': 'example/standalone-router:v1',
                            'platform': 'linux/amd64',
                            'manifest_digest': _DIGEST,
                        },
                    },
                },
            },
        ),
    )
    assert is_isolated_catalog_router(frozen, 'router')
    assert not is_isolated_catalog_router(frozen, 'prefill')

    directory = _tokenizer_directory(tmp_path) if reads_tokenizer else None
    factory, args, _ = _start_router(
        monkeypatch,
        tmp_path,
        frozen,
        model_path=str(directory) if directory else None,
    )
    factory.assert_called_once_with(
        {'HOME': '/tmp', 'TMPDIR': '/tmp'},
        tokenizer_directory=directory.resolve() if directory else None,
    )
    if reads_tokenizer:
        assert f'--tokenizer-path={SGLANG_TOKENIZER_DIR}/tokenizer.json' in args
        assert not any(
            '{{model_path}}' in token or str(directory) in token for token in args
        )
