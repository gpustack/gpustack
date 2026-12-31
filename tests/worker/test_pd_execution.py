from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import (
    ModelInstancePublic,
    ModelPublic,
    role_effective_model,
)
from gpustack.worker.pd_execution import read_model_for_instance


def _custom_execution(topology, prefill):
    from gpustack.worker.pd_execution import project_pd_execution_model

    names = ["prefill", "decode", "router"]
    if topology == "epd":
        names.insert(0, "encoder")
    spec = {
        "id": 8,
        "name": "qwen",
        "source": "local_path",
        "local_path": "/model",
        "created_at": "2026-11-01T00:00:00Z",
        "updated_at": "2026-11-01T00:00:00Z",
        "disaggregation": {"mode": "custom", "topology": topology},
        "roles": [{"name": name} for name in names],
    }
    return project_pd_execution_model(
        ModelPublic.model_validate(spec),
        PDExecutionConfig(
            revision=2,
            spec=spec,
            plan={
                "mode": "custom",
                "topology": topology,
                "router": "Custom",
                "recipe_revision": 1,
                "catalog_digest": "test",
                "mode_spec": {"name": "custom", "roles": {}},
                "roles": {
                    name: {
                        "backend": "vLLM",
                        "image_name": "example/engine:1",
                        "command_source": "backend_version",
                        **(prefill if name == "prefill" else {}),
                    }
                    for name in names
                },
            },
        ),
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["--chat-template=it's one --tp=4"],
        ["--chat-template", "   two words  "],
        ["--chat-template", ""],
        ["--chat-template", "-not a flag it's"],
        ["--tokenizer", "/models/tokenizer with spaces"],
        ['--config={"key": "quoted value"}'],
        ['--label=prefix ={"key": "it\'s"}'],
        ["--lora-modules", "a=/a", " b=/b ", "c=/c", "--tp=4"],
    ],
)
def test_frozen_pd_parameters_reach_worker_as_argv(argv):
    from gpustack.worker.backends.base import InferenceServer

    bound = _custom_execution("pd", {"backend_parameters": argv})
    server = SimpleNamespace(
        _model=role_effective_model(bound, "prefill"),
        _pd_injection=lambda: None,
        _template_variables=dict,
        _parameter_format=lambda: None,
    )

    assert InferenceServer._flatten_backend_param(server) == argv


@pytest.mark.parametrize("live_family", ["SGLang", None])
def test_bound_family_controls_worker_launch_after_backend_edit(live_family):
    from gpustack.schemas.inference_backend import InferenceBackend, ParameterFormatEnum
    from gpustack.schemas.models import get_backend_family
    from gpustack.worker.serve_manager import ServeManager, _instance_server_class
    from gpustack.worker.backends.vllm import VLLMServer

    bound = _custom_execution(
        "pd",
        {
            "backend": "vendor",
            "backend_family": "vLLM",
            "backend_version": "nightly",
            "entrypoint": ["/saved/entrypoint", "serve"],
            "run_command": "{{model_path}} --tp={{WIDTH}}",
            "backend_parameters": ["--max-model-len", "8192"],
            "env": {"WIDTH": "2"},
        },
    )
    model = role_effective_model(bound, "prefill")
    instance = SimpleNamespace(role="prefill", pd_revision_id=2, port=40000)
    manager = object.__new__(ServeManager)
    manager._get_model = Mock(return_value=model)
    manager._inference_backend_manager = Mock()
    lookup = manager._inference_backend_manager.get_backend_by_name
    definition = InferenceBackend.model_validate(
        {
            "backend_name": "vendor",
            "backend_family": live_family,
            "parameter_format": ParameterFormatEnum.EQUAL,
            "version_configs": {
                "nightly": {
                    "entrypoint": "/current/entrypoint",
                    "run_command": "{{model_path}} --tp=8",
                    "env": {"WIDTH": "8"},
                }
            },
        }
    )
    lookup.return_value = definition
    family = manager._get_engine_family(instance, model)
    assert _instance_server_class(None, instance, family) is VLLMServer
    assert get_backend_family(model, {}) == "vLLM"
    assert model.backend == "vendor"
    assert model.backend_version == "nightly"
    assert "_frozen_pd_engine_roles" not in model.model_dump()

    allocation, launch_definition = manager._get_launch_model(instance)
    assert launch_definition is definition
    assert allocation._vllm_entrypoint_args == ["/saved/entrypoint", "serve"]
    assert allocation._vllm_command_env == {"WIDTH": "2"}

    server = object.__new__(VLLMServer)
    server._model_spec, server._model = bound, model
    server._model_instance = instance
    server._model_path = "/saved/weights"
    server.inference_backend = launch_definition
    server._pd_injection = lambda **_: None
    server._pd_template_variables = dict
    server._template_variables = dict
    assert server._get_configured_entrypoint() == ["/saved/entrypoint", "serve"]
    assert server.build_versioned_command_args([]) == (
        ["/saved/weights", "--tp=2"],
        False,
    )
    assert server._flatten_backend_param() == ["--max-model-len=8192"]

    lookup.return_value = None
    fallback = manager._get_engine_backend(instance, model)
    assert fallback.backend_name == "vendor"
    assert fallback.backend_family == "vLLM"


@pytest.mark.parametrize("topology", ["pd", "epd"])
def test_custom_engine_ports_are_reserved_without_injecting_connectors(topology):
    from gpustack.schemas.models import PortBand
    from gpustack.utils.model_ports import connector_port_requests
    from gpustack.worker.backends.custom import CustomServer
    from gpustack.worker.pd_injection import render_pd_injection

    bound = _custom_execution(
        topology,
        {
            "ports": [{"name": "publisher", "count": 2}],
            "run_command": "/opt/serve --publisher {{ports.publisher}}",
        },
    )
    instance = SimpleNamespace(
        name="prefill-1",
        model_name="qwen",
        role="prefill",
        port=8001,
        named_ports={"publisher": PortBand(base=9100, count=2)},
    )
    assert connector_port_requests(bound, "prefill", [0]) == [("publisher", 2)]
    assert render_pd_injection(bound, instance, {}) is None

    server = object.__new__(CustomServer)
    server._model_spec = bound
    server._model = role_effective_model(bound, "prefill")
    server._model_instance = instance
    server._model_path = "/model"
    server.inference_backend = Mock()
    server._get_serving_port = Mock(return_value=8001)
    server._flatten_backend_param = Mock(return_value=[])
    command, _ = server._build_command_args()
    assert command == [
        "/opt/serve",
        "--publisher",
        "9100",
    ]
    server.inference_backend.replace_command_param.assert_not_called()


def test_custom_epd_reserves_the_backend_port_count_verbatim():
    from gpustack.utils.model_ports import connector_port_requests

    bound = _custom_execution("epd", {"ports": [{"name": "ec_control", "count": 1}]})
    assert connector_port_requests(bound, "prefill", [0, 1]) == [("ec_control", 1)]


@pytest.mark.parametrize("image_source", ["runner", "role"])
def test_bound_engine_image_retains_managed_runner_provenance(image_source):
    from gpustack.worker.backends.vllm import VLLMServer

    dependencies = {"vllm": "0.33.0"}
    bound = _custom_execution(
        "pd",
        {
            "image_source": image_source,
            "artifact": {
                "image_name": "example/engine:1",
                "dependencies": dependencies,
            },
        },
    )
    server = object.__new__(VLLMServer)
    server._model_spec = bound
    server._model = role_effective_model(bound, "prefill")
    server._model_instance = SimpleNamespace(role="prefill")
    server.inference_backend = None

    assert server._resolve_image() == ("example/engine:1", None)
    if image_source == "runner":
        assert server._resolved_runner_image
        assert server._resolved_image_dependencies == dependencies
    else:
        assert not server._resolved_runner_image
        assert server._resolved_image_dependencies is None


@pytest.mark.parametrize(
    "frozen,expected",
    [
        (["/old/entrypoint", "serve"], ["/old/entrypoint", "serve"]),
        (None, ["vllm", "serve"]),
    ],
)
def test_vllm_launch_reads_frozen_entrypoint_even_when_backend_changes(
    frozen, expected
):
    from gpustack.worker.backends.vllm import VLLMServer

    bound = _custom_execution("pd", {"entrypoint": frozen})
    server = object.__new__(VLLMServer)
    server._model_spec = bound
    server._model = role_effective_model(bound, "prefill")
    server._model_instance = SimpleNamespace(
        id=1, name="prefill-1", role="prefill", distributed_servers=None
    )
    server.inference_backend = Mock()
    server.inference_backend.get_container_entrypoint.return_value = ["/new/entrypoint"]
    server._get_deployment_metadata = Mock(
        return_value=SimpleNamespace(distributed=False)
    )
    server._get_configured_env = Mock(return_value={})
    server._get_configured_image = Mock(return_value="example/engine:1")
    server._get_serving_port = Mock(return_value=8000)
    server._build_command_args = Mock(return_value=([], []))
    server._set_epd_nixl_conv_state_layout = Mock()
    server._get_serving_command_script = Mock(return_value=None)
    server._update_model_instance = Mock()
    server._create_workload = Mock()

    server._start()

    assert server._create_workload.call_args.kwargs["command"] == expected
    server.inference_backend.get_container_entrypoint.assert_not_called()
    assert server.build_versioned_command_args(["serve-default"]) == (
        ["serve-default"],
        True,
    )
    server.inference_backend.get_version_config.assert_not_called()


@pytest.mark.parametrize(
    ("image_name", "pull_reference"),
    [
        (None, "example/runner:0.33.0"),
        ("example/runner:0.33.0", "example/runner:0.33.0"),
        (
            "example/runner:0.33.0@sha256:" + "b" * 64,
            "example/runner:0.33.0@sha256:" + "b" * 64,
        ),
    ],
)
def test_worker_uses_bound_parameters_image_recipe_and_environment(
    image_name, pull_reference
):
    digest = "sha256:" + "a" * 64
    live = {
        "id": 1,
        "name": "qwen",
        "source": "local_path",
        "local_path": "/new-model",
        "created_at": "2026-11-01T00:00:00Z",
        "updated_at": "2026-11-01T00:00:00Z",
        "stale": True,
        "env": {"CHANGED": "since saving"},
        "disaggregation": {"mode": "vllm-nixl"},
        "roles": [{"name": "prefill"}],
    }
    plan = PDExecutionConfig(
        revision=12,
        spec={
            "local_path": "/old-model",
            "disaggregation": {"mode": "vllm-nixl"},
            "roles": [{"name": "prefill"}],
        },
        plan={
            "mode": "vllm-nixl",
            "topology": "pd",
            "router": "vLLM Router",
            "recipe_revision": 1,
            "features": ["kv_event_routing"],
            "catalog_digest": "sha256:test",
            "mode_spec": {"name": "vllm-nixl", "roles": {"prefill": {}}},
            "roles": {
                "prefill": {
                    "backend": "vLLM",
                    "backend_version": "0.33.0",
                    "image_name": image_name,
                    "command_source": "recipe",
                    "entrypoint": ["gpustack-vllm-kv-events", "serve"],
                    "backend_parameters": ["--tensor-parallel-size", "1"],
                    "env": {"KEEP": "saved"},
                    "artifact": {
                        "image_name": "example/runner:0.33.0",
                        "manifest_digest": digest,
                    },
                    "ports": [{"name": "kv_side_channel", "count": 1}],
                }
            },
        },
    )
    clientset = SimpleNamespace(
        models=SimpleNamespace(get=Mock(return_value=ModelPublic.model_validate(live))),
        model_instances=SimpleNamespace(
            get_pd_execution_config=Mock(return_value=plan)
        ),
    )
    instance = ModelInstancePublic.model_validate(
        {
            **live,
            "id": 9,
            "model_id": 1,
            "model_name": "qwen",
            "role": "prefill",
            "pd_revision_id": 12,
        }
    )

    frozen = read_model_for_instance(clientset, instance)
    projected = role_effective_model(frozen, "prefill")

    assert projected.local_path == "/old-model"
    assert projected.image_name == pull_reference
    assert projected.backend_version == "0.33.0"
    assert projected.backend_parameters == ["--tensor-parallel-size", "1"]
    assert projected.env == {"KEEP": "saved"}
    assert projected._frozen_pd_mode.role("prefill").ports[0].name == "kv_side_channel"
    assert frozen._frozen_pd_entrypoints["prefill"] == [
        "gpustack-vllm-kv-events",
        "serve",
    ]
    clientset.model_instances.get_pd_execution_config.assert_called_once_with(id=9)


@pytest.mark.parametrize('kv_events', [False, True])
@pytest.mark.parametrize('source', ['local_path', 'huggingface'])
def test_bound_standalone_sglang_router_uses_direct_argv_and_cpu(
    monkeypatch, tmp_path, kv_events, source
):
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.server.pd.recipe_features import apply_pd_recipe_features
    from gpustack.utils.pd_router_launch import (
        resolve_router_launch,
        standalone_router_model_files,
    )
    from gpustack.worker.backends.custom import CustomServer
    from gpustack.worker.pd_execution import project_pd_execution_model
    from gpustack.worker.pd_router import (
        PeerAddress,
        apply_managed_router,
        managed_router_health_path,
    )

    mode = 'sglang-nixl'
    recipe = next(
        item
        for item in load_pd_mode_catalog().recipes[mode]
        if item.router == 'sgl-router'
    )
    mode_spec = apply_pd_recipe_features(
        recipe, ['kv_event_routing'] if kv_events else []
    )
    image = 'gpustack/mirrored-sgl-router:v0.1.0'
    digest = 'sha256:907d2519d4224a4d12c19214631b4b56bb8e7717b33cad0a90160a27e3f7c749'
    entrypoint = '/usr/local/bin/sgl-router'
    names = ['prefill', 'decode', 'router']
    spec = {
        'id': 8,
        'name': 'qwen',
        'source': source,
        **(
            {'local_path': '/models/qwen'}
            if source == 'local_path'
            else {'huggingface_repo_id': 'Qwen/Qwen3-0.6B'}
        ),
        'created_at': '2026-11-01T00:00:00Z',
        'updated_at': '2026-11-01T00:00:00Z',
        'backend': 'SGLang',
        'disaggregation': {'mode': mode, 'topology': 'pd'},
        'gpu_type_selector': {'type': 'vgpu-pool'},
        'roles': [{'name': name} for name in names],
    }
    frozen = project_pd_execution_model(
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
                        'image_name': image,
                        'image_source': 'role_catalog',
                        'entrypoint': [entrypoint],
                        'command_source': 'recipe',
                        'required_args': mode_spec.router.connection_args,
                        'artifact': {
                            'image_name': image,
                            'platform': 'linux/amd64',
                            'manifest_digest': digest,
                        },
                    },
                },
            },
        ),
    )
    rendered = apply_managed_router(
        role_effective_model(frozen, 'router'),
        'router',
        peers={
            'prefill': [PeerAddress('10.0.0.1', 8101)],
            'decode': [PeerAddress('10.0.0.2', 8201)],
        },
        variables={'worker_ip': '10.0.0.3', 'port': 8301, 'model_name': 'qwen'},
    )

    server = object.__new__(CustomServer)
    server._config = SimpleNamespace(system_default_container_registry='')
    server._fallback_registry = None
    server._model_spec = frozen
    server._model = rendered
    model_directory = tmp_path / (
        'local-model' if source == 'local_path' else '_tokenizers/cache-key'
    )
    model_directory.mkdir(parents=True, mode=0o755)
    server._model_path = str(model_directory) if kv_events else None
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
    server._get_injected_backend_parameters = Mock(return_value=[])
    server._update_model_instance = Mock()
    server._record_injected_env = Mock()
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        path = model_directory / name
        path.write_text('{}')
        path.chmod(0o644)
    if source == 'local_path':
        (model_directory / 'model.safetensors').write_bytes(b'weights')
    deployer = Mock()
    deployer_factory = Mock(return_value=deployer)
    create_legacy_workload = Mock()
    monkeypatch.setattr(
        'gpustack.worker.backends.custom.create_workload', create_legacy_workload
    )
    monkeypatch.setattr(
        'gpustack.worker.backends.custom.private_cpu_deployer', deployer_factory
    )
    monkeypatch.setattr(
        'gpustack.worker.backends.base.transform_workload_plan',
        lambda _config, workload, _registry: workload,
    )

    server._start()

    deployer_factory.assert_called_once_with(
        {'HOME': '/tmp', 'TMPDIR': '/tmp'},
        tokenizer_directory=model_directory.resolve() if kv_events else None,
    )
    # The recorded environment is the one the Router container receives.
    server._record_injected_env.assert_called_once_with(
        {'HOME': '/tmp', 'TMPDIR': '/tmp'}
    )
    assert standalone_router_model_files(frozen, 'router') == (
        'tokenizer' if kv_events else 'none'
    )
    assert standalone_router_model_files(frozen, 'prefill') is None
    create_legacy_workload.assert_not_called()
    server._get_configured_mounts.assert_not_called()
    workload = deployer.create.call_args.kwargs['workload']
    assert not workload.containers[0].mounts
    [container] = workload.containers
    assert container.image == image
    assert container.execution.command == [entrypoint]
    assert container.execution.args == [
        '--model-id',
        'qwen',
        *([] if kv_events else ['--no-tokenizer']),
        '--host',
        '10.0.0.3',
        '--port',
        '8301',
        *(
            [
                '--tokenizer-path',
                '/run/gpustack-sgl-router-tokenizer/tokenizer.json',
                '--chat-routing',
                'reorg',
                '--policy',
                'cache_aware',
            ]
            if kv_events
            else []
        ),
        '--worker-urls',
        'http://10.0.0.1:8101',
        'http://10.0.0.2:8201',
    ]
    assert managed_router_health_path(frozen, 'router') == '/readyz'
    assert not container.files
    assert set(container.resources) == {'cpu', 'memory'}
    assert container.execution.privileged is False
    assert workload.instance_type is None


def test_orm_loaded_legacy_model_has_no_required_private_state():
    from gpustack.schemas.models import Model, RoleSpec

    model = Model(
        id=1,
        name="pd",
        source="local_path",
        local_path="/model",
        roles=[RoleSpec(name="prefill")],
    )
    # ORM-loaded SQLModel rows can have no Pydantic private attribute storage.
    object.__setattr__(model, "__pydantic_private__", None)
    effective = role_effective_model(model, "prefill")
    assert effective._frozen_pd_mode is None
    assert effective._frozen_pd_router is None


@pytest.mark.parametrize(
    "image",
    [
        "gpustack/mirrored-vllm-router:v0.1.17",
        "gpustack/mirrored-sgl-router:v0.1.0",
        "gpustack/mirrored-mindie-motor:3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12",
    ],
)
@pytest.mark.parametrize(
    ("registry", "namespace", "fallback", "expected_prefix"),
    [
        (None, None, "quay.io", "quay.io/gpustack/"),
        ("registry.internal:5000", None, "quay.io", "registry.internal:5000/gpustack/"),
        (None, "corp", "quay.io", "quay.io/corp/"),
        ("registry.internal:5000", "corp", "quay.io", "registry.internal:5000/corp/"),
    ],
)
def test_mirrored_standalone_router_images_respect_registry_and_namespace_overrides(
    image, registry, namespace, fallback, expected_prefix
):
    from gpustack.utils.config import apply_registry_override_to_image

    config = SimpleNamespace(
        system_default_container_registry=registry,
        container_namespace=namespace,
    )
    repo_and_tag = image.removeprefix("gpustack/")
    assert (
        apply_registry_override_to_image(config, image, fallback)
        == f"{expected_prefix}{repo_and_tag}"
    )


def test_pull_reference_uses_versioned_tag_unless_user_explicitly_pins_digest():
    from gpustack.schemas.pd_mode_resolution import PDImageArtifact, PDResolvedRole

    digest = "sha256:" + "a" * 64
    pinned_digest = "sha256:" + "b" * 64
    artifact = PDImageArtifact(
        image_name="gpustack/mirrored-vllm-router:v0.1.17",
        platform="linux/amd64",
        manifest_digest=digest,
    )
    assert artifact.pull_reference == "gpustack/mirrored-vllm-router:v0.1.17"

    tagged_role = PDResolvedRole(
        backend="vLLM Router",
        image_name="gpustack/mirrored-vllm-router:v0.1.17",
        command_source="recipe",
        artifact=artifact,
    )
    assert tagged_role.pull_reference == "gpustack/mirrored-vllm-router:v0.1.17"

    pinned_role = PDResolvedRole(
        backend="vLLM Router",
        image_name=f"gpustack/mirrored-vllm-router@{pinned_digest}",
        command_source="recipe",
        artifact=artifact,
    )
    assert (
        pinned_role.pull_reference == f"gpustack/mirrored-vllm-router@{pinned_digest}"
    )

    artifact_only_role = PDResolvedRole(
        backend="vLLM Router",
        image_name=None,
        command_source="recipe",
        artifact=artifact,
    )
    assert artifact_only_role.pull_reference == "gpustack/mirrored-vllm-router:v0.1.17"


def test_frozen_run_command_renders_pd_injection_and_template_variables():
    from gpustack.worker.backends.vllm import VLLMServer
    from gpustack.worker.pd_injection import PDInjection

    bound = _custom_execution(
        "pd",
        {
            "run_command": (
                "--model {{model_path}} --port {{port}} --nic {{net_device}} "
                "--kv-rank {{kv_rank}} --decode-tp {{roles.decode.tensor_parallel_size}} "
                "--host {{VLLM_NIXL_SIDE_CHANNEL_HOST}} --endpoint {{ENDPOINT}}"
            ),
            "env": {"ENDPOINT": "{{worker_ip}}:{{port}}"},
        },
    )
    server = object.__new__(VLLMServer)
    server._model_spec = bound
    server._model = role_effective_model(bound, "prefill")
    server._model_path = "/models/default"
    server._model_instance = SimpleNamespace(
        id=1, name="prefill-1", model_name="qwen", role="prefill", port=8000
    )
    server._worker = SimpleNamespace(ip="10.0.0.1")
    server._get_selected_gpu_devices = lambda: []
    server._pd_injection = Mock(
        return_value=PDInjection(
            env={"VLLM_NIXL_SIDE_CHANNEL_HOST": "10.0.0.1"},
            variables={
                "net_device": "eth1",
                "kv_rank": 0,
                "roles.decode.tensor_parallel_size": 4,
                "model_path": "/models/from-injection",
                "port": 8000,
            },
        )
    )
    server._pd_template_variables = Mock(return_value={"net_device": "unused"})

    args, uses_default = server.build_versioned_command_args(
        ["--default"], model_path="/models/override", port=9100
    )

    assert not uses_default
    assert args == [
        "--model",
        "/models/override",
        "--port",
        "9100",
        "--nic",
        "eth1",
        "--kv-rank",
        "0",
        "--decode-tp",
        "4",
        "--host",
        "10.0.0.1",
        "--endpoint",
        "10.0.0.1:9100",
    ]
    server._pd_injection.assert_called_once_with(port=9100)
    server._pd_template_variables.assert_not_called()


def test_frozen_run_command_falls_back_to_pd_template_variables_without_injection():
    from gpustack.worker.backends.custom import CustomServer

    bound = _custom_execution(
        "pd",
        {
            "run_command": (
                "serve --model {{model_path}} --port {{port}} "
                "--nic {{net_device}} --image {{runner_image}}"
            ),
        },
    )
    server = object.__new__(CustomServer)
    server._model_spec = bound
    server._model = role_effective_model(bound, "prefill")
    server._model_path = "/models/qwen"
    server._model_instance = SimpleNamespace(
        id=1, name="prefill-1", model_name="qwen", role="prefill", port=8000
    )
    server._worker = SimpleNamespace(ip="10.0.0.1")
    server._get_selected_gpu_devices = lambda: []
    server._pd_injection = Mock(return_value=None)
    server._pd_template_variables = Mock(
        return_value={"net_device": "eth2", "runner_image": "example/runner:1"}
    )

    args, uses_default = server.build_versioned_command_args(["--default"], port=8080)

    assert not uses_default
    assert args == [
        "serve",
        "--model",
        "/models/qwen",
        "--port",
        "8080",
        "--nic",
        "eth2",
        "--image",
        "example/runner:1",
    ]
    server._pd_injection.assert_called_once_with(port=8080)
    server._pd_template_variables.assert_called_once_with()


@pytest.mark.parametrize(
    ("mode_name", "router_backend"),
    [
        ("sglang-mooncake", "SGLang Router"),
        ("vllm-nixl", "vLLM Router"),
    ],
)
def test_project_pd_execution_synthesizes_managed_router_when_omitted_from_spec(
    mode_name, router_backend
):
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.worker.pd_execution import project_pd_execution_model

    spec = {
        "name": "pd-no-router",
        "source": "local_path",
        "local_path": "/models/qwen",
        "backend": "SGLang" if mode_name.startswith("sglang") else "vLLM",
        "replicas": 1,
        "disaggregation": {"mode": mode_name},
        "roles": [
            {"name": "prefill", "replicas": 1},
            {"name": "decode", "replicas": 1},
        ],
    }
    live = ModelPublic.model_validate(
        {
            **spec,
            "id": 10,
            "created_at": "2026-11-01T00:00:00Z",
            "updated_at": "2026-11-01T00:00:00Z",
        }
    )
    config = PDExecutionConfig(
        revision=1,
        spec=spec,
        plan={
            "mode": mode_name,
            "topology": "pd",
            "router": router_backend,
            "recipe_revision": 1,
            "catalog_digest": "sha256:test",
            "mode_spec": get_pd_mode(mode_name).model_dump(mode="json"),
            "roles": {
                "prefill": {
                    "backend": spec["backend"],
                    "image_name": "example/engine:1",
                    "command_source": "recipe",
                },
                "decode": {
                    "backend": spec["backend"],
                    "image_name": "example/engine:1",
                    "command_source": "recipe",
                },
                "router": {
                    "backend": router_backend,
                    "image_name": "example/router:1",
                    "command_source": "recipe",
                    "entrypoint": ["python3", "-m", "router"],
                    "required_args": ["--port", "{{port}}"],
                    "env": {"ROUTER_MODE": mode_name},
                },
            },
        },
    )

    projected = project_pd_execution_model(live, config)

    roles = {role.name: role for role in projected.roles}
    assert set(roles) == {"prefill", "decode", "router"}
    assert roles["router"].replicas == 1
    assert roles["router"].backend == router_backend
    assert roles["router"].image_name == "example/router:1"
    assert projected._frozen_pd_mode.router.image == "example/router:1"
    assert projected._frozen_pd_mode.router.command == [
        "python3",
        "-m",
        "router",
        "--port",
        "{{port}}",
    ]
    assert [role.name for role in live.roles] == ["prefill", "decode"]


def test_project_pd_execution_still_rejects_omitted_user_provided_router():
    from gpustack.worker.pd_execution import project_pd_execution_model

    spec = {
        "name": "custom-no-router",
        "source": "local_path",
        "local_path": "/models/qwen",
        "backend": "Custom",
        "replicas": 1,
        "disaggregation": {"mode": "custom"},
        "roles": [
            {"name": "prefill", "replicas": 1},
            {"name": "decode", "replicas": 1},
        ],
    }
    live = ModelPublic.model_validate(
        {
            **spec,
            "id": 11,
            "created_at": "2026-11-01T00:00:00Z",
            "updated_at": "2026-11-01T00:00:00Z",
        }
    )
    config = PDExecutionConfig(
        revision=1,
        spec=spec,
        plan={
            "mode": "custom",
            "topology": "pd",
            "router": "Custom",
            "recipe_revision": 1,
            "catalog_digest": "sha256:test",
            "mode_spec": {
                "name": "custom",
                "roles": {"prefill": {}, "decode": {}},
                "router": {"protocol": "user_provided"},
            },
            "roles": {
                "prefill": {"backend": "Custom", "command_source": "role"},
                "decode": {"backend": "Custom", "command_source": "role"},
                "router": {"backend": "Custom", "command_source": "role"},
            },
        },
    )

    with pytest.raises(ValueError, match="does not cover the saved deployment roles"):
        project_pd_execution_model(live, config)
