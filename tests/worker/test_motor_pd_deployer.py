import io
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from pydantic import SecretStr

from gpustack.client.motor_client import get_motor_launch_material
from gpustack.schemas.models import (
    ModelConfigSnapshot,
    ModelInstanceLaunchIdentity,
    PortBand,
)
from gpustack.server.pd.motor_config import MOTOR_TOKENIZER_DIR, coordinator_config
from gpustack.worker.backends import motor
from gpustack.worker.motor_deployer import (
    MotorDockerDeployer,
    MotorKubernetesDeployer,
    assert_runtime_contract,
    motor_docker_options,
    motor_environment,
)


@pytest.mark.parametrize(
    ('status', 'message'),
    [(409, r'KV Conductor is not ready \(HTTP 409\)'), (200, 'validation errors')],
)
def test_motor_launch_errors_explain_failure_without_showing_private_material(
    status, message
):
    instance = SimpleNamespace(
        id=1, pd_revision_id=2, group_id="group", restart_count=0, spec_digest="digest"
    )
    clientset = Mock()
    clientset.http_client.get_httpx_client.return_value.get.return_value = (
        httpx.Response(
            status,
            json={"message": "private-material", "management_key": "private-material"},
        )
    )

    with pytest.raises(ValueError, match=message) as error:
        get_motor_launch_material(clientset, instance)

    assert "private-material" not in str(error.value)


def test_motor_cpu_runtime_drops_host_accelerators_and_privilege():
    assert_runtime_contract()
    mirrored = {
        "privileged": True,
        "runtime": "ascend",
        "devices": ["/dev/davinci0"],
        "mounts": ["engine-weights"],
        "ipc_mode": "host",
        "pid_mode": "host",
        "environment": {"ASCEND_RT_VISIBLE_DEVICES": "0"},
    }
    options = motor_docker_options(mirrored, {"TZ": "UTC"})

    assert options["runtime"] == "runc"
    assert not options["privileged"]
    assert not options["devices"]
    assert not options["device_requests"]
    assert not options["mounts"]
    assert options["ipc_mode"] == "private"
    assert options["pid_mode"] != "host"
    assert options["user"] == "1000:1000"
    assert "ASCEND_RT_VISIBLE_DEVICES" not in options["environment"]


def test_motor_offline_cpu_tokenizer_has_a_writable_compiler_cache():
    env = motor_environment(tokenizer_offline=True)
    assert env["TORCHINDUCTOR_CACHE_DIR"] == "/tmp/gpustack-motor-torchinductor"
    assert env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"


@pytest.mark.parametrize(
    "name", ["TORCHINDUCTOR_CACHE_DIR", "TORCH_DEVICE_BACKEND_AUTOLOAD"]
)
def test_motor_keeps_the_cpu_tokenizer_environment_platform_managed(name):
    with pytest.raises(
        ValueError, match="Motor environment variables are platform managed"
    ):
        motor_environment({name: "override"}, tokenizer_offline=True)


def test_motor_prepares_bound_router_without_backend_definition(monkeypatch):
    server = motor.MotorServer.__new__(motor.MotorServer)
    server.inference_backend = None
    server._model_spec = object()
    projected = SimpleNamespace(image_name='motor:test', run_command=None)
    monkeypatch.setattr(motor, 'apply_managed_router', Mock(return_value=projected))

    assert server._apply_managed_router(object()) is projected
    assert server.inference_backend.backend_name == 'Custom'


@pytest.fixture
def affinity_motor(monkeypatch, tmp_path):
    instance = SimpleNamespace(
        id=1,
        model_name="qwen3-8b-motor",
        port=40000,
        named_ports={
            "management": PortBand(base=40001),
            "prometheus": PortBand(base=40002),
        },
    )
    conductor = SimpleNamespace(host="10.0.0.2", port=40003)
    material = SimpleNamespace(
        management_key=SecretStr("fixture-management-key"),
        coordinator_config=coordinator_config(instance, conductor=conductor),
        conductor_endpoint=conductor,
    )
    monkeypatch.setattr(motor, "get_motor_launch_material", lambda *_: material)
    deployer = Mock()
    deployer.is_supported.return_value = True
    factory = Mock(return_value=deployer)
    monkeypatch.setattr(motor, "MotorDockerDeployer", factory)

    server = motor.MotorServer.__new__(motor.MotorServer)
    server._clientset = object()
    server._model_instance = instance
    server._model_path = str(tmp_path / "model")
    server._model = SimpleNamespace(env={})
    server._get_configured_image = lambda: "motor:test"
    server._get_configured_resources = lambda: None
    server._get_deployment_metadata = lambda: SimpleNamespace(name="motor")
    server._pd_injection = lambda: None
    server._transform_workload_plan = lambda workload, **_: workload
    server._update_model_instance = Mock()
    return server, material, factory, deployer


def test_motor_affinity_stages_only_validated_tokenizer_files(affinity_motor, tmp_path):
    server, material, factory, deployer = affinity_motor
    user_env = {"TZ": "UTC"}
    launch_env = {**user_env, "ROUTER_SOURCE": "recipe"}
    server._model.env = launch_env
    server._model_config_snapshot = ModelConfigSnapshot(
        env=user_env,
        launch_identity=ModelInstanceLaunchIdentity(
            instance_id=1, worker_id=1, pid=1, restart_count=0
        ),
    )
    directory = tmp_path / "model"
    directory.mkdir()
    tokenizer_files = {"tokenizer.json": b"{}", "tokenizer_config.json": b"{}"}
    for name, data in tokenizer_files.items():
        (directory / name).write_bytes(data)
    (directory / "model.safetensors").write_bytes(b"weights")

    server.start()

    scheduler = material.coordinator_config["motor_coordinator_config"][
        "scheduler_config"
    ]
    assert scheduler["kv_conductor_config"]["model_path"] == MOTOR_TOKENIZER_DIR
    factory.assert_called_once_with(
        material.management_key,
        material.coordinator_config,
        launch_env,
        tokenizer_files=tokenizer_files,
    )
    (container,) = deployer.create.call_args.kwargs["workload"].containers
    assert not container.mounts
    assert {item.name: item.value for item in container.envs} == motor_environment(
        launch_env, tokenizer_offline=True
    )
    snapshot = server._update_model_instance.call_args.kwargs["model_config_snapshot"]
    assert snapshot.env == user_env
    assert snapshot.injected_env == motor_environment(
        {"ROUTER_SOURCE": "recipe"}, tokenizer_offline=True
    )


def test_motor_affinity_reports_missing_tokenizer(affinity_motor):
    server, _, factory, _ = affinity_motor

    with pytest.raises(
        RuntimeError, match="requires tokenizer.json and tokenizer_config.json"
    ):
        server.start()

    factory.assert_not_called()
    assert (
        "tokenizer.json"
        in server._update_model_instance.call_args.kwargs["state_message"]
    )


def test_management_key_arrives_only_in_late_private_file():
    deployer = MotorDockerDeployer.__new__(MotorDockerDeployer)
    deployer._motor_key = SecretStr("fixture-management-key")
    deployer._motor_config = {"config": "nonsecret"}
    deployer._tokenizer_files = {"tokenizer.json": b"{}"}
    writes = {}

    def put_archive(path, data):
        writes[path] = data
        return True

    deployer._upload_ephemeral_files(None, SimpleNamespace(put_archive=put_archive))
    with tarfile.open(fileobj=io.BytesIO(writes["/"])) as uploaded:
        key = uploaded.getmember("run/gpustack-motor/management.key")
        assert (key.uid, key.gid, key.mode) == (1000, 1000, 0o600)
        assert uploaded.extractfile(key).read() == b"fixture-management-key"
        cfg = uploaded.extractfile("run/gpustack-motor/coordinator.json").read()
        assert b"fixture-management-key" not in cfg
        tokenizer = uploaded.getmember(
            MOTOR_TOKENIZER_DIR.lstrip("/") + "/tokenizer.json"
        )
        assert (tokenizer.uid, tokenizer.gid, tokenizer.mode) == (1000, 1000, 0o600)
        assert uploaded.extractfile(tokenizer).read() == b"{}"


@pytest.mark.parametrize('failure', ['rejected', 'error'])
def test_unseeded_motor_container_is_removed(failure):
    deployer = MotorDockerDeployer.__new__(MotorDockerDeployer)
    deployer._motor_key = SecretStr("fixture-management-key")
    deployer._motor_config = {}
    container = Mock()
    if failure == 'rejected':
        container.put_archive.return_value = False
    else:
        container.put_archive.side_effect = OSError('daemon unavailable')

    with pytest.raises((RuntimeError, OSError)):
        deployer._upload_ephemeral_files(None, container)

    # The runtime would otherwise reuse this name without seeding it again.
    container.remove.assert_called_once_with(force=True)


@pytest.mark.parametrize('shm', ['1Gi', None])
def test_cpu_kubernetes_pod_keeps_the_shared_memory_limit(shm):
    from kubernetes import client as k

    from gpustack.worker.motor_deployer import cpu_kubernetes_pod

    volumes = [
        k.V1Volume(name='host', host_path=k.V1HostPathVolumeSource(path='/host'))
    ]
    if shm:
        volumes.append(
            k.V1Volume(
                name='dshm',
                empty_dir=k.V1EmptyDirVolumeSource(medium='Memory', size_limit=shm),
            )
        )
    pod = k.V1Pod(
        spec=k.V1PodSpec(volumes=volumes, containers=[k.V1Container(name='default')])
    )

    pod = cpu_kubernetes_pod(pod, {})

    [volume] = pod.spec.volumes
    assert volume.name == 'cpu-shm'
    assert volume.empty_dir.medium == 'Memory'
    assert volume.empty_dir.size_limit == shm
    assert pod.spec.security_context.run_as_user == 1000
    assert pod.spec.security_context.run_as_group == 1000
    assert pod.spec.security_context.fs_group == 1000
    assert pod.spec.security_context.fs_group_change_policy == 'OnRootMismatch'
    assert pod.spec.security_context.run_as_non_root is True


def test_motor_process_readiness_uses_the_management_port(monkeypatch):
    from unittest.mock import Mock

    from gpustack.schemas.models import PortBand
    from gpustack.worker import serve_manager

    model = SimpleNamespace(
        _frozen_pd_mode=SimpleNamespace(router=SimpleNamespace(adapter="motor_v1"))
    )
    router = SimpleNamespace(
        role="router",
        worker_ip="::1",
        port=40100,
        named_ports={"management": PortBand(base=40101)},
    )
    response = Mock(status_code=200)
    response.json.return_value = {"ready": True}
    probe = Mock(return_value=response)

    class _Session:
        def __init__(self):
            self.trust_env = True

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def get(self, *args, **kwargs):
            assert self.trust_env is False
            return probe(*args, **kwargs)

    monkeypatch.setattr(serve_manager.requests, "Session", _Session)

    assert serve_manager.is_ready("Custom", router, "/v1/models", model)
    probe.assert_called_once_with("http://[::1]:40101/readiness", timeout=1)
    response.json.return_value = {"ready": False}
    assert not serve_manager.is_ready("Custom", router, "/v1/models", model)
    router.named_ports.clear()
    assert not serve_manager.is_ready("Custom", router, "/v1/models", model)


def test_conductor_uses_its_dedicated_readiness_contract(monkeypatch):
    from unittest.mock import Mock

    from gpustack.worker import serve_manager
    from gpustack.worker.backends import kv_conductor

    probe = Mock(return_value=True)
    monkeypatch.setattr(kv_conductor, "kv_conductor_ready", probe)
    instance = SimpleNamespace(role="kv-conductor", worker_ip="10.0.0.2", port=42000)

    assert serve_manager.is_ready("Custom", instance, "/health", timeout=11)
    probe.assert_called_once_with("10.0.0.2", 42000, timeout=11)


@pytest.mark.parametrize("stage", ["config_map", "secret", "service", "pod", "owner"])
def test_motor_kubernetes_failure_removes_only_launch_resources(monkeypatch, stage):
    from kubernetes import client as k
    from gpustack_runtime.deployer.kubernetes import (
        KubernetesDeployer,
        KubernetesWorkloadPlan,
    )

    api = Mock()
    monkeypatch.setattr(k, 'CoreV1Api', Mock(return_value=api))
    workload = KubernetesWorkloadPlan(name='motor-test', namespace='models')
    unrelated = k.V1ObjectMeta(name='previous-launch', uid='previous', labels={})
    created = {}
    label = 'gpustack.ai/motor-launch'

    def record(kind, workload):
        created[kind] = dict(workload.labels)
        if stage == kind:
            raise RuntimeError('creation failed')

    def create_configmaps(self, workload):
        record('config_map', workload)
        return {(0, '/tmp/coordinator.json'): workload.name}

    def create_service(self, workload):
        record('service', workload)

    def create_pod(self, workload, mapping):
        record('pod', workload)
        return k.V1Pod(
            metadata=k.V1ObjectMeta(
                name=workload.name, uid='pod-new', labels=created['pod']
            )
        )

    def create(self, workload):
        self._create_ephemeral_configmaps(workload)
        self._create_service(workload)
        self._create_pod(workload, {})

    def read_resources(kind):
        def read(**kwargs):
            assert kwargs['namespace'] == 'models'
            assert kwargs['label_selector'].startswith(f'{label}=')
            items = [SimpleNamespace(metadata=unrelated)]
            if kind in created:
                items.append(
                    SimpleNamespace(
                        metadata=k.V1ObjectMeta(
                            name=workload.name, uid=f'{kind}-new', labels=created[kind]
                        )
                    )
                )
            return SimpleNamespace(items=items)

        return read

    for kind in ('config_map', 'service', 'pod'):
        getattr(api, f'list_namespaced_{kind}').side_effect = read_resources(kind)
    monkeypatch.setattr(KubernetesDeployer, '_create', create)
    monkeypatch.setattr(
        KubernetesDeployer, '_create_ephemeral_configmaps', create_configmaps
    )
    monkeypatch.setattr(KubernetesDeployer, '_create_service', create_service)
    monkeypatch.setattr(KubernetesDeployer, '_create_pod', create_pod)
    monkeypatch.setattr(
        'gpustack.worker.motor_deployer.assert_runtime_contract', Mock()
    )
    secret_operation = Mock()
    monkeypatch.setattr(
        'gpustack.worker.motor_deployer._secret_operation', secret_operation
    )
    fail_at = {
        'secret': api.create_namespaced_secret,
        'owner': api.patch_namespaced_secret,
    }

    def raise_secret_failure(operation, **kwargs):
        if operation is fail_at.get(stage):
            raise RuntimeError('secret operation failed')

    secret_operation.side_effect = raise_secret_failure

    with pytest.raises(RuntimeError):
        MotorKubernetesDeployer(SecretStr('private'), {})._create(workload)

    assert label not in (workload.labels or {})
    for kind in ('config_map', 'service', 'pod'):
        delete = getattr(api, f'delete_namespaced_{kind}')
        assert [
            (call.kwargs['name'], call.kwargs['body'].preconditions.uid)
            for call in delete.call_args_list
        ] == ([(workload.name, f'{kind}-new')] if kind in created else [])
    if stage != 'config_map':
        create_call = next(
            call
            for call in secret_operation.call_args_list
            if call.args == (api.create_namespaced_secret,)
        )
        secret_labels = create_call.kwargs['body'].metadata.labels
        assert secret_labels == {label: created['config_map'][label]}
        assert any(
            call.args == (api.delete_namespaced_secret,)
            for call in secret_operation.call_args_list
        )
    collection_calls = [
        call
        for call in secret_operation.call_args_list
        if call.args == (api.delete_collection_namespaced_secret,)
    ]
    assert len(collection_calls) == 1
    assert collection_calls[0].kwargs['namespace'] == 'models'
    assert collection_calls[0].kwargs['label_selector'].startswith(f'{label}=')


@pytest.mark.parametrize('deployer_kind', ['motor', 'cpu'])
def test_docker_deployer_removes_existing_same_name_containers_before_create(
    monkeypatch, deployer_kind
):
    import docker.errors
    from gpustack_runtime.deployer import Container, WorkloadPlan
    from gpustack_runtime.deployer.docker import DockerDeployer

    from gpustack.worker.motor_deployer import CPUDockerDeployer

    events = []
    stale_run = Mock()
    stale_run.remove.side_effect = lambda **kwargs: events.append(
        ('remove', 'motor-1-run-0', kwargs)
    )
    stale_pause = Mock()
    stale_pause.remove.side_effect = lambda **kwargs: events.append(
        ('remove', 'motor-1-pause', kwargs)
    )
    existing = {
        'motor-1-run-0': stale_run,
        'motor-1-pause': stale_pause,
    }

    def get_container(name):
        if name not in existing:
            raise docker.errors.NotFound(name)
        return existing[name]

    client = Mock()
    client.containers.get.side_effect = get_container
    monkeypatch.setattr(
        DockerDeployer,
        '_create',
        lambda self, workload: events.append(('super_create', workload.name)),
    )

    if deployer_kind == 'motor':
        deployer = MotorDockerDeployer.__new__(MotorDockerDeployer)
        deployer._motor_key = SecretStr('fixture-management-key')
        deployer._motor_config = {}
        deployer._motor_env = {}
        deployer._tokenizer_files = {}
    else:
        deployer = CPUDockerDeployer.__new__(CPUDockerDeployer)
        deployer._cpu_env = {}
        deployer._cpu_tokenizer_directory = None
    deployer._client = client

    workload = WorkloadPlan(
        name='motor-1',
        containers=[Container(name='default', image='motor:test')],
    )
    deployer._create(workload)

    assert events == [
        ('remove', 'motor-1-run-0', {'force': True}),
        ('remove', 'motor-1-pause', {'force': True}),
        ('super_create', 'motor-1'),
    ]


def test_motor_launch_failure_logs_sanitized_root_error_and_raises_safe_message(
    affinity_motor, tmp_path, caplog
):
    import logging

    server, material, _, deployer = affinity_motor
    directory = tmp_path / 'model'
    directory.mkdir()
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        (directory / name).write_bytes(b'{}')

    secret_val = material.management_key.get_secret_value()

    def failing_create(**_kwargs):
        try:
            raise ConnectionError(
                'dial tcp 10.0.0.2:40003 refused with Authorization: Bearer top-secret-jwt'
            )
        except ConnectionError as exc:
            raise RuntimeError(
                f'container start failed for {secret_val} '
                'management_key=leaked-inline-key image=motor:test'
            ) from exc

    deployer.create.side_effect = failing_create

    with caplog.at_level(logging.DEBUG, logger='gpustack.worker.backends.motor'):
        with pytest.raises(
            RuntimeError,
            match=r'Motor Coordinator launch failed\. Check the CPU image and runtime\.',
        ) as raised:
            server.start()

    assert raised.value.__cause__ is None
    assert secret_val not in str(raised.value)
    assert 'leaked-inline-key' not in str(raised.value)
    assert 'top-secret-jwt' not in str(raised.value)
    state_message = server._update_model_instance.call_args.kwargs['state_message']
    assert state_message == str(raised.value)

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    debugs = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
    ]
    assert warnings
    warning_text = '\n'.join(warnings)
    assert 'RuntimeError' in warning_text
    assert 'ConnectionError' in warning_text
    assert 'dial tcp 10.0.0.2:40003 refused' in warning_text
    assert 'image=motor:test' in warning_text
    assert '[REDACTED]' in warning_text
    assert secret_val not in warning_text
    assert 'leaked-inline-key' not in warning_text
    assert 'top-secret-jwt' not in warning_text

    assert debugs
    debug_text = '\n'.join(debugs)
    assert 'Traceback' in debug_text
    assert secret_val not in debug_text
    assert 'leaked-inline-key' not in debug_text
    assert 'top-secret-jwt' not in debug_text


def test_motor_server_uses_frozen_custom_router_entrypoint(affinity_motor, tmp_path):
    server, _, _, deployer = affinity_motor
    directory = tmp_path / "model"
    directory.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (directory / name).write_bytes(b"{}")
    server._model._frozen_pd_entrypoints = {
        "router": ["python3", "-m", "my_motor.coordinator", "--verbose"]
    }

    server.start()

    (container,) = deployer.create.call_args.kwargs["workload"].containers
    assert container.execution.command == [
        "python3",
        "-m",
        "my_motor.coordinator",
        "--verbose",
    ]


def test_motor_kubernetes_outer_failure_cleans_up_secret_before_launch(monkeypatch):
    from copy import copy

    from kubernetes import client as k
    from gpustack_runtime.deployer.kubernetes import (
        KubernetesDeployer,
        KubernetesWorkloadPlan,
    )

    api = Mock()
    monkeypatch.setattr(k, 'CoreV1Api', Mock(return_value=api))
    workload = KubernetesWorkloadPlan(name='motor-test', namespace='models')
    events = []

    def create_configmaps(self, wl):
        return {(0, '/tmp/coordinator.json'): wl.name}

    def create_outer_failure(self, wl):
        # Mirror KubernetesDeployer._create shallow-copying self before hooks.
        deployer_copy = copy(self)
        deployer_copy._create_ephemeral_configmaps(wl)
        raise RuntimeError('unexpected failure before service creation')

    for kind in ('config_map', 'service', 'pod'):
        getattr(api, f'list_namespaced_{kind}').side_effect = (
            lambda _kind=kind, **kwargs: (
                events.append(('cleanup_launch', _kind)),
                SimpleNamespace(items=[]),
            )[1]
        )

    def track_secret_op(operation, **kwargs):
        if operation is api.create_namespaced_secret:
            events.append(
                (
                    'create_secret',
                    kwargs['body'].metadata.name,
                    kwargs['body'].metadata.labels,
                )
            )
        elif operation is api.delete_namespaced_secret:
            events.append(('delete_secret', kwargs['name'], kwargs['namespace']))
        elif operation is api.delete_collection_namespaced_secret:
            events.append(
                (
                    'cleanup_launch_secrets',
                    kwargs['namespace'],
                    kwargs['label_selector'],
                )
            )

    monkeypatch.setattr(KubernetesDeployer, '_create', create_outer_failure)
    monkeypatch.setattr(
        KubernetesDeployer, '_create_ephemeral_configmaps', create_configmaps
    )
    monkeypatch.setattr(
        'gpustack.worker.motor_deployer.assert_runtime_contract', Mock()
    )
    monkeypatch.setattr(
        'gpustack.worker.motor_deployer._secret_operation', track_secret_op
    )

    deployer = MotorKubernetesDeployer(SecretStr('private'), {})
    with pytest.raises(
        RuntimeError, match='unexpected failure before service creation'
    ):
        deployer._create(workload)

    created_name = events[0][1]
    created_labels = events[0][2]
    launch_id = created_labels['gpustack.ai/motor-launch']
    assert launch_id
    assert events[0] == (
        'create_secret',
        created_name,
        {'gpustack.ai/motor-launch': launch_id},
    )
    assert events[1] == ('delete_secret', created_name, 'models')
    assert events[2:] == [
        ('cleanup_launch', 'pod'),
        ('cleanup_launch', 'service'),
        ('cleanup_launch', 'config_map'),
        (
            'cleanup_launch_secrets',
            'models',
            f'gpustack.ai/motor-launch={launch_id}',
        ),
    ]
    # Calling _cleanup_secret again is idempotent and issues no extra delete.
    deployer._cleanup_secret('models')
    assert sum(1 for item in events if item[0] == 'delete_secret') == 1


def test_motor_kubernetes_cleanup_launch_deletes_orphaned_labeled_secrets(monkeypatch):
    from kubernetes import client as k

    api = Mock()
    for kind in ('pod', 'service', 'config_map'):
        getattr(api, f'list_namespaced_{kind}').return_value = SimpleNamespace(items=[])
    monkeypatch.setattr(k, 'CoreV1Api', Mock(return_value=api))
    monkeypatch.setattr(
        'gpustack.worker.motor_deployer.assert_runtime_contract', Mock()
    )
    secret_operation = Mock()
    monkeypatch.setattr(
        'gpustack.worker.motor_deployer._secret_operation', secret_operation
    )

    deployer = MotorKubernetesDeployer(SecretStr('private'), {})
    deployer._cleanup_launch('models', 'launch-orphan-123')

    api.list_namespaced_secret.assert_not_called()
    secret_operation.assert_called_once_with(
        api.delete_collection_namespaced_secret,
        namespace='models',
        label_selector='gpustack.ai/motor-launch=launch-orphan-123',
    )
