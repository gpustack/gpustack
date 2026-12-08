import io
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from docker.errors import NotFound
from docker.types import Mount
from gpustack_runtime.deployer import Container, ContainerMountModeEnum
from gpustack_runtime.deployer.docker import DockerWorkloadPlan

from gpustack.worker import docker_slice
from gpustack.worker.backends import vllm
from gpustack.worker.backends.vllm import VLLMServer
from gpustack.schemas.models import DockerGPUSliceClaim, ModelInstanceStateEnum

GPU_UUID = "GPU-12345678-9abc-def0-1234-56789abcdef0"
MEMORY_BYTES = 4 * (1 << 30)


@pytest.mark.parametrize('mode', ['slice', 'exclusive', 'ordinary'])
def test_vllm_protected_workload_has_instance_generation_labels(monkeypatch, mode):
    slice_claim = (
        DockerGPUSliceClaim(
            gpu_uuid=GPU_UUID, memory_bytes=MEMORY_BYTES, compute_percent=25
        )
        if mode == 'slice'
        else None
    )
    server = object.__new__(VLLMServer)
    server._model_instance = SimpleNamespace(
        id=12,
        restart_count=4,
        group_id=None,
        distributed_servers=None,
        computed_resource_claim=SimpleNamespace(
            docker_slice=slice_claim, docker_slice_exclusive=mode == 'exclusive'
        ),
    )
    server._model = SimpleNamespace(
        lora_list=[], backend_parameters=[], backend_version='0.18.0', image_name=None
    )
    server._get_configured_mounts = lambda: []
    server._get_configured_ports = lambda: []
    server._get_configured_files = lambda: []
    server._get_configured_resources = dict
    server._host_ipc_enabled = lambda: False
    server._override_entrypoint = lambda command, args, _: (command, args)
    server._transform_workload_plan = lambda plan: DockerWorkloadPlan(**plan.__dict__)
    deployer = Mock()
    create = Mock()
    monkeypatch.setattr(vllm, 'DockerSliceDeployer', Mock(return_value=deployer))
    monkeypatch.setattr(vllm, 'create_workload', create)

    server._create_workload(
        deployment_metadata=SimpleNamespace(
            name='model',
            distributed=False,
            distributed_follower=False,
            distributed_leader=False,
        ),
        command=['vllm', 'serve'],
        command_script=None,
        command_args=['/models/test'],
        env={},
        image='runner:test',
        docker_slice=slice_claim,
    )

    call = deployer.create.call_args if slice_claim else create.call_args
    plan = call.args[0]
    assert plan.labels == (
        None
        if mode == 'ordinary'
        else {'gpustack.ai/model-instance-id': '12', 'gpustack.ai/restart-count': '4'}
    )
    if slice_claim:
        assert call.kwargs['async_mode'] is False


def test_slice_create_options_remove_inherited_gpu_access():
    options = {
        "privileged": True,
        "runtime": "runc",
        "devices": ["/dev/nvidia1:/dev/nvidia1:rwm"],
        "device_requests": [{"Driver": "nvidia", "Count": -1}],
        "cap_add": ["SYS_ADMIN"],
        "environment": {
            "NVIDIA_VISIBLE_DEVICES": "all",
            "CUDA_VISIBLE_DEVICES": "0,1",
            "CUDA_DEVICE_MEMORY_LIMIT_0": "0",
            "LD_PRELOAD": "/tmp/other.so",
            "HF_HOME": "/models/cache",
        },
        "mounts": [
            {"Target": "/dev"},
            {"Target": "/tmp"},
            {"Target": "/tmp/models"},
            {"Target": "/models"},
        ],
    }

    configured = docker_slice.configure_slice_create_options(
        options, GPU_UUID, MEMORY_BYTES, 25
    )

    assert configured["privileged"] is False
    assert configured["runtime"] == "nvidia"
    assert "devices" not in configured and "cap_add" not in configured
    assert [request["DeviceIDs"] for request in configured["device_requests"]] == [
        [GPU_UUID]
    ]
    env = configured["environment"]
    assert env["CUDA_DEVICE_MEMORY_LIMIT_0"] == str(MEMORY_BYTES)
    assert env["GPU_CORE_UTILIZATION_POLICY"] == "force"
    assert env["NVIDIA_VISIBLE_DEVICES"] == GPU_UUID
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["HF_HOME"] == "/models/cache"
    assert env["LD_PRELOAD"] == ""
    assert configured["mounts"] == [
        {"Target": "/tmp/models"},
        {"Target": "/models"},
    ]


def test_only_explicitly_verified_nvidia_docker_devices_are_reported(monkeypatch):
    gpu = SimpleNamespace(uuid=GPU_UUID, type="cuda")
    other = SimpleNamespace(uuid=GPU_UUID, type="rocm")
    monkeypatch.setattr(docker_slice, "_docker_slice_runtime_available", lambda: True)
    monkeypatch.delenv("GPUSTACK_DOCKER_SLICE_GPU_UUIDS", raising=False)
    assert docker_slice.verified_docker_slice_gpu_uuids([gpu]) == set()
    monkeypatch.setenv("GPUSTACK_DOCKER_SLICE_GPU_UUIDS", GPU_UUID)
    assert docker_slice.verified_docker_slice_gpu_uuids([other]) == set()
    assert docker_slice.verified_docker_slice_gpu_uuids([gpu]) == {GPU_UUID}
    monkeypatch.setattr(docker_slice, "_docker_slice_runtime_available", lambda: False)
    assert docker_slice.verified_docker_slice_gpu_uuids([gpu]) == set()


def test_slice_translates_weights_under_a_mirrored_tmp_into_a_narrow_bind():
    from docker.types import Mount

    parent = Mount(
        target="/tmp", source="/data/gpustack/tmp", type="bind", read_only=True
    )
    opts = docker_slice.configure_slice_create_options(
        {"mounts": [parent]},
        GPU_UUID,
        MEMORY_BYTES,
        50,
        model_paths=["/tmp/models/tiny", "/tmp/models/tiny/adapter", "/models/other"],
    )
    assert [(m["Target"], m["Source"], m["ReadOnly"]) for m in opts["mounts"]] == [
        ("/tmp/models/tiny", "/data/gpustack/tmp/models/tiny", True)
    ]


@pytest.mark.parametrize(
    "source",
    ["/dev", "/proc", "/sys", "/run", "/var/run", "/etc", "/opt/gpustack-docker-slice"],
)
def test_slice_discards_protected_mount_sources(source):
    from docker.types import Mount

    weights = Mount(target="/models", source="/srv/weights", type="bind")
    volume = Mount(target="/cache", source="model-cache", type="volume")
    mirrored = Mount(target="/mirrored", source=source, type="bind")
    options = docker_slice.configure_slice_create_options(
        {"mounts": [weights, mirrored, volume]}, GPU_UUID, MEMORY_BYTES, 25
    )
    assert options["mounts"] == [weights, volume]


def test_slice_rejects_a_protected_source_for_a_model_under_tmp():
    from docker.types import Mount

    parent = Mount(target="/tmp", source="/run", type="bind")
    with pytest.raises(docker_slice.OperationError, match="protected"):
        docker_slice.configure_slice_create_options(
            {"mounts": [parent]},
            GPU_UUID,
            MEMORY_BYTES,
            50,
            model_paths=["/tmp/weights"],
        )


@pytest.mark.parametrize("target", ["/models/weights", "/tmp/weights"])
def test_slice_rejects_a_required_mount_hidden_below_a_safe_parent(target):
    parent = Mount(target=target.rsplit("/", 1)[0], source="/data/shared", type="bind")
    required = Mount(target=target, source="/run/media/worker/weights", type="bind")
    path = f"{target}/model"
    with pytest.raises(docker_slice.OperationError, match=path):
        docker_slice._slice_mounts([parent, required], [path])


def test_slice_keeps_a_specific_model_mount_and_allows_an_image_provided_model():
    parent = Mount(target="/models", source="/run/media/worker", type="bind")
    weights = Mount(target="/models/weights", source="/ssd/weights", type="bind")
    paths = ["/models/weights/main", "/baked-in/draft"]
    assert docker_slice._slice_mounts([parent, weights], paths) == [weights]


def test_slice_archive_preserves_the_packaged_library_bytes(tmp_path, monkeypatch):
    libraries = {version: tmp_path / version for version in ("12", "13")}
    for version, library in libraries.items():
        library.write_bytes(b"\x7fELF\0\xff" + version.encode())
    monkeypatch.setattr(docker_slice, "_SLICE_LIBRARIES", libraries)

    with tarfile.open(fileobj=io.BytesIO(docker_slice._slice_archive())) as archive:
        for version, library in libraries.items():
            filename = f"opt/gpustack-docker-slice/libvgpu-cuda-{version}.so"
            assert archive.extractfile(filename).read() == library.read_bytes()
            assert archive.getmember(filename).mode == 0o444
        assert archive.getmember("opt/gpustack-docker-slice/start").mode == 0o555


def test_only_the_broker_can_write_its_socket_directory(tmp_path, monkeypatch):
    broker = tmp_path / "hostpid-broker"
    broker.write_bytes(b"broker")
    monkeypatch.setattr(docker_slice, "_HOSTPID_BROKER", broker)
    with tarfile.open(
        fileobj=io.BytesIO(docker_slice._slice_archive(broker=True))
    ) as archive:
        directory = archive.getmember("run/gpustack-slice-hostpid/ipc")
        assert directory.isdir()
        assert (directory.uid, directory.gid, directory.mode) == (65535, 65535, 0o755)


def test_slice_launcher_vetoes_start_when_the_allocation_has_changed():
    def cancelled():
        raise docker_slice.DockerSliceLaunchCancelled()

    deployer = object.__new__(docker_slice.DockerSliceDeployer)
    deployer._check_authority = cancelled
    broker = SimpleNamespace(status="created", id="broker-1")
    runner = SimpleNamespace(status="created", id="runner-1")
    deployer._uploaded_containers = [broker, runner]

    with pytest.raises(docker_slice.DockerSliceLaunchCancelled):
        deployer._start_containers([broker, runner])


def test_slice_runner_budget_replaces_inherited_arguments():
    args = [
        "/models/tiny",
        "--gpu_memory_utilization",
        "0.8",
        "--device-memory-utilization=0.5",
        "--no-enforce-eager",
        "--port",
        "1234",
    ]
    assert docker_slice.configure_slice_engine_arguments(args, 25) == [
        "/models/tiny",
        "--port",
        "1234",
        "--gpu-memory-utilization=0.9",
        "--enforce-eager",
    ]


def test_slice_runner_creation_keeps_runtime_order_and_revalidates_authority(
    monkeypatch,
):
    events = []
    deployer = object.__new__(docker_slice.DockerSliceDeployer)
    deployer._slice_options = (GPU_UUID, MEMORY_BYTES, 25)
    deployer._check_authority = lambda: events.append("authority")
    deployer._uploaded_containers = []
    deployer._client = Mock()
    deployer._expected_daemon_id = "original-engine"
    deployer._client.info.return_value = {"ID": "original-engine"}
    deployer._client.api.containers.return_value = []

    def prepare_mirror(instance):
        def mirror(options):
            options["device_requests"] = [{"Count": -1}]
            events.append("mirrored")
            return options

        instance._mutate_create_options = mirror

    def image_resolved(*args):
        events.append("image")
        return "resolved-image"

    def started(container, force):
        assert force is False
        events.append("started-broker" if container is broker else "started-runner")

    broker = Mock(status="created")
    runner = Mock(status="created")
    broker.put_archive.side_effect = (
        lambda **kwargs: events.append("broker-file") or True
    )
    runner.put_archive.side_effect = (
        lambda **kwargs: events.append("runner-files") or True
    )
    monkeypatch.setattr(
        docker_slice.DockerDeployer, "_prepare_mirrored_deployment", prepare_mirror
    )
    monkeypatch.setattr(docker_slice.DockerDeployer, "_get_image", image_resolved)
    monkeypatch.setattr(
        docker_slice.DockerDeployer, "_start_containers", staticmethod(started)
    )
    monkeypatch.setattr(docker_slice, "_slice_archive", lambda broker: b"archive")

    deployer._prepare_mirrored_deployment()
    broker_mount = Mount(
        type="volume", source="example-broker", target=docker_slice._BROKER_DIRECTORY
    )
    broker_options = deployer._mutate_create_options(
        {
            "labels": {
                docker_slice._LABEL_COMPONENT_NAME: docker_slice._BROKER_CONTAINER_NAME
            },
            "mounts": [broker_mount],
        }
    )
    assert broker_options["pid_mode"] == "host"
    assert broker_options["network_mode"] == "none"
    assert broker_options["user"] == "65535:65535"
    assert broker_options["cap_drop"] == ["ALL"]
    assert broker_options["mounts"] == [broker_mount]
    assert "device_requests" not in broker_options

    runner_mount = Mount(
        type="volume",
        source="example-broker",
        target=docker_slice._BROKER_DIRECTORY,
        read_only=True,
    )
    options = deployer._mutate_create_options({"mounts": [runner_mount]})
    assert options["device_requests"][0]["DeviceIDs"] == [GPU_UUID]
    assert "pid_mode" not in options
    assert options["mounts"] == [runner_mount]
    assert deployer._get_image("runner") == "resolved-image"
    deployer._upload_ephemeral_files(
        SimpleNamespace(files=None, name="default"), runner
    )
    deployer._upload_ephemeral_files(
        SimpleNamespace(files=None, name=docker_slice._BROKER_CONTAINER_NAME), broker
    )
    deployer._start_containers([runner, broker])
    assert events == [
        "mirrored",
        "image",
        "authority",
        "runner-files",
        "broker-file",
        "authority",
        "started-broker",
        "authority",
        "started-runner",
    ]


def test_slice_workload_gives_broker_its_own_volume(monkeypatch):
    deployer = object.__new__(docker_slice.DockerSliceDeployer)
    deployer._client = Mock()
    deployer._client.info.return_value = {"ID": "original-engine"}
    create = Mock()
    monkeypatch.setattr(docker_slice.DockerDeployer, "_create", create)
    runner = Container(name="default", image="runner:test")
    plan = DockerWorkloadPlan(
        name="slice-instance",
        labels={"gpustack.ai/docker-daemon-id": "original-engine"},
        containers=[runner],
    )
    deployer._create(plan)
    create.assert_called_once_with(plan)
    assert plan.labels["gpustack.ai/docker-gpu-slice"] == "true"
    launched_runner, broker = plan.containers
    assert launched_runner is runner
    assert broker.image == plan.pause_image
    assert broker.mounts[0].mode == ContainerMountModeEnum.RWX
    assert runner.mounts[0].mode == ContainerMountModeEnum.ROX
    assert broker.mounts[0].volume == runner.mounts[0].volume


def _slice_engine(client, fail_runner_start):
    existing = {}
    removed = []

    def get(name):
        for item in existing.values():
            if item.name == name:
                return item
        raise NotFound("absent")

    def create(image, detach, name, labels, **kwargs):
        item = Mock(status="created", id=f"id-{name}", labels=labels)
        item.name = name
        existing[item.id] = item

        def start():
            item.status = "running"
            if name == "slice-run-0" and fail_runner_start:
                raise docker_slice.OperationError("lost runner start response")

        def remove(force=False):
            if item.status == "running" and not force:
                raise docker_slice.docker.errors.APIError("still running")
            removed.append(item.name)
            existing.pop(item.id)

        item.start.side_effect = start
        item.remove.side_effect = remove
        return item

    def list_attempt(all, filters, **kwargs):
        key, attempt = filters["label"].split("=", 1)
        return [item for item in existing.values() if item.labels.get(key) == attempt]

    client.containers.get.side_effect = get
    client.containers.create.side_effect = create
    client.containers.list.side_effect = list_attempt
    client.api.containers.return_value = []
    return existing, removed


@pytest.mark.parametrize("failure", ["authority", "runner", "replacement", "engine"])
def test_slice_rolls_back_only_this_launch_on_the_original_engine(monkeypatch, failure):
    client = Mock()
    client.info.return_value = {"ID": "original-engine"}
    monkeypatch.setattr(docker_slice.DockerDeployer, "_get_client", lambda *a: client)
    monkeypatch.setattr(docker_slice.DockerDeployer, "is_supported", lambda *a: True)
    monkeypatch.setattr(docker_slice.DockerDeployer, "_get_image", lambda *a: "image")
    monkeypatch.setattr(
        docker_slice.DockerDeployer, "_find_self_container", lambda *a: None
    )
    monkeypatch.setattr(
        "gpustack_runtime.deployer.docker.warn_incompatible_ascend_ranktable",
        lambda: None,
    )
    monkeypatch.setattr(docker_slice, "_slice_archive", lambda broker: b"archive")
    existing, removed = _slice_engine(client, fail_runner_start=failure == "runner")

    def check():
        broker = existing.get("id-slice-run-1")
        if broker is None or broker.status != "running":
            return
        if failure == "engine":
            client.info.return_value = {"ID": "new-engine"}
        elif failure == "authority":
            raise docker_slice.DockerSliceLaunchCancelled("revoked")

    if failure == "replacement":
        client.containers.create("image", True, "slice-run-0", {"generation": "other"})
    deployer = docker_slice.DockerSliceDeployer(GPU_UUID, MEMORY_BYTES, 25, check)
    workload = DockerWorkloadPlan(
        name="slice",
        labels={docker_slice.DOCKER_DAEMON_ID: "original-engine"},
        containers=[Container(name="default", image="runner:test")],
    )
    with pytest.raises(docker_slice.OperationError):
        deployer.create(workload, async_mode=False)
    if failure == "engine":
        assert not removed
        client.containers.list.assert_not_called()
    elif failure == "replacement":
        assert set(existing) == {"id-slice-run-0"}
        assert removed == ["slice-run-1", "slice-pause"]
    else:
        assert not existing
        assert removed[-1] == "slice-pause"


def test_slice_rechecks_for_a_gpu_cache_created_before_runner_start(monkeypatch):
    deployer = object.__new__(docker_slice.DockerSliceDeployer)
    deployer._uploaded_containers = []
    deployer._check_authority = Mock()
    deployer._client = Mock()
    deployer._client.info.return_value = {"ID": "original-engine"}
    deployer._client.api.containers.return_value = [
        {"Labels": {"type": "cache-service"}, "State": "created"}
    ]
    workload = DockerWorkloadPlan(
        name="slice",
        labels={"gpustack.ai/docker-daemon-id": "original-engine"},
        containers=[Container(name="default", image="runner:test")],
    )
    runner, broker = Mock(status="created"), Mock(status="created")
    deployer._client.containers.list.return_value = [runner, broker]

    def create(self, plan):
        self._uploaded_containers.extend([runner, broker])
        self._start_containers([runner, broker])

    monkeypatch.setattr(docker_slice.DockerDeployer, "_create", create)

    with pytest.raises(docker_slice.OperationError, match="GPU-enabled cache"):
        deployer._create(workload)
    for container in (runner, broker):
        container.start.assert_not_called()
        container.remove.assert_called_once_with(force=True)
    deployer._client.api.containers.assert_called_once()


@pytest.mark.parametrize(
    "change",
    [
        {"draining_since": object()},
        {"state": ModelInstanceStateEnum.ERROR},
        {"gpu_indexes": [1]},
        {"restart_count": 1},
        {"resolved_path": "/models/other"},
        {"computed_resource_claim": SimpleNamespace(docker_slice=None)},
        {"distributed_servers": SimpleNamespace(legacy_stop=object())},
    ],
)
def test_vllm_slice_rejects_stale_launch_authority(change):
    claim = SimpleNamespace(
        gpu_uuid=GPU_UUID, memory_bytes=MEMORY_BYTES, compute_percent=25
    )
    expected = dict(
        id=1,
        state=ModelInstanceStateEnum.STARTING,
        worker_id=2,
        model_id=3,
        restart_count=0,
        gpu_indexes=[0],
        resolved_path="/models/current",
        computed_resource_claim=SimpleNamespace(docker_slice=claim),
        draining_since=None,
    )
    backend = object.__new__(VLLMServer)
    backend._model_instance = SimpleNamespace(**expected)
    backend._worker = SimpleNamespace(id=2)
    fetch = Mock(return_value=SimpleNamespace(**(expected | change)))
    backend._clientset = SimpleNamespace(model_instances=SimpleNamespace(get=fetch))

    with pytest.raises(docker_slice.DockerSliceLaunchCancelled):
        backend._check_docker_slice_authority(claim)

    fetch.assert_called_once_with(id=1, use_cache=False)


@pytest.mark.parametrize("unisolated_cache", [False, True])
def test_slice_checks_cache_isolation_on_the_bound_docker_daemon(
    monkeypatch, unisolated_cache
):
    from gpustack.worker.docker_devices import DockerCacheInventory

    claim = SimpleNamespace(
        gpu_uuid=GPU_UUID, memory_bytes=MEMORY_BYTES, compute_percent=25
    )
    instance = SimpleNamespace(
        id=1,
        state=ModelInstanceStateEnum.STARTING,
        worker_id=2,
        model_id=3,
        restart_count=0,
        gpu_indexes=[0],
        resolved_path="/models/current",
        computed_resource_claim=SimpleNamespace(
            docker_slice=claim, docker_daemon_ids={2: "test-daemon"}
        ),
        draining_since=None,
    )
    backend = object.__new__(VLLMServer)
    backend._model_instance = instance
    backend._worker = SimpleNamespace(id=2)
    backend._clientset = SimpleNamespace(
        model_instances=SimpleNamespace(get=Mock(return_value=instance))
    )
    inventory = Mock(return_value=DockerCacheInventory(True, unisolated_cache, []))
    monkeypatch.setattr(
        "gpustack.worker.backends.vllm.read_docker_cache_inventory", inventory
    )
    if unisolated_cache:
        with pytest.raises(RuntimeError, match="existing GPU-enabled cache"):
            backend._check_docker_slice_authority(claim)
    else:
        backend._check_docker_slice_authority(claim)
    inventory.assert_called_once_with("test-daemon")
