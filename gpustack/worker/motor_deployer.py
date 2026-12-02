"""Instance-local CPU isolation and late secret delivery for the workload runtime.

The final create hooks are deliberate: runtime mirrors Worker options after
normal workload planning. No global deployer or process environment is changed.
"""

import contextlib
import io
import json
import inspect
import tarfile
from copy import copy
from uuid import uuid4
from typing import Dict, Optional

from kubernetes import client as k
from pydantic import SecretStr

from gpustack_runtime.deployer.docker import DockerDeployer
from gpustack_runtime.deployer.kubernetes import KubernetesDeployer

from gpustack.server.motor_config import MOTOR_RUN_DIR, MOTOR_TOKENIZER_DIR
from gpustack.utils.motor_parameters import validate_motor_environment


def motor_runtime_supported() -> bool:
    try:
        assert_runtime_contract()
    except RuntimeError:
        return False
    return DockerDeployer().is_supported() or KubernetesDeployer().is_supported()


def assert_runtime_contract() -> None:
    contracts = (
        (DockerDeployer, '_prepare_mirrored_deployment', ('self',)),
        (DockerDeployer, '_create_pause_container', ('self', 'workload')),
        (DockerDeployer, '_upload_ephemeral_files', ('c', 'container')),
        (KubernetesDeployer, '_prepare_mirrored_deployment', ('self',)),
        (KubernetesDeployer, '_create_ephemeral_configmaps', ('self', 'workload')),
        (
            KubernetesDeployer,
            '_create_pod',
            ('self', 'workload', 'ephemeral_filename_mapping'),
        ),
    )
    for cls, name, parameters in contracts:
        method = getattr(cls, name, None)
        if (
            not callable(method)
            or tuple(inspect.signature(method).parameters) != parameters
        ):
            raise RuntimeError(
                'Motor requires the validated gpustack workload runtime private hooks'
            )


def motor_environment(
    env: Optional[dict] = None, *, tokenizer_offline: bool = False
) -> dict:
    validate_motor_environment(env or {})
    offline = (
        {
            'HF_HUB_OFFLINE': '1',
            'TRANSFORMERS_OFFLINE': '1',
            # The unprivileged runtime UID is absent from the vendor image's
            # passwd file, so TorchInductor cannot derive its default path.
            'TORCHINDUCTOR_CACHE_DIR': '/tmp/gpustack-motor-torchinductor',
        }
        if tokenizer_offline
        else {}
    )
    return {
        **(env or {}),
        'USER_CONFIG_PATH': f'{MOTOR_RUN_DIR}/coordinator.json',
        'PYTHONUNBUFFERED': '1',
        'TORCH_DEVICE_BACKEND_AUTOLOAD': '0',
        'MOTOR_LOG_PATH': '',
        **offline,
    }


def _secret_operation(operation, **kwargs) -> None:
    # Kubernetes Secret responses echo data even for owner metadata patches.
    # Streaming skips the SDK's response-body DEBUG log; discard without reading.
    response = operation(_preload_content=False, **kwargs)
    try:
        response.close()
    finally:
        response.release_conn()


def _cpu_docker_options(options: dict) -> dict:
    options.update(
        runtime='runc',
        privileged=False,
        devices=[],
        device_requests=[],
        cap_add=[],
        cap_drop=['ALL'],
        group_add=[],
        ipc_mode='private',
        pid_mode='',
        volumes={},
        mounts=[],
        environment={},
        user='1000:1000',
        security_opt=['no-new-privileges:true'],
    )
    return options


def motor_docker_options(
    options: dict, env: Optional[dict] = None, *, tokenizer_offline: bool = False
) -> dict:
    _cpu_docker_options(options)
    options.update(
        environment=motor_environment(env, tokenizer_offline=tokenizer_offline),
        user='1000:1000',
    )
    return options


class _MotorPauseContainers:
    def __init__(self, containers):
        self._containers = containers

    def get(self, *args, **kwargs):
        return self._containers.get(*args, **kwargs)

    def create(self, **options):
        return self._containers.create(**_cpu_docker_options(options))


class _MotorPauseClient:
    def __init__(self, client):
        self._client = client
        self.containers = _MotorPauseContainers(client.containers)

    def __getattr__(self, name):
        return getattr(self._client, name)


class CPUDockerDeployer(DockerDeployer):
    """Workload-local CPU creation, including the runtime's pause container."""

    def __init__(self, env: dict):
        assert_runtime_contract()
        super().__init__()
        self._cpu_env = dict(env)

    def _create(self, workload):
        assert_runtime_contract()
        return super()._create(workload)

    def _prepare_mirrored_deployment(self):
        def mutate(options):
            _cpu_docker_options(options)
            options['environment'] = dict(self._cpu_env)
            return options

        self._mutate_create_options = mutate

    def _create_pause_container(self, workload):
        scoped = copy(self)
        scoped._client = _MotorPauseClient(self._client)
        return DockerDeployer._create_pause_container(scoped, workload)


class MotorDockerDeployer(CPUDockerDeployer):
    def __init__(
        self,
        key: SecretStr,
        config: dict,
        env: Optional[dict] = None,
        *,
        tokenizer_files: Optional[Dict[str, bytes]] = None,
    ):
        assert_runtime_contract()
        validate_motor_environment(env or {})
        super().__init__(env or {})
        self._motor_key, self._motor_config = key, config
        self._motor_env = dict(env or {})
        self._tokenizer_files = tokenizer_files or {}

    def _create(self, workload):
        assert_runtime_contract()
        return super()._create(workload)

    def _prepare_mirrored_deployment(self):
        self._mutate_create_options = lambda options: motor_docker_options(
            options,
            getattr(self, '_motor_env', None),
            tokenizer_offline=bool(getattr(self, '_tokenizer_files', None)),
        )

    def _create_pause_container(self, workload):
        # The runtime's pause path bypasses its run-container mutation hook.
        # Scope an SDK facade to this call, preserving pause networking/lifecycle.
        scoped = copy(self)
        scoped._client = _MotorPauseClient(self._client)
        return DockerDeployer._create_pause_container(scoped, workload)

    def _upload_ephemeral_files(self, container_plan, container):
        # Called after both workload YAML and final create options have been
        # logged, and before the runtime starts this container.
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode='w') as tar:
            tokenizer_files = getattr(self, '_tokenizer_files', {})
            directories = [MOTOR_RUN_DIR]
            if tokenizer_files:
                directories.append(MOTOR_TOKENIZER_DIR)
            for path in directories:
                directory = tarfile.TarInfo(path.lstrip('/'))
                directory.type, directory.mode = tarfile.DIRTYPE, 0o700
                directory.uid = directory.gid = 1000
                tar.addfile(directory)
            files = {
                f'{MOTOR_RUN_DIR}/coordinator.json': json.dumps(
                    self._motor_config
                ).encode(),
                f'{MOTOR_RUN_DIR}/management.key': self._motor_key.get_secret_value().encode(),
                **{
                    f'{MOTOR_TOKENIZER_DIR}/{name}': content
                    for name, content in tokenizer_files.items()
                },
            }
            for path, content in files.items():
                info = tarfile.TarInfo(path.lstrip('/'))
                info.mode, info.uid, info.gid, info.size = (
                    0o600,
                    1000,
                    1000,
                    len(content),
                )
                tar.addfile(info, io.BytesIO(content))
        if not container.put_archive(path='/', data=archive.getvalue()):
            raise RuntimeError('Failed to upload private Motor launch files')


def cpu_kubernetes_pod(pod, env, configmap_names=()):
    """Keep assigned placement while removing mirrored devices and host access."""
    spec = pod.spec
    spec.runtime_class_name = None
    spec.host_ipc = spec.host_pid = spec.share_process_namespace = False
    spec.automount_service_account_token = False
    spec.security_context = k.V1PodSecurityContext(
        run_as_user=1000, run_as_group=1000, fs_group=1000, run_as_non_root=True
    )
    allowed = [
        v
        for v in (spec.volumes or [])
        if v.config_map and v.config_map.name in configmap_names
    ]
    names = {v.name for v in allowed}
    spec.volumes = allowed + [
        k.V1Volume(name='cpu-shm', empty_dir=k.V1EmptyDirVolumeSource(medium='Memory'))
    ]
    spec.init_containers = []
    spec.containers = spec.containers[:1]
    for container in spec.containers:
        resources = container.resources or k.V1ResourceRequirements()
        resources.limits = {
            n: v for n, v in (resources.limits or {}).items() if n in ('cpu', 'memory')
        }
        resources.requests = {
            n: v
            for n, v in (resources.requests or {}).items()
            if n in ('cpu', 'memory')
        }
        container.resources = resources
        container.volume_devices = []
        container.security_context = k.V1SecurityContext(
            privileged=False,
            allow_privilege_escalation=False,
            run_as_user=1000,
            run_as_group=1000,
            run_as_non_root=True,
            capabilities=k.V1Capabilities(drop=['ALL']),
        )
        container.env = [k.V1EnvVar(name=n, value=v) for n, v in env.items()]
        container.env_from = None
        container.volume_mounts = [
            m for m in (container.volume_mounts or []) if m.name in names
        ] + [k.V1VolumeMount(name='cpu-shm', mount_path='/dev/shm')]
    return pod


def motor_kubernetes_pod(pod, secret_name: str, configmap_names=(), env=None):
    cpu_kubernetes_pod(pod, motor_environment(env), configmap_names)
    pod.spec.volumes.append(
        k.V1Volume(
            name='motor-management',
            secret=k.V1SecretVolumeSource(secret_name=secret_name, default_mode=0o440),
        )
    )
    pod.spec.containers[0].volume_mounts.append(
        k.V1VolumeMount(
            name='motor-management',
            mount_path=f'{MOTOR_RUN_DIR}/management.key',
            sub_path='management.key',
            read_only=True,
        )
    )
    return pod


class CPUKubernetesDeployer(KubernetesDeployer):
    def __init__(self, env: dict):
        assert_runtime_contract()
        super().__init__()
        self._cpu_env = dict(env)

    def _create(self, workload):
        assert_runtime_contract()
        return super()._create(workload)

    def _prepare_mirrored_deployment(self):
        super()._prepare_mirrored_deployment()
        self._cpu_mirror_mutator = self._mutate_create_pod

    def _create_ephemeral_configmaps(self, workload):
        mapping = super()._create_ephemeral_configmaps(workload)
        self._cpu_configmap_names = list(mapping.values())
        self._mutate_create_pod = self._secure_pod
        return mapping

    def _secure_pod(self, pod):
        mutator = getattr(self, '_cpu_mirror_mutator', None)
        if mutator:
            pod = mutator(pod)
        return cpu_kubernetes_pod(pod, self._cpu_env, self._cpu_configmap_names)


def private_cpu_deployer(env: dict):
    for cls in (CPUDockerDeployer, CPUKubernetesDeployer):
        deployer = cls(env)
        if deployer.is_supported():
            return deployer
    raise RuntimeError('CPU service requires a supported container runtime')


class MotorKubernetesDeployer(KubernetesDeployer):
    def __init__(self, key: SecretStr, config: dict, env: Optional[dict] = None):
        assert_runtime_contract()
        validate_motor_environment(env or {})
        super().__init__()
        self._motor_key, self._motor_config = key, config
        self._motor_env = dict(env or {})
        self._motor_secret_name = None
        self._motor_configmap_names = []

    def _create(self, workload):
        assert_runtime_contract()
        return super()._create(workload)

    def _prepare_mirrored_deployment(self):
        super()._prepare_mirrored_deployment()
        self._motor_mirror_mutator = self._mutate_create_pod

    def _secure_pod(self, pod):
        mutator = getattr(self, '_motor_mirror_mutator', None)
        if mutator:
            pod = mutator(pod)
        return motor_kubernetes_pod(
            pod,
            self._motor_secret_name,
            self._motor_configmap_names,
            getattr(self, '_motor_env', None),
        )

    def _cleanup_secret(self, namespace):
        if self._motor_secret_name:
            with contextlib.suppress(k.exceptions.ApiException):
                _secret_operation(
                    k.CoreV1Api(self._client).delete_namespaced_secret,
                    name=self._motor_secret_name,
                    namespace=namespace,
                )

    def _create_ephemeral_configmaps(self, workload):
        mapping = super()._create_ephemeral_configmaps(workload)
        self._motor_configmap_names = list(mapping.values())
        self._motor_secret_name = f'{workload.name_rfc1123_guard}-key-{uuid4().hex[:8]}'
        secret = k.V1Secret(
            metadata=k.V1ObjectMeta(
                name=self._motor_secret_name, namespace=workload.namespace
            ),
            type='Opaque',
            string_data={'management.key': self._motor_key.get_secret_value()},
        )
        try:
            _secret_operation(
                k.CoreV1Api(self._client).create_namespaced_secret,
                namespace=workload.namespace,
                body=secret,
            )
        except Exception:
            self._cleanup_secret(workload.namespace)
            raise RuntimeError(
                'Failed to create private Motor management Secret'
            ) from None
        # runtime copies its deployer before this hook; bind the final hook to
        # that workload-local copy, which owns this Secret and its cleanup.
        self._mutate_create_pod = self._secure_pod
        return mapping

    def _create_service(self, workload):
        try:
            return super()._create_service(workload)
        except Exception:
            self._cleanup_secret(workload.namespace)
            raise

    def _create_pod(self, workload, mapping):
        try:
            pod = super()._create_pod(workload, mapping)
            api = k.CoreV1Api(self._client)
            actual = api.read_namespaced_pod(
                name=pod.metadata.name, namespace=workload.namespace
            )
            if not actual.metadata.uid:
                raise RuntimeError(
                    'Motor management Secret requires the actual Pod UID'
                )
            owner = {
                'apiVersion': 'v1',
                'kind': 'Pod',
                'name': actual.metadata.name,
                'uid': actual.metadata.uid,
                'controller': True,
                'blockOwnerDeletion': True,
            }
            _secret_operation(
                api.patch_namespaced_secret,
                name=self._motor_secret_name,
                namespace=workload.namespace,
                body={'metadata': {'ownerReferences': [owner]}},
            )
            return pod
        except Exception:
            self._cleanup_secret(workload.namespace)
            raise
