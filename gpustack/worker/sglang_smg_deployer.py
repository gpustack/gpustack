"""Create one cache-aware Router attempt without replacing runtime objects."""

import inspect
import logging
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import quote

import docker.errors
from docker.models.containers import Container as DockerContainer
from kubernetes import client as k

from gpustack_runtime import envs as runtime_envs
from gpustack_runtime.deployer import (
    DockerDeployer,
    DockerWorkloadStatus,
    KubernetesDeployer,
    OperationError,
    WorkloadPlan,
    WorkloadStatus,
    WorkloadStatusStateEnum,
)

from gpustack.worker.motor_deployer import CPUDockerDeployer, CPUKubernetesDeployer
from gpustack.worker.tokenizer_assets import TokenizerAssetError

logger = logging.getLogger(__name__)


class SGLangSMGConflict(RuntimeError):
    """The Worker must observe the existing attempt before taking further action."""


def _pause_marker(generation: Path, container_id: str) -> Path:
    # Keep the immutable Docker ID outside the mounted assets across Worker restarts.
    return generation / f'pending-pause-{quote(container_id, safe="")}'


def _remove_pause(pause: DockerContainer) -> bool:
    try:
        # Docker removes the exact ID and refuses to remove a running container.
        pause.remove()
    except docker.errors.NotFound:
        pass
    except Exception:
        logger.warning('Could not remove SGLang Router pause %s', pause.id)
        return False
    return True


def unstarted_smg_pause(status: WorkloadStatus) -> Optional[DockerContainer]:
    """Return only a lone pause from an ownership-checked Docker observation."""
    if (
        not isinstance(status, DockerWorkloadStatus)
        or status.state != WorkloadStatusStateEnum.UNKNOWN
    ):
        return None
    containers = getattr(status, '_d_containers', None) or []
    if len(containers) != 1:
        return None
    pause = containers[0]
    component = f'{runtime_envs.GPUSTACK_RUNTIME_DEPLOY_LABEL_PREFIX}/component'
    if (
        pause.id
        and pause.name == f'{status.name}-pause'
        and pause.labels.get(component) == 'pause'
        and pause.status == 'created'
    ):
        return pause
    return None


def retry_smg_pause_cleanup(generation: Path, pause: DockerContainer) -> None:
    """Retry by ID only. Normal observation confirms absence and advances recovery."""
    marker = _pause_marker(generation, pause.id)
    if marker.is_symlink() or not marker.is_file():
        return
    if _remove_pause(pause):
        marker.unlink(missing_ok=True)


def _assert_smg_runtime_contract() -> None:
    """Fail before claiming an attempt if the runtime's creation hooks drift."""
    if DockerDeployer.is_supported() and not hasattr(
        DockerWorkloadStatus, '_d_containers'
    ):
        raise TokenizerAssetError(
            'SGLang Router requires DockerWorkloadStatus._d_containers for pause cleanup'
        )
    for cls, name, parameters in (
        (DockerDeployer, '_container_matches_spec', ('container', 'spec_hash')),
        (DockerDeployer, '_remove_stale_containers', ('self', 'name', 'desired_names')),
        (
            DockerDeployer,
            '_remove_unhealthy_restart_container',
            ('self', 'workload_name'),
        ),
        (KubernetesDeployer, '_create_service', ('self', 'workload')),
        (
            KubernetesDeployer,
            '_apply_image_pull_secret',
            ('self', 'registry', 'username', 'password'),
        ),
    ):
        method = getattr(cls, name, None)
        if (
            not callable(method)
            or tuple(inspect.signature(method).parameters) != parameters
        ):
            raise TokenizerAssetError(
                f'SGLang Router requires a compatible gpustack-runtime hook '
                f'{cls.__name__}.{name}'
            )


class _SMGDockerDeployer(CPUDockerDeployer):
    before_create: Callable[[], None]
    _new_pause = None

    def _create(self, workload):
        # The CPU deployer's pre-create cleanup belongs to standalone PD services.
        DockerDeployer._create(self, workload)

    def _prepare_mirrored_deployment(self):
        super()._prepare_mirrored_deployment()
        self.before_create()

    @staticmethod
    def _container_matches_spec(container, spec_hash):
        # Both the pause and run paths reconcile same-name containers here.
        # Adoption and deletion require the Worker's generation and attempt checks.
        raise SGLangSMGConflict('SGLang Router container already exists')

    def _create_pause_container(self, workload):
        self._new_pause = super()._create_pause_container(workload)
        return self._new_pause

    def _remove_stale_containers(self, name, desired_names):
        pass

    def _remove_unhealthy_restart_container(self, workload_name):
        pass

    def discard_new_pause(self) -> None:
        pause = self._new_pause
        if pause is None or _remove_pause(pause):
            return
        # A pause alone is reported as UNKNOWN. Only this failed cleanup
        # authorizes a later observation to retry the removal.
        marker = _pause_marker(self._cpu_tokenizer_directory.parent, pause.id)
        try:
            marker.touch(mode=0o600, exist_ok=False)
        except OSError:
            logger.warning('Could not record pending SGLang Router pause cleanup')
        raise SGLangSMGConflict(
            'SGLang Router conflict left an unconfirmed pause container'
        ) from None


class _CreateOnlyPodClient:
    """Guard this attempt's Pod at the runtime's read-before-replace boundary."""

    def __init__(self, client, name):
        self._client = client
        self._name = name

    def __getattr__(self, name):
        return getattr(self._client, name)

    def call_api(self, path, method, path_params, *args, **kwargs):
        if method == 'DELETE':
            raise SGLangSMGConflict('Cannot replace a SGLang Router Pod')
        result = self._client.call_api(path, method, path_params, *args, **kwargs)
        if (
            method == 'GET'
            and kwargs.get('response_type') == 'V1Pod'
            and path_params.get('name') == self._name
        ):
            raise SGLangSMGConflict('SGLang Router Pod already exists')
        return result


class _SMGKubernetesDeployer(CPUKubernetesDeployer):
    before_create: Callable[[], None]
    _pending_pull_secret = None

    def _apply_image_pull_secret(self, registry, username, password):
        # The runtime requests this while preparing the mirror, before it
        # knows whether the final Pod can mount the Worker's tokenizer.
        self._pending_pull_secret = (registry, username, password)

    def _secure_pod(self, pod):
        pod = super()._secure_pod(pod)
        self.before_create()
        if self._pending_pull_secret:
            name = super()._apply_image_pull_secret(*self._pending_pull_secret)
            pod.spec.image_pull_secrets = [k.V1LocalObjectReference(name=name)]
        return pod

    def _create_service(self, workload):
        # The gateway uses the Worker IP and the registered host-network port.
        # A same-name Service must not be patched before Pod ownership is known.
        pass

    def _create_pod(self, workload, ephemeral_filename_mapping):
        # KubernetesDeployer makes a workload-local copy before calling this hook.
        self._client = _CreateOnlyPodClient(self._client, workload.name_rfc1123_guard)
        return super()._create_pod(workload, ephemeral_filename_mapping)


def create_sglang_smg_workload(
    plan: WorkloadPlan, tokenizer_directory: Path, *, before_create: Callable[[], None]
) -> None:
    """Resolve the actual tokenizer mount, then authorize the first runtime write."""
    _assert_smg_runtime_contract()
    # Ephemeral volumes and ConfigMaps would be created before Pod validation.
    if any(c.mounts or c.files for c in plan.containers):
        raise TokenizerAssetError('SGLang Router requires a tokenizer-only mount')
    env = {item.name: item.value for item in plan.containers[0].envs or []}
    env.update(HOME='/tmp', TMPDIR='/tmp')
    if DockerDeployer.is_supported():
        deployer = _SMGDockerDeployer(env, tokenizer_directory=tokenizer_directory)
    elif KubernetesDeployer.is_supported():
        deployer = _SMGKubernetesDeployer(env, tokenizer_directory=tokenizer_directory)
    else:
        raise TokenizerAssetError(
            'SGLang Router tokenizer requires Docker or Kubernetes'
        )
    deployer.before_create = before_create
    try:
        deployer.create(workload=plan, async_mode=False)
    except Exception as exc:
        reason = exc.__cause__ if isinstance(exc, OperationError) else exc
        if isinstance(reason, TokenizerAssetError):
            raise reason from None
        if (
            isinstance(reason, SGLangSMGConflict)
            or (
                isinstance(reason, docker.errors.APIError) and reason.status_code == 409
            )
            or (isinstance(reason, k.exceptions.ApiException) and reason.status == 409)
        ):
            if isinstance(deployer, _SMGDockerDeployer):
                deployer.discard_new_pause()
            raise SGLangSMGConflict('SGLang Router attempt already exists') from None
        raise RuntimeError('Failed to create the isolated SGLang Router') from None
