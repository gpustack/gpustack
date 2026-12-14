"""Read-only tokenizer directory mounts for native SGLang Router."""

import os
import stat
from pathlib import Path

from docker.types import Mount
from kubernetes import client as k

from gpustack.utils.model_tokenizer import (
    TOKENIZER_FILES,
    TokenizerAssetError,
    read_tokenizer_files,
)

SGLANG_TOKENIZER_DIR = '/run/gpustack-sgl-router-tokenizer'
_ROUTER_UID = 1000
_ROUTER_GID = 1000
_TOKENIZER_VOLUME = 'gpustack-router-tokenizer'


def _router_mode(info: os.stat_result) -> int:
    if info.st_uid == _ROUTER_UID:
        return (info.st_mode >> 6) & 0o7
    if info.st_gid == _ROUTER_GID:
        return (info.st_mode >> 3) & 0o7
    return info.st_mode & 0o7


def validate_tokenizer_directory(directory: Path) -> Path:
    """Check the exact mount source and the Router's unprivileged access."""
    if not directory.is_absolute() or directory == directory.parent:
        raise TokenizerAssetError('SGLang Router requires a local model directory')
    try:
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise TokenizerAssetError(
                'SGLang Router requires a regular local tokenizer directory'
            )
        if _router_mode(info) & 0o5 != 0o5:
            raise TokenizerAssetError(
                'SGLang Router UID/GID 1000 cannot read the tokenizer directory'
            )
        resolved = directory.resolve(strict=True)
        if resolved == resolved.parent:
            raise TokenizerAssetError('SGLang Router requires a local model directory')
        for name in TOKENIZER_FILES:
            try:
                asset = (resolved / name).lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(asset.st_mode) and not _router_mode(asset) & 0o4:
                raise TokenizerAssetError(
                    f'SGLang Router UID/GID 1000 cannot read {name}'
                )
        read_tokenizer_files(resolved, router='SGLang Router')
    except OSError:
        raise TokenizerAssetError(
            'SGLang Router could not inspect the tokenizer directory'
        ) from None
    return resolved


def _resolve_best_effort(path: Path) -> Path | None:
    try:
        return path.resolve()
    except OSError:
        return None


def _mounted_directory(directory: Path, mounts, mount_path):
    """Select the deepest covering mount, including a more specific unsupported one.

    The directory is compared in resolved form. A mount destination counts as
    recorded or as resolved in the Worker's filesystem, so a destination
    below a symlinked parent still covers the directory it holds.
    """
    directory = _resolve_best_effort(directory) or directory
    matches = []
    for mount in mounts:
        destination = Path(mount_path(mount))
        if not destination.is_absolute():
            continue
        for candidate in dict.fromkeys(
            (destination, _resolve_best_effort(destination))
        ):
            if candidate is not None and directory.is_relative_to(candidate):
                matches.append((directory.relative_to(candidate), mount))
                break
    if matches:
        # Every candidate covers the same directory, so the shortest relative
        # path belongs to the deepest mount.
        relative, mount = min(matches, key=lambda item: len(item[0].parts))
        return mount, relative
    return None


def docker_tokenizer_mount(directory: Path, worker_mounts=None) -> Mount:
    source = directory
    if worker_mounts is not None:
        mounted = _mounted_directory(
            directory, worker_mounts, lambda item: item['Destination']
        )
        if mounted is None:
            raise TokenizerAssetError(
                'SGLang Router tokenizer directory is outside the Docker Worker mounts'
            )
        mount, subpath = mounted
        source = Path(mount.get('Source') or '')
        if mount.get('Type') not in ('bind', 'volume') or not source.is_absolute():
            raise TokenizerAssetError(
                'SGLang Router requires a Worker bind mount or Docker volume'
            )
        source /= subpath
    if source == source.parent:
        raise TokenizerAssetError('SGLang Router cannot mount the host root')
    mount = Mount(
        target=SGLANG_TOKENIZER_DIR, source=str(source), type='bind', read_only=True
    )
    # A read-only mount must not expose nested writable host mounts.
    mount['BindOptions'] = {'NonRecursive': True}
    return mount


def kubernetes_tokenizer_volume(
    directory: Path,
    pod,
    worker_pod=None,
    *,
    worker_node: str | None = None,
):
    """Return one volume and one mount narrowed to the tokenizer directory.

    A mirrored Worker sees host data only through its own volumes, so the
    directory must map through one of them. A path outside them is in the
    Worker container's filesystem and has no host path to mount.
    """
    node = worker_pod.spec.node_name if worker_pod else worker_node
    # Kueue-gated Pods carry the node in a selector until admission.
    pod_node = pod.spec.node_name or (pod.spec.node_selector or {}).get(
        'kubernetes.io/hostname'
    )
    if not node or pod_node != node:
        raise TokenizerAssetError('SGLang Router requires the tokenizer Worker node')

    if worker_pod:
        worker_container = next(
            (c for c in worker_pod.spec.containers if c.name == 'default'),
            worker_pod.spec.containers[0],
        )
        mounted = _mounted_directory(
            directory,
            worker_container.volume_mounts or [],
            lambda item: item.mount_path,
        )
        if mounted:
            return _kubernetes_mirrored_volume(pod, worker_pod, *mounted)
        raise TokenizerAssetError(
            'SGLang Router tokenizer directory is outside the Kubernetes Worker mounts'
        )

    return _kubernetes_mount(
        host_path=k.V1HostPathVolumeSource(path=str(directory), type='Directory')
    )


def _kubernetes_mirrored_volume(pod, worker_pod, source_mount, relative):
    # Respect the runtime's mirror exclusions and never fall back through an
    # unrelated parent mount when a more specific Worker volume is unsupported.
    approved = any(
        m.name == source_mount.name and m.mount_path == source_mount.mount_path
        for m in (pod.spec.containers[0].volume_mounts or [])
    )
    volume = next(
        (item for item in (pod.spec.volumes or []) if item.name == source_mount.name),
        None,
    )
    source_subpath = Path(source_mount.sub_path or '.')
    if (
        not approved
        or volume is None
        or source_mount.sub_path_expr
        or source_subpath.is_absolute()
        or '..' in source_subpath.parts
    ):
        raise TokenizerAssetError(
            'SGLang Router could not map the Worker tokenizer volume'
        )
    subpath = source_subpath / relative
    if volume.persistent_volume_claim:
        if pod.metadata.namespace != worker_pod.metadata.namespace:
            raise TokenizerAssetError(
                'SGLang Router tokenizer volume requires the Worker namespace'
            )
        return _kubernetes_mount(
            subpath=subpath,
            claim=k.V1PersistentVolumeClaimVolumeSource(
                claim_name=volume.persistent_volume_claim.claim_name,
                read_only=True,
            ),
        )
    if not volume.host_path or not Path(volume.host_path.path).is_absolute():
        raise TokenizerAssetError(
            'SGLang Router requires a Worker hostPath or persistent volume'
        )
    return _kubernetes_mount(host_path=volume.host_path, subpath=subpath)


def _kubernetes_mount(*, host_path=None, claim=None, subpath=None):
    if host_path and Path(host_path.path) / (subpath or '.') == Path('/'):
        raise TokenizerAssetError('SGLang Router cannot mount the host root')
    return (
        k.V1Volume(
            name=_TOKENIZER_VOLUME,
            host_path=host_path,
            persistent_volume_claim=claim,
        ),
        k.V1VolumeMount(
            name=_TOKENIZER_VOLUME,
            mount_path=SGLANG_TOKENIZER_DIR,
            sub_path=(
                str(subpath) if subpath is not None and subpath != Path('.') else None
            ),
            read_only=True,
        ),
    )
