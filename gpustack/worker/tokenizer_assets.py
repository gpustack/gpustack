"""Read-only tokenizer directory mounts for native SGLang Router."""

import hashlib
import os
import shutil
import stat
from contextlib import ExitStack, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Optional, Tuple

from docker.types import Mount
from kubernetes import client as k

from gpustack.utils.model_tokenizer import (
    TOKENIZER_CACHE_SUBDIR,
    TOKENIZER_FILES,
    TokenizerAssetError,
    read_tokenizer_files,
)
from gpustack.utils.path_security import PathSecurityError, resolve_safe_path

SGLANG_TOKENIZER_DIR = '/run/gpustack-sgl-router-tokenizer'
_ROUTER_UID = 1000
_ROUTER_GID = 1000
_TOKENIZER_VOLUME = 'gpustack-router-tokenizer'
_SMG_ROUTER = 'SGLang cache-aware Router'


def sglang_smg_snapshot_path(
    cache_dir: str,
    worker_id: int,
    instance_id: int,
    restart_count: int,
    *,
    create: bool = False,
) -> Path:
    """Locate the private Engine generation directory outside the Router mount."""
    if (
        any(type(value) is not int for value in (worker_id, instance_id, restart_count))
        or min(worker_id, instance_id) < 1
        or restart_count < 0
    ):
        raise TokenizerAssetError('Invalid SGLang tokenizer generation')
    cache = resolve_safe_path(cache_dir)
    root = cache / TOKENIZER_CACHE_SUBDIR
    worker = root / 'sglang-smg' / str(worker_id)
    path = worker / f'{instance_id}-r{restart_count}'
    # Links to another generation inside the same cache are also unsafe.
    if resolve_safe_path(path, base_dir=cache) != path:
        raise TokenizerAssetError('SGLang tokenizer cache cannot contain links')
    if create:
        # A recursive mkdir applies its mode only to the leaf. Keep the
        # tokenizer root shared with PD private on first use as well.
        for directory in (root, worker.parent, worker):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def _remove_smg_snapshot(path: Path) -> None:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        try:
            generation_fd = os.open(path, flags)
        except FileNotFoundError:
            return
        stack.callback(os.close, generation_fd)
        # Only the asset directory is sealed. Never chmod the target of a link.
        with suppress(FileNotFoundError):
            assets_fd = os.open('assets', flags, dir_fd=generation_fd)
            stack.callback(os.close, assets_fd)
            os.fchmod(assets_fd, 0o700)
    shutil.rmtree(path)


def _clear_smg_staging(path: Path) -> None:
    # Preparation and retirement are serialized by the instance lifecycle lock.
    for staging in path.parent.glob(f'.{path.name}.staging-*'):
        _remove_smg_snapshot(staging)


def cleanup_sglang_tokenizer(
    cache_dir: str, worker_id: int, instance_id: int, restart_count: int
) -> None:
    """Discard only one confirmed stopped Engine generation's private snapshot."""
    try:
        path = sglang_smg_snapshot_path(
            cache_dir, worker_id, instance_id, restart_count
        )
        _clear_smg_staging(path)
        _remove_smg_snapshot(path)
    except (OSError, PathSecurityError):
        raise TokenizerAssetError(
            'Could not remove the SGLang tokenizer snapshot'
        ) from None


def _snapshot_digest(source: Path, files: Dict[str, bytes]) -> bytes:
    digest = hashlib.sha256(os.fsencode(source))
    for name, data in sorted(files.items()):
        digest.update(b'\0' + name.encode() + b'\0' + hashlib.sha256(data).digest())
    return digest.digest()


def _verify_smg_snapshot(path: Path, source: Path, digest: bytes) -> Path:
    mismatch = TokenizerAssetError(
        'SGLang tokenizer source or snapshot changed. Restart the model deployment.'
    )
    assets = path / 'assets'
    if assets.lstat().st_mode != stat.S_IFDIR | 0o555:
        raise mismatch
    files = read_tokenizer_files(
        assets, router=_SMG_ROUTER, follow_directory_link=False
    )
    if (
        _snapshot_digest(source, files) != digest
        or {item.name for item in assets.iterdir()} != files.keys()
        or any(
            (assets / name).lstat().st_mode != stat.S_IFREG | 0o444 for name in files
        )
    ):
        raise mismatch
    fd = os.open(path / 'digest', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        if (
            not stat.S_ISREG(os.fstat(fd).st_mode)
            or stream.read(len(digest) + 1) != digest
        ):
            raise mismatch
    return assets


def read_sglang_tokenizer_source(
    resolved_path: Optional[str],
) -> Tuple[Path, Dict[str, bytes]]:
    """Validate the model's tokenizer without creating a Router snapshot."""
    try:
        source = Path(resolved_path or '')
        if not source.is_absolute() or source == source.parent or source.is_symlink():
            raise TokenizerAssetError(
                'SGLang cache-aware routing requires a local model directory '
                'with regular tokenizer files.'
            )
        resolved = resolve_safe_path(source, reject_dotdot_segments=True)
        files = read_tokenizer_files(
            source, router=_SMG_ROUTER, follow_directory_link=False
        )
        return resolved, files
    except (OSError, PathSecurityError):
        raise TokenizerAssetError(
            'Could not read the SGLang tokenizer source'
        ) from None


def prepare_sglang_tokenizer(
    cache_dir: str,
    worker_id: int,
    instance_id: int,
    restart_count: int,
    resolved_path: Optional[str],
) -> Path:
    """Publish only tokenizer files from the Engine's model under its generation."""
    resolved, files = read_sglang_tokenizer_source(resolved_path)
    digest = _snapshot_digest(resolved, files)
    try:
        path = sglang_smg_snapshot_path(
            cache_dir, worker_id, instance_id, restart_count, create=True
        )
        _clear_smg_staging(path)
        if path.exists():
            return _verify_smg_snapshot(path, resolved, digest)
        with TemporaryDirectory(
            dir=path.parent, prefix=f'.{path.name}.staging-'
        ) as temporary:
            staging = Path(temporary)
            assets = staging / 'assets'
            assets.mkdir()
            for name, data in files.items():
                asset = assets / name
                asset.write_bytes(data)
                asset.chmod(0o444)
            assets.chmod(0o555)
            validate_tokenizer_directory(assets)
            # Publish the identity and sealed files in one atomic rename. Only
            # the assets subdirectory is visible to the Router.
            (staging / 'digest').write_bytes(digest)
            staging.rename(path)
        return path / 'assets'
    except (OSError, PathSecurityError):
        raise TokenizerAssetError(
            'Could not prepare the SGLang tokenizer snapshot'
        ) from None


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
