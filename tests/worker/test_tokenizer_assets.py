import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from kubernetes import client as k

from gpustack_runtime import envs as runtime_envs
from gpustack.utils.model_tokenizer import TokenizerAssetError
from gpustack.worker.motor_deployer import CPUDockerDeployer, CPUKubernetesDeployer
from gpustack.worker.tokenizer_assets import (
    SGLANG_TOKENIZER_DIR,
    docker_tokenizer_mount,
    kubernetes_tokenizer_volume,
    validate_tokenizer_directory,
)


@pytest.mark.parametrize('failure', [None, 'directory-mode', 'file-mode', 'symlink'])
def test_validate_read_only_tokenizer_directory(tmp_path, failure):
    model = tmp_path / 'model'
    model.mkdir()
    model.chmod(0o755)
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        asset = model / name
        asset.write_text('{}')
        asset.chmod(0o644)
    if failure == 'directory-mode':
        model.chmod(0o644)
    elif failure == 'file-mode':
        (model / 'tokenizer_config.json').chmod(0o000)
    elif failure == 'symlink':
        model = tmp_path / 'link'
        model.symlink_to(tmp_path / 'model', target_is_directory=True)

    if failure:
        reason = (
            'regular local tokenizer directory'
            if failure == 'symlink'
            else 'UID/GID 1000'
        )
        try:
            with pytest.raises(TokenizerAssetError, match=reason):
                validate_tokenizer_directory(model)
        finally:
            if failure == 'directory-mode':
                model.chmod(0o755)
    else:
        assert validate_tokenizer_directory(model) == model.resolve()


def test_docker_cpu_retains_only_the_exact_worker_tokenizer_mount(monkeypatch):
    monkeypatch.setattr(
        runtime_envs, 'GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT', True
    )
    deployer = object.__new__(CPUDockerDeployer)
    deployer._cpu_env = {}
    deployer._cpu_tokenizer_directory = Path('/cache/shared/_tokenizers/key')
    deployer._find_self_container = lambda: SimpleNamespace(
        attrs={
            'Mounts': [
                {'Type': 'bind', 'Source': '/parent', 'Destination': '/cache'},
                {
                    'Type': 'volume',
                    'Source': '/volumes/cache/_data',
                    'Destination': '/cache/shared',
                },
                {'Type': 'bind', 'Source': '/secrets', 'Destination': '/secrets'},
            ],
        },
    )

    deployer._prepare_mirrored_deployment()

    options = deployer._mutate_create_options(
        {'privileged': True, 'volumes': {'/host': '/host'}, 'mounts': ['old']}
    )
    assert options['privileged'] is False
    assert options['volumes'] == {}
    assert options['mounts'] == [
        {
            'Type': 'bind',
            'Source': '/volumes/cache/_data/_tokenizers/key',
            'Target': SGLANG_TOKENIZER_DIR,
            'ReadOnly': True,
            'BindOptions': {'NonRecursive': True},
        }
    ]


def _worker_pod(*, node='worker-node', namespace='worker'):
    return k.V1Pod(
        metadata=k.V1ObjectMeta(namespace=namespace),
        spec=k.V1PodSpec(node_name=node, containers=[k.V1Container(name='worker')]),
    )


def _mirrored_pod(cache, *, node='worker-node'):
    return k.V1Pod(
        metadata=k.V1ObjectMeta(namespace='worker'),
        spec=k.V1PodSpec(
            node_name=node,
            volumes=[
                k.V1Volume(
                    name='data',
                    host_path=k.V1HostPathVolumeSource(path='/host/gpustack'),
                ),
                cache,
                k.V1Volume(
                    name='secret', secret=k.V1SecretVolumeSource(secret_name='secret')
                ),
            ],
            containers=[
                k.V1Container(
                    name='default',
                    volume_mounts=[
                        k.V1VolumeMount(name='data', mount_path='/var/lib/gpustack'),
                        k.V1VolumeMount(
                            name='cache',
                            mount_path='/var/lib/gpustack/cache',
                            sub_path='workers/node1',
                        ),
                        k.V1VolumeMount(name='secret', mount_path='/private'),
                    ],
                )
            ],
        ),
    )


@pytest.mark.parametrize('persistent', [False, True])
def test_kubernetes_cpu_keeps_only_worker_cache_subpath(monkeypatch, persistent):
    monkeypatch.setattr(
        runtime_envs, 'GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT', True
    )
    cache = (
        k.V1Volume(
            name='cache',
            persistent_volume_claim=k.V1PersistentVolumeClaimVolumeSource(
                claim_name='real-cache-claim'
            ),
        )
        if persistent
        else k.V1Volume(
            name='cache',
            host_path=k.V1HostPathVolumeSource(path='/host/cache', type='Directory'),
        )
    )
    deployer = object.__new__(CPUKubernetesDeployer)
    deployer._cpu_env = {}
    deployer._cpu_configmap_names = []
    deployer._cpu_mirror_mutator = lambda pod: pod
    deployer._cpu_tokenizer_directory = Path('/var/lib/gpustack/cache/_tokenizers/key')
    worker = _worker_pod()
    worker.spec.containers[0].volume_mounts = (
        _mirrored_pod(cache).spec.containers[0].volume_mounts
    )
    deployer._find_self_pod = lambda: worker

    pod = deployer._secure_pod(_mirrored_pod(cache))

    by_name = {volume.name: volume for volume in pod.spec.volumes}
    names = [mount.name for mount in pod.spec.containers[0].volume_mounts]
    assert len(by_name) == len(pod.spec.volumes) == 2
    assert len(set(names)) == len(names) == 2
    assert set(by_name) == set(names)
    mount = next(m for m in pod.spec.containers[0].volume_mounts if m.read_only)
    assert re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*', mount.name)
    assert mount.mount_path == SGLANG_TOKENIZER_DIR
    assert mount.sub_path == 'workers/node1/_tokenizers/key'
    volume = by_name[mount.name]
    if persistent:
        assert volume.persistent_volume_claim.claim_name == 'real-cache-claim'
        assert volume.persistent_volume_claim.read_only
    else:
        assert volume.host_path.path == '/host/cache'
    assert pod.spec.containers[0].security_context.run_as_user == 1000


def test_kubernetes_tokenizer_volume_requires_the_worker_node():
    cache = k.V1Volume(name='cache', empty_dir=k.V1EmptyDirVolumeSource())
    with pytest.raises(TokenizerAssetError, match='requires the tokenizer Worker node'):
        kubernetes_tokenizer_volume(
            Path('/var/lib/gpustack/cache/_tokenizers/key'),
            _mirrored_pod(cache, node='other-node'),
            _worker_pod(),
        )


def test_kubernetes_host_worker_uses_exact_host_path_on_its_node():
    directory = Path('/storage/local/model')
    cache = k.V1Volume(name='cache', empty_dir=k.V1EmptyDirVolumeSource())
    pod = _mirrored_pod(cache)

    volume, mount = kubernetes_tokenizer_volume(
        directory, pod, worker_node='worker-node'
    )

    assert volume.host_path.path == str(directory)
    assert volume.host_path.type == 'Directory'
    assert mount.read_only and mount.sub_path is None
    with pytest.raises(TokenizerAssetError, match='requires the tokenizer Worker node'):
        kubernetes_tokenizer_volume(directory, pod)


def test_kubernetes_mirrored_directory_outside_worker_mounts_has_no_host_path():
    cache = k.V1Volume(name='cache', empty_dir=k.V1EmptyDirVolumeSource())
    pod = _mirrored_pod(cache)
    pod.spec.containers[0].volume_mounts = []

    # The path exists only in the Worker container, not on the node.
    with pytest.raises(TokenizerAssetError, match='outside the Kubernetes Worker'):
        kubernetes_tokenizer_volume(Path('/storage/local/model'), pod, _worker_pod())


def test_kubernetes_kueue_pod_is_pinned_by_hostname_selector():
    cache = k.V1Volume(name='cache', empty_dir=k.V1EmptyDirVolumeSource())
    pod = _mirrored_pod(cache)
    pod.spec.node_name = None
    pod.spec.node_selector = {'kubernetes.io/hostname': 'worker-node'}
    directory = Path('/storage/local/model')

    volume, _ = kubernetes_tokenizer_volume(directory, pod, worker_node='worker-node')

    assert volume.host_path.path == str(directory)
    pod.spec.node_selector = {'kubernetes.io/hostname': 'other-node'}
    with pytest.raises(TokenizerAssetError, match='requires the tokenizer Worker node'):
        kubernetes_tokenizer_volume(directory, pod, worker_node='worker-node')


def test_kubernetes_directory_at_worker_mount_root_has_no_subpath():
    cache = k.V1Volume(
        name='cache', host_path=k.V1HostPathVolumeSource(path='/host/cache')
    )
    worker = _worker_pod()
    worker.spec.containers[0].volume_mounts = [
        k.V1VolumeMount(name='cache', mount_path='/var/lib/gpustack/cache')
    ]
    pod = _mirrored_pod(cache)
    pod.spec.containers[0].volume_mounts = list(worker.spec.containers[0].volume_mounts)

    volume, mount = kubernetes_tokenizer_volume(
        Path('/var/lib/gpustack/cache'), pod, worker
    )

    assert volume.host_path.path == '/host/cache'
    assert mount.sub_path is None


def test_docker_mount_destination_below_symlinked_parent(tmp_path):
    real = tmp_path / 'real'
    (real / 'cache' / '_tokenizers' / 'key').mkdir(parents=True)
    link = tmp_path / 'link'
    link.symlink_to(real, target_is_directory=True)

    mount = docker_tokenizer_mount(
        (link / 'cache' / '_tokenizers' / 'key').resolve(),
        [{'Type': 'bind', 'Source': '/host/cache', 'Destination': str(link / 'cache')}],
    )

    assert mount['Source'] == '/host/cache/_tokenizers/key'
    assert mount['ReadOnly'] is True


def test_cpu_kubernetes_requires_the_configured_worker_node(monkeypatch):
    monkeypatch.setattr(
        runtime_envs, 'GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT', False
    )
    monkeypatch.setattr(runtime_envs, 'GPUSTACK_RUNTIME_KUBERNETES_NODE_NAME', None)
    deployer = object.__new__(CPUKubernetesDeployer)
    deployer._cpu_env = {}
    deployer._cpu_configmap_names = []
    deployer._cpu_tokenizer_directory = Path('/var/lib/gpustack/cache/_tokenizers/key')
    # The runtime falls back to the cluster's first node, which need not hold
    # the Worker's files.
    deployer._node_name = 'worker-node'
    cache = k.V1Volume(name='cache', empty_dir=k.V1EmptyDirVolumeSource())

    with pytest.raises(TokenizerAssetError, match='requires the tokenizer Worker node'):
        deployer._secure_pod(_mirrored_pod(cache))

    monkeypatch.setattr(
        runtime_envs, 'GPUSTACK_RUNTIME_KUBERNETES_NODE_NAME', 'worker-node'
    )
    pod = deployer._secure_pod(_mirrored_pod(cache))
    mount = next(m for m in pod.spec.containers[0].volume_mounts if m.read_only)
    assert mount.mount_path == SGLANG_TOKENIZER_DIR


def test_kubernetes_unapproved_nested_worker_mount_does_not_fall_back():
    cache = k.V1Volume(name='cache', empty_dir=k.V1EmptyDirVolumeSource())
    worker = _worker_pod()
    worker.spec.containers[0].volume_mounts = [
        k.V1VolumeMount(name='data', mount_path='/var/lib/gpustack'),
        k.V1VolumeMount(name='hidden', mount_path='/var/lib/gpustack/models'),
    ]
    with pytest.raises(TokenizerAssetError, match='could not map'):
        kubernetes_tokenizer_volume(
            Path('/var/lib/gpustack/models/model'),
            _mirrored_pod(cache),
            worker,
        )
