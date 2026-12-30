from pathlib import Path
from unittest.mock import Mock

import docker.errors
import pytest
from kubernetes import client as k
from requests import Response

from gpustack_runtime import envs as runtime_envs
from gpustack_runtime.deployer import (
    ContainerFile,
    ContainerMount,
    DockerDeployer,
    DockerWorkloadStatus,
    KubernetesDeployer,
)

from gpustack.schemas.models import ModelInstanceComponent, SGLANG_NATIVE_ROUTER_VERSION
from gpustack.utils.model_instance_workers import parse_sglang_routing
from gpustack.worker.backends.sglang import build_sglang_smg_workload
from gpustack.worker.sglang_smg_deployer import (
    SGLangSMGConflict,
    create_sglang_smg_workload,
)
from gpustack.worker.tokenizer_assets import SGLANG_TOKENIZER_DIR, TokenizerAssetError

TOKENIZER = Path('/cache/_tokenizers/sglang-smg/1/2-r0/assets')


@pytest.fixture
def plan(monkeypatch):
    monkeypatch.setattr(
        runtime_envs, 'GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT', False
    )
    _, routing = parse_sglang_routing(
        ['--dp-size=2', '--policy=cache_aware'], native=True
    )
    plan = build_sglang_smg_workload(
        name='model-r0-smg-a0',
        image='router:test',
        routing=routing,
        component=ModelInstanceComponent(kind='sglang_smg', api_port=40123),
        worker_ip='10.0.0.1',
        engine_url='http://10.0.0.1:40124',
        router_version=SGLANG_NATIVE_ROUTER_VERSION,
        model_name='model',
    )
    plan.labels = {'gpustack.ai/component-attempt': '0'}
    return plan


@pytest.fixture
def docker_client(monkeypatch):
    client = Mock()
    client.containers.get.side_effect = docker.errors.NotFound('missing')
    client.containers.list.return_value = []
    client.containers.create.side_effect = lambda **args: Mock(
        id=args['name'], status='created'
    )
    monkeypatch.setattr(DockerDeployer, 'is_supported', staticmethod(lambda: True))
    monkeypatch.setattr(DockerDeployer, '_get_client', staticmethod(lambda: client))
    return client


@pytest.mark.parametrize(
    'runtime,hook',
    [
        (DockerDeployer, '_container_matches_spec'),
        (DockerDeployer, '_remove_stale_containers'),
        (DockerDeployer, '_remove_unhealthy_restart_container'),
        (KubernetesDeployer, '_create_service'),
        (KubernetesDeployer, '_apply_image_pull_secret'),
    ],
)
@pytest.mark.parametrize('missing', [True, False])
def test_smg_requires_create_only_runtime_hooks(
    plan, monkeypatch, request, runtime, hook, missing
):
    client = request.getfixturevalue(
        'docker_client' if runtime is DockerDeployer else 'kube_client'
    )
    claim = Mock()
    if missing:
        monkeypatch.delattr(runtime, hook)
    else:
        monkeypatch.setattr(runtime, hook, lambda self: None)
    with pytest.raises(TokenizerAssetError, match=hook):
        create_sglang_smg_workload(plan, TOKENIZER, before_create=claim)
    claim.assert_not_called()
    assert not client.mock_calls


def test_docker_requires_pause_inspection_before_claim(
    plan, docker_client, monkeypatch
):
    monkeypatch.delattr(DockerWorkloadStatus, '_d_containers')
    claim = Mock()
    with pytest.raises(TokenizerAssetError, match='_d_containers'):
        create_sglang_smg_workload(plan, TOKENIZER, before_create=claim)
    claim.assert_not_called()
    assert not docker_client.mock_calls


@pytest.mark.parametrize('runtime', ['docker_client', 'kube_client'])
def test_smg_rejects_resources_that_would_be_written_before_claim(
    plan, request, runtime
):
    client = request.getfixturevalue(runtime)
    if runtime == 'docker_client':
        plan.containers[0].mounts = [ContainerMount(path='/run/data', volume='data')]
    else:
        plan.containers[0].files = [ContainerFile(path='/run/config', content='{}')]
    claim = Mock()
    with pytest.raises(TokenizerAssetError, match='tokenizer-only'):
        create_sglang_smg_workload(plan, TOKENIZER, before_create=claim)
    claim.assert_not_called()
    assert not client.mock_calls


def test_docker_isolates_pause_and_run_and_binds_only_tokenizer(docker_client, plan):
    claim = Mock(side_effect=docker_client.containers.create.assert_not_called)
    create_sglang_smg_workload(plan, TOKENIZER, before_create=claim)
    claim.assert_called_once_with()
    pause, run = (
        call.kwargs for call in docker_client.containers.create.call_args_list
    )
    for options in (pause, run):
        assert options['user'] == '1000:1000'
        assert options['cap_drop'] == ['ALL']
        assert options['device_requests'] == options['devices'] == []
        assert options['privileged'] is False
        assert options['labels']['gpustack.ai/component-attempt'] == '0'
        assert not options['volumes']
    assert pause['network_mode'] == 'host'
    assert not pause['mounts']
    assert run['network_mode'] == f'container:{plan.name}-pause'
    assert run['environment']['HOME'] == run['environment']['TMPDIR'] == '/tmp'
    assert run['environment']['NVIDIA_VISIBLE_DEVICES'] == 'void'
    (mount,) = run['mounts']
    assert mount['Source'] == str(TOKENIZER)
    assert mount['Target'] == SGLANG_TOKENIZER_DIR and mount['ReadOnly']
    assert f"{mount['Target']}/tokenizer.json" in run['command']


def test_docker_denied_claim_does_not_create_pause(docker_client, plan):
    claim = Mock(side_effect=SGLangSMGConflict('stale attempt'))
    with pytest.raises(SGLangSMGConflict):
        create_sglang_smg_workload(plan, TOKENIZER, before_create=claim)
    claim.assert_called_once_with()
    docker_client.containers.create.assert_not_called()


@pytest.mark.parametrize('suffix', ['pause', 'run-0'])
@pytest.mark.parametrize('race', [False, True])
def test_docker_conflict_never_replaces_container(docker_client, plan, suffix, race):
    name = f'{plan.name}-{suffix}'
    other = Mock(labels={'gpustack.ai/component-attempt': '1'})
    created = {}

    def get(container):
        if container == name and not race:
            return other
        raise docker.errors.NotFound(container)

    def create(**options):
        if options['name'] == name:
            response = Response()
            response.status_code = 409
            raise docker.errors.APIError('conflict', response=response)
        created[options['name']] = Mock(id='pause-id', status='created')
        return created[options['name']]

    docker_client.containers.get.side_effect = get
    docker_client.containers.create.side_effect = create
    with pytest.raises(SGLangSMGConflict):
        create_sglang_smg_workload(plan, TOKENIZER, before_create=Mock())
    other.remove.assert_not_called()
    other.stop.assert_not_called()
    if suffix == 'pause':
        assert not created
    else:
        pause = created[f'{plan.name}-pause']
        pause.start.assert_not_called()
        pause.remove.assert_called_once_with()


def test_docker_conflict_preserved_if_own_pause_cannot_be_released(
    docker_client, plan, tmp_path
):
    assets = tmp_path / 'assets'
    assets.mkdir()
    other = Mock()
    docker_client.containers.get.side_effect = [docker.errors.NotFound('absent'), other]
    pause = Mock(id='pause-id', status='created')
    docker_client.containers.create.side_effect = [pause]
    pause.remove.side_effect = docker.errors.APIError('sensitive diagnostic')
    with pytest.raises(SGLangSMGConflict) as exc:
        create_sglang_smg_workload(plan, assets, before_create=Mock())
    assert 'sensitive' not in str(exc.value)
    other.remove.assert_not_called()
    pause.remove.assert_called_once_with()
    assert (tmp_path / 'pending-pause-pause-id').is_file()
    assert not list(assets.iterdir())


def test_docker_lookup_error_does_not_create_or_echo_details(docker_client, plan):
    docker_client.containers.get.side_effect = docker.errors.APIError(
        'sensitive diagnostic'
    )
    with pytest.raises(RuntimeError, match='Failed to create') as exc:
        create_sglang_smg_workload(plan, TOKENIZER, before_create=Mock())
    assert 'sensitive' not in str(exc.value)
    docker_client.containers.create.assert_not_called()


def test_docker_unmapped_worker_cache_blocks_before_create(
    docker_client, plan, monkeypatch
):
    monkeypatch.setattr(
        runtime_envs, 'GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT', True
    )
    monkeypatch.setattr(
        DockerDeployer, '_find_self_container', lambda self: Mock(attrs={})
    )
    claim = Mock()
    with pytest.raises(TokenizerAssetError, match='outside the Docker Worker mounts'):
        create_sglang_smg_workload(plan, TOKENIZER, before_create=claim)
    claim.assert_not_called()
    docker_client.containers.create.assert_not_called()


@pytest.fixture
def kube_client(monkeypatch):
    client = Mock()
    monkeypatch.setattr(DockerDeployer, 'is_supported', staticmethod(lambda: False))
    monkeypatch.setattr(KubernetesDeployer, 'is_supported', staticmethod(lambda: True))
    monkeypatch.setattr(KubernetesDeployer, '_get_client', staticmethod(lambda: client))
    monkeypatch.setattr(runtime_envs, 'GPUSTACK_RUNTIME_KUBERNETES_NODE_NAME', 'node')
    return client


def _kube_request(path, method, *args, **kwargs):
    if path.endswith('/nodes'):
        return k.V1NodeList(items=[])
    if path.endswith('/pods/{name}') and method == 'GET':
        raise k.exceptions.ApiException(status=404)
    if path.endswith('/pods') and method == 'POST':
        return kwargs['body']
    pytest.fail(f'Unexpected Kubernetes request {method} {path}')


def test_kubernetes_creates_only_isolated_host_network_pod(kube_client, plan):
    kube_client.call_api.side_effect = _kube_request
    create_sglang_smg_workload(plan, TOKENIZER, before_create=Mock())
    (pod,) = [
        call.kwargs['body']
        for call in kube_client.call_api.call_args_list
        if call.args[1] == 'POST'
    ]
    assert pod.spec.node_name == 'node' and pod.spec.host_network
    assert pod.metadata.labels['gpustack.ai/component-attempt'] == '0'
    (container,) = pod.spec.containers
    assert container.security_context.run_as_user == 1000
    assert container.security_context.run_as_group == 1000
    assert container.security_context.capabilities.drop == ['ALL']
    assert pod.spec.automount_service_account_token is False
    env = {item.name: item.value for item in container.env}
    assert env['HOME'] == env['TMPDIR'] == '/tmp'
    assert env['NVIDIA_VISIBLE_DEVICES'] == 'void'
    assert [v.host_path.path for v in pod.spec.volumes if v.host_path] == [
        str(TOKENIZER)
    ]
    (mount,) = [m for m in container.volume_mounts if m.read_only]
    assert mount.mount_path == SGLANG_TOKENIZER_DIR
    assert f'{mount.mount_path}/tokenizer.json' in container.args


@pytest.mark.parametrize('allowed', [False, True])
def test_kubernetes_pull_secret_and_pod_wait_for_claim(
    kube_client, plan, monkeypatch, allowed
):
    monkeypatch.setattr(
        runtime_envs,
        'GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_REGISTRY_USERNAME',
        'test',
    )
    monkeypatch.setattr(
        runtime_envs,
        'GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_REGISTRY_PASSWORD',
        'test',
    )
    writes = []

    def call(path, method, *args, **kwargs):
        if path.endswith('/secrets/{name}') and method == 'GET':
            raise k.exceptions.ApiException(status=404)
        if method == 'POST':
            writes.append(kwargs['body'])
            return kwargs['body']
        return _kube_request(path, method, *args, **kwargs)

    def authorize():
        assert not writes
        if not allowed:
            raise SGLangSMGConflict('stale attempt')

    kube_client.call_api.side_effect = call
    claim = Mock(side_effect=authorize)
    if allowed:
        create_sglang_smg_workload(plan, TOKENIZER, before_create=claim)
        secret, pod = writes
        assert pod.spec.image_pull_secrets[0].name == secret.metadata.name
    else:
        with pytest.raises(SGLangSMGConflict):
            create_sglang_smg_workload(plan, TOKENIZER, before_create=claim)
        assert not writes
    claim.assert_called_once_with()


@pytest.mark.parametrize('race', [False, True])
def test_kubernetes_conflict_never_replaces_pod(kube_client, plan, race):
    def call(path, method, *args, **kwargs):
        if path.endswith('/pods/{name}') and method == 'GET' and not race:
            return k.V1Pod(
                metadata=k.V1ObjectMeta(uid='other'),
                spec=k.V1PodSpec(containers=[]),
            )
        if path.endswith('/pods') and method == 'POST':
            raise k.exceptions.ApiException(status=409)
        return _kube_request(path, method, *args, **kwargs)

    kube_client.call_api.side_effect = call
    with pytest.raises(SGLangSMGConflict):
        create_sglang_smg_workload(plan, TOKENIZER, before_create=Mock())
    assert not any(c.args[1] == 'DELETE' for c in kube_client.call_api.call_args_list)
    writes = [c for c in kube_client.call_api.call_args_list if c.args[1] == 'POST']
    assert len(writes) == int(race)


def test_kubernetes_rejects_unverified_node_without_writing(
    kube_client, plan, monkeypatch
):
    kube_client.call_api.side_effect = _kube_request
    monkeypatch.setattr(runtime_envs, 'GPUSTACK_RUNTIME_KUBERNETES_NODE_NAME', '')
    monkeypatch.setattr(
        KubernetesDeployer, '_get_default_node_name', lambda self: 'node'
    )
    claim = Mock()
    with pytest.raises(TokenizerAssetError, match='requires the tokenizer Worker node'):
        create_sglang_smg_workload(plan, TOKENIZER, before_create=claim)
    claim.assert_not_called()
    assert all(c.args[1] == 'GET' for c in kube_client.call_api.call_args_list)
