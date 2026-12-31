from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from gpustack.server.bus import Event, EventType
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import (
    ModelInstanceStateEnum,
    ModelPublic,
    ModelSpecBase,
    RoleResources,
)
from gpustack.server.pd.mode_resolver import resolve_pd_deployment
from gpustack.utils.motor_kv_conductor import (
    KV_CONDUCTOR_ROLE,
    MOTOR_IMAGE,
    kv_conductor_role_plan,
    motor_kv_event_port,
    ready_kv_conductor,
)
from gpustack.utils.model_instance_workers import (
    model_instance_metrics_source_inventory,
)
from gpustack.worker.backends.kv_conductor import (
    KVConductorServer,
    build_kv_conductor_workload,
    kv_conductor_ready,
)
from gpustack.worker.model_meta import get_meta_from_running_instance
from gpustack.worker.pd_execution import project_pd_execution_model
from tests.pd_role_catalog import role_catalog


def _instance(**fields):
    return SimpleNamespace(
        **{
            'id': 42,
            'name': 'pd-conductor',
            'role': KV_CONDUCTOR_ROLE,
            'group_id': 'revision-1-attempt-2',
            'deleted_at': None,
            'worker_id': 1,
            'worker_ip': '192.0.2.10',
            'state': 'running',
            'port': 30100,
            'gpu_indexes': [],
            'spans_workers': False,
            **fields,
        }
    )


def _conductor_execution():
    selection = role_catalog().select(
        'KV Conductor',
        platforms={'linux/arm64'},
        engines=[('vllm-ascend', '0.30.0', 'a2')],
    )
    assert selection is not None
    return kv_conductor_role_plan(selection)


def test_official_conductor_starts_an_isolated_cpu_service():
    executable = _conductor_execution()
    assert executable.backend_version == '0.1.0'
    assert executable.artifact.platform == 'linux/arm64'
    assert executable.image_name == executable.artifact.image_name
    assert executable.image_name.endswith(
        ':3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12'
    )
    assert executable.artifact.manifest_digest
    workload = build_kv_conductor_workload(
        _instance(), RoleResources(cpu=2, memory=1 << 30), executable
    )
    assert workload.containers[0].image == MOTOR_IMAGE
    assert workload.host_network and not workload.host_ipc
    launch = workload.containers[0].execution
    assert launch.command == ['python3', '-m', 'motor.kv_conductor']
    assert launch.args == ['--host', '192.0.2.10', '--port', '30100']
    assert not launch.privileged and launch.run_as_user == 1000
    assert not workload.containers[0].resources.get('accelerator')


def test_conductor_uses_the_artifact_when_the_role_has_no_image_reference():
    executable = _conductor_execution()
    executable.image_name = None

    workload = build_kv_conductor_workload(_instance(), RoleResources(), executable)

    assert workload.containers[0].image == MOTOR_IMAGE


def test_conductor_uses_frozen_tuning_and_protects_cpu_environment():
    executable = _conductor_execution()
    executable.backend_parameters = ['--maintenance-interval-secs', '45']
    executable.env = {
        'RUST_LOG': 'debug',
        'REPORT_ADDRESS': '{{worker_ip}}:{{port}}',
        'ASCEND_VISIBLE_DEVICES': '0',
    }
    plan = build_kv_conductor_workload(_instance(), RoleResources(), executable)
    container = plan.containers[0]
    assert container.execution.args == [
        '--host',
        '192.0.2.10',
        '--port',
        '30100',
        '--maintenance-interval-secs',
        '45',
    ]
    env = {item.name: item.value for item in container.envs}
    assert env['RUST_LOG'] == 'debug'
    assert env['REPORT_ADDRESS'] == '192.0.2.10:30100'
    assert env['ASCEND_VISIBLE_DEVICES'] == 'void'


def test_conductor_rejects_missing_role_and_artifact_image_references():
    executable = _conductor_execution()
    executable.image_name = None
    executable.artifact = None

    with pytest.raises(ValueError, match='requires a verified image and entrypoint'):
        build_kv_conductor_workload(_instance(), RoleResources(), executable)


@pytest.mark.parametrize(
    ('saved_resources', 'expected_cpu', 'expected_memory'),
    [(RoleResources(cpu=2, memory=1 << 30), 2, 1 << 30), (None, 1, 512 << 20)],
)
def test_conductor_server_launches_with_saved_resources(
    monkeypatch, saved_resources, expected_cpu, expected_memory
):
    instance = _instance(
        state='starting', pd_revision_id=1, restart_count=0, cluster_id=2, model_id=3
    )
    executable = _conductor_execution()
    executable.resources = saved_resources
    clientset = Mock()
    clientset.model_instances.get.return_value = instance
    clientset.model_instances.get_pd_execution_config.return_value = SimpleNamespace(
        plan=SimpleNamespace(
            roles={KV_CONDUCTOR_ROLE: executable}, features=['kv_event_routing']
        )
    )
    deployer = Mock()
    executable.env = {'RUST_LOG': 'debug'}
    executable.artifact.image_name = 'example/conductor:0.1.0'
    executable.image_name = executable.artifact.image_name
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.transform_workload_plan',
        lambda config, workload, registry: workload,
    )
    factory = Mock(return_value=deployer)
    monkeypatch.setattr('gpustack.worker.motor_deployer.private_cpu_deployer', factory)

    config = SimpleNamespace(
        debug=False,
        system_default_container_registry='mirror.example.org',
        log_pod_release='gpustack',
    )
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.set_global_config', Mock()
    )
    KVConductorServer(clientset, instance, config, worker_id=1).start()

    workload = deployer.create.call_args.kwargs['workload']
    limits = workload.containers[0].resources
    assert (
        workload.containers[0].image
        == f'mirror.example.org/{executable.pull_reference}'
    )
    assert limits['cpu'] == expected_cpu
    assert limits['memory'] == expected_memory
    assert factory.call_args.args[0]['RUST_LOG'] == 'debug'
    assert workload.labels['gpustack.ai/log-release'] == 'gpustack'
    assert workload.labels['gpustack.ai/log-role'] == KV_CONDUCTOR_ROLE
    assert workload.labels['gpustack.ai/model-instance-id'] == str(instance.id)


@pytest.mark.parametrize('stale', [False, True])
def test_conductor_reports_only_a_current_launch_failure(monkeypatch, stale):
    instance = _instance(state='starting', pd_revision_id=1, restart_count=7)
    current = _instance(
        state='starting', pd_revision_id=1, restart_count=8 if stale else 7
    )
    clientset = Mock()
    clientset.model_instances.get.side_effect = [instance, current]
    clientset.model_instances.get_pd_execution_config.side_effect = RuntimeError(
        'private data'
    )
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.set_global_config', Mock()
    )

    with pytest.raises(RuntimeError, match='KV Conductor launch failed') as raised:
        KVConductorServer(
            clientset, instance, SimpleNamespace(debug=False), worker_id=1
        ).start()

    assert 'private data' not in str(raised.value)
    reporter = clientset.model_instances.report_workloads
    if stale:
        reporter.assert_not_called()
    else:
        assert reporter.call_args.kwargs['id'] == instance.id
        report = reporter.call_args.kwargs['report']
        assert report.restart_count == 7
        assert report.state == ModelInstanceStateEnum.ERROR
        assert report.state_message == str(raised.value)


@pytest.mark.parametrize(
    'fields',
    [
        {'gpu_indexes': [0]},
        {'spans_workers': True},
        {'worker_ip': '127.0.0.1'},
        {'port': None},
    ],
)
def test_conductor_rejects_accelerator_or_invalid_socket_placement(fields):
    with pytest.raises(ValueError, match='Conductor requires'):
        build_kv_conductor_workload(
            _instance(**fields), RoleResources(), _conductor_execution()
        )


def test_conductor_binding_fences_stale_or_ambiguous_instances():
    member = _instance()
    stale = _instance(group_id='revision-1-attempt-1')
    assert ready_kv_conductor([member, stale], member.group_id) is member
    assert ready_kv_conductor([member, stale], None) is None
    assert ready_kv_conductor([member, _instance(id=11)], member.group_id) is None
    member.draining_since = 'stopping'
    assert ready_kv_conductor([member], member.group_id) is None


def test_conductor_requires_a_distinct_single_rank_prefill_publisher():
    member = _instance(
        role='prefill', named_ports={'kv_events': SimpleNamespace(base=30101, count=1)}
    )
    assert motor_kv_event_port(member) == 30101
    member.named_ports['kv_events'].count = 2
    with pytest.raises(ValueError, match='Prefill event port'):
        motor_kv_event_port(member)


def test_conductor_health_checks_the_service_contract():
    def handle(req):
        assert str(req.url) == 'http://192.0.2.10:30100/health'
        return httpx.Response(200, content=b'OK')

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        assert kv_conductor_ready('192.0.2.10', 30100, http)
        assert not kv_conductor_ready('192.0.2.10', 0, http)


def test_conductor_does_not_get_queried_for_model_metadata(monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail('KV Conductor does not expose model metadata')

    monkeypatch.setattr('gpustack.worker.model_meta.requests.get', unexpected_request)
    assert get_meta_from_running_instance(_instance(), 'KV Conductor', None) == {}


def test_conductor_uses_only_its_native_metrics_inventory():
    instance = _instance(
        distributed_servers=None,
        model_id=1,
        named_ports={},
        ports=[30100],
        restart_count=0,
    )
    sources = model_instance_metrics_source_inventory(instance)
    assert len(sources) == 1
    assert sources[0].kind == 'kv_conductor'
    assert sources[0].metrics_port == 30100
    instance.role = 'prefill'
    assert model_instance_metrics_source_inventory(instance)[0].metrics_port == 30100


def _motor_spec(**prefill):
    return ModelSpecBase.model_validate(
        {
            'name': 'qwen',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'vLLM',
            'backend_version': '0.30.0',
            'disaggregation': {
                'mode': 'vllm-ascend-mooncake',
                'topology': 'pd',
                'features': ['kv_event_routing'],
            },
            'roles': [
                {'name': 'prefill', **prefill},
                {'name': 'decode'},
                {'name': 'router', 'backend': 'MindIE-Motor'},
            ],
        }
    )


def _resolved_motor_conductor(spec, platform='linux/arm64', catalog=None):
    engine = SimpleNamespace(
        backend='cann',
        backend_variant='910b',
        service_version='0.30.0',
        platform=platform,
        docker_image='example/runner:cann-vllm0.30.0',
        image_manifest_digest='sha256:' + 'b' * 64,
        dependencies={'mooncake-transfer-engine': '0.3.11.post1'},
    )
    return resolve_pd_deployment(
        spec,
        {'ascend'},
        {},
        {'vLLM': [engine]},
        role_catalog=catalog if catalog is not None else role_catalog(),
    )


def test_motor_conductor_is_generated_from_the_signed_recipe():
    spec = _motor_spec()
    result = _resolved_motor_conductor(spec)
    assert result.status == 'satisfied', result.reasons
    assert result.plan.router == 'MindIE-Motor'
    assert result.plan.roles[KV_CONDUCTOR_ROLE].entrypoint[-1] == 'motor.kv_conductor'
    resources = result.plan.roles[KV_CONDUCTOR_ROLE].resources
    assert resources.cpu == 1
    assert resources.memory == 512 << 20
    assert 'kv_events' in [port.name for port in result.plan.roles['prefill'].ports]
    assert '--kv-events-config' in result.plan.roles['prefill'].required_args

    data = spec.model_dump(mode='json')
    live = ModelPublic.model_validate(
        {
            **data,
            'id': 1,
            'created_at': '2026-11-01T00:00:00Z',
            'updated_at': '2026-11-01T00:00:00Z',
        }
    )
    effective = project_pd_execution_model(
        live, PDExecutionConfig(revision=1, spec=data, plan=result.plan)
    )
    roles = {role.name: role for role in effective.roles}
    assert set(roles) == {'prefill', 'decode', 'router', KV_CONDUCTOR_ROLE}
    assert roles[KV_CONDUCTOR_ROLE].replicas == 1
    assert roles[KV_CONDUCTOR_ROLE].resources.memory == 512 << 20
    assert (
        roles['prefill'].dependencies
        == roles['decode'].dependencies
        == [KV_CONDUCTOR_ROLE]
    )
    assert effective._frozen_pd_role_platforms[KV_CONDUCTOR_ROLE] == 'linux/arm64'
    assert [role.name for role in live.roles] == ['prefill', 'decode', 'router']


def test_motor_conductor_refuses_multi_rank_publishers():
    result = _resolved_motor_conductor(_motor_spec(backend_parameters=['--dp', '2']))
    assert result.status == 'mismatch'
    assert 'DP1' in result.reasons[0].message


def test_motor_conductor_requires_a_catalog_entry():
    catalog = role_catalog()
    for image in catalog.images:
        image.programs = [
            program for program in image.programs if program.name != 'KV Conductor'
        ]

    result = _resolved_motor_conductor(_motor_spec(), catalog=catalog)

    assert result.plan is None
    assert result.reasons[0].code == 'conductor_catalog_image_unavailable'


def test_explicit_conductor_keeps_its_worker_selector_and_frozen_resources():
    spec = _motor_spec()
    plan = _resolved_motor_conductor(spec).plan
    data = spec.model_dump(mode='json')
    data['roles'].append(
        {'name': KV_CONDUCTOR_ROLE, 'worker_selector': {'pool': 'cpu'}}
    )
    plan.roles[KV_CONDUCTOR_ROLE].resources = RoleResources(cpu=3, memory=2 << 30)
    live = ModelPublic.model_validate(
        {
            **data,
            'id': 1,
            'created_at': '2026-11-01T00:00:00Z',
            'updated_at': '2026-11-01T00:00:00Z',
        }
    )

    projected = project_pd_execution_model(
        live, PDExecutionConfig(revision=1, spec=data, plan=plan)
    )

    conductor = next(role for role in projected.roles if role.name == KV_CONDUCTOR_ROLE)
    assert conductor.worker_selector == {'pool': 'cpu'}
    assert conductor.resources == RoleResources(cpu=3, memory=2 << 30)
    assert projected._configured_kv_conductor
    assert len(projected.roles) == 4


def test_ascend_runner_respects_the_detected_cann_variant(monkeypatch):
    from gpustack.server.pd import mode_resolver as pd_mode_resolver

    worker = SimpleNamespace(
        status=SimpleNamespace(
            kernel=SimpleNamespace(architecture='aarch64'),
            gpu_devices=[
                SimpleNamespace(
                    vendor='ascend',
                    type='cann',
                    arch_family='Ascend910B2',
                    runtime_version=None,
                )
            ],
        )
    )
    matched = []

    def merged(_overrides, **filters):
        matched.append(filters)
        return []

    monkeypatch.setattr(pd_mode_resolver, 'merged_runners', merged)
    pd_mode_resolver._worker_runners([worker], 'ascend', {'vLLM'}, [])
    assert matched == [
        {
            'service': 'vllm',
            'backend': 'cann',
            'backend_variant': '910b',
            'platform': 'linux/arm64',
        }
    ]


def test_conductor_workload_renders_explicit_bind_placeholders_without_prepending_host_port():
    executable = _conductor_execution()
    executable.entrypoint = [
        'my-conductor',
        '--listen',
        '{{worker_ip}}:{{port}}',
        '--verbose',
    ]
    executable.backend_parameters = ['--custom-limit', '12']
    executable.env = {'BIND_ADDR': '{{worker_ip}}:{{port}}'}

    workload = build_kv_conductor_workload(_instance(), RoleResources(), executable)
    launch = workload.containers[0].execution
    assert launch.command == [
        'my-conductor',
        '--listen',
        '192.0.2.10:30100',
        '--verbose',
    ]
    assert launch.args == ['--custom-limit', '12']
    env = {item.name: item.value for item in workload.containers[0].envs}
    assert env['BIND_ADDR'] == '192.0.2.10:30100'
    assert env['ASCEND_VISIBLE_DEVICES'] == 'void'


def test_custom_mode_mindie_motor_projects_and_launches_kv_conductor(monkeypatch):
    spec = ModelSpecBase.model_validate(
        {
            'name': 'qwen-custom',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'vLLM',
            'image_name': 'example/vllm-engine:dev',
            'disaggregation': {'mode': 'custom', 'topology': 'pd'},
            'roles': [
                {'name': 'prefill'},
                {'name': 'decode'},
                {
                    'name': 'router',
                    'backend': 'MindIE-Motor',
                    'image_name': 'example/custom-motor:dev',
                },
                {
                    'name': 'kv-conductor',
                    'run_command': 'my-conductor --listen {{worker_ip}}:{{port}}',
                    'backend_parameters': ['--custom-flag', '7'],
                    'resources': {'cpu': 2, 'memory': 1 << 30},
                },
            ],
        }
    )
    result = resolve_pd_deployment(spec, {'ascend'}, {}, {})
    assert result.status == 'satisfied', result.reasons

    data = spec.model_dump(mode='json')
    live = ModelPublic.model_validate(
        {
            **data,
            'id': 1,
            'created_at': '2026-11-01T00:00:00Z',
            'updated_at': '2026-11-01T00:00:00Z',
        }
    )
    projected = project_pd_execution_model(
        live, PDExecutionConfig(revision=1, spec=data, plan=result.plan)
    )
    roles = {role.name: role for role in projected.roles}
    assert KV_CONDUCTOR_ROLE in roles
    assert roles['prefill'].dependencies == [KV_CONDUCTOR_ROLE]
    assert roles['decode'].dependencies == [KV_CONDUCTOR_ROLE]
    assert projected._frozen_pd_entrypoints[KV_CONDUCTOR_ROLE] == [
        'my-conductor',
        '--listen',
        '{{worker_ip}}:{{port}}',
    ]

    # KVConductorServer accepts custom mode with MindIE-Motor router
    instance = _instance(
        state='starting', pd_revision_id=1, restart_count=0, cluster_id=2, model_id=3
    )
    clientset = Mock()
    clientset.model_instances.get.return_value = instance
    clientset.model_instances.get_pd_execution_config.return_value = SimpleNamespace(
        plan=result.plan
    )
    deployer = Mock()
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.transform_workload_plan',
        lambda config, workload, registry: workload,
    )
    monkeypatch.setattr(
        'gpustack.worker.motor_deployer.private_cpu_deployer',
        Mock(return_value=deployer),
    )
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.set_global_config', Mock()
    )
    KVConductorServer(
        clientset,
        instance,
        SimpleNamespace(
            debug=False, system_default_container_registry=None, log_pod_release=None
        ),
        worker_id=1,
    ).start()
    launch = deployer.create.call_args.kwargs['workload'].containers[0].execution
    assert launch.command == ['my-conductor', '--listen', '192.0.2.10:30100']
    assert launch.args == ['--custom-flag', '7']

    # Non-MindIE-Motor router in custom mode is rejected during projection
    bad_plan = result.plan.model_copy(deep=True)
    bad_plan.roles['router'].backend = 'Custom'
    with pytest.raises(ValueError, match='Motor KV Events plan'):
        project_pd_execution_model(
            live, PDExecutionConfig(revision=1, spec=data, plan=bad_plan)
        )


@pytest.mark.parametrize(
    ('registry', 'namespace', 'fallback', 'expected'),
    [
        (
            None,
            None,
            'quay.io',
            f'quay.io/{MOTOR_IMAGE}',
        ),
        (
            'registry.internal:5000',
            None,
            'quay.io',
            f'registry.internal:5000/{MOTOR_IMAGE}',
        ),
        (
            'registry.internal:5000',
            'corp-mirror',
            'quay.io',
            f'registry.internal:5000/corp-mirror/{MOTOR_IMAGE.removeprefix("gpustack/")}',
        ),
        (
            None,
            'corp-mirror',
            'quay.io',
            f'quay.io/corp-mirror/{MOTOR_IMAGE.removeprefix("gpustack/")}',
        ),
    ],
)
def test_conductor_server_applies_registry_and_namespace_overrides_to_mirrored_motor_image(
    monkeypatch, registry, namespace, fallback, expected
):
    instance = _instance(
        state='starting', pd_revision_id=1, restart_count=0, cluster_id=2, model_id=3
    )
    executable = _conductor_execution()
    assert executable.image_name == MOTOR_IMAGE
    assert executable.pull_reference == MOTOR_IMAGE
    clientset = Mock()
    clientset.model_instances.get.return_value = instance
    clientset.model_instances.get_pd_execution_config.return_value = SimpleNamespace(
        plan=SimpleNamespace(
            roles={KV_CONDUCTOR_ROLE: executable}, features=['kv_event_routing']
        )
    )
    deployer = Mock()
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.transform_workload_plan',
        lambda config, workload, reg: workload,
    )
    monkeypatch.setattr(
        'gpustack.worker.motor_deployer.private_cpu_deployer',
        Mock(return_value=deployer),
    )
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.set_global_config', Mock()
    )
    config = SimpleNamespace(
        debug=False,
        system_default_container_registry=registry,
        container_namespace=namespace,
        log_pod_release=None,
    )

    KVConductorServer(
        clientset, instance, config, worker_id=1, fallback_registry=fallback
    ).start()

    workload = deployer.create.call_args.kwargs['workload']
    assert workload.containers[0].image == expected
    assert '@sha256:' not in workload.containers[0].image


def test_conductor_launch_failure_logs_report_error_details(monkeypatch, caplog):
    instance = _instance(
        state='starting', pd_revision_id=1, restart_count=0, cluster_id=2, model_id=3
    )
    clientset = Mock()
    clientset.model_instances.get.return_value = instance
    clientset.model_instances.get_pd_execution_config.side_effect = RuntimeError(
        'image pull failed'
    )
    clientset.model_instances.report_workloads.side_effect = ConnectionError(
        'server unreachable'
    )
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.set_global_config', Mock()
    )
    config = SimpleNamespace(
        debug=False,
        system_default_container_registry=None,
        container_namespace=None,
        log_pod_release=None,
    )

    with caplog.at_level('WARNING'):
        with pytest.raises(RuntimeError, match='KV Conductor launch failed'):
            KVConductorServer(clientset, instance, config, worker_id=1).start()

    assert 'Failed to report KV Conductor launch failure' in caplog.text
    assert 'server unreachable' in caplog.text


@pytest.mark.parametrize(
    'params',
    [
        ['-host', '0.0.0.0'],
        ['-host=0.0.0.0'],
        ['--host', '0.0.0.0'],
        ['--host=0.0.0.0'],
        ['--port', '9000'],
        ['-p', '9000'],
        ['-p9000'],
    ],
)
def test_conductor_rejects_host_and_port_override_flags(params):
    executable = _conductor_execution()
    executable.backend_parameters = params
    with pytest.raises(ValueError, match='address and port are assigned by GPUStack'):
        build_kv_conductor_workload(_instance(), RoleResources(), executable)


@pytest.mark.parametrize('reason', ['deleted', 'stale', 'error_state'])
def test_conductor_exits_before_watch_when_instance_missing_or_inactive(
    monkeypatch, reason
):
    from gpustack.api.exceptions import NotFoundException

    instance = _instance(state='scheduled', pd_revision_id=1, restart_count=0)
    clientset = Mock()
    if reason == 'deleted':
        clientset.model_instances.get.side_effect = NotFoundException('gone')
    elif reason == 'stale':
        clientset.model_instances.get.return_value = _instance(
            state='starting', pd_revision_id=1, restart_count=1
        )
    else:
        clientset.model_instances.get.return_value = _instance(
            state='error', pd_revision_id=1, restart_count=0
        )
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.set_global_config', Mock()
    )

    KVConductorServer(
        clientset, instance, SimpleNamespace(debug=False), worker_id=1
    ).start()

    clientset.model_instances.watch.assert_not_called()
    clientset.model_instances.get_pd_execution_config.assert_not_called()


def test_conductor_watches_until_starting_when_initially_initializing(monkeypatch):
    initializing = _instance(
        state='initializing',
        pd_revision_id=1,
        restart_count=0,
        cluster_id=2,
        model_id=3,
    )
    starting = _instance(
        state='starting', pd_revision_id=1, restart_count=0, cluster_id=2, model_id=3
    )
    executable = _conductor_execution()
    clientset = Mock()
    clientset.model_instances.get.side_effect = [initializing, starting, starting]

    def watch(*, stop_condition, params, on_activity):
        assert params == {"id": initializing.id}
        on_activity()
        return stop_condition(
            Event(
                type=EventType.UPDATED,
                data={
                    **vars(starting),
                    'model_name': 'pd',
                    'source': 'local_path',
                    'local_path': '/models/pd',
                    'created_at': '2026-01-01T00:00:00',
                    'updated_at': '2026-01-01T00:00:00',
                },
            )
        )

    clientset.model_instances.watch.side_effect = watch
    clientset.model_instances.get_pd_execution_config.return_value = SimpleNamespace(
        plan=SimpleNamespace(
            roles={KV_CONDUCTOR_ROLE: executable}, features=['kv_event_routing']
        )
    )
    deployer = Mock()
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.transform_workload_plan',
        lambda config, workload, registry: workload,
    )
    monkeypatch.setattr(
        'gpustack.worker.motor_deployer.private_cpu_deployer',
        Mock(return_value=deployer),
    )
    monkeypatch.setattr(
        'gpustack.worker.backends.kv_conductor.set_global_config', Mock()
    )
    config = SimpleNamespace(
        debug=False,
        system_default_container_registry=None,
        log_pod_release=None,
    )

    KVConductorServer(clientset, initializing, config, worker_id=1).start()

    clientset.model_instances.watch.assert_called_once()
    deployer.create.assert_called_once()
