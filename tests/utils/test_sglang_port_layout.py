import json
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest

from gpustack.schemas.models import (
    DisaggregationSpec,
    DistributedServers,
    ModelInstanceSubordinateWorker,
    ModelPublic,
    PortBand,
)
from gpustack.utils.command import find_parameter
from gpustack.utils.sglang_port_layout import (
    sglang_port_layout,
    sglang_port_layout_for_instance,
)
from tests.utils.model import new_model, new_model_instance


def _model(*, attention=True, rust=False, pd=False):
    return new_model(
        1,
        'sg',
        huggingface_repo_id='org/model',
        backend='SGLang',
        backend_version='0.5.22',
        backend_parameters=['--tp=2', '--dp=2']
        + (['--enable-dp-attention'] if attention else []),
        env={'SGLANG_RUST_SERVER': '1'} if rust else {},
        disaggregation=DisaggregationSpec(mode='sglang-mooncake') if pd else None,
    )


def _instance(*, managed=False, cross=False, role=None):
    mi = new_model_instance(1, 'sg', 1, worker_id=1, gpu_indexes=[0])
    mi.worker_ip, mi.role = '10.0.0.1', role
    mi.port, mi.ports = 40000, [40000, 40010]
    mi.named_ports = {'_sglang_connecting': PortBand(base=40010, count=14)}
    mi.distributed_servers = DistributedServers(
        workloads=[] if managed else None,
        subordinate_workers=(
            [
                ModelInstanceSubordinateWorker(
                    worker_id=2, worker_ip='10.0.0.2', gpu_indexes=[0]
                )
            ]
            if cross
            else []
        ),
    )
    if managed:
        mi.named_ports.update(
            {
                '_sglang_engine_api': PortBand(base=40000),
                '_sglang_smg_api': PortBand(base=40050),
                '_sglang_smg_metrics': PortBand(base=40051),
            }
        )
        mi.ports.extend([40050, 40051])
    return mi


@pytest.mark.parametrize('cross', [False, True])
@pytest.mark.parametrize('rust', [False, True])
def test_layout_returns_only_native_component_and_engine_requests(cross, rust):
    allocation = [1, 1] if cross else [2]
    for role in (None, 'encoder', 'prefill', 'decode'):
        model = _model(rust=rust, pd=role is not None)
        layout = sglang_port_layout(model, role, allocation)
        assert layout.engine_version == '0.5.22'
        assert layout.internal_count == 14
        assert layout.nccl_offset == (9 if rust else 7)
        requests = layout.port_requests()
        assert ('_sglang_connecting', 14, None) in requests
        assert not {'bootstrap', 'prometheus'} & {name for name, _, _ in requests}
        assert sum(count for _, count, _ in requests) == (17 if role is None else 15)
        with pytest.raises(FrozenInstanceError):
            layout.engine_version = 'other'


def test_router_does_not_inherit_engine_port_rules():
    layout = sglang_port_layout(_model(pd=True), 'router', [0])
    assert layout.internal_count == 0
    assert layout.runtime_ports == ()
    assert layout.port_requests() == [('_api', 1, None)]


@pytest.mark.parametrize(
    'version, count, offset', [('0.5.23', 14, 7), ('1.0.0', 16, 15), (None, 16, 15)]
)
def test_rust_server_on_reserves_scheduler_inputs_before_nccl(version, count, offset):
    model = _model()
    model.backend_version = version
    model.backend_parameters = ['--tp=8', '--attn-dp-size=8']
    model.env = {'SGLANG_RUST_SERVER': 'on'}
    layout = sglang_port_layout(model, None, [8])
    assert layout.internal_count == count
    assert layout.nccl_offset == offset


def test_native_layout_does_not_accept_connector_declarations():
    layout = sglang_port_layout(_model(pd=True), 'prefill', [1, 1])
    with pytest.raises(TypeError):
        layout.port_requests([('bootstrap', 1)])


def test_router_does_not_emit_engine_initialization_for_inherited_topology():
    model, mi = _model(pd=True), _instance(role='router', cross=True)
    mi.named_ports = {'prometheus': PortBand(base=40001)}
    binding = sglang_port_layout_for_instance(model, mi).bind(mi, '10.0.0.1')
    assert binding.arguments == ()
    assert binding.runtime_ports == ()


@pytest.mark.parametrize('rust', [False, True])
def test_fixed_and_runtime_ports_are_distinct(rust):
    layout = sglang_port_layout(_model(pd=True, rust=rust), 'prefill', [1, 1])
    fixed = dict(layout.internal_offsets)
    assert fixed['rendezvous'] == 0
    assert fixed['tokenizer'] == 1
    assert fixed['rpc'] == 3
    runtime = {port.name: (port.owner, port.scope) for port in layout.runtime_ports}
    assert runtime['pd_kv_rank'] == ('sglang', 'transfer_rank')
    if rust:
        assert fixed['scheduler_input_0'] == 7
        assert fixed['scheduler_input_1'] == 8
        assert fixed['nccl'] == 9
        assert 'dp_scheduler_input' not in runtime
    else:
        assert fixed['controller_handshake'] == 13
        assert fixed['nccl'] == 7
        assert runtime['dp_scheduler_input'] == ('sglang', 'routing_rank')


@pytest.mark.parametrize('managed', [False, True])
@pytest.mark.parametrize('leader', [False, True])
def test_resolved_bindings_preserve_primary_address_and_declare_engine_ports(
    managed, leader
):
    model = _model(pd=not managed)
    mi = _instance(managed=managed, cross=True, role=None if managed else 'prefill')
    mi.named_ports['bootstrap'] = PortBand(base=40030)
    mi.ports.append(40030)
    layout = sglang_port_layout_for_instance(model, mi)
    bindings = layout.bind(mi, '10.0.0.1' if leader else '10.0.0.2', is_leader=leader)
    assert (
        find_parameter(list(bindings.arguments), ['dist-init-addr']) == '10.0.0.1:40010'
    )
    assert find_parameter(list(bindings.arguments), ['node-rank']) == (
        '0' if leader else '1'
    )
    assert set(range(40010, 40024)) <= set(bindings.declared_ports)
    if managed:
        assert not {40030, 40050, 40051} & set(bindings.declared_ports)
        assert (40000 in bindings.declared_ports) is leader
    else:
        assert {40000, 40030} <= set(bindings.declared_ports)


@pytest.mark.parametrize(
    'parameters,valid',
    [
        (['--nccl-init-addr=49999'], False),
        (['--nnodes=2'], False),
        (['--node-rank=1'], False),
        (['--dist-init-addr=49999', '--nccl-init-addr=127.0.0.1:40010'], True),
        (['--nccl-init-addr=127.0.0.1:40010', '--dist-init-addr=49999'], False),
        (['--nnodes=1', '--node-rank=0', '--nccl-port=40017'], True),
    ],
)
def test_resolved_binding_validates_defaults_and_last_alias(parameters, valid):
    model, mi = _model(pd=True), _instance(role='prefill')
    binding = sglang_port_layout_for_instance(model, mi).bind(mi, '10.0.0.1')
    if valid:
        binding.validate_parameters(parameters)
    else:
        with pytest.raises(ValueError, match='reserved allocation'):
            binding.validate_parameters(parameters)


def test_legacy_single_node_native_selection_is_explicit():
    model, mi = _model(), _instance()
    mi.named_ports = None
    layout = sglang_port_layout_for_instance(model, mi)
    binding = layout.bind(mi, '10.0.0.1')
    assert binding.arguments == ()
    assert not binding.enforce_parameters
    assert 'native_dpa_tcp' in {port.name for port in binding.runtime_ports}


def test_missing_published_pd_band_is_rejected():
    model, mi = _model(pd=True), _instance(role='prefill', cross=True)
    mi.named_ports = {'bootstrap': PortBand(base=40001)}
    with pytest.raises(ValueError, match='restart the model deployment'):
        sglang_port_layout_for_instance(model, mi).bind(mi, '10.0.0.1')


@pytest.mark.parametrize('native', [False, True])
def test_auto_cache_routing_consumes_only_the_selected_router_bands(native):
    model, mi = _model(), _instance(managed=True)
    model.backend_version = None
    model.backend_parameters = ['--tp=2', '--attn-dp-size=2', '--policy=cache_aware']
    mi.named_ports['_sglang_kv_events'] = PortBand(base=40031, count=2)
    mi.ports.append(40031)
    budget = sglang_port_layout(model, None, [2]).port_requests()
    assert sum(count for _, count, _ in budget) == 19
    layout = sglang_port_layout_for_instance(model, mi, native_router=native)
    requests = {name for name, _, _ in layout.port_requests()}
    assert ('_sglang_smg_metrics' in requests) is not native
    assert ('_sglang_kv_events' in requests) is native
    before = mi.model_dump()
    layout.validate_runtime_port_demand(mi, model.backend_parameters)
    declared = layout.bind(mi, mi.worker_ip).declared_ports
    assert set(declared) == {40000, *range(40010, 40024)} | (
        {40031, 40032} if native else set()
    )
    args = layout.publisher_arguments(mi)
    if native:
        assert len(args) == 2 and args[0] == '--kv-events-config'
        assert json.loads(args[1]) == {
            'publisher': 'zmq',
            'endpoint': 'tcp://127.0.0.1:40031',
            'bind': True,
            'topic': '',
        }
    else:
        assert args == []
    assert mi.model_dump() == before


@pytest.mark.parametrize('name', ['_sglang_kv_events', '_sglang_load'])
def test_router_recovery_checks_bands_without_reselecting_the_runner(monkeypatch, name):
    def unexpected(*args, **kwargs):
        pytest.fail('The registered Engine already selected its Router')

    monkeypatch.setattr(
        'gpustack.utils.model_instance_workers.list_runners', unexpected
    )
    now = datetime.now(timezone.utc)
    model = ModelPublic.model_validate(
        {
            **_model().model_dump(),
            'backend_version': None,
            'image_name': 'gpustack/runner:cuda13.0-sglang1.0.0',
            'backend_parameters': ['--dp=2', '--dp-rank-policy=least_tokens'],
            'created_at': now,
            'updated_at': now,
        }
    )
    mi = _instance(managed=True)
    mi.named_ports['_sglang_kv_events'] = PortBand(base=40030, count=2)
    mi.named_ports['_sglang_load'] = PortBand(base=40040, count=2)
    mi.ports.extend([40030, 40040])
    layout = sglang_port_layout_for_instance(model, mi, native_router=True)
    assert set(layout.validate_publisher_bands(mi)) == {
        '_sglang_kv_events',
        '_sglang_load',
    }
    mi.ports.remove(mi.named_ports[name].base)
    with pytest.raises(ValueError, match=name):
        layout.validate_publisher_bands(mi)
    mi.ports.append(mi.named_ports[name].base)
    mi.named_ports[name].count -= 1
    with pytest.raises(ValueError, match=name):
        layout.validate_publisher_bands(mi)


@pytest.mark.parametrize(
    'kv,load,argv,cross,error',
    [
        (None, 40040, ['--dp=2'], False, '_sglang_kv_events'),
        (40030, None, ['--dp=2'], False, '_sglang_load'),
        (40030, 40040, ['--dp=4'], False, '4'),
        (40030, 40040, ['--dp=2', '--nnodes=2'], False, 'one worker'),
        (40030, 40040, ['--attn-dp-size=2', '--pp-size=2'], True, 'one worker'),
        (40030, 65535, ['--dp=2'], False, 'port band'),
        (40030, 40031, ['--dp=2'], False, 'overlap'),
        (40030, 40049, ['--dp=2'], False, 'overlap'),
        (40023, 40040, ['--dp=2'], False, 'overlap'),
    ],
)
def test_native_publishers_recheck_final_command_and_bands(
    kv, load, argv, cross, error
):
    model, mi = _model(), _instance(managed=True, cross=cross)
    model.backend_version = '1.0.0'
    model.backend_parameters = ['--dp=2', '--dp-rank-policy=least_tokens']
    for name, base in (('_sglang_kv_events', kv), ('_sglang_load', load)):
        if base is not None:
            mi.named_ports[name] = PortBand(base=base, count=2)
            mi.ports.append(base)
    layout = sglang_port_layout_for_instance(model, mi)
    with pytest.raises(ValueError, match=error):
        layout.validate_runtime_port_demand(mi, argv)


@pytest.mark.parametrize('leader', [False, True])
def test_multinode_bind_handles_missing_subordinate_metadata(leader):
    layout = sglang_port_layout(_model(pd=True), 'prefill', [1, 1])
    mi = _instance(role='prefill')
    mi.distributed_servers = None
    if leader:
        binding = layout.bind(mi, mi.worker_ip)
        assert find_parameter(binding.arguments, ['node-rank']) == '0'
    else:
        with pytest.raises(ValueError, match='is not a SGLang subordinate'):
            layout.bind(mi, '10.0.0.2', is_leader=False)


def test_legacy_non_dpa_multinode_uses_the_connecting_tail():
    model, mi = _model(attention=False, pd=True), _instance(role='prefill', cross=True)
    mi.named_ports = {'bootstrap': PortBand(base=40001)}
    mi.ports = [40000, 40001, 40010]
    binding = sglang_port_layout_for_instance(model, mi).bind(mi, '10.0.0.1')
    assert (
        find_parameter(list(binding.arguments), ['dist-init-addr']) == '10.0.0.1:40010'
    )


def test_external_rendezvous_override_is_recorded_as_external_ownership():
    model = _model(pd=True)
    model.env = {'SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE': 'env://'}
    layout = sglang_port_layout(model, 'prefill', [1, 1])
    assert layout.rendezvous_override == 'env://'
    assert any(
        port.name == 'rendezvous' and port.owner == 'external'
        for port in layout.runtime_ports
    )


@pytest.mark.parametrize(
    'worker_ip,host,valid',
    [
        ('10.0.0.1', '0.0.0.0', True),
        ('10.0.0.1', '::', False),
        ('fd00::1', '::', True),
        ('fd00::1', '0.0.0.0', False),
        ('10.0.0.1', '10.0.0.2', False),
    ],
)
def test_api_wildcard_host_matches_worker_address_family(worker_ip, host, valid):
    model, mi = _model(pd=True), _instance(role='prefill')
    mi.worker_ip = worker_ip
    bindings = sglang_port_layout_for_instance(model, mi).bind(mi, worker_ip)
    parameters = [f'--host={host}', f'--port={mi.port}']
    if valid:
        bindings.validate_parameters(parameters)
        with pytest.raises(ValueError, match='--port conflicts'):
            bindings.validate_parameters([f'--host={host}', '--port=49999'])
    else:
        with pytest.raises(ValueError, match='--host conflicts'):
            bindings.validate_parameters(parameters)


@pytest.mark.parametrize('rust,count,required', [(False, 14, 14), (True, 24, 24)])
def test_rendered_dpa_checks_native_port_capacity_without_mutating_allocation(
    rust, count, required
):
    model, mi = _model(attention=False, pd=True, rust=rust), _instance(
        role='prefill', cross=True
    )
    layout = sglang_port_layout_for_instance(model, mi)
    argv = ['--dp=16', '--enable-dp-attention']
    band = mi.named_ports['_sglang_connecting']
    band.count = count
    before = mi.model_dump()
    layout.validate_runtime_port_demand(mi, argv)
    assert mi.model_dump() == before
    band.count -= 1
    before = mi.model_dump()
    with pytest.raises(ValueError, match=f'{required} ports.*backend_parameters'):
        layout.validate_runtime_port_demand(mi, argv)
    assert mi.model_dump() == before


def test_rendered_dpa_preserves_native_single_node_port_selection():
    model, mi = _model(attention=False), _instance()
    mi.named_ports = None
    sglang_port_layout_for_instance(model, mi).validate_runtime_port_demand(
        mi, ['--dp=2', '--enable-dp-attention']
    )


@pytest.mark.parametrize(
    'argv', [['--attn-dp-size=2'], ['--dp=2', '--enable-dp-attention']]
)
def test_pd_requires_reserved_band_when_only_rendered_args_enable_dpa(argv):
    model, mi = _model(attention=False, pd=True), _instance(role='prefill')
    mi.named_ports = None
    layout = sglang_port_layout_for_instance(model, mi)
    assert not layout.attention
    layout.validate_runtime_port_demand(mi, ['--tp=2'])
    with pytest.raises(ValueError, match='14 ports'):
        layout.validate_runtime_port_demand(mi, argv)


@pytest.mark.parametrize('count', [None, 1, 13, 14])
@pytest.mark.parametrize(
    'cp_options',
    [
        ['--attn-cp-size=4', '--enable-nsa-prefill-context-parallel'],
        [
            '--dp-size=2',
            '--enable-dsa-prefill-context-parallel',
            '--dsa-prefill-cp-mode=in-seq-split',
        ],
        ['--dp-size=2', '--enable-prefill-context-parallel'],
        ['--dp-size=2', '--enable-prefill-cp', '--cp-strategy=zigzag'],
    ],
)
def test_cp_runtime_requires_complete_internal_reservation(count, cp_options):
    model, mi = _model(), _instance()
    model.backend_parameters = ['--tp-size=4'] + cp_options
    mi.named_ports = (
        {'_sglang_connecting': PortBand(base=40010, count=count)}
        if count is not None
        else None
    )
    layout = sglang_port_layout_for_instance(model, mi)
    before = mi.model_dump()
    if count == 14:
        layout.validate_runtime_port_demand(mi, model.backend_parameters)
    else:
        with pytest.raises(ValueError, match='14 ports.*restart the model deployment'):
            layout.validate_runtime_port_demand(mi, model.backend_parameters)
    assert mi.model_dump() == before


def test_attention_cp_size_alone_keeps_native_port_selection():
    model, mi = _model(), _instance()
    model.backend_parameters = ['--tp-size=4', '--attn-cp-size=4']
    mi.named_ports = None
    layout = sglang_port_layout_for_instance(model, mi)
    assert not layout.attention and layout.internal_count == 0
    assert layout.bind(mi, mi.worker_ip).arguments == ()


@pytest.mark.parametrize(
    'flag',
    [
        '--enable-dsa-prefill-context-parallel',
        '--enable-prefill-context-parallel',
        '--enable-prefill-cp',
    ],
)
@pytest.mark.parametrize(
    'dp', [None, '--dp-size=1', '--dp=1', '--data-parallel-size=1']
)
def test_generic_cp_without_attention_dp_keeps_native_ports(flag, dp):
    model, mi = _model(attention=False, pd=True), _instance(role='prefill')
    model.backend_parameters = ['--tp-size=4', flag] + ([dp] if dp else [])
    mi.named_ports = None
    layout = sglang_port_layout_for_instance(model, mi)
    assert not layout.attention and layout.internal_count == 0
    layout.validate_runtime_port_demand(mi, model.backend_parameters)


@pytest.mark.parametrize(
    'flag',
    [
        '--enable-dsa-prefill-context-parallel',
        '--enable-prefill-context-parallel',
        '--enable-prefill-cp',
    ],
)
@pytest.mark.parametrize('is_mla', [False, True, None])
def test_generic_cp_launch_checks_model_metadata(flag, is_mla):
    model, mi = _model(attention=False, pd=True), _instance(role='prefill')
    model.backend_parameters = ['--tp-size=4', '--dp-size=2', flag]
    mi.named_ports = None
    # Admission has no model config and budgets for possible implicit DPA.
    assert sglang_port_layout_for_instance(model, mi).internal_count == 14
    layout = sglang_port_layout_for_instance(model, mi, is_mla=is_mla)
    if is_mla is False:
        layout.validate_runtime_port_demand(mi, model.backend_parameters)
    else:
        with pytest.raises(ValueError, match='14 ports.*restart the model deployment'):
            layout.validate_runtime_port_demand(mi, model.backend_parameters)


def test_multinode_ipv6_dist_init_addr_brackets_host():
    model, mi = _model(attention=True, pd=True), _instance(role='prefill', cross=True)
    mi.worker_ip = 'fd00::1'
    arguments = sglang_port_layout_for_instance(model, mi).bind(mi, 'fd00::1').arguments
    assert arguments[:2] == ('--dist-init-addr', '[fd00::1]:40010')
