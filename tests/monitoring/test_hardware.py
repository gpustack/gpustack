from types import SimpleNamespace
from unittest.mock import AsyncMock
import asyncio
import json
import re
from datetime import datetime, timezone

import pytest

from gpustack.api.exceptions import InvalidException
from gpustack.api.tenant import TenantContext
from gpustack.schemas.models import Model, ModelInstance, ModelInstanceStateEnum
from gpustack.schemas.models import DistributedServers, ModelInstanceSubordinateWorker
from gpustack.schemas.models import DPRankPlacement, ModelInstanceWorkload
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.workers import (
    GPUCoreInfo,
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStatus,
)


def _device(index=8, uuid='GPU-private', chip=2):
    return GPUDeviceStatus(
        index=index,
        uuid=uuid,
        device_chip_index=chip,
        name='GPU',
        core=GPUCoreInfo(utilization_rate=35),
        memory=MemoryInfo(total=1000, used=400),
        power_used=90,
        temperature=50,
    )


def _worker(owner=17, devices=None):
    return Worker(
        id=7,
        name='visible-worker',
        cluster_id=1,
        worker_uuid='server-worker',
        owner_principal_id=owner,
        status=WorkerStatus(
            gpu_devices=devices if devices is not None else [_device()]
        ),
    )


def _instance(id=11, gpu_indexes=None):
    return ModelInstance(
        id=id,
        name=f'mi-{id}',
        model_id=5,
        owner_principal_id=17,
        worker_id=7,
        ports=[8000],
        gpu_indexes=gpu_indexes if gpu_indexes is not None else [8],
    )


def _context(admin=False):
    return TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER, id=1),
        is_platform_admin=admin,
        current_principal_id=None if admin else 17,
        org_role=OrgRole.OWNER,
        accessible_cluster_ids={1},
    )


def _environment(monkeypatch, workers, *, query=None):
    from gpustack.monitoring import hardware

    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: workers))
    )
    calls = []

    async def fake_range(client, url, expr, start, end, step):
        calls.append(expr)
        if query:
            return query(expr, start, end)
        if 'identity_info' in expr:
            return [
                {
                    'metric': {
                        'worker_id': str(worker.id),
                        'worker_uuid': worker.worker_uuid,
                        'owner_principal_id': str(worker.owner_principal_id or ''),
                        'gpu_uuid': device.uuid,
                        'gpu_chip_index': str(device.device_chip_index),
                        'gpu_index': str(device.index),
                    },
                    'values': [[end, '1']],
                }
                for worker in workers
                for device in worker.status.gpu_devices
            ]
        labels = {
            key: json.loads(value)
            for key, value in re.findall(r'(\w+)=("(?:[^"\\]|\\.)*")', expr)
        }
        return [{'metric': labels, 'values': [[start, '0'], [end, '35']]}]

    async def fake_instant(client, url, expr, at):
        rows = await fake_range(client, url, expr, at, at, 1)
        return [dict(metric=r['metric'], value=r['values'][-1]) for r in rows]

    monkeypatch.setattr(
        hardware.prometheus_query, 'prometheus_url', lambda: 'http://prom'
    )
    monkeypatch.setattr(hardware.prometheus_query, 'query_range', fake_range)
    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', fake_instant)
    return hardware, session, calls


async def _collect(hardware, session, instances=None, ctx=None, **kwargs):
    return await hardware.collect_model_resource_metrics(
        Model(id=5, name='model', owner_principal_id=17),
        instances or [_instance()],
        ctx or _context(),
        session,
        window_seconds=600,
        client=object(),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_sparse_placement_uses_stable_owner_qualified_identity(monkeypatch):
    hardware, session, calls = _environment(monkeypatch, [_worker()])
    result = await _collect(hardware, session)
    assert result.available
    assert result.allocated_gpu_count == result.allocated_worker_count == 1
    assert result.devices[0].index == 8
    assert result.devices[0].chip_index == 2
    assert result.devices[0].current['gpu_memory_used'] == 400
    assert result.devices[0].history_available
    assert 'GPU-private' not in result.model_dump_json()
    assert all('owner_principal_id="17"' in expr for expr in calls)
    assert all('worker_uuid="server-worker"' in expr for expr in calls)
    assert not any('worker_node_' in expr or 'gpu_index=' in expr for expr in calls)
    gpu = result.metrics['gpu_utilization']
    assert gpu.unit == 'percent'
    assert gpu.series[0].dimensions.device_id == result.selected_device_id
    assert gpu.series[0].points[0][1] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('all_devices', [False, True])
async def test_custom_hardware_interval_keeps_every_device_on_the_same_bounds(
    monkeypatch, all_devices
):
    bounds = []

    def query(expr, start, end):
        bounds.append((start, end))
        labels = {
            key: json.loads(value)
            for key, value in re.findall(r'(\w+)=("(?:[^"\\]|\\.)*")', expr)
        }
        if 'identity_info' in expr:
            labels.update(gpu_uuid='GPU-private', gpu_chip_index='2', gpu_index='8')
        return [{'metric': labels, 'values': [[start, '1'], [end, '1']]}]

    hardware, session, _ = _environment(monkeypatch, [_worker()], query=query)
    monkeypatch.setattr(hardware.time, 'time', lambda: 5000)
    result = await _collect(
        hardware, session, start=1000, end=2000, all_devices=all_devices
    )
    assert (result.start, result.end) == (1000, 2000)
    assert all(pair in ((1000, 2000), (2000, 2000)) for pair in bounds)
    assert any(pair == (1000, 2000) for pair in bounds)
    assert result.metrics['gpu_utilization'].series[0].points == [(1000, 1), (2000, 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize('all_devices', [False, True])
async def test_model_access_and_cluster_grant_do_not_grant_worker_metrics(
    monkeypatch, all_devices
):
    hardware, session, calls = _environment(monkeypatch, [_worker(owner=99)])
    result = await _collect(hardware, session, all_devices=all_devices)
    assert result.allocated_gpu_count == result.allocated_worker_count == 0
    assert result.devices == []
    assert result.reason == 'resource_not_visible'
    assert result.metrics['gpu_memory_used'].status == 'restricted'
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize('all_devices', [False, True])
async def test_allocation_counts_exclude_hidden_and_missing_workers(
    monkeypatch, all_devices
):
    visible, hidden = _worker(), _worker(owner=99)
    hidden.id = 8
    instance = _instance()
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=8, gpu_indexes=[1, 2]),
            ModelInstanceSubordinateWorker(worker_id=9, gpu_indexes=[3]),
        ]
    )
    hardware, session, _ = _environment(monkeypatch, [visible, hidden])
    result = await _collect(hardware, session, [instance], all_devices=all_devices)
    assert result.allocated_gpu_count == result.allocated_worker_count == 1
    assert [worker.id for worker in result.workers] == [7]
    assert [device.worker_id for device in result.devices] == [7]


@pytest.mark.asyncio
@pytest.mark.parametrize('all_devices', [False, True])
async def test_failed_hardware_queries_keep_failure_reason_and_diagnostics(
    monkeypatch, caplog, all_devices
):
    def failing(*args):
        raise OSError('remote request failed')

    hardware, session, _ = _environment(monkeypatch, [_worker()], query=failing)
    result = await _collect(hardware, session, all_devices=all_devices)
    assert not result.available
    assert result.reason == 'query_failed'
    assert all(metric.status == 'query_error' for metric in result.metrics.values())
    assert any(
        record.levelname == 'WARNING' and 'gpu_utilization' in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('all_devices', [False, True])
async def test_identity_presence_failure_logs_safe_diagnostics(
    monkeypatch, caplog, all_devices
):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    secret = 'https://private-user:private-password@prom.example.test'
    monkeypatch.setattr(
        hardware, '_identity_presence', AsyncMock(side_effect=OSError(secret))
    )

    result = await _collect(hardware, session, all_devices=all_devices)

    assert result.available
    assert result.metrics['gpu_utilization'].status == 'available'
    warnings = [
        record
        for record in caplog.records
        if record.name == hardware.__name__ and record.levelname == 'WARNING'
    ]
    assert len(warnings) == 1
    assert warnings[0].message == 'GPU identity presence query failed (OSError)'
    assert secret not in caplog.text


@pytest.mark.asyncio
async def test_invalid_or_foreign_device_is_rejected_before_prometheus(monkeypatch):
    hardware, session, calls = _environment(monkeypatch, [_worker()])
    with pytest.raises(InvalidException):
        await _collect(hardware, session, device_id='another-device')
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'devices', [[_device(uuid='')], [_device(), _device(uuid='GPU-other')]]
)
async def test_unknown_identity_keeps_current_allocation_without_history(
    monkeypatch, devices
):
    hardware, session, calls = _environment(monkeypatch, [_worker(devices=devices)])
    result = await _collect(hardware, session)
    assert not result.devices[0].history_available
    assert result.devices[0].reason == 'device_identity_unresolved'
    assert not any('worker_gpu_' in expr for expr in calls)


@pytest.mark.asyncio
async def test_duplicate_sources_do_not_duplicate_a_physical_device(monkeypatch):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    result = await _collect(hardware, session, [_instance(11), _instance(12)])
    assert len(result.devices) == result.allocated_gpu_count == 1
    assert result.devices[0].model_instance_ids == [11, 12]


@pytest.mark.asyncio
async def test_partition_parent_sensors_are_not_queried_or_returned(monkeypatch):
    hardware, session, calls = _environment(
        monkeypatch, [_worker(devices=[_device(uuid='MIG-partition')])]
    )
    result = await _collect(hardware, session)
    assert result.devices[0].scope == 'partition'
    for key in ('gpu_temperature', 'gpu_power', 'gpu_utilization'):
        assert result.metrics[key].status == 'unsupported'
        assert result.devices[0].current[key] is None
    assert not any(
        'worker_gpu_power' in expr or 'worker_gpu_temperature' in expr for expr in calls
    )


@pytest.mark.asyncio
async def test_empty_stable_history_never_falls_back_to_ordinal_series(monkeypatch):
    hardware, session, calls = _environment(
        monkeypatch, [_worker()], query=lambda *args: []
    )
    result = await _collect(hardware, session)
    assert result.metrics['gpu_memory_used'].status == 'no_data'
    assert result.metrics['gpu_memory_used'].reason == 'legacy_history_unavailable'
    assert not result.devices[0].history_available
    assert not any('worker_node_' in expr for expr in calls)


@pytest.mark.asyncio
async def test_nonfinite_and_foreign_owner_values_do_not_escape(monkeypatch):
    def query(expr, start, end):
        labels = {
            'worker_id': '7',
            'worker_uuid': 'server-worker',
            'owner_principal_id': '17',
        }
        if 'worker_gpu_' in expr:
            labels.update(gpu_uuid='GPU-private', gpu_chip_index='2')
        return [
            {'metric': labels, 'values': [[start, 'NaN'], [end, 'Inf']]},
            {'metric': {**labels, 'owner_principal_id': '99'}, 'values': [[end, '80']]},
        ]

    hardware, session, _ = _environment(monkeypatch, [_worker()], query=query)
    result = await _collect(hardware, session)
    assert not result.available
    assert 'GPU-private' not in result.model_dump_json()
    assert all(m.status == 'no_data' for m in result.metrics.values())


@pytest.mark.asyncio
async def test_unowned_worker_is_only_queried_with_empty_owner_snapshot(monkeypatch):
    hardware, session, calls = _environment(monkeypatch, [_worker(owner=None)])
    result = await _collect(hardware, session, ctx=_context(admin=True))
    assert result.available
    assert calls
    assert all('owner_principal_id=""' in expr for expr in calls)


@pytest.mark.asyncio
async def test_selected_owner_changes_opaque_identity_and_query_scope(monkeypatch):
    worker = _worker()
    hardware, session, calls = _environment(monkeypatch, [worker])
    first = await _collect(hardware, session, ctx=_context(admin=True))
    worker.owner_principal_id = 29
    calls.clear()
    second = await _collect(hardware, session, ctx=_context(admin=True))
    assert first.selected_device_id != second.selected_device_id
    assert all('owner_principal_id="29"' in expr for expr in calls)


@pytest.mark.asyncio
async def test_one_sensor_query_failure_keeps_other_resources_and_sanitizes_errors(
    monkeypatch,
):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    original = hardware.prometheus_query.query_range

    async def failing(client, url, expr, start, end, step):
        if 'worker_gpu_power_watts' in expr:
            raise ValueError('secret http://private-host/metrics')
        return await original(client, url, expr, start, end, step)

    monkeypatch.setattr(hardware.prometheus_query, 'query_range', failing)
    result = await _collect(hardware, session)
    assert result.available
    assert result.metrics['gpu_power'].status == 'query_error'
    assert result.metrics['gpu_memory_used'].status == 'available'
    assert 'private-host' not in result.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize('all_devices', [False, True])
async def test_identity_probe_and_numeric_queries_share_one_deadline(
    monkeypatch, caplog, all_devices
):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    ranges = AsyncMock(return_value=[])

    async def never_finishes(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(hardware, 'COLLECTION_TIMEOUT_SECONDS', 0.01)
    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', never_finishes)
    monkeypatch.setattr(hardware.prometheus_query, 'query_range', ranges)
    result = await _collect(hardware, session, all_devices=all_devices)
    assert not result.available
    assert result.devices[0].current['gpu_memory_used'] == 400
    assert ranges.await_count == 0
    assert any(
        record.levelname == 'WARNING'
        and 'Hardware metric collection timed out before queries' in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_proven_stable_sensor_without_samples_is_not_called_legacy(monkeypatch):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    original = hardware.prometheus_query.query_instant

    async def instant(client, url, expr, at):
        return await original(client, url, expr, at) if 'identity_info' in expr else []

    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', instant)
    monkeypatch.setattr(
        hardware.prometheus_query, 'query_range', AsyncMock(return_value=[])
    )
    result = await _collect(hardware, session)
    assert result.metrics['gpu_memory_used'].reason == 'no_samples'
    assert not result.devices[0].history_available


@pytest.mark.asyncio
async def test_all_cards_return_current_without_per_card_history_queries(monkeypatch):
    hardware, session, calls = _environment(
        monkeypatch,
        [_worker(devices=[_device(), _device(index=3, uuid='GPU-second')])],
    )
    result = await _collect(hardware, session, [_instance(gpu_indexes=[8, 3])])
    assert [d.index for d in result.devices] == [3, 8]
    assert all(d.current['gpu_memory_used'] == 400 for d in result.devices)
    assert sum('identity_info' in expr for expr in calls) == 1
    numeric = [
        expr for expr in calls if 'worker_gpu_' in expr and 'identity_info' not in expr
    ]
    assert len(numeric) == 10
    assert result.devices[0].history_available
    assert all('gpu_uuid="GPU-second"' in expr for expr in numeric)


@pytest.mark.asyncio
async def test_subordinate_worker_placements_count_only_authorized_workers(monkeypatch):
    worker = _worker()
    other = _worker(owner=99, devices=[_device(index=4, uuid='GPU-other')])
    other.id = 9
    instance = _instance()
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=9, gpu_indexes=[4])
        ]
    )
    hardware, session, calls = _environment(monkeypatch, [worker, other])
    result = await _collect(hardware, session, [instance])
    assert result.allocated_gpu_count == result.allocated_worker_count == 1
    assert [d.worker_id for d in result.devices] == [7]
    assert all('worker_id="9"' not in expr for expr in calls)


@pytest.mark.asyncio
async def test_headless_workload_allocation_does_not_require_a_metrics_source(
    monkeypatch,
):
    from gpustack.utils.model_instance_workers import (
        model_instance_metrics_source_inventory,
    )

    instance = _instance()
    instance.ports = None
    instance.distributed_servers = DistributedServers(
        orchestration_mode='managed',
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=9, gpu_indexes=[])
        ],
        workloads=[
            ModelInstanceWorkload(
                name='remote-rank',
                worker_id=9,
                state='pending',
                dp_rank_placements=[
                    DPRankPlacement(dp_rank=0, node_rank=1, gpu_indexes=[4])
                ],
            )
        ],
    )
    assert model_instance_metrics_source_inventory(instance) == []
    peer = _worker(devices=[_device(index=4, uuid='GPU-peer')])
    peer.id, peer.worker_uuid = 9, 'peer-uuid'
    hardware, session, _ = _environment(monkeypatch, [_worker(), peer])
    result = await _collect(hardware, session, [instance])
    assert result.allocated_gpu_count == result.allocated_worker_count == 2
    assert [(device.worker_id, device.index) for device in result.devices] == [
        (7, 8),
        (9, 4),
    ]


@pytest.mark.asyncio
async def test_org_member_can_read_owned_hardware(monkeypatch):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    ctx = _context()
    ctx.org_role = OrgRole.MEMBER
    result = await _collect(hardware, session, ctx=ctx)
    assert result.available


@pytest.mark.asyncio
async def test_historical_samples_without_current_sample_are_marked_stale(monkeypatch):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    original = hardware.prometheus_query.query_instant

    async def instant(client, url, expr, at):
        return await original(client, url, expr, at) if 'identity_info' in expr else []

    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', instant)
    result = await _collect(hardware, session)
    assert result.metrics['gpu_memory_used'].status == 'stale'
    assert result.metrics['gpu_memory_used'].summaries[0].value is None
    assert result.metrics['gpu_memory_used'].series[0].points


@pytest.mark.asyncio
async def test_unavailable_prometheus_keeps_current_without_claiming_legacy(
    monkeypatch,
):
    hardware, session, calls = _environment(monkeypatch, [_worker()])
    clock = iter((1000, 1100))
    monkeypatch.setattr(hardware, 'time', SimpleNamespace(time=lambda: next(clock)))
    monkeypatch.setattr(hardware.prometheus_query, 'prometheus_url', lambda: None)
    result = await _collect(hardware, session)
    assert result.last_refreshed_at == 1100
    assert result.reason == 'prometheus_unavailable'
    assert result.devices[0].current['gpu_memory_used'] == 400
    assert result.devices[0].reason == 'prometheus_unavailable'
    assert calls == []


@pytest.mark.asyncio
async def test_offline_info_does_not_hide_proven_owner_qualified_history(monkeypatch):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    monkeypatch.setattr(
        hardware.prometheus_query, 'query_instant', AsyncMock(return_value=[])
    )
    result = await _collect(hardware, session)
    assert result.metrics['gpu_memory_used'].status == 'stale'
    assert result.devices[0].history_available
    assert result.devices[0].reason is None


@pytest.mark.asyncio
async def test_sensor_failure_cancels_its_unfinished_peer_query(monkeypatch):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    original_range = hardware.prometheus_query.query_range
    original_instant = hardware.prometheus_query.query_instant
    cancelled = asyncio.Event()
    unfinished = []

    async def range_query(client, url, expr, start, end, step):
        if 'worker_gpu_power_watts' in expr:
            await asyncio.sleep(0)
            raise ValueError('query failed')
        return await original_range(client, url, expr, start, end, step)

    async def instant(client, url, expr, at):
        if 'worker_gpu_power_watts' in expr:
            unfinished.append(asyncio.current_task())
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return await original_instant(client, url, expr, at)

    monkeypatch.setattr(hardware.prometheus_query, 'query_range', range_query)
    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', instant)
    try:
        result = await _collect(hardware, session)
        assert result.metrics['gpu_power'].status == 'query_error'
        assert cancelled.is_set()
    finally:
        for task in unfinished:
            task.cancel()
        await asyncio.gather(*unfinished, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('aware', [True, False])
async def test_last_reported_time_only_uses_known_timezone(monkeypatch, aware):
    worker = _worker()
    stamp = datetime.fromtimestamp(1700000000, timezone.utc)
    worker.heartbeat_time = stamp if aware else stamp.replace(tzinfo=None)
    hardware, session, _ = _environment(monkeypatch, [worker])
    result = await _collect(hardware, session)
    assert result.devices[0].last_reported_at == (1700000000 if aware else None)


@pytest.mark.asyncio
@pytest.mark.parametrize('managed', [False, True])
async def test_scheduled_allocation_is_visible_before_ports_exist(monkeypatch, managed):
    from gpustack.utils.model_instance_workers import (
        model_instance_metrics_source_inventory,
    )

    instance = _instance()
    instance.state = ModelInstanceStateEnum.SCHEDULED
    instance.ports = None
    instance.distributed_servers = DistributedServers(
        orchestration_mode='managed' if managed else 'legacy',
        workloads=[] if managed else None,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=9, gpu_indexes=[4])
        ],
    )
    assert model_instance_metrics_source_inventory(instance) == []
    other = _worker(owner=99, devices=[_device(index=4, uuid='GPU-other')])
    other.id = 9
    hardware, session, calls = _environment(monkeypatch, [_worker(), other])
    result = await _collect(hardware, session, [instance])
    assert result.allocated_gpu_count == result.allocated_worker_count == 1
    assert [(device.worker_id, device.index) for device in result.devices] == [(7, 8)]
    assert result.devices[0].current['gpu_memory_used'] == 400
    assert result.available
    assert all('worker_id="9"' not in expr for expr in calls)


def _batch_query(workers):
    def query(expr, start, end):
        gpu = 'worker_gpu_' in expr
        identity = 'identity_info' in expr
        rows = []
        for worker in workers:
            base = {
                'worker_id': str(worker.id),
                'worker_uuid': worker.worker_uuid,
                'owner_principal_id': str(worker.owner_principal_id or ''),
            }
            for device in worker.status.gpu_devices if gpu else [None]:
                labels = dict(base)
                if device is not None:
                    labels.update(
                        gpu_uuid=device.uuid,
                        gpu_chip_index=str(device.device_chip_index),
                    )
                if identity:
                    labels['gpu_index'] = str(device.index)
                value = (
                    1
                    if identity
                    else (0 if device and device.index == 9 else worker.id)
                )
                rows.append(
                    {
                        'metric': labels,
                        'values': [[start, str(value)], [end, str(value)]],
                    }
                )
                rows.append(
                    {
                        'metric': {**labels, 'owner_principal_id': 'foreign'},
                        'values': [[end, '99']],
                    }
                )
        return rows

    return query


@pytest.mark.asyncio
async def test_all_devices_query_all_authorized_gpus_and_unique_workers_in_fixed_batches(
    monkeypatch,
):
    first = _worker(
        devices=[_device(chip=0), _device(index=9, uuid='GPU-second', chip=0)]
    )
    other = _worker(devices=[_device(uuid='GPU-third', chip=0)])
    other.id, other.name, other.worker_uuid = 8, 'second-worker', 'second-uuid'
    router = _worker(devices=[])
    router.id, router.name, router.worker_uuid = 9, 'router-worker', 'router-uuid'
    workers = [first, other, router]
    second_instance = _instance(13)
    second_instance.worker_id = 8
    router_instance = _instance(14, gpu_indexes=[])
    router_instance.worker_id = 9
    hardware, session, calls = _environment(
        monkeypatch, workers, query=_batch_query(workers)
    )
    result = await _collect(
        hardware,
        session,
        [
            _instance(gpu_indexes=[8, 9]),
            _instance(12),
            second_instance,
            router_instance,
        ],
        all_devices=True,
    )
    assert result.all_devices and result.selected_device_id is None
    assert result.allocated_gpu_count == result.allocated_worker_count == 3
    assert [(worker.id, worker.name) for worker in result.workers] == [
        (7, 'visible-worker'),
        (8, 'second-worker'),
        (9, 'router-worker'),
    ]
    assert len(calls) == 17
    assert sum('identity_info' in expr for expr in calls) == 1
    for key, metric in result.metrics.items():
        assert metric.status == 'available' and metric.reason is None
        assert len(metric.series) == 3
        assert len(metric.summaries) == 3
        if key.startswith('gpu_'):
            assert {line.dimensions.device_id for line in metric.series} == {
                device.id for device in result.devices
            }
        else:
            assert [line.dimensions.worker_id for line in metric.series] == [7, 8, 9]
    assert [s.value for s in result.metrics['gpu_utilization'].summaries] == [7, 0, 8]
    assert all(
        device.history_available and device.reason is None for device in result.devices
    )
    assert 'GPU-private' not in result.model_dump_json()
    assert all('owner_principal_id="17"' in expr for expr in calls)


@pytest.mark.asyncio
async def test_all_devices_keeps_missing_and_partition_members_without_claiming_zero(
    monkeypatch,
):
    worker = _worker(
        devices=[
            _device(chip=0),
            _device(index=9, uuid='', chip=0),
            _device(index=10, uuid='MIG-partition', chip=0),
        ]
    )
    hardware, session, calls = _environment(
        monkeypatch, [worker], query=_batch_query([worker])
    )
    result = await _collect(
        hardware, session, [_instance(gpu_indexes=[8, 9, 10])], all_devices=True
    )
    metric = result.metrics['gpu_utilization']
    assert metric.status == 'available' and metric.reason == 'partial_metric_data'
    assert [summary.value for summary in metric.summaries] == [7, None, None]
    assert metric.series[1].points == metric.series[2].points == []
    assert result.devices[1].reason == 'device_identity_unresolved'
    assert not result.devices[1].history_available
    assert result.devices[0].history_available and result.devices[2].history_available
    sensors = [expr for expr in calls if 'worker_gpu_utilization_percent' in expr]
    assert all(
        'MIG-partition' not in expr and 'gpu_uuid=""' not in expr for expr in sensors
    )
    assert result.metrics['gpu_memory_used'].summaries[2].value == 7


@pytest.mark.asyncio
async def test_all_devices_preserves_worker_visibility_and_cpu_only_history(
    monkeypatch,
):
    denied = _worker(owner=99)
    denied.id, denied.name = 8, 'denied-worker'
    cpu = _worker(devices=[])
    cpu.id, cpu.name, cpu.worker_uuid = 9, 'cpu-worker', 'cpu-uuid'
    denied_instance = _instance(12)
    denied_instance.worker_id = 8
    cpu_instance = _instance(13, gpu_indexes=[])
    cpu_instance.worker_id = 9
    workers = [_worker(), denied, cpu]
    hardware, session, calls = _environment(
        monkeypatch, workers, query=_batch_query(workers)
    )
    result = await _collect(
        hardware,
        session,
        [_instance(), denied_instance, cpu_instance],
        all_devices=True,
    )
    assert [worker.id for worker in result.workers] == [7, 9]
    assert [
        summary.dimensions.worker_id for summary in result.metrics['host_cpu'].summaries
    ] == [7, 9]
    assert len(result.devices) == 1
    assert all(
        'worker_id="8"' not in expr and 'owner_principal_id="99"' not in expr
        for expr in calls
    )
    assert 'denied-worker' not in result.model_dump_json()


@pytest.mark.asyncio
async def test_all_devices_rejects_conflicting_selection_and_excess_targets_before_queries(
    monkeypatch,
):
    hardware, session, calls = _environment(monkeypatch, [_worker()])
    with pytest.raises(InvalidException):
        await _collect(hardware, session, all_devices=True, device_id='opaque')
    monkeypatch.setattr(hardware, 'MAX_RESOURCE_TARGETS', 0)
    with pytest.raises(InvalidException):
        await _collect(hardware, session, all_devices=True)
    assert calls == []


@pytest.mark.asyncio
async def test_all_devices_failure_keeps_other_families_and_cancels_peer_query(
    monkeypatch,
):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    original = hardware.prometheus_query.query_range
    original_instant = hardware.prometheus_query.query_instant
    cancelled = asyncio.Event()

    async def ranged(client, url, expr, start, end, step):
        if 'worker_gpu_power_watts' in expr:
            await asyncio.sleep(0)
            raise ValueError('private http://internal/')
        return await original(client, url, expr, start, end, step)

    async def instant(client, url, expr, at):
        if 'worker_gpu_power_watts' in expr:
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return await original_instant(client, url, expr, at)

    monkeypatch.setattr(hardware.prometheus_query, 'query_range', ranged)
    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', instant)
    result = await _collect(hardware, session, all_devices=True)
    assert cancelled.is_set()
    assert result.metrics['gpu_power'].status == 'query_error'
    assert result.metrics['gpu_power'].series[0].points == []
    assert result.metrics['gpu_power'].summaries[0].value is None
    assert result.metrics['gpu_memory_used'].status == 'available'
    assert result.devices[0].history_available
    assert 'internal' not in result.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize('all_devices', [False, True])
async def test_metric_query_deadline_keeps_inventory_and_warns(
    monkeypatch, caplog, all_devices
):
    hardware, session, _ = _environment(monkeypatch, [_worker()])
    original = hardware.prometheus_query.query_instant
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def instant(client, url, expr, at):
        if 'identity_info' in expr:
            return await original(client, url, expr, at)
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(hardware, 'COLLECTION_TIMEOUT_SECONDS', 0.1)
    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', instant)
    result = await _collect(hardware, session, all_devices=all_devices)
    assert started.is_set() and cancelled.is_set()
    assert not result.available
    assert not result.devices[0].history_available
    assert result.devices[0].current['gpu_memory_used'] == 400
    metric = result.metrics['gpu_memory_used']
    if all_devices:
        assert len(metric.series) == 1 and metric.series[0].points == []
        assert metric.series[0].dimensions.device_id == result.devices[0].id
    assert metric.status == 'query_error'
    warnings = [
        record.message
        for record in caplog.records
        if record.name == hardware.__name__ and record.levelname == 'WARNING'
    ]
    scope = 'associated resources' if all_devices else 'selected resource'
    assert warnings == [
        f'Hardware metric collection timed out during queries ({scope})'
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('count', [1, 32, 128])
async def test_all_device_query_count_does_not_grow_with_device_count(
    monkeypatch, count
):
    worker = _worker(
        devices=[
            _device(index=index, uuid=f'GPU-{index}', chip=0) for index in range(count)
        ]
    )
    hardware, session, calls = _environment(
        monkeypatch, [worker], query=_batch_query([worker])
    )
    result = await _collect(
        hardware, session, [_instance(gpu_indexes=list(range(count)))], all_devices=True
    )
    assert len(calls) == 17
    assert len(result.metrics['gpu_memory_used'].series) == count
    assert len(result.metrics['host_cpu'].series) == 1
    assert all(device.history_available for device in result.devices)


@pytest.mark.asyncio
async def test_all_devices_without_prometheus_keeps_named_gaps_and_real_snapshots(
    monkeypatch,
):
    hardware, session, calls = _environment(monkeypatch, [_worker()])
    monkeypatch.setattr(hardware.prometheus_query, 'prometheus_url', lambda: None)
    result = await _collect(hardware, session, all_devices=True)
    assert result.reason == 'prometheus_unavailable'
    assert result.devices[0].current['gpu_memory_used'] == 400
    metric = result.metrics['gpu_memory_used']
    assert metric.reason == 'prometheus_unavailable' and metric.status == 'query_error'
    assert len(metric.series) == 1 and metric.series[0].points == []
    assert metric.series[0].dimensions.device_id == result.devices[0].id
    assert metric.summaries[0].value is None
    assert calls == []


def _rdma_ports():
    from gpustack.monitoring.hardware import RDMAPortTarget

    return [
        RDMAPortTarget(
            adapter='mlx5_0',
            port='1',
            link_layer='InfiniBand',
            supported_counters=frozenset(
                {
                    'link_down',
                    'fec_corrected_bits',
                    'fec_uncorrectable_blocks',
                    'rx_bytes',
                }
            ),
        ),
        RDMAPortTarget(
            adapter='mlx5_1',
            port='1',
            link_layer='Ethernet',
            supported_counters=frozenset(
                {
                    'link_down',
                    'fec_corrected_blocks',
                    'fec_uncorrectable_blocks',
                    'rx_bytes',
                }
            ),
        ),
    ]


@pytest.mark.asyncio
async def test_rdma_collection_uses_single_vector_queries_and_marks_unsupported_pre_query(
    monkeypatch,
):
    from gpustack.monitoring import hardware

    worker = _worker(owner=17)
    ports = _rdma_ports()
    instant_calls = []
    range_calls = []

    async def fake_instant(client, url, expr, at):
        instant_calls.append(expr)
        base = {
            'worker_id': '7',
            'worker_uuid': 'server-worker',
            'owner_principal_id': '17',
        }
        if 'worker_rdma_port_state' in expr:
            return [
                {
                    'metric': {
                        **base,
                        'adapter': 'mlx5_0',
                        'port': '1',
                        'link_layer': 'InfiniBand',
                    },
                    'value': [at, '4'],
                },
                {
                    'metric': {
                        **base,
                        'adapter': 'mlx5_1',
                        'port': '1',
                        'link_layer': 'Ethernet',
                    },
                    'value': [at, '1'],
                },
                {
                    'metric': {
                        **base,
                        'owner_principal_id': '99',
                        'adapter': 'mlx5_0',
                        'port': '1',
                        'link_layer': 'InfiniBand',
                    },
                    'value': [at, '6'],
                },
            ]
        if 'worker_rdma_link_down_total' in expr:
            return [
                {
                    'metric': {
                        **base,
                        'adapter': 'mlx5_0',
                        'port': '1',
                        'link_layer': 'InfiniBand',
                    },
                    'value': [at, '0'],
                },
                {
                    'metric': {
                        **base,
                        'adapter': 'mlx5_1',
                        'port': '1',
                        'link_layer': 'Ethernet',
                    },
                    'value': [at, '3'],
                },
            ]
        if 'worker_rdma_fec_corrected_bits_total' in expr:
            return [
                {
                    'metric': {
                        **base,
                        'adapter': 'mlx5_0',
                        'port': '1',
                        'link_layer': 'InfiniBand',
                    },
                    'value': [at, '180'],
                },
                {
                    'metric': {
                        **base,
                        'adapter': 'mlx5_1',
                        'port': '1',
                        'link_layer': 'Ethernet',
                    },
                    'value': [at, '999'],
                },
            ]
        if 'worker_rdma_fec_uncorrectable_blocks_total' in expr:
            return [
                {
                    'metric': {
                        **base,
                        'adapter': 'mlx5_0',
                        'port': '1',
                        'link_layer': 'InfiniBand',
                    },
                    'value': [at, '2'],
                }
            ]
        return []

    async def fake_range(client, url, expr, start, end, step):
        range_calls.append(expr)
        base = {
            'worker_id': '7',
            'worker_uuid': 'server-worker',
            'owner_principal_id': '17',
        }
        if 'worker_rdma_fec_uncorrectable_blocks_total' in expr:
            return [
                {
                    'metric': {
                        **base,
                        'adapter': 'mlx5_0',
                        'port': '1',
                        'link_layer': 'InfiniBand',
                    },
                    'values': [[start, '0'], [end, '0.01']],
                }
            ]
        return []

    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', fake_instant)
    monkeypatch.setattr(hardware.prometheus_query, 'query_range', fake_range)

    metrics = await hardware.collect_rdma_metrics(
        worker,
        ports,
        start=1000,
        end=4600,
        step=15,
        client=object(),
        url='http://prom',
        range_keys={'rdma_fec_uncorrectable_blocks'},
    )

    # Unsupported counters are never queried in Prometheus.
    for key in (
        'rdma_pcs_symbol_errors',
        'rdma_port_rcv_errors',
        'rdma_port_xmit_discards',
        'rdma_excessive_buffer_overrun_errors',
        'rdma_np_cnp_sent',
        'rdma_rp_cnp_handled',
        'rdma_out_of_buffer',
        'rdma_tx_bytes',
    ):
        assert metrics[key].status == 'unsupported'
        assert metrics[key].reason == 'metric_not_provided'
        assert metrics[key].kind == 'counter'
        assert metrics[key].supported_statistics == ['rate']
        assert metrics[key].summaries == []
        assert metrics[key].series == []

    # Exactly 1 worker-scoped instant query per supported family (6 supported families).
    assert len(instant_calls) == 6
    assert len(range_calls) == 1
    for expr in instant_calls + range_calls:
        assert ' or ' not in expr
        assert 'adapter=' not in expr
        assert 'port=' not in expr
        assert 'link_layer=' not in expr
        assert 'worker_id="7"' in expr
        assert 'worker_uuid="server-worker"' in expr
        assert 'owner_principal_id="17"' in expr

    assert '[3600s]' in next(
        expr for expr in instant_calls if 'worker_rdma_link_down_total' in expr
    )
    assert 'rate(' in range_calls[0] and '[75s]' in range_calls[0]

    # Port state gauge retains both ACTIVE (4) and DOWN (1) ports.
    port_state = metrics['rdma_port_state']
    assert port_state.kind == 'gauge'
    assert port_state.status == 'available'
    assert port_state.reason is None
    assert [(s.dimensions.adapter, s.value) for s in port_state.summaries] == [
        ('mlx5_0', 4.0),
        ('mlx5_1', 1.0),
    ]

    # Link-down counter distinguishes real 0 from positive increase.
    link_down = metrics['rdma_link_down']
    assert link_down.status == 'available'
    assert link_down.reason is None
    assert [
        (s.dimensions.adapter, s.statistic, s.sample_count, s.value)
        for s in link_down.summaries
    ] == [
        ('mlx5_0', 'rate', 0.0, 0.0),
        ('mlx5_1', 'rate', 3.0, pytest.approx(3.0 / 3600)),
    ]
    assert link_down.series == []

    # Mixed support: mlx5_0 is populated; unsupported mlx5_1 is omitted (never 0).
    fec_bits = metrics['rdma_fec_corrected_bits']
    assert fec_bits.status == 'available'
    assert fec_bits.reason == 'partial_metric_data'
    assert len(fec_bits.summaries) == 1
    assert fec_bits.summaries[0].dimensions.adapter == 'mlx5_0'
    assert fec_bits.summaries[0].sample_count == 180.0
    assert fec_bits.summaries[0].value == pytest.approx(180.0 / 3600)

    # Supported port without samples gets value=None (no_data), not 0.
    uncorr = metrics['rdma_fec_uncorrectable_blocks']
    assert uncorr.status == 'available'
    assert uncorr.reason == 'partial_metric_data'
    assert [
        (s.dimensions.adapter, s.sample_count, s.value) for s in uncorr.summaries
    ] == [
        ('mlx5_0', 2.0, pytest.approx(2.0 / 3600)),
        ('mlx5_1', None, None),
    ]
    assert len(uncorr.series) == 2
    assert uncorr.series[0].points == [(1000.0, 0.0), (4600.0, 0.01)]
    assert uncorr.series[1].points == []


@pytest.mark.asyncio
async def test_rdma_collection_encodes_global_worker_and_rejects_unresolved_identity(
    monkeypatch,
):
    from gpustack.monitoring import hardware

    ports = [
        hardware.RDMAPortTarget(
            adapter='mlx5_0',
            port='1',
            link_layer='InfiniBand',
            supported_counters=frozenset({'link_down'}),
        )
    ]
    calls = []

    async def fake_instant(client, url, expr, at):
        calls.append(expr)
        return [
            {
                'metric': {
                    'worker_id': '7',
                    'worker_uuid': 'server-worker',
                    'owner_principal_id': '',
                    'adapter': 'mlx5_0',
                    'port': '1',
                    'link_layer': 'InfiniBand',
                },
                'value': [at, '1'],
            }
        ]

    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', fake_instant)
    monkeypatch.setattr(
        hardware.prometheus_query, 'query_range', AsyncMock(return_value=[])
    )

    global_worker = _worker(owner=None)
    metrics = await hardware.collect_rdma_metrics(
        global_worker,
        ports,
        start=1000,
        end=1600,
        step=15,
        client=object(),
        url='http://prom',
        keys=('rdma_port_state', 'rdma_link_down'),
        range_keys=frozenset(),
    )
    assert len(calls) == 2
    assert all('owner_principal_id=""' in expr for expr in calls)
    assert metrics['rdma_link_down'].status == 'available'
    assert metrics['rdma_link_down'].summaries[0].sample_count == 1.0

    # Unresolved worker identity skips Prometheus completely.
    calls.clear()
    unresolved = _worker(owner=17)
    unresolved.worker_uuid = ''
    blocked = await hardware.collect_rdma_metrics(
        unresolved,
        ports,
        start=1000,
        end=1600,
        step=15,
        client=object(),
        url='http://prom',
        keys=('rdma_port_state', 'rdma_link_down'),
        range_keys=frozenset(),
    )
    assert calls == []
    assert blocked['rdma_port_state'].status == 'unsupported'
    assert blocked['rdma_port_state'].reason == 'source_identity_unresolved'
    assert blocked['rdma_link_down'].status == 'unsupported'
    assert blocked['rdma_link_down'].reason == 'source_identity_unresolved'


@pytest.mark.asyncio
async def test_rdma_collection_short_circuits_empty_ports_and_unavailable_prometheus(
    monkeypatch,
):
    from gpustack.monitoring import hardware

    instant = AsyncMock(return_value=[])
    ranged = AsyncMock(return_value=[])
    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', instant)
    monkeypatch.setattr(hardware.prometheus_query, 'query_range', ranged)

    empty = await hardware.collect_rdma_metrics(
        _worker(),
        [],
        start=1000,
        end=1600,
        step=15,
        client=object(),
        url='http://prom',
    )
    assert all(
        m.status == 'not_applicable' and m.reason == 'role_not_applicable'
        for m in empty.values()
    )
    assert instant.await_count == 0 and ranged.await_count == 0

    ports = [
        hardware.RDMAPortTarget(
            adapter='mlx5_0',
            port='1',
            link_layer='InfiniBand',
            supported_counters=frozenset({'link_down'}),
        )
    ]
    offline = await hardware.collect_rdma_metrics(
        _worker(),
        ports,
        start=1000,
        end=1600,
        step=15,
        client=object(),
        url=None,
        keys=('rdma_port_state', 'rdma_link_down', 'rdma_pcs_symbol_errors'),
        range_keys=frozenset(),
    )
    assert offline['rdma_port_state'].status == 'query_error'
    assert offline['rdma_port_state'].reason == 'prometheus_unavailable'
    assert offline['rdma_link_down'].status == 'query_error'
    assert offline['rdma_link_down'].reason == 'prometheus_unavailable'
    assert offline['rdma_pcs_symbol_errors'].status == 'unsupported'
    assert offline['rdma_pcs_symbol_errors'].reason == 'metric_not_provided'
    assert instant.await_count == 0 and ranged.await_count == 0


@pytest.mark.asyncio
async def test_rdma_collection_isolates_failures_cancels_peer_and_enforces_deadline(
    monkeypatch, caplog
):
    from gpustack.monitoring import hardware

    ports = [
        hardware.RDMAPortTarget(
            adapter='mlx5_0',
            port='1',
            link_layer='InfiniBand',
            supported_counters=frozenset({'link_down', 'rx_bytes'}),
        )
    ]
    cancelled = asyncio.Event()
    secret = 'https://secret-user:secret-pass@prom.internal'

    async def fake_range(client, url, expr, start, end, step):
        if 'worker_rdma_link_down_total' in expr:
            await asyncio.sleep(0)
            raise ValueError(secret)
        return []

    async def fake_instant(client, url, expr, at):
        if 'worker_rdma_link_down_total' in expr:
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return [
            {
                'metric': {
                    'worker_id': '7',
                    'worker_uuid': 'server-worker',
                    'owner_principal_id': '17',
                    'adapter': 'mlx5_0',
                    'port': '1',
                    'link_layer': 'InfiniBand',
                },
                'value': [at, '1200'],
            }
        ]

    monkeypatch.setattr(hardware.prometheus_query, 'query_range', fake_range)
    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', fake_instant)

    result = await hardware.collect_rdma_metrics(
        _worker(),
        ports,
        start=1000,
        end=1600,
        step=15,
        client=object(),
        url='http://prom',
        keys=('rdma_link_down', 'rdma_rx_bytes'),
    )
    assert cancelled.is_set()
    assert result['rdma_link_down'].status == 'query_error'
    assert result['rdma_link_down'].reason == 'query_failed'
    assert result['rdma_rx_bytes'].status == 'available'
    assert result['rdma_rx_bytes'].summaries[0].sample_count == 1200.0
    assert secret not in caplog.text

    # Timeout deadline bounds slow queries cleanly.
    async def never_finishes(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', never_finishes)
    monkeypatch.setattr(hardware.prometheus_query, 'query_range', never_finishes)
    timed_out = await hardware.collect_rdma_metrics(
        _worker(),
        ports,
        start=1000,
        end=1600,
        step=15,
        client=object(),
        url='http://prom',
        keys=('rdma_link_down',),
        range_keys=frozenset(),
        timeout_seconds=0.02,
    )
    assert timed_out['rdma_link_down'].status == 'query_error'
    assert timed_out['rdma_link_down'].reason == 'query_failed'


def test_hardware_rdma_query_builders_enforce_kind_and_window():
    from gpustack.monitoring import hardware

    labels = {
        'worker_id': '7',
        'worker_uuid': 'server-worker',
        'owner_principal_id': '',
    }
    gauge = hardware.build_hardware_gauge_query(
        'rdma_port_state', labels, not_before=1000
    )
    assert 'gpustack:worker_rdma_port_state{' in gauge
    assert 'timestamp(gpustack:worker_rdma_port_state{' in gauge
    assert '>= 1000' in gauge

    increase = hardware.build_hardware_counter_increase_query(
        'rdma_link_down', labels, 3600
    )
    assert (
        increase == 'increase(gpustack:worker_rdma_link_down_total{'
        'worker_id="7",worker_uuid="server-worker",owner_principal_id=""'
        '}[3600s])'
    )
    rate = hardware.build_hardware_counter_rate_query('rdma_link_down', labels, 75)
    assert rate.startswith('rate(gpustack:worker_rdma_link_down_total{')
    assert rate.endswith('[75s])')
    window_rate = hardware.build_hardware_counter_window_rate_query(
        'rdma_link_down', labels, 3600
    )
    assert window_rate == f'({increase}) / 3600'

    with pytest.raises(ValueError):
        hardware.build_hardware_gauge_query('rdma_link_down', labels)
    with pytest.raises(ValueError):
        hardware.build_hardware_counter_increase_query('rdma_port_state', labels, 60)
    with pytest.raises(ValueError):
        hardware.build_hardware_counter_rate_query('rdma_link_down', labels, 0)
    with pytest.raises(ValueError):
        hardware.build_hardware_counter_increase_query('unknown_metric', labels, 60)


@pytest.mark.asyncio
async def test_rdma_collection_marks_stale_history_and_filters_out_of_bound_states(
    monkeypatch,
):
    from gpustack.monitoring import hardware

    ports = [
        hardware.RDMAPortTarget(
            adapter='mlx5_0',
            port=1,
            link_layer='InfiniBand',
            supported_counters=['link_down'],
        )
    ]
    row_labels = {
        'worker_id': '7',
        'worker_uuid': 'server-worker',
        'owner_principal_id': '17',
        'adapter': 'mlx5_0',
        'port': '1',
        'link_layer': 'InfiniBand',
    }

    async def fake_instant(client, url, expr, at):
        if 'worker_rdma_port_state' in expr:
            return [{'metric': row_labels, 'value': [at, '9']}]
        return []

    async def fake_range(client, url, expr, start, end, step):
        if 'worker_rdma_link_down_total' in expr:
            return [{'metric': row_labels, 'values': [[start, '0.02'], [end, '0.0']]}]
        return []

    monkeypatch.setattr(hardware.prometheus_query, 'query_instant', fake_instant)
    monkeypatch.setattr(hardware.prometheus_query, 'query_range', fake_range)

    result = await hardware.collect_rdma_metrics(
        _worker(),
        ports,
        start=1000,
        end=1600,
        step=15,
        client=object(),
        url='http://prom',
        keys=('rdma_port_state', 'rdma_link_down'),
    )
    assert result['rdma_port_state'].status == 'no_data'
    assert result['rdma_port_state'].summaries[0].value is None
    assert result['rdma_link_down'].status == 'stale'
    assert result['rdma_link_down'].reason == 'no_recent_samples'
    assert result['rdma_link_down'].summaries[0].value is None
    assert result['rdma_link_down'].summaries[0].sample_count is None
    assert result['rdma_link_down'].series[0].points == [(1000.0, 0.02), (1600.0, 0.0)]


def test_hardware_query_builders_enforce_owner_qualification_and_valid_inputs():
    from gpustack.monitoring import hardware

    valid = {
        'worker_id': '7',
        'worker_uuid': 'server-worker',
        'owner_principal_id': '',
    }
    with pytest.raises(ValueError):
        hardware.build_hardware_counter_increase_query('rdma_link_down', {}, 60)
    with pytest.raises(ValueError):
        hardware.build_hardware_gauge_query(
            'rdma_port_state',
            {'worker_id': '7', 'worker_uuid': 'server-worker'},
        )
    with pytest.raises(ValueError):
        hardware.build_hardware_counter_rate_query(
            'rdma_link_down',
            {**valid, 'bad-label': 'x'},
            60,
        )
    with pytest.raises(ValueError):
        hardware.build_hardware_gauge_query(
            'rdma_port_state', valid, not_before=float('nan')
        )


@pytest.mark.asyncio
async def test_collect_rdma_metrics_validates_step_and_rate_window_upfront():
    from gpustack.monitoring import hardware

    ports = [
        hardware.RDMAPortTarget(
            adapter='mlx5_0',
            port=1,
            link_layer='InfiniBand',
            supported_counters=['link_down'],
        )
    ]
    with pytest.raises(ValueError):
        await hardware.collect_rdma_metrics(
            _worker(),
            ports,
            start=1000,
            end=1600,
            step=0,
            url='http://prom',
        )
    with pytest.raises(ValueError):
        await hardware.collect_rdma_metrics(
            _worker(),
            ports,
            start=1000,
            end=1600,
            step=15,
            rate_window_seconds=0,
            url='http://prom',
        )
