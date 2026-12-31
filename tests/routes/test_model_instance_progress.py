from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy.dialects import mysql, postgresql

from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    NotFoundException,
    register_handlers,
)
from gpustack.api.tenant import TenantContext
from gpustack.routes import model_instances as routes
from gpustack.routes.model_instances import update_model_instance
from gpustack.client.model_instance_client import ModelInstanceClient
from gpustack.schemas.model_files import ModelFileStateEnum
from gpustack.schemas.models import (
    BackendEnum,
    DisaggregationSpec,
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    ModelInstance,
    ModelInstancePublic,
    ModelInstanceWorkload,
    ModelInstanceWorkloadStateEnum,
    ModelInstanceMemberReport,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    ModelInstanceUpdate,
    PDRevisionState,
    RouterCPURejection,
    SGLangRoutingPlan,
    SourceEnum,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.workers import WorkerStatus
from gpustack.server.deps import get_session, get_tenant_context
from gpustack.server.controllers import (
    sync_instance_files_state,
    sync_main_worker_model_file_state,
)
from tests.server.test_model_file_state_sync import _distributed_instance, _patched
from gpustack.utils.model_instance_workers import worker_workload_report

from tests.utils.model import (
    new_model,
    new_model_instance,
    new_model_instance_workload,
    new_hybrid_workload,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [False, True])
async def test_managed_pd_delete_checks_configuration_before_cleanup(
    report_api, monkeypatch, stale
):
    api = report_api
    api.instance.group_id = "pd-group"
    api.service.delete = AsyncMock()
    monkeypatch.setattr(
        routes.Model,
        "one_by_id",
        AsyncMock(return_value=new_model(1, "m", huggingface_repo_id="org/repo")),
    )
    monkeypatch.setattr(
        routes.ModelInstance, "all_by_field", AsyncMock(return_value=[api.instance])
    )
    monkeypatch.setattr(routes, "model_members_stale", AsyncMock(return_value=stale))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.delete(f"/model-instances/{api.instance.id}")
    assert response.status_code == (400 if stale else 200)
    assert api.service.delete.await_count == int(not stale)
    if stale:
        assert "restart the model" in response.text


@pytest.mark.asyncio
async def test_managed_delete_keeps_tenant_visibility(report_api):
    api = report_api
    api.ctx.scoped_cluster_id = 2
    api.service.delete = AsyncMock()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.delete(f"/model-instances/{api.instance.id}")
    assert response.status_code == 404
    api.service.delete.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('deleted', [False, True])
async def test_instance_delete_distinguishes_pending_cleanup(report_api, deleted):
    api = report_api
    api.service.delete = AsyncMock(return_value=deleted)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.delete(f'/model-instances/{api.instance.id}')
    assert response.status_code == (200 if deleted else 202)
    assert response.json() is None
    schema = api.app.openapi()['paths']['/model-instances/{id}']['delete']
    assert set(schema['responses']) >= {'200', '202'}
    assert 'ModelLifecycleResult' not in str(schema)
    api.service.delete.assert_awaited_once_with(api.instance)


@pytest.mark.asyncio
@pytest.mark.parametrize('draining', [False, True])
async def test_instance_error_condition_is_separate_from_operation_progress(
    report_api, draining
):
    from gpustack.routes.model_instances import _strip_private_snapshot_changes
    from gpustack.server.bus import Event, EventType

    api = report_api
    api.instance.state = ModelInstanceStateEnum.ERROR
    api.instance.draining_since = datetime.now(timezone.utc) if draining else None
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.get(f'/model-instances/{api.instance.id}')
    assert response.status_code == 200
    public = ModelInstancePublic.model_validate(response.json())
    event = Event(type=EventType.UPDATED, data=public)
    await _strip_private_snapshot_changes(event)
    watched = ModelInstancePublic.model_validate_json(event.data.model_dump_json())
    for snapshot in (public, watched):
        assert snapshot.state == ModelInstanceStateEnum.ERROR
        assert snapshot.draining_since == api.instance.draining_since
        assert 'lifecycle' not in snapshot.model_dump()


@pytest.mark.asyncio
@pytest.mark.parametrize('data', [{'id': 7}, SimpleNamespace(id=7)])
async def test_instance_deleted_watch_filters_private_changes(data):
    from gpustack.server.bus import Event, EventType

    event = Event(
        type=EventType.DELETED,
        data=data,
        changed_fields={
            'model_config_snapshot': (None, {}),
            'adapter_state': (None, {'motor_v1': {'next_id': 2}}),
            'state': ('running', 'error'),
        },
    )
    await routes._strip_private_snapshot_changes(event)
    assert event.data is data
    assert event.id == 7
    assert not hasattr(data, 'lifecycle')
    assert event.changed_fields == {'state': ('running', 'error')}


@pytest.mark.asyncio
@pytest.mark.parametrize('runtime', ['legacy', 'running', 'stopped'])
async def test_instance_deleted_watch_preserves_workload_observations(
    report_api, runtime
):
    from gpustack.server.bus import Event, EventType
    from gpustack.routes.model_instances import _strip_private_snapshot_changes

    instance = report_api.instance
    instance.distributed_servers = (
        None
        if runtime == 'legacy'
        else DistributedServers(workloads=[new_model_instance_workload(state=runtime)])
    )
    instance.draining_since = datetime.now(timezone.utc)
    public = ModelInstancePublic.model_validate(instance)
    event = Event(type=EventType.DELETED, data=public)
    await _strip_private_snapshot_changes(event)
    restored = ModelInstancePublic.model_validate_json(event.data.model_dump_json())
    assert restored.draining_since == instance.draining_since
    assert restored.distributed_servers == instance.distributed_servers
    assert 'lifecycle' not in restored.model_dump()
    assert 'lifecycle' not in ModelInstancePublic.model_json_schema()['properties']


@pytest.mark.asyncio
async def test_legacy_instance_delete_retains_null_response(report_api):
    report_api.instance.distributed_servers = None
    report_api.service.delete = AsyncMock(return_value=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=report_api.app), base_url='http://test'
    ) as client:
        response = await client.delete('/model-instances/7')
    assert response.status_code == 200
    assert response.json() is None
    report_api.service.delete.assert_awaited_once_with(report_api.instance)


async def _apply_report(instance, report):
    session = MagicMock(info={})

    async def persist(current, source):
        await current.update(session, source)

    service = MagicMock()
    service.update = AsyncMock(side_effect=persist)
    ctx = TenantContext(
        user=MagicMock(),
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
    )
    worker_ids = {
        wid
        for wid in [
            instance.worker_id,
            *(
                sw.worker_id
                for sw in (
                    (instance.distributed_servers.subordinate_workers or [])
                    if instance.distributed_servers
                    else []
                )
            ),
        ]
        if wid is not None
    }
    workers = [
        SimpleNamespace(
            id=wid,
            name=f"worker-{wid}",
            ip=f"10.0.0.{wid}",
            advertise_address=None,
            ifname="eth0",
        )
        for wid in sorted(worker_ids)
    ]
    with (
        patch.object(ModelInstance, "one_by_id", AsyncMock(return_value=instance)),
        patch.object(ModelInstance, "save", AsyncMock()),
        patch(
            "gpustack.routes.model_instances.Worker.all_by_fields",
            AsyncMock(return_value=workers),
        ),
        patch(
            "gpustack.routes.model_instances.ModelInstanceService", return_value=service
        ),
    ):
        await update_model_instance(session, ctx, instance.id, report)


@pytest.mark.asyncio
@pytest.mark.parametrize("progress", [0, 99, 100])
async def test_state_report_preserves_controller_download_progress(progress):
    instance = new_model_instance(
        13, "qwen3-8b", 2, worker_id=2, state=ModelInstanceStateEnum.DOWNLOADING
    )
    instance.cluster_id = 1
    instance.source = SourceEnum.HUGGING_FACE
    instance.huggingface_repo_id = "Qwen/Qwen3-8B"
    instance.download_progress = 97.95
    instance.draft_model_download_progress = 79
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=1, download_progress=87.03),
            ModelInstanceSubordinateWorker(worker_id=3, download_progress=50),
        ]
    )
    report = ModelInstanceUpdate.model_validate(instance.model_dump())
    report.distributed_servers.subordinate_workers.reverse()
    subordinate = report.distributed_servers.subordinate_workers[1]
    subordinate.state = ModelInstanceStateEnum.ERROR
    subordinate.state_message = "Inference server exited or unhealthy."
    instance.download_progress = progress
    instance.draft_model_download_progress = progress
    instance.distributed_servers.subordinate_workers[0].download_progress = progress
    instance.distributed_servers.subordinate_workers[1].download_progress = 60

    session = MagicMock()
    ctx = TenantContext(
        user=MagicMock(),
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
    )
    service = MagicMock()
    service.update = AsyncMock()
    workers = [
        SimpleNamespace(
            id=wid,
            name=f"worker-{wid}",
            ip=f"10.0.0.{wid}",
            advertise_address=None,
            ifname="eth0",
        )
        for wid in (1, 2, 3)
    ]
    with (
        patch.object(
            ModelInstance, "one_by_id", AsyncMock(return_value=instance)
        ) as get,
        patch(
            "gpustack.routes.model_instances.Worker.all_by_fields",
            AsyncMock(return_value=workers),
        ),
        patch(
            "gpustack.routes.model_instances.ModelInstanceService", return_value=service
        ),
    ):
        await update_model_instance(session, ctx, instance.id, report)

    get.assert_awaited_once_with(session, instance.id, for_update=True, refresh=True)
    service.update.assert_awaited_once()
    updated = service.update.call_args.args[1]
    assert updated.download_progress == progress
    assert updated.draft_model_download_progress == progress
    assert updated.distributed_servers.subordinate_workers[0].download_progress == 60
    assert (
        updated.distributed_servers.subordinate_workers[1].download_progress == progress
    )
    assert updated.distributed_servers.subordinate_workers[1].state == (
        ModelInstanceStateEnum.ERROR
    )


@pytest.mark.asyncio
async def test_instance_update_rejects_another_tenants_instance():
    instance = new_model_instance(13, "qwen3-8b", 2, worker_id=2)
    instance.source = SourceEnum.HUGGING_FACE
    instance.huggingface_repo_id = "Qwen/Qwen3-8B"
    instance.owner_principal_id = 1
    report = ModelInstanceUpdate.model_validate(instance.model_dump())
    ctx = TenantContext(
        user=MagicMock(),
        is_platform_admin=False,
        current_principal_id=2,
        org_role=None,
    )
    with (
        patch.object(ModelInstance, "one_by_id", AsyncMock(return_value=instance)),
        patch("gpustack.routes.model_instances.ModelInstanceService") as service,
        pytest.raises(NotFoundException),
    ):
        await update_model_instance(MagicMock(), ctx, instance.id, report)
    service.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot_state",
    [ModelInstanceStateEnum.INITIALIZING, ModelInstanceStateEnum.DOWNLOADING],
)
@pytest.mark.parametrize(
    "current_state", [ModelInstanceStateEnum.STARTING, ModelInstanceStateEnum.RUNNING]
)
async def test_stale_put_preserves_download_completion(snapshot_state, current_state):
    instance = _distributed_instance(sub_download_progress=100)
    instance.source = SourceEnum.HUGGING_FACE
    instance.huggingface_repo_id = "Qwen/Qwen3-0.6B"
    instance.state = snapshot_state
    report = ModelInstanceUpdate.model_validate(instance.model_dump())
    report.pid = 42
    report.distributed_servers.subordinate_workers[0].state = (
        ModelInstanceStateEnum.RUNNING
    )

    model = new_model(1, "test", huggingface_repo_id="Qwen/Qwen3-0.6B")
    session = MagicMock(info={})
    with _patched(instance, model):
        await sync_main_worker_model_file_state(
            session, instance.model_files[0], instance
        )
    assert instance.state == ModelInstanceStateEnum.STARTING
    instance.state = current_state
    instance.state_message = "Current status"
    await _apply_report(instance, report)

    assert instance.state == current_state
    assert instance.state_message == "Current status"
    assert instance.download_progress == 100
    assert instance.resolved_path == "/cache/main"
    assert instance.mounted_loras == []
    assert instance.pid == 42
    assert instance.distributed_servers.subordinate_workers[0].state == (
        ModelInstanceStateEnum.RUNNING
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot_state",
    [ModelInstanceStateEnum.INITIALIZING, ModelInstanceStateEnum.DOWNLOADING],
)
@pytest.mark.parametrize("failed_file_index", [0, 1], ids=["main", "subordinate"])
async def test_stale_put_preserves_download_failure(snapshot_state, failed_file_index):
    instance = _distributed_instance(sub_download_progress=79)
    instance.source = SourceEnum.HUGGING_FACE
    instance.huggingface_repo_id = "Qwen/Qwen3-0.6B"
    instance.state = snapshot_state
    report = ModelInstanceUpdate.model_validate(instance.model_dump())
    report.pid = 42

    failed_file = instance.model_files[failed_file_index]
    failed_file.state = ModelFileStateEnum.ERROR
    failed_file.state_message = "Download failed: insufficient disk space"
    with _patched(instance):
        await sync_instance_files_state(MagicMock(), instance, [failed_file])
    assert instance.state == ModelInstanceStateEnum.ERROR

    await _apply_report(instance, report)

    assert instance.state == ModelInstanceStateEnum.ERROR
    assert instance.state_message == failed_file.state_message
    assert instance.pid == 42


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "current_state, reported_state",
    [
        (ModelInstanceStateEnum.STARTING, ModelInstanceStateEnum.RUNNING),
        (ModelInstanceStateEnum.STARTING, ModelInstanceStateEnum.ERROR),
        (ModelInstanceStateEnum.RUNNING, ModelInstanceStateEnum.UNREACHABLE),
        (ModelInstanceStateEnum.ERROR, ModelInstanceStateEnum.SCHEDULED),
        (ModelInstanceStateEnum.SCHEDULED, ModelInstanceStateEnum.INITIALIZING),
    ],
)
async def test_worker_runtime_and_restart_transitions_are_allowed(
    current_state, reported_state
):
    instance = new_model_instance(1, "test", 1, state=current_state)
    instance.source = SourceEnum.HUGGING_FACE
    instance.huggingface_repo_id = "Qwen/Qwen3-0.6B"
    report = ModelInstanceUpdate.model_validate(instance.model_dump())
    report.state = reported_state
    report.state_message = "Worker status"

    await _apply_report(instance, report)

    assert instance.state == reported_state
    assert instance.state_message == "Worker status"


@pytest.mark.parametrize(
    "workloads", [None, [], [new_model_instance_workload()], [new_hybrid_workload()]]
)
def test_manifest_survives_public_json_round_trip(workloads):
    instance = new_model_instance(1, "instance", 1)
    instance.source = SourceEnum.LOCAL_PATH
    instance.local_path = "/model"
    instance.distributed_servers = DistributedServers(workloads=workloads)
    instance.created_at = instance.updated_at = datetime.now(timezone.utc)
    public = ModelInstancePublic.model_validate(instance)
    restored = ModelInstancePublic.model_validate_json(public.model_dump_json())
    assert (
        restored.distributed_servers.workloads == public.distributed_servers.workloads
    )
    assert "workload_report" not in public.model_dump()


def test_missing_workloads_keeps_legacy_contract():
    assert DistributedServers.model_validate({}).workloads is None


@pytest.mark.parametrize("dialect", [mysql.dialect(), postgresql.dialect()])
@pytest.mark.parametrize(
    "workloads",
    [
        None,
        [],
        [new_model_instance_workload()],
        [new_hybrid_workload(), new_hybrid_workload(2, headless=True)],
        [
            {
                "name": "smg",
                "worker_id": 1,
                "state": "pending",
                "component": {
                    "kind": "sglang_smg",
                    "api_port": 40001,
                    "metrics_port": 40002,
                    "attempt": 2,
                    "last_restart_time": "2026-10-28T00:00:00Z",
                },
            }
        ],
    ],
)
def test_manifest_round_trips_through_existing_json_column(dialect, workloads):
    servers = DistributedServers(
        workloads=workloads,
        sglang_routing_plan=(
            {"ranks": 2, "attention": True, "router": "native"}
            if workloads == []
            else None
        ),
    )
    column_type = ModelInstance.__table__.c.distributed_servers.type
    stored = column_type.bind_processor(dialect)(servers)
    restored = column_type.result_processor(dialect, None)(stored)
    assert restored == servers


@pytest.mark.parametrize(
    "changes",
    [
        {"dp_rank": -1},
        {"node_rank": -1},
        {"gpu_indexes": [-1]},
        {"gpu_indexes": [0, 0]},
        {"gpu_indexes": []},
        {"api_port": 0},
        {"api_port": 65536},
        {"api_port": None},
        {"node_rank": 1},
    ],
)
def test_invalid_placement_is_rejected(changes):
    item = new_model_instance_workload()
    item["dp_rank_placements"][0].update(changes)
    with pytest.raises(ValidationError):
        DistributedServers(workloads=[item])


@pytest.mark.parametrize("duplicate", ["placement", "name", "device", "port"])
def test_manifest_rejects_ambiguous_identity_or_resources(duplicate):
    first = new_model_instance_workload()
    second = new_model_instance_workload(worker_id=2, dp_rank=1)
    if duplicate == "placement":
        second["dp_rank_placements"][0]["dp_rank"] = 0
    elif duplicate == "name":
        second["name"] = first["name"]
    else:
        second["worker_id"] = 1
        placement = second["dp_rank_placements"][0]
        placement["api_port"] = 40001 if duplicate == "device" else 40000
        placement["gpu_indexes"] = [0] if duplicate == "device" else [1]
    with pytest.raises(ValidationError):
        DistributedServers(workloads=[first, second])


def test_headless_report_can_arrive_before_main():
    manifest = DistributedServers(workloads=[new_model_instance_workload(node_rank=1)])
    placement = manifest.workloads[0].dp_rank_placements[0]
    assert placement.api_port is None
    assert placement.ready is None


@pytest.mark.parametrize(
    'fields',
    [
        {'workloads': [new_model_instance_workload()]},
        {'observations': []},
        {'preparation': {'pid': 123}},
        {'backend_version': '0.32.0'},
        {'smg_create_attempt': 0},
    ],
)
def test_flat_workload_report_accepts_each_reporting_phase(fields):
    update = ModelInstanceMemberReport.model_validate({'restart_count': 3, **fields})
    assert update.restart_count == 3
    assert 'workload_report' not in update.model_dump()


@pytest.mark.parametrize(
    'fields',
    [
        {'workloads': [], 'observations': []},
        {'preparation': {'pid': 123}, 'workloads': []},
        {'preparation': {'pid': 123}, 'observations': []},
        {'smg_create_attempt': 0, 'observations': []},
        {'smg_create_attempt': 1, 'workloads': []},
        {'smg_create_attempt': 0, 'state_message': 'starting'},
        {'smg_create_attempt': 0, 'preparation': {'pid': 123}},
    ],
)
def test_flat_workload_report_rejects_mixed_phases(fields):
    with pytest.raises(ValidationError):
        ModelInstanceMemberReport.model_validate({'restart_count': 3, **fields})


def test_flat_workload_report_rejects_nested_envelope():
    with pytest.raises(ValidationError):
        ModelInstanceMemberReport.model_validate(
            {
                'restart_count': 3,
                'workload_report': {'restart_count': 3, 'workloads': []},
            }
        )


def test_rank_update_only_requires_request_fields():
    update = ModelInstanceMemberReport.model_validate(
        {
            "restart_count": 0,
            "workloads": [new_model_instance_workload()],
        }
    )
    assert update.restart_count == 0
    assert "workload_report" not in ModelInstancePublic.model_fields


@pytest.mark.parametrize("field", ["worker_id", "cluster_id", "state"])
def test_workload_report_rejects_extra_identity_and_state(field):
    with pytest.raises(ValidationError):
        ModelInstanceMemberReport.model_validate(
            {"restart_count": 0, "workloads": [], field: 1}
        )


@pytest.mark.parametrize(
    'field', ['workload_report', 'workloads', 'observations', 'preparation']
)
def test_full_update_cannot_silently_discard_workload_report(field):
    instance = new_model_instance(1, "instance", 1)
    instance.source = SourceEnum.LOCAL_PATH
    instance.local_path = "/model"
    with pytest.raises(ValidationError):
        ModelInstanceUpdate.model_validate(
            {
                **instance.model_dump(),
                field: {"restart_count": 0, "workloads": []},
            }
        )


@pytest.fixture(scope="module")
def _report_app():
    app = FastAPI()
    register_handlers(app)
    app.include_router(routes.router, prefix="/model-instances")
    return app


@pytest.fixture
def report_api(_report_app, monkeypatch):
    instance = new_model_instance(7, "instance", 1, worker_id=1, gpu_indexes=[0])
    instance.source = SourceEnum.LOCAL_PATH
    instance.created_at = instance.updated_at = datetime.now(timezone.utc)
    instance.local_path = "/model"
    instance.cluster_id = 1
    instance.distributed_servers = DistributedServers(
        workloads=[],
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, gpu_indexes=[0])
        ],
    )
    caller = SimpleNamespace(
        id=10, kind=PrincipalType.SYSTEM, worker=SimpleNamespace(id=1, cluster_id=1)
    )
    ctx = TenantContext(
        user=caller,
        is_platform_admin=False,
        current_principal_id=None,
        org_role=None,
        scoped_cluster_id=1,
        scoped_cluster_owner_id=instance.owner_principal_id,
    )
    lookup = AsyncMock(return_value=instance)
    monkeypatch.setattr(routes.ModelInstance, "one_by_id", lookup)
    service = MagicMock()

    async def persist(current, source):
        if not isinstance(source, dict):
            source = {key: getattr(source, key) for key in source.model_fields_set}
        assert "workload_report" not in source
        for key, value in source.items():
            setattr(current, key, value)

    service.update = AsyncMock(side_effect=persist)
    from gpustack.server.services import ModelInstanceService

    actual_service = ModelInstanceService(MagicMock())

    async def ensure_policy(current):
        source = await actual_service._prepare_recovery_policy(current, {})
        if source:
            await service.update(current, source)

    service.ensure_recovery_policy = AsyncMock(side_effect=ensure_policy)
    monkeypatch.setattr(routes, "ModelInstanceService", MagicMock(return_value=service))
    monkeypatch.setattr(
        routes.Model,
        "one_by_id",
        AsyncMock(
            return_value=new_model(
                1, "test", huggingface_repo_id="org/repo", cluster_id=1
            )
        ),
    )
    app = _report_app
    monkeypatch.setattr(app, "dependency_overrides", {})
    session = MagicMock()
    app.dependency_overrides[get_session] = lambda: session
    session.get = AsyncMock(
        side_effect=lambda cls, key, **kwargs: SimpleNamespace(
            id=key,
            cluster_id=ctx.user.worker.cluster_id,
            state="ready",
            system_principal_id=ctx.user.id,
            deleted_at=None,
        )
    )
    app.dependency_overrides[get_tenant_context] = lambda: ctx
    return SimpleNamespace(
        app=app,
        instance=instance,
        ctx=ctx,
        lookup=lookup,
        service=service,
        session=session,
    )


def _unbound_pd_api_model(api, monkeypatch):
    api.instance.group_id = "1-v1"
    api.instance.role = "prefill"
    model = new_model(
        1,
        "test",
        huggingface_repo_id="org/repo",
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        pd_revision_state=None,
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))
    return model


@pytest.mark.asyncio
async def test_unbound_v23_pd_member_can_retry_and_launch_without_preview(
    report_api, monkeypatch
):
    api = report_api
    _unbound_pd_api_model(api, monkeypatch)
    api.instance.distributed_servers = None
    api.instance.state = ModelInstanceStateEnum.ERROR
    monkeypatch.setattr(routes, "model_members_stale", AsyncMock(return_value=False))
    payload = {
        **api.instance.model_dump(mode="json"),
        "state": "scheduled",
        "restart_count": 1,
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)
        assert response.status_code == 200, response.text
        assert api.instance.state == "scheduled"
        checked = await client.get("/model-instances/7?check_configuration=true")
        assert checked.status_code == 200, checked.text

    api.instance.distributed_servers = DistributedServers(workloads=[])
    registered = await put(api, generation=1)
    assert registered.status_code == 200, registered.text


@pytest.mark.asyncio
async def test_bound_registration_reads_launch_revision_with_pending_edits(
    report_api, monkeypatch
):
    api = report_api
    model = _unbound_pd_api_model(api, monkeypatch)
    model.pd_revision_state = PDRevisionState(running_revision_id=11, execution_id="v1")
    model.backend_parameters = ["--tensor-parallel-size=4"]
    api.instance.pd_revision_id = 11
    frozen = model.model_copy(
        update={"backend_parameters": ["--tensor-parallel-size=1"]}
    )
    resolve = AsyncMock(return_value=frozen)
    monkeypatch.setattr(routes, "load_pd_execution_model", resolve, raising=False)
    monkeypatch.setattr(routes, "model_members_stale", AsyncMock(return_value=True))
    validate = MagicMock()
    monkeypatch.setattr(routes, "_validate_external_rank_layout", validate)

    response = await put(api)

    assert response.status_code == 200, response.text
    resolve.assert_awaited_once_with(api.session, model, 11)
    assert validate.call_args.args[1].backend_parameters == ["--tensor-parallel-size=1"]
    assert model.backend_parameters == ["--tensor-parallel-size=4"]


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["bound", "superseded", "orphan_group"])
@pytest.mark.parametrize("principal", [PrincipalType.USER, PrincipalType.SYSTEM])
async def test_pd_instance_delete_allows_bound_members_without_stale_check(
    report_api, monkeypatch, binding, principal
):
    api = report_api
    api.ctx.user.kind = principal
    if principal == PrincipalType.USER:
        api.ctx.is_platform_admin = True
        api.ctx.scoped_cluster_id = None
    model = _unbound_pd_api_model(api, monkeypatch)
    api.instance.state = ModelInstanceStateEnum.RUNNING
    api.instance.pd_revision_id = 11
    api.instance.group_id = "1-prior" if binding == "orphan_group" else "1-v1"
    model.pd_revision_state = PDRevisionState(
        running_revision_id=11,
        target_revision_id=12 if binding == "superseded" else None,
        execution_id="next" if binding == "superseded" else "v1",
    )
    stale = AsyncMock(return_value=True)
    monkeypatch.setattr(routes, "model_members_stale", stale)
    api.service.delete = AsyncMock(return_value=True)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.delete("/model-instances/7")

    assert response.status_code == 200, response.text
    api.service.delete.assert_awaited_once_with(api.instance)
    stale.assert_not_awaited()


async def put(api, items=None, generation=0, **fields):
    from gpustack.utils.model_instance_workers import worker_workload_report

    items = items if items is not None else [new_model_instance_workload()]
    # Build the public wire contract from the facts this Worker intends to report.
    tasks = [ModelInstanceWorkload.model_validate(item) for item in items]
    report = worker_workload_report(
        api.instance, getattr(api.ctx.user.worker, 'id', 1), tasks
    )
    payload = (
        {'restart_count': generation}
        if 'preparation' in fields
        else report.model_dump(mode='json', exclude_none=True)
    )
    payload.update(fields)
    payload['restart_count'] = generation
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        return await client.put("/model-instances/7/workload-report", json=payload)


def _legacy_report_instance(api):
    api.instance.backend = BackendEnum.VLLM
    api.instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)],
    )
    api.instance.state = ModelInstanceStateEnum.RUNNING


@pytest.mark.asyncio
@pytest.mark.parametrize('worker_id', [1, 2])
@pytest.mark.parametrize(
    'backend,flag',
    [
        (BackendEnum.VLLM, '--enable-elastic-ep'),
        (BackendEnum.VLLM, '--enable-fault-tolerance'),
        (BackendEnum.VLLM, '--distributed-executor-backend=custom.Executor'),
        (BackendEnum.SGLANG, '--elastic-ep-backend=mooncake'),
        ('vendor-sglang', '--elastic-ep-backend=mooncake'),
    ],
)
@pytest.mark.parametrize('group_recovery', [False, True])
async def test_running_member_uses_launch_policy_after_model_edit(
    report_api, monkeypatch, worker_id, backend, flag, group_recovery
):
    from gpustack.schemas.models import ModelConfigSnapshot
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.utils.model_instance_workers import (
        requires_group_recovery,
        build_member_state_report,
    )

    api = report_api
    _legacy_report_instance(api)
    api.instance.backend = backend
    api.instance.model_config_snapshot = ModelConfigSnapshot(
        backend_parameters=[] if group_recovery else [flag]
    )
    model = new_model(
        1,
        'test',
        huggingface_repo_id='org/repo',
        cluster_id=1,
        backend=backend,
        owner_principal_id=api.instance.owner_principal_id,
        backend_parameters=[flag] if group_recovery else [],
    )
    monkeypatch.setattr(routes.Model, 'one_by_id', AsyncMock(return_value=model))
    if backend == 'vendor-sglang':
        monkeypatch.setattr(
            InferenceBackend,
            'one_by_fields',
            AsyncMock(
                side_effect=lambda _, fields: (
                    InferenceBackend(
                        backend_name=backend, backend_family=BackendEnum.SGLANG
                    )
                    if fields['owner_principal_id'] == model.owner_principal_id
                    else None
                )
            ),
        )
    api.ctx.user.worker.id = worker_id
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.get('/model-instances/7')
        assert response.status_code == 200
        public = ModelInstancePublic.model_validate(response.json())
        assert public.distributed_servers.group_recovery is group_recovery
        assert 'model_config_snapshot' not in response.json()
        assert requires_group_recovery(public, model) is group_recovery
        if group_recovery:
            path = '/model-instances/7/workload-report'
            payload = build_member_state_report(
                public,
                worker_id,
                state=ModelInstanceStateEnum.ERROR,
                state_message='engine failed',
            ).model_dump(mode='json', exclude_unset=True)
        else:
            path = '/model-instances/7'
            update = ModelInstanceUpdate(**public.model_dump())
            member = (
                update
                if worker_id == 1
                else update.distributed_servers.subordinate_workers[0]
            )
            member.state = ModelInstanceStateEnum.ERROR
            member.state_message = 'engine failed'
            payload = update.model_dump(mode='json')
        response = await client.put(path, json=payload)
    assert response.status_code == 200, response.text
    member = (
        api.instance
        if worker_id == 1
        else api.instance.distributed_servers.subordinate_workers[0]
    )
    assert member.state == ModelInstanceStateEnum.ERROR
    assert member.state_message == 'engine failed'


@pytest.mark.asyncio
@pytest.mark.parametrize('policy', [False, True])
async def test_snapshot_cannot_change_server_recovery_policy(report_api, policy):
    api = report_api
    _legacy_report_instance(api)
    api.instance.distributed_servers.group_recovery = policy
    update = ModelInstanceUpdate(**api.instance.model_dump())
    update.distributed_servers.group_recovery = not policy
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put(
            '/model-instances/7', json=update.model_dump(mode='json')
        )
    assert response.status_code == 409
    assert api.instance.distributed_servers.group_recovery is policy
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_running_vllm_reports_snapshot_after_family_removal(
    report_api, monkeypatch
):
    api = report_api
    _legacy_report_instance(api)
    api.instance.backend = "vendor"
    api.instance.distributed_servers.recovery_backend = BackendEnum.VLLM
    api.instance.distributed_servers.group_recovery = True
    lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(routes, "resolve_backend_family_name", lookup)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put(
            "/model-instances/7/workload-report",
            json={
                "restart_count": 0,
                "model_config_snapshot": {"backend_parameters": ["--tp=2"]},
            },
        )
    assert response.status_code == 200, response.text
    assert api.instance.model_config_snapshot.backend_parameters == ["--tp=2"]
    routes.Model.one_by_id.assert_not_awaited()
    lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_worker_cannot_replace_the_recovery_engine(report_api):
    api = report_api
    _legacy_report_instance(api)
    api.instance.backend = "vendor"
    api.instance.distributed_servers.group_recovery = False
    api.instance.distributed_servers.recovery_backend = BackendEnum.SGLANG
    payload = api.instance.model_dump(mode="json")
    payload["distributed_servers"]["recovery_backend"] = "vLLM"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)
    assert response.status_code == 409
    assert api.instance.distributed_servers.recovery_backend == BackendEnum.SGLANG
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('elastic_launch, expected', [(True, 200), (False, 409)])
@pytest.mark.parametrize('role', [None, 'decode'])
@pytest.mark.parametrize("recorded_engine", [None, BackendEnum.SGLANG])
async def test_independent_sglang_snapshot_uses_scoped_family_and_launch_parameters(
    report_api, monkeypatch, elastic_launch, expected, role, recorded_engine
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import RoleSpec

    api = report_api
    _legacy_report_instance(api)
    api.instance.backend = 'vendor-sglang'
    api.instance.role = role
    api.instance.distributed_servers.group_recovery = False
    api.instance.distributed_servers.recovery_backend = recorded_engine
    elastic = ['--elastic-ep-backend=mooncake']
    model = new_model(
        api.instance.model_id,
        'sg',
        huggingface_repo_id='org/sg',
        backend='vLLM' if role else api.instance.backend,
        owner_principal_id=api.instance.owner_principal_id,
        backend_parameters=[] if elastic_launch else elastic,
    )
    if role:
        model.roles = [
            RoleSpec(
                name=role,
                backend=api.instance.backend,
                backend_parameters=model.backend_parameters,
            )
        ]
    monkeypatch.setattr(routes.Model, 'one_by_id', AsyncMock(return_value=model))
    lookup = AsyncMock(
        side_effect=lambda _, fields: (
            InferenceBackend(
                backend_name=api.instance.backend,
                backend_family=BackendEnum.SGLANG,
                owner_principal_id=model.owner_principal_id,
            )
            if fields['owner_principal_id'] == model.owner_principal_id
            else None
        )
    )
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', lookup)
    payload = ModelInstanceUpdate(**api.instance.model_dump()).model_dump(mode='json')
    payload['model_config_snapshot'] = {
        'backend_parameters': elastic if elastic_launch else []
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)
    assert response.status_code == expected, response.text
    if recorded_engine is None:
        assert lookup.await_args.args[1] == {
            'backend_name': api.instance.backend,
            'owner_principal_id': model.owner_principal_id,
        }
    else:
        lookup.assert_not_awaited()
    if elastic_launch:
        assert api.instance.model_config_snapshot.backend_parameters == elastic
        assert api.instance.distributed_servers.group_recovery is False
    else:
        assert 'Launch configuration differs from recovery policy' in response.text
        api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('policy', [False, True])
@pytest.mark.parametrize('missing', ['field', 'null', 'servers'])
async def test_old_snapshot_cannot_erase_server_recovery_policy(
    report_api, policy, missing
):
    api = report_api
    _legacy_report_instance(api)
    api.instance.distributed_servers.group_recovery = policy
    payload = ModelInstanceUpdate(**api.instance.model_dump()).model_dump(mode='json')
    if missing == 'field':
        payload['distributed_servers'].pop('group_recovery')
    elif missing == 'null':
        payload['distributed_servers']['group_recovery'] = None
    else:
        payload['distributed_servers'] = None
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)
    assert response.status_code == 200, response.text
    assert response.json()['distributed_servers']['group_recovery'] is policy


@pytest.mark.asyncio
@pytest.mark.parametrize('role', [None, 'decode'])
@pytest.mark.parametrize(
    'family,parameters,snapshot_round,stored,expected',
    [
        (None, [], None, None, False),
        (BackendEnum.VLLM, [], None, None, True),
        (BackendEnum.VLLM, ['--enable_elastic_ep'], None, None, False),
        (BackendEnum.SGLANG, [], None, None, True),
        (BackendEnum.SGLANG, ['--elastic-ep-backend=mooncake'], None, None, False),
        (BackendEnum.SGLANG, [], 3, None, False),
        (BackendEnum.SGLANG, [], 2, None, True),
        (None, [], None, True, True),
        (BackendEnum.SGLANG, [], None, False, False),
    ],
)
async def test_legacy_recovery_backfill_uses_scoped_family_and_snapshot_round(
    report_api, monkeypatch, role, family, parameters, snapshot_round, stored, expected
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import (
        ModelConfigSnapshot,
        ModelInstanceLaunchIdentity,
        RoleSpec,
    )

    api = report_api
    _legacy_report_instance(api)
    instance = api.instance
    instance.backend = 'vendor-engine'
    instance.role = role
    instance.restart_count = 3
    instance.distributed_servers.group_recovery = stored
    model = new_model(
        instance.model_id,
        'engine',
        huggingface_repo_id='org/engine',
        backend=BackendEnum.VLLM if role else instance.backend,
        owner_principal_id=41,
        backend_parameters=[] if role else parameters,
    )
    if role:
        model.roles = [
            RoleSpec(name=role, backend=instance.backend, backend_parameters=parameters)
        ]
    if snapshot_round is not None:
        instance.model_config_snapshot = ModelConfigSnapshot(
            backend_parameters=['--elastic-ep-backend=mooncake'],
            launch_identity=ModelInstanceLaunchIdentity(
                instance_id=instance.id,
                worker_id=instance.worker_id,
                pid=15,
                restart_count=snapshot_round,
            ),
        )
    parent = AsyncMock(return_value=model)
    monkeypatch.setattr(routes.Model, 'one_by_id', parent)
    lookup = AsyncMock(
        side_effect=lambda _, fields: (
            InferenceBackend(backend_name=instance.backend, backend_family=family)
            if family and fields['owner_principal_id'] == 41
            else None
        )
    )
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', lookup)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        result = await client.get('/model-instances/7')

    assert result.status_code == 200, result.text
    assert result.json()['distributed_servers']['group_recovery'] is expected
    assert instance.distributed_servers.group_recovery is expected
    if stored is None:
        assert [call.args[1] for call in lookup.await_args_list] == [
            {'backend_name': instance.backend, 'owner_principal_id': owner}
            for owner in (None, 41)
        ]
    else:
        parent.assert_not_awaited()
        lookup.assert_not_awaited()


@pytest.mark.parametrize('role', [None, 'decode'])
@pytest.mark.parametrize('stored', [None, False, True])
def test_unhydrated_independent_legacy_round_does_not_guess_vllm(
    report_api, role, stored
):
    from gpustack.utils.model_instance_workers import requires_group_recovery

    _legacy_report_instance(report_api)
    instance = report_api.instance
    instance.backend = 'vendor-engine'
    instance.role = role
    instance.distributed_servers.group_recovery = stored

    assert requires_group_recovery(instance) is (stored is True)


@pytest.mark.asyncio
async def test_missing_launch_snapshot_is_backfilled_only_once(report_api, monkeypatch):
    api = report_api
    _legacy_report_instance(api)
    model = new_model(
        1,
        'test',
        huggingface_repo_id='org/repo',
        backend=BackendEnum.VLLM,
        backend_parameters=['--enable-elastic-ep'],
    )
    lookup = AsyncMock(return_value=model)
    monkeypatch.setattr(routes.Model, 'one_by_id', lookup)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        first = await client.get('/model-instances/7')
        model.backend_parameters = []
        second = await client.get('/model-instances/7')
    for response in (first, second):
        assert response.status_code == 200
        assert response.json()['distributed_servers']['group_recovery'] is False
    lookup.assert_awaited_once()


def test_member_report_endpoint_exposes_one_request_schema(report_api):
    request = report_api.app.openapi()['paths'][
        '/model-instances/{id}/workload-report'
    ]['put']['requestBody']['content']['application/json']['schema']
    assert request == {'$ref': '#/components/schemas/ModelInstanceMemberReport'}


@pytest.mark.asyncio
@pytest.mark.parametrize('worker_id', [1, 2])
@pytest.mark.parametrize(
    'preparation', [{'pid': 123, 'ports': [40000]}, {'pid': None, 'ports': []}]
)
async def test_member_report_uses_shared_preparation_for_each_legacy_member(
    report_api, worker_id, preparation
):
    api = report_api
    _legacy_report_instance(api)
    api.instance.state = ModelInstanceStateEnum.SCHEDULED
    api.ctx.user.worker.id = worker_id
    member = (
        api.instance
        if worker_id == 1
        else api.instance.distributed_servers.subordinate_workers[0]
    )
    member.pid = 321
    member.ports = [40001]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put(
            '/model-instances/7/workload-report',
            json={
                'restart_count': 0,
                'state': 'starting',
                'smg_create_attempt': None,
                'preparation': preparation,
            },
        )
    assert response.status_code == 200, response.text
    assert 'smg_create_attempt' not in api.service.update.await_args.args[1]
    member = (
        api.instance
        if worker_id == 1
        else api.instance.distributed_servers.subordinate_workers[0]
    )
    assert member.pid == preparation['pid']
    assert member.ports == preparation['ports']
    assert member.state == ModelInstanceStateEnum.STARTING
    assert api.instance.restart_count == 0
    if worker_id == 2:
        assert api.instance.pid is None
        assert api.instance.state == ModelInstanceStateEnum.SCHEDULED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'fields',
    [
        {'state': 'initializing'},
        {'state': 'downloading'},
        {'state': 'starting'},
        {'state': 'running'},
        {'state': 'unreachable'},
        {'state': 'error'},
        {'arguments': ['--port', '40000']},
        {'gpu_indexes': [0]},
        {'gpu_addresses': []},
        {'computed_resource_claim': {'ram': 1024}},
    ],
)
async def test_member_report_keeps_managed_instance_authority(report_api, fields):
    api = report_api
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put(
            '/model-instances/7/workload-report',
            json={'restart_count': 0, **fields},
        )
    assert response.status_code == 400, response.text
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['workloads', 'observations', 'smg_create_attempt'])
async def test_member_report_cannot_register_managed_tasks_for_legacy(
    report_api, field
):
    api = report_api
    _legacy_report_instance(api)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put(
            '/model-instances/7/workload-report',
            json={
                'restart_count': 0,
                field: 0 if field == 'smg_create_attempt' else [],
            },
        )
    assert response.status_code == 400, response.text
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("group_recovery", [False, True])
@pytest.mark.parametrize(
    "mode, proxy_address, unreachable, reported, expected",
    [
        ("tunnel", None, False, "running", "unreachable"),
        ("tunnel", "http://proxy", False, "running", "running"),
        ("worker", None, True, "running", "unreachable"),
        ("direct", None, True, "running", "running"),
        ("tunnel", None, False, "error", "error"),
    ],
)
async def test_legacy_worker_reports_respect_maintenance_serving_path(
    report_api, group_recovery, mode, proxy_address, unreachable, reported, expected
):
    api = report_api
    if group_recovery:
        _legacy_report_instance(api)
        api.instance.distributed_servers.group_recovery = True
    else:
        api.instance.distributed_servers = None
    api.instance.state = ModelInstanceStateEnum.UNREACHABLE
    worker = SimpleNamespace(
        id=1,
        cluster_id=1,
        system_principal_id=api.ctx.user.id,
        deleted_at=None,
        state="maintenance",
        proxy_mode=mode,
        proxy_address=proxy_address,
        unreachable=unreachable,
    )
    api.session.get.side_effect = None
    api.session.get.return_value = worker
    state_message = "engine exited" if reported == "error" else ""
    payload = dict(state=reported, state_message=state_message, port=23456)
    path = "/model-instances/7"
    if group_recovery:
        path += "/workload-report"
        payload.update(restart_count=0, preparation={"port": payload.pop("port")})
    else:
        payload = api.instance.model_dump(mode="json") | payload
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put(path, json=payload)
    assert response.status_code == 200, response.text
    assert api.instance.state == expected
    assert api.instance.port == 23456
    if reported == "error":
        assert api.instance.state_message == state_message


@pytest.mark.asyncio
@pytest.mark.parametrize("group_recovery", [False, True])
@pytest.mark.parametrize(
    "mode, proxy_address, unreachable, expected",
    [
        ("worker", None, True, "unreachable"),
        ("worker", "http://proxy", False, "running"),
        ("tunnel", None, False, "unreachable"),
        ("tunnel", "http://proxy", True, "unreachable"),
        ("tunnel", "http://proxy", False, "running"),
        ("direct", None, True, "running"),
    ],
)
async def test_legacy_worker_readiness_requires_reachable_serving_path(
    report_api, group_recovery, mode, proxy_address, unreachable, expected
):
    api = report_api
    if group_recovery:
        _legacy_report_instance(api)
        api.instance.distributed_servers.group_recovery = True
    else:
        api.instance.distributed_servers = None
    api.instance.state = ModelInstanceStateEnum.UNREACHABLE
    api.instance.state_message = "Worker is unreachable from the server"
    worker = SimpleNamespace(
        id=1,
        cluster_id=1,
        system_principal_id=api.ctx.user.id,
        deleted_at=None,
        state="ready",
        proxy_mode=mode,
        proxy_address=proxy_address,
        unreachable=unreachable,
        maintenance=None,
    )
    api.session.get.side_effect = None
    api.session.get.return_value = worker
    payload = dict(state="running", state_message="", port=23456)
    path = "/model-instances/7"
    if group_recovery:
        path += "/workload-report"
        payload.update(restart_count=0, preparation={"port": payload.pop("port")})
    else:
        payload = api.instance.model_dump(mode="json") | payload
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put(path, json=payload)
    assert response.status_code == 200, response.text
    assert api.instance.state == expected
    assert api.instance.port == 23456
    if expected == "unreachable":
        assert api.instance.state_message == "Worker is unreachable from the server"


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_round", [False, True])
async def test_legacy_follower_snapshot_cannot_resume_primary(report_api, stale_round):
    api = report_api
    api.ctx.user.worker.id = 2
    _legacy_report_instance(api)
    api.instance.distributed_servers.group_recovery = False
    payload = api.instance.model_dump(mode="json")
    payload["distributed_servers"]["subordinate_workers"][0]["state"] = "running"
    if stale_round:
        api.instance.restart_count = 1
    api.instance.state = ModelInstanceStateEnum.UNREACHABLE
    api.instance.state_message = "Worker is unreachable from the server"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)
    assert response.status_code == (409 if stale_round else 200)
    assert api.instance.state == ModelInstanceStateEnum.UNREACHABLE
    assert api.instance.state_message == "Worker is unreachable from the server"
    if not stale_round:
        assert api.instance.distributed_servers.subordinate_workers[0].state == (
            ModelInstanceStateEnum.RUNNING
        )


@pytest.mark.asyncio
@pytest.mark.parametrize('worker_id', [1, 2])
@pytest.mark.parametrize('generation', [0, 1])
async def test_legacy_runtime_report_is_local_and_generation_fenced(
    report_api, worker_id, generation
):
    api = report_api
    _legacy_report_instance(api)
    api.ctx.user.worker.id = worker_id
    api.ctx.user.worker.system_principal_id = api.ctx.user.id
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put(
            '/model-instances/7/workload-report',
            json={
                'restart_count': generation,
                'state': 'error',
                'state_message': 'engine failed',
            },
        )
    assert response.status_code == (200 if generation == 0 else 409)
    if generation:
        api.service.update.assert_not_awaited()
    else:
        member = (
            api.instance
            if worker_id == 1
            else api.instance.distributed_servers.subordinate_workers[0]
        )
        assert member.state == ModelInstanceStateEnum.ERROR
        assert member.state_message == 'engine failed'
        assert api.instance.restart_count == 0
        if worker_id == 2:
            assert api.instance.state == ModelInstanceStateEnum.RUNNING


@pytest.mark.asyncio
async def test_legacy_primary_report_preserves_resource_snapshot(report_api):
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector

    api = report_api
    _legacy_report_instance(api)
    selector = GPUTypeSelector(type="a100-slice")
    api.instance.computed_resource_claim = ComputedResourceClaim(
        non_model_workload=False, gpu_type_selector=selector, vram={0: 8192}
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put(
            "/model-instances/7/workload-report",
            json={
                "restart_count": 0,
                "gpu_indexes": [3],
                "computed_resource_claim": {"vram": {"3": 8192}},
            },
        )
    assert response.status_code == 200, response.text
    claim = ComputedResourceClaim.model_validate(
        response.json()["computed_resource_claim"]
    )
    assert claim == ComputedResourceClaim(
        non_model_workload=False, gpu_type_selector=selector, vram={3: 8192}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'state,expected',
    [('unreachable', 'running'), ('error', 'error'), ('starting', 'starting')],
)
async def test_a_draining_replica_is_reachable_again_with_its_worker(
    report_api, state, expected
):
    api = report_api
    api.instance.distributed_servers = None
    api.instance.draining_since = datetime.now(timezone.utc)
    api.instance.state = ModelInstanceStateEnum(state)
    api.instance.state_message = 'as it was'
    report = ModelInstanceUpdate(**api.instance.model_dump())
    report.state = ModelInstanceStateEnum.RUNNING
    report.state_message = ''
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put(
            '/model-instances/7', json=report.model_dump(mode='json')
        )
    assert response.status_code == 200, response.text
    assert api.instance.state == expected
    assert api.instance.state_message == ('' if expected == 'running' else 'as it was')
    assert api.instance.draining_since is not None


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['unreachable', 'running', 'starting'])
@pytest.mark.parametrize('stored,reported', [(True, False), (False, True)])
@pytest.mark.parametrize('principal', ['worker', 'admin'])
async def test_an_old_snapshot_changes_nothing_about_a_drain(
    report_api, monkeypatch, state, stored, reported, principal
):
    api = report_api
    if principal == 'admin':
        api.ctx.user = SimpleNamespace(id=1, kind='user', worker=None)
        api.ctx.is_platform_admin = True
        monkeypatch.setattr(
            routes.Worker,
            "all_by_fields",
            AsyncMock(
                return_value=[
                    SimpleNamespace(
                        id=api.instance.worker_id,
                        name="worker-1",
                        ip="10.0.0.1",
                        advertise_address=None,
                        ifname="eth0",
                    )
                ]
            ),
        )
    api.instance.distributed_servers = None
    api.instance.state = ModelInstanceStateEnum(state)
    since = datetime.now(timezone.utc)
    api.instance.draining_since = since if stored else None
    payload = api.instance.model_dump(mode='json')
    payload.update(
        state='running', draining_since=since.isoformat() if reported else None
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)
    assert response.status_code == 200, response.text
    assert api.instance.draining_since == (since if stored else None)


@pytest.mark.asyncio
async def test_legacy_metadata_snapshot_cannot_clear_runtime_failure(report_api):
    api = report_api
    _legacy_report_instance(api)
    old = ModelInstanceUpdate(**api.instance.model_dump())
    old.api_detected_backend_version = '0.32.0'
    api.instance.state = ModelInstanceStateEnum.ERROR
    api.instance.state_message = 'engine failed'
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put(
            '/model-instances/7', json=old.model_dump(mode='json')
        )
    assert response.status_code == 200
    assert api.instance.state == ModelInstanceStateEnum.ERROR
    assert api.instance.state_message == 'engine failed'
    assert api.instance.api_detected_backend_version == '0.32.0'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'case,code',
    [
        ('foreign', 403),
        ('rebound', 403),
        ('stale', 409),
        ('draining', 409),
        ('resume_error', 409),
        ('snapshot_follower', 403),
        ('shared_ports_follower', 403),
        ('extra_fields', 400),
    ],
)
async def test_legacy_runtime_report_keeps_ownership_and_stop_fences(
    report_api, case, code
):
    api = report_api
    _legacy_report_instance(api)
    payload = {'restart_count': 0, 'state': 'running'}
    if case == 'foreign':
        api.ctx.user.worker.id = 3
    elif case == 'rebound':
        api.session.get.side_effect = None
        api.session.get.return_value = SimpleNamespace(
            system_principal_id=999,
            deleted_at=None,
            cluster_id=1,
        )
    elif case == 'stale':
        api.instance.restart_count = 1
    elif case == 'draining':
        api.instance.draining_since = datetime.now(timezone.utc)
    elif case == 'resume_error':
        api.instance.state = ModelInstanceStateEnum.ERROR
    elif case == 'snapshot_follower':
        api.ctx.user.worker.id = 2
        payload['model_config_snapshot'] = {'backend_parameters': []}
    elif case == 'shared_ports_follower':
        api.ctx.user.worker.id = 2
        payload['preparation'] = {'port': 40000}
    else:
        payload['workloads'] = []
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7/workload-report', json=payload)
    assert response.status_code == code, response.text
    api.service.update.assert_not_awaited()


@pytest.mark.parametrize('preparing', [False, True])
def test_legacy_client_reports_only_explicit_local_fields(report_api, preparing):
    import json
    from gpustack.schemas.models import ModelInstancePublic
    from gpustack.utils.model_instance_workers import build_member_state_report

    api = report_api
    _legacy_report_instance(api)
    sent = []

    def receive(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=api.instance.model_dump(mode='json'))

    with httpx.Client(
        transport=httpx.MockTransport(receive), base_url='http://test'
    ) as client:
        wrapped = ModelInstanceClient(SimpleNamespace(get_httpx_client=lambda: client))
        report = build_member_state_report(
            api.instance,
            2,
            state=ModelInstanceStateEnum.ERROR,
            state_message='failed',
            **({'pid': None, 'ports': []} if preparing else {}),
        )
        assert isinstance(wrapped.report_workloads(7, report), ModelInstancePublic)
    assert sent == [
        {
            'restart_count': 0,
            'state': 'error',
            'state_message': 'failed',
            **({'preparation': {'pid': None, 'ports': []}} if preparing else {}),
        }
    ]


@pytest.mark.parametrize('workloads,mode', [(None, 'legacy'), ([], 'managed')])
def test_old_json_gains_explicit_orchestration_mode(workloads, mode):
    servers = DistributedServers.model_validate({'workloads': workloads})
    assert servers.orchestration_mode == mode
    assert servers.model_dump()['orchestration_mode'] == mode
    for dialect in (mysql.dialect(), postgresql.dialect()):
        column = ModelInstance.__table__.c.distributed_servers.type
        assert (
            column.result_processor(dialect, None)(
                column.bind_processor(dialect)(servers)
            ).orchestration_mode
            == mode
        )
    with pytest.raises(ValidationError, match='mode'):
        DistributedServers(
            orchestration_mode='managed' if mode == 'legacy' else 'legacy',
            workloads=workloads,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'envelope',
    [
        'rank_report',
        'workload_report',
        'stop_report',
        'workloads',
        'observations',
        'preparation',
    ],
)
async def test_crud_rejects_worker_report_envelopes(report_api, envelope):
    payload = report_api.instance.model_dump(mode='json')
    payload[envelope] = {'restart_count': 0, 'workloads': []}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=report_api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)
    assert response.status_code == 422
    report_api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('invalid', [None, 'generation', 'worker'])
async def test_metadata_only_report_preserves_tasks_and_checks_ownership(
    report_api, invalid
):
    api = report_api
    assert (await put(api)).status_code == 200
    api.instance.state = ModelInstanceStateEnum.STARTING
    before = api.instance.model_dump()
    if invalid == 'worker':
        api.ctx.user.worker.cluster_id = 99
    payload = {
        'restart_count': 99 if invalid == 'generation' else 0,
        'state_message': 'waiting for startup',
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7/workload-report', json=payload)
    assert (
        response.status_code == {None: 200, 'generation': 409, 'worker': 403}[invalid]
    )
    assert (
        api.instance.distributed_servers.model_dump() == before['distributed_servers']
    )
    if invalid is None:
        assert api.instance.state_message == 'waiting for startup'
    else:
        assert api.instance.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'field', ['api_port', 'worker_id', 'stop_requested', 'attempt']
)
async def test_observation_cannot_write_topology_or_server_intent(report_api, field):
    assert (await put(report_api)).status_code == 200
    task = report_api.instance.distributed_servers.workloads[0]
    payload = {
        'restart_count': 0,
        'observations': [
            {
                'name': task.name,
                'state': 'running',
                'rank_readiness': {0: True},
                field: 1,
            }
        ],
    }
    before = report_api.instance.model_dump()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=report_api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7/workload-report', json=payload)
    assert response.status_code == 422
    assert report_api.instance.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'worker_id,generation,code', [(1, 0, 200), (2, 0, 403), (1, 1, 409)]
)
async def test_managed_snapshot_is_primary_only_fenced_and_private(
    report_api, worker_id, generation, code
):
    from gpustack.schemas.models import ModelConfigSnapshot

    api = report_api
    old = ModelConfigSnapshot(backend_parameters=['--old'])
    api.instance.model_config_snapshot = old
    api.ctx.user.worker.id = worker_id
    snapshot = {'backend_parameters': ['--current'], 'env': {'KEY': 'private-value'}}
    response = await put(api, [], generation=generation, model_config_snapshot=snapshot)
    assert response.status_code == code, response.text
    if code != 200:
        assert api.instance.model_config_snapshot == old
        return
    assert api.instance.model_config_snapshot == ModelConfigSnapshot(**snapshot)
    assert 'model_config_snapshot' not in response.json()
    assert 'private-value' not in response.text
    assert (await put(api, [], model_config_snapshot=None)).status_code == 200
    assert api.instance.model_config_snapshot == ModelConfigSnapshot(**snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize('worker_id', [1, 2])
async def test_managed_configuration_snapshot_requires_generation_fenced_report(
    report_api, worker_id
):
    api = report_api
    api.ctx.user.worker.id = worker_id
    payload = api.instance.model_dump(mode='json')
    payload['model_config_snapshot'] = {'backend_parameters': ['--current']}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)
    assert response.status_code == 409, response.text
    assert 'model_config_snapshot' not in response.json()
    assert api.instance.model_config_snapshot is None


@pytest.mark.asyncio
async def test_workers_merge_under_row_lock_and_get_round_trips(report_api):
    api = report_api
    assert (await put(api)).status_code == 200
    api.lookup.assert_awaited_with(api.session, 7, for_update=True, refresh=True)
    api.ctx.user.worker.id = 2
    response = await put(api, [new_model_instance_workload(worker_id=2, dp_rank=1)])
    assert response.status_code == 200, response.text
    assert [
        w["worker_id"] for w in response.json()["distributed_servers"]["workloads"]
    ] == [1, 2]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        fetched = await client.get("/model-instances/7")
    assert fetched.json() == response.json()


@pytest.mark.asyncio
async def test_duplicate_worker_reports_preserve_manifest_order_without_writes(
    report_api,
):
    api = report_api
    for worker_id in (1, 2):
        api.ctx.user.worker.id = worker_id
        assert (
            await put(
                api,
                [
                    new_model_instance_workload(
                        worker_id=worker_id, dp_rank=worker_id - 1
                    )
                ],
            )
        ).status_code == 200
    before = api.instance.model_dump()
    api.service.update.reset_mock()
    for worker_id in (1, 2, 1, 2):
        api.ctx.user.worker.id = worker_id
        response = await put(
            api,
            [new_model_instance_workload(worker_id=worker_id, dp_rank=worker_id - 1)],
        )
        assert response.status_code == 200, response.text
        assert api.instance.model_dump() == before
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,status",
    [
        ("legacy_token", 403),
        ("user", 403),
        ("nonmember", 403),
        ("wrong_worker", 403),
        ("wrong_cluster", 403),
        ("other_tenant", 404),
        ("old_generation", 409),
        ("future_generation", 409),
        ("legacy_instance", 409),
        ("wrong_gpu", 400),
    ],
)
async def test_report_rejection_never_mutates_instance(report_api, case, status):
    api = report_api
    items = [new_model_instance_workload()]
    generation = 0
    if case == "legacy_token":
        api.ctx.user.worker = None
    elif case == "user":
        api.ctx.user.kind = PrincipalType.USER
        api.ctx.is_platform_admin = True
    elif case == "nonmember":
        api.ctx.user.worker.id = 3
    elif case == "wrong_worker":
        items = [new_model_instance_workload(worker_id=2)]
    elif case == "wrong_cluster":
        api.ctx.user.worker.cluster_id = 2
    elif case == "other_tenant":
        api.ctx.scoped_cluster_id = 2
    elif case == "old_generation":
        api.instance.restart_count = 1
    elif case == "future_generation":
        generation = 1
    elif case == "legacy_instance":
        api.instance.distributed_servers.workloads = None
        api.instance.distributed_servers.orchestration_mode = "legacy"
    elif case == "wrong_gpu":
        items[0]["dp_rank_placements"][0]["gpu_indexes"] = [3]
    before = api.instance.model_dump()
    response = await put(api, items, generation)
    assert response.status_code == status, response.text
    assert api.instance.model_dump() == before
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["name", "port", "rank", "drop", "add"])
async def test_registered_topology_is_immutable(report_api, change):
    api = report_api
    assert (await put(api)).status_code == 200
    items = [new_model_instance_workload()]
    if change == "name":
        items[0]["name"] = "different"
    elif change == "port":
        items[0]["dp_rank_placements"][0]["api_port"] += 1
    elif change == "rank":
        items[0]["dp_rank_placements"][0]["dp_rank"] = 1
    elif change == "drop":
        items = []
    else:
        items.append(new_model_instance_workload(worker_id=1, dp_rank=1, name="extra"))
        items[1]["dp_rank_placements"][0].update(gpu_indexes=[1], api_port=40001)
    before = api.instance.model_dump()
    assert (await put(api, items)).status_code == 409
    assert api.instance.model_dump() == before


@pytest.mark.asyncio
async def test_only_runtime_state_and_main_readiness_change(report_api):
    assert (await put(report_api)).status_code == 200
    item = new_model_instance_workload(state="running")
    item["dp_rank_placements"][0]["ready"] = True
    response = await put(report_api, [item])
    assert response.status_code == 200, response.text
    assert response.json()["distributed_servers"]["workloads"][0] == {
        **item,
        "component": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("omitted", ["workloads", "servers", "field", "empty_list"])
async def test_old_snapshot_cannot_reset_manifest(report_api, omitted):
    api = report_api
    assert (await put(api)).status_code == 200
    payload = api.instance.model_dump(mode="json")
    api.instance.distributed_servers.maintenance_pending_worker_ids = [1]
    if omitted == "servers":
        payload["distributed_servers"] = None
    elif omitted == "field":
        payload.pop("distributed_servers")
    else:
        payload["distributed_servers"]["workloads"] = (
            [] if omitted == "empty_list" else None
        )
    if omitted == "workloads":
        payload["distributed_servers"].pop("orchestration_mode")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)
    assert response.status_code == (
        409 if omitted == "empty_list" else 200
    ), response.text
    assert len(api.instance.distributed_servers.workloads) == 1
    assert api.instance.distributed_servers.maintenance_pending_worker_ids == [1]


@pytest.mark.asyncio
async def test_legacy_update_cannot_enable_managed_path(report_api):
    api = report_api
    api.instance.distributed_servers.workloads = None
    api.instance.distributed_servers.orchestration_mode = "legacy"
    payload = api.instance.model_dump(mode="json")
    payload["distributed_servers"]["workloads"] = []
    payload['distributed_servers']['orchestration_mode'] = 'managed'
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)
    assert response.status_code == 409
    assert api.instance.distributed_servers.workloads is None


@pytest.mark.asyncio
async def test_create_cannot_bypass_manifest_registration(report_api):
    api = report_api
    api.ctx.user.kind = PrincipalType.USER
    api.ctx.is_platform_admin = True
    api.ctx.scoped_cluster_id = None
    payload = api.instance.model_dump(mode="json")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.post("/model-instances", json=payload)
    assert response.status_code == 400
    assert api.instance.distributed_servers.workloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("restart_count", 1),
        ("worker_id", 2),
        ("cluster_id", 2),
        ("gpu_indexes", [3]),
        ("state", "running"),
        ("owner_principal_id", 99),
    ],
)
async def test_snapshot_cannot_bypass_managed_ownership(report_api, field, value):
    api = report_api
    payload = api.instance.model_dump(mode="json")
    payload[field] = value
    before = api.instance.model_dump()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)
    assert response.status_code == 409, response.text
    assert api.instance.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["duplicate", "missing_main", "rank_gap"])
async def test_combined_manifest_validation_is_atomic(report_api, kind):
    api = report_api
    assert (await put(api)).status_code == 200
    api.ctx.user.worker.id = 2
    item = new_model_instance_workload(
        worker_id=2,
        dp_rank=0 if kind == "duplicate" else 1,
        node_rank=1 if kind == "missing_main" else 0,
    )
    if kind == "rank_gap":
        item["dp_rank_placements"][0]["dp_rank"] = 2
    before = api.instance.model_dump()
    response = await put(api, [item])
    assert response.status_code == 400, response.text
    assert api.instance.model_dump() == before


@pytest.mark.asyncio
async def test_cross_worker_workload_name_collision_preserves_the_manifest(report_api):
    api = report_api
    assert (await put(api)).status_code == 200
    before = api.instance.model_dump()
    api.ctx.user.worker.id = 2
    item = new_model_instance_workload(worker_id=2, dp_rank=1)
    item['name'] = api.instance.distributed_servers.workloads[0].name
    response = await put(api, [item])
    assert response.status_code == 400, response.text
    assert api.instance.model_dump() == before


@pytest.mark.asyncio
async def test_headless_worker_can_register_first(report_api):
    api = report_api
    api.ctx.user.worker.id = 2
    response = await put(api, [new_model_instance_workload(worker_id=2, node_rank=1)])
    assert response.status_code == 200, response.text
    api.ctx.user.worker.id = 1
    assert (await put(api)).status_code == 200


@pytest.mark.asyncio
async def test_stopped_task_cannot_be_revived_in_same_generation(report_api):
    api = report_api
    assert (await put(api)).status_code == 200
    assert (
        await put(api, [new_model_instance_workload(state="stopped")])
    ).status_code == 200
    before = api.instance.model_dump()
    response = await put(api, [new_model_instance_workload(state="running")])
    assert response.status_code == 409, response.text
    assert api.instance.model_dump() == before


@pytest.mark.asyncio
async def test_failed_task_can_report_confirmed_stop(report_api):
    assert (await put(report_api)).status_code == 200
    assert (
        await put(report_api, [new_model_instance_workload(state="failed")])
    ).status_code == 200
    response = await put(report_api, [new_model_instance_workload(state="stopped")])
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("workloads", [None, [], [new_hybrid_workload()]])
def test_instance_client_preserves_manifest_and_sends_only_report(
    report_api, workloads
):
    api = report_api
    api.instance.distributed_servers.workloads = DistributedServers(
        workloads=workloads
    ).workloads
    api.instance.distributed_servers.orchestration_mode = (
        "managed"
        if api.instance.distributed_servers.workloads is not None
        else "legacy"
    )
    workloads = api.instance.distributed_servers.workloads
    public = ModelInstancePublic.model_validate(api.instance)
    transport = MagicMock()
    response = httpx.Response(200, json=public.model_dump(mode="json"))
    transport.get_httpx_client.return_value.put.return_value = response
    transport.get_httpx_client.return_value.get.return_value = response
    client = ModelInstanceClient(transport, enable_cache=False)
    update = ModelInstanceMemberReport.model_validate(
        {
            "restart_count": 0,
            "workloads": [new_model_instance_workload()],
        }
    )
    result = client.report_workloads(7, update)
    assert result.distributed_servers.workloads == workloads
    assert client.get(7).distributed_servers.workloads == workloads
    transport.get_httpx_client.return_value.put.assert_called_once_with(
        "/model-instances/7/workload-report",
        content=update.model_dump_json(exclude_unset=True),
        headers={"Content-Type": "application/json"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["deleted", "soft_deleted", "principal_changed", "cluster_changed"]
)
async def test_workload_report_rechecks_worker_identity_after_authentication(
    report_api, change
):
    api = report_api
    worker = SimpleNamespace(
        id=1, cluster_id=1, system_principal_id=10, deleted_at=None
    )
    if change == "deleted":
        worker = None
    elif change == "soft_deleted":
        worker.deleted_at = datetime.now(timezone.utc)
    elif change == "principal_changed":
        worker.system_principal_id = 99
    else:
        worker.cluster_id = 2
    api.session.get.side_effect = None
    api.session.get.return_value = worker
    response = await put(api)
    assert response.status_code == 403
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_rank_health_fault_is_fenced_without_falsifying_runtime(report_api):
    api = report_api
    api.instance.state = ModelInstanceStateEnum.RUNNING
    items = [new_model_instance_workload(state='running')]
    response = await put(
        api, items, state='error', state_message='rank 0 HTTP 503 (3/3)'
    )
    assert response.status_code == 200
    assert api.instance.state == ModelInstanceStateEnum.ERROR
    assert api.instance.distributed_servers.workloads[0].state.value == 'running'
    assert (
        await put(api, items, generation=99, state='error', state_message='late')
    ).status_code == 409
    assert api.instance.state_message == 'rank 0 HTTP 503 (3/3)'
    assert (await put(api, items, state='running')).status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "waiting, stopping, accept_fault",
    [
        (True, False, True),
        (False, False, False),
        (True, True, False),
    ],
)
async def test_rank_failure_while_waiting_for_a_maintenance_path(
    report_api, waiting, stopping, accept_fault
):
    api = report_api
    assert (await put(api)).status_code == 200
    api.instance.state = ModelInstanceStateEnum.UNREACHABLE
    api.instance.state_message = "Worker is unreachable from the server"
    api.instance.distributed_servers.maintenance_pending_worker_ids = (
        [1] if waiting else []
    )
    api.instance.distributed_servers.stop_requested = stopping
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put(
            "/model-instances/7/workload-report",
            json={
                "restart_count": 0,
                "state": "error",
                "state_message": "Rank health failed",
            },
        )
    assert response.status_code == 200, response.text
    if accept_fault:
        assert api.instance.state == ModelInstanceStateEnum.ERROR
        assert api.instance.state_message == "Rank health failed"
    else:
        assert api.instance.state == ModelInstanceStateEnum.UNREACHABLE
        assert api.instance.state_message == "Worker is unreachable from the server"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'state', [ModelInstanceStateEnum.ERROR, ModelInstanceStateEnum.RUNNING]
)
async def test_late_rank_health_report_preserves_stop_intent(report_api, state):
    api = report_api
    api.instance.state = state
    api.instance.state_message = 'first failure'
    if state == ModelInstanceStateEnum.RUNNING:
        api.instance.draining_since = datetime.now(timezone.utc)
    item = new_model_instance_workload(state='running')
    item['dp_rank_placements'][0]['ready'] = True
    response = await put(api, [item], state_message='late success')
    assert response.status_code == 200
    assert api.instance.state_message == 'first failure'
    assert not api.instance.distributed_servers.workloads[0].dp_rank_placements[0].ready


@pytest.mark.asyncio
async def test_managed_preparation_publishes_ports_without_legacy_snapshot(report_api):
    api = report_api
    api.instance.state = ModelInstanceStateEnum.SCHEDULED
    response = await put(
        api,
        [],
        preparation={
            'port': 41000,
            'ports': [41000, 41010],
            'named_ports': {'_vllm_external_rpc': {'base': 41010, 'count': 1}},
            'pid': 123,
        },
    )
    assert response.status_code == 200
    assert api.instance.state == ModelInstanceStateEnum.INITIALIZING
    assert api.instance.port == 41000
    assert api.instance.distributed_servers.workloads == []
    api.instance.state = ModelInstanceStateEnum.STARTING
    assert (await put(api, [], preparation={'pid': 124})).status_code == 200
    assert api.instance.state == ModelInstanceStateEnum.STARTING
    assert api.instance.pid == 124
    assert (
        await put(api, [], generation=99, preparation={'pid': 125})
    ).status_code == 409
    assert (
        await put(api, [], preparation={'port': 42000, 'ports': [42000]})
    ).status_code == 409
    assert api.instance.port == 41000


@pytest.mark.asyncio
async def test_managed_preparation_failure_before_manifest_is_reportable(report_api):
    api = report_api
    api.instance.state = ModelInstanceStateEnum.SCHEDULED
    response = await put(api, [], state='error', state_message='cannot prepare')
    assert response.status_code == 200
    assert api.instance.state == ModelInstanceStateEnum.ERROR
    assert api.instance.distributed_servers.workloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize('backend', ['vLLM', 'vendor-vllm'])
async def test_external_rank_registration_matches_allocation(
    report_api, monkeypatch, backend
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import BackendEnum, PortBand

    if backend == 'vendor-vllm':
        monkeypatch.setattr(
            InferenceBackend,
            'one_by_fields',
            AsyncMock(
                return_value=InferenceBackend(
                    backend_name=backend, backend_family=BackendEnum.VLLM
                )
            ),
        )
    api = report_api
    api.instance.backend = backend
    api.instance.gpu_indexes = [0, 1, 2, 3]
    api.instance.distributed_servers.subordinate_workers[0].gpu_indexes = [0, 1, 2, 3]
    api.instance.named_ports = {'_vllm_external_api': PortBand(base=41000, count=2)}
    monkeypatch.setattr(
        routes.Model,
        'one_by_id',
        AsyncMock(
            return_value=new_model(
                1,
                'moe',
                huggingface_repo_id='org/moe',
                backend=backend,
                backend_parameters=[
                    '--data-parallel-external-lb',
                    '--dp=2',
                    '--tp=4',
                    '--data-parallel-size-local=2',
                ],
            )
        ),
    )
    for worker_id in (1, 2):
        api.ctx.user.worker.id = worker_id
        placements = [
            dict(
                dp_rank=r,
                node_rank=worker_id - 1,
                gpu_indexes=[2 * r, 2 * r + 1],
                **(dict(api_port=41000 + r, ready=False) if worker_id == 1 else {}),
            )
            for r in (0, 1)
        ]
        item = new_model_instance_workload(
            worker_id=worker_id,
            name=f'worker-{worker_id}',
            dp_rank_placements=placements,
        )
        invalid = (
            [{'api_port': 41999}, {'gpu_indexes': [0, 4]}]
            if worker_id == 1
            else [{'node_rank': 2}]
        )
        for change in invalid:
            bad_placements = [{**placements[0], **change}, placements[1]]
            bad = dict(item, dp_rank_placements=bad_placements)
            assert (await put(api, [bad])).status_code == 400
        assert (await put(api, [item])).status_code == 200
    assert len(api.instance.distributed_servers.workloads) == 2


@pytest.mark.asyncio
async def test_external_registration_rejects_a_removed_backend_family(
    report_api, monkeypatch
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import PortBand

    api = report_api
    backend = 'vendor-vllm'
    api.instance.backend = backend
    api.instance.gpu_indexes = [0]
    api.instance.port = 40000
    api.instance.ports = [40000, 40001]
    api.instance.named_ports = {'_vllm_external_api': PortBand(base=40000, count=2)}
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', AsyncMock(return_value=None))
    monkeypatch.setattr(
        routes.Model,
        'one_by_id',
        AsyncMock(
            return_value=new_model(
                1,
                'moe',
                huggingface_repo_id='org/moe',
                backend=backend,
                backend_parameters=['--data-parallel-external-lb', '--dp=2', '--tp=1'],
            )
        ),
    )
    response = await put(api, [new_model_instance_workload()])
    assert response.status_code == 409, response.text
    assert api.instance.distributed_servers.workloads == []


@pytest.mark.asyncio
async def test_manager_and_backend_preparation_use_real_report_api(report_api):
    import asyncio
    from tests.worker.test_serve_manager import _build_serve_manager
    from gpustack.worker.backends.base import InferenceServer

    api = report_api
    api.instance.state = ModelInstanceStateEnum.SCHEDULED
    manager, client = _build_serve_manager(worker_id=1)
    manager._hold_managed_instance(api.instance)
    client.model_instances.get.side_effect = lambda **kw: api.instance.model_copy(
        deep=True
    )
    loop = asyncio.get_running_loop()

    async def send(update):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url='http://test'
        ) as http:
            response = await http.put(
                '/model-instances/7/workload-report',
                json=update.model_dump(mode='json'),
            )
            assert response.status_code == 200, response.text
            return ModelInstance.model_validate_json(response.text)

    client.model_instances.report_workloads.side_effect = (
        lambda *, id, report: asyncio.run_coroutine_threadsafe(
            send(report), loop
        ).result(timeout=5)
    )
    await asyncio.to_thread(
        manager._update_model_instance,
        7,
        state=ModelInstanceStateEnum.INITIALIZING,
        port=41000,
        ports=[41000, 41010],
    )
    assert api.instance.state == ModelInstanceStateEnum.INITIALIZING
    assert api.instance.port == 41000
    backend = SimpleNamespace(
        _backend_family=BackendEnum.VLLM,
        _clientset=client,
        _model_instance=api.instance.model_copy(deep=True),
        _worker=SimpleNamespace(id=1),
    )
    await asyncio.to_thread(
        InferenceServer._update_model_instance, backend, 7, backend_version='0.32.0'
    )
    assert api.instance.backend_version == '0.32.0'
    assert api.instance.distributed_servers.workloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'preparation',
    [
        {'port': 41000, 'ports': [41000, 41000]},
        {'port': 41000, 'ports': [41000, 70000]},
        {
            'port': 41000,
            'ports': [41000],
            'named_ports': {'bad': {'base': 65535, 'count': 2}},
        },
    ],
)
async def test_preparation_rejects_invalid_port_metadata(report_api, preparation):
    api = report_api
    api.instance.state = ModelInstanceStateEnum.SCHEDULED
    assert (await put(api, [], preparation=preparation)).status_code == 422
    assert api.instance.port is None


@pytest.mark.asyncio
async def test_subordinate_preparation_cannot_change_shared_ports(report_api):
    api = report_api
    api.instance.state = ModelInstanceStateEnum.STARTING
    api.instance.ports = [41000]
    api.ctx.user.worker.id = 2
    assert (
        await put(api, [], preparation={'port': 42000, 'ports': [42000]})
    ).status_code == 403
    assert (await put(api, [], preparation={'pid': 333})).status_code == 200
    assert api.instance.distributed_servers.subordinate_workers[0].pid == 333
    assert api.instance.state == ModelInstanceStateEnum.STARTING


@pytest.mark.asyncio
async def test_multi_port_external_rank_registration_verifies_contiguous_worker_apis(
    report_api, monkeypatch
):
    from gpustack.schemas.models import BackendEnum, PortBand

    api = report_api
    api.instance.gpu_indexes = [0, 1, 2, 3]
    api.instance.distributed_servers.subordinate_workers[0].gpu_indexes = [0, 1, 2, 3]
    api.instance.named_ports = {'_vllm_external_api': PortBand(base=41000, count=4)}
    monkeypatch.setattr(
        routes.Model,
        'one_by_id',
        AsyncMock(
            return_value=new_model(
                1,
                'moe',
                huggingface_repo_id='org/moe',
                backend=BackendEnum.VLLM,
                backend_parameters=['-dpm', '--dp=4', '--tp=2'],
            )
        ),
    )
    for worker_id in (1, 2):
        api.ctx.user.worker.id = worker_id
        start = 2 * (worker_id - 1)
        placements = [
            dict(
                dp_rank=start + i,
                node_rank=0,
                gpu_indexes=[2 * i, 2 * i + 1],
                api_port=41000 + start + i,
                ready=False,
            )
            for i in (0, 1)
        ]
        item = new_model_instance_workload(
            worker_id=worker_id,
            name=f'worker-{worker_id}',
            dp_rank_placements=placements,
        )
        bad = dict(
            item,
            dp_rank_placements=[
                dict(p, api_port=41990 + i) for i, p in enumerate(placements)
            ],
        )
        assert (await put(api, [bad])).status_code == 400
        assert (await put(api, [item])).status_code == 200
    assert len(api.instance.distributed_servers.workloads) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'failure',
    [
        None,
        'maintenance',
        'token',
        'epoch',
        'principal',
        'rebind_new',
        'unreachable',
        'not_ready',
    ],
)
async def test_guarded_legacy_stop_report_is_narrow_and_fenced(report_api, failure):
    from uuid import uuid4
    from gpustack.schemas.models import ModelInstanceLegacyStop

    api = report_api
    token = uuid4()
    api.instance.distributed_servers.workloads = None
    api.instance.distributed_servers.orchestration_mode = "legacy"
    api.instance.distributed_servers.legacy_stop = ModelInstanceLegacyStop(
        token=token,
        restart_count=0,
        worker_ids=[1, 2],
        worker_principal_ids={1: 10, 2: 20},
    )
    api.instance.draining_since = datetime.now(timezone.utc)
    worker = SimpleNamespace(
        id=1,
        cluster_id=1,
        system_principal_id=10,
        deleted_at=None,
        state='ready',
        unreachable=False,
    )
    api.session.get.side_effect = None
    api.session.get.return_value = worker
    if failure in ('maintenance', 'not_ready'):
        worker.state = failure
    elif failure == 'principal':
        worker.system_principal_id = 11
    elif failure == 'rebind_new':
        worker.system_principal_id = 11
        api.ctx.user.id = 11
    elif failure == 'unreachable':
        worker.unreachable = True
    payload = {
        'stop_report': {
            'token': str(uuid4() if failure == 'token' else token),
            'restart_count': 1 if failure == 'epoch' else 0,
        }
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/model-instances/7/stop-confirmation', json=payload['stop_report']
        )
    assert response.status_code == (
        200
        if failure in (None, 'maintenance')
        else (
            403
            if failure in ('principal', 'rebind_new', 'unreachable', 'not_ready')
            else 409
        )
    )
    if failure in (None, 'maintenance'):
        assert api.instance.distributed_servers.workloads is None
        assert api.instance.distributed_servers.legacy_stop.confirmed_worker_ids == [1]
    else:
        api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'sent, noted',
    [
        ('budget web', 'Eviction refused: budget web'),
        ('Eviction refused: budget web', 'Eviction refused: budget web'),
        ('GPU memory not released: GPU 0', 'GPU memory not released: GPU 0'),
    ],
)
async def test_why_a_replica_stays_is_noted_and_confirms_nothing(
    report_api, sent, noted
):
    from uuid import uuid4
    from gpustack.schemas.models import ModelInstanceLegacyStop

    api = report_api
    guard = ModelInstanceLegacyStop(
        token=uuid4(),
        restart_count=0,
        worker_ids=[1, 2],
        worker_principal_ids={1: 10, 2: 20},
    )
    api.instance.distributed_servers.workloads = None
    api.instance.distributed_servers.orchestration_mode = "legacy"
    api.instance.distributed_servers.legacy_stop = guard
    api.instance.draining_since = datetime.now(timezone.utc)
    api.session.get.side_effect = None
    api.session.get.return_value = SimpleNamespace(
        id=1,
        cluster_id=1,
        system_principal_id=10,
        deleted_at=None,
        state='ready',
        unreachable=False,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.post(
            '/model-instances/7/stop-confirmation',
            json={'token': str(guard.token), 'restart_count': 0, 'refused': sent},
        )
    assert response.status_code == 200, response.text
    assert api.instance.state_message == noted
    assert api.instance.distributed_servers.legacy_stop.confirmed_worker_ids == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'told, message, noted',
    [
        (True, 'Eviction refused: budget web', True),
        (True, 'GPU memory not released: GPU 0', True),
        (True, 'anything else', False),
        (False, 'Eviction refused: budget web', False),
    ],
)
async def test_a_leaving_managed_replica_only_takes_the_message_of_a_refusal(
    report_api, told, message, noted
):
    api = report_api
    assert (await put(api)).status_code == 200
    api.instance.draining_since = datetime.now(timezone.utc)
    api.instance.distributed_servers.stop_requested = told
    api.instance.state_message = 'before'
    response = await put(
        api, api.instance.distributed_servers.workloads, state_message=message
    )
    assert response.status_code == 200, response.text
    assert api.instance.state_message == (message if noted else 'before')


def test_a_snapshot_cannot_change_the_epoch_of_a_stop():
    instance = new_model_instance(7, "instance", 1, worker_id=1)
    instance.distributed_servers = DistributedServers()
    instance.source, instance.local_path = SourceEnum.LOCAL_PATH, "/model"
    update = routes.ModelInstanceUpdate(**instance.model_dump())
    update.distributed_servers.stop_epoch = 99
    routes._preserve_managed_fields(instance, update)
    assert update.distributed_servers.stop_epoch is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'change', ['omit_guard', 'token', 'owner', 'epoch', 'draining', 'name', 'ports']
)
async def test_legacy_snapshot_cannot_erase_a_stop_barrier(report_api, change):
    from uuid import uuid4
    from gpustack.schemas.models import ModelInstanceLegacyStop

    api = report_api
    api.instance.distributed_servers.workloads = None
    api.instance.distributed_servers.orchestration_mode = "legacy"
    api.instance.distributed_servers.legacy_stop = ModelInstanceLegacyStop(
        token=uuid4(),
        restart_count=0,
        worker_ids=[1, 2],
        worker_principal_ids={1: 10, 2: 20},
    )
    api.instance.draining_since = datetime.now(timezone.utc)
    payload = api.instance.model_dump(mode='json')
    if change == 'omit_guard':
        payload['distributed_servers'] = None
    elif change == 'token':
        payload['distributed_servers']['legacy_stop']['token'] = str(uuid4())
    elif change == 'owner':
        payload['worker_id'] = 2
    elif change == 'epoch':
        payload['restart_count'] = 1
    elif change == 'name':
        payload['name'] = 'wrong-task'
    elif change == 'ports':
        payload['ports'] = [49999]
    else:
        payload['draining_since'] = None
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)
    assert response.status_code == (200 if change == 'omit_guard' else 409)
    assert api.instance.distributed_servers.legacy_stop is not None
    assert api.instance.draining_since is not None


@pytest.mark.parametrize('dialect', [mysql.dialect(), postgresql.dialect()])
def test_legacy_stop_guard_round_trips_in_existing_json_column(dialect):
    from uuid import uuid4
    from gpustack.schemas.models import ModelInstanceLegacyStop

    servers = DistributedServers(
        legacy_stop=ModelInstanceLegacyStop(
            token=uuid4(),
            restart_count=3,
            worker_ids=[1],
            worker_principal_ids={1: 10},
            confirmed_worker_ids=[1],
        )
    )
    column = ModelInstance.__table__.c.distributed_servers.type
    restored = column.result_processor(dialect, None)(
        column.bind_processor(dialect)(servers)
    )
    assert restored == servers
    assert restored.workloads is None


@pytest.mark.parametrize('dialect', [mysql.dialect(), postgresql.dialect()])
def test_router_rejection_reads_single_worker_from_existing_json(dialect):
    legacy = json.dumps(
        {'router_cpu_rejection': {'worker_id': 1, 'message': 'OutOfcpu'}}
    )
    column = ModelInstance.__table__.c.distributed_servers.type
    read = column.result_processor(dialect, None)

    restored = read(legacy)

    assert restored.router_cpu_rejection.worker_ids == [1]
    assert restored.router_cpu_rejection.message == 'OutOfcpu'
    assert not restored.router_cpu_rejection.retry_pending
    stored = column.bind_processor(dialect)(restored)
    assert json.loads(stored)['router_cpu_rejection']['worker_ids'] == [1]
    assert read(stored) == restored


def _sg_component(kind='sglang_engine', worker_id=1, **fields):
    from gpustack.schemas.models import ModelInstanceWorkload

    component = {'kind': kind, **fields}
    return ModelInstanceWorkload(
        name=f'{kind}-{worker_id}',
        worker_id=worker_id,
        state='pending',
        component=component,
    )


@pytest.mark.parametrize(
    'fields',
    [
        {'api_port': 40000, 'dp_size': 4},
        {},
    ],
)
def test_sglang_component_has_no_fake_gpu_placements(fields):
    item = _sg_component(**fields)
    assert item.dp_rank_placements == []
    assert item.component.attempt == 0
    assert DistributedServers(workloads=[item]).workloads == [item]


@pytest.mark.parametrize(
    'kind,fields',
    [
        ('sglang_engine', {'api_port': 40000}),
        ('sglang_engine', {'dp_size': 4}),
        ('sglang_engine', {'attempt': 1}),
        ('sglang_engine', {'stop_requested': True}),
        ('sglang_engine', {'metrics_port': 40001}),
        ('sglang_smg', {'metrics_port': 40001}),
        ('sglang_smg', {'api_port': 40000, 'metrics_port': 40000}),
        ('sglang_smg', {'api_port': 40000, 'metrics_port': 40001, 'dp_size': 2}),
    ],
)
def test_sglang_component_rejects_invalid_shape(kind, fields):
    with pytest.raises(ValidationError):
        _sg_component(kind, **fields)


@pytest.mark.parametrize(
    'router_version,metrics_port',
    [(None, None), ('0.3.2', None), ('0.1.0', 40002)],
)
def test_sglang_smg_metrics_must_match_local_router(router_version, metrics_port):
    engine = _sg_component(
        api_port=40000, dp_size=2, image='runner', router_version=router_version
    )
    smg = _sg_component('sglang_smg', api_port=40001, metrics_port=metrics_port)
    with pytest.raises(ValidationError, match='SMG metrics'):
        DistributedServers(workloads=[smg, engine])


def test_sglang_component_cannot_mix_rank_placements_or_ports():
    item = _sg_component(api_port=40000, dp_size=4)
    with pytest.raises(ValidationError):
        type(item).model_validate(
            {
                **item.model_dump(),
                'dp_rank_placements': new_model_instance_workload()[
                    'dp_rank_placements'
                ],
            }
        )
    with pytest.raises(ValidationError):
        DistributedServers(
            workloads=[
                item,
                _sg_component('sglang_smg', api_port=40000, metrics_port=40001),
            ]
        )
    with pytest.raises(ValidationError):
        type(item)(name='empty', worker_id=1, state='pending')


def test_component_report_preserves_server_recovery_state(report_api):
    item = _sg_component(api_port=40000, dp_size=4)
    smg = _sg_component('sglang_smg', api_port=40001, metrics_port=40002)
    smg.component.attempt = 2
    smg.component.stop_requested = True
    smg.component.last_restart_time = datetime.now(timezone.utc)
    report_api.instance.distributed_servers.workloads = [item, smg]
    report_api.instance.distributed_servers.orchestration_mode = "managed"
    payload = [item.model_copy(deep=True), smg.model_copy(deep=True)]
    payload[1].component.stop_requested = False
    payload[1].component.last_restart_time = None
    payload[1].state = 'stopped'
    result = routes._merge_workload_report(
        report_api.instance,
        report_api.ctx,
        worker_workload_report(
            report_api.instance, report_api.ctx.user.worker.id, payload
        ),
    )
    assert result.workloads[-1].component == smg.component
    assert result.workloads[-1].state == 'stopped'
    payload[1].component.attempt = 3
    with pytest.raises(ConflictException):
        routes._merge_workload_report(
            report_api.instance,
            report_api.ctx,
            worker_workload_report(
                report_api.instance, report_api.ctx.user.worker.id, payload
            ),
        )


@pytest.mark.asyncio
async def test_smg_create_claim_survives_reports_and_old_snapshots(report_api):
    api = report_api
    api.instance.state = ModelInstanceStateEnum.STARTING
    api.instance.distributed_servers.workloads = [
        _sg_component(api_port=40000, dp_size=2),
        _sg_component('sglang_smg', api_port=40001, metrics_port=40002),
    ]
    plan = SGLangRoutingPlan(ranks=2, attention=True, router='legacy')
    api.instance.distributed_servers.sglang_routing_plan = plan
    payload = api.instance.model_dump(mode='json')
    payload['distributed_servers'].pop('smg_create_attempt', None)
    payload['distributed_servers'].pop('sglang_routing_plan')
    claim = {'restart_count': 0, 'smg_create_attempt': 0}
    path = '/model-instances/7/workload-report'
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        first = await client.put(path, json=claim)
        assert first.status_code == 200, first.text
        assert first.json()['distributed_servers']['smg_create_attempt'] == 0
        assert (await client.put(path, json=claim)).status_code == 409
        assert (await client.put('/model-instances/7', json=payload)).status_code == 200
        payload['distributed_servers']['sglang_routing_plan'] = {
            **plan.model_dump(),
            'ranks': 4,
        }
        assert (await client.put('/model-instances/7', json=payload)).status_code == 409
        payload['distributed_servers'].pop('sglang_routing_plan')
        payload['distributed_servers']['smg_create_attempt'] = 1
        assert (await client.put('/model-instances/7', json=payload)).status_code == 409
    tasks = api.instance.distributed_servers.workloads
    assert (await put(api, tasks)).status_code == 200
    assert api.instance.distributed_servers.smg_create_attempt == 0
    assert api.instance.distributed_servers.sglang_routing_plan == plan


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'message,expected',
    [
        ('SMG creation is blocked. Upgrade the Server to support Router attempts.', ''),
        ('Engine diagnostic', 'Engine diagnostic'),
    ],
)
async def test_smg_create_claim_clears_only_upgrade_message(
    report_api, message, expected
):
    api = report_api
    api.instance.state = ModelInstanceStateEnum.STARTING
    api.instance.state_message = message
    api.instance.distributed_servers.workloads = [
        _sg_component(api_port=40000, dp_size=2),
        _sg_component('sglang_smg', api_port=40001, metrics_port=40002),
    ]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put(
            '/model-instances/7/workload-report',
            json={'restart_count': 0, 'smg_create_attempt': 0},
        )
    assert response.status_code == 200, response.text
    assert response.json()['state_message'] == expected
    assert api.instance.state == ModelInstanceStateEnum.STARTING


@pytest.mark.parametrize(
    'changed',
    [
        'generation',
        'attempt',
        'owner',
        'stop',
        'drain',
        'running',
        'instance_running',
        'instance_error',
        'instance_stop',
        'deleted',
    ],
)
def test_smg_create_claim_requires_current_pending_attempt(report_api, changed):
    api = report_api
    api.instance.state = ModelInstanceStateEnum.STARTING
    smg = _sg_component('sglang_smg', api_port=40001, metrics_port=40002)
    api.instance.distributed_servers.workloads = [
        _sg_component(api_port=40000, dp_size=2),
        smg,
    ]
    if changed == 'generation':
        api.instance.restart_count = 1
    elif changed == 'attempt':
        smg.component.attempt = 1
    elif changed == 'owner':
        api.ctx.user.worker.id = 2
    elif changed == 'stop':
        smg.component.stop_requested = True
    elif changed == 'drain':
        api.instance.draining_since = datetime.now(timezone.utc)
    elif changed == 'instance_running':
        api.instance.state = ModelInstanceStateEnum.RUNNING
    elif changed == 'instance_error':
        api.instance.state = ModelInstanceStateEnum.ERROR
    elif changed == 'instance_stop':
        api.instance.distributed_servers.stop_requested = True
    elif changed == 'deleted':
        api.instance.deleted_at = datetime.now(timezone.utc)
    else:
        smg.state = ModelInstanceWorkloadStateEnum.RUNNING
    with pytest.raises(ConflictException):
        routes._merge_workload_report(
            api.instance,
            api.ctx,
            ModelInstanceMemberReport(restart_count=0, smg_create_attempt=0),
        )
    assert api.instance.distributed_servers.smg_create_attempt is None


@pytest.mark.parametrize(
    'change', ['attempt', 'stop', 'missing_engine', 'secondary_smg', 'primary_headless']
)
def test_first_component_report_rejects_invalid_local_contract(report_api, change):
    items = [
        _sg_component(api_port=40000, dp_size=4),
        _sg_component('sglang_smg', api_port=40001, metrics_port=40002),
    ]
    if change == 'attempt':
        items[1].component.attempt = 1
    elif change == 'stop':
        items[1].component.stop_requested = True
        with pytest.raises(ValidationError):
            ModelInstanceMemberReport(
                restart_count=0, workloads=[item.model_dump() for item in items]
            )
        return
    elif change == 'missing_engine':
        items.pop(0)
    elif change == 'secondary_smg':
        report_api.ctx.user.worker.id = 2
        for item in items:
            item.worker_id = 2
    else:
        items[0] = _sg_component()
    with pytest.raises((BadRequestException, ConflictException)):
        routes._merge_workload_report(
            report_api.instance,
            report_api.ctx,
            worker_workload_report(
                report_api.instance, report_api.ctx.user.worker.id, items
            ),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'backend,parameters,expected',
    [
        ('SGLang', ['--dp=4'], 200),
        ('vendor-sglang', ['--dp=4'], 200),
        ('unbound-sglang', ['--dp=4'], 400),
        ('vLLM', ['--dp=4'], 400),
        ('SGLang', ['--tp=4'], 400),
        ('SGLang', ['--dp=2'], 400),
        ('SGLang', ['--dp=bad'], 400),
    ],
)
async def test_first_component_registration_checks_model_and_reserved_ports(
    report_api, monkeypatch, backend, parameters, expected
):
    from gpustack.schemas.inference_backend import InferenceBackend

    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend=backend,
        owner_principal_id=report_api.instance.owner_principal_id,
        backend_parameters=parameters,
    )
    monkeypatch.setattr(routes.Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(
        InferenceBackend,
        'one_by_fields',
        AsyncMock(
            side_effect=lambda _, fields: (
                InferenceBackend(
                    backend_name=backend, backend_family=BackendEnum.SGLANG
                )
                if backend == 'vendor-sglang'
                and fields['owner_principal_id'] == model.owner_principal_id
                else None
            )
        ),
    )
    report_api.instance.port = 40000
    report_api.instance.ports = [40000, 40001, 40002]
    items = [
        _sg_component(api_port=40000, dp_size=4).model_dump(mode='json'),
        _sg_component('sglang_smg', api_port=40001, metrics_port=40002).model_dump(
            mode='json'
        ),
    ]
    response = await put(report_api, items)
    assert response.status_code == expected, response.text


@pytest.mark.parametrize(
    'change',
    ['name', 'owner', 'kind', 'api', 'metrics', 'dp', 'terminal', 'drop_engine'],
)
def test_component_registered_identity_is_immutable(report_api, change):
    items = [
        _sg_component(api_port=40000, dp_size=4),
        _sg_component('sglang_smg', api_port=40001, metrics_port=40002),
    ]
    report_api.instance.distributed_servers.workloads = items
    report_api.instance.distributed_servers.orchestration_mode = (
        "managed"
        if report_api.instance.distributed_servers.workloads is not None
        else "legacy"
    )
    payload = [item.model_copy(deep=True) for item in items]
    if change == 'name':
        payload[1].name = 'replacement'
    elif change == 'owner':
        payload[1].worker_id = 2
    elif change == 'kind':
        payload[1] = _sg_component(worker_id=1)
    elif change == 'api':
        payload[1].component.api_port = 41000
    elif change == 'metrics':
        payload[1].component.metrics_port = 41001
    elif change == 'dp':
        payload[0].component.dp_size = 8
    elif change == 'terminal':
        items[1].state = 'failed'
        payload[1].state = 'running'
    else:
        payload.pop(0)
    with pytest.raises((ConflictException, routes.ForbiddenException, ValidationError)):
        routes._merge_workload_report(
            report_api.instance,
            report_api.ctx,
            worker_workload_report(
                report_api.instance, report_api.ctx.user.worker.id, payload
            ),
        )


def test_component_json_keeps_legacy_stop_exclusive_and_readiness_strict():
    from gpustack.schemas.models import ModelInstanceWorkload

    item = _sg_component(api_port=40000, dp_size=4)
    with pytest.raises(ValidationError):
        ModelInstanceWorkload.model_validate(
            {
                **item.model_dump(),
                'component': {**item.component.model_dump(), 'ready': True},
            }
        )
    guard = {
        'token': '00000000-0000-0000-0000-000000000001',
        'restart_count': 0,
        'worker_ids': [1],
        'worker_principal_ids': {'1': 10},
    }
    with pytest.raises(ValidationError, match="legacy stop guard"):
        DistributedServers(workloads=[item], legacy_stop=guard)


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['foreign_org', 'foreign_cluster', 'missing'])
async def test_dashboard_rejects_invisible_instances_before_grafana_lookup(
    report_api, monkeypatch, case
):
    api = report_api
    if case == 'foreign_org':
        api.ctx.user.kind = PrincipalType.USER
        api.ctx.current_principal_id = 10
        api.ctx.scoped_cluster_id = None
        api.instance.owner_principal_id = 99
    elif case == 'foreign_cluster':
        api.ctx.scoped_cluster_id = 2
    else:
        api.lookup.return_value = None
    config = MagicMock(
        side_effect=AssertionError('Grafana lookup before authorization')
    )
    cluster = AsyncMock()
    monkeypatch.setattr(routes, 'get_global_config', config)
    monkeypatch.setattr(routes.Cluster, 'one_by_id', cluster)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.get(f'/model-instances/{api.instance.id}/dashboard')
    assert response.status_code == 404
    assert response.json()['message'] == 'Model instance not found'
    assert 'location' not in response.headers
    config.assert_not_called()
    cluster.assert_not_awaited()
    routes.Model.one_by_id.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['own_org', 'platform_admin', 'scoped_system'])
async def test_dashboard_preserves_visible_instance_redirect(
    report_api, monkeypatch, case
):
    from urllib.parse import parse_qs, urlsplit

    api = report_api
    api.instance.owner_principal_id = 99
    api.ctx.scoped_cluster_owner_id = 99
    api.instance.model_name = 'model /a'
    if case == 'own_org':
        api.ctx.user.kind = PrincipalType.USER
        api.ctx.current_principal_id = 99
        api.ctx.scoped_cluster_id = None
    elif case == 'platform_admin':
        api.ctx.user.kind = PrincipalType.USER
        api.ctx.is_platform_admin = True
        api.ctx.scoped_cluster_id = None
    cfg = SimpleNamespace(
        grafana_url='http://grafana:3000',
        grafana_model_dashboard_uid='gpustack-model',
        get_grafana_url=lambda: 'http://grafana:3000',
    )
    monkeypatch.setattr(routes, 'get_global_config', lambda: cfg)
    monkeypatch.setattr(
        routes.Cluster,
        'one_by_id',
        AsyncMock(return_value=SimpleNamespace(name='cluster /a')),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.get(f'/model-instances/{api.instance.id}/dashboard')
    assert response.status_code == 302
    location = urlsplit(response.headers['location'])
    assert location.netloc == 'grafana:3000'
    assert location.path == '/d/gpustack-model/gpustack-model'
    from gpustack.utils.grafana import model_dashboard_scope_params

    expected = model_dashboard_scope_params(
        cluster_id=1,
        model_id=1,
        model_instance_id=api.instance.id,
        restart_count=api.instance.restart_count or 0,
        cluster_name='cluster /a',
        model_name='model /a',
        model_instance_name='instance',
    )
    expected['var-gpustack_base_url'] = 'http://test'
    assert parse_qs(location.query, keep_blank_values=True) == {
        key: [value] for key, value in expected.items()
    }


@pytest.mark.asyncio
async def test_visible_dashboard_keeps_missing_grafana_configuration_error(
    report_api, monkeypatch
):
    monkeypatch.setattr(
        routes,
        'get_global_config',
        lambda: SimpleNamespace(get_grafana_url=lambda: None),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=report_api.app), base_url='http://test'
    ) as client:
        response = await client.get(
            f'/model-instances/{report_api.instance.id}/dashboard'
        )
    assert response.status_code == 500
    assert 'Grafana dashboard settings are not configured' in response.text


@pytest.mark.parametrize(
    'fields',
    [
        {'router_version': '0.3.2'},
        {'image': '   '},
        {'image': '', 'router_version': '0.3.2'},
        {'image': '   ', 'router_version': '0.3.2'},
        {'image': 'runner-image', 'router_version': 'unknown'},
    ],
)
def test_engine_component_image_evidence_rejects_invalid_values(fields):
    with pytest.raises(ValidationError):
        _sg_component(api_port=40000, dp_size=4, **fields)


def test_engine_component_image_evidence_is_optional_and_never_on_cpu():
    assert _sg_component().component.image is None
    item = _sg_component(
        api_port=40000, dp_size=4, image='selected-image', router_version='0.3.2'
    )
    assert item.component.image == 'selected-image'
    with pytest.raises(ValidationError):
        _sg_component(
            'sglang_smg',
            api_port=40001,
            metrics_port=40002,
            image='selected-image',
            router_version='0.3.2',
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'router_version,metrics_port', [(None, 40002), ('0.3.2', 40002), ('0.1.0', None)]
)
async def test_engine_registration_persists_image_with_optional_router_version(
    report_api, monkeypatch, router_version, metrics_port
):
    api = report_api
    native = router_version == '0.1.0'
    image = 'gpustack/runner:cuda13.0-sglang1.0.0' if native else 'vendor/sglang:ppu'
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        image_name=None if native else image,
        backend_version='1.0.0' if native else None,
        owner_principal_id=api.instance.owner_principal_id,
        backend_parameters=['--dp=4'],
    )
    monkeypatch.setattr(routes.Model, 'one_by_id', AsyncMock(return_value=model))
    api.instance.port = 40000
    api.instance.ports = [40000, 40001] + ([metrics_port] if metrics_port else [])
    items = [
        _sg_component(
            api_port=40000, dp_size=4, image=image, router_version=router_version
        ).model_dump(mode='json'),
        _sg_component(
            'sglang_smg', api_port=40001, metrics_port=metrics_port
        ).model_dump(mode='json'),
    ]
    response = await put(api, items)
    assert response.status_code == 200, response.text
    engine, smg = api.instance.distributed_servers.workloads
    assert engine.component.image == image
    assert engine.component.router_version == router_version
    assert smg.component.metrics_port == metrics_port


@pytest.mark.parametrize('change', ['image', 'version', 'erase'])
@pytest.mark.parametrize('router_version', [None, '0.3.2'])
def test_registered_engine_image_evidence_is_immutable(
    report_api, change, router_version
):
    items = [
        _sg_component(
            api_port=40000,
            dp_size=4,
            image='selected-image',
            router_version=router_version,
        ),
        _sg_component('sglang_smg', api_port=40001, metrics_port=40002),
    ]
    report_api.instance.distributed_servers.workloads = items
    report_api.instance.distributed_servers.orchestration_mode = (
        "managed"
        if report_api.instance.distributed_servers.workloads is not None
        else "legacy"
    )
    payload = [item.model_copy(deep=True) for item in items]
    if change == 'image':
        payload[0].component.image = 'different-image'
    elif change == 'version':
        payload[0].component.router_version = (
            '0.3.2' if router_version is None else None
        )
    else:
        payload[0].component.image = payload[0].component.router_version = None
    with pytest.raises(ConflictException):
        routes._merge_workload_report(
            report_api.instance,
            report_api.ctx,
            worker_workload_report(
                report_api.instance, report_api.ctx.user.worker.id, payload
            ),
        )
    assert items[0].component.image == 'selected-image'
    assert items[0].component.router_version == router_version


@pytest.fixture
def dashboard_api(report_api, monkeypatch):
    api = report_api
    api.cfg = SimpleNamespace(
        grafana_url='https://grafana.example/base',
        grafana_model_dashboard_uid='gpustack-model',
        server_external_url='https://gpu.example/stack',
        get_grafana_url=lambda: 'https://grafana.example/base',
    )
    monkeypatch.setattr(routes, 'get_global_config', lambda: api.cfg)
    monkeypatch.setattr(
        routes.Cluster,
        'one_by_id',
        AsyncMock(return_value=SimpleNamespace(name='cluster /a')),
    )
    return api


async def _dashboard_get(api, params=None):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        return await client.get(
            f'/model-instances/{api.instance.id}/dashboard', params=params
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'params', [{'dp_rank': 'bad'}, {'component': 'bad'}, {'attempt': 'bad'}]
)
@pytest.mark.parametrize('invisible', ['org', 'cluster', 'missing'])
async def test_dashboard_visibility_precedes_raw_target_syntax(
    dashboard_api, monkeypatch, params, invisible
):
    api = dashboard_api
    if invisible == 'org':
        api.ctx.user.kind = PrincipalType.USER
        api.ctx.current_principal_id = 99
        api.ctx.scoped_cluster_id = None
        api.instance.owner_principal_id = 77
    elif invisible == 'missing':
        api.lookup.return_value = None
    else:
        api.ctx.scoped_cluster_id = 2
    config = MagicMock(
        side_effect=AssertionError('configuration read before visibility')
    )
    monkeypatch.setattr(routes, 'get_global_config', config)
    response = await _dashboard_get(api, params)
    assert response.status_code == 404
    config.assert_not_called()
    api.lookup.assert_awaited_once_with(api.session, api.instance.id, refresh=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'params',
    [
        {'dp_rank': 'bad'},
        {'dp_rank': '-1'},
        {'worker_id': '0'},
        {'restart_count': ''},
        {'attempt': 'true'},
        {'component': 'other'},
        {'component': 'sglang_engine', 'attempt': '0'},
        {'component': 'sglang_smg', 'dp_rank': '0'},
        {'attempt': '0'},
    ],
)
async def test_dashboard_bad_target_syntax_precedes_config(
    dashboard_api, monkeypatch, params
):
    config = MagicMock(
        side_effect=AssertionError('configuration read before target syntax')
    )
    monkeypatch.setattr(routes, 'get_global_config', config)
    response = await _dashboard_get(dashboard_api, params)
    assert response.status_code == 400
    config.assert_not_called()


@pytest.mark.asyncio
async def test_dashboard_empty_manifest_uses_current_identity_and_fixed_server_base(
    dashboard_api,
):
    from urllib.parse import parse_qs, urlsplit
    from gpustack.utils.grafana import model_dashboard_scope_params

    api = dashboard_api
    api.instance.restart_count = 3
    response = await _dashboard_get(api)
    assert response.status_code == 302
    actual = parse_qs(
        urlsplit(response.headers['location']).query, keep_blank_values=True
    )
    expected = model_dashboard_scope_params(
        cluster_id=1,
        model_id=1,
        model_instance_id=7,
        restart_count=3,
        cluster_name='cluster /a',
        model_name=api.instance.model_name,
        model_instance_name=api.instance.name,
    )
    expected['var-gpustack_base_url'] = 'https://gpu.example/stack'
    assert actual == {key: [value] for key, value in expected.items()}
    assert actual['var-scope_legacy_enabled'] == ['0']
    assert actual['var-scope_source_kind'] == ['".*"']
    api.lookup.assert_awaited_once_with(api.session, 7, refresh=True)


def _dashboard_sg(api):
    from gpustack.schemas.models import ModelInstanceWorkload

    api.instance.restart_count = 3
    api.instance.state = ModelInstanceStateEnum.STARTING
    api.instance.distributed_servers.workloads = [
        ModelInstanceWorkload(
            name='engine /a',
            worker_id=1,
            state='failed',
            component=dict(kind='sglang_engine', api_port=41000, dp_size=4),
        ),
        ModelInstanceWorkload(
            name='smg /b',
            worker_id=1,
            state='pending',
            component=dict(
                kind='sglang_smg', api_port=41002, metrics_port=41003, attempt=2
            ),
        ),
        ModelInstanceWorkload(
            name='headless',
            worker_id=2,
            state='pending',
            component=dict(kind='sglang_engine'),
        ),
    ]
    api.instance.distributed_servers.orchestration_mode = "managed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'params,kind,name,rank,attempt',
    [
        ({'dp_rank': '3'}, 'sglang_engine', 'engine /a', 3, None),
        ({'component': 'sglang_engine'}, 'sglang_engine', 'engine /a', None, None),
        ({'component': 'sglang_smg'}, 'sglang_smg', 'smg /b', None, 2),
        ({'component': 'sglang_smg', 'attempt': '2'}, 'sglang_smg', 'smg /b', None, 2),
    ],
)
async def test_dashboard_selects_registered_sg_sources_without_ready_gate(
    dashboard_api, params, kind, name, rank, attempt
):
    from urllib.parse import parse_qs, urlsplit
    from gpustack.utils.grafana import model_dashboard_scope_params

    api = dashboard_api
    _dashboard_sg(api)
    response = await _dashboard_get(api, params)
    assert response.status_code == 302
    actual = parse_qs(
        urlsplit(response.headers['location']).query, keep_blank_values=True
    )
    expected = model_dashboard_scope_params(
        cluster_id=1,
        model_id=1,
        model_instance_id=7,
        restart_count=3,
        source_kind=kind,
        source_name=name,
        worker_id=1,
        dp_rank=rank,
        component_attempt=attempt,
        cluster_name='cluster /a',
        model_name=api.instance.model_name,
        model_instance_name=api.instance.name,
    )
    expected['var-gpustack_base_url'] = 'https://gpu.example/stack'
    assert actual == {key: [value] for key, value in expected.items()}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'params',
    [
        {'restart_count': '2'},
        {'dp_rank': '4'},
        {'component': 'sglang_smg', 'attempt': '1'},
        {'worker_id': '2'},
        {'worker_id': '99'},
        {'component': 'sglang_engine', 'worker_id': '2'},
    ],
)
async def test_dashboard_rejects_stale_rank_attempt_and_headless_owner_before_config(
    dashboard_api, monkeypatch, params
):
    api = dashboard_api
    _dashboard_sg(api)
    config = MagicMock(
        side_effect=AssertionError('configuration before target binding')
    )
    monkeypatch.setattr(routes, 'get_global_config', config)
    response = await _dashboard_get(api, params)
    assert response.status_code == 404
    config.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['missing', 'deleted', 'cluster', 'id', 'unreachable'])
async def test_dashboard_owner_binding_is_fresh_and_not_worker_health(
    dashboard_api, monkeypatch, case
):
    api = dashboard_api
    _dashboard_sg(api)
    worker = SimpleNamespace(
        id=1, cluster_id=1, deleted_at=None, state='unreachable', unreachable=True
    )
    if case == 'missing':
        worker = None
    elif case == 'deleted':
        worker.deleted_at = datetime.now(timezone.utc)
    elif case == 'cluster':
        worker.cluster_id = 2
    elif case == 'id':
        worker.id = 2
    fresh = AsyncMock(return_value=worker)
    monkeypatch.setattr(routes.Worker, 'one_by_id', fresh)
    if case != 'unreachable':
        monkeypatch.setattr(
            routes,
            'get_global_config',
            MagicMock(side_effect=AssertionError('configuration before owner binding')),
        )
    response = await _dashboard_get(api, {'dp_rank': '0'})
    assert response.status_code == (302 if case == 'unreachable' else 404)
    fresh.assert_awaited_once_with(api.session, 1, refresh=True)


@pytest.mark.asyncio
async def test_dashboard_vllm_rank_binds_global_main_owner(dashboard_api, monkeypatch):
    from urllib.parse import parse_qs, urlsplit

    api = dashboard_api
    api.instance.restart_count = 3
    api.instance.distributed_servers.workloads = [
        routes.ModelInstanceWorkload.model_validate(
            new_model_instance_workload(
                worker_id=2,
                name='global-worker2',
                state='failed',
                dp_rank_placements=[
                    dict(
                        dp_rank=5,
                        node_rank=0,
                        gpu_indexes=[0],
                        api_port=41005,
                        ready=False,
                    )
                ],
            )
        ),
    ]
    api.instance.distributed_servers.orchestration_mode = "managed"
    worker = SimpleNamespace(id=2, cluster_id=1, deleted_at=None)
    fresh = AsyncMock(return_value=worker)
    monkeypatch.setattr(routes.Worker, 'one_by_id', fresh)
    response = await _dashboard_get(api, {'dp_rank': '5', 'worker_id': '2'})
    assert response.status_code == 302
    scope = parse_qs(
        urlsplit(response.headers['location']).query, keep_blank_values=True
    )
    assert scope['var-scope_source_kind'] == ['"^vllm_engine$"']
    assert scope['var-scope_source_name'] == ['"^global-worker2/main-5$"']
    assert scope['var-scope_worker_id'] == ['"2"']
    assert scope['var-scope_endpoint_dp_rank'] == ['"5"']
    assert scope['var-scope_scheduler_dp_rank'] == ['".*"']
    assert (
        await _dashboard_get(api, {'dp_rank': '5', 'worker_id': '1'})
    ).status_code == 404
    assert (await _dashboard_get(api, {'dp_rank': '0'})).status_code == 404
    assert (
        await _dashboard_get(api, {'component': 'sglang_engine'})
    ).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'params',
    [
        None,
        {'restart_count': '0'},
        {'component': 'sglang_smg'},
        {'dp_rank': '0'},
        {'worker_id': '1'},
    ],
)
async def test_dashboard_empty_manifest_does_not_invent_source(dashboard_api, params):
    api = dashboard_api
    response = await _dashboard_get(api, params)
    assert response.status_code == (
        302 if params in (None, {'restart_count': '0'}) else 404
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'params',
    [
        None,
        {'restart_count': '0'},
        {'dp_rank': '0'},
        {'worker_id': '1'},
        {'component': 'sglang_smg'},
    ],
)
async def test_dashboard_legacy_only_preserves_no_target_query(dashboard_api, params):
    from urllib.parse import parse_qs, urlsplit

    api = dashboard_api
    api.instance.distributed_servers = None
    response = await _dashboard_get(api, params)
    assert response.status_code == (302 if params is None else 404)
    if params is None:
        scope = parse_qs(
            urlsplit(response.headers['location']).query, keep_blank_values=True
        )
        assert scope['var-scope_legacy_enabled'] == ['1']
        assert scope['var-scope_restart_count'] == ['".*"']
        assert scope['var-scope_source_kind'] == ['".*"']
        assert scope['var-scope_worker_id'] == ['".*"']


@pytest.mark.asyncio
@pytest.mark.parametrize('params', [None, {'worker_id': '1'}])
async def test_dashboard_whole_instance_and_owner_views_do_not_pick_arbitrary_source(
    dashboard_api, params
):
    from urllib.parse import parse_qs, urlsplit

    api = dashboard_api
    _dashboard_sg(api)
    response = await _dashboard_get(api, params)
    assert response.status_code == 302
    scope = parse_qs(
        urlsplit(response.headers['location']).query, keep_blank_values=True
    )
    for name in (
        'source_kind',
        'source_name',
        'endpoint_dp_rank',
        'scheduler_dp_rank',
        'component_attempt',
    ):
        assert scope[f'var-scope_{name}'] == ['".*"']
    assert scope['var-scope_worker_id'] == (['"1"'] if params else ['".*"'])
    assert scope['var-scope_restart_count'] == ['"3"']


@pytest.mark.asyncio
@pytest.mark.parametrize('cached', [True, False])
async def test_dashboard_current_identity_never_uses_cached_row(
    dashboard_api, monkeypatch, cached
):
    api = dashboard_api
    _dashboard_sg(api)
    old = api.instance.model_copy(deep=True)
    old.restart_count = 2
    stale = AsyncMock(return_value=old if cached else None)

    async def lookup(*args, refresh=False, **kwargs):
        if refresh:
            return await api.lookup(*args, refresh=True, **kwargs)
        return await stale(*args, **kwargs)

    monkeypatch.setattr(routes.ModelInstance, 'one_by_id', lookup)
    assert (await _dashboard_get(api, {'restart_count': '2'})).status_code == 404
    stale.assert_not_awaited()
    api.lookup.assert_awaited_once_with(api.session, api.instance.id, refresh=True)


@pytest.mark.asyncio
async def test_dashboard_special_names_and_server_origin_are_encoded_once(
    dashboard_api,
):
    from urllib.parse import parse_qs, urlsplit
    from gpustack.utils.grafana import model_dashboard_scope_params

    api = dashboard_api
    _dashboard_sg(api)
    api.instance.name = '实例 "a"/x\\y&z%$.*'
    api.instance.model_name = 'model +(a)[b]'
    api.instance.distributed_servers.workloads[0].name = '引擎\\"/a&%$.*'
    api.cfg.server_external_url = None
    response = await _dashboard_get(
        api,
        {'dp_rank': '1', 'host': 'evil.example', 'port': '1', 'query': 'or vector(0)'},
    )
    assert response.status_code == 302
    location = urlsplit(response.headers['location'])
    assert location.netloc == 'grafana.example'
    expected = model_dashboard_scope_params(
        cluster_id=1,
        model_id=1,
        model_instance_id=7,
        restart_count=3,
        source_kind='sglang_engine',
        source_name=api.instance.distributed_servers.workloads[0].name,
        worker_id=1,
        dp_rank=1,
        cluster_name='cluster /a',
        model_name=api.instance.model_name,
        model_instance_name=api.instance.name,
    )
    expected['var-gpustack_base_url'] = 'http://test'
    assert parse_qs(location.query, keep_blank_values=True) == {
        key: [value] for key, value in expected.items()
    }


@pytest.mark.asyncio
async def test_dashboard_valid_registered_source_keeps_missing_config_error(
    dashboard_api, monkeypatch
):
    api = dashboard_api
    _dashboard_sg(api)
    monkeypatch.setattr(
        routes,
        'get_global_config',
        lambda: SimpleNamespace(get_grafana_url=lambda: None),
    )
    response = await _dashboard_get(api, {'component': 'sglang_smg', 'attempt': '2'})
    assert response.status_code == 500
    assert 'Grafana dashboard settings are not configured' in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize('caller', ['own_org', 'platform_admin', 'scoped_system'])
async def test_dashboard_source_owner_binding_preserves_tenant_visibility(
    dashboard_api, monkeypatch, caller
):
    api = dashboard_api
    _dashboard_sg(api)
    api.instance.owner_principal_id = 99
    api.ctx.scoped_cluster_owner_id = 99
    if caller == 'own_org':
        api.ctx.user.kind = PrincipalType.USER
        api.ctx.current_principal_id = 99
        api.ctx.scoped_cluster_id = None
    elif caller == 'platform_admin':
        api.ctx.user.kind = PrincipalType.USER
        api.ctx.is_platform_admin = True
        api.ctx.scoped_cluster_id = None
    worker = SimpleNamespace(
        id=1, cluster_id=1, deleted_at=None, system_principal_id=77
    )
    monkeypatch.setattr(routes.Worker, 'one_by_id', AsyncMock(return_value=worker))
    assert (
        await _dashboard_get(api, {'component': 'sglang_engine'})
    ).status_code == 302


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_requested", [False, True])
async def test_snapshot_cannot_forge_or_clear_server_stop_release(
    report_api, stop_requested
):
    api = report_api
    assert (await put(api)).status_code == 200
    payload = api.instance.model_dump(mode="json")
    api.instance.distributed_servers.stop_requested = stop_requested
    payload["distributed_servers"]["stop_requested"] = not stop_requested
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)
    assert response.status_code == (200 if stop_requested else 409), response.text
    assert api.instance.distributed_servers.stop_requested == stop_requested


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'intent',
    [
        {'stop_requested': True},
        {'smg_create_attempt': 0},
        {'sglang_routing_plan': {'ranks': 2, 'attention': True, 'router': 'native'}},
        {'group_recovery': False},
        {'group_recovery': True},
        {'router_cpu_rejection': {'worker_ids': [1], 'message': 'OutOfcpu'}},
    ],
)
async def test_create_cannot_supply_server_recovery_intent(report_api, intent):
    api = report_api
    api.ctx.user.kind = PrincipalType.USER
    api.ctx.is_platform_admin = True
    api.ctx.scoped_cluster_id = None
    payload = api.instance.model_dump(mode="json")
    payload["distributed_servers"]["workloads"] = None
    payload['distributed_servers'].update(intent)
    payload['distributed_servers']['orchestration_mode'] = 'legacy'
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.post("/model-instances", json=payload)
    assert response.status_code == 400, response.text


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['POST', 'PUT'])
async def test_external_requests_cannot_claim_router_recovery_names(report_api, method):
    api = report_api
    if method == 'POST':
        api.ctx.user.kind = PrincipalType.USER
        api.ctx.is_platform_admin = True
        api.ctx.scoped_cluster_id = None
    payload = api.instance.model_dump(mode='json')
    payload['name'] = 'router-7-1-rr'
    payload['distributed_servers'] = None
    path = '/model-instances' if method == 'POST' else '/model-instances/7'
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.request(method, path, json=payload)

    assert response.status_code == 400, response.text
    assert response.json()['message'] == 'Router recovery workload names are reserved'
    api.service.update.assert_not_awaited()


@pytest.fixture
def router_report_api(report_api, monkeypatch):
    from gpustack.schemas.models import ComputedResourceClaim
    from gpustack.server.services import ModelInstanceService

    api = report_api
    row = api.instance
    row.role = 'router'
    row.state = ModelInstanceStateEnum.STARTING
    row.distributed_servers = DistributedServers()
    row.port = 40000
    row.ports = [40000]
    row.computed_resource_claim = ComputedResourceClaim(ram=1024, cpu_millicores=2000)
    api.session.get.side_effect = None
    api.session.get.return_value = SimpleNamespace(
        id=1,
        cluster_id=1,
        system_principal_id=10,
        deleted_at=None,
        state='ready',
        unreachable=False,
        status=WorkerStatus(supports_router_cpu_recovery=True),
    )
    model = new_model(1, 'test', huggingface_repo_id='org/repo', cluster_id=1)
    model.replicas = 1
    model.restart_on_error = True
    monkeypatch.setattr(routes.Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(
        routes.Worker,
        'all_by_fields',
        AsyncMock(
            return_value=[
                SimpleNamespace(
                    id=1,
                    name='worker-1',
                    ip='10.0.0.1',
                    advertise_address=None,
                    ifname='eth0',
                )
            ]
        ),
    )
    monkeypatch.setattr(
        routes.ModelInstance, 'all_by_field', AsyncMock(return_value=[row])
    )
    api.session.commit = AsyncMock()
    service = ModelInstanceService(api.session)
    api.service.prepare_router_cpu_recovery = service.prepare_router_cpu_recovery
    monkeypatch.setattr(ModelInstanceService, 'update', api.service.update)
    api.model = model
    return api


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'change, expected',
    [
        ({}, 200),
        ({'restart_count': 2}, 409),
        ({'state': ModelInstanceStateEnum.STARTING}, 409),
        ({'worker_id': 2}, 409),
        ({'name': 'replacement'}, 409),
    ],
)
async def test_periodic_health_failure_only_updates_the_observed_running_round(
    report_api, change, expected
):
    api = report_api
    row = api.instance
    row.distributed_servers = None
    row.restart_count = 1
    row.state = ModelInstanceStateEnum.RUNNING
    payload = row.model_dump(mode='json')
    payload.update(state='error', state_message='Inference health check failed.')
    for key, value in change.items():
        setattr(row, key, value)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)

    assert response.status_code == expected, response.text
    api.lookup.assert_awaited_once_with(api.session, 7, for_update=True, refresh=True)
    if expected == 200:
        assert row.state == ModelInstanceStateEnum.ERROR
    else:
        api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['initializing', 'error'])
async def test_conductor_snapshot_preserves_scheduler_cpu_claim(
    router_report_api, state
):
    api = router_report_api
    row = api.instance
    row.role = 'kv-conductor'
    row.state = ModelInstanceStateEnum.SCHEDULED
    row.group_id = None
    payload = row.model_dump(mode='json')
    payload['state'] = state
    payload['computed_resource_claim']['cpu_millicores'] = 1000

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)

    assert response.status_code == 200, response.text
    assert row.state == ModelInstanceStateEnum(state)
    assert row.computed_resource_claim.cpu_millicores == 2000


@pytest.mark.asyncio
@pytest.mark.parametrize('subordinate_workers', [None, []], ids=['null', 'empty-list'])
@pytest.mark.parametrize('state', ['starting', 'running', 'unreachable'])
@pytest.mark.parametrize(
    'restart_on_error, supports_recovery',
    [(True, True), (True, False), (True, None), (False, True)],
)
async def test_router_cpu_rejection_waits_for_stop_before_requeuing(
    router_report_api, restart_on_error, supports_recovery, subordinate_workers, state
):
    from gpustack.server.controllers import ModelController

    api = router_report_api
    api.model.restart_on_error = restart_on_error
    row = api.instance
    previous_name = row.name
    row.state = ModelInstanceStateEnum(state)
    row.distributed_servers.subordinate_workers = subordinate_workers
    if state == 'starting':
        row.distributed_servers.router_cpu_rejection = RouterCPURejection(
            worker_ids=[2], message='Earlier rejection'
        )
    api.session.get.return_value.status = (
        None
        if supports_recovery is None
        else (
            WorkerStatus(supports_router_cpu_recovery=True)
            if supports_recovery
            else WorkerStatus()
        )
    )

    payload = row.model_dump(mode='json')
    # A legacy Worker may not know the CPU field in the JSON claim.
    payload['computed_resource_claim'].pop('cpu_millicores')
    payload.update(
        state='error',
        state_message=(
            "Pod was rejected: Node didn't have enough resource: cpu, "
            "requested: 2000, used: 6575, capacity: 8000"
        ),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)
        assert response.status_code == 200, response.text
        assert row.worker_id == 1
        assert row.name == previous_name
        assert row.state == ModelInstanceStateEnum.ERROR
        assert row.state_message == f"OutOfcpu: {payload['state_message']}"
        assert row.computed_resource_claim.cpu_millicores == 2000
        guard = row.distributed_servers.legacy_stop
        if not restart_on_error or not supports_recovery:
            assert guard is None
            if restart_on_error:
                restart = row.model_dump(mode='json')
                restart.update(state='scheduled', state_message='', restart_count=1)
                assert (
                    await client.put('/model-instances/7', json=restart)
                ).status_code == 200
                assert row.state == ModelInstanceStateEnum.SCHEDULED
                assert row.worker_id == 1
                assert row.name == previous_name
            return
        assert guard.worker_ids == [1]

        api.service.update.reset_mock()
        assert (await client.put('/model-instances/7', json=payload)).status_code == 200
        api.service.update.assert_not_awaited()

        # Verify the controller observes both the failure and its stop ACK.
        await ModelController._sync_managed_model_instances(
            None, api.session, api.model
        )
        assert row.worker_id == 1 and row.restart_count == 0
        assert row.name == previous_name
        stale = {**payload, 'state': 'scheduled', 'restart_count': 1}
        assert (await client.put('/model-instances/7', json=stale)).status_code == 409
        response = await client.post(
            '/model-instances/7/stop-confirmation',
            json={'token': str(guard.token), 'restart_count': 0},
        )
        assert response.status_code == 200, response.text
        await ModelController._sync_managed_model_instances(
            None, api.session, api.model
        )

    assert row.state == ModelInstanceStateEnum.PENDING
    assert row.state_message.startswith('OutOfcpu:')
    assert row.restart_count == 1
    assert row.name != previous_name
    assert row.name == 'router-7-1-rr'
    assert row.worker_id is row.computed_resource_claim is row.port is row.ports is None
    assert row.distributed_servers.legacy_stop is None
    assert row.distributed_servers.router_cpu_rejection.worker_ids == (
        [1, 2] if state == 'starting' else [1]
    )
    assert row.distributed_servers.router_cpu_rejection.retry_pending


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'current_worker,current_generation,current_state',
    [
        (2, 1, 'running'),
        (1, 1, 'starting'),
        (1, 1, 'running'),
        (1, 0, 'scheduled'),
    ],
)
async def test_stale_router_cpu_report_does_not_write_instance(
    router_report_api, current_worker, current_generation, current_state
):
    api = router_report_api
    row = api.instance
    payload = row.model_dump(mode='json')
    payload.update(state='error', state_message='OutOfcpu', role=None, restart_count=0)
    row.worker_id = current_worker
    row.restart_count = current_generation
    row.state = ModelInstanceStateEnum(current_state)
    before = row.model_dump()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)

    assert response.status_code == 409, response.text
    api.session.get.assert_awaited_once()
    api.lookup.assert_awaited_once_with(api.session, 7, for_update=True, refresh=True)
    api.service.update.assert_not_awaited()
    assert row.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize('serving_path_available', [True, False])
async def test_running_router_clears_history_without_blocking_startup(
    router_report_api, serving_path_available
):
    api = router_report_api
    row = api.instance
    row.state = ModelInstanceStateEnum.SCHEDULED
    row.restart_count = 2
    row.distributed_servers.router_cpu_rejection = RouterCPURejection(
        worker_ids=[2, 3], message='OutOfcpu'
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        stale = row.model_dump(mode='json')
        stale.update(state='running', restart_count=1, distributed_servers=None)
        rejected = await client.put('/model-instances/7', json=stale)
        assert rejected.status_code == 409, rejected.text
        api.service.update.assert_not_awaited()

        for state in ('initializing', 'starting', 'running'):
            if state == 'running' and not serving_path_available:
                api.session.get.return_value.state = 'maintenance'
                api.session.get.return_value.proxy_mode = 'tunnel'
                api.session.get.return_value.proxy_address = None
            payload = row.model_dump(mode='json')
            payload.update(state=state, distributed_servers=None, state_message='')
            response = await client.put('/model-instances/7', json=payload)
            assert response.status_code == 200, response.text
            running = state == 'running' and serving_path_available
            expected = 'unreachable' if state == 'running' and not running else state
            assert row.state == expected
            history = row.distributed_servers.router_cpu_rejection
            assert (history is None) == running


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'sender, reported_worker, generation, reported_state',
    [
        pytest.param(1, 1, 1, 'starting', id='old-worker'),
        pytest.param(1, 2, 2, 'starting', id='wrong-sender'),
        pytest.param(2, 2, 1, 'starting', id='old-generation'),
        pytest.param(2, 2, 3, 'starting', id='unexpected-next-generation'),
        pytest.param(2, 2, 2, 'scheduled', id='delayed-local-restart'),
    ],
)
async def test_running_router_rejects_stale_status_without_recovery_history(
    router_report_api, sender, reported_worker, generation, reported_state
):
    api = router_report_api
    row = api.instance
    row.state = ModelInstanceStateEnum.RUNNING
    row.worker_id = 2
    row.restart_count = 2
    api.ctx.user.worker.id = sender
    before = row.model_dump()
    payload = row.model_dump(mode='json')
    payload.update(
        state=reported_state, worker_id=reported_worker, restart_count=generation
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)

    assert response.status_code == 409, response.text
    assert response.json()['reason'] == 'Conflict'
    api.service.update.assert_not_awaited()
    assert row.model_dump() == before


@pytest.mark.asyncio
async def test_active_router_worker_cannot_restore_retired_workload_name(
    router_report_api,
):
    api = router_report_api
    row = api.instance
    previous_name = row.name
    row.name = 'router-7-1-rr'
    row.restart_count = 1
    payload = row.model_dump(mode='json')
    payload.update(state='initializing', name=previous_name)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)

    assert response.status_code == 409, response.text
    assert row.name == 'router-7-1-rr'
    api.lookup.assert_awaited_once_with(api.session, 7, for_update=True, refresh=True)
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'change',
    [{'worker_id': None}, {'worker_id': 2}, {'restart_count': 0}, {'role': None}],
)
async def test_router_owner_update_cannot_change_recovery_identity(
    router_report_api, change
):
    api = router_report_api
    api.ctx.user.kind = PrincipalType.USER
    row = api.instance
    row.name = 'router-7-1-rr'
    row.restart_count = 1
    payload = row.model_dump(mode='json')
    payload.update(change)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)

    assert response.status_code == 409, response.text
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'kind, state, generation, omitted, expected',
    [
        (PrincipalType.USER, 'starting', 2, ('worker_id', 'restart_count'), 200),
        (PrincipalType.SYSTEM, 'running', 2, ('worker_id',), 200),
        (PrincipalType.SYSTEM, 'running', 2, ('worker_id', 'restart_count'), 409),
        (PrincipalType.SYSTEM, 'running', 0, ('worker_id', 'restart_count'), 200),
    ],
)
async def test_router_update_with_omitted_assignment_fields(
    router_report_api, kind, state, generation, omitted, expected
):
    api = router_report_api
    api.ctx.user.kind = kind
    row = api.instance
    row.restart_count = generation
    payload = row.model_dump(mode='json', exclude=set(omitted))
    payload.update(state=state, state_message='Updated')

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)

    assert response.status_code == expected, response.text
    assert row.worker_id == 1
    assert row.restart_count == generation
    if expected == 200:
        assert row.state == state
        assert row.state_message == 'Updated'
    else:
        api.service.update.assert_not_awaited()


@pytest.mark.parametrize('headless', [False, True])
def test_hybrid_component_reuses_existing_fields(headless):
    servers = DistributedServers(workloads=[new_hybrid_workload(headless=headless)])
    task = servers.workloads[0]
    assert task.dp_rank_placements == []
    assert task.component.ready is (None if headless else False)
    assert task.component.attempt == 0
    assert task.component.metrics_port is None


@pytest.mark.parametrize(
    'fields',
    [
        {'api_port': None},
        {'dp_size': None},
        {'dp_size': 0},
        {'metrics_port': 40001},
        {'image': 'image'},
        {'router_version': '0.3.2'},
        {'attempt': 1},
        {'stop_requested': True},
        {'last_restart_time': '2026-11-02T00:00:00Z'},
    ],
)
def test_hybrid_component_rejects_smg_or_incomplete_fields(fields):
    task = new_hybrid_workload()
    task['component'].update(fields)
    with pytest.raises(ValidationError):
        DistributedServers(workloads=[task])


@pytest.mark.parametrize('other', ['sglang_engine', 'rank', 'duplicate'])
def test_hybrid_manifest_cannot_mix_families_or_duplicate_worker(other):
    task = new_hybrid_workload()
    second = (
        _sg_component(worker_id=2)
        if other == 'sglang_engine'
        else (
            new_model_instance_workload(worker_id=2)
            if other == 'rank'
            else {**task, 'name': 'duplicate'}
        )
    )
    with pytest.raises(ValidationError):
        DistributedServers(workloads=[task, second])


@pytest.mark.asyncio
@pytest.mark.parametrize('headless', [False, True])
@pytest.mark.parametrize('backend', ['vLLM', 'vendor-vllm'])
async def test_hybrid_reports_merge_out_of_order_and_preserve_actual_apis(
    report_api, monkeypatch, headless, backend
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import BackendEnum
    from gpustack.utils.model_instance_workers import model_instance_endpoints

    if backend == 'vendor-vllm':
        monkeypatch.setattr(
            InferenceBackend,
            'one_by_fields',
            AsyncMock(
                return_value=InferenceBackend(
                    backend_name=backend, backend_family=BackendEnum.VLLM
                )
            ),
        )
    model = new_model(
        1,
        'hybrid',
        huggingface_repo_id='org/model',
        backend=backend,
        backend_parameters=[
            '--data-parallel-hybrid-lb',
            '--dp=1' if headless else '--dp=4',
            '--tp=4' if headless else '--tp=1',
            '--dpl=1' if headless else '--dpl=2',
        ],
    )
    monkeypatch.setattr(routes.Model, 'one_by_id', AsyncMock(return_value=model))
    api = report_api
    api.instance.backend = backend
    api.instance.gpu_indexes = [0, 1]
    api.instance.distributed_servers.subordinate_workers[0].gpu_indexes = [0, 1]
    api.instance.port = 40000
    api.instance.ports = [40000]
    from gpustack.schemas.models import PortBand

    api.instance.named_ports = {'_vllm_external_api': PortBand(base=40000, count=1)}
    api.instance.state = ModelInstanceStateEnum.RUNNING
    for worker_id in (2, 1):
        api.ctx.user.worker.id = worker_id
        task = new_hybrid_workload(
            worker_id, headless=headless and worker_id == 2, state='running'
        )
        if not (headless and worker_id == 2):
            task['component']['ready'] = True
            task['component']['dp_size'] = 1 if headless else 2
        response = await put(api, [task])
        assert response.status_code == 200, response.text
        if worker_id == 2:
            assert model_instance_endpoints(api.instance) == []
    endpoints = model_instance_endpoints(api.instance)
    assert {e.worker_id for e in endpoints} == ({1} if headless else {1, 2})
    assert all(
        e.port == 40000
        and e.component == 'vllm_hybrid'
        and e.dp_rank is None
        and e.attempt is None
        for e in endpoints
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('invalid', ['backend', 'mode', 'api', 'band', 'unreserved'])
async def test_hybrid_registration_checks_mode_and_reserved_api(
    report_api, monkeypatch, invalid
):
    model = new_model(
        1,
        'hybrid',
        huggingface_repo_id='org/model',
        backend='SGLang' if invalid == 'backend' else 'vLLM',
        backend_parameters=[
            (
                '--data-parallel-external-lb'
                if invalid == 'mode'
                else '--data-parallel-hybrid-lb'
            ),
            '--dp=4',
        ],
    )
    monkeypatch.setattr(routes.Model, 'one_by_id', AsyncMock(return_value=model))
    report_api.instance.port = 40000
    report_api.instance.ports = [] if invalid == 'unreserved' else [40000, 40001]
    from gpustack.schemas.models import PortBand

    report_api.instance.named_ports = {
        '_vllm_external_api': PortBand(base=40000, count=2 if invalid == 'band' else 1)
    }
    task = new_hybrid_workload()
    if invalid == 'api':
        task['component']['api_port'] = 40001
    response = await put(report_api, [task])
    assert response.status_code == 400, response.text


@pytest.mark.parametrize(
    'change', ['owner', 'generation', 'api', 'dp', 'name', 'terminal', 'omit']
)
def test_hybrid_reports_preserve_owner_generation_and_registered_shape(
    report_api, change
):
    from gpustack.schemas.models import ModelInstanceWorkload

    stored = ModelInstanceWorkload.model_validate(new_hybrid_workload())
    report_api.instance.distributed_servers.workloads = [stored]
    report_api.instance.distributed_servers.orchestration_mode = "managed"
    incoming = stored.model_copy(deep=True)
    if change == 'owner':
        incoming.worker_id = 2
    elif change == 'api':
        incoming.component.api_port = 41000
    elif change == 'dp':
        incoming.component.dp_size = 3
    elif change == 'name':
        incoming.name = 'replacement'
    elif change == 'terminal':
        stored.state = 'failed'
        incoming.state = 'running'
    report = worker_workload_report(
        report_api.instance, 1, [] if change == 'omit' else [incoming]
    )
    if change == 'generation':
        report.restart_count = 1
    with pytest.raises((ConflictException, routes.ForbiddenException)):
        routes._merge_workload_report(report_api.instance, report_api.ctx, report)
    assert report_api.instance.distributed_servers.workloads == [stored]


@pytest.mark.parametrize(
    'blocked', ['api', 'task', 'member', 'headless', 'error', 'draining']
)
def test_hybrid_endpoints_require_complete_ready_instance(report_api, blocked):
    from gpustack.utils.model_instance_workers import model_instance_endpoints

    tasks = [new_hybrid_workload(w, headless=w == 2, state='running') for w in (1, 2)]
    tasks[0]['component']['ready'] = blocked != 'api'
    if blocked == 'task':
        tasks[0]['state'] = 'unknown'
        tasks[0]['component']['ready'] = False
    elif blocked == 'member':
        tasks.pop()
    elif blocked == 'headless':
        tasks[1]['state'] = 'unknown'
    instance = report_api.instance
    instance.state = (
        ModelInstanceStateEnum.ERROR
        if blocked == 'error'
        else ModelInstanceStateEnum.RUNNING
    )
    if blocked == 'draining':
        instance.draining_since = datetime.now(timezone.utc)
    instance.distributed_servers.workloads = DistributedServers(
        workloads=tasks
    ).workloads
    instance.distributed_servers.orchestration_mode = (
        "managed" if instance.distributed_servers.workloads is not None else "legacy"
    )
    assert model_instance_endpoints(instance) == []


@pytest.mark.parametrize(
    "kind, ready, registration, confirms",
    [
        ("rank", True, False, True),
        ("hybrid", True, False, True),
        ("smg", True, False, True),
        ("engine", True, False, False),
        ("rank", False, False, False),
        ("rank", True, True, False),
    ],
)
def test_only_current_serving_endpoint_observations_confirm_maintenance_recovery(
    report_api, kind, ready, registration, confirms
):
    api = report_api
    if kind in ("smg", "engine"):
        engine = _sg_component(api_port=40000, dp_size=2)
        engine.component.ready = True
        smg = _sg_component("sglang_smg", api_port=40001, metrics_port=40002)
        smg.component.ready = kind == "smg"
        local = [engine, smg]
    else:
        create = new_model_instance_workload if kind == "rank" else new_hybrid_workload
        item = ModelInstanceWorkload.model_validate(create(state="running"))
        if item.component:
            item.component.ready = ready
        else:
            item.dp_rank_placements[0].ready = ready
        local = [item]
    for item in local:
        item.state = ModelInstanceWorkloadStateEnum.RUNNING
    api.instance.state = ModelInstanceStateEnum.UNREACHABLE
    api.instance.distributed_servers.workloads = local
    api.instance.distributed_servers.maintenance_pending_worker_ids = [1, 2]
    report = worker_workload_report(api.instance, 1, local)
    if registration:
        report = ModelInstanceMemberReport(
            restart_count=0, workloads=[item.model_dump() for item in local]
        )
    current_worker = SimpleNamespace(id=1, state="ready", proxy_mode="direct")
    merged = routes._merge_workload_report(
        api.instance, api.ctx, report, current_worker
    )
    assert merged.maintenance_pending_worker_ids == ([2] if confirms else [1, 2])


@pytest.mark.asyncio
async def test_replayed_registration_cannot_confirm_reconnected_worker(report_api):
    api = report_api
    api.session.get.side_effect = None
    api.session.get.return_value = SimpleNamespace(
        id=1,
        cluster_id=1,
        system_principal_id=api.ctx.user.id,
        deleted_at=None,
        state="ready",
        proxy_mode="tunnel",
        proxy_address="http://proxy",
        unreachable=False,
    )
    task = new_model_instance_workload(state="running")
    assert (await put(api, [task])).status_code == 200
    api.instance.distributed_servers.maintenance_pending_worker_ids = [1]

    # An equal registration is idempotent. A registration carrying an older
    # ready=True snapshot cannot undo the disconnect's ready=False.
    response = await put(api, workloads=[task], observations=None)
    assert response.status_code == 200, response.text
    assert api.instance.distributed_servers.maintenance_pending_worker_ids == [1]
    task["dp_rank_placements"][0]["ready"] = True
    response = await put(api, workloads=[task], observations=None)
    assert response.status_code == 409, response.text
    assert api.instance.distributed_servers.maintenance_pending_worker_ids == [1]

    response = await put(api, [task])
    assert response.status_code == 200, response.text
    assert api.instance.distributed_servers.maintenance_pending_worker_ids == []


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_state", ["maintenance", "ready"])
async def test_readiness_before_tunnel_reconnect_records_observation_and_holds_routing(
    report_api, worker_state
):
    api = report_api
    item = new_model_instance_workload(state="running")
    api.instance.distributed_servers.workloads = [
        ModelInstanceWorkload.model_validate(item)
    ]
    api.instance.distributed_servers.maintenance_pending_worker_ids = [1]
    # Authentication predates the disconnect. The route reads the locked
    # Worker again before deciding whether its local API can serve.
    api.ctx.user.worker.state = "ready"
    worker = SimpleNamespace(
        id=1,
        cluster_id=1,
        system_principal_id=api.ctx.user.id,
        deleted_at=None,
        state=worker_state,
        proxy_mode="tunnel",
        proxy_address=None,
        unreachable=False,
    )
    api.session.get.side_effect = None
    api.session.get.return_value = worker
    item["dp_rank_placements"][0]["ready"] = True
    response = await put(api, [item])
    assert response.status_code == 200, response.text
    assert api.instance.distributed_servers.workloads[0].dp_rank_placements[0].ready
    assert api.instance.distributed_servers.maintenance_pending_worker_ids == [1]

    worker.proxy_address = "http://proxy"
    response = await put(api, [item])
    assert response.status_code == 200, response.text
    assert api.instance.distributed_servers.maintenance_pending_worker_ids == []


def test_hybrid_error_observation_clears_api_readiness(report_api):
    from gpustack.schemas.models import ModelInstanceWorkload

    task = ModelInstanceWorkload.model_validate(new_hybrid_workload(state='running'))
    task.component.ready = True
    report_api.instance.state = ModelInstanceStateEnum.ERROR
    report = worker_workload_report(
        report_api.instance, report_api.ctx.user.worker.id, [task]
    )
    merged = routes._merge_workload_report(report_api.instance, report_api.ctx, report)
    assert merged.workloads[0].component.ready is False


@pytest.mark.parametrize('cross_worker', [False, True])
@pytest.mark.parametrize('worker_id', [1, 2, 3, 4])
@pytest.mark.parametrize('wrong', [None, 'api', 'local_dp'])
def test_hybrid_first_registration_matches_fragment_owner_and_local_dp(
    report_api, cross_worker, worker_id, wrong
):
    from gpustack.schemas.models import PortBand

    instance = report_api.instance
    instance.gpu_indexes = [0, 1]
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=i, gpu_indexes=[0, 1])
        for i in (2, 3, 4)
    ]
    instance.ports = [40000]
    instance.named_ports = {'_vllm_external_api': PortBand(base=40000)}
    model = new_model(
        1,
        'hybrid',
        huggingface_repo_id='org/moe',
        backend='vLLM',
        backend_parameters=[
            '--data-parallel-hybrid-lb',
            '--dp=2' if cross_worker else '--dp=4',
            '--tp=4' if cross_worker else '--tp=2',
        ],
    )
    headless = cross_worker and worker_id in (2, 4)
    task = new_hybrid_workload(worker_id, headless=headless)
    if not headless:
        task['component']['dp_size'] = 1
    if wrong == 'api':
        task['component'] = (
            {'kind': 'vllm_hybrid'}
            if not headless
            else {'kind': 'vllm_hybrid', 'api_port': 40000, 'dp_size': 1}
        )
    elif wrong == 'local_dp':
        if headless:
            task['component']['dp_size'] = 2
        else:
            task['component']['dp_size'] = 2
    workload = SimpleNamespace(
        component=SimpleNamespace(
            **{'api_port': None, 'dp_size': None, **task['component']}
        ),
        worker_id=worker_id,
    )
    if wrong:
        with pytest.raises(BadRequestException):
            routes._validate_hybrid_component_layout(instance, model, [workload])
    else:
        routes._validate_hybrid_component_layout(instance, model, [workload])


@pytest.mark.asyncio
@pytest.mark.parametrize('api_port', [40000, 49999])
async def test_hybrid_first_registration_rejects_workload_report_format(
    report_api, monkeypatch, api_port
):
    from gpustack.schemas.models import PortBand

    api = report_api
    api.instance.gpu_indexes = [0, 1, 2, 3]
    api.instance.distributed_servers = DistributedServers(workloads=[])
    api.instance.port = 40000
    api.instance.ports = [40000]
    api.instance.named_ports = {'_vllm_external_api': PortBand(base=40000)}
    monkeypatch.setattr(
        routes.Model,
        'one_by_id',
        AsyncMock(
            return_value=new_model(
                1,
                'hybrid',
                huggingface_repo_id='org/moe',
                backend='vLLM',
                backend_parameters=['--data-parallel-hybrid-lb', '--tp=2', '--dp=2'],
            )
        ),
    )
    workload = new_model_instance_workload(
        worker_id=1,
        state='running',
        dp_rank_placements=[
            dict(
                dp_rank=0,
                node_rank=0,
                gpu_indexes=[0, 1, 2, 3],
                api_port=api_port,
                ready=True,
            )
        ],
    )
    response = await put(api, [workload])
    assert response.status_code == 400, response.text
    assert api.instance.distributed_servers.workloads == []
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['external', 'hybrid'])
@pytest.mark.parametrize('valid', [True, False])
async def test_independent_pd_role_checks_first_workload_layout(
    report_api, monkeypatch, mode, valid
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import PortBand, RoleSpec

    api = report_api
    api.instance.backend = 'vendor-decode'
    api.instance.role = 'decode'
    api.instance.gpu_indexes = [0, 1]
    api.instance.distributed_servers = DistributedServers(workloads=[])
    api.instance.port = 40000
    api.instance.ports = [40000, 40001]
    api.instance.named_ports = {'_vllm_external_api': PortBand(base=40000)}
    model = new_model(
        1,
        'pd',
        huggingface_repo_id='org/moe',
        backend='SGLang',
        owner_principal_id=api.instance.owner_principal_id,
    )
    model.roles = [
        RoleSpec(
            name='decode',
            backend='vendor-decode',
            backend_parameters=[f'--data-parallel-{mode}-lb', '--dp=1', '--tp=2'],
        )
    ]
    monkeypatch.setattr(routes.Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(
        InferenceBackend,
        'one_by_fields',
        AsyncMock(
            side_effect=lambda _, fields: (
                InferenceBackend(
                    backend_name=fields['backend_name'],
                    backend_family=BackendEnum.VLLM,
                    owner_principal_id=model.owner_principal_id,
                )
                if fields['owner_principal_id'] == model.owner_principal_id
                else None
            )
        ),
    )
    port = 40000 if valid else 40001
    if mode == 'hybrid':
        workload = new_hybrid_workload()
        workload['component'].update(api_port=port, dp_size=1)
    else:
        workload = new_model_instance_workload(
            worker_id=1,
            state='running',
            dp_rank_placements=[
                dict(dp_rank=0, node_rank=0, gpu_indexes=[0, 1], api_port=port)
            ],
        )
    response = await put(api, [workload])
    assert response.status_code == (200 if valid else 400), response.text
    if valid:
        api.service.update.assert_awaited_once()
    else:
        api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('restart_count', [0, 1])
async def test_sglang_elastic_snapshot_accepts_old_worker_payload(
    report_api, monkeypatch, restart_count
):
    from gpustack.server import services
    from gpustack.server.services import ModelInstanceService

    api = report_api
    _legacy_report_instance(api)
    api.instance.backend = BackendEnum.SGLANG
    api.instance.restart_count = 0
    api.instance.port, api.instance.ports = 40000, [40000, 40001]
    api.instance.distributed_servers.group_recovery = False
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/model',
        cluster_id=1,
        backend=BackendEnum.SGLANG,
        backend_parameters=['--elastic-ep-backend=mooncake'],
    )
    monkeypatch.setattr(routes.Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(ModelInstance, 'save', AsyncMock())
    monkeypatch.setattr(ModelInstance, '_publish_event_after_commit', MagicMock())
    monkeypatch.setattr(services, 'delete_cache_by_key', AsyncMock())
    monkeypatch.setattr(services, 'invalidate_workers_allocated', AsyncMock())
    actual = ModelInstanceService(api.session)
    monkeypatch.setattr(routes, 'ModelInstanceService', MagicMock(return_value=actual))
    payload = api.instance.model_dump(mode='json')
    payload.update(restart_count=restart_count, state='scheduled')
    assert 'expected_restart_count' not in payload
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url='http://test'
    ) as client:
        response = await client.put('/model-instances/7', json=payload)
    assert response.status_code == 200, response.text
    assert api.instance.restart_count == restart_count
    assert api.instance.port == 40000 and api.instance.ports == [40000, 40001]
    assert api.instance.distributed_servers.legacy_stop is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["reassigned_worker", "unassigned_instance", "wrong_cluster"],
)
async def test_stale_worker_non_running_snapshot_cannot_overwrite_unmanaged_instance(
    report_api, scenario
):
    api = report_api
    api.instance.distributed_servers = None
    api.instance.state = ModelInstanceStateEnum.SCHEDULED
    api.instance.worker_name = "worker-1"
    api.instance.worker_ip = "10.0.0.1"
    if scenario == "reassigned_worker":
        api.ctx.user.worker.id = 99
    elif scenario == "unassigned_instance":
        api.instance.worker_id = None
        api.instance.worker_name = None
        api.instance.worker_ip = None
    else:
        api.ctx.user.worker.cluster_id = 2

    payload = api.instance.model_dump(mode="json")
    payload.update(
        state="downloading",
        state_message="stale downloading snapshot",
        worker_id=api.ctx.user.worker.id,
        gpu_indexes=[7],
    )
    before = api.instance.model_dump()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)
    assert response.status_code == 409, response.text
    assert api.instance.model_dump() == before
    api.service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, snapshot, reported",
    [
        (PrincipalType.SYSTEM, {"non_model_workload": True, "cpu": 1.5}, {"ram": 2048}),
        (PrincipalType.USER, {"non_model_workload": True, "cpu": 1.5}, {"ram": 1}),
        (PrincipalType.USER, {"non_model_workload": True, "cpu": 1.5}, None),
        (
            PrincipalType.USER,
            {"non_model_workload": False, "gpu_type_selector": {"type": "a100-slice"}},
            {"ram": 2048},
        ),
        (
            PrincipalType.USER,
            {"non_model_workload": False},
            {"ram": 2048, "gpu_type_selector": {"type": "a100-slice"}},
        ),
        (PrincipalType.USER, {}, {"ram": 2048, "non_model_workload": True, "cpu": 2}),
    ],
)
async def test_status_put_preserves_resource_snapshot(
    report_api, monkeypatch, kind, snapshot, reported
):
    from gpustack.schemas.models import ComputedResourceClaim

    api = report_api
    api.ctx.user.kind = kind
    api.instance.distributed_servers = None
    api.instance.computed_resource_claim = ComputedResourceClaim(ram=2048, **snapshot)
    worker = SimpleNamespace(
        id=api.instance.worker_id,
        name="worker-1",
        ip="10.0.0.1",
        advertise_address=None,
        ifname="eth0",
    )
    monkeypatch.setattr(
        routes.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    payload = api.instance.model_dump(mode="json")
    payload.update(state="starting", computed_resource_claim=reported)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)

    assert response.status_code == 200, response.text
    assert api.instance.state == ModelInstanceStateEnum.STARTING
    assert api.instance.computed_resource_claim == ComputedResourceClaim(
        ram=2048, **snapshot
    )


@pytest.mark.asyncio
async def test_managed_snapshot_preserves_placement_fields_from_older_worker(
    report_api,
):
    from gpustack.schemas.models import ComputedResourceClaim

    api = report_api
    stored = ComputedResourceClaim(
        ram=2048,
        vram={0: 8192},
        non_model_workload=False,
        gpu_type_selector={"type": "a100-slice"},
    )
    api.instance.computed_resource_claim = stored
    payload = api.instance.model_dump(mode="json")
    payload["computed_resource_claim"] = {"ram": 2048, "vram": {"0": 8192}}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)

    assert response.status_code == 200, response.text
    assert api.instance.computed_resource_claim == stored


@pytest.mark.asyncio
async def test_active_worker_snapshot_preserves_unmanaged_binding_fields(report_api):
    from gpustack.schemas.models import ComputedResourceClaim

    api = report_api
    api.instance.distributed_servers = DistributedServers(
        workloads=None,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                worker_name="worker-2",
                worker_ip="10.0.0.2",
                worker_ifname="eth0",
                gpu_type="cuda",
                gpu_indexes=[0, 1],
                computed_resource_claim=ComputedResourceClaim(
                    ram=2048, vram={0: 1024, 1: 1024}
                ),
            )
        ],
    )
    api.instance.worker_name = "worker-1"
    api.instance.worker_ip = "10.0.0.1"
    api.instance.worker_ifname = "eth0"
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = [0, 1]
    api.instance.computed_resource_claim = ComputedResourceClaim(
        ram=4096, vram={0: 2048, 1: 2048}
    )

    # Mutating worker_id itself is rejected outright.
    forged_worker = api.instance.model_dump(mode="json")
    forged_worker.update(worker_id=2, state="starting")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        resp_conflict = await client.put("/model-instances/7", json=forged_worker)
        assert resp_conflict.status_code == 409, resp_conflict.text

        # Stale worker identity/card/claim fields on a normal state update are ignored.
        payload = api.instance.model_dump(mode="json")
        payload.update(
            state="starting",
            state_message="booting",
            pid=4321,
            worker_name="stale-worker",
            worker_ip="9.9.9.9",
            worker_ifname="eth9",
            gpu_type="rocm",
            gpu_indexes=[5],
            computed_resource_claim={"ram": 1, "vram": {"5": 1}},
        )
        payload["distributed_servers"]["subordinate_workers"][0].update(
            worker_name="forged-sub",
            worker_ip="8.8.8.8",
            gpu_type="rocm",
            gpu_indexes=[7],
            computed_resource_claim={"ram": 2, "vram": {"7": 2}},
        )
        resp_ok = await client.put("/model-instances/7", json=payload)

    assert resp_ok.status_code == 200, resp_ok.text
    assert api.instance.state == ModelInstanceStateEnum.STARTING
    assert api.instance.state_message == "booting"
    assert api.instance.pid == 4321
    assert api.instance.worker_id == 1
    assert api.instance.worker_name == "worker-1"
    assert api.instance.worker_ip == "10.0.0.1"
    assert api.instance.worker_ifname == "eth0"
    assert api.instance.gpu_type == "cuda"
    assert api.instance.gpu_indexes == [0, 1]
    assert api.instance.computed_resource_claim == ComputedResourceClaim(
        ram=4096, vram={0: 2048, 1: 2048}
    )
    sub = api.instance.distributed_servers.subordinate_workers[0]
    assert sub.worker_name == "worker-2"
    assert sub.worker_ip == "10.0.0.2"
    assert sub.gpu_type == "cuda"
    assert sub.gpu_indexes == [0, 1]
    assert sub.computed_resource_claim == ComputedResourceClaim(
        ram=2048, vram={0: 1024, 1: 1024}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored, reported, kept",
    [
        (True, False, False),
        # A report from before that.
        (False, True, False),
        (True, None, True),
        (None, False, None),
    ],
)
async def test_a_worker_only_changes_of_a_claim_that_it_starts_without_sleep(
    report_api, stored, reported, kept
):
    from gpustack.schemas.models import ComputedResourceClaim

    api = report_api
    api.instance.distributed_servers = None
    api.instance.gpu_type, api.instance.gpu_indexes = "cann", [0]
    claim = ComputedResourceClaim(
        ram=4096, vram={0: 2048}, gpu_uuids={0: "GPU-a"}, pool_sleep=stored
    )
    api.instance.computed_resource_claim = claim
    payload = api.instance.model_dump(mode="json")
    payload.update(
        state="scheduled",
        restart_count=(api.instance.restart_count or 0) + 1,
        computed_resource_claim={
            "ram": 1,
            "vram": {"0": 1},
            "gpu_uuids": {"0": "GPU-b"},
            "pool_sleep": reported,
        },
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)
    assert response.status_code == 200, response.text
    assert api.instance.computed_resource_claim == claim.model_copy(
        update={"pool_sleep": kept}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_indexes", [None, [0]])
@pytest.mark.parametrize("role_level_selector", [False, True])
async def test_active_worker_single_vgpu_rekey_put_is_accepted(
    report_api, monkeypatch, initial_indexes, role_level_selector
):
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector, RoleSpec

    api = report_api
    selector = GPUTypeSelector(type="a100-slice")
    if role_level_selector:
        api.instance.role = "prefill"
        model = new_model(
            1,
            "m",
            huggingface_repo_id="org/m",
            roles=[RoleSpec(name="prefill", replicas=1, gpu_type_selector=selector)],
        )
    else:
        model = new_model(
            1,
            "m",
            huggingface_repo_id="org/m",
            gpu_type_selector=selector,
        )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))
    workers_by_id = {
        1: SimpleNamespace(
            id=1,
            status=SimpleNamespace(
                gpu_devices=[SimpleNamespace(index=2, uuid="GPU-uuid-2", type="cuda")]
            ),
        ),
        2: SimpleNamespace(
            id=2,
            status=SimpleNamespace(
                gpu_devices=[SimpleNamespace(index=3, uuid="GPU-uuid-3", type="cuda")]
            ),
        ),
    }
    monkeypatch.setattr(
        routes.Worker,
        "one_by_id",
        AsyncMock(side_effect=lambda _s, wid, **_kw: workers_by_id.get(wid)),
    )

    vram_bytes = 42949672960
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = initial_indexes
    api.instance.gpu_addresses = ["GPU-uuid-init"] if initial_indexes else None
    api.instance.computed_resource_claim = ComputedResourceClaim(vram={0: vram_bytes})
    api.instance.distributed_servers = DistributedServers(
        workloads=None,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                worker_name="worker-2",
                worker_ip="10.0.0.2",
                gpu_type="cuda",
                gpu_indexes=initial_indexes,
                gpu_addresses=["GPU-uuid-sub-init"] if initial_indexes else None,
                computed_resource_claim=ComputedResourceClaim(vram={0: vram_bytes}),
            )
        ],
    )

    payload = api.instance.model_dump(mode="json")
    payload.update(
        state="starting",
        gpu_addresses=["GPU-uuid-2"],
        gpu_indexes=[2],
        computed_resource_claim={"vram": {"2": vram_bytes}},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        resp_primary = await client.put("/model-instances/7", json=payload)
        assert resp_primary.status_code == 200, resp_primary.text
        assert api.instance.gpu_indexes == [2]
        assert api.instance.gpu_addresses == ["GPU-uuid-2"]
        assert api.instance.computed_resource_claim.vram == {2: vram_bytes}

        # Now subordinate worker 2 rekeys its own single-vGPU allocation.
        api.ctx.user.worker.id = 2
        sub_payload = api.instance.model_dump(mode="json")
        sub_payload["distributed_servers"]["subordinate_workers"][0].update(
            gpu_addresses=["GPU-uuid-3"],
            gpu_indexes=[3],
            computed_resource_claim={"vram": {"3": vram_bytes}},
        )
        resp_sub = await client.put("/model-instances/7", json=sub_payload)
        assert resp_sub.status_code == 200, resp_sub.text

    sub = api.instance.distributed_servers.subordinate_workers[0]
    assert sub.gpu_indexes == [3]
    assert sub.gpu_addresses == ["GPU-uuid-3"]
    assert sub.computed_resource_claim.vram == {3: vram_bytes}


@pytest.mark.asyncio
async def test_active_worker_cannot_rekey_physical_single_gpu_binding(
    report_api, monkeypatch
):
    from gpustack.schemas.models import ComputedResourceClaim

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=None,
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))

    vram_bytes = 42949672960
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = [0]
    api.instance.gpu_addresses = ["GPU-uuid-0"]
    api.instance.computed_resource_claim = ComputedResourceClaim(vram={0: vram_bytes})
    api.instance.distributed_servers = DistributedServers(
        workloads=None,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                worker_name="worker-2",
                worker_ip="10.0.0.2",
                gpu_type="cuda",
                gpu_indexes=[1],
                gpu_addresses=["GPU-uuid-1"],
                computed_resource_claim=ComputedResourceClaim(vram={1: vram_bytes}),
            )
        ],
    )

    payload = api.instance.model_dump(mode="json")
    payload.update(
        state="starting",
        gpu_addresses=["GPU-uuid-2"],
        gpu_indexes=[2],
        computed_resource_claim={"vram": {"2": vram_bytes}},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        resp_primary = await client.put("/model-instances/7", json=payload)
        assert resp_primary.status_code == 200, resp_primary.text
        assert api.instance.gpu_indexes == [0]
        assert api.instance.gpu_addresses == ["GPU-uuid-0"]
        assert api.instance.computed_resource_claim.vram == {0: vram_bytes}

        api.ctx.user.worker.id = 2
        sub_payload = api.instance.model_dump(mode="json")
        sub_payload["distributed_servers"]["subordinate_workers"][0].update(
            gpu_addresses=["GPU-uuid-3"],
            gpu_indexes=[3],
            computed_resource_claim={"vram": {"3": vram_bytes}},
        )
        resp_sub = await client.put("/model-instances/7", json=sub_payload)
        assert resp_sub.status_code == 200, resp_sub.text

    sub = api.instance.distributed_servers.subordinate_workers[0]
    assert sub.gpu_indexes == [1]
    assert sub.gpu_addresses == ["GPU-uuid-1"]
    assert sub.computed_resource_claim.vram == {1: vram_bytes}


@pytest.mark.asyncio
async def test_active_worker_gpu_type_selector_still_isolates_cross_worker_and_identity(
    report_api, monkeypatch
):
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=GPUTypeSelector(type="a100-slice"),
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))
    workers_by_id = {
        1: SimpleNamespace(
            id=1,
            status=SimpleNamespace(
                gpu_devices=[SimpleNamespace(index=2, uuid="GPU-uuid-2", type="cuda")]
            ),
        ),
        2: SimpleNamespace(
            id=2,
            status=SimpleNamespace(
                gpu_devices=[SimpleNamespace(index=1, uuid="GPU-uuid-1", type="cuda")]
            ),
        ),
    }
    monkeypatch.setattr(
        routes.Worker,
        "one_by_id",
        AsyncMock(side_effect=lambda _s, wid, **_kw: workers_by_id.get(wid)),
    )

    vram_bytes = 42949672960
    api.instance.worker_name = "worker-1"
    api.instance.worker_ip = "10.0.0.1"
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = [0]
    api.instance.gpu_addresses = ["GPU-uuid-0"]
    api.instance.computed_resource_claim = ComputedResourceClaim(vram={0: vram_bytes})
    api.instance.distributed_servers = DistributedServers(
        workloads=None,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                worker_name="worker-2",
                worker_ip="10.0.0.2",
                gpu_type="cuda",
                gpu_indexes=[1],
                gpu_addresses=["GPU-uuid-1"],
                computed_resource_claim=ComputedResourceClaim(vram={1: vram_bytes}),
            )
        ],
    )

    # Primary worker 1 can update its own GPU binding fields, while worker identity
    # and subordinate worker 2's GPU binding fields stay preserved.
    payload = api.instance.model_dump(mode="json")
    payload.update(
        state="starting",
        worker_name="forged-worker",
        worker_ip="9.9.9.9",
        gpu_addresses=["GPU-uuid-2"],
        gpu_indexes=[2],
        computed_resource_claim={"vram": {"2": vram_bytes}},
    )
    payload["distributed_servers"]["subordinate_workers"][0].update(
        worker_name="forged-sub",
        gpu_addresses=["GPU-uuid-sub-forged"],
        gpu_indexes=[3],
        computed_resource_claim={"vram": {"3": 1}},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        resp_primary = await client.put("/model-instances/7", json=payload)
        assert resp_primary.status_code == 200, resp_primary.text
        assert api.instance.worker_name == "worker-1"
        assert api.instance.worker_ip == "10.0.0.1"
        assert api.instance.gpu_indexes == [2]
        assert api.instance.gpu_addresses == ["GPU-uuid-2"]
        sub = api.instance.distributed_servers.subordinate_workers[0]
        assert sub.worker_name == "worker-2"
        assert sub.gpu_indexes == [1]
        assert sub.gpu_addresses == ["GPU-uuid-1"]
        assert sub.computed_resource_claim.vram == {1: vram_bytes}

        # Subordinate worker 2 cannot overwrite primary worker 1's GPU binding.
        api.ctx.user.worker.id = 2
        sub_payload = api.instance.model_dump(mode="json")
        sub_payload.update(
            gpu_addresses=["GPU-uuid-primary-forged"],
            gpu_indexes=[4],
            computed_resource_claim={"vram": {"4": 1}},
        )
        resp_sub = await client.put("/model-instances/7", json=sub_payload)
        assert resp_sub.status_code == 200, resp_sub.text

    assert api.instance.gpu_indexes == [2]
    assert api.instance.gpu_addresses == ["GPU-uuid-2"]
    assert api.instance.computed_resource_claim.vram == {2: vram_bytes}


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_servers", ["none", "empty"])
async def test_active_worker_snapshot_clears_stale_subordinates_when_single_worker(
    report_api, stored_servers
):
    from gpustack.schemas.models import ComputedResourceClaim

    api = report_api
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = [0, 1]
    api.instance.gpu_addresses = ["GPU-uuid-0", "GPU-uuid-1"]
    api.instance.computed_resource_claim = ComputedResourceClaim(
        vram={0: 2048, 1: 2048}
    )
    api.instance.distributed_servers = (
        None
        if stored_servers == "none"
        else DistributedServers(workloads=None, subordinate_workers=[])
    )

    payload = api.instance.model_dump(mode="json")
    payload["state"] = "starting"
    payload["distributed_servers"] = {
        "mode": "delegated",
        "subordinate_workers": [
            {
                "worker_id": 2,
                "worker_name": "stale-sub",
                "worker_ip": "10.0.0.2",
                "gpu_type": "cuda",
                "gpu_indexes": [0],
                "computed_resource_claim": {"ram": 1024, "vram": {"0": 1024}},
            }
        ],
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)

    assert response.status_code == 200, response.text
    if stored_servers == "none":
        assert api.instance.distributed_servers is None
    else:
        assert api.instance.distributed_servers is not None
        assert api.instance.distributed_servers.subordinate_workers == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shape", ["per_card", "collapsed_with_devices", "collapsed_missing_device"]
)
@pytest.mark.parametrize("placement", ["legacy", "selector_removed", "selector_added"])
async def test_active_worker_multi_card_gpu_type_selector_rekey_succeeds(
    report_api, monkeypatch, shape, placement
):
    from gpustack.policies.resource_view import ResourceView
    from gpustack.scheduler import scheduler
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector
    from gpustack.schemas.workers import (
        GPUDeviceStatus,
        MemoryInfo,
        SystemReserved,
        Worker,
        WorkerStateEnum,
        WorkerStatus,
    )

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=GPUTypeSelector(type="h100-whole"),
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))

    per_card = 80 * 1024**3
    worker_devices = [
        GPUDeviceStatus(
            index=3,
            uuid="GPU-uuid-3",
            name="H100",
            type="cuda",
            vendor="NVIDIA",
            memory=MemoryInfo(total=per_card),
        ),
    ]
    if shape != "collapsed_missing_device":
        worker_devices.append(
            GPUDeviceStatus(
                index=4,
                uuid="GPU-uuid-4",
                name="H100",
                type="cuda",
                vendor="NVIDIA",
                memory=MemoryInfo(total=per_card),
            )
        )
    worker = Worker(
        id=1,
        name="worker-1",
        ip="10.0.0.1",
        ifname="eth0",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        system_reserved=SystemReserved(ram=0, vram=0),
        status=WorkerStatus(
            memory=MemoryInfo(total=256 * 1024**3, is_unified_memory=False),
            gpu_devices=worker_devices,
        ),
    )
    monkeypatch.setattr(routes.Worker, "one_by_id", AsyncMock(return_value=worker))

    api.instance.distributed_servers = None
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = None
    api.instance.gpu_addresses = None
    selector = model.gpu_type_selector if placement == "selector_removed" else None
    if placement == "selector_removed":
        model.gpu_type_selector = None
    mode = None if placement == "legacy" else False
    api.instance.computed_resource_claim = ComputedResourceClaim(
        vram={0: per_card, 1: per_card},
        non_model_workload=mode,
        gpu_type_selector=selector,
    )

    payload = api.instance.model_dump(mode="json")
    payload["state"] = "starting"
    payload["gpu_addresses"] = ["GPU-uuid-3", "GPU-uuid-4"]
    if shape == "per_card":
        payload["gpu_indexes"] = [3, 4]
        payload["computed_resource_claim"] = {"vram": {"3": per_card, "4": per_card}}
    else:
        payload["gpu_indexes"] = [3]
        payload["computed_resource_claim"] = {"vram": {"3": per_card * 2}}
    if placement == "selector_added":
        payload["computed_resource_claim"]["non_model_workload"] = False

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)

    assert response.status_code == 200, response.text
    assert api.instance.computed_resource_claim.non_model_workload is mode
    assert api.instance.computed_resource_claim.gpu_type_selector == selector
    if shape == "collapsed_missing_device" or placement == "selector_added":
        assert api.instance.gpu_addresses is None
        assert api.instance.gpu_indexes is None
        assert api.instance.computed_resource_claim.vram == {0: per_card, 1: per_card}
        return

    assert api.instance.gpu_addresses == ["GPU-uuid-3", "GPU-uuid-4"]
    assert api.instance.gpu_indexes == [3, 4]
    assert api.instance.computed_resource_claim.vram == {3: per_card, 4: per_card}

    # Neither card can admit a competing 79 GiB claim after read-back.
    alloc = ResourceView([api.instance]).allocated(1, "cuda")
    assert alloc.vram == {3: per_card, 4: per_card}
    for gpu_idx in (3, 4):
        competing = {
            99: SimpleNamespace(
                worker=worker,
                overcommit=False,
                gpu_type="cuda",
                gpu_indexes=[gpu_idx],
                computed_resource_claim=ComputedResourceClaim(
                    vram={gpu_idx: 79 * 1024**3}
                ),
                subordinate_workers=None,
            )
        }
        assert not scheduler._vram_reservations_fit(
            {1: worker},
            {1: {"cuda": {gpu_idx: 79 * 1024**3}}},
            [api.instance],
            competing,
        )


@pytest.mark.asyncio
async def test_active_worker_physical_gpu_preserves_addresses_when_mutated(
    report_api, monkeypatch
):
    from gpustack.schemas.models import ComputedResourceClaim

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=None,
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))

    per_card = 80 * 1024**3
    stored_claim = ComputedResourceClaim(vram={0: per_card, 1: per_card})
    api.instance.distributed_servers = None
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = [0, 1]
    api.instance.gpu_addresses = ["GPU-uuid-0", "GPU-uuid-1"]
    api.instance.computed_resource_claim = stored_claim

    payload = api.instance.model_dump(mode="json")
    payload["state"] = "starting"
    payload["gpu_indexes"] = [3, 4]
    payload["gpu_addresses"] = ["GPU-uuid-3", "GPU-uuid-4"]
    payload["computed_resource_claim"] = {"vram": {"3": per_card, "4": per_card}}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)

    assert response.status_code == 200, response.text
    assert api.instance.gpu_indexes == [0, 1]
    assert api.instance.gpu_addresses == ["GPU-uuid-0", "GPU-uuid-1"]
    assert api.instance.computed_resource_claim == stored_claim


@pytest.mark.asyncio
async def test_active_worker_gpu_type_selector_ignores_delayed_preallocation_snapshot(
    report_api, monkeypatch
):
    from gpustack.policies.resource_view import ResourceView
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=GPUTypeSelector(type="a100-slice"),
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))

    vram_bytes = 42949672960
    resolved_primary_claim = ComputedResourceClaim(vram={3: vram_bytes}, ram=1024)
    resolved_sub_claim = ComputedResourceClaim(vram={4: vram_bytes}, ram=1024)
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = [3]
    api.instance.gpu_addresses = ["GPU-uuid-3"]
    api.instance.computed_resource_claim = resolved_primary_claim
    api.instance.distributed_servers = DistributedServers(
        workloads=None,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                worker_name="worker-2",
                worker_ip="10.0.0.2",
                gpu_type="cuda",
                gpu_indexes=[4],
                gpu_addresses=["GPU-uuid-4"],
                computed_resource_claim=resolved_sub_claim,
            )
        ],
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        # Delayed pre-allocation snapshot from primary lacks device assignments.
        primary_stale = api.instance.model_dump(mode="json")
        primary_stale.update(
            state="starting",
            gpu_indexes=None,
            gpu_addresses=None,
            computed_resource_claim={"vram": {"0": vram_bytes}, "ram": 1024},
        )
        resp = await client.put("/model-instances/7", json=primary_stale)
        assert resp.status_code == 200, resp.text
        assert api.instance.gpu_indexes == [3]
        assert api.instance.gpu_addresses == ["GPU-uuid-3"]
        assert api.instance.computed_resource_claim == resolved_primary_claim
        assert ResourceView([api.instance]).allocated(1).vram == {3: vram_bytes}

        # Delayed pre-allocation snapshot from subordinate also preserves its binding.
        api.ctx.user.worker.id = 2
        sub_stale = api.instance.model_dump(mode="json")
        sub_stale["distributed_servers"]["subordinate_workers"][0].update(
            gpu_indexes=None,
            gpu_addresses=None,
            computed_resource_claim={"vram": {"0": vram_bytes}, "ram": 1024},
        )
        resp_sub = await client.put("/model-instances/7", json=sub_stale)
        assert resp_sub.status_code == 200, resp_sub.text

    sub = api.instance.distributed_servers.subordinate_workers[0]
    assert sub.gpu_indexes == [4]
    assert sub.gpu_addresses == ["GPU-uuid-4"]
    assert sub.computed_resource_claim == resolved_sub_claim
    assert ResourceView([api.instance]).allocated(2).vram == {4: vram_bytes}
    routes.Model.one_by_id.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("target_role", ["primary", "subordinate"])
@pytest.mark.parametrize(
    "mutation",
    [
        "null_claim",
        "reduced_vram",
        "changed_ram",
        "changed_gpu_type",
        "mismatched_vram_key",
        "missing_addresses",
        "unequal_multicard_split",
        "uneven_expansion",
    ],
)
async def test_active_worker_gpu_type_selector_rejects_invalid_rekey_mutations(
    report_api, monkeypatch, target_role, mutation
):
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=GPUTypeSelector(type="h100-whole"),
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))

    per_card = 80 * 1024**3
    stored_claim = ComputedResourceClaim(
        ram=2048,
        offload_layers=64,
        total_layers=64,
        vram={0: per_card, 1: per_card},
    )
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = None
    api.instance.gpu_addresses = None
    api.instance.computed_resource_claim = stored_claim
    api.instance.distributed_servers = DistributedServers(
        workloads=None,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                worker_name="worker-2",
                worker_ip="10.0.0.2",
                gpu_type="cuda",
                gpu_indexes=None,
                gpu_addresses=None,
                computed_resource_claim=stored_claim.model_copy(deep=True),
            )
        ],
    )

    bad_claim = {
        "ram": 2048,
        "offload_layers": 64,
        "total_layers": 64,
        "vram": {"3": per_card, "4": per_card},
    }
    bad_fields = {
        "gpu_type": "cuda",
        "gpu_indexes": [3, 4],
        "gpu_addresses": ["GPU-uuid-3", "GPU-uuid-4"],
        "computed_resource_claim": bad_claim,
    }
    if mutation == "null_claim":
        bad_fields["computed_resource_claim"] = None
    elif mutation == "reduced_vram":
        bad_claim["vram"] = {"3": per_card - 1, "4": per_card}
    elif mutation == "changed_ram":
        bad_claim["ram"] = 1024
    elif mutation == "changed_gpu_type":
        bad_fields["gpu_type"] = "rocm"
    elif mutation == "mismatched_vram_key":
        bad_claim["vram"] = {"5": per_card, "6": per_card}
    elif mutation == "missing_addresses":
        bad_fields["gpu_addresses"] = ["GPU-uuid-3"]
    elif mutation == "unequal_multicard_split":
        bad_claim["vram"] = {"3": per_card * 2, "4": 0}
    elif mutation == "uneven_expansion":
        bad_claim["vram"] = {"3": per_card * 2 - 1, "4": 1}

    payload = api.instance.model_dump(mode="json")
    payload["state"] = "starting"
    if target_role == "primary":
        payload.update(bad_fields)
    else:
        api.ctx.user.worker.id = 2
        payload["distributed_servers"]["subordinate_workers"][0].update(bad_fields)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        resp = await client.put("/model-instances/7", json=payload)

    assert resp.status_code == 200, resp.text
    target = (
        api.instance
        if target_role == "primary"
        else api.instance.distributed_servers.subordinate_workers[0]
    )
    assert target.gpu_type == "cuda"
    assert target.gpu_indexes is None
    assert target.gpu_addresses is None
    assert target.computed_resource_claim == stored_claim


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_shape", ["per_card", "legacy_collapsed"])
async def test_active_worker_multi_card_gpu_type_selector_second_rekey_succeeds(
    report_api, monkeypatch, stored_shape
):
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=GPUTypeSelector(type="h100-whole"),
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(
        routes.Worker,
        "one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(
                id=1,
                status=SimpleNamespace(
                    gpu_devices=[
                        SimpleNamespace(index=5, uuid="GPU-uuid-5", type="cuda"),
                        SimpleNamespace(index=6, uuid="GPU-uuid-6", type="cuda"),
                    ]
                ),
            )
        ),
    )

    per_card = 80 * 1024**3
    api.instance.distributed_servers = None
    api.instance.gpu_type = "cuda"
    api.instance.gpu_addresses = ["GPU-uuid-3", "GPU-uuid-4"]
    if stored_shape == "legacy_collapsed":
        api.instance.gpu_indexes = [3]
        api.instance.computed_resource_claim = ComputedResourceClaim(
            ram=1024, vram={3: per_card * 2}
        )
    else:
        api.instance.gpu_indexes = [3, 4]
        api.instance.computed_resource_claim = ComputedResourceClaim(
            ram=1024, vram={3: per_card, 4: per_card}
        )

    payload = api.instance.model_dump(mode="json")
    payload.update(
        state="starting",
        gpu_indexes=[5, 6],
        gpu_addresses=["GPU-uuid-5", "GPU-uuid-6"],
        computed_resource_claim={"ram": 1024, "vram": {"5": per_card, "6": per_card}},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)

    assert response.status_code == 200, response.text
    assert api.instance.gpu_addresses == ["GPU-uuid-5", "GPU-uuid-6"]
    assert api.instance.gpu_indexes == [5, 6]
    assert api.instance.computed_resource_claim == ComputedResourceClaim(
        ram=1024, vram={5: per_card, 6: per_card}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("revision_has_selector", [True, False])
async def test_active_worker_gpu_type_selector_uses_bound_pd_revision(
    report_api, monkeypatch, revision_has_selector
):
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector, RoleSpec

    api = report_api
    selector = GPUTypeSelector(type="a100-slice")
    live_model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                gpu_type_selector=None if revision_has_selector else selector,
            )
        ],
    )
    revision_model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                gpu_type_selector=selector if revision_has_selector else None,
            )
        ],
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=live_model))
    monkeypatch.setattr(
        routes.Worker,
        "one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(
                id=1,
                status=SimpleNamespace(
                    gpu_devices=[
                        SimpleNamespace(index=2, uuid="GPU-uuid-2", type="cuda")
                    ]
                ),
            )
        ),
    )
    load_rev = AsyncMock(return_value=revision_model)
    monkeypatch.setattr(routes, "load_pd_execution_model", load_rev)

    vram_bytes = 42949672960
    stored_claim = ComputedResourceClaim(vram={0: vram_bytes})
    api.instance.distributed_servers = None
    api.instance.role = "prefill"
    api.instance.pd_revision_id = 23
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = [0]
    api.instance.gpu_addresses = ["GPU-uuid-0"]
    api.instance.computed_resource_claim = stored_claim

    payload = api.instance.model_dump(mode="json")
    payload.update(
        state="starting",
        gpu_indexes=[2],
        gpu_addresses=["GPU-uuid-2"],
        computed_resource_claim={"vram": {"2": vram_bytes}},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)

    assert response.status_code == 200, response.text
    load_rev.assert_awaited_once_with(api.session, live_model, 23)
    if revision_has_selector:
        assert api.instance.gpu_indexes == [2]
        assert api.instance.gpu_addresses == ["GPU-uuid-2"]
        assert api.instance.computed_resource_claim.vram == {2: vram_bytes}
    else:
        assert api.instance.gpu_indexes == [0]
        assert api.instance.gpu_addresses == ["GPU-uuid-0"]
        assert api.instance.computed_resource_claim == stored_claim


@pytest.mark.asyncio
async def test_active_worker_rejects_older_restart_count_and_allows_local_restart(
    report_api, monkeypatch
):
    from gpustack.policies.resource_view import ResourceView
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=GPUTypeSelector(type="a100-slice"),
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))

    vram_bytes = 42949672960
    resolved_claim = ComputedResourceClaim(vram={3: vram_bytes})
    api.instance.distributed_servers = None
    api.instance.state = ModelInstanceStateEnum.RUNNING
    api.instance.restart_count = 2
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = [3]
    api.instance.gpu_addresses = ["GPU-uuid-3"]
    api.instance.computed_resource_claim = resolved_claim

    # Delayed STARTING snapshot from an earlier restart round returns 409.
    stale_payload = api.instance.model_dump(mode="json")
    stale_payload.update(
        restart_count=1,
        state="starting",
        gpu_indexes=[0],
        gpu_addresses=["GPU-uuid-0"],
        computed_resource_claim={"vram": {"0": vram_bytes}},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        stale_resp = await client.put("/model-instances/7", json=stale_payload)
        assert stale_resp.status_code == 409
        assert api.instance.restart_count == 2
        assert api.instance.state == ModelInstanceStateEnum.RUNNING
        assert ResourceView([api.instance]).allocated(1).vram == {3: vram_bytes}

        # Legitimate local restart from ERROR -> SCHEDULED advancing restart_count succeeds.
        api.instance.state = ModelInstanceStateEnum.ERROR
        restart_payload = api.instance.model_dump(mode="json")
        restart_payload.update(restart_count=3, state="scheduled")
        ok_resp = await client.put("/model-instances/7", json=restart_payload)

    assert ok_resp.status_code == 200, ok_resp.text
    assert api.instance.restart_count == 3
    assert api.instance.state == ModelInstanceStateEnum.SCHEDULED


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["mismatched_indexes", "unresolvable_uuid"])
async def test_active_worker_direct_rekey_rejects_mismatched_or_unresolvable_device_indexes(
    report_api, monkeypatch, case
):
    from gpustack.scheduler import scheduler
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector
    from gpustack.schemas.workers import (
        GPUDeviceStatus,
        MemoryInfo,
        SystemReserved,
        Worker,
        WorkerStateEnum,
        WorkerStatus,
    )

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=GPUTypeSelector(type="h100-whole"),
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))

    per_card = 80 * 1024**3
    worker = Worker(
        id=1,
        name="worker-1",
        ip="10.0.0.1",
        ifname="eth0",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        system_reserved=SystemReserved(ram=0, vram=0),
        status=WorkerStatus(
            memory=MemoryInfo(total=256 * 1024**3, is_unified_memory=False),
            gpu_devices=[
                GPUDeviceStatus(
                    index=3,
                    uuid="GPU-uuid-3",
                    name="H100",
                    type="cuda",
                    vendor="NVIDIA",
                    memory=MemoryInfo(total=per_card),
                ),
                GPUDeviceStatus(
                    index=4,
                    uuid="GPU-uuid-4",
                    name="H100",
                    type="cuda",
                    vendor="NVIDIA",
                    memory=MemoryInfo(total=per_card),
                ),
            ],
        ),
    )
    monkeypatch.setattr(routes.Worker, "one_by_id", AsyncMock(return_value=worker))

    stored_claim = ComputedResourceClaim(vram={3: per_card, 4: per_card})
    api.instance.distributed_servers = None
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = [3, 4]
    api.instance.gpu_addresses = ["GPU-uuid-3", "GPU-uuid-4"]
    api.instance.computed_resource_claim = stored_claim

    payload = api.instance.model_dump(mode="json")
    payload["state"] = "starting"
    if case == "mismatched_indexes":
        payload["gpu_indexes"] = [5, 6]
        payload["computed_resource_claim"] = {"vram": {"5": per_card, "6": per_card}}
    else:
        payload["gpu_addresses"] = ["GPU-uuid-3", "GPU-uuid-unknown"]

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)

    assert response.status_code == 200, response.text
    assert api.instance.gpu_indexes == [3, 4]
    assert api.instance.gpu_addresses == ["GPU-uuid-3", "GPU-uuid-4"]
    assert api.instance.computed_resource_claim == stored_claim
    competing = {
        99: SimpleNamespace(
            worker=worker,
            overcommit=False,
            gpu_type="cuda",
            gpu_indexes=[4],
            computed_resource_claim=ComputedResourceClaim(vram={4: 79 * 1024**3}),
            subordinate_workers=None,
        )
    }
    assert not scheduler._vram_reservations_fit(
        {1: worker}, {1: {"cuda": {4: 79 * 1024**3}}}, [api.instance], competing
    )


@pytest.mark.asyncio
async def test_active_worker_unchanged_legacy_collapsed_snapshot_repairs_both_cards(
    report_api, monkeypatch
):
    from gpustack.policies.resource_view import ResourceView
    from gpustack.scheduler import scheduler
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector
    from gpustack.schemas.workers import (
        GPUDeviceStatus,
        MemoryInfo,
        SystemReserved,
        Worker,
        WorkerStateEnum,
        WorkerStatus,
    )

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=GPUTypeSelector(type="h100-whole"),
    )
    model_lookup = AsyncMock(return_value=model)
    monkeypatch.setattr(routes.Model, "one_by_id", model_lookup)

    per_card = 80 * 1024**3
    worker = Worker(
        id=1,
        name="worker-1",
        ip="10.0.0.1",
        ifname="eth0",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        system_reserved=SystemReserved(ram=0, vram=0),
        status=WorkerStatus(
            memory=MemoryInfo(total=256 * 1024**3, is_unified_memory=False),
            gpu_devices=[
                GPUDeviceStatus(
                    index=3,
                    uuid="GPU-uuid-3",
                    name="H100",
                    type="cuda",
                    vendor="NVIDIA",
                    memory=MemoryInfo(total=per_card),
                ),
                GPUDeviceStatus(
                    index=4,
                    uuid="GPU-uuid-4",
                    name="H100",
                    type="cuda",
                    vendor="NVIDIA",
                    memory=MemoryInfo(total=per_card),
                ),
            ],
        ),
    )
    worker_lookup = AsyncMock(return_value=worker)
    monkeypatch.setattr(routes.Worker, "one_by_id", worker_lookup)

    api.instance.distributed_servers = None
    api.instance.gpu_type = "cuda"
    api.instance.gpu_addresses = ["GPU-uuid-3", "GPU-uuid-4"]
    api.instance.gpu_indexes = [3]
    api.instance.computed_resource_claim = ComputedResourceClaim(vram={3: per_card * 2})

    # Replaying the identical legacy collapsed snapshot repairs it to per-card claims.
    replayed_collapsed = api.instance.model_dump(mode="json")
    replayed_collapsed["state"] = "starting"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        repair_resp = await client.put("/model-instances/7", json=replayed_collapsed)
        assert repair_resp.status_code == 200, repair_resp.text
        assert api.instance.gpu_indexes == [3, 4]
        assert api.instance.gpu_addresses == ["GPU-uuid-3", "GPU-uuid-4"]
        assert api.instance.computed_resource_claim.vram == {3: per_card, 4: per_card}
        assert ResourceView([api.instance]).allocated(1, "cuda").vram == {
            3: per_card,
            4: per_card,
        }
        for gpu_idx in (3, 4):
            competing = {
                99: SimpleNamespace(
                    worker=worker,
                    overcommit=False,
                    gpu_type="cuda",
                    gpu_indexes=[gpu_idx],
                    computed_resource_claim=ComputedResourceClaim(
                        vram={gpu_idx: 79 * 1024**3}
                    ),
                    subordinate_workers=None,
                )
            }
            assert not scheduler._vram_reservations_fit(
                {1: worker},
                {1: {"cuda": {gpu_idx: 79 * 1024**3}}},
                [api.instance],
                competing,
            )

        # Already-normalized unchanged snapshot hits the fast path without DB lookups.
        model_lookup.reset_mock()
        worker_lookup.reset_mock()
        normalized_snapshot = api.instance.model_dump(mode="json")
        normalized_resp = await client.put(
            "/model-instances/7", json=normalized_snapshot
        )
        assert normalized_resp.status_code == 200, normalized_resp.text

    model_lookup.assert_not_awaited()
    worker_lookup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("report_kind", ["stale_cached_indexes", "fresh_db_indexes"])
async def test_active_worker_rekey_uses_fresh_worker_inventory_over_auth_cache(
    report_api, monkeypatch, report_kind
):
    from gpustack.scheduler import scheduler
    from gpustack.schemas.models import ComputedResourceClaim, GPUTypeSelector
    from gpustack.schemas.workers import (
        GPUDeviceStatus,
        MemoryInfo,
        SystemReserved,
        Worker,
        WorkerStateEnum,
    )

    api = report_api
    model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        gpu_type_selector=GPUTypeSelector(type="h100-whole"),
    )
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))

    per_card = 80 * 1024**3
    api.ctx.user.worker.status = WorkerStatus(
        memory=MemoryInfo(total=256 * 1024**3, is_unified_memory=False),
        gpu_devices=[
            GPUDeviceStatus(
                index=5,
                uuid="GPU-uuid-3",
                name="H100",
                type="cuda",
                vendor="NVIDIA",
                memory=MemoryInfo(total=per_card),
            ),
            GPUDeviceStatus(
                index=6,
                uuid="GPU-uuid-4",
                name="H100",
                type="cuda",
                vendor="NVIDIA",
                memory=MemoryInfo(total=per_card),
            ),
        ],
    )

    fresh_worker = Worker(
        id=1,
        name="worker-1",
        ip="10.0.0.1",
        ifname="eth0",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        system_reserved=SystemReserved(ram=0, vram=0),
        status=WorkerStatus(
            memory=MemoryInfo(total=256 * 1024**3, is_unified_memory=False),
            gpu_devices=[
                GPUDeviceStatus(
                    index=3,
                    uuid="GPU-uuid-3",
                    name="H100",
                    type="cuda",
                    vendor="NVIDIA",
                    memory=MemoryInfo(total=per_card),
                ),
                GPUDeviceStatus(
                    index=4,
                    uuid="GPU-uuid-4",
                    name="H100",
                    type="cuda",
                    vendor="NVIDIA",
                    memory=MemoryInfo(total=per_card),
                ),
            ],
        ),
    )
    worker_lookup = AsyncMock(return_value=fresh_worker)
    monkeypatch.setattr(routes.Worker, "one_by_id", worker_lookup)

    stored_claim = ComputedResourceClaim(vram={0: per_card, 1: per_card})
    api.instance.distributed_servers = None
    api.instance.gpu_type = "cuda"
    api.instance.gpu_indexes = None
    api.instance.gpu_addresses = None
    api.instance.computed_resource_claim = stored_claim

    payload = api.instance.model_dump(mode="json")
    payload["state"] = "starting"
    payload["gpu_addresses"] = ["GPU-uuid-3", "GPU-uuid-4"]
    if report_kind == "stale_cached_indexes":
        payload["gpu_indexes"] = [5, 6]
        payload["computed_resource_claim"] = {"vram": {"5": per_card, "6": per_card}}
    else:
        payload["gpu_indexes"] = [3, 4]
        payload["computed_resource_claim"] = {"vram": {"3": per_card, "4": per_card}}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        response = await client.put("/model-instances/7", json=payload)

    assert response.status_code == 200, response.text
    worker_lookup.assert_awaited_once_with(api.session, 1, refresh=True)
    if report_kind == "stale_cached_indexes":
        assert api.instance.gpu_indexes is None
        assert api.instance.gpu_addresses is None
        assert api.instance.computed_resource_claim.vram == {0: per_card, 1: per_card}
    else:
        assert api.instance.gpu_indexes == [3, 4]
        assert api.instance.gpu_addresses == ["GPU-uuid-3", "GPU-uuid-4"]
        assert api.instance.computed_resource_claim.vram == {3: per_card, 4: per_card}
        competing = {
            99: SimpleNamespace(
                worker=fresh_worker,
                overcommit=False,
                gpu_type="cuda",
                gpu_indexes=[4],
                computed_resource_claim=ComputedResourceClaim(vram={4: 79 * 1024**3}),
                subordinate_workers=None,
            )
        }
        assert not scheduler._vram_reservations_fit(
            {1: fresh_worker},
            {1: {"cuda": {4: 79 * 1024**3}}},
            [api.instance],
            competing,
        )
