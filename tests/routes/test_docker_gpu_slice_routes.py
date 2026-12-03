from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import BadRequestException
from gpustack.routes import gpu_devices, models
from gpustack.schemas.clusters import ClusterProvider
from gpustack.schemas.stmt import worker_after_create_view_stmt_sqlite
from gpustack.schemas.models import (
    ComputedResourceClaim,
    ModelCreate,
    ModelInstance,
    ModelUpdate,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum, WorkerStatus


def deployment(**overrides):
    return ModelCreate.model_validate(
        {
            "name": "tiny",
            "source": "local_path",
            "local_path": "/models/tiny",
            "backend": "vLLM",
            "cluster_id": 1,
            "gpu_selector": {
                "gpu_ids": ["docker:cuda:0"],
                "docker_slice": {
                    "memory_percent": 25,
                    "compute_percent": 50,
                },
            },
            **overrides,
        }
    )


def host():
    return Worker(
        id=1,
        name="docker",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        system_principal_id=12,
        system_reserved=SimpleNamespace(vram=1000, ram=0),
        status=WorkerStatus.model_validate(
            {
                "docker_daemon_id": "test-engine",
                "memory": {"total": 32000},
                "gpu_devices": [
                    {
                        "index": 0,
                        "type": "cuda",
                        "name": "RTX 4090",
                        "docker_slice_supported": True,
                        "uuid": "GPU-test",
                        "memory": {"total": 16000},
                    }
                ],
            }
        ),
    )


@pytest.mark.asyncio
async def test_create_requires_docker_capable_worker_and_stop_works_offline(
    monkeypatch,
):
    worker = host()
    cluster = SimpleNamespace(provider=ClusterProvider.Docker)
    monkeypatch.setattr(models.Cluster, "one_by_id", AsyncMock(return_value=cluster))
    lookup = AsyncMock(return_value=worker)
    monkeypatch.setattr(models.WorkerService, "get_by_cluster_id_name", lookup)
    await models.validate_model_in(None, deployment())
    worker.status.gpu_devices[0].docker_slice_supported = False
    with pytest.raises(BadRequestException) as refused:
        await models.validate_model_in(None, deployment())
    assert "has not enabled" in refused.value.message
    lookup.reset_mock()
    worker.state = WorkerStateEnum.NOT_READY
    stopped = deployment(replicas=0)
    await models.validate_model_in(None, stopped)
    patch = ModelUpdate(name="tiny", source="local_path", local_path="/models/tiny")
    await models.validate_model_in(None, patch, stored=stopped)
    lookup.assert_awaited_once()
    assert stopped.gpu_selector.docker_slice.gpu_uuid is None
    cluster.provider = ClusterProvider.Kubernetes
    with pytest.raises(BadRequestException) as wrong_provider:
        await models.validate_model_in(None, deployment())
    assert "Docker cluster" in wrong_provider.value.message


@pytest.mark.asyncio
async def test_zero_replica_index_only_create_pins_present_gpu(monkeypatch):
    worker = host()
    monkeypatch.setattr(
        models.Cluster,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(provider=ClusterProvider.Docker)),
    )
    monkeypatch.setattr(
        models.WorkerService, "get_by_cluster_id_name", AsyncMock(return_value=worker)
    )
    stopped = deployment(replicas=0)
    await models.validate_model_in(None, stopped)
    assert stopped.gpu_selector.docker_slice.gpu_uuid == "GPU-test"

    worker.status.gpu_devices[0].index = 1
    worker.status.gpu_devices.append(
        worker.status.gpu_devices[0].model_copy(
            update={"uuid": "GPU-other", "index": 0}
        )
    )
    start = ModelUpdate(
        name="tiny", source="local_path", local_path="/models/tiny", replicas=1
    )
    await models.validate_model_in(None, start, stored=stopped)
    assert stopped.gpu_selector.docker_slice.gpu_uuid == "GPU-test"


@pytest.mark.asyncio
async def test_pausing_an_unbound_schedule_needs_no_current_gpu(monkeypatch):
    from tests.routes.test_model_pause import schedule

    stored = deployment(replicas=0, scaling_schedule=schedule(paused=False))
    plan = stored.scaling_schedule
    patch = ModelUpdate(
        name=stored.name,
        source=stored.source,
        local_path=stored.local_path,
        replicas=0,
        scaling_schedule=plan.model_copy(update={"paused": True}),
    )
    monkeypatch.setattr(
        models.Cluster,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(provider=ClusterProvider.Docker)),
    )
    lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(models.WorkerService, "get_by_cluster_id_name", lookup)
    await models.validate_model_in(None, patch, stored=stored)
    lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_worker_without_daemon_identity_is_unavailable(monkeypatch):
    worker = host()
    worker.status.docker_daemon_id = None
    monkeypatch.setattr(
        models.Cluster,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(provider=ClusterProvider.Docker)),
    )
    monkeypatch.setattr(
        models.WorkerService, "get_by_cluster_id_name", AsyncMock(return_value=worker)
    )
    with pytest.raises(BadRequestException):
        await models.validate_model_in(None, deployment())


@pytest.mark.asyncio
async def test_capacity_marks_duplicate_registration_across_clusters(
    monkeypatch, capacity_session
):
    worker = host()
    monkeypatch.setattr(Worker, "all_by_ids", AsyncMock(return_value=[worker]))
    for ident in (1, 2):
        capacity_session.add(
            Worker(
                id=ident,
                name=f"worker-{ident}",
                hostname=f"node-{ident}",
                worker_uuid=f"worker-uuid-{ident}",
                ip="127.0.0.1",
                ifname="lo",
                port=10150,
                cluster_id=ident,
                status=worker.status,
            )
        )
    await capacity_session.commit()
    item = SimpleNamespace(worker_id=worker.id, uuid=worker.status.gpu_devices[0].uuid)
    await gpu_devices._add_docker_slice_capacity(capacity_session, [item])
    assert (
        item.docker_slice_capacity.memory_bytes
        == item.docker_slice_capacity.compute_percent
        == 0
    )
    assert item.docker_slice_capacity.duplicate_registration
    retired = await Worker.one_by_id(capacity_session, 2)
    retired.deleted_at = datetime.now(timezone.utc)
    await capacity_session.commit()
    await gpu_devices._add_docker_slice_capacity(capacity_session, [item])
    assert not item.docker_slice_capacity.duplicate_registration
    assert item.docker_slice_capacity.compute_percent == 100


@pytest_asyncio.fixture
async def capacity_session():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Worker.__table__.create)
            await conn.run_sync(ModelInstance.__table__.create)
            await conn.execute(text(worker_after_create_view_stmt_sqlite))
        async with AsyncSession(engine) as db:
            yield db
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("whole", [False, True])
async def test_visible_device_counts_claim_from_a_different_cluster(
    monkeypatch, whole, capacity_session
):
    worker = host()
    view = SimpleNamespace(
        worker_id=worker.id, uuid="GPU-test", docker_slice_capacity=None
    )
    monkeypatch.setattr(Worker, "all_by_ids", AsyncMock(return_value=[worker]))
    claim = ComputedResourceClaim(
        vram={3: 4000},
        docker_gpu_uuids={3: "GPU-test"} if whole else None,
        docker_slice=(
            None
            if whole
            else {"gpu_uuid": "GPU-test", "memory_bytes": 4000, "compute_percent": 25}
        ),
    )
    capacity_session.add(
        ModelInstance(
            name="old",
            model_id=1,
            model_name="tiny",
            owner_principal_id=2,
            cluster_id=2,
            worker_id=27,
            gpu_type="cuda",
            gpu_indexes=[3],
            source="local_path",
            local_path="/models/tiny",
            state="running",
            computed_resource_claim=claim,
        )
    )
    await capacity_session.commit()
    await gpu_devices._add_docker_slice_capacity(capacity_session, [view])
    assert view.docker_slice_capacity.whole_card_busy is whole
    assert view.docker_slice_capacity.compute_percent == (0 if whole else 75)
    assert view.docker_slice_capacity.memory_bytes == (0 if whole else 11000)


@pytest.mark.asyncio
async def test_saved_uuid_survives_index_only_edit_after_reenumeration(monkeypatch):
    worker = host()
    monkeypatch.setattr(
        models.Cluster,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(provider=ClusterProvider.Docker)),
    )
    monkeypatch.setattr(
        models.WorkerService, "get_by_cluster_id_name", AsyncMock(return_value=worker)
    )
    stored = deployment()
    await models.validate_model_in(None, stored)
    pinned = stored.gpu_selector.docker_slice.gpu_uuid
    assert pinned == worker.status.gpu_devices[0].uuid
    card = worker.status.gpu_devices[0]
    worker.status.gpu_devices = [
        card.model_copy(update={"uuid": "GPU-replacement"}),
        card.model_copy(update={"index": 1}),
    ]
    patch = ModelUpdate.model_validate(deployment().model_dump(exclude_unset=True))
    await models.validate_model_in(None, patch, stored=stored)
    assert patch.gpu_selector.docker_slice.gpu_uuid == pinned
    patch.gpu_selector.docker_slice.gpu_uuid = "GPU-replacement"
    await models.validate_model_in(None, patch, stored=stored)
    assert patch.gpu_selector.docker_slice.gpu_uuid == "GPU-replacement"
    assert stored.gpu_selector.docker_slice.gpu_uuid == pinned


@pytest.mark.asyncio
async def test_capacity_counts_retiring_bindings_and_releases_after_removal(
    monkeypatch,
):
    worker = host()
    visible = SimpleNamespace(worker_id=1, uuid="GPU-test", docker_slice_capacity=None)
    monkeypatch.setattr(
        gpu_devices, "_duplicate_device_registrations", AsyncMock(return_value=[])
    )
    other = SimpleNamespace(worker_id=2, uuid="GPU-other", docker_slice_capacity=None)
    rows = []
    monkeypatch.setattr(Worker, "all_by_ids", AsyncMock(return_value=[worker]))
    monkeypatch.setattr(
        gpu_devices.ModelInstance, "all_by_fields", AsyncMock(return_value=rows)
    )
    row = SimpleNamespace(
        id=1,
        worker_id=1,
        gpu_indexes=[0],
        gpu_type="cuda",
        distributed_servers=None,
        draining_since="waiting",
        computed_resource_claim=ComputedResourceClaim(
            vram={0: 4000},
            docker_slice={
                "gpu_uuid": "GPU-test",
                "memory_bytes": 4000,
                "compute_percent": 50,
            },
        ),
    )
    rows.append(row)
    await gpu_devices._add_docker_slice_capacity(None, [visible, other])
    assert visible.docker_slice_capacity.model_dump() == {
        "memory_bytes": 11000,
        "compute_percent": 50,
        "whole_card_busy": False,
        "duplicate_registration": False,
    }
    assert other.docker_slice_capacity is None
    row.computed_resource_claim = ComputedResourceClaim(vram={0: 1})
    await gpu_devices._add_docker_slice_capacity(None, [visible])
    assert visible.docker_slice_capacity.whole_card_busy
    assert (
        visible.docker_slice_capacity.memory_bytes
        == visible.docker_slice_capacity.compute_percent
        == 0
    )
    rows.clear()
    await gpu_devices._add_docker_slice_capacity(None, [visible])
    assert visible.docker_slice_capacity.compute_percent == 100
    assert visible.docker_slice_capacity.memory_bytes == 15000


@pytest.mark.asyncio
async def test_reimporting_index_only_yaml_preserves_the_saved_physical_card(
    monkeypatch,
):
    from gpustack.schemas.deployment_document import (
        DeploymentImportRequest,
        load_deployments,
    )

    document = """name: tiny
source: local_path
local_path: /models/tiny
backend: vLLM
replicas: 0
gpu_selector:
  gpu_ids: ['docker:cuda:0']
  docker_slice: { memory_percent: 25, compute_percent: 50 }
"""
    saved = models.Model.model_validate(deployment(replicas=0))
    saved.gpu_selector.docker_slice.gpu_uuid = "GPU-original"
    worker = host()
    monkeypatch.setattr(models.Model, "one_by_fields", AsyncMock(return_value=saved))
    monkeypatch.setattr(models, "_own_model_routes", AsyncMock(return_value=[]))
    monkeypatch.setattr(models, "_overwrite_blockers", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        models.Cluster,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(provider=ClusterProvider.Docker)),
    )
    monkeypatch.setattr(
        models.WorkerService, "get_by_cluster_id_name", AsyncMock(return_value=worker)
    )
    request = DeploymentImportRequest(content=document, cluster_id=1)
    items = await models._plan_import(
        None,
        load_deployments(document),
        request,
        1,
        models._ClusterMaps({"cluster": 1}, {1: "cluster"}, set()),
    )
    assert not items[0].plan.errors
    assert items[0].entry.gpu_selector.docker_slice.gpu_uuid == "GPU-original"
    assert (
        items[0].plan.desired["gpu_selector"]["docker_slice"]["gpu_uuid"]
        == "GPU-original"
    )
