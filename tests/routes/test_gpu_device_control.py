from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from gpustack.api.exceptions import BadRequestException, register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.policies.base import Allocated
from gpustack.policies.resource_view import GPUVram
from gpustack.routes import gpu_devices, models as model_routes
from gpustack.schemas.common import Pagination, PaginatedList
from gpustack.schemas.gpu_devices import GPUDevice, GPUDevicePublic
from gpustack.schemas.models import (
    GPUSelector,
    GPUTypeSelector,
    ModelCreate,
    ModelUpdate,
    RoleSpec,
)
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.workers import (
    GPUDeviceConfig,
    GPUDeviceStatus,
    GPUMaintenance,
    MemoryInfo,
    Worker,
    WorkerStatus,
)
from gpustack.server.bus import Event, EventType
from gpustack.server.db import get_session
from gpustack.server.services import WorkerService
from gpustack.server.worker_allocated_cache import invalidate_worker_gpu_configs


def _gpu_status(index: int, uuid: str, gpu_type: str = "cuda") -> GPUDeviceStatus:
    return GPUDeviceStatus(
        vendor="nvidia",
        type=gpu_type,
        index=index,
        name=f"NVIDIA-A100-{index}",
        uuid=uuid,
        memory=MemoryInfo(total=80 * 1024**3, used=0),
    )


def _gpu_view_row(worker: Worker, gpu: GPUDeviceStatus) -> GPUDevice:
    return GPUDevice(
        id=f"{worker.name}:{gpu.type}:{gpu.index}",
        worker_id=worker.id,
        worker_name=worker.name,
        worker_ip=worker.ip,
        worker_ifname=worker.ifname,
        cluster_id=worker.cluster_id,
        owner_principal_id=worker.owner_principal_id,
        vendor=gpu.vendor,
        type=gpu.type,
        index=gpu.index,
        name=gpu.name,
        uuid=gpu.uuid,
        memory=gpu.memory,
    )


def _worker(
    worker_id: int,
    name: str,
    devices,
    *,
    owner: int = 10,
    cluster_id: int = 1,
    configs=None,
) -> Worker:
    now = datetime.now(timezone.utc)
    return Worker(
        id=worker_id,
        name=name,
        hostname=name,
        ip=f"192.0.2.{worker_id}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"worker-uuid-{worker_id}",
        cluster_id=cluster_id,
        owner_principal_id=owner,
        created_at=now,
        updated_at=now,
        status=WorkerStatus(gpu_devices=devices),
        gpu_device_configs=configs,
    )


def _mock_idle_workers(monkeypatch, workers):
    async def _batch_vram(worker_ids):
        return {wid: Allocated(ram=0, vram={}) for wid in worker_ids}

    async def _load_capacity(_session, worker_ids):
        return {w.id: w for w in workers if w.id in set(worker_ids)}

    monkeypatch.setattr(gpu_devices, "get_workers_model_allocated", _batch_vram)
    monkeypatch.setattr(gpu_devices, "_load_worker_capacity", _load_capacity)


@pytest.fixture
def gpu_api(monkeypatch):
    w1_gpus = [_gpu_status(0, "GPU-10"), _gpu_status(1, "GPU-11")]
    w2_gpus = [_gpu_status(0, "GPU-20")]
    workers_list = [
        _worker(
            1,
            "worker-1",
            w1_gpus,
            configs={
                "uuid:GPU-10": GPUDeviceConfig(
                    uuid="GPU-10",
                    type="cuda",
                    index=0,
                    labels={"tier": "prod", "biz": "search"},
                    maintenance=GPUMaintenance(enabled=True, message="Xid 79"),
                )
            },
        ),
        _worker(2, "worker-2", w2_gpus, cluster_id=2),
    ]
    device_rows = [
        _gpu_view_row(workers_list[0], w1_gpus[0]),
        _gpu_view_row(workers_list[0], w1_gpus[1]),
        _gpu_view_row(workers_list[1], w2_gpus[0]),
    ]

    ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=10,
        org_role=OrgRole.OWNER,
    )
    session = AsyncMock()

    async def _one_by_id(cls, _session, id_val, **_kwargs):
        if cls is GPUDevice:
            return next((d for d in device_rows if d.id == id_val), None)
        if cls is Worker:
            return next((w for w in workers_list if w.id == id_val), None)
        return None

    async def _all_by_fields(
        cls,
        session=None,
        fields=None,
        fuzzy_fields=None,
        extra_conditions=None,
        options=None,
    ):
        if cls is GPUDevice:
            return list(device_rows)
        return list(workers_list)

    async def _paginated_by_query(cls, **_kwargs):
        return PaginatedList[GPUDevice](
            items=list(device_rows),
            pagination=Pagination(
                page=1, perPage=100, total=len(device_rows), totalPage=1
            ),
        )

    async def _load_configs(_session, worker_ids):
        return {
            w.id: w.gpu_device_configs for w in workers_list if w.id in set(worker_ids)
        }

    async def _update_worker(self, worker, source=None, **_kwargs):
        if isinstance(source, dict):
            for k, v in source.items():
                setattr(worker, k, v)
        return worker

    async def _batch_update(self, changed):
        return changed

    async def _get_workers_for_update(self, worker_ids, **_kwargs):
        return [w for w in workers_list if w.id in set(worker_ids)]

    monkeypatch.setattr(GPUDevice, "one_by_id", classmethod(_one_by_id))
    monkeypatch.setattr(GPUDevice, "all_by_fields", classmethod(_all_by_fields))
    monkeypatch.setattr(
        GPUDevice, "paginated_by_query", classmethod(_paginated_by_query)
    )
    monkeypatch.setattr(Worker, "one_by_id", classmethod(_one_by_id))
    monkeypatch.setattr(gpu_devices, "_load_worker_gpu_configs", _load_configs)
    monkeypatch.setattr(
        gpu_devices, "_lookup_device_vram", AsyncMock(return_value=GPUVram())
    )

    _mock_idle_workers(monkeypatch, workers_list)
    monkeypatch.setattr(gpu_devices, "_publish_gpu_device_update", AsyncMock())
    monkeypatch.setattr(WorkerService, "update", _update_worker)
    monkeypatch.setattr(WorkerService, "batch_update", _batch_update)
    monkeypatch.setattr(
        WorkerService, "get_workers_for_update", _get_workers_for_update
    )

    @asynccontextmanager
    async def _fake_async_session():
        yield session

    monkeypatch.setattr(gpu_devices, "async_session", _fake_async_session)

    app = FastAPI()
    register_handlers(app)
    app.include_router(gpu_devices.router, prefix="/v2/gpu-devices")
    state = SimpleNamespace(
        ctx=ctx, workers=workers_list, devices=device_rows, session=session
    )
    app.dependency_overrides[get_tenant_context] = lambda: state.ctx
    app.dependency_overrides[get_session] = lambda: session
    with TestClient(app) as client:
        state.client = client
        yield state


def test_get_gpu_returns_labels_and_maintenance(gpu_api):
    resp = gpu_api.client.get("/v2/gpu-devices/worker-1:cuda:0")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["labels"] == {"tier": "prod", "biz": "search"}
    assert body["maintenance"] == {"enabled": True, "message": "Xid 79"}


def test_put_gpu_supports_partial_update_of_labels_and_maintenance(gpu_api):
    # Update maintenance only -> preserves existing labels.
    resp = gpu_api.client.put(
        "/v2/gpu-devices/worker-1:cuda:0",
        json={"maintenance": {"enabled": False}},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["labels"] == {"tier": "prod", "biz": "search"}
    assert resp.json()["maintenance"] is None

    # Update labels only -> replaces labels without changing maintenance.
    resp = gpu_api.client.put(
        "/v2/gpu-devices/worker-1:cuda:0",
        json={"labels": {"tier": "staging"}},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["labels"] == {"tier": "staging"}
    assert resp.json()["maintenance"] is None


def test_put_gpu_rejects_non_owner_and_cross_tenant(gpu_api):
    gpu_api.ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=10,
        org_role=OrgRole.MEMBER,
    )
    resp = gpu_api.client.put(
        "/v2/gpu-devices/worker-1:cuda:0",
        json={"maintenance": {"enabled": True}},
    )
    assert resp.status_code == 403

    gpu_api.ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=99,
        org_role=OrgRole.OWNER,
    )
    resp = gpu_api.client.put(
        "/v2/gpu-devices/worker-1:cuda:0",
        json={"maintenance": {"enabled": True}},
    )
    assert resp.status_code == 404


def test_batch_update_gpu_labels_merges_and_rolls_back_on_missing(gpu_api):
    resp = gpu_api.client.post(
        "/v2/gpu-devices/labels",
        json={
            "gpu_ids": ["worker-1:cuda:0", "worker-2:cuda:0"],
            "labels": {"pool": "llm"},
        },
    )
    assert resp.status_code == 204, resp.text
    assert gpu_api.workers[0].gpu_device_configs["uuid:GPU-10"].labels == {
        "tier": "prod",
        "biz": "search",
        "pool": "llm",
    }
    assert gpu_api.workers[1].gpu_device_configs["uuid:GPU-20"].labels == {
        "pool": "llm"
    }

    # Missing target rejects entire batch.
    resp = gpu_api.client.post(
        "/v2/gpu-devices/labels",
        json={
            "gpu_ids": ["worker-1:cuda:1", "worker-9:cuda:0"],
            "labels": {"bad": "1"},
        },
    )
    assert resp.status_code == 404
    assert "uuid:GPU-11" not in (gpu_api.workers[0].gpu_device_configs or {})


def test_list_gpus_filters_by_label_and_maintenance(gpu_api):
    resp = gpu_api.client.get("/v2/gpu-devices?maintenance=true")
    assert resp.status_code == 200, resp.text
    assert [i["id"] for i in resp.json()["items"]] == ["worker-1:cuda:0"]

    resp = gpu_api.client.get("/v2/gpu-devices?label=tier=prod&maintenance=false")
    assert resp.status_code == 200, resp.text
    assert resp.json()["items"] == []

    resp = gpu_api.client.get("/v2/gpu-devices?label=tier=prod&label=tier=other")
    assert resp.status_code == 200, resp.text
    assert [i["id"] for i in resp.json()["items"]] == ["worker-1:cuda:0"]


def test_label_options_route_returns_sorted_options(gpu_api):
    exec_result = MagicMock()
    exec_result.all.return_value = gpu_api.workers
    gpu_api.session.exec.return_value = exec_result

    resp = gpu_api.client.get("/v2/gpu-devices/label-options")
    assert resp.status_code == 200, resp.text
    assert resp.json() == [
        {"key": "biz", "values": ["search"]},
        {"key": "tier", "values": ["prod"]},
    ]


@pytest.mark.asyncio
async def test_validate_gpu_type_selector_rejects_gpu_label_selector():
    model_in = ModelCreate(
        name="m1",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="vLLM",
        gpu_type_selector=GPUTypeSelector(type="a100-slice"),
        gpu_selector=GPUSelector(label_selector={"tier": "prod"}),
    )
    with pytest.raises(BadRequestException) as exc_info:
        await model_routes.validate_gpu_type_selector(
            AsyncMock(), model_in, cluster_id=1
        )
    assert "gpu_selector.label_selector" in exc_info.value.message


def test_validate_gpu_selector_conflicts_rejects_sparse_update_role_conflicts():
    from gpustack.validation.pd.common import effective_model_spec

    stored_with_role_type = SimpleNamespace(
        gpu_type_selector=None,
        gpu_selector=None,
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                gpu_type_selector=GPUTypeSelector(type="a100-slice"),
            )
        ],
    )
    sparse_model_label = ModelUpdate(
        name="m1",
        source="huggingface",
        huggingface_repo_id="org/model",
        gpu_selector=GPUSelector(label_selector={"tier": "prod"}),
    )
    with pytest.raises(BadRequestException) as exc_info:
        model_routes._validate_gpu_selector_conflicts(
            effective_model_spec(sparse_model_label, stored_with_role_type)
        )
    assert "gpu_selector.label_selector" in exc_info.value.message

    stored_with_model_type = SimpleNamespace(
        gpu_type_selector=GPUTypeSelector(type="a100-slice"),
        gpu_selector=None,
        roles=None,
    )
    sparse_role_label = ModelUpdate(
        name="m1",
        source="huggingface",
        huggingface_repo_id="org/model",
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                gpu_selector=GPUSelector(label_selector={"tier": "prod"}),
            )
        ],
    )
    with pytest.raises(BadRequestException) as exc_info2:
        model_routes._validate_gpu_selector_conflicts(
            effective_model_spec(sparse_role_label, stored_with_model_type)
        )
    assert "gpu_selector.label_selector" in exc_info2.value.message

    # Explicitly clearing gpu_type_selector while setting label_selector is allowed.
    switch_to_label = ModelUpdate(
        name="m1",
        source="huggingface",
        huggingface_repo_id="org/model",
        gpu_type_selector=None,
        gpu_selector=GPUSelector(label_selector={"tier": "prod"}),
    )
    model_routes._validate_gpu_selector_conflicts(
        effective_model_spec(switch_to_label, stored_with_model_type)
    )

    # Role-level gpu_type_selector combined with model-level or role-level gpu_ids is rejected.
    sparse_model_gpu_ids = ModelUpdate(
        name="m1",
        source="huggingface",
        huggingface_repo_id="org/model",
        gpu_selector=GPUSelector(gpu_ids=["worker-1:cuda:0"]),
    )
    with pytest.raises(BadRequestException) as exc_role_ids:
        model_routes._validate_gpu_selector_conflicts(
            effective_model_spec(sparse_model_gpu_ids, stored_with_role_type)
        )
    assert "gpu_selector.gpu_ids" in exc_role_ids.value.message

    # Model-level gpu_type_selector combined with role-level gpu_ids is rejected.
    sparse_role_gpu_ids = ModelUpdate(
        name="m1",
        source="huggingface",
        huggingface_repo_id="org/model",
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                gpu_selector=GPUSelector(gpu_ids=["worker-1:cuda:0"]),
            )
        ],
    )
    with pytest.raises(BadRequestException) as exc_model_ids:
        model_routes._validate_gpu_selector_conflicts(
            effective_model_spec(sparse_role_gpu_ids, stored_with_model_type)
        )
    assert "gpu_selector.gpu_ids" in exc_model_ids.value.message


def test_put_gpu_internal_error_does_not_leak_exception_details(gpu_api, monkeypatch):
    async def _boom(self, worker, source=None, **_kwargs):
        raise RuntimeError("sensitive database internals")

    monkeypatch.setattr(WorkerService, "update", _boom)
    resp = gpu_api.client.put(
        "/v2/gpu-devices/worker-1:cuda:0",
        json={"maintenance": {"enabled": True}},
    )
    assert resp.status_code == 500
    assert resp.json()["message"] == "Failed to update GPU device"
    assert "sensitive database internals" not in resp.text


@pytest.mark.asyncio
async def test_gpu_control_watch_suppresses_never_matched_deletes(monkeypatch):
    worker = _worker(1, "worker-1", [_gpu_status(0, "GPU-10")])
    device = _gpu_view_row(worker, worker.status.gpu_devices[0])
    current_configs = {}

    async def _fake_get_cached(_worker_id: int):
        return current_configs

    monkeypatch.setattr(gpu_devices, "_get_cached_worker_gpu_configs", _fake_get_cached)
    monkeypatch.setattr(
        gpu_devices, "_lookup_device_vram", AsyncMock(return_value=GPUVram())
    )

    label_groups = gpu_devices._parse_label_filter_groups(["tier=prod"])
    _include, transform = gpu_devices._gpu_control_watch(label_groups, None, {}, {})

    # Unmatched device update must be dropped rather than emitted as DELETED.
    ev_unmatched = Event(
        type=EventType.UPDATED,
        id=device.id,
        data=GPUDevicePublic.model_validate(device.model_dump()),
    )
    await transform(ev_unmatched)
    assert ev_unmatched.type == EventType.UPDATED
    assert GPUDevice._format_event(ev_unmatched) is None

    # Bus DELETED for a never-matched device must also be suppressed.
    ev_never_matched_del = Event(
        type=EventType.DELETED,
        id=device.id,
        data={"id": device.id},
    )
    await transform(ev_never_matched_del)
    assert GPUDevice._format_event(ev_never_matched_del) is None

    # Once the device matches, transform emits CREATED.
    current_configs = {
        "uuid:GPU-10": GPUDeviceConfig(uuid="GPU-10", labels={"tier": "prod"})
    }
    ev_matched = Event(
        type=EventType.UPDATED,
        id=device.id,
        data=GPUDevicePublic.model_validate(device.model_dump()),
    )
    await transform(ev_matched)
    assert ev_matched.type == EventType.CREATED
    assert GPUDevice._format_event(ev_matched) is not None

    # When the previously matched device leaves the filter, transform emits DELETED.
    current_configs = {}
    ev_left = Event(
        type=EventType.UPDATED,
        id=device.id,
        data=GPUDevicePublic.model_validate(device.model_dump()),
    )
    await transform(ev_left)
    assert ev_left.type == EventType.DELETED
    assert ev_left.data == {"id": device.id}
    assert GPUDevice._format_event(ev_left) is not None


@pytest.mark.asyncio
async def test_enrich_device_event_uses_worker_gpu_configs_cache(monkeypatch):
    worker = _worker(901, "worker-cache", [_gpu_status(0, "GPU-901")])
    device = _gpu_view_row(worker, worker.status.gpu_devices[0])
    calls = 0
    stored_configs = {
        "uuid:GPU-901": GPUDeviceConfig(uuid="GPU-901", labels={"tier": "v1"})
    }

    @asynccontextmanager
    async def _fake_async_session():
        yield AsyncMock()

    async def _fake_load(_session, worker_ids):
        nonlocal calls
        calls += 1
        return {wid: stored_configs for wid in worker_ids}

    monkeypatch.setattr(gpu_devices, "async_session", _fake_async_session)
    monkeypatch.setattr(gpu_devices, "_load_worker_gpu_configs", _fake_load)
    monkeypatch.setattr(
        gpu_devices, "_lookup_device_vram", AsyncMock(return_value=GPUVram())
    )
    await invalidate_worker_gpu_configs([901], sync_coordinator=False)

    ev1 = Event(
        type=EventType.UPDATED,
        id=device.id,
        data=GPUDevicePublic.model_validate(device.model_dump()),
    )
    await gpu_devices._enrich_device_event(ev1)
    assert ev1.data.labels == {"tier": "v1"}
    assert calls == 1

    ev2 = Event(
        type=EventType.UPDATED,
        id=device.id,
        data=GPUDevicePublic.model_validate(device.model_dump()),
    )
    await gpu_devices._enrich_device_event(ev2)
    assert ev2.data.labels == {"tier": "v1"}
    assert calls == 1

    stored_configs = {
        "uuid:GPU-901": GPUDeviceConfig(uuid="GPU-901", labels={"tier": "v2"})
    }
    await invalidate_worker_gpu_configs([901], sync_coordinator=False)

    ev3 = Event(
        type=EventType.UPDATED,
        id=device.id,
        data=GPUDevicePublic.model_validate(device.model_dump()),
    )
    await gpu_devices._enrich_device_event(ev3)
    assert ev3.data.labels == {"tier": "v2"}
    assert calls == 2
    await invalidate_worker_gpu_configs([901], sync_coordinator=False)


def test_validate_platform_backend_parameters_handles_gpu_layers_zero_with_label_selector():
    # --gpu-layers=0 with gpu_selector.label_selector (no gpu_ids) returns 400, not TypeError.
    model_with_label = ModelCreate(
        name="m-cpu",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="llama-box",
        backend_parameters=["--gpu-layers=0"],
        gpu_selector=GPUSelector(label_selector={"tier": "prod"}),
    )
    with pytest.raises(BadRequestException):
        model_routes._validate_platform_backend_parameters(model_with_label)

    # --gpu-layers=0 with gpu_selector.gpus_per_replica only (gpu_ids=None) does not crash.
    model_with_count_only = ModelCreate(
        name="m-cpu-2",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="llama-box",
        backend_parameters=["--gpu-layers=0"],
        gpu_selector=GPUSelector(gpus_per_replica=1),
    )
    model_routes._validate_platform_backend_parameters(model_with_count_only)


def test_coordinator_model_registry_registers_gpudevice():
    from gpustack.server.coordinator.models import _ModelRegistry

    assert _ModelRegistry.get_model("gpudevice") is GPUDevice


@pytest.mark.asyncio
async def test_enrich_device_event_clones_device_for_subscriber_isolation(monkeypatch):
    worker = _worker(902, "worker-iso", [_gpu_status(0, "GPU-902")])
    device = _gpu_view_row(worker, worker.status.gpu_devices[0])
    shared_public = GPUDevicePublic.model_validate(device.model_dump())

    monkeypatch.setattr(
        gpu_devices,
        "_get_cached_worker_gpu_configs",
        AsyncMock(
            return_value={
                "uuid:GPU-902": GPUDeviceConfig(uuid="GPU-902", labels={"tier": "a"})
            }
        ),
    )
    monkeypatch.setattr(
        gpu_devices,
        "_lookup_device_vram",
        AsyncMock(return_value=GPUVram(allocated=2048)),
    )

    ev1 = Event(type=EventType.UPDATED, id=device.id, data=shared_public)
    ev2 = Event(type=EventType.UPDATED, id=device.id, data=shared_public)
    await gpu_devices._enrich_device_event(ev1)
    await gpu_devices._enrich_device_event(ev2)

    assert ev1.data is not shared_public
    assert ev2.data is not shared_public
    assert ev1.data is not ev2.data
    assert shared_public.labels == {}
    assert ev1.data.labels == {"tier": "a"}
    assert ev1.data.memory.allocated == 2048


def test_list_gpus_filtered_preserves_page_minus_one_fetch_all(gpu_api):
    # Mark both remaining GPUs as non-maintenance (worker-1:cuda:1 and worker-2:cuda:0).
    resp = gpu_api.client.get("/v2/gpu-devices?maintenance=false&page=-1&perPage=1")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [i["id"] for i in body["items"]] == [
        "worker-1:cuda:1",
        "worker-2:cuda:0",
    ]
    assert body["pagination"]["page"] == -1
    assert body["pagination"]["total"] == 2


def test_list_gpus_filtered_only_loads_vram_for_returned_page_workers(
    gpu_api, monkeypatch
):
    requested_worker_sets = []

    async def _recording_lookup(worker_ids):
        ids = set(worker_ids)
        requested_worker_sets.append(ids)
        return {wid: Allocated(ram=0, vram={}) for wid in ids}

    monkeypatch.setattr(gpu_devices, "get_workers_model_allocated", _recording_lookup)

    # Zero-match filter must not query allocated VRAM for any worker.
    empty_resp = gpu_api.client.get("/v2/gpu-devices?label=tier=does-not-exist")
    assert empty_resp.status_code == 200, empty_resp.text
    assert empty_resp.json()["items"] == []
    assert requested_worker_sets == []

    # perPage=1 returns only worker-1:cuda:1 and must only load VRAM for worker 1.
    page_resp = gpu_api.client.get("/v2/gpu-devices?maintenance=false&page=1&perPage=1")
    assert page_resp.status_code == 200, page_resp.text
    assert [i["id"] for i in page_resp.json()["items"]] == ["worker-1:cuda:1"]
    assert requested_worker_sets == [{1}]


@pytest.mark.asyncio
async def test_watch_skips_event_and_preserves_membership_on_enrichment_failure(
    monkeypatch,
):
    worker = _worker(1, "worker-1", [_gpu_status(0, "GPU-0"), _gpu_status(1, "GPU-1")])
    d0 = _gpu_view_row(worker, worker.status.gpu_devices[0])
    d1 = _gpu_view_row(worker, worker.status.gpu_devices[1])

    label_groups = gpu_devices._parse_label_filter_groups(["tier=prod"])
    _include, transform = gpu_devices._gpu_control_watch(label_groups, None, {}, {})

    # Unlabeled d0 encounters enrichment timeout: event must be suppressed and not emitted.
    monkeypatch.setattr(
        gpu_devices,
        "_enrich_device_event",
        AsyncMock(side_effect=TimeoutError("lookup timed out")),
    )
    ev_fail = Event(
        type=EventType.CREATED,
        id=d0.id,
        data=GPUDevicePublic.model_validate(d0.model_dump()),
    )
    await transform(ev_fail)
    assert GPUDevice._format_event(ev_fail) is None

    # Matched d1 enters the subscription first.
    async def _enrich_match(event):
        event.data = event.data.model_copy(update={"labels": {"tier": "prod"}})

    monkeypatch.setattr(gpu_devices, "_enrich_device_event", _enrich_match)
    ev_enter = Event(
        type=EventType.UPDATED,
        id=d1.id,
        data=GPUDevicePublic.model_validate(d1.model_dump()),
    )
    await transform(ev_enter)
    assert ev_enter.type == EventType.CREATED

    # A subsequent enrichment failure on d1 skips the event without dropping membership.
    monkeypatch.setattr(
        gpu_devices,
        "_enrich_device_event",
        AsyncMock(side_effect=TimeoutError("lookup timed out")),
    )
    ev_transient_fail = Event(
        type=EventType.UPDATED,
        id=d1.id,
        data=GPUDevicePublic.model_validate(d1.model_dump()),
    )
    await transform(ev_transient_fail)
    assert GPUDevice._format_event(ev_transient_fail) is None

    # A real delete still emits DELETED because membership was preserved.
    ev_delete = Event(type=EventType.DELETED, id=d1.id, data={"id": d1.id})
    await transform(ev_delete)
    assert ev_delete.type == EventType.DELETED


@pytest.mark.asyncio
async def test_sparse_put_validates_gpu_layers_zero_with_label_selector_against_stored(
    monkeypatch,
):
    from gpustack.schemas.models import Model, ModelUpdate

    stored = Model(
        id=10,
        name="gguf-cpu",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="vLLM",
        replicas=1,
        backend_parameters=["--gpu-layers=0"],
    )
    sparse_update = ModelUpdate.model_validate(
        {
            "name": "gguf-cpu",
            "source": "huggingface",
            "huggingface_repo_id": "org/model",
            "gpu_selector": {"label_selector": {"tier": "prod"}},
        }
    )

    monkeypatch.setattr(
        model_routes,
        "load_model_backend_families",
        AsyncMock(return_value={}),
    )
    monkeypatch.setattr(
        model_routes,
        "validate_gpu_ids",
        AsyncMock(return_value=None),
    )

    with pytest.raises(BadRequestException) as exc_info:
        await model_routes.validate_model_in(
            None,
            sparse_update,
            cluster_id=1,
            stored=stored,
        )
    assert "--gpu-layers" in exc_info.value.message


@pytest.mark.asyncio
async def test_stopping_legacy_pd_deployment_bypasses_cluster_vendor_maintenance_check(
    monkeypatch,
):
    from gpustack.schemas.models import DisaggregationSpec, Model, ModelUpdate, RoleSpec
    from gpustack.validation.pd import placement as pd_placement
    from gpustack.validation.pd import runtime as pd_runtime

    stored = Model(
        id=20,
        name="legacy-pd",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="vLLM",
        replicas=1,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1, run_command="router"),
        ],
    )

    monkeypatch.setattr(
        model_routes,
        "load_model_backend_families",
        AsyncMock(return_value={}),
    )
    monkeypatch.setattr(
        pd_runtime,
        "resolve_pairing_model_config",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        pd_placement,
        "validate_gather_layer",
        AsyncMock(return_value=None),
    )
    # Mixed cluster where the last NVIDIA GPU entered maintenance, leaving only Ascend.
    monkeypatch.setattr(
        pd_runtime,
        "cluster_vendors",
        AsyncMock(return_value={"ascend"}),
    )

    stop_update = ModelUpdate.model_validate(
        {
            "name": "legacy-pd",
            "source": "huggingface",
            "huggingface_repo_id": "org/model",
            "replicas": 0,
        }
    )
    await model_routes.validate_model_in(
        None,
        stop_update,
        cluster_id=1,
        stored=stored,
    )

    # Keeping replicas=1 on the same legacy PD deployment is still rejected.
    active_update = ModelUpdate.model_validate(
        {
            "name": "legacy-pd",
            "source": "huggingface",
            "huggingface_repo_id": "org/model",
            "replicas": 1,
        }
    )
    with pytest.raises(BadRequestException) as exc_info:
        await model_routes.validate_model_in(
            None,
            active_update,
            cluster_id=1,
            stored=stored,
        )
    assert "vllm-nixl" in exc_info.value.message


@pytest.mark.asyncio
async def test_label_selector_with_gpus_per_replica_passes_model_and_pd_validation():
    from gpustack.schemas.models import DisaggregationSpec, RoleSpec
    from gpustack.validation.pd.roles import validate_roles

    model = ModelCreate(
        name="labeled-multi-gpu",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="vLLM",
        gpu_selector=GPUSelector(
            label_selector={"tier": "prod"},
            gpus_per_replica=2,
        ),
    )
    await model_routes.validate_gpu_ids(None, model, cluster_id=1)

    pd_model = ModelCreate(
        name="labeled-pd",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                gpu_selector=GPUSelector(
                    label_selector={"tier": "prod"},
                    gpus_per_replica=2,
                ),
            ),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1, run_command="router"),
        ],
    )
    validate_roles(pd_model)


def test_find_worker_gpu_does_not_fall_back_to_slot_when_uuid_mismatches():
    worker = _worker(1, "worker-1", [_gpu_status(0, "GPU-NEW")])
    stale_device = GPUDevice(
        id="worker-1:cuda:0",
        name="NVIDIA H100",
        vendor="nvidia",
        index=0,
        type="cuda",
        uuid="GPU-OLD",
        worker_id=1,
        worker_name="worker-1",
        worker_ip="10.0.0.1",
        cluster_id=1,
    )
    assert gpu_devices._find_worker_gpu(worker, stale_device) is None

    # Devices without a UUID still resolve by (index, type).
    uuidless_worker = _worker(1, "worker-1", [_gpu_status(0, "")])
    uuidless_device = stale_device.model_copy(update={"uuid": ""})
    matched = gpu_devices._find_worker_gpu(uuidless_worker, uuidless_device)
    assert matched is not None
    assert matched.index == 0
