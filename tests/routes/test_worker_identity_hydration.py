"""Tests for worker identity hydration across model files, cache services,
and cache service instances (list, detail, write, and watch streams)."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext
from gpustack.mixins import active_record as active_record_module
from gpustack.routes import cache_service_instances as instances_route
from gpustack.routes import cache_services as cache_services_route
from gpustack.routes import model_files as model_files_route
from gpustack.server import services as services_module
from gpustack.server.bus import Event, EventBus, EventType
from gpustack.server.cache import cache as server_cache
from gpustack.server.services import WorkerService
from gpustack.schemas.cache_providers import (
    CacheProvider,
    CacheProviderField,
    CacheProviderIntegration,
    CacheProviderL2Backend,
    CacheProviderL2Field,
    CacheProviderVersionConfig,
)
from gpustack.schemas.cache_services import (
    CacheService,
    CacheServiceBase,
    CacheServiceConfig,
    CacheServiceCreate,
    CacheServiceInstance,
    CacheServiceInstanceBase,
    CacheServiceInstancePublic,
    CacheServiceInstanceUpdate,
    CacheServiceL2Storage,
    CacheServicePublic,
    CacheServiceStateEnum,
    CacheServiceUpdate,
)
from gpustack.schemas.common import ListParams
from gpustack.schemas.model_files import (
    ModelFile,
    ModelFileBase,
    ModelFileCreate,
    ModelFileListParams,
    ModelFilePublic,
    ModelFileStateEnum,
    ModelFileUpdate,
)
from gpustack.schemas.models import SourceEnum
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.workers import Worker, WorkerStateEnum

ORG_ID = 42
NOW = datetime(2026, 7, 1, tzinfo=timezone.utc)


def _user_ctx(principal_id: int = ORG_ID) -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=principal_id,
        org_role=OrgRole.OWNER,
        current_is_personal_scope=False,
    )


def _system_ctx(scoped_cluster_id=None) -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(kind=PrincipalType.SYSTEM),
        is_platform_admin=False,
        current_principal_id=None,
        org_role=None,
        scoped_cluster_id=scoped_cluster_id,
        scoped_cluster_owner_id=ORG_ID,
    )


def _worker_row(worker_id: int, name: str, ip: str, cluster_id: int = 10) -> Worker:
    return Worker(
        id=worker_id,
        name=name,
        ip=ip,
        hostname=f"host-{worker_id}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"uuid-{worker_id}",
        cluster_id=cluster_id,
        owner_principal_id=ORG_ID,
        state=WorkerStateEnum.READY,
        created_at=NOW,
        updated_at=NOW,
    )


def _provider_with_secret() -> CacheProvider:
    return CacheProvider(
        name="LMCache",
        topology="replicas",
        default_version="v1",
        versions={"v1": CacheProviderVersionConfig(image="lmcache:v1")},
        inference_backend_integrations=[CacheProviderIntegration(backend="vLLM")],
        fields=[CacheProviderField(name="ram_size", type="number", required=True)],
        l2_adapter_flag="--l2-adapter",
        l2_backends={
            "resp": CacheProviderL2Backend(
                fields=[
                    CacheProviderL2Field(name="host", required=True),
                    CacheProviderL2Field(name="port", type="number", required=True),
                    CacheProviderL2Field(name="password", type="password"),
                ]
            )
        },
    )


@pytest_asyncio.fixture
async def hydration_db(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Worker.__table__.create)
        await conn.run_sync(ModelFile.__table__.create)
        await conn.run_sync(CacheService.__table__.create)
        await conn.run_sync(CacheServiceInstance.__table__.create)

    async with AsyncSession(engine) as session:
        session.add_all(
            [
                _worker_row(1, "worker-alpha", "10.0.0.1", cluster_id=10),
                _worker_row(2, "worker-beta", "10.0.0.2", cluster_id=10),
            ]
        )
        session.add_all(
            [
                ModelFile(
                    id=101,
                    source=SourceEnum.HUGGING_FACE,
                    huggingface_repo_id="org/model-a",
                    worker_id=1,
                    cluster_id=10,
                    owner_principal_id=ORG_ID,
                    state=ModelFileStateEnum.READY,
                    created_at=NOW,
                    updated_at=NOW,
                ),
                ModelFile(
                    id=102,
                    source=SourceEnum.HUGGING_FACE,
                    huggingface_repo_id="org/model-b",
                    worker_id=999,  # deleted/missing worker
                    cluster_id=10,
                    owner_principal_id=ORG_ID,
                    state=ModelFileStateEnum.READY,
                    created_at=NOW,
                    updated_at=NOW,
                ),
            ]
        )
        session.add_all(
            [
                CacheService(
                    id=201,
                    name="svc-pinned",
                    provider_name="LMCache",
                    provider_version="v1",
                    cluster_id=10,
                    worker_id=1,
                    owner_principal_id=ORG_ID,
                    state=CacheServiceStateEnum.RUNNING,
                    config=CacheServiceConfig(
                        fields={"ram_size": 20},
                        l2_storages=[
                            CacheServiceL2Storage(
                                backend="resp",
                                params={
                                    "host": "10.0.0.9",
                                    "port": 6379,
                                    "password": "secret",
                                },
                            )
                        ],
                    ),
                    created_at=NOW,
                    updated_at=NOW,
                ),
                CacheService(
                    id=202,
                    name="svc-auto",
                    provider_name="LMCache",
                    provider_version="v1",
                    cluster_id=10,
                    worker_id=None,
                    owner_principal_id=ORG_ID,
                    state=CacheServiceStateEnum.RUNNING,
                    created_at=NOW,
                    updated_at=NOW,
                ),
                CacheService(
                    id=203,
                    name="svc-missing-worker",
                    provider_name="LMCache",
                    provider_version="v1",
                    cluster_id=10,
                    worker_id=999,
                    owner_principal_id=ORG_ID,
                    state=CacheServiceStateEnum.RUNNING,
                    created_at=NOW,
                    updated_at=NOW,
                ),
            ]
        )
        session.add_all(
            [
                CacheServiceInstance(
                    id=301,
                    name="svc-pinned-aaa",
                    cache_service_id=201,
                    worker_id=1,
                    cluster_id=10,
                    state=CacheServiceStateEnum.RUNNING,
                    created_at=NOW,
                    updated_at=NOW,
                ),
                CacheServiceInstance(
                    id=302,
                    name="svc-pinned-bbb",
                    cache_service_id=201,
                    worker_id=2,
                    cluster_id=10,
                    state=CacheServiceStateEnum.RUNNING,
                    created_at=NOW,
                    updated_at=NOW,
                ),
                CacheServiceInstance(
                    id=303,
                    name="svc-pinned-ccc",
                    cache_service_id=201,
                    worker_id=999,
                    cluster_id=10,
                    state=CacheServiceStateEnum.ERROR,
                    created_at=NOW,
                    updated_at=NOW,
                ),
            ]
        )
        await session.commit()

    def session_factory():
        return AsyncSession(engine, expire_on_commit=False)

    monkeypatch.setattr(model_files_route, "async_session", session_factory)
    monkeypatch.setattr(cache_services_route, "async_session", session_factory)
    monkeypatch.setattr(instances_route, "async_session", session_factory)
    monkeypatch.setattr(services_module, "async_session", session_factory)
    monkeypatch.setattr(active_record_module, "async_session", session_factory)

    await server_cache.clear()
    active_record_module._REPLAY_EVENTS_CACHE.clear()
    active_record_module._REPLAY_INDEX_CACHE.clear()

    provider = _provider_with_secret()
    monkeypatch.setattr(
        cache_services_route,
        "get_cache_provider",
        AsyncMock(return_value=provider),
    )
    monkeypatch.setattr(
        cache_services_route,
        "get_cache_providers",
        AsyncMock(return_value=[provider]),
    )

    yield engine
    await server_cache.clear()
    active_record_module._REPLAY_EVENTS_CACHE.clear()
    active_record_module._REPLAY_INDEX_CACHE.clear()
    await engine.dispose()


# ---- Schema field-boundary guarantees ----


def test_public_only_fields_are_not_on_input_schemas():
    for schema in (ModelFileBase, ModelFileCreate, ModelFileUpdate):
        assert "cluster_id" not in schema.model_fields
        assert "worker_name" not in schema.model_fields
    assert "cluster_id" in ModelFilePublic.model_fields
    assert "worker_name" in ModelFilePublic.model_fields

    for schema in (CacheServiceBase, CacheServiceCreate, CacheServiceUpdate):
        assert "worker_name" not in schema.model_fields
    assert "worker_name" in CacheServicePublic.model_fields

    for schema in (CacheServiceInstanceBase, CacheServiceInstanceUpdate):
        assert "worker_name" not in schema.model_fields
        assert "worker_ip" not in schema.model_fields
    assert "worker_name" in CacheServiceInstancePublic.model_fields
    assert "worker_ip" in CacheServiceInstancePublic.model_fields


# ---- BE-1: ModelFilePublic cluster_id & worker_name ----


@pytest.mark.asyncio
async def test_model_files_list_and_detail_hydrate_cluster_id_and_worker_name(
    hydration_db,
):
    page = await model_files_route.get_model_files(
        _user_ctx(), ModelFileListParams(page=1, perPage=10)
    )
    by_id = {item.id: item for item in page.items}
    assert by_id[101].cluster_id == 10
    assert by_id[101].worker_name == "worker-alpha"
    assert by_id[102].cluster_id == 10
    assert by_id[102].worker_name is None

    async with AsyncSession(hydration_db) as session:
        detail_existing = await model_files_route.get_model_file(
            session, _user_ctx(), 101
        )
        detail_missing = await model_files_route.get_model_file(
            session, _user_ctx(), 102
        )
    assert detail_existing.cluster_id == 10
    assert detail_existing.worker_name == "worker-alpha"
    assert detail_missing.cluster_id == 10
    assert detail_missing.worker_name is None


@pytest.mark.asyncio
async def test_model_files_watch_hydrates_worker_name_and_handles_deleted_and_errors(
    hydration_db, monkeypatch
):
    present = ModelFile(
        id=101,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model-a",
        worker_id=1,
        cluster_id=10,
        owner_principal_id=ORG_ID,
        state=ModelFileStateEnum.READY,
        created_at=NOW,
        updated_at=NOW,
    )
    missing_worker = present.model_copy(update={"id": 102, "worker_id": 999})

    async def subscribe(**kwargs):
        yield Event(type=EventType.CREATED, data=present)
        yield Event(type=EventType.UPDATED, data=missing_worker)
        yield Event(type=EventType.DELETED, data={"id": 101})

    monkeypatch.setattr(ModelFile, "subscribe", subscribe)
    response = await model_files_route.get_model_files(
        _user_ctx(), ModelFileListParams(watch=True)
    )
    frames = [json.loads(frame) async for frame in response.body_iterator]
    assert len(frames) == 2  # ID-only delete isn't matched by owner filter
    assert frames[0]["data"]["cluster_id"] == 10
    assert frames[0]["data"]["worker_name"] == "worker-alpha"
    assert frames[1]["data"]["cluster_id"] == 10
    assert frames[1]["data"]["worker_name"] is None

    # Direct event_transform check for DELETED and DB error resilience
    deleted_event = Event(type=EventType.DELETED, data={"id": 101})
    await model_files_route._hydrate_model_file_event(deleted_event)
    assert deleted_event.data == {"id": 101}

    monkeypatch.setattr(
        model_files_route,
        "resolve_worker_name",
        AsyncMock(side_effect=RuntimeError("db down")),
    )
    updated_event = Event(
        type=EventType.UPDATED,
        data=ModelFilePublic.model_validate(present, from_attributes=True),
    )
    await model_files_route._hydrate_model_file_event(updated_event)
    assert updated_event.data.worker_name is None
    assert updated_event.data.cluster_id == 10


# ---- BE-2: CacheServicePublic worker_name ----


@pytest.mark.asyncio
@pytest.mark.parametrize("is_system", [False, True])
async def test_cache_services_list_and_detail_hydrate_worker_name(
    hydration_db, is_system
):
    ctx = _system_ctx() if is_system else _user_ctx()
    page = await cache_services_route.get_cache_services(
        ctx=ctx, params=ListParams(page=1, perPage=10)
    )
    by_id = {item.id: item for item in page.items}
    assert by_id[201].worker_name == "worker-alpha"
    assert by_id[202].worker_name is None
    assert by_id[203].worker_name is None

    expected_password = (
        "secret" if is_system else cache_services_route.SECRET_PLACEHOLDER
    )
    assert by_id[201].config.l2_storages[0].params["password"] == expected_password

    async with AsyncSession(hydration_db) as session:
        detail = await cache_services_route.get_cache_service(session, ctx, 201)
        detail_none = await cache_services_route.get_cache_service(session, ctx, 202)
        detail_missing = await cache_services_route.get_cache_service(session, ctx, 203)
    assert detail.worker_name == "worker-alpha"
    assert detail.config.l2_storages[0].params["password"] == expected_password
    assert detail_none.worker_name is None
    assert detail_missing.worker_name is None


@pytest.mark.asyncio
@pytest.mark.parametrize("is_system", [False, True])
async def test_cache_services_watch_hydrates_worker_name_and_preserves_redaction(
    hydration_db, monkeypatch, is_system
):
    async with AsyncSession(hydration_db) as session:
        svc_pinned = await CacheService.one_by_id(session, 201)
        svc_missing = await CacheService.one_by_id(session, 203)

    async def subscribe(**kwargs):
        yield Event(type=EventType.CREATED, data=svc_pinned)
        yield Event(type=EventType.UPDATED, data=svc_missing)
        yield Event(type=EventType.DELETED, data=svc_pinned)

    monkeypatch.setattr(CacheService, "subscribe", subscribe)
    ctx = _system_ctx() if is_system else _user_ctx()
    response = await cache_services_route.get_cache_services(
        ctx=ctx, params=ListParams(watch=True)
    )
    frames = [json.loads(frame) async for frame in response.body_iterator]
    assert len(frames) == 3
    assert frames[0]["data"]["worker_name"] == "worker-alpha"
    assert frames[1]["data"]["worker_name"] is None
    # DELETED events skip worker lookup while still preserving redaction for users
    assert frames[2]["data"]["worker_name"] is None
    expected_password = (
        "secret" if is_system else cache_services_route.SECRET_PLACEHOLDER
    )
    assert (
        frames[0]["data"]["config"]["l2_storages"][0]["params"]["password"]
        == expected_password
    )
    assert (
        frames[2]["data"]["config"]["l2_storages"][0]["params"]["password"]
        == expected_password
    )


@pytest.mark.asyncio
async def test_cache_services_watch_worker_lookup_error_keeps_redaction(
    hydration_db, monkeypatch
):
    async with AsyncSession(hydration_db) as session:
        svc_pinned = await CacheService.one_by_id(session, 201)

    monkeypatch.setattr(
        cache_services_route,
        "resolve_worker_name",
        AsyncMock(side_effect=RuntimeError("db error")),
    )
    event = Event(
        type=EventType.UPDATED,
        data=CacheServicePublic.model_validate(svc_pinned, from_attributes=True),
    )
    await cache_services_route._redact_and_hydrate_cache_service_event(event)
    assert event.data.worker_name is None
    assert (
        event.data.config.l2_storages[0].params["password"]
        == cache_services_route.SECRET_PLACEHOLDER
    )
    assert event.data.config.l2_storages[0].params["host"] == "10.0.0.9"


# ---- BE-3: CacheServiceInstancePublic worker_name & worker_ip ----


@pytest.mark.asyncio
async def test_cache_service_instances_of_service_hydrates_worker_identity(
    hydration_db,
):
    async with AsyncSession(hydration_db) as session:
        response = await cache_services_route.get_cache_service_instances_of_service(
            session=session, ctx=_user_ctx(), id=201
        )
    by_id = {item.id: item for item in response.items}
    assert [
        (item.worker_id, item.worker_name, item.worker_ip) for item in response.items
    ] == [
        (1, "worker-alpha", "10.0.0.1"),
        (2, "worker-beta", "10.0.0.2"),
        (999, None, None),
    ]
    assert by_id[301].worker_name == "worker-alpha"


@pytest.mark.asyncio
async def test_cache_service_instances_list_detail_and_update_hydrate_worker_identity(
    hydration_db,
):
    page = await instances_route.get_cache_service_instances(
        ctx=_user_ctx(), params=ListParams(page=1, perPage=10)
    )
    by_id = {item.id: item for item in page.items}
    assert (by_id[301].worker_name, by_id[301].worker_ip) == (
        "worker-alpha",
        "10.0.0.1",
    )
    assert (by_id[302].worker_name, by_id[302].worker_ip) == (
        "worker-beta",
        "10.0.0.2",
    )
    assert (by_id[303].worker_name, by_id[303].worker_ip) == (None, None)

    async with AsyncSession(hydration_db) as session:
        detail = await instances_route.get_cache_service_instance(
            session=session, ctx=_user_ctx(), id=301
        )
        detail_missing = await instances_route.get_cache_service_instance(
            session=session, ctx=_user_ctx(), id=303
        )
        updated = await instances_route.update_cache_service_instance(
            session=session,
            ctx=_system_ctx(scoped_cluster_id=10),
            id=302,
            instance_in=CacheServiceInstanceUpdate(
                state=CacheServiceStateEnum.RUNNING, healthy=True
            ),
        )
    assert (detail.worker_name, detail.worker_ip) == ("worker-alpha", "10.0.0.1")
    assert (detail_missing.worker_name, detail_missing.worker_ip) == (None, None)
    assert (updated.worker_name, updated.worker_ip) == ("worker-beta", "10.0.0.2")


@pytest.mark.asyncio
@pytest.mark.parametrize("is_system", [False, True])
async def test_cache_service_instances_watch_hydrates_worker_identity(
    hydration_db, monkeypatch, is_system
):
    async with AsyncSession(hydration_db) as session:
        inst_1 = await CacheServiceInstance.one_by_id(session, 301)
        inst_missing = await CacheServiceInstance.one_by_id(session, 303)

    async def subscribe(**kwargs):
        yield Event(
            type=EventType.CREATED,
            data=inst_1,
            changed_fields={"state": ("pending", "running")},
        )
        yield Event(type=EventType.UPDATED, data=inst_missing)
        yield Event(type=EventType.DELETED, data={"id": 301})

    monkeypatch.setattr(CacheServiceInstance, "subscribe", subscribe)
    ctx = _system_ctx(scoped_cluster_id=10) if is_system else _user_ctx()
    response = await instances_route.get_cache_service_instances(
        ctx=ctx, params=ListParams(watch=True)
    )
    frames = [json.loads(frame) async for frame in response.body_iterator]
    assert len(frames) == 3
    assert (frames[0]["data"]["worker_name"], frames[0]["data"]["worker_ip"]) == (
        "worker-alpha",
        "10.0.0.1",
    )
    assert (frames[1]["data"]["worker_name"], frames[1]["data"]["worker_ip"]) == (
        None,
        None,
    )
    assert frames[2]["type"] == EventType.DELETED.value
    assert frames[2]["data"] == {"id": 301}


@pytest.mark.asyncio
async def test_cache_service_instances_watch_handles_db_error_gracefully(
    hydration_db, monkeypatch
):
    async with AsyncSession(hydration_db) as session:
        inst_1 = await CacheServiceInstance.one_by_id(session, 301)

    monkeypatch.setattr(
        instances_route,
        "resolve_worker_identity",
        AsyncMock(side_effect=RuntimeError("db down")),
    )
    event = Event(
        type=EventType.UPDATED,
        data=CacheServiceInstancePublic.model_validate(inst_1, from_attributes=True),
    )
    await instances_route._hydrate_instance_event(event)
    assert event.data.worker_name is None
    assert event.data.worker_ip is None


@pytest.mark.asyncio
async def test_fetch_worker_identity_helpers_exclude_soft_deleted_workers(hydration_db):
    from gpustack.routes.worker_identity import (
        fetch_worker_identities,
        fetch_worker_names,
        resolve_worker_identity,
        resolve_worker_name,
    )

    soft_deleted = _worker_row(3, "worker-deleted", "10.0.0.3", cluster_id=10)
    soft_deleted.deleted_at = NOW
    async with AsyncSession(hydration_db) as session:
        session.add(soft_deleted)
        await session.commit()

    async with AsyncSession(hydration_db) as session:
        names = await fetch_worker_names(session, [1, 3, 999])
        identities = await fetch_worker_identities(session, [1, 3, 999])

    assert names == {1: "worker-alpha"}
    assert identities == {1: ("worker-alpha", "10.0.0.1")}

    assert await resolve_worker_name(1) == "worker-alpha"
    assert await resolve_worker_name(3) is None
    assert await resolve_worker_name(999) is None
    assert await resolve_worker_identity(1) == ("worker-alpha", "10.0.0.1")
    assert await resolve_worker_identity(3) == (None, None)
    assert await resolve_worker_identity(999) == (None, None)


def test_watch_hydration_transforms_are_not_marked_cacheable():
    assert (
        getattr(model_files_route._hydrate_model_file_event, "_cacheable", False)
        is False
    )
    assert (
        getattr(cache_services_route._hydrate_cache_service_event, "_cacheable", False)
        is False
    )
    assert (
        getattr(
            cache_services_route._redact_and_hydrate_cache_service_event,
            "_cacheable",
            False,
        )
        is False
    )
    assert (
        getattr(instances_route._hydrate_instance_event, "_cacheable", False) is False
    )
    assert (
        getattr(
            instances_route._project_and_hydrate_instance_event, "_cacheable", False
        )
        is False
    )


async def _collect_replay_frames(response, count: int):
    frames = []
    iterator = response.body_iterator
    try:
        async for frame in iterator:
            frames.append(json.loads(frame))
            if len(frames) >= count:
                break
    finally:
        await iterator.aclose()
    return frames


@pytest.mark.asyncio
async def test_watch_replay_reflects_worker_rename_between_watches(
    hydration_db, monkeypatch
):
    """Real replay path: renaming a worker between two watches must not replay
    stale worker_name/worker_ip from an event frame cache."""
    monkeypatch.setattr(active_record_module, "event_bus", EventBus())

    # Watch #1 populates ModelFile / CacheService / CacheServiceInstance cached_all
    # and shared replay Event objects.
    mf_resp_1 = await model_files_route.get_model_files(
        _user_ctx(), ModelFileListParams(watch=True)
    )
    mf_frames_1 = await _collect_replay_frames(mf_resp_1, 2)
    mf_by_id_1 = {f["data"]["id"]: f["data"] for f in mf_frames_1}
    assert mf_by_id_1[101]["worker_name"] == "worker-alpha"
    assert mf_by_id_1[102]["worker_name"] is None

    cs_resp_1 = await cache_services_route.get_cache_services(
        ctx=_system_ctx(), params=ListParams(watch=True)
    )
    cs_frames_1 = await _collect_replay_frames(cs_resp_1, 3)
    cs_by_id_1 = {f["data"]["id"]: f["data"] for f in cs_frames_1}
    assert cs_by_id_1[201]["worker_name"] == "worker-alpha"

    inst_resp_1 = await instances_route.get_cache_service_instances(
        ctx=_user_ctx(), params=ListParams(watch=True)
    )
    inst_frames_1 = await _collect_replay_frames(inst_resp_1, 3)
    inst_by_id_1 = {f["data"]["id"]: f["data"] for f in inst_frames_1}
    assert (inst_by_id_1[301]["worker_name"], inst_by_id_1[301]["worker_ip"]) == (
        "worker-alpha",
        "10.0.0.1",
    )

    # Rename worker 1 and update its IP via WorkerService (invalidating
    # WorkerService.get_by_id cache) without touching any streamed resource row.
    async with AsyncSession(hydration_db, expire_on_commit=False) as session:
        worker = await Worker.one_by_id(session, 1)
        await WorkerService(session).update(
            worker, {"name": "worker-alpha-renamed", "ip": "10.0.0.99"}
        )

    # Watch #2 reuses the same cached_all replay snapshot and must see the new identity.
    mf_resp_2 = await model_files_route.get_model_files(
        _user_ctx(), ModelFileListParams(watch=True)
    )
    mf_frames_2 = await _collect_replay_frames(mf_resp_2, 2)
    mf_by_id_2 = {f["data"]["id"]: f["data"] for f in mf_frames_2}
    assert mf_by_id_2[101]["worker_name"] == "worker-alpha-renamed"
    assert mf_by_id_2[102]["worker_name"] is None

    cs_resp_2 = await cache_services_route.get_cache_services(
        ctx=_system_ctx(), params=ListParams(watch=True)
    )
    cs_frames_2 = await _collect_replay_frames(cs_resp_2, 3)
    cs_by_id_2 = {f["data"]["id"]: f["data"] for f in cs_frames_2}
    assert cs_by_id_2[201]["worker_name"] == "worker-alpha-renamed"

    inst_resp_2 = await instances_route.get_cache_service_instances(
        ctx=_user_ctx(), params=ListParams(watch=True)
    )
    inst_frames_2 = await _collect_replay_frames(inst_resp_2, 3)
    inst_by_id_2 = {f["data"]["id"]: f["data"] for f in inst_frames_2}
    assert (inst_by_id_2[301]["worker_name"], inst_by_id_2[301]["worker_ip"]) == (
        "worker-alpha-renamed",
        "10.0.0.99",
    )


@pytest.mark.asyncio
async def test_watch_replay_recovers_after_failed_lookup_and_caches_per_worker(
    hydration_db, monkeypatch
):
    """Real replay path: a transient DB failure during one watch must not poison
    subsequent watches with worker_name=null, and healthy lookups must reuse the
    per-worker WorkerService.get_by_id cache across replays."""
    monkeypatch.setattr(active_record_module, "event_bus", EventBus())

    # Add a second model file pointing to worker 1 so replay exercises caching
    # across multiple rows for the same worker.
    async with AsyncSession(hydration_db) as session:
        session.add(
            ModelFile(
                id=103,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/model-c",
                worker_id=1,
                cluster_id=10,
                owner_principal_id=ORG_ID,
                state=ModelFileStateEnum.READY,
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await session.commit()

    orig_one_by_id = Worker.one_by_id.__func__
    lookup_calls = []
    fail_worker_1 = True

    async def flaky_one_by_id(cls, session, id, *args, **kwargs):
        lookup_calls.append(id)
        if fail_worker_1 and id == 1:
            raise RuntimeError("transient db error")
        return await orig_one_by_id(cls, session, id, *args, **kwargs)

    monkeypatch.setattr(Worker, "one_by_id", classmethod(flaky_one_by_id))

    # Watch #1 sees DB failure for worker 1 -> degrades to worker_name=None.
    mf_resp_1 = await model_files_route.get_model_files(
        _user_ctx(), ModelFileListParams(watch=True)
    )
    mf_frames_1 = await _collect_replay_frames(mf_resp_1, 3)
    mf_by_id_1 = {f["data"]["id"]: f["data"] for f in mf_frames_1}
    assert mf_by_id_1[101]["worker_name"] is None
    assert mf_by_id_1[103]["worker_name"] is None
    assert mf_by_id_1[102]["worker_name"] is None

    # DB recovers; watch #2 reuses the same cached_all replay snapshot and must
    # hydrate worker 1 via a single Worker.one_by_id lookup shared by rows 101 & 103.
    fail_worker_1 = False
    lookup_calls.clear()

    mf_resp_2 = await model_files_route.get_model_files(
        _user_ctx(), ModelFileListParams(watch=True)
    )
    mf_frames_2 = await _collect_replay_frames(mf_resp_2, 3)
    mf_by_id_2 = {f["data"]["id"]: f["data"] for f in mf_frames_2}
    assert mf_by_id_2[101]["worker_name"] == "worker-alpha"
    assert mf_by_id_2[103]["worker_name"] == "worker-alpha"
    assert mf_by_id_2[102]["worker_name"] is None
    assert lookup_calls.count(1) == 1

    # Watch #3 hits the warm WorkerService.get_by_id cache with zero new lookups for worker 1.
    lookup_calls.clear()
    mf_resp_3 = await model_files_route.get_model_files(
        _user_ctx(), ModelFileListParams(watch=True)
    )
    mf_frames_3 = await _collect_replay_frames(mf_resp_3, 3)
    mf_by_id_3 = {f["data"]["id"]: f["data"] for f in mf_frames_3}
    assert mf_by_id_3[101]["worker_name"] == "worker-alpha"
    assert mf_by_id_3[103]["worker_name"] == "worker-alpha"
    assert lookup_calls.count(1) == 0


@pytest.mark.asyncio
async def test_cache_service_watch_falls_back_to_blind_redaction_when_provider_lookup_fails(
    hydration_db, monkeypatch
):
    async with AsyncSession(hydration_db) as session:
        svc_pinned = await CacheService.one_by_id(session, 201)

    monkeypatch.setattr(
        cache_services_route,
        "get_cache_provider",
        AsyncMock(side_effect=RuntimeError("catalog unavailable")),
    )
    event = Event(
        type=EventType.UPDATED,
        data=CacheServicePublic.model_validate(svc_pinned, from_attributes=True),
    )
    await cache_services_route._redact_and_hydrate_cache_service_event(event)
    assert event.data.worker_name is None
    assert (
        event.data.config.l2_storages[0].params["password"]
        == cache_services_route.SECRET_PLACEHOLDER
    )
    assert (
        event.data.config.l2_storages[0].params["host"]
        == cache_services_route.SECRET_PLACEHOLDER
    )
