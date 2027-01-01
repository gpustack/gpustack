"""Top-level cache-service-instance route checks.

Instances carry no owner_principal_id: list/watch visibility derives from
the parent service. Cluster-bound system accounts also require a matching
cluster, and writes are reserved for system principals (worker state write-back).
"""

import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.api.exceptions import ForbiddenException, NotFoundException
from gpustack.api.tenant import TenantContext
from gpustack.routes import cache_service_instances as instances_route
from gpustack.schemas.cache_services import (
    CacheServiceInstancePublic,
    CacheServiceInstanceUpdate,
    CacheServiceStateEnum,
)
from gpustack.schemas.common import Pagination
from gpustack.schemas.principals import PrincipalType
from gpustack.server.bus import Event, EventType

ORG_PRINCIPAL = 42


@pytest.fixture(autouse=True)
def _stub_worker_identities(monkeypatch):
    monkeypatch.setattr(
        instances_route, "fetch_worker_identities", AsyncMock(return_value={})
    )


def _user_ctx(principal_id: int = ORG_PRINCIPAL) -> TenantContext:
    user = MagicMock()
    user.kind = PrincipalType.USER
    return TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=principal_id,
        org_role=None,
    )


def _system_ctx(scoped_cluster_id=None) -> TenantContext:
    user = MagicMock()
    user.kind = PrincipalType.SYSTEM
    return TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=None,
        org_role=None,
        scoped_cluster_id=scoped_cluster_id,
        scoped_cluster_owner_id=ORG_PRINCIPAL,
    )


def _params(watch=False) -> SimpleNamespace:
    return SimpleNamespace(page=1, perPage=100, watch=watch)


def _patch_session(monkeypatch):
    @asynccontextmanager
    async def fake_session():
        yield MagicMock()

    monkeypatch.setattr(instances_route, "async_session", fake_session)


def _instance_row(**overrides):
    now = datetime(2026, 1, 1)
    fields = dict(
        id=21,
        name="svc-a1b2c",
        cache_service_id=9,
        worker_id=5,
        cluster_id=3,
        state=CacheServiceStateEnum.RUNNING,
        created_at=now,
        updated_at=now,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _empty_page():
    return SimpleNamespace(
        items=[],
        pagination=Pagination(page=1, perPage=100, total=0, totalPage=0),
    )


# ---- list scoping ----


@pytest.mark.asyncio
async def test_list_scopes_org_users_to_their_services(monkeypatch):
    _patch_session(monkeypatch)
    paginated = AsyncMock(return_value=_empty_page())
    monkeypatch.setattr(
        instances_route.CacheServiceInstance, "paginated_by_query", paginated
    )

    result = await instances_route.get_cache_service_instances(
        ctx=_user_ctx(), params=_params(), cache_service_id=9
    )

    assert result.items == []
    assert result.pagination.total == 0
    call_kwargs = paginated.await_args.kwargs
    assert call_kwargs["fields"] == {"cache_service_id": 9}
    # One derived condition: cache_service_id IN (caller's services).
    conditions = call_kwargs["extra_conditions"]
    assert len(conditions) == 1
    assert "cache_service_id IN" in str(conditions[0])
    assert "owner_principal_id" in str(conditions[0])


@pytest.mark.asyncio
async def test_list_scopes_cluster_system_to_its_cluster(monkeypatch):
    _patch_session(monkeypatch)
    paginated = AsyncMock(return_value=_empty_page())
    monkeypatch.setattr(
        instances_route.CacheServiceInstance, "paginated_by_query", paginated
    )

    await instances_route.get_cache_service_instances(
        ctx=_system_ctx(scoped_cluster_id=3), params=_params()
    )

    conditions = paginated.await_args.kwargs["extra_conditions"]
    assert len(conditions) == 2
    assert "cluster_id" in str(conditions[0])
    assert "cache_service_id IN" in str(conditions[1])
    assert list(conditions[1].compile().params.values()) == [ORG_PRINCIPAL]


@pytest.mark.asyncio
async def test_list_unscoped_for_platform_system(monkeypatch):
    """The legacy platform-level system principal keeps the full bypass."""
    _patch_session(monkeypatch)
    paginated = AsyncMock(return_value=_empty_page())
    monkeypatch.setattr(
        instances_route.CacheServiceInstance, "paginated_by_query", paginated
    )

    await instances_route.get_cache_service_instances(
        ctx=_system_ctx(), params=_params(), worker_id=5
    )

    call_kwargs = paginated.await_args.kwargs
    assert call_kwargs["fields"] == {"worker_id": 5}
    assert call_kwargs["extra_conditions"] == []


# ---- watch scoping ----


def _patch_streaming(monkeypatch):
    captured = {}

    def fake_streaming(fields=None, filter_func=None, **kwargs):
        captured["fields"] = fields
        captured["filter_func"] = filter_func

        async def _empty():
            if False:
                yield ""

        return _empty()

    monkeypatch.setattr(
        instances_route.CacheServiceInstance, "streaming", fake_streaming
    )
    return captured


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["worker", "tenant"])
@pytest.mark.parametrize("id_only", [True, False])
@pytest.mark.parametrize("state_filter", [None, CacheServiceStateEnum.RUNNING])
async def test_filtered_instance_watch_removes_only_visible_rows(
    monkeypatch, caller, id_only, state_filter
):
    _patch_session(monkeypatch)
    service = SimpleNamespace(id=9, owner_principal_id=ORG_PRINCIPAL)
    foreign = SimpleNamespace(id=10, owner_principal_id=ORG_PRINCIPAL + 1)
    monkeypatch.setattr(
        instances_route.CacheService, "all_by_fields", AsyncMock(return_value=[service])
    )
    monkeypatch.setattr(
        instances_route.CacheService,
        "one_by_id",
        AsyncMock(
            side_effect=lambda session, service_id: {9: service, 10: foreign}[
                service_id
            ]
        ),
    )
    now = datetime(2026, 1, 1)
    own = CacheServiceInstancePublic.model_validate(
        {
            **vars(_instance_row()),
            "created_at": now,
            "updated_at": now,
        }
    )
    hidden = [own.model_copy(update={"id": 22, "cache_service_id": 10})]
    if caller == "worker":
        hidden.append(own.model_copy(update={"id": 23, "cluster_id": 4}))
    gone = own.model_copy(update={"state": CacheServiceStateEnum.ERROR})

    async def subscribe(**kwargs):
        for row in [own, *hidden]:
            yield Event(type=EventType.CREATED, data=row)
        for row in [*hidden, gone]:
            yield Event(
                type=EventType.DELETED,
                data={"id": row.id} if id_only else row,
                changed_fields={"state": ("running", "error")},
            )
        yield Event(type=EventType.DELETED, data={"id": own.id})

    monkeypatch.setattr(instances_route.CacheServiceInstance, "subscribe", subscribe)
    ctx = _system_ctx(scoped_cluster_id=3) if caller == "worker" else _user_ctx()
    response = await instances_route.get_cache_service_instances(
        ctx=ctx, params=_params(watch=True), state=state_filter
    )
    frames = [json.loads(frame) async for frame in response.body_iterator]
    assert [(frame["type"], frame["id"]) for frame in frames] == [
        (EventType.CREATED.value, own.id),
        (EventType.DELETED.value, own.id),
    ]
    if id_only or state_filter:
        assert frames[1]["data"] == {"id": own.id}
        assert frames[1]["changed_fields"] == {}
    else:
        assert frames[1]["data"]["state"] == CacheServiceStateEnum.ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
async def test_user_watch_projects_instance_history(monkeypatch, admin):
    _patch_session(monkeypatch)
    monkeypatch.setattr(
        instances_route.CacheService,
        "all_by_fields",
        AsyncMock(return_value=[SimpleNamespace(id=9)]),
    )
    now = datetime(2026, 1, 1)
    row = instances_route.CacheServiceInstance.model_validate(
        {**vars(_instance_row()), "created_at": now, "updated_at": now}
    )
    history = {
        "state": ("pending", "running"),
        "deleted_at": (None, now),
        "cache_service": ([], [{"id": 9}]),
    }

    async def subscribe(**kwargs):
        yield Event(type=EventType.UPDATED, data=row, changed_fields=history)

    monkeypatch.setattr(instances_route.CacheServiceInstance, "subscribe", subscribe)
    ctx = replace(
        _user_ctx(),
        is_platform_admin=admin,
        current_principal_id=None if admin else ORG_PRINCIPAL,
    )
    response = await instances_route.get_cache_service_instances(
        ctx=ctx, params=_params(watch=True)
    )
    (frame,) = [json.loads(frame) async for frame in response.body_iterator]
    assert frame["changed_fields"] == {"state": ["pending", "running"]}
    assert set(history) == {"state", "deleted_at", "cache_service"}


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted_at", [None, "2026-01-01T00:00:00Z"])
async def test_watch_filters_cluster_system_to_its_cluster(monkeypatch, deleted_at):
    captured = _patch_streaming(monkeypatch)
    _patch_session(monkeypatch)
    lookup = AsyncMock(
        return_value=SimpleNamespace(
            owner_principal_id=ORG_PRINCIPAL, deleted_at=deleted_at
        )
    )
    monkeypatch.setattr(instances_route.CacheService, "one_by_id", lookup)

    await instances_route.get_cache_service_instances(
        ctx=_system_ctx(scoped_cluster_id=3), params=_params(watch=True)
    )

    filter_func = captured["filter_func"]
    assert await filter_func(_instance_row(cluster_id=3)) is True
    assert await filter_func(_instance_row(cluster_id=4)) is False
    assert await filter_func(_instance_row(cluster_id=None)) is False
    assert await filter_func({"id": 21}) is False
    assert await filter_func(SimpleNamespace(id=21)) is False
    lookup.assert_awaited_once()


@pytest.mark.asyncio
async def test_watch_filters_org_users_to_their_services(monkeypatch):
    captured = _patch_streaming(monkeypatch)
    _patch_session(monkeypatch)
    monkeypatch.setattr(
        instances_route.CacheService,
        "all_by_fields",
        AsyncMock(return_value=[SimpleNamespace(id=9)]),
    )

    await instances_route.get_cache_service_instances(
        ctx=_user_ctx(), params=_params(watch=True)
    )

    filter_func = captured["filter_func"]
    assert filter_func(_instance_row(cache_service_id=9))
    assert not filter_func(_instance_row(cache_service_id=8))


@pytest.mark.asyncio
async def test_system_watch_resolves_new_parents_and_caches_immutable_ownership(
    monkeypatch,
):
    captured = _patch_streaming(monkeypatch)
    _patch_session(monkeypatch)
    lookup = AsyncMock(
        side_effect=[
            SimpleNamespace(owner_principal_id=ORG_PRINCIPAL),
            SimpleNamespace(owner_principal_id=ORG_PRINCIPAL + 1),
            SimpleNamespace(owner_principal_id=ORG_PRINCIPAL),
        ]
    )
    monkeypatch.setattr(instances_route.CacheService, "one_by_id", lookup)
    await instances_route.get_cache_service_instances(
        ctx=_system_ctx(scoped_cluster_id=3), params=_params(watch=True)
    )
    visible = captured["filter_func"]
    for _ in range(2):
        assert await visible(_instance_row(cache_service_id=9))
        assert not await visible(_instance_row(cache_service_id=10))
    assert lookup.await_count == 2
    # A service first observed after the stream opens is authorized on demand.
    assert await visible(_instance_row(cache_service_id=11))
    assert lookup.await_count == 3
    # Deletion events retain the cached immutable owner after parent removal.
    lookup.side_effect = AssertionError("Known parents must not be queried per event")
    assert await visible(_instance_row(cache_service_id=9))


@pytest.mark.asyncio
@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("cluster_id", [3, 4, None])
@pytest.mark.parametrize("owner_id", [ORG_PRINCIPAL, ORG_PRINCIPAL + 1, None])
async def test_system_instance_access_requires_cluster_and_parent_owner(
    monkeypatch, write, cluster_id, owner_id
):
    instance = _instance_row(cluster_id=cluster_id, update=AsyncMock())
    monkeypatch.setattr(
        instances_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=instance),
    )
    monkeypatch.setattr(
        instances_route.CacheService,
        "one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(owner_principal_id=owner_id, deleted_at=None)
        ),
    )
    kwargs = dict(session=MagicMock(), ctx=_system_ctx(scoped_cluster_id=3), id=21)
    endpoint = instances_route.get_cache_service_instance
    if write:
        endpoint = instances_route.update_cache_service_instance
        kwargs["instance_in"] = _update_in(port=40001)
    if cluster_id == 3 and owner_id == ORG_PRINCIPAL:
        result = await endpoint(**kwargs)
        assert result.id == instance.id
        assert instance.update.await_count == int(write)
    else:
        with pytest.raises(NotFoundException):
            await endpoint(**kwargs)
        instance.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_watch_unfiltered_for_platform_system(monkeypatch):
    captured = _patch_streaming(monkeypatch)

    await instances_route.get_cache_service_instances(
        ctx=_system_ctx(), params=_params(watch=True)
    )

    assert captured["filter_func"](SimpleNamespace(cache_service_id=999))


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
@pytest.mark.parametrize("principal_id", [None, ORG_PRINCIPAL])
async def test_watch_bypass_requires_admin_without_principal(
    monkeypatch, admin, principal_id
):
    captured = _patch_streaming(monkeypatch)
    _patch_session(monkeypatch)
    services = AsyncMock(return_value=[SimpleNamespace(id=9)])
    monkeypatch.setattr(instances_route.CacheService, "all_by_fields", services)
    ctx = _user_ctx(principal_id=principal_id)
    ctx.is_platform_admin = admin

    await instances_route.get_cache_service_instances(
        ctx=ctx, params=_params(watch=True)
    )

    visible = captured["filter_func"]
    assert visible(_instance_row(cache_service_id=8)) is (
        admin and principal_id is None
    )
    assert visible(_instance_row(cache_service_id=9)) is (
        admin or principal_id is not None
    )
    assert services.await_count == (0 if principal_id is None else 1)


# ---- get by id ----


@pytest.mark.asyncio
async def test_get_by_id_serves_system_callers(monkeypatch):
    """The worker's state write-back reads the instance back through this
    endpoint whenever its watch cache is cold."""
    instance = _instance_row()
    monkeypatch.setattr(
        instances_route.CacheService,
        "one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(
                owner_principal_id=ORG_PRINCIPAL, deleted_at=None
            )
        ),
    )
    monkeypatch.setattr(
        instances_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=instance),
    )

    result = await instances_route.get_cache_service_instance(
        session=MagicMock(), ctx=_system_ctx(scoped_cluster_id=3), id=21
    )

    assert result.id == instance.id


@pytest.mark.asyncio
async def test_get_by_id_hides_other_clusters_from_cluster_system(monkeypatch):
    monkeypatch.setattr(
        instances_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=_instance_row(cluster_id=4)),
    )

    with pytest.raises(NotFoundException):
        await instances_route.get_cache_service_instance(
            session=MagicMock(), ctx=_system_ctx(scoped_cluster_id=3), id=21
        )


@pytest.mark.asyncio
async def test_get_by_id_scopes_org_users_to_their_services(monkeypatch):
    monkeypatch.setattr(
        instances_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=_instance_row()),
    )
    monkeypatch.setattr(
        instances_route.CacheService,
        "one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(
                id=9, owner_principal_id=ORG_PRINCIPAL + 1, deleted_at=None
            )
        ),
    )

    with pytest.raises(NotFoundException):
        await instances_route.get_cache_service_instance(
            session=MagicMock(), ctx=_user_ctx(), id=21
        )


@pytest.mark.asyncio
async def test_get_by_id_missing_instance_is_not_found(monkeypatch):
    monkeypatch.setattr(
        instances_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=None),
    )

    with pytest.raises(NotFoundException):
        await instances_route.get_cache_service_instance(
            session=MagicMock(), ctx=_system_ctx(), id=21
        )


# ---- public serialization ----


def test_public_serialization_includes_name():
    """The API-facing shape carries the instance's display name."""
    public = CacheServiceInstancePublic(
        id=21,
        name="svc-a1b2c",
        cache_service_id=9,
        worker_id=5,
        cluster_id=3,
        state=CacheServiceStateEnum.RUNNING,
        created_at=datetime(2026, 7, 21),
        updated_at=datetime(2026, 7, 21),
    )

    assert public.model_dump()["name"] == "svc-a1b2c"


# ---- state write-back ----


def _update_in(**overrides) -> CacheServiceInstanceUpdate:
    fields = dict(
        name="svc-a1b2c",
        cache_service_id=9,
        worker_id=5,
        cluster_id=3,
        state=CacheServiceStateEnum.RUNNING,
    )
    fields.update(overrides)
    return CacheServiceInstanceUpdate(**fields)


@pytest.mark.asyncio
async def test_update_allows_system_writeback(monkeypatch):
    instance = _instance_row(update=AsyncMock())
    monkeypatch.setattr(
        instances_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=instance),
    )

    result = await instances_route.update_cache_service_instance(
        session=MagicMock(),
        ctx=_system_ctx(),
        id=21,
        instance_in=_update_in(port=40001, healthy=True),
    )

    instance.update.assert_awaited_once()
    assert result.id == instance.id


@pytest.mark.asyncio
async def test_worker_writeback_cannot_replace_binding_or_resource_claim(monkeypatch):
    instance = _instance_row(update=AsyncMock())
    monkeypatch.setattr(
        instances_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=instance),
    )
    await instances_route.update_cache_service_instance(
        session=MagicMock(),
        ctx=_system_ctx(),
        id=21,
        instance_in=_update_in(
            worker_id=99, computed_resource_claim={"ram": 0}, port=40001
        ),
    )
    payload = instance.update.await_args.args[1]
    assert payload["port"] == 40001
    assert "worker_id" not in payload
    assert "computed_resource_claim" not in payload


@pytest.mark.asyncio
async def test_update_rejects_non_system_callers(monkeypatch):
    instance = _instance_row(update=AsyncMock())
    monkeypatch.setattr(
        instances_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=instance),
    )

    with pytest.raises(ForbiddenException):
        await instances_route.update_cache_service_instance(
            session=MagicMock(),
            ctx=_user_ctx(),
            id=21,
            instance_in=_update_in(),
        )
    instance.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_missing_instance_is_not_found(monkeypatch):
    monkeypatch.setattr(
        instances_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=None),
    )

    with pytest.raises(NotFoundException):
        await instances_route.update_cache_service_instance(
            session=MagicMock(),
            ctx=_system_ctx(),
            id=21,
            instance_in=_update_in(),
        )


def test_client_serializes_the_complete_runtime_update():
    import json
    from gpustack.client.generated_cache_service_instance_client import (
        CacheServiceInstanceClient,
    )

    http = MagicMock()
    response = http.get_httpx_client.return_value.put.return_value
    response.status_code = 200
    response.json.return_value = {
        "id": 21,
        "name": "cache",
        "cache_service_id": 9,
        "worker_id": 5,
        "cluster_id": 3,
        "created_at": "2026-09-30T00:00:00Z",
        "updated_at": "2026-09-30T00:00:00Z",
    }
    CacheServiceInstanceClient(http).update(
        21,
        CacheServiceInstanceUpdate(
            state=CacheServiceStateEnum.RUNNING, healthy=True, state_message=None
        ),
    )
    payload = http.get_httpx_client.return_value.put.call_args.kwargs["content"]
    assert json.loads(payload) == {
        "ports": None,
        "port": None,
        "state": "running",
        "state_message": None,
        "healthy": True,
        "last_check_at": None,
        "restart_count": None,
        "last_restart_time": None,
    }
