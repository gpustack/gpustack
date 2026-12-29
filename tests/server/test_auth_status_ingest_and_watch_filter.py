"""Regression tests for auth hot-path optimizations, status ingestion parsing,
auth cache invalidation hooks, and worker model watch filtering."""

import asyncio
import inspect
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.exceptions import RequestValidationError
from starlette.requests import Request

from gpustack import envs
from gpustack.api.auth import (
    GATEWAY_HOP_HEADER,
    _extract_request_credentials,
    get_current_user,
    inference_scope,
    management_scope,
)
from gpustack.api.exceptions import InvalidException
from gpustack.api.middlewares import (
    GATEWAY_HOP_TRUSTED_STATE,
    GatewayHopMiddleware,
    RefreshTokenMiddleware,
)
from gpustack.mixins import active_record as ar
from gpustack.routes.models import (
    _add_watch_fingerprint,
    _worker_model_watch_event_filter,
)
from gpustack.routes.workers import (
    _parse_worker_status,
    _validate_worker_host_cached,
    _validate_worker_network_fields,
    _worker_identity_json_bytes,
    create_worker_status,
)
from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
from gpustack.schemas.common import ListParams
from gpustack.schemas.workers import (
    CPUInfo,
    MemoryInfo,
    Worker,
    WorkerStatus,
    WorkerStatusStored,
)
from gpustack.server import services as services_mod
from gpustack.server.bus import Event, EventBus, EventCountKind, EventType
from gpustack.server.cache import get_cache_by_key_sync, set_cache_by_key_sync
from gpustack.server.deps import get_list_params


async def _async_empty():
    return []


def test_hot_path_dependencies_are_coroutines_and_minimal_signature():
    """Hot-path FastAPI dependencies run directly on the event loop without
    AnyIO threadpool hops, and get_current_user exposes only Request."""
    assert inspect.iscoroutinefunction(management_scope)
    assert inspect.iscoroutinefunction(inference_scope)
    assert inspect.iscoroutinefunction(get_list_params)
    params = list(inspect.signature(get_current_user).parameters)
    assert params == ["request"]


def test_openapi_preserves_auth_security_schemes_and_secured_operations():
    """Overriding get_current_user's runtime signature must still expose all
    four auth schemes and per-operation security in the generated OpenAPI schema."""
    from fastapi import FastAPI
    from gpustack.api.auth import apply_auth_openapi_security
    from gpustack.routes.routes import api_router

    app = FastAPI()
    app.include_router(api_router)
    apply_auth_openapi_security(app)
    schema = app.openapi()

    schemes = schema.get("components", {}).get("securitySchemes", {})
    assert set(schemes) >= {"HTTPBasic", "HTTPBearer", "APIKeyHeader", "APIKeyCookie"}
    assert schemes["HTTPBasic"] == {"type": "http", "scheme": "basic"}
    assert schemes["HTTPBearer"] == {"type": "http", "scheme": "bearer"}
    assert schemes["APIKeyHeader"] == {
        "type": "apiKey",
        "in": "header",
        "name": "X-API-Key",
    }
    assert schemes["APIKeyCookie"] == {
        "type": "apiKey",
        "in": "cookie",
        "name": "gpustack_session",
    }

    expected_security = [
        {"HTTPBasic": []},
        {"HTTPBearer": []},
        {"APIKeyHeader": []},
        {"APIKeyCookie": []},
    ]
    paths = schema["paths"]
    assert paths["/v2/models"]["get"]["security"] == expected_security
    assert paths["/v2/workers"]["get"]["security"] == expected_security
    assert "security" not in paths["/healthz"]["get"]
    assert "security" not in paths["/auth/login"]["post"]

    secured_ops = sum(
        1
        for ops in paths.values()
        for op in ops.values()
        if isinstance(op, dict) and op.get("security")
    )
    assert secured_ops >= 300


@pytest.mark.asyncio
async def test_get_list_params_constructs_equivalent_list_params():
    params = await get_list_params(page=2, perPage=50, watch=True, sort_by="-name")
    assert isinstance(params, ListParams)
    assert params.page == 2
    assert params.perPage == 50
    assert params.watch is True
    assert params.sort_by == "-name"
    assert params.order_by == [("name", "desc")]


@pytest.mark.asyncio
async def test_extract_request_credentials_single_pass_headers_and_cookies():
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v2/worker-status",
        "headers": [
            (b"authorization", b"Bearer gpustack_ak_sk"),
            (b"x-api-key", b"alt-key"),
            (b"cookie", b"other=1"),
            (b"cookie", b"gpustack_session=sess-tok"),
        ],
    }
    req = Request(scope)
    basic, bearer, x_api_key, cookie = await _extract_request_credentials(req)
    assert basic is None
    assert bearer is not None and bearer.credentials == "gpustack_ak_sk"
    assert x_api_key == "alt-key"
    assert cookie == "sess-tok"


@pytest.mark.asyncio
async def test_gateway_hop_and_refresh_token_middleware_fast_paths():
    called = []

    async def inner_app(scope, receive, send):
        called.append(scope.get("state", {}).get(GATEWAY_HOP_TRUSTED_STATE))

    hop_mw = GatewayHopMiddleware(
        inner_app, cfg=SimpleNamespace(get_derived_gateway_hop_marker=lambda: "secret")
    )
    scope = {
        "type": "http",
        "headers": [(b"authorization", b"Bearer tok")],
    }
    await hop_mw(scope, AsyncMock(), AsyncMock())
    assert called == [False]
    assert scope["state"][GATEWAY_HOP_TRUSTED_STATE] is False

    # Header present still runs full strip/trust path.
    scope_with_hop = {
        "type": "http",
        "headers": [(GATEWAY_HOP_HEADER.lower().encode("latin-1"), b"forged")],
    }
    await hop_mw(scope_with_hop, AsyncMock(), AsyncMock())
    assert scope_with_hop["state"][GATEWAY_HOP_TRUSTED_STATE] is False
    assert scope_with_hop["headers"] == []

    # RefreshTokenMiddleware skips cookie parsing when no Cookie header exists.
    ref_called = []

    async def ref_app(scope, receive, send):
        ref_called.append(True)

    ref_mw = RefreshTokenMiddleware(ref_app)
    await ref_mw({"type": "http", "headers": []}, AsyncMock(), AsyncMock())
    assert ref_called == [True]


def test_auth_cache_ttl_uses_longer_ttl_on_single_node_and_server_ttl_on_ha(
    monkeypatch,
):
    monkeypatch.setattr(services_mod, "is_distributed_cache_enabled", lambda: False)
    assert services_mod._auth_cache_ttl() == envs.AUTH_CACHE_TTL_SECONDS
    assert envs.AUTH_CACHE_TTL_SECONDS >= 3600

    monkeypatch.setattr(services_mod, "is_distributed_cache_enabled", lambda: True)
    assert services_mod._auth_cache_ttl() == envs.SERVER_CACHE_TTL_SECONDS


def test_post_commit_hooks_invalidate_user_rename_api_key_and_worker_principal():
    set_cache_by_key_sync(
        services_mod.UserService.get_by_id, 99101, value="u1", ttl=600
    )
    set_cache_by_key_sync(
        services_mod.UserService.get_by_username, "old-alice", value="u1", ttl=600
    )
    set_cache_by_key_sync(
        services_mod.UserService.get_by_username, "new-alice", value="u1", ttl=600
    )
    services_mod._invalidate_user_cache_on_commit(
        Event(
            type=EventType.UPDATED,
            id=99101,
            data=SimpleNamespace(id=99101, username="new-alice"),
            changed_fields={"username": (["old-alice"], ["new-alice"])},
        )
    )
    assert get_cache_by_key_sync(services_mod.UserService.get_by_id, 99101) is None
    assert (
        get_cache_by_key_sync(services_mod.UserService.get_by_username, "old-alice")
        is None
    )
    assert (
        get_cache_by_key_sync(services_mod.UserService.get_by_username, "new-alice")
        is None
    )

    set_cache_by_key_sync(
        services_mod.APIKeyService.get_by_access_key, "ak-99101", value="k1", ttl=600
    )
    services_mod._invalidate_api_key_cache_on_commit(
        Event(
            type=EventType.DELETED,
            id=1,
            data=SimpleNamespace(access_key="ak-99101"),
        )
    )
    assert (
        get_cache_by_key_sync(services_mod.APIKeyService.get_by_access_key, "ak-99101")
        is None
    )

    set_cache_by_key_sync(
        services_mod.UserService.get_by_id, 99102, value="sp-old", ttl=600
    )
    set_cache_by_key_sync(
        services_mod.UserService.get_by_id, 99103, value="sp-new", ttl=600
    )
    services_mod._invalidate_worker_cache_on_commit(
        Event(
            type=EventType.UPDATED,
            id=555,
            data=SimpleNamespace(id=555, system_principal_id=99103),
            changed_fields={"system_principal_id": ([99102], [99103])},
        )
    )
    assert get_cache_by_key_sync(services_mod.UserService.get_by_id, 99102) is None
    assert get_cache_by_key_sync(services_mod.UserService.get_by_id, 99103) is None


def test_validate_worker_network_fields_caches_valid_hosts_and_rejects_invalid():
    _validate_worker_host_cached.cache_clear()
    payload = WorkerStatusStored(
        hostname="w1",
        ifname="eth0",
        ip="10.0.1.25",
        port=10150,
        worker_uuid="u-1",
        status=WorkerStatus(),
    )
    _validate_worker_network_fields(payload, partial=True)
    _validate_worker_network_fields(payload, partial=True)
    assert _validate_worker_host_cached.cache_info().hits >= 1

    bad = WorkerStatusStored(
        hostname="w2",
        ifname="eth0",
        ip="127.0.0.1",
        port=10150,
        worker_uuid="u-2",
        status=WorkerStatus(),
    )
    with pytest.raises(InvalidException):
        _validate_worker_network_fields(bad, partial=True)
    with pytest.raises(InvalidException):
        _validate_worker_network_fields(bad, partial=True)


@pytest.mark.asyncio
async def test_parse_worker_status_validates_bytes_and_rejects_bad_json():
    body = json.dumps(
        {
            "hostname": "host-1",
            "ip": "10.0.0.1",
            "ifname": "eth0",
            "port": 10150,
            "worker_uuid": "u-1",
            "status": {
                "cpu": {"total": 16, "utilization_rate": 5.0},
                "memory": {"total": 1024, "used": 256, "utilization_rate": 25.0},
            },
        }
    ).encode("utf-8")

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    req = Request({"type": "http", "headers": []}, receive=receive)
    parsed = await _parse_worker_status(req)
    assert parsed.ip == "10.0.0.1"
    assert parsed.status is not None

    async def bad_receive():
        return {"type": "http.request", "body": b"{not-json", "more_body": False}

    bad_req = Request({"type": "http", "headers": []}, receive=bad_receive)
    with pytest.raises(RequestValidationError):
        await _parse_worker_status(bad_req)


@pytest.mark.asyncio
async def test_create_worker_status_rejects_null_status_and_caches_immutable_identity():
    worker = Worker(
        id=101,
        name="w-101",
        hostname="h-101",
        ip="10.0.0.101",
        ifname="eth0",
        port=10150,
        cluster_id=1,
        owner_principal_id=2,
        system_principal_id=3,
    )
    worker.__dict__["_eval_cache_immutable"] = True
    b1 = _worker_identity_json_bytes(worker)
    b2 = _worker_identity_json_bytes(worker)
    assert b1 is b2
    assert json.loads(b1) == {
        "id": 101,
        "name": "w-101",
        "ip": "10.0.0.101",
        "cluster_id": 1,
        "owner_principal_id": 2,
        "system_principal_id": 3,
        "me": True,
    }

    user = SimpleNamespace(worker=worker)
    null_status = WorkerStatusStored(
        hostname="h-101",
        ip="10.0.0.101",
        ifname="eth0",
        port=10150,
        worker_uuid="u-101",
        status=None,
    )
    with pytest.raises(InvalidException) as exc_info:
        await create_worker_status(user=user, input=null_status)
    assert "status must not be null" in exc_info.value.message

    valid_status = WorkerStatusStored(
        hostname="h-101",
        ip="10.0.0.101",
        ifname="eth0",
        port=10150,
        worker_uuid="u-101",
        status=WorkerStatus(
            cpu=CPUInfo(total=8, utilization_rate=10.0),
            memory=MemoryInfo(total=1024, used=128, utilization_rate=12.5),
        ),
    )
    set_cache_by_key_sync(services_mod.WorkerService.get_by_id, 101, value=worker)
    resp = await create_worker_status(
        user=user, input=valid_status, include_identity=True
    )
    assert resp.status_code == 200
    assert json.loads(resp.body)["id"] == 101


@pytest.mark.parametrize(
    "changed_fields,changes_unknown,expected",
    [
        ({}, False, False),
        ({}, True, True),
        (
            {"state": (["pending"], ["running"]), "stale": ([None], [False])},
            False,
            False,
        ),
        (
            {"ready_replicas": ([0], [1]), "pd_revision_state": ([None], [{}])},
            False,
            False,
        ),
        ({"stale": ([False], [True])}, False, True),
        ({"stale": ([True], [False])}, False, True),
        ({"replicas": ([1], [2])}, False, True),
    ],
)
def test_worker_model_watch_event_filter_drops_ui_only_and_noop_updates(
    changed_fields, changes_unknown, expected
):
    assert getattr(_worker_model_watch_event_filter, "_cacheable", False) is True
    assert getattr(_add_watch_fingerprint, "_cacheable", False) is True
    event = Event(
        type=EventType.UPDATED,
        data={"id": 1},
        id=1,
        changed_fields=changed_fields,
        changes_unknown=changes_unknown,
    )
    assert _worker_model_watch_event_filter(event) is expected


@pytest.mark.asyncio
async def test_deliver_to_memoizes_cacheable_event_filter_once_per_event():
    """A _cacheable event_filter runs once per published event across all
    subscribers sharing it while keeping RECEIVED and FILTERED metrics accurate."""
    bus = EventBus()
    calls = 0

    def cacheable_filter(ev: Event) -> bool:
        nonlocal calls
        calls += 1
        return bool(ev.data.get("keep"))

    cacheable_filter._cacheable = True

    subs = [
        bus.subscribe("model", source=f"w-{i}", event_filter=cacheable_filter)
        for i in range(10)
    ]

    await bus.publish(
        "model", Event(type=EventType.UPDATED, data={"keep": False}, id=1)
    )
    assert calls == 1
    for sub in subs:
        assert sub.queue.empty()
        assert sub.event_counts[(EventCountKind.RECEIVED, "UPDATED")] == 1
        assert sub.event_counts[(EventCountKind.FILTERED, "UPDATED")] == 1

    await bus.publish("model", Event(type=EventType.UPDATED, data={"keep": True}, id=2))
    assert calls == 2
    for sub in subs:
        assert sub.queue.qsize() == 1
        assert sub.event_counts[(EventCountKind.ENQUEUED, "UPDATED")] == 1


@pytest.mark.asyncio
async def test_streaming_forwards_event_filter_to_bus_pre_enqueue(monkeypatch):
    """ActiveRecordMixin.streaming forwards event_filter into EventBus so
    rejected live events never enter subscriber queues."""
    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)
    monkeypatch.setattr(ar, "_HEARTBEAT_WHEELS", ar.weakref.WeakKeyDictionary())
    monkeypatch.setattr(
        Cluster, "cached_all", classmethod(lambda cls, **kw: _async_empty())
    )

    now = datetime(2026, 12, 28, 12, 0, 0, tzinfo=timezone.utc)
    row = Cluster(
        id=1,
        name="c1",
        provider=ClusterProvider.Docker,
        state=ClusterStateEnum.READY,
        created_at=now,
        updated_at=now,
    )

    stream = Cluster.streaming(event_filter=_worker_model_watch_event_filter)
    task = asyncio.create_task(stream.__anext__())
    await asyncio.sleep(0)

    subs = bus.subscribers.get("cluster", [])
    assert len(subs) == 1
    assert subs[0].event_filter is _worker_model_watch_event_filter

    await bus.publish(
        "cluster",
        Event(
            type=EventType.UPDATED,
            data=row,
            changed_fields={"ready_replicas": (0, 1), "pd_revision_state": (None, {})},
            id=1,
        ),
    )
    assert subs[0].queue.empty()
    assert subs[0].event_counts[(EventCountKind.FILTERED, "UPDATED")] == 1

    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await stream.aclose()
