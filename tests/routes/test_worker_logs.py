import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
import httpx
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
)
import pytest

from gpustack.api.auth import get_current_user
from gpustack.routes import worker_logs as logs
from gpustack.schemas.principals import PrincipalType
from gpustack.server.settings import service

_PATH = "/v2/logs/otlp"
_HEADERS = {"Content-Type": "application/x-protobuf"}


def _batch(service="gpustack.worker", **attrs):
    batch = ExportLogsServiceRequest()
    group = batch.resource_logs.add()
    group.resource.attributes.add(key="service.name").value.string_value = service
    scope = group.scope_logs.add()
    record = scope.log_records.add()
    record.body.string_value = "redacted"
    for key, value in attrs.items():
        field = record.attributes.add(key=key).value
        if isinstance(value, str):
            field.string_value = value
        elif isinstance(value, float):
            field.double_value = value
        else:
            field.int_value = value
    return batch


def _engine(**extra):
    attrs = dict(
        cluster_id="3",
        worker_id="7",
        model_id="8",
        model_instance_id="9",
        restart_count="0",
    )
    return _batch("gpustack.engine", **{**attrs, **extra})


@pytest.fixture
def worker_app(management_app, monkeypatch, config):
    app = management_app
    monkeypatch.setattr(app, "dependency_overrides", {})
    worker = SimpleNamespace(
        id=7, cluster_id=3, name="registered", deleted_at=None, system_principal_id=42
    )
    principal = SimpleNamespace(
        id=42, kind=PrincipalType.SYSTEM, worker=worker, is_admin=False, cluster=None
    )
    app.dependency_overrides[get_current_user] = lambda: principal
    cfg = config.model_copy(update={"managed_log_export": True})
    monkeypatch.setattr(app.state, "server_config", cfg, raising=False)
    monkeypatch.setattr(app.state, "worker_log_limiter", None, raising=False)
    return app, cfg, principal


@pytest.fixture
def assigned_instance(monkeypatch):
    monkeypatch.setattr(logs, "async_session", MagicMock())
    return SimpleNamespace(
        id=9, model_id=8, worker_id=7, cluster_id=3, restart_count=0, deleted_at=None
    )


@pytest.fixture
def api(worker_app, monkeypatch, assigned_instance):
    app, cfg, principal = worker_app
    forward = AsyncMock(return_value=True)
    monkeypatch.setattr(logs.managed_export, "ingest_worker_logs", forward)
    lookup = AsyncMock(return_value=[assigned_instance])
    monkeypatch.setattr(logs.ModelInstance, "all_by_ids", lookup)
    with TestClient(app) as client:

        def post(batch):
            return client.post(
                _PATH, content=batch.SerializeToString(), headers=_HEADERS
            )

        yield SimpleNamespace(
            client=client,
            post=post,
            forward=forward,
            lookup=lookup,
            instance=assigned_instance,
            principal=principal,
            worker=principal.worker,
            cfg=cfg,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["body", "assignment"])
async def test_worker_log_destination_is_bound_before_reading_body(
    worker_app, monkeypatch, assigned_instance, when
):
    app, cfg, _ = worker_app
    bridge = logs.managed_export
    monkeypatch.setattr(bridge, "async_session", AsyncMock)
    online = AsyncMock(return_value=(1, {"enabled": True, "endpoint": "old"}))
    monkeypatch.setattr(service, "read_online", online)
    signal = bridge._Signal("log_export")
    monkeypatch.setitem(bridge._active, (id(cfg), signal.key), signal)
    await signal.refresh(cfg)
    send = AsyncMock()
    monkeypatch.setattr(bridge, "send_batch", send)
    online.return_value = (2, {"enabled": True, "endpoint": "new"})

    async def body():
        if when == "body":
            await signal.refresh(cfg)
        yield _engine().SerializeToString()

    async def lookup(session, ids):
        if when == "assignment":
            await signal.refresh(cfg)
        return [assigned_instance]

    monkeypatch.setattr(logs.ModelInstance, "all_by_ids", lookup)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(_PATH, content=body(), headers=_HEADERS)
        assert response.status_code == 200
        assert signal.revision == 2
        await asyncio.gather(*signal.sends)
        send.assert_not_called()


@pytest.mark.asyncio
async def test_worker_ingress_and_forwarding_have_independent_limits(
    worker_app, monkeypatch
):
    app, cfg, _ = worker_app
    bridge = logs.managed_export
    signal = bridge._Signal("log_export")
    signal.value = {"enabled": True}
    monkeypatch.setitem(bridge._active, (id(cfg), signal.key), signal)
    release_send = asyncio.Event()
    release_body = asyncio.Event()
    busy = asyncio.Event()
    payload = _batch().SerializeToString()

    async def delayed_body():
        if app.state.worker_log_limiter.locked():
            busy.set()
        await release_body.wait()
        yield payload

    async def slow_collector(*args):
        await release_send.wait()

    send = AsyncMock(side_effect=slow_collector)
    monkeypatch.setattr(bridge, "send_batch", send)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:

        async def post(body):
            return await client.post(_PATH, content=body, headers=_HEADERS)

        requests = [asyncio.create_task(post(delayed_body())) for _ in range(4)]
        try:
            await asyncio.wait_for(busy.wait(), timeout=2)
            assert (await post(payload)).status_code == 429
            send.assert_not_called()
            release_body.set()
            replies = await asyncio.gather(*requests)
            assert all(reply.status_code == 200 for reply in replies)
            # Acknowledging the local copy does not guarantee Collector delivery.
            assert (await post(payload)).status_code == 200
            assert send.await_count == 4
        finally:
            release_body.set()
            release_send.set()
            await asyncio.gather(*requests, return_exceptions=True)
            await asyncio.gather(*signal.sends)

        assert (await post(payload)).status_code == 200
        await asyncio.gather(*signal.sends)
        assert send.await_count == 5


def test_worker_application_identity_comes_from_principal(api):
    batch = _batch(
        worker_id=7.0, cluster_id=3.0, logger="collector", owner_principal_id=12
    )
    group = batch.resource_logs[0]
    group.resource.attributes.add(key="service.namespace").value.string_value = "fake"
    response = api.post(batch)
    assert response.status_code == 200
    assert response.headers["content-type"] == _HEADERS["Content-Type"]
    api.lookup.assert_not_awaited()
    cfg, payload = api.forward.await_args.args
    assert cfg is api.cfg
    accepted = ExportLogsServiceRequest.FromString(payload).resource_logs[0]
    assert [a.key for a in accepted.resource.attributes] == ["service.name"]
    record = accepted.scope_logs[0].log_records[0]
    attrs = {a.key: a.value for a in record.attributes}
    assert attrs["worker_name"].string_value == "registered"
    assert attrs["worker_id"].int_value == 7 and attrs["cluster_id"].int_value == 3
    assert attrs["logger"].string_value == "collector"
    assert "owner_principal_id" not in attrs


@pytest.mark.parametrize("subordinate", [True, False])
def test_worker_engine_requires_assignment(api, subordinate):
    if subordinate:
        api.instance.worker_id = 15
        api.instance.subordinate_workers = [SimpleNamespace(worker_id=7)]
    attempt = "18446744073709551615"
    response = api.post(
        _engine(role="decode", request_id="a" * 32, pd_attempt_id=attempt)
    )
    assert response.status_code == 200
    assert api.lookup.await_args.args[1] == [9]
    payload = api.forward.await_args.args[1]
    record = (
        ExportLogsServiceRequest.FromString(payload)
        .resource_logs[0]
        .scope_logs[0]
        .log_records[0]
    )
    attrs = {a.key: a.value for a in record.attributes}
    assert (
        attrs["model_id"].int_value == 8 and attrs["model_instance_id"].int_value == 9
    )
    assert attrs["pd_attempt_id"].string_value == attempt


def test_worker_proxy_diagnostic_has_only_instance_id(api):
    batch = _batch(model_instance_id="9")
    assert api.post(batch).status_code == 200
    api.instance.worker_id = 99
    assert api.post(batch).status_code == 200
    api.forward.assert_awaited_once()


def test_engine_batch_keeps_current_and_previous_restart_only(api):
    api.instance.restart_count = 2
    batch = _engine(restart_count="2")
    records = batch.resource_logs[0].scope_logs[0].log_records
    for restart in ("1", "0"):
        other = _engine(restart_count=restart)
        records.extend(other.resource_logs[0].scope_logs[0].log_records)
    assert api.post(batch).status_code == 200
    forwarded = ExportLogsServiceRequest.FromString(api.forward.await_args.args[1])
    records = forwarded.resource_logs[0].scope_logs[0].log_records
    assert [
        a.value.int_value
        for record in records
        for a in record.attributes
        if a.key == "restart_count"
    ] == [2, 1]


@pytest.mark.parametrize("reason", ["deleted", "missing", "unassigned", "expired"])
def test_stale_engine_records_do_not_discard_current_worker_logs(api, reason):
    if reason == "deleted":
        api.instance.deleted_at = object()
    elif reason == "missing":
        api.lookup.return_value = []
    elif reason == "unassigned":
        api.instance.worker_id = 22
    else:
        api.instance.restart_count = 2
    response = api.post(_engine())
    assert response.status_code == 200 and response.content == b""
    assert response.headers["content-type"] == _HEADERS["Content-Type"]
    api.forward.assert_not_awaited()
    batch = _batch(logger="worker")
    batch.resource_logs.extend(_engine().resource_logs)
    assert api.post(batch).status_code == 200
    forwarded = ExportLogsServiceRequest.FromString(api.forward.await_args.args[1])
    assert len(forwarded.resource_logs) == 1
    group = forwarded.resource_logs[0]
    assert group.resource.attributes[0].value.string_value == "gpustack.worker"
    assert len(group.scope_logs[0].log_records) == 1


def test_foreign_cluster_rejects_the_entire_log_batch(api):
    api.instance.cluster_id = 4
    batch = _batch()
    batch.resource_logs.extend(_engine().resource_logs)
    assert api.post(batch).status_code == 403
    api.forward.assert_not_awaited()


@pytest.mark.parametrize(
    "kind", ["user", "admin", "cluster", "server-token", "deleted", "wrong-binding"]
)
def test_route_rejects_unbound_identities(api, kind):
    if kind == "deleted":
        api.worker.deleted_at = object()
    elif kind == "wrong-binding":
        api.worker.system_principal_id = 123
    else:
        api.principal.worker = None
        if kind in ("user", "admin"):
            api.principal.kind = PrincipalType.USER
            api.principal.is_admin = kind == "admin"
        elif kind == "server-token":
            api.principal.id = None
            api.principal.name = "system/worker/legacy"
        else:
            api.principal.cluster = object()
    assert api.post(_batch()).status_code == 403
    api.forward.assert_not_awaited()


@pytest.mark.parametrize(
    "invalid",
    [
        _batch("gpustack.server"),
        _batch("higress"),
        _batch("gpustack.higress"),
        _batch("unknown"),
        _batch(worker_id=99),
        _batch(cluster_id=9.0),
        _batch(**{"service.name": "higress"}),
        _engine(model_id="12"),
        _engine(restart_count="2"),
    ],
)
def test_forged_record_rejects_whole_mixed_batch(api, invalid):
    batch = _batch()
    batch.resource_logs.add().CopyFrom(invalid.resource_logs[0])
    assert api.post(batch).status_code == 403
    api.forward.assert_not_awaited()


@pytest.mark.parametrize(
    "batch",
    [
        _batch(worker_id=7.5),
        _batch(model_id=3),
        _batch("gpustack.engine"),
        _engine(restart_count="x"),
    ],
)
def test_malformed_log_fields_are_bad_requests(api, batch):
    assert api.post(batch).status_code == 400
    api.forward.assert_not_awaited()


def test_non_string_body_is_a_bad_request(api):
    batch = _batch()
    batch.resource_logs[0].scope_logs[0].log_records[0].body.int_value = 42
    assert api.post(batch).status_code == 400
    api.forward.assert_not_awaited()


@pytest.mark.parametrize("level,status", [("record", 400), ("resource", 403)])
def test_duplicate_or_mismatched_identity_rejected(api, level, status):
    batch = _engine()
    group = batch.resource_logs[0]
    if level == "resource":
        group.resource.attributes.add(key="cluster_id").value.int_value = 4
    else:
        group.scope_logs[0].log_records[0].attributes.add(
            key="worker_id"
        ).value.int_value = 7
    assert api.post(batch).status_code == status
    api.forward.assert_not_awaited()


def test_ingest_bounds_and_unavailable_bridge(api, monkeypatch):
    assert api.client.post(_PATH, content=b"bad", headers=_HEADERS).status_code == 400
    assert (
        api.client.post(
            _PATH, content=b"", headers={**_HEADERS, "Content-Encoding": "gzip"}
        ).status_code
        == 415
    )
    api.forward.return_value = False
    assert api.post(_batch()).status_code == 503
    api.cfg.managed_log_export = False
    assert api.post(_batch()).status_code == 503
    api.cfg.managed_log_export = True
    monkeypatch.setattr(logs, "_MAX_BYTES", 2)
    assert api.post(_batch()).status_code == 413
    monkeypatch.setattr(
        api.client.app.state, "worker_log_limiter", asyncio.Semaphore(0)
    )
    assert api.post(_batch()).status_code == 429
    api.forward.assert_awaited_once()
