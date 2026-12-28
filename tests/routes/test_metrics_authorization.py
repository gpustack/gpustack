from datetime import datetime, timezone
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi import Request
from fastapi.testclient import TestClient
import httpx
import pytest
import pytest_asyncio
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession
import yaml

from gpustack.api.auth import get_current_user
from gpustack.routes import metrics
from gpustack.schemas.metrics_config import MetricsConfig
from gpustack.schemas.principals import PrincipalType
from gpustack.server.db import get_session
from gpustack.utils.metrics import get_builtin_metrics_config


def _principal(kind):
    return SimpleNamespace(
        id=None if kind == "server" else 10,
        name="system/worker/test" if kind == "server" else kind,
        kind=PrincipalType.USER if kind in ("admin", "user") else PrincipalType.SYSTEM,
        is_admin=kind == "admin",
        worker=SimpleNamespace(id=20, cluster_id=30) if kind == "worker" else None,
        cluster=SimpleNamespace(id=30) if kind == "cluster" else None,
    )


async def _seed_metrics_config(engine, config):
    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add(
            MetricsConfig(
                id=1,
                config=config,
                updated_at=datetime.now(timezone.utc),
            )
        )
        await session.commit()


async def _get_metrics_config_row(engine):
    async with AsyncSession(engine, expire_on_commit=False) as session:
        return await session.get(MetricsConfig, 1)


@pytest_asyncio.fixture
async def metrics_api(management_app, monkeypatch, config, tmp_path):
    monkeypatch.setattr(config, "data_dir", str(tmp_path))
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(MetricsConfig.__table__.create)

    monkeypatch.setattr(management_app, "dependency_overrides", {})

    async def session_override():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    management_app.dependency_overrides[get_session] = session_override
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=management_app),
        base_url="http://test",
    ) as client:
        yield SimpleNamespace(
            app=management_app,
            client=client,
            engine=engine,
            path=tmp_path / "custom_metrics_config.yaml",
        )
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("principal_kind", ["user", "worker", "cluster", "server"])
@pytest.mark.parametrize("existing", [False, True])
async def test_non_admin_cannot_write_metrics_config(
    metrics_api, principal_kind, existing
):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal(
        principal_kind
    )
    original = {"runtime_mapping": {"vllm": {}}}
    if existing:
        await _seed_metrics_config(metrics_api.engine, original)

    response = await metrics_api.client.post(
        "/v2/metrics/config", json={"runtime_mapping": {}}
    )

    assert response.status_code == 403
    row = await _get_metrics_config_row(metrics_api.engine)
    if existing:
        assert row is not None
        assert row.config == original
    else:
        assert row is None
    assert not metrics_api.path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", [False, True])
async def test_platform_admin_can_update_metrics_config(metrics_api, existing):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal("admin")
    local = {"runtime_mapping": {"local": True}}
    if existing:
        metrics_api.path.write_text(yaml.safe_dump(local))
    updated = {"runtime_mapping": {"vllm": {"*": {"source": "target"}}}}

    before = await metrics_api.client.get("/v2/metrics/config")
    assert before.status_code == 200
    if existing:
        assert before.json() == local
    else:
        assert before.json() == get_builtin_metrics_config()

    response = await metrics_api.client.post("/v2/metrics/config", json=updated)
    after = await metrics_api.client.get("/v2/metrics/config")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert after.status_code == 200
    assert after.json() == updated

    row = await _get_metrics_config_row(metrics_api.engine)
    assert row is not None
    assert row.config == updated

    if existing:
        assert yaml.safe_load(metrics_api.path.read_text()) == local
    else:
        assert not metrics_api.path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("principal_kind", ["user", "worker", "cluster", "server"])
@pytest.mark.parametrize("endpoint", ["config", "default-config"])
async def test_authenticated_principals_can_read_metrics_config(
    metrics_api, principal_kind, endpoint
):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal(
        principal_kind
    )
    custom = {"runtime_mapping": {"vllm": {}}}
    await _seed_metrics_config(metrics_api.engine, custom)

    response = await metrics_api.client.get(f"/v2/metrics/{endpoint}")

    assert response.status_code == 200
    if endpoint == "config":
        assert response.json() == custom
    else:
        assert response.json() == get_builtin_metrics_config()


@pytest.mark.asyncio
async def test_metrics_config_is_shared_across_server_instances(
    management_app, monkeypatch, config, tmp_path
):
    monkeypatch.setattr(config, "data_dir", str(tmp_path))
    db_path = tmp_path / "shared.db"
    engine_a = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    engine_b = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine_a.begin() as conn:
        await conn.run_sync(MetricsConfig.__table__.create)

    monkeypatch.setattr(management_app, "dependency_overrides", {})

    async def session_override(request: Request):
        engine = engine_b if request.headers.get("X-Replica") == "b" else engine_a
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    management_app.dependency_overrides[get_session] = session_override
    management_app.dependency_overrides[get_current_user] = lambda: _principal("admin")

    first = {"runtime_mapping": {"vllm": {"source": "a"}}}
    second = {"runtime_mapping": {"vllm": {"source": "b"}}}
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=management_app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v2/metrics/config", json=first, headers={"X-Replica": "a"}
            )
            assert response.status_code == 200
            response = await client.get(
                "/v2/metrics/config", headers={"X-Replica": "b"}
            )
            assert response.status_code == 200
            assert response.json() == first

            response = await client.post(
                "/v2/metrics/config", json=second, headers={"X-Replica": "b"}
            )
            assert response.status_code == 200
            response = await client.get(
                "/v2/metrics/config", headers={"X-Replica": "a"}
            )
            assert response.status_code == 200
            assert response.json() == second
    finally:
        await engine_a.dispose()
        await engine_b.dispose()


@pytest.mark.asyncio
async def test_metrics_config_falls_back_to_local_file_then_builtin(metrics_api):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal("user")
    builtin = get_builtin_metrics_config()

    response = await metrics_api.client.get("/v2/metrics/config")
    assert response.status_code == 200
    assert response.json() == builtin

    local = {"runtime_mapping": {"local": True}}
    metrics_api.path.write_text(yaml.safe_dump(local))
    response = await metrics_api.client.get("/v2/metrics/config")
    assert response.status_code == 200
    assert response.json() == local

    updated = {"runtime_mapping": {"db": True}}
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal("admin")
    response = await metrics_api.client.post("/v2/metrics/config", json=updated)
    assert response.status_code == 200
    response = await metrics_api.client.get("/v2/metrics/config")
    assert response.status_code == 200
    assert response.json() == updated
    assert yaml.safe_load(metrics_api.path.read_text()) == local

    default = await metrics_api.client.get("/v2/metrics/default-config")
    assert default.status_code == 200
    assert default.json() == builtin


@pytest.mark.asyncio
async def test_legacy_local_metrics_config_is_promoted_to_database(metrics_api, caplog):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal("user")
    legacy = {"runtime_mapping": {"legacy": True}}
    metrics_api.path.write_text(yaml.safe_dump(legacy))

    with caplog.at_level(logging.INFO, logger=metrics.__name__):
        response = await metrics_api.client.get("/v2/metrics/config")

    assert response.status_code == 200
    assert response.json() == legacy
    assert str(metrics_api.path) in caplog.text
    row = await _get_metrics_config_row(metrics_api.engine)
    assert row is not None
    assert row.config == legacy

    metrics_api.path.write_text(yaml.safe_dump({"runtime_mapping": {"changed": True}}))
    response = await metrics_api.client.get("/v2/metrics/config")
    assert response.status_code == 200
    assert response.json() == legacy


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        "",
        "[]\n",
        "42\n",
        "runtime_mapping:\n  vllm: 2026-01-01\n",
        "runtime_mapping:\n  vllm: .nan\n",
    ],
    ids=["empty", "list", "scalar", "date", "nan"],
)
async def test_invalid_legacy_metrics_config_is_rejected(metrics_api, caplog, content):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal("user")
    metrics_api.path.write_text(content)

    with caplog.at_level(logging.ERROR, logger=metrics.__name__):
        response = await metrics_api.client.get("/v2/metrics/config")

    assert response.status_code == 422
    assert str(metrics_api.path) in caplog.text
    assert await _get_metrics_config_row(metrics_api.engine) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        b"runtime_mapping: [\n",
        b"\xff\xfe",
    ],
    ids=["syntax", "encoding"],
)
async def test_unparseable_legacy_metrics_config_is_rejected(
    metrics_api, caplog, payload
):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal("user")
    metrics_api.path.write_bytes(payload)

    with caplog.at_level(logging.ERROR, logger=metrics.__name__):
        response = await metrics_api.client.get("/v2/metrics/config")

    assert response.status_code == 422
    assert str(metrics_api.path) in caplog.text
    assert await _get_metrics_config_row(metrics_api.engine) is None


@pytest.mark.asyncio
async def test_metrics_config_payload_must_be_object(metrics_api):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal("admin")

    response = await metrics_api.client.post("/v2/metrics/config", json=[])

    assert response.status_code == 422
    assert await _get_metrics_config_row(metrics_api.engine) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        '{"runtime_mapping":',
        '{"runtime_mapping": {"label": "\\ud800"}}',
        '{"a":' * (metrics._MAX_METRICS_CONFIG_JSON_DEPTH + 1)
        + "0"
        + "}" * (metrics._MAX_METRICS_CONFIG_JSON_DEPTH + 1),
    ],
    ids=["malformed", "lone-surrogate", "deep-nesting"],
)
async def test_metrics_config_rejects_unusable_json(metrics_api, content):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal("admin")

    response = await metrics_api.client.post(
        "/v2/metrics/config",
        content=content,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422
    assert await _get_metrics_config_row(metrics_api.engine) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
async def test_metrics_config_rejects_non_finite_numbers(metrics_api, literal):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal("admin")

    response = await metrics_api.client.post(
        "/v2/metrics/config",
        content=f'{{"runtime_mapping": {{"value": {literal}}}}}',
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422
    assert await _get_metrics_config_row(metrics_api.engine) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("db_error_type", [SQLAlchemyError, OSError])
async def test_metrics_config_database_error_returns_503(metrics_api, db_error_type):
    metrics_api.app.dependency_overrides[get_current_user] = lambda: _principal("admin")
    session = SimpleNamespace(
        get=AsyncMock(side_effect=db_error_type("database unavailable")),
        commit=AsyncMock(),
        rollback=AsyncMock(),
        add=MagicMock(),
    )
    metrics_api.app.dependency_overrides[get_session] = lambda: session

    response = await metrics_api.client.get("/v2/metrics/config")
    assert response.status_code == 503

    response = await metrics_api.client.post(
        "/v2/metrics/config", json={"runtime_mapping": {}}
    )
    assert response.status_code == 503
    assert not metrics_api.path.exists()
    session.rollback.assert_not_awaited()

    session.get = AsyncMock(return_value=None)
    session.commit = AsyncMock(side_effect=db_error_type("commit failed"))
    response = await metrics_api.client.post(
        "/v2/metrics/config", json={"runtime_mapping": {}}
    )
    assert response.status_code == 503
    session.rollback.assert_awaited_once()

    metrics_api.path.write_text(yaml.safe_dump({"runtime_mapping": {"legacy": True}}))
    session.rollback.reset_mock()
    response = await metrics_api.client.get("/v2/metrics/config")
    assert response.status_code == 503
    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_promote_metrics_config_keeps_existing_row_on_concurrent_insert(caplog):
    existing = MetricsConfig(
        config={"winner": True},
        updated_at=datetime.now(timezone.utc),
    )
    session = SimpleNamespace(
        get=AsyncMock(side_effect=[None, existing]),
        commit=AsyncMock(
            side_effect=IntegrityError("insert", {}, Exception("duplicate"))
        ),
        rollback=AsyncMock(),
        add=MagicMock(),
    )

    with caplog.at_level(logging.INFO, logger=metrics.__name__):
        result = await metrics._promote_metrics_config(
            session, {"local": True}, "/data/custom_metrics_config.yaml"
        )

    assert result == {"winner": True}
    assert "Promoted legacy custom metrics config" not in caplog.text
    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_upsert_metrics_config_recovers_from_concurrent_insert():
    existing = MetricsConfig(
        config={"old": True},
        updated_at=datetime.now(timezone.utc),
    )
    session = SimpleNamespace(
        get=AsyncMock(side_effect=[None, existing]),
        commit=AsyncMock(
            side_effect=[IntegrityError("insert", {}, Exception("duplicate")), None]
        ),
        rollback=AsyncMock(),
        add=MagicMock(),
    )

    await metrics._upsert_metrics_config(session, {"new": True})

    assert session.rollback.await_count == 1
    assert session.commit.await_count == 2
    assert existing.config == {"new": True}
    session.add.assert_any_call(existing)


@pytest.mark.asyncio
async def test_upsert_metrics_config_rolls_back_on_commit_failure():
    session = SimpleNamespace(
        get=AsyncMock(return_value=None),
        commit=AsyncMock(side_effect=SQLAlchemyError("commit failed")),
        rollback=AsyncMock(),
        add=MagicMock(),
    )

    with pytest.raises(SQLAlchemyError):
        await metrics._upsert_metrics_config(session, {"runtime_mapping": {}})

    session.rollback.assert_awaited_once()


def _worker_with_topology_and_rdma(owner_principal_id=17):
    from datetime import datetime, timezone
    from gpustack.schemas.workers import (
        RDMAPortStatus,
        TopologyDeviceInfo,
        WorkerTopology,
    )
    from tests.monitoring.test_hardware import _worker

    worker = _worker(owner=owner_principal_id)
    worker.status.gpu_devices[0].core.total = 80
    worker.status.rdma_ports = [
        RDMAPortStatus(
            adapter="mlx5_0",
            port=1,
            link_layer="InfiniBand",
            state="ACTIVE",
            state_code=4,
            phys_state="LinkUp",
            rate_gbps=400.0,
            netdev="ib0",
            pci_bdf="0000:10:00.0",
            numa_node=0,
            supported_counters=["link_down", "pcs_symbol_errors"],
        )
    ]
    worker.status.topology = WorkerTopology(
        manufacturer="NVIDIA",
        devices=[
            TopologyDeviceInfo(
                index=0,
                bdf="0000:01:00.0",
                uuid="GPU-0",
                name="H100",
                links_count=18,
                links_active_count=18,
            )
        ],
        distances=[[0]],
        tiers=[["self"]],
        labels=[["X"]],
        gpu_rdma_distances=[[10]],
        gpu_rdma_tiers=[["switch"]],
        gpu_rdma_labels=[["PIX"]],
        collected_at=1730000000.0,
    )
    for name, value in dict(
        hostname="worker",
        ip="192.0.2.7",
        ifname="eth0",
        port=10150,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    ).items():
        setattr(worker, name, value)
    return worker


@pytest.fixture
def rdma_route_env(management_app, monkeypatch):
    from unittest.mock import AsyncMock
    from gpustack.api.tenant import TenantContext, get_tenant_context
    from gpustack.monitoring import resources as resource_monitoring_mod
    from gpustack.routes import resource_monitoring as routes
    from gpustack.routes import workers as worker_routes
    from gpustack.schemas.clusters import Cluster
    from gpustack.schemas.principals import OrgRole
    from gpustack.server.deps import get_session

    worker = _worker_with_topology_and_rdma(owner_principal_id=17)
    user = SimpleNamespace(
        id=10,
        username="org-user",
        kind=PrincipalType.USER,
        is_admin=False,
        worker=None,
        cluster=None,
    )
    ctx = TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=17,
        org_role=OrgRole.OWNER,
        accessible_cluster_ids={1},
    )
    gpu_row = SimpleNamespace(
        id="gpu-7",
        worker_id=7,
        index=8,
        uuid="GPU-private",
        device_chip_index=2,
        owner_principal_id=17,
    )
    worker_lookup = AsyncMock(return_value=worker)
    monkeypatch.setattr(routes.Worker, "one_by_id", worker_lookup)
    monkeypatch.setattr(routes.GPUDevice, "one_by_id", AsyncMock(return_value=gpu_row))
    monkeypatch.setattr(
        routes.Cluster,
        "one_by_id",
        AsyncMock(return_value=Cluster(id=1, name="cluster", owner_principal_id=17)),
    )
    from gpustack.policies.resource_view import Allocated

    monkeypatch.setattr(
        worker_routes,
        "_lookup_allocated",
        AsyncMock(return_value=Allocated(ram=0, vram={})),
    )
    prom_calls = []

    async def fake_query(client, url, expr, *args):
        prom_calls.append(expr)
        return []

    monkeypatch.setattr(
        resource_monitoring_mod.hardware.prometheus_query,
        "prometheus_url",
        lambda: "http://prom",
    )
    monkeypatch.setattr(
        resource_monitoring_mod.hardware.prometheus_query, "query_range", fake_query
    )
    monkeypatch.setattr(
        resource_monitoring_mod.hardware.prometheus_query, "query_instant", fake_query
    )
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: []))
    )
    monkeypatch.setattr(management_app, "dependency_overrides", {})
    management_app.dependency_overrides[get_current_user] = lambda: ctx.user
    management_app.dependency_overrides[get_tenant_context] = lambda: ctx
    management_app.dependency_overrides[get_session] = lambda: session
    return SimpleNamespace(
        app=management_app,
        worker=worker,
        ctx=ctx,
        worker_lookup=worker_lookup,
        prom_calls=prom_calls,
    )


@pytest.mark.parametrize("path", ["/v2/workers/7/detail", "/v2/workers/7/metrics"])
@pytest.mark.parametrize(
    "scenario,expected_status",
    [
        ("cross_org", 404),
        ("personal_org_worker", 404),
        ("unresolved_tenant", 403),
        ("system_worker", 403),
    ],
)
def test_rdma_detail_and_metrics_deny_unauthorized_callers(
    rdma_route_env, path, scenario, expected_status
):
    env = rdma_route_env
    if scenario == "cross_org":
        env.worker.owner_principal_id = 99
    elif scenario == "personal_org_worker":
        env.ctx.current_principal_id = 42
        env.ctx.current_is_personal_scope = True
        env.ctx.org_role = None
        env.ctx.accessible_cluster_ids = set()
    elif scenario == "unresolved_tenant":
        env.ctx.current_principal_id = None
    elif scenario == "system_worker":
        env.ctx.user.kind = PrincipalType.SYSTEM
        env.ctx.user.worker = SimpleNamespace(id=7, cluster_id=1)

    with TestClient(env.app) as client:
        response = client.get(path)

    assert response.status_code == expected_status
    assert env.prom_calls == []
    if expected_status == 403:
        env.worker_lookup.assert_not_awaited()


def test_authorized_worker_detail_projects_topology_while_gpu_detail_omits_it(
    rdma_route_env,
):
    with TestClient(rdma_route_env.app) as client:
        worker_resp = client.get("/v2/workers/7/detail")
        gpu_resp = client.get("/v2/gpu-devices/gpu-7/detail")

    assert worker_resp.status_code == 200
    body = worker_resp.json()
    assert body["topology"]["manufacturer"] == "NVIDIA"
    assert body["topology"]["gpu_rdma_labels"] == [["PIX"]]
    assert len(body["rdma_ports"]) == 1
    assert body["rdma_ports"][0]["adapter"] == "mlx5_0"
    assert body["worker"]["status"]["topology"] is None

    assert gpu_resp.status_code == 200
    gpu_body = gpu_resp.json()
    assert gpu_body["topology"] is None
    assert gpu_body["rdma_ports"] == []


def test_authorized_worker_metrics_returns_rdma_ports_and_statuses(
    rdma_route_env,
):
    with TestClient(rdma_route_env.app) as client:
        response = client.get("/v2/workers/7/metrics")

    assert response.status_code == 200
    body = response.json()
    assert len(body["rdma_ports"]) == 1
    assert body["rdma_ports"][0]["adapter"] == "mlx5_0"
    assert body["metrics"]["rdma_port_state"]["status"] == "no_data"
    assert body["metrics"]["rdma_link_down"]["status"] == "no_data"
    assert body["metrics"]["rdma_fec_uncorrectable_blocks"]["status"] == "unsupported"
    assert (
        body["metrics"]["rdma_fec_uncorrectable_blocks"]["reason"]
        == "metric_not_provided"
    )
    assert any(
        "worker_rdma_link_down_total" in expr for expr in rdma_route_env.prom_calls
    )
    assert not any(
        "worker_rdma_fec_uncorrectable_blocks_total" in expr
        for expr in rdma_route_env.prom_calls
    )


def test_gpu_metrics_http_route_omits_rdma_ports_and_skips_rdma_prometheus(
    rdma_route_env,
):
    with TestClient(rdma_route_env.app) as client:
        response = client.get("/v2/gpu-devices/gpu-7/metrics")

    assert response.status_code == 200
    body = response.json()
    assert body["rdma_ports"] == []
    assert body["metrics"]["rdma_link_down"]["status"] == "not_applicable"
    assert body["metrics"]["rdma_port_state"]["status"] == "not_applicable"
    assert not any("worker_rdma_" in expr for expr in rdma_route_env.prom_calls)


def test_worker_list_self_poll_and_watch_strip_topology(management_app, monkeypatch):
    from contextlib import asynccontextmanager
    import json
    from unittest.mock import AsyncMock, MagicMock
    from gpustack.api.tenant import TenantContext, get_tenant_context
    from gpustack.mixins import active_record
    from gpustack.policies.resource_view import Allocated
    from gpustack.routes import workers as worker_routes
    from gpustack.schemas.common import PaginatedList, Pagination
    from gpustack.schemas.principals import OrgRole
    from gpustack.server.bus import Event, EventType
    from gpustack.server.db import get_session

    worker = _worker_with_topology_and_rdma(owner_principal_id=17)
    system_user = SimpleNamespace(
        id=20,
        name="system/worker-1",
        kind=PrincipalType.SYSTEM,
        is_admin=False,
        worker=SimpleNamespace(id=7, cluster_id=1),
        cluster=None,
    )
    ctx = TenantContext(
        user=system_user,
        is_platform_admin=False,
        current_principal_id=None,
        org_role=OrgRole.OWNER,
        scoped_cluster_id=1,
        scoped_cluster_owner_id=17,
    )

    @asynccontextmanager
    async def fake_session():
        yield SimpleNamespace(
            get_bind=lambda: SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
        )

    paginated = PaginatedList(
        items=[worker],
        pagination=Pagination(page=1, perPage=10, total=1, totalPage=1),
    )
    monkeypatch.setattr(worker_routes, "async_session", fake_session)
    monkeypatch.setattr(
        worker_routes.Worker, "paginated_by_query", AsyncMock(return_value=paginated)
    )
    monkeypatch.setattr(
        worker_routes,
        "get_workers_allocated",
        AsyncMock(return_value={7: Allocated(ram=0, vram={})}),
    )
    monkeypatch.setattr(
        worker_routes,
        "_lookup_allocated",
        AsyncMock(return_value=Allocated(ram=0, vram={})),
    )
    monkeypatch.setattr(
        worker_routes.WorkerService, "get_by_id", AsyncMock(return_value=worker)
    )
    monkeypatch.setattr(
        worker_routes.Worker, "one_by_id", AsyncMock(return_value=worker)
    )
    monkeypatch.setattr(worker_routes.WorkerService, "update", AsyncMock())
    monkeypatch.setattr(
        worker_routes.ClusterService, "get_by_id", AsyncMock(return_value=None)
    )

    # Watch stream setup.
    monkeypatch.setattr(
        worker_routes.Worker, "cached_all", AsyncMock(return_value=[worker])
    )
    subscriber = SimpleNamespace(
        receive=AsyncMock(
            side_effect=[
                Event(type=EventType.UPDATED, data=worker, id=worker.id),
                RuntimeError("end-of-stream"),
            ]
        )
    )
    bus = MagicMock()
    bus.subscribe.return_value = subscriber
    monkeypatch.setattr(active_record, "event_bus", bus)

    owner_user = SimpleNamespace(
        id=17,
        name="owner",
        kind=PrincipalType.USER,
        is_admin=False,
        worker=None,
        cluster=None,
    )
    owner_ctx = TenantContext(
        user=owner_user,
        is_platform_admin=False,
        current_principal_id=17,
        org_role=OrgRole.OWNER,
    )

    async def fake_session_dep():
        yield SimpleNamespace(
            get_bind=lambda: SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
        )

    monkeypatch.setattr(management_app, "dependency_overrides", {})
    management_app.dependency_overrides[get_current_user] = lambda: system_user
    management_app.dependency_overrides[get_tenant_context] = lambda: ctx
    management_app.dependency_overrides[get_session] = fake_session_dep

    with TestClient(management_app) as client:
        list_resp = client.get("/v2/workers")
        self_resp = client.get("/v2/workers/7")
        watch_resp = client.get("/v2/workers?watch=true")
        management_app.dependency_overrides[get_current_user] = lambda: owner_user
        management_app.dependency_overrides[get_tenant_context] = lambda: owner_ctx
        update_resp = client.put("/v2/workers/7", json={"name": worker.name})

    assert list_resp.status_code == 200
    assert list_resp.json()["items"][0]["status"]["topology"] is None
    assert len(list_resp.json()["items"][0]["status"]["rdma_ports"]) == 1

    assert self_resp.status_code == 200
    self_body = self_resp.json()
    assert self_body["me"] is True
    assert self_body["status"]["topology"] is None
    assert len(self_body["status"]["rdma_ports"]) == 1

    assert watch_resp.status_code == 200
    frames = [json.loads(line) for line in watch_resp.text.splitlines() if line.strip()]
    assert len(frames) >= 2
    assert all(frame["data"]["status"]["topology"] is None for frame in frames)
    assert all(len(frame["data"]["status"]["rdma_ports"]) == 1 for frame in frames)

    assert update_resp.status_code == 200
    update_body = update_resp.json()
    assert update_body["status"]["topology"] is None
    assert len(update_body["status"]["rdma_ports"]) == 1

    # Underlying ORM Worker.status.topology is never mutated in place.
    assert worker.status.topology is not None
    assert worker.status.topology.manufacturer == "NVIDIA"
