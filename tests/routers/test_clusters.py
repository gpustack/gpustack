import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import selectinload
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import AlreadyExistsException
from gpustack.api.tenant import TenantContext
from gpustack.cloud_providers.abstract import CloudInstance, InstanceState
from gpustack.config.config import Config
from gpustack.routes.clusters import (
    get_server_url,
    set_default_cluster,
    update_cluster,
)
from gpustack.routes import worker_pools as worker_pools_route
from gpustack.schemas.clusters import (
    CloudOptions,
    Cluster,
    ClusterPublic,
    ClusterStateEnum,
    ClusterUpdate,
    WorkerPool,
    WorkerPoolPublic,
    WorkerPoolUpdate,
)
from gpustack.schemas.models import Model, SourceEnum
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server.bus import EventType, event_bus
from gpustack.server.cluster_load import populate_cluster_summary_counts
from gpustack.server.controllers import WorkerProvisioningController
from gpustack.server.services import WorkerService


def _request(url):
    return SimpleNamespace(url=url)


def _url(scheme="http", netloc="127.0.0.1"):
    return SimpleNamespace(scheme=scheme, netloc=netloc)


def test_get_server_url_strips_trailing_slash_from_cluster_override():
    server_url = get_server_url(
        _request(_url()),
        "http://example.com:30080/",
    )

    assert server_url == "http://example.com:30080"
    assert f"{server_url}/v2/clusters/1/manifests" == (
        "http://example.com:30080/v2/clusters/1/manifests"
    )


def test_get_server_url_strips_trailing_slash_from_external_url():
    config = SimpleNamespace(server_external_url="http://example.com:30080/")

    with patch("gpustack.routes.clusters.get_global_config", return_value=config):
        server_url = get_server_url(_request(_url()), None)

    assert server_url == "http://example.com:30080"
    assert f"{server_url}/v2/clusters/1/manifests" == (
        "http://example.com:30080/v2/clusters/1/manifests"
    )


def test_get_server_url_falls_back_to_request_host():
    # When server_external_url is unset, use the request host (scheme + netloc)
    # as-is. Injection protection is opt-in: ForwardedHostPortMiddleware gates
    # X-Forwarded-Host by trusted_hosts before the handler sees request.url, so
    # anything reaching here is either trusted or the unconfigured pass-through.
    config = SimpleNamespace(server_external_url=None)
    with patch(
        "gpustack.routes.clusters.get_global_config",
        return_value=config,
    ):
        server_url = get_server_url(
            _request(_url(scheme="https", netloc="proxy.example:8443")),
            None,
        )

    assert server_url == "https://proxy.example:8443"


def test_cluster_update_normalizes_server_url():
    cluster = ClusterUpdate(
        name="k8s",
        server_url="http://example.com:30080/",
    )

    assert cluster.server_url == "http://example.com:30080"


def test_get_trusted_hosts_resolution(tmp_path):
    data_dir = str(tmp_path / "data")

    # Explicit trusted_hosts wins verbatim (including the "*" opt-out).
    explicit = Config(data_dir=data_dir, trusted_hosts=["a.example", "*"])
    assert explicit.get_trusted_hosts() == ["a.example", "*"]

    # Derived from server_external_url when trusted_hosts is unset.
    derived = Config(
        data_dir=data_dir, server_external_url="https://gpustack.example:30080"
    )
    assert derived.get_trusted_hosts() == ["gpustack.example"]

    # An explicit empty list behaves like unset: derive from server_external_url.
    empty = Config(
        data_dir=data_dir,
        trusted_hosts=[],
        server_external_url="https://gpustack.example:30080",
    )
    assert empty.get_trusted_hosts() == ["gpustack.example"]

    # Blank/whitespace-only entries drop out and fall through like the empty list.
    blank = Config(
        data_dir=data_dir,
        trusted_hosts=["", "   "],
        server_external_url="https://gpustack.example:30080",
    )
    assert blank.get_trusted_hosts() == ["gpustack.example"]

    # Surrounding whitespace on a real host is trimmed.
    padded = Config(data_dir=data_dir, trusted_hosts=[" a.example "])
    assert padded.get_trusted_hosts() == ["a.example"]

    # Neither set -> ["*"] (trust any host; protection is opt-in).
    assert Config(data_dir=data_dir).get_trusted_hosts() == ["*"]


def test_config_normalizes_server_external_url(monkeypatch, tmp_path):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    config = Config(
        data_dir=str(tmp_path / "data"),
        server_external_url="http://example.com:30080/",
    )

    assert config.server_external_url == "http://example.com:30080"


@pytest_asyncio.fixture
async def engine():
    e = create_async_engine("sqlite+aiosqlite://")
    async with e.begin() as conn:
        await conn.run_sync(Cluster.__table__.create)
        await conn.run_sync(WorkerPool.__table__.create)
        await conn.run_sync(Worker.__table__.create)
        await conn.run_sync(Model.__table__.create)
    yield e
    await e.dispose()


def _admin_ctx():
    user = MagicMock()
    user.id = 99
    user.is_admin = True
    user.kind = PrincipalType.USER
    return TenantContext(
        user=user,
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
        accessible_cluster_ids=set(),
    )


@pytest.mark.asyncio
async def test_rename_keeps_cluster_names_unique_within_the_org(engine):
    """Create already refuses a name the Org holds; without the same rule on
    rename, resolving a cluster by name is left with two rows and no way to
    choose."""
    ctx = _admin_ctx()
    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add_all(
            [
                Cluster(id=1, name="alpha", owner_principal_id=1),
                Cluster(id=2, name="beta", owner_principal_id=1),
                # Names are unique within an Org, not globally.
                Cluster(id=3, name="alpha", owner_principal_id=2),
            ]
        )
        await session.commit()

        with pytest.raises(AlreadyExistsException):
            await update_cluster(session, ctx, 2, ClusterUpdate(name="alpha"))

        config = SimpleNamespace(
            server_external_url="http://example.com:30080",
            system_default_container_registry=None,
        )
        with patch("gpustack.routes.clusters.get_global_config", return_value=config):
            # Another Org holding the name is no obstacle, and a cluster does
            # not collide with itself.
            crossing = await update_cluster(session, ctx, 3, ClusterUpdate(name="beta"))
            assert crossing.name == "beta"
            kept = await update_cluster(session, ctx, 1, ClusterUpdate(name="alpha"))
            assert kept.name == "alpha"


def _gpu_status(gpu_count: int) -> WorkerStatus:
    return WorkerStatus(
        gpu_devices=[
            GPUDeviceStatus(
                index=i,
                name="NVIDIA A100",
                vendor="nvidia",
                memory=MemoryInfo(total=80 * 1024**3, used=0),
            )
            for i in range(gpu_count)
        ]
    )


@pytest.mark.asyncio
async def test_cluster_and_pool_updates_preserve_summary_counts(engine):
    """Updating a cluster, switching default cluster, or updating a worker pool
    must return and publish accurate worker, GPU, and model summary counts."""
    ctx = _admin_ctx()
    config = SimpleNamespace(
        server_external_url="http://example.com:30080",
        system_default_container_registry=None,
    )
    published = []

    async def capture_publish(topic, event):
        published.append((topic, event))

    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add_all(
            [
                Cluster(id=1, name="c1", owner_principal_id=1, is_default=True),
                Cluster(id=2, name="c2", owner_principal_id=1, is_default=False),
                WorkerPool(
                    id=10,
                    name="pool1",
                    cluster_id=1,
                    owner_principal_id=1,
                    instance_type="gpu-1",
                    os_image="ubuntu-22.04",
                    image_name="gpustack/gpustack:dev",
                ),
                Worker(
                    id=101,
                    name="w1",
                    hostname="host-1",
                    cluster_id=1,
                    worker_pool_id=10,
                    owner_principal_id=1,
                    ip="10.0.0.1",
                    ifname="eth0",
                    port=10150,
                    metrics_port=10151,
                    worker_uuid="uuid-101",
                    state=WorkerStateEnum.READY,
                    status=_gpu_status(4),
                ),
                Worker(
                    id=102,
                    name="w2",
                    hostname="host-2",
                    cluster_id=1,
                    worker_pool_id=10,
                    owner_principal_id=1,
                    ip="10.0.0.2",
                    ifname="eth0",
                    port=10150,
                    metrics_port=10151,
                    worker_uuid="uuid-102",
                    state=WorkerStateEnum.NOT_READY,
                    status=_gpu_status(2),
                ),
                Worker(
                    id=201,
                    name="w3",
                    hostname="host-3",
                    cluster_id=2,
                    owner_principal_id=1,
                    ip="10.0.0.3",
                    ifname="eth0",
                    port=10150,
                    metrics_port=10151,
                    worker_uuid="uuid-201",
                    state=WorkerStateEnum.READY,
                    status=_gpu_status(8),
                ),
                Model(
                    id=1,
                    name="m1",
                    cluster_id=1,
                    owner_principal_id=1,
                    source=SourceEnum.HUGGING_FACE,
                    huggingface_repo_id="org/m1",
                    backend="vllm",
                ),
            ]
        )
        await session.commit()

    with (
        patch("gpustack.routes.clusters.get_global_config", return_value=config),
        patch.object(event_bus, "publish", side_effect=capture_publish),
    ):
        async with AsyncSession(engine, expire_on_commit=False) as session:
            updated = await update_cluster(
                session, ctx, 1, ClusterUpdate(name="c1", description="edited")
            )
            public_resp = ClusterPublic.model_validate(updated)
            assert public_resp.description == "edited"
            assert public_resp.workers == 2
            assert public_resp.ready_workers == 1
            assert public_resp.gpus == 6
            assert public_resp.models == 1
        await asyncio.sleep(0)

        cluster_events = [
            ev
            for topic, ev in published
            if topic == "cluster" and ev.type == EventType.UPDATED
        ]
        assert len(cluster_events) == 1
        ev_public = ClusterPublic.model_validate(cluster_events[0].data)
        assert (
            ev_public.workers,
            ev_public.ready_workers,
            ev_public.gpus,
            ev_public.models,
        ) == (2, 1, 6, 1)

        published.clear()
        async with AsyncSession(engine, expire_on_commit=False) as session:
            await set_default_cluster(session, ctx, 2)
        await asyncio.sleep(0)

        default_events = {
            ClusterPublic.model_validate(ev.data).id: ClusterPublic.model_validate(
                ev.data
            )
            for topic, ev in published
            if topic == "cluster" and ev.type == EventType.UPDATED
        }
        assert set(default_events.keys()) == {1, 2}
        assert (
            default_events[1].workers,
            default_events[1].ready_workers,
            default_events[1].gpus,
            default_events[1].models,
            default_events[1].is_default,
        ) == (2, 1, 6, 1, False)
        assert (
            default_events[2].workers,
            default_events[2].ready_workers,
            default_events[2].gpus,
            default_events[2].models,
            default_events[2].is_default,
        ) == (1, 1, 8, 0, True)

        published.clear()
        async with AsyncSession(engine, expire_on_commit=False) as session:
            updated_pool = await worker_pools_route.update(
                session, ctx, 10, WorkerPoolUpdate(name="pool1-renamed", replicas=2)
            )
            pool_resp = WorkerPoolPublic.model_validate(updated_pool)
            assert pool_resp.name == "pool1-renamed"
            assert pool_resp.workers == 2
            assert pool_resp.ready_workers == 1
        await asyncio.sleep(0)

        pool_events = [
            ev
            for topic, ev in published
            if topic == "workerpool" and ev.type == EventType.UPDATED
        ]
        assert len(pool_events) == 1
        pool_ev_public = WorkerPoolPublic.model_validate(pool_events[0].data)
        assert (pool_ev_public.workers, pool_ev_public.ready_workers) == (2, 1)


@pytest.mark.asyncio
async def test_populate_counts_does_not_autoflush_pending_cluster_or_worker_changes(
    engine,
):
    """Populating summary counts before .update() must not autoflush dirty ORM
    attributes; otherwise SQLAlchemy clears attribute history and drops
    changed_fields on cluster and worker update events."""
    published = []

    async def capture_publish(topic, event):
        published.append((topic, event))

    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add_all(
            [
                Cluster(
                    id=1,
                    name="direct-cluster",
                    owner_principal_id=1,
                    state=ClusterStateEnum.PROVISIONING,
                ),
                Cluster(
                    id=2,
                    name="prov-cluster",
                    owner_principal_id=1,
                    state=ClusterStateEnum.PROVISIONING,
                ),
                WorkerPool(
                    id=20,
                    name="prov-pool",
                    cluster_id=2,
                    owner_principal_id=1,
                    instance_type="gpu-1",
                    os_image="ubuntu-22.04",
                    image_name="gpustack/gpustack:dev",
                    cloud_options=CloudOptions(),
                ),
                Worker(
                    id=101,
                    name="w-direct",
                    hostname="host-1",
                    cluster_id=1,
                    owner_principal_id=1,
                    ip="10.0.0.1",
                    ifname="eth0",
                    port=10150,
                    metrics_port=10151,
                    worker_uuid="uuid-101",
                    state=WorkerStateEnum.READY,
                    status=_gpu_status(4),
                ),
                Worker(
                    id=201,
                    name="w-prov",
                    hostname="host-2",
                    cluster_id=2,
                    worker_pool_id=20,
                    owner_principal_id=1,
                    ip="10.0.0.2",
                    advertise_address="10.0.0.2",
                    ifname="eth0",
                    port=10150,
                    metrics_port=10151,
                    worker_uuid="uuid-201",
                    external_id="ext-201",
                    state=WorkerStateEnum.PROVISIONING,
                    provider_config={},
                    status=_gpu_status(2),
                ),
            ]
        )
        await session.commit()

    with patch.object(event_bus, "publish", side_effect=capture_publish):
        # 1. Direct attribute mutation before populate_cluster_summary_counts + update.
        async with AsyncSession(engine, expire_on_commit=False) as session:
            cluster = await Cluster.one_by_id(session, 1)
            cluster.state = ClusterStateEnum.READY
            cluster.state_message = None
            await populate_cluster_summary_counts(session, cluster)
            await cluster.update(session=session, auto_commit=False)
            await session.commit()
        await asyncio.sleep(0)

        direct_events = [
            ev
            for topic, ev in published
            if topic == "cluster" and ev.type == EventType.UPDATED
        ]
        assert len(direct_events) == 1
        direct_pub = ClusterPublic.model_validate(direct_events[0].data)
        assert (direct_pub.workers, direct_pub.ready_workers, direct_pub.gpus) == (
            1,
            1,
            4,
        )
        assert "state" in direct_events[0].changed_fields
        assert direct_events[0].changed_fields["state"] == (
            [ClusterStateEnum.PROVISIONING],
            [ClusterStateEnum.READY],
        )

        # 2. WorkerProvisioningController._provisioning_started mutates worker and
        # worker.cluster before populating cluster counts and updating worker.cluster;
        # both cluster and worker events must retain their state changed_fields.
        published.clear()
        client = MagicMock()
        instance = CloudInstance(
            name="w-prov",
            image="",
            type="",
            region="",
            ip_address="10.0.0.2",
            status=InstanceState.RUNNING,
        )
        async with AsyncSession(engine, expire_on_commit=False) as session:
            worker = await Worker.one_by_id(
                session,
                201,
                options=[
                    selectinload(Worker.cluster),
                    selectinload(Worker.worker_pool),
                ],
            )
            changed = await WorkerProvisioningController._provisioning_started(
                session, client, worker, instance
            )
            assert changed is True
            await WorkerService(session).update(
                worker=worker, source=None, auto_commit=False
            )
            await session.commit()
        await asyncio.sleep(0)

        prov_cluster_events = [
            ev
            for topic, ev in published
            if topic == "cluster" and ev.type == EventType.UPDATED
        ]
        prov_worker_events = [
            ev
            for topic, ev in published
            if topic == "worker" and ev.type == EventType.UPDATED
        ]
        assert len(prov_cluster_events) == 1
        prov_cluster_pub = ClusterPublic.model_validate(prov_cluster_events[0].data)
        assert (
            prov_cluster_pub.workers,
            prov_cluster_pub.ready_workers,
            prov_cluster_pub.gpus,
        ) == (1, 0, 2)
        assert "state" in prov_cluster_events[0].changed_fields
        assert prov_cluster_events[0].changed_fields["state"] == (
            [ClusterStateEnum.PROVISIONING],
            [ClusterStateEnum.PROVISIONED],
        )

        assert len(prov_worker_events) == 1
        assert "state" in prov_worker_events[0].changed_fields
        assert prov_worker_events[0].changed_fields["state"] == (
            [WorkerStateEnum.PROVISIONING],
            [WorkerStateEnum.INITIALIZING],
        )
        assert "provider_config" in prov_worker_events[0].changed_fields
