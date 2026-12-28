"""The default cluster the server bootstraps carries the reserved data-dir mount.

A Kubernetes default cluster created without ``k8s_options.volumeMounts`` can
never be edited: the route layer requires the reserved entry in every
submitted ``k8s_options``, and the backfill migration runs before this
bootstrap, against a table that is still empty on a fresh install.
"""

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.clusters import (
    Cluster,
    ClusterProvider,
    DATA_DIR_MOUNT_NAME,
    DATA_DIR_MOUNT_PATH,
    DEFAULT_DATA_DIR_HOST_PATH,
)
from gpustack.schemas.principals import Principal
from gpustack.server import server as server_module
from gpustack.server.server import Server


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session
    await engine.dispose()


def _server(config):
    server = object.__new__(Server)
    server._config = config
    return server


@pytest.mark.asyncio
async def test_kubernetes_default_cluster_is_created_with_the_reserved_mount(
    session, config, monkeypatch
):
    monkeypatch.setattr(server_module, "DEFAULT_CLUSTER_KUBERNETES", True)

    await _server(config)._init_default_cluster(session)

    # Read the row back from the database rather than from the identity map:
    # what matters is the value the column holds, which is what the API and
    # the render path see.
    session.expire_all()
    cluster = await Cluster.one_by_fields(session, {"name": "Default Cluster"})
    assert cluster.provider == ClusterProvider.Kubernetes
    mount = cluster.k8s_options.volume_mounts[0]
    assert mount.name == DATA_DIR_MOUNT_NAME
    assert mount.mount_path == DATA_DIR_MOUNT_PATH
    assert mount.read_only is False
    assert mount.volume_source.host_path.path == DEFAULT_DATA_DIR_HOST_PATH
    assert mount.volume_source.host_path.type == "DirectoryOrCreate"


@pytest.mark.asyncio
async def test_docker_default_cluster_carries_no_kubernetes_options(
    session, config, monkeypatch
):
    monkeypatch.setattr(server_module, "DEFAULT_CLUSTER_KUBERNETES", False)

    await _server(config)._init_default_cluster(session)

    cluster = await Cluster.one_by_fields(session, {"name": "Default Cluster"})
    assert cluster.provider == ClusterProvider.Docker
    assert cluster.k8s_options is None


@pytest.mark.asyncio
async def test_the_bootstrap_creates_one_cluster_and_its_principal(
    session, config, monkeypatch
):
    """The mount must not come at the cost of the bootstrap's own bookkeeping:
    a second run finds the principal and leaves the cluster alone."""
    monkeypatch.setattr(server_module, "DEFAULT_CLUSTER_KUBERNETES", True)
    server = _server(config)

    await server._init_default_cluster(session)
    await server._init_default_cluster(session)

    clusters = await Cluster.all_by_fields(session, {})
    principals = await Principal.all_by_fields(session, {})
    assert len(clusters) == 1
    assert len(principals) == 1
    assert clusters[0].system_principal_id == principals[0].id
