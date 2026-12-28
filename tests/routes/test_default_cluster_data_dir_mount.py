"""A freshly bootstrapped Kubernetes cluster survives a settings round trip.

The UI reads the cluster, edits a field, and PUTs the whole body back. That
round trip is what a default cluster created without the reserved data-dir
mount cannot complete: the stored ``k8s_options`` carries nothing to send back,
so every save is refused. This exercises the real bootstrap, then the real
routes, against the row it wrote.
"""

from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import clusters as clusters_routes
from gpustack.schemas.clusters import (
    Cluster,
    DATA_DIR_MOUNT_NAME,
    DATA_DIR_MOUNT_PATH,
    DEFAULT_DATA_DIR_HOST_PATH,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.server import server as server_module
from gpustack.server.db import get_session
from gpustack.server.server import Server

CANONICAL_MOUNT = {
    "name": DATA_DIR_MOUNT_NAME,
    "mountPath": DATA_DIR_MOUNT_PATH,
    "readOnly": False,
    "volumeSource": {
        "hostPath": {"path": DEFAULT_DATA_DIR_HOST_PATH, "type": "DirectoryOrCreate"}
    },
}


def _admin_ctx():
    return TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER, is_admin=True),
        is_platform_admin=True,
        current_principal_id=1,
        org_role=None,
        accessible_cluster_ids=set(),
    )


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session
    await engine.dispose()


@pytest_asyncio.fixture
async def client(session, config, monkeypatch):
    monkeypatch.setattr(server_module, "DEFAULT_CLUSTER_KUBERNETES", True)
    server = object.__new__(Server)
    server._config = config
    await server._init_default_cluster(session)

    app = FastAPI()
    register_handlers(app)
    app.include_router(clusters_routes.router, prefix="/v2/clusters")
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = _admin_ctx
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.asyncio
async def test_a_bootstrapped_cluster_serves_the_reserved_mount(client):
    response = await client.get("/v2/clusters/1")

    assert response.status_code == 200
    assert response.json()["k8s_options"]["volumeMounts"] == [CANONICAL_MOUNT]


@pytest.mark.asyncio
async def test_sending_the_stored_options_back_saves(client, session):
    """What the settings form does: GET, change a field, PUT it all back.

    The form attaches a ``k8s_options`` object on every save, which is what
    makes a missing reserved entry fatal: a body that left the field out would
    take the "unchanged" branch and be accepted whatever the row holds.
    """
    body = (await client.get("/v2/clusters/1")).json()
    assert "k8s_options" in body, "a body without the field says 'unchanged'"
    assert body["k8s_options"]["volumeMounts"] == [CANONICAL_MOUNT]
    body["description"] = "edited"

    response = await client.put("/v2/clusters/1", json=body)

    assert response.status_code == 200, response.text
    assert response.json()["description"] == "edited"
    assert response.json()["k8s_options"]["volumeMounts"] == [CANONICAL_MOUNT]

    session.expire_all()
    stored = await Cluster.one_by_id(session, 1)
    assert stored.description == "edited"
    assert stored.k8s_options.volume_mounts[0].name == DATA_DIR_MOUNT_NAME


@pytest.mark.asyncio
async def test_an_empty_volume_mounts_submission_is_still_refused(client):
    """The bootstrap seeds the mount so that the stored options can be sent
    back; it does not make an empty submission acceptable."""
    body = (await client.get("/v2/clusters/1")).json()
    body["k8s_options"] = {"volumeMounts": []}

    response = await client.put("/v2/clusters/1", json=body)

    assert response.status_code == 422
    assert DATA_DIR_MOUNT_PATH in response.json()["message"]
