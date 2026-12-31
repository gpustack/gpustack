from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.gateway import utils as gateway_utils
from gpustack.schemas.workers import Worker, WorkerStateEnum, WorkerStatus


@pytest.mark.asyncio
async def test_tunnel_disconnect_clears_proxy_address_only_when_owner_matches(
    monkeypatch,
):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all, tables=[Worker.__table__])
    session_factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    @asynccontextmanager
    async def test_session():
        async with session_factory() as session:
            yield session

    monkeypatch.setattr(gateway_utils, "async_session", test_session)

    worker_uuid = "11111111-1111-1111-1111-111111111111"
    async with session_factory() as session:
        # Include a soft-deleted row sharing worker_uuid to verify only the live
        # worker is targeted by tunnel callbacks.
        session.add_all(
            [
                Worker(
                    id=1,
                    name="worker-old",
                    hostname="worker-old",
                    ip="10.0.0.1",
                    ifname="eth0",
                    port=10150,
                    worker_uuid=worker_uuid,
                    cluster_id=1,
                    status=WorkerStatus(),
                    state=WorkerStateEnum.READY,
                    deleted_at=datetime.now(timezone.utc).replace(tzinfo=None),
                ),
                Worker(
                    id=2,
                    name="worker-live",
                    hostname="worker-live",
                    ip="10.0.0.2",
                    ifname="eth0",
                    port=10150,
                    worker_uuid=worker_uuid,
                    cluster_id=1,
                    status=WorkerStatus(),
                    state=WorkerStateEnum.READY,
                ),
            ]
        )
        await session.commit()

    client = SimpleNamespace(client_id=worker_uuid)

    # Worker connects to server A.
    await gateway_utils.worker_websocket_connect_callback(
        None, client, proxy_address="http://10.0.0.10:10160"
    )
    async with session_factory() as session:
        live = await session.get(Worker, 2)
        deleted = await session.get(Worker, 1)
        assert live.proxy_address == "http://10.0.0.10:10160"
        assert deleted.proxy_address is None

    # Worker reconnects to server B before server A's disconnect finishes.
    await gateway_utils.worker_websocket_connect_callback(
        None, client, proxy_address="http://10.0.0.11:10161"
    )

    # Delayed disconnect from server A must not clear server B's proxy_address.
    await gateway_utils.worker_websocket_connect_callback(
        None,
        client,
        proxy_address=None,
        expected_proxy_address="http://10.0.0.10:10160",
    )
    async with session_factory() as session:
        live = await session.get(Worker, 2)
        assert live.proxy_address == "http://10.0.0.11:10161"

    # Matching disconnect from server B clears proxy_address.
    await gateway_utils.worker_websocket_connect_callback(
        None,
        client,
        proxy_address=None,
        expected_proxy_address="http://10.0.0.11:10161",
    )
    async with session_factory() as session:
        live = await session.get(Worker, 2)
        assert live.proxy_address is None

    await engine.dispose()


def test_app_wires_tunnel_disconnect_callback_with_expected_proxy_address(
    monkeypatch, tmp_path
):
    from functools import partial

    from gpustack.config.config import Config
    from gpustack.server import app as server_app

    monkeypatch.setattr(server_app.ui, "register", lambda _: None)
    monkeypatch.setattr(server_app, "patch_docs", lambda *_: None)
    cfg = Config(
        data_dir=str(tmp_path),
        advertise_address="127.0.0.1",
        gateway_mode="disabled",
    )
    app = server_app.create_app(cfg)

    cb = app.state.message_server_handler._callback_on_disconnect
    assert isinstance(cb, partial)
    assert cb.func is gateway_utils.worker_websocket_connect_callback
    assert cb.keywords["proxy_address"] is None
    assert cb.keywords["expected_proxy_address"] == cfg.get_proxy_url()
