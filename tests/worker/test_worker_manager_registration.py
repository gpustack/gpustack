from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from gpustack.config import registration
from gpustack.schemas.workers import WorkerRegistrationPublic, WorkerStatus
from gpustack.worker import worker_manager


def _registration_public():
    now = datetime.now(timezone.utc)
    return WorkerRegistrationPublic(
        id=1,
        name="worker-1",
        hostname="worker-host",
        ip="127.0.0.1",
        ifname="eth0",
        port=10100,
        worker_uuid="uuid-1",
        token="worker-token",
        status=WorkerStatus.get_default_status(),
        created_at=now,
        updated_at=now,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("registration_fails", [False, True])
async def test_register_worker_closes_registration_client(
    monkeypatch, config, tmp_path, registration_fails
):
    """The registration ClientSet is single-use; it must be closed whether
    registration succeeds or fails, otherwise its pooled keep-alive
    connection is stranded until the process exits."""
    manager = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
    manager._cfg = config.model_copy(update={"data_dir": str(tmp_path)})
    manager._is_embedded = False
    manager._collector = Mock()
    manager._collector.timed_collect.return_value = SimpleNamespace(
        model_dump=lambda: {
            "hostname": "worker-host",
            "ip": "127.0.0.1",
            "ifname": "eth0",
            "port": 10100,
            "worker_uuid": "uuid-1",
            "status": WorkerStatus.get_default_status().model_dump(),
        }
    )

    registration_client = Mock(spec=worker_manager.WorkerRegistrationClient)
    registration_client.create_async = AsyncMock(
        side_effect=RuntimeError("server unavailable") if registration_fails else None
    )
    if not registration_fails:
        registration_client.create_async.return_value = _registration_public()
    registration_client.aclose = AsyncMock()
    monkeypatch.setattr(
        worker_manager,
        "registration_client",
        Mock(return_value=registration_client),
    )
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())

    if registration_fails:
        with pytest.raises(RuntimeError):
            await manager._register_worker()
    else:
        created = await manager._register_worker()
        assert created.id == 1

    registration_client.create_async.assert_awaited_once()
    registration_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('worker_version', ['2.3.1', '2.3.0'])
async def test_version_mismatch_warns_and_continues_registration(
    monkeypatch, caplog, worker_version
):
    manager = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
    manager._cfg = SimpleNamespace(get_server_url=lambda: 'https://server.example')
    monkeypatch.setattr(worker_manager, 'ensure_server_tls_trust', AsyncMock())
    monkeypatch.setattr(
        worker_manager, 'resolve_version_info', lambda: (worker_version, 'worker')
    )
    monkeypatch.setattr(
        manager,
        '_fetch_server_version',
        AsyncMock(return_value={'version': '2.3.1-ent1', 'git_commit': 'server'}),
    )
    registered = _registration_public()
    register = AsyncMock(return_value=registered)
    monkeypatch.setattr(manager, '_register_worker', register)
    monkeypatch.setattr(manager, '_prepare_clients', Mock())
    monkeypatch.setattr(worker_manager, 'write_worker_token', Mock())
    manager._cfg.data_dir = '/unused'
    manager._clientset = object()

    await manager.check_server_version()
    client, config = await manager.register_with_server()

    assert 'Version mismatch detected' in caplog.text
    assert worker_version in caplog.text and '2.3.1-ent1' in caplog.text
    register.assert_awaited_once()
    assert client is manager._clientset
    assert config == registered.worker_config


@pytest.mark.asyncio
@pytest.mark.parametrize("previous_token", [None, "worker-token", "replaced-token"])
async def test_register_warns_once_when_worker_api_key_changes(
    monkeypatch, caplog, tmp_path, previous_token
):
    manager = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
    manager._cfg = SimpleNamespace(data_dir=str(tmp_path))
    registration = _registration_public()
    monkeypatch.setattr(
        manager, "_register_worker", AsyncMock(return_value=registration)
    )
    prepare = Mock()
    monkeypatch.setattr(manager, "_prepare_clients", prepare)
    if previous_token:
        worker_manager.write_worker_token(str(tmp_path), previous_token)

    await manager.register_with_server()
    await manager.register_with_server()

    assert worker_manager.read_worker_token(str(tmp_path)) == registration.token
    prepare.assert_called_with(registration.token)
    expected_warning = (
        previous_token is not None and previous_token != registration.token
    )
    assert caplog.text.count("Worker API key changed") == int(expected_warning)
    if expected_warning:
        assert "Restart model instances" in caplog.text
        assert "local OTLP trace proxy" in caplog.text
        assert previous_token not in caplog.text
    assert registration.token not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_uuid", [None, "deleted-worker-uuid"])
async def test_registration_key_is_reused_until_registration_succeeds(
    monkeypatch, caplog, config, tmp_path, stored_uuid
):
    """Attempts share one key across worker restarts, also when the data dir holds
    the uuid of an earlier worker. The next registration uses a new key."""
    if stored_uuid:
        (tmp_path / "worker_uuid").write_text(stored_uuid)
    client = Mock(spec=worker_manager.WorkerRegistrationClient)
    client.create_async = AsyncMock(
        side_effect=[
            httpx.ReadTimeout(""),
            httpx.ReadTimeout(""),
            _registration_public(),
            _registration_public(),
        ]
    )
    client.aclose = AsyncMock()
    monkeypatch.setattr(
        worker_manager, "registration_client", Mock(return_value=client)
    )
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())

    def restarted_manager():
        manager = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
        manager._cfg = config.model_copy(update={"data_dir": str(tmp_path)})
        manager._is_embedded = False
        manager._prepare_clients = Mock()
        manager._clientset = object()
        manager._collector = Mock()
        manager._collector.timed_collect.return_value = SimpleNamespace(
            model_dump=lambda: {
                "hostname": "worker-host",
                "ip": "192.0.2.10",
                "ifname": "eth0",
                "port": 10100,
                "worker_uuid": "",
                "status": WorkerStatus.get_default_status().model_dump(),
            }
        )
        return manager

    manager = restarted_manager()
    for _ in range(2):
        with pytest.raises(httpx.ReadTimeout):
            await manager.register_with_server()
    await restarted_manager().register_with_server()
    await restarted_manager().register_with_server()

    keys = [
        call.kwargs["idempotency_key"] for call in client.create_async.await_args_list
    ]
    assert keys[0]
    assert keys[:3] == [keys[0]] * 3
    assert keys[3] and keys[3] != keys[0]
    assert not (tmp_path / "registration_key").exists()
    assert "Failed to register worker: ReadTimeout" in caplog.text


@pytest.mark.asyncio
async def test_registration_succeeds_when_the_key_cannot_be_removed(
    monkeypatch, caplog, config, tmp_path
):
    client = Mock(spec=worker_manager.WorkerRegistrationClient)
    client.create_async = AsyncMock(return_value=_registration_public())
    client.aclose = AsyncMock()
    monkeypatch.setattr(
        worker_manager, "registration_client", Mock(return_value=client)
    )
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())
    monkeypatch.setattr(
        registration.os, "remove", Mock(side_effect=PermissionError("denied"))
    )
    manager = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
    manager._cfg = config.model_copy(update={"data_dir": str(tmp_path)})
    manager._is_embedded = False
    manager._prepare_clients = Mock()
    manager._clientset = object()
    manager._collector = Mock()
    manager._collector.timed_collect.return_value = SimpleNamespace(
        model_dump=lambda: {
            "hostname": "worker-host",
            "ip": "192.0.2.10",
            "ifname": "eth0",
            "port": 10100,
            "worker_uuid": "",
            "status": WorkerStatus.get_default_status().model_dump(),
        }
    )

    await manager.register_with_server()

    assert registration.read_worker_token(str(tmp_path)) == "worker-token"
    manager._prepare_clients.assert_called_once_with("worker-token")
    assert "Failed to remove the registration key: denied" in caplog.text
