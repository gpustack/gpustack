from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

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
    monkeypatch, caplog, tmp_path, worker_version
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
    manager._cfg.data_dir = str(tmp_path)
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
async def test_register_reuses_idempotency_key_across_timeout_retries_and_logs_type(
    monkeypatch, caplog, config, tmp_path
):
    """Retries after a registration timeout send the same idempotency key, log
    the exception class name when str(e) is empty, and reset the key after
    success."""
    import httpx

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
            "worker_uuid": "",
            "status": WorkerStatus.get_default_status().model_dump(),
        }
    )
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())
    monkeypatch.setattr(manager, "_prepare_clients", Mock())
    manager._clientset = object()

    seen_keys = []
    attempts = {"n": 0}

    async def create_async(_payload, idempotency_key=None):
        seen_keys.append(idempotency_key)
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ReadTimeout("")
        return _registration_public()

    registration_client = Mock(spec=worker_manager.WorkerRegistrationClient)
    registration_client.create_async = AsyncMock(side_effect=create_async)
    registration_client.aclose = AsyncMock()
    monkeypatch.setattr(
        worker_manager, "registration_client", Mock(return_value=registration_client)
    )

    with pytest.raises(httpx.ReadTimeout):
        await manager.register_with_server()
    assert "Failed to register worker: ReadTimeout" in caplog.text

    await manager.register_with_server()
    await manager.register_with_server()

    assert len(seen_keys) == 3
    assert seen_keys[0] is not None
    assert seen_keys[0] == seen_keys[1]
    assert seen_keys[2] != seen_keys[1]


@pytest.mark.asyncio
async def test_register_retains_idempotency_key_when_local_token_write_fails(
    monkeypatch, config, tmp_path
):
    """If local post-registration persistence (e.g. write_worker_token) fails
    after the server already committed, the retry reuses the same idempotency
    key so the server replays the committed worker."""
    manager = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
    manager._cfg = config.model_copy(
        update={"data_dir": str(tmp_path), "worker_name": None}
    )
    manager._is_embedded = False
    manager._collector = Mock()
    manager._collector.timed_collect.return_value = SimpleNamespace(
        model_dump=lambda: {
            "hostname": "worker-host",
            "ip": "127.0.0.1",
            "ifname": "eth0",
            "port": 10100,
            "worker_uuid": "",
            "status": WorkerStatus.get_default_status().model_dump(),
        }
    )
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())
    monkeypatch.setattr(manager, "_prepare_clients", Mock())
    manager._clientset = object()

    seen_keys = []
    seen_names = []

    async def create_async(payload, idempotency_key=None):
        seen_keys.append(idempotency_key)
        seen_names.append(payload.name)
        return _registration_public()

    registration_client = Mock(spec=worker_manager.WorkerRegistrationClient)
    registration_client.create_async = AsyncMock(side_effect=create_async)
    registration_client.aclose = AsyncMock()
    monkeypatch.setattr(
        worker_manager, "registration_client", Mock(return_value=registration_client)
    )

    write_calls = {"n": 0}
    real_write = worker_manager.write_worker_token

    def flaky_write(data_dir, token):
        write_calls["n"] += 1
        if write_calls["n"] == 1:
            raise OSError("disk temporarily unavailable")
        return real_write(data_dir, token)

    monkeypatch.setattr(worker_manager, "write_worker_token", flaky_write)

    with pytest.raises(OSError):
        await manager.register_with_server()

    await manager.register_with_server()
    await manager.register_with_server()

    assert len(seen_keys) == 3
    assert seen_keys[0] == seen_keys[1]
    assert seen_keys[2] != seen_keys[1]
    assert seen_names == ["", "", "worker-1"]
