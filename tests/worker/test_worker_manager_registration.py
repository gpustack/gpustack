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


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_step", ["prepare_clients", "write_token"])
async def test_interrupted_registration_never_breaks_migrate_worker_name(
    monkeypatch, config, tmp_path, fail_step
):
    """If local post-registration persistence fails at _prepare_clients or
    write_worker_token for an auto-named worker, worker_token is never left on
    disk without worker_name, so migrate_worker_name() succeeds on restart and
    the retry recovers cleanly."""
    from gpustack.worker.worker import migrate_worker_name

    cfg = config.model_copy(update={"data_dir": str(tmp_path), "worker_name": None})

    def _new_manager(create_side_effect):
        mgr = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
        mgr._cfg = cfg
        mgr._is_embedded = False
        mgr._collector = Mock()
        mgr._collector.timed_collect.return_value = SimpleNamespace(
            model_dump=lambda: {
                "hostname": "worker-host",
                "ip": "127.0.0.1",
                "ifname": "eth0",
                "port": 10100,
                "worker_uuid": "",
                "status": WorkerStatus.get_default_status().model_dump(),
            }
        )
        reg_client = Mock(spec=worker_manager.WorkerRegistrationClient)
        reg_client.create_async = AsyncMock(side_effect=create_side_effect)
        reg_client.aclose = AsyncMock()
        monkeypatch.setattr(
            worker_manager, "registration_client", Mock(return_value=reg_client)
        )
        mgr._clientset = object()
        return mgr

    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())
    seen = []

    async def create_async(payload, idempotency_key=None):
        seen.append((idempotency_key, payload.name))
        return _registration_public()

    mgr1 = _new_manager(create_async)
    if fail_step == "prepare_clients":
        monkeypatch.setattr(
            mgr1, "_prepare_clients", Mock(side_effect=RuntimeError("client init fail"))
        )
    else:
        monkeypatch.setattr(mgr1, "_prepare_clients", Mock())
        monkeypatch.setattr(
            worker_manager,
            "write_worker_token",
            Mock(side_effect=OSError("disk full")),
        )

    with pytest.raises((RuntimeError, OSError)):
        await mgr1.register_with_server()

    # Restart must pass migrate_worker_name() without RuntimeError.
    migrate_worker_name(cfg)

    # New WorkerManager instance after restart recovers with identical key/name.
    monkeypatch.undo()
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())
    mgr2 = _new_manager(create_async)
    monkeypatch.setattr(mgr2, "_prepare_clients", Mock())

    await mgr2.register_with_server()

    assert len(seen) == 2
    assert seen[0] == seen[1] == (seen[0][0], "")
    assert worker_manager.read_worker_token(str(tmp_path)) == "worker-token"
    assert not (tmp_path / worker_manager._PENDING_REGISTRATION_FILENAME).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured_name,expected_initial_name",
    [(None, ""), ("explicit-worker", "explicit-worker")],
    ids=["auto-name", "explicit-name"],
)
async def test_pending_idempotency_key_survives_worker_restart(
    monkeypatch, config, tmp_path, configured_name, expected_initial_name
):
    """A pending registration idempotency key is persisted to data_dir before
    the request so a worker restart after a registration timeout reuses the
    exact same key and name, then deletes the file once local persistence
    completes."""
    import httpx

    cfg = config.model_copy(
        update={"data_dir": str(tmp_path), "worker_name": configured_name}
    )
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())

    seen = []
    attempts = {"n": 0}

    async def create_async(payload, idempotency_key=None):
        attempts["n"] += 1
        seen.append((idempotency_key, payload.name))
        if attempts["n"] == 1:
            raise httpx.ReadTimeout("")
        reg = _registration_public()
        if configured_name:
            reg.name = configured_name
        return reg

    def _make_manager():
        mgr = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
        mgr._cfg = cfg
        mgr._is_embedded = False
        mgr._collector = Mock()
        mgr._collector.timed_collect.return_value = SimpleNamespace(
            model_dump=lambda: {
                "hostname": "worker-host",
                "ip": "127.0.0.1",
                "ifname": "eth0",
                "port": 10100,
                "worker_uuid": "",
                "status": WorkerStatus.get_default_status().model_dump(),
            }
        )
        mgr._clientset = object()
        monkeypatch.setattr(mgr, "_prepare_clients", Mock())
        reg_client = Mock(spec=worker_manager.WorkerRegistrationClient)
        reg_client.create_async = AsyncMock(side_effect=create_async)
        reg_client.aclose = AsyncMock()
        monkeypatch.setattr(
            worker_manager, "registration_client", Mock(return_value=reg_client)
        )
        return mgr

    # Process 1 times out during initial registration and exits.
    with pytest.raises(httpx.ReadTimeout):
        await _make_manager().register_with_server()
    assert (tmp_path / worker_manager._PENDING_REGISTRATION_FILENAME).exists()

    # Process 2 starts fresh from the same data_dir and replays the same key.
    await _make_manager().register_with_server()
    assert not (tmp_path / worker_manager._PENDING_REGISTRATION_FILENAME).exists()

    # Process 3 re-registers after full local persistence with a new key.
    await _make_manager().register_with_server()

    assert len(seen) == 3
    assert seen[0] == seen[1] == (seen[0][0], expected_initial_name)
    assert seen[2][0] != seen[1][0]
    assert seen[2][1] == (configured_name or "worker-1")


@pytest.mark.asyncio
async def test_reregistration_with_existing_token_persists_pending_key_across_restart(
    monkeypatch, config, tmp_path
):
    """Even when worker_token already exists on disk (e.g. the server deleted
    the worker while local data_dir was preserved), a registration timeout
    persists the pending idempotency key so a restart replays the same key."""
    import httpx

    cfg = config.model_copy(update={"data_dir": str(tmp_path), "worker_name": None})
    worker_manager.set_worker_name(str(tmp_path), "worker-1")
    worker_manager.set_legacy_uuid(str(tmp_path), "old-uuid")
    worker_manager.write_worker_token(str(tmp_path), "old-token")
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())

    seen = []
    attempts = {"n": 0}

    async def create_async(payload, idempotency_key=None):
        attempts["n"] += 1
        seen.append((idempotency_key, payload.name))
        if attempts["n"] == 1:
            raise httpx.ReadTimeout("")
        reg = _registration_public()
        reg.worker_uuid = "new-uuid"
        reg.token = "new-token"
        return reg

    def _make_manager():
        mgr = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
        mgr._cfg = cfg
        mgr._is_embedded = False
        mgr._collector = Mock()
        mgr._collector.timed_collect.return_value = SimpleNamespace(
            model_dump=lambda: {
                "hostname": "worker-host",
                "ip": "127.0.0.1",
                "ifname": "eth0",
                "port": 10100,
                "worker_uuid": "old-uuid",
                "status": WorkerStatus.get_default_status().model_dump(),
            }
        )
        mgr._clientset = object()
        monkeypatch.setattr(mgr, "_prepare_clients", Mock())
        reg_client = Mock(spec=worker_manager.WorkerRegistrationClient)
        reg_client.create_async = AsyncMock(side_effect=create_async)
        reg_client.aclose = AsyncMock()
        monkeypatch.setattr(
            worker_manager, "registration_client", Mock(return_value=reg_client)
        )
        return mgr

    with pytest.raises(httpx.ReadTimeout):
        await _make_manager().register_with_server()
    assert (tmp_path / worker_manager._PENDING_REGISTRATION_FILENAME).exists()

    await _make_manager().register_with_server()

    assert len(seen) == 2
    assert seen[0] == seen[1] == (seen[0][0], "worker-1")
    assert not (tmp_path / worker_manager._PENDING_REGISTRATION_FILENAME).exists()


@pytest.mark.asyncio
async def test_pending_key_persistence_failure_aborts_before_sending_request(
    monkeypatch, config, tmp_path
):
    """If persisting the pending idempotency key fails with OSError, the worker
    aborts before sending POST /v2/workers and does not cache the unsaved key
    in memory."""
    cfg = config.model_copy(update={"data_dir": str(tmp_path), "worker_name": None})
    mgr = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
    mgr._cfg = cfg
    mgr._is_embedded = False
    mgr._collector = Mock()
    mgr._collector.timed_collect.return_value = SimpleNamespace(
        model_dump=lambda: {
            "hostname": "worker-host",
            "ip": "127.0.0.1",
            "ifname": "eth0",
            "port": 10100,
            "worker_uuid": "",
            "status": WorkerStatus.get_default_status().model_dump(),
        }
    )
    mgr._clientset = object()
    monkeypatch.setattr(mgr, "_prepare_clients", Mock())
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())

    reg_client = Mock(spec=worker_manager.WorkerRegistrationClient)
    reg_client.create_async = AsyncMock(return_value=_registration_public())
    reg_client.aclose = AsyncMock()
    monkeypatch.setattr(
        worker_manager, "registration_client", Mock(return_value=reg_client)
    )

    real_replace = worker_manager.os.replace
    fail_replace = {"fail": True}

    def flaky_replace(src, dst):
        if fail_replace["fail"]:
            raise OSError("read-only filesystem")
        return real_replace(src, dst)

    monkeypatch.setattr(worker_manager.os, "replace", flaky_replace)

    with pytest.raises(OSError):
        await mgr.register_with_server()

    reg_client.create_async.assert_not_awaited()
    assert getattr(mgr, "_registration_idempotency_key", None) is None
    assert not (tmp_path / worker_manager._PENDING_REGISTRATION_FILENAME).exists()

    # Once disk recovers, the next attempt persists and registers cleanly.
    fail_replace["fail"] = False
    await mgr.register_with_server()
    reg_client.create_async.assert_awaited_once()
    assert not (tmp_path / worker_manager._PENDING_REGISTRATION_FILENAME).exists()


@pytest.mark.asyncio
async def test_removing_explicit_worker_name_discards_stale_pending_registration(
    monkeypatch, config, tmp_path
):
    """If an explicit --worker-name fails registration and the user removes
    --worker-name before restarting, the worker discards the stale pending
    state instead of continuing to send the old explicit name."""
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())
    seen = []

    def _make_manager(configured_name, side_effect):
        mgr = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
        mgr._cfg = config.model_copy(
            update={"data_dir": str(tmp_path), "worker_name": configured_name}
        )
        mgr._is_embedded = False
        mgr._collector = Mock()
        mgr._collector.timed_collect.return_value = SimpleNamespace(
            model_dump=lambda: {
                "hostname": "worker-host",
                "ip": "127.0.0.1",
                "ifname": "eth0",
                "port": 10100,
                "worker_uuid": "",
                "status": WorkerStatus.get_default_status().model_dump(),
            }
        )
        mgr._clientset = object()
        monkeypatch.setattr(mgr, "_prepare_clients", Mock())
        reg_client = Mock(spec=worker_manager.WorkerRegistrationClient)
        reg_client.create_async = AsyncMock(side_effect=side_effect)
        reg_client.aclose = AsyncMock()
        monkeypatch.setattr(
            worker_manager, "registration_client", Mock(return_value=reg_client)
        )
        return mgr

    async def fail_taken(payload, idempotency_key=None):
        seen.append((idempotency_key, payload.name))
        raise RuntimeError("409 Worker with name 'taken' already exists.")

    async def succeed_auto(payload, idempotency_key=None):
        seen.append((idempotency_key, payload.name))
        return _registration_public()

    with pytest.raises(RuntimeError):
        await _make_manager("taken", fail_taken).register_with_server()

    await _make_manager(None, succeed_auto).register_with_server()

    assert len(seen) == 2
    assert seen[0][1] == "taken"
    assert seen[1][1] == ""
    assert seen[1][0] != seen[0][0]
