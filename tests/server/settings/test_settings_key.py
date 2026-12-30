import os
from unittest.mock import MagicMock

from cryptography.fernet import Fernet
import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.config.config import Config
from gpustack.server.settings import storage


@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "_deployment_key", None)
    monkeypatch.setattr(storage, "is_docker_env", lambda: True)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config.model_construct(data_dir=str(tmp_path), jwt_secret_key="unrelated")
    session = MagicMock(spec=AsyncSession)
    session.exec.return_value = MagicMock()
    session.exec.return_value.first.return_value = None
    return cfg, session, tmp_path / "system_settings_key"


@pytest.mark.asyncio
async def test_local_key_persists_across_restart(local, caplog):
    cfg, session, path = local
    await storage.initialize_settings_key(session, cfg)
    key = path.read_text().strip()
    assert key != cfg.jwt_secret_key
    assert key not in cfg.model_dump_json() and key not in caplog.text
    assert key not in os.environ.values()
    assert path.stat().st_mode & 0o777 == 0o600
    token = storage.encrypt_secrets("log_export", 1, {"authorization": "private"})
    storage._deployment_key = None
    await storage.initialize_settings_key(session, cfg)
    assert storage.decrypt_secrets("log_export", 1, token) == {
        "authorization": "private"
    }
    assert path.read_text().strip() == key
    session.exec.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["external", "kubernetes", "worker", "native"])
async def test_only_local_docker_server_uses_key_file(local, monkeypatch, mode):
    cfg, session, path = local
    if mode == "kubernetes":
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "kubernetes")
    elif mode == "external":
        cfg.database_url = "postgresql://db/gpustack"
    elif mode == "worker":
        cfg.server_url = "https://server.test"
    else:
        monkeypatch.setattr(storage, "is_docker_env", lambda: False)
    await storage.initialize_settings_key(session, cfg)
    assert not path.exists()
    path.write_bytes(Fernet.generate_key())
    path.chmod(0o600)
    await storage.initialize_settings_key(session, cfg)
    assert not storage.key_ready()
    session.exec.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", ["", "invalid-secret", "valid"])
async def test_explicit_key_never_falls_back_to_local_file(
    local, monkeypatch, caplog, explicit
):
    cfg, session, path = local
    local_key = Fernet.generate_key().decode()
    path.write_text(local_key)
    path.chmod(0o600)
    key = Fernet.generate_key().decode() if explicit == "valid" else explicit
    monkeypatch.setenv("GPUSTACK_SYSTEM_SETTINGS_KEY", key)
    storage.load_deployment_key()
    await storage.initialize_settings_key(session, cfg)
    assert storage.key_ready() is (explicit == "valid")
    assert storage._deployment_key == key
    assert path.read_text() == local_key and local_key not in caplog.text
    if key:
        assert key not in caplog.text
    if explicit != "valid":
        assert "GPUSTACK_SYSTEM_SETTINGS_KEY" in caplog.text
    session.exec.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["damaged", "exposed", "symlink", "empty", "trailing"])
async def test_unsafe_or_invalid_key_never_replaced(local, caplog, mode):
    cfg, session, path = local
    key = Fernet.generate_key()
    content = {
        "damaged": b"private-invalid-key",
        "empty": b"",
        "trailing": key + b"!",
    }.get(mode, key)
    target = path.with_name("other") if mode == "symlink" else path
    target.write_bytes(content)
    target.chmod(0o644 if mode == "exposed" else 0o600)
    if mode == "symlink":
        path.symlink_to(target)
    await storage.initialize_settings_key(session, cfg)
    assert not storage.key_ready()
    assert path.read_bytes() == content
    assert key.decode() not in caplog.text and "private-invalid-key" not in caplog.text
    session.exec.assert_not_called()


@pytest.mark.asyncio
async def test_no_regeneration_if_any_group_has_ciphertext(local):
    cfg, session, path = local
    session.exec.return_value.first.return_value = "authentication"
    await storage.initialize_settings_key(session, cfg)
    assert not storage.key_ready()
    assert not path.exists()
    query = str(session.exec.call_args.args[0])
    assert "encrypted_secrets IS NOT NULL" in query and "suspended" not in query
    session.commit.assert_not_called()


@pytest.mark.asyncio
async def test_failed_history_check_never_creates_a_key(local):
    cfg, session, path = local
    session.exec.side_effect = SQLAlchemyError()
    with pytest.raises(SQLAlchemyError):
        await storage.initialize_settings_key(session, cfg)
    assert not path.exists() and not storage.key_ready()


@pytest.mark.asyncio
async def test_concurrent_creator_wins_without_overwriting(local, monkeypatch):
    cfg, session, path = local
    winner = Fernet.generate_key().decode()
    link = os.link

    def publish(source, target):
        path.write_text(winner)
        path.chmod(0o600)
        link(source, target)

    monkeypatch.setattr(storage.os, "link", publish)
    await storage.initialize_settings_key(session, cfg)
    assert path.read_text() == storage._deployment_key == winner
    assert list(path.parent.iterdir()) == [path]
