import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from cryptography.fernet import Fernet
from pydantic import BaseModel, ConfigDict, SecretStr, field_validator

from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.config.config import Config
from gpustack.schemas.system_settings import SystemSetting
from gpustack.server.settings import SettingSpec, registered_groups, service, storage
from gpustack.server.settings.observability import LOG_EXPORT, resolve_log_query
from gpustack.server.settings.reader import (
    CachedSettingReader,
    read_effective,
    read_online_typed,
)


class Limit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: int = 10


@pytest.fixture
def limit(monkeypatch):
    spec = SettingSpec(
        key="limit",
        schema=Limit,
        deployment_fields=("port",),
        from_config=lambda cfg: {"count": cfg.port},
    )
    monkeypatch.setitem(registered_groups(), spec.key, spec)
    return spec


def _row(key, revision, **values):
    return SystemSetting(
        key=key,
        format_version=1,
        revision=revision,
        value=values,
        suspended=False,
        encrypted_secrets=None,
    )


@pytest.mark.asyncio
async def test_new_group_supports_request_and_cached_reads(limit):
    cfg = Config.model_construct()
    session = AsyncMock()
    session.get.return_value = _row("limit", 2, count=0, _internal=True)
    snapshot = await read_effective(session, cfg, limit)
    assert snapshot.key == "limit" and snapshot.source == "settings"
    assert snapshot.revision == 2 and snapshot.value == Limit(count=0)
    assert await read_online_typed(session, cfg, "limit") == snapshot

    session.__aenter__.return_value = session
    cache = CachedSettingReader(limit, interval=5, session_factory=lambda: session)
    await cache.refresh(cfg)
    assert cache.revision == snapshot.revision and cache.value == snapshot.value
    session.get.return_value.suspended = True
    await cache.refresh(cfg)
    assert cache.value is None and cache.revision is None
    session.get.return_value = _row("limit", 4, count=7)
    await cache.refresh(cfg)
    assert cache.value == Limit(count=7)
    await cache.refresh(Config.model_construct(port=8080))
    assert cache.value is None and cache.revision is None


@pytest.mark.asyncio
async def test_running_loads_before_entering_and_retires_on_exit(limit):
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.get.return_value = _row("limit", 3, count=42)
    retire = AsyncMock()
    cache = CachedSettingReader(
        limit, interval=60, session_factory=lambda: session, on_stop=retire
    )
    async with cache.running(Config.model_construct()):
        assert cache.value == Limit(count=42)
        await asyncio.sleep(0)
        session.get.assert_awaited_once()
    retire.assert_awaited_once()
    assert cache.value is None


@pytest.mark.asyncio
async def test_schema_validates_once_before_consumption():
    class Prefixed(BaseModel):
        name: str = ""

        @field_validator("name")
        @classmethod
        def prefix(cls, name):
            return f"prefix-{name}"

    spec = SettingSpec("prefixed", Prefixed, (), lambda cfg: {})
    session = AsyncMock()
    session.get.return_value = _row(spec.key, 1, name="name")
    snapshot = await read_effective(session, Config.model_construct(), spec)
    assert snapshot.value.name == "prefix-name"


@pytest.mark.asyncio
async def test_deployment_wins_without_reading_storage(limit):
    session = AsyncMock()
    cfg = Config.model_construct(port=8000)
    snapshot = await read_effective(session, cfg, "limit")
    assert snapshot.source == "deployment" and snapshot.revision == 0
    assert snapshot.value == Limit(count=8000)
    assert await read_online_typed(session, cfg, limit) is None
    session.get.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("suspended", [False, True])
async def test_missing_or_suspended_uses_default(limit, suspended):
    session = AsyncMock()
    row = _row("limit", 8, count=5)
    row.suspended = True
    row.encrypted_secrets = "unreadable"
    session.get.return_value = row if suspended else None
    cfg = Config.model_construct()
    snapshot = await read_effective(session, cfg, limit)
    assert snapshot.source == "default" and snapshot.revision == 0
    assert snapshot.value == Limit()
    assert await read_online_typed(session, cfg, limit) is None


@pytest.mark.asyncio
async def test_unknown_group_rejected_before_read():
    session = AsyncMock()
    with pytest.raises(NotFoundException):
        await read_effective(session, Config.model_construct(), "missing")
    session.get.assert_not_called()


@pytest.mark.asyncio
async def test_secret_and_private_metadata_boundaries(monkeypatch):
    monkeypatch.setattr(storage, "_deployment_key", Fernet.generate_key().decode())
    session = AsyncMock()
    cfg = Config.model_construct()
    endpoint = "https://collector/v1/logs"
    row = _row("log_export", 4, enabled=True, endpoint=endpoint, _bindings={"id": 1})
    row.encrypted_secrets = storage.encrypt_secrets(
        row.key, row.revision, {"authorization": "private-token"}
    )
    session.get.return_value = row
    snapshot = await read_effective(session, cfg, LOG_EXPORT)
    assert snapshot.value.authorization == "private-token"
    assert "_bindings" not in snapshot.value.model_dump()
    assert "private-token" not in repr(snapshot)
    _, raw = await service.read_online(session, cfg, row.key)
    assert raw["_bindings"] == {"id": 1}
    deployment = Config.model_construct(
        log_otlp_endpoint=endpoint, log_otlp_authorization=SecretStr("other-token")
    )
    snapshot = await read_effective(session, deployment, LOG_EXPORT)
    assert snapshot.value.authorization == "other-token"
    assert "other-token" not in repr(snapshot)


@pytest.mark.asyncio
async def test_deployment_query_keeps_trust_and_legacy_url():
    cfg = Config.model_construct(
        log_query_url="https://127.0.0.1", log_query_authorization=SecretStr("token")
    )
    assert await resolve_log_query(AsyncMock(), cfg) is cfg


@pytest.mark.asyncio
async def test_invalid_settings_never_fall_back_or_expose_inputs(limit):
    session = AsyncMock()
    session.get.return_value = _row("limit", 4, count="private-token")
    with pytest.raises(ConflictException) as error:
        await read_effective(session, Config.model_construct(), limit)
    assert "private-token" not in str(error.value)
    with pytest.raises(ConflictException) as error:
        await read_effective(
            session, Config.model_construct(port="private-token"), limit
        )
    assert "private-token" not in str(error.value)


@pytest.mark.asyncio
async def test_cache_retires_before_switch_and_rejects_stale_after_failure(
    limit, caplog
):
    session = AsyncMock()
    session.__aenter__.return_value = session
    cfg = Config.model_construct()
    retired = []

    async def retire():
        retired.append((cache.revision, cache.value))

    warn = Mock()
    change = AsyncMock()
    cache = CachedSettingReader(
        limit,
        interval=5,
        session_factory=lambda: session,
        on_change=change,
        on_stop=retire,
        on_warning=warn,
    )
    session.get.return_value = _row("limit", 3, count=4)
    await cache.refresh(cfg)
    first = cache.value
    await cache.refresh(cfg)
    assert cache.value is first and not retired
    change.assert_awaited_once_with(3, Limit(count=4))
    session.get.return_value = _row("limit", 4, count=8)
    await cache.refresh(cfg)
    assert cache.value == Limit(count=8) and cache.revision == 4
    assert change.await_count == 2
    assert retired == [(None, None)]

    session.get.side_effect = RuntimeError("private-token")
    await cache.refresh(cfg)
    assert cache.value is None and cache.revision is None
    assert cache.latest_revision == 4 and len(retired) == 2
    session.get.side_effect = None
    session.get.return_value = _row("limit", 3, count=4)
    await cache.refresh(cfg)
    assert cache.value is None and cache.latest_revision == 4
    assert change.await_count == 2
    assert warn.call_count == 2
    assert "private-token" not in str(warn.call_args_list) + caplog.text
    session.get.return_value = _row("limit", 4, count=8)
    await cache.refresh(cfg)
    assert cache.value == Limit(count=8)
    session.get.return_value = None
    await cache.refresh(cfg)
    assert cache.value is None and len(retired) == 3


@pytest.mark.asyncio
async def test_activation_failure_does_not_publish_or_expose_inputs(limit):
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.get.return_value = _row("limit", 3, count=5)
    warning = AsyncMock()
    cache = CachedSettingReader(
        limit,
        interval=5,
        session_factory=lambda: session,
        on_change=AsyncMock(side_effect=ValueError("private-token")),
        on_warning=warning,
    )
    await cache.refresh(Config.model_construct())
    assert cache.value is None and cache.revision is None
    assert cache.latest_revision == 3
    warning.assert_awaited_once_with("Cannot apply settings.")


@pytest.mark.asyncio
async def test_cleanup_failure_prevents_reactivation_and_redacts_error(limit):
    cfg = Config.model_construct()
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.get.return_value = _row("limit", 3, count=5)
    cache = CachedSettingReader(
        limit,
        interval=5,
        session_factory=lambda: session,
        on_stop=AsyncMock(side_effect=ValueError("private-token")),
    )
    await cache.refresh(cfg)
    assert cache.value == Limit(count=5)
    session.get.return_value = _row("limit", 4, count=6)
    with pytest.raises(RuntimeError, match="callback failed") as error:
        await cache.refresh(cfg)
    assert "private-token" not in str(error.value)
    await cache.refresh(cfg)
    assert cache.value is None and cache.revision is None


@pytest.mark.asyncio
async def test_cache_disable_and_decryption_failure(monkeypatch):
    cfg = Config.model_construct()
    session = AsyncMock()
    session.__aenter__.return_value = session
    cache = CachedSettingReader(LOG_EXPORT, interval=5, session_factory=lambda: session)
    endpoint = "https://collector/v1/logs"
    session.get.return_value = _row("log_export", 1, enabled=True, endpoint=endpoint)
    await cache.refresh(cfg)
    assert cache.value.endpoint == endpoint
    session.get.return_value = _row("log_export", 2, enabled=False)
    await cache.refresh(cfg)
    assert cache.value is None and cache.revision == cache.latest_revision == 2
    row = _row("log_export", 3, enabled=True, endpoint=endpoint)
    session.get.return_value = row
    await cache.refresh(cfg)
    assert cache.revision == 3
    monkeypatch.setattr(storage, "_deployment_key", None)
    row.encrypted_secrets = "unreadable"
    await cache.refresh(cfg)
    assert cache.value is None and cache.revision is None
    assert cache.latest_revision == 3


@pytest.mark.asyncio
async def test_stop_wakes_poller_and_clears_value(limit):
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.get.return_value = _row("limit", 2, count=4)
    stop = AsyncMock()
    cache = CachedSettingReader(
        limit, interval=60, session_factory=lambda: session, on_stop=stop
    )
    task = asyncio.create_task(cache.run(Config.model_construct()))
    await asyncio.sleep(0)
    assert cache.value == Limit(count=4)
    await cache.stop()
    await asyncio.wait_for(task, timeout=1)
    await cache.stop()
    assert cache.value is None and cache.revision is None
    stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_stop_interrupts_pending_read_without_publishing(limit):
    reading = asyncio.Event()

    async def blocked_read(*args, **kwargs):
        reading.set()
        await asyncio.Event().wait()

    session = AsyncMock()
    session.__aenter__.return_value = session
    session.get.side_effect = blocked_read
    warn = Mock()
    cache = CachedSettingReader(
        limit, interval=60, session_factory=lambda: session, on_warning=warn
    )
    async with asyncio.timeout(1):
        task = asyncio.create_task(cache.run(Config.model_construct()))
        await reading.wait()
        await cache.stop()
        await task
    assert cache.value is None and cache.revision is None
    session.__aexit__.assert_awaited_once()
    warn.assert_not_called()
