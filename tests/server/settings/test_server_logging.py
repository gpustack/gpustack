import argparse
import asyncio
import logging
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from gpustack.cmd.start import set_common_options, start_cmd_options
from gpustack.config.config import Config
from gpustack.logging import TRACE_LEVEL
from gpustack.schemas.system_settings import SystemSetting
from gpustack.server import db
from gpustack.server.settings import server_logging as runtime
from gpustack.server.settings.reader import read_effective
from gpustack.server.settings.server_logging import (
    SERVER_LOGGING,
    active_log_level,
    server_logging,
)


def _row(level, revision=1, suspended=False):
    return SystemSetting(
        key="server_logging",
        format_version=1,
        revision=revision,
        value={"log_level": level},
        suspended=suspended,
    )


@pytest.fixture
def session(monkeypatch):
    session = AsyncMock()
    session.__aenter__.return_value = session
    monkeypatch.setattr(db, "engine", object())
    monkeypatch.setattr(db, "async_session", lambda: session)
    return session


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args, env, source, level",
    [
        ([], None, "default", "INFO"),
        (["--debug"], None, "deployment", "DEBUG"),
        ([], "true", "deployment", "DEBUG"),
        ([], "false", "deployment", "INFO"),
    ],
)
async def test_debug_source_is_explicit(
    monkeypatch, session, args, env, source, level, caplog
):
    caplog.set_level(logging.INFO)
    if env is None:
        monkeypatch.delenv("GPUSTACK_DEBUG", raising=False)
    else:
        monkeypatch.setenv("GPUSTACK_DEBUG", env)
    parser = argparse.ArgumentParser()
    start_cmd_options(parser)
    options = {}
    set_common_options(parser.parse_args(args), options)
    cfg = Config.model_construct(**options)
    session.get.return_value = None
    snapshot = await read_effective(session, cfg, SERVER_LOGGING)
    assert snapshot.source == source
    assert snapshot.value.model_dump() == {"log_level": level}
    if source == "deployment":
        session.get.return_value = _row("TRACE")
        async with server_logging(cfg):
            assert active_log_level(cfg) is None
        session.get.assert_not_awaited()


@pytest.mark.parametrize(
    "values",
    [
        {"log_level": "NOTSET"},
        {"log_level": "warn"},
        {"log_level": 10},
        {"debug": True},
        {"enabled": False},
    ],
)
def test_schema_only_accepts_named_levels(values):
    with pytest.raises(ValidationError):
        SERVER_LOGGING.schema.model_validate(values)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "level, numeric",
    [
        ("TRACE", TRACE_LEVEL),
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARNING", logging.WARNING),
        ("ERROR", logging.ERROR),
        ("CRITICAL", logging.CRITICAL),
    ],
)
async def test_saved_level_is_restored_for_each_server_lifespan(
    session, level, numeric
):
    cfg = Config.model_construct()
    session.get.return_value = _row(level)
    root = logging.getLogger()
    previous = root.level, root.handlers[:]
    application = logging.getLogger("gpustack")
    original = application.level
    for _ in range(2):
        async with server_logging(cfg):
            assert active_log_level(cfg) == level
            assert active_log_level(cfg.model_copy()) is None
            assert cfg.debug is False
            assert (
                logging.getLogger("gpustack.server.app").getEffectiveLevel() == numeric
            )
            assert (root.level, root.handlers) == previous
        assert active_log_level(cfg) is None
        assert application.level == original


@pytest.mark.asyncio
async def test_no_database_keeps_process_logging(monkeypatch):
    monkeypatch.setattr(db, "engine", None)
    factory = Mock()
    monkeypatch.setattr(db, "async_session", factory)
    cfg = Config.model_construct()
    original = logging.getLogger("gpustack").level
    async with server_logging(cfg):
        assert active_log_level(cfg) is None
        assert logging.getLogger("gpustack").level == original
    factory.assert_not_called()


@pytest.mark.asyncio
async def test_refresh_and_recovery_do_not_publish_invalid_or_suspended_rows(
    session, monkeypatch, caplog
):
    cfg = Config.model_construct()
    application = logging.getLogger("gpustack")
    original = application.level
    session.get.return_value = None
    monkeypatch.setattr(runtime, "_REFRESH_SECONDS", 0.01)

    async def wait_for_level(level):
        async with asyncio.timeout(1):
            while active_log_level(cfg) != level:
                await asyncio.sleep(0.001)

    async with server_logging(cfg):
        assert active_log_level(cfg) is None
        assert application.level == original
        session.get.return_value = _row("TRACE")
        await wait_for_level("TRACE")
        session.get.return_value = _row("ERROR", 2)
        await wait_for_level("ERROR")
        session.get.side_effect = RuntimeError("private-credential")
        await wait_for_level(None)
        assert application.level == original
        session.get.side_effect = None
        await wait_for_level("ERROR")
        session.get.return_value = _row("DEBUG", 3, suspended=True)
        await wait_for_level(None)
        assert application.level == original
        session.get.return_value = _row("DEBUG", 4)
        await wait_for_level("DEBUG")
        session.get.return_value = _row("private-credential", 5)
        await wait_for_level(None)
        assert application.level == original
        assert "Cannot load settings." in caplog.text
        assert "private-credential" not in caplog.text


@pytest.mark.asyncio
async def test_cancellation_during_refresh_joins_reader_and_restores_level(
    session, monkeypatch
):
    cfg = Config.model_construct()
    original = logging.getLogger("gpustack").level
    reading = asyncio.Event()
    monkeypatch.setattr(runtime, "_REFRESH_SECONDS", 0.05)

    async def block(*args, **kwargs):
        reading.set()
        await asyncio.Event().wait()

    async def lifespan():
        session.get.return_value = _row("TRACE")
        async with server_logging(cfg):
            session.get.side_effect = block
            await asyncio.Event().wait()

    async with asyncio.timeout(1):
        task = asyncio.create_task(lifespan())
        await reading.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert session.__aexit__.await_count == 2
    assert active_log_level(cfg) is None
    assert logging.getLogger("gpustack").level == original
