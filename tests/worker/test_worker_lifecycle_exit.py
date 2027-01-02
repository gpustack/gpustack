import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.worker import worker as worker_module


def _stub_worker_start_prereqs(monkeypatch):
    monkeypatch.setattr(worker_module, 'setup_logging', MagicMock())
    monkeypatch.setattr(worker_module, 'check_glibc_version', MagicMock())
    monkeypatch.setattr(worker_module, 'init_async_k8s_config', MagicMock())
    monkeypatch.setattr(
        worker_module,
        'ToolsManager',
        MagicMock(return_value=SimpleNamespace(prepare_tools=MagicMock())),
    )
    monkeypatch.setattr(worker_module.catalog, 'prepare_chat_templates', MagicMock())


def _bare_worker():
    w = worker_module.Worker.__new__(worker_module.Worker)
    w._is_embedded = False
    w._config = SimpleNamespace(
        debug=False,
        tools_download_base_url=None,
        pipx_path=None,
        data_dir='/tmp/gpustack-test',
        bin_dir='/tmp/gpustack-test/bin',
        reload_worker_config=MagicMock(),
    )
    w._default_config = None
    return w


def test_worker_start_exits_nonzero_on_unhandled_error(monkeypatch):
    """Fatal startup or runtime exceptions must exit non-zero so supervisors and
    Server._monitor_sub_processes detect the worker failure."""
    _stub_worker_start_prereqs(monkeypatch)
    w = _bare_worker()

    async def failing_start_async():
        raise RuntimeError('registration failed')

    w.start_async = failing_start_async

    with pytest.raises(SystemExit) as exc_info:
        w.start()

    assert exc_info.value.code == 1


@pytest.mark.parametrize('exc_cls', [KeyboardInterrupt, asyncio.CancelledError])
def test_worker_start_exits_cleanly_on_interrupt_or_cancel(monkeypatch, exc_cls):
    """Graceful cancellation and keyboard interrupts return cleanly without error exit."""
    _stub_worker_start_prereqs(monkeypatch)
    w = _bare_worker()

    def fake_run_asyncio(coro):
        coro.close()
        raise exc_cls()

    monkeypatch.setattr(worker_module, 'run_asyncio', fake_run_asyncio)

    w.start()


@pytest.mark.asyncio
async def test_worker_start_async_installs_graceful_exit_signal_handler(monkeypatch):
    """Worker installs add_signal_handlers_in_loop with graceful_exit=True and a
    shutdown hook that stops the local OTLP trace proxy off the event loop."""
    w = _bare_worker()
    w._worker_manager = SimpleNamespace(
        check_server_version=AsyncMock(side_effect=asyncio.CancelledError)
    )
    stopped = []
    w._stop_trace_proxy = lambda: stopped.append(True)

    captured = {}

    def spy_add_signal_handlers(
        on_shutdown=None, *, graceful_exit=False, gather_timeout=5.0
    ):
        captured['on_shutdown'] = on_shutdown
        captured['graceful_exit'] = graceful_exit

    monkeypatch.setattr(
        worker_module, 'add_signal_handlers_in_loop', spy_add_signal_handlers
    )

    with pytest.raises(asyncio.CancelledError):
        await w.start_async()

    assert captured.get('graceful_exit') is True
    assert callable(captured.get('on_shutdown'))
    await captured['on_shutdown']()
    assert stopped == [True]
