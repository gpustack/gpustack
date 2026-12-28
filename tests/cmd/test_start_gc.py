import gc
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpustack.cmd import start


@pytest.fixture
def thresholds():
    original = gc.get_threshold()
    try:
        gc.set_threshold(913, 17, 23)
        yield gc.get_threshold()
    finally:
        gc.set_threshold(*original)


@pytest.mark.parametrize("fail", [False, True])
def test_server_only_tunes_generation_two(monkeypatch, thresholds, fail):
    enabled = gc.isenabled()
    monkeypatch.setattr(start.envs, "SERVER_GC_THRESHOLD2", "500")
    monkeypatch.setattr(start.multiprocessing, "Process", Mock())
    monkeypatch.setattr(start, "Server", Mock())

    def run(_):
        assert gc.get_threshold() == (*thresholds[:2], 500)
        assert gc.isenabled() == enabled
        if fail:
            raise RuntimeError("startup failed")

    monkeypatch.setattr(start, "run_asyncio", run)
    cfg = SimpleNamespace(disable_metrics=True)
    if fail:
        with pytest.raises(RuntimeError, match="startup failed"):
            start.run_server(cfg)
    else:
        start.run_server(cfg)
    assert gc.get_threshold() == thresholds


@pytest.mark.parametrize("value", [None, "", "invalid", "0", "-2", str(2**64)])
def test_keep_existing_thresholds(monkeypatch, thresholds, value):
    warning = Mock()
    monkeypatch.setattr(start.envs, "SERVER_GC_THRESHOLD2", value)
    monkeypatch.setattr(start.logger, "warning", warning)
    with start.server_gc_threshold():
        assert gc.get_threshold() == thresholds
    assert gc.get_threshold() == thresholds
    assert warning.call_count == int(value is not None)


def test_worker_keeps_interpreter_thresholds(monkeypatch, thresholds):
    monkeypatch.setattr(start.envs, "SERVER_GC_THRESHOLD2", "500")
    monkeypatch.setattr(start, "set_global_config", Mock())
    monkeypatch.setattr(start, "start_tracemalloc_if_enabled", Mock())

    def check_thresholds():
        assert gc.get_threshold() == thresholds

    worker = Mock()
    worker.start.side_effect = check_thresholds
    monkeypatch.setattr(start, "Worker", Mock(return_value=worker))
    start.run_worker(SimpleNamespace(server_url="http://server"))
    worker.start.assert_called_once_with()
    assert gc.get_threshold() == thresholds
