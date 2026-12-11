"""Instance lifecycle work must not run on the worker's event loop.

Starting and stopping an instance is synchronous and slow (container runtime
calls, and a blocking HTTP GET when the inference-backend cache misses). The
awatch callback used to run it inline, on the same loop that serves the worker
API and the WebSocket tunnel to the server -- whose keepalive gives up after
20s. A slow start there drops the tunnel, the server marks the worker
UNREACHABLE, and every model on it loses its gateway route.

So the callback only enqueues, and one consumer thread runs the work.
"""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gpustack.schemas.models import ModelInstanceStateEnum, SourceEnum
from gpustack.server.bus import Event, EventType
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model_instance


def _build_serve_manager(worker_id: int = 1):
    clientset = MagicMock()
    clientset.model_instances.list.return_value = SimpleNamespace(items=[])
    cfg = SimpleNamespace(log_dir="/tmp")
    manager = ServeManager(lambda: worker_id, lambda: clientset, cfg)
    manager._inference_backend_manager = MagicMock()
    return manager, clientset


def _instance(id: int = 1):
    mi = new_model_instance(
        id, f"qwen3-0.6b-{id}", 1, worker_id=1, state=ModelInstanceStateEnum.SCHEDULED
    )
    mi.source = SourceEnum.HUGGING_FACE
    mi.huggingface_repo_id = "Qwen/Qwen3-0.6B"
    return mi


def _drain(manager: ServeManager, timeout: float = 5.0):
    """Wait for the consumer thread to finish everything queued so far."""
    deadline = time.time() + timeout
    while not manager._lifecycle_queue.empty():
        if time.time() > deadline:
            pytest.fail("lifecycle queue did not drain")
        time.sleep(0.01)
    manager._lifecycle_queue.join()


def test_enqueue_returns_before_the_handler_runs():
    """The callback returns while the work is still blocked -- that is the whole
    point, since it runs on the event loop the tunnel keepalive shares."""
    manager, _ = _build_serve_manager()
    entered = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    def slow_handler(event):
        entered.set()
        release.wait(5)
        completed.set()

    with patch.object(manager, "_handle_model_instance_event", slow_handler):
        manager._enqueue_model_instance_event(
            Event(type=EventType.UPDATED, data=_instance())
        )
        # Handled inline, this would already be set and the loop would have
        # been blocked for the whole duration of the handler.
        assert not completed.is_set()
        assert entered.wait(5)
        release.set()
        _drain(manager)

    assert completed.is_set()


def test_the_handler_actually_runs_off_the_queue():
    manager, _ = _build_serve_manager()
    handled = []

    with patch.object(
        manager, "_handle_model_instance_event", lambda event: handled.append(event)
    ):
        event = Event(type=EventType.UPDATED, data=_instance())
        manager._enqueue_model_instance_event(event)
        _drain(manager)

    assert handled == [event]


def test_jobs_stay_serialized_and_in_order():
    """Inline execution serialized these operations; a pool would let two
    starts for one instance interleave over the shared port/backoff maps."""
    manager, _ = _build_serve_manager()
    order = []
    overlapped = threading.Event()
    running = threading.Lock()

    def handler(event):
        if not running.acquire(blocking=False):
            overlapped.set()
            return
        try:
            order.append(event.data.id)
            time.sleep(0.01)
        finally:
            running.release()

    with patch.object(manager, "_handle_model_instance_event", handler):
        for id in range(1, 6):
            manager._enqueue_model_instance_event(
                Event(type=EventType.UPDATED, data=_instance(id))
            )
        _drain(manager)

    assert order == [1, 2, 3, 4, 5]
    assert not overlapped.is_set()


def test_a_failing_job_does_not_kill_the_consumer():
    """Nothing restarts the thread, so one bad job must not strand every later
    start and stop."""
    manager, _ = _build_serve_manager()
    handled = []

    def handler(event):
        if event.data.id == 1:
            raise RuntimeError("boom")
        handled.append(event.data.id)

    with (
        patch("gpustack.worker.serve_manager.logger"),
        patch.object(manager, "_handle_model_instance_event", handler),
    ):
        manager._enqueue_model_instance_event(
            Event(type=EventType.UPDATED, data=_instance(1))
        )
        manager._enqueue_model_instance_event(
            Event(type=EventType.UPDATED, data=_instance(2))
        )
        _drain(manager)

    assert handled == [2]
    assert manager._lifecycle_thread.is_alive()


async def _one_watch_tick(manager: ServeManager, submit: MagicMock):
    """Run a single iteration of ``watch_model_instances`` and stop."""
    with patch.object(manager, "_submit_lifecycle_job", submit):
        task = asyncio.create_task(manager.watch_model_instances())
        # Enough to reach the loop body and park on its 10s sleep.
        await asyncio.sleep(0.01)
        task.cancel()
        await task


@pytest.mark.asyncio
async def test_watch_model_instances_offloads_the_restart_pass():
    """The restart loop used to call the (blocking) restart inline on the event
    loop; it now goes through the same queue as the watch events."""
    manager, _ = _build_serve_manager()
    submit = MagicMock()

    await _one_watch_tick(manager, submit)

    submit.assert_called_once()
    assert submit.call_args.args[1] == manager._restart_error_model_instances


@pytest.mark.asyncio
async def test_error_restart_pass_is_not_queued_twice_while_one_is_pending():
    """``_restart_error_model_instance`` only pops the instance once it has
    actually restarted it, so a backed-up queue would otherwise stack up passes
    over the same instances and restart them repeatedly."""
    manager, _ = _build_serve_manager()
    manager._error_restart_queued.set()
    submit = MagicMock()

    await _one_watch_tick(manager, submit)

    submit.assert_not_called()


def test_error_restart_pass_clears_its_flag_even_when_an_instance_raises():
    manager, _ = _build_serve_manager()
    mi = _instance()
    manager._error_model_instances[mi.id] = mi
    manager._error_restart_queued.set()

    with patch.object(
        manager, "_restart_error_model_instance", side_effect=RuntimeError("boom")
    ):
        with pytest.raises(RuntimeError):
            manager._restart_error_model_instances()

    # Otherwise error instances would never be retried again.
    assert not manager._error_restart_queued.is_set()
