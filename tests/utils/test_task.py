import asyncio
import logging
import sys
from types import SimpleNamespace

import pytest

from gpustack.utils import task as task_module
from gpustack.utils.task import run_asyncio, run_supervised


def test_run_asyncio_uses_uvloop_when_installed():
    uvloop = pytest.importorskip("uvloop")

    async def get_loop():
        return asyncio.get_running_loop()

    loop = run_asyncio(get_loop())
    assert isinstance(loop, uvloop.Loop)


def test_run_asyncio_falls_back_to_stdlib_without_uvloop(monkeypatch):
    monkeypatch.setitem(sys.modules, "uvloop", None)

    async def value():
        return 42

    assert run_asyncio(value()) == 42


@pytest.fixture
def backoff(monkeypatch):
    """Record the delays ``run_supervised`` waits instead of sleeping them."""
    delays = []
    sleep = asyncio.sleep

    async def record(delay):
        delays.append(delay)
        await sleep(0)

    monkeypatch.setattr(asyncio, "sleep", record)
    return delays


@pytest.mark.asyncio
async def test_run_supervised_restarts_a_failing_coroutine_until_it_returns(
    backoff, caplog
):
    outcomes = [OSError("database unavailable"), OSError("database unavailable")]
    attempts = 0

    async def attempt():
        nonlocal attempts
        attempts += 1
        if outcomes:
            raise outcomes.pop(0)

    with caplog.at_level(logging.INFO, logger=task_module.__name__):
        await run_supervised("reconciler", attempt, initial_delay=1, max_delay=60)

    assert attempts == 3
    assert backoff == [1, 2]
    failures = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert len(failures) == 2
    assert all(record.exc_info for record in failures)


@pytest.mark.asyncio
async def test_run_supervised_caps_the_backoff_and_resets_it_after_a_long_run(
    backoff, monkeypatch
):
    now = 0.0
    monkeypatch.setattr(task_module, "time", SimpleNamespace(monotonic=lambda: now))
    # Seconds each attempt runs before it fails; the last one returns.
    runtimes = [0, 0, 0, 0, 100, 0]

    async def attempt():
        nonlocal now
        if not runtimes:
            return
        now += runtimes.pop(0)
        raise RuntimeError("boom")

    await run_supervised("collector", attempt, initial_delay=1, max_delay=5)

    assert backoff == [1, 2, 4, 5, 1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("during_backoff", [False, True])
async def test_run_supervised_propagates_cancellation(during_backoff):
    entered = asyncio.Event()
    attempts = 0

    async def attempt():
        nonlocal attempts
        attempts += 1
        entered.set()
        if during_backoff:
            raise OSError("database unavailable")
        await asyncio.Event().wait()

    task = asyncio.create_task(run_supervised("watcher", attempt, initial_delay=60))
    await entered.wait()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.wait({task}, timeout=1)

    assert task.cancelled()
    assert attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_run_supervised_stops_when_cancelled_while_a_task_group_fails(
    shutdown,
):
    attempts = 0

    async def fail():
        if shutdown:
            # Lands before the task group cancels its own task for the failure.
            asyncio.get_running_loop().call_soon(supervisor.cancel)
        raise OSError("database unavailable")

    async def attempt():
        nonlocal attempts
        attempts += 1
        if attempts > 1:
            return
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(asyncio.Event().wait())
            tasks.create_task(fail())

    supervisor = asyncio.create_task(
        run_supervised("subscription", attempt, initial_delay=0)
    )
    await asyncio.wait({supervisor}, timeout=1)

    assert supervisor.done()
    assert supervisor.cancelled() is shutdown
    assert attempts == (1 if shutdown else 2)
