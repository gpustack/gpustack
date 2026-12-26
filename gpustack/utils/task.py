import asyncio
from functools import partial
import logging
import random
import threading
import time
from typing import Any, Awaitable, Callable, Coroutine, Optional, TypeVar
from gpustack.utils.process import threading_stop_event

logger = logging.getLogger(__name__)
T = TypeVar("T")


async def run_supervised(
    name: str,
    factory: Callable[[], Awaitable[Any]],
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
) -> None:
    """Run a long-lived coroutine and restart it whenever it raises.

    ``factory`` is called once per attempt because an awaited coroutine cannot
    be awaited again. An exception is logged with its traceback and the next
    attempt starts after a delay that doubles with every consecutive failure, up
    to ``max_delay``; an attempt that ran for longer than ``max_delay`` before
    failing starts the sequence over from ``initial_delay``.

    A normal return ends supervision: the loops this runs return only when they
    are meant to stop, e.g. for a disabled feature. Cancellation is never
    caught, so cancelling the supervising task still stops the coroutine, also
    when the cancellation makes the attempt fail with another exception.

    Args:
        name: Name of the task, used in log messages.
        factory: Callable returning the coroutine to run on each attempt.
        initial_delay: Seconds to wait before the first restart.
        max_delay: Upper bound in seconds for the wait between restarts.
    """
    supervisor = asyncio.current_task()
    delay = initial_delay
    while True:
        started_at = time.monotonic()
        try:
            # Each attempt runs in its own task. A ``TaskGroup`` whose child
            # fails cancels the task it runs in and then raises an
            # ``ExceptionGroup`` even when a shutdown cancelled that task too.
            # That cancellation stays on the attempt task, so one still
            # pending on the supervisor can only come from outside.
            await asyncio.ensure_future(factory())
        except Exception:
            if supervisor.cancelling():
                logger.exception("Background task %s failed while stopping", name)
                raise asyncio.CancelledError
            if time.monotonic() - started_at > max_delay:
                delay = initial_delay
            logger.exception(
                "Background task %s failed, restarting in %.1fs", name, delay
            )
        else:
            logger.info("Background task %s returned, not restarting", name)
            return
        await asyncio.sleep(delay)
        delay = min(delay * 2, max_delay)


def run_periodically(
    func: Callable[[], None],
    interval: float = 5,
    initial_delay: float = 0,
    stop_event: Optional[threading.Event] = None,
    *args,
    **kwargs,
) -> None:
    """
    Repeatedly run a function with a given interval.

    Args:
        func: The function to be executed.
        interval: The interval in seconds.
        initial_delay: The initial delay in seconds.
        stop_event: The event to stop the function.
        *args: Positional arguments to pass to the function.
        **kwargs: Keyword arguments to pass to the function.
    """

    if stop_event is None:
        stop_event = threading.Event()

    if initial_delay > 0:
        time.sleep(initial_delay)

    while not stop_event.is_set():
        try:
            func(*args, **kwargs)
        except Exception as e:
            logger.error(f"Error running {func.__name__}: {e}")
            if stop_event.is_set():
                break
        time.sleep(interval)


def run_periodically_in_thread(
    func: Callable,
    interval: float,
    initial_delay: float = 0,
    stop_event: Optional[threading.Event] = threading_stop_event,
    *args,
    **kwargs,
) -> threading.Thread:
    """
    Repeatedly run a function asynchronously with a given interval.

    Args:
        func: The function to be executed.
        interval: The interval time in seconds.
        initial_delay: The initial delay in seconds.
        stop_event: Optional; The event used to stop the periodic execution.
        *args: Positional arguments to pass to the function.
        **kwargs: Keyword arguments to pass to the function.

    Returns:
        The thread running the periodic function.
    """
    thread = threading.Thread(
        target=run_periodically,
        args=(func, interval, initial_delay, stop_event) + args,
        kwargs=kwargs,
        daemon=True,
    )
    thread.start()
    return thread


async def run_in_thread(sync_func, timeout: Optional[float] = None, *args, **kwargs):
    task = asyncio.to_thread(partial(sync_func, *args, **kwargs))

    if timeout is None:
        return await task

    return await asyncio.wait_for(task, timeout=timeout)


# The longest pause before a Worker follows again what it has to start and stop.
# Replicas that change places wait for it, so it is shorter than for the rest.
PLACEMENT_RECONNECT_MAX_SECONDS = 5.0


def watch_reconnect_delay(
    min_seconds: float = 2.0,
    max_seconds: float = 10.0,
) -> float:
    """Return a jittered delay before reconnecting a dropped watch stream."""
    return random.uniform(min_seconds, max_seconds)


def run_asyncio(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine using uvloop when available, falling back to stdlib asyncio.

    Note:
        ``uvloop.run()`` delegates to ``asyncio.Runner`` (Python >= 3.11),
        matching ``asyncio.run()`` signal and debug-mode semantics.

    Args:
        coro: Coroutine to execute to completion.

    Returns:
        The return value of the coroutine.
    """
    try:
        import uvloop
    except ImportError:
        return asyncio.run(coro)
    return uvloop.run(coro)
