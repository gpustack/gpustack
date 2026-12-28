import asyncio
from contextlib import contextmanager
import logging
import os
import signal
import sys
import threading
from multiprocessing.process import BaseProcess
from typing import Awaitable, Callable, Iterator, Optional

import psutil
import uvicorn

from gpustack.utils import platform

logger = logging.getLogger(__name__)

threading_stop_event = threading.Event()

termination_signal_handled = False

DEFAULT_SHUTDOWN_GATHER_TIMEOUT_SECONDS = 5.0


_UVICORN_SERVER_CLS = uvicorn.Server


@contextmanager
def _noop_capture_signals() -> Iterator[None]:
    yield


def create_managed_uvicorn_server(config: uvicorn.Config) -> uvicorn.Server:
    """Build a ``uvicorn.Server`` whose signals are owned by ``add_signal_handlers_in_loop``.

    Stock ``uvicorn.Server.capture_signals`` replaces the Python signal handler
    while leaving ``signal.set_wakeup_fd`` active, causing both uvicorn and the
    event-loop handler to fire concurrently on the same signal and re-raising
    the captured signal on exit. Disabling uvicorn's signal capture gives the
    event-loop handler sole control over shutdown ordering and force-exit while
    preserving ``uvicorn.Server`` patch points used in tests.
    """
    server = uvicorn.Server(config)
    if type(server) is _UVICORN_SERVER_CLS:
        server.capture_signals = _noop_capture_signals
    return server


def add_signal_handlers():
    signal.signal(signal.SIGTERM, handle_termination_signal)


def add_signal_handlers_in_loop(
    on_shutdown: Optional[Callable[[], Awaitable[None]]] = None,
    *,
    graceful_exit: bool = False,
    gather_timeout: float = DEFAULT_SHUTDOWN_GATHER_TIMEOUT_SECONDS,
):
    if platform.system() == "windows":
        # Windows does not support asyncio signal handlers.
        add_signal_handlers()
        return

    loop = asyncio.get_event_loop()
    shutdown_task: Optional[asyncio.Task] = None

    def _schedule_shutdown(sig: signal.Signals) -> None:
        nonlocal shutdown_task
        if shutdown_task is not None and not shutdown_task.done():
            logger.warning(
                "Received second signal %s while shutdown is in progress; "
                "forcing exit.",
                sig,
            )
            handle_termination_signal(sig=sig)
            return
        shutdown_task = asyncio.create_task(
            shutdown_event_loop(
                sig,
                loop,
                on_shutdown=on_shutdown,
                graceful_exit=graceful_exit,
                gather_timeout=gather_timeout,
            )
        )

    for sig in (signal.SIGINT, signal.SIGTERM):
        logger.debug(f"Adding signal handler for {sig}")
        loop.add_signal_handler(sig, _schedule_shutdown, sig)


def _log_task_shutdown_errors(done) -> None:
    for task in done:
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.warning(
                    "Task %s failed during shutdown: %r",
                    task.get_name(),
                    exc,
                )


def _flush_stdio_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            try:
                stream.flush()
            except Exception:
                pass


async def shutdown_event_loop(
    sig=None,
    loop=None,
    on_shutdown: Optional[Callable[[], Awaitable[None]]] = None,
    *,
    graceful_exit: bool = False,
    gather_timeout: float = DEFAULT_SHUTDOWN_GATHER_TIMEOUT_SECONDS,
):
    logger.debug(f"Received signal: {sig}. Shutting down gracefully...")

    threading_stop_event.set()

    if on_shutdown is not None:
        try:
            await on_shutdown()
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Error running shutdown hook")

    try:
        tasks = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()

        if tasks:
            done, pending = await asyncio.wait(tasks, timeout=gather_timeout)
            _log_task_shutdown_errors(done)
            if pending:
                logger.warning(
                    "Timed out after %.1fs waiting for %d task(s) to cancel "
                    "during shutdown.",
                    gather_timeout,
                    len(pending),
                )
    except asyncio.CancelledError:
        pass

    if graceful_exit:
        terminate_child_processes(os.getpid())
        _flush_stdio_streams()
        os._exit(0)
    else:
        handle_termination_signal(sig=sig)


def handle_termination_signal(sig=None, frame=None):
    """
    Terminate the current process and all its children.
    """
    global termination_signal_handled
    if termination_signal_handled:
        return
    termination_signal_handled = True

    threading_stop_event.set()

    pid = os.getpid()
    terminate_process_tree(pid)


def terminate_child_processes(pid: int):
    """Terminate all descendant processes of ``pid`` without signaling ``pid``."""
    try:
        process = psutil.Process(pid)
        children = process.children(recursive=True)
        terminate_processes(children)
    except psutil.NoSuchProcess:
        pass
    except Exception as e:
        logger.error(f"Error while terminating child processes: {e}")


def terminate_process_tree(pid: int):
    try:
        process = psutil.Process(pid)
        children = process.children(recursive=True)

        # Terminate all child processes
        terminate_processes(children)

        # Terminate the parent process
        terminate_process(process)
    except psutil.NoSuchProcess:
        pass
    except Exception as e:
        logger.error(f"Error while terminating process tree: {e}")


def terminate_multiprocessing_process(process: BaseProcess) -> None:
    """Stop a child process tree while its Process object reaps the parent.

    Waiting for the parent through psutil would consume the exit status needed
    by multiprocessing to recognize that the child has stopped.
    """
    if not process.is_alive():
        return
    try:
        children = psutil.Process(process.pid).children(recursive=True)
        terminate_processes(children)
    except psutil.Error:
        pass
    process.terminate()
    process.join(timeout=3)
    if process.is_alive():
        process.kill()
        process.join(timeout=1)


def terminate_processes(processes):
    """
    Terminates a list of processes, attempting graceful termination first,
    then forcibly killing remaining ones if necessary.
    """
    for process in processes:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            continue

    # Wait for processes to terminate and kill if still alive
    _, alive_processes = psutil.wait_procs(processes, timeout=3)
    while alive_processes:
        for process in alive_processes:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                continue
        _, alive_processes = psutil.wait_procs(alive_processes, timeout=1)


def terminate_process(process):
    """
    Terminates a single process, attempting graceful termination first,
    then forcibly killing it if necessary.
    """
    if process.is_running():
        try:
            process.terminate()
            process.wait(timeout=3)
        except psutil.NoSuchProcess:
            pass
        except psutil.TimeoutExpired:
            try:
                process.kill()
                process.wait(timeout=1)
            except (psutil.NoSuchProcess, psutil.TimeoutExpired):
                pass
