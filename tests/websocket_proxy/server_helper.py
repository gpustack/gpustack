"""Shared uvicorn WebSocket server helpers for websocket_proxy tests."""

import asyncio
import contextlib
import socket
from typing import Tuple

import uvicorn
from fastapi import FastAPI

from gpustack.websocket_proxy.message_server import MessageServerHandler, router


async def start_websocket_server(
    message_handler: MessageServerHandler,
    host: str = "127.0.0.1",
    port: int = 0,
    startup_timeout: float = 10.0,
) -> Tuple[uvicorn.Server, asyncio.Task, int]:
    """Start a FastAPI WebSocket server with uvicorn and wait until it is listening.

    Binds the listening socket before starting uvicorn so dynamic port allocation
    (`port=0`) has no close-then-rebind window, and polls `server.started` so callers
    never connect before the listener socket is accepting connections.

    Args:
        message_handler: MessageServerHandler attached to FastAPI app state.
        host: Host address to bind.
        port: TCP port to bind; 0 selects an ephemeral port.
        startup_timeout: Maximum seconds to wait for uvicorn to finish startup.

    Returns:
        Tuple of `(server, server_task, actual_port)`.
    """
    app = FastAPI()
    app.state.message_server_handler = message_handler
    app.include_router(router)

    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
        actual_port = sock.getsockname()[1]

        config = uvicorn.Config(
            app,
            host=host,
            port=actual_port,
            log_level="error",
            timeout_graceful_shutdown=1,
        )
        server = uvicorn.Server(config)
        server.capture_signals = contextlib.nullcontext

        async def _serve() -> None:
            try:
                await server.serve(sockets=[sock])
            except SystemExit as exc:
                raise RuntimeError(
                    f"WebSocket server exited with code {exc.code}"
                ) from exc

        server_task = asyncio.create_task(_serve())

        loop = asyncio.get_running_loop()
        deadline = loop.time() + startup_timeout
        while not server.started:
            if server_task.done():
                if server_task.cancelled():
                    raise RuntimeError(
                        f"WebSocket server task was cancelled while starting on {host}:{actual_port}"
                    )
                exc = server_task.exception()
                raise RuntimeError(
                    f"WebSocket server failed to start on {host}:{actual_port}"
                ) from exc
            if loop.time() >= deadline:
                await stop_websocket_server(server, server_task, timeout=1.0)
                raise TimeoutError(
                    f"Timed out waiting for WebSocket server on {host}:{actual_port}"
                )
            await asyncio.sleep(0.01)
    except BaseException:
        sock.close()
        raise

    return server, server_task, actual_port


async def stop_websocket_server(
    server: uvicorn.Server,
    server_task: asyncio.Task,
    timeout: float = 5.0,
) -> None:
    """Gracefully stop a uvicorn WebSocket server started by `start_websocket_server`.

    Args:
        server: Running uvicorn server instance.
        server_task: Background task running `server.serve(...)`.
        timeout: Maximum seconds to wait for graceful shutdown before cancelling.
    """
    server.should_exit = True
    try:
        await asyncio.wait_for(server_task, timeout=timeout)
    except asyncio.TimeoutError:
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is None or current.cancelling() or not server_task.cancelled():
                raise
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is None or current.cancelling() or not server_task.cancelled():
            raise
