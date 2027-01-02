"""
Tests for proxy_server module (HTTPSProxyServer).
"""

import asyncio
import base64
import ipaddress
from contextlib import asynccontextmanager
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import uuid

import aiohttp
from aiohttp import web
from fastapi import HTTPException
import httpx
import pytest

from gpustack.api.auth import ProxyAuthContext, resolve_proxy_request_auth
from gpustack.gateway import utils as gateway_utils
from gpustack.gateway.utils import (
    authorize_proxy_request_target,
    resolve_instance_address_from_model_header,
)
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.models import PortBand
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.workers import Worker
from gpustack.server import server as server_module
from gpustack.utils.network import format_url_host
from gpustack.websocket_proxy import proxy_server as proxy_server_module
from gpustack.websocket_proxy.connection import AsyncIOConnection
from gpustack.websocket_proxy.connection_manager import (
    ConnectionManager,
    RemoteConnectionManager,
)
from gpustack.websocket_proxy.message_client import MessageClient
from gpustack.websocket_proxy.message_server import MessageServerHandler
from gpustack.websocket_proxy.proxy_server import (
    HTTPSProxyServer,
    ProxyTarget,
    _handle_connect,
    _url_host,
)
from tests.routes.test_worker_proxy import _fake_inference_server
from tests.websocket_proxy.server_helper import (
    start_websocket_server,
    stop_websocket_server,
)


class TestProxyAuthenticator:
    """Test HTTPSProxyServer authenticator functionality."""

    @pytest.mark.asyncio
    async def test_no_authenticator_passes(self):
        """Test that requests pass when no authenticator is configured."""
        message_handler = MessageServerHandler(
            listen_address="127.0.0.1",
            listen_port=0,
            proxy_port=0,
        )
        ws_server, ws_task, ws_port = await start_websocket_server(
            message_handler, "127.0.0.1", 0
        )

        # Proxy without authenticator
        proxy_server = HTTPSProxyServer(
            host="127.0.0.1",
            port=0,
            connection_manager_getter=message_handler.get_connection_manager_by_ip_in_cidr,
            authenticator=None,  # No authenticator
        )
        proxy_task = asyncio.create_task(proxy_server.start())
        await asyncio.sleep(0.5)

        proxy_addr = proxy_server.server.sockets[0].getsockname()
        proxy_host, proxy_port = proxy_addr[0], proxy_addr[1]

        # Start test server
        async def handle_request(reader, writer):
            response = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK"
            writer.write(response)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        test_server = await asyncio.start_server(handle_request, "127.0.0.1", 0)
        test_port = test_server.sockets[0].getsockname()[1]

        # Connect client
        client = MessageClient(
            server_endpoint=f"ws://127.0.0.1:{ws_port}",
            client_id=uuid.uuid4(),
            cidrs=["127.0.0.1/32"],
        )
        client_task = asyncio.create_task(client.run())
        await asyncio.sleep(0.5)

        try:
            # Connect through proxy using CONNECT tunnel
            reader, writer = await asyncio.open_connection(proxy_host, proxy_port)
            connect_request = f"CONNECT 127.0.0.1:{test_port} HTTP/1.1\r\nHost: 127.0.0.1:{test_port}\r\n\r\n"
            writer.write(connect_request.encode())
            await writer.drain()

            connect_response = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"), timeout=5.0
            )
            assert connect_response.startswith(b"HTTP/1.1 200")

            # Make HTTP request through tunnel
            request = f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{test_port}\r\n\r\n"
            writer.write(request.encode())
            await writer.drain()

            response = await asyncio.wait_for(reader.read(1024), timeout=5.0)
            assert b"200 OK" in response

            writer.close()
            await writer.wait_closed()
        finally:
            client_task.cancel()
            try:
                await client_task
            except asyncio.CancelledError:
                pass

            proxy_task.cancel()
            try:
                await proxy_task
            except asyncio.CancelledError:
                pass

            await proxy_server.stop()
            test_server.close()
            await test_server.wait_closed()
            await stop_websocket_server(ws_server, ws_task)

    @pytest.mark.asyncio
    async def test_authenticator_allows_valid_request(self):
        """Test that authenticator returning True allows the request."""
        message_handler = MessageServerHandler(
            listen_address="127.0.0.1",
            listen_port=0,
            proxy_port=0,
        )
        ws_server, ws_task, ws_port = await start_websocket_server(
            message_handler, "127.0.0.1", 0
        )

        # Authenticator that allows requests with valid auth header
        async def auth_check(headers: dict) -> bool:
            return headers.get("authorization") == "Bearer valid_token"

        proxy_server = HTTPSProxyServer(
            host="127.0.0.1",
            port=0,
            connection_manager_getter=message_handler.get_connection_manager_by_ip_in_cidr,
            authenticator=auth_check,
        )
        proxy_task = asyncio.create_task(proxy_server.start())
        await asyncio.sleep(0.5)

        proxy_addr = proxy_server.server.sockets[0].getsockname()
        proxy_host, proxy_port = proxy_addr[0], proxy_addr[1]

        # Start test server
        async def handle_request(reader, writer):
            response = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK"
            writer.write(response)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        test_server = await asyncio.start_server(handle_request, "127.0.0.1", 0)
        test_port = test_server.sockets[0].getsockname()[1]

        # Connect client
        client = MessageClient(
            server_endpoint=f"ws://127.0.0.1:{ws_port}",
            client_id=uuid.uuid4(),
            cidrs=["127.0.0.1/32"],
        )
        client_task = asyncio.create_task(client.run())
        await asyncio.sleep(0.5)

        try:
            # Connect through proxy using CONNECT tunnel with auth
            reader, writer = await asyncio.open_connection(proxy_host, proxy_port)
            connect_request = (
                f"CONNECT 127.0.0.1:{test_port} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{test_port}\r\n"
                f"Authorization: Bearer valid_token\r\n\r\n"
            )
            writer.write(connect_request.encode())
            await writer.drain()

            connect_response = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"), timeout=5.0
            )
            assert connect_response.startswith(b"HTTP/1.1 200")

            # Make HTTP request through tunnel (auth already validated by CONNECT)
            request = f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{test_port}\r\n\r\n"
            writer.write(request.encode())
            await writer.drain()

            response = await asyncio.wait_for(reader.read(1024), timeout=5.0)
            assert b"200 OK" in response, f"Expected 200 OK, got: {response}"

            writer.close()
            await writer.wait_closed()
        finally:
            client_task.cancel()
            try:
                await client_task
            except asyncio.CancelledError:
                pass

            proxy_task.cancel()
            try:
                await proxy_task
            except asyncio.CancelledError:
                pass

            await proxy_server.stop()
            test_server.close()
            await test_server.wait_closed()
            await stop_websocket_server(ws_server, ws_task)

    @pytest.mark.asyncio
    async def test_authenticator_rejects_invalid_request(self):
        """Test that authenticator returning False returns 401 Unauthorized."""
        message_handler = MessageServerHandler(
            listen_address="127.0.0.1",
            listen_port=0,
            proxy_port=0,
        )
        ws_server, ws_task, ws_port = await start_websocket_server(
            message_handler, "127.0.0.1", 0
        )

        # Authenticator that rejects requests
        async def auth_check(headers: dict) -> bool:
            return headers.get("authorization") == "Bearer valid_token"

        proxy_server = HTTPSProxyServer(
            host="127.0.0.1",
            port=0,
            connection_manager_getter=message_handler.get_connection_manager_by_ip_in_cidr,
            authenticator=auth_check,
        )
        proxy_task = asyncio.create_task(proxy_server.start())
        await asyncio.sleep(0.5)

        proxy_addr = proxy_server.server.sockets[0].getsockname()
        proxy_host, proxy_port = proxy_addr[0], proxy_addr[1]

        # Connect client
        client = MessageClient(
            server_endpoint=f"ws://127.0.0.1:{ws_port}",
            client_id=uuid.uuid4(),
            cidrs=["127.0.0.1/32"],
        )
        client_task = asyncio.create_task(client.run())
        await asyncio.sleep(0.5)

        try:
            # Make request WITHOUT valid auth
            reader, writer = await asyncio.open_connection(proxy_host, proxy_port)
            request = "GET / HTTP/1.1\r\nHost: 127.0.0.1:9999\r\n\r\n"
            writer.write(request.encode())
            await writer.drain()

            response = await asyncio.wait_for(reader.read(1024), timeout=5.0)
            assert b"401" in response, f"Expected 401 Unauthorized, got: {response}"

            writer.close()
            await writer.wait_closed()
        finally:
            client_task.cancel()
            try:
                await client_task
            except asyncio.CancelledError:
                pass

            proxy_task.cancel()
            try:
                await proxy_task
            except asyncio.CancelledError:
                pass

            await proxy_server.stop()
            await stop_websocket_server(ws_server, ws_task)

    @pytest.mark.asyncio
    async def test_authenticator_with_basic_auth(self):
        """Test authenticator with Basic authentication scheme."""
        message_handler = MessageServerHandler(
            listen_address="127.0.0.1",
            listen_port=0,
            proxy_port=0,
        )
        ws_server, ws_task, ws_port = await start_websocket_server(
            message_handler, "127.0.0.1", 0
        )

        async def auth_check(headers: dict) -> bool:
            auth = headers.get("authorization", "")
            if auth.lower().startswith("basic "):
                try:
                    decoded = base64.b64decode(auth[6:]).decode("utf-8")
                    return decoded == "admin:secret"
                except Exception:
                    return False
            return False

        proxy_server = HTTPSProxyServer(
            host="127.0.0.1",
            port=0,
            connection_manager_getter=message_handler.get_connection_manager_by_ip_in_cidr,
            authenticator=auth_check,
        )
        proxy_task = asyncio.create_task(proxy_server.start())
        await asyncio.sleep(0.5)

        proxy_addr = proxy_server.server.sockets[0].getsockname()
        proxy_host, proxy_port = proxy_addr[0], proxy_addr[1]

        # Start test server
        async def handle_request(reader, writer):
            response = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK"
            writer.write(response)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        test_server = await asyncio.start_server(handle_request, "127.0.0.1", 0)
        test_port = test_server.sockets[0].getsockname()[1]

        # Connect client
        client = MessageClient(
            server_endpoint=f"ws://127.0.0.1:{ws_port}",
            client_id=uuid.uuid4(),
            cidrs=["127.0.0.1/32"],
        )
        client_task = asyncio.create_task(client.run())
        await asyncio.sleep(0.5)

        try:
            # Connect through proxy using CONNECT tunnel with Basic auth
            reader, writer = await asyncio.open_connection(proxy_host, proxy_port)
            credentials = base64.b64encode(b"admin:secret").decode("utf-8")
            connect_request = (
                f"CONNECT 127.0.0.1:{test_port} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{test_port}\r\n"
                f"Authorization: Basic {credentials}\r\n\r\n"
            )
            writer.write(connect_request.encode())
            await writer.drain()

            connect_response = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"), timeout=5.0
            )
            assert connect_response.startswith(b"HTTP/1.1 200")

            # Make HTTP request through tunnel (auth already validated by CONNECT)
            request = f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{test_port}\r\n\r\n"
            writer.write(request.encode())
            await writer.drain()

            response = await asyncio.wait_for(reader.read(1024), timeout=5.0)
            assert b"200 OK" in response, f"Expected 200 OK, got: {response}"

            writer.close()
            await writer.wait_closed()
        finally:
            client_task.cancel()
            try:
                await client_task
            except asyncio.CancelledError:
                pass

            proxy_task.cancel()
            try:
                await proxy_task
            except asyncio.CancelledError:
                pass

            await proxy_server.stop()
            test_server.close()
            await test_server.wait_closed()
            await stop_websocket_server(ws_server, ws_task)


class TestHTTPProxy:
    """Test HTTP proxy direct forwarding (not CONNECT tunnel)."""

    @pytest.mark.asyncio
    async def test_http_proxy_with_content_length(self):
        """Test HTTP proxy with Content-Length request body (direct TCP forwarding)."""

        # Direct connection manager - creates direct TCP connections without WebSocket tunnel
        def direct_connection_manager_getter(_target_ip: str):
            return ConnectionManager(websocket=None)

        # HTTP proxy with direct TCP connection
        proxy_server = HTTPSProxyServer(
            host="127.0.0.1",
            port=0,
            connection_manager_getter=direct_connection_manager_getter,
        )
        proxy_task = asyncio.create_task(proxy_server.start())
        await asyncio.sleep(0.5)

        proxy_addr = proxy_server.server.sockets[0].getsockname()
        proxy_host, proxy_port = proxy_addr[0], proxy_addr[1]

        # Track received body
        received_body = None

        # Start test HTTP server
        async def handle_request(reader, writer):
            nonlocal received_body
            try:
                # Read all request data
                request_data = b""
                while True:
                    chunk = await reader.read(8192)
                    if not chunk:
                        break
                    request_data += chunk
                    # Check if we have complete request (headers + body)
                    if b"\r\n\r\n" in request_data:
                        # Parse Content-Length from headers
                        header_end = request_data.find(b"\r\n\r\n")
                        headers = request_data[:header_end].decode(
                            "utf-8", errors="ignore"
                        )
                        content_length = 0
                        for line in headers.split("\r\n"):
                            if line.lower().startswith("content-length:"):
                                content_length = int(line.split(":")[1].strip())
                                break
                        # Check if we have complete body
                        body_start = header_end + 4
                        body_len = len(request_data) - body_start
                        if body_len >= content_length:
                            received_body = request_data[
                                body_start : body_start + content_length
                            ]
                            break
                    if len(request_data) > 65536:
                        break

                # Send response
                response_body = b"OK"
                response = (
                    f"HTTP/1.1 200 OK\r\n"
                    f"Content-Length: {len(response_body)}\r\n"
                    f"\r\n"
                ).encode() + response_body
                writer.write(response)
                await writer.drain()
            except Exception as e:
                print(f"[Test Server] Error: {e}")
            finally:
                writer.close()
                await writer.wait_closed()

        test_server = await asyncio.start_server(handle_request, "127.0.0.1", 0)
        test_port = test_server.sockets[0].getsockname()[1]

        try:
            # Send HTTP request directly through proxy (not CONNECT tunnel)
            post_body = b"This is the POST body via HTTP proxy"
            request = (
                f"POST http://127.0.0.1:{test_port}/ HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{test_port}\r\n"
                f"Content-Length: {len(post_body)}\r\n"
                f"\r\n"
            ).encode() + post_body

            reader, writer = await asyncio.open_connection(proxy_host, proxy_port)
            writer.write(request)
            await writer.drain()

            # Read response
            response = await asyncio.wait_for(reader.read(8192), timeout=5.0)
            assert b"200 OK" in response, f"Expected 200 OK, got: {response}"
            assert (
                received_body == post_body
            ), f"Body mismatch: {received_body!r} != {post_body!r}"

            writer.close()
            await writer.wait_closed()
        finally:
            proxy_task.cancel()
            try:
                await proxy_task
            except asyncio.CancelledError:
                pass

            await proxy_server.stop()
            test_server.close()
            await test_server.wait_closed()

    @pytest.mark.asyncio
    async def test_http_proxy_with_chunked_body(self):  # noqa C901
        """Test HTTP proxy with chunked transfer encoding request body (direct TCP forwarding)."""

        # Direct connection manager - creates direct TCP connections without WebSocket tunnel
        def direct_connection_manager_getter(_target_ip: str):
            return ConnectionManager(websocket=None)

        # HTTP proxy with direct TCP connection
        proxy_server = HTTPSProxyServer(
            host="127.0.0.1",
            port=0,
            connection_manager_getter=direct_connection_manager_getter,
        )
        proxy_task = asyncio.create_task(proxy_server.start())
        await asyncio.sleep(0.5)

        proxy_addr = proxy_server.server.sockets[0].getsockname()
        proxy_host, proxy_port = proxy_addr[0], proxy_addr[1]

        # Track received body
        received_body = None

        # Start test HTTP server that handles chunked body
        async def handle_chunked_request(reader, writer):
            nonlocal received_body
            logger = logging.getLogger("test_server")
            try:
                logger.debug("[Test Server] Starting to read headers")
                # Read headers
                header_data = b""
                while b"\r\n\r\n" not in header_data:
                    chunk = await reader.read(8192)
                    if not chunk:
                        logger.debug(
                            "[Test Server] Connection closed while reading headers"
                        )
                        break
                    header_data += chunk

                logger.debug(f"[Test Server] Received headers: {header_data[:200]!r}")
                header_end = header_data.find(b"\r\n\r\n")
                if header_end < 0:
                    logger.debug("[Test Server] Headers incomplete, returning")
                    return

                headers = header_data[:header_end].decode("utf-8", errors="ignore")
                body_data = header_data[header_end + 4 :]
                logger.debug(
                    f"[Test Server] Headers complete, body_data: {body_data!r}"
                )

                # Check for Transfer-Encoding: chunked
                is_chunked = any(
                    "transfer-encoding" in line.lower() and "chunked" in line.lower()
                    for line in headers.split("\r\n")
                )
                logger.debug(f"[Test Server] is_chunked: {is_chunked}")

                if is_chunked:
                    # Decode chunked body
                    body = b""
                    buffer = body_data  # Use buffer to track unprocessed data

                    async def read_until_crlf():
                        """Read from buffer or socket until we have a complete line ending with CRLF."""
                        nonlocal buffer
                        while b"\r\n" not in buffer:
                            c = await reader.read(1)
                            if not c:
                                return False  # EOF
                            buffer += c
                        return True

                    while True:
                        logger.debug(f"[Test Server] Buffer: {buffer!r}")
                        # Read chunk size line
                        logger.debug("[Test Server] Reading chunk size line")
                        if not await read_until_crlf():
                            logger.debug("[Test Server] EOF while reading chunk size")
                            break

                        line_end = buffer.find(b"\r\n")
                        line = buffer[:line_end]
                        buffer = buffer[line_end + 2 :]
                        logger.debug(f"[Test Server] Chunk size line: {line!r}")
                        chunk_size = int(line.strip(), 16)
                        if chunk_size == 0:
                            logger.debug(
                                "[Test Server] Got chunk size 0, chunked body complete"
                            )
                            break

                        # Read chunk data
                        logger.debug(
                            f"[Test Server] Need {chunk_size} bytes of chunk data, buffer has {len(buffer)}"
                        )
                        while len(buffer) < chunk_size:
                            needed = chunk_size - len(buffer)
                            c = await reader.read(needed)
                            if not c:
                                logger.debug(
                                    "[Test Server] EOF while reading chunk data"
                                )
                                break
                            buffer += c

                        chunk = buffer[:chunk_size]
                        buffer = buffer[chunk_size:]
                        body += chunk
                        logger.debug(f"[Test Server] Read chunk: {chunk!r}")

                        # Read trailing \r\n after chunk
                        if not await read_until_crlf():
                            logger.debug(
                                "[Test Server] EOF while reading chunk terminator"
                            )
                            break

                        buffer = buffer[2:]  # Skip the \r\n

                    received_body = body
                    logger.debug(
                        f"[Test Server] Chunked body complete: {received_body!r}"
                    )
                else:
                    received_body = body_data
                    logger.debug(f"[Test Server] Non-chunked body: {received_body!r}")

                print(f"[Test Server] Received body: {received_body!r}")

                # Send response
                response_body = b"OK"
                response = (
                    f"HTTP/1.1 200 OK\r\n"
                    f"Content-Length: {len(response_body)}\r\n"
                    f"\r\n"
                ).encode() + response_body
                logger.debug("[Test Server] Sending response")
                writer.write(response)
                await writer.drain()
                logger.debug("[Test Server] Response sent, draining")
            except Exception as e:
                logger.exception(f"[Test Server] Error: {e}")
            finally:
                logger.debug("[Test Server] Closing connection")
                writer.close()
                await writer.wait_closed()
                logger.debug("[Test Server] Connection closed")

        test_server = await asyncio.start_server(handle_chunked_request, "127.0.0.1", 0)
        test_port = test_server.sockets[0].getsockname()[1]

        try:
            # Send HTTP request with chunked body
            post_body = b"Hello, chunked world!"
            # Chunked body format: <hex size>\r\n<data>\r\n...0\r\n\r\n
            chunked_body = (
                f"{len(post_body):x}\r\n".encode() + post_body + b"\r\n0\r\n\r\n"
            )

            request = (
                f"POST http://127.0.0.1:{test_port}/ HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{test_port}\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"\r\n"
            ).encode() + chunked_body

            reader, writer = await asyncio.open_connection(proxy_host, proxy_port)
            writer.write(request)
            await writer.drain()

            # Read response
            response = await asyncio.wait_for(reader.read(8192), timeout=5.0)
            assert b"200 OK" in response, f"Expected 200 OK, got: {response}"
            assert (
                received_body == post_body
            ), f"Body mismatch: {received_body!r} != {post_body!r}"

            writer.close()
            await writer.wait_closed()
        finally:
            proxy_task.cancel()
            try:
                await proxy_task
            except asyncio.CancelledError:
                pass

            await proxy_server.stop()
            test_server.close()
            await test_server.wait_closed()


class TestMetricsAuthentication:
    """Metrics scrapes through the forward proxy must authenticate.

    The proxy reaches hosts the caller cannot (tunnel workers), so a
    request that names its own target — any path, ``/metrics`` included —
    must carry a credential before the proxy connects anywhere.
    """

    def _direct_connection_manager_getter(self, _target_ip: str):
        return ConnectionManager(websocket=None)

    async def _start_proxy(self, authenticator):
        proxy_server = HTTPSProxyServer(
            host="127.0.0.1",
            port=0,
            connection_manager_getter=self._direct_connection_manager_getter,
            authenticator=authenticator,
        )
        proxy_task = asyncio.create_task(proxy_server.start())
        await asyncio.sleep(0.5)
        proxy_addr = proxy_server.server.sockets[0].getsockname()
        return proxy_server, proxy_task, proxy_addr[0], proxy_addr[1]

    @staticmethod
    async def _get(
        proxy_port: int, target_port: int, path: str, headers: dict
    ) -> bytes:
        """Send an absolute-URI GET to the proxy for ``target_port``."""
        request = f"GET http://127.0.0.1:{target_port}{path} HTTP/1.1\r\n"
        request += f"Host: 127.0.0.1:{target_port}\r\n"
        for key, value in headers.items():
            request += f"{key}: {value}\r\n"
        request += "\r\n"
        reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
        writer.write(request.encode())
        await writer.drain()
        response = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        for line in response.split(b"\r\n"):
            if line.lower().startswith(b"content-length:"):
                response += await asyncio.wait_for(
                    reader.readexactly(int(line.split(b":", 1)[1])), timeout=5.0
                )
                break
        writer.close()
        await writer.wait_closed()
        return response

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "path",
        [
            "/metrics",
            "/metrics?debug=1",
        ],
    )
    async def test_unauthenticated_metrics_scrape_is_rejected(self, path):
        """A GET whose URI path is /metrics still requires credentials."""

        async def deny_all(headers: dict) -> bool:
            return False

        proxy_server, proxy_task, _, proxy_port = await self._start_proxy(deny_all)

        try:
            # A live target proves the rejection happens before any dial.
            test_server = await asyncio.start_server(
                self._serve_metrics, "127.0.0.1", 0
            )
            test_port = test_server.sockets[0].getsockname()[1]

            response = await self._get(proxy_port, test_port, path, {})
            assert response.startswith(
                b"HTTP/1.1 401"
            ), f"Expected 401 for {path}, got: {response!r}"

            test_server.close()
            await test_server.wait_closed()
        finally:
            proxy_task.cancel()
            try:
                await proxy_task
            except asyncio.CancelledError:
                pass
            await proxy_server.stop()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "auth_header",
        [
            {"Proxy-Authorization": "Bearer scrape-token"},
            {"Authorization": "Bearer scrape-token"},
        ],
    )
    async def test_authenticated_metrics_scrape_is_relayed(self, auth_header):
        """A credential the authenticator accepts still reaches the target."""

        async def accept_configured_token(headers: dict) -> bool:
            return (
                headers.get("proxy-authorization") or headers.get("authorization")
            ) == "Bearer scrape-token"

        proxy_server, proxy_task, _, proxy_port = await self._start_proxy(
            accept_configured_token
        )

        test_server = await asyncio.start_server(self._serve_metrics, "127.0.0.1", 0)
        test_port = test_server.sockets[0].getsockname()[1]

        try:
            response = await self._get(proxy_port, test_port, "/metrics", auth_header)
            assert response.startswith(
                b"HTTP/1.1 200"
            ), f"Expected relayed 200, got: {response!r}"
            assert b"gpustack_worker_up 1" in response
        finally:
            proxy_task.cancel()
            try:
                await proxy_task
            except asyncio.CancelledError:
                pass
            await proxy_server.stop()
            test_server.close()
            await test_server.wait_closed()

    @staticmethod
    async def _serve_metrics(reader, writer):
        # Drain the request head before responding: closing a socket with
        # unread data sends a TCP reset, which discards the response the
        # relay has not read back yet.
        while True:
            line = await reader.readline()
            if not line or line in (b"\r\n", b"\n"):
                break

        body = b"gpustack_worker_up 1\n"
        response = (
            f"HTTP/1.1 200 OK\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Content-Type: text/plain; version=0.0.4\r\n"
            f"\r\n"
        ).encode() + body
        writer.write(response)
        await writer.drain()
        writer.close()
        await writer.wait_closed()


class TestHeaderRedaction:
    """Verbose proxy logs must not record request credentials."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("allowed", [True, False])
    async def test_request_metadata_only(self, caplog, allowed):
        from unittest.mock import AsyncMock, MagicMock
        from gpustack.logging import TRACE_LEVEL

        reader = asyncio.StreamReader()
        reader.feed_data(
            b"GET http://worker:8080/logs?token=private-query HTTP/1.1\r\n"
            b"Authorization: Bearer private-token\r\n"
            b"Proxy-Authorization: Bearer private-proxy\r\n"
            b"Cookie: private-cookie\r\n"
            b"X-Custom-Key: private-key\r\n"
            b"Accept: text/plain\r\n\r\n"
        )
        reader.feed_eof()
        writer = MagicMock(wait_closed=AsyncMock(), drain=AsyncMock())
        remote = AsyncMock()
        remote.read.return_value = b""
        manager = MagicMock(connect=AsyncMock(return_value=remote))
        authenticate = AsyncMock(return_value=allowed)
        proxy = HTTPSProxyServer(
            "127.0.0.1", 0, lambda host: manager, authenticator=authenticate
        )
        with caplog.at_level(TRACE_LEVEL, logger="gpustack.websocket_proxy"):
            await proxy._handle_client(reader, writer)

        headers = authenticate.await_args.args[0]
        assert headers["proxy-authorization"] == "Bearer private-proxy"
        assert "private-" not in caplog.text
        assert "x-custom-key" in caplog.text
        assert "GET" in caplog.text
        if allowed:
            assert "worker:8080" in caplog.text
            forwarded = remote.write.await_args.args[0]
            assert b"/logs?token=private-query" in forwarded
            assert b"authorization: Bearer private-token" in forwarded
            assert b"x-custom-key: private-key" in forwarded
            assert b"accept: text/plain" in forwarded
            assert b"private-proxy" not in forwarded
        else:
            manager.connect.assert_not_awaited()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['rank', 'invalid', 'connect'])
async def test_model_target_is_resolved_once_without_uri_fallback(monkeypatch, case):
    reader = asyncio.StreamReader()
    method = 'CONNECT' if case == 'connect' else 'GET'
    reader.feed_data(
        f'{method} http://other-worker:49999/v1/models HTTP/1.1\r\nX-GPUStack-Model-Instance: model-1-7-dp1.static\r\n\r\n'.encode()
    )
    reader.feed_eof()
    connection = MagicMock(send_error=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(
        proxy_server_module, 'AsyncIOConnection', lambda **kwargs: connection
    )
    route = AsyncMock(return_value=('10.0.0.2', 41001))
    if case == 'invalid':
        route.side_effect = HTTPException(status_code=404, detail='Unavailable rank')
    getter = MagicMock(return_value=object())
    forward = AsyncMock()
    monkeypatch.setattr(proxy_server_module, '_handle_http', forward)
    proxy = HTTPSProxyServer('127.0.0.1', 0, getter, header_router=route)
    await proxy._handle_client(reader, MagicMock())
    route.assert_awaited_once()
    if case == 'rank':
        getter.assert_called_once_with('10.0.0.2')
        assert forward.call_args.args[-1] == ('10.0.0.2', 41001)
    else:
        getter.assert_not_called()
        forward.assert_not_awaited()
        assert connection.send_error.call_args.args[0] == (
            404 if case == 'invalid' else 400
        )
    connection.close.assert_awaited_once()


@asynccontextmanager
async def _component_tunnel_client(port):
    class ChunkConnection(AsyncIOConnection):
        async def read(self, n=-1, timeout=None):
            return await super().read(65536 if n < 0 else n, timeout)

    async def connect(target):
        assert target == f'tcp://127.0.0.1:{port}'
        reader, writer = await asyncio.open_connection('127.0.0.1', port)
        return ChunkConnection(reader, writer)

    target = ('127.0.0.1', port)
    route = AsyncMock(return_value=target)
    proxy = HTTPSProxyServer(
        '127.0.0.1', 0, lambda ip: SimpleNamespace(connect=connect), header_router=route
    )
    async with await asyncio.start_server(
        proxy._handle_client, '127.0.0.1', 0
    ) as server:
        proxy_port = server.sockets[0].getsockname()[1]
        async with httpx.AsyncClient(
            proxy=f'http://127.0.0.1:{proxy_port}', timeout=5
        ) as client:
            yield client, route, proxy_port


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['v1/chat/completions', 'generate'])
@pytest.mark.parametrize('chunked', [False, True])
async def test_tunnel_preserves_native_rank_payload(path, chunked):
    received = []

    async def handler(request):
        raw = await request.read()
        received.append(
            (
                json.loads(raw),
                {key.lower(): value for key, value in request.headers.items()},
                raw,
            )
        )
        return web.json_response({'ok': True})

    async with _fake_inference_server(handler) as port:
        async with _component_tunnel_client(port) as (client, route, _):
            raw = json.dumps(
                {'prompt': '你好', 'routed_dp_rank': 9, 'data_parallel_rank': 8},
                ensure_ascii=False,
            ).encode()

            async def chunks():
                yield raw[:3]
                yield raw[3:]

            response = await client.post(
                f'http://unselected-worker:49999/{path}',
                content=chunks() if chunked else raw,
                headers={
                    'Content-Type': 'application/json; charset=utf-8',
                    'X-Data-Parallel-Rank': '9',
                    'X-SMG-Routing-Key': 'conversation-123',
                    'X-Session-Id': 'router-session',
                    'Session-Id': 'gateway-session',
                },
            )
    assert response.status_code == 200
    data, headers, sent = received[0]
    assert headers['x-smg-routing-key'] == 'conversation-123'
    assert headers['x-session-id'] == 'router-session'
    assert headers['session-id'] == 'gateway-session'
    assert data == {'prompt': '你好', 'routed_dp_rank': 9, 'data_parallel_rank': 8}
    assert sent == raw
    assert headers['x-data-parallel-rank'] == '9'
    if chunked:
        assert headers['transfer-encoding'] == 'chunked'
    else:
        assert int(headers['content-length']) == len(raw)
    route.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('chunked', [False, True])
@pytest.mark.parametrize('body', [b'not-json', b'x' * 33])
async def test_tunnel_preserves_body_and_backend_error(chunked, body):
    received = []
    error = {'error': {'message': 'native backend validation error'}}

    async def handler(request):
        received.append(await request.read())
        return web.json_response(error, status=422)

    async def chunks():
        yield body[:3]
        yield body[3:]

    async with _fake_inference_server(handler) as port:
        async with _component_tunnel_client(port) as (client, route, _):
            response = await client.post(
                'http://unselected/v1/chat/completions',
                content=chunks() if chunked else body,
                headers={'Content-Type': 'application/octet-stream'},
            )
    assert received == [body]
    assert response.status_code == 422
    assert response.json() == error
    route.assert_awaited_once()


@pytest.mark.asyncio
async def test_component_tunnel_disconnect_releases_upstream_stream():
    closed = asyncio.Event()

    async def handler(request):
        response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await response.prepare(request)
        await response.write(b'data: first\n\n')
        while request.transport is not None and not request.transport.is_closing():
            await asyncio.sleep(0.01)
        closed.set()
        return response

    async with _fake_inference_server(handler) as port:
        async with _component_tunnel_client(port) as (client, route, _):
            async with client.stream(
                'POST',
                'http://unselected/v1/chat/completions',
                json={'stream': True, 'routed_dp_rank': 9},
            ) as response:
                assert response.status_code == 200
                async for chunk in response.aiter_bytes():
                    assert b'data: first' in chunk
                    break
            await asyncio.wait_for(closed.wait(), 2)
    route.assert_awaited_once()


@asynccontextmanager
async def _proxy_to_local_target(target_port):
    """Proxy whose tunnel for any address leads to ``127.0.0.1:target_port``.

    Yields the proxy port plus the addresses looked up and the tunnel targets
    dialed, so a test can check how a worker address is formatted, parsed and
    routed on its way through the proxy. Every tunnel dials ``127.0.0.1``
    whatever its target, so a passing test does not show that a worker
    listening on that address accepts the connection. The proxy has no
    authenticator.
    """

    class ChunkConnection(AsyncIOConnection):
        async def read(self, n=-1, timeout=None):
            return await super().read(65536 if n < 0 else n, timeout)

    lookups, targets = [], []

    async def connect(target_url):
        targets.append(target_url)
        reader, writer = await asyncio.open_connection('127.0.0.1', target_port)
        return ChunkConnection(reader, writer)

    def connection_manager_getter(ip):
        lookups.append(ip)
        return SimpleNamespace(connect=connect)

    proxy = HTTPSProxyServer('127.0.0.1', 0, connection_manager_getter)
    async with await asyncio.start_server(
        proxy._handle_client, '127.0.0.1', 0
    ) as server:
        yield server.sockets[0].getsockname()[1], lookups, targets


_WORKER_ADDRESSES = [('10.0.0.5', '10.0.0.5'), ('fd00::10', '[fd00::10]')]


@pytest.mark.asyncio
@pytest.mark.parametrize(('address', 'url_host'), _WORKER_ADDRESSES)
async def test_http_request_reaches_worker_address_through_tunnel(address, url_host):
    # aiohttp is the client the server dials workers with.
    hosts = []

    async def handler(request):
        hosts.append(request.headers['Host'])
        return web.Response(text='ok')

    async with _fake_inference_server(handler) as port:
        async with _proxy_to_local_target(port) as (proxy_port, lookups, targets):
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f'http://{url_host}:10150/healthz',
                    proxy=f'http://127.0.0.1:{proxy_port}',
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as response:
                    status = response.status

    assert status == 200
    assert lookups == [address]
    assert targets == [f'tcp://{url_host}:10150']
    assert hosts == [f'{url_host}:10150']


@pytest.mark.asyncio
@pytest.mark.parametrize(('address', 'url_host'), _WORKER_ADDRESSES)
async def test_peer_forwarding_reaches_worker_address(address, url_host):
    """A peer without authentication still routes the worker address."""

    async def echo(reader, writer):
        writer.write(await reader.read(4))
        await writer.drain()
        writer.close()

    async with await asyncio.start_server(echo, '127.0.0.1', 0) as target:
        target_port = target.sockets[0].getsockname()[1]
        async with _proxy_to_local_target(target_port) as (
            peer_proxy_port,
            lookups,
            targets,
        ):
            peer = RemoteConnectionManager('127.0.0.1', peer_proxy_port)
            connection = await peer.connect(f'tcp://{url_host}:10150')
            await connection.write(b'ping')
            echoed = await connection.read(4, timeout=5)
            await connection.close()

    assert echoed == b'ping'
    assert lookups == [address]
    assert targets == [f'tcp://{url_host}:10150']


async def _register_peer_route(address, tokens, peer_host):
    from gpustack.websocket_proxy.message import (
        ClientUpdateInfo,
        ClientUpdateMessage,
        ServerPeer,
    )

    handler = MessageServerHandler('local', 0, 0, peer_proxy_tokens=tokens)
    peer = ServerPeer(uuid.uuid4(), listen_address=peer_host, proxy_port=8080)
    handler.peers[peer.server_id] = peer
    cidr = f'{address}/128' if ':' in address else f'{address}/32'
    update = ClientUpdateInfo(uuid.uuid4(), cidrs=[cidr], action='add')
    await handler.handle_peer_client_update(
        ClientUpdateMessage(peer.server_id, [update])
    )
    return handler, peer, update.client_id


async def _peer_route(address, tokens, peer_host='peer'):
    handler, _, owner = await _register_peer_route(address, tokens, peer_host)
    client_id, manager = handler.resolve_connection_manager(address)
    assert client_id == (owner if manager is not None else None)
    if tokens is not None:
        assert handler.get_connection_manager_by_ip_in_cidr(address) is manager
    return manager


@pytest.mark.asyncio
@pytest.mark.parametrize(('address', 'url_host'), _WORKER_ADDRESSES)
@pytest.mark.parametrize('credential', ['valid', 'wrong', 'missing'])
async def test_peer_proxy_auth_before_worker_lookup(
    config, monkeypatch, address, url_host, credential
):
    """Pass the actual CONNECT bytes through the peer proxy in memory."""
    from gpustack.api import auth

    token = config.get_derived_gateway_token()
    tokens = None
    if credential != 'missing':
        tokens = {
            ('other', 8080): 'other-token',
            ('peer', 8080): token if credential == 'valid' else 'wrong-token',
        }
    manager = await _peer_route(address, tokens)
    monkeypatch.setattr(
        auth, 'authenticate_worker_by_request_headers', AsyncMock(return_value=None)
    )
    worker = MagicMock(connect=AsyncMock())
    lookup = MagicMock(return_value=worker)
    proxy = HTTPSProxyServer(
        'peer', 8080, lookup, authenticator=auth.authenticate_proxy_request_headers
    )
    monkeypatch.setattr(proxy_server_module, 'tunnel', AsyncMock())

    request, response = asyncio.StreamReader(), asyncio.StreamReader()
    peer = MagicMock(drain=AsyncMock(), wait_closed=AsyncMock())
    peer.write.side_effect = response.feed_data
    client = MagicMock(wait_closed=AsyncMock())
    client.write.side_effect = request.feed_data

    async def handshake():
        request.feed_eof()
        await proxy._handle_client(request, peer)
        response.feed_eof()

    client.drain = handshake
    dial = AsyncMock(return_value=(response, client))
    monkeypatch.setattr(asyncio, 'open_connection', dial)

    target = f'tcp://{url_host}:10150'
    if credential == 'valid':
        connection = await manager.connect(target)
        await connection.close()
        lookup.assert_called_once_with(address)
        worker.connect.assert_awaited_once_with(target)
        sent = client.write.call_args.args[0]
        assert f'\r\nProxy-Authorization: Bearer {token}\r\n'.encode() in sent
        assert b'\r\nauthorization:' not in sent.lower()
        assert b'other-token' not in sent
    else:
        with pytest.raises(ConnectionError, match='401'):
            await manager.connect(target)
        lookup.assert_not_called()
    dial.assert_awaited_once_with('peer', 8080)
    client.close.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('endpoint', [('other', 8080), ('peer', 8081)])
async def test_unconfigured_peer_cannot_receive_proxy_token(endpoint):
    assert await _peer_route('10.0.0.5', {endpoint: 'secret'}) is None


@pytest.mark.asyncio
async def test_peer_proxy_rejections_warn_once_per_reason_without_raw_values(caplog):
    caplog.set_level(logging.WARNING)
    address = '10.0.0.5'
    handler, peer, owner = await _register_peer_route(
        address, {('peer', 8080): 'token-secret'}, '[invalid-host]'
    )
    for host, reason in [
        ('[invalid-host]', 'invalid peer proxy host'),
        ('unlisted-host', 'endpoint not listed in peer_proxy_tokens'),
    ]:
        caplog.clear()
        peer.listen_address = host
        assert handler.resolve_connection_manager(address) == (None, None)
        assert handler.get_connection_manager_by_ip_in_cidr(address) is None
        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert record.levelno == logging.WARNING
        assert str(peer.server_id) in record.getMessage()
        assert reason in record.getMessage()
        assert host not in caplog.text
        assert 'token-secret' not in caplog.text

    caplog.clear()
    peer.listen_address = 'peer'
    client_id, manager = handler.resolve_connection_manager(address)
    assert client_id == owner
    assert isinstance(manager, RemoteConnectionManager)
    assert isinstance(await _peer_route(address, None), RemoteConnectionManager)
    assert not caplog.records


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'configured, advertised, expected',
    [
        ('Proxy.Example', 'PROXY.example', 'proxy.example'),
        ('[FD00::10]', 'fd00:0:0:0:0:0:0:10', 'fd00::10'),
        ('fd00::10', '[FD00::10]', 'fd00::10'),
        (
            '::ffff:192.0.2.1',
            '::FFFF:c000:201',
            str(ipaddress.IPv6Address('::ffff:192.0.2.1')),
        ),
        ('[FE80::1%ethA]', 'fe80::1%ethA', 'fe80::1%ethA'),
        ('fe80::1%ethA', 'fe80::1%etha', None),
        ('fd00::10', '[[fd00::10]]', None),
        ('peer', '[peer]', None),
    ],
)
async def test_peer_proxy_host_matching(configured, advertised, expected):
    manager = await _peer_route('10.0.0.5', {(configured, 8080): 'secret'}, advertised)
    if expected is None:
        assert manager is None
    else:
        assert manager.peer_address == expected
        assert manager.proxy_port == 8080


def test_duplicate_peer_proxy_endpoint_rejected_at_startup():
    tokens = {('FD00::10', 8080): 'first', ('[fd00::10]', 8080): 'second'}
    with pytest.raises(ValueError, match='Duplicate peer proxy endpoint'):
        MessageServerHandler('local', 0, 0, peer_proxy_tokens=tokens)


@pytest.mark.parametrize('host', ['[peer]', '[fd00::10', 'fe80::1%eth0]'])
def test_invalid_peer_proxy_host_rejected_at_startup(host):
    with pytest.raises(ValueError, match='Invalid peer proxy host'):
        MessageServerHandler('local', 0, 0, peer_proxy_tokens={(host, 8080): 'secret'})


@pytest.mark.parametrize('token', ['', 'one\r\ntwo', 'one two'])
def test_invalid_peer_token_rejected_at_startup(token):
    with pytest.raises(ValueError, match='peer proxy token'):
        MessageServerHandler('local', 0, 0, peer_proxy_tokens={('peer', 8080): token})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'status_line, error',
    [
        (b'HTTP/1.1 200 OK', None),
        (b'HTTP/1.0 200 Connection established', None),
        (b'HTTP/1.1 200', None),
        (b'HTTP/1.0 200\t', None),
        (b'HTTP/1.1 403 access:secret', '403'),
        (b'HTTP/1.0 407', '407'),
        (b'HTTP/1.1 2000', 'Invalid peer proxy response'),
        (b'HTTP/1.1 200OK', 'Invalid peer proxy response'),
        (b'HTTP/1.2 200 OK', 'Invalid peer proxy response'),
    ],
)
async def test_peer_proxy_response_boundary(monkeypatch, caplog, status_line, error):
    """Preserve the first tunnel bytes and never relay a reflected credential."""
    manager = await _peer_route('10.0.0.5', {('peer', 8080): 'access:secret'})
    reader = asyncio.StreamReader()
    reader.feed_data(status_line + b'\r\nX-Info: access:secret\r\n\r\nping')
    reader.feed_eof()
    writer = MagicMock(drain=AsyncMock(), wait_closed=AsyncMock())
    monkeypatch.setattr(
        asyncio, 'open_connection', AsyncMock(return_value=(reader, writer))
    )

    target = 'tcp://10.0.0.5:10150'
    if error is None:
        connection = await manager.connect(target)
        assert await connection.read(4) == b'ping'
        await connection.close()
    else:
        with pytest.raises(ConnectionError, match=error) as exc:
            await manager.connect(target)
        assert 'access:secret' not in str(exc.value)
    assert 'access:secret' not in caplog.text
    writer.close.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', [ConnectionError, asyncio.CancelledError])
async def test_peer_proxy_cleanup_preserves_handshake_failure(monkeypatch, failure):
    manager = await _peer_route('10.0.0.5', {('peer', 8080): 'secret'})
    original = failure('handshake failed')
    reader = AsyncMock()
    reader.readuntil.side_effect = original
    writer = MagicMock(
        drain=AsyncMock(), wait_closed=AsyncMock(side_effect=BrokenPipeError)
    )
    monkeypatch.setattr(
        asyncio, 'open_connection', AsyncMock(return_value=(reader, writer))
    )

    with pytest.raises(failure) as exc:
        await manager.connect('tcp://10.0.0.5:10150')
    assert exc.value is original
    writer.close.assert_called_once()
    writer.wait_closed.assert_awaited_once()


_MALFORMED_CONNECT_TARGETS = [
    '10.0.0.5:10150/bad',
    '10.0.0.5:10150?q=1',
    '10.0.0.5:10150#frag',
    'user@10.0.0.5:10150',
    ':10150',
    '10.0.0.5:',
    '10.0.0.5:99999',
    'fd00::10:10150',
    '[fd00::10]x:10150',
]


@pytest.mark.asyncio
@pytest.mark.parametrize('target', _MALFORMED_CONNECT_TARGETS)
async def test_malformed_connect_target_is_rejected_before_route_lookup(
    monkeypatch, target
):
    reader = asyncio.StreamReader()
    reader.feed_data(f'CONNECT {target} HTTP/1.1\r\n\r\n'.encode())
    reader.feed_eof()
    connection = MagicMock(send_error=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(
        proxy_server_module, 'AsyncIOConnection', lambda **kwargs: connection
    )
    getter = MagicMock()
    proxy = HTTPSProxyServer('127.0.0.1', 0, getter)
    await proxy._handle_client(reader, MagicMock())

    getter.assert_not_called()
    assert connection.send_error.call_args.args[0] == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('target', 'tunnel_target'),
    [
        ('10.0.0.5:10150', 'tcp://10.0.0.5:10150'),
        ('10.0.0.5', 'tcp://10.0.0.5:443'),
        ('[fd00::10]:10150', 'tcp://[fd00::10]:10150'),
        ('[fd00::10]', 'tcp://[fd00::10]:443'),
    ]
    + [(target, None) for target in _MALFORMED_CONNECT_TARGETS],
)
async def test_connect_tunnels_only_to_a_host_and_port(target, tunnel_target):
    client = MagicMock(send_error=AsyncMock())
    manager = MagicMock(connect=AsyncMock(side_effect=OSError('unreachable')))
    await _handle_connect(client, target, manager)

    if tunnel_target is None:
        manager.connect.assert_not_awaited()
        client.send_error.assert_awaited_once_with(400, 'Invalid CONNECT target')
    else:
        manager.connect.assert_awaited_once_with(tunnel_target)


@pytest.mark.parametrize(
    'host',
    ['10.0.0.5', 'fd00::10', 'fe80::1%eth0', '[fd00::10]', 'worker-1', 'not:an:ip'],
)
def test_tunnel_url_host_follows_format_url_host(host):
    assert _url_host(host) == format_url_host(host)


@pytest.mark.asyncio
async def test_connect_disabled_returns_405_after_authentication(monkeypatch):
    async def _run(auth_result):
        reader = asyncio.StreamReader()
        reader.feed_data(
            b'CONNECT 10.0.0.2:18080 HTTP/1.1\r\n'
            b'Host: 10.0.0.2:18080\r\n'
            b'Proxy-Authorization: Bearer tok\r\n\r\n'
        )
        reader.feed_eof()
        connection = MagicMock(send_error=AsyncMock(), close=AsyncMock())
        monkeypatch.setattr(
            proxy_server_module, 'AsyncIOConnection', lambda **kwargs: connection
        )
        resolver = MagicMock(return_value=(uuid.uuid4(), object()))
        authorizer = AsyncMock()
        proxy = HTTPSProxyServer(
            '127.0.0.1',
            0,
            connection_manager_resolver=resolver,
            authenticator=AsyncMock(return_value=auth_result),
            target_authorizer=authorizer,
            allow_connect=False,
        )
        await proxy._handle_client(reader, MagicMock())
        return connection.send_error.call_args.args[0], resolver, authorizer

    unauth_status, unauth_resolver, unauth_authorizer = await _run(None)
    assert unauth_status == 401
    unauth_resolver.assert_not_called()
    unauth_authorizer.assert_not_awaited()

    auth_status, auth_resolver, auth_authorizer = await _run(object())
    assert auth_status == 405
    auth_resolver.assert_not_called()
    auth_authorizer.assert_not_awaited()


@pytest.mark.asyncio
async def test_target_authorizer_runs_before_missing_tunnel_502(monkeypatch):
    reader = asyncio.StreamReader()
    reader.feed_data(
        b'GET http://10.0.0.99:18080/ HTTP/1.1\r\n'
        b'Host: 10.0.0.99:18080\r\n'
        b'Proxy-Authorization: Bearer tok\r\n\r\n'
    )
    reader.feed_eof()
    connection = MagicMock(send_error=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(
        proxy_server_module, 'AsyncIOConnection', lambda **kwargs: connection
    )
    authorizer = AsyncMock(side_effect=HTTPException(status_code=403, detail='Denied'))
    proxy = HTTPSProxyServer(
        '127.0.0.1',
        0,
        connection_manager_resolver=MagicMock(return_value=(None, None)),
        authenticator=AsyncMock(return_value=object()),
        target_authorizer=authorizer,
        allow_connect=False,
    )
    await proxy._handle_client(reader, MagicMock())

    authorizer.assert_awaited_once()
    assert connection.send_error.call_args.args[0] == 403


class _FakeExecResult:
    def __init__(self, rows):
        self._rows = list(rows)

    def first(self):
        return self._rows[0] if self._rows else None

    def all(self):
        return list(self._rows)


class _FakeProxyAuthSession:
    def __init__(self, workers, clusters, instances=()):
        self._workers = list(workers)
        self._clusters = {c.id: c for c in clusters}
        self._instances = list(instances)

    async def exec(self, stmt):
        sql = str(stmt)
        if 'FROM model_instances' in sql:
            params = stmt.compile().params
            cluster_values = [
                v for k, v in params.items() if 'cluster_id' in k and v is not None
            ]
            matched = [
                inst
                for inst in self._instances
                if inst.deleted_at is None
                and (not cluster_values or inst.cluster_id in cluster_values)
            ]
            return _FakeExecResult(matched)
        if 'FROM workers' in sql:
            # Match by worker_uuid parameter when present in the compiled statement.
            params = stmt.compile().params
            uuid_values = [
                v for k, v in params.items() if 'worker_uuid' in k and v is not None
            ]
            matched = [
                w
                for w in self._workers
                if w.deleted_at is None
                and (not uuid_values or w.worker_uuid in uuid_values)
            ]
            return _FakeExecResult(matched)
        raise AssertionError(f'Unexpected query: {sql}')


@pytest.mark.asyncio
async def test_authorize_proxy_request_target_enforces_principal_and_port_binding(
    monkeypatch,
):
    worker_a_uuid = str(uuid.uuid4())
    worker_b_uuid = str(uuid.uuid4())

    cluster_a = SimpleNamespace(id=1, system_principal_id=101)
    cluster_b = SimpleNamespace(id=2, system_principal_id=102)
    worker_a = SimpleNamespace(
        id=11,
        cluster_id=1,
        system_principal_id=201,
        worker_uuid=worker_a_uuid,
        ip='10.0.1.10',
        advertise_address=None,
        port=10150,
        deleted_at=None,
    )
    worker_b = SimpleNamespace(
        id=12,
        cluster_id=2,
        system_principal_id=202,
        worker_uuid=worker_b_uuid,
        ip='fd00::20',
        advertise_address=None,
        port=10150,
        deleted_at=None,
    )
    deleted_worker = SimpleNamespace(
        id=13,
        cluster_id=1,
        system_principal_id=203,
        worker_uuid=str(uuid.uuid4()),
        ip='10.0.1.13',
        advertise_address=None,
        port=10150,
        deleted_at='2026-01-01T00:00:00Z',
    )
    instance_b = SimpleNamespace(
        id=50,
        cluster_id=2,
        worker_id=12,
        port=40001,
        ports=[40001, 40002],
        named_ports={
            'management': PortBand(base=41010, count=2),
            'encoder_bootstrap': PortBand(base=41020, count=1),
        },
        distributed_servers=SimpleNamespace(
            subordinate_workers=[SimpleNamespace(worker_id=12, ports=[41030])],
            workloads=[
                SimpleNamespace(
                    worker_id=12,
                    component=SimpleNamespace(api_port=41040, metrics_port=41041),
                    dp_rank_placements=[SimpleNamespace(api_port=41042)],
                )
            ],
        ),
        deleted_at=None,
    )

    deleted_instance_b = SimpleNamespace(
        id=51,
        cluster_id=2,
        worker_id=12,
        port=42001,
        ports=[42001],
        named_ports=None,
        distributed_servers=None,
        deleted_at='2026-01-01T00:00:00Z',
    )
    foreign_cluster_instance = SimpleNamespace(
        id=52,
        cluster_id=1,
        worker_id=12,
        port=42002,
        ports=[42002],
        named_ports=None,
        distributed_servers=None,
        deleted_at=None,
    )

    fake_session = _FakeProxyAuthSession(
        workers=[worker_a, worker_b, deleted_worker],
        clusters=[cluster_a, cluster_b],
        instances=[instance_b, deleted_instance_b, foreign_cluster_instance],
    )

    @asynccontextmanager
    async def _fake_async_session():
        yield fake_session

    async def _worker_one_by_field(_session, field, value):
        assert field == 'system_principal_id'
        for w in (worker_a, worker_b, deleted_worker):
            if w.system_principal_id == value:
                return w
        return None

    async def _cluster_one_by_id(_session, cluster_id, refresh=False):
        return fake_session._clusters.get(cluster_id)

    monkeypatch.setattr(gateway_utils, 'async_session', _fake_async_session)
    monkeypatch.setattr(
        Worker, 'one_by_field', AsyncMock(side_effect=_worker_one_by_field)
    )
    monkeypatch.setattr(Cluster, 'one_by_id', AsyncMock(side_effect=_cluster_one_by_id))

    principal_cluster_a = SimpleNamespace(
        id=101, kind=PrincipalType.SYSTEM, cluster=cluster_a, worker=None
    )
    principal_cluster_b = SimpleNamespace(
        id=102, kind=PrincipalType.SYSTEM, cluster=cluster_b, worker=None
    )
    principal_worker_a = SimpleNamespace(
        id=201, kind=PrincipalType.SYSTEM, cluster=None, worker=worker_a
    )
    principal_worker_b = SimpleNamespace(
        id=202, kind=PrincipalType.SYSTEM, cluster=None, worker=worker_b
    )
    principal_deleted_worker = SimpleNamespace(
        id=203, kind=PrincipalType.SYSTEM, cluster=None, worker=deleted_worker
    )
    principal_unlinked = SimpleNamespace(
        id=299, kind=PrincipalType.SYSTEM, cluster=None, worker=None
    )

    # Derived gateway token may reach any HTTP tunnel target (Prometheus scrapes),
    # but is rejected on model-header routed targets.
    await gateway_utils.authorize_proxy_request_target(
        ProxyAuthContext(is_gateway=True),
        ProxyTarget(
            method='GET',
            host='fd00::20',
            port=10151,
            client_id=uuid.UUID(worker_b_uuid),
            routed_by_header=False,
            has_tunnel=True,
        ),
    )
    with pytest.raises(HTTPException) as exc_info:
        await gateway_utils.authorize_proxy_request_target(
            ProxyAuthContext(is_gateway=True),
            ProxyTarget(
                method='POST',
                host='fd00::20',
                port=40001,
                client_id=uuid.UUID(worker_b_uuid),
                routed_by_header=True,
                has_tunnel=True,
            ),
        )
    assert exc_info.value.status_code == 403

    # Cluster registration tokens are rejected on non-model requests, both
    # cross-tenant and within their own cluster.
    for cluster_principal, target_host, target_uuid in (
        (principal_cluster_a, 'fd00::20', worker_b_uuid),
        (principal_cluster_a, '10.0.1.10', worker_a_uuid),
        (principal_cluster_b, 'fd00::20', worker_b_uuid),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await gateway_utils.authorize_proxy_request_target(
                ProxyAuthContext(is_gateway=False, principal=cluster_principal),
                ProxyTarget(
                    method='GET',
                    host=target_host,
                    port=18080,
                    client_id=uuid.UUID(target_uuid),
                    routed_by_header=False,
                    has_tunnel=True,
                ),
            )
        assert exc_info.value.status_code == 403

    # CONNECT is rejected for any non-gateway credential even if allowed by the proxy.
    with pytest.raises(HTTPException) as exc_info:
        await gateway_utils.authorize_proxy_request_target(
            ProxyAuthContext(is_gateway=False, principal=principal_worker_b),
            ProxyTarget(
                method='CONNECT',
                host='fd00::20',
                port=10150,
                client_id=uuid.UUID(worker_b_uuid),
                routed_by_header=False,
                has_tunnel=True,
            ),
        )
    assert exc_info.value.status_code == 403

    # Worker A cannot reach Worker B, even on Worker B's management port.
    with pytest.raises(HTTPException) as exc_info:
        await gateway_utils.authorize_proxy_request_target(
            ProxyAuthContext(is_gateway=False, principal=principal_worker_a),
            ProxyTarget(
                method='GET',
                host='fd00::20',
                port=10150,
                client_id=uuid.UUID(worker_b_uuid),
                routed_by_header=False,
                has_tunnel=True,
            ),
        )
    assert exc_info.value.status_code == 403

    # Worker A cannot reach a tunnel owned by another worker even when the IP matches
    # (private-IP collision) or when a tunnel exists without a bound client_id.
    for collision_client_id in (uuid.UUID(worker_b_uuid), None):
        with pytest.raises(HTTPException) as exc_info:
            await gateway_utils.authorize_proxy_request_target(
                ProxyAuthContext(is_gateway=False, principal=principal_worker_a),
                ProxyTarget(
                    method='GET',
                    host='10.0.1.10',
                    port=10150,
                    client_id=collision_client_id,
                    routed_by_header=False,
                    has_tunnel=True,
                ),
            )
        assert exc_info.value.status_code == 403

    # Worker A probing an unconnected foreign IP is denied with 403 (not 502).
    with pytest.raises(HTTPException) as exc_info:
        await gateway_utils.authorize_proxy_request_target(
            ProxyAuthContext(is_gateway=False, principal=principal_worker_a),
            ProxyTarget(
                method='GET',
                host='10.9.9.9',
                port=10150,
                client_id=None,
                routed_by_header=False,
                has_tunnel=False,
            ),
        )
    assert exc_info.value.status_code == 403

    # Worker A targeting its own disconnected tunnel passes authorizer so the
    # proxy can report 502 Bad Gateway.
    await gateway_utils.authorize_proxy_request_target(
        ProxyAuthContext(is_gateway=False, principal=principal_worker_a),
        ProxyTarget(
            method='GET',
            host='10.0.1.10',
            port=10150,
            client_id=None,
            routed_by_header=False,
            has_tunnel=False,
        ),
    )

    # Worker B may reach its own management port and scheduled instance ports
    # (including equivalent IPv6 spellings), but not arbitrary, deleted, or
    # foreign-cluster instance ports.
    for allowed_port in (10150, 40001, 40002, 41010, 41011, 41020, 41030, 41040, 41042):
        await gateway_utils.authorize_proxy_request_target(
            ProxyAuthContext(is_gateway=False, principal=principal_worker_b),
            ProxyTarget(
                method='GET',
                host='FD00:0:0:0:0:0:0:20',
                port=allowed_port,
                client_id=uuid.UUID(worker_b_uuid),
                routed_by_header=False,
                has_tunnel=True,
            ),
        )

    for denied_port in (18080, 42001, 42002):
        with pytest.raises(HTTPException) as exc_info:
            await gateway_utils.authorize_proxy_request_target(
                ProxyAuthContext(is_gateway=False, principal=principal_worker_b),
                ProxyTarget(
                    method='GET',
                    host='fd00::20',
                    port=denied_port,
                    client_id=uuid.UUID(worker_b_uuid),
                    routed_by_header=False,
                    has_tunnel=True,
                ),
            )
        assert exc_info.value.status_code == 403

    # Deleted worker and unlinked SYSTEM principals are rejected.
    for bad_principal in (principal_deleted_worker, principal_unlinked):
        with pytest.raises(HTTPException) as exc_info:
            await gateway_utils.authorize_proxy_request_target(
                ProxyAuthContext(is_gateway=False, principal=bad_principal),
                ProxyTarget(
                    method='GET',
                    host='10.0.1.13',
                    port=10150,
                    client_id=uuid.UUID(deleted_worker.worker_uuid),
                    routed_by_header=False,
                    has_tunnel=True,
                ),
            )
        assert exc_info.value.status_code == 403

    # Model-routed requests verify the matched tunnel belongs to the caller's
    # cluster or worker, and fail closed if a tunnel exists without client_id.
    for allowed_principal in (principal_cluster_b, principal_worker_b):
        await gateway_utils.authorize_proxy_request_target(
            ProxyAuthContext(is_gateway=False, principal=allowed_principal),
            ProxyTarget(
                method='POST',
                host='fd00::20',
                port=40001,
                client_id=uuid.UUID(worker_b_uuid),
                routed_by_header=True,
                has_tunnel=True,
            ),
        )
        await gateway_utils.authorize_proxy_request_target(
            ProxyAuthContext(is_gateway=False, principal=allowed_principal),
            ProxyTarget(
                method='POST',
                host='fd00::20',
                port=40001,
                client_id=None,
                routed_by_header=True,
                has_tunnel=False,
            ),
        )

    for bad_principal, bad_client_id in (
        (principal_cluster_a, uuid.UUID(worker_b_uuid)),
        (principal_worker_a, uuid.UUID(worker_b_uuid)),
        (principal_worker_b, uuid.UUID(worker_a_uuid)),
        (principal_cluster_b, None),
        (principal_worker_b, None),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await gateway_utils.authorize_proxy_request_target(
                ProxyAuthContext(is_gateway=False, principal=bad_principal),
                ProxyTarget(
                    method='POST',
                    host='fd00::20',
                    port=40001,
                    client_id=bad_client_id,
                    routed_by_header=True,
                    has_tunnel=True,
                ),
            )
        assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_proxy_server_blocks_cross_tenant_connect_and_uri_routing(monkeypatch):
    """End-to-end check over HTTPSProxyServer + MessageServerHandler with production authz."""
    worker_b_uuid = uuid.uuid4()
    cluster_a = SimpleNamespace(id=1, system_principal_id=101)
    cluster_b = SimpleNamespace(id=2, system_principal_id=102)
    worker_b = SimpleNamespace(
        id=12,
        cluster_id=2,
        system_principal_id=202,
        worker_uuid=str(worker_b_uuid),
        ip='127.0.0.1',
        advertise_address=None,
        port=0,
        deleted_at=None,
    )

    async def handle_target(reader, writer):
        await reader.read(4096)
        writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK')
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    allowed_server = await asyncio.start_server(handle_target, '127.0.0.1', 0)
    forbidden_server = await asyncio.start_server(handle_target, '127.0.0.1', 0)
    allowed_port = allowed_server.sockets[0].getsockname()[1]
    forbidden_port = forbidden_server.sockets[0].getsockname()[1]
    worker_b.port = allowed_port

    fake_session = _FakeProxyAuthSession(
        workers=[worker_b], clusters=[cluster_a, cluster_b], instances=[]
    )

    @asynccontextmanager
    async def _fake_async_session():
        yield fake_session

    monkeypatch.setattr(gateway_utils, 'async_session', _fake_async_session)
    monkeypatch.setattr(
        Worker,
        'one_by_field',
        AsyncMock(
            side_effect=lambda _s, _f, v: (
                worker_b if v == worker_b.system_principal_id else None
            )
        ),
    )
    monkeypatch.setattr(
        Cluster,
        'one_by_id',
        AsyncMock(
            side_effect=lambda _s, cid, refresh=False: fake_session._clusters.get(cid)
        ),
    )

    tokens = {
        'Bearer cluster-a-token': ProxyAuthContext(
            is_gateway=False,
            principal=SimpleNamespace(
                id=101, kind=PrincipalType.SYSTEM, cluster=cluster_a, worker=None
            ),
        ),
        'Bearer worker-b-token': ProxyAuthContext(
            is_gateway=False,
            principal=SimpleNamespace(
                id=202, kind=PrincipalType.SYSTEM, cluster=None, worker=worker_b
            ),
        ),
        'Bearer gateway-token': ProxyAuthContext(is_gateway=True),
    }

    async def _auth(headers):
        cred = headers.get('proxy-authorization') or headers.get('authorization')
        return tokens.get(cred)

    message_handler = MessageServerHandler(
        listen_address='127.0.0.1', listen_port=0, proxy_port=0
    )
    ws_server, ws_task, ws_port = await start_websocket_server(
        message_handler, '127.0.0.1', 0
    )
    proxy_server = HTTPSProxyServer(
        host='127.0.0.1',
        port=0,
        connection_manager_resolver=message_handler.resolve_connection_manager,
        authenticator=_auth,
        target_authorizer=gateway_utils.authorize_proxy_request_target,
        allow_connect=False,
    )
    proxy_task = asyncio.create_task(proxy_server.start())
    await asyncio.sleep(0.3)
    proxy_host, proxy_port = proxy_server.server.sockets[0].getsockname()[:2]

    client = MessageClient(
        server_endpoint=f'ws://127.0.0.1:{ws_port}',
        client_id=worker_b_uuid,
        cidrs=['127.0.0.1/32'],
    )
    client_task = asyncio.create_task(client.run())
    await asyncio.sleep(0.3)

    async def _send(raw: bytes) -> bytes:
        r, w = await asyncio.open_connection(proxy_host, proxy_port)
        w.write(raw)
        await w.drain()
        data = await asyncio.wait_for(r.read(4096), timeout=5.0)
        w.close()
        await w.wait_closed()
        return data

    try:
        # Cluster A CONNECT to Cluster B's worker -> 405 Method Not Allowed.
        resp = await _send(
            f'CONNECT 127.0.0.1:{forbidden_port} HTTP/1.1\r\n'
            f'Host: 127.0.0.1:{forbidden_port}\r\n'
            f'Proxy-Authorization: Bearer cluster-a-token\r\n\r\n'.encode()
        )
        assert resp.startswith(b'HTTP/1.1 405 ')

        # Cluster A URI-routed HTTP to Cluster B's worker -> 403 Forbidden.
        resp = await _send(
            f'GET http://127.0.0.1:{forbidden_port}/ HTTP/1.1\r\n'
            f'Host: 127.0.0.1:{forbidden_port}\r\n'
            f'Proxy-Authorization: Bearer cluster-a-token\r\n\r\n'.encode()
        )
        assert resp.startswith(b'HTTP/1.1 403 ')

        # Worker B URI-routed HTTP to an arbitrary host port -> 403 Forbidden.
        resp = await _send(
            f'GET http://127.0.0.1:{forbidden_port}/ HTTP/1.1\r\n'
            f'Host: 127.0.0.1:{forbidden_port}\r\n'
            f'Authorization: Bearer worker-b-token\r\n\r\n'.encode()
        )
        assert resp.startswith(b'HTTP/1.1 403 ')

        # Worker B URI-routed HTTP to its own worker port -> 200 OK.
        resp = await _send(
            f'GET http://127.0.0.1:{allowed_port}/healthz HTTP/1.1\r\n'
            f'Host: 127.0.0.1:{allowed_port}\r\n'
            f'Authorization: Bearer worker-b-token\r\n\r\n'.encode()
        )
        assert resp.startswith(b'HTTP/1.1 200 ')

        # Derived gateway token URI-routed HTTP -> 200 OK.
        resp = await _send(
            f'GET http://127.0.0.1:{forbidden_port}/metrics HTTP/1.1\r\n'
            f'Host: 127.0.0.1:{forbidden_port}\r\n'
            f'Authorization: Bearer gateway-token\r\n\r\n'.encode()
        )
        assert resp.startswith(b'HTTP/1.1 200 ')
    finally:
        client_task.cancel()
        try:
            await client_task
        except asyncio.CancelledError:
            pass
        proxy_task.cancel()
        try:
            await proxy_task
        except asyncio.CancelledError:
            pass
        await proxy_server.stop()
        allowed_server.close()
        await allowed_server.wait_closed()
        forbidden_server.close()
        await forbidden_server.wait_closed()
        await stop_websocket_server(ws_server, ws_task)


def test_server_wires_proxy_server_with_target_authorization(monkeypatch):
    captured = {}

    class _CapturingProxy:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def start(self):
            return 'proxy-coro'

    monkeypatch.setattr(server_module, 'HTTPSProxyServer', _CapturingProxy)
    created = []
    fake_server = SimpleNamespace(
        _config=SimpleNamespace(
            get_proxy_listen_address=lambda: '0.0.0.0',
            get_proxy_port=lambda: 30079,
        ),
        _create_async_task=lambda coro: created.append(coro),
    )
    handler = MagicMock()
    app = SimpleNamespace(state=SimpleNamespace(message_server_handler=handler))

    server_module.Server._start_proxy_servers(fake_server, app)

    assert 'connection_manager_getter' not in captured
    assert captured['connection_manager_resolver'] is handler.resolve_connection_manager
    assert captured['authenticator'] is resolve_proxy_request_auth
    assert captured['header_router'] is resolve_instance_address_from_model_header
    assert captured['target_authorizer'] is authorize_proxy_request_target
    assert captured['allow_connect'] is False
    assert created == ['proxy-coro']


@pytest.mark.asyncio
async def test_http_explicit_port_zero_is_rejected_with_400(monkeypatch):
    reader = asyncio.StreamReader()
    reader.feed_data(
        b'GET http://10.0.1.10:0/healthz HTTP/1.1\r\n' b'Host: 10.0.1.10:0\r\n\r\n'
    )
    reader.feed_eof()
    connection = MagicMock(send_error=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(
        proxy_server_module, 'AsyncIOConnection', lambda **kwargs: connection
    )
    resolver = MagicMock()
    proxy = HTTPSProxyServer(
        '127.0.0.1', 0, connection_manager_resolver=resolver, allow_connect=False
    )
    await proxy._handle_client(reader, MagicMock())

    resolver.assert_not_called()
    assert connection.send_error.call_args.args[0] == 400


@pytest.mark.asyncio
async def test_target_authorizer_fails_closed_when_getter_returns_tunnel_without_client_id(
    monkeypatch,
):
    worker_a = SimpleNamespace(
        id=11,
        cluster_id=1,
        system_principal_id=201,
        worker_uuid=str(uuid.uuid4()),
        ip='10.0.1.10',
        advertise_address=None,
        port=10150,
        deleted_at=None,
    )
    fake_session = _FakeProxyAuthSession(workers=[worker_a], clusters=[])

    @asynccontextmanager
    async def _fake_async_session():
        yield fake_session

    monkeypatch.setattr(gateway_utils, 'async_session', _fake_async_session)
    monkeypatch.setattr(Worker, 'one_by_field', AsyncMock(return_value=worker_a))

    reader = asyncio.StreamReader()
    reader.feed_data(
        b'GET http://10.0.1.10:10150/healthz HTTP/1.1\r\n'
        b'Host: 10.0.1.10:10150\r\n\r\n'
    )
    reader.feed_eof()
    connection = MagicMock(send_error=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(
        proxy_server_module, 'AsyncIOConnection', lambda **kwargs: connection
    )
    forward = AsyncMock()
    monkeypatch.setattr(proxy_server_module, '_handle_http', forward)

    principal_worker_a = SimpleNamespace(
        id=201, kind=PrincipalType.SYSTEM, cluster=None, worker=worker_a
    )
    proxy = HTTPSProxyServer(
        '127.0.0.1',
        0,
        connection_manager_getter=MagicMock(return_value=object()),
        authenticator=AsyncMock(
            return_value=ProxyAuthContext(
                is_gateway=False, principal=principal_worker_a
            )
        ),
        target_authorizer=gateway_utils.authorize_proxy_request_target,
        allow_connect=False,
    )
    await proxy._handle_client(reader, MagicMock())

    forward.assert_not_awaited()
    assert connection.send_error.call_args.args[0] == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('routed_by_header', 'expected_status'),
    [
        (True, 503),
        (False, 502),
    ],
)
async def test_missing_connection_manager_status_depends_on_model_routing(
    monkeypatch, routed_by_header, expected_status
):
    reader = asyncio.StreamReader()
    reader.feed_data(
        b'POST http://10.0.0.99:40001/v1/chat/completions HTTP/1.1\r\n'
        b'Host: 10.0.0.99:40001\r\n\r\n'
    )
    reader.feed_eof()
    connection = MagicMock(send_error=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(
        proxy_server_module, 'AsyncIOConnection', lambda **kwargs: connection
    )
    header_router = AsyncMock(
        return_value=('10.0.0.99', 40001) if routed_by_header else (None, 0)
    )
    proxy = HTTPSProxyServer(
        '127.0.0.1',
        0,
        connection_manager_resolver=MagicMock(return_value=(None, None)),
        header_router=header_router,
        allow_connect=False,
    )
    await proxy._handle_client(reader, MagicMock())

    assert connection.send_error.call_args.args[0] == expected_status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('routed_by_header', 'expected_status'),
    [
        (True, 503),
        (False, 502),
    ],
)
async def test_connect_and_initial_send_errors_status_depends_on_model_routing(
    monkeypatch, routed_by_header, expected_status
):
    async def _run(manager):
        reader = asyncio.StreamReader()
        reader.feed_data(
            b'POST http://10.0.0.99:40001/v1/chat/completions HTTP/1.1\r\n'
            b'Host: 10.0.0.99:40001\r\n\r\n'
        )
        reader.feed_eof()
        connection = MagicMock(send_error=AsyncMock(), close=AsyncMock())
        monkeypatch.setattr(
            proxy_server_module, 'AsyncIOConnection', lambda **kwargs: connection
        )
        header_router = AsyncMock(
            return_value=('10.0.0.99', 40001) if routed_by_header else (None, 0)
        )
        proxy = HTTPSProxyServer(
            '127.0.0.1',
            0,
            connection_manager_resolver=MagicMock(return_value=(uuid.uuid4(), manager)),
            header_router=header_router,
            allow_connect=False,
        )
        await proxy._handle_client(reader, MagicMock())
        return connection.send_error.call_args.args[0]

    connect_fail_manager = MagicMock(
        connect=AsyncMock(side_effect=ConnectionError('WebSocket closed'))
    )
    assert await _run(connect_fail_manager) == expected_status

    broken_tunnel_conn = MagicMock(
        write=AsyncMock(side_effect=RuntimeError('socket closed')),
        close=AsyncMock(),
    )
    initial_send_fail_manager = MagicMock(
        connect=AsyncMock(return_value=broken_tunnel_conn)
    )
    assert await _run(initial_send_fail_manager) == expected_status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('method', 'routed_by_header'),
    [
        ('POST', True),
        ('HEAD', True),
        ('POST', False),
    ],
)
async def test_upstream_eof_before_headers_returns_503_for_model_routed_requests(
    monkeypatch, method, routed_by_header
):
    reader = asyncio.StreamReader()
    reader.feed_data(
        f'{method} http://10.0.0.99:40001/v1/chat/completions HTTP/1.1\r\n'
        f'Host: 10.0.0.99:40001\r\n\r\n'.encode()
    )
    reader.feed_eof()
    written = bytearray()

    async def _write(data: bytes) -> None:
        written.extend(data)

    client_conn = MagicMock(
        read=AsyncMock(return_value=b''),
        write=AsyncMock(side_effect=_write),
        send_error=AsyncMock(),
        close=AsyncMock(),
    )
    monkeypatch.setattr(
        proxy_server_module, 'AsyncIOConnection', lambda **kwargs: client_conn
    )
    remote_conn = MagicMock(
        write=AsyncMock(),
        read=AsyncMock(return_value=b''),
        close=AsyncMock(),
    )
    manager = MagicMock(connect=AsyncMock(return_value=remote_conn))
    header_router = AsyncMock(
        return_value=('10.0.0.99', 40001) if routed_by_header else (None, 0)
    )
    proxy = HTTPSProxyServer(
        '127.0.0.1',
        0,
        connection_manager_resolver=MagicMock(return_value=(uuid.uuid4(), manager)),
        header_router=header_router,
        allow_connect=False,
    )
    await proxy._handle_client(reader, MagicMock())

    if routed_by_header:
        raw = bytes(written)
        assert raw.startswith(b'HTTP/1.1 503 Service Unavailable\r\n')
        head, body = raw.split(b'\r\n\r\n', 1)
        assert head
        if method == 'HEAD':
            assert body == b''
        else:
            assert body != b''
    else:
        assert bytes(written) == b''
