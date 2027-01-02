"""Regression tests for 1xx interim responses and Connection: close framing in HTTPSProxyServer."""

import asyncio
import uuid

import httpx
import pytest

from gpustack.websocket_proxy.message_client import MessageClient
from gpustack.websocket_proxy.message_server import MessageServerHandler
from gpustack.websocket_proxy.proxy_server import (
    HTTPSProxyServer,
    StallPolicy,
    wait_for_complete_response,
)
from tests.websocket_proxy.server_helper import (
    start_websocket_server,
    stop_websocket_server,
)
from tests.websocket_proxy.test_stall_detection import RecordingClient, ScriptedRemote


def _policy(total_timeout: float = 5.0) -> StallPolicy:
    return StallPolicy(
        ttft_timeout=0.4,
        idle_timeout=0.2,
        total_timeout=total_timeout,
        error_body=b'{"error":{"message":"stalled"}}',
        error_sse=b'data: {"error":{"message":"stalled"}}\n\ndata: [DONE]\n\n',
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("coalesced", [False, True])
async def test_interim_100_continue_preceding_chunked_response_preserves_final_framing(
    coalesced: bool,
):
    """An interim 100 Continue response must not replace the final 200 OK head,
    so chunked framing terminates on 0\\r\\n\\r\\n instead of hanging until EOF."""
    interim = b"HTTP/1.1 100 Continue\r\n\r\n"
    final_head = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Connection: keep-alive\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
    )
    chunked_body = b"b\r\ndata: one\n\n\r\n0\r\n\r\n"

    if coalesced:
        steps = [(0, interim + final_head + chunked_body), (0, None)]
    else:
        steps = [(0, interim), (0, final_head), (0, chunked_body), (0, None)]

    remote = ScriptedRemote(steps)
    client = RecordingClient()
    await asyncio.wait_for(
        wait_for_complete_response(
            remote,
            client,
            stall_policy=_policy(),
            close_connection=True,
        ),
        timeout=1.5,
    )

    assert client.closed
    assert client.body.startswith(interim + b"HTTP/1.1 200 OK\r\n")
    assert b"Connection: close\r\n" in client.body
    assert b"Connection: keep-alive" not in client.body
    assert client.body.endswith(chunked_body)
    assert b"stalled" not in client.body


@pytest.mark.asyncio
async def test_interim_100_continue_followed_by_pre_body_stall_returns_504():
    """Forwarding 100 Continue must keep the final 200 OK head buffered until the
    first body byte arrives so a pre-body stall still produces a 504 response."""
    interim = b"HTTP/1.1 100 Continue\r\n\r\n"
    sse_head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"

    remote = ScriptedRemote([(0, interim), (0, sse_head), (0, None)])
    client = RecordingClient()
    await wait_for_complete_response(
        remote,
        client,
        stall_policy=_policy(),
        close_connection=True,
    )

    assert client.writes[0] == interim
    assert b"HTTP/1.1 504 Gateway Timeout\r\n" in client.body
    assert b"HTTP/1.1 200 OK" not in client.body


@pytest.mark.asyncio
async def test_101_switching_protocols_flushes_head_immediately_and_relays_frames():
    """A 101 Switching Protocols response must be flushed immediately without
    rewriting Connection: Upgrade to Connection: close, then relay upgraded bytes."""
    upgrade_head = (
        b"HTTP/1.1 101 Switching Protocols\r\n"
        b"Upgrade: websocket\r\n"
        b"Connection: Upgrade\r\n\r\n"
    )
    remote = ScriptedRemote([(0, upgrade_head), (0.15, b"\x81\x02hi")])
    client = RecordingClient()
    await wait_for_complete_response(
        remote,
        client,
        stall_policy=_policy(),
        close_connection=True,
    )

    assert client.writes[0] == upgrade_head
    assert b"Connection: close" not in client.body
    assert client.body == upgrade_head + b"\x81\x02hi"


@pytest.mark.asyncio
async def test_http_proxy_signals_connection_close_to_pooled_clients():
    """HTTPSProxyServer closes each client TCP connection after one HTTP response,
    so relayed HTTP/1.1 responses must advertise Connection: close rather than
    upstream keep-alive headers."""
    message_handler = MessageServerHandler(
        listen_address="127.0.0.1",
        listen_port=0,
        proxy_port=0,
    )
    ws_server, ws_task, ws_port = await start_websocket_server(
        message_handler, "127.0.0.1", 0
    )

    proxy_server = HTTPSProxyServer(
        host="127.0.0.1",
        port=0,
        connection_manager_getter=message_handler.get_connection_manager_by_ip_in_cidr,
        authenticator=None,
    )
    proxy_task = asyncio.create_task(proxy_server.start())
    await asyncio.sleep(0.2)
    proxy_host, proxy_port = proxy_server.server.sockets[0].getsockname()[:2]

    async def upstream_keepalive_handler(reader, writer):
        try:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Connection: keep-alive\r\n"
                b"Keep-Alive: timeout=15\r\n"
                b"Content-Length: 11\r\n\r\n"
                b'{"ok":true}'
            )
            await writer.drain()
            await asyncio.sleep(0.2)
        except Exception:
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    upstream = await asyncio.start_server(upstream_keepalive_handler, "127.0.0.1", 0)
    upstream_port = upstream.sockets[0].getsockname()[1]

    tunnel_client = MessageClient(
        server_endpoint=f"ws://127.0.0.1:{ws_port}",
        client_id=uuid.uuid4(),
        cidrs=["127.0.0.1/32"],
    )
    client_task = asyncio.create_task(tunnel_client.run())
    await asyncio.sleep(0.3)

    try:
        async with httpx.AsyncClient(
            proxy=f"http://{proxy_host}:{proxy_port}",
            timeout=5.0,
        ) as http_client:
            for _ in range(3):
                resp = await http_client.get(
                    f"http://127.0.0.1:{upstream_port}/v1/models"
                )
                assert resp.status_code == 200
                assert resp.json() == {"ok": True}
                assert resp.headers.get("connection", "").lower() == "close"
                assert "keep-alive" not in {k.lower() for k in resp.headers.keys()}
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
        upstream.close()
        await upstream.wait_closed()
        await stop_websocket_server(ws_server, ws_task)
