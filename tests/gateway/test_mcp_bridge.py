import asyncio
from unittest.mock import AsyncMock

import pytest
from kubernetes_asyncio.client import ApiException
from tenacity import stop_after_attempt

from gpustack.gateway import utils
from gpustack.gateway.client.networking_higress_io_v1_api import (
    McpBridgeRegistry,
    NetworkingHigressIoV1Api,
)
from gpustack.gateway.utils import ensure_mcp_bridge


@pytest.mark.asyncio
async def test_concurrent_model_updates_preserve_other_bridge_entries():
    tunnel = "192.0.2.1:30079"
    chat = McpBridgeRegistry(name="model-1-1", domain="192.0.2.2:40002")
    embed = McpBridgeRegistry(name="model-2-2", domain="192.0.2.2:40003")
    rerank = McpBridgeRegistry(name="model-3-3", domain="192.0.2.2:40004")
    proxy = {"name": "provider-1", "serverPort": 8080}
    bridge = {
        "spec": {
            "registries": [
                {"name": chat.name, "domain": tunnel},
                {"name": embed.name, "domain": tunnel},
                rerank.model_dump(exclude_none=True),
            ],
            "proxies": [proxy],
        }
    }

    async def read(namespace, name):
        # Two reads can see the same snapshot before either replacement lands.
        snapshot = bridge
        await asyncio.sleep(0)
        return snapshot

    async def replace(namespace, name, body):
        nonlocal bridge
        await asyncio.sleep(0)
        bridge = body.model_dump(exclude_none=True)

    async def update(registry):
        client = AsyncMock(spec=NetworkingHigressIoV1Api)
        client.get_mcpbridge.side_effect = read
        client.edit_mcpbridge.side_effect = replace
        await ensure_mcp_bridge(client, "gateway", "default", [registry])

    await asyncio.gather(update(chat), update(embed))
    assert bridge["spec"]["registries"] == [
        reg.model_dump(exclude_none=True) for reg in (chat, embed, rerank)
    ]
    assert bridge["spec"]["proxies"] == [proxy]


@pytest.mark.asyncio
@pytest.mark.parametrize("namespace,name", [("other", "default"), ("gateway", "other")])
async def test_cancelled_creation_only_blocks_its_own_bridge(namespace, name):
    creating = asyncio.Event()

    async def block_create(**kwargs):
        creating.set()
        await asyncio.Event().wait()

    client = AsyncMock(spec=NetworkingHigressIoV1Api)
    client.get_mcpbridge.side_effect = ApiException(status=404)
    client.create_mcpbridge.side_effect = block_create
    other = AsyncMock(spec=NetworkingHigressIoV1Api)
    other.get_mcpbridge.return_value = {"spec": {}}
    async with asyncio.timeout(2), asyncio.TaskGroup() as group:
        task = group.create_task(ensure_mcp_bridge(client, "gateway", "default", []))
        await creating.wait()
        await ensure_mcp_bridge(other, namespace, name, [])
        group.create_task(ensure_mcp_bridge(other, "gateway", "default", []))
        await asyncio.sleep(0)
        other.get_mcpbridge.assert_awaited_once_with(namespace, name)
        task.cancel()
    assert task.cancelled()
    assert other.get_mcpbridge.await_count == 2
    other.edit_mcpbridge.assert_not_awaited()


def test_bridge_reconciliation_can_restart_in_a_new_event_loop():
    once = ensure_mcp_bridge.retry_with(stop=stop_after_attempt(1), reraise=True)

    async def reconcile(missing):
        creator = AsyncMock(spec=NetworkingHigressIoV1Api)
        creator.get_mcpbridge.side_effect = missing
        reader = AsyncMock(spec=NetworkingHigressIoV1Api)
        reader.get_mcpbridge.return_value = {"spec": {}}

        async def create(**kwargs):
            await asyncio.sleep(0)

        creator.create_mcpbridge.side_effect = create
        await asyncio.gather(
            once(creator, "gateway", "default", []),
            once(reader, "gateway", "default", []),
        )
        reader.get_mcpbridge.assert_awaited_once()

    # Retain the first traceback so the test does not depend on GC timing.
    missing = ApiException(status=404)
    asyncio.run(reconcile(missing))
    asyncio.run(reconcile(ApiException(status=404)))


@pytest.mark.asyncio
async def test_unresponsive_bridge_releases_the_next_writer(monkeypatch):
    async def hang(namespace, name):
        await asyncio.Event().wait()

    blocked = AsyncMock(spec=NetworkingHigressIoV1Api)
    blocked.get_mcpbridge.side_effect = hang
    once = ensure_mcp_bridge.retry_with(stop=stop_after_attempt(1), reraise=True)
    healthy = AsyncMock(spec=NetworkingHigressIoV1Api)
    healthy.get_mcpbridge.return_value = {"spec": {}}
    async with asyncio.timeout(2):
        with monkeypatch.context() as patch, pytest.raises(TimeoutError):
            patch.setattr(utils, "_MCP_BRIDGE_ATTEMPT_TIMEOUT", 0)
            await once(blocked, "gateway", "default", [])
        await once(healthy, "gateway", "default", [McpBridgeRegistry(name="model-1")])
    healthy.edit_mcpbridge.assert_awaited_once()


@pytest.mark.asyncio
async def test_conflict_releases_bridge_during_backoff_and_reloads_on_retry():
    first = AsyncMock(spec=NetworkingHigressIoV1Api)
    second = AsyncMock(spec=NetworkingHigressIoV1Api)
    first.get_mcpbridge.return_value = second.get_mcpbridge.return_value = {"spec": {}}
    first.edit_mcpbridge.side_effect = [ApiException(status=409), None]
    provider = McpBridgeRegistry(name="provider-1")
    model = McpBridgeRegistry(name="model-1-1")

    async def during_backoff(delay):
        await ensure_mcp_bridge(second, "gateway", "default", [provider])
        body = second.edit_mcpbridge.await_args.kwargs["body"]
        first.get_mcpbridge.return_value = body.model_dump()

    reconcile = ensure_mcp_bridge.retry_with(sleep=during_backoff)
    async with asyncio.timeout(2):
        await reconcile(first, "gateway", "default", [model])
    assert first.get_mcpbridge.await_count == 2
    assert first.edit_mcpbridge.await_args.kwargs["body"].spec.registries == [
        model,
        provider,
    ]
