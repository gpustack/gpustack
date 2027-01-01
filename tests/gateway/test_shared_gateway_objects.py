import asyncio
import copy
from unittest.mock import AsyncMock, MagicMock

import pytest
from kubernetes_asyncio.client import ApiException
from kubernetes_asyncio import client as k8s_client
from tenacity import stop_after_attempt, wait_none

from gpustack.gateway import utils
from gpustack.gateway.client.extensions_higress_io_v1_api import (
    ExtensionsHigressIoV1Api,
)
from gpustack.gateway.client.networking_higress_io_v1_api import (
    McpBridgeRegistry,
    NetworkingHigressIoV1Api,
)
from gpustack.gateway.labels_annotations import managed_labels
from gpustack.gateway.utils import (
    cleanup_ai_proxy_config,
    ensure_mcp_bridge,
    ensure_wasm_plugin,
    model_ai_proxy_provider_id,
)
from gpustack.schemas.config import GatewayModeEnum


@pytest.fixture(autouse=True)
def upstream_names(monkeypatch):
    """The route that names all upstreams is an object of its own."""
    monkeypatch.setattr(utils, "_name_upstreams", AsyncMock())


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


def test_bridge_reconciliation_can_restart_in_a_new_event_loop(monkeypatch):
    once = ensure_mcp_bridge.retry_with(stop=stop_after_attempt(1), reraise=True)
    issued = []
    original = utils.shared_object_lock

    def record(kind, namespace, name):
        lock = original(kind, namespace, name)
        issued.append((asyncio.get_running_loop(), lock))
        return lock

    monkeypatch.setattr(utils, "shared_object_lock", record)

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

    asyncio.run(reconcile(ApiException(status=404)))
    asyncio.run(reconcile(ApiException(status=404)))
    # The two runs used different loops, so they must not share a lock: a
    # lock bound to the closed loop raises "bound to a different event loop"
    # when the next one awaits it.
    assert issued[0][0] is not issued[-1][0]
    assert issued[0][1] is not issued[-1][1]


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
            patch.setattr(utils, "_SHARED_OBJECT_HOLD_TIMEOUT_SECONDS", 0)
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


@pytest.mark.asyncio
async def test_concurrent_plugin_writers_keep_every_entry():
    """Two writers of one WasmPlugin must not lose each other's entry."""
    plugin = {
        "metadata": {"name": "gpustack-ai-proxy", "labels": dict(managed_labels)},
        "spec": {"defaultConfig": {"providers": []}},
    }

    async def read(namespace, name):
        # Two reads can see the same snapshot before either replacement lands.
        snapshot = copy.deepcopy(plugin)
        await asyncio.sleep(0)
        return snapshot

    async def replace(namespace, name, body):
        nonlocal plugin
        await asyncio.sleep(0)
        plugin = body.model_dump(exclude_none=True)

    def add_provider(provider_id):
        def spec_diff(current_spec):
            providers = list(current_spec.defaultConfig.get("providers", []))
            providers.append({"id": provider_id})
            current_spec.defaultConfig = {"providers": providers}
            return current_spec

        return spec_diff

    api = AsyncMock(spec=ExtensionsHigressIoV1Api)
    api.get_wasmplugin.side_effect = read
    api.edit_wasmplugin.side_effect = replace
    await asyncio.gather(
        *(
            ensure_wasm_plugin(
                api=api,
                name="gpustack-ai-proxy",
                namespace="higress-system",
                spec_diff=add_provider(f"provider-{index}"),
            )
            for index in range(5)
        )
    )
    assert sorted(
        provider["id"] for provider in plugin["spec"]["defaultConfig"]["providers"]
    ) == [f"provider-{index}" for index in range(5)]


@pytest.mark.asyncio
async def test_two_plugin_writers_do_not_interleave():
    """Two writers of one CR must not replace the body underneath each other."""
    plugin = {
        "metadata": {"name": "gpustack-ai-proxy", "labels": dict(managed_labels)},
        "spec": {"defaultConfig": {"providers": []}},
    }
    reading = asyncio.Event()
    release = asyncio.Event()

    async def read(namespace, name):
        snapshot = copy.deepcopy(plugin)
        reading.set()
        await release.wait()
        return snapshot

    async def replace(namespace, name, body):
        nonlocal plugin
        plugin = body.model_dump(exclude_none=True)

    api = AsyncMock(spec=ExtensionsHigressIoV1Api)
    api.get_wasmplugin.side_effect = read
    api.edit_wasmplugin.side_effect = replace

    async def write_one(provider_id):
        def spec_diff(current_spec):
            current_spec.defaultConfig = {
                "providers": [{"id": provider_id}],
            }
            return current_spec

        await ensure_wasm_plugin(
            api=api,
            name="gpustack-ai-proxy",
            namespace="higress-system",
            spec_diff=spec_diff,
        )

    async with asyncio.timeout(2):
        writer = asyncio.create_task(write_one("provider-1"))
        await reading.wait()
        # The writer is inside the read-modify-write window; a second writer
        # of the same CR must wait instead of replacing the body underneath.
        second = asyncio.create_task(write_one("provider-2"))
        await asyncio.sleep(0)
        assert api.get_wasmplugin.await_count == 1
        release.set()
        await asyncio.gather(writer, second)
    assert api.get_wasmplugin.await_count == 2


@pytest.mark.asyncio
async def test_ai_proxy_cleanup_waits_for_a_concurrent_writer(monkeypatch):
    """The leader prune and a per-deployment writer share one CR."""
    plugin = {
        "metadata": {"name": "gpustack-ai-proxy", "labels": dict(managed_labels)},
        "spec": {"defaultConfig": {"providers": [{"id": "provider-legacy"}]}},
    }
    reading = asyncio.Event()
    release = asyncio.Event()
    first_read = True

    async def read(namespace, name):
        nonlocal first_read
        # The snapshot is taken before the wait, so a caller that resumes
        # later still writes the state it read, not the current one.
        snapshot = copy.deepcopy(plugin)
        if first_read:
            first_read = False
            reading.set()
            await release.wait()
        return snapshot

    async def replace(namespace, name, body):
        nonlocal plugin
        plugin = body.model_dump(exclude_none=True)

    api = AsyncMock(spec=ExtensionsHigressIoV1Api)
    api.get_wasmplugin.side_effect = read
    api.edit_wasmplugin.side_effect = replace
    monkeypatch.setattr(utils, "ExtensionsHigressIoV1Api", lambda _config: api)

    model = MagicMock()
    model.id = 7
    provider_id = model_ai_proxy_provider_id(model.id)

    async def write_one():
        def spec_diff(current_spec):
            providers = list(current_spec.defaultConfig.get("providers", []))
            providers.append({"id": provider_id})
            current_spec.defaultConfig = {"providers": providers}
            return current_spec

        await ensure_wasm_plugin(
            api=api,
            name="gpustack-ai-proxy",
            namespace="higress-system",
            spec_diff=spec_diff,
        )

    async with asyncio.timeout(2):
        cleanup = asyncio.create_task(
            cleanup_ai_proxy_config(
                providers=[],
                models=[model],
                k8s_config=k8s_client.Configuration(),
                namespace="higress-system",
            )
        )
        await reading.wait()
        # The prune holds the read-modify-write window; the writer must wait
        # instead of writing the entry the prune is about to drop.
        writer = asyncio.create_task(write_one())
        await asyncio.sleep(0)
        assert api.get_wasmplugin.await_count == 1
        release.set()
        await asyncio.gather(cleanup, writer)
    assert api.get_wasmplugin.await_count == 2
    # The prune dropped the retired entry, and the writer's entry survived:
    # it read the pruned state instead of the snapshot the prune held.
    assert [p["id"] for p in plugin["spec"]["defaultConfig"]["providers"]] == [
        provider_id
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["McpBridge", "WasmPlugin"])
async def test_exhausted_gateway_timeout_identifies_the_object(monkeypatch, kind):
    async def hang(namespace, name):
        await asyncio.Event().wait()

    if kind == "McpBridge":
        api = AsyncMock(spec=NetworkingHigressIoV1Api)
        read = api.get_mcpbridge
        writer = ensure_mcp_bridge
        args = (api, "gateway", "default", [])
    else:
        api = AsyncMock(spec=ExtensionsHigressIoV1Api)
        read = api.get_wasmplugin
        writer = ensure_wasm_plugin
        args = (api, "default", "gateway", MagicMock())
    read.side_effect = hang
    monkeypatch.setattr(utils, "_SHARED_OBJECT_HOLD_TIMEOUT_SECONDS", 0)
    sleep = AsyncMock()
    monkeypatch.setattr(writer.retry, "sleep", sleep)
    async with asyncio.timeout(2):
        with pytest.raises(TimeoutError, match=f"{kind} gateway/default"):
            await writer(*args)
    assert read.await_count == 5
    assert [call.args[0] for call in sleep.await_args_list] == [2] * 4


@pytest.mark.asyncio
async def test_retry_exhaustion_reports_the_original_error():
    """The caller sees the conflict, not an opaque retry summary."""
    # The shipped decorators must re-raise: behind a retry summary the
    # caller cannot tell a conflict from a timeout.
    assert ensure_mcp_bridge.retry.reraise is True
    assert ensure_wasm_plugin.retry.reraise is True
    client = AsyncMock(spec=NetworkingHigressIoV1Api)
    client.get_mcpbridge.side_effect = ApiException(status=409)
    # retry_with inherits reraise from the decorated function, so this only
    # passes if the shipped decorator re-raises.
    once = ensure_mcp_bridge.retry_with(stop=stop_after_attempt(2), wait=wait_none())
    with pytest.raises(ApiException) as raised:
        await once(client, "gateway", "default", [])
    assert raised.value.status == 409


@pytest.mark.asyncio
async def test_startup_bridge_write_and_model_update_share_one_lock(monkeypatch):
    """On one event loop both writers serialize updates to the default bridge."""
    from gpustack import gateway

    bridge = {"spec": {"registries": []}}
    reading = asyncio.Event()
    release = asyncio.Event()

    async def read(namespace, name):
        snapshot = copy.deepcopy(bridge)
        reading.set()
        await release.wait()
        return snapshot

    async def replace(namespace, name, body):
        nonlocal bridge
        bridge = body.model_dump(exclude_none=True)

    api = AsyncMock(spec=NetworkingHigressIoV1Api)
    api.get_mcpbridge.side_effect = read
    api.edit_mcpbridge.side_effect = replace
    monkeypatch.setattr(
        gateway.gw_client, "NetworkingHigressIoV1Api", lambda _client: api
    )

    cfg = MagicMock()
    cfg.gateway_namespace = "higress-system"
    cfg.gateway_mode = GatewayModeEnum.embedded
    cfg.redis_url = None
    cfg.usage_ingest_enabled.return_value = False
    monkeypatch.setattr(
        gateway, "get_gpustack_higress_registry", lambda cfg: McpBridgeRegistry()
    )

    async with asyncio.timeout(2):
        startup = asyncio.create_task(
            gateway.ensure_mcp_resources(cfg=cfg, api_client=MagicMock())
        )
        await reading.wait()
        # The model reconcile reads the same CR; it must wait for the
        # startup publish instead of replacing the body underneath it.
        model = asyncio.create_task(
            ensure_mcp_bridge(
                api,
                "higress-system",
                "default",
                [McpBridgeRegistry(name="model-1-1", domain="192.0.2.2:40002")],
            )
        )
        await asyncio.sleep(0)
        assert api.get_mcpbridge.await_count == 1
        release.set()
        await asyncio.gather(startup, model)
    assert api.get_mcpbridge.await_count == 2
    assert "model-1-1" in [reg.get("name") for reg in bridge["spec"]["registries"]]
