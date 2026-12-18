"""What the product server does around a deleted worker's tunnel.

Verified here:
- A tunnel connection is refused when the worker's row is gone or deleted,
  which is the registration guard wired into the tunnel handler.
- A published release reaches every watcher on the bus, each of which
  releases on its own replica's handler, keyed by the worker's client id.
- An event that names no client id, a failing release, or a cancelled watcher
  neither stops the other watchers nor leaks the subscription.
"""

import asyncio
import contextlib
import logging
import tempfile
import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.server import worker_tunnel
from gpustack.server.bus import Event, EventType, event_bus
from gpustack.websocket_proxy.message import RegisteredClientInfo
from gpustack.server.worker_tunnel import (
    WORKER_TUNNEL_RELEASE_TOPIC,
    publish_worker_tunnel_release,
    released_tunnel_client_id,
    start_worker_tunnel_release_watcher,
)


def _handler():
    handler = MagicMock()
    handler.force_release = AsyncMock(return_value=True)
    return handler


async def _wait_for(predicate, timeout=5):
    for _ in range(int(timeout / 0.01)):
        if predicate():
            return
        await asyncio.sleep(0.01)
    pytest.fail("condition was not reached in time")


async def _stop(*tasks):
    for task in tasks:
        task.cancel()
    for task in tasks:
        with contextlib.suppress(asyncio.CancelledError):
            await task


def test_release_event_names_the_tunnel_client_id():
    client_id = uuid.uuid4()

    event = Event(type=EventType.DELETED, data={"worker_uuid": str(client_id)})

    assert released_tunnel_client_id(event) == client_id


@pytest.mark.parametrize(
    "data",
    [None, {}, {"worker_uuid": None}, {"worker_uuid": "not-a-uuid"}, {"id": 7}],
)
def test_release_event_without_a_client_id_names_none(data):
    assert released_tunnel_client_id(Event(type=EventType.DELETED, data=data)) is None


@pytest.mark.asyncio
async def test_published_release_reaches_every_watcher_on_the_bus():
    # Each replica runs one watcher; the bus delivers the publish to all of
    # them, so the replica holding the tunnel releases it too.
    handlers = [_handler(), _handler()]
    tasks = [start_worker_tunnel_release_watcher(h) for h in handlers]
    try:
        await _wait_for(lambda: WORKER_TUNNEL_RELEASE_TOPIC in event_bus.subscribers)
        worker_uuid = str(uuid.uuid4())

        await publish_worker_tunnel_release(worker_uuid)

        await _wait_for(lambda: all(h.force_release.await_count for h in handlers))
        for handler in handlers:
            handler.force_release.assert_awaited_once_with(uuid.UUID(worker_uuid))
    finally:
        await _stop(*tasks)


@pytest.mark.asyncio
async def test_event_without_a_client_id_is_skipped_and_watching_goes_on(caplog):
    handler = _handler()
    task = start_worker_tunnel_release_watcher(handler)
    try:
        await _wait_for(lambda: WORKER_TUNNEL_RELEASE_TOPIC in event_bus.subscribers)
        caplog.set_level(logging.WARNING)
        await event_bus.publish(
            WORKER_TUNNEL_RELEASE_TOPIC, Event(type=EventType.DELETED, data=None)
        )
        await _wait_for(lambda: "without a worker_uuid" in caplog.text)
        handler.force_release.assert_not_awaited()

        client_id = uuid.uuid4()
        await publish_worker_tunnel_release(str(client_id))

        await _wait_for(lambda: handler.force_release.await_count)
        handler.force_release.assert_awaited_once_with(client_id)
    finally:
        await _stop(task)


@pytest.mark.asyncio
async def test_failing_release_does_not_stop_the_watcher():
    handler = _handler()
    handler.force_release = AsyncMock(side_effect=[RuntimeError("down"), True])
    task = start_worker_tunnel_release_watcher(handler)
    try:
        await _wait_for(lambda: WORKER_TUNNEL_RELEASE_TOPIC in event_bus.subscribers)

        await publish_worker_tunnel_release(str(uuid.uuid4()))
        await publish_worker_tunnel_release(str(uuid.uuid4()))

        await _wait_for(lambda: handler.force_release.await_count == 2)
    finally:
        await _stop(task)


@pytest.mark.asyncio
async def test_stopped_watcher_unsubscribes():
    task = start_worker_tunnel_release_watcher(_handler())
    await _wait_for(lambda: WORKER_TUNNEL_RELEASE_TOPIC in event_bus.subscribers)

    await _stop(task)

    assert WORKER_TUNNEL_RELEASE_TOPIC not in event_bus.subscribers


@pytest.mark.asyncio
async def test_watcher_module_does_not_depend_on_a_running_bus(monkeypatch):
    # Standalone deployments publish locally; no coordinator is involved.
    called = []

    async def local_publish(topic, event):
        called.append((topic, event))

    monkeypatch.setattr(worker_tunnel.event_bus, "publish", local_publish)

    await publish_worker_tunnel_release(str(uuid.uuid4()))

    topic, event = called[0]
    assert topic == WORKER_TUNNEL_RELEASE_TOPIC
    assert event.type == EventType.DELETED
    assert released_tunnel_client_id(event) is not None


@pytest.mark.asyncio
async def test_release_event_reaches_subscribers_the_way_a_coordinator_delivers_it():
    # A coordinator transports Event.to_dict() and rebuilds the event with
    # Event.from_dict(). The payload carries no row id, so it is not reduced
    # to one on the wire, and the receiving bus routes it directly instead of
    # trying to enrich an id-only event from a registered model.
    handler = _handler()
    task = start_worker_tunnel_release_watcher(handler)
    try:
        await _wait_for(lambda: WORKER_TUNNEL_RELEASE_TOPIC in event_bus.subscribers)
        client_id = uuid.uuid4()
        event = Event(type=EventType.DELETED, data={"worker_uuid": str(client_id)})

        delivered = Event.from_dict(event.to_dict())

        assert delivered.data == {"worker_uuid": str(client_id)}
        await event_bus._process_coordinator_event(
            delivered, WORKER_TUNNEL_RELEASE_TOPIC
        )
        await _wait_for(lambda: handler.force_release.await_count)
        handler.force_release.assert_awaited_once_with(client_id)
    finally:
        await _stop(task)


@pytest.mark.asyncio
async def test_failing_receive_does_not_stop_the_watcher(monkeypatch, caplog):
    # The watcher is the only way another replica's delete reaches the
    # tunnels held here. A raising receive must be logged and retried, not
    # end the watcher.
    monkeypatch.setattr(worker_tunnel, "WORKER_TUNNEL_RELEASE_RETRY_INTERVAL", 0.01)
    real_subscribe = event_bus.subscribe

    def flaky_subscribe(*args, **kwargs):
        subscriber = real_subscribe(*args, **kwargs)
        real_receive = subscriber.receive
        failures = {"left": 2}

        async def receive():
            if failures["left"]:
                failures["left"] -= 1
                raise RuntimeError("bus hiccup")
            return await real_receive()

        subscriber.receive = receive
        return subscriber

    monkeypatch.setattr(event_bus, "subscribe", flaky_subscribe)
    handler = _handler()
    caplog.set_level(logging.ERROR)
    task = start_worker_tunnel_release_watcher(handler)
    try:
        await _wait_for(lambda: WORKER_TUNNEL_RELEASE_TOPIC in event_bus.subscribers)
        client_id = uuid.uuid4()
        await publish_worker_tunnel_release(str(client_id))

        # The event was published while the watcher was still failing; a
        # later one must get through once receive works again.
        later = uuid.uuid4()
        await publish_worker_tunnel_release(str(later))
        await _wait_for(lambda: handler.force_release.await_count >= 1)
        assert uuid.UUID(str(later)) in [
            call.args[0] for call in handler.force_release.await_args_list
        ]
        assert any("receive failed" in r.message for r in caplog.records)
    finally:
        await _stop(task)
    monkeypatch.setattr(event_bus, "subscribe", real_subscribe)


@pytest.mark.asyncio
async def test_unexpected_exit_of_the_watcher_is_logged(monkeypatch, caplog):
    # Errors inside the loop are handled there. Anything else that ends the
    # task must leave a trace instead of a GC-time warning.
    def explode(event):
        raise RuntimeError("not handled by the loop")

    monkeypatch.setattr(worker_tunnel, "released_tunnel_client_id", explode)
    handler = _handler()
    caplog.set_level(logging.ERROR)
    task = start_worker_tunnel_release_watcher(handler)
    try:
        await _wait_for(lambda: WORKER_TUNNEL_RELEASE_TOPIC in event_bus.subscribers)
        await publish_worker_tunnel_release(str(uuid.uuid4()))

        await _wait_for(lambda: task.done())
        assert any("watcher stopped" in r.message for r in caplog.records)
    finally:
        task.cancel()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_app_shutdown_joins_the_watcher_and_unsubscribes(monkeypatch):
    # The unsubscribe lives in the watcher's own cleanup. Shutdown has to
    # wait for it, or a stopped app leaves a subscriber behind that keeps
    # releasing on its handler.
    from gpustack.server import app as server_app

    monkeypatch.setattr(server_app.ui, "register", lambda _: None)
    monkeypatch.setattr(server_app, "patch_docs", lambda *_: None)
    app = server_app.create_app(config_for_app())

    async with app.router.lifespan_context(app):
        await _wait_for(lambda: WORKER_TUNNEL_RELEASE_TOPIC in event_bus.subscribers)

    assert WORKER_TUNNEL_RELEASE_TOPIC not in event_bus.subscribers


def config_for_app():
    from gpustack.config.config import Config

    return Config(
        data_dir=tempfile.mkdtemp(),
        advertise_address="127.0.0.1",
        gateway_mode="disabled",
    )


class TestWorkerIsRegistered:
    """The registration guard the product wiring hands to the tunnel handler.

    A deleted worker's process keeps running and reconnects its tunnel. Its
    row is gone, or soft deleted, and the registration is refused so it
    cannot take back the address a replacement worker needs.
    """

    @pytest.fixture
    def app_module(self, monkeypatch):
        from gpustack.server import app as server_app

        @contextlib.asynccontextmanager
        async def session():
            yield MagicMock()

        monkeypatch.setattr(server_app, "async_session", session)
        return server_app

    live = SimpleNamespace(worker_uuid="w", deleted_at=None)
    tombstone = SimpleNamespace(worker_uuid="w", deleted_at=datetime(2026, 1, 1))

    @pytest.mark.parametrize(
        "rows, expected",
        [
            ([live], True),
            # worker_uuid is not unique: the row deleted earlier can still be
            # there next to the one that registered again, in any order.
            ([tombstone, live], True),
            ([live, tombstone], True),
            ([tombstone], False),
            ([], False),
        ],
    )
    @pytest.mark.asyncio
    async def test_any_live_row_for_the_uuid_is_enough(
        self, app_module, monkeypatch, rows, expected
    ):
        lookup = AsyncMock(return_value=rows)
        monkeypatch.setattr(app_module.Worker, "all_by_field", lookup)
        client_id = uuid.uuid4()

        allowed = await app_module.worker_is_registered(
            RegisteredClientInfo(client_id=client_id, cidrs=[])
        )

        assert allowed is expected
        lookup.assert_awaited_once()
        assert lookup.await_args.kwargs["field"] == "worker_uuid"
        assert lookup.await_args.kwargs["value"] == str(client_id)

    @pytest.mark.asyncio
    async def test_no_client_is_refused_without_a_lookup(self, app_module, monkeypatch):
        lookup = AsyncMock()
        monkeypatch.setattr(app_module.Worker, "all_by_field", lookup)

        assert await app_module.worker_is_registered(None) is False
        lookup.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_product_handler_is_wired_with_the_guard(self, monkeypatch):
        from gpustack.server import app as server_app

        monkeypatch.setattr(server_app.ui, "register", lambda _: None)
        monkeypatch.setattr(server_app, "patch_docs", lambda *_: None)
        app = server_app.create_app(config_for_app())

        guard = app.state.message_server_handler._registration_guard
        assert guard is server_app.worker_is_registered
