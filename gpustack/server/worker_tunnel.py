"""Cross-replica release of a deleted worker's tunnel.

Each server replica owns the tunnel websockets that connected to it. A
worker delete request lands on one replica, so the release it performs
locally does not reach the others: the replica holding the tunnel keeps the
socket, its CIDR claims, and its route until the worker reconnects or the
server restarts. The event bus already reaches every replica, so the delete
is announced there and each replica releases what it holds.
"""

import asyncio
import logging
import uuid
from typing import Optional

from gpustack.server.bus import Event, EventType, event_bus

logger = logging.getLogger(__name__)

# Bus topic on which a replica announces that a worker's tunnel is to be
# released everywhere. Not a model topic: the event stands for a release
# request, and its data carries the tunnel's client id.
WORKER_TUNNEL_RELEASE_TOPIC = "worker_tunnel_release"
# How long the watcher waits before receiving again after the bus raised.
WORKER_TUNNEL_RELEASE_RETRY_INTERVAL = 1.0


async def publish_worker_tunnel_release(worker_uuid: str) -> None:
    """Ask every server replica to release the tunnel of ``worker_uuid``.

    Published while the worker row is still known: the delete event of the
    worker model only carries the row id once it reaches another replica,
    and the tunnel is keyed by ``worker_uuid``.
    """
    await event_bus.publish(
        WORKER_TUNNEL_RELEASE_TOPIC,
        Event(type=EventType.DELETED, data={"worker_uuid": worker_uuid}),
    )


def released_tunnel_client_id(event: Event) -> Optional[uuid.UUID]:
    """The client id a release event names, or ``None`` if it names none."""
    if not isinstance(event.data, dict):
        return None
    try:
        return uuid.UUID(str(event.data.get("worker_uuid") or ""))
    except ValueError:
        return None


def start_worker_tunnel_release_watcher(handler) -> asyncio.Task:
    """Release, on this replica, every tunnel the bus asks to release.

    ``handler`` is the replica's ``MessageServerHandler``; the returned task
    is cancelled by the caller on shutdown.
    """

    async def watch() -> None:
        subscriber = event_bus.subscribe(
            WORKER_TUNNEL_RELEASE_TOPIC,
            source="worker_tunnel_release",
            event_types=[EventType.DELETED],
        )
        logger.info(
            "subscribed, source=worker_tunnel_release topic=%s",
            WORKER_TUNNEL_RELEASE_TOPIC,
        )
        try:
            while True:
                try:
                    event = await subscriber.receive()
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    # This watcher is the only way another replica's delete
                    # reaches the tunnels held here. A failing receive must
                    # not end it: the release path would silently revert to
                    # local-only until the server restarts.
                    logger.error(f"Tunnel release watcher receive failed: {e}")
                    await asyncio.sleep(WORKER_TUNNEL_RELEASE_RETRY_INTERVAL)
                    continue
                client_id = released_tunnel_client_id(event)
                if client_id is None:
                    logger.warning(
                        "Ignoring tunnel release event without a worker_uuid"
                    )
                    continue
                try:
                    # Also runs on the replica that served the delete. There
                    # the release is already done and this only repeats the
                    # peer notification.
                    await handler.force_release(client_id)
                except Exception as e:
                    logger.error(
                        f"Failed to release tunnel for worker {client_id}: {e}"
                    )
        except asyncio.CancelledError:
            raise
        finally:
            event_bus.unsubscribe(WORKER_TUNNEL_RELEASE_TOPIC, subscriber)

    task = asyncio.create_task(watch())

    def _log_unexpected_exit(done: asyncio.Task) -> None:
        # watch() handles its own errors; anything here ended it for good.
        if not done.cancelled() and done.exception() is not None:
            logger.error(
                f"Tunnel release watcher stopped: {done.exception()}", exc_info=True
            )

    task.add_done_callback(_log_unexpected_exit)
    return task
