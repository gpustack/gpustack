"""How a launch waits for the Server to say that its replica may go on."""

import logging
import time
from typing import Callable

import httpx

from gpustack.api.exceptions import HTTPException
from gpustack.client.generated_clientset import ClientSet
from gpustack.server.bus import Event

logger = logging.getLogger(__name__)

RECONNECT_SECONDS = 120
"""How long a launch keeps reconnecting while it waits to be told to start."""

_MAX_BACKOFF_SECONDS = 5


def follow_model_instance(
    clientset: ClientSet,
    instance_id: int,
    name: str,
    stop: Callable[[Event], bool],
) -> None:
    """Hand on the events of a replica until ``stop`` returns true.

    The wait follows one Server's watch stream. When that Server goes away the
    stream breaks, falls silent or simply ends, and another Server answers the
    next one, which begins with the replica's current state. A wait may take
    hours, as long as the download of a model does, so only a Server that stays
    unreachable for ``RECONNECT_SECONDS`` ends it.

    Raises:
        NotFoundException: The replica was deleted while no Server was there to
            say so.
    """
    is_done = False
    deadline = None
    delay = 1
    is_reconnect = False

    def mark_active() -> None:
        nonlocal deadline, delay
        deadline = time.monotonic() + RECONNECT_SECONDS
        delay = 1

    def handle(event: Event) -> bool:
        nonlocal is_done
        is_done = stop(event)
        return is_done

    while True:
        try:
            if is_reconnect:
                # The stream of a replica that is gone says nothing at all.
                clientset.model_instances.get(instance_id, use_cache=False)
            clientset.model_instances.watch(
                stop_condition=handle,
                params={"id": instance_id},
                on_activity=mark_active,
            )
        except httpx.TransportError as e:
            error: Exception = e
        except HTTPException as e:
            # A load balancer answers so while there is no Server behind it, and a
            # Server while it cannot reach its database.
            if e.status_code < 500:
                raise
            error = e
        else:
            if is_done:
                return
            error = ConnectionError("Watch stream closed by server")
        is_reconnect = True
        now = time.monotonic()
        if deadline is None:
            deadline = now + RECONNECT_SECONDS
        if now >= deadline:
            raise error
        logger.warning(
            "Lost the Server while waiting for %s to start (%s); reconnecting",
            name,
            str(error) or type(error).__name__,
        )
        time.sleep(delay)
        delay = min(delay * 2, _MAX_BACKOFF_SECONDS)
