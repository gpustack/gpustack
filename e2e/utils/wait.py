"""Wait and polling utilities for E2E testing."""

import logging
import time
from typing import Callable, Optional

import httpx

from .client import GPUStackClient, GPUStackClientError

logger = logging.getLogger(__name__)


class WaitTargetFailedError(Exception):
    """The waited-for resource reached a terminal failure state.

    Wait loops re-raise their own deliberate failure through this type;
    transient client and transport errors they hit while polling are
    logged and retried instead of being classified by message text.
    """


class WaitTimeoutError(Exception):
    """Wait timeout error."""

    pass


def wait_for_condition(
    condition: Callable[[], bool],
    timeout: int = 300,
    interval: int = 5,
    description: str = "condition",
) -> bool:
    """
    Wait for a condition to be met.

    Args:
        condition: Condition function, returns True when met
        timeout: Timeout in seconds
        interval: Check interval in seconds
        description: Condition description for logging

    Returns:
        Whether condition was met

    Raises:
        WaitTimeoutError: Timeout waiting for condition
    """
    start_time = time.time()
    last_error = None

    while time.time() - start_time < timeout:
        try:
            if condition():
                logger.info(
                    f"Condition '{description}' met after {time.time() - start_time:.1f}s"
                )
                return True
        except Exception as e:
            last_error = e
            logger.debug(f"Condition '{description}' check failed: {e}")

        time.sleep(interval)

    elapsed = time.time() - start_time
    error_msg = f"Timeout waiting for '{description}' after {elapsed:.1f}s"
    if last_error:
        error_msg += f" (last error: {last_error})"
    raise WaitTimeoutError(error_msg)


def wait_for_model_ready(
    client: GPUStackClient,
    model_id: int,
    timeout: int = 600,
    interval: int = 10,
) -> dict:
    """
    Wait for model to be ready.

    Args:
        client: GPUStack client
        model_id: Model ID
        timeout: Timeout in seconds
        interval: Check interval in seconds

    Returns:
        Ready model info

    Raises:
        WaitTimeoutError: Timeout waiting for model
        WaitTargetFailedError: Model deployment failed
    """
    start_time = time.time()
    last_state = None
    # Instance id -> timestamp it was first seen in the error state. The
    # server restarts errored instances on a backoff schedule, so a fresh
    # error only fails the wait once it has persisted past that window.
    error_since = {}

    while time.time() - start_time < timeout:
        try:
            model = client.get_model(model_id)
            replicas = model.get("replicas", 1)
            ready_replicas = model.get("ready_replicas", 0)

            if last_state != (ready_replicas, replicas):
                logger.info(
                    f"Model {model_id} state: {ready_replicas}/{replicas} replicas ready"
                )
                last_state = (ready_replicas, replicas)

            if ready_replicas >= replicas:
                logger.info(f"Model {model_id} is ready")
                return model

            instances = client.list_model_instances(model_id=model_id)
            for instance in instances.get("items", []):
                if instance.get("state") == "error":
                    error_since.setdefault(instance.get("id"), time.time())
                else:
                    error_since.pop(instance.get("id"), None)
            if error_since and time.time() - min(error_since.values()) > 180:
                listed_ids = {item.get("id") for item in instances.get("items", [])}
                # An errored instance the server already deleted or
                # restarted keeps a stale timestamp forever; drop it so
                # the early-fail below only fires on one still present.
                for stale_id in [sid for sid in error_since if sid not in listed_ids]:
                    error_since.pop(stale_id, None)
                stuck = next(
                    (
                        item
                        for item in instances.get("items", [])
                        if item.get("id") in error_since
                    ),
                    None,
                )
                if stuck is not None:
                    error_msg = stuck.get("state_message", "Unknown error")
                    raise WaitTargetFailedError(
                        f"Model instance {stuck.get('id')} failed: {error_msg}"
                    )

        except WaitTargetFailedError:
            raise
        except Exception as e:
            logger.debug(f"Error checking model {model_id}: {e}")

        time.sleep(interval)

    raise WaitTimeoutError(
        f"Timeout waiting for model {model_id} to be ready after {timeout}s"
    )


# ready_replicas flips before the serving path catches up (route target
# ACTIVE, gateway ingress, instance port reachable), so the first
# inference request can land inside that propagation window and be
# refused with a 503. Gate on the serving path itself, not only the
# deployment state.
SERVABLE_PROBE_TIMEOUT = 120
SERVABLE_PROBE_INTERVAL = 3


def wait_for_model_servable(
    client: GPUStackClient,
    model_name: str,
    timeout: int = SERVABLE_PROBE_TIMEOUT,
) -> None:
    """Wait until a ready model is actually servable.

    A one-token chat through the same entry URL the tests use is the
    cheapest probe that crosses the whole serving path (gateway, server
    proxy, engine); retrying it absorbs the propagation window after
    readiness. A 503 here means "not servable yet", not a probe defect.
    Chat-capable (llm) models only: embedding and reranker models do
    not serve chat completions.
    """

    def probe() -> bool:
        response = client.chat_completion(
            model=model_name,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=1,
        )
        return bool(response.get("choices"))

    wait_for_condition(
        probe,
        timeout=timeout,
        interval=SERVABLE_PROBE_INTERVAL,
        description=f"model {model_name} servable through the gateway",
    )


def wait_for_model_instance_ready(
    client: GPUStackClient,
    instance_id: int,
    timeout: int = 600,
    interval: int = 10,
) -> dict:
    """
    Wait for model instance to be ready.

    Args:
        client: GPUStack client
        instance_id: Instance ID
        timeout: Timeout in seconds
        interval: Check interval in seconds

    Returns:
        Ready instance info

    Raises:
        WaitTimeoutError: Timeout waiting for instance
        WaitTargetFailedError: Instance startup failed
    """
    start_time = time.time()
    last_state = None

    while time.time() - start_time < timeout:
        try:
            instance = client.get_model_instance(instance_id)
            state = instance.get("state", "")
            progress = instance.get("download_progress", 0)

            if state != last_state:
                logger.info(
                    f"Model instance {instance_id} state: {state}"
                    + (f" (download: {progress:.1%})" if progress > 0 else "")
                )
                last_state = state

            if state == "running":
                logger.info(f"Model instance {instance_id} is running")
                return instance

            if state == "error":
                error_msg = instance.get("state_message", "Unknown error")
                raise WaitTargetFailedError(
                    f"Model instance {instance_id} failed: {error_msg}"
                )

        except WaitTargetFailedError:
            raise
        except Exception as e:
            logger.debug(f"Error checking instance {instance_id}: {e}")

        time.sleep(interval)

    raise WaitTimeoutError(
        f"Timeout waiting for model instance {instance_id} to be ready after {timeout}s"
    )


def wait_for_worker_ready(
    client: GPUStackClient,
    worker_id: int,
    timeout: int = 300,
    interval: int = 10,
) -> dict:
    """
    Wait for worker to be ready.

    Args:
        client: GPUStack client
        worker_id: Worker ID
        timeout: Timeout in seconds
        interval: Check interval in seconds

    Returns:
        Ready worker info

    Raises:
        WaitTimeoutError: Timeout waiting for worker
        WaitTargetFailedError: Worker startup failed
    """
    start_time = time.time()
    last_state = None

    while time.time() - start_time < timeout:
        try:
            worker = client.get_worker(worker_id)
            state = worker.get("state", "")

            if state != last_state:
                logger.info(f"Worker {worker_id} state: {state}")
                last_state = state

            if state == "ready":
                logger.info(f"Worker {worker_id} is ready")
                return worker

            if state == "error":
                error_msg = worker.get("state_message", "Unknown error")
                raise WaitTargetFailedError(f"Worker {worker_id} failed: {error_msg}")

        except WaitTargetFailedError:
            raise
        except Exception as e:
            logger.debug(f"Error checking worker {worker_id}: {e}")

        time.sleep(interval)

    raise WaitTimeoutError(
        f"Timeout waiting for worker {worker_id} to be ready after {timeout}s"
    )


def wait_for_model_stopped(
    client: GPUStackClient,
    model_id: int,
    timeout: int = 300,
    interval: int = 5,
) -> bool:
    """
    Wait for a model to stop.

    A model is stopped by scaling it to zero replicas; the controller then
    stops and removes its instances, which releases the GPU resources.

    Args:
        client: GPUStack client
        model_id: Model ID
        timeout: Timeout in seconds
        interval: Check interval in seconds

    Returns:
        Whether the model has stopped

    Raises:
        WaitTimeoutError: Timeout waiting for the model to stop
    """
    start_time = time.time()

    while time.time() - start_time < timeout:
        try:
            model = client.get_model(model_id)
            instances = client.list_model_instances(model_id=model_id)
            if (
                model.get("replicas", 1) == 0
                and model.get("ready_replicas", 0) == 0
                and not instances.get("items", [])
            ):
                logger.info(f"Model {model_id} has stopped")
                return True
        except Exception as e:
            if "404" in str(e) or "not found" in str(e).lower():
                logger.info(f"Model {model_id} no longer exists")
                return True
            logger.debug(f"Error checking model {model_id} stop state: {e}")

        time.sleep(interval)

    raise WaitTimeoutError(
        f"Timeout waiting for model {model_id} to stop after {timeout}s"
    )


def wait_for_model_serving(
    client: GPUStackClient,
    model_name: str,
    timeout: int = 180,
    interval: int = 10,
    prompt: str = "Hello, how are you?",
    max_tokens: int = 50,
    chat_template_kwargs: Optional[dict] = None,
) -> dict:
    """
    Poll a chat completion until the model actually serves requests.

    A ready model state does not guarantee requests succeed: right after a
    server restart or upgrade the gateway can return 502/503 while it
    re-syncs the route to the backend. Retry those transient failures
    instead of failing on the first attempt; other client errors (401, 404,
    ...) do not heal on their own and are raised immediately.

    Args:
        client: GPUStack client
        model_name: Model name (or route name)
        timeout: Timeout in seconds
        interval: Retry interval in seconds
        prompt: Test prompt
        max_tokens: Maximum tokens to generate

    Returns:
        First successful inference response

    Raises:
        WaitTimeoutError: Timeout waiting for the model to serve
        GPUStackClientError: Non-transient error from the server
    """
    start_time = time.time()
    last_error = None

    while time.time() - start_time < timeout:
        try:
            # Thinking models burn a small token budget on the reasoning
            # segment and leave message.content empty, which every caller
            # asserting on content treats as not-serving; disable it unless
            # a caller explicitly opts in or out.
            if chat_template_kwargs is None:
                chat_template_kwargs = {"enable_thinking": False}
            response = client.chat_completion(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                chat_template_kwargs=chat_template_kwargs,
            )
            if response.get("choices"):
                logger.info(
                    f"Model {model_name} is serving after "
                    f"{time.time() - start_time:.1f}s"
                )
                return response
            last_error = f"Response missing 'choices': {response}"
            logger.debug(f"Model {model_name} returned an incomplete response")
        except GPUStackClientError as e:
            if e.status_code not in (502, 503, 504):
                raise
            last_error = e
            logger.debug(f"Model {model_name} not serving yet: {e}")
        except httpx.HTTPError as e:
            last_error = e
            logger.debug(f"Model {model_name} request failed: {e}")

        time.sleep(interval)

    raise WaitTimeoutError(
        f"Timeout waiting for model {model_name} to serve after {timeout}s"
        + (f" (last error: {last_error})" if last_error else "")
    )


def check_model_instances_health(
    client: GPUStackClient,
    model_id: int,
    timeout: int = 120,
    interval: int = 5,
) -> list:
    """
    Poll the serving /health endpoint of every instance of a model.

    A ready model state does not guarantee the inference backend actually
    serves (e.g. right after an upgrade), so check
    http://worker_ip:port/health on each instance directly. Unhealthy
    instances are logged as warnings and returned instead of raising, so
    the caller decides whether to fail on them.

    Args:
        client: GPUStack client
        model_id: Model ID
        timeout: Timeout in seconds for all instances to become healthy
        interval: Check interval in seconds

    Returns:
        Instances that did not return HTTP 200, as dicts with id, url and
        state; empty when every instance is healthy
    """
    urls = {}
    instances = client.list_model_instances(model_id=model_id).get("items", [])
    for instance in instances:
        worker_ip = instance.get("worker_ip")
        ports = instance.get("ports") or []
        if not worker_ip or not ports:
            logger.warning(
                f"Model instance {instance.get('id')} has no serving address: "
                f"worker_ip={worker_ip}, ports={ports}"
            )
            continue
        urls[instance["id"]] = f"http://{worker_ip}:{ports[0]}/health"

    start_time = time.time()
    while urls and time.time() - start_time < timeout:
        for instance_id, url in list(urls.items()):
            try:
                # trust_env=False for the same reason as GPUStackClient: a
                # proxy configured on the test machine cannot reach a
                # replica's own port and would report every replica down.
                response = httpx.get(url, timeout=5, trust_env=False)
                if response.status_code == 200:
                    logger.info(f"Model instance {instance_id} healthy: {url}")
                    del urls[instance_id]
            except Exception as e:
                logger.debug(f"Health check failed for {url}: {e}")
        if urls:
            time.sleep(interval)

    unhealthy = []
    for instance_id, url in urls.items():
        state = client.get_model_instance(instance_id).get("state", "")
        logger.warning(
            f"Model instance {instance_id} health did not return 200: {url} "
            f"(instance state: {state})"
        )
        unhealthy.append({"id": instance_id, "url": url, "state": state})
    return unhealthy


def wait_for_model_deleted(
    client: GPUStackClient,
    model_id: int,
    timeout: int = 120,
    interval: int = 5,
) -> bool:
    """
    Wait for model to be deleted.

    Args:
        client: GPUStack client
        model_id: Model ID
        timeout: Timeout in seconds
        interval: Check interval in seconds

    Returns:
        Whether deletion succeeded

    Raises:
        WaitTimeoutError: Timeout waiting for deletion
    """
    start_time = time.time()

    while time.time() - start_time < timeout:
        try:
            client.get_model(model_id)
            # Model still exists
            time.sleep(interval)
        except Exception as e:
            if "404" in str(e) or "not found" in str(e).lower():
                logger.info(f"Model {model_id} has been deleted")
                return True
            raise

    raise WaitTimeoutError(
        f"Timeout waiting for model {model_id} to be deleted after {timeout}s"
    )


def wait_for_worker_deleted(
    client: GPUStackClient,
    worker_id: int,
    timeout: int = 120,
    interval: int = 5,
) -> bool:
    """
    Wait for worker to be deleted.

    Args:
        client: GPUStack client
        worker_id: Worker ID
        timeout: Timeout in seconds
        interval: Check interval in seconds

    Returns:
        Whether deletion succeeded

    Raises:
        WaitTimeoutError: Timeout waiting for deletion
    """
    start_time = time.time()

    while time.time() - start_time < timeout:
        try:
            client.get_worker(worker_id)
            # Worker still exists
            time.sleep(interval)
        except Exception as e:
            if "404" in str(e) or "not found" in str(e).lower():
                logger.info(f"Worker {worker_id} has been deleted")
                return True
            raise

    raise WaitTimeoutError(
        f"Timeout waiting for worker {worker_id} to be deleted after {timeout}s"
    )


def wait_for_server_healthy(
    client: GPUStackClient,
    timeout: int = 120,
    interval: int = 5,
) -> bool:
    """
    Wait for server to be healthy.

    Besides the health/readiness endpoints, this also verifies that
    authenticated access works when the client has credentials, so callers
    don't hit login failures right after the wait (e.g. while the server is
    still running database migrations after an upgrade).

    Args:
        client: GPUStack client
        timeout: Timeout in seconds
        interval: Check interval in seconds

    Returns:
        Whether server is healthy

    Raises:
        WaitTimeoutError: Timeout waiting for server
    """

    def check_health():
        if not (client.health_check() and client.ready_check()):
            return False
        if client.api_key or client.admin_password:
            client.get_current_user()
        return True

    return wait_for_condition(
        check_health,
        timeout=timeout,
        interval=interval,
        description="server healthy",
    )


def wait_for_any_worker_ready(
    client: GPUStackClient,
    timeout: int = 120,
    interval: int = 10,
) -> dict:
    """
    Wait for at least one worker to be ready.

    Args:
        client: GPUStack client
        timeout: Timeout in seconds
        interval: Check interval in seconds

    Returns:
        First ready worker info

    Raises:
        WaitTimeoutError: Timeout waiting for worker
    """
    start_time = time.time()

    while time.time() - start_time < timeout:
        try:
            result = client.list_workers()
            workers = result.get("items", [])
            for worker in workers:
                if worker.get("state") == "ready":
                    logger.info(f"Worker {worker.get('name', worker['id'])} is ready")
                    return worker
            logger.debug(f"No ready workers yet ({len(workers)} total), waiting...")
        except Exception as e:
            logger.debug(f"Error listing workers: {e}")

        time.sleep(interval)

    raise WaitTimeoutError(
        f"Timeout waiting for any worker to be ready after {timeout}s"
    )


def wait_for_gpu_instance_phase(
    client: GPUStackClient,
    instance_id: int,
    phases: tuple,
    timeout: int = 600,
    interval: int = 10,
) -> dict:
    """
    Wait for a GPU instance to reach one of the target phases.

    Args:
        client: GPUStack client
        instance_id: GPU instance ID
        phases: Acceptable phase values (e.g. ("Ready",) or ("Stopped",))
        timeout: Timeout in seconds
        interval: Check interval in seconds

    Returns:
        The GPU instance row in a target phase

    Raises:
        WaitTimeoutError: Timeout waiting for the phase
    """
    description = f"gpu instance {instance_id} phase in {phases}"

    def check() -> bool:
        return (
            client.get_gpu_instance(instance_id).get("status", {}).get("phase")
            in phases
        )

    wait_for_condition(
        check, timeout=timeout, interval=interval, description=description
    )
    return client.get_gpu_instance(instance_id)


def wait_for_gpu_instance_deleted(
    client: GPUStackClient,
    instance_id: int,
    timeout: int = 300,
    interval: int = 10,
) -> None:
    """
    Wait for a deleted GPU instance's row to disappear.

    Deletion is sticky: the 202 response is followed by a Deleting phase
    until the cluster confirms the CR is gone, only then is the row removed.

    Raises:
        WaitTimeoutError: Timeout waiting for the row to disappear
    """

    def check() -> bool:
        try:
            client.get_gpu_instance(instance_id)
        except GPUStackClientError as e:
            if getattr(e, "status_code", None) == 404:
                return True
            raise
        return False

    wait_for_condition(
        check,
        timeout=timeout,
        interval=interval,
        description=f"gpu instance {instance_id} deleted",
    )
