import logging
import os
import threading
import time
import uuid
from cachetools import TTLCache
from typing import Optional
from gpustack.client import ClientSet
from gpustack.client.worker_manager_clients import (
    WorkerRegistrationClient,
)
from gpustack.security import API_KEY_PREFIX
from gpustack.utils.file import write_credential_file
from gpustack.utils.uuid import get_legacy_uuid
from gpustack.utils.network import check_registry_reachable

logger = logging.getLogger(__name__)

registration_token_filename = "token"
worker_token_filename = "worker_token"
registration_key_filename = "registration_key"


def read_token(data_dir: str, filename) -> Optional[str]:
    token_path = os.path.join(data_dir, filename)
    if os.path.exists(token_path):
        with open(token_path, "r") as f:
            return f.read().strip()
    return None


def write_token(data_dir: str, filename: str, token: str):
    token_path = os.path.join(data_dir, filename)
    if os.path.exists(token_path):
        with open(token_path, "r") as f:
            existing_token = f.read().strip()
        if existing_token == token:
            return  # Token is already written
    write_credential_file(token_path, token + "\n")


def read_worker_token(data_dir: str) -> Optional[str]:
    return read_token(data_dir, worker_token_filename)


def write_worker_token(data_dir: str, token: str):
    write_token(data_dir, worker_token_filename, token)


def read_registration_token(data_dir: str) -> Optional[str]:
    return read_token(data_dir, registration_token_filename)


def write_registration_token(data_dir: str, token: str):
    write_token(data_dir, registration_token_filename, token)


def get_or_create_registration_key(data_dir: str) -> str:
    """Return the idempotency key of the registration in progress.

    The key is written to ``data_dir`` before it is first sent, so a retry after
    a lost response, including one from a restarted worker, resolves to the
    worker the server already created. A stored worker_uuid does not replace the
    key: when that worker was deleted on the server, registration creates a new
    one. Clear the key once the identity the server returned is stored.
    """
    key = read_token(data_dir, registration_key_filename)
    if not key:
        key = str(uuid.uuid4())
        write_token(data_dir, registration_key_filename, key)
    return key


def clear_registration_key(data_dir: str):
    """Remove the key, best effort: a leftover key resolves to the same worker."""
    try:
        os.remove(os.path.join(data_dir, registration_key_filename))
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning(f"Failed to remove the registration key: {e}")


def registration_client(
    data_dir: str,
    server_url: str,
    registration_token: Optional[str] = None,
    wait_token_file: bool = False,
) -> WorkerRegistrationClient:
    # if token exists, skip registration
    if registration_token is None and wait_token_file:
        timeout = 10
        start_time = time.time()
        while True:
            registration_token = read_registration_token(data_dir)
            if registration_token is not None:
                break
            if time.time() - start_time > timeout:
                raise FileNotFoundError("Registration token file not found")
            time.sleep(0.5)
    if registration_token:
        if not registration_token.startswith(API_KEY_PREFIX):
            # The server stores deployment registration tokens with an empty
            # access key, so raw and legacy UUID-wrapped tokens resolve alike.
            legacy_uuid = get_legacy_uuid(data_dir)
            if legacy_uuid:
                registration_token = (
                    f"{API_KEY_PREFIX}_{legacy_uuid}_{registration_token}"
                )
        clientset = ClientSet(
            base_url=server_url,
            api_key=registration_token,
        )
        return WorkerRegistrationClient(clientset.http_client)
    raise ValueError(
        "No registration token configured. "
        "Please provide a valid token via --token or the corresponding configuration."
    )


cache = TTLCache(maxsize=3, ttl=3600)
_cache_lock = threading.Lock()
_probe_lock = threading.Lock()


def determine_default_registry(override: Optional[str] = None) -> Optional[str]:
    """Prefer Docker Hub, then the NJU Quay mirror and finally Quay itself.

    An explicit registry bypasses probing. Returning None leaves the image
    unqualified so the container runtime can use its configured Hub mirrors.
    """
    if override:
        return override
    cache_key = None
    with _cache_lock:
        try:
            return cache[cache_key]
        except KeyError:
            pass
    with _probe_lock:
        with _cache_lock:
            try:
                return cache[cache_key]
            except KeyError:
                pass
        result = None
        if not check_registry_reachable("https://registry-1.docker.io"):
            for registry in ("quay.nju.edu.cn", "quay.io"):
                if check_registry_reachable(f"https://{registry}"):
                    result = registry
                    break
        with _cache_lock:
            cache[cache_key] = result
        return result


def _clear_default_registry_cache() -> None:
    with _cache_lock:
        cache.clear()


determine_default_registry.cache_clear = _clear_default_registry_cache
