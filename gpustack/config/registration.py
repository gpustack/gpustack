import os
import threading
import time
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

registration_token_filename = "token"
worker_token_filename = "worker_token"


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
        if check_registry_reachable("https://registry-1.docker.io"):
            result = None
        elif check_registry_reachable("https://quay.io"):
            result = "quay.io"
        else:
            result = None
        with _cache_lock:
            cache[cache_key] = result
        return result
