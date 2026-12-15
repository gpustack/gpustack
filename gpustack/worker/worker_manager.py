import json
import os
import logging
import uuid
from typing import Optional, Tuple

import httpx

from gpustack.client import ClientSet
from gpustack.client.worker_manager_clients import (
    WorkerStatusClient,
    WorkerRegistrationClient,
)
from gpustack.config.config import Config
from gpustack.extension import resolve_version_info
from gpustack.schemas.workers import (
    WorkerCreate,
    WorkerUpdate,
    WorkerRegistrationPublic,
)
from gpustack.schemas.config import PredefinedConfigNoDefaults
from gpustack.security import API_KEY_PREFIX
from gpustack.ssl_context import make_ssl_context
from gpustack.utils import platform
from gpustack.worker.collector import WorkerStatusCollector
from gpustack.config.registration import (
    registration_client,
    read_worker_token,
    write_worker_token,
)
from gpustack.utils.uuid import (
    set_worker_name,
    get_worker_name,
    set_legacy_uuid,
    get_legacy_uuid,
)
from gpustack.utils.version import is_worker_version_compatible
from gpustack.worker.tls import ensure_server_tls_trust

logger = logging.getLogger(__name__)
_PENDING_REGISTRATION_FILENAME = "registration_idempotency_key"
_UNSET = object()


class WorkerManager:
    _is_embedded: bool
    _collector: WorkerStatusCollector
    _clientset: Optional[ClientSet] = None
    _registration_client: WorkerRegistrationClient
    _status_client: WorkerStatusClient

    def __init__(
        self,
        cfg: Config,
        is_embedded: bool,
        collector: WorkerStatusCollector,
    ):
        self._is_embedded = is_embedded
        self._cfg = cfg
        self._collector = collector
        self.trace_proxy_enabled = False
        self._registration_idempotency_key: Optional[str] = None
        self._registration_initial_name: Optional[str] = None
        self._registration_configured_name: Optional[str] = _UNSET
        worker_token = read_worker_token(self._cfg.data_dir)
        if worker_token:
            self._prepare_clients(worker_token)

    def _prepare_clients(self, token: str):
        self._clientset = ClientSet(
            base_url=self._cfg.get_server_url(),
            api_key=token,
        )
        self._status_client = WorkerStatusClient(self._clientset.http_client)

    def sync_worker_status(self):
        """
        Should be called periodically to sync the worker node status with the server.
        It registers the worker node with the server if necessary.
        """
        if self._status_client is None:
            return
        try:
            workerStatus = self._collector.timed_collect(self._clientset)
        except Exception as e:
            logger.error(f"Failed to collect status for worker: {e}")
            return
        try:
            self._status_client.create(workerStatus)
        except Exception as e:
            logger.error(f"Failed to update worker status: {e}")

    def _pending_registration_path(self) -> str:
        return os.path.join(self._cfg.data_dir, _PENDING_REGISTRATION_FILENAME)

    def _remove_pending_registration_file(self) -> None:
        try:
            os.remove(self._pending_registration_path())
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning(f"Failed to remove pending registration key file: {e}")

    def _load_pending_registration(
        self,
    ) -> Optional[Tuple[str, str, Optional[str]]]:
        try:
            with open(self._pending_registration_path(), "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return None
        except ValueError as e:
            logger.warning(f"Ignoring unreadable pending registration key file: {e}")
            return None
        if not isinstance(data, dict) or "configured_name" not in data:
            return None
        key = data.get("key")
        name = data.get("name")
        configured_name = data.get("configured_name")
        if (
            isinstance(key, str)
            and key
            and isinstance(name, str)
            and (configured_name is None or isinstance(configured_name, str))
        ):
            return key, name, configured_name
        return None

    def _save_pending_registration(
        self, key: str, name: str, configured_name: Optional[str]
    ) -> None:
        path = self._pending_registration_path()
        tmp_path = f"{path}.{os.getpid()}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"key": key, "name": name, "configured_name": configured_name}, f
                )
            os.replace(tmp_path, path)
        except OSError:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

    def _clear_pending_registration(self) -> None:
        self._registration_idempotency_key = None
        self._registration_initial_name = None
        self._registration_configured_name = _UNSET
        self._remove_pending_registration_file()

    def _resolve_registration_attempt(self) -> Tuple[str, str]:
        """Return ``(idempotency_key, worker_name)`` for the current registration.

        Every registration cycle persists its pending key, initial name, and
        configured ``worker_name`` in ``data_dir`` before calling the server,
        and clears the file once local persistence completes. Retries reuse the
        persisted state across local write failures and worker restarts as long
        as the configured ``worker_name`` has not changed.
        """
        configured_name = getattr(self._cfg, "worker_name", None) or None

        key = getattr(self, "_registration_idempotency_key", None)
        initial_name = getattr(self, "_registration_initial_name", None)
        initial_configured_name = getattr(self, "_registration_configured_name", _UNSET)
        if (
            key
            and initial_name is not None
            and initial_configured_name == configured_name
        ):
            return key, initial_name

        persisted = self._load_pending_registration()
        if persisted is not None:
            persisted_key, persisted_name, persisted_configured_name = persisted
            if persisted_configured_name == configured_name:
                self._registration_idempotency_key = persisted_key
                self._registration_initial_name = persisted_name
                self._registration_configured_name = persisted_configured_name
                return persisted_key, persisted_name

        key = str(uuid.uuid4())
        initial_name = configured_name or get_worker_name(self._cfg.data_dir) or ""
        self._save_pending_registration(key, initial_name, configured_name)
        self._registration_idempotency_key = key
        self._registration_initial_name = initial_name
        self._registration_configured_name = configured_name
        return key, initial_name

    async def register_with_server(
        self,
    ) -> Tuple[ClientSet, Optional[PredefinedConfigNoDefaults]]:
        # always re-register the worker and retrive the token and config
        try:
            worker_registerred = await self._register_worker()
            token = worker_registerred.token
            self.trace_proxy_enabled = bool(
                getattr(worker_registerred, "trace_proxy_enabled", False)
            )
            previous_token = read_worker_token(self._cfg.data_dir)
            # Prepare clients in memory first, then persist worker_name and
            # worker_uuid before writing worker_token so worker_token never
            # exists on disk without worker_name (required by startup checks).
            self._prepare_clients(token)
            set_worker_name(self._cfg.data_dir, worker_registerred.name)
            set_legacy_uuid(self._cfg.data_dir, worker_registerred.worker_uuid)
            write_worker_token(self._cfg.data_dir, token)
            if previous_token and previous_token != token:
                logger.warning(
                    "Worker API key changed. Restart model instances using this Worker's "
                    "local OTLP trace proxy to refresh their trace credentials."
                )
            self._clear_pending_registration()
            return self._clientset, worker_registerred.worker_config
        except Exception as e:
            detail = str(e) or type(e).__name__
            logger.error(f"Failed to register worker: {detail}")
            raise

    async def _register_worker(self) -> WorkerRegistrationPublic:
        idempotency_key, name = self._resolve_registration_attempt()
        logger.info(
            f"Registering worker with name: {name or '<auto-generated-name>'}",
        )
        await ensure_server_tls_trust(self._cfg.get_server_url())
        if self._is_embedded:
            # always reloads the token
            self._cfg.reload_token()
        self._registration_client = registration_client(
            data_dir=self._cfg.data_dir,
            server_url=self._cfg.get_server_url(),
            registration_token=self._cfg.token,
            wait_token_file=self._is_embedded,
        )
        try:
            external_id = None
            external_id_path = os.path.join(self._cfg.data_dir, 'external_id')
            if os.path.exists(external_id_path):
                with open(os.path.join(self._cfg.data_dir, 'external_id'), 'r') as f:
                    external_id = f.read()

            workerStatus = self._collector.timed_collect(initial=True)
            # Set empty name if not specified to avoid validation error
            workerUpdate = WorkerUpdate(
                name=name or "",
                labels=self._ensure_builtin_labels(),
            )
            to_register = WorkerCreate.model_validate(
                {
                    **workerStatus.model_dump(),
                    **workerUpdate.model_dump(),
                    "external_id": external_id,
                    "worker_version": resolve_version_info()[0],
                }
            )
            created = await self._registration_client.create_async(
                to_register,
                idempotency_key=idempotency_key,
            )
            logger.info(
                f"Worker {created.name} registered with worker_id {created.id}."
            )
            return created
        finally:
            # The registration client is single-use. Close it so its pooled
            # keep-alive connection is released instead of lingering in
            # CLOSE-WAIT until the process exits when the server goes away.
            try:
                await self._registration_client.aclose()
            except Exception as e:
                logger.warning(f"Failed to close registration client: {e}")

    def _register_shutdown_hooks(self):
        pass

    def _ensure_builtin_labels(self) -> dict:
        labels = {
            "os": platform.system(),
            "arch": platform.arch(),
        }
        # worker name label will be set during registration
        name = self._cfg.worker_name or get_worker_name(self._cfg.data_dir)
        if name:
            labels["worker-name"] = name

        # Legacy workers with version 0.7.x send worker_uuid as part of registration.
        # Legacy workers with version <0.7.x don't have worker_uuid, so we use this label as part of the registration allowance.
        is_legacy_token = self._cfg.token and not self._cfg.token.startswith(
            API_KEY_PREFIX
        )
        is_legacy_worker = get_legacy_uuid(self._cfg.data_dir) is None
        is_existing_worker = get_worker_name(self._cfg.data_dir) is not None

        if (is_legacy_token or is_legacy_worker) and is_existing_worker:
            labels["gpustack.existence-check"] = "true"
        return labels

    async def _fetch_server_version(self) -> Optional[dict]:
        """
        Fetch the server version from the /version endpoint.
        Returns None if the endpoint is not available (e.g., old server).
        """
        server_url = self._cfg.get_server_url()
        version_url = f"{server_url}/version"

        try:
            async with httpx.AsyncClient(
                timeout=5.0, verify=make_ssl_context()
            ) as client:
                response = await client.get(version_url)
                if response.status_code == 404:
                    logger.warning(
                        "Server does not support version check. "
                        "Please upgrade your server to enable version verification."
                    )
                    return None
                response.raise_for_status()
                return response.json()
        except httpx.TimeoutException:
            logger.error(f"Timeout while fetching server version from {version_url}")
            raise
        except Exception as e:
            logger.error(f"Failed to fetch server version: {e}")
            raise

    async def check_server_version(self):
        """
        Check if the worker version is compatible with the server version.
        Logs a warning if versions are incompatible but allows startup to continue.
        """
        try:
            await ensure_server_tls_trust(self._cfg.get_server_url())
        except httpx.TransportError as error:
            logger.warning("Server connection failed before version check: %s", error)
        except Exception as error:
            logger.warning(
                "Failed to bootstrap server TLS before version check: %s", error
            )
            return

        try:
            server_version_info = await self._fetch_server_version()
        except Exception as e:
            logger.error(f"Server version check failed: {e}")
            return

        if server_version_info is None:
            # Old server without version endpoint - warn and continue
            logger.warning(
                "Server version unknown. Proceeding without version check. "
                "Consider upgrading your server."
            )
            return

        server_version = server_version_info.get("version", "unknown")
        server_git_commit = server_version_info.get("git_commit", "unknown")

        # The server's /version answers with the same helper, so a
        # plugin-provided build string is compared with its peer.
        worker_version, worker_git_commit = resolve_version_info()
        is_compatible = is_worker_version_compatible(worker_version, server_version)

        if not is_compatible:
            warning_msg = (
                f"Version mismatch detected:\n"
                f"  Worker version: {worker_version} (commit: {worker_git_commit})\n"
                f"  Server version: {server_version} (commit: {server_git_commit})\n\n"
                f"Please upgrade your worker to match the server version."
            )
            logger.warning(warning_msg)
        else:
            logger.info(
                f"Version check passed: worker {worker_version} matches server {server_version}"
            )
