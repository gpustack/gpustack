"""GPUStack API client for E2E testing."""

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass
class PaginatedResponse:
    """Paginated response."""

    items: list
    page: int
    per_page: int
    total: int
    total_page: int


@dataclass(frozen=True)
class StreamResult:
    """Strict verdict on one streaming chat completion.

    Frozen contract for the Dense core matrix suites: the chunk list keeps
    the final usage-only chunk (empty ``choices``), ``usage`` is the last
    non-null top-level usage seen on the stream, ``finish_reason`` the
    last non-null one, and ``done_received`` is True only when the stream
    actually delivered the ``data: [DONE]`` sentinel. A stream that ends
    without it is a protocol failure, not a normal completion, so strict
    tests must fail on ``done_received=False`` instead of treating the
    connection close as the end marker.
    """

    chunks: list
    content: str
    usage: Optional[dict]
    finish_reason: Optional[str]
    done_received: bool


class GPUStackClientError(Exception):
    """GPUStack client error."""

    def __init__(  # noqa: B042 - passing response into Exception args would change str() output, which wait helpers match on
        self, message: str, status_code: int = 0, response: Any = None
    ):
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class GPUStackClient:
    """GPUStack API client."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        admin_password: str = "",
        timeout: int = 30,
        verify_ssl: bool | str = True,
        basic_auth: bool = False,
    ):
        """
        Initialize client.

        Args:
            base_url: GPUStack server URL
            api_key: API key (takes priority)
            admin_password: Admin password (used for login if no API key)
            timeout: Request timeout (seconds)
            verify_ssl: Whether to verify SSL certificates, or a CA bundle path
            basic_auth: Authenticate with HTTP basic auth instead of the
                session-cookie login. Pre-v2.0 servers have no /auth/login
                endpoint but accept basic auth on every route.
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.admin_password = admin_password
        self.timeout = timeout
        self.verify_ssl = verify_ssl
        self.basic_auth = basic_auth

        # trust_env=False: httpx otherwise honors proxy env vars (and the
        # macOS system proxy via urllib.request.getproxies), routing requests
        # to the server under test through a local proxy that typically
        # cannot reach it. The client must always talk to the configured
        # server URL directly — a false "unreachable" probe makes auto mode
        # deploy a redundant server.
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            verify=verify_ssl,
            trust_env=False,
        )
        self._session_cookie: Optional[str] = None

    def _ensure_session(self):
        """Login lazily before the first authenticated request."""
        if self.api_key or not self.admin_password or self._session_cookie:
            return
        if self.basic_auth:
            self._client.auth = ("admin", self.admin_password)
            self._session_cookie = "basic-auth"
            return
        self._login()

    def _login(self):
        """Login with password to get a session cookie.

        Retries transient failures (transport errors and 502/503/504) for up
        to a minute: right after startup the server can briefly flap behind
        the gateway even though the health endpoints already respond, and
        login is typically the first request a fresh client makes. Permanent
        failures (e.g. wrong password) still fail fast.
        """
        deadline = time.monotonic() + 60
        interval = 3
        while True:
            try:
                response = self._client.post(
                    "/auth/login",
                    data={"username": "admin", "password": self.admin_password},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
            except httpx.TransportError as e:
                if time.monotonic() + interval > deadline:
                    raise GPUStackClientError(
                        f"Login failed ({self.base_url}): {e}"
                    ) from e
                logger.warning(f"Login request error ({e}), retrying")
                time.sleep(interval)
                continue

            if response.status_code == 200:
                break
            transient = response.status_code in (502, 503, 504)
            if not transient or time.monotonic() + interval > deadline:
                raise GPUStackClientError(
                    f"Login failed ({self.base_url}): {response.text}",
                    status_code=response.status_code,
                    response=response,
                )
            logger.warning(f"Login returned {response.status_code}, retrying")
            time.sleep(interval)

        self._session_cookie = response.cookies.get("gpustack_session")
        logger.info("Successfully logged in to GPUStack")

    def _get_headers(self) -> dict:
        """Get request headers."""
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[dict] = None,
        json: Optional[dict] = None,
        data: Optional[dict] = None,
        **kwargs,
    ) -> httpx.Response:
        """Send request."""
        url = path if path.startswith("http") else path
        headers = self._get_headers()
        headers.update(kwargs.pop("headers", {}))

        self._ensure_session()

        response = self._client.request(
            method,
            url,
            params=params,
            json=json,
            data=data,
            headers=headers,
            **kwargs,
        )

        if response.status_code == 401 and self.admin_password and not self.api_key:
            # Session expired (e.g. server restarted); re-login once and retry
            self._session_cookie = None
            self._ensure_session()
            response = self._client.request(
                method,
                url,
                params=params,
                json=json,
                data=data,
                headers=headers,
                **kwargs,
            )

        if response.status_code >= 400:
            raise GPUStackClientError(
                f"Request failed: {method} {url} - {response.status_code}: {response.text}",
                status_code=response.status_code,
                response=response,
            )

        return response

    def _get(self, path: str, **kwargs) -> Any:
        """GET request."""
        return self._request("GET", path, **kwargs).json()

    def _post(self, path: str, **kwargs) -> Any:
        """POST request."""
        return self._request("POST", path, **kwargs).json()

    def _patch(self, path: str, **kwargs) -> Any:
        """PATCH request."""
        return self._request("PATCH", path, **kwargs).json()

    def _put(self, path: str, **kwargs) -> Any:
        """PUT request."""
        return self._request("PUT", path, **kwargs).json()

    def _delete(self, path: str, **kwargs) -> Optional[Any]:
        """DELETE request."""
        response = self._request("DELETE", path)
        if response.text:
            return response.json()
        return None

    def get_ota_source(self, kind: str) -> dict:
        """Read one OTA source configuration (e.g. built-in-backend)."""
        return self._get(f"/v2/ota-sources/{kind}")

    def put_ota_source(
        self, kind: str, config: dict, timeout: Optional[int] = None
    ) -> dict:
        """Replace one OTA source configuration (a full upsert body).

        The server fetches a URL source synchronously inside the PUT, so
        callers may pass a longer per-request timeout than the client
        default for sources on a slow link (e.g. a remote OTA channel).
        """
        kwargs = {"timeout": timeout} if timeout is not None else {}
        return self._put(f"/v2/ota-sources/{kind}", json=config, **kwargs)

    def close(self):
        """Close client."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # ==================== Health & Version ====================

    def health_check(self) -> bool:
        """Health check."""
        try:
            response = self._client.get("/healthz")
            return response.status_code == 200
        except Exception:
            return False

    def ready_check(self) -> bool:
        """Ready check."""
        try:
            response = self._client.get("/readyz")
            return response.status_code == 200
        except Exception:
            return False

    def get_version(self) -> dict:
        """Get version info."""
        return self._get("/version")

    # ==================== Auth ====================

    def get_auth_config(self) -> dict:
        """Get auth configuration."""
        return self._get("/auth/config")

    # ==================== License (Enterprise) ====================

    def get_license_status(self) -> dict:
        """Get enterprise license status."""
        return self._get("/v2/enterprise/licenses/status")

    def import_license(self, content: bytes, filename: str = "license.lic") -> dict:
        """Upload an enterprise license file."""
        return self._request(
            "POST",
            "/v2/enterprise/licenses",
            files={"file": (filename, content, "application/octet-stream")},
        ).json()

    def login(self, username: str, password: str) -> bool:
        """Login."""
        response = self._client.post(
            "/auth/login",
            data={"username": username, "password": password},
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        return response.status_code == 200

    def update_password(self, current_password: str, new_password: str) -> dict:
        """Update password."""
        return self._post(
            "/auth/update-password",
            json={
                "current_password": current_password,
                "new_password": new_password,
            },
        )

    # ==================== User Management ====================

    def list_users(self, page: int = 1, per_page: int = 100, **kwargs) -> dict:
        """List users."""
        params = {"page": page, "perPage": per_page, **kwargs}
        return self._get("/v2/users", params=params)

    def get_user(self, user_id: int) -> dict:
        """Get user by ID."""
        return self._get(f"/v2/users/{user_id}")

    def get_current_user(self) -> dict:
        """Get current user."""
        return self._get("/v2/users/me")

    def create_user(
        self,
        username: str,
        password: str,
        is_admin: bool = False,
        full_name: str = "",
    ) -> dict:
        """Create user."""
        return self._post(
            "/v2/users",
            json={
                "username": username,
                "password": password,
                "is_admin": is_admin,
                "full_name": full_name,
            },
        )

    def delete_user(self, user_id: int) -> None:
        """Delete user."""
        self._delete(f"/v2/users/{user_id}")

    # ==================== API Key Management ====================

    def list_api_keys(self, user_id: str = "") -> dict:
        """List API keys."""
        params = {}
        if user_id:
            params["user_id"] = user_id
        return self._get("/v2/api-keys", params=params)

    def create_api_key(
        self,
        name: str,
        description: str = "",
        expires_in: Optional[int] = None,
        scope: list = None,
    ) -> dict:
        """Create API key."""
        data = {"name": name, "description": description}
        if expires_in:
            data["expires_in"] = expires_in
        if scope:
            data["scope"] = scope
        return self._post("/v2/api-keys", json=data)

    def delete_api_key(self, key_id: int) -> None:
        """Delete API key."""
        self._delete(f"/v2/api-keys/{key_id}")

    # ==================== Legacy (pre-v2.0) API ====================
    # Endpoints that existed before the management API moved to /v2/*.
    # Used only by the legacy data-migration upgrade test against the
    # old-version server; pair with basic_auth=True, as pre-v2.0 servers
    # have no /auth/login.

    def list_api_keys_legacy(self) -> dict:
        """List API keys on a pre-v2.0 server."""
        return self._get("/v1/api-keys")

    def create_api_key_legacy(self, name: str, description: str = "") -> dict:
        """Create an API key on a pre-v2.0 server."""
        return self._post(
            "/v1/api-keys", json={"name": name, "description": description}
        )

    def list_users_legacy(self, page: int = 1, per_page: int = 100) -> dict:
        """List users on a pre-v2.0 server."""
        return self._get("/v1/users", params={"page": page, "perPage": per_page})

    def list_workers_legacy(self) -> dict:
        """List workers on a pre-v2.0 server."""
        return self._get("/v1/workers")

    def get_current_user_legacy(self) -> dict:
        """Get current user on a pre-v2.0 server."""
        return self._get("/v1/users/me")

    # ==================== Model Management ====================

    def list_models(
        self,
        page: int = 1,
        per_page: int = 100,
        state: str = "",
        categories: list = None,
        cluster_id: int = None,
        **kwargs,
    ) -> dict:
        """List models."""
        params = {"page": page, "perPage": per_page, **kwargs}
        if state:
            params["state"] = state
        if categories:
            params["categories"] = categories
        if cluster_id:
            params["cluster_id"] = cluster_id
        return self._get("/v2/models", params=params)

    def get_model(self, model_id: int) -> dict:
        """Get model by ID."""
        return self._get(f"/v2/models/{model_id}")

    def get_model_by_name(self, name: str) -> Optional[dict]:
        """Get model by name."""
        result = self.list_models(search=name)
        for model in result.get("items", []):
            if model.get("name") == name:
                return model
        return None

    def create_model(
        self,
        name: str,
        source: str = "huggingface",
        huggingface_repo_id: str = "",
        replicas: int = 1,
        backend: str = "vLLM",
        backend_version: str = None,
        categories: list = None,
        backend_parameters: list = None,
        gpu_selector: dict = None,
        worker_selector: dict = None,
        cluster_id: int = None,
        enable_model_route: bool = True,
        **kwargs,
    ) -> dict:
        """Create model."""
        data = {
            "name": name,
            "source": source,
            "replicas": replicas,
            "backend": backend,
            "enable_model_route": enable_model_route,
        }
        if huggingface_repo_id:
            data["huggingface_repo_id"] = huggingface_repo_id
        if backend_version:
            data["backend_version"] = backend_version
        if categories:
            data["categories"] = categories
        if backend_parameters:
            data["backend_parameters"] = backend_parameters
        if gpu_selector:
            data["gpu_selector"] = gpu_selector
        if worker_selector:
            data["worker_selector"] = worker_selector
        if cluster_id:
            data["cluster_id"] = cluster_id
        data.update(kwargs)
        return self._post("/v2/models", json=data)

    def update_model(self, model_id: int, **kwargs) -> dict:
        """Update model."""
        if "name" not in kwargs or "source" not in kwargs:
            # The update endpoint expects the full model body; merge in the
            # stored fields when the caller only passes a partial change.
            current = self.get_model(model_id)
            for key in (
                "name",
                "source",
                "huggingface_repo_id",
                "huggingface_filename",
                "model_scope_model_id",
                "model_scope_file_path",
                "local_path",
            ):
                if key not in kwargs and current.get(key) is not None:
                    kwargs[key] = current[key]
        return self._put(f"/v2/models/{model_id}", json=kwargs)

    def restart_model(self, model_id: int) -> dict:
        """Restart all instances of a model."""
        return self._post(f"/v2/models/{model_id}/restart")

    def delete_model(self, model_id: int) -> None:
        """Delete model."""
        self._delete(f"/v2/models/{model_id}")

    # ==================== Model Instances ====================

    def list_model_instances(
        self,
        model_id: int = None,
        worker_id: int = None,
        state: str = "",
        **kwargs,
    ) -> dict:
        """List model instances."""
        params = {**kwargs}
        if model_id:
            params["model_id"] = model_id
        if worker_id:
            params["worker_id"] = worker_id
        if state:
            params["state"] = state
        return self._get("/v2/model-instances", params=params)

    def get_model_instance(self, instance_id: int) -> dict:
        """Get model instance by ID."""
        return self._get(f"/v2/model-instances/{instance_id}")

    def get_model_instance_log_options(self, instance_id: int) -> dict:
        """Get available log sources for a model instance."""
        return self._get(f"/v2/model-instances/{instance_id}/log-options")

    def get_model_instance_logs(
        self,
        instance_id: int,
        tail: int = 100,
        previous: bool = False,
        worker_id: Optional[int] = None,
        source: Optional[str] = None,
    ) -> str:
        """Get model instance logs.

        Args:
            instance_id: Instance ID
            tail: Number of log lines
            previous: Read the logs of the restart before the current one
            worker_id: Worker that owns the selected log source
            source: Log source selector returned by get_model_instance_log_options
        """
        params = {"tail": tail}
        if previous:
            params["previous"] = "true"
        if worker_id is not None:
            params["worker_id"] = worker_id
        if source is not None:
            params["source"] = source
        response = self._request(
            "GET",
            f"/v2/model-instances/{instance_id}/logs",
            params=params,
        )
        return response.text

    def download_model_instance_logs(
        self,
        instance_id: int,
        worker_id: Optional[int] = None,
        source: Optional[str] = None,
    ) -> httpx.Response:
        """Download an instance's complete current logs (always full, no tail).

        Without a selector every stream is collected: a single stream
        answers plain text, several answer a flat zip. A worker_id+source
        pair downloads exactly that one stream as plain text.
        """
        params = {}
        if worker_id is not None:
            params["worker_id"] = worker_id
        if source is not None:
            params["source"] = source
        return self._request(
            "GET",
            f"/v2/model-instances/{instance_id}/logs/download",
            params=params,
        )

    def delete_model_instance(self, instance_id: int) -> None:
        """Delete model instance."""
        self._delete(f"/v2/model-instances/{instance_id}")

    def create_model_evaluation(
        self, model_specs: list, cluster_id: Optional[int] = None
    ) -> dict:
        """Evaluate model specs for compatibility and schedulability.

        Returns the per-spec verdicts: ``compatible``, the refusal
        messages when a spec does not fit, and the quantified resource
        claim/demand figures.
        """
        data = {"model_specs": model_specs}
        if cluster_id is not None:
            data["cluster_id"] = cluster_id
        return self._post("/v2/model-evaluations", json=data)

    # ==================== Worker Management ====================

    def list_workers(
        self,
        state: str = "",
        cluster_id: int = None,
        **kwargs,
    ) -> dict:
        """List workers."""
        params = {**kwargs}
        if state:
            params["state"] = state
        if cluster_id:
            params["cluster_id"] = cluster_id
        return self._get("/v2/workers", params=params)

    def get_worker(self, worker_id: int) -> dict:
        """Get worker by ID."""
        return self._get(f"/v2/workers/{worker_id}")

    def get_model_metrics(self, model_id: int, **params) -> dict:
        """Get the monitoring series of a model.

        Served by a GPUStack with the metrics store (``start``, ``end``,
        ``view`` and the other range parameters are passed through); a
        server without it answers 404.
        """
        return self._get(f"/v2/models/{model_id}/metrics", params=params)

    def update_worker(self, worker_id: int, **kwargs) -> dict:
        """Update worker."""
        if "name" not in kwargs:
            current = self.get_worker(worker_id)
            kwargs = {"name": current["name"], **kwargs}
        return self._put(f"/v2/workers/{worker_id}", json=kwargs)

    def delete_worker(self, worker_id: int) -> None:
        """Delete worker."""
        self._delete(f"/v2/workers/{worker_id}")

    def set_worker_maintenance(
        self,
        worker_id: int,
        enabled: bool,
        message: str = "",
    ) -> dict:
        """Set worker maintenance mode."""
        return self.update_worker(
            worker_id,
            maintenance={"enabled": enabled, "message": message},
        )

    # ==================== Cluster Management ====================

    def list_clusters(self, **kwargs) -> dict:
        """List clusters."""
        return self._get("/v2/clusters", params=kwargs)

    def get_cluster(self, cluster_id: int) -> dict:
        """Get cluster by ID."""
        return self._get(f"/v2/clusters/{cluster_id}")

    def get_default_cluster(self) -> Optional[dict]:
        """Get default cluster."""
        result = self.list_clusters()
        for cluster in result.get("items", []):
            if cluster.get("is_default"):
                return cluster
        return None

    def create_cluster(
        self,
        name: str,
        provider: str,
        credential_id: int = None,
        **kwargs,
    ) -> dict:
        """Create cluster."""
        data = {"name": name, "provider": provider}
        if credential_id:
            data["credential_id"] = credential_id
        data.update(kwargs)
        return self._post("/v2/clusters", json=data)

    def delete_cluster(self, cluster_id: int) -> None:
        """Delete cluster."""
        self._delete(f"/v2/clusters/{cluster_id}")

    def get_registration_token(self, cluster_id: int) -> dict:
        """Get worker registration token."""
        return self._get(f"/v2/clusters/{cluster_id}/registration-token")

    def get_k8s_manifests(self, cluster_id: int, **kwargs) -> str:
        """Get Kubernetes deployment manifests.

        Query passthrough for the render options, notably the repeatable
        ``runtime`` vendor list (e.g. runtime=["nvidia"]): without it the
        manifest renders only the CPU worker DaemonSet, which schedules
        nothing on GPU-only nodes.
        """
        response = self._request(
            "GET", f"/v2/clusters/{cluster_id}/manifests", params=kwargs
        )
        return response.text

    # ==================== GPU Service ====================

    def list_gpu_instance_types(self, **kwargs) -> dict:
        """List GPU instance types (record table by default)."""
        return self._get("/v2/gpu-instance-types", params=kwargs)

    def list_gpu_instances(self, **kwargs) -> dict:
        """List GPU instances."""
        return self._get("/v2/gpu-instances", params=kwargs)

    def get_gpu_instance(self, instance_id: int) -> dict:
        """Get a GPU instance by ID."""
        return self._get(f"/v2/gpu-instances/{instance_id}")

    def create_gpu_instance(self, payload: dict) -> dict:
        """Create a GPU instance from a full create payload.

        The spec uses camelCase keys (type/image/imagePullPolicy/ports/env/
        volume/...); only the name and cluster id are flat fields.
        """
        return self._post("/v2/gpu-instances", json=payload)

    def update_gpu_instance(self, instance_id: int, **kwargs) -> dict:
        """Update a GPU instance."""
        return self._put(f"/v2/gpu-instances/{instance_id}", json=kwargs)

    def delete_gpu_instance(self, instance_id: int) -> Optional[dict]:
        """Delete a GPU instance (202, soft until the CR is confirmed gone)."""
        return self._delete(f"/v2/gpu-instances/{instance_id}")

    def stop_gpu_instance(self, instance_id: int) -> dict:
        """Stop a GPU instance (202)."""
        return self._put(f"/v2/gpu-instances/{instance_id}/stop")

    def start_gpu_instance(self, instance_id: int) -> dict:
        """Start a stopped GPU instance (202)."""
        return self._put(f"/v2/gpu-instances/{instance_id}/start")

    # ==================== Model Provider ====================

    def list_model_providers(self, **kwargs) -> dict:
        """List model providers."""
        return self._get("/v2/model-providers", params=kwargs)

    def get_model_provider(self, provider_id: int) -> dict:
        """Get model provider by ID."""
        return self._get(f"/v2/model-providers/{provider_id}")

    def create_model_provider(
        self,
        name: str,
        config: dict,
        models: list = None,
        api_tokens: list = None,
        **kwargs,
    ) -> dict:
        """Create model provider."""
        data = {"name": name, "config": config}
        if models:
            data["models"] = models
        if api_tokens:
            data["api_tokens"] = api_tokens
        data.update(kwargs)
        return self._post("/v2/model-providers", json=data)

    def update_model_provider(self, provider_id: int, **kwargs) -> dict:
        """Update model provider."""
        return self._put(f"/v2/model-providers/{provider_id}", json=kwargs)

    def delete_model_provider(self, provider_id: int) -> None:
        """Delete model provider."""
        self._delete(f"/v2/model-providers/{provider_id}")

    def test_provider_model(
        self,
        provider_id: int = None,
        config: dict = None,
        model_name: str = "",
        api_token: str = "",
    ) -> dict:
        """Test provider model connection."""
        data = {"model_name": model_name}
        if config:
            data["config"] = config
        if api_token:
            data["api_token"] = api_token

        if provider_id:
            return self._post(
                f"/v2/model-providers/{provider_id}/test-model", json=data
            )
        return self._post("/v2/model-providers/test-model", json=data)

    # ==================== Model Route ====================

    def list_model_routes(self, **kwargs) -> dict:
        """List model routes."""
        return self._get("/v2/model-routes", params=kwargs)

    def get_model_route(self, route_id: int) -> dict:
        """Get model route by ID."""
        return self._get(f"/v2/model-routes/{route_id}")

    def get_model_route_by_name(self, name: str) -> Optional[dict]:
        """Get model route by name."""
        result = self.list_model_routes(search=name)
        for route in result.get("items", []):
            if route.get("name") == name:
                return route
        return None

    def list_model_route_targets(self, **kwargs) -> dict:
        """List model route targets, e.g. by route_id."""
        return self._get("/v2/model-route-targets", params=kwargs)

    def create_model_route(
        self,
        name: str,
        targets: list,
        categories: list = None,
        **kwargs,
    ) -> dict:
        """Create model route."""
        data = {"name": name, "targets": targets}
        if categories:
            data["categories"] = categories
        data.update(kwargs)
        return self._post("/v2/model-routes", json=data)

    def update_model_route(self, route_id: int, **kwargs) -> dict:
        """Update model route."""
        return self._put(f"/v2/model-routes/{route_id}", json=kwargs)

    def delete_model_route(self, route_id: int) -> None:
        """Delete model route."""
        self._delete(f"/v2/model-routes/{route_id}")

    def add_route_targets(self, route_id: int, targets: list) -> dict:
        """Add targets to route."""
        return self._post(
            f"/v2/model-routes/{route_id}/add-targets",
            json={"targets": targets},
        )

    # ==================== GPU Devices ====================

    def list_gpu_devices(self, **kwargs) -> dict:
        """List GPU devices."""
        return self._get("/v2/gpu-devices", params=kwargs)

    # ==================== Catalog ====================

    def list_catalog_models(self, **kwargs) -> dict:
        """List catalog models."""
        return self._get("/v2/model-sets", params=kwargs)

    def get_catalog_model(self, model_id: int) -> dict:
        """Get catalog model by ID."""
        result = self.list_catalog_models(page=1, perPage=1000)
        for item in result.get("items", []):
            if item.get("id") == model_id:
                return item
        raise GPUStackClientError(f"Catalog model not found: {model_id}")

    def get_catalog_model_specs(self, model_id: int, **kwargs) -> dict:
        """Get deployment specs of a catalog model.

        Pass ``cluster_id`` to keep only specs compatible with that cluster.
        """
        return self._get(f"/v2/model-sets/{model_id}/specs", params=kwargs)

    # ==================== Benchmarks ====================

    def list_benchmarks(self, **kwargs) -> dict:
        """List benchmarks."""
        return self._get("/v2/benchmarks", params=kwargs)

    def get_benchmark(self, benchmark_id: int) -> dict:
        """Get benchmark by ID."""
        return self._get(f"/v2/benchmarks/{benchmark_id}")

    def create_benchmark(
        self,
        name: str,
        model_id: int,
        **kwargs,
    ) -> dict:
        """Create benchmark."""
        data = {"name": name, "model_id": model_id}
        data.update(kwargs)
        return self._post("/v2/benchmarks", json=data)

    def delete_benchmark(self, benchmark_id: int) -> None:
        """Delete benchmark."""
        self._delete(f"/v2/benchmarks/{benchmark_id}")

    def get_benchmark_results(
        self, benchmark_id: int, include_raw: bool = False
    ) -> list:
        """Get a benchmark's per-point results.

        Args:
            benchmark_id: Benchmark to read.
            include_raw: Include each point's raw_metrics dump; off for a
                caller that only needs the load curve, which keeps a
                multi-point grid from pulling megabytes per read.
        """
        return self._get(
            f"/v2/benchmarks/{benchmark_id}/results",
            params={"include_raw": include_raw},
        )

    def stop_benchmark(self, benchmark_id: int) -> dict:
        """Stop a queued, pending or running benchmark."""
        return self._patch(
            f"/v2/benchmarks/{benchmark_id}/state", json={"state": "stopped"}
        )

    # ==================== OpenAI Compatible API ====================

    def openai_list_models(self) -> dict:
        """List OpenAI compatible models."""
        return self._get("/v1/models")

    def chat_completion(
        self,
        model: str,
        messages: list,
        stream: bool = False,
        extra_headers: Optional[dict] = None,
        **kwargs,
    ) -> dict:
        """Chat completion.

        Args:
            extra_headers: Additional request headers, e.g. a session-id
                the gateway's session-affinity plugin reads.
        """
        data = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        data.update(kwargs)
        if extra_headers:
            return self._post("/v1/chat/completions", json=data, headers=extra_headers)
        return self._post("/v1/chat/completions", json=data)

    def _openai_stream_events(
        self,
        endpoint: str,
        data: dict,
        extra_headers: Optional[dict] = None,
    ) -> Iterator[str]:
        """Yield the SSE data payloads of a streaming OpenAI request.

        The response body is consumed lazily, so a caller that keeps the
        generator open holds the request in flight, and a caller that
        stops iterating and closes the generator aborts the request
        mid-stream. The ``[DONE]`` sentinel is yielded like any other
        payload so strict callers can prove it was actually read from the
        wire instead of inferring it from the connection closing.

        Raises:
            GPUStackClientError: Non-2xx response, with the status code
                and body attached.
        """
        headers = self._get_headers()
        if extra_headers:
            headers.update(extra_headers)
        self._ensure_session()
        for attempt in range(2):
            with self._client.stream(
                "POST", endpoint, json=data, headers=headers
            ) as response:
                if (
                    response.status_code == 401
                    and attempt == 0
                    and self.admin_password
                    and not self.api_key
                ):
                    # Session expired (e.g. server restarted); re-login once
                    self._session_cookie = None
                    self._ensure_session()
                    continue
                if response.status_code >= 400:
                    body = response.read().decode(errors="replace")
                    raise GPUStackClientError(
                        f"Request failed: POST {endpoint} - "
                        f"{response.status_code}: {body}",
                        status_code=response.status_code,
                    )
                for line in response.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    yield line[len("data: ") :].strip()
                return

    def _chat_completion_stream_events(
        self,
        model: str,
        messages: list,
        extra_headers: Optional[dict] = None,
        **kwargs,
    ) -> Iterator[str]:
        """Yield the SSE data payloads of a streaming chat completion.

        Args:
            extra_headers: Additional request headers, e.g. a session-id
                the gateway's session-affinity plugin reads.
        """
        data = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        data.update(kwargs)
        yield from self._openai_stream_events(
            "/v1/chat/completions", data, extra_headers=extra_headers
        )

    def chat_completion_stream_chunks(
        self,
        model: str,
        messages: list,
        extra_headers: Optional[dict] = None,
        **kwargs,
    ) -> Iterator[dict]:
        """Yield SSE chunk dicts of a streaming chat completion as they arrive.

        The response body is consumed lazily, so a caller that keeps the
        generator open holds the request in flight — the basis for tests
        that occupy LB reservation slots with slow requests — and a
        caller that stops iterating and closes the generator aborts the
        request mid-stream.

        Args:
            extra_headers: Additional request headers, e.g. a session-id
                the gateway's session-affinity plugin reads.

        Raises:
            GPUStackClientError: Non-2xx response, with the status code
                and body attached.
        """
        for payload in self._chat_completion_stream_events(
            model, messages, extra_headers=extra_headers, **kwargs
        ):
            if payload == "[DONE]":
                return
            yield json.loads(payload)

    @staticmethod
    def _assemble_stream_result(
        chunks: list, done_received: bool, chat: bool
    ) -> StreamResult:
        """Reduce consumed stream chunks to the frozen StreamResult.

        ``chat`` selects the delta.content (chat completions) or text
        (completions) flavor of the content assembly; usage, finish
        reason and the [DONE] flag are read the same way for both.
        """
        if chat:
            content = "".join(
                delta.get("content") or ""
                for chunk in chunks
                for choice in chunk.get("choices", [])
                for delta in [choice.get("delta", {})]
            )
        else:
            content = "".join(
                choice.get("text") or ""
                for chunk in chunks
                for choice in chunk.get("choices", [])
            )
        usage = None
        for chunk in chunks:
            if chunk.get("usage"):
                usage = chunk["usage"]
        finish_reason = None
        for chunk in chunks:
            for choice in chunk.get("choices", []):
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

        return StreamResult(
            chunks=chunks,
            content=content,
            usage=usage,
            finish_reason=finish_reason,
            done_received=done_received,
        )

    @classmethod
    def _consume_stream_result(cls, events: Iterator[str], chat: bool) -> StreamResult:
        """Consume an SSE event generator into a strict StreamResult."""
        chunks: list = []
        done_received = False
        for payload in events:
            if payload == "[DONE]":
                done_received = True
                break
            chunks.append(json.loads(payload))
        return cls._assemble_stream_result(chunks, done_received, chat)

    def chat_completion_stream_result(
        self,
        model: str,
        messages: list,
        **kwargs,
    ) -> StreamResult:
        """Streaming chat completion reduced to a strict StreamResult.

        Callers that need to assert on the wire protocol (the ``[DONE]``
        sentinel, the final usage-only chunk) use this instead of
        chat_completion_stream, which only returns assembled content.

        Returns:
            A StreamResult with the raw chunks (including the usage-only
            chunk when the server sends one), the assembled content, the
            last non-null usage, the last non-null finish_reason, and
            whether ``[DONE]`` actually arrived.
        """
        return self._consume_stream_result(
            self._chat_completion_stream_events(model, messages, **kwargs), chat=True
        )

    def completion_stream_result(
        self,
        model: str,
        prompt: str,
        **kwargs,
    ) -> StreamResult:
        """Streaming text completion reduced to a strict StreamResult.

        Same frozen contract as chat_completion_stream_result; ``content``
        is the assembled ``choices[].text`` of the completion chunks, so
        judges can treat both endpoints uniformly.

        Returns:
            A StreamResult with the raw chunks, the assembled text, the
            last non-null usage, the last non-null finish_reason, and
            whether ``[DONE]`` actually arrived.
        """
        data = {
            "model": model,
            "prompt": prompt,
            "stream": True,
        }
        data.update(kwargs)
        return self._consume_stream_result(
            self._openai_stream_events("/v1/completions", data), chat=False
        )

    def chat_completion_stream(
        self,
        model: str,
        messages: list,
        **kwargs,
    ) -> tuple[str, list[dict]]:
        """Streaming chat completion over SSE.

        Reads the stream chunk by chunk instead of buffering the whole
        response.

        Returns:
            A tuple of the assembled content and the raw chunk dicts,
            so tests can assert on both the output and the chunk shape.
        """
        chunks = list(self.chat_completion_stream_chunks(model, messages, **kwargs))

        content = "".join(
            delta.get("content") or ""
            for chunk in chunks
            for choice in chunk.get("choices", [])
            for delta in [choice.get("delta", {})]
        )
        return content, chunks

    def completion(
        self,
        model: str,
        prompt: str,
        stream: bool = False,
        **kwargs,
    ) -> dict:
        """Text completion."""
        data = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
        }
        data.update(kwargs)
        return self._post("/v1/completions", json=data)

    def embedding(self, model: str, input: str | list, **kwargs) -> dict:
        """Embedding."""
        data = {"model": model, "input": input}
        data.update(kwargs)
        return self._post("/v1/embeddings", json=data)

    def rerank(
        self,
        model: str,
        query: str,
        documents: list,
        **kwargs,
    ) -> dict:
        """Rerank documents against a query."""
        data = {"model": model, "query": query, "documents": documents}
        data.update(kwargs)
        return self._post("/v1/rerank", json=data)

    def audio_speech(
        self,
        model: str,
        input: str,
        voice: str = "alloy",
        **kwargs,
    ) -> bytes:
        """Text to speech."""
        data = {
            "model": model,
            "input": input,
            "voice": voice,
        }
        data.update(kwargs)
        response = self._request("POST", "/v1/audio/speech", json=data)
        return response.content

    def audio_transcription(
        self,
        model: str,
        file: bytes,
        filename: str = "audio.wav",
        **kwargs,
    ) -> dict:
        """Speech to text."""
        files = {"file": (filename, file)}
        data = {"model": model}
        data.update(kwargs)
        return self._post("/v1/audio/transcriptions", data=data, files=files)

    def image_generation(
        self,
        model: str,
        prompt: str,
        n: int = 1,
        size: str = "1024x1024",
        **kwargs,
    ) -> dict:
        """Image generation."""
        data = {
            "model": model,
            "prompt": prompt,
            "n": n,
            "size": size,
        }
        data.update(kwargs)
        return self._post("/v1/images/generations", json=data)

    # ==================== Dashboard ====================

    def get_dashboard(self) -> dict:
        """Get dashboard data."""
        return self._get("/v2/dashboard")

    # ==================== Usage ====================

    def get_usage_meta(self, **kwargs) -> dict:
        """Get usage metadata: metrics, granularities, group_bys, filters."""
        return self._get("/v2/usage/meta", **kwargs)

    def get_usage_breakdown(self, **payload) -> dict:
        """Aggregate usage rows (group_by, date range, filters, paging)."""
        return self._post("/v2/usage/breakdown", json=payload)

    def export_usage_breakdown(self, **payload) -> httpx.Response:
        """Export usage as a downloadable file, returning the raw response."""
        return self._request(
            "POST",
            "/v2/usage/breakdown/export",
            json=payload,
        )

    # ==================== Cloud Credentials ====================

    def list_cloud_credentials(self, **kwargs) -> dict:
        """List cloud credentials."""
        return self._get("/v2/cloud-credentials", params=kwargs)

    def create_cloud_credential(
        self,
        name: str,
        provider: str,
        config: dict,
        **kwargs,
    ) -> dict:
        """Create cloud credential."""
        data = {"name": name, "provider": provider, "config": config}
        data.update(kwargs)
        return self._post("/v2/cloud-credentials", json=data)

    def delete_cloud_credential(self, credential_id: int) -> None:
        """Delete cloud credential."""
        self._delete(f"/v2/cloud-credentials/{credential_id}")

    # ==================== Worker Pools ====================

    def list_worker_pools(self, cluster_id: int = None, **kwargs) -> dict:
        """List worker pools."""
        params = {**kwargs}
        if cluster_id:
            params["cluster_id"] = cluster_id
        return self._get("/v2/worker-pools", params=params)

    def create_worker_pool(
        self,
        cluster_id: int,
        name: str,
        replicas: int = 1,
        **kwargs,
    ) -> dict:
        """Create worker pool."""
        data = {"name": name, "replicas": replicas}
        data.update(kwargs)
        return self._post(f"/v2/clusters/{cluster_id}/worker-pools", json=data)

    def update_worker_pool(self, pool_id: int, **kwargs) -> dict:
        """Update worker pool."""
        return self._put(f"/v2/worker-pools/{pool_id}", json=kwargs)

    def delete_worker_pool(self, pool_id: int) -> None:
        """Delete worker pool."""
        self._delete(f"/v2/worker-pools/{pool_id}")
