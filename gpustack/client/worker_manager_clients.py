from typing import Any, Dict, Optional

from gpustack.api.exceptions import raise_if_response_error
from gpustack.schemas.workers import (
    WorkerStatusPublic,
    WorkerCreate,
    WorkerRegistrationPublic,
)
from .generated_http_client import HTTPClient

REGISTRATION_IDEMPOTENCY_HEADER = "X-Idempotency-Key"


class WorkerStatusClient:
    def __init__(self, client: HTTPClient):
        self._client = client
        self._url = "/worker-status"

    def create(
        self,
        model_create: WorkerStatusPublic,
        *,
        include_identity: bool = False,
    ) -> Optional[Dict[str, Any]]:
        kwargs: Dict[str, Any] = {
            "content": model_create.model_dump_json(),
            "headers": {"Content-Type": "application/json"},
        }
        if include_identity:
            kwargs["params"] = {"include_identity": "true"}
        response = self._client.get_httpx_client().post(self._url, **kwargs)
        raise_if_response_error(response)
        if include_identity and getattr(response, "status_code", 204) == 200:
            payload = response.json()
            return payload if isinstance(payload, dict) else None
        return None

    async def create_async(
        self,
        model_create: WorkerStatusPublic,
        *,
        include_identity: bool = False,
    ) -> Optional[Dict[str, Any]]:
        kwargs: Dict[str, Any] = {
            "content": model_create.model_dump_json(),
            "headers": {"Content-Type": "application/json"},
        }
        if include_identity:
            kwargs["params"] = {"include_identity": "true"}
        response = await self._client.get_async_httpx_client().post(self._url, **kwargs)
        raise_if_response_error(response)
        if include_identity and getattr(response, "status_code", 204) == 200:
            payload = response.json()
            return payload if isinstance(payload, dict) else None
        return None


class WorkerRegistrationClient:
    def __init__(self, client: HTTPClient):
        self._client = client
        self._url = "/workers"

    @staticmethod
    def _headers(idempotency_key: Optional[str]) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if idempotency_key:
            headers[REGISTRATION_IDEMPOTENCY_HEADER] = idempotency_key
        return headers

    def create(self, model_create: WorkerCreate, idempotency_key: Optional[str] = None):
        response = self._client.get_httpx_client().post(
            self._url,
            content=model_create.model_dump_json(),
            headers=self._headers(idempotency_key),
        )
        raise_if_response_error(response)
        return WorkerRegistrationPublic.model_validate(response.json())

    async def create_async(
        self, model_create: WorkerCreate, idempotency_key: Optional[str] = None
    ):
        response = await self._client.get_async_httpx_client().post(
            self._url,
            content=model_create.model_dump_json(),
            headers=self._headers(idempotency_key),
        )
        raise_if_response_error(response)
        return WorkerRegistrationPublic.model_validate(response.json())

    async def aclose(self) -> None:
        """Close the underlying HTTP client, releasing pooled connections.

        The registration client is single-use; without an explicit close its
        keep-alive connection is stranded until the process exits, because
        httpcore only reaps dead pooled connections on the next request.
        """
        await self._client.aclose()
