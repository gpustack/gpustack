from typing import Any, Dict, Optional

from gpustack.api.exceptions import (
    ServiceUnavailableException,
    raise_if_response_error,
)
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import (
    ModelInstancesPublic,
    ModelInstancePublic,
    ModelInstanceMemberReport,
    ModelInstanceStopReport,
)

from .generated_model_instance_client import (
    ModelInstanceClient as GeneratedModelInstanceClient,
)


class ModelInstanceClient(GeneratedModelInstanceClient):
    """Worker reporting operations over the generated CRUD client."""

    def list_cached(
        self, params: Optional[Dict[str, Any]] = None
    ) -> ModelInstancesPublic:
        """Read the current watch snapshot without falling back to HTTP.

        A disconnected or disabled cache cannot establish current membership.
        Callers that permit control-plane HTTP should use list() instead.
        """
        if not self._enable_cache:
            raise ServiceUnavailableException(
                message="ModelInstance cache is not synchronized"
            )
        cached = self._list_from_cache(params)
        if cached is None:
            raise ServiceUnavailableException(
                message="ModelInstance cache is not synchronized"
            )
        return cached

    def get(
        self, id: int, use_cache: bool = True, *, check_configuration: bool = False
    ) -> ModelInstancePublic:
        """Fetch launch authority from the Server when configuration must match."""
        if not check_configuration:
            return super().get(id, use_cache=use_cache)
        response = self._client.get_httpx_client().get(
            f"{self._url}/{id}", params={"check_configuration": True}
        )
        raise_if_response_error(response)
        return ModelInstancePublic.model_validate(response.json())

    def delete_if_placed(
        self,
        id: int,
        worker_id: int,
        worker_ip: Optional[str],
        worker_ifname: Optional[str],
    ) -> None:
        """Delete the instance only while it keeps the given placement.

        Raises:
            PreconditionFailedException: The instance has been placed again.
        """
        response = self._client.get_httpx_client().delete(
            f"{self._url}/{id}",
            params={
                "worker_id": worker_id,
                "worker_ip": worker_ip or "",
                "worker_ifname": worker_ifname or "",
            },
        )
        raise_if_response_error(response)

    def get_pd_execution_config(self, id: int) -> PDExecutionConfig:
        response = self._client.get_httpx_client().get(
            f"{self._url}/{id}/pd-execution-config"
        )
        raise_if_response_error(response)
        return PDExecutionConfig.model_validate(response.json())

    def report_workloads(
        self,
        id: int,
        report: ModelInstanceMemberReport,
    ) -> ModelInstancePublic:
        response = self._client.get_httpx_client().put(
            f"{self._url}/{id}/workload-report",
            content=report.model_dump_json(exclude_unset=True),
            headers={"Content-Type": "application/json"},
        )
        raise_if_response_error(response)
        return ModelInstancePublic.model_validate(response.json())

    def confirm_stop(
        self, id: int, report: ModelInstanceStopReport
    ) -> ModelInstancePublic:
        response = self._client.get_httpx_client().post(
            f"{self._url}/{id}/stop-confirmation",
            content=report.model_dump_json(),
            headers={"Content-Type": "application/json"},
        )
        raise_if_response_error(response)
        return ModelInstancePublic.model_validate(response.json())
