from datetime import datetime, timezone
from typing import Any, Dict, Optional

from gpustack.api.exceptions import (
    ServiceUnavailableException,
    raise_if_response_error,
)
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import (
    ModelInstancesPublic,
    ModelInstancePublic,
    ModelInstanceUpdate,
    ModelInstanceMemberReport,
    ModelInstanceStopReport,
)

from .generated_model_instance_client import (
    ModelInstanceClient as GeneratedModelInstanceClient,
)


def _as_utc(value: Optional[datetime]) -> Optional[datetime]:
    """A naive timestamp is UTC: ``UTCDateTime`` stores it that way, and the
    cache and the update response do not always agree on carrying the zone."""
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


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

    def update(self, id: int, model_update: ModelInstanceUpdate):
        updated = super().update(id, model_update)
        self._remember_own_write(updated)
        return updated

    def _remember_own_write(self, updated: ModelInstancePublic) -> None:
        """Take what the Server accepted into the watch cache at once.

        The cache otherwise learns of this Worker's own report -- a replica
        turning RUNNING, say -- only when the Server's event comes back over
        the watch. The gateway hears of the same change through the Server
        and may send the replica requests first; the Worker turned those away
        with 404 because its cache still said "starting". Only a replica the
        cache holds is replaced, so a deletion that already arrived is not
        undone, and a newer copy from the watch is kept.
        """
        if not self._enable_cache:
            return
        with self._cache_lock:
            if not self._watch_started:
                return
            cached = self._cache.get(updated.id)
            if cached is None:
                return
            cached_at = _as_utc(cached.updated_at)
            updated_at = _as_utc(updated.updated_at)
            if (
                cached_at is not None
                and updated_at is not None
                and cached_at > updated_at
            ):
                return
            self._cache[updated.id] = updated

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
        updated = ModelInstancePublic.model_validate(response.json())
        self._remember_own_write(updated)
        return updated

    def confirm_stop(
        self, id: int, report: ModelInstanceStopReport
    ) -> ModelInstancePublic:
        response = self._client.get_httpx_client().post(
            f"{self._url}/{id}/stop-confirmation",
            content=report.model_dump_json(),
            headers={"Content-Type": "application/json"},
        )
        raise_if_response_error(response)
        updated = ModelInstancePublic.model_validate(response.json())
        self._remember_own_write(updated)
        return updated
