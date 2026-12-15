import asyncio
from typing import Dict, Iterable

from gpustack.api.exceptions import raise_if_response_error
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import (
    ModelInstancePublic,
    ModelInstanceMemberReport,
    ModelInstanceStopReport,
)
from gpustack.server.bus import Event, EventType

from .generated_http_client import HTTPClient
from .generated_model_instance_client import (
    ModelInstanceClient as GeneratedModelInstanceClient,
)


class ModelInstanceClient(GeneratedModelInstanceClient):
    """Worker reporting operations over the generated CRUD client."""

    def __init__(self, client: HTTPClient, enable_cache: bool = True):
        super().__init__(client, enable_cache=enable_cache)
        self._pending_replay: Dict[int, asyncio.Event] = {}
        self._replay_deadline = 0.0

    def expect_replay(self, instance_ids: Iterable[int], timeout: float) -> None:
        """Allow local targets one reconnect window on the watch event loop."""
        if not self._enable_cache:
            return
        previous = self._pending_replay
        self._pending_replay = {
            i: previous.pop(i, None) or asyncio.Event() for i in instance_ids
        }
        self._replay_deadline = asyncio.get_running_loop().time() + timeout
        for ready in previous.values():
            ready.set()

    async def wait_for_replay(self, instance_id: int) -> None:
        """Wait only for this target. The caller must still resolve its live endpoint."""
        pending = self._pending_replay
        ready = pending.get(instance_id)
        if ready is None:
            return
        try:
            async with asyncio.timeout_at(self._replay_deadline):
                await ready.wait()
        except TimeoutError:
            # A row deleted during a disconnect won't be replayed. Let the
            # normal lookup distinguish a cache miss from a disconnected watch.
            pending.pop(instance_id, None)

    def complete_replay(self, event: Event) -> None:
        """Release requests once the Worker has handled the new snapshot row."""
        if event.id in self._pending_replay and (
            event.type == EventType.DELETED or self.get_cached(event.id) is not None
        ):
            self._pending_replay.pop(event.id).set()

    async def _update_cache_from_event(self, event: Event) -> None:
        if not self._enable_cache:
            return
        await super()._update_cache_from_event(event)
        # On a cache miss the watcher skips the callback for ID-only deletes.
        if (
            event.type == EventType.DELETED
            and isinstance(event.data, dict)
            and event.data.keys() == {"id"}
        ):
            self.complete_replay(event)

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
