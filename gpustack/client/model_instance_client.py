import asyncio
from typing import Dict, Iterable, Optional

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
        self._replay_loop: Optional[asyncio.AbstractEventLoop] = None

    def expect_replay(self, instance_ids: Iterable[int], timeout: float) -> None:
        """Allow local targets one reconnect window on the watch event loop."""
        if not self._enable_cache:
            return
        # Keep waiters for recurring IDs. Requests for IDs no longer tracked
        # retain their original deadline instead of waking into an empty cache.
        loop = asyncio.get_running_loop()
        self._pending_replay = {
            i: self._pending_replay.get(i) or asyncio.Event() for i in instance_ids
        }
        self._replay_deadline = loop.time() + timeout
        self._replay_loop = loop if self._pending_replay else None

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
            if pending is self._pending_replay and not pending:
                self._replay_loop = None

    def complete_replay_from_sync(self, instance: ModelInstancePublic) -> None:
        """Report successful periodic reconciliation from the Worker thread."""
        loop = self._replay_loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._release_replay, instance.id, instance)

    def _release_replay(
        self, instance_id: int, synced: Optional[ModelInstancePublic] = None
    ) -> None:
        if synced is not None:
            # list() snapshots the actual cache objects. A later event or a
            # reconnect invalidates the row the background thread handled.
            with self._cache_lock:
                if self._cache.get(instance_id) is not synced:
                    return
        ready = self._pending_replay.pop(instance_id, None)
        if ready is not None:
            ready.set()
        if not self._pending_replay:
            self._replay_loop = None

    def complete_replay(self, event: Event) -> None:
        """Release requests once the Worker has handled the new snapshot row."""
        if event.id in self._pending_replay and (
            event.type == EventType.DELETED or self.get_cached(event.id) is not None
        ):
            self._release_replay(event.id)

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
