import asyncio
from typing import Callable, Dict, Iterable, Optional


class ModelInstanceReplay:
    """Wait for local routes on the watch loop, across bounded reconnects."""

    def __init__(self) -> None:
        self._pending: Dict[int, asyncio.Event] = {}
        self._deadline = 0.0
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._epoch = 0

    @property
    def epoch(self) -> Optional[int]:
        """Capture the active recovery before the sync thread reads any rows."""
        return self._epoch if self._loop is not None else None

    def expect(self, instance_ids: Iterable[int], timeout: float) -> None:
        """Start a new snapshot without extending waits already in progress."""
        loop = asyncio.get_running_loop()
        self._epoch += 1
        self._pending = {
            i: self._pending.get(i) or asyncio.Event() for i in instance_ids
        }
        self._deadline = loop.time() + timeout
        self._loop = loop if self._pending else None
        if self._pending:
            loop.call_at(self._deadline, self._expire, self._epoch)

    def _expire(self, epoch: int) -> None:
        # A deleted instance may have neither a replay event nor a waiter.
        if epoch == self._epoch:
            self._pending.clear()
            self._loop = None

    def pending(self, instance_id: int) -> bool:
        return instance_id in self._pending

    async def wait(self, instance_id: int) -> None:
        """Bound each request by the deadline in effect when it arrived."""
        ready = self._pending.get(instance_id)
        if ready is None:
            return
        try:
            async with asyncio.timeout_at(self._deadline):
                await ready.wait()
        except TimeoutError:
            # Another disconnect can start a new window for later requests.
            return

    def release(self, instance_id: int) -> None:
        """Let waiters recheck the live endpoint, including explicit removals."""
        ready = self._pending.pop(instance_id, None)
        if ready is not None:
            ready.set()
        if not self._pending:
            self._loop = None

    def complete_from_sync(
        self, epoch: int, instance_id: int, ready: Callable[[], bool]
    ) -> None:
        """Recheck a background reconciliation on the watch loop."""
        loop = self._loop
        if loop is None:
            return

        def complete() -> None:
            if epoch == self.epoch and self.pending(instance_id) and ready():
                self.release(instance_id)

        try:
            loop.call_soon_threadsafe(complete)
        except RuntimeError:
            # The Worker may shut down while a periodic sync is finishing.
            if not loop.is_closed():
                raise
