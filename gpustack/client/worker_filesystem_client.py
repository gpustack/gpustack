import asyncio
import json
import logging
from typing import Awaitable, Callable, Dict, List, Optional, Sequence, Set, TypeVar

import aiohttp
from gpustack.schemas.filesystem import FileExistsResponse
from gpustack.schemas.models import Model
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.worker_request import request_to_worker
from gpustack.utils.url_security import create_worker_tcp_connector
from gpustack import envs

logger = logging.getLogger(__name__)

_TIMEOUT = 15
_GGUF_PARSE_TIMEOUT = 90
DEFAULT_WORKER_PROBE_BATCH_SIZE = 8

_ProbeResultT = TypeVar("_ProbeResultT")


def _order_workers_ready_first(workers: Sequence[Worker]) -> List[Worker]:
    """Order READY workers before non-READY workers while preserving priority order."""
    ready: List[Worker] = []
    other: List[Worker] = []
    for worker in workers:
        state = getattr(worker, "state", None)
        if (
            state is None
            or getattr(state, "value", state) == WorkerStateEnum.READY.value
        ):
            ready.append(worker)
        else:
            other.append(worker)
    return ready + other


async def probe_workers_until_first(
    workers: Sequence[Worker],
    probe_fn: Callable[[Worker], Awaitable[_ProbeResultT]],
    is_hit: Callable[[_ProbeResultT], bool],
    *,
    batch_size: int = DEFAULT_WORKER_PROBE_BATCH_SIZE,
) -> Optional[_ProbeResultT]:
    """Probe workers using a sliding window of up to ``batch_size`` concurrent
    tasks, trying READY workers first and cancelling remaining tasks on first hit."""
    ordered = _order_workers_ready_first(workers)
    if not ordered:
        return None
    window = max(1, batch_size)
    iterator = iter(ordered)
    pending: Set[asyncio.Task[_ProbeResultT]] = set()

    def _fill_window() -> None:
        while len(pending) < window:
            try:
                worker = next(iterator)
            except StopIteration:
                break
            pending.add(asyncio.create_task(probe_fn(worker)))

    _fill_window()
    try:
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                result = task.result()
                if is_hit(result):
                    return result
            _fill_window()
    finally:
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    return None


class WorkerFilesystemClient:
    """Client for interacting with worker filesystem APIs."""

    def __init__(self):
        """Initialize the client and create HTTP clients."""
        self._connector = create_worker_tcp_connector(
            limit=envs.TCP_CONNECTOR_LIMIT,
            force_close=True,
        )
        self._http_client = aiohttp.ClientSession(
            connector=self._connector, trust_env=True
        )
        self._http_client_no_proxy = aiohttp.ClientSession(connector=self._connector)

    async def __aenter__(self):
        """Context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - close all HTTP clients."""
        await self.close()

    async def close(self):
        """Close all HTTP clients and connector."""
        await self._http_client.close()
        await self._http_client_no_proxy.close()
        await self._connector.close()

    async def read_model_config(
        self,
        worker: Worker,
        path: str,
        *,
        missing_ok: bool = False,
    ) -> Optional[Dict]:
        """
        Read and parse a config file on a worker.

        Args:
            worker: The worker to query
            path: The file path to read
            missing_ok: Return None for a confirmed missing file (HTTP 404).

        Returns:
            Parsed config, or None for an optional file that was not found.

        Raises:
            ValueError: The response is invalid JSON or a top-level JSON null.
        """
        response, body = await request_to_worker(
            worker=worker,
            method="GET",
            path="files/model-config",
            proxy_client=self._http_client,
            no_proxy_client=self._http_client_no_proxy,
            params={"path": path},
            timeout=aiohttp.ClientTimeout(total=_TIMEOUT, sock_connect=5),
            raise_on_error=not missing_ok,
        )
        if missing_ok:
            if response.status == 404:
                return None
            response.raise_for_status()
        config = json.loads(body)
        if config is None:
            raise ValueError("Worker returned JSON null for a model config file")
        return config

    async def path_exists(
        self,
        worker: Worker,
        path: str,
    ) -> FileExistsResponse:
        """
        Check if a path exists on a worker.

        Args:
            worker: The worker to query
            path: The path to check

        Returns:
            FileExistsResponse indicating if the path exists
        """
        _, body = await request_to_worker(
            worker=worker,
            method="GET",
            path="files/file-exists",
            proxy_client=self._http_client,
            no_proxy_client=self._http_client_no_proxy,
            params={"path": path},
            timeout=aiohttp.ClientTimeout(total=_TIMEOUT, sock_connect=5),
        )
        return FileExistsResponse.model_validate_json(body)

    async def get_model_weight_size(
        self,
        worker: Worker,
        path: str,
    ) -> int:
        """
        Get the size of model weight files in a directory on a worker.

        Args:
            worker: The worker to query
            path: The directory path to scan

        Returns:
            The total size in bytes
        """
        _, body = await request_to_worker(
            worker=worker,
            method="GET",
            path="files/model-weight-size",
            proxy_client=self._http_client,
            no_proxy_client=self._http_client_no_proxy,
            params={"path": path},
            timeout=aiohttp.ClientTimeout(total=_TIMEOUT, sock_connect=5),
        )
        return json.loads(body).get("size", 0)

    async def read_safetensors_tensors(
        self,
        worker: Worker,
        path: str,
        marker: Optional[str] = None,
        *,
        pattern: Optional[str] = None,
        require_index: bool = False,
    ) -> Dict[str, Dict]:
        """
        Read the dtype and data_offsets of matching weight tensors on a worker.

        Args:
            worker: The worker to query
            path: The model directory path
            marker: Substring of the dot-prefixed tensor names to match
            pattern: Regular expression matching tensor names
            require_index: Only scan shards selected by a valid root safetensors index

        Returns:
            Tensor names mapped to their dtype and data_offsets
        """
        params = {"path": path}
        if pattern is not None:
            params["pattern"] = pattern
        elif marker is not None:
            params["marker"] = marker
        else:
            raise ValueError("Either marker or pattern must be specified")
        if require_index:
            params["require_index"] = "true"
        _, body = await request_to_worker(
            worker=worker,
            method="GET",
            path="files/safetensors-tensors",
            proxy_client=self._http_client,
            no_proxy_client=self._http_client_no_proxy,
            params=params,
            timeout=aiohttp.ClientTimeout(total=_TIMEOUT, sock_connect=5),
        )
        return json.loads(body)

    async def parse_gguf(
        self,
        worker: Worker,
        model: Model,
        offload: str = "full",
        **kwargs,  # tensor_split, rpc override parameters
    ) -> Dict:
        """
        Parse a GGUF file on a worker using gguf-parser.

        Args:
            worker: The worker to query
            model: The Model object to parse
            offload: GPU offload strategy (full, partial, disable)
            **kwargs: Optional override parameters (tensor_split, rpc)

        Returns:
            Parsed GGUF output as dict (GGUFParserOutput structure)

        Raises:
            aiohttp.ClientError: If the request fails
        """
        # Build request payload
        payload = {
            "model_dict": model.model_dump(mode="json"),
            "offload": offload,
        }

        # Add override parameters
        for key in ("tensor_split", "rpc"):
            if key in kwargs:
                payload[key] = kwargs[key]

        _, body = await request_to_worker(
            worker=worker,
            method="POST",
            path="files/parse-gguf",
            proxy_client=self._http_client,
            no_proxy_client=self._http_client_no_proxy,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(total=_GGUF_PARSE_TIMEOUT, sock_connect=10),
        )

        response_data = json.loads(body)

        if not response_data.get("success", False):
            error = response_data.get("error", "Unknown error")
            raise aiohttp.ClientError(f"GGUF parsing failed: {error}")

        # Parse JSON output
        output_str = response_data.get("output", "{}")
        return json.loads(output_str)
