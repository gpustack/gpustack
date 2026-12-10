"""Diagnose deployments and instances using status, placement and bounded logs.

Platform health and system logs belong in assistant_system_diagnosis.
"""

import asyncio
import re
from functools import partial
from itertools import groupby
from typing import Awaitable, Callable, List, Optional

import httpx

from gpustack.schemas.models import (
    ModelInstanceLogOptions,
    RoleSpec,
    role_effective_env,
)
from gpustack.utils.redaction import (
    collect_secrets,
    redact_config,
    redact_env,
    redact_parameters,
    redact_text,
)

AUTO_LOG_MAX_BYTES = 4096
ON_DEMAND_LOG_MAX_BYTES = 6144
LOG_FETCH_TIMEOUT_SECONDS = 4.0
MAX_LOG_LINE_CHARS = 300

_RAW_LOG_MAX_BYTES = 256 * 1024
_MAX_REDACTION_LINE_CHARS = 1024
_LOG_NARROW_HINT = "Narrow the logs with a keyword or a smaller tail value."
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_PROGRESS_LINE = re.compile(
    r"\b\d{1,3}\s*%\s*\||^\s*Loading safetensors checkpoint shards:"
    r"|^\s*Download(?:ing)?\b.*\b\d{1,3}\s*%\s*\[",
    re.IGNORECASE,
)
_ERROR_LINE = re.compile(
    r"\b(?:ERROR|CRITICAL|FATAL|Traceback|Exception|RuntimeError|ValueError|"
    r"OutOfMemory(?:Error)?|CUDA error|OOM|killed|failed)\b",
    re.IGNORECASE,
)
_OVERSIZED_LOG_LINE = re.compile(
    rf"^.{{{_MAX_REDACTION_LINE_CHARS + 1},}}$", re.MULTILINE
)

_PAGE_INSTANCE_FIELDS = (
    "id name model_id role state worker_id gpu_indexes restart_count state_message"
)
_INSTANCE_FIELDS = (
    f"{_PAGE_INSTANCE_FIELDS} model_name worker_name worker_ip download_progress "
    "restarting_since created_at"
)
_MODEL_FIELDS = (
    "id name cluster_id state state_message backend backend_version replicas "
    "ready_replicas role_status degradations disaggregation"
)
_OPTIONAL_READ_ERRORS = (httpx.HTTPError, TimeoutError, ValueError)
_Redact = Callable[[str], str]
_RecordSource = Callable[[str, str], None]
_ResourceSummary = Callable[[dict], dict]


def _strip_controls(raw: str) -> str:
    return _ANSI_ESCAPE.sub("", raw).replace("\r\n", "\n").replace("\r", "\n")


def _collapse_progress(lines: List[str]) -> tuple[List[str], bool]:
    result = []
    collapsed = False
    for is_progress, group in groupby(
        lines, lambda line: bool(_PROGRESS_LINE.search(line))
    ):
        run = list(group)
        if is_progress and len(run) > 2:
            collapsed = True
            result.extend(
                (run[0], f"[... {len(run) - 2} progress lines omitted]", run[-1])
            )
        else:
            result.extend(run)
    return result, collapsed


def _select_log_lines(
    lines: List[str], keyword: Optional[str], tail_lines: int, error_lines: int
) -> List[int]:
    if keyword is not None:
        keyword = keyword.casefold()
        selected = set()
        for index, line in enumerate(lines):
            if keyword in line.casefold():
                selected.update(range(max(0, index - 1), min(len(lines), index + 2)))
        return sorted(selected)

    tail_start = max(0, len(lines) - tail_lines)
    tail = list(range(tail_start, len(lines)))
    if error_lines == 0:
        return tail
    seen = set(lines[tail_start:])
    earlier = []
    for index in range(tail_start - 1, -1, -1):
        line = lines[index]
        if line not in seen and _ERROR_LINE.search(line):
            seen.add(line)
            earlier.append(index)
            if len(earlier) == error_lines:
                break
    return list(reversed(earlier)) + tail


def clean_log_text(
    raw: str,
    *,
    max_bytes: int,
    keyword: Optional[str] = None,
    tail_lines: int = 30,
    error_lines: int = 20,
) -> dict:
    """Compact log formatting and return the newest selected lines in a byte budget."""
    original = _strip_controls(raw).splitlines()
    progress_compacted, progress_collapsed = _collapse_progress(original)
    lines = []
    repeats = []
    for line, group in groupby(progress_compacted):
        count = sum(1 for _ in group)
        lines.append(line)
        repeats.append(f" [repeated {count} times]" if count > 1 else "")

    selected = _select_log_lines(
        lines, keyword, max(0, tail_lines), max(0, error_lines)
    )
    truncated = progress_collapsed or len(selected) < len(original)
    kept = []
    byte_length = 0
    for index in reversed(selected):
        line, suffix = lines[index], repeats[index]
        limit = MAX_LOG_LINE_CHARS - len(suffix)
        if len(line) > limit:
            line = line[: limit - 3] + "..."
            truncated = True
        line += suffix
        size = len(line.encode("utf-8")) + bool(kept)
        if byte_length + size > max_bytes:
            truncated = True
            break
        kept.append(line)
        byte_length += size
    return {
        "text": "\n".join(reversed(kept)),
        "truncated": truncated,
        "total_lines": len(original),
        "kept_lines": len(kept),
        "byte_length": byte_length,
        "hint": _LOG_NARROW_HINT if truncated else None,
    }


async def _read_log_body(response: httpx.Response) -> tuple[str, bool]:
    data = bytearray()
    async for chunk in response.aiter_bytes():
        data.extend(chunk[: _RAW_LOG_MAX_BYTES - len(data)])
        if len(data) == _RAW_LOG_MAX_BYTES:
            # An incomplete line can also contain an incomplete credential.
            del data[data.rfind(b"\n") + 1 :]
            return data.decode("utf-8", errors="replace"), True
    return data.decode("utf-8", errors="replace"), False


async def _available_containers(
    api: httpx.AsyncClient, path: str, timeout: float
) -> List[str]:
    try:
        response = await api.get(f"/v2{path}/log-options", timeout=timeout)
        response.raise_for_status()
        options = ModelInstanceLogOptions.model_validate(response.json())
    except _OPTIONAL_READ_ERRORS:
        return []
    for worker in options.workers:
        if worker.worker_id != options.main_worker_id:
            continue
        return list(
            dict.fromkeys(
                container
                for entry in worker.restarts
                if not entry.previous
                for container in entry.containers
            )
        )
    return []


def _unavailable(instance_id: int, error: str, **details) -> dict:
    return {"instance_id": instance_id, "available": False, "error": error, **details}


async def fetch_model_instance_logs(
    api: httpx.AsyncClient,
    instance_id: int,
    *,
    tail: Optional[int] = None,
    container: Optional[str] = None,
    keyword: Optional[str] = None,
    max_bytes: int = ON_DEMAND_LOG_MAX_BYTES,
    timeout: float = 10.0,
    redact: _Redact,
    record_source: Optional[_RecordSource] = None,
) -> dict:
    """Read a bounded excerpt from the authorized serving log stream.

    The client must use a streaming transport. The redactor must accept full
    multiline text and preserve line breaks. Redact before clipping to cover values
    that cross a line or byte limit.
    """
    path = f"/model-instances/{instance_id}"
    params = {"tail": tail or 200, "follow": "false"}
    if container:
        params["container_name"] = container

    try:
        # HTTPX does not enforce its inactivity timeout in an ASGI transport.
        async with asyncio.timeout(timeout) as deadline:
            async with api.stream(
                "GET", f"/v2{path}/logs", params=params, timeout=timeout
            ) as response:
                if not response.is_success:
                    # Preserve status for the caller without buffering an error stream.
                    httpx.Response(
                        response.status_code, request=response.request, content=b""
                    ).raise_for_status()
                raw, capped = await _read_log_body(response)
    except (httpx.TimeoutException, TimeoutError):
        return _unavailable(
            instance_id,
            "Log fetch timed out.",
            hint="Retry with get_model_instance_logs and a smaller tail value.",
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (401, 403, 404):
            raise
        return _unavailable(
            instance_id, f"Log fetch returned HTTP {exc.response.status_code}."
        )
    except httpx.RequestError:
        return _unavailable(instance_id, "Unable to read logs from the worker.")

    # Bound the input per line for secret matching. An oversized line can
    # contain a credential spanning the part that would be clipped.
    raw, oversized = _OVERSIZED_LOG_LINE.subn(
        "[... oversized log line omitted]", _strip_controls(raw)
    )
    excerpt = clean_log_text(redact(raw), max_bytes=max_bytes, keyword=keyword)
    if capped or oversized:
        excerpt.update(truncated=True, hint=_LOG_NARROW_HINT)
    if record_source is not None:
        record_source(f"{path}/logs", f'{excerpt["kept_lines"]} log lines')

    # Container discovery is optional and shares the log fetch's remaining time.
    containers = []
    try:
        async with asyncio.timeout_at(deadline.when()):
            containers = await _available_containers(api, path, timeout)
    except TimeoutError:
        pass
    return {
        "instance_id": instance_id,
        "available": True,
        "containers": containers,
        **excerpt,
    }


def _project(row: dict, fields: str) -> dict:
    return {field: row[field] for field in fields.split() if row.get(field) is not None}


def redact_status(row: dict, secrets: tuple[str, ...]) -> None:
    """Redact free-form fields on a projected status, preserving states and counters."""
    if row.get("state_message"):
        row["state_message"] = redact_text(row["state_message"], secrets)[:500]
    for field in ("name", "model_name", "worker_name", "role_status", "degradations"):
        if field in row:
            row[field] = redact_config(row[field], secrets)


def summarize_page_instance(row: dict, *, secrets: tuple[str, ...] = ()) -> dict:
    """Project the diagnostic fields needed for the current instance page."""
    result = _project(row, _PAGE_INSTANCE_FIELDS)
    redact_status(result, secrets)
    return result


async def _optional_read(
    api: httpx.AsyncClient,
    read_json: Callable[..., Awaitable[dict]],
    path: str,
    **kwargs,
) -> dict:
    try:
        return await read_json(api, path, **kwargs)
    except _OPTIONAL_READ_ERRORS:
        return {}


def _summarize_model(
    row: dict,
    role_name: Optional[str],
    *,
    secrets: tuple[str, ...],
) -> dict:
    model = _project(row, _MODEL_FIELDS)
    params = row.get("backend_parameters")
    env = row.get("env")
    if role_name:
        for role in row.get("roles") or []:
            if role["name"] != role_name:
                continue
            if role.get("backend_parameters") is not None:
                params = role["backend_parameters"]
            env = role_effective_env(RoleSpec.model_construct(**role), env)
            if role.get("backend") is not None:
                model["backend"] = role["backend"]
                model.pop("backend_version", None)
            if role.get("backend_version") is not None:
                model["backend_version"] = role["backend_version"]
            break
    if params is not None:
        model["backend_parameters"] = redact_parameters(params, secrets)
    if env is not None:
        model["env"] = redact_env(env, secrets, diagnostic=True)
    redact_status(model, secrets)
    return model


async def _worker_gpus(
    api: httpx.AsyncClient,
    read_json: Callable[..., Awaitable[dict]],
    worker_id: int,
    cluster_id: Optional[int],
    gpu_summary: _ResourceSummary,
) -> List[dict]:
    params = {"worker_id": worker_id, "perPage": 200}
    if cluster_id is not None:
        params["cluster_id"] = cluster_id
    page = 1
    gpus = []
    while True:
        data = await _optional_read(
            api, read_json, "/gpu-devices", params={**params, "page": page}
        )
        # The device list route filters by cluster. Select this worker locally.
        gpus.extend(
            gpu_summary(gpu)
            for gpu in data.get("items", [])
            if gpu.get("worker_id") == worker_id
        )
        if page >= data.get("pagination", {}).get("totalPage", 1):
            return gpus
        page += 1


def _placement(instance: dict, gpus: List[dict]) -> dict:
    indexes = instance.get("gpu_indexes") or []
    return {
        "instance_id": instance["id"],
        **_project(instance, "worker_id worker_name gpu_indexes"),
        "gpus": [
            _project(gpu, "index name compute_capability free_gib")
            for gpu in gpus
            if gpu.get("index") in indexes
        ],
    }


async def _healthy_sibling_diff(
    api: httpx.AsyncClient,
    read_json: Callable[..., Awaitable[dict]],
    instance: dict,
    target_gpus: List[dict],
    gpu_summary: _ResourceSummary,
) -> Optional[dict]:
    data = await _optional_read(
        api,
        read_json,
        "/model-instances",
        params={"model_id": instance["model_id"], "perPage": 50},
    )
    role = instance.get("role")
    for sibling in data.get("items", []):
        if sibling["id"] == instance["id"] or sibling.get("state") != "running":
            continue
        if role and sibling.get("role") != role:
            continue
        worker_id = sibling.get("worker_id")
        gpus = target_gpus if worker_id == instance.get("worker_id") else []
        if worker_id and worker_id != instance.get("worker_id"):
            gpus = await _worker_gpus(
                api, read_json, worker_id, sibling.get("cluster_id"), gpu_summary
            )
        return {
            "target": _placement(instance, target_gpus),
            "sibling": _placement(sibling, gpus),
        }
    return None


async def inspect_model_instance(
    api: httpx.AsyncClient,
    instance_id: int,
    *,
    read_json: Callable[..., Awaitable[dict]],
    secrets_fn: Callable[[dict], tuple[str, ...]] = collect_secrets,
    gpu_summary: _ResourceSummary,
    worker_summary: _ResourceSummary,
    record_source: Optional[_RecordSource] = None,
    log_api: Optional[httpx.AsyncClient] = None,
) -> dict:
    """Gather diagnostic evidence using the caller's authorized API client.

    read_json accepts paths relative to /v2 and an optional params mapping.
    Supply log_api when the JSON client buffers streaming responses.
    """
    instance = await read_json(api, f"/model-instances/{instance_id}")
    model_row = {}
    model_id = instance.get("model_id")
    if model_id:
        model_row = await _optional_read(api, read_json, f"/models/{model_id}")
    secrets = secrets_fn({"instance": instance, "model": model_row})

    redact = partial(redact_text, secrets=secrets)

    result = {"instance": _project(instance, _INSTANCE_FIELDS)}
    redact_status(result["instance"], secrets)
    if model_row:
        result["model"] = _summarize_model(
            model_row,
            instance.get("role"),
            secrets=secrets,
        )
    gpus = []
    worker_id = instance.get("worker_id")
    if worker_id:
        worker = await _optional_read(api, read_json, f"/workers/{worker_id}")
        if worker:
            result["worker"] = worker_summary(worker)
        gpus = await _worker_gpus(
            api, read_json, worker_id, instance.get("cluster_id"), gpu_summary
        )
        result["gpus"] = gpus

    result["logs"] = await _inspection_logs(
        log_api if log_api is not None else api,
        instance_id,
        worker_id,
        redact,
        record_source,
    )
    if model_id and instance.get("state") != "running":
        diff = await _healthy_sibling_diff(api, read_json, instance, gpus, gpu_summary)
        if diff is not None:
            result["healthy_sibling_diff"] = diff
    return _protect_resource_metadata(result, secrets)


def _protect_resource_metadata(result, secrets):
    # Worker labels and hardware names can carry free-form operator input.
    for key in ("worker", "gpus", "healthy_sibling_diff"):
        if key in result:
            result[key] = redact_config(result[key], secrets)
    return result


async def _inspection_logs(
    api: httpx.AsyncClient,
    instance_id: int,
    worker_id: Optional[int],
    redact: _Redact,
    record_source: Optional[_RecordSource],
) -> dict:
    if not worker_id:
        return _unavailable(instance_id, "Model instance is not assigned to a worker.")
    try:
        return await fetch_model_instance_logs(
            api,
            instance_id,
            max_bytes=AUTO_LOG_MAX_BYTES,
            timeout=LOG_FETCH_TIMEOUT_SECONDS,
            redact=redact,
            record_source=record_source,
        )
    except httpx.HTTPStatusError as exc:
        return _unavailable(
            instance_id,
            f"Instance logs are unavailable (HTTP {exc.response.status_code}).",
        )
