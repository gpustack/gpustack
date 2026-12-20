"""Diagnose deployments and instances using status, placement and bounded logs.

Platform health and system logs belong in assistant_system_diagnosis.
"""

import asyncio
import re
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from typing import Awaitable, Callable, List, Literal, Optional

import httpx

from gpustack.schemas.models import (
    ModelInstanceLogOptions,
    ModelInstanceLogRestartEntry,
    ModelInstanceLogSource,
    RoleSpec,
    role_effective_env,
)
from gpustack.server.assistant_config import role_user_parameters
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
_LOG_PATTERNS = tuple(
    (code, cause, re.compile(pattern, re.IGNORECASE))
    for code, cause, pattern in (
        (
            "cuda_oom",
            "The accelerator has insufficient free device memory.",
            r"CUDA(?: error:)? out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|"
            r"(?:NPU|HBM)[^\n]*(?:out of memory|\bOOM\b)",
        ),
        (
            "kv_cache_insufficient",
            "The configured context length exceeds the available KV cache memory.",
            r"no available memory for the cache blocks|"
            r"(?:KV cache|cache blocks)[^\n]*(?:insufficient|not enough|too small)|"
            r"(?:insufficient|not enough)[^\n]*(?:KV cache|cache blocks)|"
            r"(?:max[_-]model[_-]len|gpu[_-]memory[_-]utilization)[^\n]*"
            r"(?:exceed|larger|insufficient|too (?:large|small))|"
            r"(?:increas|decreas|reduc|lower|not enough|insufficient)[^\n]*"
            r"(?:max[_-]model[_-]len|gpu[_-]memory[_-]utilization)|"
            r"max(?:imum)?[^\n]*seq(?:uence)? len[^\n]*larger[^\n]*KV cache",
        ),
        (
            "oom_killed",
            "The process was forcibly killed; check host or container memory limits.",
            r"\bOOMKilled\b|exit(?:ed with)?(?: code| status|code)?[ :=]+137\b|"
            r"\bSIGKILL\b|killed process\s+\d+",
        ),
        (
            "nccl_error",
            "Accelerator communication failed or timed out.",
            r"(?:NCCL|HCCL)[^\n]*(?:error|failed|timeout)|"
            r"unhandled system error|watchdog[^\n]*(?:timeout|timed out)",
        ),
        (
            "model_download_auth_or_network",
            "Model download access or connectivity failed.",
            r"(?:401|403)[^\n]*(?:gated|repo|huggingface|modelscope)|"
            r"(?:gated|repo|huggingface|modelscope)[^\n]*(?:401|403)|"
            r"(?:huggingface|hugging face|huggingface_hub|modelscope|hf\.co)"
            r"[^\n]*(?:timed?\s*out|connection\s*error)|"
            r"(?:timed?\s*out|connection\s*error)[^\n]*"
            r"(?:huggingface|hugging face|modelscope|hf\.co)",
        ),
        (
            "port_conflict",
            "Another process is already listening on the requested port.",
            r"address already in use|\bEADDRINUSE\b",
        ),
        (
            "quantization_or_arch_mismatch",
            "The quantization format or kernels do not support this accelerator.",
            r"compute capability[^\n]*(?:unsupported|not supported|not support|below)|"
            r"(?:unsupported|not supported)[^\n]*compute capability|"
            r"(?:FP8|AWQ|GPTQ|Marlin)[^\n]*"
            r"(?:incompatible|not supported|unsupported|requires?[^\n]*(?:GPU|SM|capability))|"
            r"(?:incompatible|not supported|unsupported)[^\n]*(?:FP8|AWQ|GPTQ|Marlin)",
        ),
        (
            "checkpoint_corrupt_or_missing",
            "Model checkpoint files are missing, incomplete, or unreadable.",
            r"safetensors?[^\n]*(?:error|invalid|corrupt)|invalid header|"
            r"(?:missing|cannot find|could not find|no)[^\n]*weight files?|"
            r"FileNotFoundError[^\n]*(?:model|checkpoint|safetensors|pytorch_model)",
        ),
    )
)

_PAGE_INSTANCE_FIELDS = (
    "id name model_id role state worker_id gpu_indexes restart_count state_message"
)
_INSTANCE_FIELDS = (
    f"{_PAGE_INSTANCE_FIELDS} model_name worker_name worker_ip download_progress "
    "restarting_since created_at"
)
_MODEL_FIELDS = (
    "id name cluster_id state state_message replicas "
    "ready_replicas role_status degradations disaggregation"
)
_OPTIONAL_READ_ERRORS = (httpx.HTTPError, TimeoutError, ValueError)
_Redact = Callable[[str], str]
_RecordSource = Callable[[str, str], None]
_ResourceSummary = Callable[[dict], dict]
LogRound = Literal["auto", "current", "previous"]


def detect_log_patterns(text: str) -> List[dict]:
    """Return up to four distinct failure fingerprints from diagnostic text.

    Args:
        text: Redacted log or state text to inspect.

    Returns:
        Stable codes, likely causes, and evidence clipped to 220 characters.
    """
    patterns = []
    for code, cause, pattern in _LOG_PATTERNS:
        match = pattern.search(text)
        if match is None:
            continue
        start = max(text.rfind("\n", 0, match.start()) + 1, match.start() - 60)
        end = text.find("\n", match.end())
        evidence = text[start : end if end >= 0 else len(text)].strip()[:220]
        patterns.append({"code": code, "likely_cause": cause, "evidence": evidence})
        if len(patterns) == 4:
            break
    return patterns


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
    kept = {}
    byte_length = 0
    # Preserve the most recent line and prioritize errors over routine output.
    # Keyword results keep their neighboring context in reverse recency order.
    priority = list(reversed(selected))
    if keyword is None and priority and error_lines > 0:
        priority[1:] = sorted(
            priority[1:], key=lambda index: not _ERROR_LINE.search(lines[index])
        )
    for index in priority:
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
        kept[index] = line
        byte_length += size
    return {
        "text": "\n".join(kept[index] for index in sorted(kept)),
        "truncated": truncated,
        "total_lines": len(original),
        "kept_lines": len(kept),
        "byte_length": byte_length,
        "hint": _LOG_NARROW_HINT if truncated else None,
    }


async def _read_log_body(
    response: httpx.Response, max_bytes: int, history: Optional[asyncio.Task] = None
) -> tuple[str, bool]:
    data = bytearray()
    async for chunk in response.aiter_bytes():
        data.extend(chunk[: max_bytes - len(data)])
        # Only wait for discovery when continuing would consume archive bytes.
        if history is not None and len(data) >= max_bytes // 2:
            _, target = await history
            if target is not None:
                max_bytes //= 2
                del data[max_bytes:]
            history = None
        if len(data) == max_bytes:
            # An incomplete line can also contain an incomplete credential.
            del data[data.rfind(b"\n") + 1 :]
            return data.decode("utf-8", errors="replace"), True
    return data.decode("utf-8", errors="replace"), False


async def _log_options(
    api: httpx.AsyncClient, path: str, timeout: float, *, strict: bool = False
) -> Optional[ModelInstanceLogOptions]:
    if timeout <= 0:
        return None
    try:
        async with asyncio.timeout(timeout):
            response = await api.get(f"/v2{path}/log-options", timeout=timeout)
            response.raise_for_status()
            return ModelInstanceLogOptions.model_validate(response.json())
    except httpx.HTTPStatusError as exc:
        if strict and exc.response.status_code in (401, 403, 404):
            raise
    except _OPTIONAL_READ_ERRORS:
        pass
    return None


def _available_containers(options: Optional[ModelInstanceLogOptions]) -> List[str]:
    if options is None:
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


@dataclass(frozen=True)
class _PreviousLogTarget:
    worker_id: int
    entry: ModelInstanceLogRestartEntry
    source: Optional[ModelInstanceLogSource] = None


def _previous_log_target(
    options: Optional[ModelInstanceLogOptions], container: Optional[str]
) -> Optional[_PreviousLogTarget]:
    if options is None:
        return None
    workers = sorted(
        options.workers, key=lambda w: w.worker_id != options.main_worker_id
    )
    for worker in workers:
        for entry in worker.restarts:
            if not entry.previous:
                continue
            target = _target_on_worker(worker.worker_id, entry, container)
            if target is not None:
                return target
    return None


def _target_on_worker(
    worker_id: int, entry: ModelInstanceLogRestartEntry, container: Optional[str]
) -> Optional[_PreviousLogTarget]:
    if not entry.sources:
        if not container or container in entry.containers:
            return _PreviousLogTarget(worker_id, entry)
        return None

    sources = [
        source
        for source in entry.sources
        if source.available
        and source.previous
        and source.worker_id == worker_id
        and source.kind in ("preparation", "workload")
    ]
    if container:
        sources = [source for source in sources if source.container_name == container]
        if not sources and container in entry.containers:
            # The platform can display the default container under a different name.
            return _PreviousLogTarget(worker_id, entry)
    elif {
        source.kind for source in sources if source.container_name in (None, "default")
    } == {
        "preparation",
        "workload",
    }:
        # A worker's default stream includes both preparation and main Engine logs.
        return _PreviousLogTarget(worker_id, entry)

    if not sources:
        return None
    source = min(
        sources,
        key=lambda s: (s.kind != "workload", s.container_name != "default"),
    )
    return _PreviousLogTarget(worker_id, entry, source)


@asynccontextmanager
async def _log_stream(api, path, params, timeout, deadline):
    # HTTPX does not enforce its inactivity timeout in an ASGI transport.
    if deadline <= asyncio.get_running_loop().time():
        raise TimeoutError
    async with asyncio.timeout_at(deadline):
        async with api.stream(
            "GET", f"/v2{path}/logs", params=params, timeout=timeout
        ) as response:
            if not response.is_success:
                # Preserve status for the caller without buffering an error stream.
                httpx.Response(
                    response.status_code, request=response.request, content=b""
                ).raise_for_status()
            yield response


def _log_excerpt(raw, capped, redact, max_bytes, keyword):
    # An oversized line can contain a credential spanning the part that would
    # be clipped. Omit it before matching secrets and selecting evidence.
    raw, oversized = _OVERSIZED_LOG_LINE.subn(
        "[... oversized log line omitted]", _strip_controls(raw)
    )
    redacted = redact(raw)
    # Neighboring lines belong in the excerpt, but may describe another request.
    evidence = redacted
    if keyword:
        needle = keyword.casefold()
        evidence = "\n".join(
            line for line in redacted.splitlines() if needle in line.casefold()
        )
    patterns = detect_log_patterns(evidence)
    excerpt = clean_log_text(redacted, max_bytes=max_bytes, keyword=keyword)
    if patterns:
        excerpt["detected_patterns"] = patterns
    if capped or oversized:
        excerpt.update(truncated=True, hint=_LOG_NARROW_HINT)
    return excerpt


def _log_fetch_error(instance_id: int, exc: Exception) -> dict:
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return _unavailable(
            instance_id,
            "Log fetch timed out.",
            hint="Retry with get_model_instance_logs and a smaller tail value.",
        )
    if isinstance(exc, httpx.HTTPStatusError):
        return _unavailable(
            instance_id, f"Log fetch returned HTTP {exc.response.status_code}."
        )
    return _unavailable(instance_id, "Unable to read logs from the worker.")


async def _discover_previous_on_missing_current(
    api: httpx.AsyncClient, path: str, timeout: float, restart_count: Optional[int]
) -> Optional[ModelInstanceLogOptions]:
    if timeout <= 0:
        return None
    try:
        async with asyncio.timeout(timeout):
            if restart_count is None:
                # A 404 can also mean the instance is outside the tenant.
                # Verify its visibility before asking workers about archives.
                response = await api.get(f"/v2{path}", timeout=timeout)
                response.raise_for_status()
                if not response.json().get("restart_count"):
                    return None
            return await _log_options(api, path, timeout)
    except _OPTIONAL_READ_ERRORS:
        return None


async def _read_previous_logs(
    api,
    instance_id,
    path,
    params,
    target: Optional[_PreviousLogTarget],
    *,
    timeout,
    deadline,
    raw_max_bytes,
    max_bytes,
    keyword,
    redact,
    record_source,
):
    if target is None:
        return _unavailable(
            instance_id, "Previous-round logs are unavailable.", log_round="previous"
        )
    result = {
        "instance_id": instance_id,
        "log_round": "previous",
        "worker_id": target.worker_id,
        "containers": target.entry.containers,
    }
    selectors = {"worker_id": target.worker_id}
    if target.source is None:
        selectors["previous"] = "true"
        if container := params.get("container_name"):
            selectors["container_name"] = container
    else:
        params = {
            key: value for key, value in params.items() if key != "container_name"
        }
        selectors["source"] = target.source.id
        result.update(
            source=target.source.id,
            source_label=redact(target.source.label),
            restart_count=target.source.restart_count,
        )
        if target.entry.started_at is not None:
            result["started_at"] = target.entry.started_at.isoformat()

    try:
        async with _log_stream(
            api, path, {**params, **selectors}, timeout, deadline
        ) as response:
            raw, capped = await _read_log_body(response, raw_max_bytes)
    except (httpx.HTTPError, TimeoutError) as exc:
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (
            401,
            403,
        ):
            raise
        return {**result, **_log_fetch_error(instance_id, exc)}

    excerpt = _log_excerpt(raw, capped, redact, max_bytes, keyword)
    if record_source is not None:
        query = httpx.QueryParams(selectors)
        record_source(
            f"{path}/logs?{query}", f'{excerpt["kept_lines"]} previous-round log lines'
        )
    return {**result, "available": True, **excerpt}


async def _finish_log_discovery(history: asyncio.Task) -> tuple:
    # Keep completed discovery even if the current stream timed out.
    if not history.done():
        history.cancel()
        await asyncio.gather(history, return_exceptions=True)
    return (None, None) if history.cancelled() else history.result()


async def fetch_model_instance_logs(
    api: httpx.AsyncClient,
    instance_id: int,
    *,
    tail: Optional[int] = None,
    container: Optional[str] = None,
    keyword: Optional[str] = None,
    log_round: LogRound = "auto",
    restart_count: Optional[int] = None,
    max_bytes: int = ON_DEMAND_LOG_MAX_BYTES,
    timeout: float = 10.0,
    redact: _Redact,
    record_source: Optional[_RecordSource] = None,
) -> dict:
    """Read a bounded excerpt from the authorized serving log stream.

    The client must use a streaming transport. The redactor must accept full
    multiline text and preserve line breaks. Redact before clipping to cover values
    that cross a line or byte limit.

    Auto reads at most one archive from the previous serving attempt. It
    shares the timeout and byte budgets across both reads.
    """
    path = f"/model-instances/{instance_id}"
    params = {"tail": tail or 200, "follow": "false"}
    if container:
        params["container_name"] = container
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    discovery_timeout = timeout / 4
    previous_args = dict(
        timeout=timeout,
        deadline=deadline,
        keyword=keyword,
        redact=redact,
        record_source=record_source,
    )
    if log_round == "previous":
        options = await _log_options(api, path, discovery_timeout, strict=True)
        return await _read_previous_logs(
            api,
            instance_id,
            path,
            params,
            _previous_log_target(options, container),
            **previous_args,
            raw_max_bytes=_RAW_LOG_MAX_BYTES,
            max_bytes=max_bytes,
        )

    find_previous = log_round == "auto" and restart_count != 0
    options = target = None
    text_budget = max_bytes

    async def discover_previous():
        discovered = await _log_options(api, path, (deadline - loop.time()) / 4)
        return discovered, _previous_log_target(discovered, container)

    try:
        async with _log_stream(api, path, params, timeout, deadline) as response:
            history = (
                asyncio.create_task(discover_previous()) if find_previous else None
            )
            try:
                raw, capped = await _read_log_body(
                    response, _RAW_LOG_MAX_BYTES, history
                )
                if history is not None:
                    await history
            finally:
                if history is not None:
                    options, target = await _finish_log_discovery(history)
    except (httpx.HTTPError, TimeoutError) as exc:
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            if status in (401, 403) or (status == 404 and not find_previous):
                raise
            if status == 404:
                options = await _discover_previous_on_missing_current(
                    api,
                    path,
                    min(discovery_timeout, deadline - loop.time()),
                    restart_count,
                )
                target = _previous_log_target(options, container)
                if target is None:
                    raise
        current = _log_fetch_error(instance_id, exc)
    else:
        if not find_previous:
            options = await _log_options(
                api, path, min(discovery_timeout, deadline - loop.time())
            )
        text_budget = max_bytes // 2 if target else max_bytes
        excerpt = _log_excerpt(raw, capped, redact, text_budget, keyword)
        if record_source is not None:
            record_source(f"{path}/logs", f'{excerpt["kept_lines"]} log lines')
        current = {
            "instance_id": instance_id,
            "available": True,
            "log_round": "current",
            "containers": _available_containers(options),
            **excerpt,
        }
    if target is not None:
        current["log_round"] = "current"
        current["previous_logs"] = await _read_previous_logs(
            api,
            instance_id,
            path,
            params,
            target,
            **previous_args,
            raw_max_bytes=(
                _RAW_LOG_MAX_BYTES // 2 if current["available"] else _RAW_LOG_MAX_BYTES
            ),
            max_bytes=max_bytes - text_budget if current["available"] else max_bytes,
        )
    return current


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


def _role_backend(row: dict, role: dict) -> dict:
    running = (row.get("pd_running_plan") or {}).get("roles", {}).get(role["name"])
    if running:
        return _project(running, "backend backend_version")
    if role["name"] in ("router", "kv-conductor") or role.get("backend") is not None:
        return _project(role, "backend backend_version")
    return {
        **_project(row, "backend backend_version"),
        **_project(role, "backend_version"),
    }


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
        role = next(
            (item for item in row.get("roles") or [] if item["name"] == role_name),
            {"name": role_name},
        )
        model.update(_role_backend(row, role))
        params = role_user_parameters(role, row)
        env = (
            role.get("env")
            if role_name == "kv-conductor"
            else role_effective_env(RoleSpec.model_construct(**role), env)
        )
    else:
        model.update(_project(row, "backend backend_version"))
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
    *,
    instances: Optional[List[dict]] = None,
) -> Optional[dict]:
    if instances is None:
        data = await _optional_read(
            api,
            read_json,
            "/model-instances",
            params={"model_id": instance["model_id"], "page": 0},
        )
        instances = data.get("items", [])
    role = instance.get("role")
    for sibling in instances:
        if sibling["id"] == instance["id"] or sibling.get("state") != "running":
            continue
        if sibling.get("restarting_since"):
            continue
        if role and sibling.get("role") != role:
            continue
        worker_id = sibling.get("worker_id")
        gpus = target_gpus if worker_id == instance.get("worker_id") else []
        if worker_id and worker_id != instance.get("worker_id"):
            gpus = await _worker_gpus(
                api,
                read_json,
                worker_id,
                sibling.get("cluster_id") or instance.get("cluster_id"),
                gpu_summary,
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
    log_round: LogRound = "auto",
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
    if instance.get("cluster_id") is None:
        instance = {**instance, "cluster_id": model_row.get("cluster_id")}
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
        instance,
        log_round,
        redact,
        record_source,
    )
    if model_id and instance.get("state") != "running":
        diff = await _healthy_sibling_diff(api, read_json, instance, gpus, gpu_summary)
        if diff is not None:
            result["healthy_sibling_diff"] = diff
    return _protect_resource_metadata(result, secrets)


def _instance_priority(instance: dict) -> int:
    if instance.get("state") in ("error", "unreachable"):
        return 0
    if instance.get("restarting_since") or instance.get("state") == "restarting":
        return 1
    return 3 if instance.get("state") == "running" else 2


async def _diagnostic_metrics(
    model_id: int,
    fetcher: Optional[Callable[[int], Awaitable[dict]]],
) -> Optional[dict]:
    if fetcher is None:
        return None
    try:
        return await fetcher(model_id)
    except Exception:
        # Metrics are optional evidence; upstream failures must not hide model state.
        return {"available": False}


async def _focus_resources(
    api: httpx.AsyncClient,
    instance: dict,
    *,
    include_logs: bool,
    log_round: LogRound,
    read_json: Callable[..., Awaitable[dict]],
    redact: _Redact,
    gpu_summary: _ResourceSummary,
    worker_summary: _ResourceSummary,
    record_source: Optional[_RecordSource],
    log_api: Optional[httpx.AsyncClient],
) -> dict:
    worker_id = instance.get("worker_id")
    reads = {}
    if worker_id:
        reads["worker"] = _optional_read(api, read_json, f"/workers/{worker_id}")
        reads["gpus"] = _worker_gpus(
            api, read_json, worker_id, instance.get("cluster_id"), gpu_summary
        )
    if include_logs:
        reads["logs"] = _inspection_logs(
            log_api if log_api is not None else api,
            instance,
            log_round,
            redact,
            record_source,
        )
    result = dict(zip(reads, await asyncio.gather(*reads.values())))
    if worker := result.pop("worker", None):
        result["worker"] = worker_summary(worker)
    return result


async def inspect_model_diagnostics(
    api: httpx.AsyncClient,
    *,
    model_id: Optional[int] = None,
    instance_id: Optional[int] = None,
    include_logs: bool = True,
    log_round: LogRound = "auto",
    include_metrics: bool = True,
    read_json: Callable[..., Awaitable[dict]],
    secrets_fn: Callable[[dict], tuple[str, ...]] = collect_secrets,
    gpu_summary: _ResourceSummary,
    worker_summary: _ResourceSummary,
    metrics_fetcher: Optional[Callable[[int], Awaitable[dict]]] = None,
    record_source: Optional[_RecordSource] = None,
    log_api: Optional[httpx.AsyncClient] = None,
) -> dict:
    """Gather model, placement, metrics, and failure evidence in one inspection.

    Args:
        api: Authorized client for the caller's tenant.
        model_id: Model to inspect, or discovered from instance_id.
        instance_id: Explicit focus instance, including healthy instances.
        include_logs: Read bounded logs for a selected or recently restarted focus.
        log_round: Which serving attempt to read for the focus.
        include_metrics: Include metrics when a fetcher is supplied.
        read_json: Async reader accepting paths relative to /v2 and params.
        secrets_fn: Extract known secrets from the fetched resources.
        gpu_summary: Project a GPU into diagnostic fields.
        worker_summary: Project a worker into diagnostic fields.
        metrics_fetcher: Optional async model metrics reader.
        record_source: Optional provenance callback for log reads.
        log_api: Streaming client when api buffers responses.

    Returns:
        A redacted diagnostic bundle with at most twelve projected instances.
    """
    if model_id is None and instance_id is None:
        return {"error": "Specify model_id or instance_id."}
    explicit = {}
    if instance_id is not None:
        explicit = await read_json(api, f"/model-instances/{instance_id}")
        if model_id is not None and explicit.get("model_id") != model_id:
            return {"error": "The instance does not belong to the specified model."}
        model_id = explicit.get("model_id")
    if model_id is None:
        return {"error": "The instance has no model_id."}

    model_row, instance_data, metrics = await asyncio.gather(
        read_json(api, f"/models/{model_id}"),
        # Page zero reads all instances of this model before prioritizing failures.
        read_json(api, "/model-instances", params={"model_id": model_id, "page": 0}),
        _diagnostic_metrics(model_id, metrics_fetcher if include_metrics else None),
    )
    instances = sorted(
        instance_data.get("items", []),
        key=lambda row: (_instance_priority(row), not row.get("restart_count")),
    )
    focus = explicit or next(iter(instances), {})
    secrets = secrets_fn({"model": model_row, "instances": instances, "focus": focus})

    redact = partial(redact_text, secrets=secrets)

    result = {
        "model": _summarize_model(
            model_row,
            focus.get("role"),
            secrets=secrets,
        ),
        "instance_counts": dict(
            Counter(row.get("state", "unknown") for row in instances)
        ),
        "instances": [
            summarize_page_instance(row, secrets=secrets) for row in instances[:12]
        ],
    }
    if metrics is not None:
        result["metrics"] = redact_config(metrics, secrets)
    if focus:
        if focus.get("cluster_id") is None:
            focus = {**focus, "cluster_id": model_row.get("cluster_id")}
        result["focus_instance"] = _project(focus, _INSTANCE_FIELDS)
        redact_status(result["focus_instance"], secrets)
        result.update(
            await _focus_resources(
                api,
                focus,
                include_logs=include_logs
                and (
                    instance_id is not None
                    or _instance_priority(focus) < 3
                    or focus.get("restart_count")
                    or log_round != "auto"
                ),
                log_round=log_round,
                read_json=read_json,
                redact=redact,
                gpu_summary=gpu_summary,
                worker_summary=worker_summary,
                record_source=record_source,
                log_api=log_api,
            )
        )
        if _instance_priority(focus) < 3:
            diff = await _healthy_sibling_diff(
                api,
                read_json,
                focus,
                result.get("gpus", []),
                gpu_summary,
                instances=instances,
            )
            if diff is not None:
                result["healthy_sibling_diff"] = diff
    state_text = "\n".join(
        redact(row.get("state_message") or "") for row in (model_row, focus, *instances)
    )
    logs = result.get("logs", {})
    patterns = detect_log_patterns(state_text)
    if logs.get("log_round") != "previous":
        patterns = logs.get("detected_patterns", []) + patterns
    unique_patterns = {}
    for pattern in patterns:
        unique_patterns.setdefault(pattern["code"], pattern)
    if unique_patterns:
        result["detected_patterns"] = list(unique_patterns.values())[:4]
    return _protect_resource_metadata(result, secrets)


def _protect_resource_metadata(result, secrets):
    # Worker labels and hardware names can carry free-form operator input.
    for key in ("worker", "gpus", "healthy_sibling_diff"):
        if key in result:
            result[key] = redact_config(result[key], secrets)
    return result


async def _inspection_logs(
    api: httpx.AsyncClient,
    instance: dict,
    log_round: LogRound,
    redact: _Redact,
    record_source: Optional[_RecordSource],
) -> dict:
    instance_id = instance["id"]
    if not instance.get("worker_id"):
        return _unavailable(instance_id, "Model instance is not assigned to a worker.")
    try:
        return await fetch_model_instance_logs(
            api,
            instance_id,
            log_round=log_round,
            restart_count=instance.get("restart_count", 0),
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
