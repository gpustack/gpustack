import asyncio
import json
import logging
import math
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from urllib.parse import quote

import aiohttp
import httpx
from pydantic import TypeAdapter, ValidationError
from sqlalchemy import and_, or_, select

from gpustack.gateway.utils import model_instance_prefix, router_header_key
from gpustack.schemas.model_provider import (
    BaseProviderConfig,
    ModelProvider,
    ModelProviderTypeEnum,
    ProviderConfigType,
)
from gpustack.schemas.model_usage import OperationEnum, USAGE_QUANTITY_MAX
from gpustack.schemas.models import ModelInstance
from gpustack.schemas.videos import (
    VIDEO_JOB_STATUS_CANCELLED,
    VIDEO_JOB_STATUS_DELIVERED,
    VIDEO_JOB_STATUS_EXPIRED,
    VIDEO_JOB_STATUS_FAILED,
    VIDEO_JOB_STATUS_PENDING,
    VideoRequestParams,
    VideoUsageJob,
    _positive_int,
)
from gpustack.schemas.workers import Worker
from gpustack.server.db import async_session
from gpustack.server.metrics_collector import (
    _MAX_UNIX_MILLI,
    ModelUsageMetrics,
    reconcile_video_job_completion,
    reconcile_video_job_delivered_fallback,
    reconcile_video_job_expiry,
    reconcile_video_job_termination,
)
from gpustack.server.worker_request import request_to_worker
from gpustack.utils.url_security import (
    URLSecurityError,
    make_ssrf_request_hook,
    validate_http_url,
)

logger = logging.getLogger(__name__)

_DEFAULT_RECONCILE_INTERVAL_SECONDS = 30.0
_DEFAULT_GRACE_PERIOD_SECONDS = 15.0
_DEFAULT_EXPIRY_SECONDS = 86400.0  # 24 hours
_DEFAULT_BATCH_LIMIT = 100
_DEFAULT_CONCURRENCY = 5
_DEFAULT_INSTANCE_CONCURRENCY = 2
_DEFAULT_PROVIDER_CONCURRENCY = 2
_DEFAULT_PROVIDER_BACKOFF_SECONDS = 60.0
_DEFAULT_INSTANCE_BACKOFF_SECONDS = 60.0
_DEFAULT_ERROR_BACKOFF_SECONDS = 60.0
_MIN_PROVIDER_BACKOFF_SECONDS = 15.0
_MAX_PROVIDER_BACKOFF_SECONDS = 300.0
_UNSUPPORTED_PROVIDER_BACKOFF_SECONDS = 300.0
_POLL_TIMEOUT_SECONDS = 5.0
_DEFAULT_CYCLE_TIMEOUT_SECONDS = 25.0
_DEFAULT_MISSING_CONFIRM_COUNT = 3
_DEFAULT_MISSING_CONFIRM_WINDOW_SECONDS = 120.0
_DEFAULT_RECENT_EXPIRED_POLL_WINDOW_SECONDS = 3600.0
_DEFAULT_RECENT_EXPIRED_POLL_INTERVAL_SECONDS = 300.0
_DEFAULT_RECENT_EXPIRED_BATCH_LIMIT = 20
_MAX_PROVIDER_RESPONSE_BYTES = 256 * 1024
_MAX_TRACKED_KEYS_PER_TARGET = 2000
_MAX_IN_MEMORY_TRACKED_JOBS = 10_000
_SAFE_ORIGIN_JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:@+-]+$")

# Block cloud metadata, unspecified, multicast, and non-http(s) schemes/redirects
# while permitting private/loopback addresses used by internal OpenAI-compatible
# providers, matching ``gpustack/server/sources/core.py``.
_PROVIDER_SSRF_HOOK = make_ssrf_request_hook(
    allowed_schemes=("http", "https"),
    allow_credentials=False,
    block_metadata=True,
    block_private=False,
    block_loopback=False,
    block_unspecified=True,
    block_multicast=True,
    fail_closed_on_dns_error=False,
)

_PROVIDER_CONFIG_ADAPTER = TypeAdapter(ProviderConfigType)

# Provider types whose APIs do not speak OpenAI-compatible ``GET /v1/videos/{id}``.
_NON_OPENAI_VIDEO_PROVIDER_TYPES = frozenset(
    {
        ModelProviderTypeEnum.BEDROCK,
        ModelProviderTypeEnum.CLAUDE,
        ModelProviderTypeEnum.CLOUDFLARE,
        ModelProviderTypeEnum.COHERE,
        ModelProviderTypeEnum.COZE,
        ModelProviderTypeEnum.DEEPL,
        ModelProviderTypeEnum.DIFY,
        ModelProviderTypeEnum.GENERIC,
        ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE,
        ModelProviderTypeEnum.HUNYUAN,
        ModelProviderTypeEnum.TRITON,
    }
)


def _is_safe_origin_job_id(origin_job_id: str) -> bool:
    """Return True if ``origin_job_id`` is safe for a single URL path segment."""
    return (
        bool(origin_job_id)
        and ".." not in origin_job_id
        and _SAFE_ORIGIN_JOB_ID_PATTERN.fullmatch(origin_job_id) is not None
    )


def _as_utc(value: datetime) -> datetime:
    """Normalize a naive or aware datetime into timezone-aware UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _numeric_timestamp_to_ms(value: Any) -> Optional[int]:
    """Convert a numeric Unix timestamp (s or ms) to bounded Unix ms, or None."""
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(num) or num <= 0:
        return None
    # Heuristic: values below 1e11 are Unix seconds (valid until year 5138).
    ms_float = round(num * 1000.0) if num < 100_000_000_000 else round(num)
    if not math.isfinite(ms_float) or ms_float <= 0 or ms_float > _MAX_UNIX_MILLI:
        return None
    return int(ms_float)


def _parse_upstream_timestamp_ms(value: Any) -> Optional[int]:
    """Parse an upstream completion timestamp (Unix s / Unix ms / ISO-8601) into Unix ms.

    Non-finite floats (``NaN``, ``Infinity``) and out-of-range integers return
    ``None`` instead of raising so malformed upstream metadata never stalls
    reconciliation or expiry checks.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return _numeric_timestamp_to_ms(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    numeric = _numeric_timestamp_to_ms(text)
    if numeric is not None:
        return numeric
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return _numeric_timestamp_to_ms(dt.timestamp())
    except (ValueError, OverflowError, OSError):
        return None


def _parse_retry_after_seconds(
    value: Optional[str], default_seconds: float = _DEFAULT_PROVIDER_BACKOFF_SECONDS
) -> float:
    """Parse a numeric ``Retry-After`` header into a clamped backoff delay."""
    if value:
        try:
            parsed = float(value.strip())
            if math.isfinite(parsed) and parsed > 0:
                return min(
                    max(parsed, _MIN_PROVIDER_BACKOFF_SECONDS),
                    _MAX_PROVIDER_BACKOFF_SECONDS,
                )
        except ValueError:
            pass
    return default_seconds


def _coerce_provider_config(config: Any) -> Optional[BaseProviderConfig]:
    if config is None:
        return None
    if isinstance(config, BaseProviderConfig):
        return config
    if isinstance(config, dict):
        try:
            return _PROVIDER_CONFIG_ADAPTER.validate_python(config)
        except ValidationError:
            return None
    return None


def build_provider_video_poll_target(
    provider: ModelProvider,
    origin_job_id: str,
) -> Optional[Tuple[str, Dict[str, str], Optional[str]]]:
    """Build ``(url, headers, proxy_url)`` for OpenAI-compatible provider polling.

    Returns ``None`` when the provider does not expose an OpenAI-compatible
    ``.../videos/{id}`` endpoint (e.g. non-OpenAI native protocols or missing
    base URL).
    """
    config = _coerce_provider_config(getattr(provider, "config", None))
    if config is None:
        return None
    if getattr(config, "type", None) in _NON_OPENAI_VIDEO_PROVIDER_TYPES:
        return None

    base_url, chat_uri = config.get_chat_url()
    if not base_url or not chat_uri:
        return None
    if not (base_url.startswith("http://") or base_url.startswith("https://")):
        return None
    normalized_chat_uri = chat_uri.rstrip("/")
    if not normalized_chat_uri.endswith("/chat/completions"):
        return None

    api_prefix = normalized_chat_uri[: -len("/chat/completions")].rstrip("/")
    quoted_id = quote(origin_job_id, safe="._-@:+")
    url = f"{base_url.rstrip('/')}{api_prefix}/videos/{quoted_id}"

    tokens = getattr(provider, "api_tokens", None) or []
    api_token = tokens[0] if tokens else None
    headers = config.get_chat_headers(api_token)
    proxy_url = getattr(provider, "proxy_url", None)
    return url, headers, proxy_url


async def request_provider_video_status(
    url: str,
    headers: Dict[str, str],
    proxy_url: Optional[str] = None,
    timeout: float = _POLL_TIMEOUT_SECONDS,
    max_response_bytes: int = _MAX_PROVIDER_RESPONSE_BYTES,
) -> Tuple[int, bytes, Optional[str]]:
    """Perform ``GET`` on an external provider's video status URL.

    Validates the target URL against SSRF rules (per redirect hop), requests
    uncompressed identity encoding (rejecting compressed responses before
    decompression to prevent gzip-bomb memory amplification), and caps the raw
    response body size.

    Returns ``(status_code, body_bytes, retry_after_header)``.
    """
    validate_http_url(
        url,
        allowed_schemes=("http", "https"),
        allow_credentials=False,
    )
    req_headers = {
        k: v for k, v in (headers or {}).items() if k.lower() != "accept-encoding"
    }
    req_headers["Accept-Encoding"] = "identity"

    async with httpx.AsyncClient(
        proxy=proxy_url,
        timeout=httpx.Timeout(timeout),
        trust_env=True,
        event_hooks={"request": [_PROVIDER_SSRF_HOOK]},
    ) as client:
        async with client.stream("GET", url, headers=req_headers) as response:
            content_encoding = (
                (response.headers.get("content-encoding") or "").strip().lower()
            )
            if content_encoding and content_encoding != "identity":
                raise ValueError(
                    "Unsupported provider video status Content-Encoding: "
                    f"{content_encoding}"
                )

            content_length = response.headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > max_response_bytes:
                        raise ValueError(
                            f"Provider video status response exceeds {max_response_bytes} bytes"
                        )
                except ValueError as exc:
                    if "exceeds" in str(exc):
                        raise

            chunks = bytearray()
            raw_iter = getattr(response, "aiter_raw", None) or response.aiter_bytes
            async for chunk in raw_iter():
                if len(chunks) + len(chunk) > max_response_bytes:
                    raise ValueError(
                        f"Provider video status response exceeds {max_response_bytes} bytes"
                    )
                chunks.extend(chunk)
            return (
                response.status_code,
                bytes(chunks),
                response.headers.get("retry-after"),
            )


def parse_upstream_video_status(
    payload: Mapping[str, Any],
    job: VideoUsageJob,
) -> Tuple[str, Optional[ModelUsageMetrics], Optional[int]]:
    """Classify an upstream ``GET /v1/videos/{id}`` JSON payload.

    Returns ``(normalized_status, completed_metric_or_none, completed_at_ms)``.
    """
    raw_status = payload.get("status")
    status = raw_status.strip().lower() if isinstance(raw_status, str) else ""
    completed_at_ms = _parse_upstream_timestamp_ms(payload.get("completed_at"))
    if completed_at_ms is None:
        completed_at_ms = _parse_upstream_timestamp_ms(payload.get("finished_at"))
    if status not in ("completed", "succeeded"):
        return status, None, completed_at_ms

    parsed = VideoRequestParams.from_mapping(payload)
    num_outputs = _positive_int(payload.get("num_outputs"))
    data = payload.get("data")
    if num_outputs is not None:
        actual_count = min(num_outputs, USAGE_QUANTITY_MAX)
    elif isinstance(data, list) and len(data) > 0:
        actual_count = len(data)
    else:
        actual_count = 0
    total_duration_ms: Optional[int] = None
    if parsed.duration_ms is not None and parsed.duration_ms > 0:
        if actual_count > 0:
            total_duration_ms = min(
                parsed.duration_ms * actual_count, USAGE_QUANTITY_MAX
            )
        else:
            total_duration_ms = min(parsed.duration_ms, USAGE_QUANTITY_MAX)

    raw_id = payload.get("id")
    upstream_response_id = raw_id if isinstance(raw_id, str) and raw_id else None

    metric = ModelUsageMetrics(
        model=job.model,
        request_count=1,
        media_count=actual_count,
        output_duration_ms=total_duration_ms,
        media_width=parsed.width,
        media_height=parsed.height,
        completed=True,
        status_code=200,
        completed_at=completed_at_ms
        or int(datetime.now(timezone.utc).timestamp() * 1000),
        upstream_response_id=upstream_response_id,
        operation=OperationEnum.VIDEO_GENERATION,
    )
    return "completed", metric, completed_at_ms


def _interleave_by_target(
    ordered_targets: Sequence[int],
    grouped: Mapping[int, Sequence[VideoUsageJob]],
    limit: int,
) -> List[VideoUsageJob]:
    """Round-robin interleave per-target job lists up to ``limit``."""
    selected: List[VideoUsageJob] = []
    indices: Dict[int, int] = {tid: 0 for tid in ordered_targets}
    while len(selected) < limit:
        progressed = False
        for tid in ordered_targets:
            bucket = grouped.get(tid)
            if not bucket:
                continue
            pos = indices[tid]
            if pos < len(bucket):
                selected.append(bucket[pos])
                indices[tid] = pos + 1
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
    return selected


class VideoUsageReconciler:
    """Leader-only reconciler for async video generation jobs.

    Authoritative owner of non-success terminal states (``failed``,
    ``cancelled``, ``expired``) and fallback completion polling alongside the
    gateway plugin's supplementary ``completed`` signals:

    - Runs self-hosted ``ModelInstance`` polling and external OpenAI-compatible
      ``ModelProvider`` polling as independent loops, each bounded by
      ``cycle_timeout_seconds``.
    - Selects jobs fairly per instance and per provider (excluding backed-off
      targets in SQL and interleaving round-robin) so stuck/401/unreachable
      targets never starve healthy ones.
    - Applies per-target backoff on HTTP 429/401/403/405/501 as well as
      timeouts and connection errors.
    - Expires missing (404/410) jobs only after repeated misses over a grace
      window (avoiding premature expiry during worker restarts), and continues
      bounded low-frequency re-polling of recently expired jobs so late
      completions transition ``expired -> metered``.
    """

    def __init__(
        self,
        get_proxy_client: Optional[
            Callable[[], Optional[aiohttp.ClientSession]]
        ] = None,
        get_no_proxy_client: Optional[
            Callable[[], Optional[aiohttp.ClientSession]]
        ] = None,
        interval_seconds: float = _DEFAULT_RECONCILE_INTERVAL_SECONDS,
        grace_period_seconds: float = _DEFAULT_GRACE_PERIOD_SECONDS,
        expiry_seconds: float = _DEFAULT_EXPIRY_SECONDS,
        batch_limit: int = _DEFAULT_BATCH_LIMIT,
        concurrency: int = _DEFAULT_CONCURRENCY,
        instance_concurrency: int = _DEFAULT_INSTANCE_CONCURRENCY,
        provider_concurrency: int = _DEFAULT_PROVIDER_CONCURRENCY,
        provider_backoff_seconds: float = _DEFAULT_PROVIDER_BACKOFF_SECONDS,
        instance_backoff_seconds: float = _DEFAULT_INSTANCE_BACKOFF_SECONDS,
        error_backoff_seconds: float = _DEFAULT_ERROR_BACKOFF_SECONDS,
        cycle_timeout_seconds: float = _DEFAULT_CYCLE_TIMEOUT_SECONDS,
        missing_confirm_count: int = _DEFAULT_MISSING_CONFIRM_COUNT,
        missing_confirm_window_seconds: float = _DEFAULT_MISSING_CONFIRM_WINDOW_SECONDS,
        recent_expired_poll_window_seconds: float = (
            _DEFAULT_RECENT_EXPIRED_POLL_WINDOW_SECONDS
        ),
        recent_expired_poll_interval_seconds: float = (
            _DEFAULT_RECENT_EXPIRED_POLL_INTERVAL_SECONDS
        ),
        recent_expired_batch_limit: int = _DEFAULT_RECENT_EXPIRED_BATCH_LIMIT,
    ):
        self._get_proxy_client = get_proxy_client
        self._get_no_proxy_client = get_no_proxy_client
        self._interval_seconds = interval_seconds
        self._grace_period_seconds = grace_period_seconds
        self._expiry_seconds = expiry_seconds
        self._batch_limit = max(batch_limit, 1)
        self._concurrency = max(concurrency, 1)
        self._instance_concurrency = max(instance_concurrency, 1)
        self._provider_concurrency = max(provider_concurrency, 1)
        self._provider_backoff_seconds = provider_backoff_seconds
        self._instance_backoff_seconds = instance_backoff_seconds
        self._error_backoff_seconds = error_backoff_seconds
        self._cycle_timeout_seconds = max(cycle_timeout_seconds, 0.1)
        self._missing_confirm_count = max(missing_confirm_count, 1)
        self._missing_confirm_window_seconds = max(missing_confirm_window_seconds, 0.0)
        self._recent_expired_poll_window_seconds = max(
            recent_expired_poll_window_seconds, 0.0
        )
        self._recent_expired_poll_interval_seconds = max(
            recent_expired_poll_interval_seconds, 0.0
        )
        self._recent_expired_batch_limit = max(recent_expired_batch_limit, 0)

        # target_id -> monotonic deadline until which polling is skipped.
        self._instance_backoff_until: Dict[int, float] = {}
        self._provider_backoff_until: Dict[int, float] = {}
        # target_id -> monotonic timestamp of last selection for fair rotation.
        self._instance_last_polled_at: Dict[int, float] = {}
        self._provider_last_polled_at: Dict[int, float] = {}
        # target_id -> job_keys already polled in the current within-target pass.
        self._instance_polled_keys: Dict[int, Set[str]] = {}
        self._provider_polled_keys: Dict[int, Set[str]] = {}
        # job_key -> (consecutive_404_count, first_404_monotonic)
        self._missing_state: Dict[str, Tuple[int, float]] = {}
        # job_key -> monotonic timestamp when a recently-expired job was last re-polled.
        self._recent_expired_last_polled_at: Dict[str, float] = {}
        # owner_poll_task -> shielded settlement tasks started by that poll task so
        # cycle-timeout cancellation never splits DB commit from metric buffering.
        self._inflight_settlements: Dict[asyncio.Task, List[asyncio.Task]] = {}
        # Observable count of unmetered expiries triggered by this reconciler instance.
        self.expired_count: int = 0

    @staticmethod
    def _prune_and_get_backed_off(backoff_map: Dict[int, float]) -> Set[int]:
        now_mono = time.monotonic()
        expired_ids = [
            tid for tid, deadline in backoff_map.items() if now_mono >= deadline
        ]
        for tid in expired_ids:
            backoff_map.pop(tid, None)
        return set(backoff_map.keys())

    def _is_instance_backed_off(self, instance_id: int) -> bool:
        deadline = self._instance_backoff_until.get(instance_id)
        if deadline is None:
            return False
        if time.monotonic() >= deadline:
            self._instance_backoff_until.pop(instance_id, None)
            return False
        return True

    def _set_instance_backoff(self, instance_id: int, delay_seconds: float) -> None:
        self._instance_backoff_until[instance_id] = time.monotonic() + max(
            delay_seconds, 0.0
        )

    def _is_provider_backed_off(self, provider_id: int) -> bool:
        deadline = self._provider_backoff_until.get(provider_id)
        if deadline is None:
            return False
        if time.monotonic() >= deadline:
            self._provider_backoff_until.pop(provider_id, None)
            return False
        return True

    def _set_provider_backoff(self, provider_id: int, delay_seconds: float) -> None:
        self._provider_backoff_until[provider_id] = time.monotonic() + max(
            delay_seconds, 0.0
        )

    def _record_missing_and_should_expire(self, job_key: str, is_expired: bool) -> bool:
        """Return True only when 404/410 persistence satisfies confirmation rules."""
        if is_expired:
            self._missing_state.pop(job_key, None)
            return True
        now_mono = time.monotonic()
        prev_count, first_ts = self._missing_state.get(job_key, (0, now_mono))
        new_count = prev_count + 1
        if (
            new_count >= self._missing_confirm_count
            and (now_mono - first_ts) >= self._missing_confirm_window_seconds
        ):
            self._missing_state.pop(job_key, None)
            return True
        if len(self._missing_state) >= _MAX_IN_MEMORY_TRACKED_JOBS:
            # Drop the oldest tracked entry to keep memory strictly bounded.
            oldest_key = min(self._missing_state.items(), key=lambda kv: kv[1][1])[0]
            self._missing_state.pop(oldest_key, None)
        self._missing_state[job_key] = (new_count, first_ts)
        return False

    def _clear_missing_state(self, job_key: str) -> None:
        self._missing_state.pop(job_key, None)

    async def _run_shielded_settlement(self, coro) -> Any:
        """Run DB state transition + metric buffering inside a shielded task.

        A cycle timeout may cancel an in-flight upstream HTTP poll, but once a
        job enters settlement (DB commit + ``accumulate_gateway_metrics``) the
        settlement task runs to completion and is awaited before the cycle
        returns so a row is never committed as ``metered`` / ``failed`` /
        ``cancelled`` without buffering its usage or audit record.
        """
        settlement_task = asyncio.create_task(coro)
        owner = asyncio.current_task()
        if owner is not None:
            self._inflight_settlements.setdefault(owner, []).append(settlement_task)
        try:
            return await asyncio.shield(settlement_task)
        finally:
            if owner is not None and settlement_task.done():
                bucket = self._inflight_settlements.get(owner)
                if bucket and settlement_task in bucket:
                    bucket.remove(settlement_task)
                    if not bucket:
                        self._inflight_settlements.pop(owner, None)

    async def _expire_job(self, job_key: str, reason: str) -> bool:
        self._missing_state.pop(job_key, None)

        async def _do_expire() -> bool:
            transitioned = await reconcile_video_job_expiry(job_key, reason=reason)
            if transitioned:
                self.expired_count += 1
            return transitioned

        return await self._run_shielded_settlement(_do_expire())

    async def _settle_delivered_fallback(
        self,
        job_key: str,
        reason: str,
        completed_at_ms: Optional[int] = None,
    ) -> bool:
        self._missing_state.pop(job_key, None)

        async def _do_settle() -> bool:
            resolved = await reconcile_video_job_delivered_fallback(
                job_key,
                reason=reason,
                completed_at_ms=completed_at_ms,
            )
            return resolved is not None

        return await self._run_shielded_settlement(_do_settle())

    async def _run_instance_loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval_seconds)
            try:
                await self.reconcile_instances_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Error in VideoUsageReconciler self-hosted instance cycle"
                )

    async def _run_provider_loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval_seconds)
            try:
                await self.reconcile_providers_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Error in VideoUsageReconciler external provider cycle"
                )

    async def start(self) -> None:
        """Run self-hosted instance and external provider loops independently."""
        await asyncio.gather(
            self._run_instance_loop(),
            self._run_provider_loop(),
        )

    @staticmethod
    async def _load_instances_and_workers(
        session,
        instance_ids,
    ) -> Dict[int, Optional[Tuple[ModelInstance, Worker]]]:
        resolved: Dict[int, Optional[Tuple[ModelInstance, Worker]]] = {}
        if not instance_ids:
            return resolved
        inst_result = await session.exec(
            select(ModelInstance).where(ModelInstance.id.in_(instance_ids))
        )
        instances = {inst.id: inst for inst in inst_result.scalars().all()}
        worker_ids = {
            inst.worker_id for inst in instances.values() if inst.worker_id is not None
        }
        workers: Dict[int, Worker] = {}
        if worker_ids:
            worker_result = await session.exec(
                select(Worker).where(Worker.id.in_(worker_ids))
            )
            workers = {
                worker.id: worker
                for worker in worker_result.scalars().all()
                if getattr(worker, "deleted_at", None) is None
            }
        for instance_id in instance_ids:
            inst = instances.get(instance_id)
            worker = (
                workers.get(inst.worker_id)
                if inst is not None and inst.worker_id is not None
                else None
            )
            resolved[instance_id] = (
                (inst, worker) if inst is not None and worker is not None else None
            )
        return resolved

    @staticmethod
    async def _load_providers(
        session,
        provider_ids,
    ) -> Dict[int, Optional[ModelProvider]]:
        resolved: Dict[int, Optional[ModelProvider]] = {}
        if not provider_ids:
            return resolved
        prov_result = await session.exec(
            select(ModelProvider).where(ModelProvider.id.in_(provider_ids))
        )
        providers = {
            prov.id: prov
            for prov in prov_result.scalars().all()
            if getattr(prov, "deleted_at", None) is None
        }
        for provider_id in provider_ids:
            resolved[provider_id] = providers.get(provider_id)
        return resolved

    @staticmethod
    def _record_target_polled(
        target_last_polled: Dict[int, float],
        target_polled_keys: Dict[int, Set[str]],
        target_id: Optional[int],
        job_key: str,
    ) -> None:
        """Record polling progress only after a job's poll actually ran."""
        if target_id is None:
            return
        target_last_polled[target_id] = time.monotonic()
        bucket = target_polled_keys.setdefault(target_id, set())
        if len(bucket) >= _MAX_TRACKED_KEYS_PER_TARGET:
            bucket.clear()
        bucket.add(job_key)

    async def _select_fair_pending_jobs(
        self,
        session,
        *,
        target_column,
        base_filters: Sequence[Any],
        backed_off_ids: Set[int],
        target_last_polled: Dict[int, float],
        target_polled_keys: Dict[int, Set[str]],
    ) -> List[VideoUsageJob]:
        """Select up to ``batch_limit`` pending jobs fairly across targets.

        Excludes currently backed-off targets in SQL, rotates targets by
        least-recently-polled time, rotates within targets that have > quota
        jobs, and round-robin interleaves across targets. Bookkeeping is
        updated only when a poll actually executes so tasks cancelled by a
        cycle timeout are not falsely skipped on the next cycle.
        """
        distinct_stmt = select(target_column).where(*base_filters).distinct()
        if backed_off_ids:
            distinct_stmt = distinct_stmt.where(target_column.notin_(backed_off_ids))
        target_ids = [
            tid
            for tid in (await session.exec(distinct_stmt)).scalars().all()
            if tid is not None
        ]
        if not target_ids:
            return []

        target_ids.sort(key=lambda tid: (target_last_polled.get(tid, 0.0), tid))
        selected_targets = target_ids[: self._batch_limit]
        num_targets = len(selected_targets)
        base_quota = max(1, self._batch_limit // num_targets)
        remainder = max(0, self._batch_limit - base_quota * num_targets)

        grouped: Dict[int, List[VideoUsageJob]] = {}

        for idx, tid in enumerate(selected_targets):
            quota = base_quota + (1 if idx < remainder else 0)
            seen = target_polled_keys.get(tid)
            if seen and len(seen) > _MAX_TRACKED_KEYS_PER_TARGET:
                seen.clear()

            rows: List[VideoUsageJob] = []
            if seen:
                unseen_stmt = (
                    select(VideoUsageJob)
                    .where(
                        *base_filters,
                        target_column == tid,
                        VideoUsageJob.job_key.notin_(seen),
                    )
                    .order_by(VideoUsageJob.created_at.asc())
                    .limit(quota)
                )
                rows = list((await session.exec(unseen_stmt)).scalars().all())

            if len(rows) < quota:
                # Completed a rotation pass for this target; wrap around cleanly.
                if seen:
                    seen.clear()
                already_keys = {r.job_key for r in rows}
                wrap_stmt = (
                    select(VideoUsageJob)
                    .where(*base_filters, target_column == tid)
                    .order_by(VideoUsageJob.created_at.asc())
                    .limit(quota)
                )
                for row in (await session.exec(wrap_stmt)).scalars().all():
                    if row.job_key not in already_keys:
                        rows.append(row)
                        already_keys.add(row.job_key)
                        if len(rows) >= quota:
                            break

            if rows:
                grouped[tid] = rows

        return _interleave_by_target(selected_targets, grouped, self._batch_limit)

    async def _select_recent_expired_jobs(
        self,
        session,
        *,
        target_column,
        extra_filters: Sequence[Any],
        recent_cutoff: datetime,
        backed_off_ids: Set[int],
    ) -> List[VideoUsageJob]:
        """Select recently expired jobs eligible for bounded late-completion re-poll.

        Excludes jobs still inside their re-poll cooldown interval in SQL before
        applying ``LIMIT`` so a backlog larger than ``recent_expired_batch_limit``
        rotates through every expired job instead of repeatedly scanning only
        the newest rows.
        """
        if (
            self._recent_expired_poll_window_seconds <= 0
            or self._recent_expired_batch_limit <= 0
        ):
            return []

        now_mono = time.monotonic()
        cooling_keys: List[str] = []
        expired_cooldown_keys: List[str] = []
        for key, last_polled in self._recent_expired_last_polled_at.items():
            if (now_mono - last_polled) < self._recent_expired_poll_interval_seconds:
                cooling_keys.append(key)
            else:
                expired_cooldown_keys.append(key)
        for key in expired_cooldown_keys:
            self._recent_expired_last_polled_at.pop(key, None)

        stmt = (
            select(VideoUsageJob)
            .where(
                VideoUsageJob.status == VIDEO_JOB_STATUS_EXPIRED,
                VideoUsageJob.updated_at >= recent_cutoff,
                VideoUsageJob.origin_job_id.is_not(None),
                VideoUsageJob.origin_job_id != "",
                *extra_filters,
            )
            .order_by(VideoUsageJob.updated_at.desc())
            .limit(self._recent_expired_batch_limit)
        )
        if backed_off_ids:
            stmt = stmt.where(target_column.notin_(backed_off_ids))
        if cooling_keys:
            stmt = stmt.where(
                VideoUsageJob.job_key.notin_(
                    cooling_keys[:_MAX_TRACKED_KEYS_PER_TARGET]
                )
            )
        return list((await session.exec(stmt)).scalars().all())

    async def _run_bounded_tasks(
        self,
        coroutines: Sequence[Any],
        *,
        deadline_mono: float,
        loop_name: str,
    ) -> int:
        """Run poll tasks concurrently up to ``deadline_mono``, cancelling stragglers.

        Any shielded settlement task that had already started before cancellation
        is awaited to completion before returning so committed ledger updates
        never lose their buffered usage/audit records.
        """
        if not coroutines:
            return 0
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0:
            for coro in coroutines:
                coro.close()
            return 0

        tasks = [asyncio.create_task(coro) for coro in coroutines]
        done, pending = await asyncio.wait(tasks, timeout=remaining)
        if pending:
            logger.warning(
                "VideoUsageReconciler %s cycle hit timeout (%.1fs); "
                "cancelling %d pending poll(s)",
                loop_name,
                self._cycle_timeout_seconds,
                len(pending),
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        transitioned = 0
        for task in done:
            self._inflight_settlements.pop(task, None)
            if task.cancelled():
                continue
            exc = task.exception()
            if exc is not None:
                logger.exception(
                    "Unhandled error in VideoUsageReconciler %s poll task",
                    loop_name,
                    exc_info=exc,
                )
            else:
                transitioned += int(task.result() or 0)

        # Drain any shielded settlements whose outer poll task was cancelled on timeout.
        orphaned_settlements: List[asyncio.Task] = []
        for task in pending:
            orphaned_settlements.extend(self._inflight_settlements.pop(task, []))
        if orphaned_settlements:
            settlement_results = await asyncio.gather(
                *orphaned_settlements, return_exceptions=True
            )
            for res in settlement_results:
                if isinstance(res, Exception):
                    logger.exception(
                        "Error draining shielded settlement in %s cycle",
                        loop_name,
                        exc_info=res,
                    )
                elif res:
                    transitioned += 1

        return transitioned

    async def reconcile_instances_once(self) -> int:
        """Reconcile self-hosted ``ModelInstance`` pending and recently-expired jobs."""
        now = datetime.now(timezone.utc)
        deadline_mono = time.monotonic() + self._cycle_timeout_seconds
        grace_cutoff = now - timedelta(seconds=self._grace_period_seconds)
        recent_expired_cutoff = now - timedelta(
            seconds=self._recent_expired_poll_window_seconds
        )
        backed_off_ids = self._prune_and_get_backed_off(self._instance_backoff_until)

        base_filters = (
            VideoUsageJob.status.in_(
                (VIDEO_JOB_STATUS_PENDING, VIDEO_JOB_STATUS_DELIVERED)
            ),
            or_(
                VideoUsageJob.status == VIDEO_JOB_STATUS_DELIVERED,
                VideoUsageJob.created_at <= grace_cutoff,
            ),
            VideoUsageJob.model_instance_id.is_not(None),
            VideoUsageJob.origin_job_id.is_not(None),
            VideoUsageJob.origin_job_id != "",
        )
        async with async_session() as session:
            pending_jobs = await self._select_fair_pending_jobs(
                session,
                target_column=VideoUsageJob.model_instance_id,
                base_filters=base_filters,
                backed_off_ids=backed_off_ids,
                target_last_polled=self._instance_last_polled_at,
                target_polled_keys=self._instance_polled_keys,
            )
            recent_expired_jobs = await self._select_recent_expired_jobs(
                session,
                target_column=VideoUsageJob.model_instance_id,
                extra_filters=(VideoUsageJob.model_instance_id.is_not(None),),
                recent_cutoff=recent_expired_cutoff,
                backed_off_ids=backed_off_ids,
            )
            distinct_instance_ids = {
                job.model_instance_id
                for job in (pending_jobs + recent_expired_jobs)
                if job.model_instance_id is not None
            }
            resolved_targets = await self._load_instances_and_workers(
                session, distinct_instance_ids
            )

        semaphore = asyncio.Semaphore(self._concurrency)
        instance_semaphores: Dict[int, asyncio.Semaphore] = {
            iid: asyncio.Semaphore(self._instance_concurrency)
            for iid in distinct_instance_ids
        }

        async def _run_pending(job: VideoUsageJob) -> int:
            async with semaphore:
                try:
                    transitioned_one = await self._reconcile_instance_job(
                        job,
                        now,
                        resolved_targets,
                        instance_semaphores,
                    )
                    return 1 if transitioned_one else 0
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "Failed to reconcile pending instance video job_key=%s",
                        job.job_key,
                    )
                    return 0

        transitioned = await self._run_bounded_tasks(
            [_run_pending(job) for job in pending_jobs],
            deadline_mono=deadline_mono,
            loop_name="self-hosted",
        )

        if recent_expired_jobs and time.monotonic() < deadline_mono:

            async def _run_recent_expired(job: VideoUsageJob) -> int:
                async with semaphore:
                    try:
                        return (
                            1
                            if await self._reconcile_recent_expired_instance_job(
                                job, resolved_targets, instance_semaphores
                            )
                            else 0
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception(
                            "Failed to re-poll expired instance video job_key=%s",
                            job.job_key,
                        )
                        return 0

            transitioned += await self._run_bounded_tasks(
                [_run_recent_expired(job) for job in recent_expired_jobs],
                deadline_mono=deadline_mono,
                loop_name="self-hosted-expired",
            )

        return transitioned

    async def reconcile_providers_once(self) -> int:
        """Reconcile external ``ModelProvider`` jobs and aged unpollable jobs."""
        now = datetime.now(timezone.utc)
        deadline_mono = time.monotonic() + self._cycle_timeout_seconds
        grace_cutoff = now - timedelta(seconds=self._grace_period_seconds)
        expiry_cutoff = now - timedelta(seconds=self._expiry_seconds)
        recent_expired_cutoff = now - timedelta(
            seconds=self._recent_expired_poll_window_seconds
        )
        backed_off_ids = self._prune_and_get_backed_off(self._provider_backoff_until)

        base_filters = (
            VideoUsageJob.status.in_(
                (VIDEO_JOB_STATUS_PENDING, VIDEO_JOB_STATUS_DELIVERED)
            ),
            or_(
                VideoUsageJob.status == VIDEO_JOB_STATUS_DELIVERED,
                VideoUsageJob.created_at <= grace_cutoff,
            ),
            VideoUsageJob.model_instance_id.is_(None),
            VideoUsageJob.provider_id.is_not(None),
            VideoUsageJob.origin_job_id.is_not(None),
            VideoUsageJob.origin_job_id != "",
        )
        async with async_session() as session:
            pending_jobs = await self._select_fair_pending_jobs(
                session,
                target_column=VideoUsageJob.provider_id,
                base_filters=base_filters,
                backed_off_ids=backed_off_ids,
                target_last_polled=self._provider_last_polled_at,
                target_polled_keys=self._provider_polled_keys,
            )
            recent_expired_jobs = await self._select_recent_expired_jobs(
                session,
                target_column=VideoUsageJob.provider_id,
                extra_filters=(
                    VideoUsageJob.model_instance_id.is_(None),
                    VideoUsageJob.provider_id.is_not(None),
                ),
                recent_cutoff=recent_expired_cutoff,
                backed_off_ids=backed_off_ids,
            )
            expired_result = await session.exec(
                select(VideoUsageJob)
                .where(
                    VideoUsageJob.status == VIDEO_JOB_STATUS_PENDING,
                    VideoUsageJob.created_at <= expiry_cutoff,
                    or_(
                        VideoUsageJob.origin_job_id.is_(None),
                        VideoUsageJob.origin_job_id == "",
                        and_(
                            VideoUsageJob.model_instance_id.is_(None),
                            VideoUsageJob.provider_id.is_(None),
                        ),
                    ),
                )
                .order_by(VideoUsageJob.created_at.asc())
                .limit(self._batch_limit)
            )
            expired_unpollable = list(expired_result.scalars().all())
            delivered_unpollable_result = await session.exec(
                select(VideoUsageJob)
                .where(
                    VideoUsageJob.status == VIDEO_JOB_STATUS_DELIVERED,
                    or_(
                        VideoUsageJob.origin_job_id.is_(None),
                        VideoUsageJob.origin_job_id == "",
                        and_(
                            VideoUsageJob.model_instance_id.is_(None),
                            VideoUsageJob.provider_id.is_(None),
                        ),
                    ),
                )
                .order_by(VideoUsageJob.created_at.asc())
                .limit(self._batch_limit)
            )
            delivered_unpollable = list(delivered_unpollable_result.scalars().all())
            distinct_provider_ids = {
                job.provider_id
                for job in (pending_jobs + recent_expired_jobs)
                if job.provider_id is not None
            }
            resolved_providers = await self._load_providers(
                session, distinct_provider_ids
            )

        semaphore = asyncio.Semaphore(self._concurrency)
        provider_semaphores: Dict[int, asyncio.Semaphore] = {
            pid: asyncio.Semaphore(self._provider_concurrency)
            for pid in distinct_provider_ids
        }

        async def _run_pending(job: VideoUsageJob) -> int:
            async with semaphore:
                try:
                    transitioned_one = await self._reconcile_provider_job(
                        job,
                        now,
                        resolved_providers,
                        provider_semaphores,
                    )
                    return 1 if transitioned_one else 0
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "Failed to reconcile pending provider video job_key=%s",
                        job.job_key,
                    )
                    return 0

        transitioned = await self._run_bounded_tasks(
            [_run_pending(job) for job in pending_jobs],
            deadline_mono=deadline_mono,
            loop_name="provider",
        )

        if recent_expired_jobs and time.monotonic() < deadline_mono:

            async def _run_recent_expired(job: VideoUsageJob) -> int:
                async with semaphore:
                    try:
                        return (
                            1
                            if await self._reconcile_recent_expired_provider_job(
                                job, resolved_providers, provider_semaphores
                            )
                            else 0
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception(
                            "Failed to re-poll expired provider video job_key=%s",
                            job.job_key,
                        )
                        return 0

            transitioned += await self._run_bounded_tasks(
                [_run_recent_expired(job) for job in recent_expired_jobs],
                deadline_mono=deadline_mono,
                loop_name="provider-expired",
            )

        transitioned += await self._settle_delivered_jobs(
            delivered_unpollable, reason="delivered_unpollable"
        )
        return transitioned + await self._expire_jobs(
            expired_unpollable, reason="aged_unpollable"
        )

    async def reconcile_once(self) -> int:
        """Run one self-hosted cycle and one external-provider cycle concurrently."""
        inst_count, prov_count = await asyncio.gather(
            self.reconcile_instances_once(),
            self.reconcile_providers_once(),
        )
        return inst_count + prov_count

    async def _expire_jobs(
        self, jobs: Sequence[VideoUsageJob], reason: str = "aged_unpollable"
    ) -> int:
        transitioned = 0
        for job in jobs:
            try:
                if await self._expire_job(job.job_key, reason=reason):
                    transitioned += 1
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Failed to expire pending video job_key=%s", job.job_key
                )
        return transitioned

    async def _settle_delivered_jobs(
        self, jobs: Sequence[VideoUsageJob], reason: str = "delivered_unpollable"
    ) -> int:
        transitioned = 0
        for job in jobs:
            try:
                if await self._settle_delivered_fallback(job.job_key, reason=reason):
                    transitioned += 1
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Failed to settle delivered video job_key=%s", job.job_key
                )
        return transitioned

    def _is_job_past_expiry(self, job: VideoUsageJob, now: datetime) -> bool:
        # For ``delivered`` rows (including previously expired rows that were
        # downloaded later), measure age from when the row became delivered so
        # a single transient poll failure does not immediately lock in a
        # requested-parameter fallback.
        reference_time = (
            job.updated_at or job.created_at
            if job.status == VIDEO_JOB_STATUS_DELIVERED
            else job.created_at
        )
        return (
            reference_time is not None
            and (_as_utc(now) - _as_utc(reference_time)).total_seconds()
            >= self._expiry_seconds
        )

    async def _finalize_poll_outcome(
        self, job: VideoUsageJob, outcome: str, is_expired: bool
    ) -> bool:
        is_delivered = job.status == VIDEO_JOB_STATUS_DELIVERED
        if outcome == "skipped":
            return False
        if outcome == "transitioned":
            self._clear_missing_state(job.job_key)
            return True
        if outcome == "gone":
            if self._record_missing_and_should_expire(job.job_key, is_expired):
                if is_delivered:
                    return await self._settle_delivered_fallback(
                        job.job_key, reason="delivered_not_found"
                    )
                return await self._expire_job(job.job_key, reason="not_found_confirmed")
            return False
        self._clear_missing_state(job.job_key)
        if outcome == "unsupported":
            if is_delivered:
                return await self._settle_delivered_fallback(
                    job.job_key, reason="delivered_unsupported"
                )
            if is_expired:
                return await self._expire_job(job.job_key, reason="aged_unsupported")
            return False
        if outcome == "pending" and is_expired:
            if is_delivered:
                return await self._settle_delivered_fallback(
                    job.job_key, reason="delivered_aged"
                )
            return await self._expire_job(job.job_key, reason="aged_pending")
        return False

    async def _reconcile_instance_job(
        self,
        job: VideoUsageJob,
        now: datetime,
        resolved_targets: Optional[
            Dict[int, Optional[Tuple[ModelInstance, Worker]]]
        ] = None,
        instance_semaphores: Optional[Dict[int, asyncio.Semaphore]] = None,
    ) -> bool:
        is_expired = self._is_job_past_expiry(job, now)
        outcome = await self._poll_model_instance(
            job,
            resolved_targets=resolved_targets,
            instance_semaphores=instance_semaphores,
        )
        return await self._finalize_poll_outcome(job, outcome, is_expired)

    async def _reconcile_provider_job(
        self,
        job: VideoUsageJob,
        now: datetime,
        resolved_providers: Optional[Dict[int, Optional[ModelProvider]]] = None,
        provider_semaphores: Optional[Dict[int, asyncio.Semaphore]] = None,
    ) -> bool:
        is_expired = self._is_job_past_expiry(job, now)
        outcome = await self._poll_provider(
            job,
            resolved_providers=resolved_providers,
            provider_semaphores=provider_semaphores,
        )
        return await self._finalize_poll_outcome(job, outcome, is_expired)

    def _record_recent_expired_poll(self, job_key: str) -> None:
        if len(self._recent_expired_last_polled_at) >= _MAX_IN_MEMORY_TRACKED_JOBS:
            oldest_key = min(
                self._recent_expired_last_polled_at.items(), key=lambda kv: kv[1]
            )[0]
            self._recent_expired_last_polled_at.pop(oldest_key, None)
        self._recent_expired_last_polled_at[job_key] = time.monotonic()

    async def _reconcile_recent_expired_instance_job(
        self,
        job: VideoUsageJob,
        resolved_targets: Optional[
            Dict[int, Optional[Tuple[ModelInstance, Worker]]]
        ] = None,
        instance_semaphores: Optional[Dict[int, asyncio.Semaphore]] = None,
    ) -> bool:
        outcome = await self._poll_model_instance(
            job,
            resolved_targets=resolved_targets,
            instance_semaphores=instance_semaphores,
            completion_only=True,
        )
        if outcome == "transitioned":
            self._recent_expired_last_polled_at.pop(job.job_key, None)
            return True
        if outcome != "skipped":
            self._record_recent_expired_poll(job.job_key)
        return False

    async def _reconcile_recent_expired_provider_job(
        self,
        job: VideoUsageJob,
        resolved_providers: Optional[Dict[int, Optional[ModelProvider]]] = None,
        provider_semaphores: Optional[Dict[int, asyncio.Semaphore]] = None,
    ) -> bool:
        outcome = await self._poll_provider(
            job,
            resolved_providers=resolved_providers,
            provider_semaphores=provider_semaphores,
            completion_only=True,
        )
        if outcome == "transitioned":
            self._recent_expired_last_polled_at.pop(job.job_key, None)
            return True
        if outcome != "skipped":
            self._record_recent_expired_poll(job.job_key)
        return False

    async def _resolve_instance_target(
        self,
        instance_id: int,
        resolved_targets: Optional[
            Dict[int, Optional[Tuple[ModelInstance, Worker]]]
        ] = None,
    ) -> Optional[Tuple[ModelInstance, Worker]]:
        if resolved_targets is not None and instance_id in resolved_targets:
            return resolved_targets[instance_id]
        async with async_session() as session:
            instance = await ModelInstance.one_by_id(session, instance_id)
            if instance is None or instance.worker_id is None:
                return None
            worker = await Worker.one_by_id(session, instance.worker_id)
            if worker is None or getattr(worker, "deleted_at", None) is not None:
                return None
            return (instance, worker)

    async def _resolve_provider_target(
        self,
        provider_id: int,
        resolved_providers: Optional[Dict[int, Optional[ModelProvider]]] = None,
    ) -> Optional[ModelProvider]:
        if resolved_providers is not None and provider_id in resolved_providers:
            return resolved_providers[provider_id]
        async with async_session() as session:
            provider = await ModelProvider.one_by_id(session, provider_id)
            if provider is None or getattr(provider, "deleted_at", None) is not None:
                return None
            return provider

    async def _apply_polled_status(
        self,
        job: VideoUsageJob,
        payload: Mapping[str, Any],
        *,
        completion_only: bool = False,
    ) -> str:
        norm_status, completed_metric, completed_at_ms = parse_upstream_video_status(
            payload, job
        )
        if norm_status == "completed" and completed_metric is not None:
            resolved = await self._run_shielded_settlement(
                reconcile_video_job_completion(job.job_key, completed_metric)
            )
            return "transitioned" if resolved is not None else "pending"
        if completion_only:
            return "pending"
        if job.status == VIDEO_JOB_STATUS_DELIVERED:
            if norm_status in ("expired", "cancelled", "canceled"):
                settled = await self._settle_delivered_fallback(
                    job.job_key,
                    reason=f"delivered_upstream_{norm_status}",
                    completed_at_ms=completed_at_ms,
                )
                return "transitioned" if settled else "pending"
            if norm_status in ("failed", "error"):
                # Trust explicit upstream failure over /content 2xx evidence
                # (guards against non-standard backends returning a 200 error body).
                resolved = await self._run_shielded_settlement(
                    reconcile_video_job_termination(
                        job.job_key, VIDEO_JOB_STATUS_FAILED, completed_at_ms
                    )
                )
                return "transitioned" if resolved is not None else "pending"
            return "pending"
        if norm_status == "expired":
            transitioned = await self._expire_job(
                job.job_key, reason="upstream_expired"
            )
            return "transitioned" if transitioned else "pending"
        terminal_map = {
            "failed": VIDEO_JOB_STATUS_FAILED,
            "error": VIDEO_JOB_STATUS_FAILED,
            "cancelled": VIDEO_JOB_STATUS_CANCELLED,
            "canceled": VIDEO_JOB_STATUS_CANCELLED,
        }
        terminal_status = terminal_map.get(norm_status)
        if terminal_status is not None:
            resolved = await self._run_shielded_settlement(
                reconcile_video_job_termination(
                    job.job_key, terminal_status, completed_at_ms
                )
            )
            return "transitioned" if resolved is not None else "pending"
        return "pending"

    async def _execute_instance_poll(
        self,
        job: VideoUsageJob,
        instance: ModelInstance,
        worker: Worker,
        *,
        completion_only: bool = False,
    ) -> str:
        instance_id = job.model_instance_id
        if instance_id is not None and self._is_instance_backed_off(instance_id):
            return "skipped"

        proxy_client = self._get_proxy_client() if self._get_proxy_client else None
        no_proxy_client = (
            self._get_no_proxy_client() if self._get_no_proxy_client else None
        )
        headers = {
            router_header_key: f"{model_instance_prefix(instance)}.static",
        }
        path = f"v1/videos/{quote(job.origin_job_id, safe='._-@:+')}"
        timeout = aiohttp.ClientTimeout(total=_POLL_TIMEOUT_SECONDS)

        try:
            response, body = await request_to_worker(
                worker=worker,
                method="GET",
                path=path,
                proxy_client=proxy_client,
                no_proxy_client=no_proxy_client,
                headers=headers,
                timeout=timeout,
                raise_on_error=False,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not completion_only:
                self._record_target_polled(
                    self._instance_last_polled_at,
                    self._instance_polled_keys,
                    instance_id,
                    job.job_key,
                )
            if instance_id is not None:
                self._set_instance_backoff(instance_id, self._instance_backoff_seconds)
            logger.warning(
                "Transient/connection error polling video job_key=%s on instance=%s "
                "(backing off %.0fs): %s",
                job.job_key,
                instance_id,
                self._instance_backoff_seconds,
                exc,
            )
            return "pending"

        if not completion_only:
            self._record_target_polled(
                self._instance_last_polled_at,
                self._instance_polled_keys,
                instance_id,
                job.job_key,
            )

        status_code = response.status
        if status_code in (404, 410):
            return "gone"
        if status_code in (502, 503, 504):
            if instance_id is not None:
                self._set_instance_backoff(instance_id, self._instance_backoff_seconds)
            return "pending"
        if not (200 <= status_code < 300):
            return "pending"

        try:
            payload = json.loads(body) if body else None
        except (TypeError, ValueError):
            return "pending"
        if not isinstance(payload, dict):
            return "pending"

        return await self._apply_polled_status(
            job, payload, completion_only=completion_only
        )

    async def _poll_model_instance(
        self,
        job: VideoUsageJob,
        resolved_targets: Optional[
            Dict[int, Optional[Tuple[ModelInstance, Worker]]]
        ] = None,
        instance_semaphores: Optional[Dict[int, asyncio.Semaphore]] = None,
        *,
        completion_only: bool = False,
    ) -> str:
        """Poll a self-hosted ModelInstance for an async video job's status.

        Returns:
            ``"transitioned"`` when the job reached a terminal state and was reconciled;
            ``"gone"`` when the instance/worker or upstream task no longer exists (404/410);
            ``"skipped"`` when skipped before sending a request due to active backoff;
            ``"pending"`` when still running or temporarily unreachable.
        """
        if not job.origin_job_id or not _is_safe_origin_job_id(job.origin_job_id):
            logger.debug(
                "Skipping video job poll with unsafe origin_job_id job_key=%s",
                job.job_key,
            )
            return (
                "unsupported" if job.status == VIDEO_JOB_STATUS_DELIVERED else "pending"
            )

        instance_id = job.model_instance_id
        if instance_id is None:
            return "gone"
        if self._is_instance_backed_off(instance_id):
            return "skipped"

        target = await self._resolve_instance_target(instance_id, resolved_targets)
        if target is None:
            return "gone"
        instance, worker = target

        inst_sem = (
            instance_semaphores.get(instance_id)
            if instance_semaphores is not None
            else None
        )
        if inst_sem is not None:
            async with inst_sem:
                return await self._execute_instance_poll(
                    job, instance, worker, completion_only=completion_only
                )
        return await self._execute_instance_poll(
            job, instance, worker, completion_only=completion_only
        )

    async def _execute_provider_poll(
        self,
        job: VideoUsageJob,
        provider_id: int,
        url: str,
        headers: Dict[str, str],
        proxy_url: Optional[str],
        *,
        completion_only: bool = False,
    ) -> str:
        # Re-check after waiting on the per-provider semaphore in case a
        # sibling coroutine already tripped backoff for this provider.
        if self._is_provider_backed_off(provider_id):
            return "skipped"
        try:
            status_code, body, retry_after = await request_provider_video_status(
                url=url,
                headers=headers,
                proxy_url=proxy_url,
                timeout=_POLL_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            raise
        except (ValueError, URLSecurityError) as exc:
            # Per-job response rejection (oversized body, unsupported
            # Content-Encoding, or SSRF block) should NOT back off the whole
            # provider and delay healthy jobs on the same target.
            if not completion_only:
                self._record_target_polled(
                    self._provider_last_polled_at,
                    self._provider_polled_keys,
                    provider_id,
                    job.job_key,
                )
            logger.warning(
                "Rejected video status response for job_key=%s on provider=%s "
                "(no provider backoff): %s",
                job.job_key,
                provider_id,
                exc,
            )
            return "pending"
        except Exception as exc:
            if not completion_only:
                self._record_target_polled(
                    self._provider_last_polled_at,
                    self._provider_polled_keys,
                    provider_id,
                    job.job_key,
                )
            self._set_provider_backoff(provider_id, self._error_backoff_seconds)
            logger.warning(
                "Transient/connection error polling video job_key=%s on provider=%s "
                "(backing off %.0fs): %s",
                job.job_key,
                provider_id,
                self._error_backoff_seconds,
                exc,
            )
            return "pending"

        if not completion_only:
            self._record_target_polled(
                self._provider_last_polled_at,
                self._provider_polled_keys,
                provider_id,
                job.job_key,
            )

        return await self._handle_provider_poll_response(
            job,
            provider_id,
            status_code,
            body,
            retry_after,
            completion_only=completion_only,
        )

    async def _handle_provider_poll_response(
        self,
        job: VideoUsageJob,
        provider_id: int,
        status_code: int,
        body: bytes,
        retry_after: Optional[str],
        *,
        completion_only: bool = False,
    ) -> str:
        if status_code == 429:
            delay = _parse_retry_after_seconds(
                retry_after, self._provider_backoff_seconds
            )
            self._set_provider_backoff(provider_id, delay)
            logger.warning(
                "External provider=%s rate-limited video status polling (429); "
                "backing off for %.0fs.",
                provider_id,
                delay,
            )
            return "pending"
        if status_code in (405, 501):
            self._set_provider_backoff(
                provider_id, _UNSUPPORTED_PROVIDER_BACKOFF_SECONDS
            )
            return "unsupported"
        if status_code in (401, 403):
            self._set_provider_backoff(
                provider_id, _UNSUPPORTED_PROVIDER_BACKOFF_SECONDS
            )
            logger.warning(
                "External provider=%s rejected video status polling (%d); "
                "backing off.",
                provider_id,
                status_code,
            )
            return "pending"
        if status_code in (404, 410):
            return "gone"
        if status_code in (502, 503, 504):
            self._set_provider_backoff(provider_id, self._error_backoff_seconds)
            return "pending"
        if not (200 <= status_code < 300):
            return "pending"

        try:
            payload = json.loads(body) if body else None
        except (TypeError, ValueError):
            return "pending"
        if not isinstance(payload, dict):
            return "pending"
        return await self._apply_polled_status(
            job, payload, completion_only=completion_only
        )

    async def _poll_provider(
        self,
        job: VideoUsageJob,
        resolved_providers: Optional[Dict[int, Optional[ModelProvider]]] = None,
        provider_semaphores: Optional[Dict[int, asyncio.Semaphore]] = None,
        *,
        completion_only: bool = False,
    ) -> str:
        """Poll an OpenAI-compatible external ModelProvider for an async video job.

        Returns:
            ``"transitioned"`` when the job reached a terminal state and was reconciled;
            ``"gone"`` when the provider or upstream task no longer exists (404/410);
            ``"unsupported"`` when the provider does not support OpenAI video polling;
            ``"pending"`` when still running, backed off, or temporarily unreachable.
        """
        if not job.origin_job_id or not _is_safe_origin_job_id(job.origin_job_id):
            logger.debug(
                "Skipping provider video job poll with unsafe origin_job_id job_key=%s",
                job.job_key,
            )
            return (
                "unsupported" if job.status == VIDEO_JOB_STATUS_DELIVERED else "pending"
            )

        provider_id = job.provider_id
        if provider_id is None:
            return "unsupported"
        if self._is_provider_backed_off(provider_id):
            return "skipped"

        provider = await self._resolve_provider_target(provider_id, resolved_providers)
        if provider is None:
            return "gone"

        poll_target = build_provider_video_poll_target(provider, job.origin_job_id)
        if poll_target is None:
            return "unsupported"
        url, headers, proxy_url = poll_target

        provider_sem = (
            provider_semaphores.get(provider_id)
            if provider_semaphores is not None
            else None
        )
        if provider_sem is not None:
            async with provider_sem:
                return await self._execute_provider_poll(
                    job,
                    provider_id,
                    url,
                    headers,
                    proxy_url,
                    completion_only=completion_only,
                )
        return await self._execute_provider_poll(
            job,
            provider_id,
            url,
            headers,
            proxy_url,
            completion_only=completion_only,
        )
