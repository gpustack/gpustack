"""Putting one engine to sleep and waking it, from the Worker that runs it.

The Worker uses the native vLLM and SGLang HTTP APIs. It records changes next
to its own data so a retried lifecycle call can distinguish a completed
operation from one interrupted during a memory transfer.
"""

import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

import psutil
import requests
from pydantic import BaseModel
from gpustack_runtime.deployer import WorkloadStatus

from gpustack.monitoring.engine_metrics import parse_replica_load
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    Model,
    ModelInstance,
    get_backend,
    get_engine_version,
)
from gpustack.utils.atomic_file import write_text_atomically
from gpustack.utils.command import find_bool_parameter, find_last_parameter
from gpustack.utils.engine_sleep import (
    FIRST_ANSWER_SECONDS,
    POOL_OBSTACLE_ADAPTERS,
    POOL_OBSTACLE_WAKING,
    SGLANG_ADMIN_API_KEY_ENV,
    SGLANG_KEEP_WEIGHTS,
    answers_slowly_at_first,
    has_comparable_answers,
    sglang_requires_sleep_admin_key,
    sglang_sleep_keys,
    vllm_reuses_sleep_backup,
    vllm_supports_sleep_l2,
)
from gpustack.utils.engine_endpoints import local_engine_host
from gpustack.utils.model_instance_workers import residual_claim
from gpustack.utils.pd_router_command import router_peer_url_host
from gpustack.worker import gpu_memory
from gpustack.worker.runtime_metrics_client import parse_metrics_text

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT_SECONDS = 5
_STATUS_TIMEOUT_SECONDS = 10
# The replica is idle when it is put to sleep, so this only covers the copy of
# its weights to host memory.
_SLEEP_TIMEOUT_SECONDS = 180
# Reading the weights of a large model from a slow disk.
WAKE_TIMEOUT_SECONDS = 900
_PROBE_TIMEOUT_SECONDS = 60
# Host memory reserved for other work.
_HOST_MEMORY_RESERVE_RATIO = 0.1
_HOST_MEMORY_RESERVE_BYTES = 4 * 1024**3
_WEIGHT_FILES = ("*.safetensors", "*.bin", "*.pt", "*.pth")

# An engine others wait for gets less time: they are served sooner by one that is
# stopped, or started anew, than by one that hangs.
GUARDED_SLEEP_TIMEOUT_SECONDS = 45
GUARDED_WAKE_TIMEOUT_SECONDS = 60
_GUARDED_PROBE_TIMEOUT_SECONDS = 20
_QUIET_TIMEOUT_SECONDS = 10
_QUIET_SAMPLES = 2
_QUIET_SAMPLE_SECONDS = 0.5
# More than one, so that the answer also takes reading the KV cache.
_GUARDED_PROBE_TOKENS = 8

# How vLLM counts requests that are over, and those that came to their end.
_FINISHED_REQUESTS = "vllm:request_success_total"
_ANSWERED = ("stop", "length")

_PROBE_PROMPT = "The capital of France is"
# The same engine answers the same question with nearly the same numbers. Lost
# weights change them beyond recognition.
_MAX_LOGPROB_SHIFT = 0.5
_MIN_COSINE = 0.99
# An adapter answers unlike the model alone if its numbers are further from those
# than an engine is from itself.
_MIN_ADAPTER_SHIFT = 0.05
_MAX_ADAPTER_COSINE = 0.9999
# Where the answer of the model without an adapter is kept. No adapter has it.
_BASE = ""
_SGLANG_ADMIN_PATHS = frozenset(
    {
        "/flush_cache",
        "/release_memory_occupation",
        "/resume_memory_occupation",
        "/update_weights_from_disk",
    }
)


class EngineSleepError(Exception):
    """The engine did not do what it was asked to."""

    code: Optional[str] = None
    """Set where users are to know why the engines of the deployment stop, see
    ``gpustack.utils.engine_sleep``."""


class UnprovenAdaptersError(EngineSleepError):
    """Nothing would tell if the engine lost one of its adapters."""

    code = POOL_OBSTACLE_ADAPTERS


class ChangedAnswersError(EngineSleepError):
    """The engine woke, but answers the same question in another way."""

    code = POOL_OBSTACLE_WAKING


class _SleepRecord(BaseModel):
    """Worker-owned checkpoint for one workload generation."""

    workload: str
    generation: int
    level: Optional[Literal[1, 2]] = None
    answer: Any = None
    changing: bool = False
    execution: Optional[str] = None
    backup_bytes: int = 0


def sleep_record_path(data_dir: str, instance_id: int) -> Path:
    return Path(data_dir) / "engine-sleep" / f"{instance_id}.json"


def _default_container(workload: Optional[WorkloadStatus]) -> Optional[Any]:
    token = next(
        (
            operation.token
            for operation in getattr(workload, "executable", ()) or ()
            if operation.name == "default"
        ),
        None,
    )
    if token is None:
        return None
    return next(
        (
            container
            for container in getattr(workload, "_d_containers", ()) or ()
            if container.id == token
        ),
        None,
    )


def _sglang_sleep_env(
    workload: Optional[WorkloadStatus], configured: Optional[Dict[str, str]]
) -> Optional[Dict[str, str]]:
    """Read the admin key from the same environment used at engine launch."""
    pod = getattr(workload, "_k_pod", None)
    if pod is not None:
        for container in pod.spec.containers:
            if container.name == "default":
                return {
                    entry.name: entry.value
                    for entry in container.env or ()
                    if entry.name == SGLANG_ADMIN_API_KEY_ENV
                    and entry.value is not None
                }
    container = _default_container(workload)
    if container is not None:
        variables = (container.attrs.get("Config") or {}).get("Env")
        if variables is not None:
            key_prefix = f"{SGLANG_ADMIN_API_KEY_ENV}="
            return dict(
                value.split("=", 1)
                for value in variables
                if value.startswith(key_prefix)
            )
    return configured


def _running_execution(workload: Optional[WorkloadStatus]) -> Optional[str]:
    """Identify the engine process that owns any recorded CPU backup."""
    pod = getattr(workload, "_k_pod", None)
    if pod is not None:
        return next(
            (
                status.container_id
                for status in pod.status.container_statuses or ()
                if status.name == "default"
            ),
            None,
        )
    container = _default_container(workload)
    if container is not None:
        started = container.attrs.get("State", {}).get("StartedAt")
        if started:
            # Docker can start a new process in the same container.
            return f"{container.id}@{started}"
    return None


class EngineSleepControl:
    """Call one engine's native HTTP APIs on the network that owns it."""

    def __init__(
        self,
        instance: ModelInstance,
        model: Model,
        checkpoint: Path,
        *,
        workload: Optional[WorkloadStatus] = None,
    ):
        self._instance = instance
        self._checkpoint = checkpoint
        self._version = get_engine_version(model)
        self._sglang_reload_path: Optional[str] = None
        self._backend = get_backend(model)
        if self._backend not in (BackendEnum.VLLM, BackendEnum.SGLANG):
            raise EngineSleepError('the engine has no supported native Sleep API')
        self._execution = (
            _running_execution(workload)
            if self._backend == BackendEnum.VLLM
            and vllm_reuses_sleep_backup(self._version, instance.gpu_type)
            else None
        )
        host = router_peer_url_host(local_engine_host(instance))
        self._base = f"http://{host}:{instance.port}"
        parameters = self._backend_parameters = model.backend_parameters or []
        served_name_flags = ["served-model-name", "served_model_name"]
        self._served_name = (
            find_last_parameter(parameters, served_name_flags)
            or find_last_parameter(
                instance.injected_backend_parameters or [],
                served_name_flags,
                tokenized=True,
            )
            or instance.model_name
        )
        self._sglang_admin_key = None
        if self._backend == BackendEnum.SGLANG:
            key, self._sglang_admin_key = sglang_sleep_keys(
                parameters, _sglang_sleep_env(workload, model.env), self._version
            )
        else:
            key = find_last_parameter(parameters, ["api-key"]) or (model.env or {}).get(
                "VLLM_API_KEY"
            )
        self._api_headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._sleep_headers = (
            {"Authorization": f"Bearer {self._sglang_admin_key}"}
            if self._sglang_admin_key
            else self._api_headers
        )

    def _require_sleep_credentials(self) -> None:
        if (
            self._backend == BackendEnum.SGLANG
            and sglang_requires_sleep_admin_key(self._version)
            and not self._sglang_admin_key
        ):
            raise EngineSleepError("SGLang Sleep requires an administrator key")

    def l2_obstacle(self) -> Optional[str]:
        """Why the live engine cannot restore weights discarded by level 2."""
        if self._backend == BackendEnum.VLLM:
            if not vllm_supports_sleep_l2(self._version, self._instance.gpu_type):
                return "the vLLM version cannot reload discarded weights on this accelerator"
        else:
            if self._sglang_reload_path is None:
                self._sglang_reload_path = self._sglang_model_path(
                    _STATUS_TIMEOUT_SECONDS
                )
            if self._sglang_reload_path != self._served_name:
                return (
                    "reloading SGLang weights would change the configured serving name"
                )
        return None

    def _request(
        self,
        method: str,
        path: str,
        timeout: float,
        *,
        allow_validation_error: bool = False,
        **kwargs,
    ) -> requests.Response:
        if timeout <= 0:
            raise EngineSleepError(f"{path}: sleep operation timed out")
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.request(
                    method,
                    f"{self._base}{path}",
                    headers=(
                        self._sleep_headers
                        if self._backend == BackendEnum.SGLANG
                        and path in _SGLANG_ADMIN_PATHS
                        else self._api_headers
                    ),
                    timeout=(min(_CONNECT_TIMEOUT_SECONDS, timeout), timeout),
                    allow_redirects=False,
                    **kwargs,
                )
        except requests.RequestException as e:
            raise EngineSleepError(f"{path}: {type(e).__name__}") from e
        if not (200 <= response.status_code < 300) and not (
            allow_validation_error and response.status_code == 422
        ):
            raise EngineSleepError(f"{path} answered HTTP {response.status_code}")
        return response

    @staticmethod
    def _json(response: requests.Response, path: str) -> Any:
        try:
            return response.json()
        except ValueError as e:
            raise EngineSleepError(f"{path} returned invalid JSON") from e

    def _is_vllm_sleeping(self, timeout: float = _STATUS_TIMEOUT_SECONDS) -> bool:
        path = "/is_sleeping"
        answer = self._json(self._request("GET", path, timeout), path)
        if not isinstance(answer, dict) or not isinstance(
            answer.get("is_sleeping"), bool
        ):
            raise EngineSleepError(f"{path} returned no sleep state")
        return answer["is_sleeping"]

    def _record(self) -> Optional[_SleepRecord]:
        try:
            record = _SleepRecord.model_validate_json(
                self._checkpoint.read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            raise EngineSleepError("cannot read the Worker's Sleep checkpoint") from e
        if record.workload != self._instance.name or record.generation != (
            self._instance.restart_count or 0
        ):
            return None
        if record.changing:
            raise EngineSleepError(
                "an earlier Sleep operation ended without confirmation"
            )
        return record

    def _save(
        self,
        level: Optional[int],
        answer: Any,
        *,
        changing: bool = False,
        backup_bytes: int = 0,
    ) -> None:
        record = _SleepRecord(
            workload=self._instance.name,
            generation=self._instance.restart_count or 0,
            level=level,
            answer=answer,
            changing=changing,
            execution=self._execution,
            backup_bytes=backup_bytes,
        )
        try:
            write_text_atomically(self._checkpoint, record.model_dump_json())
        except OSError as e:
            raise EngineSleepError("cannot write the Worker's Sleep checkpoint") from e

    def status(self) -> Dict[str, Any]:
        record = self._record()
        row = self._instance.sleep_status
        known_level = int(row.current_level[-1]) if row and row.current_level else None
        level = record.level if record is not None else known_level
        only_level = None
        if self._backend == BackendEnum.VLLM:
            sleeping = self._is_vllm_sleeping()
            if sleeping != (level is not None):
                raise EngineSleepError(
                    "vLLM sleep state differs from the recorded level"
                )
        elif self._backend == BackendEnum.SGLANG:
            keeps_weights = find_bool_parameter(
                [
                    *(self._instance.injected_backend_parameters or []),
                    *self._backend_parameters,
                ],
                SGLANG_KEEP_WEIGHTS.removeprefix('--'),
                last_wins=True,
            )
            only_level = 1 if keeps_weights else 2
        return {
            "level": level,
            "only_level": only_level,
            "note": record.answer if record is not None else None,
            "backup_bytes": self._retained_backup(record),
        }

    def _retained_backup(self, record: Optional[_SleepRecord]) -> int:
        if (
            self._execution
            and record is not None
            and record.execution == self._execution
        ):
            return record.backup_bytes
        return 0

    def sleep(
        self,
        level: int,
        answer: Any,
        timeout: float = _SLEEP_TIMEOUT_SECONDS,
        *,
        weight_bytes: int = 0,
    ) -> None:
        self._require_sleep_credentials()
        if level == 2 and (obstacle := self.l2_obstacle()):
            raise EngineSleepError(obstacle)
        self._save(level, answer, changing=True)
        until = time.monotonic() + timeout
        if self._backend == BackendEnum.VLLM:
            self._vllm_sleep(level, until)
        else:
            self._sglang_flush(until)
            self._request(
                "POST", "/release_memory_occupation", until - time.monotonic(), json={}
            )
        self._save(level, answer, backup_bytes=weight_bytes if level == 1 else 0)

    def _vllm_sleep(self, level: int, until: float) -> None:
        path = "/sleep"
        response = self._request(
            "POST",
            path,
            until - time.monotonic(),
            params={"level": level, "mode": "wait"},
            allow_validation_error=True,
        )
        if response.status_code == 422:
            # Retry only if request validation rejected the mode before dispatch.
            error = self._json(response, path)
            details = error.get("detail", []) if isinstance(error, dict) else []
            if (
                not isinstance(details, list)
                or not details
                or not all(
                    isinstance(item, dict) and item.get("loc") == ["query", "mode"]
                    for item in details
                )
            ):
                raise EngineSleepError(f"{path} answered HTTP 422")
            self._request(
                "POST", path, until - time.monotonic(), params={"level": level}
            )
        if not self._is_vllm_sleeping(until - time.monotonic()):
            raise EngineSleepError("vLLM did not enter Sleep")

    def wake(
        self, level: int, answer: Any, timeout: float = WAKE_TIMEOUT_SECONDS
    ) -> None:
        self._require_sleep_credentials()
        backup_bytes = self._retained_backup(self._record()) if level == 1 else 0
        self._save(level, answer, changing=True)
        until = time.monotonic() + timeout
        if self._backend == BackendEnum.VLLM:
            self._vllm_wake(level, until)
        else:
            self._sglang_wake(level, until)
        self._save(None, answer, backup_bytes=backup_bytes)

    def _vllm_wake(self, level: int, until: float) -> None:
        def post(path: str, **kwargs) -> requests.Response:
            return self._request("POST", path, until - time.monotonic(), **kwargs)

        if level == 1:
            post("/wake_up")
        else:
            post("/wake_up", params={"tags": "weights"})
            post("/collective_rpc", json={"method": "reload_weights"})
            post("/wake_up", params={"tags": "kv_cache"})
            path = "/reset_prefix_cache"
            for _ in range(3):
                response = post(path)
                reset = self._json(response, path) if response.content else None
                if reset is not False and not (
                    isinstance(reset, dict) and reset.get("success") is False
                ):
                    break
                time.sleep(0.1)
            else:
                raise EngineSleepError(f"{path}: cache is still in use")
        if self._is_vllm_sleeping(until - time.monotonic()):
            raise EngineSleepError("vLLM is still sleeping after waking")

    def _sglang_flush(self, until: float) -> None:
        timeout = until - time.monotonic()
        # The endpoint can wait for idle, so leave time for its response.
        self._request(
            "POST",
            "/flush_cache",
            timeout,
            params={"timeout": min(10, max(0, timeout - 1))},
        )

    def _sglang_model_path(self, timeout: float) -> str:
        path = "/model_info"
        model = self._json(self._request("GET", path, timeout), path)
        model_path = model.get("model_path") if isinstance(model, dict) else None
        if not isinstance(model_path, str) or not model_path:
            raise EngineSleepError(f"{path} returned no model path")
        return model_path

    def _sglang_wake(self, level: int, until: float) -> None:
        def resume(*tags: str) -> None:
            self._request(
                "POST",
                "/resume_memory_occupation",
                until - time.monotonic(),
                json={"tags": list(tags)},
            )

        if level == 2:
            self._served()
        resume("weights", "cuda_graph")
        if level == 2:
            model_path = self._sglang_model_path(until - time.monotonic())
            if model_path != self._served_name:
                raise EngineSleepError(
                    "reloading SGLang weights would change the configured serving name"
                )
            path = "/update_weights_from_disk"
            response = self._request(
                "POST",
                path,
                until - time.monotonic(),
                json={"model_path": model_path, "flush_cache": False},
            )
            result = self._json(response, path)
            if not isinstance(result, dict) or result.get("success") is not True:
                raise EngineSleepError(f"{path}: weights could not be reloaded")
        resume("kv_cache")
        self._sglang_flush(until)
        if level == 2:
            self._served()

    def is_quiet(self) -> bool:
        """Whether the engine metrics show that no request is running or queued."""
        try:
            metrics = self._metrics()
            load = parse_replica_load(*metrics) if metrics is not None else None
        except ValueError:
            return False
        return load is not None and load.in_flight == 0

    def wait_until_quiet(self) -> None:
        """Recheck engine load after withdrawal and before releasing memory."""
        until = time.monotonic() + _QUIET_TIMEOUT_SECONDS
        quiet = 0
        while True:
            quiet = quiet + 1 if self.is_quiet() else 0
            if quiet >= _QUIET_SAMPLES:
                return
            if time.monotonic() >= until:
                raise EngineSleepError("it still has requests, or does not tell")
            time.sleep(_QUIET_SAMPLE_SECONDS)

    def _metrics(self) -> Optional[Tuple[str, Optional[str]]]:
        """The engine's metrics and their content type, None without an answer."""
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(
                    f"{self._base}/metrics",
                    headers=self._api_headers,
                    timeout=_STATUS_TIMEOUT_SECONDS,
                    allow_redirects=False,
                )
        except requests.RequestException:
            return None
        if response.status_code != 200:
            return None
        return response.text, response.headers.get("Content-Type")

    def has_answered(self) -> bool:
        """Whether a vLLM engine is known to have answered a request to its end.

        One whose client went away says nothing: the engine may have been building
        its graphs all that time.
        """
        metrics = self._metrics()
        if metrics is None:
            return False
        return any(
            sample.value > 0
            for family in parse_metrics_text(*metrics)
            for sample in family.samples
            if sample.name == _FINISHED_REQUESTS
            and sample.labels.get("finished_reason") in _ANSWERED
        )

    def probe(self, model: Model) -> Optional[List[Any]]:
        """Have the engine answer something short.

        Returns:
            Something to compare with a later answer, None when this kind of
            model has nothing comparable.

        Raises:
            EngineSleepError: It is expected to answer and did not.
        """
        name, _ = self._served()
        seconds = _PROBE_TIMEOUT_SECONDS
        if answers_slowly_at_first(self._instance.gpu_type) and not self.has_answered():
            seconds += FIRST_ANSWER_SECONDS
        return self._ask(model, name, 1, seconds)

    def probe_guarded(
        self, model: Model, is_first: bool = False
    ) -> Optional[Dict[str, List[Any]]]:
        """Have an engine that is held answer something longer, and soon.

        Each adapter it serves is asked as well, because it can lose one and
        still answer well as the model alone.

        Args:
            is_first: The engine has not answered anything yet, and takes much longer
                for that than for any answer after it.

        Returns:
            The answers, see ``adapters_answer_like_base`` and ``same_answers``.
            None when this kind of model has nothing comparable.

        Raises:
            EngineSleepError: It is expected to answer and did not.
        """
        until = time.monotonic() + _GUARDED_PROBE_TIMEOUT_SECONDS
        if is_first:
            until += FIRST_ANSWER_SECONDS
        name, adapters = self._served()
        answers = {}
        for key, asked in [(_BASE, name), *((a, a) for a in adapters)]:
            left = until - time.monotonic()
            if left <= 0:
                raise EngineSleepError("probe: not all adapters answered in time")
            if key != _BASE and get_backend(model) == BackendEnum.SGLANG:
                # It would take the name alone for one of the model.
                asked = f"{name}:{asked}"
            answer = self._ask(model, asked, _GUARDED_PROBE_TOKENS, left)
            if answer is None:
                return None
            answers[key] = answer
        return answers

    def _ask(
        self,
        model: Model,
        name: str,
        tokens: int,
        timeout: float,
    ) -> Optional[List[Any]]:
        question = _question(model, name, tokens)
        if question is None:
            return None
        path, payload, read = question
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.post(
                    f"{self._base}{path}",
                    json=payload,
                    headers=self._api_headers,
                    allow_redirects=False,
                    timeout=timeout,
                )
            if response.status_code != 200:
                raise EngineSleepError(f"{path} answered {response.status_code}")
            return read(response.json())
        except (requests.RequestException, ValueError, LookupError, TypeError) as e:
            raise EngineSleepError(f"probe: {type(e).__name__}") from e

    def _served(self) -> Tuple[str, List[str]]:
        """The name the engine answers to, which parameters may have changed, and
        those of its adapters."""
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(
                    f"{self._base}/v1/models",
                    headers=self._api_headers,
                    timeout=_STATUS_TIMEOUT_SECONDS,
                    allow_redirects=False,
                )
            if response.status_code != 200:
                raise EngineSleepError(f"/v1/models answered {response.status_code}")
            served = response.json()["data"]
            names = [item["id"] for item in served if not item.get("parent")]
            adapters = [item["id"] for item in served if item.get("parent")]
            if self._served_name not in names:
                raise EngineSleepError("the engine does not serve its configured name")
        except (requests.RequestException, ValueError, LookupError, TypeError) as e:
            raise EngineSleepError(f"probe: {type(e).__name__}") from e
        return self._served_name, sorted(adapters)


def _question(model: Model, name: str, tokens: int = 1):
    categories = set(model.categories or [])
    if CategoryEnum.EMBEDDING in categories:
        return (
            "/v1/embeddings",
            {"model": name, "input": _PROBE_PROMPT},
            lambda body: [float(v) for v in body["data"][0]["embedding"]],
        )
    if CategoryEnum.RERANKER in categories:
        return (
            "/v1/rerank",
            {
                "model": name,
                "query": _PROBE_PROMPT,
                "documents": ["Paris", "A recipe for bread"],
            },
            _scores,
        )
    if not has_comparable_answers(model):
        return None

    def first_tokens(body):
        """Each token, followed by how likely it was."""
        logprobs = body["choices"][0]["logprobs"]
        pairs = list(zip(logprobs["tokens"], logprobs["token_logprobs"]))[:tokens]
        if not pairs:
            raise ValueError("no token")
        return [part for token, value in pairs for part in (token, float(value))]

    return (
        "/v1/completions",
        {
            "model": name,
            "prompt": _PROBE_PROMPT,
            "max_tokens": tokens,
            "temperature": 0,
            "logprobs": 1,
        },
        first_tokens,
    )


def _scores(body) -> List[float]:
    # SGLang answers with the bare list, and its own name for the score.
    results = body if isinstance(body, list) else body["results"]
    return [
        float(item["relevance_score"] if "relevance_score" in item else item["score"])
        for item in sorted(results, key=lambda item: item["index"])
    ]


def same_answer(before: Optional[List[Any]], after: Optional[List[Any]]) -> bool:
    """Whether two answers to the same question come from the same weights."""
    if before is None:
        return True
    if not before or after is None or len(before) != len(after):
        # Nothing that was compared proves nothing.
        return False
    if isinstance(before[0], str):
        return before[::2] == after[::2] and all(
            abs(a - b) <= _MAX_LOGPROB_SHIFT for a, b in zip(before[1::2], after[1::2])
        )
    cosine = _cosine(before, after)
    return cosine is not None and cosine >= _MIN_COSINE


def adapters_answer_like_base(answers: Dict[str, List[Any]]) -> List[str]:
    """The adapters whose answers do not tell whether they are applied."""
    base = answers.get(_BASE)
    return [
        name
        for name, answer in answers.items()
        if name != _BASE and not _differs(base, answer)
    ]


def _differs(base: Optional[List[Any]], answer: List[Any]) -> bool:
    if not base or len(base) != len(answer):
        return False
    if isinstance(base[0], str):
        return base[::2] != answer[::2] or any(
            abs(a - b) > _MIN_ADAPTER_SHIFT for a, b in zip(base[1::2], answer[1::2])
        )
    cosine = _cosine(base, answer)
    return cosine is not None and cosine < _MAX_ADAPTER_COSINE


def same_answers(before: Any, after: Optional[Dict[str, List[Any]]]) -> bool:
    """Whether an engine still has its model and every adapter.

    Args:
        before: What ``probe_guarded`` returned before the engine slept.
        after: What it returned now.
    """
    if not isinstance(before, dict) or not after or before.keys() != after.keys():
        return False
    return all(
        same_answer(answer, after[name]) for name, answer in before.items()
    ) and not adapters_answer_like_base(after)


def _cosine(a: List[float], b: List[float]) -> Optional[float]:
    lengths = math.hypot(*a) * math.hypot(*b)
    if not lengths or not math.isfinite(lengths):
        return None
    return sum(x * y for x, y in zip(a, b)) / lengths


def weights_size(instance: ModelInstance) -> int:
    """Host memory the weights need, by the size of their files.

    Falls back to all GPU memory the replica claims, which is more than that.
    """
    size = 0
    if instance.resolved_path:
        path = Path(instance.resolved_path)
        try:
            for pattern in _WEIGHT_FILES:
                # One format is loaded where a repository holds several.
                size = size or sum(f.stat().st_size for f in path.rglob(pattern))
        except OSError as e:
            logger.debug("Cannot size the weights of %s: %s", instance.name, e)
    claim = instance.computed_resource_claim
    return size or sum((claim.vram or {}).values() if claim else ())


def has_host_memory_for(size: int) -> bool:
    """Whether an engine may take that much more host memory.

    What is free is measured, so whatever any other engine holds is not, whether
    it sleeps or is awake.
    """
    memory = psutil.virtual_memory()
    reserve = max(memory.total * _HOST_MEMORY_RESERVE_RATIO, _HOST_MEMORY_RESERVE_BYTES)
    return size > 0 and memory.available - size >= reserve


def gpu_memory_used(gpu_indexes: Optional[List[int]]) -> Optional[int]:
    """Bytes in use on the given GPUs, by anyone but their drivers.

    What a driver keeps for itself is taken off once per GPU, so it is put down to
    none of the engines that sleep there. Whether an engine has room to wake is not
    told from this.
    """
    try:
        devices = gpu_memory.detect_gpu_memory()
        found = [devices[index] for index in gpu_indexes or []]
        if not found or any(device.used is None for device in found):
            return None
        return sum(max(0, device.used - device.least_driver) for device in found)
    except Exception as e:
        logger.debug("Cannot read GPU memory: %s", e)
        return None


def runs_on_ascend(instance: ModelInstance) -> bool:
    return instance.gpu_type == "cann"


def shared_residual_vram(
    instance: ModelInstance,
    before: Optional[int],
    after: Optional[int],
    others: Iterable[ModelInstance],
) -> Optional[int]:
    """What an engine still holds that sleeps for the others of its pool.

    Args:
        before: Bytes in use on its GPU while it was awake, None if unknown.
        after: Bytes in use there now.
        others: The other replicas on that GPU.

    Where all of them sleep as well, everything beyond what they hold is put
    down to it. That includes what engines take on top of their claims.
    """
    held = [residual_claim(other) for other in others]
    if after is None:
        return None
    if None in held:
        return residual_vram(instance, before, after, alone=False)
    rest = after - sum(held)
    if rest <= 0 and runs_on_ascend(instance):
        # The others hold less than was measured of them. No engine there sleeps
        # without holding anything.
        return after // (len(held) + 1)
    return max(0, rest)


def residual_vram(
    instance: ModelInstance, before: Optional[int], after: Optional[int], alone: bool
) -> Optional[int]:
    """GPU memory the sleeping engine still holds.

    It is inferred from what the engine claimed and what it gave back. Other
    programs than this worker's engines may use the same GPUs, so what is in
    use there only bounds it, and only where no other engine of this worker
    runs.
    """
    if after is None:
        return None
    inferred = None
    claim = instance.computed_resource_claim
    if before is not None and claim is not None and claim.vram:
        inferred = max(0, sum(claim.vram.values()) - max(0, before - after))
    if alone:
        return after if inferred is None else min(after, inferred)
    return inferred
