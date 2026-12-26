"""Putting one engine to sleep and waking it, from the Worker that runs it.

The engine is asked through the control it was started with, see
``gpustack.worker.backends.sleep_control`` for vLLM and
``gpustack.worker.backends.sglang_sleep_control`` for SGLang. Every function here is safe to
repeat: a Server or a Worker that was restarted in the middle simply asks again.
"""

import hashlib
import hmac
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import psutil
import requests

from gpustack.monitoring.engine_metrics import parse_replica_load
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    Model,
    ModelInstance,
    get_backend,
)
from gpustack.utils.engine_sleep import (
    FIRST_ANSWER_SECONDS,
    POOL_OBSTACLE_ADAPTERS,
    POOL_OBSTACLE_POD_MEMORY,
    POOL_OBSTACLE_POD_MEMORY_UNKNOWN,
    POOL_OBSTACLE_WAKING,
    SLEEP_CONTROL_PATH,
    SLEEP_CONTROL_TOKEN_HEADER,
    has_comparable_answers,
)
from gpustack.utils.model_instance_workers import residual_claim
from gpustack.utils.pd_router_command import router_peer_url_host
from gpustack.worker import gpu_memory
from gpustack.worker.runtime_metrics_client import parse_metrics_text

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT_SECONDS = 5
_STATUS_TIMEOUT_SECONDS = 10
# How long it takes at most until `EngineSleepControl.hold` returns.
HOLD_TIMEOUT_SECONDS = _CONNECT_TIMEOUT_SECONDS + _STATUS_TIMEOUT_SECONDS
# The replica is idle when it is put to sleep, so this only covers the copy of
# its weights to host memory.
_SLEEP_TIMEOUT_SECONDS = 180
# Reading the weights of a large model from a slow disk.
WAKE_TIMEOUT_SECONDS = 900
_PROBE_TIMEOUT_SECONDS = 60
# How often an engine that is in the middle of a change is asked again.
_POLL_SECONDS = 1.0

# Host memory that sleeping engines never take.
_HOST_MEMORY_RESERVE_RATIO = 0.1
_HOST_MEMORY_RESERVE_BYTES = 4 * 1024**3
# The same for the memory a container may use. It has only the engine to serve.
_CONTAINER_MEMORY_RESERVE_RATIO = 0.1
_CONTAINER_MEMORY_RESERVE_BYTES = 2 * 1024**3
_WEIGHT_FILES = ("*.safetensors", "*.bin", "*.pt", "*.pth")

# An engine others wait for gets less time: they are served sooner by one that is
# stopped, or started anew, than by one that hangs.
GUARDED_SLEEP_TIMEOUT_SECONDS = 45
GUARDED_WAKE_TIMEOUT_SECONDS = 60
_GUARDED_PROBE_TIMEOUT_SECONDS = 20
_QUIET_TIMEOUT_SECONDS = 10
_QUIET_SAMPLES = 2
_QUIET_SAMPLE_SECONDS = 0.5
# How long an engine that finishes its requests stays held without being asked
# again. The Server asks every second or so. If it stops, because somebody wants
# the engine back or the Server is gone, no engine refuses requests for longer.
DRAIN_LEASE_SECONDS = 20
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


class PodMemoryError(EngineSleepError):
    """The Pod may not use as much memory as the engine and its weights take."""

    code = POOL_OBSTACLE_POD_MEMORY


class UnknownPodMemoryError(EngineSleepError):
    """Nothing tells how much memory the Pod may use."""

    code = POOL_OBSTACLE_POD_MEMORY_UNKNOWN


class EngineSilentError(EngineSleepError):
    """No answer came, so the engine may or may not have done it."""


def sleep_control_token(
    worker_token: Optional[str], instance_id: int, restart_count: Optional[int]
) -> Optional[str]:
    """The secret of one container.

    Derived instead of stored, so a restarted Worker knows it again. It opens
    nothing but the sleep control of that container.
    """
    if not worker_token:
        return None
    message = f"engine-sleep:{instance_id}:{restart_count or 0}"
    return hmac.new(worker_token.encode(), message.encode(), hashlib.sha256).hexdigest()


def sleep_control_files(backend: str) -> Dict[str, str]:
    """What an engine loads its sleep control from, by path in its directory."""
    backends = Path(__file__).with_name("backends")
    files = {"gpustack_sleep_control.py": (backends / "sleep_control.py").read_text()}
    if backend == BackendEnum.SGLANG:
        # A module with the metadata of an installed package is a plugin.
        module = "gpustack_sglang_sleep_control"
        files[f"{module}.py"] = (backends / "sglang_sleep_control.py").read_text()
        files[f"{module}-1.dist-info/METADATA"] = (
            f"Metadata-Version: 2.1\nName: {module}\nVersion: 1\n"
        )
        files[f"{module}-1.dist-info/entry_points.txt"] = (
            f"[sglang.srt.plugins]\n{module} = {module}:install\n"
        )
    return files


class EngineSleepControl:
    """Talks to the sleep control of one engine."""

    def __init__(self, instance: ModelInstance, token: str, guarded: bool = False):
        """
        Args:
            guarded: Others wait for the GPU of the engine, so a change it does
                not finish is given up sooner.
        """
        self._change_limits = {
            "sleep": (
                GUARDED_SLEEP_TIMEOUT_SECONDS if guarded else _SLEEP_TIMEOUT_SECONDS
            ),
            "wake": GUARDED_WAKE_TIMEOUT_SECONDS if guarded else WAKE_TIMEOUT_SECONDS,
        }
        self._served_name = instance.model_name
        host = router_peer_url_host(instance.worker_ip)
        self._base = f"http://{host}:{instance.port}"
        self._headers = {SLEEP_CONTROL_TOKEN_HEADER: token}

    def _call(self, method: str, timeout: float, **kwargs) -> Dict[str, Any]:
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.request(
                    method,
                    f"{self._base}{SLEEP_CONTROL_PATH}",
                    headers=self._headers,
                    timeout=(_CONNECT_TIMEOUT_SECONDS, timeout),
                    allow_redirects=False,
                    **kwargs,
                )
            body = response.json()
        except requests.ConnectTimeout as e:
            raise EngineSleepError("engine did not answer: ConnectTimeout") from e
        except (requests.RequestException, ValueError) as e:
            raise EngineSilentError(f"engine did not answer: {type(e).__name__}") from e
        if response.status_code != 200 or not isinstance(body, dict):
            detail = body.get("detail") if isinstance(body, dict) else None
            raise EngineSleepError(
                f"engine answered {response.status_code}: {detail or 'no detail'}"
            )
        return body

    def status(self) -> Dict[str, Any]:
        """``level`` is None while awake; ``note`` is what `sleep` was given.

        ``only_level`` is there if the engine had to choose a level at its start.
        ``host_copy`` is there while an awake engine still holds the weights in
        host memory: its next sleep takes no more of it.
        ``container_memory`` is what the container may use and uses. It is there
        if ``container_memory_checked`` is, unless the engine cannot tell or was
        started by a Worker that does not look at it.

        A change that an earlier request started is waited for, as long as that
        request would have waited: until it is over the level says nothing about
        the memory the engine holds.
        """
        started = time.monotonic()
        while True:
            status = self._call("GET", _STATUS_TIMEOUT_SECONDS)
            if status.get("broken"):
                raise EngineSleepError("an earlier change failed")
            change = status.get("in_progress")
            if change is None:
                return status
            if time.monotonic() - started >= self._change_limits[change]:
                raise EngineSleepError(f"an earlier {change} does not end")
            time.sleep(_POLL_SECONDS)

    def sleep(
        self, level: int, note: Any, timeout: float = _SLEEP_TIMEOUT_SECONDS
    ) -> Dict[str, Any]:
        return self._call(
            "POST",
            timeout + 10,
            json={
                "action": "sleep",
                "level": level,
                "note": note,
                "timeout": timeout,
            },
        )

    def wake(self, timeout: float = WAKE_TIMEOUT_SECONDS) -> Dict[str, Any]:
        return self._call(
            "POST", timeout + 10, json={"action": "wake", "timeout": timeout}
        )

    def hold(self, lease: Optional[float] = None) -> None:
        """Have the engine refuse the requests of everybody else, until `release`.

        That lasts through a sleep and the waking after it.

        Args:
            lease: Have it end by itself after so many seconds.
        """
        order = (
            {"action": "hold"} if lease is None else {"action": "hold", "lease": lease}
        )
        self._call("POST", _STATUS_TIMEOUT_SECONDS, json=order)

    def release(self) -> None:
        self._call("POST", _STATUS_TIMEOUT_SECONDS, json={"action": "release"})

    def is_quiet(self) -> Optional[bool]:
        """Whether an engine that is held has no request, None if it does not tell.

        The control counts a request from before the engine sees it until the
        engine is done with it. The engine's own metrics add those whose client
        went away while they ran.
        """
        active, in_flight = self.status().get("active"), self._in_flight()
        if active is None or in_flight is None:
            return None
        return active == 0 and in_flight == 0

    def wait_until_quiet(self) -> None:
        """Wait until an engine that is held has no request left.

        It has to say so several times in a row, see `is_quiet`.

        Raises:
            EngineSleepError: It still has one, or does not tell.
        """
        until = time.monotonic() + _QUIET_TIMEOUT_SECONDS
        quiet = 0
        while True:
            quiet = quiet + 1 if self.is_quiet() else 0
            if quiet >= _QUIET_SAMPLES:
                return
            if time.monotonic() >= until:
                raise EngineSleepError("it still has requests, or does not tell")
            time.sleep(_QUIET_SAMPLE_SECONDS)

    def _in_flight(self) -> Optional[float]:
        """Requests by the engine's metrics, None when they do not tell."""
        try:
            metrics = self._metrics()
            load = parse_replica_load(*metrics) if metrics is not None else None
        except ValueError:
            return None
        return None if load is None else load.in_flight

    def _metrics(self) -> Optional[Tuple[str, Optional[str]]]:
        """The engine's metrics and their content type, None without an answer."""
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(
                    f"{self._base}/metrics", timeout=_STATUS_TIMEOUT_SECONDS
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
        return self._ask(model, name, 1, _PROBE_TIMEOUT_SECONDS)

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
            answer = self._ask(
                model, asked, _GUARDED_PROBE_TOKENS, left, headers=self._headers
            )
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
        headers: Optional[Dict[str, str]] = None,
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
                    headers=headers,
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
                    f"{self._base}/v1/models", timeout=_STATUS_TIMEOUT_SECONDS
                )
            if response.status_code != 200:
                raise EngineSleepError(f"/v1/models answered {response.status_code}")
            served = response.json()["data"]
            names = [item["id"] for item in served if not item.get("parent")]
            adapters = [item["id"] for item in served if item.get("parent")]
            name = self._served_name if self._served_name in names else names[0]
        except (requests.RequestException, ValueError, LookupError, TypeError) as e:
            raise EngineSleepError(f"probe: {type(e).__name__}") from e
        return name, sorted(adapters)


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


def container_shortage(
    size: int, status: Dict[str, Any], in_pod: bool
) -> Optional[EngineSleepError]:
    """Why the weights of an engine do not fit into its container.

    Beyond the limit of a container the kernel kills what runs in it, however
    much memory the host has left.

    Args:
        size: Host memory the weights take.
        status: What the sleep control of the engine says.
        in_pod: Whether the container belongs to a Pod. A cluster may limit the
            memory of a Pod without GPUStack having asked for that, so a limit
            that is not known is one that may be too low.

    Returns:
        None if they fit, or if nothing limits the container.
    """
    if not status.get("container_memory_checked"):
        return (
            UnknownPodMemoryError("the memory limit of its Pod is not known")
            if in_pod
            else None
        )
    memory = status["container_memory"]
    limit = memory["limit"]
    if limit is None:
        return None
    reserve = max(
        limit * _CONTAINER_MEMORY_RESERVE_RATIO, _CONTAINER_MEMORY_RESERVE_BYTES
    )
    # A copy it kept is part of what it uses.
    needed = 0 if status.get("host_copy") else size
    if limit - memory["used"] - needed >= reserve:
        return None
    return PodMemoryError(
        "the memory limit of its Pod is too low: "
        f"{limit} bytes, {memory['used']} in use, {needed} more needed"
    )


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
