"""Sustained mixed load and correctness canaries for the engine soak scenario.

The driver keeps a bounded number of worker threads in flight, each drawing
requests from a seeded request mix until stopped, and writes one JSON line
per request. The number in flight follows a load profile — constant for the
legacy sustained shape, stepped, bursty or an overload/recovery cycle for
the others — and the driver can be quiesced: admission stops and the
in-flight requests drain, so a measurement can run in a quiet window. The
canary replays prompts whose answers are fixed, so a replica that starts
answering wrongly is caught even while every request still returns HTTP 200.
"""

import json
import logging
import math
import random
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Deque, Dict, List, Optional, Tuple

import httpx

from e2e.utils.config import (
    SoakAnomalyConfig,
    SoakDiversityConfig,
    SoakLoadConfig,
    parse_duration,
)
from e2e.utils.route_errors import matches_cap_reject, parse_error_body

logger = logging.getLogger(__name__)

CHAT_PATH = "/v1/chat/completions"

# Request classes: name, weight, (min input tokens, max input tokens),
# (min output tokens, max output tokens). Short chat dominates; long
# prompts make the engine prefill large steps and long outputs fill its
# KV cache.
REQUEST_CLASSES: Tuple[Tuple[str, int, Tuple[int, int], Tuple[int, int]], ...] = (
    ("short", 55, (32, 256), (64, 256)),
    ("medium", 25, (1024, 2048), (128, 512)),
    ("long", 10, (6144, 8192), (64, 256)),
    ("long_output", 10, (32, 128), (1024, 2048)),
)
REQUEST_CLASSES_BY_NAME = {spec[0]: spec for spec in REQUEST_CLASSES}

# Errors that mean the service is not answering rather than answering
# badly; a worker that hits several in a row pauses briefly so an outage
# does not turn into a tight loop of failing requests.
BACKOFF_ERRORS = frozenset({"http_5xx", "timeout", "transport_error"})
BACKOFF_AFTER = 5

# Sampling parameter families drawn per request when diversity.sampling is
# "mixed": name, weight, parameters merged into the request body. The
# "current" family is what every request used before diversity existed;
# its weight keeps the majority of a mixed run comparable to a fixed one.
SAMPLING_FAMILIES: Tuple[Tuple[str, int, Dict], ...] = (
    ("current", 60, {"temperature": 0.7, "top_p": 0.9}),
    ("greedy", 10, {"temperature": 0.0}),
    ("wide", 10, {"temperature": 1.0, "top_p": 0.95}),
    ("penalized", 10, {"temperature": 0.7, "presence_penalty": 0.5}),
    ("top_k", 10, {"temperature": 0.7, "top_p": 0.9, "top_k": 50}),
)

# Anomaly classes whose contract is a 4xx answer. The overlong-context
# class may instead be answered 200 with finish_reason length — the engine
# truncating instead of refusing — which is recorded as an observation
# (overlong_truncated), not a pass or a failure.
ANOMALY_CLASSES_4XX = (
    "empty_input",
    "overlong_context",
    "bad_param_negative",
    "bad_param_type",
)
ANOMALY_READ_TIMEOUT = 0.15

# Outcomes that are the request doing its job rather than the service
# failing; the backoff counter and the server-error window skip them.
# capped_429 is the route's LB plugin shedding load at a concurrency cap
# the run knows about (see rejection_error_class) — the answer the
# contract owes under overload, not a service failure.
EXPECTED_OUTCOMES = (
    "ok",
    "aborted",
    "expected_4xx",
    "expected_timeout",
    "overlong_truncated",
    "capped_429",
)

# Prompts whose answer is fixed: kind, prompt, expected answer. The answer
# is compared after normalize_answer().
CANARY_PROMPTS: Tuple[Tuple[str, str, str], ...] = (
    (
        "copy",
        'Repeat the text between the quotes exactly, with nothing else: '
        '"falcon 4177 quartz"',
        "falcon 4177 quartz",
    ),
    (
        "copy",
        'Repeat the text between the quotes exactly, with nothing else: '
        '"velvet harbor 9028"',
        "velvet harbor 9028",
    ),
    (
        "copy",
        'Repeat the text between the quotes exactly, with nothing else: '
        '"orbit maple 5561"',
        "orbit maple 5561",
    ),
    (
        "copy",
        'Repeat the text between the quotes exactly, with nothing else: '
        '"copper meadow 7309"',
        "copper meadow 7309",
    ),
    ("arithmetic", "What is 17 + 26? Reply with only the number.", "43"),
    ("arithmetic", "What is 9 * 7? Reply with only the number.", "63"),
    ("arithmetic", "What is 144 - 89? Reply with only the number.", "55"),
    ("arithmetic", "What is 84 / 4? Reply with only the number.", "21"),
)
# The prompt every replica is asked directly on its own port.
PROBE_PROMPT, PROBE_EXPECTED = CANARY_PROMPTS[2][1], CANARY_PROMPTS[2][2]

# Narrative English runs about 1.3 tokens per word with Qwen tokenizers,
# and a generated sentence has nine words.
TOKENS_PER_WORD = 1.3
WORDS_PER_SENTENCE = 9

_SUBJECTS = (
    "engineer harbor museum observatory village library garden laboratory "
    "bridge archive farm academy theater lighthouse market factory clinic "
    "station cathedral winery"
).split()
_OBJECTS = (
    "notes readings letters maps invoices photographs samples drawings "
    "ledgers records sketches reports"
).split()
_VERBS = (
    "records reviews compares archives copies measures indexes summarizes "
    "files restores"
).split()
_ADJECTIVES = (
    "old plain early later annual local draft final detailed brief rough bound"
).split()
_ADVERBS = ("carefully", "twice", "daily", "again", "promptly", "in full", "at once")

SHORT_PROMPTS = (
    "Explain in two sentences why the sky is blue.",
    "Give three tips for writing clear technical documentation.",
    "What is the difference between a process and a thread? Answer briefly.",
    "Suggest a name for a small coffee shop and say why it fits.",
    "Summarize the water cycle in three sentences.",
    "List four things to check before deploying a service.",
    "Write a two-sentence story about a lighthouse keeper.",
    "Explain what a hash table is to a beginner, in three sentences.",
)

# Open-ended questions are answered in a few dozen tokens however large
# max_tokens is; these keep the model generating until the limit.
LONG_OUTPUT_PROMPTS = (
    "Write the integers from 1 to 900 in ascending order, one per line, "
    "with no other text.",
    "Repeat the line 'The quick brown fox jumps over the lazy dog.' exactly "
    "300 times, each on its own line, with no other text.",
    "Write the integers from 1000 down to 100 in descending order, one per "
    "line, with no other text.",
    "List 400 different three-digit numbers, one per line, with no other text.",
)

# The last integer in an answer to an arithmetic prompt is the answer
# itself; models state the sum ("17 + 26 = 43") or reason before it.
_LAST_INTEGER = re.compile(r"-?\d+(?![\s\S]*\d)")


def answer_matches(kind: str, actual: str, expected: str) -> bool:
    """Whether a canary answer is right for a prompt of ``kind``.

    A copied string must come back as that string; an arithmetic answer is
    right when the last number in the reply is the expected one.
    """
    normalized = normalize_answer(actual)
    if kind == "arithmetic":
        match = _LAST_INTEGER.search(normalized.replace(",", ""))
        return match is not None and match.group(0) == expected
    return normalized == expected


def normalize_answer(text: str) -> str:
    """Reduce an answer to the form the canary compares.

    Models wrap a copied string in quotes or end a number with a period;
    neither is a wrong answer, so surrounding quotes, backticks and a
    trailing period are dropped and the rest is case-folded.
    """
    return text.strip().strip("\"'`").rstrip(".! ").strip().lower()


def build_prompt(rng: random.Random, tokens: int, kind: str) -> str:
    """Build a user prompt of roughly ``tokens`` tokens for a request class."""
    if kind == "short":
        return rng.choice(SHORT_PROMPTS)
    if kind == "long_output":
        return rng.choice(LONG_OUTPUT_PROMPTS)
    sentences = []
    for _ in range(max(1, round(tokens / TOKENS_PER_WORD / WORDS_PER_SENTENCE))):
        sentences.append(
            f"The {rng.choice(_ADJECTIVES)} {rng.choice(_SUBJECTS)} "
            f"{rng.choice(_VERBS)} the {rng.choice(_ADJECTIVES)} "
            f"{rng.choice(_OBJECTS)} {rng.choice(_ADVERBS)}."
        )
    return (
        "Read the notes below and answer in one sentence: what do the "
        "notes describe?\n\n" + " ".join(sentences)
    )


@dataclass
class RequestRecord:
    """Outcome of one load request, in the shape it is written to disk."""

    started_at: float
    worker: int
    kind: str
    stream: bool
    aborted: bool
    expected_client_error: bool
    status: int = 0
    error: str = ""
    error_detail: str = ""
    ttft_ms: Optional[float] = None
    latency_ms: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    chunks: int = 0
    content_chars: int = 0
    # Anomaly class the request was drawn to perform ("" = a regular one)
    anomaly: str = ""
    # Turns completed by a multi-turn session request; 0 otherwise
    turns: int = 0
    # Choices returned by a batched n>1 request; 0 otherwise
    choices: int = 0


@dataclass
class RequestPlan:
    """What one request slot was drawn to do.

    Drawn from the worker's seeded RNG before any HTTP happens, so the
    shape of the mix is testable without a server. With every diversity
    and anomaly knob at its default, no extra RNG values are consumed and
    the sequence matches the legacy mix exactly.
    """

    kind: str
    anomaly: str = ""
    invalid: bool = False
    stream: bool = False
    aborted: bool = False
    sampling: Optional[Dict] = None
    turns: int = 0
    batch_n: int = 0


def draw_request_plan(
    rng: random.Random,
    stream_ratio: float,
    abort_ratio: float,
    invalid_ratio: float,
    diversity: Optional[SoakDiversityConfig],
    anomalies: Optional[SoakAnomalyConfig],
    context_tokens: int,
) -> RequestPlan:
    """Draw one request from the mix, in a fixed order of decisions.

    The order — anomaly class, multi-turn session, batched n, then the
    regular kind/invalid/stream/abort — is part of the mix; changing it
    reshuffles every worker's sequence. A disabled feature consumes no
    RNG values, so a config with every knob at its default draws exactly
    the legacy sequence.
    """
    enabled_anomalies = []
    if anomalies is not None:
        for name in ANOMALY_CLASSES_4XX + ("client_short_timeout",):
            ratio = getattr(anomalies, name)
            if name == "overlong_context" and not context_tokens:
                # No window to overshoot, so the class cannot run.
                continue
            if ratio > 0:
                enabled_anomalies.append((name, ratio))
    if enabled_anomalies:
        # One uniform roll partitioned by the ratios: each class gets
        # exactly its share of all requests, whatever its position.
        roll = rng.random()
        cumulative = 0.0
        for name, ratio in enabled_anomalies:
            cumulative += ratio
            if roll < cumulative:
                return RequestPlan(kind="short", anomaly=name)
    if diversity is not None and diversity.multi_turn_ratio > 0:
        if rng.random() < diversity.multi_turn_ratio:
            return RequestPlan(kind="short", turns=rng.randint(2, 4))
    if diversity is not None and diversity.batch_n_ratio > 0:
        if rng.random() < diversity.batch_n_ratio:
            return RequestPlan(kind="short", batch_n=rng.choice((2, 4)))
    kind = rng.choices(
        [spec[0] for spec in REQUEST_CLASSES],
        weights=[spec[1] for spec in REQUEST_CLASSES],
    )[0]
    invalid = rng.random() < invalid_ratio
    stream = not invalid and rng.random() < stream_ratio
    sampling = None
    if diversity is not None and diversity.sampling == "mixed":
        sampling = dict(
            rng.choices(
                [spec[2] for spec in SAMPLING_FAMILIES],
                weights=[spec[1] for spec in SAMPLING_FAMILIES],
            )[0]
        )
    return RequestPlan(
        kind=kind,
        invalid=invalid,
        stream=stream,
        aborted=stream and rng.random() < abort_ratio,
        sampling=sampling,
    )


def request_outcome(
    error: str, anomaly: str, expected_client_error: bool, finish_reason: str = ""
) -> str:
    """Classify one request: an expected outcome or the failure class.

    Args:
        error: The record's error string ("" when the request succeeded).
        anomaly: The anomaly class the request performed, if any.
        expected_client_error: True for a request made invalid on purpose.
        finish_reason: The engine's stop reason, read only to tell an
            overlong prompt answered by truncation from a real answer.

    Returns:
        One of ``EXPECTED_OUTCOMES`` or the failure class.
    """
    if anomaly == "overlong_context" and not error and finish_reason == "length":
        return "overlong_truncated"
    if not error or error == "aborted":
        return error or "ok"
    if anomaly in ANOMALY_CLASSES_4XX and error == "http_4xx":
        return "expected_4xx"
    if anomaly == "client_short_timeout" and error == "timeout":
        return "expected_timeout"
    if error == "http_4xx" and expected_client_error:
        return "expected_4xx"
    return error


def rejection_error_class(status: int, body_text: str, route_cap) -> str:
    """The error class of a non-2xx answer from the gateway.

    A 429 counts as the documented cap rejection — and therefore as an
    expected outcome — only when the run attached to a route whose
    ``max_running_requests`` cap it knows and the body matches the
    contract exactly; any other 429 stays an unexpected failure, the
    same semantics the route LB tests assert with.
    """
    if status < 400:
        return ""
    if status >= 500:
        return "http_5xx"
    if (
        status == 429
        and route_cap is not None
        and matches_cap_reject(parse_error_body(body_text))
    ):
        return "capped_429"
    return "http_4xx"


@dataclass
class CanaryRecord:
    """One canary prompt sent through the gateway and how it was answered."""

    started_at: float
    prompt_index: int
    kind: str
    expected: str
    actual: str
    ok: bool
    status: int = 0
    error: str = ""
    latency_ms: float = 0.0


class JsonlWriter:
    """Append JSON lines to one file from several threads."""

    def __init__(self, path):
        self._lock = threading.Lock()
        self._file = open(path, "a", encoding="utf-8")

    def write(self, record) -> None:
        data = record if isinstance(record, dict) else asdict(record)
        line = json.dumps(data, default=str)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            self._file.close()


def make_http_client(base_url: str, api_key: str, read_timeout: float) -> httpx.Client:
    """HTTP client for inference traffic through the gateway.

    trust_env=False keeps proxies from the environment out of the path, the
    same way GPUStackClient does, so the load always reaches the configured
    server directly.
    """
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=httpx.Timeout(connect=10.0, read=read_timeout, write=60.0, pool=10.0),
        trust_env=False,
    )


@dataclass(frozen=True)
class Segment:
    """One stretch of a load curve, in seconds from the start of the load.

    The offsets drive the admission ceiling the driver samples; the wall
    clock records in ``segments.jsonl`` are what the report slices request
    outcomes by, so the segments describe the intended curve, not the
    achieved one.
    """

    kind: str  # baseline|step|burst|overload|recovery|custom|drain
    start: float
    end: float
    concurrency: int


class LoadProfile:
    """The concurrency curve of a run: elapsed seconds -> admission ceiling.

    ``sustained`` keeps ``concurrency`` requests in flight for the whole
    run, which is the legacy behavior; the other shapes move the ceiling
    over time. Pure and seedless on purpose: the curve must be identical
    wherever it is evaluated, and comparability across curves is judged by
    ``mix_version``, not attempted per request.
    """

    def __init__(self, name: str, segments: List[Segment]):
        if not segments:
            raise ValueError(f"{name} profile has no segments")
        self.name = name
        self.segments = tuple(segments)
        self.max_concurrency = max(segment.concurrency for segment in self.segments)

    def target_concurrency(self, elapsed_s: float) -> int:
        for segment in self.segments:
            if segment.start <= elapsed_s < segment.end:
                return segment.concurrency
        # Past the last segment the ceiling holds; a quiesce freeze that
        # outlives the run must not starve the workers.
        return self.segments[-1].concurrency

    def segment_index_at(self, elapsed_s: float) -> int:
        for index, segment in enumerate(self.segments):
            if segment.start <= elapsed_s < segment.end:
                return index
        return len(self.segments) - 1

    @classmethod
    def from_config(
        cls, load: SoakLoadConfig, concurrency: int, duration_s: float
    ) -> "LoadProfile":
        """Build the configured curve for a run of ``duration_s`` seconds."""
        name = load.profile
        if name == "sustained":
            return cls(name, [Segment("baseline", 0.0, duration_s, concurrency)])
        if name == "step":
            floor = min(concurrency, max(1, math.ceil(concurrency * load.step_floor)))
            stairs = max(2, load.ramp_steps)
            span = duration_s / stairs
            segments = [
                Segment(
                    "step",
                    index * span,
                    (index + 1) * span,
                    floor + round((concurrency - floor) * index / (stairs - 1)),
                )
                for index in range(stairs)
            ]
            return cls(name, segments)
        if name == "burst":
            every = parse_duration(load.burst_every)
            burst = parse_duration(load.burst_duration)
            if burst >= every:
                raise ValueError(
                    "burst profile needs burst_duration shorter than burst_every"
                )
            peak = max(1, round(concurrency * load.burst_multiplier))
            segments = []
            start = 0.0
            while start < duration_s:
                quiet_until = min(start + every - burst, duration_s)
                segments.append(Segment("baseline", start, quiet_until, concurrency))
                if quiet_until >= duration_s:
                    break
                end = min(quiet_until + burst, duration_s)
                segments.append(Segment("burst", quiet_until, end, peak))
                start = end
            return cls(name, segments)
        if name == "overload_recovery":
            peak = max(1, round(concurrency * load.overload_multiplier))
            return cls(
                name,
                [
                    Segment("baseline", 0.0, duration_s * 0.25, concurrency),
                    Segment("overload", duration_s * 0.25, duration_s * 0.75, peak),
                    Segment("recovery", duration_s * 0.75, duration_s, concurrency),
                ],
            )
        if name == "custom":
            segments = []
            start = 0.0
            for step in load.steps:
                length = parse_duration(step["duration"])
                end = min(start + length, duration_s)
                if end > start:
                    segments.append(
                        Segment(
                            step.get("kind", "custom"),
                            start,
                            end,
                            int(step["concurrency"]),
                        )
                    )
                start = end
                if start >= duration_s:
                    break
            if not segments:
                raise ValueError("custom profile needs at least one step")
            if start < duration_s:
                # The steps ended early; the last ceiling holds for the rest.
                last = segments[-1]
                segments.append(Segment(last.kind, start, duration_s, last.concurrency))
            return cls(name, segments)
        raise ValueError(f"Unknown load profile: {name!r}")


class LoadDriver:
    """Keep a bounded number of mixed requests in flight until stopped.

    The worker pool is built once, to the profile's peak; admission (and
    the in-flight count) happen under one condition, so a quiesce can stop
    new requests and observe exactly the ones already past the gate. A
    ticker samples the profile to move the admission ceiling and write the
    segment records; its clock freezes while quiesced, so segment
    boundaries stay aligned to actual load time.

    Args:
        base_url: GPUStack server URL (the gateway)
        api_key: API key the load authenticates with
        model: Model name every request asks for
        concurrency: Ceiling of the curve; the legacy constant for a
            sustained profile
        stream_ratio: Fraction of requests sent as SSE streams
        abort_ratio: Fraction of streaming requests the client aborts after
            the first content chunk
        invalid_ratio: Fraction of requests made invalid on purpose
        seed: Seed of the request mix; each worker derives its own stream
        writer: Receiver of the per-request records
        read_timeout: Seconds a single read of a response may take
        profile: Load curve; defaults to sustained at ``concurrency``
        segments_writer: Receiver of the segment records; without it no
            segments are written
        route_cap: ``max_running_requests`` of the route the load goes
            through, when it has one; a 429 answering the documented cap
            rejection is then classified ``capped_429`` instead of an
            unexpected failure
    """

    TICK_INTERVAL = 0.5

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        concurrency: int,
        stream_ratio: float,
        abort_ratio: float,
        invalid_ratio: float,
        seed: int,
        writer: JsonlWriter,
        read_timeout: float = 300.0,
        profile: Optional[LoadProfile] = None,
        segments_writer: Optional[JsonlWriter] = None,
        diversity: Optional[SoakDiversityConfig] = None,
        anomalies: Optional[SoakAnomalyConfig] = None,
        context_tokens: int = 0,
        route_cap: Optional[int] = None,
    ):
        self.base_url = base_url
        self.model = model
        self.concurrency = concurrency
        self.stream_ratio = stream_ratio
        self.abort_ratio = abort_ratio
        self.invalid_ratio = invalid_ratio
        self.seed = seed
        self._api_key = api_key
        self._writer = writer
        self._read_timeout = read_timeout
        self._profile = profile or LoadProfile(
            "sustained", [Segment("baseline", 0.0, math.inf, concurrency)]
        )
        self._segments_writer = segments_writer
        self._diversity = diversity
        self._anomalies = anomalies
        self._context_tokens = context_tokens
        self._route_cap = route_cap
        self._short_client: Optional[httpx.Client] = None
        self._short_client_lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self._ticker_thread: Optional[threading.Thread] = None
        self._gate = threading.Condition()
        self._paused = False
        self._target = self._profile.target_concurrency(0.0)
        self._elapsed = 0.0
        self._inflight = 0
        self._open_index: Optional[int] = None
        self._open_segment: Optional[Dict] = None
        self._lock = threading.Lock()
        self._counts: Dict[str, int] = {}
        self._server_error_times: Deque[float] = deque()

    def start(self) -> None:
        """Start the worker pool and the profile ticker."""
        with self._gate:
            self._elapsed = 0.0
            self._target = self._profile.target_concurrency(0.0)
            self._open_profile_segment()
        for index in range(self._profile.max_concurrency):
            thread = threading.Thread(
                target=self._worker,
                args=(index,),
                name=f"soak-load-{index}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)
        self._ticker_thread = threading.Thread(
            target=self._ticker, name="soak-load-ticker", daemon=True
        )
        self._ticker_thread.start()

    def stop(self, timeout: float = 330.0) -> None:
        """Stop issuing requests and wait for the ones in flight to finish.

        Works while quiesced: paused workers wake and leave. The writer is
        not closed here; a thread that outlives ``timeout`` may still write.
        """
        with self._gate:
            self._stop.set()
            self._gate.notify_all()
        if self._ticker_thread is not None:
            self._ticker_thread.join(timeout=5.0)
        deadline = time.monotonic() + timeout
        for thread in self._threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        # Workers share the anomaly client; close it once here, after the
        # joins, so no straggler request flies on a client another worker
        # already closed. A thread that outlives ``timeout`` recreates the
        # client behind the lock instead of crashing on a closed one.
        self._close_short_client()
        with self._gate:
            self._close_segment()

    def quiesce(self, timeout: float) -> dict:
        """Stop admitting new requests and wait for the in-flight ones.

        Returns:
            ``{"drained", "inflight_at_stop", "drain_seconds"}``;
            ``drained`` is False when the wait ran out, and the caller
            decides whether that is a finding or a lost measurement window.
        """
        with self._gate:
            if self._paused:
                raise RuntimeError("load driver is already quiesced")
            self._paused = True
            inflight_at_stop = self._inflight
            self._gate.notify_all()
            started = time.monotonic()
            deadline = started + timeout
            while self._inflight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._gate.wait(timeout=remaining)
            drained = self._inflight == 0
            drain_seconds = round(time.monotonic() - started, 1)
            self._close_segment()
            self._open_segment_record("drain", 0)
        return {
            "drained": drained,
            "inflight_at_stop": inflight_at_stop,
            "drain_seconds": drain_seconds,
        }

    def resume(self) -> None:
        """Admit again after a quiesce; only valid on a drained quiesce."""
        with self._gate:
            if not self._paused:
                raise RuntimeError("load driver is not quiesced")
            self._paused = False
            self._gate.notify_all()
            self._close_segment()
            self._open_profile_segment()

    def snapshot(self) -> dict:
        """Totals so far, keyed by outcome."""
        with self._lock:
            return dict(self._counts)

    def recent_server_errors(self, seconds: float) -> int:
        """5xx responses and transport failures in the last ``seconds``."""
        cutoff = time.monotonic() - seconds
        with self._lock:
            while self._server_error_times and self._server_error_times[0] < cutoff:
                self._server_error_times.popleft()
            return len(self._server_error_times)

    def inflight(self) -> int:
        """Requests past the admission gate and not yet answered."""
        with self._gate:
            return self._inflight

    def _ticker(self) -> None:
        last = time.monotonic()
        while not self._stop.is_set():
            with self._gate:
                self._gate.wait(timeout=self.TICK_INTERVAL)
                if self._stop.is_set():
                    return
                now = time.monotonic()
                if not self._paused:
                    self._elapsed += now - last
                    self._target = self._profile.target_concurrency(self._elapsed)
                    self._advance_segment()
                last = now
                self._gate.notify_all()

    def _open_profile_segment(self) -> None:
        """Open (or reopen after a drain) the profile segment for the clock."""
        index = self._profile.segment_index_at(self._elapsed)
        segment = self._profile.segments[index]
        self._open_index = index
        self._open_segment_record(segment.kind, segment.concurrency)

    def _advance_segment(self) -> None:
        index = self._profile.segment_index_at(self._elapsed)
        if index != self._open_index:
            self._close_segment()
            segment = self._profile.segments[index]
            self._open_index = index
            self._open_segment_record(segment.kind, segment.concurrency)

    def _open_segment_record(self, kind: str, concurrency: int) -> None:
        self._open_segment = {
            "kind": kind,
            "concurrency": concurrency,
            "started_at": time.time(),
        }

    def _close_segment(self) -> None:
        if self._open_segment is not None and self._segments_writer is not None:
            record = dict(self._open_segment, ended_at=time.time())
            self._segments_writer.write(record)
        self._open_segment = None
        self._open_index = None

    def _worker(self, index: int) -> None:
        rng = random.Random(self.seed * 1009 + index)
        client = make_http_client(self.base_url, self._api_key, self._read_timeout)
        consecutive = 0
        try:
            while True:
                with self._gate:
                    while not self._stop.is_set() and (
                        self._paused or index >= self._target
                    ):
                        self._gate.wait(timeout=5.0)
                    if self._stop.is_set():
                        return
                    self._inflight += 1
                try:
                    record = self._send(client, rng, index)
                finally:
                    with self._gate:
                        self._inflight -= 1
                        self._gate.notify_all()
                outcome = self._record(record)
                # Only a real service failure slows the worker down; an
                # injected timeout that timed out as drawn is load doing
                # its job.
                if outcome not in EXPECTED_OUTCOMES and record.error in BACKOFF_ERRORS:
                    consecutive += 1
                else:
                    consecutive = 0
                if consecutive >= BACKOFF_AFTER:
                    time.sleep(min(2.0, 0.2 * consecutive))
        finally:
            client.close()

    def _send(
        self, client: httpx.Client, rng: random.Random, worker: int
    ) -> RequestRecord:
        plan = draw_request_plan(
            rng,
            self.stream_ratio,
            self.abort_ratio,
            self.invalid_ratio,
            self._diversity,
            self._anomalies,
            self._context_tokens,
        )
        if plan.anomaly:
            return self._send_anomaly(client, rng, worker, plan)
        if plan.turns:
            return self._send_session(client, rng, worker, plan)
        if plan.batch_n:
            return self._send_batch(client, rng, worker, plan)
        return self._send_regular(client, rng, worker, plan)

    def _send_regular(
        self, client: httpx.Client, rng: random.Random, worker: int, plan: RequestPlan
    ) -> RequestRecord:
        _, _, (in_lo, in_hi), (out_lo, out_hi) = REQUEST_CLASSES_BY_NAME[plan.kind]
        record = RequestRecord(
            started_at=time.time(),
            worker=worker,
            kind=plan.kind,
            stream=plan.stream,
            aborted=plan.aborted,
            expected_client_error=plan.invalid,
        )
        body = self._body(
            build_prompt(rng, rng.randint(in_lo, in_hi), plan.kind),
            0 if plan.invalid else rng.randint(out_lo, out_hi),
            plan.stream,
            sampling=plan.sampling,
        )
        self._guarded(
            record,
            self._send_stream if plan.stream else self._send_once,
            client,
            body,
            record,
        )
        record.latency_ms = round((time.time() - record.started_at) * 1000, 1)
        return record

    def _send_anomaly(
        self, client: httpx.Client, rng: random.Random, worker: int, plan: RequestPlan
    ) -> RequestRecord:
        """One request drawn to be abnormal, judged by its class contract."""
        record = RequestRecord(
            started_at=time.time(),
            worker=worker,
            kind=plan.kind,
            stream=False,
            aborted=False,
            expected_client_error=False,
            anomaly=plan.anomaly,
        )
        body = self._body(
            build_prompt(rng, rng.randint(32, 256), "short"),
            rng.randint(64, 256),
            False,
        )
        if plan.anomaly == "empty_input":
            body["messages"] = [{"role": "user", "content": ""}]
        elif plan.anomaly == "overlong_context":
            # build_prompt takes a token target but generates words; the
            # real token count depends on the tokenizer. Aiming the word
            # count at the window (1.4 / TOKENS_PER_WORD > 1) guarantees
            # the prompt overshoots it under any tokenizer ratio >= 1,
            # which a 1.1x token target does not (measured on vLLM 0.34:
            # ~14.7k real tokens for an 18k target).
            body["messages"] = [
                {
                    "role": "user",
                    "content": build_prompt(
                        rng, round(self._context_tokens * 1.4), "long"
                    ),
                }
            ]
        elif plan.anomaly == "bad_param_negative":
            body["max_tokens"] = -5
        elif plan.anomaly == "bad_param_type":
            body["max_tokens"] = "many"
        target = client
        if plan.anomaly == "client_short_timeout":
            target = self._short_timeout_client() or client
        self._guarded(record, self._send_once, target, body, record)
        record.latency_ms = round((time.time() - record.started_at) * 1000, 1)
        return record

    def _send_session(
        self, client: httpx.Client, rng: random.Random, worker: int, plan: RequestPlan
    ) -> RequestRecord:
        """A bounded multi-turn conversation, one HTTP round per turn.

        The history lives only inside this session; when it ends the cache
        goes with it, so no state crosses request slots.
        """
        record = RequestRecord(
            started_at=time.time(),
            worker=worker,
            kind=plan.kind,
            stream=False,
            aborted=False,
            expected_client_error=False,
        )
        history: List[Dict] = []
        for turn in range(plan.turns):
            prompt = build_prompt(rng, rng.randint(32, 256), "short")
            body = self._body(
                prompt,
                rng.randint(64, 256),
                False,
                sampling=plan.sampling,
                messages=history + [{"role": "user", "content": prompt}],
            )
            piece = RequestRecord(
                started_at=record.started_at,
                worker=worker,
                kind=plan.kind,
                stream=False,
                aborted=False,
                expected_client_error=False,
            )
            content = self._guarded(piece, self._send_once, client, body, piece)
            record.turns = turn + 1
            record.status = piece.status
            for field in (
                "prompt_tokens",
                "completion_tokens",
                "content_chars",
            ):
                value = getattr(piece, field) or 0
                setattr(record, field, (getattr(record, field) or 0) + value)
            if piece.error:
                record.error = piece.error
                record.error_detail = piece.error_detail
                break
            record.finish_reason = piece.finish_reason
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": content})
        record.latency_ms = round((time.time() - record.started_at) * 1000, 1)
        return record

    def _send_batch(
        self, client: httpx.Client, rng: random.Random, worker: int, plan: RequestPlan
    ) -> RequestRecord:
        """A non-streaming request for n completions; all must answer."""
        record = RequestRecord(
            started_at=time.time(),
            worker=worker,
            kind=plan.kind,
            stream=False,
            aborted=False,
            expected_client_error=False,
        )
        body = self._body(
            build_prompt(rng, rng.randint(32, 256), "short"),
            rng.randint(64, 256),
            False,
            sampling=plan.sampling,
            n=plan.batch_n,
        )
        self._guarded(record, self._send_once, client, body, record)
        record.latency_ms = round((time.time() - record.started_at) * 1000, 1)
        return record

    def _guarded(self, record: RequestRecord, send, *args) -> str:
        """Run one exchange, translating transport failures into the
        record's error fields; returns the answered content text."""
        try:
            return send(*args)
        except httpx.TimeoutException as e:
            record.error = "timeout"
            record.error_detail = type(e).__name__
        except httpx.HTTPError as e:
            record.error = "transport_error"
            record.error_detail = f"{type(e).__name__}: {e}"[:300]
        return ""

    def _error_class(self, response, body_text: str = "") -> str:
        """Error class of a non-2xx answer, cap-reject aware (see
        ``rejection_error_class``)."""
        return rejection_error_class(
            response.status_code, body_text or response.text, self._route_cap
        )

    def _short_timeout_client(self) -> Optional[httpx.Client]:
        """The shared short-timeout client, or None past ``stop()``.

        A straggler worker that draws the anomaly after ``stop()`` must
        not recreate the client: nothing is left to close it, and the
        leaked connection pool would outlive the driver. Such a worker
        falls back to its own per-worker client — the run is over, so
        the anomaly degrading to a normal request is immaterial.
        """
        with self._short_client_lock:
            if self._short_client is None:
                if self._stop.is_set():
                    return None
                self._short_client = make_http_client(
                    self.base_url, self._api_key, ANOMALY_READ_TIMEOUT
                )
            return self._short_client

    def _close_short_client(self) -> None:
        with self._short_client_lock:
            if self._short_client is not None:
                self._short_client.close()
                self._short_client = None

    def _body(
        self,
        prompt: str,
        max_tokens: int,
        stream: bool,
        sampling: Optional[Dict] = None,
        messages: Optional[List[Dict]] = None,
        n: int = 0,
    ) -> dict:
        body = {
            "model": self.model,
            "messages": messages or [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.9,
            # Qwen3 emits its reasoning inside the answer unless the chat
            # template is told not to, which would spend the token budget
            # on thinking instead of on the answer.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if sampling:
            body.update(sampling)
        if n:
            body["n"] = n
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        return body

    def _send_once(
        self, client: httpx.Client, body: dict, record: RequestRecord
    ) -> str:
        response = client.post(CHAT_PATH, json=body)
        record.status = response.status_code
        if response.status_code >= 400:
            record.error = self._error_class(response)
            record.error_detail = response.text[:300]
            return ""
        data = response.json()
        choices = data.get("choices") or [{}]
        contents = [
            (choice.get("message") or {}).get("content") or "" for choice in choices
        ]
        usage = data.get("usage") or {}
        record.finish_reason = choices[0].get("finish_reason")
        record.prompt_tokens = usage.get("prompt_tokens")
        record.completion_tokens = usage.get("completion_tokens")
        record.content_chars = sum(len(content) for content in contents)
        if body.get("n"):
            # A batched request is only ok when every choice answered.
            record.choices = len(choices)
            if any(not content.strip() for content in contents):
                record.error = "empty_response"
            return ""
        content = contents[0]
        if not content.strip():
            record.error = "empty_response"
        return content

    def _send_stream(
        self, client: httpx.Client, body: dict, record: RequestRecord
    ) -> None:
        done = False
        first_chunk_at = None
        content = []
        stream_error = ""
        with client.stream("POST", CHAT_PATH, json=body) as response:
            record.status = response.status_code
            if response.status_code >= 400:
                body_text = response.read().decode(errors="replace")
                record.error = self._error_class(response, body_text)
                record.error_detail = body_text[:300]
                return
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: ") :].strip()
                if payload == "[DONE]":
                    done = True
                    break
                if first_chunk_at is None:
                    first_chunk_at = time.time()
                record.chunks += 1
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    stream_error = payload[:300]
                    break
                stream_error = self._process_stream_chunk(chunk, record, content)
                if stream_error:
                    break
                # Leaving the response block closes the connection, which
                # is the client abort this request was drawn to perform.
                if record.aborted and content:
                    break
        if first_chunk_at is not None:
            record.ttft_ms = round((first_chunk_at - record.started_at) * 1000, 1)
        record.content_chars = sum(len(part) for part in content)
        self._classify_stream_outcome(record, done, stream_error, bool(content))

    @staticmethod
    def _classify_stream_outcome(
        record: RequestRecord, done: bool, stream_error: str, has_content: bool
    ) -> None:
        if stream_error:
            record.error = "stream_error"
            record.error_detail = stream_error
        elif record.aborted:
            record.error = "aborted"
        elif not done:
            record.error = (
                "stream_broken" if not record.finish_reason else "stream_no_done"
            )
        elif not record.finish_reason:
            record.error = "stream_no_finish"
        elif not has_content and not record.completion_tokens:
            record.error = "empty_response"

    @staticmethod
    def _process_stream_chunk(chunk: dict, record: RequestRecord, content: list) -> str:
        """Fold one SSE chunk into the record; return any error detail."""
        if chunk.get("error"):
            return json.dumps(chunk["error"], ensure_ascii=False)[:300]
        usage = chunk.get("usage")
        if usage:
            record.prompt_tokens = usage.get("prompt_tokens")
            record.completion_tokens = usage.get("completion_tokens")
        for choice in chunk.get("choices") or []:
            text = (choice.get("delta") or {}).get("content") or ""
            if text:
                content.append(text)
            if choice.get("finish_reason"):
                record.finish_reason = choice["finish_reason"]
        return ""

    def _record(self, record: RequestRecord) -> str:
        """Count one request's outcome and write it; returns the outcome.

        Expected outcomes (an injected request answered by its contract,
        a drawn abort) are counted apart and stay out of the server-error
        window, so they neither slow the worker nor trip the observer.
        """
        outcome = request_outcome(
            record.error,
            record.anomaly,
            record.expected_client_error,
            record.finish_reason or "",
        )
        with self._lock:
            self._counts[outcome] = self._counts.get(outcome, 0) + 1
            if outcome not in EXPECTED_OUTCOMES and record.error in BACKOFF_ERRORS:
                self._server_error_times.append(time.monotonic())
        self._writer.write(record)
        return outcome


class CanaryRunner(threading.Thread):
    """Replay the fixed-answer prompts through the gateway at a fixed interval.

    The rounds a run completes before its warmup ends form the baseline the
    report reads from the records: a prompt the model gets right throughout
    the baseline is a stable prompt, and a later miss on it is a
    correctness finding. A prompt the model already misses in the baseline
    says something about the model rather than the serving path.

    The runner has its own pause gate (a measurement window quiets every
    active request source, not just the load driver): paused, it holds
    between prompts and lets the one in flight finish, so a benchmark runs
    against a replica with no canary traffic of ours on it.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        interval: float,
        writer: JsonlWriter,
        route_cap: Optional[int] = None,
    ):
        super().__init__(name="soak-canary", daemon=True)
        self.base_url = base_url
        self.model = model
        self.interval = interval
        self._api_key = api_key
        self._writer = writer
        self._route_cap = route_cap
        self._stop_event = threading.Event()
        self._gate = threading.Condition()
        self._paused = False
        self._inflight = 0

    def stop(self) -> None:
        """Stop after the round in progress."""
        self._stop_event.set()
        with self._gate:
            self._gate.notify_all()

    def pause(self, timeout: float = 180.0) -> dict:
        """Stop starting prompts and wait for the one in flight.

        Returns:
            ``{"drained", "inflight_at_stop"}``; ``drained`` is False when
            the wait ran out, and the caller decides whether that is a
            lost measurement window or a finding.
        """
        with self._gate:
            if self._paused:
                raise RuntimeError("canary is already paused")
            self._paused = True
            inflight_at_stop = self._inflight
            self._gate.notify_all()
            deadline = time.monotonic() + timeout
            while self._inflight > 0 and not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._gate.wait(timeout=remaining)
            return {
                "drained": self._inflight == 0,
                "inflight_at_stop": inflight_at_stop,
            }

    def resume(self) -> None:
        """Send prompts again after a pause."""
        with self._gate:
            if not self._paused:
                raise RuntimeError("canary is not paused")
            self._paused = False
            self._gate.notify_all()

    def run(self) -> None:
        client = make_http_client(self.base_url, self._api_key, 120.0)
        try:
            while not self._stop_event.is_set():
                self._round(client)
                self._stop_event.wait(self.interval)
        finally:
            client.close()

    def _round(self, client: httpx.Client) -> None:
        for index, (kind, prompt, expected) in enumerate(CANARY_PROMPTS):
            with self._gate:
                while self._paused and not self._stop_event.is_set():
                    self._gate.wait(timeout=5.0)
                if self._stop_event.is_set():
                    return
                self._inflight += 1
            try:
                self._writer.write(self._send(client, index, kind, prompt, expected))
            finally:
                with self._gate:
                    self._inflight -= 1
                    self._gate.notify_all()

    def _send(
        self, client: httpx.Client, index: int, kind: str, prompt: str, expected: str
    ) -> CanaryRecord:
        record = CanaryRecord(
            started_at=time.time(),
            prompt_index=index,
            kind=kind,
            expected=expected,
            actual="",
            ok=False,
        )
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 48,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            response = client.post(CHAT_PATH, json=body)
            record.status = response.status_code
            if response.status_code >= 400:
                record.error = rejection_error_class(
                    response.status_code, response.text, self._route_cap
                )
            else:
                choice = (response.json().get("choices") or [{}])[0]
                record.actual = (choice.get("message") or {}).get("content") or ""
                record.ok = answer_matches(kind, record.actual, expected)
        except httpx.HTTPError as e:
            record.error = type(e).__name__
        record.latency_ms = round((time.time() - record.started_at) * 1000, 1)
        return record
