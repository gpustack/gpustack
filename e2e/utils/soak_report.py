"""Analysis of an engine soak run: per-hour statistics and the verdict.

Everything here works on the records the scenario wrote to disk, so the
analysis of a finished run can be rerun, and is unit-tested, without a
server.
"""

import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from e2e.utils.coverage import COUNTERS, GAUGES
from e2e.utils.load import EXPECTED_OUTCOMES, request_outcome

HOUR = 3600

# With no crash over T replica-hours, the crash rate per replica-hour is
# below ln(20)/T at 95 percent confidence (the zero-event bound of a Poisson
# rate). A bound is also given per this many replica-hours, which is one
# replica for one default-length night.
NIGHT_HOURS = 10

# Segment kinds of a load profile, as the driver records them in
# segments.jsonl. ``drain`` marks a quiesced measurement window, not load.
DRAIN = "drain"
OVERLOAD = "overload"
RECOVERY = "recovery"
BASELINE = "baseline"

# recovery_clean: the recovery p99 may rise this far over the pre-overload
# baseline, and both sides need this many successful samples before a p99
# is judged at all — below it the criterion is INCONCLUSIVE, never a quiet
# PASS.
RECOVERY_P99_MULTIPLE = 2.0
RECOVERY_MIN_SAMPLES = 30

# Anomaly conformance: the share of a class's injected requests that has to
# be answered by the class contract, and the drawn count below which no
# rate is reported (a ratio of three requests says nothing).
ANOMALY_CONFORMANCE_TARGET = 0.99
ANOMALY_MIN_SAMPLES = 20

# Outcome sets that mean "the service answered an injected request the way
# its class contract says". vLLM answers an empty prompt with 200 where
# other engines refuse it with 4xx, so both count for empty_input; a
# broken parameter must be refused; an overlong prompt is refused or, when
# the engine truncates instead, recorded as that observation. A request
# the route shed at its cap never reached the engine, so it says nothing
# about any class contract — measured on a capped overload run, most
# injected requests answer capped_429. A short-timeout request the server
# answered inside the window was served, not broken.
ANOMALY_CONTRACTS = {
    "empty_input": ("ok", "expected_4xx", "capped_429"),
    "overlong_context": ("expected_4xx", "overlong_truncated", "capped_429"),
    "bad_param_negative": ("expected_4xx", "capped_429"),
    "bad_param_type": ("expected_4xx", "capped_429"),
    "client_short_timeout": ("expected_timeout", "ok", "capped_429"),
}

# Engine counters the prefix-cache coverage is read from; vLLM names them
# gpu_prefix_cache_hits / gpu_prefix_cache_queries on its exporter page.
PREFIX_HITS = "gpu_prefix_cache_hits"
PREFIX_QUERIES = "gpu_prefix_cache_queries"


def load_jsonl(path) -> List[dict]:
    """Read the JSON lines a run wrote; a file that was never written is an
    empty run."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# A 4xx on a request that was made invalid on purpose is the answer the
# service owes; on any other request it counts against the service.
UNEXPECTED_4XX = "unexpected_4xx"

# Soft thresholds. They compare the run against itself (an hour against
# the other hours, the end against the beginning), so they need no
# per-model calibration.
DRIFT_RATIO = 1.5
RSS_GROWTH_PCT = 20.0
VRAM_GROWTH_MIB = 2048.0
# Samples averaged at each end of the window when a trend is measured
TREND_EDGE = 5


def failure_kind(record: dict) -> Optional[str]:
    """The failure class of a request record.

    Returns:
        None when the request succeeded, or failed as it was drawn to (an
        invalid or injected request answered by its contract, a stream the
        client aborted, the route's documented 429 at a known cap);
        otherwise the class of the failure. The outcome classification
        lives with the load that produces the records, so the driver's
        counters and this report cannot drift apart.
    """
    outcome = request_outcome(
        record.get("error") or "",
        record.get("anomaly") or "",
        bool(record.get("expected_client_error")),
        record.get("finish_reason") or "",
    )
    if outcome in EXPECTED_OUTCOMES:
        return None
    return UNEXPECTED_4XX if outcome == "http_4xx" else outcome


def _windows(segments: Sequence[dict], kind: str) -> List[List[float]]:
    """The [start, end] of every segment record of one kind."""
    return [
        [segment["started_at"], segment["ended_at"]]
        for segment in segments or []
        if segment.get("kind") == kind
    ]


def _in_any(ts: float, windows: Sequence[Sequence[float]]) -> bool:
    return any(start <= ts < end for start, end in windows or [])


def _segment_kind_at(segments: Sequence[dict], ts: float) -> str:
    """The kind of the segment record a timestamp falls in, "" in none."""
    for segment in segments or []:
        if segment.get("started_at", 0) <= ts < segment.get("ended_at", 0):
            return segment.get("kind") or ""
    return ""


def _engine_rows(
    samples: Sequence[dict], steady_start: float, windows: Sequence = None
):
    """Yield (ts, rows) of the samples on which every replica row read its
    engine metrics, optionally only inside ``windows`` (None = all)."""
    for sample in samples:
        if sample.get("type") != "instances" or sample["ts"] < steady_start:
            continue
        if windows is not None and not _in_any(sample["ts"], windows):
            continue
        rows = sample.get("instances", [])
        if rows and all(row.get("engine") for row in rows):
            yield sample["ts"], rows


def _counter_growth_in(
    samples: Sequence[dict], steady_start: float, windows: Sequence, counter: str
) -> Optional[int]:
    """Growth of one engine counter summed over the replicas inside the
    windows.

    None when no replica reported the counter twice inside them, or one
    went backwards (a restart reset it): a growth read off that is not a
    growth, and the caller judges the check unknown instead.
    """
    points: Dict[str, List[float]] = {}
    for _, rows in _engine_rows(samples, steady_start, windows):
        for row in rows:
            value = row["engine"].get(counter)
            if value is not None:
                points.setdefault(row.get("name"), []).append(value)
    total = 0
    for values in points.values():
        if len(values) < 2 or values[-1] < values[0]:
            return None
        total += values[-1] - values[0]
    return round(total) if points else None


def _waiting_totals(
    samples: Sequence[dict], steady_start: float, windows: Sequence
) -> List[List[float]]:
    """[ts, requests waiting on all replicas at once] inside the windows."""
    return [
        [ts, sum(row["engine"].get("num_requests_waiting", 0) for row in rows)]
        for ts, rows in _engine_rows(samples, steady_start, windows)
    ]


def _segments_context(
    segments: Sequence[dict],
    requests: Sequence[dict],
    steady_start: float,
    budget: float,
) -> Optional[dict]:
    """Slice the steady-state requests by the driver's segment records.

    None when the records hold no overload segment: without one the
    segment criteria have nothing to say and the run keeps the
    whole-steady-state zero tolerance. Requests are attributed by start
    time; one outside every record lands in "" and is judged with the
    non-overload segments, so a gap in the records cannot hide a failure.
    ``drain`` records are load paused for a measurement, not load, and are
    left out. Latencies collect the requests a segment served to
    completion (a client abort is not the segment's latency).
    """
    segments = list(segments or [])
    if not any(segment.get("kind") == OVERLOAD for segment in segments):
        return None
    by_kind: Dict[str, dict] = {}
    for record in requests:
        if record["started_at"] < steady_start:
            continue
        kind = _segment_kind_at(segments, record["started_at"])
        if kind == DRAIN:
            continue
        entry = by_kind.setdefault(
            kind,
            {
                "requests": 0,
                "admitted": 0,
                "failures": Counter(),
                "latencies": [],
            },
        )
        entry["requests"] += 1
        if record.get("error") != "capped_429":
            entry["admitted"] += 1
        failure = failure_kind(record)
        if failure:
            entry["failures"][failure] += 1
        elif not record.get("aborted"):
            entry["latencies"].append(record["latency_ms"])
    return {"budget": budget, "by_kind": by_kind, "segments": segments}


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    """Nearest-rank percentile of a series; None when the series is empty."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return round(ordered[rank - 1], 1)


def _rounded(value: Optional[float], digits: int = 1) -> Optional[float]:
    return None if value is None else round(value, digits)


def hourly_buckets(
    records: Sequence[dict], steady_start: float, bucket_seconds: float = HOUR
) -> List[dict]:
    """Group the steady-state requests into equal time buckets.

    Args:
        records: Request records with ``started_at`` in epoch seconds.
        steady_start: Records before this epoch second are excluded.
        bucket_seconds: Bucket length (an hour by default).

    Returns:
        One entry per bucket that saw traffic, ordered by time, with the
        request count, failures by class, success rate, TTFT and latency
        percentiles and the output volume.
    """
    buckets: Dict[int, dict] = {}
    for record in records:
        started_at = record["started_at"]
        if started_at < steady_start:
            continue
        index = int((started_at - steady_start) // bucket_seconds)
        bucket = buckets.setdefault(
            index,
            {
                "index": index,
                "start_offset_s": index * bucket_seconds,
                "requests": 0,
                "failures": 0,
                "failure_kinds": Counter(),
                "latency_ms": [],
                "ttft_ms": [],
                "output_tokens": 0,
                "first_at": started_at,
                "last_at": started_at,
            },
        )
        bucket["requests"] += 1
        bucket["last_at"] = max(bucket["last_at"], started_at)
        failure = failure_kind(record)
        if failure:
            bucket["failures"] += 1
            bucket["failure_kinds"][failure] += 1
            continue
        bucket["latency_ms"].append(record["latency_ms"])
        if record.get("ttft_ms") is not None:
            bucket["ttft_ms"].append(record["ttft_ms"])
        bucket["output_tokens"] += record.get("completion_tokens") or 0

    summary = []
    for index in sorted(buckets):
        bucket = buckets[index]
        span = max(1.0, min(bucket_seconds, bucket["last_at"] - bucket["first_at"]))
        summary.append(
            {
                "index": index,
                "start_offset_s": bucket["start_offset_s"],
                "requests": bucket["requests"],
                "failures": bucket["failures"],
                "failure_kinds": dict(bucket["failure_kinds"]),
                "success_rate": _rounded(
                    100
                    * (bucket["requests"] - bucket["failures"])
                    / bucket["requests"],
                    3,
                ),
                "p50_latency_ms": percentile(bucket["latency_ms"], 50),
                "p99_latency_ms": percentile(bucket["latency_ms"], 99),
                "p50_ttft_ms": percentile(bucket["ttft_ms"], 50),
                "p99_ttft_ms": percentile(bucket["ttft_ms"], 99),
                "output_tokens": bucket["output_tokens"],
                "output_tokens_per_s": _rounded(bucket["output_tokens"] / span),
            }
        )
    return summary


def _instance_samples(samples: Sequence[dict], since: Optional[float]) -> List[dict]:
    """Flatten the per-sample replica rows, optionally only those at or
    after ``since``."""
    rows = []
    for sample in samples:
        if sample.get("type") != "instances":
            continue
        if since is not None and sample["ts"] < since:
            continue
        rows.extend(sample.get("instances", []))
    return rows


def aggregate_instances(
    samples: Sequence[dict], steady_start: float
) -> Dict[int, dict]:
    """Per-replica state, restart and probe statistics.

    Restart counts are collected over the whole run, because a restart that
    happened during warmup is still a restart. States and probes are judged
    on the steady state only.

    Returns:
        Replica id -> statistics, for every replica the observer saw.
        ``restart_count_values`` lists every restart count the replica
        showed: a count that rises means the engine process was restarted,
        and one that drops means the replica's workload was recreated.
    """
    stats: Dict[int, dict] = {}
    for since, field in ((None, "restarts"), (steady_start, "steady")):
        for row in _instance_samples(samples, since):
            entry = stats.setdefault(
                row["id"],
                {
                    "id": row["id"],
                    "name": row.get("name"),
                    "restart_count_values": set(),
                    "last_restart_time": None,
                    "states": Counter(),
                    "state_samples": 0,
                    "probe_samples": 0,
                    "probe_failures": 0,
                    "probe_incorrect": 0,
                    "probe_baseline_correct": None,
                },
            )
            if field == "restarts":
                entry["restart_count_values"].add(row.get("restart_count") or 0)
                entry["last_restart_time"] = (
                    row.get("last_restart_time") or entry["last_restart_time"]
                )
                continue
            entry["states"][row.get("state")] += 1
            entry["state_samples"] += 1
            if row.get("probe_ok") is None:
                # A measurement window paused the probes: no probe was
                # sent, which is neither a sample nor a failure.
                continue
            if row.get("probe_ok"):
                if entry["probe_baseline_correct"] is None:
                    entry["probe_baseline_correct"] = bool(row.get("probe_correct"))
                if not row.get("probe_correct"):
                    entry["probe_incorrect"] += 1
            else:
                entry["probe_failures"] += 1
            entry["probe_samples"] += 1
    for entry in stats.values():
        entry["states"] = dict(entry["states"])
        entry["restart_count_values"] = sorted(entry["restart_count_values"])
    return stats


def memory_trend(samples: Sequence[dict], steady_start: float) -> Dict[str, dict]:
    """First and last reading of every container and GPU in the steady
    state, each averaged over a few samples so one spike does not become a
    trend."""
    containers: Dict[str, List[float]] = {}
    gpus: Dict[str, List[float]] = {}
    for sample in samples:
        if sample.get("type") != "host" or sample["ts"] < steady_start:
            continue
        for name, rss in (sample.get("containers") or {}).items():
            if rss is not None:
                containers.setdefault(name, []).append(rss)
        for index, gpu in (sample.get("gpus") or {}).items():
            if gpu.get("memory_used_mib") is not None:
                gpus.setdefault(index, []).append(gpu["memory_used_mib"])

    def first_last(series: Dict[str, List[float]], unit: str) -> Dict[str, dict]:
        trend = {}
        for key, values in series.items():
            head = values[:TREND_EDGE]
            tail = values[-TREND_EDGE:]
            first = sum(head) / len(head)
            last = sum(tail) / len(tail)
            trend[key] = {
                "samples": len(values),
                "first": round(first, 1),
                "last": round(last, 1),
                "growth": round(last - first, 1),
                "growth_pct": _rounded(100 * (last - first) / first if first else None),
                "unit": unit,
            }
        return trend

    return {
        "containers": first_last(containers, "MiB"),
        "gpus": first_last(gpus, "MiB"),
    }


def canary_summary(
    canary: Sequence[dict], steady_start: float, overload_windows: Sequence = ()
) -> dict:
    """Canary results split into the baseline and the steady state.

    A prompt is stable when the model answered it right throughout the
    baseline (the rounds before the warmup ended). A stable prompt missed
    later is a correctness finding; a prompt already missed in the baseline
    is reported but not judged. A canary round the route answered with the
    documented 429 while the load was inside an overload segment is the
    route shedding load at exactly the moment the run asked it to, so it
    is counted apart (``capped_in_overload``) instead of as a miss; the
    same 429 outside those segments still is one.
    """

    def shed(record: dict) -> bool:
        return record.get("error") == "capped_429" and _in_any(
            record["started_at"], overload_windows
        )

    baseline_misses = set()
    for record in canary:
        if (
            record["started_at"] < steady_start
            and not record["ok"]
            and not shed(record)
        ):
            baseline_misses.add(record["prompt_index"])
    all_prompts = {record["prompt_index"] for record in canary}
    stable = sorted(all_prompts - baseline_misses)

    steady = [record for record in canary if record["started_at"] >= steady_start]
    misses = [
        {
            "started_at": record["started_at"],
            "prompt_index": record["prompt_index"],
            "expected": record.get("expected"),
            "actual": (record.get("actual") or "")[:200],
            "error": record.get("error") or "",
            "status": record.get("status"),
        }
        for record in steady
        if not record["ok"] and not shed(record)
    ]
    return {
        "stable_prompts": stable,
        "unstable_prompts": sorted(baseline_misses),
        "baseline_rounds": _rounds(
            canary, lambda r: r["started_at"] < steady_start and not shed(r)
        ),
        "steady_rounds": _rounds(
            canary, lambda r: r["started_at"] >= steady_start and not shed(r)
        ),
        "steady_prompts": len(steady),
        "stable_misses": [m for m in misses if m["prompt_index"] in stable],
        "unstable_misses": len([m for m in misses if m["prompt_index"] not in stable]),
        "capped_in_overload": sum(1 for record in steady if shed(record)),
    }


def _rounds(records: Sequence[dict], keep) -> int:
    """Number of complete passes over the prompt set among the records."""
    sent = Counter(r["prompt_index"] for r in records if keep(r))
    return min(sent.values()) if sent else 0


def anomaly_conformance(requests: Sequence[dict], steady_start: float) -> dict:
    """How the service answered each injected request class.

    A class's requests are judged by the outcome set its contract allows
    (``ANOMALY_CONTRACTS``): anything else — a 200 where a refusal is
    owed, a 5xx, a timeout — is a divergence. The rate is reported only
    once the class drew ``ANOMALY_MIN_SAMPLES`` requests; below that the
    counts stand without a ratio, so three lucky answers cannot read as
    a conformance.
    """
    drawn: Dict[str, Counter] = {}
    for record in requests:
        anomaly = record.get("anomaly") or ""
        if not anomaly or record["started_at"] < steady_start:
            continue
        outcome = request_outcome(
            record.get("error") or "",
            anomaly,
            bool(record.get("expected_client_error")),
            record.get("finish_reason") or "",
        )
        drawn.setdefault(anomaly, Counter())[outcome] += 1
    summary = {}
    for anomaly, outcomes in sorted(drawn.items()):
        conforming = sum(
            outcomes[outcome] for outcome in ANOMALY_CONTRACTS.get(anomaly, ())
        )
        total = sum(outcomes.values())
        summary[anomaly] = {
            "drawn": total,
            "conforming": conforming,
            "outcomes": dict(outcomes),
            "rate_pct": (
                _rounded(100 * conforming / total, 2)
                if total >= ANOMALY_MIN_SAMPLES
                else None
            ),
        }
    return summary


# --- Degradation over the Benchmark point series (D1) ------------------------
#
# A point's throughput and latencies as ratios against B0: soft thresholds
# warn, hard ones fail (once confirmed) — and only from points the run
# measured cleanly, never from a colocated generator or a shared card.

DEGRADATION_SOFT = {"throughput": 0.90, "ttft": 1.20, "tpot": 1.20}
DEGRADATION_HARD = {"throughput": 0.80, "ttft": 1.30, "tpot": 1.30}

# The SLO thresholds the fixed-point metrics can be judged against; the
# other slo_* keys name aggregations the series does not carry.
SLO_METRIC_KEYS = {
    "slo_p95_ttft_ms": "time_to_first_token_p95",
    "slo_p95_tpot_ms": "inter_token_latency_p95",
}


def degradation_ratios(metrics: dict, baseline: dict) -> Optional[dict]:
    """One point's metrics as ratios against the B0 baseline.

    None when either side lacks a finite positive value for the three
    core metrics — a ratio read off a missing metric is a guess.
    """
    pairs = (
        (
            "throughput",
            metrics.get("tokens_per_second_mean"),
            baseline.get("tokens_per_second_mean"),
        ),
        (
            "ttft",
            metrics.get("time_to_first_token_p95"),
            baseline.get("time_to_first_token_p95"),
        ),
        (
            "tpot",
            metrics.get("inter_token_latency_p95"),
            baseline.get("inter_token_latency_p95"),
        ),
    )
    ratios = {}
    for name, value, base in pairs:
        if not _positive(value) or not _positive(base):
            return None
        ratios[name] = round(value / base, 3)
    return ratios


def _positive(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def degradation_breach(ratios: Optional[dict], hard: bool) -> List[str]:
    """The thresholds a point's ratios breach; empty when it does not.

    Throughput degrades downward, latencies upward. ``hard`` selects the
    confirmation-grade thresholds; the soft ones warn on their own.
    """
    if not ratios:
        return []
    thresholds = DEGRADATION_HARD if hard else DEGRADATION_SOFT
    breached = []
    if ratios["throughput"] <= thresholds["throughput"]:
        breached.append("throughput")
    breached.extend(
        name for name in ("ttft", "tpot") if ratios[name] >= thresholds[name]
    )
    return breached


def _bpoint_entry(point: dict, baseline: Optional[dict], benchmark_errors: dict):
    """One point's judged entry: ratios and breaches against the baseline."""
    metrics = point.get("metrics") or {}
    entry = {
        "label": point.get("label"),
        "retest_of": point.get("retest_of"),
        "valid": bool(point.get("valid")),
        "invalid_reason": point.get("invalid_reason") or "",
        "benchmark_state": point.get("benchmark_state"),
        "instance": point.get("instance"),
        "drain_seconds": point.get("drain_seconds"),
        "generator_colocated": point.get("generator_colocated"),
        "neighbors": point.get("neighbors") or [],
        "metrics": metrics,
    }
    entry["colocated_limited"] = bool(
        entry["generator_colocated"] or entry["neighbors"]
    )
    errored = metrics.get("request_errored") or 0
    if point.get("benchmark_state") == "completed" and errored:
        benchmark_errors[entry["label"]] = errored
    entry["ratios"] = (
        degradation_ratios(metrics, baseline.get("metrics") or {})
        if baseline is not None
        and baseline.get("valid")
        and point.get("valid")
        and point is not baseline
        else None
    )
    entry["soft_breaches"] = degradation_breach(entry["ratios"], hard=False)
    entry["hard_breaches"] = degradation_breach(entry["ratios"], hard=True)
    return entry


def _confirmed_hard_breaches(points: List[dict]) -> List[str]:
    """The hard breaches the series confirms.

    A retest pair (``retest_of``) or two consecutive valid breaching
    points, both unconfounded: a colocated measurement confirms nothing.
    """
    entries = {entry["label"]: entry for entry in points}
    confirmed = []
    for entry in points:
        if not entry["retest_of"]:
            continue
        origin = entries.get(entry["retest_of"])
        if (
            origin is not None
            and origin["valid"]
            and entry["valid"]
            and origin["hard_breaches"]
            and entry["hard_breaches"]
            and not origin["colocated_limited"]
            and not entry["colocated_limited"]
        ):
            confirmed.append(f"{origin['label']}+{entry['label']}")
    series = [
        entry
        for entry in points
        if entry["valid"]
        and not entry["retest_of"]
        and entry["label"] != "B0"
        and not entry["colocated_limited"]
    ]
    for previous, following in zip(series, series[1:]):
        if previous["hard_breaches"] and following["hard_breaches"]:
            confirmed.append(f"{previous['label']}+{following['label']}")
    return confirmed


def _slo_judgments(points: List[dict], slo: dict) -> tuple:
    """SLO violations among the valid points, and thresholds the series
    cannot measure."""
    violations = []
    unmeasured = []
    for key, metric in SLO_METRIC_KEYS.items():
        threshold = slo.get(key)
        if threshold is None:
            continue
        for entry in points:
            if not entry["valid"]:
                continue
            value = entry["metrics"].get(metric)
            if not _positive(value):
                unmeasured.append(f"{entry['label']}.{metric}")
            elif value >= threshold:
                violations.append(
                    {
                        "label": entry["label"],
                        "metric": metric,
                        "value": value,
                        "threshold": threshold,
                    }
                )
    unmeasured.extend(key for key in slo if key not in SLO_METRIC_KEYS)
    return violations, unmeasured


def bpoints_summary(bpoints: Sequence[dict], benchmark=None) -> Optional[dict]:
    """Judge the fixed-point Benchmark series of a run.

    A point is judged against B0 only when both are valid; a hard breach
    fails nothing until it is confirmed — by two consecutive valid
    breaching points, or by the executor's immediate retest (the
    ``retest_of`` pair). Points measured with a colocated generator or
    neighbors on the card, and every breach while ``hard_gate`` is off,
    stay soft: a confounded measurement must not fail a run.

    Args:
        bpoints: The records ``bpoints.py`` wrote.
        benchmark: The ``soak.benchmark`` config the run measured with, or
            None for its defaults.

    Returns:
        None when the run wrote no points; otherwise per-point ratios and
        breaches, the confirmed hard breaches, the SLO violations, the
        benchmark-side errored requests, and the series ``status``
        (``clean``, ``soft``, ``hard`` or ``inconclusive``).
    """
    if not bpoints:
        return None
    # A retested point appears twice: run_point writes the record before
    # the retest decides, and the executor appends the corrected record
    # afterwards. The later line carries the final verdict — judge each
    # label once, at its first position, with the content of its last
    # line, so a duplicated label never sits adjacent to itself in the
    # consecutive-points series or double-count in the summaries.
    by_label: Dict[str, dict] = {}
    order: List[str] = []
    for point in bpoints:
        label = point.get("label")
        if label not in by_label:
            order.append(label)
        by_label[label] = point
    bpoints = [by_label[label] for label in order]
    hard_gate = bool(benchmark and benchmark.hard_gate)
    slo = dict(getattr(benchmark, "slo", None) or {})
    baseline = {point.get("label"): point for point in bpoints}.get("B0")
    benchmark_errors = {}
    points = [_bpoint_entry(point, baseline, benchmark_errors) for point in bpoints]
    hard_confirmed = _confirmed_hard_breaches(points)
    slo_violations, unmeasured_slo = _slo_judgments(points, slo)

    soft_or_worse = sorted(
        {
            entry["label"]
            for entry in points
            if entry["soft_breaches"]
            or (
                entry["hard_breaches"] and (entry["colocated_limited"] or not hard_gate)
            )
        }
    )
    valid_points = sum(1 for entry in points if entry["valid"])
    if hard_confirmed:
        status = "hard"
    elif soft_or_worse:
        status = "soft"
    elif not baseline or not baseline.get("valid") or valid_points < 2:
        status = "inconclusive"
    else:
        status = "clean"
    return {
        "points": points,
        "baseline_valid": bool(baseline and baseline.get("valid")),
        "valid_points": valid_points,
        "soft_or_worse": soft_or_worse,
        "hard_confirmed": hard_confirmed,
        "slo_violations": slo_violations,
        "unmeasured_slo": sorted(set(unmeasured_slo)),
        "benchmark_errors": benchmark_errors,
        "hard_gate": hard_gate,
        "status": status,
    }


def _bpoint_criteria(judged: dict, benchmark) -> List[dict]:
    """The conditions a run with Benchmark points fails on.

    Errored requests inside a completed benchmark are always a failure;
    the SLO and the hard degradation gate exist only where the recipe
    armed them.
    """
    criteria = [
        _criterion(
            "benchmark_requests_clean",
            not judged["benchmark_errors"],
            judged["benchmark_errors"] or {"points": judged["valid_points"]},
            "errored requests inside completed benchmark points",
        )
    ]
    has_valid = judged["valid_points"] > 0
    if benchmark is not None and benchmark.slo:
        criteria.append(
            _criterion(
                "slo_held",
                (not judged["slo_violations"]) if has_valid else None,
                judged["slo_violations"]
                or {
                    "checked": sorted(SLO_METRIC_KEYS),
                    "valid_points": judged["valid_points"],
                },
                "fixed-point metrics against the recipe's slo_* thresholds",
            )
        )
    if judged["hard_gate"]:
        criteria.append(
            _criterion(
                "no_degradation",
                (not judged["hard_confirmed"]) if has_valid else None,
                judged["hard_confirmed"]
                or {
                    "status": judged["status"],
                    "valid_points": judged["valid_points"],
                },
                "confirmed hard degradation over the benchmark point series",
            )
        )
    return criteria


def _criterion(name: str, passed, value, detail: str) -> dict:
    return {
        "name": name,
        "severity": "hard",
        "passed": passed,
        "value": value,
        "detail": detail,
    }


def _finding(name: str, passed: bool, value, threshold, detail: str) -> dict:
    return {
        "name": name,
        "severity": "soft",
        "passed": bool(passed),
        "value": value,
        "threshold": threshold,
        "detail": detail,
    }


def _drift(series: Sequence[Optional[float]]) -> Optional[float]:
    """Ratio of the worst bucket to the median bucket of a series."""
    values = sorted(v for v in series if v is not None)
    if len(values) < 3:
        return None
    median = values[len(values) // 2]
    return _rounded(values[-1] / median, 2) if median > 0 else None


def _failures(requests: Sequence[dict], steady_start: float) -> tuple:
    """Request failures by class, over the steady state and over the run."""
    steady_failures: Counter = Counter()
    all_failures: Counter = Counter()
    for record in requests:
        failure = failure_kind(record)
        if failure:
            all_failures[failure] += 1
            if record["started_at"] >= steady_start:
                steady_failures[failure] += 1
    return steady_failures, all_failures


def _replica_findings(instances: Dict[int, dict]) -> dict:
    """What the replica statistics show: restarts, states outside running
    and failed or wrong direct probes, per replica and only where there
    are any."""
    restart_changes = {
        entry["name"]: entry["restart_count_values"]
        for entry in instances.values()
        if len(entry["restart_count_values"]) > 1
    }
    non_running = {
        entry["name"]: {
            state: count
            for state, count in entry["states"].items()
            if state != "running"
        }
        for entry in instances.values()
        if entry["state_samples"]
    }
    return {
        "restart_changes": restart_changes,
        "non_running": {name: s for name, s in non_running.items() if s},
        "probe_failures": {
            entry["name"]: entry["probe_failures"]
            for entry in instances.values()
            if entry["probe_failures"]
        },
        "probe_total": sum(entry["probe_samples"] for entry in instances.values()),
        "probe_incorrect": {
            entry["name"]: entry["probe_incorrect"]
            for entry in instances.values()
            if entry["probe_incorrect"] and entry["probe_baseline_correct"]
        },
    }


def _segment_failure_criteria(
    segmented: dict, samples: Sequence[dict], steady_start: float
) -> List[dict]:
    """The failure contract of a run whose load had an overload segment.

    The whole-run zero tolerance is split by segment so the overload
    segment's error budget is not overridden by it: every other segment
    (and any request the records do not place, which a gap in them must
    not hide) still answers for each of its failures, the overload
    segment for a rate within the budget, and the recovery segment for
    zero again plus the return of the latency and the preemptions.
    """
    by_kind = segmented["by_kind"]
    budget = segmented["budget"]

    non_overload = {k: v for k, v in by_kind.items() if k != OVERLOAD}
    failures = {
        kind or "unsegmented": dict(entry["failures"])
        for kind, entry in non_overload.items()
        if entry["failures"]
    }
    outside = sum(entry["requests"] for entry in non_overload.values())
    criteria = [
        _criterion(
            "non_overload_segments_clean",
            outside > 0 and not failures,
            {"requests": outside, "failures": failures},
            (
                "unexpected request failures outside the overload segment, "
                "per segment"
                if outside
                else "no request ran outside the overload segment"
            ),
        )
    ]

    # Shed requests answered with the documented cap 429 never reached
    # the model; counting them in the denominator would let a flood of
    # shed traffic dilute a 100% failure rate among admitted requests.
    overload = by_kind.get(OVERLOAD) or {
        "requests": 0,
        "admitted": 0,
        "failures": Counter(),
    }
    admitted = overload.get("admitted", 0)
    in_failures = sum(overload["failures"].values())
    rate = in_failures / admitted if admitted else None
    criteria.append(
        _criterion(
            "overload_protection",
            admitted > 0 and rate <= budget,
            {
                "requests": overload["requests"],
                "admitted": admitted,
                "failures": dict(overload["failures"]),
                "rate_pct": _rounded(100 * rate, 3) if rate is not None else None,
                "budget_pct": _rounded(100 * budget, 3),
            },
            "overload-segment unexpected failure rate among admitted "
            "(non-cap-429) requests against the budget",
        )
    )

    criteria.append(_recovery_criterion(segmented, samples, steady_start))
    return criteria


def _recovery_criterion(
    segmented: dict, samples: Sequence[dict], steady_start: float
) -> dict:
    """recovery_clean: the run comes back after the overload falls off.

    Unexpected failures must be zero again, the recovery p99 must return
    to within ``RECOVERY_P99_MULTIPLE`` of the pre-overload baseline, and
    the preemption counter must stop growing. The p99 and the preemption
    check each turn the criterion INCONCLUSIVE (``passed`` None) when
    their inputs are missing: a PASS has to show the recovery, not just
    fail to disprove it. A restart anywhere is failed by
    ``restart_count_unchanged`` already.
    """
    by_kind = segmented["by_kind"]
    recovery = by_kind.get(RECOVERY) or {
        "latencies": [],
        "requests": 0,
        "failures": Counter(),
    }
    baseline = by_kind.get(BASELINE) or {"latencies": [], "requests": 0}

    failed = recovery["requests"] == 0 or bool(recovery["failures"])
    inconclusive = False

    baseline_p99 = percentile(baseline["latencies"], 99)
    recovery_p99 = percentile(recovery["latencies"], 99)
    enough = (
        len(baseline["latencies"]) >= RECOVERY_MIN_SAMPLES
        and len(recovery["latencies"]) >= RECOVERY_MIN_SAMPLES
    )
    if not failed:
        if enough and baseline_p99:
            failed = recovery_p99 > RECOVERY_P99_MULTIPLE * baseline_p99
        else:
            inconclusive = True

    windows = _windows(segmented["segments"], RECOVERY)
    growth = _counter_growth_in(
        samples, steady_start, windows, "request_preemptions_total"
    )
    if not failed and growth is not None and growth > 0:
        failed = True
    if not failed and growth is None:
        inconclusive = True

    passed = False if failed else (None if inconclusive else True)
    return _criterion(
        "recovery_clean",
        passed,
        {
            "requests": recovery["requests"],
            "failures": dict(recovery["failures"]),
            "p99": {
                "baseline_ms": baseline_p99,
                "recovery_ms": recovery_p99,
                "baseline_samples": len(baseline["latencies"]),
                "recovery_samples": len(recovery["latencies"]),
                "multiple": (
                    _rounded(recovery_p99 / baseline_p99, 2)
                    if enough and baseline_p99
                    else None
                ),
                "limit_multiple": RECOVERY_P99_MULTIPLE,
            },
            "preemption_growth_in_recovery": growth,
        },
        (
            "recovery-segment failures, p99 against the pre-overload "
            "baseline, and preemption growth inside the recovery window"
        ),
    )


def _hard_criteria(
    instances: Dict[int, dict],
    steady_requests: int,
    steady_failures: Counter,
    canary_stats: dict,
    segmented: Optional[dict] = None,
    samples: Sequence[dict] = (),
    steady_start: float = 0.0,
) -> List[dict]:
    """The conditions a run fails on.

    Without an overload segment in the records the request-failure
    contract is the whole steady state at zero tolerance; with one it is
    the segment criteria (see ``_segment_failure_criteria``).
    """
    found = _replica_findings(instances)
    if segmented is None:
        failure_criteria = [
            _criterion(
                "no_unexpected_request_failures",
                steady_requests > 0 and not steady_failures,
                {"requests": steady_requests, "failures": dict(steady_failures)},
                (
                    "steady-state request failures by class"
                    if steady_requests
                    else "no steady-state request was made"
                ),
            )
        ]
    else:
        failure_criteria = _segment_failure_criteria(segmented, samples, steady_start)
    return [
        _criterion(
            "restart_count_unchanged",
            bool(instances) and not found["restart_changes"],
            found["restart_changes"] or {"replicas_sampled": len(instances)},
            (
                "restart counts seen per replica (more than one = restarted)"
                if instances
                else "no replica was sampled"
            ),
        ),
        _criterion(
            "replicas_stay_running",
            not found["non_running"],
            found["non_running"],
            "steady-state samples outside running, per replica and state",
        ),
        _criterion(
            "direct_probe_succeeds",
            found["probe_total"] > 0 and not found["probe_failures"],
            {
                "failures": found["probe_failures"],
                "samples": found["probe_total"],
            },
            (
                "failed direct probes per replica"
                if found["probe_total"]
                else "no direct probe was taken"
            ),
        ),
        *failure_criteria,
        _criterion(
            "answers_stay_correct",
            canary_stats["steady_rounds"] >= 1
            and not canary_stats["stable_misses"]
            and not found["probe_incorrect"],
            {
                "canary_rounds": canary_stats["steady_rounds"],
                "canary_misses": len(canary_stats["stable_misses"]),
                "probe_incorrect": found["probe_incorrect"],
            },
            (
                "steady-state misses on canary prompts the model gets right "
                "in the baseline, and wrong direct-probe answers per replica"
                if canary_stats["steady_rounds"]
                else "no steady-state canary round completed"
            ),
        ),
    ]


def _soft_findings(
    hours: Sequence[dict],
    memory: Dict[str, dict],
    conformance: Optional[dict] = None,
    judged: Optional[dict] = None,
) -> List[dict]:
    """The trends a run is reported on but does not fail on."""
    rss_growth = {
        name: trend["growth_pct"]
        for name, trend in memory["containers"].items()
        if trend["growth_pct"] is not None
    }
    vram_growth = {index: trend["growth"] for index, trend in memory["gpus"].items()}
    findings = [
        _finding(
            "p99_ttft_drift",
            (_drift([h["p99_ttft_ms"] for h in hours]) or 0) <= DRIFT_RATIO,
            _drift([h["p99_ttft_ms"] for h in hours]),
            DRIFT_RATIO,
            "worst hourly p99 TTFT over the median hourly p99 TTFT",
        ),
        _finding(
            "p99_latency_drift",
            (_drift([h["p99_latency_ms"] for h in hours]) or 0) <= DRIFT_RATIO,
            _drift([h["p99_latency_ms"] for h in hours]),
            DRIFT_RATIO,
            "worst hourly p99 latency over the median hourly p99 latency",
        ),
        _finding(
            "container_rss_growth",
            all(v <= RSS_GROWTH_PCT for v in rss_growth.values()),
            rss_growth,
            RSS_GROWTH_PCT,
            "replica container RSS growth over the steady state, percent",
        ),
        _finding(
            "gpu_memory_growth",
            all(v <= VRAM_GROWTH_MIB for v in vram_growth.values()),
            vram_growth,
            VRAM_GROWTH_MIB,
            "per-GPU used memory growth over the steady state, MiB",
        ),
    ]
    for anomaly, entry in sorted((conformance or {}).items()):
        if entry["rate_pct"] is None:
            continue
        findings.append(
            _finding(
                f"anomaly_conformance_{anomaly}",
                entry["rate_pct"] >= 100 * ANOMALY_CONFORMANCE_TARGET,
                {"rate_pct": entry["rate_pct"], "drawn": entry["drawn"]},
                100 * ANOMALY_CONFORMANCE_TARGET,
                "injected requests of the class answered by its contract, " "percent",
            )
        )
    by_label = {entry["label"]: entry for entry in (judged or {}).get("points", [])}
    for label in (judged or {}).get("soft_or_worse", []):
        entry = by_label.get(label) or {}
        findings.append(
            _finding(
                f"degradation_{label}",
                False,
                {
                    "ratios": entry.get("ratios"),
                    "breaches": entry.get("soft_breaches")
                    or entry.get("hard_breaches"),
                },
                DEGRADATION_SOFT,
                "point throughput and latencies against B0, ratios",
            )
        )
    return findings


def _engine_entry(row: dict) -> dict:
    return {
        "id": row["id"],
        "name": row.get("name"),
        "samples": 0,
        "first": {},
        "last": {},
        "peak": {},
    }


def _read_engine(entry: dict, metrics: dict) -> None:
    """Fold one reading of a replica's engine metrics into its statistics."""
    entry["samples"] += 1
    for metric, value in metrics.items():
        if metric in COUNTERS:
            entry["first"].setdefault(metric, value)
            entry["last"][metric] = value
        elif metric in GAUGES:
            entry["peak"][metric] = max(entry["peak"].get(metric, value), value)


def _finish_engine(stats: Dict[int, dict]) -> None:
    """Turn the first and last counter readings into growth over the run.

    A counter that went backwards was reset by a restart; its growth is
    then not known.
    """
    for entry in stats.values():
        entry["counters"] = {
            metric: (
                None
                if entry["last"][metric] < entry["first"][metric]
                else int(entry["last"][metric] - entry["first"][metric])
            )
            for metric in entry["last"]
        }
        del entry["first"], entry["last"]


def engine_metrics(
    samples: Sequence[dict], steady_start: float, exclude: Sequence = ()
) -> dict:
    """The engine metrics the observer read over the steady state.

    Args:
        samples: Observer samples whose replica rows may carry an
            ``engine`` reading.
        steady_start: First epoch second of the steady state.
        exclude: Windows (``[[start, end], ...]`) whose samples are left
            out — the drain segments, where the load is paused for a
            measurement and its readings belong to no load.

    Returns:
        ``replicas`` (replica id -> statistics: counter growth, gauge
        peaks and the number of readings) and ``inflight``, the requests
        running or waiting on all replicas together at each sample on which
        every replica reported, as [timestamp, requests] points.
    """
    stats: Dict[int, dict] = {}
    inflight: List[list] = []
    for sample in samples:
        if sample.get("type") != "instances" or sample["ts"] < steady_start:
            continue
        if _in_any(sample["ts"], exclude):
            continue
        rows = sample.get("instances", [])
        readings = [row.get("engine") for row in rows]
        # A sum over some of the replicas is not the load in flight, so
        # only samples on which every replica reported count.
        if rows and all(readings):
            inflight.append(
                [
                    sample["ts"],
                    sum(
                        m.get("num_requests_running", 0)
                        + m.get("num_requests_waiting", 0)
                        for m in readings
                    ),
                ]
            )
        for row in rows:
            if row.get("engine"):
                _read_engine(
                    stats.setdefault(row["id"], _engine_entry(row)), row["engine"]
                )
    _finish_engine(stats)
    return {"replicas": stats, "inflight": inflight}


def _history_peak(
    history: Optional[dict],
    metric: str,
    name: str,
    exclude: Sequence = (),
) -> Optional[float]:
    """Highest value of one replica in one metric of the model metrics
    API, outside the excluded windows."""
    points = ((history or {}).get("series") or {}).get(metric, {}).get(name) or []
    values = [
        value for ts, value in points if value is not None and not _in_any(ts, exclude)
    ]
    return max(values) if values else None


def _points_by_time(points: Optional[list]) -> dict:
    return {ts: value for ts, value in points or [] if value is not None}


def _history_inflight_peak(
    history: Optional[dict], names: Sequence[str], exclude: Sequence = ()
) -> Optional[float]:
    """Highest number of requests running or waiting on all the replicas at
    once, over the model metrics API series; None when they have none."""
    series = (history or {}).get("series") or {}
    running, waiting = (
        series.get("running_requests") or {},
        series.get("waiting_requests") or {},
    )
    if not (running or waiting):
        return None
    running = {name: _points_by_time(running.get(name)) for name in names}
    waiting = {name: _points_by_time(waiting.get(name)) for name in names}
    times = set()
    for name in names:
        times.update(running[name])
        times.update(waiting[name])
    totals = [
        sum(running[name][ts] + waiting[name][ts] for name in names)
        for ts in times
        if not _in_any(ts, exclude)
        and all(ts in running[name] and ts in waiting[name] for name in names)
    ]
    return max(totals) if totals else None


def _lowest(values) -> Optional[float]:
    present = [value for value in values if value is not None]
    return min(present) if present else None


def _every_status(target, values) -> str:
    """Status of a target every replica has to reach."""
    values = list(values)
    if not target:
        return "off"
    if not values or any(value is None for value in values):
        return "unknown"
    return "met" if all(value >= target for value in values) else "missed"


def _one_status(target, value) -> str:
    """Status of a target with one achieved value."""
    return _every_status(target, [value])


def _has_history(history: Optional[dict], metric: str) -> bool:
    return bool(history and any(history.get("series", {}).get(metric, {}).values()))


def _kv_check(target, names, history, by_name, exclude=()) -> dict:
    """Peak KV cache usage of every replica, in percent."""
    values = {name: _history_peak(history, "kv_usage", name, exclude) for name in names}
    for name, value in values.items():
        # Without a history point for a replica, the observer's readings
        # stand in
        if value is None and name in by_name:
            ratio = by_name[name]["peak"].get("kv_cache_usage_ratio")
            values[name] = None if ratio is None else round(100 * ratio, 1)
    source = "worker_exporter" if any(v is not None for v in values.values()) else None
    return {
        "target": target,
        "unit": "percent",
        "scope": "every replica",
        "per_replica": values,
        "worst": _lowest(values.values()),
        "source": "model_metrics_api" if _has_history(history, "kv_usage") else source,
        "status": _every_status(target, values.values()),
    }


def _preemption_check(target, names, by_name) -> dict:
    """Requests every replica had preempted, from the engine counter."""
    values = {
        name: by_name.get(name, {}).get("counters", {}).get("request_preemptions_total")
        for name in names
    }
    counted = [value for value in values.values() if value is not None]
    return {
        "target": target,
        "unit": "requests",
        "scope": "every replica",
        "per_replica": values,
        "worst": _lowest(counted),
        "total": sum(counted),
        "source": "worker_exporter" if counted else None,
        "status": _every_status(target, values.values()),
    }


def _inflight_check(target, names, history, engine, exclude=()) -> dict:
    """Highest number of requests in flight on all the replicas at once."""
    peak = _history_inflight_peak(history, names, exclude)
    source = "model_metrics_api" if peak is not None else None
    if peak is None:
        peak = max((value for _, value in engine["inflight"]), default=None)
        source = "worker_exporter" if peak is not None else None
    return {
        "target": target,
        "unit": "requests",
        "scope": "all replicas at once",
        "peak": peak,
        "source": source,
        "status": _one_status(target, peak),
    }


def _overload_preemption_check(target, samples, steady_start, windows) -> dict:
    """Requests the overload segments had preempted, summed over replicas."""
    growth = _counter_growth_in(
        samples, steady_start, windows.get(OVERLOAD) or [], "request_preemptions_total"
    )
    return {
        "target": target,
        "unit": "requests",
        "scope": "all replicas over the overload segments",
        "growth": growth,
        "source": "worker_exporter" if growth is not None else None,
        "status": _one_status(target, growth),
    }


def _overload_waiting_check(target, samples, steady_start, windows) -> dict:
    """Waiting peak of the overload segments as a multiple of the baseline's.

    The baseline side is the peak over the baseline segments; a baseline
    that never shows a waiting request gives no ratio, and the check is
    unknown rather than an infinitely good multiple.
    """
    overload_peak = _waiting_peak(samples, steady_start, windows.get(OVERLOAD) or [])
    baseline_peak = _waiting_peak(samples, steady_start, windows.get(BASELINE) or [])
    multiple = (
        round(overload_peak / baseline_peak, 2)
        if overload_peak is not None and baseline_peak
        else None
    )
    return {
        "target": target,
        "unit": "x the baseline waiting peak",
        "scope": "all replicas at once",
        "overload_peak": overload_peak,
        "baseline_peak": baseline_peak,
        "multiple": multiple,
        "source": (
            "worker_exporter"
            if overload_peak is not None and baseline_peak is not None
            else None
        ),
        "status": _one_status(target, multiple),
    }


def _waiting_peak(samples, steady_start, windows) -> Optional[float]:
    totals = _waiting_totals(samples, steady_start, windows)
    return max((value for _, value in totals), default=None)


def _burst_queued_check(target, samples, steady_start, windows, ended_at) -> dict:
    """Whether every burst built a queue that drained after it.

    A burst counts as queued when the waiting total rose above zero
    inside it, and as drained when the quiet stretch that follows — up to
    the next burst or the end of the run — came back to zero at one of
    its samples. Samples taken while the load was quiesced prove nothing
    about the engine working the queue off, so they are left out of both
    windows. A burst that stayed flat is missed coverage; one whose
    windows hold no sample is unknown.
    """
    bursts = windows.get("burst") or []
    details = []
    if not target:
        status = "off"
    elif not bursts:
        # The knob is on but the load never burst: the state the target
        # names was not entered, which is missed coverage, not silence.
        status = "missed"
    else:
        drain = windows.get(DRAIN) or []
        points = [
            [ts, value]
            for ts, value in _waiting_totals(samples, steady_start, None)
            if not _in_any(ts, drain)
        ]
        for index, (start, end) in enumerate(bursts):
            quiet_end = bursts[index + 1][0] if index + 1 < len(bursts) else ended_at
            inside = [value for ts, value in points if start <= ts < end]
            after = [value for ts, value in points if end <= ts < quiet_end]
            if not inside:
                entry = {"queued": None, "drained": None, "waiting_peak": None}
            elif max(inside) == 0:
                entry = {"queued": False, "drained": None, "waiting_peak": 0}
            else:
                entry = {
                    "queued": True,
                    "drained": (min(after) == 0) if after else None,
                    "waiting_peak": max(inside),
                }
            details.append(entry)
        if any(e["queued"] is False or e["drained"] is False for e in details):
            status = "missed"
        elif any(e["queued"] is None or e["drained"] is None for e in details):
            status = "unknown"
        else:
            status = "met"
    return {
        "target": target,
        "unit": "bursts",
        "scope": "every burst",
        "bursts": details,
        "source": (
            "worker_exporter" if any(e["queued"] is not None for e in details) else None
        ),
        "status": status,
    }


def _prefix_hit_check(target, names, by_name, replica_count) -> dict:
    """Prefix cache hit rate over the steady state, from the engine
    counters; engines that do not expose them leave it unknown."""
    hits = _summed_counter(by_name, names, PREFIX_HITS, replica_count)
    queries = _summed_counter(by_name, names, PREFIX_QUERIES, replica_count)
    rate = (
        round(100 * hits / queries, 1)
        if hits is not None and queries is not None and queries > 0
        else None
    )
    return {
        "target": target,
        "unit": "percent",
        "scope": "all replicas",
        "hits": hits,
        "queries": queries,
        "rate_pct": rate,
        "source": "worker_exporter" if rate is not None else None,
        "status": _one_status(target, rate),
    }


def _summed_counter(by_name, names, counter, replica_count) -> Optional[int]:
    """Growth of one counter summed over every replica; None when any of
    them did not report it."""
    values = [by_name.get(name, {}).get("counters", {}).get(counter) for name in names]
    if not names or replica_count != len(names) or None in values:
        return None
    return int(sum(values))


def coverage_summary(
    *,
    targets: dict,
    history: Optional[dict],
    engine: dict,
    instances: Dict[int, dict],
    samples: Sequence[dict] = (),
    steady_start: float = 0.0,
    segment_windows: Optional[dict] = None,
    ended_at: float = 0.0,
) -> dict:
    """Whether the load reached the engine states a clean run is read for.

    Args:
        targets: ``kv_usage_peak`` (percent, on every replica),
            ``preemptions`` (requests, on every replica), ``inflight``
            (requests, on all replicas at once), ``overload_preemptions``
            (requests summed over the replicas during the overload
            segments), ``overload_waiting`` (waiting peak of the overload
            segments as a multiple of the baseline's), ``burst_queued``
            (1 = on) and ``prefix_hit_rate`` (percent) the load has to
            reach; a target of zero is off.
        history: Per-replica series from the model metrics API, as
            ``coverage.fetch_history`` returns them, or None.
        engine: Engine metrics the observer read, as ``engine_metrics``
            returns them (drain segments excluded by the caller).
        instances: Replica statistics of the run, as ``aggregate_instances``
            returns them.
        samples: Observer samples, for the waiting and windowed-counter
            reads of the segment checks.
        steady_start: First epoch second of the steady state.
        segment_windows: Segment kind -> [[start, end], ...] windows of
            the run's load segments.
        ended_at: Load end, in epoch seconds; the quiet stretch of the
            last burst runs to it.

    Returns:
        ``checks`` (one entry per target with what was achieved, where it
        was read from and its status: ``met``, ``missed``, ``unknown`` when
        it could not be read for every replica, or ``off``) and the
        ``status`` of the whole, which is ``met`` only when no target is
        missed or unknown.
    """
    windows = segment_windows or {}
    drain = windows.get(DRAIN) or []
    names = sorted(entry["name"] for entry in instances.values() if entry.get("name"))
    by_name = {entry["name"]: entry for entry in engine["replicas"].values()}
    checks = {
        "kv_usage_peak": _kv_check(
            targets.get("kv_usage_peak", 0), names, history, by_name, drain
        ),
        "preemptions": _preemption_check(targets.get("preemptions", 0), names, by_name),
        "inflight_peak": _inflight_check(
            targets.get("inflight", 0), names, history, engine, drain
        ),
        "overload_preemptions": _overload_preemption_check(
            targets.get("overload_preemptions", 0), samples, steady_start, windows
        ),
        "overload_waiting": _overload_waiting_check(
            targets.get("overload_waiting", 0), samples, steady_start, windows
        ),
        "burst_queued": _burst_queued_check(
            targets.get("burst_queued", 0),
            samples,
            steady_start,
            windows,
            ended_at,
        ),
        "prefix_hit_rate": _prefix_hit_check(
            targets.get("prefix_hit_rate", 0), names, by_name, len(instances)
        ),
    }
    statuses = {check["status"] for check in checks.values()}
    if statuses == {"off"}:
        status = "off"
    elif "missed" in statuses:
        status = "missed"
    elif "unknown" in statuses:
        status = "unknown"
    else:
        status = "met"
    return {"targets": targets, "checks": checks, "status": status}


def _crash_bound(replica_hours: float) -> Optional[dict]:
    """Upper bound on the crash rate given no crash over some replica-hours."""
    if replica_hours <= 0:
        return None
    rate = math.log(20) / replica_hours
    return {
        "per_replica_hour": _rounded(100 * rate),
        f"per_{NIGHT_HOURS}_replica_hours": _rounded(
            100 * (1 - math.exp(-NIGHT_HOURS * rate))
        ),
    }


def _restarts(instances: Dict[int, dict]) -> List[dict]:
    """The replicas that restarted, with the restart count and the time of
    the last restart the server records for them, earliest first.

    Whether the replicas went down together or one after another is the
    first thing to tell about a night of restarts, and the server's own
    record of it is exact to the second where sampling is not.
    """
    restarts = [
        {
            "replica": entry.get("name"),
            "restart_count": max(entry["restart_count_values"]),
            "last_restart_time": entry.get("last_restart_time"),
        }
        for entry in instances.values()
        if len(entry["restart_count_values"]) > 1
    ]
    return sorted(restarts, key=lambda restart: restart["last_restart_time"] or "")


def exposure_summary(
    *,
    requests: Sequence[dict],
    instances: Dict[int, dict],
    engine: dict,
    steady_start: float,
    ended_at: float,
) -> dict:
    """How much restart-free time and traffic a run put behind its result.

    A run is one sample per replica-hour as far as crashes go, so the
    replica-hours say what a clean run rules out: a night of nine replicas
    says much less than nine nights of them. The engine's own counters give
    the requests and tokens served; the load driver's records stand in when
    they could not be read.

    Args:
        requests: Load request records.
        instances: Replica statistics of the run.
        engine: Engine metrics the observer read.
        steady_start: First epoch second of the steady state.
        ended_at: Load end, in epoch seconds.

    Returns:
        Replicas and hours (``replica_hours`` is their product over the
        steady state), the restarts seen, the requests and tokens of the
        steady state, and, for a run without a restart, the ``crash_rate_upper_95``
        that puts on the crash rate.
    """
    hours = max(0.0, ended_at - steady_start) / HOUR
    replicas = len(instances)
    events = sum(len(entry["restart_count_values"]) > 1 for entry in instances.values())
    steady = [r for r in requests if r["started_at"] >= steady_start]
    served = [r for r in steady if not failure_kind(r)]
    replica_hours = round(replicas * hours, 2)
    return {
        "replicas": replicas,
        "hours_per_replica": round(hours, 2),
        "replica_hours": replica_hours,
        "restart_events": events,
        "restarts": _restarts(instances),
        "requests_steady": len(steady),
        "prompt_tokens_steady": sum(r.get("prompt_tokens") or 0 for r in served),
        "completion_tokens_steady": sum(
            r.get("completion_tokens") or 0 for r in served
        ),
        "engine_served": _engine_served(engine, replicas),
        # Bound on the unrounded hours: a short run's replica-hours are a
        # small number, where rounding to two digits is a large change
        "crash_rate_upper_95": _crash_bound(replicas * hours) if events == 0 else None,
    }


def _engine_served(engine: dict, replicas: int) -> dict:
    """Requests and tokens the engines counted over the steady state; None
    for a counter that not every replica reported."""
    served = {}
    for counter in (
        "request_success_total",
        "prompt_tokens_total",
        "generation_tokens_total",
    ):
        growth = [
            entry["counters"].get(counter) for entry in engine["replicas"].values()
        ]
        complete = replicas > 0 and len(growth) == replicas and None not in growth
        served[counter] = int(sum(growth)) if complete else None
    return served


def cumulative_exposure(summaries: Sequence[dict], scenario: Optional[dict]) -> dict:
    """Restart-free replica-hours of the runs judged with one scenario.

    Args:
        summaries: Summaries of the runs to add up, the current one among
            them.
        scenario: Settings the current run was judged with; runs judged
            with others are left out.

    Returns:
        How many such runs had no restart and how many replica-hours they
        add up to, the bound that puts on the crash rate, and how many runs
        of the scenario did see a restart.
    """
    same = [s for s in summaries if scenario is None or s.get("scenario") == scenario]
    clean = [
        s
        for s in same
        if s.get("verdict") in ("PASS", "INCONCLUSIVE")
        and (s.get("exposure") or {}).get("restart_events") == 0
    ]
    hours = sum((s.get("exposure") or {}).get("replica_hours") or 0 for s in clean)
    return {
        "runs": len(clean),
        "replica_hours": _rounded(hours, 2),
        "crash_rate_upper_95": _crash_bound(hours),
        "runs_with_restarts": sum(
            (s.get("exposure") or {}).get("restart_events", 0) > 0 for s in same
        ),
    }


def build_summary(
    *,
    requests: Sequence[dict],
    samples: Sequence[dict],
    canary: Sequence[dict],
    incidents: Sequence[dict],
    started_at: float,
    steady_start: float,
    ended_at: float,
    replica_count: int,
    coverage_targets: Optional[dict] = None,
    history: Optional[dict] = None,
    scenario: Optional[dict] = None,
    prior_summaries: Sequence[dict] = (),
    segments: Optional[Sequence[dict]] = None,
    overload_error_budget: float = 0.01,
    bpoints: Sequence[dict] = (),
    benchmark=None,
) -> dict:
    """Judge a soak run.

    Args:
        requests: Load request records.
        samples: Observer samples (replica rows, host rows, API errors).
        canary: Canary records.
        incidents: Incident records written by the observer.
        started_at: Load start, in epoch seconds.
        steady_start: First epoch second of the steady state.
        ended_at: Load end, in epoch seconds.
        replica_count: Replicas the scenario asked to deploy.
        coverage_targets: Engine states the load has to reach (see
            ``coverage_summary``); None judges without them.
        history: Per-replica series from the model metrics API, or None.
        scenario: Settings the run was judged with, kept with the summary
            so earlier runs with the same settings can be added up.
        prior_summaries: Summaries of earlier runs.
        segments: The driver's load segment records; records that hold an
            overload segment switch the request-failure contract from the
            whole steady state at zero tolerance to the per-segment
            criteria, and their drain windows are left out of the
            coverage reads. Without any overload record the run keeps the
            zero-tolerance criterion even when the profile meant to have
            one — the budget must be earned by records, not assumed.
        overload_error_budget: Unexpected failure rate the overload
            segment may answer with (``soak.overload_error_budget``).
        bpoints: The Benchmark point records (``bpoints.jsonl``); empty
            judges without the degradation section.
        benchmark: The ``soak.benchmark`` config the points ran with.

    Returns:
        Run statistics, the hard criteria, the soft findings, the coverage
        and the exposure, and the verdict: FAIL when a hard criterion
        fails; INCONCLUSIVE when none does but the load did not reach, or
        could not be shown to reach, a coverage target, or a criterion
        could not be decided; PASS otherwise.
    """
    segments = list(segments or [])
    windows = {
        kind: _windows(segments, kind)
        for kind in (DRAIN, BASELINE, OVERLOAD, RECOVERY, "burst")
    }
    instances = aggregate_instances(samples, steady_start)
    hours = hourly_buckets(requests, steady_start)
    canary_stats = canary_summary(
        canary, steady_start, overload_windows=windows[OVERLOAD]
    )
    steady_failures, all_failures = _failures(requests, steady_start)
    steady_requests = sum(hour["requests"] for hour in hours)
    segmented = _segments_context(
        segments, requests, steady_start, overload_error_budget
    )
    criteria = _hard_criteria(
        instances,
        steady_requests,
        steady_failures,
        canary_stats,
        segmented=segmented,
        samples=samples,
        steady_start=steady_start,
    )
    judged = bpoints_summary(bpoints, benchmark) if bpoints else None
    if judged is not None:
        criteria += _bpoint_criteria(judged, benchmark)
    engine = engine_metrics(samples, steady_start, exclude=windows[DRAIN])
    memory = memory_trend(samples, steady_start)
    coverage = (
        coverage_summary(
            targets=coverage_targets,
            history=history,
            engine=engine,
            instances=instances,
            samples=samples,
            steady_start=steady_start,
            segment_windows=windows,
            ended_at=ended_at,
        )
        if coverage_targets is not None
        else None
    )
    exposure = exposure_summary(
        requests=requests,
        instances=instances,
        engine=engine,
        steady_start=steady_start,
        ended_at=ended_at,
    )
    conformance = anomaly_conformance(requests, steady_start)
    failed = any(criterion["passed"] is False for criterion in criteria)
    undetermined = any(criterion["passed"] is None for criterion in criteria)
    covered = coverage is None or coverage["status"] in ("met", "off")
    verdict = (
        "FAIL"
        if failed
        else ("PASS" if covered and not undetermined else "INCONCLUSIVE")
    )

    reasons = Counter(incident.get("reason") for incident in incidents)
    return {
        "verdict": verdict,
        "started_at": _iso(started_at),
        "steady_start": _iso(steady_start),
        "ended_at": _iso(ended_at),
        "duration_s": round(ended_at - started_at),
        "warmup_s": round(steady_start - started_at),
        "steady_s": round(max(0.0, ended_at - steady_start)),
        "replicas_requested": replica_count,
        "replicas_seen": len(instances),
        "scenario": scenario,
        "requests": {
            "total": len(requests),
            "steady": steady_requests,
            "failures_all": dict(all_failures),
            "failures_steady": dict(steady_failures),
        },
        "criteria": criteria,
        "soft_findings": _soft_findings(hours, memory, conformance, judged),
        "coverage": coverage,
        "exposure": exposure,
        "cumulative": cumulative_exposure(
            [
                *prior_summaries,
                {
                    "scenario": scenario,
                    "verdict": verdict,
                    "exposure": exposure,
                },
            ],
            scenario,
        ),
        "canary": canary_stats,
        "anomaly_conformance": conformance,
        "bpoints": judged,
        "segments": _segments_summary(segmented),
        "instances": {
            entry["name"]: {k: v for k, v in entry.items() if k not in ("id", "name")}
            for entry in sorted(instances.values(), key=lambda e: e["name"] or "")
        },
        "memory": memory,
        "hourly": hours,
        "incidents": dict(reasons),
    }


def _segments_summary(segmented: Optional[dict]) -> Optional[dict]:
    """The per-segment slice of the requests, for the verdict's segment
    table; None when the run had no overload segment to slice by."""
    if segmented is None:
        return None
    by_kind = {
        kind: {"requests": entry["requests"], "failures": dict(entry["failures"])}
        for kind, entry in segmented["by_kind"].items()
    }
    recovery = None
    if RECOVERY in segmented["by_kind"]:
        baseline = segmented["by_kind"].get(BASELINE) or {"latencies": []}
        baseline_p99 = percentile(baseline["latencies"], 99)
        recovery_p99 = percentile(segmented["by_kind"][RECOVERY]["latencies"], 99)
        enough = (
            len(baseline["latencies"]) >= RECOVERY_MIN_SAMPLES
            and len(segmented["by_kind"][RECOVERY]["latencies"]) >= RECOVERY_MIN_SAMPLES
        )
        recovery = {
            "baseline_p99_ms": baseline_p99,
            "recovery_p99_ms": recovery_p99,
            "multiple": (
                _rounded(recovery_p99 / baseline_p99, 2)
                if enough and baseline_p99
                else None
            ),
            "limit_multiple": RECOVERY_P99_MULTIPLE,
        }
    return {
        "by_kind": by_kind,
        "overload_budget_pct": _rounded(100 * segmented["budget"], 3),
        "recovery": recovery,
    }


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def _format_duration(seconds: float) -> str:
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _format_offset(offset_s: float) -> str:
    hours, rem = divmod(int(offset_s), 3600)
    return f"{hours}h{rem // 60:02d}m"


_COVERAGE_TARGETS = {
    "kv_usage_peak": "KV cache usage of at least {target}% on every replica",
    "preemptions": "at least {target} preempted request on every replica",
    "inflight_peak": "at least {target} requests in flight on all replicas at once",
    "overload_preemptions": (
        "at least {target} request preempted across the replicas during "
        "the overload segments"
    ),
    "overload_waiting": (
        "overload waiting peak of at least {target}x the baseline waiting peak"
    ),
    "burst_queued": "a queue built by every burst that drained after it",
    "prefix_hit_rate": "prefix cache hit rate of at least {target}%",
}
_CHECK_RESULT = {"met": "met", "missed": "MISSED", "unknown": "UNKNOWN", "off": "off"}
_CHECK_SOURCE = {
    "model_metrics_api": "model metrics API",
    "worker_exporter": "worker metrics exporter",
}
_CRITERION_RESULT = {True: "pass", False: "FAIL", None: "UNKNOWN"}


def _number(value) -> str:
    """A reading for the verdict: one decimal at most, and no trailing
    ``.0`` on a whole number."""
    return f"{round(value, 1):g}" if isinstance(value, float) else str(value)


def _range(values) -> str:
    present = [value for value in values if value is not None]
    if not present:
        return "not read"
    low, high = min(present), max(present)
    low, high = _number(low), _number(high)
    return low if low == high else f"{low}–{high}"


def _achieved(check: dict) -> str:
    if "growth" in check:
        return (
            f"{_number(check['growth'])} preempted during the overload segments"
            if check["growth"] is not None
            else "not read"
        )
    if "multiple" in check:
        if check["multiple"] is None:
            return "not read"
        return (
            f"peak {_number(check['multiple'])}x baseline "
            f"({_number(check['overload_peak'])} waiting over "
            f"{_number(check['baseline_peak'])})"
        )
    if "bursts" in check:
        bursts = check["bursts"]
        if not bursts:
            return "no burst segment in the records"
        queued = sum(1 for burst in bursts if burst["queued"])
        drained = sum(1 for burst in bursts if burst["drained"])
        return f"{queued} of {len(bursts)} bursts queued, {drained} drained after"
    if "rate_pct" in check:
        return (
            f"{_number(check['rate_pct'])}% of {_number(check['queries'])} queries"
            if check["rate_pct"] is not None
            else "counters not read"
        )
    if "peak" in check:
        return (
            f"peak {_number(check['peak'])} requests"
            if check["peak"] is not None
            else "not read"
        )
    values = list(check["per_replica"].values())
    if check["unit"] == "percent":
        return f"lowest replica peak {_range([check['worst']])}%, replicas {_range(values)}%"
    reached = sum(value is not None and value > 0 for value in values)
    return f"{reached} of {len(values)} replicas, {check['total']} preempted in all"


def _coverage_lines(coverage: dict) -> List[str]:
    if not coverage:
        return []
    lines = [
        "",
        "## Coverage",
        "",
        "| Target | Result | Achieved | Read from |",
        "|---|---|---|---|",
    ]
    for name, check in coverage["checks"].items():
        lines.append(
            f"| {_COVERAGE_TARGETS[name].format(target=_number(check['target']))} "
            f"| {_CHECK_RESULT[check['status']]} | {_achieved(check)} "
            f"| {_CHECK_SOURCE.get(check.get('source'), 'nothing')} |"
        )
    open_ = [
        name for name, check in coverage["checks"].items() if check["status"] != "met"
    ]
    if coverage["status"] in ("missed", "unknown"):
        lines += [
            "",
            "No hard criterion failed, but the result covers only what the load "
            "reached: "
            + "; ".join(
                f"{name} {_CHECK_RESULT[coverage['checks'][name]['status']].lower()}"
                for name in open_
                if coverage["checks"][name]["status"] in ("missed", "unknown")
            )
            + ". The run is INCONCLUSIVE until these are met.",
        ]
    return lines


def _exposure_lines(summary: dict) -> List[str]:
    exposure = summary["exposure"]
    bound = exposure["crash_rate_upper_95"]
    served = exposure["engine_served"]
    lines = [
        "",
        "## Exposure",
        "",
        f"- Replicas x steady time: {exposure['replicas']} x "
        f"{exposure['hours_per_replica']} h = {exposure['replica_hours']} replica-hours",
        f"- Restarts seen: {exposure['restart_events']}"
        + (
            f"; with none, the crash rate per replica-hour is below "
            f"{bound['per_replica_hour']}% at 95% confidence "
            f"({bound[f'per_{NIGHT_HOURS}_replica_hours']}% per {NIGHT_HOURS} "
            "replica-hours)"
            if bound
            else "; no crash rate is ruled out by a run with a restart"
        ),
        *(
            [
                "- Restarted replicas (count, last restart by the server's "
                "record): "
                + ", ".join(
                    f"{r['replica']} ({r['restart_count']}, {r['last_restart_time']})"
                    for r in exposure["restarts"]
                )
            ]
            if exposure["restarts"]
            else []
        ),
        f"- Steady-state requests: {exposure['requests_steady']} by the load driver, "
        + (
            f"{served['request_success_total']} finished by the engines; tokens in/out "
            f"by the engines: {served['prompt_tokens_total']} / "
            f"{served['generation_tokens_total']}"
            if served["request_success_total"] is not None
            else "not counted by the engines"
        ),
    ]
    cumulative = summary["cumulative"]
    if cumulative["runs"] > 1:
        bound = cumulative["crash_rate_upper_95"]
        lines.append(
            f"- Runs of this scenario without a restart, this one included: "
            f"{cumulative['runs']}, {cumulative['replica_hours']} replica-hours; "
            f"crash rate per replica-hour below {bound['per_replica_hour']}% at 95% "
            f"confidence ({bound[f'per_{NIGHT_HOURS}_replica_hours']}% per "
            f"{NIGHT_HOURS} replica-hours); runs with a restart: "
            f"{cumulative['runs_with_restarts']}"
        )
    return lines


def _segment_lines(summary: dict) -> List[str]:
    """The per-segment request table of an overload/recovery run."""
    segments = summary.get("segments")
    if not segments:
        return []
    lines = [
        "",
        "## Load segments",
        "",
        "| Segment | Requests | Unexpected failures |",
        "|---|---|---|",
    ]
    for kind in sorted(segments["by_kind"]):
        entry = segments["by_kind"][kind]
        failures = entry["failures"]
        note = "none" if not failures else f"{sum(failures.values())} {failures}"
        if kind == OVERLOAD:
            note += f" (budget {segments['overload_budget_pct']}%)"
        lines.append(f"| {kind or 'unsegmented'} | {entry['requests']} | {note} |")
    recovery = segments.get("recovery")
    if recovery:
        lines.append("")
        if recovery["multiple"] is not None:
            lines.append(
                f"- Recovery p99 {recovery['recovery_p99_ms']}ms against the "
                f"pre-overload baseline {recovery['baseline_p99_ms']}ms = "
                f"{recovery['multiple']}x (limit {recovery['limit_multiple']}x)"
            )
        else:
            lines.append(
                "- Recovery p99 not judged: too few successful requests in "
                "the baseline or the recovery segment"
            )
    return lines


def _bpoints_lines(summary: dict) -> List[str]:
    """The Benchmark point series and its degradation verdict."""
    judged = summary.get("bpoints")
    if not judged:
        return []
    lines = [
        "",
        "## Benchmark points",
        "",
        "| Point | Valid | thr tok/s | thr vs B0 | p95 TTFT vs B0 "
        "| p95 TPOT vs B0 | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in judged["points"]:
        metrics = entry["metrics"]
        ratios = entry["ratios"] or {}

        def ratio(name, ratios=ratios):
            value = ratios.get(name)
            return f"{value:.3f}x" if value is not None else "-"

        notes = []
        if entry["invalid_reason"]:
            notes.append(entry["invalid_reason"])
        if entry["retest_of"]:
            notes.append(f"retest of {entry['retest_of']}")
        if entry["generator_colocated"]:
            notes.append("generator colocated, soft only")
        if entry["neighbors"]:
            notes.append(f"neighbors {', '.join(entry['neighbors'])}, soft only")
        if entry["soft_breaches"]:
            notes.append("soft: " + ",".join(entry["soft_breaches"]))
        if entry["hard_breaches"]:
            notes.append("hard: " + ",".join(entry["hard_breaches"]))
        throughput = metrics.get("tokens_per_second_mean")
        lines.append(
            f"| {entry['label']} | {'yes' if entry['valid'] else 'NO'} "
            f"| {_number(throughput) if throughput is not None else '-'} "
            f"| {ratio('throughput')} | {ratio('ttft')} | {ratio('tpot')} "
            f"| {'; '.join(notes) or '-'} |"
        )
    detail = {
        "clean": "no point degraded",
        "soft": f"soft degradation at {', '.join(judged['soft_or_worse'])}",
        "hard": (f"HARD degradation confirmed ({', '.join(judged['hard_confirmed'])})"),
        "inconclusive": ("too few valid points, or no valid B0, to judge degradation"),
    }[judged["status"]]
    lines += ["", f"- Degradation: {judged['status']} — {detail}"]
    if judged["benchmark_errors"]:
        lines.append(
            f"- Errored requests inside completed points: "
            f"{judged['benchmark_errors']}"
        )
    if judged["slo_violations"]:
        lines.append(f"- SLO violations: {judged['slo_violations']}")
    if judged["unmeasured_slo"]:
        lines.append(
            f"- SLO keys the series does not carry: {judged['unmeasured_slo']}"
        )
    return lines


def _anomaly_lines(summary: dict) -> List[str]:
    """How each injected request class was answered."""
    conformance = summary.get("anomaly_conformance") or {}
    if not conformance:
        return []
    lines = [
        "",
        "## Anomaly conformance",
        "",
        "| Class | Drawn | Conforming | Diverging outcomes |",
        "|---|---|---|---|",
    ]
    for anomaly, entry in conformance.items():
        rate = (
            f"{entry['rate_pct']}%" if entry["rate_pct"] is not None else "few samples"
        )
        diverging = {
            outcome: count
            for outcome, count in entry["outcomes"].items()
            if outcome not in ANOMALY_CONTRACTS.get(anomaly, ())
        }
        lines.append(f"| {anomaly} | {entry['drawn']} | {rate} | {diverging or '-'} |")
    return lines


def render_verdict(summary: dict) -> str:
    """Render a summary as the markdown verdict attached to the report."""
    lines = [
        f"# Engine soak: {summary['verdict']}",
        "",
        f"- Run: {summary['started_at']} to {summary['ended_at']} "
        f"({_format_duration(summary['duration_s'])}, warmup "
        f"{_format_duration(summary['warmup_s'])})",
        f"- Replicas: {summary['replicas_seen']} seen of "
        f"{summary['replicas_requested']} requested",
        f"- Steady-state requests: {summary['requests']['steady']}, "
        f"failures: {summary['requests']['failures_steady'] or 'none'}",
        "",
        "## Hard criteria",
        "",
        "| Criterion | Result | Value |",
        "|---|---|---|",
    ]
    for criterion in summary["criteria"]:
        lines.append(
            f"| {criterion['name']} | {_CRITERION_RESULT[criterion['passed']]} "
            f"| {criterion['detail']}: {_short(criterion['value'])} |"
        )
    lines += _segment_lines(summary)
    lines += _coverage_lines(summary.get("coverage"))
    lines += _bpoints_lines(summary)
    lines += _exposure_lines(summary)
    lines += [
        "",
        "## Soft findings",
        "",
        "| Finding | Result | Value (threshold) |",
        "|---|---|---|",
    ]
    for finding in summary["soft_findings"]:
        lines.append(
            f"| {finding['name']} | {'ok' if finding['passed'] else 'LOOK'} "
            f"| {_short(finding['value'])} ({finding['threshold']}) |"
        )
    lines += _anomaly_lines(summary)
    lines += [
        "",
        "## Hourly (steady state)",
        "",
        "| Hour | Requests | Success % | p50 TTFT ms | p99 TTFT ms "
        "| p50 latency ms | p99 latency ms | out tok/s | Failures |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for hour in summary["hourly"]:
        lines.append(
            f"| {_format_offset(hour['start_offset_s'])} | {hour['requests']} "
            f"| {hour['success_rate']} | {hour['p50_ttft_ms']} | {hour['p99_ttft_ms']} "
            f"| {hour['p50_latency_ms']} | {hour['p99_latency_ms']} "
            f"| {hour['output_tokens_per_s']} | {hour['failure_kinds'] or ''} |"
        )
    if summary["incidents"]:
        lines += ["", "## Incidents by reason", ""]
        lines += [
            f"- {reason}: {count}" for reason, count in summary["incidents"].items()
        ]
    lines.append("")
    return "\n".join(lines)


def _short(value) -> str:
    text = str(value)
    return text if len(text) <= 160 else text[:157] + "..."
