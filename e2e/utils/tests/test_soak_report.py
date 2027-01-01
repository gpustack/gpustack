"""Unit tests for the engine soak analysis.

The verdict is what an overnight run is read by, so every condition it
claims to catch is checked to fail it, and everything that is not a
finding is checked not to: failures inside the warmup, invalid requests
answered with 4xx, client aborts, and canary prompts the model already
misses in the baseline.

Run with ``uv run pytest e2e/utils/tests`` (no server needed).
"""

import copy
import math
import random

import pytest

from e2e.utils.client import GPUStackClientError
from e2e.utils.config import SoakBenchmarkConfig, parse_duration
from e2e.utils.coverage import FULL_RANGE, fetch_history, parse_exporter
from e2e.utils.load import CANARY_PROMPTS, SHORT_PROMPTS, answer_matches, build_prompt
from e2e.utils.observe import InstanceObserver, run_containers, to_mib
from e2e.utils.soak_report import (
    build_summary,
    canary_summary,
    coverage_summary,
    cumulative_exposure,
    engine_metrics,
    exposure_summary,
    failure_kind,
    hourly_buckets,
    percentile,
    render_verdict,
)

T0 = 1_700_000_000.0
STEADY = T0 + 100
END = T0 + 420
SAMPLE_TIMES = [T0 + 10 + 30 * k for k in range(14)]


def _request(started_at, **overrides) -> dict:
    record = {
        "started_at": started_at,
        "worker": 0,
        "kind": "short",
        "stream": True,
        "aborted": False,
        "expected_client_error": False,
        "status": 200,
        "error": "",
        "ttft_ms": 40.0,
        "latency_ms": 300.0,
        "completion_tokens": 40,
    }
    record.update(overrides)
    return record


def _requests():
    return [_request(T0 + 2 * i) for i in range(200)]


def _samples(restart=lambda k: 0, probe=lambda k: True, state="running", engine=None):
    """Replica samples for one replica, two per minute, plus host rows.
    ``engine`` maps a sample index to the replica's engine reading."""
    rows = []
    for k, ts in enumerate(SAMPLE_TIMES):
        instance = {
            "id": 1,
            "name": "a",
            "state": state if ts >= STEADY else "running",
            "restart_count": restart(k),
            "probe_ok": probe(k),
            "probe_correct": True,
        }
        if engine is not None:
            instance["engine"] = engine(k)
        rows.append({"ts": ts, "type": "instances", "instances": [instance]})
        if k % 2 == 0:
            rows.append(
                {
                    "ts": ts,
                    "type": "host",
                    "containers": {"a-run-0": 2000.0},
                    "gpus": {"0": {"memory_used_mib": 5000.0}},
                }
            )
    return rows


def _canary(misses=lambda index, ts: False):
    records = []
    for k in range(12):
        for index, (kind, _prompt, expected) in enumerate(CANARY_PROMPTS):
            missed = misses(index, T0 + 5 + 35 * k)
            records.append(
                {
                    "started_at": T0 + 5 + 35 * k,
                    "prompt_index": index,
                    "kind": kind,
                    "expected": expected,
                    "actual": "nope" if missed else expected,
                    "ok": not missed,
                }
            )
    return records


def _summary(**overrides) -> dict:
    """Judge a clean default run with the given inputs replaced."""
    arguments = {
        "requests": _requests(),
        "samples": _samples(),
        "canary": _canary(),
        "incidents": [],
        "started_at": T0,
        "steady_start": STEADY,
        "ended_at": END,
        "replica_count": 1,
    }
    arguments.update(overrides)
    return build_summary(**arguments)


def _judge(**overrides):
    summary = _summary(**overrides)
    failed = [c["name"] for c in summary["criteria"] if not c["passed"]]
    return summary["verdict"], failed


def test_clean_run_passes():
    assert _judge() == ("PASS", [])


@pytest.mark.parametrize(
    "restart",
    [
        pytest.param(lambda k: 1 if k >= 8 else 0, id="restart-persists"),
        # A count that returns to its first value means the replica's
        # workload was recreated; comparing only the first and last sample
        # would miss it.
        pytest.param(lambda k: 1 if k in (8, 9) else 0, id="count-rises-then-drops"),
        pytest.param(lambda k: 1 if k >= 1 else 0, id="restart-during-warmup"),
    ],
)
def test_restart_fails_the_run(restart):
    assert _judge(samples=_samples(restart=restart)) == (
        "FAIL",
        ["restart_count_unchanged"],
    )


def test_probe_failure_in_steady_state_fails():
    verdict, failed = _judge(samples=_samples(probe=lambda k: k < 4))
    assert (verdict, failed) == ("FAIL", ["direct_probe_succeeds"])


def test_probe_failure_inside_warmup_passes():
    assert _judge(samples=_samples(probe=lambda k: k >= 3)) == ("PASS", [])


@pytest.mark.parametrize(
    "error, status",
    [("http_5xx", 503), ("timeout", 0), ("transport_error", 0), ("http_4xx", 400)],
)
def test_request_failure_in_steady_state_fails(error, status):
    failing = _request(T0 + 300, error=error, status=status)
    verdict, failed = _judge(requests=_requests() + [failing])
    assert (verdict, failed) == ("FAIL", ["no_unexpected_request_failures"])


def test_failures_inside_warmup_pass():
    warmup = [
        _request(T0 + 50, error="http_4xx", status=400),
        _request(T0 + 60, error="http_5xx", status=500),
    ]
    assert _judge(requests=_requests() + warmup) == ("PASS", [])


def test_no_steady_traffic_fails():
    requests = [r for r in _requests() if r["started_at"] < STEADY]
    verdict, failed = _judge(requests=requests)
    assert (verdict, failed) == ("FAIL", ["no_unexpected_request_failures"])


def test_canary_miss_in_steady_state_fails():
    misses = lambda index, ts: ts > STEADY  # noqa: E731
    verdict, failed = _judge(canary=_canary(misses))
    assert (verdict, failed) == ("FAIL", ["answers_stay_correct"])


def test_prompt_missed_in_baseline_is_not_judged():
    # The model gets this prompt wrong from the start: a later miss says
    # nothing about the serving path.
    assert _judge(canary=_canary(lambda index, ts: index == 0)) == ("PASS", [])


@pytest.mark.parametrize("kept", ["none", "warmup-only"])
def test_missing_steady_canary_fails(kept):
    records = _canary()
    if kept == "none":
        records = []
    elif kept == "warmup-only":
        records = [r for r in records if r["started_at"] < STEADY]
    verdict, failed = _judge(canary=records)
    assert (verdict, failed) == ("FAIL", ["answers_stay_correct"])


def test_non_running_state_in_steady_state_fails():
    verdict, failed = _judge(samples=_samples(state="error"))
    assert (verdict, failed) == ("FAIL", ["replicas_stay_running"])


def test_missing_samples_fail():
    verdict, failed = _judge(samples=[])
    assert verdict == "FAIL"
    assert set(failed) == {"restart_count_unchanged", "direct_probe_succeeds"}


def test_summary_keeps_input_records_untouched():
    samples = _samples()
    original = copy.deepcopy(samples)
    build_summary(
        requests=_requests(),
        samples=samples,
        canary=_canary(),
        incidents=[],
        started_at=T0,
        steady_start=STEADY,
        ended_at=END,
        replica_count=1,
    )
    assert samples == original


@pytest.mark.parametrize(
    "error, expected_client_error, kind",
    [
        ("", False, None),
        ("aborted", False, None),
        ("http_4xx", True, None),
        ("http_4xx", False, "unexpected_4xx"),
        ("http_5xx", False, "http_5xx"),
        ("stream_broken", False, "stream_broken"),
    ],
)
def test_failure_kind(error, expected_client_error, kind):
    assert (
        failure_kind({"error": error, "expected_client_error": expected_client_error})
        == kind
    )


def test_hourly_buckets_exclude_warmup_and_split_failures():
    requests = _requests()[:100] + [_request(T0 + 500, error="http_5xx", status=502)]
    # The first 50 records fall inside the warmup (T0 .. T0+98).
    buckets = hourly_buckets(requests, STEADY)
    assert [b["index"] for b in buckets] == [0]
    assert buckets[0]["requests"] == 51
    assert buckets[0]["failure_kinds"] == {"http_5xx": 1}


def test_percentile_is_nearest_rank():
    assert percentile([], 99) is None
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([1, 2, 3, 4], 99) == 4


@pytest.mark.parametrize(
    "text, mib",
    [
        ("396", 396.0),
        ("512MiB", 512.0),
        ("1.2GiB", 1228.8),
        ("2048KiB", 2.0),
        ("x", None),
    ],
)
def test_to_mib(text, mib):
    assert to_mib(text) == mib


def test_parse_host_sample():
    output = (
        "a-run-0\t1.234GiB / 62.1GiB\n"
        "---GPU\n0, 396, 12, 38, 25.1\n"
        "---MEM\nMem: 62600 3000 53000 0 6000 59000\n"
        "---DISK\n/dev/x 1900000M 1400000M 339000M 81% /\n"
        "---LOAD\n0.05 0.13 0.20 1/1234 5678\n"
    )
    row = InstanceObserver._parse_host(output)
    assert row["containers"] == {"a-run-0": 1263.6}
    assert row["gpus"]["0"]["memory_used_mib"] == 396.0
    # available is the last column, not buff/cache
    assert row["mem_available_mib"] == 59000
    assert row["disk_avail_mib"] == 339000.0
    assert row["load1"] == 0.05


@pytest.mark.parametrize(
    "text, seconds",
    [("90s", 90), ("20m", 1200), ("10h", 36000), ("1h30m", 5400), (" 2H ", 7200)],
)
def test_parse_duration(text, seconds):
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "10", "10x", "h", "1d"])
def test_parse_duration_rejects(text):
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize(
    "kind, actual, expected, ok",
    [
        ("copy", '"falcon 4177 quartz."', "falcon 4177 quartz", True),
        ("copy", "Falcon 4178 quartz", "falcon 4177 quartz", False),
        ("arithmetic", "17 + 26 = 43", "43", True),
        (
            "arithmetic",
            "84 divided by 4 is 21.  \n\nSo, the answer is **21**.",
            "21",
            True,
        ),
        ("arithmetic", "The answer is 1,000.", "1000", True),
        ("arithmetic", "17 + 26 = 44", "43", False),
        ("arithmetic", "I cannot answer that.", "43", False),
    ],
)
def test_answer_matches(kind, actual, expected, ok):
    assert answer_matches(kind, actual, expected) is ok


def test_long_output_prompts_do_not_draw_short_questions():
    rng = random.Random(3)
    prompts = {build_prompt(rng, 64, "long_output") for _ in range(40)}
    assert prompts
    assert not prompts & set(SHORT_PROMPTS)


# Coverage targets for one replica: KV 85 percent full, one preemption, two
# requests in flight
TARGETS = {"kv_usage_peak": 85, "preemptions": 1, "inflight": 2}


def _engine(
    kv=0.0, running=0, waiting=0, preemptions=0, requests=0, prompt=0, generation=0
) -> dict:
    """One reading of a replica's engine metrics."""
    return {
        "kv_cache_usage_ratio": kv,
        "num_requests_running": running,
        "num_requests_waiting": waiting,
        "request_preemptions_total": preemptions,
        "request_success_total": requests,
        "prompt_tokens_total": prompt,
        "generation_tokens_total": generation,
    }


def _pressured(k: int) -> dict:
    """A reading of a replica under the load the targets describe; the
    counters grow with the sample index."""
    return _engine(
        kv=0.9,
        running=2,
        preemptions=k,
        requests=10 * k,
        prompt=100 * k,
        generation=50 * k,
    )


def _with_second_replica(samples, name: str, engine) -> list:
    """The samples with a second replica added to every replica sample,
    its engine reading taken from ``engine(replica sample index)``; with
    ``engine`` None the second replica has no reading."""
    rows = copy.deepcopy(samples)
    for k, sample in enumerate(s for s in rows if s.get("type") == "instances"):
        second = dict(sample["instances"][0], id=2, name=name)
        second.pop("engine", None)
        if engine is not None:
            second["engine"] = engine(k)
        sample["instances"].append(second)
    return rows


def test_coverage_reached_passes():
    assert _judge(samples=_samples(engine=_pressured), coverage_targets=TARGETS) == (
        "PASS",
        [],
    )


def test_unreached_targets_are_named_and_make_the_run_inconclusive():
    summary = _summary(
        samples=_samples(engine=lambda k: _engine(kv=0.4, running=5, preemptions=0)),
        coverage_targets=TARGETS,
    )
    checks = summary["coverage"]["checks"]
    assert (summary["verdict"], summary["coverage"]["status"]) == (
        "INCONCLUSIVE",
        "missed",
    )
    assert checks["kv_usage_peak"]["status"] == "missed"
    assert checks["kv_usage_peak"]["worst"] == 40.0
    assert checks["preemptions"]["status"] == "missed"
    assert checks["inflight_peak"]["status"] == "met"


@pytest.mark.parametrize(
    "engine, target",
    [
        pytest.param(
            lambda k: _engine(kv=0.9, running=5, preemptions=0), "preemptions"
        ),
        pytest.param(
            lambda k: _engine(kv=0.9, running=1, preemptions=k), "inflight_peak"
        ),
    ],
)
def test_one_target_short_of_its_value_is_missed(engine, target):
    summary = _summary(samples=_samples(engine=engine), coverage_targets=TARGETS)
    assert summary["verdict"] == "INCONCLUSIVE"
    assert summary["coverage"]["checks"][target]["status"] == "missed"
    # The segment targets are off in this scenario, so nothing besides the
    # short one may be missed or unknown.
    assert [
        name
        for name, check in summary["coverage"]["checks"].items()
        if check["status"] not in ("met", "off")
    ] == [target]


def test_targets_not_read_are_unknown_not_met():
    summary = _summary(coverage_targets=TARGETS)
    assert (summary["verdict"], summary["coverage"]["status"]) == (
        "INCONCLUSIVE",
        "unknown",
    )
    checks = summary["coverage"]["checks"]
    assert all(
        checks[name]["status"] == "unknown"
        for name in ("kv_usage_peak", "preemptions", "inflight_peak")
    )
    # The segment targets default to off, not unknown: a run that never
    # configured them has nothing unread.
    assert all(
        checks[name]["status"] == "off"
        for name in (
            "overload_preemptions",
            "overload_waiting",
            "burst_queued",
            "prefix_hit_rate",
        )
    )


def test_hard_failure_outranks_inconclusive():
    restarted = _samples(restart=lambda k: 1 if k >= 8 else 0)
    assert _judge(samples=restarted, coverage_targets=TARGETS) == (
        "FAIL",
        ["restart_count_unchanged"],
    )


def test_targets_switched_off_pass_without_readings():
    off = {"kv_usage_peak": 0, "preemptions": 0, "inflight": 0}
    summary = _summary(coverage_targets=off)
    assert (summary["verdict"], summary["coverage"]["status"]) == ("PASS", "off")


def test_history_stands_over_the_observer_reading():
    history = {
        "source": "model_metrics_api",
        "step": 15,
        "series": {"kv_usage": {"a": [[T0, 95.0]]}},
        "status": {},
    }
    summary = _summary(
        samples=_samples(engine=lambda k: _engine(kv=0.4, running=5, preemptions=k)),
        coverage_targets=TARGETS,
        history=history,
    )
    check = summary["coverage"]["checks"]["kv_usage_peak"]
    assert (check["status"], check["worst"], check["source"]) == (
        "met",
        95.0,
        "model_metrics_api",
    )


def test_replica_read_nowhere_leaves_its_target_unknown():
    history = {"series": {"kv_usage": {"a": [[T0, 95.0]]}}}
    samples = _with_second_replica(
        _samples(engine=lambda k: _engine(kv=0.9, running=2, preemptions=k)),
        "b",
        engine=None,
    )
    summary = _summary(samples=samples, coverage_targets=TARGETS, history=history)
    kv = summary["coverage"]["checks"]["kv_usage_peak"]
    assert (kv["status"], kv["per_replica"]) == (
        "unknown",
        {"a": 95.0, "b": None},
    )


def test_inflight_peak_sums_every_replica_at_one_time():
    history = {
        "series": {
            "running_requests": {
                "a": [[T0, 3.0], [T0 + 15, 1.0]],
                "b": [[T0, 2.0], [T0 + 15, 4.0]],
            },
            "waiting_requests": {
                "a": [[T0, 0.0], [T0 + 15, 1.0]],
                "b": [[T0, 1.0], [T0 + 15, 0.0]],
            },
        }
    }
    instances = {1: {"id": 1, "name": "a"}, 2: {"id": 2, "name": "b"}}
    check = coverage_summary(
        targets={"inflight": 5},
        history=history,
        engine={"replicas": {}, "inflight": []},
        instances=instances,
    )["checks"]["inflight_peak"]
    assert (check["peak"], check["status"], check["source"]) == (
        6.0,
        "met",
        "model_metrics_api",
    )


def test_engine_counters_grow_and_gauges_peak_over_the_steady_state():
    metrics = engine_metrics(_samples(engine=_pressured), STEADY)["replicas"][1]
    assert metrics["counters"] == {
        "request_preemptions_total": 10,
        "request_success_total": 100,
        "prompt_tokens_total": 1000,
        "generation_tokens_total": 500,
    }
    assert metrics["peak"] == {
        "kv_cache_usage_ratio": 0.9,
        "num_requests_running": 2,
        "num_requests_waiting": 0,
    }


def test_counter_reset_by_a_restart_is_no_growth():
    def engine(k):
        return _engine(requests=5 if k < 8 else 1)

    counters = engine_metrics(_samples(engine=engine), STEADY)["replicas"][1][
        "counters"
    ]
    assert counters["request_success_total"] is None


def test_inflight_counts_only_samples_on_which_every_replica_reported():
    samples = _with_second_replica(
        _samples(engine=lambda k: _engine(running=2)),
        "b",
        engine=lambda k: _engine(running=3) if k % 2 else None,
    )
    # The steady state starts at sample 3; on its even samples replica b
    # has no reading, so the sum over the replicas would not be the load
    inflight = engine_metrics(samples, STEADY)["inflight"]
    assert [value for _, value in inflight] == [5] * 6


def test_exposure_counts_replica_hours_and_bounds_the_crash_rate():
    counters = {
        "request_success_total": 100,
        "prompt_tokens_total": 1000,
        "generation_tokens_total": 500,
    }
    exposure = exposure_summary(
        requests=_requests(),
        instances={1: {"restart_count_values": [0]}},
        engine={"replicas": {1: {"counters": counters}}},
        steady_start=STEADY,
        ended_at=END,
    )
    hours = (END - STEADY) / 3600
    assert exposure["replica_hours"] == round(hours, 2)
    assert exposure["crash_rate_upper_95"]["per_replica_hour"] == round(
        100 * math.log(20) / hours, 1
    )
    assert exposure["engine_served"] == counters


def test_exposure_bounds_nothing_once_a_replica_restarted():
    exposure = exposure_summary(
        requests=_requests(),
        instances={1: {"restart_count_values": [0, 1]}},
        engine={"replicas": {}, "inflight": []},
        steady_start=STEADY,
        ended_at=END,
    )
    assert (exposure["restart_events"], exposure["crash_rate_upper_95"]) == (1, None)


def test_restarts_are_listed_with_the_servers_restart_time():
    samples = _samples(restart=lambda k: 1 if k >= 8 else 0)
    for sample in samples:
        for row in sample.get("instances", []):
            if row.get("restart_count"):
                row["last_restart_time"] = "2026-12-01T03:35:49Z"
    exposure = _summary(samples=samples)["exposure"]
    # The server's record of the restart, not the sample at which it was
    # first seen
    assert exposure["restarts"] == [
        {
            "replica": "a",
            "restart_count": 1,
            "last_restart_time": "2026-12-01T03:35:49Z",
        }
    ]
    assert "a (1, 2026-12-01T03:35:49Z)" in render_verdict(_summary(samples=samples))


def test_engine_served_is_read_only_from_every_replica():
    engine = {"replicas": {1: {"counters": {"request_success_total": 100}}}}
    exposure = exposure_summary(
        requests=_requests(),
        instances={1: {"restart_count_values": [0]}, 2: {"restart_count_values": [0]}},
        engine=engine,
        steady_start=STEADY,
        ended_at=END,
    )
    assert set(exposure["engine_served"].values()) == {None}


def test_cumulative_exposure_adds_the_restart_free_runs_of_the_scenario():
    scenario = {"replicas": 9}

    def run(replica_hours, events, verdict="PASS", settings=scenario):
        return {
            "scenario": settings,
            "verdict": verdict,
            "exposure": {"replica_hours": replica_hours, "restart_events": events},
        }

    cumulative = cumulative_exposure(
        [
            run(85.5, 0),
            run(2.0, 0, verdict="INCONCLUSIVE"),
            run(10.0, 1),
            run(50.0, 0, settings={"replicas": 1}),
            run(3.0, 0, verdict="FAIL"),
        ],
        scenario,
    )
    assert (cumulative["runs"], cumulative["replica_hours"]) == (2, 87.5)
    assert cumulative["runs_with_restarts"] == 1
    assert cumulative["crash_rate_upper_95"]["per_replica_hour"] == round(
        100 * math.log(20) / 87.5, 1
    )


def test_zero_event_bound_of_one_clean_night():
    # Nine replicas for 9.5 hours without a restart: ln(20) / 85.54 per
    # replica-hour, and what that makes of ten replica-hours
    summary = {
        "verdict": "PASS",
        "exposure": {"replica_hours": 85.54, "restart_events": 0},
    }
    bound = cumulative_exposure([summary], None)["crash_rate_upper_95"]
    assert (bound["per_replica_hour"], bound["per_10_replica_hours"]) == (3.5, 29.5)


def test_verdict_renders_coverage_and_exposure():
    clean = render_verdict(
        _summary(samples=_samples(engine=_pressured), coverage_targets=TARGETS)
    )
    short = render_verdict(_summary(coverage_targets=TARGETS))
    assert "# Engine soak: PASS" in clean
    assert "KV cache usage of at least 85% on every replica | met" in clean
    assert "Replicas x steady time: 1 x 0.09 h = 0.09 replica-hours" in clean
    assert "# Engine soak: INCONCLUSIVE" in short
    assert "| UNKNOWN |" in short and "The run is INCONCLUSIVE" in short


def test_parse_exporter_sums_series_per_replica():
    page = "\n".join(
        [
            "# HELP gpustack:request_success_total finished requests",
            'gpustack:request_success_total{finished_reason="stop",'
            'model_instance_name="a"} 3.0',
            'gpustack:request_success_total{finished_reason="length",'
            'model_instance_name="a"} 2.0',
            'gpustack:kv_cache_usage_ratio{model_instance_name="b",restart_count="0"} 0.25',
            "gpustack:kv_cache_usage_ratio{model_instance_name=\"a\"} 0.5 1700000000000",
            "gpustack:num_requests_running{worker_id=\"1\"} 7.0",
            'gpustack:other_total{model_instance_name="a"} 99.0',
            "gpustack:request_preemptions_total{model_instance_name=\"c\"} NaN",
        ]
    )
    assert parse_exporter(page) == {
        "a": {"request_success_total": 5.0, "kv_cache_usage_ratio": 0.5},
        "b": {"kv_cache_usage_ratio": 0.25},
    }


class _MetricsClient:
    """Stands in for the management API: records the ranges asked and
    answers what it is told to."""

    def __init__(self, answer=None):
        self.ranges = []
        self._answer = answer or (
            lambda params: _metrics_body({"a": [[params["start"], 1.0]]})
        )

    def get_model_metrics(self, model_id, **params):
        self.ranges.append((params["start"], params["end"]))
        result = self._answer(params)
        if isinstance(result, Exception):
            raise result
        return result


def _metrics_body(points_by_replica) -> dict:
    entry = {
        "status": "available",
        "series": [
            {"dimensions": {"model_instance_name": name}, "points": points}
            for name, points in points_by_replica.items()
        ],
    }
    return {
        "step": 15,
        "metrics": {
            metric: entry
            for metric in ("kv_usage", "running_requests", "waiting_requests")
        },
    }


def test_history_is_asked_in_ranges_no_longer_than_half_an_hour():
    client = _MetricsClient()
    history = fetch_history(client, 1, T0, T0 + 4000)
    # Three equal ranges, none longer than the finest resolution covers
    assert [end - start for start, end in client.ranges] == [1333, 1333, 1334]
    assert history["gaps"] == [] and history["step"] == 15
    assert history["series"]["kv_usage"]["a"]


def test_history_keeps_a_range_the_api_did_not_answer_as_a_gap():
    def answer(params):
        if params["start"] == T0 + 1333:
            raise GPUStackClientError("Request failed: 500", status_code=500)
        return _metrics_body({"a": [[params["start"], 1.0]]})

    history = fetch_history(_MetricsClient(answer), 1, T0, T0 + 4000)
    assert history["gaps"] == [[T0 + 1333, T0 + 2666]]
    assert [ts for ts, _ in history["series"]["kv_usage"]["a"]] == [T0, T0 + 2666]


def test_history_is_none_when_the_api_answers_nothing():
    client = _MetricsClient(
        lambda params: GPUStackClientError("Request failed: 404", status_code=404)
    )
    assert fetch_history(client, 1, T0, T0 + 4000) is None
    assert len(client.ranges) == 3


def test_history_point_shared_by_two_ranges_is_kept_once():
    def answer(params):
        return _metrics_body({"a": [[params["start"], 1.0], [params["end"], 2.0]]})

    history = fetch_history(_MetricsClient(answer), 1, T0, T0 + 4000)
    assert [ts for ts, _ in history["series"]["kv_usage"]["a"]] == [
        T0,
        T0 + 1333,
        T0 + 2666,
        T0 + 4000,
    ]
    assert FULL_RANGE == 1800


def test_run_containers_skip_the_pause_container():
    listed = "a-run-0\tUp\na-pause\tUp\nab-run-0\tUp\nother-run-0\tUp"
    assert run_containers(listed, "a") == ["a-run-0"]


@pytest.mark.parametrize(
    "error, anomaly, finish_reason, kind",
    [
        # an injected request answered by its contract is not a failure
        ("http_4xx", "empty_input", None, None),
        ("http_4xx", "bad_param_negative", None, None),
        ("http_4xx", "bad_param_type", None, None),
        ("timeout", "client_short_timeout", None, None),
        ("", "overlong_context", "length", None),
        # the route's documented 429 at a known cap is not a failure
        ("capped_429", "", None, None),
        # a contract breach is a real finding
        ("http_5xx", "empty_input", None, "http_5xx"),
        ("timeout", "bad_param_type", None, "timeout"),
        ("http_4xx", "client_short_timeout", None, "unexpected_4xx"),
    ],
)
def test_failure_kind_of_injected_requests(error, anomaly, finish_reason, kind):
    record = {"error": error, "anomaly": anomaly, "expected_client_error": False}
    if finish_reason:
        record["finish_reason"] = finish_reason
    assert failure_kind(record) == kind


# --- The overload/recovery segment contract --------------------------------
#
# The segment tests share one shape: a steady state that begins with a
# baseline segment, spends the middle over the ceiling and ends back at
# it, judged through the same build_summary an overnight run is.

SEG_BASE = T0 + 100.0
SEG_OVERLOAD_AT = SEG_BASE + 200.0
SEG_RECOVERY_AT = SEG_BASE + 500.0
SEG_END = SEG_BASE + 700.0


def _or_segments():
    """baseline / overload / recovery records of one overload_recovery run."""
    return [
        {
            "kind": "baseline",
            "started_at": SEG_BASE,
            "ended_at": SEG_OVERLOAD_AT,
            "concurrency": 4,
        },
        {
            "kind": "overload",
            "started_at": SEG_OVERLOAD_AT,
            "ended_at": SEG_RECOVERY_AT,
            "concurrency": 12,
        },
        {
            "kind": "recovery",
            "started_at": SEG_RECOVERY_AT,
            "ended_at": SEG_END,
            "concurrency": 4,
        },
    ]


def _segment_requests(
    baseline=60,
    overload=200,
    recovery=60,
    baseline_failures=0,
    overload_failures=0,
    recovery_failures=0,
    baseline_latency=100.0,
    recovery_latency=100.0,
    unsegmented_failures=0,
):
    """Steady-state requests spread over the three segments; the overload
    segment draws the largest count so a small failure count has a rate
    below the 1% budget."""
    requests = []

    def add(start, end, count, failures, latency):
        for index in range(count):
            started = start + (end - start) * index / max(1, count - 1)
            record = _request(started, latency_ms=latency, ttft_ms=latency / 3)
            if index < failures:
                record.update(error="http_5xx", status=503)
            requests.append(record)

    add(SEG_BASE, SEG_OVERLOAD_AT, baseline, baseline_failures, baseline_latency)
    add(SEG_OVERLOAD_AT, SEG_RECOVERY_AT, overload, overload_failures, 200.0)
    add(SEG_RECOVERY_AT, SEG_END, recovery, recovery_failures, recovery_latency)
    if unsegmented_failures:
        # Requests the segment records do not place must not vanish from
        # the verdict.
        add(SEG_END, SEG_END + 100, 20, unsegmented_failures, 100.0)
    return requests


def _segment_samples(times=None, preemptions=lambda ts: 0, waiting=lambda ts: 0):
    """One replica's samples over the segments, engine metrics attached."""
    if times is None:
        times = range(int(SEG_BASE) + 5, int(SEG_END), 30)
    return [
        {
            "ts": ts,
            "type": "instances",
            "instances": [
                {
                    "id": 1,
                    "name": "a",
                    "state": "running",
                    "restart_count": 0,
                    "probe_ok": True,
                    "probe_correct": True,
                    "engine": _engine(
                        kv=0.9,
                        running=2,
                        waiting=waiting(ts),
                        preemptions=preemptions(ts),
                    ),
                }
            ],
        }
        for ts in times
    ]


def _segment_summary(**overrides):
    """Judge an overload/recovery run: clean by default, 1% budget."""
    arguments = {
        "requests": _segment_requests(),
        "samples": _segment_samples(),
        "canary": _canary(),
        "incidents": [],
        "started_at": T0,
        "steady_start": STEADY,
        "ended_at": SEG_END,
        "replica_count": 1,
        "segments": _or_segments(),
        "overload_error_budget": 0.01,
    }
    arguments.update(overrides)
    return build_summary(**arguments)


def _criteria_of(summary):
    return {criterion["name"]: criterion for criterion in summary["criteria"]}


def test_overload_run_within_budget_passes_the_segment_criteria():
    summary = _segment_summary()
    criteria = _criteria_of(summary)

    assert summary["verdict"] == "PASS"
    assert "no_unexpected_request_failures" not in criteria
    assert criteria["non_overload_segments_clean"]["passed"] is True
    assert criteria["overload_protection"]["passed"] is True
    assert criteria["recovery_clean"]["passed"] is True


def test_overload_failures_within_the_budget_do_not_fail_the_run():
    # 2 of 200 is exactly the 1% budget, where the whole-run zero
    # tolerance would have failed the run instead of judging the segment.
    summary = _segment_summary(requests=_segment_requests(overload_failures=2))
    criteria = _criteria_of(summary)

    assert summary["verdict"] == "PASS"
    assert criteria["overload_protection"]["value"]["rate_pct"] == 1.0


def test_overload_failures_beyond_the_budget_fail():
    summary = _segment_summary(requests=_segment_requests(overload_failures=5))
    criteria = _criteria_of(summary)

    assert summary["verdict"] == "FAIL"
    assert criteria["overload_protection"]["passed"] is False
    assert criteria["non_overload_segments_clean"]["passed"] is True


@pytest.mark.parametrize(
    "where",
    [
        pytest.param("baseline", id="baseline"),
        pytest.param("recovery", id="recovery"),
        pytest.param("unsegmented", id="outside-the-records"),
    ],
)
def test_failures_outside_the_overload_segment_fail_their_own_criterion(where):
    failures = {f"{where}_failures": 1}
    summary = _segment_summary(requests=_segment_requests(**failures))
    criteria = _criteria_of(summary)

    assert summary["verdict"] == "FAIL"
    assert criteria["non_overload_segments_clean"]["passed"] is False
    assert criteria["overload_protection"]["passed"] is True


def test_recovery_p99_may_double_the_baseline_but_not_more():
    clean = _segment_summary(requests=_segment_requests(recovery_latency=200.0))
    assert _criteria_of(clean)["recovery_clean"]["passed"] is True

    slow = _segment_summary(requests=_segment_requests(recovery_latency=250.0))
    criterion = _criteria_of(slow)["recovery_clean"]
    assert slow["verdict"] == "FAIL"
    assert criterion["passed"] is False
    assert criterion["value"]["p99"]["multiple"] == 2.5


def test_recovery_p99_without_enough_samples_is_inconclusive_not_passed():
    summary = _segment_summary(requests=_segment_requests(baseline=60, recovery=10))
    criterion = _criteria_of(summary)["recovery_clean"]

    assert criterion["passed"] is None
    assert summary["verdict"] == "INCONCLUSIVE"
    assert criterion["value"]["p99"]["multiple"] is None


def test_preemptions_growing_in_the_recovery_window_fail_recovery_clean():
    def preemptions(ts):
        if ts >= SEG_RECOVERY_AT:
            return int((ts - SEG_RECOVERY_AT) / 30) + 1
        return 0

    summary = _segment_summary(samples=_segment_samples(preemptions=preemptions))
    criterion = _criteria_of(summary)["recovery_clean"]

    assert summary["verdict"] == "FAIL"
    assert criterion["passed"] is False
    assert criterion["value"]["preemption_growth_in_recovery"] > 0


def test_no_engine_readings_leave_recovery_clean_inconclusive():
    summary = _segment_summary(
        samples=[
            {
                "ts": ts,
                "type": "instances",
                "instances": [
                    {
                        "id": 1,
                        "name": "a",
                        "state": "running",
                        "restart_count": 0,
                        "probe_ok": True,
                        "probe_correct": True,
                    }
                ],
            }
            for ts in range(int(SEG_BASE) + 5, int(SEG_END), 30)
        ]
    )
    criterion = _criteria_of(summary)["recovery_clean"]

    assert criterion["passed"] is None
    assert criterion["value"]["preemption_growth_in_recovery"] is None
    assert summary["verdict"] == "INCONCLUSIVE"


def test_without_an_overload_record_the_zero_tolerance_stays():
    segments = _or_segments()[0:1]
    summary = _segment_summary(
        segments=segments,
        requests=_segment_requests(baseline_failures=1),
    )
    criteria = _criteria_of(summary)

    assert summary["verdict"] == "FAIL"
    assert criteria["no_unexpected_request_failures"]["passed"] is False
    assert "overload_protection" not in criteria


def test_capped_canary_rounds_inside_the_overload_segment_are_not_misses():
    overload = [[SEG_OVERLOAD_AT, SEG_RECOVERY_AT]]
    records = _canary()

    capped = dict(records[-1], ok=False, error="capped_429", status=429)
    capped["started_at"] = SEG_OVERLOAD_AT + 10
    inside = canary_summary(records + [capped], STEADY, overload)
    assert inside["stable_misses"] == []
    assert inside["capped_in_overload"] == 1

    # The same 429 outside the overload segments is a miss: the route
    # must not shed load at the baseline concurrency.
    capped["started_at"] = SEG_BASE + 10
    outside = canary_summary(records + [capped], STEADY, overload)
    assert len(outside["stable_misses"]) == 1
    assert outside["capped_in_overload"] == 0


# --- Coverage read per load segment -----------------------------------------


def test_drain_windows_are_left_out_of_the_peaks():
    drain = [[SEG_BASE + 50.0, SEG_BASE + 80.0]]
    history = {
        "source": "model_metrics_api",
        "step": 15,
        "series": {
            "kv_usage": {
                "a": [
                    [SEG_BASE + 10.0, 50.0],
                    [SEG_BASE + 60.0, 99.0],
                    [SEG_BASE + 100.0, 60.0],
                ]
            }
        },
        "status": {},
    }
    summary = _segment_summary(
        segments=_or_segments()
        + [
            {
                "kind": "drain",
                "started_at": drain[0][0],
                "ended_at": drain[0][1],
                "concurrency": 0,
            }
        ],
        coverage_targets={"kv_usage_peak": 85},
        history=history,
    )
    check = summary["coverage"]["checks"]["kv_usage_peak"]

    assert check["worst"] == 60.0
    assert check["status"] == "missed"


def test_overload_preemption_coverage_reads_only_the_overload_window():
    def preemptions(ts):
        if SEG_OVERLOAD_AT <= ts < SEG_RECOVERY_AT:
            return int((ts - SEG_OVERLOAD_AT) / 30) + 1
        return 0

    samples = _segment_samples(preemptions=preemptions)
    targets = {"overload_preemptions": 5}
    met = _segment_summary(samples=samples, coverage_targets=targets)["coverage"][
        "checks"
    ]["overload_preemptions"]
    assert (met["status"], met["growth"]) == ("met", 9)

    off = _segment_summary(
        samples=samples, coverage_targets={"overload_preemptions": 0}
    )["coverage"]["checks"]["overload_preemptions"]
    assert off["status"] == "off"


def test_overload_waiting_coverage_needs_a_baseline_to_ratio_against():
    def waiting(ts):
        return 8 if SEG_OVERLOAD_AT <= ts < SEG_RECOVERY_AT else 0

    no_baseline = _segment_summary(
        samples=_segment_samples(waiting=waiting),
        coverage_targets={"overload_waiting": 2},
    )["coverage"]["checks"]["overload_waiting"]
    assert no_baseline["status"] == "unknown"
    assert no_baseline["multiple"] is None

    def baseline_waiting(ts):
        if SEG_BASE <= ts < SEG_OVERLOAD_AT:
            return 2
        return 8 if SEG_OVERLOAD_AT <= ts < SEG_RECOVERY_AT else 0

    ratioed = _segment_summary(
        samples=_segment_samples(waiting=baseline_waiting),
        coverage_targets={"overload_waiting": 2},
    )["coverage"]["checks"]["overload_waiting"]
    assert (ratioed["status"], ratioed["multiple"]) == ("met", 4.0)


def _burst_segments():
    return [
        {
            "kind": "baseline",
            "started_at": SEG_BASE,
            "ended_at": SEG_BASE + 100.0,
            "concurrency": 4,
        },
        {
            "kind": "burst",
            "started_at": SEG_BASE + 100.0,
            "ended_at": SEG_BASE + 130.0,
            "concurrency": 16,
        },
        {
            "kind": "baseline",
            "started_at": SEG_BASE + 130.0,
            "ended_at": SEG_BASE + 300.0,
            "concurrency": 4,
        },
    ]


def _burst_samples(waiting_by_ts):
    return _segment_samples(
        times=sorted(waiting_by_ts),
        waiting=lambda ts: waiting_by_ts[ts],
    )


def test_burst_queued_coverage_met_when_the_queue_drains_after():
    samples = _burst_samples(
        {
            SEG_BASE + 110.0: 3.0,
            SEG_BASE + 125.0: 5.0,
            SEG_BASE + 150.0: 2.0,
            SEG_BASE + 200.0: 0.0,
        }
    )
    check = _segment_summary(
        segments=_burst_segments(),
        samples=samples,
        coverage_targets={"burst_queued": 1},
    )["coverage"]["checks"]["burst_queued"]

    assert check["status"] == "met"
    assert check["bursts"] == [{"queued": True, "drained": True, "waiting_peak": 5.0}]


def test_burst_queued_coverage_missed_when_the_queue_never_drains():
    samples = _burst_samples(
        {
            SEG_BASE + 110.0: 3.0,
            SEG_BASE + 150.0: 2.0,
            SEG_BASE + 200.0: 1.0,
        }
    )
    check = _segment_summary(
        segments=_burst_segments(),
        samples=samples,
        coverage_targets={"burst_queued": 1},
    )["coverage"]["checks"]["burst_queued"]

    assert check["status"] == "missed"
    assert check["bursts"][0]["drained"] is False


@pytest.mark.parametrize(
    "waiting_by_ts, expected",
    [
        # the burst stayed flat: the load never queued
        ({SEG_BASE + 110.0: 0.0}, "missed"),
        # no sample inside the burst: unread, not quietly passed
        ({SEG_BASE + 150.0: 1.0, SEG_BASE + 200.0: 0.0}, "unknown"),
    ],
)
def test_burst_queued_coverage_edge_windows(waiting_by_ts, expected):
    check = _segment_summary(
        segments=_burst_segments(),
        samples=_burst_samples(waiting_by_ts),
        coverage_targets={"burst_queued": 1},
    )["coverage"]["checks"]["burst_queued"]
    assert check["status"] == expected


def test_burst_queued_without_burst_segments_is_missed_not_silent():
    check = _segment_summary(coverage_targets={"burst_queued": 1})["coverage"][
        "checks"
    ]["burst_queued"]
    assert check["status"] == "missed"


def test_prefix_hit_rate_coverage_from_the_engine_counters():
    def engine(ts):
        step = int(ts - SEG_BASE) // 30
        return dict(
            _engine(kv=0.9, running=2),
            gpu_prefix_cache_hits=7 * step,
            gpu_prefix_cache_queries=10 * step,
        )

    samples = [
        {
            "ts": ts,
            "type": "instances",
            "instances": [
                {
                    "id": 1,
                    "name": "a",
                    "state": "running",
                    "restart_count": 0,
                    "probe_ok": True,
                    "probe_correct": True,
                    "engine": engine(ts),
                }
            ],
        }
        for ts in range(int(SEG_BASE) + 5, int(SEG_END), 30)
    ]
    check = _segment_summary(samples=samples, coverage_targets={"prefix_hit_rate": 50})[
        "coverage"
    ]["checks"]["prefix_hit_rate"]

    assert (check["status"], check["rate_pct"]) == ("met", 70.0)

    unread = _segment_summary(coverage_targets={"prefix_hit_rate": 50})["coverage"][
        "checks"
    ]["prefix_hit_rate"]
    assert unread["status"] == "unknown"


# --- Anomaly conformance -----------------------------------------------------


def test_anomaly_conformance_summarizes_each_class_by_its_contract():
    requests = []
    # bad_param_negative: 20 drawn, one answered 200 instead of a refusal
    for index in range(20):
        record = _request(
            SEG_BASE + index,
            anomaly="bad_param_negative",
            error="http_4xx",
            status=400,
        )
        if index == 0:
            record.update(error="", status=200)
        requests.append(record)
    # client_short_timeout: 25 drawn, all timing out as drawn
    for index in range(25):
        requests.append(
            _request(
                SEG_BASE + 100 + index,
                anomaly="client_short_timeout",
                error="timeout",
            )
        )
    # overlong_context: only 3 drawn — counts stand, no rate is claimed
    for index in range(3):
        requests.append(
            _request(
                SEG_BASE + 200 + index,
                anomaly="overlong_context",
                error="http_4xx",
                status=400,
            )
        )
    # a warmup anomaly is not judged
    requests.append(_request(T0 + 50, anomaly="bad_param_negative", error="http_4xx"))

    summary = _segment_summary(requests=_segment_requests() + requests)
    conformance = summary["anomaly_conformance"]

    assert conformance["bad_param_negative"]["drawn"] == 20
    assert conformance["bad_param_negative"]["rate_pct"] == 95.0
    assert conformance["client_short_timeout"]["rate_pct"] == 100.0
    assert conformance["overlong_context"]["rate_pct"] is None

    findings = {f["name"]: f for f in summary["soft_findings"]}
    assert findings["anomaly_conformance_bad_param_negative"]["passed"] is False
    assert findings["anomaly_conformance_client_short_timeout"]["passed"] is True
    assert "anomaly_conformance_overlong_context" not in findings


def test_verdict_renders_the_segment_and_anomaly_sections():
    requests = _segment_requests() + [
        _request(SEG_BASE + index, anomaly="bad_param_type", error="http_4xx")
        for index in range(25)
    ]
    text = render_verdict(_segment_summary(requests=requests))

    assert "## Load segments" in text
    assert "overload" in text
    assert "## Anomaly conformance" in text
    assert "bad_param_type" in text


# --- The Benchmark point series and the degradation judgment ------------------


def _bpoint(
    label,
    valid=True,
    throughput=100.0,
    ttft=50.0,
    tpot=20.0,
    errored=0,
    invalid_reason="",
    generator_colocated=False,
    retest_of=None,
):
    return {
        "label": label,
        "retest_of": retest_of,
        "valid": valid,
        "invalid_reason": invalid_reason or ("" if valid else "not_drained"),
        "benchmark_state": "completed",
        "instance": "a",
        "drain_seconds": 1.0,
        "generator_colocated": generator_colocated,
        "neighbors": [],
        "metrics": {
            "tokens_per_second_mean": throughput,
            "time_to_first_token_p95": ttft,
            "inter_token_latency_p95": tpot,
            "request_total": 200,
            "request_successful": 200,
            "request_errored": errored,
        },
    }


def _judged(bpoints, **config):
    summary = _summary(
        bpoints=bpoints,
        benchmark=SoakBenchmarkConfig(**config),
    )
    return summary, {criterion["name"]: criterion for criterion in summary["criteria"]}


def test_degradation_ratios_math_and_missing_metrics():
    from e2e.utils.soak_report import degradation_breach, degradation_ratios

    baseline = _bpoint("B0")["metrics"]
    ratios = degradation_ratios(
        _bpoint("B1", throughput=92.0, ttft=55.0)["metrics"], baseline
    )
    assert ratios == {"throughput": 0.92, "ttft": 1.1, "tpot": 1.0}
    assert degradation_breach(ratios, hard=False) == []
    assert degradation_breach(ratios, hard=True) == []

    hard = degradation_ratios(
        _bpoint("B1", throughput=50.0, ttft=70.0)["metrics"], baseline
    )
    assert degradation_breach(hard, hard=False) == ["throughput", "ttft"]
    assert degradation_breach(hard, hard=True) == ["throughput", "ttft"]

    broken = dict(baseline, tokens_per_second_mean=None)
    assert degradation_ratios(broken, baseline) is None
    assert degradation_breach(None, hard=True) == []


def test_clean_series_adds_only_the_clean_criterion():
    summary, criteria = _judged([_bpoint("B0"), _bpoint("B1")])

    assert summary["verdict"] == "PASS"
    assert criteria["benchmark_requests_clean"]["passed"] is True
    assert "no_degradation" not in criteria  # the gate is off by default
    assert summary["bpoints"]["status"] == "clean"
    assert not [
        f for f in summary["soft_findings"] if f["name"].startswith("degradation")
    ]


def test_soft_degradation_warns_without_failing():
    summary, criteria = _judged(
        [_bpoint("B0"), _bpoint("B1", throughput=85.0), _bpoint("B2", throughput=86.0)]
    )

    assert summary["verdict"] == "PASS"
    assert summary["bpoints"]["status"] == "soft"
    assert summary["bpoints"]["soft_or_worse"] == ["B1", "B2"]
    names = [f["name"] for f in summary["soft_findings"]]
    assert "degradation_B1" in names and "degradation_B2" in names


def test_hard_degradation_fails_only_once_confirmed():
    alone = _judged([_bpoint("B0"), _bpoint("B1", throughput=50.0)], hard_gate=True)
    assert alone[1]["no_degradation"]["passed"] is True  # one point proves nothing

    confirmed = _judged(
        [_bpoint("B0"), _bpoint("B1", throughput=50.0), _bpoint("B2", throughput=50.0)],
        hard_gate=True,
    )
    assert confirmed[0]["verdict"] == "FAIL"
    assert confirmed[1]["no_degradation"]["passed"] is False
    assert confirmed[0]["bpoints"]["hard_confirmed"] == ["B1+B2"]


def test_retest_pair_counts_as_confirmation():
    summary, criteria = _judged(
        [
            _bpoint("B0"),
            _bpoint("B1", throughput=50.0),
            _bpoint("B1r", throughput=50.0, retest_of="B1"),
        ],
        hard_gate=True,
    )

    assert criteria["no_degradation"]["passed"] is False
    assert summary["bpoints"]["hard_confirmed"] == ["B1+B1r"]


def test_corrected_duplicate_label_is_judged_once():
    # The executor appends the corrected record of a retested point after
    # the original line. A clean retest must leave the run soft: the
    # duplicated label may neither confirm itself as two consecutive
    # breaching points nor count twice.
    summary, criteria = _judged(
        [
            _bpoint("B0"),
            _bpoint("B1", throughput=50.0),
            _bpoint("B1r", throughput=100.0, retest_of="B1"),
            _bpoint("B1", throughput=50.0),
        ],
        hard_gate=True,
    )

    assert summary["bpoints"]["hard_confirmed"] == []
    assert summary["bpoints"]["valid_points"] == 3  # B0, B1, B1r — B1 once


def test_colocated_points_never_fail_a_run():
    summary, criteria = _judged(
        [
            _bpoint("B0"),
            _bpoint("B1", throughput=50.0, generator_colocated=True),
            _bpoint("B2", throughput=50.0, generator_colocated=True),
        ],
        hard_gate=True,
    )

    assert criteria["no_degradation"]["passed"] is True
    assert summary["bpoints"]["hard_confirmed"] == []
    assert summary["bpoints"]["status"] == "soft"  # warned, not failed


def test_errored_benchmark_requests_fail_their_own_criterion():
    summary, criteria = _judged([_bpoint("B0"), _bpoint("B1", errored=3)])

    assert criteria["benchmark_requests_clean"]["passed"] is False
    assert summary["verdict"] == "FAIL"


def test_slo_violation_fails_when_armed():
    summary, criteria = _judged(
        [_bpoint("B0"), _bpoint("B1", ttft=80.0)],
        slo={"slo_p95_ttft_ms": 60.0},
    )

    assert criteria["slo_held"]["passed"] is False
    assert summary["verdict"] == "FAIL"


def test_series_without_enough_points_is_inconclusive_not_failed():
    summary, criteria = _judged([_bpoint("B0")])

    assert criteria["benchmark_requests_clean"]["passed"] is True
    assert summary["bpoints"]["status"] == "inconclusive"
    assert summary["verdict"] == "PASS"


def test_verdict_renders_the_benchmark_point_table():
    text = render_verdict(
        _summary(
            bpoints=[_bpoint("B0"), _bpoint("B1", throughput=85.0)],
            benchmark=SoakBenchmarkConfig(),
        )
    )

    assert "## Benchmark points" in text
    assert "| B1 | yes | 85 | 0.850x | 1.000x | 1.000x" in text
    assert "Degradation: soft" in text


def test_paused_probe_rows_neither_fail_nor_count_as_samples():
    samples = [
        {
            "ts": ts,
            "type": "instances",
            "instances": [
                {
                    "id": 1,
                    "name": "a",
                    "state": "running",
                    "restart_count": 0,
                    # a measurement window: probed=None rows
                    "probe_ok": None,
                    "probe_correct": None,
                }
            ],
        }
        for ts in SAMPLE_TIMES
    ]
    summary = _summary(samples=samples)

    assert summary["verdict"] == "FAIL"  # no probe was actually taken
    criteria = {c["name"]: c for c in summary["criteria"]}
    assert criteria["direct_probe_succeeds"]["passed"] is False
    assert summary["instances"]["a"]["probe_samples"] == 0
    assert summary["instances"]["a"]["probe_failures"] == 0


def test_route_shed_injected_requests_do_not_break_class_conformance():
    # Measured on the capped overload run: most injected requests are
    # answered by the route's cap rejection before reaching the engine,
    # which says nothing about the class contract.
    requests = _segment_requests() + [
        _request(
            SEG_BASE + index,
            anomaly="bad_param_type",
            error="capped_429",
            status=429,
        )
        for index in range(30)
    ]
    summary = _segment_summary(requests=requests)

    assert summary["anomaly_conformance"]["bad_param_type"]["rate_pct"] == 100.0
    assert not [
        f
        for f in summary["soft_findings"]
        if f["name"].startswith("anomaly") and not f["passed"]
    ]


def test_a_fast_answer_inside_the_short_timeout_window_conforms():
    # A 0.15s-timeout request the server answered in time was served, not
    # broken; only real failures (5xx, transport) diverge.
    requests = _segment_requests() + [
        _request(SEG_BASE + index, anomaly="client_short_timeout", error="", status=200)
        for index in range(30)
    ]
    summary = _segment_summary(requests=requests)

    assert summary["anomaly_conformance"]["client_short_timeout"]["rate_pct"] == 100.0
    assert not [
        f
        for f in summary["soft_findings"]
        if f["name"].startswith("anomaly") and not f["passed"]
    ]


def test_all_invalid_bpoints_make_slo_and_degradation_inconclusive():
    points = [
        _bpoint("B0", valid=False),
        _bpoint("B1", valid=False),
    ]
    summary, criteria = _judged(points, hard_gate=True, slo={"slo_p95_ttft_ms": 60.0})

    assert summary["bpoints"]["valid_points"] == 0
    assert criteria["slo_held"]["passed"] is None
    assert criteria["no_degradation"]["passed"] is None
    assert summary["verdict"] == "INCONCLUSIVE"


def test_shed_cap_429s_do_not_dilute_the_overload_failure_rate():
    requests = _segment_requests(overload=900, overload_failures=900) + [
        _request(
            SEG_OVERLOAD_AT + (SEG_RECOVERY_AT - SEG_OVERLOAD_AT) * i / 100000,
            error="capped_429",
            status=429,
        )
        for i in range(100000)
    ]
    summary = _segment_summary(requests=requests)
    criteria = _criteria_of(summary)

    assert criteria["overload_protection"]["value"]["requests"] == 100900
    assert criteria["overload_protection"]["value"]["admitted"] == 900
    assert criteria["overload_protection"]["passed"] is False
    assert summary["verdict"] == "FAIL"


def test_missing_recovery_segment_fails_recovery_clean():
    segments = [s for s in _or_segments() if s["kind"] != "recovery"]
    requests = [
        r
        for r in _segment_requests()
        if not (SEG_RECOVERY_AT <= r["started_at"] < SEG_END)
    ]
    summary = _segment_summary(segments=segments, requests=requests)
    criteria = _criteria_of(summary)

    assert criteria["recovery_clean"]["passed"] is False
    assert summary["verdict"] == "FAIL"
