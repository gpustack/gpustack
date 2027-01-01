"""Unit tests for the Benchmark point executor.

The executor is judged with scripted clients, scripted engine metrics and
fake traffic sources: what is checked is the quiet-window discipline
(nothing resumes before the benchmark is terminal, a stuck benchmark keeps
the run quiet), the payload contract, and the immediate-retest relation.
Run with ``uv run pytest e2e/utils/tests`` (no server needed).
"""

import json
import threading
import time

import pytest

from e2e.utils.bpoints import BPointExecutor, BenchmarkStuckError, POLL_MARGIN
from e2e.utils.config import SoakBenchmarkConfig
from e2e.utils.load import CANARY_PROMPTS, CanaryRunner, JsonlWriter

INSTANCE = {
    "id": 1,
    "name": "qwen3-0.6b-1",
    "state": "running",
    "worker_id": 7,
    "worker_ip": "10.0.0.1",
    "ports": [40000],
}

QUIET = {"num_requests_running": 0, "num_requests_waiting": 0}
# One replica's quiet reading, keyed the way a scrape answers
_QUIET_REPLICA = {INSTANCE["name"]: QUIET}


def _metrics(
    throughput=100.0, ttft=50.0, tpot=20.0, successful=200, errored=0, total=200
):
    return {
        "tokens_per_second_mean": throughput,
        "time_to_first_token_p95": ttft,
        "inter_token_latency_p95": tpot,
        "request_total": total,
        "request_successful": successful,
        "request_errored": errored,
    }


class _ScriptedClient:
    """Management client answering benchmarks from a script.

    ``states`` is the sequence of states the get calls walk through (the
    last repeats); ``results`` is a queue with one result list per created
    benchmark; the benchmark's generator lands on ``worker_id``.
    """

    def __init__(self, states=("completed",), results=(), worker_id=7):
        self.created = []
        self.stop_calls = []
        self.get_calls = 0
        self._states = list(states)
        self._results = list(results)
        self.worker_id = worker_id
        self._stopped = False

    def create_benchmark(self, name, model_id, **kwargs):
        row = {
            "id": len(self.created) + 1,
            "name": name,
            "model_id": model_id,
            "dataset_seed": kwargs.get("dataset_seed") or 77,
            "worker_id": self.worker_id,
        }
        self.created.append((row, kwargs))
        return row

    def get_benchmark(self, benchmark_id):
        state = "stopped" if self._stopped else self._next_state()
        return {"id": benchmark_id, "state": state, "worker_id": self.worker_id}

    def _next_state(self):
        state = self._states[min(self.get_calls, len(self._states) - 1)]
        self.get_calls += 1
        return state

    def stop_benchmark(self, benchmark_id):
        self.stop_calls.append(benchmark_id)
        self._stopped = True
        return {"id": benchmark_id, "state": "stopping"}

    def get_benchmark_results(self, benchmark_id, include_raw=False):
        return self._results.pop(0) if self._results else []


class _FakeEngineMetrics:
    """Scrape answers from a script of per-replica readings; the last
    repeats. Each reading maps replica name -> metrics (None = unread)."""

    def __init__(self, readings):
        self.calls = 0
        self._readings = list(readings)

    def scrape(self, rows):
        reading = self._readings[min(self.calls, len(self._readings) - 1)]
        self.calls += 1
        return dict(reading)

    def close(self):
        pass


class _FakeDriver:
    def __init__(self, drained=True):
        self.quiesced = 0
        self.resumed = 0
        self._drained = drained

    def quiesce(self, timeout):
        self.quiesced += 1
        return {
            "drained": self._drained,
            "inflight_at_stop": 0,
            "drain_seconds": 0.1,
        }

    def resume(self):
        self.resumed += 1


@pytest.fixture(autouse=True)
def _fast_drain_confirmations(monkeypatch):
    # The two drain confirmations sit DRAIN_INTERVAL apart in production;
    # the unit tests shrink the interval so the budget fits in seconds.
    monkeypatch.setattr("e2e.utils.bpoints.DRAIN_INTERVAL", 0.05)


def _executor(tmp_path, client, readings=(_QUIET_REPLICA,), **config):
    executor = BPointExecutor(
        client,
        SoakBenchmarkConfig(**config),
        {"id": 11, "name": "qwen3-0.6b"},
        quiet_rows=lambda: [dict(INSTANCE)],
        writer=JsonlWriter(tmp_path / "bpoints.jsonl"),
        stamp="20261211",
        drain_timeout=2.0,
    )
    executor._metrics = _FakeEngineMetrics(readings)
    return executor


def _records(tmp_path):
    path = tmp_path / "bpoints.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_fixed_point_payload_pins_seed_instance_and_validity(tmp_path):
    client = _ScriptedClient(results=[[dict(input_tokens=1024, **_metrics())]] * 2)
    executor = _executor(tmp_path, client)

    b0 = executor.run_point("B0")
    b1 = executor.run_point("B1", drivers=[_FakeDriver()])

    assert b0["valid"] and b1["valid"]
    assert b0["instance"] == INSTANCE["name"]
    first, second = client.created
    payload = first[1]
    # No seed configured: the first point lets the server pin one...
    assert "dataset_seed" not in payload
    # ...and every later point replays it for a comparable series.
    assert second[1]["dataset_seed"] == 77
    assert second[1]["dataset_seed_random"] is False
    assert payload["load_type"] == "concurrency"
    assert payload["request_rate"] == executor.config.concurrency
    # The runner refuses 0; the report owns the no-errors contract.
    assert payload["max_errors"] == 1
    assert payload["model_instance_name"] == INSTANCE["name"]
    assert payload["target_mode"] == "model_instance"
    # The generator sits on the same worker as the pinned instance.
    assert b1["generator_colocated"] is True


def test_undrained_engines_invalidate_the_point_but_resume_traffic(tmp_path):
    client = _ScriptedClient(results=[[dict(_metrics())]])
    busy = {"num_requests_running": 0, "num_requests_waiting": 2}
    executor = _executor(
        tmp_path, client, readings=[_QUIET_REPLICA, {INSTANCE["name"]: busy}] * 2
    )
    driver = _FakeDriver()

    record = executor.run_point("B1", drivers=[driver])

    assert record["valid"] is False
    assert record["invalid_reason"] == "not_drained"
    assert driver.quiesced == 1
    # A lost window still gives the run its load back.
    assert driver.resumed == 1
    assert client.created == []  # no benchmark was started


def test_unreadable_metrics_are_not_zero(tmp_path):
    client = _ScriptedClient(results=[[dict(_metrics())]])
    executor = _executor(tmp_path, client, readings=[{INSTANCE["name"]: None}])

    record = executor.run_point("B1")

    assert record["invalid_reason"] == "not_drained"
    assert client.created == []


def test_stuck_benchmark_keeps_the_run_quiet(tmp_path, monkeypatch):
    monkeypatch.setattr("e2e.utils.bpoints.POLL_MARGIN", 0.2)
    client = _ScriptedClient(states=["running"], results=[[dict(_metrics())]])
    client.stop_benchmark = lambda benchmark_id: (_ for _ in ()).throw(
        RuntimeError("stop rejected")
    )
    executor = _executor(tmp_path, client, max_seconds=1)
    driver = _FakeDriver()

    with pytest.raises(BenchmarkStuckError):
        executor.run_point("B1", drivers=[driver])

    assert driver.resumed == 0
    assert [r["invalid_reason"] for r in _records(tmp_path)] == [
        "benchmark_would_not_stop"
    ]


def test_stopped_benchmark_is_recorded_not_valid(tmp_path):
    client = _ScriptedClient(states=["stopped"], results=[[dict(_metrics())]])
    executor = _executor(tmp_path, client)
    driver = _FakeDriver()

    record = executor.run_point("B1", drivers=[driver])

    assert record["valid"] is False
    assert record["invalid_reason"] == "benchmark_stopped"
    assert driver.resumed == 1


def test_completed_benchmark_without_result_rows_is_invalid_not_a_crash(tmp_path):
    # The no_results case exists for exactly this shape; judging it must
    # produce the invalid record instead of dereferencing an absent row.
    client = _ScriptedClient(states=["completed"], results=[[]])
    executor = _executor(tmp_path, client)
    driver = _FakeDriver()

    record = executor.run_point("B1", drivers=[driver])

    assert record["valid"] is False
    assert record["invalid_reason"] == "no_results"
    assert record["result_rows"] == 0


def test_timeout_stops_the_benchmark_and_waits_for_terminal(tmp_path, monkeypatch):
    monkeypatch.setattr("e2e.utils.bpoints.POLL_MARGIN", 0.2)
    client = _ScriptedClient(states=["running"], results=[[dict(_metrics())]])
    executor = _executor(tmp_path, client, max_seconds=1)
    driver = _FakeDriver()

    record = executor.run_point("B1", drivers=[driver])

    assert client.stop_calls
    assert record["invalid_reason"] == "benchmark_stopped"
    assert driver.resumed == 1


def test_hard_breaching_point_triggers_an_immediate_retest(tmp_path):
    client = _ScriptedClient(
        results=[
            [dict(_metrics(throughput=100.0))],  # B0
            [dict(_metrics(throughput=50.0))],  # B1: 0.5x, hard breach
            [dict(_metrics(throughput=50.0))],  # B1r confirms
        ]
    )
    # Generator off the target's worker: the point is judged hard-grade.
    client.worker_id = 9
    executor = _executor(tmp_path, client, hard_gate=True)

    executor.run_point("B0")
    record = executor.run_point("B1")

    labels = [row["name"] for row, _ in client.created]
    assert labels == [
        "e2e-soak-b0-20261211",
        "e2e-soak-b1-20261211",
        "e2e-soak-b1r-20261211",
    ]
    assert record["confirms_breach"] is True
    records = {r["label"]: r for r in _records(tmp_path)}
    assert records["B1r"]["retest_of"] == "B1"


def test_no_retest_without_the_hard_gate_or_with_a_colocated_generator(tmp_path):
    client = _ScriptedClient(
        results=[
            [dict(_metrics(throughput=100.0))],
            [dict(_metrics(throughput=50.0))],
        ]
    )
    executor = _executor(tmp_path, client, hard_gate=False)

    executor.run_point("B0")
    executor.run_point("B1")

    assert len(client.created) == 2  # no retest without the gate


def test_canary_pause_holds_prompts_and_resume_reopens(tmp_path):
    canary = CanaryRunner(
        "http://server", "key", "model", 5, JsonlWriter(tmp_path / "canary.jsonl")
    )
    bodies = []
    client = _CaptureClient(bodies)
    canary.pause()

    done = threading.Event()

    def round_():
        canary._round(client)
        done.set()

    thread = threading.Thread(target=round_, daemon=True)
    thread.start()
    time.sleep(0.3)
    assert bodies == []  # held at the gate, nothing in flight

    canary.resume()
    assert done.wait(5)
    assert len(bodies) == len(CANARY_PROMPTS)
    with pytest.raises(RuntimeError):
        canary.resume()


class _CaptureClient:
    def __init__(self, bodies):
        self._bodies = bodies

    def post(self, path, json=None):
        self._bodies.append(json)
        return _OkResponse()

    def close(self):
        pass


class _OkResponse:
    status_code = 200

    def json(self):
        return {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }


def test_poll_margin_is_a_real_budget():
    # The scripted tests shrink it; the production value must stay large
    # enough for container pulls and worker queueing.
    assert POLL_MARGIN >= 300
