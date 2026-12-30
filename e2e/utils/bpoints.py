"""Clean-window Benchmark measurement points (B0, B1, ..., Bn) for a soak.

A point quiets every active request source of the run — the load drivers,
the canaries and the observer's chat probes — confirms the engines are
actually idle, and only then runs one product-built Benchmark at a fixed
point of the concurrency axis. The record each point leaves in
``bpoints.jsonl`` is what ``soak_report`` judges degradation from; this
module only moves traffic and benchmarks around, never thresholds, except
the one product of thresholds it must own: deciding whether a point is bad
enough to justify an immediate confirmation retest (the report then
verifies the evidence, it does not originate it).
"""

import logging
import math
import random
import time
from typing import Callable, Dict, List, Optional, Sequence

from e2e.utils.config import SoakBenchmarkConfig
from e2e.utils.coverage import EngineMetrics
from e2e.utils.load import JsonlWriter, build_prompt, make_http_client
from e2e.utils.soak_report import degradation_breach, degradation_ratios

logger = logging.getLogger(__name__)


class BenchmarkStuckError(RuntimeError):
    """A benchmark would not reach a terminal state after being stopped.

    Raised with the run still quiet: resuming the load over a live
    benchmark would measure the load, so the point's record is written,
    the traffic sources stay paused and the error propagates to end the
    run.
    """


# Benchmark states that will not change on their own anymore.
TERMINAL_STATES = ("completed", "stopped", "error", "unreachable")
# The drain double confirmation: two scrapes this far apart must both read
# every replica with nothing running or waiting.
DRAIN_INTERVAL = 5.0
# Scheduling slack on top of max_seconds before a benchmark is considered
# stuck: container pulls, worker queueing and result persistence all sit
# between "max_seconds elapsed" and "state completed".
POLL_MARGIN = 600.0


class BPointExecutor:
    """Runs the fixed-point Benchmark series of one soak target.

    Args:
        client: Logged-in GPUStack client for the management API.
        config: The ``soak.benchmark`` section.
        model: Target model row (its ``id`` names the benchmark's model).
        quiet_rows: Callable returning the instance rows whose engines the
            drain confirmation reads — the target's replicas, and in a
            multi-target run the other targets' replicas with them.
        writer: Receiver of the per-point records (``bpoints.jsonl``).
        stamp: Run-unique suffix for the benchmark names.
        drain_timeout: Ceiling on waiting for the load to drain at a
            quiesce, in seconds (``soak.load.drain_timeout``).
        neighbors: Callable naming the non-target models sharing the
            target's workers; their traffic is outside the run's control,
            so a point measured with neighbors on the card is a soft
            trend, never a hard degradation.
    """

    def __init__(
        self,
        client,
        config: SoakBenchmarkConfig,
        model: dict,
        quiet_rows: Callable[[], List[dict]],
        writer: JsonlWriter,
        stamp: str,
        drain_timeout: float = 300.0,
        neighbors: Optional[Callable[[], List[str]]] = None,
    ):
        self.client = client
        self.config = config
        self.model = model
        self._quiet_rows = quiet_rows
        self._writer = writer
        self._stamp = stamp
        self._drain_timeout = drain_timeout
        self._neighbors = neighbors
        self._metrics = EngineMetrics(client, model["id"])
        self._seed = config.dataset_seed or None
        self._instance = config.target_instance or ""
        self._instance_worker: Optional[int] = None
        self._retested: set = set()
        self._baseline: Optional[dict] = None

    def close(self) -> None:
        self._metrics.close()

    # -- instance pinning -------------------------------------------------

    def pin_instance(self) -> str:
        """The replica the whole series measures, pinned on first use.

        An empty ``target_instance`` pins the first live replica: the
        series compares a replica against itself, so a replacement in the
        middle breaks it and every later point is recorded invalid rather
        than compared across the break.
        """
        if self._instance:
            return self._instance
        for row in self._quiet_rows():
            if row.get("state") == "running":
                self._instance = row.get("name")
                self._instance_worker = row.get("worker_id")
                break
        if not self._instance:
            raise ValueError("No running replica to pin the benchmark series to")
        return self._instance

    def _instance_live(self) -> bool:
        """The pinned replica is still there and still running."""
        return any(
            row.get("name") == self._instance and row.get("state") == "running"
            for row in self._quiet_rows()
        )

    # -- cache warmup ------------------------------------------------------

    def warm_cache(self, base_url: str, api_key: str) -> dict:
        """Send the B0-shaped prompts once so B0 runs on a warm cache.

        A cold B0 measures first-touch latency and a cold KV cache against
        every later point's warm ones, biasing the degradation ratios in
        both directions (throughput low, TTFT high). The same seed and the
        same token shape as the benchmark's dataset are what make the
        warmup and the measurement touch the same prefix.
        """
        self.pin_instance()
        client = make_http_client(base_url, api_key, read_timeout=300.0)
        # A seeded shape: the seed pins the benchmark dataset, and the
        # prompt built from it warms the prefix those requests share. With
        # no configured seed the server would only invent one at B0
        # creation — after the warmup — so pin one here; every point and
        # the warmup then draw the same dataset.
        if self._seed is None:
            self._seed = 20261211
        rng = _warmup_rng(self._seed)
        sent, failed = 0, 0
        try:
            for _ in range(max(1, self.config.warmup)):
                body = {
                    "model": self.model.get("name"),
                    "messages": [
                        {
                            "role": "user",
                            "content": build_prompt(
                                rng, self.config.input_tokens, "long"
                            ),
                        }
                    ],
                    "max_tokens": self.config.output_tokens,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                try:
                    response = client.post("/v1/chat/completions", json=body)
                    if response.status_code >= 400:
                        failed += 1
                except Exception:
                    failed += 1
                sent += 1
        finally:
            client.close()
        return {"sent": sent, "failed": failed}

    # -- the measurement points -------------------------------------------

    def run_point(
        self,
        label: str,
        drivers: Sequence = (),
        canaries: Sequence = (),
        observer=None,
        retest_of: Optional[str] = None,
        sweep: str = "",
    ) -> dict:
        """Run one point: quiet the run, measure, let the run continue.

        Args:
            label: Point name in the series (``B0``, ``B1``, ...; a retest
                carries the label it confirms in ``retest_of``).
            drivers: Load drivers to quiesce and resume.
            canaries: Canary runners to pause and resume.
            observer: The observer whose chat probes pause for the window.
            retest_of: Label of the point this one is an immediate
                confirmation retest of.
            sweep: "" for the fixed point; "auto_tune" for a full sweep.

        Returns:
            The record written to ``bpoints.jsonl``.
        """
        self.pin_instance()
        started_at = time.time()
        record: Dict = {
            "label": label,
            "retest_of": retest_of,
            "started_at": started_at,
            "instance": self._instance,
            "drained": True,
            "drain_seconds": 0.0,
            "valid": False,
            "invalid_reason": "",
            "generator_colocated": None,
            "neighbors": list(self._neighbors()) if self._neighbors else [],
            "confirms_breach": False,
        }
        quiet = self._quiet_the_run(drivers, canaries, observer, record)
        stuck = False
        try:
            if not quiet:
                record["invalid_reason"] = "not_drained"
            elif not self._instance_live():
                record["invalid_reason"] = "instance_replaced"
            else:
                self._measure(label, record, sweep)
        except BenchmarkStuckError:
            # The benchmark outlived its stop: the run stays quiet and
            # ends; resuming here would overlap load and benchmark.
            stuck = True
            record["invalid_reason"] = "benchmark_would_not_stop"
            raise
        finally:
            record["ended_at"] = time.time()
            self._writer.write(record)
            if not stuck:
                self._resume_the_run(drivers, canaries, observer)
        if record["valid"] and record["label"] == "B0":
            self._baseline = record["metrics"]
        self._maybe_retest(record, drivers, canaries, observer)
        return record

    def _quiet_the_run(self, drivers, canaries, observer, record) -> bool:
        """Quiesce every active request source and confirm the engines idle."""
        drains = []
        for driver in drivers:
            result = driver.quiesce(self._drain_timeout)
            drains.append(result)
            if not result["drained"]:
                logger.warning(
                    f"Soak load did not drain within {self._drain_timeout}s "
                    f"({result}); the benchmark point is invalid"
                )
        for canary in canaries:
            canary.pause(timeout=self._drain_timeout)
        if observer is not None:
            observer.pause_probes(timeout=self._drain_timeout)
        record["drain_seconds"] = round(
            sum(result["drain_seconds"] for result in drains), 1
        )
        if any(not result["drained"] for result in drains):
            record["drained"] = False
            return False
        return self._engines_quiet()

    def _resume_the_run(self, drivers, canaries, observer) -> None:
        if observer is not None:
            observer.resume_probes()
        for canary in canaries:
            try:
                canary.resume()
            except RuntimeError:
                pass
        for driver in drivers:
            try:
                driver.resume()
            except RuntimeError:
                pass

    def _engines_quiet(self) -> bool:
        """Every replica reports nothing running or waiting, twice.

        A replica whose metrics could not be read is not quiet — reading
        nothing is not reading zero. Two confirmations this far apart rule
        out a scrape between two waves of a draining queue.
        """
        confirmed = 0
        deadline = time.monotonic() + self._drain_timeout
        while time.monotonic() < deadline and confirmed < 2:
            rows = self._quiet_rows()
            readings = self._metrics.scrape(rows)
            if rows and all(
                (readings.get(row.get("name")) or {}).get("num_requests_running", 1)
                + (readings.get(row.get("name")) or {}).get("num_requests_waiting", 1)
                == 0
                for row in rows
            ):
                confirmed += 1
                if confirmed < 2:
                    time.sleep(DRAIN_INTERVAL)
            else:
                confirmed = 0
                time.sleep(DRAIN_INTERVAL)
        return confirmed >= 2

    # -- the benchmark itself ----------------------------------------------

    def _benchmark_payload(self, sweep: str) -> dict:
        config = self.config
        payload = {
            "model_instance_name": self._instance,
            "target_mode": "model_instance",
            "dataset_name": "Random",
            "dataset_input_tokens": config.input_tokens,
            "dataset_output_tokens": config.output_tokens,
            "load_type": "concurrency",
            "request_rate": config.concurrency,
            "max_seconds": config.max_seconds,
            "warmup": config.warmup,
            # The runner CLI rejects 0 ("max_errors.count should be greater
            # than 0", measured on a real worker), and the routes accept it —
            # so a literal zero kills the container at spawn. The no-errors
            # contract lives in the report instead: any errored request in
            # a completed point fails the run's benchmark_requests_clean.
            "max_errors": 1,
        }
        if self._seed is not None:
            payload["dataset_seed"] = self._seed
            payload["dataset_seed_random"] = False
        if sweep == "auto_tune":
            # A full sweep replaces the fixed point: adaptive ramp over the
            # same axis, SLO-targeted when the recipe names one.
            payload["auto_tune"] = True
            payload.pop("request_rate", None)
            payload.update(config.slo or {})
        return payload

    def _measure(self, label: str, record: dict, sweep: str) -> None:
        name = f"e2e-soak-{label.lower()}{'' if not sweep else '-sweep'}-{self._stamp}"
        benchmark = self.client.create_benchmark(
            name, self.model["id"], **self._benchmark_payload(sweep)
        )
        record["benchmark_id"] = benchmark["id"]
        if self._seed is None:
            # The server generated one; pin it so every later point and
            # run's warmup draw the same dataset.
            self._seed = benchmark.get("dataset_seed")
        state = self._await_terminal(benchmark["id"])
        record["benchmark_state"] = state
        record["generator_colocated"] = self._generator_colocated(benchmark["id"])
        if state != "completed":
            record["invalid_reason"] = f"benchmark_{state}"
            return
        rows = self.client.get_benchmark_results(benchmark["id"]) or []
        record["result_rows"] = len(rows)
        row = _primary_row(rows)
        if row is None:
            record["invalid_reason"] = "no_results"
            return
        record["metrics"] = {
            key: row.get(key)
            for key in (
                "tokens_per_second_mean",
                "time_to_first_token_p95",
                "inter_token_latency_p95",
                "request_total",
                "request_successful",
                "request_errored",
            )
        }
        metrics = record["metrics"]
        if not _finite_positive(
            metrics.get("tokens_per_second_mean"),
            metrics.get("time_to_first_token_p95"),
            metrics.get("inter_token_latency_p95"),
        ):
            record["invalid_reason"] = "metrics_missing"
        elif (
            metrics.get("request_successful") or 0
        ) < self.config.min_successful_requests:
            record["invalid_reason"] = "too_few_successful"
        else:
            record["valid"] = True

    def _await_terminal(self, benchmark_id: int) -> str:
        """Poll to a terminal state; a stuck benchmark is stopped.

        A benchmark that outlives its budget is stopped and waited for to
        a terminal state before anything resumes — a benchmark overlapping
        the load again would measure the load, not the model.
        """
        budget = self.config.max_seconds + POLL_MARGIN
        deadline = time.monotonic() + budget
        state = ""
        while time.monotonic() < deadline:
            state = (self.client.get_benchmark(benchmark_id) or {}).get("state") or ""
            if state in TERMINAL_STATES:
                return state
            time.sleep(10.0)
        logger.warning(
            f"Benchmark {benchmark_id} not terminal after {budget:.0f}s "
            f"(state {state!r}); stopping it"
        )
        try:
            self.client.stop_benchmark(benchmark_id)
        except Exception as e:
            raise BenchmarkStuckError(
                f"Stopping benchmark {benchmark_id} failed: {e}"
            ) from e
        deadline = time.monotonic() + self.config.stop_timeout
        while time.monotonic() < deadline:
            state = (self.client.get_benchmark(benchmark_id) or {}).get("state") or ""
            if state in TERMINAL_STATES:
                return state
            time.sleep(5.0)
        raise BenchmarkStuckError(
            f"Benchmark {benchmark_id} would not reach a terminal state after "
            f"being stopped; keeping the run quiet instead of resuming the "
            f"load over a live benchmark"
        )

    def _generator_colocated(self, benchmark_id: int) -> Optional[bool]:
        """Whether the benchmark's generator shares the target's worker.

        The product currently places the generator on the worker that
        holds the target instance (gpustack's placement, not a choice of
        this run), so a True here is a measurement limit the degradation
        judgment downgrades to a soft trend, not a hidden confounder.
        """
        worker_id = (self.client.get_benchmark(benchmark_id) or {}).get("worker_id")
        if worker_id is None:
            return None
        if self._instance_worker is None:
            for row in self._quiet_rows():
                if row.get("name") == self._instance:
                    self._instance_worker = row.get("worker_id")
                    break
        if self._instance_worker is None:
            return None
        return worker_id == self._instance_worker

    # -- the immediate confirmation retest ---------------------------------

    def _maybe_retest(self, record: dict, drivers, canaries, observer) -> None:
        """Retest a hard-degradation point once, immediately.

        The report accepts a hard breach only with a confirmation — either
        two consecutive breaching points or this retest. It is run at once
        because an hour later the state it measured is gone; the record
        pair (``retest_of``) carries the relation for the report to verify.
        """
        if (
            not record.get("valid")
            or record.get("retest_of")
            or record["label"] == "B0"
            or not self.config.hard_gate
            or record.get("generator_colocated")
            or record["label"] in self._retested
        ):
            return
        if self._baseline is None:
            return
        ratios = degradation_ratios(record.get("metrics") or {}, self._baseline)
        if not degradation_breach(ratios, hard=True):
            return
        self._retested.add(record["label"])
        logger.warning(
            f"{record['label']} breaches the hard degradation thresholds "
            f"({ratios}); retesting immediately"
        )
        retest = self.run_point(
            f"{record['label']}r",
            drivers=drivers,
            canaries=canaries,
            observer=observer,
            retest_of=record["label"],
        )
        retest_ratios = degradation_ratios(retest.get("metrics") or {}, self._baseline)
        record["confirms_breach"] = bool(
            retest.get("valid") and degradation_breach(retest_ratios, hard=True)
        )
        # The correction belongs in the file, not just memory.
        self._writer.write(record)


def _warmup_rng(seed: Optional[int]) -> random.Random:
    return random.Random(seed or 20261211)


def _primary_row(rows: Sequence[dict]) -> Optional[dict]:
    """The row a fixed point is judged from.

    A fixed point produces one grid cell; a sweep produces several, whose
    saturation row (the highest throughput) is the measurement.
    """
    if not rows:
        return None
    if len(rows) == 1:
        return rows[0]
    return max(rows, key=lambda row: row.get("tokens_per_second_mean") or 0.0)


def _finite_positive(*values) -> bool:
    return all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
        for value in values
    )
