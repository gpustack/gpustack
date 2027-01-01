"""What the load of an engine soak run reached, read from the product's
own monitoring.

Two sources, each optional, so a deployment that lacks one still gets a
verdict that names the targets it could not check:

- The model metrics API (a GPUStack with the metrics store) keeps the
  history of every replica's KV cache usage and of the requests running and
  waiting on it. The peaks of a run are read back from it when the run is
  judged, so they do not depend on the observer having sampled at the
  right moment.
- The worker's metrics exporter is the only place the preemption counter
  and the engine's own request and token totals are exposed. The observer
  scrapes it with every sample.
"""

import logging
import math
import re
from typing import Dict, List, Optional

import httpx

from e2e.utils.client import GPUStackClientError

logger = logging.getLogger(__name__)

# Engine metrics read from a worker exporter page. The counters are summed
# over a run; the gauges give peaks and, for the requests, the load in flight.
# The prefix cache counters are vLLM's; an engine that exposes none simply
# reports nothing for them, which the coverage reads as unknown.
COUNTERS = (
    "request_preemptions_total",
    "request_success_total",
    "prompt_tokens_total",
    "generation_tokens_total",
    "gpu_prefix_cache_hits",
    "gpu_prefix_cache_queries",
)
GAUGES = (
    "kv_cache_usage_ratio",
    "num_requests_running",
    "num_requests_waiting",
)
EXPORTER_METRICS = COUNTERS + GAUGES

# Metrics of the model metrics API the coverage is read from
HISTORY_METRICS = ("kv_usage", "running_requests", "waiting_requests")
# The API answers 120 points whatever the range asked for, and at its
# finest one every 15 seconds, which is how often the workers are scraped.
# A range of up to this many seconds is therefore answered with every
# stored sample; a longer one skips the spikes between its points.
FULL_RANGE = 1800

_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_exporter(page: str) -> Dict[str, Dict[str, float]]:
    """Per-replica values of the engine metrics in a worker exporter page.

    Series of one metric that differ only in other labels, such as the
    finished reasons of ``request_success_total``, are summed. A series
    that names no replica is skipped.

    Args:
        page: The text of a ``/metrics`` response.

    Returns:
        Replica name -> metric name -> value.
    """
    values: Dict[str, Dict[str, float]] = {}
    for line in page.splitlines():
        head, _, tail = line.partition(" ")
        metric, brace, labels = head.partition("{")
        metric = metric.rsplit(":", 1)[-1]
        if not brace or metric not in EXPORTER_METRICS:
            continue
        try:
            value = float(tail.split()[0])
        except (IndexError, ValueError):
            continue
        # NaN is how an exporter shows a value it does not have
        if not math.isfinite(value):
            continue
        name = dict(_LABEL.findall(labels)).get("model_instance_name")
        if name:
            entry = values.setdefault(name, {})
            entry[metric] = entry.get(metric, 0.0) + value
    return values


class EngineMetrics:
    """Reads the engine metrics of a model's replicas from the workers.

    Args:
        client: Logged-in GPUStack client for the management API.
        model_id: Model whose replicas are read.
    """

    def __init__(self, client, model_id: int):
        self.client = client
        self.model_id = model_id
        self._http = httpx.Client(timeout=10.0, trust_env=False)
        self._workers: Optional[Dict[int, dict]] = None
        self._exporters: Dict[int, str] = {}

    def close(self) -> None:
        self._http.close()

    def scrape(self, instances: List[dict]) -> Dict[str, Optional[dict]]:
        """Engine metrics of the given replica rows, keyed by replica name.

        Every exporter behind them is fetched once. A replica whose worker
        announces no exporter, or whose series are not on the page, maps to
        None, which keeps "not read" apart from "zero".
        """
        pages: Dict[str, str] = {}
        for instance in instances:
            url = self._exporter_url(instance.get("worker_id"))
            if url and url not in pages:
                try:
                    pages[url] = self._http.get(url).text
                except httpx.HTTPError as e:
                    logger.warning(
                        f"Worker metrics exporter at {url} did not answer: {e}"
                    )
                    pages[url] = ""
        values: Dict[str, Dict[str, float]] = {}
        for page in pages.values():
            for name, metrics in parse_exporter(page).items():
                values.setdefault(name, {}).update(metrics)
        return {
            instance["name"]: values.get(instance["name"])
            for instance in instances
            if instance.get("name")
        }

    def _exporter_url(self, worker_id: Optional[int]) -> Optional[str]:
        """Metrics exporter URL of a worker, or None when it has none."""
        worker = self._worker(worker_id)
        if not worker:
            return None
        if worker_id not in self._exporters:
            self._exporters[worker_id] = (
                f"http://{worker['ip']}:{worker['metrics_port']}/metrics"
                if worker.get("ip") and worker.get("metrics_port")
                else ""
            )
        return self._exporters[worker_id] or None

    def _worker(self, worker_id: Optional[int]) -> dict:
        """Worker row by id; empty when the worker list cannot be read."""
        if self._workers is None:
            try:
                listed = self.client.list_workers().get("items", [])
            except Exception as e:
                logger.warning(f"Worker list unavailable, engine metrics off: {e}")
                return {}
            self._workers = {worker.get("id"): worker for worker in listed}
        return self._workers.get(worker_id) or {}


def fetch_history(client, model_id: int, start: float, end: float) -> Optional[dict]:
    """Per-replica KV usage and request series over a range, from the model
    metrics API.

    The API is asked for ranges of at most half an hour so that every
    stored sample comes back however long the run was. A range it does not
    answer is kept as a gap: the peaks read from the rest can only be
    lower, never higher, than the real ones.

    Args:
        client: Logged-in GPUStack client for the management API.
        model_id: Model whose replicas the series describe.
        start: First epoch second of the range.
        end: Last epoch second of the range.

    Returns:
        ``series`` (metric -> replica name -> [timestamp, value] points),
        the ``step`` between points in seconds, the ``status`` the API gave
        each metric and the ``gaps`` it did not answer; None when the
        server does not offer the API or answered no range.
    """
    series: Dict[str, Dict[str, list]] = {metric: {} for metric in HISTORY_METRICS}
    status: Dict[str, str] = {}
    gaps: List[list] = []
    step = None
    span = int(end) - int(start)
    # Equal ranges rather than a short one at the end: the API answers no
    # range shorter than its minimum window
    count = max(1, math.ceil(span / FULL_RANGE))
    for index in range(count):
        chunk_start = int(start) + span * index // count
        chunk_end = int(start) + span * (index + 1) // count
        try:
            body = client.get_model_metrics(
                model_id, start=chunk_start, end=chunk_end, view="instances"
            )
        except (GPUStackClientError, httpx.HTTPError) as e:
            logger.warning(
                f"Model metrics of {chunk_start}..{chunk_end} unavailable: {e}"
            )
            gaps.append([chunk_start, chunk_end])
            continue
        step = step or body.get("step")
        offered = body.get("metrics") or {}
        for metric in HISTORY_METRICS:
            _absorb(series[metric], status, metric, offered.get(metric) or {})
    if not count - len(gaps):
        return None
    return {
        "source": "model_metrics_api",
        "step": step,
        "series": series,
        "status": status,
        "gaps": gaps,
    }


def _absorb(series: Dict[str, list], status: Dict[str, str], metric: str, entry: dict):
    """Add the points of one metric of one range to those collected so far.

    A range ends on the timestamp the next one starts with, so a point that
    is not later than the last one is the same point again.
    """
    if entry.get("status") != "available":
        status.setdefault(metric, entry.get("status") or "unknown")
        return
    status[metric] = "available"
    for item in entry.get("series") or []:
        name = (item.get("dimensions") or {}).get("model_instance_name")
        if not name:
            continue
        points = series.setdefault(name, [])
        for ts, value in item.get("points") or []:
            if not points or ts > points[-1][0]:
                points.append([ts, value])
