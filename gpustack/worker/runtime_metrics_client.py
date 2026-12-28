import http.client
import logging
from typing import Optional
import requests
from prometheus_client.parser import text_string_to_metric_families
from prometheus_client.openmetrics.parser import (
    text_string_to_metric_families as openmetrics_text_string_to_metric_families,
)
from concurrent.futures import ThreadPoolExecutor, wait
from time import monotonic

from gpustack.schemas.models import BackendEnum
from gpustack.worker.kv_conductor_metrics import (
    kv_conductor_health_metrics,
    parse_kv_conductor_workers,
)

logger = logging.getLogger(__name__)

_CONDUCTOR_WORKERS_MAX_BYTES = 1024 * 1024
_CONDUCTOR_PROBES = ("/health", "/workers")

OPENMETRICS_CONTENT_TYPE = "application/openmetrics-text"

BackendVersionAPI = {
    BackendEnum.VLLM.value: ["version"],
    BackendEnum.SGLANG.value: ["server_info", "get_server_info"],
    BackendEnum.ASCEND_MINDIE.value: ["info"],
}


def parse_metrics_text(
    text: str, content_type: Optional[str] = None, *, raise_on_error: bool = False
):
    """
    Parse an exposition response, picking the parser that matches its content type.

    Runtimes serving OpenMetrics (such as vLLM with the Rust frontend) declare a
    counter by its base name and suffix the samples with _total. The Prometheus
    text parser reports those samples as separate untyped families instead, which
    leaves every counter family empty and breaks the unified metric mapping.
    """
    # Media types are case-insensitive, so a runtime answering with
    # "Application/OpenMetrics-Text" must not be sent down the text path.
    if content_type and OPENMETRICS_CONTENT_TYPE in content_type.lower():
        try:
            return list(openmetrics_text_string_to_metric_families(text))
        except Exception as e:
            logger.warning(
                f"Failed to parse OpenMetrics exposition, falling back to the "
                f"Prometheus text format. Counter families will come back empty "
                f"and their samples as untyped ones, so counter-derived metrics "
                f"are expected to be missing until this parses: {e}"
            )
    try:
        return list(text_string_to_metric_families(text))
    except Exception as e:
        # Materialized here on purpose: left lazy, a malformed payload would
        # raise while the caller iterates and be retried as if it were a
        # request failure, which no amount of retrying can fix.
        logger.warning(f"Failed to parse metrics exposition: {e}")
        if raise_on_error:
            raise ValueError("Invalid metrics exposition") from e
        return []


class MetricsScrapeResult(dict):
    """A mapping compatible result with a bounded collection outcome."""

    def __init__(self, metrics=None, *, status: str):
        super().__init__(metrics or {})
        self.status = status


class Config:
    def __init__(
        self,
        timeout=3,
        max_retries=2,
        base_delay=1,
        max_delay=3,
        insecure_tls=True,
        batch_timeout=10,
    ):
        self.timeout = timeout
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.insecure_tls = insecure_tls
        self.batch_timeout = batch_timeout


class Client:
    def __init__(self, config=None):
        self.config = config or Config()
        self._executor = None
        self._inflight = {}

    def fetch_metrics_from_endpoint(self, endpoint, path="/metrics"):
        url = f"http://{endpoint}{path}"

        logger.trace(f"Fetching metrics from {url}")

        for attempt in range(self.config.max_retries + 1):
            try:
                resp = requests.get(
                    url,
                    timeout=self.config.timeout,
                    verify=not self.config.insecure_tls,
                )
                if resp.status_code == 200:
                    try:
                        families = parse_metrics_text(
                            resp.text,
                            resp.headers.get("Content-Type"),
                            raise_on_error=True,
                        )
                    except ValueError:
                        return MetricsScrapeResult(status="parse_error")
                    metrics = {f.name: f for f in families if f.samples}
                    return MetricsScrapeResult(
                        metrics, status="success" if metrics else "empty"
                    )
                else:
                    logger.warning(
                        f"[{endpoint}] Attempt {attempt + 1}: Bad status {resp.status_code}"
                    )
            except Exception as e:
                logger.error(f"[{endpoint}] Attempt {attempt + 1}: Error {e}")
            # Exponential backoff
            if attempt < self.config.max_retries:
                delay = min(
                    self.config.base_delay * (2**attempt), self.config.max_delay
                )
                import time

                time.sleep(delay)
        return MetricsScrapeResult(status="error")

    def _fetch_batch(self, endpoints, fetch, max_workers=16):
        """Bound batch latency and reuse threads still finishing timed-out HTTP."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="runtime-metrics"
            )
        deadline = monotonic() + self.config.batch_timeout
        self._inflight = {
            key: future for key, future in self._inflight.items() if not future.done()
        }
        futures = {}
        for endpoint in endpoints:
            key = (fetch.__name__, endpoint)
            if key in self._inflight:
                # A previous batch may belong to a retired generation. Keep its
                # thread bounded, but never publish its late result as this batch.
                continue
            future = self._executor.submit(fetch, endpoint)
            self._inflight[key] = future
            futures[future] = endpoint
        if not futures:
            return {}
        done, pending = wait(futures, timeout=max(0, deadline - monotonic()))
        results = {}
        for future in done:
            try:
                results[futures[future]] = future.result()
            except Exception as exc:
                logger.warning("Runtime probe failed for %s: %s", futures[future], exc)
        for future in pending:
            # Pending work must not build up behind unresponsive endpoints.
            future.cancel()
        return results

    def fetch_metrics_from_endpoints(
        self, endpoints, max_workers=16, *, conductors=None, motor_routers=()
    ):
        # The batch shares one latency budget across both native protocols.
        endpoints = tuple(endpoints)
        conductors = conductors or {}
        if conductors or motor_routers:

            def fetch_probe(probe):
                if isinstance(probe, tuple):
                    endpoint, path = probe
                    return self._fetch_kv_conductor_probe(
                        endpoint, path, conductors[endpoint]
                    )
                if probe in motor_routers:
                    return self.fetch_metrics_from_endpoint(
                        probe, "/metrics?type=motor"
                    )
                return self.fetch_metrics_from_endpoint(probe)

            probes = [
                probe
                for endpoint in endpoints
                for probe in (
                    [(endpoint, path) for path in _CONDUCTOR_PROBES]
                    if endpoint in conductors
                    else [endpoint]
                )
            ]
            results = self._fetch_batch(probes, fetch_probe, max_workers)
        else:
            results = self._fetch_batch(
                endpoints, self.fetch_metrics_from_endpoint, max_workers
            )
        return {
            endpoint: (
                self._merge_kv_conductor_probes(endpoint, results)
                if endpoint in conductors
                else results.get(endpoint, MetricsScrapeResult(status="error"))
            )
            for endpoint in endpoints
        }

    def _fetch_kv_conductor_probe(
        self, endpoint: str, path: str, model_name: str
    ) -> MetricsScrapeResult:
        host, port = endpoint.rsplit(":", 1)
        host = host.strip("[]")
        conn = http.client.HTTPConnection(host, int(port), timeout=self.config.timeout)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            if path == "/health":
                healthy = response.status == 200 and response.read(3) == b"OK"
                return MetricsScrapeResult(
                    kv_conductor_health_metrics(healthy), status="success"
                )
            if response.status != 200:
                return MetricsScrapeResult(status="error")
            body = response.read(_CONDUCTOR_WORKERS_MAX_BYTES + 1)
            if len(body) > _CONDUCTOR_WORKERS_MAX_BYTES:
                return MetricsScrapeResult(status="parse_error")
            return MetricsScrapeResult(
                parse_kv_conductor_workers(body, model_name), status="success"
            )
        except (OSError, http.client.HTTPException):
            if path == "/health":
                return MetricsScrapeResult(
                    kv_conductor_health_metrics(False), status="error"
                )
            return MetricsScrapeResult(status="error")
        except (ValueError, RecursionError):
            return MetricsScrapeResult(status="parse_error")
        finally:
            conn.close()

    @staticmethod
    def _merge_kv_conductor_probes(endpoint, results):
        metrics = {}
        status = "success"
        for path in _CONDUCTOR_PROBES:
            result = results.get((endpoint, path))
            if result is not None:
                metrics.update(result)
                if result.status == "parse_error":
                    status = "parse_error"
            if status == "success" and (result is None or result.status != "success"):
                status = "error"
        return MetricsScrapeResult(metrics, status=status)

    def fetch_runtime_versions(self, endpoints):
        def fetch_version(endpoint):
            return self.fetch_runtime_version_from_endpoint(
                endpoint, endpoints[endpoint]
            )

        return self._fetch_batch(endpoints, fetch_version)

    def fetch_runtime_version_from_endpoint(
        self, endpoint: str, runtime: str
    ) -> Optional[str]:
        """
        Try to fetch the runtime version from all possible API paths. Return on first success.
        Log last error or warning for troubleshooting.
        """

        paths = BackendVersionAPI.get(runtime)
        if paths is None:
            return None

        error_msg = ""
        warning_msg = ""
        for path in paths:
            url = f"http://{endpoint}/{path}"
            try:
                resp = requests.get(
                    url,
                    timeout=self.config.timeout,
                    verify=not self.config.insecure_tls,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("version", None)
                else:
                    warning_msg = f"[{endpoint}] Bad status {resp.status_code} when fetching {runtime} version from {url}"
            except Exception as e:
                error_msg = (
                    f"[{endpoint}] Error {e} when fetching {runtime} version from {url}"
                )

        if error_msg:
            logger.error(error_msg)
        elif warning_msg:
            logger.warning(warning_msg)
        return None
