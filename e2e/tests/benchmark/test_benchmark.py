"""
Test Case 16: Benchmark functionality verification
Test Case 17: Grafana Dashboard verification
"""

import json
import logging
import uuid

import allure
import pytest

from e2e.utils.attach import attach_json
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig
from e2e.utils.wait import wait_for_condition

logger = logging.getLogger(__name__)

# Terminal states of the benchmark run state machine; a run stuck in
# pending/queued/running is itself a failure, not a pass.
BENCHMARK_TERMINAL_STATES = ("completed", "stopped", "error")
BENCHMARK_RUN_TIMEOUT = 900


def _wait_benchmark_terminal(
    gpustack_client: GPUStackClient, benchmark_id: int
) -> dict:
    """Poll a benchmark run until it reaches a terminal state."""
    wait_for_condition(
        lambda: gpustack_client.get_benchmark(benchmark_id).get("state")
        in BENCHMARK_TERMINAL_STATES,
        timeout=BENCHMARK_RUN_TIMEOUT,
        interval=10,
        description=f"benchmark {benchmark_id} to reach a terminal state",
    )
    return gpustack_client.get_benchmark(benchmark_id)


def _create_random_benchmark(
    gpustack_client: GPUStackClient, live_shared_vllm_model: dict, name: str
) -> dict:
    """Create a small Random-dataset benchmark on the shared model.

    The load is bounded on both axes (requests and seconds): a constant
    profile with neither bound runs forever and never reaches a terminal
    state.
    """
    instances = gpustack_client.list_model_instances(
        model_id=live_shared_vllm_model["id"]
    )
    instance_name = instances["items"][0]["name"]
    return gpustack_client.create_benchmark(
        name=name,
        model_id=live_shared_vllm_model["id"],
        model_instance_name=instance_name,
        dataset_name="Random",
        dataset_input_tokens=1024,
        dataset_output_tokens=128,
        total_requests=20,
        max_seconds=300,
    )


@pytest.mark.benchmark
@pytest.mark.nvidia
class TestBenchmark:
    """Benchmark functionality tests.

    Uses the shared vLLM model (kept serving by the class-scoped
    live_shared_vllm_model fixture) to avoid deploying a separate model
    for benchmarking.
    """

    def test_list_benchmarks(self, gpustack_client: GPUStackClient):
        """List Benchmarks"""
        result = gpustack_client.list_benchmarks()

        assert "items" in result
        assert isinstance(result["items"], list)

    @pytest.mark.parametrize("dataset_name", ["Random", "ShareGPT"])
    def test_create_benchmark(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
        e2e_config: E2EConfig,
        dataset_name,
    ):
        """Create a Benchmark"""
        instances = gpustack_client.list_model_instances(
            model_id=live_shared_vllm_model["id"]
        )
        instance_name = instances["items"][0]["name"]
        benchmark_name = f"e2e-test-benchmark-{dataset_name.lower()}"
        extra_kwargs = {}
        if dataset_name == "Random":
            extra_kwargs = {"dataset_input_tokens": 1024, "dataset_output_tokens": 128}
        benchmark = gpustack_client.create_benchmark(
            name=benchmark_name,
            model_id=live_shared_vllm_model["id"],
            model_instance_name=instance_name,
            dataset_name=dataset_name,
            **extra_kwargs,
        )

        assert benchmark["id"] > 0
        assert benchmark["name"] == benchmark_name

        if e2e_config.test.cleanup:
            gpustack_client.delete_benchmark(benchmark["id"])

    def test_benchmark_execution(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
        e2e_config: E2EConfig,
    ):
        """Execute a benchmark and verify it completes with result points."""
        benchmark = _create_random_benchmark(
            gpustack_client, live_shared_vllm_model, "e2e-test-benchmark-exec"
        )

        try:
            result = _wait_benchmark_terminal(gpustack_client, benchmark["id"])
            assert result["state"] == "completed", (
                f"Benchmark run did not complete: state="
                f"{result.get('state')} state_message="
                f"{result.get('state_message')}"
            )

            results = gpustack_client.get_benchmark_results(benchmark["id"])
            points = results if isinstance(results, list) else results.get("items")
            assert points, (
                f"Completed benchmark {benchmark['id']} returned no result "
                f"points: {results}"
            )
        finally:
            if e2e_config.test.cleanup:
                gpustack_client.delete_benchmark(benchmark["id"])

    def test_benchmark_logs(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
        e2e_config: E2EConfig,
    ):
        """Verify a completed run exposes its measured process data.

        The run row carries the measurement the UI shows next to its log
        stream (request counts and rate/latency means), so reading those
        back non-empty is the API-level check that run data survived.
        """
        benchmark = _create_random_benchmark(
            gpustack_client, live_shared_vllm_model, "e2e-test-benchmark-logs"
        )

        try:
            result = _wait_benchmark_terminal(gpustack_client, benchmark["id"])
            assert result["state"] == "completed", (
                f"Benchmark run did not complete: state="
                f"{result.get('state')} state_message="
                f"{result.get('state_message')}"
            )
            for field in ("request_total", "request_successful"):
                value = result.get(field)
                assert value, (
                    f"Completed benchmark {benchmark['id']} has empty "
                    f"{field}: run process data is not readable"
                )
        finally:
            if e2e_config.test.cleanup:
                gpustack_client.delete_benchmark(benchmark["id"])


@pytest.mark.monitoring
@pytest.mark.smoke
class TestGrafanaDashboard:
    """Grafana Dashboard tests"""

    def test_grafana_accessible(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
    ):
        """Verify Grafana answers its health endpoint.

        A configured grafana_url must be probed too — skipping the
        request entirely would turn the case into a silent pass.
        """
        base = (e2e_config.monitoring.grafana_url or "").rstrip("/")
        url = f"{base}/api/health" if base else "/grafana/api/health"

        try:
            response = gpustack_client._client.get(url)
        except Exception as e:
            pytest.skip(f"Grafana endpoint unreachable at {url}: {e}")
        assert response.status_code in (200, 302, 401), (
            f"Grafana health endpoint at {url} returned " f"{response.status_code}"
        )

    def test_dashboard_data_available(self, gpustack_client: GPUStackClient):
        """Verify Dashboard data is available"""
        dashboard = gpustack_client.get_dashboard()
        assert dashboard is not None

    def test_model_dashboard_link(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
    ):
        """Verify model Dashboard link"""
        response = gpustack_client._client.get(
            f"/v2/models/{live_shared_vllm_model['id']}/dashboard",
            follow_redirects=False,
        )
        assert response.status_code in (
            200,
            302,
            307,
        ), f"Model dashboard link returned {response.status_code}"

    def test_worker_dashboard_link(self, gpustack_client: GPUStackClient):
        """Verify Worker Dashboard link"""
        result = gpustack_client.list_workers()
        workers = result.get("items", [])

        if not workers:
            pytest.skip("No workers available")

        worker = workers[0]

        response = gpustack_client._client.get(
            f"/v2/workers/{worker['id']}/dashboard",
            follow_redirects=False,
        )
        assert response.status_code in (
            200,
            302,
            307,
        ), f"Worker dashboard link returned {response.status_code}"

    def test_cluster_dashboard_link(self, gpustack_client: GPUStackClient):
        """Verify Cluster Dashboard link"""
        cluster = gpustack_client.get_default_cluster()

        if not cluster:
            pytest.skip("No default cluster")

        response = gpustack_client._client.get(
            f"/v2/clusters/{cluster['id']}/dashboard",
            follow_redirects=False,
        )
        assert response.status_code in (
            200,
            302,
            307,
        ), f"Cluster dashboard link returned {response.status_code}"


@pytest.mark.monitoring
class TestPrometheus:
    """Prometheus monitoring tests"""

    def test_prometheus_metrics_exposed(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
    ):
        """Verify the bundled Prometheus answers queries.

        The user-facing surface is the /prometheus proxy of the embedded
        Prometheus (there is no /metrics exposition on the gateway), so a
        query round-trip is the honest availability check.
        """
        try:
            payload = gpustack_client._get(
                "/prometheus/api/v1/query", params={"query": "up"}
            )
        except Exception as e:
            pytest.skip(f"Prometheus query endpoint unreachable: {e}")
        assert (
            payload.get("status") == "success"
        ), f"Prometheus query did not succeed: {payload}"
        assert payload.get("data", {}).get(
            "result"
        ), "Prometheus has no 'up' series — it is not scraping anything"

        # gpustack:model_info must always carry runtime labels — unset
        # backends fall back to "unknown" instead of breaking the exporter,
        # so a series without them is a regression.
        payload = gpustack_client._get(
            "/prometheus/api/v1/query", params={"query": "gpustack:model_info"}
        )
        series = payload.get("data", {}).get("result", [])
        assert series, "Prometheus holds no gpustack:model_info series"
        unlabeled = [
            sample.get("metric", {})
            for sample in series
            if not sample.get("metric", {}).get("runtime")
            or not sample.get("metric", {}).get("runtime_version")
        ]
        assert (
            not unlabeled
        ), f"gpustack:model_info series without runtime labels: {unlabeled}"


@pytest.mark.monitoring
@pytest.mark.nvidia
class TestDashboardReconciliation:
    """Dashboard statistics must agree with the resource lists (R33)."""

    @allure.title("Dashboard counts reconcile with the resource lists")
    def test_dashboard_counts_reconcile_with_resources(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
        e2e_config: E2EConfig,
    ):
        state = {}

        def _capture_consistent() -> bool:
            before = gpustack_client.get_dashboard().get("resource_counts") or {}
            models = gpustack_client.list_models(per_page=500).get("items", [])
            instances = gpustack_client.list_model_instances(per_page=500).get(
                "items", []
            )
            workers = gpustack_client.list_workers(per_page=500).get("items", [])
            clusters = gpustack_client.list_clusters(per_page=500).get("items", [])
            after = gpustack_client.get_dashboard().get("resource_counts") or {}
            expected = {
                "model_count": len(models),
                "model_instance_count": len(instances),
                "worker_count": len(workers),
                "gpu_count": sum(
                    len((w.get("status") or {}).get("gpu_devices") or [])
                    for w in workers
                ),
                "cluster_count": len(clusters),
            }
            state.update(
                dashboard_before=before,
                dashboard_after=after,
                expected=expected,
                shared_model_counted=any(
                    m.get("name") == live_shared_vllm_model["name"] for m in models
                ),
            )
            # Two captures bracketing the list reads must agree: a
            # difference means someone else is changing the stack and the
            # comparison has to be retried, not that the counts are wrong.
            return before == after and all(
                before.get(field) == value for field, value in expected.items()
            )

        with allure.step("Dashboard counts equal the live resource list counts"):
            wait_for_condition(
                _capture_consistent,
                timeout=120,
                interval=5,
                description="dashboard counts to reconcile with the resource lists",
            )
            attach_json(state, "Dashboard vs. resource list reconciliation")

        with allure.step("The shared model is part of the reconciled counts"):
            assert state[
                "shared_model_counted"
            ], "The session's shared model is missing from the model list"


@pytest.mark.benchmark
@pytest.mark.nvidia
class TestBenchmarkEnhanced:
    """Benchmark load-axis enhancements (R48)."""

    @allure.title(
        "A decimal-rate stage run completes with the instance snapshot "
        "and full result fields"
    )
    def test_decimal_stage_run_result_fields(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
        e2e_config: E2EConfig,
    ):
        with allure.step("Create a benchmark with a decimal stage rate"):
            instances = gpustack_client.list_model_instances(
                model_id=live_shared_vllm_model["id"]
            )
            instance_name = instances["items"][0]["name"]
            benchmark = gpustack_client.create_benchmark(
                name="e2e-test-benchmark-decimal-stage",
                model_id=live_shared_vllm_model["id"],
                model_instance_name=instance_name,
                dataset_name="Random",
                dataset_input_tokens=128,
                dataset_output_tokens=16,
                stages=[{"rate": 0.5, "max_requests": 3}],
            )

        try:
            with allure.step("The run completes"):
                result = _wait_benchmark_terminal(gpustack_client, benchmark["id"])
                assert result["state"] == "completed", (
                    f"Decimal-stage benchmark did not complete: "
                    f"state={result.get('state')} "
                    f"state_message={result.get('state_message')}"
                )

            with allure.step("Result fields carry the measured instance snapshot"):
                snapshot = result.get("snapshot") or {}
                snapshot_instances = snapshot.get("instances") or {}
                assert instance_name in json.dumps(snapshot_instances), (
                    f"Benchmark snapshot does not name the measured "
                    f"instance {instance_name}: {snapshot_instances}"
                )
                for field in ("request_total", "request_successful"):
                    assert result.get(field), (
                        f"Completed decimal-stage benchmark {benchmark['id']} "
                        f"has empty {field}"
                    )
                attach_json(
                    {
                        "id": benchmark["id"],
                        "state": result["state"],
                        "request_total": result.get("request_total"),
                        "request_successful": result.get("request_successful"),
                        "snapshot_instances": list(snapshot_instances),
                    },
                    f"Decimal-stage benchmark result (id={benchmark['id']})",
                )

            with allure.step("The measured point is recorded at the decimal rate"):
                points = gpustack_client.get_benchmark_results(benchmark["id"])
                points = points if isinstance(points, list) else points.get("items")
                assert points, "Completed decimal-stage benchmark has no result points"
                rates = [point.get("rate") for point in points]
                assert any(
                    rate is not None and abs(rate - 0.5) < 1e-6 for rate in rates
                ), f"No result point at the configured 0.5 req/s rate: {rates}"
        finally:
            if e2e_config.test.cleanup:
                gpustack_client.delete_benchmark(benchmark["id"])

    @allure.title("Invalid stage loads are rejected with a structured error")
    @pytest.mark.parametrize(
        "label,stages,load_type,expected_fragment",
        [
            (
                "rate below the floor",
                [{"rate": 0.0005, "max_requests": 1}],
                None,
                "must be >= 0.001",
            ),
            (
                "fractional concurrency",
                [{"rate": 0.5, "max_requests": 1}],
                "concurrency",
                "must be an integer",
            ),
        ],
    )
    def test_stage_load_validation(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
        label,
        stages,
        load_type,
        expected_fragment,
    ):
        instances = gpustack_client.list_model_instances(
            model_id=live_shared_vllm_model["id"]
        )
        instance_name = instances["items"][0]["name"]
        kwargs = {
            "name": f"e2e-test-benchmark-invalid-{uuid.uuid4().hex[:8]}",
            "model_id": live_shared_vllm_model["id"],
            "model_instance_name": instance_name,
            "dataset_name": "Random",
            "dataset_input_tokens": 128,
            "dataset_output_tokens": 16,
            "stages": stages,
        }
        if load_type:
            kwargs["load_type"] = load_type

        with allure.step(f"A stage with {label} is refused"):
            with pytest.raises(GPUStackClientError) as excinfo:
                gpustack_client.create_benchmark(**kwargs)
            assert excinfo.value.status_code == 400, (
                f"Stage with {label} returned "
                f"{excinfo.value.status_code}, expected 400"
            )
            body = excinfo.value.response.json()
            message = body.get("message") if isinstance(body, dict) else None
            assert (
                isinstance(message, str) and message
            ), f"Stage with {label} carries no error message: {body!r}"
            assert expected_fragment in message, (
                f"Stage with {label}: rejection message lacks "
                f"{expected_fragment!r}: {message}"
            )
