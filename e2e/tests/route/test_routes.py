"""
Test Case 21: Route lifecycle - create, access, modify weight, re-access
Test Case 22: Fallback Route - primary serves normally, standby takes over after it stops
Test Case 25: Weighted Route - traffic distribution across targets
Test Case 26: Weighted Route - traffic distribution across replicas
Test Case 27: Weighted Route - weight update redistributes traffic
"""

import json
import logging
import time

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import (
    wait_for_model_ready,
    wait_for_model_serving,
    wait_for_model_servable,
)

from .helpers import (  # noqa: F401 - LOW_GPU_UTILIZATION re-exported for readers of this module
    LOW_GPU_UTILIZATION,
    delete_route_if_exists,
    free_gpu_for,
    get_or_create_route,
    route_chat,
    verify_route_targets,
    wait_target_state,
)

logger = logging.getLogger(__name__)

# Requests per distribution measurement. With a two-target split the
# chi-square check below tolerates roughly +/-13 hits at 200 requests
# for an 80/20 configuration, which keeps the test stable without
# masking a real regression (e.g. swapped weights).
DISTRIBUTION_REQUESTS = 200

# Chi-square critical value, df=1, 99% confidence.
CHI2_CRITICAL_DF1_P99 = 6.63

# Builtin Prometheus is proxied at /prometheus (admin-only), not /v2.
PROMETHEUS_QUERY_PATH = "/prometheus/api/v1/query"

# Upper bound for the worker metrics aggregation plus one Prometheus
# scrape cycle after the traffic burst finishes.
METRICS_SCRAPE_TIMEOUT = 180

# Both fallback-test targets deploy this repository, one as the primary
# and one as the standby, so a fallback switch stays within deployed models.
FALLBACK_REPO_ID = "Qwen/Qwen3-0.6B"


def _measure_target_distribution(
    client: GPUStackClient,
    route_name: str,
    target_names: list,
    total: int = DISTRIBUTION_REQUESTS,
) -> dict:
    """Count how many requests each route target serves.

    Backends serve with --served-model-name set to the model name, so the
    response's `model` field identifies which target served the request.
    """
    counts = {name: 0 for name in target_names}
    for _ in range(total):
        served = route_chat(client, route_name).get("model")
        assert served in counts, (
            f"Response was served by unexpected model: {served!r} "
            f"(route targets: {target_names})"
        )
        counts[served] += 1
    return counts


def _assert_chi2_distribution(counts: dict, weights: dict) -> None:
    """Assert observed per-target counts fit the configured weights.

    Hits per target are Binomial(total, weight/total_weight); a chi-square
    goodness-of-fit check at 99% confidence rejects distributions that
    random fluctuation cannot explain.
    """
    total = sum(counts.values())
    total_weight = sum(weights.values())
    chi2 = 0.0
    for name, count in counts.items():
        expected = total * weights[name] / total_weight
        chi2 += (count - expected) ** 2 / expected

    logger.info(
        f"Distribution over {total} requests: {counts} "
        f"(weights {weights}, chi2={chi2:.2f})"
    )
    allure.attach(
        json.dumps(
            {"requests": total, "counts": counts, "weights": weights, "chi2": chi2},
            indent=2,
            ensure_ascii=False,
        ),
        name="Traffic distribution",
        attachment_type=allure.attachment_type.JSON,
    )
    assert chi2 <= CHI2_CRITICAL_DF1_P99, (
        f"Distribution {counts} deviates from weights {weights}: "
        f"chi2={chi2:.2f} > {CHI2_CRITICAL_DF1_P99}"
    )


def _query_instance_request_counts(client: GPUStackClient, model_ids: list) -> dict:
    """Per-replica finished-request counters from the builtin Prometheus.

    The worker metrics aggregator relabels each instance's
    vllm:request_success counter to gpustack:request_success with a
    model_instance_id label; sum by collapses the engine-side
    finished_reason label.
    """
    model_id_selector = "|".join(str(model_id) for model_id in model_ids)
    try:
        result = client._get(
            PROMETHEUS_QUERY_PATH,
            params={
                "query": (
                    "sum by (model_instance_id) "
                    f'(gpustack:request_success_total{{model_id=~"{model_id_selector}"}})'
                )
            },
        )
    except GPUStackClientError as e:
        if e.status_code == 404:
            pytest.skip("Builtin Prometheus is not enabled on this server")
        raise
    return {
        series["metric"]["model_instance_id"]: float(series["value"][1])
        for series in result["data"]["result"]
    }


def _wait_instance_count_deltas(
    client: GPUStackClient,
    model_ids: list,
    baseline: dict,
    expected_total: int,
    timeout: int = METRICS_SCRAPE_TIMEOUT,
) -> dict:
    """Poll Prometheus until per-instance counter deltas cover the burst.

    Counters are cumulative since engine start and scraping lags behind,
    so compare against a baseline taken before the burst and wait until
    every sent request shows up.
    """
    deadline = time.monotonic() + timeout
    while True:
        current = _query_instance_request_counts(client, model_ids)
        deltas = {
            instance_id: current.get(instance_id, 0.0) - baseline.get(instance_id, 0.0)
            for instance_id in set(current) | set(baseline)
        }
        scraped = sum(deltas.values())
        if scraped >= expected_total:
            return deltas
        if time.monotonic() > deadline:
            raise AssertionError(
                f"Metrics not fully scraped within {timeout}s: "
                f"{scraped}/{expected_total} requests visible (deltas: {deltas})"
            )
        time.sleep(5)


def _wait_route_served_by(
    client: GPUStackClient,
    route_name: str,
    target_name: str,
    timeout: int = 120,
    interval: int = 2,
) -> dict:
    """Probe chat completions until the fallback target serves them.

    After the primary stops, a client-visible 5xx is itself the failure
    the fallback exists to prevent: the request reached a dead target
    and neither the fallback trip absorbed it nor had the destinations
    re-derived yet. That fails the probe on the spot instead of being
    retried as noise.

    A success from the dying primary is different — the client got an
    answer, so nothing is broken — but it does not prove the fallback
    works, so the probe keeps going without passing. Only a success
    naming target_name (the response's `model` field) does.
    """
    deadline = time.monotonic() + timeout
    last_served = None
    while True:
        try:
            response = route_chat(client, route_name)
            last_served = response.get("model")
            if last_served == target_name:
                logger.info(f"Route {route_name} is served by '{target_name}'")
                return response
            logger.info(
                f"Request was served by the dying target {last_served!r}, "
                f"continuing until '{target_name}' serves"
            )
        except GPUStackClientError as e:
            if e.status_code in (502, 503, 504):
                raise AssertionError(
                    f"Client-visible HTTP {e.status_code} on route "
                    f"{route_name} after the primary stopped: the request "
                    "reached neither the fallback target (fallback_status_codes "
                    "did not absorb the failure) nor a re-derived route"
                ) from e
            raise
        if time.monotonic() > deadline:
            raise AssertionError(
                f"Route {route_name} was never served by '{target_name}' within "
                f"{timeout}s after the primary stopped (last response: "
                f"{last_served})"
            )
        time.sleep(interval)


@allure.feature("Routes")
@allure.story("Route Lifecycle")
@pytest.mark.route
@pytest.mark.runner_release
class TestRouteLifecycle:
    """Route lifecycle tests.

    Uses the session-scoped shared_vllm_model to avoid deploying
    a separate model just for route testing.
    """

    @allure.title("Create a Route, access the model through it, modify weight")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_route_lifecycle(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        shared_vllm_model,
        cleanup_routes,
    ):
        # Deployment tests scale every other model down to free GPUs, so
        # by the time a route test reuses the session-shared model it is
        # typically stopped; scale it back and wait until it serves.
        model, _ = model_helper.get_or_deploy_model(
            repo_id=e2e_config.models.default_model,
            source=e2e_config.models.source,
            name=shared_vllm_model["name"],
            backend="vLLM",
            backend_version=resolve_backend_version(e2e_config, "vLLM"),
            replicas=1,
            wait=True,
            timeout=e2e_config.models.deploy_timeout,
        )
        wait_for_model_servable(gpustack_client, model["name"])

        with allure.step("Create a Route for the shared model"):
            route = get_or_create_route(
                gpustack_client,
                name="e2e-test-route",
                categories=["llm"],
                targets=[
                    {
                        "model_id": shared_vllm_model["id"],
                        "weight": 100,
                    }
                ],
            )
            cleanup_routes.append(route["id"])
            allure.attach(
                json.dumps(route, indent=2, default=str, ensure_ascii=False),
                name="Created route",
                attachment_type=allure.attachment_type.JSON,
            )
            assert route["id"] > 0
            assert route["name"] == "e2e-test-route"

        with allure.step("Access the model via the Route"):
            response = wait_for_model_serving(gpustack_client, route["name"])
            assert response["choices"][0]["message"]["content"]

        with allure.step("Modify the Route weight to 50"):
            updated_targets = [
                {
                    "model_id": shared_vllm_model["id"],
                    "weight": 50,
                }
            ]
            updated = gpustack_client.update_model_route(
                route["id"],
                name=route["name"],
                categories=["llm"],
                targets=updated_targets,
            )
            allure.attach(
                json.dumps(updated, indent=2, default=str, ensure_ascii=False),
                name="Updated route",
                attachment_type=allure.attachment_type.JSON,
            )

        with allure.step("Verify the stored target weight is 50"):
            verify_route_targets(gpustack_client, updated["id"], updated_targets)

        with allure.step("Access the model via the Route after modification"):
            response = wait_for_model_serving(gpustack_client, route["name"])
            assert response["choices"][0]["message"]["content"]


@allure.feature("Routes")
@allure.story("Fallback Route")
@pytest.mark.route
@pytest.mark.runner_release
class TestFallbackRoute:
    """Fallback Route tests.

    Both targets of the fallback route are GPUStack-deployed models, so
    the test does not depend on an external provider: the primary target
    serves traffic, the standby target with weight 0 takes over only on
    the configured fallback status codes. Stopping the primary makes its
    route target unavailable, and the test verifies traffic then lands
    on the standby.
    """

    @allure.title(
        "Fallback Route: primary serves normally, "
        "standby takes over after the primary stops"
    )
    @allure.severity(allure.severity_level.CRITICAL)
    def test_fallback_route_normal_access(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
        cleanup_routes,
    ):
        primary_name = model_name(e2e_config, "e2e-fallback-primary")
        standby_name = model_name(e2e_config, "e2e-fallback-standby")
        route_name = "e2e-test-fallback-route"

        with allure.step("Remove leftover route with the same name"):
            delete_route_if_exists(gpustack_client, route_name)

        with allure.step("Free the GPU on a single-GPU environment"):
            # Also drops same-name leftovers that lack the reduced VRAM
            # share, so the deploy below recreates them with it.
            free_gpu_for(gpustack_client, model_helper, [primary_name, standby_name])

        with allure.step(f"Deploy or reuse two {FALLBACK_REPO_ID} models"):
            models = {}
            for name in (primary_name, standby_name):
                model, created = model_helper.get_or_deploy_model(
                    repo_id=FALLBACK_REPO_ID,
                    source=e2e_config.models.source,
                    name=name,
                    backend="vLLM",
                    backend_version=resolve_backend_version(e2e_config, "vLLM"),
                    replicas=1,
                    wait=False,
                    backend_parameters=[
                        "--gpu-memory-utilization",
                        LOW_GPU_UTILIZATION,
                    ],
                )
                if created:
                    cleanup_models.append(model["id"])
                model = wait_for_model_ready(
                    gpustack_client,
                    model["id"],
                    timeout=e2e_config.models.deploy_timeout,
                )
                model_helper.validate_ready_model(model)
                models[name] = model

        with allure.step("Create a Route with a standby fallback target"):
            targets = [
                {"model_id": models[primary_name]["id"], "weight": 100},
                {
                    "model_id": models[standby_name]["id"],
                    "weight": 0,
                    "fallback_status_codes": ["5xx", "4xx"],
                },
            ]
            route = gpustack_client.create_model_route(
                name=route_name, targets=targets, categories=["llm"]
            )
            cleanup_routes.append(route["id"])
            allure.attach(
                json.dumps(route, indent=2, default=str, ensure_ascii=False),
                name="Created fallback route",
                attachment_type=allure.attachment_type.JSON,
            )
            assert route["id"] > 0
            verify_route_targets(gpustack_client, route["id"], targets)

        with allure.step("Access the primary model under normal conditions"):
            response = wait_for_model_serving(gpustack_client, route["name"])
            allure.attach(
                json.dumps(response, indent=2, ensure_ascii=False),
                name="Route response",
                attachment_type=allure.attachment_type.JSON,
            )
            assert response["choices"][0]["message"]["content"]
            # Backends run with --served-model-name set to the model name,
            # so the response's `model` field identifies the target that
            # served the request.
            assert response.get("model") == primary_name, (
                f"Route was served by {response.get('model')!r} instead of the "
                f"primary target '{primary_name}' under normal conditions"
            )

        with allure.step("Stop the primary target to trigger the fallback"):
            model_helper.stop_model(models[primary_name]["id"], wait=True)
            wait_target_state(
                gpustack_client,
                route_id=route["id"],
                model_id=models[primary_name]["id"],
                state="unavailable",
            )

        with allure.step("Chat through the Route and verify the standby serves"):
            response = _wait_route_served_by(
                gpustack_client, route["name"], standby_name
            )
            allure.attach(
                json.dumps(response, indent=2, ensure_ascii=False),
                name="Fallback response",
                attachment_type=allure.attachment_type.JSON,
            )
            assert response["choices"][0]["message"]["content"]
            assert response.get("model") == standby_name, (
                f"Route was served by {response.get('model')!r} instead of the "
                f"standby target '{standby_name}' after the primary stopped"
            )


@allure.feature("Routes")
@allure.story("Weighted Route")
@pytest.mark.route
@pytest.mark.nvidia
@pytest.mark.slow
class TestRouteWeightDistribution:
    """Weighted Route traffic distribution tests.

    Two deployments of the same repo under different names serve as the
    route targets: backends run with --served-model-name set to the model
    name, so the response's `model` field identifies which target served
    each request. Per-replica distribution is read from the builtin
    Prometheus (gpustack:request_success_total by model_instance_id).

    Model A runs 2 replicas so the replica-level scenario can share the
    fixture. Each instance claims a reduced VRAM share
    (LOW_GPU_UTILIZATION) so the three instances fit on a single card;
    on a single-GPU environment other models are stopped first, the same
    policy as the fallback test.
    """

    MODEL_A = "e2e-weight-a"
    MODEL_B = "e2e-weight-b"
    REPLICAS_A = 2
    WEIGHT_A = 80
    WEIGHT_B = 20

    @pytest.fixture(scope="class")
    def weight_models(
        self,
        gpustack_client: GPUStackClient,
        model_helper,
        e2e_config: E2EConfig,
    ):
        """Deploy the two weight-test models once for the whole class."""
        free_gpu_for(gpustack_client, model_helper, [self.MODEL_A, self.MODEL_B])

        models, created = {}, []
        for name, replicas in ((self.MODEL_A, self.REPLICAS_A), (self.MODEL_B, 1)):
            model, was_created = model_helper.get_or_deploy_model(
                repo_id=e2e_config.models.default_model,
                source=e2e_config.models.source,
                name=name,
                backend="vLLM",
                backend_version=resolve_backend_version(e2e_config, "vLLM"),
                replicas=replicas,
                wait=False,
                backend_parameters=[
                    "--gpu-memory-utilization",
                    LOW_GPU_UTILIZATION,
                ],
            )
            if was_created:
                created.append(model["id"])
            model = wait_for_model_ready(
                gpustack_client,
                model["id"],
                timeout=e2e_config.models.deploy_timeout,
            )
            model_helper.validate_ready_model(model)
            models[name] = model
        logger.info(
            f"Weight test models ready: "
            f"{self.MODEL_A} (replicas={self.REPLICAS_A}), {self.MODEL_B} (replicas=1)"
        )

        yield models

        if e2e_config.test.cleanup:
            for model_id in created:
                try:
                    gpustack_client.delete_model(model_id)
                    logger.info(f"Cleaned up model: {model_id}")
                except Exception as e:
                    logger.warning(f"Failed to cleanup model {model_id}: {e}")

    def _weights(self) -> dict:
        return {self.MODEL_A: self.WEIGHT_A, self.MODEL_B: self.WEIGHT_B}

    def _create_weighted_route(
        self,
        gpustack_client: GPUStackClient,
        weight_models: dict,
        name: str,
        weight_a: int,
        weight_b: int,
    ) -> dict:
        route = get_or_create_route(
            gpustack_client,
            name=name,
            categories=["llm"],
            targets=[
                {"model_id": weight_models[self.MODEL_A]["id"], "weight": weight_a},
                {"model_id": weight_models[self.MODEL_B]["id"], "weight": weight_b},
            ],
        )
        allure.attach(
            json.dumps(route, indent=2, default=str, ensure_ascii=False),
            name=f"Route {name}",
            attachment_type=allure.attachment_type.JSON,
        )
        return route

    def _wait_for_weights_applied(
        self,
        gpustack_client: GPUStackClient,
        route_name: str,
        majority_target: str,
        timeout: int = 180,
    ) -> None:
        """Probe until the gateway has fully applied the updated weights.

        A successful response does not prove the new weights are live —
        the old distribution also serves. Probe batches until the
        expected majority target actually dominates, and only accept a
        batch that is also error-free: right after the weight update,
        the model rewrite (wasm plugin CR) and the endpoint selection
        (ingress / Envoy config) propagate as separate applies, and a
        request can be rewritten to one target yet delivered to the
        other's endpoint — the backend then answers 404 model-not-found
        naming the other target (e.g. requesting e2e-weight-b from the
        e2e-weight-a backend). Those transients are censused and
        attached, so a persistent rewrite/delivery desync shows up as
        errors-forever with data instead of a bare timeout; errors that
        never cease fail here, and the strict full measurements on both
        sides of the update stay error-intolerant.
        """
        target_names = [self.MODEL_A, self.MODEL_B]
        deadline = time.monotonic() + timeout
        census: dict = {}
        last_probe = {}
        while True:
            counts = {name: 0 for name in target_names}
            errors = 0
            for _ in range(30):
                try:
                    served = route_chat(gpustack_client, route_name).get("model")
                except GPUStackClientError as e:
                    if e.status_code not in (404, 502, 503, 504):
                        raise
                    census[e.status_code] = census.get(e.status_code, 0) + 1
                    errors += 1
                    continue
                assert served in counts, (
                    f"Response was served by unexpected model: {served!r} "
                    f"(route targets: {target_names})"
                )
                counts[served] += 1
            served_total = sum(counts.values())
            share = counts[majority_target] / served_total if served_total else 0.0
            last_probe = dict(counts, errors=errors)
            logger.info(
                f"Weight-update probe: {counts} errors={errors} "
                f"({majority_target}={share:.0%})"
            )
            # Midpoint between the old (20%) and new (80%) expected share,
            # and no request lost to the reconfiguration window.
            if errors == 0 and share > 0.5:
                if census:
                    allure.attach(
                        json.dumps(
                            {"census": census, "last_probe": last_probe},
                            ensure_ascii=False,
                        ),
                        name="Weight-update convergence errors",
                        attachment_type=allure.attachment_type.JSON,
                    )
                return
            if time.monotonic() > deadline:
                raise AssertionError(
                    f"Updated weights not applied within {timeout}s: "
                    f"last probe {last_probe}, client-visible error "
                    f"census {census} (a never-ceasing 404/5xx census means "
                    "the model rewrite and endpoint selection disagree "
                    "persistently, not a propagation window)"
                )
            time.sleep(2)

    @allure.title("Traffic splits across targets per configured weights (80/20)")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_target_weight_distribution(
        self,
        gpustack_client: GPUStackClient,
        weight_models,
        cleanup_routes,
    ):
        with allure.step("Create a Route with weights 80/20"):
            route = self._create_weighted_route(
                gpustack_client,
                weight_models,
                "e2e-test-route-weight",
                self.WEIGHT_A,
                self.WEIGHT_B,
            )
            cleanup_routes.append(route["id"])

        with allure.step("Wait for the Route to serve"):
            wait_for_model_serving(gpustack_client, route["name"], max_tokens=1)

        with allure.step(
            f"Send {DISTRIBUTION_REQUESTS} requests and count per-target hits"
        ):
            counts = _measure_target_distribution(
                gpustack_client, route["name"], [self.MODEL_A, self.MODEL_B]
            )

        with allure.step("Verify the distribution fits the configured weights"):
            _assert_chi2_distribution(counts, self._weights())

    @allure.title("Replicas of a scaled target split the target's share evenly")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_replica_weight_distribution(
        self,
        gpustack_client: GPUStackClient,
        weight_models,
        cleanup_routes,
    ):
        model_ids = [weight_models[name]["id"] for name in (self.MODEL_A, self.MODEL_B)]

        with allure.step("Create a Route with weights 80/20"):
            route = self._create_weighted_route(
                gpustack_client,
                weight_models,
                "e2e-test-route-replica-weight",
                self.WEIGHT_A,
                self.WEIGHT_B,
            )
            cleanup_routes.append(route["id"])

        with allure.step("Wait for the Route to serve"):
            wait_for_model_serving(gpustack_client, route["name"], max_tokens=1)

        with allure.step("Map each target model to its serving instances"):
            layout = {}
            for name in (self.MODEL_A, self.MODEL_B):
                model = weight_models[name]
                instances = gpustack_client.list_model_instances(model_id=model["id"])[
                    "items"
                ]
                layout[name] = {
                    "model_id": model["id"],
                    "weight": self._weights()[name],
                    "instances": [
                        {
                            "id": instance["id"],
                            "name": instance.get("name"),
                            "worker_name": instance.get("worker_name"),
                        }
                        for instance in instances
                    ],
                }
            assert len(layout[self.MODEL_A]["instances"]) == self.REPLICAS_A
            allure.attach(
                json.dumps(layout, indent=2, ensure_ascii=False),
                name="Model-instance layout",
                attachment_type=allure.attachment_type.JSON,
            )

        with allure.step("Record per-replica request counter baseline"):
            baseline = _query_instance_request_counts(gpustack_client, model_ids)
            allure.attach(
                json.dumps(baseline, indent=2, ensure_ascii=False),
                name="Instance counter baseline",
                attachment_type=allure.attachment_type.JSON,
            )

        with allure.step(
            f"Send {DISTRIBUTION_REQUESTS} requests and count per-target hits"
        ):
            counts = _measure_target_distribution(
                gpustack_client, route["name"], [self.MODEL_A, self.MODEL_B]
            )

        with allure.step("Verify the target-level distribution (80/20)"):
            _assert_chi2_distribution(counts, self._weights())

        with allure.step("Wait for per-replica counters to be scraped"):
            deltas = _wait_instance_count_deltas(
                gpustack_client,
                model_ids,
                baseline,
                expected_total=DISTRIBUTION_REQUESTS,
            )

        with allure.step("Attach per-instance traffic with model context"):
            for entry in layout.values():
                for instance in entry["instances"]:
                    requests = deltas.get(str(instance["id"]), 0.0)
                    instance["requests"] = requests
                    instance["share"] = requests / DISTRIBUTION_REQUESTS
            allure.attach(
                json.dumps(layout, indent=2, ensure_ascii=False),
                name="Model-instance traffic",
                attachment_type=allure.attachment_type.JSON,
            )

        with allure.step(
            f"Verify each replica of {self.MODEL_A} serves ~"
            f"{self.WEIGHT_A / self.REPLICAS_A:.0f}% of traffic"
        ):
            expected_share = (
                self.WEIGHT_A / (self.WEIGHT_A + self.WEIGHT_B) / self.REPLICAS_A
            )
            for instance in layout[self.MODEL_A]["instances"]:
                share = instance["share"]
                logger.info(
                    f"Replica {instance['name']} (id={instance['id']}) served "
                    f"{share:.1%} (expected ~{expected_share:.0%})"
                )
                # Endpoint LB within a target approximates round-robin but
                # is affected by connection reuse; allow +/-10 percentage
                # points around the even share.
                assert expected_share - 0.10 <= share <= expected_share + 0.10, (
                    f"Replica {instance['name']} served {share:.1%} of traffic, "
                    f"expected ~{expected_share:.0%}"
                )

    @allure.title("Weight update redistributes traffic (80/20 -> 20/80)")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_weight_update_redistributes_traffic(
        self,
        gpustack_client: GPUStackClient,
        weight_models,
        cleanup_routes,
    ):
        with allure.step("Create a Route with weights 80/20"):
            route = self._create_weighted_route(
                gpustack_client,
                weight_models,
                "e2e-test-route-weight-update",
                self.WEIGHT_A,
                self.WEIGHT_B,
            )
            cleanup_routes.append(route["id"])

        with allure.step("Wait for the Route to serve"):
            wait_for_model_serving(gpustack_client, route["name"], max_tokens=1)

        with allure.step("Measure the initial distribution"):
            counts = _measure_target_distribution(
                gpustack_client, route["name"], [self.MODEL_A, self.MODEL_B]
            )
            _assert_chi2_distribution(counts, self._weights())

        with allure.step("Update the weights to 20/80"):
            flipped_targets = [
                {
                    "model_id": weight_models[self.MODEL_A]["id"],
                    "weight": self.WEIGHT_B,
                },
                {
                    "model_id": weight_models[self.MODEL_B]["id"],
                    "weight": self.WEIGHT_A,
                },
            ]
            updated = gpustack_client.update_model_route(
                route["id"],
                name=route["name"],
                categories=["llm"],
                targets=flipped_targets,
            )
            allure.attach(
                json.dumps(updated, indent=2, default=str, ensure_ascii=False),
                name="Updated route",
                attachment_type=allure.attachment_type.JSON,
            )

        with allure.step("Verify the stored weights flipped to 20/80"):
            verify_route_targets(gpustack_client, updated["id"], flipped_targets)

        with allure.step("Wait for the new weights to take effect"):
            self._wait_for_weights_applied(
                gpustack_client, route["name"], majority_target=self.MODEL_B
            )

        with allure.step("Measure the flipped distribution"):
            flipped = _measure_target_distribution(
                gpustack_client, route["name"], [self.MODEL_A, self.MODEL_B]
            )
            _assert_chi2_distribution(
                flipped, {self.MODEL_A: self.WEIGHT_B, self.MODEL_B: self.WEIGHT_A}
            )
