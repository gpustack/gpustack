"""Route load-balancing policies beyond weights: plain round-robin and
session affinity.

A route without target weights load-balances round-robin, so traffic
reaches every replica in a near-even split; with the session-affinity
plugin keyed on a header, all requests carrying one session land on a
single replica while a fresh session is free to land elsewhere.
Per-replica attribution comes from the builtin Prometheus counters, the
same source the weight-distribution tests use.
"""

import logging

import time

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import (
    wait_for_condition,
    wait_for_model_ready,
    wait_for_model_serving,
)

from .helpers import (
    LOW_GPU_UTILIZATION,
    delete_route_if_exists,
    free_gpu_for,
    get_or_create_route,
    route_chat,
)
from .test_routes import _query_instance_request_counts, _wait_instance_count_deltas

logger = logging.getLogger(__name__)

REPLICAS = 2
REQUESTS_PER_CASE = 16
SESSION_HEADER = "x-e2e-session"
ROUTE_WARMUP_TIMEOUT = 240
# Round-robin hands out targets strictly in turn, so a measured burst
# must split evenly; the tolerance only absorbs gateway-internal retries
# landing a re-dispatched request on the next target in the rotation.
RR_BALANCE_TOLERANCE = 2


def _wait_route_serving(
    gpustack_client: GPUStackClient,
    route_name: str,
    timeout: int = ROUTE_WARMUP_TIMEOUT,
) -> dict:
    """Drive the route until it serves steadily.

    Two convergence windows follow a fresh route or a newly added replica:
    the gateway may briefly answer 503 (endpoint selection not applied yet,
    or the new replica not yet in the rotation) or 404 (rewrite applied to
    one target, delivery to another). Both heal on their own, so keep
    sending spaced requests until a stretch of them succeeds, which also
    lets the load balancer observe every replica before the measured
    burst starts.
    """
    deadline = time.monotonic() + timeout
    response = None
    successes = 0
    while successes < 6:
        try:
            response = wait_for_model_serving(
                gpustack_client, route_name, max_tokens=16
            )
            successes += 1
            time.sleep(2)
        except GPUStackClientError as e:
            successes = 0
            if e.status_code not in (404, 503) or time.monotonic() > deadline:
                raise
            time.sleep(5)
    return response


def _wait_instance_deltas(
    gpustack_client: GPUStackClient,
    model_id: int,
    baseline: dict,
    expected_total: int,
) -> dict:
    """Per-instance deltas once the counters have caught up with a burst.

    Prometheus scraping lags the requests, so an immediate read can
    undercount a replica — including to zero, which would break both the
    balance and the pinning assertions for reasons unrelated to routing.
    """
    return _wait_instance_count_deltas(
        gpustack_client, [model_id], baseline, expected_total
    )


@allure.feature("Route")
@allure.story("Load-Balancing Policies")
@pytest.mark.route
@pytest.mark.nvidia
@pytest.mark.slow
class TestRoutePolicies:
    """Round-robin and session-affinity behavior on a two-replica target."""

    ROUTE_RR = "e2e-policy-round-robin"
    ROUTE_SA = "e2e-policy-session-affinity"

    @pytest.fixture(scope="class")
    def policy_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
    ) -> dict:
        """One model with two low-footprint replicas as the shared target."""
        name = model_name(e2e_config, "e2e-policy-target")
        free_gpu_for(gpustack_client, model_helper, [name])
        backend_parameters = [
            "--gpu-memory-utilization",
            LOW_GPU_UTILIZATION,
            # The reduced utilization must still hold the KV cache for
            # the context length; cap it so two replicas also fit on a
            # 16 GB card instead of only on 48 GB ones.
            "--max-model-len",
            "8192",
        ]
        model, created = model_helper.get_or_deploy_model(
            repo_id=e2e_config.models.default_model,
            source=e2e_config.models.source,
            name=name,
            backend="vLLM",
            backend_version=resolve_backend_version(e2e_config, "vLLM"),
            replicas=1,
            wait=True,
            backend_parameters=backend_parameters,
        )
        # Bring the replicas up one at a time: two simultaneous cold starts
        # on one card race each other's CUDA initialization and one of them
        # reliably exits before serving.
        gpustack_client.update_model(
            model["id"],
            name=model["name"],
            replicas=REPLICAS,
        )
        model = wait_for_model_ready(
            gpustack_client,
            model["id"],
            timeout=e2e_config.models.deploy_timeout,
        )
        # A ready model still counts while only one replica serves; the
        # distribution assertions need every replica behind the route.
        wait_for_condition(
            lambda: gpustack_client.get_model(model["id"]).get("ready_replicas", 0)
            >= REPLICAS,
            timeout=e2e_config.models.deploy_timeout,
            interval=10,
            description="all policy-target replicas to become ready",
        )
        model_helper.validate_ready_model(model)
        yield model
        if created and e2e_config.test.cleanup:
            model_helper.stop_model(model["id"], wait=True)
            model_helper.delete_model_and_wait(model["id"])

    @pytest.fixture(scope="class", autouse=True)
    def cleanup_policy_routes(
        self, gpustack_client: GPUStackClient, e2e_config: E2EConfig
    ):
        yield
        if e2e_config.test.cleanup:
            for route_name in (self.ROUTE_RR, self.ROUTE_SA):
                delete_route_if_exists(gpustack_client, route_name)

    @allure.title("A weightless route round-robins across replicas")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_round_robin_reaches_every_replica(
        self, gpustack_client: GPUStackClient, policy_model: dict
    ):
        route = get_or_create_route(
            gpustack_client,
            name=self.ROUTE_RR,
            categories=["llm"],
            targets=[{"model_id": policy_model["id"]}],
        )
        assert route, "Failed to create the round-robin route"
        _wait_route_serving(gpustack_client, self.ROUTE_RR)

        baseline = _query_instance_request_counts(gpustack_client, [policy_model["id"]])
        for _ in range(REQUESTS_PER_CASE):
            response = route_chat(gpustack_client, self.ROUTE_RR)
            assert response["choices"][0]["message"] is not None

        deltas = _wait_instance_deltas(
            gpustack_client, policy_model["id"], baseline, REQUESTS_PER_CASE
        )
        serving = {k: v for k, v in deltas.items() if v > 0}
        assert len(serving) >= REPLICAS, (
            f"Round-robin route served {len(serving)} of {REPLICAS} "
            f"replicas (deltas: {deltas})"
        )
        # Full coverage alone would also hold under random or least-load
        # balancing; round-robin must additionally split near-evenly.
        # Warmup traffic is already excluded by the baseline snapshot.
        total = sum(serving.values())
        expected = total / REPLICAS
        off_balance = {
            instance: delta
            for instance, delta in serving.items()
            if abs(delta - expected) > RR_BALANCE_TOLERANCE
        }
        assert not off_balance, (
            f"Round-robin split {total} requests unevenly across "
            f"{REPLICAS} replicas (expected ~{expected} each, tolerance "
            f"{RR_BALANCE_TOLERANCE}): {serving}"
        )

    @allure.title("Session affinity pins one session to one replica")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_session_affinity_pins_header_sessions(
        self, gpustack_client: GPUStackClient, policy_model: dict
    ):
        route = get_or_create_route(
            gpustack_client,
            name=self.ROUTE_SA,
            categories=["llm"],
            targets=[{"model_id": policy_model["id"]}],
            plugins={
                "session-affinity": {
                    "enabled": True,
                    "sessionKeys": [{"header": SESSION_HEADER}],
                }
            },
        )
        stored = gpustack_client.get_model_route(route["id"])
        plugins = stored.get("plugins") or {}
        assert (plugins.get("session-affinity") or {}).get(
            "enabled"
        ), f"Session-affinity plugin not stored on the route: {plugins}"

        _wait_route_serving(gpustack_client, self.ROUTE_SA)
        baseline = _query_instance_request_counts(gpustack_client, [policy_model["id"]])

        def _session_hits(session_value: str) -> dict:
            """Deltas attributable to one session's request burst."""
            start = _query_instance_request_counts(
                gpustack_client, [policy_model["id"]]
            )
            for _ in range(REQUESTS_PER_CASE):
                response = route_chat(
                    gpustack_client,
                    self.ROUTE_SA,
                    extra_headers={SESSION_HEADER: session_value},
                )
                assert response["choices"][0]["message"] is not None
            return _wait_instance_deltas(
                gpustack_client, policy_model["id"], start, REQUESTS_PER_CASE
            )

        pinned = _session_hits("e2e-session-one")
        assert (
            sum(1 for v in pinned.values() if v > 0) == 1
        ), f"Session one spread across replicas (deltas: {pinned})"

        other = _session_hits("e2e-session-two")
        assert (
            sum(1 for v in other.values() if v > 0) == 1
        ), f"Session two spread across replicas (deltas: {other})"

        total = _wait_instance_deltas(
            gpustack_client, policy_model["id"], baseline, 2 * REQUESTS_PER_CASE
        )
        assert sum(1 for v in total.values() if v > 0) >= 1
