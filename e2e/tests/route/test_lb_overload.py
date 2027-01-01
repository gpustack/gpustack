"""LB overload behavior tests (gpustack/gpustack#6522).

Product-level e2e cases for the two gateway LB plugin (gpustack-lb)
defects fixed in gpustack/gpustack-higress-plugins#45 (0.1.2)

"""

import logging
import time
from typing import Optional

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import wait_for_model_ready

from .helpers import (
    CAP_REJECT_ERROR,
    LOW_GPU_UTILIZATION,
    HeldStream,
    assert_error_body,
    attach_evidence,
    attach_json,
    error_body,
    free_gpu_for,
    get_or_create_route,
    hold_slow_request,
    live_target_counts,
    release_holds,
    route_chat,
    wait_cap_reject,
    wait_holds_done,
    wait_no_candidate_reject,
    wait_route_lb_mode,
    wait_route_serving,
    wait_target_state,
)

logger = logging.getLogger(__name__)

# Concurrency caps for the seeded targets. The saturated target (B)
# fills with a single request; the spacious ones (A, C) keep headroom so
# the reservation walk can land on them.
CAP_SATURATED = 1
CAP_SPACIOUS = 8

# Weight making the weighted winner all but certain: the dice roll over
# the weight span leaves a 2/(N+2) chance of picking another target, so
# a served probe means the split was rewritten, not that the dice hit.
WINNER_WEIGHT = 1_000_000
LOSER_WEIGHT = 1

# Paces the retries while pinning the seeded shape: a probe or hold
# broken by the propagation window (gateway transient, non-sticky
# landing) is released and retried with a fresh session after this
# wait.
SEED_SETTLE_WAIT = 5

# The load shape P1-1 seeds, held by pinned sessions: B saturated at its
# single slot and strictly least loaded, C strictly above B, A strictly
# above C — the issue's 90/1/2 matrix in miniature.
SEED_SHAPE = {"a": 5, "b": 1, "c": 2}

# Header carrying the session id the route's session-affinity chain
# reads (the plugin's default first key).
SESSION_HEADER = "session-id"

# Statuses retried as gateway propagation noise: the rewrite/delivery
# desync 404 and the gateway 5xx both settle on their own once the
# route's rules land.
TRANSIENT_STATUSES = (404, 502, 503, 504)

PROBE_TIMEOUT = 120

# The LB matchRule (and its cap) reaches the gateway asynchronously
# after a route is created; until it lands, the ingress's own weighted
# destination serves — same split, no cap accounting. Probes retry
# through that window with a census instead of failing on it.
LB_WARMUP_TIMEOUT = 240

# The P1-1 shape pinning retries against this wall-clock budget: the
# affinity rule rides the same asynchronous gateway propagation the
# warm-up timeout covers, and quick retries can all fall inside that
# window.
SEEDING_TIMEOUT = LB_WARMUP_TIMEOUT

# A held stream spends its max_tokens budget before finishing; on a
# slow GPU under several concurrent holds this is minutes at worst.
HOLD_RELEASE_TIMEOUT = 360

MODEL_ROLES = ("a", "b", "c")


def ensure_model_running(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    model: dict,
    timeout: int,
) -> dict:
    """Scale a stopped model back to one replica (self-healing guard).

    A test that stopped a target (P0-3) can fail before restoring it,
    so later suites re-check the live state instead of trusting the
    earlier cleanup.
    """
    current = gpustack_client.get_model(model["id"])
    if current.get("replicas"):
        return current
    logger.info(
        f"Model '{model['name']}' (id={model['id']}) is stopped, "
        "scaling back to 1 replica"
    )
    return model_helper.scale_model(model["id"], replicas=1, wait=True, timeout=timeout)


class SessionSlot:
    """One session-id keeping a single held request on its affinity owner.

    Session affinity pins the session to the target that served it, so
    relaunching the same session-id after a hold completes returns the
    slot to the same target: the seeded shape stays stable through the
    probe phase without re-running the balancer's tie-breaks. ``errors``
    collects relaunch failures for the report.
    """

    def __init__(
        self,
        client: GPUStackClient,
        route_name: str,
        session_id: str,
        target: str,
        hold_kwargs: dict,
    ):
        self.session_id = session_id
        self.target = target
        self.errors: list = []
        self.hold: Optional[HeldStream] = None
        self._client = client
        self._route_name = route_name
        self._headers = {SESSION_HEADER: session_id}
        self._hold_kwargs = dict(hold_kwargs)

    def ensure(self, timeout: float = 45) -> Optional[str]:
        """(Re)launch the held request if it is not in flight.

        Returns the target the launch landed on, or None when the hold
        was already in flight.
        """
        if self.hold is not None and not self.hold.done.is_set():
            return None
        self.hold = hold_slow_request(
            self._client,
            self._route_name,
            headers=self._headers,
            **self._hold_kwargs,
        )
        return self.hold.wait_target(timeout)

    def stop(self) -> None:
        """Abort the held request; the slot will not relaunch."""
        if self.hold is not None:
            self.hold.abort()


@pytest.fixture(scope="module")
def lb_models(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
):
    """Deploy the three small models shared by every LB overload test.

    Three deployments of the default model under distinct names, each
    claiming a reduced VRAM share so all fit on one card, mirroring
    TestRouteWeightDistribution.weight_models. The response ``model``
    field of a served request names the target that served it, which is
    how every test here attributes traffic.
    """
    names = {role: model_name(e2e_config, f"e2e-lb-{role}") for role in MODEL_ROLES}
    free_gpu_for(gpustack_client, model_helper, list(names.values()))

    models, created = {}, []
    for role in MODEL_ROLES:
        model, was_created = model_helper.get_or_deploy_model(
            repo_id=e2e_config.models.default_model,
            source=e2e_config.models.source,
            name=names[role],
            backend="vLLM",
            backend_version=resolve_backend_version(e2e_config, "vLLM"),
            replicas=1,
            wait=False,
            backend_parameters=[
                "--gpu-memory-utilization",
                LOW_GPU_UTILIZATION,
            ],
        )
        if was_created:
            created.append(model["id"])
        models[role] = wait_for_model_ready(
            gpustack_client,
            model["id"],
            timeout=e2e_config.models.deploy_timeout,
        )
        model_helper.validate_ready_model(models[role])
    logger.info(
        f"LB overload test models ready: {[models[r]['name'] for r in MODEL_ROLES]}"
    )

    yield models

    if e2e_config.test.cleanup:
        for model_id in created:
            try:
                gpustack_client.delete_model(model_id)
                logger.info(f"Cleaned up model: {model_id}")
            except Exception as e:
                logger.warning(f"Failed to cleanup model {model_id}: {e}")


@pytest.fixture(scope="module")
def hold_body_kwargs(gpustack_client: GPUStackClient, lb_models: dict) -> dict:
    """Extra chat body keeping held requests generating predictably long.

    ignore_eos makes a hold spend its full max_tokens budget, so the
    reservation window does not depend on when the model would emit EOS.
    A 400 means the backend genuinely rejects the field — fall back to
    plain max_tokens with a loud log. Anything else transient (the
    reconfiguration desync 404, gateway 5xx) is retried before the
    verdict, so a settling gateway cannot silently degrade the holds.
    """
    deadline = time.monotonic() + 90
    while True:
        try:
            gpustack_client.chat_completion(
                model=lb_models["a"]["name"],
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=16,
                ignore_eos=True,
            )
            return {"ignore_eos": True}
        except GPUStackClientError as e:
            if e.status_code == 400:
                logger.warning(
                    f"ignore_eos rejected by the serving path ({e}); "
                    "held requests rely on max_tokens alone"
                )
                return {}
            if e.status_code not in TRANSIENT_STATUSES or time.monotonic() > deadline:
                raise
            logger.info(
                f"Capability probe hit transient {e.status_code}, retrying: {e}"
            )
            time.sleep(3)


@allure.feature("Routes")
@allure.story("LB Overload")
@pytest.mark.route
@pytest.mark.nvidia
@pytest.mark.slow
class TestLBCapRejection:
    """P0 cases: the 429 cap rejection contract and its surroundings.

    One route whose single target B allows a single concurrent request
    (max_running_requests: 1) is the whole stage: a slow held request
    occupies the slot, probes observe the rejection, and stopping B
    empties the candidate set.
    """

    ROUTE_NAME = "e2e-test-route-lb-cap"

    def _cap_route(
        self,
        gpustack_client: GPUStackClient,
        lb_models: dict,
        cleanup_routes: list,
    ) -> dict:
        """Create (or retarget) the single-target cap route."""
        route = get_or_create_route(
            gpustack_client,
            name=self.ROUTE_NAME,
            categories=["llm"],
            targets=[
                {
                    "model_id": lb_models["b"]["id"],
                    "weight": 100,
                    "max_running_requests": CAP_SATURATED,
                }
            ],
        )
        cleanup_routes.append(route["id"])
        return route

    @allure.title("LB cap rejection answers 429 with the documented body")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_cap_reject_returns_429_with_documented_body(
        self,
        gpustack_client: GPUStackClient,
        lb_models: dict,
        hold_body_kwargs: dict,
        cleanup_routes: list,
    ):
        with allure.step(
            "Create a route whose single target allows 1 concurrent request"
        ):
            route = self._cap_route(gpustack_client, lb_models, cleanup_routes)

        with allure.step("Wait for the route to serve"):
            wait_route_serving(gpustack_client, route["name"])

        with allure.step("Occupy the target's only slot with a slow request"):
            holds = [
                hold_slow_request(gpustack_client, route["name"], **hold_body_kwargs)
            ]
            target = holds[0].wait_target()
            attach_evidence(
                "Held slot occupation",
                [
                    f"The slow streaming request is served by '{target}' "
                    f"and keeps its only slot "
                    f"(max_running_requests={CAP_SATURATED}) occupied "
                    "until released — every later probe must observe the "
                    "cap rejection."
                ],
                {"held_target": target, "hold_body_kwargs": hold_body_kwargs},
            )

        with allure.step("Probe for the documented 429 cap rejection"):
            body = wait_cap_reject(
                gpustack_client,
                route["name"],
                holds=holds,
                hold_kwargs=hold_body_kwargs,
                timeout=LB_WARMUP_TIMEOUT,
            )
            attach_json(body, "Cap rejection body")

        with allure.step("Release the slot before the next test"):
            release_holds(holds, timeout=HOLD_RELEASE_TIMEOUT)

    @allure.title("LB reservation is released when the in-flight request completes")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_reservation_released_after_completion(
        self,
        gpustack_client: GPUStackClient,
        lb_models: dict,
        hold_body_kwargs: dict,
        cleanup_routes: list,
    ):
        with allure.step(
            "Create a route whose single target allows 1 concurrent request"
        ):
            route = self._cap_route(gpustack_client, lb_models, cleanup_routes)

        with allure.step("Wait for the route to serve"):
            wait_route_serving(gpustack_client, route["name"])

        cycles = []
        for cycle in (1, 2):
            with allure.step(f"Cycle {cycle}: occupy the slot and hit the cap"):
                holds = [
                    hold_slow_request(
                        gpustack_client, route["name"], **hold_body_kwargs
                    )
                ]
                target = holds[0].wait_target()
                wait_cap_reject(
                    gpustack_client,
                    route["name"],
                    holds=holds,
                    hold_kwargs=hold_body_kwargs,
                    timeout=LB_WARMUP_TIMEOUT,
                )

            with allure.step(f"Cycle {cycle}: wait for the held request to complete"):
                # Natural completion, not an abort: P0-2 is exactly the
                # release-after-completion contract.
                wait_holds_done(holds, timeout=HOLD_RELEASE_TIMEOUT)

            with allure.step(f"Cycle {cycle}: the next request serves normally"):
                response = route_chat(gpustack_client, route["name"], max_tokens=16)
                assert response.get("choices"), f"Response has no choices: {response}"
                assert (
                    response.get("model") == lb_models["b"]["name"]
                ), f"Route was served by {response.get('model')!r} after release"
                cycles.append({"cycle": cycle, "held_target": target})

        attach_evidence(
            "Repeated 429/200 cycles (no stale reservation growth)",
            [
                f"{len(cycles)} full cycles: each occupied the slot, "
                "confirmed the documented 429 rejection, let the held "
                "request complete naturally, and was then served by the "
                "same target — the reservation is released on completion "
                "and repeated cycles do not degrade."
            ],
            cycles,
        )

    @allure.title("LB max_running_requests")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_no_candidate_still_rejects_503(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        lb_models: dict,
        e2e_config: E2EConfig,
        cleanup_routes: list,
    ):
        with allure.step(
            "Create a route whose single target allows 1 concurrent request"
        ):
            route = self._cap_route(gpustack_client, lb_models, cleanup_routes)

        with allure.step("Wait for the route to serve"):
            wait_route_serving(gpustack_client, route["name"])

        with allure.step("Stop the only target model, emptying the candidate set"):
            model_helper.stop_model(lb_models["b"]["id"], wait=True)
            wait_target_state(
                gpustack_client,
                route_id=route["id"],
                model_id=lb_models["b"]["id"],
                state="unavailable",
            )

        with allure.step(
            "Probe for the documented 503 no-candidate rejection (never 429)"
        ):
            body = wait_no_candidate_reject(gpustack_client, route["name"])
            attach_json(body, "No-candidate rejection body")

        with allure.step("Restart the target for the downstream suites"):
            restarted = ensure_model_running(
                gpustack_client,
                model_helper,
                lb_models["b"],
                timeout=e2e_config.models.deploy_timeout,
            )
            attach_json(
                {"replicas": restarted.get("replicas")},
                f"Restored {lb_models['b']['name']}",
            )


@allure.feature("Routes")
@allure.story("LB Overload")
@pytest.mark.route
@pytest.mark.nvidia
@pytest.mark.slow
class TestLBCapFallbackOrder:
    """P1-1: the reservation walk falls back by score, not publish order.

    A scored route over A, B, C (caps 8/1/8, all weight 0, published in
    that order) with least-load and session affinity enabled. Session
    affinity gives the test a steering wheel: a session-id sticks to
    whichever target served it first, so one quick probe reveals a
    fresh session's owner and the slow held request on the same session
    lands there too. Spending fresh sessions this way builds the
    issue's shape deterministically: B saturated at its single slot and
    strictly least loaded, C strictly above B, A strictly above C. The
    probe itself carries no session, so only least-load scores it: it
    selects B (lowest inflight), finds it full, and the walk's next
    candidate reveals the implementation — the fixed score-descending
    walk lands on C, while 0.1.1's published-order walk lands on A, the
    first published target.
    """

    ROUTE_NAME = "e2e-test-route-lb-score"

    def _score_route(
        self,
        gpustack_client: GPUStackClient,
        lb_models: dict,
        cleanup_routes: list,
    ) -> dict:
        route = get_or_create_route(
            gpustack_client,
            name=self.ROUTE_NAME,
            categories=["llm"],
            targets=[
                {
                    "model_id": lb_models[role]["id"],
                    "weight": 0,
                    "max_running_requests": cap,
                }
                for role, cap in (
                    ("a", CAP_SPACIOUS),
                    ("b", CAP_SATURATED),
                    ("c", CAP_SPACIOUS),
                )
            ],
            plugins={
                "least-load": {"enabled": True},
                "session-affinity": {
                    "enabled": True,
                    "sessionKeys": [{"header": SESSION_HEADER}],
                },
            },
        )
        cleanup_routes.append(route["id"])
        return route

    def _precondition_met(self, counts: dict, names: dict) -> bool:
        """B saturated, strictly least loaded, C strictly between B and A.

        B full with the lowest inflight is what makes least-load select a
        saturated candidate, so the probe exercises the reservation walk;
        C above B gives C the better fallback score, so the fixed walk
        lands on C; A above C is the first-published target 0.1.1 would
        wrongly try first; A and C below their caps keep both reservable,
        so the outcome is observable rather than another rejection.
        """
        return (
            counts[names["b"]] == CAP_SATURATED
            and counts[names["b"]] < counts[names["c"]] < counts[names["a"]]
            and counts[names["a"]] < CAP_SPACIOUS
            and counts[names["c"]] < CAP_SPACIOUS
        )

    def _pin_seeded_shape(
        self,
        gpustack_client: GPUStackClient,
        route_name: str,
        names: dict,
        hold_body_kwargs: dict,
    ) -> list:
        """Pin one held request per seeded slot with repeated session-ids.

        A session-id sticks to whichever target served it first, so one
        quick probe on a fresh session reveals its owner, and the slow
        held request on the same session lands on that owner too. The
        loop spends fresh sessions until every target holds its seeded
        count; a session bound to an already-satisfied target is simply
        abandoned, and a hold landing elsewhere means the affinity rule
        was not live for that pair — released and retried with the next
        fresh session, under the seeding budget.
        """
        needed = {names[role]: SEED_SHAPE[role] for role in MODEL_ROLES}
        slots, transients, non_sticky = [], 0, []
        attempt = 0
        deadline = time.monotonic() + SEEDING_TIMEOUT
        while any(needed.values()):
            if time.monotonic() > deadline:
                raise AssertionError(
                    f"Could not pin the seeded load shape within "
                    f"{SEEDING_TIMEOUT}s: still needed {needed} with "
                    f"{len(slots)} hold(s) placed; {transients} transient "
                    f"probe(s) and {len(non_sticky)} non-sticky hold "
                    f"landing(s) were retried (last: {non_sticky[-3:]}). "
                    f"The gateway's session affinity never became usable "
                    f"for steering the seeded shape."
                )
            attempt += 1
            session_id = f"chat-{attempt:03d}"
            try:
                owner = route_chat(
                    gpustack_client,
                    route_name,
                    extra_headers={SESSION_HEADER: session_id},
                ).get("model")
            except GPUStackClientError as e:
                if e.status_code not in TRANSIENT_STATUSES:
                    raise
                # the reconfiguration desync or a gateway 5xx; both
                # settle on their own
                transients += 1
                time.sleep(SEED_SETTLE_WAIT)
                continue
            if needed.get(owner, 0) <= 0:
                # bound to a satisfied target; abandon this session
                continue
            slot = SessionSlot(
                gpustack_client, route_name, session_id, owner, hold_body_kwargs
            )
            try:
                landed = slot.ensure()
            except AssertionError as e:
                # the launch never reserved anywhere (e.g. the desync
                # 404); the session is spent and the next one is tried
                transients += 1
                logger.info(f"Hold launch failed, will retry: {e}")
                slot.stop()
                time.sleep(SEED_SETTLE_WAIT)
                continue
            if landed != owner:
                non_sticky.append(
                    {"session": session_id, "probed": owner, "landed": landed}
                )
                logger.info(
                    f"Session {session_id} probed '{owner}' but its hold "
                    f"landed on '{landed}'; the affinity rule was not "
                    f"live for the pair, releasing and retrying"
                )
                slot.stop()
                time.sleep(SEED_SETTLE_WAIT)
                continue
            needed[owner] -= 1
            slots.append(slot)
        counts = live_target_counts([slot.hold for slot in slots], list(names.values()))
        attach_evidence(
            "Seeded holds pinned by sticky sessions",
            [
                "In-flight holds per target: "
                + ", ".join(
                    f"{names[role]}={counts[names[role]]}" for role in MODEL_ROLES
                )
                + " — B saturated at its single slot and strictly least "
                "loaded, C strictly above B, A strictly above C; exactly "
                "the shape the probe fires from. Each hold rides a "
                "session-id whose quick probe landed on its target, so "
                "the affinity binding pins the hold (and its refills "
                "during the probe phase) there."
                + (
                    f" {transients} transient probe(s) and "
                    f"{len(non_sticky)} non-sticky landing(s) were retried "
                    f"on the way."
                    if transients or non_sticky
                    else " No retries were needed."
                )
            ],
            {
                "holds": [{"session": s.session_id, "target": s.target} for s in slots],
                "live_counts": counts,
                "retried_transients": transients,
                "retried_non_sticky": non_sticky,
            },
        )
        return slots

    def _refill_slots(self, slots: list) -> list:
        """Re-launch completed slot holds; returns any drift records.

        The same session-id returns to its affinity owner, so a re-fill
        actively maintains the seeded shape instead of re-running the
        balancer's tie-breaks. A relaunch that fails outright (e.g. the
        reconfiguration desync 404) is recorded on the slot and retried
        on the next pass — the shape check keeps the probe from firing
        while a slot is empty.
        """
        drifted = []
        for slot in slots:
            try:
                landed = slot.ensure()
            except AssertionError as e:
                slot.errors.append(str(e))
                logger.warning(
                    f"Slot {slot.session_id} relaunch failed, will retry: {e}"
                )
                continue
            if landed is not None and landed != slot.target:
                drifted.append({"session": slot.session_id, "landed": landed})
        return drifted

    def _slot_error_evidence(self, slots: list) -> list:
        return [{"session": s.session_id, "errors": s.errors} for s in slots]

    def _probe_fallback_lands_on_c(
        self,
        gpustack_client: GPUStackClient,
        route_name: str,
        names: dict,
        slots: list,
    ) -> None:
        """Probe the route until the reservation walk's fallback lands on C.

        Every pass re-fills slot holds that completed and re-checks the
        precondition, so a probe only ever fires from the deterministic
        shape. A probe landing elsewhere is censused; on gpustack-lb
        0.1.1 the published-order walk serves the first-published A
        instead of the next-best C, so misses pile up until the deadline
        and fail with the evidence attached.
        """
        deadline = time.monotonic() + PROBE_TIMEOUT
        misses = []
        while True:
            drifted = self._refill_slots(slots)
            assert not drifted, (
                f"Session relaunches left their affinity owners: {drifted} "
                f"(slot errors: {self._slot_error_evidence(slots)})"
            )
            counts = live_target_counts(
                [slot.hold for slot in slots], list(names.values())
            )
            if not self._precondition_met(counts, names):
                # A hold finished right before the probe; the re-fill in
                # the next pass repairs it.
                if time.monotonic() > deadline:
                    raise AssertionError(
                        f"The seeded shape did not stay stable enough to "
                        f"probe within {PROBE_TIMEOUT}s; last counts: "
                        f"{counts}, slot errors: "
                        f"{self._slot_error_evidence(slots)}"
                    )
                time.sleep(1)
                continue
            try:
                response = route_chat(gpustack_client, route_name)
            except GPUStackClientError as e:
                if e.status_code not in TRANSIENT_STATUSES:
                    raise
                # the reconfiguration desync (rewritten to one target,
                # delivered to another's backend) heals on its own
                misses.append({"transient": e.status_code, "detail": str(e)[:200]})
                served = None
            else:
                served = response.get("model")
            if served == names["c"]:
                attach_evidence(
                    "Probe landed on the next-best candidate",
                    [
                        f"The session-less probe selected '{names['b']}' "
                        "(lowest in-flight), found its single slot full, "
                        f"and the reservation walk fell back to "
                        f"'{names['c']}' — the next-best least-load score. "
                        f"The published-order walk (the 0.1.1 defect) "
                        f"would have served the first-published "
                        f"'{names['a']}' instead."
                    ],
                    {"response_model": served, "counts_at_probe": counts},
                )
                return
            if served is not None:
                misses.append({"served": served, "counts_at_probe": counts})
                logger.warning(
                    f"Probe served by '{served}' (expected '{names['c']}'), "
                    f"counts at probe: {counts}"
                )
            if time.monotonic() > deadline:
                attach_json(
                    {"misses": misses},
                    "Cap fallback never landed on the next-best candidate",
                )
                raise AssertionError(
                    f"Cap fallback did not land on '{names['c']}' within "
                    f"{PROBE_TIMEOUT}s; probes landed on "
                    f"{[m.get('served', m.get('transient')) for m in misses]} "
                    f"with the precondition held — the published-order walk "
                    f"(defect 2 of gpustack/gpustack#6522) serves the "
                    f"first-published target '{names['a']}' instead of the "
                    f"next-best score"
                )
            time.sleep(2)

    @allure.title("Cap fallback picks the next-best target by least-load score")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_cap_fallback_picks_next_best_by_score(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        lb_models: dict,
        e2e_config: E2EConfig,
        hold_body_kwargs: dict,
        cleanup_routes: list,
    ):
        names = {role: lb_models[role]["name"] for role in MODEL_ROLES}

        with allure.step("Ensure the three targets are running"):
            for role in MODEL_ROLES:
                ensure_model_running(
                    gpustack_client,
                    model_helper,
                    lb_models[role],
                    timeout=e2e_config.models.deploy_timeout,
                )

        with allure.step(
            "Create a scored route with caps A=8, B=1, C=8, published in the "
            "order A, B, C, with least-load and session affinity enabled"
        ):
            route = self._score_route(gpustack_client, lb_models, cleanup_routes)

        with allure.step("Wait for the scoring mode to take effect"):
            detail = wait_route_lb_mode(gpustack_client, route["id"], "scoring")
            plugins = detail.get("plugins") or {}
            least_load = plugins.get("least-load") or {}
            session_affinity = plugins.get("session-affinity") or {}
            assert least_load.get("enabled") and session_affinity.get("enabled"), (
                f"least-load and session-affinity are not both enabled on the "
                f"stored route: {plugins}"
            )
            attach_json(detail, "Route detail with plugin sections")

        with allure.step("Wait for the route to serve"):
            wait_route_serving(gpustack_client, route["name"])

        with allure.step(
            f"Pin the seeded load shape with sticky sessions "
            f"(A={SEED_SHAPE['a']}, B={SEED_SHAPE['b']}, C={SEED_SHAPE['c']} held)"
        ):
            slots = self._pin_seeded_shape(
                gpustack_client, route["name"], names, hold_body_kwargs
            )

        with allure.step("Probe through the route and verify the fallback lands on C"):
            self._probe_fallback_lands_on_c(
                gpustack_client, route["name"], names, slots
            )

        with allure.step("Release the pinned sessions"):
            for slot in slots:
                slot.stop()
            release_holds(
                [slot.hold for slot in slots if slot.hold is not None],
                timeout=HOLD_RELEASE_TIMEOUT,
            )

        with allure.step("Verify the route serves normally after the release"):
            response = route_chat(gpustack_client, route["name"], max_tokens=16)
            assert response.get("choices"), f"Response has no choices: {response}"


@allure.feature("Routes")
@allure.story("LB Overload")
@pytest.mark.route
@pytest.mark.nvidia
@pytest.mark.slow
class TestLBWeightedCapReject:
    """P1-2: a full weighted winner rejects with 429, never silent fallback.

    The route's weights (A=1, B=10^6, C=1) hand essentially every
    request to B, whose single slot a held request occupies. With the
    winner saturated, the documented behavior is a 429 cap rejection —
    falling back to A or C would silently rewrite the configured traffic
    split, which is exactly what the 0.1.1 walk did.

    A served probe naming B is the propagation window, not the defect:
    until the LB matchRule lands, the ingress's own weighted destination
    routes by the same weights with no cap accounting, and the fill
    landing on B proves the split, not the rule. A served probe naming A
    or C while the winner's slot is held is different in kind — the dice
    picked B at 10^6-to-1 odds, so something rewrote the delivery.
    """

    ROUTE_NAME = "e2e-test-route-lb-weighted"
    PROBES = 3
    FILL_ATTEMPTS = 3

    def _weighted_route(
        self,
        gpustack_client: GPUStackClient,
        lb_models: dict,
        cleanup_routes: list,
    ) -> dict:
        route = get_or_create_route(
            gpustack_client,
            name=self.ROUTE_NAME,
            categories=["llm"],
            targets=[
                {"model_id": lb_models["a"]["id"], "weight": LOSER_WEIGHT},
                {
                    "model_id": lb_models["b"]["id"],
                    "weight": WINNER_WEIGHT,
                    "max_running_requests": CAP_SATURATED,
                },
                {"model_id": lb_models["c"]["id"], "weight": LOSER_WEIGHT},
            ],
        )
        cleanup_routes.append(route["id"])
        return route

    def _occupy_winner(
        self,
        gpustack_client: GPUStackClient,
        route_name: str,
        names: dict,
        hold_body_kwargs: dict,
        fills: list,
    ):
        """Start (or restart) the slow request occupying the winner's slot.

        The weighted dice picks B at 10^6-to-1 odds, so a fill landing
        elsewhere is retried a few times before the test gives up; every
        landing is recorded in fills for the report.
        """
        for attempt in range(self.FILL_ATTEMPTS):
            hold = hold_slow_request(gpustack_client, route_name, **hold_body_kwargs)
            try:
                target = hold.wait_target()
            except AssertionError as e:
                attach_json(
                    {"attempt": attempt + 1, "error": str(e)},
                    f"Fill attempt {attempt + 1} failed before serving",
                )
                release_holds([hold], timeout=HOLD_RELEASE_TIMEOUT)
                continue
            fills.append(target)
            if target == names["b"]:
                return hold
            logger.warning(
                f"Fill attempt {attempt + 1} landed on '{target}' instead of "
                f"the weighted winner '{names['b']}'; releasing and retrying"
            )
            release_holds([hold], timeout=HOLD_RELEASE_TIMEOUT)
        raise AssertionError(
            f"Could not land a fill request on the weighted winner "
            f"'{names['b']}' within {self.FILL_ATTEMPTS} attempts "
            f"(landed on: {fills})"
        )

    def _census_summary(self, census: dict, names: dict) -> list:
        """Decode the probe census into report-readable lines.

        Every counter has a meaning that is expected in a healthy run —
        probes served by the winner while the LB matchRule is still
        propagating, a refill of a fill that predates the rule — so the
        report states that next to the numbers instead of leaving them
        as unexplained warm-up counts.
        """
        lines = [
            f"Outcome: {self.PROBES} consecutive probes answered HTTP "
            f"429 with the documented max_inflight body — the saturated "
            f"winner '{names['b']}' rejected them instead of silently "
            f"falling back to '{names['a']}' or '{names['c']}'."
        ]
        if census.get("served_by_winner"):
            lines.append(
                f"served_by_winner={census['served_by_winner']}: probes "
                f"served by the winner during the warm-up window — until "
                f"the LB matchRule reaches the gateway, the ingress "
                f"weighted split serves with no cap accounting; expected "
                f"propagation delay, and each resets the streak."
            )
        if census.get("refills"):
            lines.append(
                f"refills={census['refills']}: the occupying hold "
                f"completed and was relaunched — expected for a fill "
                f"that went through the pre-rule path and held no "
                f"reservation."
            )
        if census.get("transients"):
            lines.append(
                f"transients={census['transients']}: gateway transients "
                f"(reconfiguration 404 / 5xx) that healed on their own."
            )
        lines.append(
            f"rejections={census['rejections']}: total documented 429s "
            f"observed (the pass gate is {self.PROBES} consecutive)."
        )
        return lines

    @allure.title("Weighted winner at its cap rejects with 429 without silent fallback")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_weighted_winner_full_rejects_429(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        lb_models: dict,
        e2e_config: E2EConfig,
        hold_body_kwargs: dict,
        cleanup_routes: list,
    ):
        names = {role: lb_models[role]["name"] for role in MODEL_ROLES}

        with allure.step("Ensure the three targets are running"):
            for role in MODEL_ROLES:
                ensure_model_running(
                    gpustack_client,
                    model_helper,
                    lb_models[role],
                    timeout=e2e_config.models.deploy_timeout,
                )

        with allure.step(
            f"Create a weighted route (A={LOSER_WEIGHT}, B={WINNER_WEIGHT}, "
            f"C={LOSER_WEIGHT}) with B capped at 1 concurrent request"
        ):
            route = self._weighted_route(gpustack_client, lb_models, cleanup_routes)

        with allure.step("Wait for the weighted mode to take effect"):
            detail = wait_route_lb_mode(gpustack_client, route["id"], "weighted")
            attach_json(detail, "Route detail")

        with allure.step("Wait for the route to serve"):
            wait_route_serving(gpustack_client, route["name"])

        with allure.step("Occupy the winner's only slot with a slow request"):
            fills = []
            hold = self._occupy_winner(
                gpustack_client, route["name"], names, hold_body_kwargs, fills
            )
            attach_evidence(
                "Winner slot occupation",
                [
                    f"The weighted winner '{names['b']}' (weight "
                    f"{WINNER_WEIGHT} vs {LOSER_WEIGHT} for A and C) has "
                    f"its only slot (max_running_requests="
                    f"{CAP_SATURATED}) held by the slow request. fills "
                    f"lists every attempt's landing in order; attempt "
                    f"{len(fills)} of {self.FILL_ATTEMPTS} landed on the "
                    f"winner — an off-winner landing would have been "
                    "released and retried."
                ],
                {"fills": fills},
            )

        with allure.step(
            f"Probe until {self.PROBES} consecutive 429 rejections "
            f"(a served probe naming the winner is warm-up; A or C is the defect)"
        ):
            census = {"served_by_winner": 0, "rejections": 0, "refills": 0}
            consecutive = 0
            deadline = time.monotonic() + LB_WARMUP_TIMEOUT
            while consecutive < self.PROBES:
                if hold.done.is_set():
                    # The fill finished and freed the winner's slot (a
                    # fill that went through the pre-rule path holds no
                    # reservation at all); re-occupy before probing.
                    census["refills"] += 1
                    hold = self._occupy_winner(
                        gpustack_client, route["name"], names, hold_body_kwargs, fills
                    )
                try:
                    served = route_chat(gpustack_client, route["name"])
                except GPUStackClientError as e:
                    if e.status_code in TRANSIENT_STATUSES:
                        # the reconfiguration desync or a gateway 5xx;
                        # same warm-up bucket as a served winner
                        census["transients"] = census.get("transients", 0) + 1
                        consecutive = 0
                        if time.monotonic() > deadline:
                            attach_json(census, "Weighted cap never engaged")
                            raise AssertionError(
                                f"The winner's cap did not reject any probe "
                                f"within {LB_WARMUP_TIMEOUT}s; census: {census}"
                            )
                        time.sleep(1)
                        continue
                    assert (
                        e.status_code == 429
                    ), f"Probe: expected HTTP 429, got {e.status_code}: {e}"
                    body = error_body(e)
                    assert_error_body(body, CAP_REJECT_ERROR)
                    consecutive += 1
                    census["rejections"] += 1
                    time.sleep(1)
                    continue
                served_by = served.get("model")
                if served_by == names["b"]:
                    census["served_by_winner"] += 1
                    consecutive = 0
                else:
                    attach_json(
                        {"served_by": served_by, "census": census},
                        "Silent fallback evidence",
                    )
                    raise AssertionError(
                        f"A probe was served by '{served_by}' while the "
                        f"weighted winner '{names['b']}' held its slot — the "
                        f"dice picked the winner at {WINNER_WEIGHT}-to-"
                        f"{LOSER_WEIGHT} odds, so the delivery was rewritten "
                        f"by the cap fallback (P1-2 of gpustack/gpustack#6522)"
                    )
                if time.monotonic() > deadline:
                    attach_json(census, "Weighted cap never engaged")
                    raise AssertionError(
                        f"The winner's cap did not reject any probe within "
                        f"{LB_WARMUP_TIMEOUT}s; census: {census}. Served "
                        f"probes naming the winner past the propagation "
                        f"window mean the cap is not being enforced at all."
                    )
                time.sleep(1)
            attach_evidence(
                f"{self.PROBES} consecutive 429 rejections",
                self._census_summary(census, names),
                census,
            )

        with allure.step("Release the winner's slot and verify normal serving"):
            release_holds([hold], timeout=HOLD_RELEASE_TIMEOUT)
            response = route_chat(gpustack_client, route["name"], max_tokens=16)
            assert response.get("choices"), f"Response has no choices: {response}"
            assert (
                response.get("model") == names["b"]
            ), f"Route was served by {response.get('model')!r} after release"
