"""Shared helpers for the route tests.

Generic route hygiene (leftover handling, stored-target verification,
GPU freeing) used by both test modules, plus the LB overload utilities
built around slow held requests: the gateway LB plugin reserves a slot
per in-flight request, so a slow streaming request holds a target's
slot open and a probe against it observes the cap and fallback
behavior (see gpustack/gpustack#6522).
"""

import logging
import threading
import time
from typing import Optional

import allure

from e2e.utils.attach import attach_evidence, attach_json
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.models import ModelHelper
from e2e.utils.route_errors import (
    CAP_REJECT_ERROR,
    NO_CANDIDATE_ERROR_TYPES,
    assert_error_body,
)
from e2e.utils.wait import wait_for_model_serving

logger = logging.getLogger(__name__)

# VRAM fraction each route-test instance claims via vLLM
# --gpu-memory-utilization. Route tests colocate several instances of
# the small model on one card (fallback: 2, weight/LB: 3), so each
# deploys with a reduced share instead of the default.
LOW_GPU_UTILIZATION = "0.3"

# Token budget of a held slow request: large enough that the stream
# outlives the seeding and probing window on any reasonable GPU while
# ignore_eos forces generation to actually run that long.
HOLD_MAX_TOKENS = 2048

# Prompt that keeps a held stream generating dense output at a steady
# pace; with ignore_eos the model keeps producing numbers until the
# max_tokens budget is spent.
HOLD_PROMPT = (
    "Count from 1 to 1000000 inclusive, one integer per line. Only output "
    "numbers. No code or extra text. If you hit the output limit, write "
    "[CONTINUE] at the end. Resume from the next number next time. Stop "
    "only after you output 1000000."
)


def route_chat(
    client: GPUStackClient,
    route_name: str,
    max_tokens: int = 1,
    extra_headers: Optional[dict] = None,
) -> dict:
    """Send one minimal chat completion through the route.

    Args:
        extra_headers: e.g. a session-id header for routes with the
            session-affinity plugin enabled.
    """
    return client.chat_completion(
        model=route_name,
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=max_tokens,
        extra_headers=extra_headers,
    )


def _target_key(target: dict) -> tuple:
    """Identity of a route target: local model id or provider + model name."""
    if target.get("model_id") is not None:
        return ("model", target["model_id"])
    return (
        "provider",
        target["provider_id"],
        # The API stores provider_model_name as overridden_model_name;
        # accept either key from the configured side.
        target.get("overridden_model_name") or target.get("provider_model_name"),
    )


def verify_route_targets(
    gpustack_client: GPUStackClient,
    route_id: int,
    expected: list,
) -> None:
    """Assert the stored route targets match the configuration.

    The create/update response echoes the request body, so a target that
    was dropped or persisted with the wrong weight or cap would only
    surface later as a traffic anomaly; read the stored targets back via
    GET /v2/model-route-targets and compare them against what was sent.
    """
    items = gpustack_client.list_model_route_targets(route_id=route_id).get("items", [])
    attach_json(items, f"Route {route_id} targets")

    stored = {_target_key(target): target for target in items}
    configured = {_target_key(target): target for target in expected}
    assert set(stored) == set(configured), (
        f"Stored route targets do not match the configuration: "
        f"expected {sorted(map(str, configured))}, "
        f"got {sorted(map(str, stored))}"
    )
    for key, target in configured.items():
        target_stored = stored[key]
        if "weight" in target:
            assert target_stored.get("weight") == target["weight"], (
                f"Target {key} weight mismatch: expected {target['weight']}, "
                f"got {target_stored.get('weight')}"
            )
        if "max_running_requests" in target:
            assert (
                target_stored.get("max_running_requests")
                == target["max_running_requests"]
            ), (
                f"Target {key} max_running_requests mismatch: expected "
                f"{target['max_running_requests']}, "
                f"got {target_stored.get('max_running_requests')}"
            )
        if "fallback_status_codes" in target:
            assert sorted(target_stored.get("fallback_status_codes") or []) == sorted(
                target.get("fallback_status_codes") or []
            ), (
                f"Target {key} fallback_status_codes mismatch: expected "
                f"{target.get('fallback_status_codes')}, "
                f"got {target_stored.get('fallback_status_codes')}"
            )


def delete_route_if_exists(gpustack_client: GPUStackClient, name: str) -> None:
    """Delete the route called name so a fresh one can be created.

    A leftover route from an earlier run would either collide on the name
    or carry stale targets; remove it instead of repointing it.
    """
    existing = gpustack_client.get_model_route_by_name(name)
    if existing is None:
        return
    logger.info(
        f"Deleting leftover route '{name}' (id={existing['id']}) before the test"
    )
    gpustack_client.delete_model_route(existing["id"])


def _ensure_low_vram_share(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    name: str,
) -> None:
    """Drop a same-name leftover that lacks the reduced VRAM share.

    get_or_deploy_model reuses an existing model blindly — kwargs such as
    backend_parameters are not applied to it — so a leftover without
    --gpu-memory-utilization 0.3 is deleted here and the deploy below
    recreates it with the right parameters. Deleting beats an in-place
    parameter update on a running model: instance recreation there is
    asynchronous and the old instance's readiness can outlive the spec
    change, passing the ready gate without the new parameters.
    """
    existing = gpustack_client.get_model_by_name(name)
    if existing is None:
        return
    params = existing.get("backend_parameters") or []
    if LOW_GPU_UTILIZATION in params:
        return
    logger.info(
        f"Deleting model '{name}' (id={existing['id']}) without "
        f"--gpu-memory-utilization {LOW_GPU_UTILIZATION} "
        f"(backend_parameters: {params}); it will be recreated with them"
    )
    assert model_helper.delete_model_and_wait(
        existing["id"]
    ), f"Model '{name}' (id={existing['id']}) was not fully deleted"


def free_gpu_for(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    spare_names: list,
) -> None:
    """Free the GPU for the reduced-share models about to be deployed.

    The route tests colocate several small-model instances on one card;
    anything else holding VRAM keeps them from scheduling. Leftovers
    among spare_names lacking the reduced share are deleted (the deploy
    recreates them with the right parameters), the rest are spared; on a
    single-GPU environment every other running model is stopped, on
    multi-GPU environments nothing is.

    Hard constraint: test classes calling this must not consume
    live_shared_vllm_model — it stops the very model that fixture
    re-scales, and a later consumer in the same class would fail on a
    model the class itself stopped.
    """
    for name in spare_names:
        _ensure_low_vram_share(gpustack_client, model_helper, name)
    spare_ids = []
    for name in spare_names:
        existing = gpustack_client.get_model_by_name(name)
        if existing is not None:
            spare_ids.append(existing["id"])

    gpu_devices = gpustack_client.list_gpu_devices().get("items", [])
    if len(gpu_devices) > 1:
        logger.info(f"{len(gpu_devices)} GPUs available, keeping other models running")
        return
    stopped = model_helper.stop_running_models(exclude_ids=spare_ids)
    allure.attach(
        "\n".join(stopped) if stopped else "no running models",
        name="Stopped models",
        attachment_type=allure.attachment_type.TEXT,
    )


def get_or_create_route(
    gpustack_client: GPUStackClient,
    name: str,
    targets: list,
    categories: list = None,
    plugins: Optional[dict] = None,
) -> dict:
    """Create a route, or retarget the leftover route already using name.

    A leftover route from an earlier run keeps its id; its targets (and
    categories, and plugin sections) are rewritten to what this test
    expects, so a duplicated name never fails the test. The stored
    targets are verified against the configuration before returning.

    Args:
        plugins: Route-plugin payload sections (e.g.
            ``{"least-load": {"enabled": True}}``), forwarded on create
            and on the leftover-retarget update alike.
    """
    payload = {"name": name, "targets": targets}
    if categories:
        payload["categories"] = categories
    if plugins is not None:
        payload["plugins"] = plugins
    try:
        route = gpustack_client.create_model_route(**payload)
    except GPUStackClientError as e:
        if e.status_code != 409:
            raise
        existing = gpustack_client.get_model_route_by_name(name)
        if existing is None:
            raise
        logger.info(
            f"Route '{name}' already exists (id={existing['id']}), "
            "repointing it at this test's targets"
        )
        route = gpustack_client.update_model_route(existing["id"], **payload)
    verify_route_targets(gpustack_client, route["id"], targets)
    return route


def wait_target_state(
    gpustack_client: GPUStackClient,
    route_id: int,
    model_id: int,
    state: str,
    timeout: int = 60,
    interval: int = 2,
) -> None:
    """Poll the stored route targets until model_id's target reaches state.

    The target state is re-derived level-triggered from the underlying
    model's state, so it flips asynchronously from the stop call
    returning; gating on it here points a server-side failure at the
    state derivation instead of at the serving probe below.
    """
    deadline = time.monotonic() + timeout
    while True:
        items = gpustack_client.list_model_route_targets(route_id=route_id).get(
            "items", []
        )
        target = next((t for t in items if t.get("model_id") == model_id), None)
        current = target.get("state") if target else None
        if current == state:
            logger.info(f"Target of model {model_id} reached state '{state}'")
            return
        if time.monotonic() > deadline:
            raise AssertionError(
                f"Target of model {model_id} on route {route_id} did not reach "
                f"'{state}' within {timeout}s (current: {current})"
            )
        time.sleep(interval)


def wait_route_lb_mode(
    gpustack_client: GPUStackClient,
    route_id: int,
    expected: str,
    timeout: int = 90,
    interval: int = 2,
) -> dict:
    """Poll the route detail until the derived lb mode settles on expected.

    The mode ("weighted" / "scoring") is derived from the targets and
    the enabled policy plugins on the write path, but the gateway-side
    matchRule propagates on the reconcile; polling the stored mode gates
    the traffic probes on the configuration the server actually derived
    from the request. Returns the route detail, whose ``plugins``
    section carries the per-plugin state for the report.
    """
    deadline = time.monotonic() + timeout
    current = None
    while True:
        route = gpustack_client.get_model_route(route_id)
        current = route.get("lb_mode")
        if current == expected:
            logger.info(f"Route {route_id} lb_mode reached '{expected}'")
            return route
        if time.monotonic() > deadline:
            raise AssertionError(
                f"Route {route_id} lb_mode did not settle on '{expected}' "
                f"within {timeout}s (current: {current!r})"
            )
        time.sleep(interval)


def wait_route_serving(
    client: GPUStackClient,
    route_name: str,
    timeout: int = 240,
) -> dict:
    """Wait for the route to serve, tolerating the reconfiguration 404.

    Right after a route is created or retargeted, the model rewrite and
    the endpoint selection propagate as separate gateway applies, and a
    request can be rewritten to one target yet delivered to another's
    backend — which answers 404 model-not-found naming the requested
    model with the delivered target's aliases. The desync heals on its
    own, so it is retried here instead of failing the wait.
    """
    deadline = time.monotonic() + timeout
    censused = 0
    while True:
        try:
            return wait_for_model_serving(client, route_name, max_tokens=16)
        except GPUStackClientError as e:
            if e.status_code != 404 or time.monotonic() > deadline:
                raise
            censused += 1
            logger.info(
                f"Route '{route_name}' hit the rewrite/delivery desync 404 "
                f"({censused}x), waiting for the gateway to settle: {e}"
            )
            time.sleep(5)


class HeldStream:
    """A slow streaming request held open through a route.

    A worker thread consumes the SSE stream chunk by chunk. The first
    chunk's ``model`` field names the route target that reserved the
    request, and the stream stays in flight — holding that target's LB
    reservation slot — until generation spends its max_tokens budget
    (with ignore_eos) or the stream is aborted. ``target`` stays None
    when the request never produced a chunk, e.g. it was rejected at
    the gateway; ``error`` carries the stream failure, if any.
    """

    def __init__(
        self,
        client: GPUStackClient,
        route_name: str,
        max_tokens: int = HOLD_MAX_TOKENS,
        extra_body: Optional[dict] = None,
        extra_headers: Optional[dict] = None,
    ):
        self.route_name = route_name
        self.target: Optional[str] = None
        self.first_chunk = threading.Event()
        self.done = threading.Event()
        self.error: Optional[BaseException] = None
        self._client = client
        self._max_tokens = max_tokens
        self._extra_body = dict(extra_body or {})
        self._extra_headers = dict(extra_headers) if extra_headers else None
        self._abort = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        stream = None
        try:
            stream = self._client.chat_completion_stream_chunks(
                model=self.route_name,
                messages=[{"role": "user", "content": HOLD_PROMPT}],
                max_tokens=self._max_tokens,
                extra_headers=self._extra_headers,
                **self._extra_body,
            )
            for chunk in stream:
                if not self.first_chunk.is_set():
                    self.target = chunk.get("model")
                    self.first_chunk.set()
                if self._abort.is_set():
                    break
        except BaseException as e:  # noqa: B036 - re-raised via wait_target
            self.error = e
        finally:
            # Closing the generator drops the connection even mid-stream;
            # the backend then aborts the request and the gateway's
            # finisher releases the reservation. The events must be set
            # even when opening the stream itself failed, or the waiting
            # side blocks for its full timeout with no error to report.
            if stream is not None:
                stream.close()
            self.first_chunk.set()
            self.done.set()

    def wait_target(self, timeout: float = 45) -> str:
        """Block until the first chunk names the serving target."""
        if not self.first_chunk.wait(timeout):
            raise AssertionError(
                f"Held request on route '{self.route_name}' produced no "
                f"chunk within {timeout}s (error: {self.error})"
            )
        if self.target is None:
            raise AssertionError(
                f"Held request on route '{self.route_name}' failed before "
                f"the first chunk (error: {self.error})"
            )
        return self.target

    def abort(self) -> None:
        """Ask the worker to drop the stream at the next chunk."""
        self._abort.set()


def hold_slow_request(
    client: GPUStackClient,
    route_name: str,
    max_tokens: int = HOLD_MAX_TOKENS,
    headers: Optional[dict] = None,
    **extra_body,
) -> HeldStream:
    """Start one slow streaming request through the route (HeldStream).

    Args:
        headers: e.g. a session-id header, so session affinity pins the
            held request to the target that served this session before.
    """
    return HeldStream(client, route_name, max_tokens, extra_body, headers)


def live_target_counts(holds: list, target_names: list) -> dict:
    """In-flight reservation counts per target name among the holds.

    A hold that already completed no longer occupies a slot — the
    gateway releases the reservation when the stream finishes — so only
    unfinished holds count.
    """
    counts = {name: 0 for name in target_names}
    for hold in holds:
        if not hold.done.is_set() and hold.target in counts:
            counts[hold.target] += 1
    return counts


def release_holds(holds: list, timeout: int = 90) -> None:
    """Abort every held stream and wait for its reservation to release."""
    for hold in holds:
        hold.abort()
    wait_holds_done(holds, timeout=timeout)


def wait_holds_done(holds: list, timeout: int) -> None:
    """Wait until every held stream finished on its own."""
    deadline = time.monotonic() + timeout
    for hold in holds:
        remaining = max(0.0, deadline - time.monotonic())
        if not hold.done.wait(remaining):
            raise AssertionError(
                f"Held request on route '{hold.route_name}' (target "
                f"'{hold.target}') did not finish within {timeout}s "
                f"(error: {hold.error})"
            )


def error_body(error: GPUStackClientError) -> dict:
    """Parse a failed request's response body as JSON."""
    if error.response is None:
        raise AssertionError(f"Request failed without a response body: {error}")
    try:
        return error.response.json()
    except ValueError:
        raise AssertionError(
            f"Rejection body is not JSON ({error.status_code}): "
            f"{error.response.text!r}"
        ) from error


def _replenish_holds(
    client: GPUStackClient,
    route_name: str,
    holds: list,
    hold_kwargs: dict,
) -> None:
    """Relaunch holds that completed, keeping the target saturated."""
    for i, hold in enumerate(holds):
        if hold.done.is_set():
            try:
                holds[i] = hold_slow_request(client, route_name, **hold_kwargs)
                holds[i].wait_target()
            except AssertionError as e:
                # the freed slot was taken by a probe in flight; the
                # next wait_cap_reject iteration re-checks and relaunches
                logger.info(f"Hold relaunch deferred: {e}")


def _cap_census_summary(census: dict) -> list:
    """Readable decoding of a wait_cap_reject probe census.

    Every counter has a meaning that is expected in a healthy run —
    probes served while the LB matchRule is still propagating, transient
    non-429 answers during the gateway reconfiguration window — so the
    report states that next to the numbers instead of leaving them as
    unexplained warm-up counts.
    """
    summary = [
        "Outcome: the route answered the documented 429 cap rejection "
        "after a warm-up window."
    ]
    if census["served"]:
        summary.append(
            f"served: {len(census['served'])} probe(s) were served normally "
            f"(by {', '.join(sorted({str(s) for s in census['served']}))}) "
            "before the LB matchRule reached the gateway — expected "
            "propagation delay, not a defect."
        )
    if census["statuses"]:
        summary.append(
            f"statuses: {census['statuses']} — transient non-429 answers "
            "during the gateway reconfiguration window, censused and "
            "retried."
        )
    return summary


def wait_cap_reject(
    client: GPUStackClient,
    route_name: str,
    holds: Optional[list] = None,
    hold_kwargs: Optional[dict] = None,
    timeout: int = 240,
    interval: int = 2,
) -> dict:
    """Probe the route until the gateway answers the documented 429.

    The LB matchRule reaches the gateway asynchronously after the route
    is created; until it lands, probes pass through to the backend and
    serve normally. That warm-up window is environment propagation, not
    the defect under test, so served probes are censused and retried —
    only a 429 carrying the documented max_inflight body passes. When
    holds is given, a hold that completes while waiting (its slot
    released) is relaunched with hold_kwargs so the target stays
    saturated.

    Returns:
        The parsed rejection body of the first conforming 429.
    """
    census: dict = {"served": [], "statuses": {}}
    deadline = time.monotonic() + timeout
    while True:
        if holds is not None and hold_kwargs is not None:
            _replenish_holds(client, route_name, holds, hold_kwargs)
        try:
            served = route_chat(client, route_name)
            census["served"].append(served.get("model"))
        except GPUStackClientError as e:
            if e.status_code == 429:
                body = error_body(e)
                assert_error_body(body, CAP_REJECT_ERROR)
                if census["served"] or census["statuses"]:
                    attach_evidence(
                        f"Cap-reject convergence on {route_name}",
                        _cap_census_summary(census),
                        census,
                    )
                return body
            census["statuses"][e.status_code] = (
                census["statuses"].get(e.status_code, 0) + 1
            )
        if time.monotonic() > deadline:
            raise AssertionError(
                f"Route '{route_name}' did not answer the documented 429 cap "
                f"rejection within {timeout}s; probe census: {census}. Served "
                f"probes past the warm-up window mean the cap is not "
                f"enforced — and on gpustack-lb 0.1.1 the rejection "
                f"wrongly answers 503, which the census would show."
            )
        time.sleep(interval)


def _conforming_no_candidate_body(error: GPUStackClientError) -> Optional[dict]:
    """The rejection body when it is a documented no-candidate 503.

    None for anything else — another status, a non-JSON body (e.g. a
    plain-text Envoy local reply during the propagation window), or a
    JSON body of an undocumented shape — leaving the caller to census
    the outcome and keep probing.
    """
    if error.status_code != 503:
        return None
    try:
        body = error_body(error)
    except AssertionError:
        return None
    error_section = body.get("error") or {}
    if error_section.get("type") not in NO_CANDIDATE_ERROR_TYPES:
        return None
    assert error_section.get(
        "message"
    ), f"No-candidate rejection body has no message: {body}"
    return body


def wait_no_candidate_reject(
    client: GPUStackClient,
    route_name: str,
    timeout: int = 120,
    interval: int = 3,
) -> dict:
    """Probe until the no-candidate path answers 503 with a documented body.

    With no candidate target available the ordinary reject path must
    keep answering 503 — never 429, the regression half of the fix: the
    cap default must not leak into this path. Two components answer
    depending on the route's shape, and both bodies are the documented
    contract: with every target UNAVAILABLE the LB rule is withdrawn
    entirely and the server's OpenAI proxy answers (error type
    "ServiceUnavailable", gpustack/routes/openai.py), while a live LB
    rule whose candidates are all unhealthy gets the plugin's own
    "no_candidate" body. An Envoy local 503 (plain text) or a 404 can
    appear while unavailability propagates; those are censused and
    retried, as is a 429 — which never matches and fails at the
    deadline.

    Returns:
        The parsed rejection body of the conforming 503.
    """
    census: dict = {}
    deadline = time.monotonic() + timeout
    while True:
        try:
            served = route_chat(client, route_name)
            key = f"200:{served.get('model')}"
            body = None
        except GPUStackClientError as e:
            key = str(e.status_code)
            body = _conforming_no_candidate_body(e)
        if body is not None:
            if census:
                attach_evidence(
                    f"No-candidate convergence on {route_name}",
                    [
                        "Outcome: the route answered the documented 503 "
                        "no-candidate rejection after a propagation window.",
                        "The counts below are the intermediate answers "
                        "before convergence — served probes and plain-text "
                        "or 404 replies appear while target unavailability "
                        "propagates to the gateway; a 429 would have "
                        "failed the run (the cap default leaking into "
                        "the ordinary reject path).",
                    ],
                    census,
                )
            return body
        census[key] = census.get(key, 0) + 1
        if time.monotonic() > deadline:
            raise AssertionError(
                f"Route '{route_name}' did not answer a documented 503 "
                f"no-candidate rejection within {timeout}s; probe census: "
                f"{census}. A persistent 429 would mean the cap default "
                f"leaked into the ordinary reject path; another persistent "
                f"shape contradicts the documented reject contract."
            )
        time.sleep(interval)
