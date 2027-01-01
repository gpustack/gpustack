"""Route-driven half of the LB plugin's gateway presence.

Called from ``sync_gateway`` (the per-route reconcile on ModelRoute
events) right after ``sync_model_route_mapper``: when the route has an
enabled LB policy, this writes the route's matchRule — candidates plus
modelMappers, the single owner of the main-path model rewrite — into the
context CR (the one named gpustack-model-mapper) and the per-route
cluster_header EnvoyFilter. When it does not, both are withdrawn, and the
mapper's dual-attached fallback rules stay untouched; the main path has no
separate rewrite to fall back to, so a refused render means the route does
not serve.

Candidates follow topology only: they are rebuilt from the route's
targets and their instances, never from instance state — health and
concurrency live in the gateway plugin. That is what keeps a state
flap from rewriting the shared CR for every route.

The Istio route name an EnvoyFilter matches is the namespace-qualified
ingress name when the ingress lives outside the gateway's namespace
(``qa42/ai-route-route-<id>.internal``), and the bare ingress name
(``ai-route-route-<id>.internal``) when it does not -- Higress qualifies
matchRule ingress names the same way. Istio route-name matching has no
prefix semantics, so the exact string is the whole story.
"""

import hashlib
import json
import logging
import math
import time
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Set, Tuple

from kubernetes_asyncio.client import ApiException
from sqlalchemy.ext.asyncio import AsyncSession

from gpustack.config.config import Config
from gpustack.gateway.client.extensions_higress_io_v1_api import (
    WasmPluginMatchRule,
)
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    ENVOY_RATELIMITED_HEADER,
    EnvoyFilter,
    NetworkingIstioIoV1Alpha3Api,
    get_4xx_5xx_fallback_value,
)
from gpustack.gateway.labels_annotations import managed_labels
from gpustack.gateway.utils import (
    DestinationTupleList,
    gpustack_fallback_path_header,
    gpustack_original_path_header,
    lb_envoy_filter_prefix,
    scale_weight,
)
from gpustack.routes.plugins.artifacts import RouteArtifactCollector
from gpustack.routes.plugins.lb.config import (
    LB_CONTEXT_CR_NAME as CONTEXT_CR_NAME,
    LBPolicyConfig,
    lb_policy_from_meta,
)
from gpustack.routes.plugins.lb.gateway import lb_module_available
from gpustack.schemas.model_routes import (
    ModelRoute,
    ModelRouteTarget,
    TargetStateEnum,
)
from gpustack.schemas.models import Model

logger = logging.getLogger(__name__)

# A `.static` Higress registry name maps to an Envoy cluster whose
# listener port is 80 whatever the backend speaks; the cluster name the
# plugin wants is the full Envoy form of that service name.
TARGET_CLUSTERS_HEADER = "x-higress-target-cluster"


def envoy_filter_name(ingress_name: str) -> str:
    return f"{lb_envoy_filter_prefix}{ingress_name}"


def candidate_cluster_name(registry: Any) -> str:
    """The Envoy cluster a candidate points at, built from the
    registry's real port — DNS-typed instance registries and provider
    registries do not listen on 80, and the ingress path
    (get_service_name_with_port) never assumes they do."""
    return f"outbound|{registry.port or 80}||{registry.get_service_name()}"


def _build_candidate(
    cluster: str,
    target_id: int,
    kind: str,
    model_name: str,
    weight: Optional[int],
    max_running_requests: Optional[int],
    fallback: bool = False,
    groups: Optional[List[str]] = None,
    model_id: Optional[int] = None,
) -> Dict[str, Any]:
    candidate: Dict[str, Any] = {
        "cluster": cluster,
        "targetId": str(target_id),
        "kind": kind,
        "modelName": model_name,
    }
    # The deployment the plugin attributes a request's demand to. A target id
    # cannot serve: one deployment may sit behind several routes.
    if model_id is not None:
        candidate["modelId"] = str(model_id)
    # Presence of weight is the mode switch (weighted dice roll vs
    # capability scoring); it is omitted, not zeroed, when unset.
    if weight is not None and weight > 0:
        candidate["weight"] = weight
    if max_running_requests is not None:
        candidate["maxRunningRequests"] = max_running_requests
    # The fallback tier mark: the gateway plugin excludes these candidates
    # from normal selection and only selects them once a failure
    # re-selection pass has exhausted the main tier.
    if fallback:
        candidate["fallback"] = True
    # Membership names: a matched group narrows to the candidates listing
    # it. Omitted when empty — absent already means "in no group".
    if groups:
        candidate["groups"] = list(groups)
    return candidate


def _target_groups(
    target: ModelRouteTarget, defined: Set[str], route_id: int
) -> List[str]:
    """The target's group names that the route actually defines. The
    gateway plugin rejects the whole matchRule when a candidate names an
    unknown group, so a dangling name is dropped here instead of rendered:
    the route keeps serving and the log says what was ignored. Dangling
    happens when a target's groups and the route's definitions are
    edited independently; neither side can be validated against the
    other at write time without going stale."""
    wanted = list(target.groups or [])
    if not wanted:
        return []
    kept = [name for name in wanted if name in defined]
    dropped = [name for name in wanted if name not in defined]
    if dropped:
        logger.warning(
            "Route %s: target %s lists LB group(s) %s that the route does not "
            "define under plugins.lb.groups; dropped from its candidates",
            route_id,
            target.id,
            ", ".join(repr(name) for name in dropped),
        )
    return kept


async def _declared_group_names(
    session: AsyncSession, route_id: int, defined: Set[str]
) -> Set[str]:
    """The group names some non-deleted target of the route lists, whatever
    the target's state and whether or not it has a destination right now.

    Membership is a routing constraint, so it is read from the target rows
    rather than from the rendered candidates: a candidate disappears with
    its target's last usable destination, and a group dropped the same way
    would let the requests it narrows fall through to the rest of the pool.
    Kept without a live member it selects nothing, and the plugin answers
    no_candidate until a member is back. Fallback targets are left out:
    they never take part in groups, so a name only they list selects
    nothing."""
    if not defined:
        return set()
    targets: List[ModelRouteTarget] = await ModelRouteTarget.all_by_field(
        session, "route_id", route_id
    )
    return {
        name
        for target in targets
        if target.deleted_at is None and not _is_fallback_target(target)
        for name in (target.groups or [])
        if name in defined
    }


async def _destinations_for_target(
    session: AsyncSession, target: ModelRouteTarget
) -> DestinationTupleList:
    """The same destination list ``calculate_destinations`` builds for
    the mapper path — cluster-registry routing, LoRA-aliased services
    and provider DNS registries included — so LB candidates and mapper
    rules always address the identical clusters. Imported lazily:
    controllers imports this module, and the dependency only runs one
    way at call time."""
    from gpustack.server.controllers import (
        calculate_model_destinations,
        provider_destinations,
    )

    if target.model_id is not None:
        model = await Model.one_by_id(session, target.model_id)
        if model is None or model.deleted_at is not None:
            return []
        return await calculate_model_destinations(
            session, model, target.overridden_model_name
        )
    return await provider_destinations(
        session=session,
        provider_id=target.provider_id,
        provider_model_name=target.overridden_model_name,
    )


def _is_fallback_target(target: ModelRouteTarget) -> bool:
    return bool(target.fallback_status_codes)


class RenderedRoute(NamedTuple):
    candidates: List[Dict[str, Any]]
    model_mappers: Dict[str, Dict[str, str]]
    # The classes the rendered fallback tier re-enters on; empty when the
    # route renders no fallback candidate.
    fallback_status_codes: List[str]


async def route_lb_enabled(
    cfg: Config, session: AsyncSession, model_route: ModelRoute
) -> bool:
    """Whether LB is (or would be) active for this route right now — the
    same decision ``sync_model_route_lb`` makes. The fallback plugin uses
    it to choose between its legacy artifacts (fallback ingress + filter)
    and the LB re-selection path (the redirect rides the LB EnvoyFilter,
    and gpustack-lb re-selects within the candidate pool)."""
    if not lb_module_available(cfg):
        return False
    fresh = await ModelRoute.one_by_id(session, model_route.id)
    if fresh is None or fresh.deleted_at is not None:
        return False
    policy = lb_policy_from_meta(fresh.meta)
    if policy is not None and not policy.enabled:
        return False
    return await render_route(session, fresh) is not None


async def render_route(
    session: AsyncSession, route: ModelRoute
) -> Optional[RenderedRoute]:
    """Candidates and modelMappers for one route, or None when the
    configuration is unusable: no usable target, or mixed weights —
    some targets weighted and some not leave the latter's semantics
    dangling, so LB is refused for the route rather than guessed.

    Fallback targets (``fallback_status_codes`` set) render as fallback-tier
    candidates: ``fallback: true`` and no weight, so the gateway plugin keeps
    them out of normal selection and only drains to them once the main tier
    is exhausted. They sit outside the weighted main pool, so the
    mixed-weights check runs over the main tier alone.
    ``fallback_status_codes`` is the sorted union of the classes the
    rendered fallback targets declare -- the re-entry trigger the tier is
    entered on -- and empty when the route renders no fallback candidate.

    A target's ``groups`` are membership names in the route's group
    definitions (``meta["lb"]["groups"]``). Only names the route defines
    reach the candidates (see ``_target_groups``); definitions no target
    joins are dropped by the caller (see ``_declared_group_names``)."""
    targets: List[ModelRouteTarget] = await ModelRouteTarget.all_by_field(
        session, "route_id", route.id
    )
    policy = lb_policy_from_meta(route.meta)
    defined_groups = policy.group_names() if policy is not None else set()
    # Fallback-declared targets render as fallback-tier candidates (the
    # gateway plugin selects them only when a failure re-selection pass
    # exhausts the main tier); the weighted main pool excludes them, so
    # the mixed-weights check runs over the main tier alone.
    main_targets = [
        t for t in targets if t.deleted_at is None and not _is_fallback_target(t)
    ]
    fallback_targets = [
        t
        for t in targets
        if t.deleted_at is None
        and _is_fallback_target(t)
        and t.state == TargetStateEnum.ACTIVE
    ]
    weighted = [t for t in main_targets if t.weight and t.weight > 0]
    if weighted and len(weighted) != len(main_targets):
        logger.error(
            "Route %s: refusing LB — %d of %d candidate targets carry a weight; "
            "either all targets are weighted or none may be",
            route.id,
            len(weighted),
            len(main_targets),
        )
        return None

    active_targets = [
        t for t in main_targets if t.state == TargetStateEnum.ACTIVE
    ] + fallback_targets

    candidates: List[Dict[str, Any]] = []
    model_mappers: Dict[str, Dict[str, str]] = {}

    from gpustack.server.replicas import cold_start

    if await cold_start.withholds_route(session, targets):
        return None
    rendered_targets: List[Tuple[ModelRouteTarget, DestinationTupleList]] = []
    for target in active_targets:
        registries = await _destinations_for_target(session, target)
        if registries:
            rendered_targets.append((target, registries))
    main = [item for item in rendered_targets if not _is_fallback_target(item[0])]
    rendered_targets = cold_start.choose_targets(main) + rendered_targets[len(main) :]

    # A target's weight is its models' TOTAL share, so its endpoints split
    # it: handing the raw target weight to every candidate would scale each
    # model's traffic by its endpoint count (1 endpoint at 100 vs 2 endpoints
    # at 100 draws 1:1:1 instead of 2:1:1). The ingress path reaches the
    # same split through hamilton_calculate_weight's LCM scaling; here the
    # scaled weight lands on candidates untouched — the plugin's dice roll
    # is over totalWeight with no sum-to-100 budget, so the split stays
    # exact with no Hamilton rounding. Fallback-tier targets carry no
    # weight: the tier is ordinal (after the main pool), not proportional
    # -- so their endpoint count stays out of the LCM as well, and a
    # fallback model's replica count never rescales the main tier.
    scaled = scale_weight(
        [
            (0, 0) if _is_fallback_target(t) else (t.weight or 0, len(r))
            for t, r in rendered_targets
        ]
    )
    scaled_weights = [w for w, _ in scaled]

    for (target, registries), per_endpoint_weight in zip(
        rendered_targets, scaled_weights
    ):
        # Provider targets have no instances and no engine metrics;
        # the plugin skips instance selection for kind: provider.
        kind = "provider" if target.provider_id is not None else "instance"
        if _is_fallback_target(target):
            # The fallback tier is entered whatever group matched, so its
            # candidates carry no membership: a group narrows the main
            # tier, and a fallback candidate listing one would be excluded
            # from a matched request's pool before the tier is reached. A
            # fallback target that lists groups is a configuration the
            # route ignores, and the log says so.
            if target.groups:
                logger.warning(
                    "Route %s: fallback target %s lists LB group(s) %s; fallback "
                    "targets never take part in groups",
                    route.id,
                    target.id,
                    ", ".join(repr(name) for name in target.groups),
                )
            groups = None
        else:
            groups = _target_groups(target, defined_groups, route.id)
        for _, model_name, registry in registries:
            candidates.append(
                _build_candidate(
                    candidate_cluster_name(registry),
                    target.id,
                    kind,
                    model_name,
                    per_endpoint_weight,
                    target.max_running_requests,
                    fallback=_is_fallback_target(target),
                    groups=groups,
                    model_id=target.model_id,
                )
            )
        # The main-path rewrite rides the LB selection: each candidate
        # already carries its own upstream name, and the wildcard keeps
        # the mapping total when the caller's model name is unknown to
        # this target.
        model_mappers[str(target.id)] = {"*": registries[0][1]}

    if not candidates:
        return None
    return RenderedRoute(
        candidates=candidates,
        model_mappers=model_mappers,
        fallback_status_codes=sorted(
            {
                code
                for target, _ in rendered_targets
                if _is_fallback_target(target)
                for code in (target.fallback_status_codes or [])
            }
        ),
    )


def lb_route_envoy_filter(
    name: str,
    namespace: str,
    route_name: str,
    ingress_name: Optional[str] = None,
    max_internal_redirects: Optional[int] = None,
    reselect: bool = True,
    reentry_status_codes: Optional[List[str]] = None,
    pool_has_provider: bool = False,
    redirect_withdraw_after: Optional[str] = None,
) -> EnvoyFilter:
    """The one EnvoyFilter an LB route carries, on its route:

    - ``cluster_header``: the request header the wasm plugin names the
      chosen cluster in, displacing Envoy's own weighted_clusters choice;
    - the re-selection ``custom_response``, only with ``reselect``: a
      response matching ``reentry_status_codes`` (status classes or exact
      codes; the LB sync passes a route's configured fallback classes, or
      None only where the builder's 4xx/5xx default is wanted) minus the
      plugin's own rejections re-enters the route so the plugin picks
      another candidate. A route without a fallback tier triggers on "503"
      alone: the code every connectivity failure is synthesised under
      (NC/UF/UH), while a class predicate would also re-enter
      deterministic application errors and let the drain chain answer them
      with the plugin's no_candidate 503. Upstream replies share the code
      and the pool composition keeps them out of the default's way (see
      ``sync_model_route_lb``); an Envoy version with the local-reply
      matcher input can tighten that further. ``max_internal_redirects`` is
      only the safety valve here: the plugin ends an exhausted request
      itself (its budgets ride the matchRule), and the valve just has to
      stay above the longest chain the plugin may legally walk. None keeps
      the deployment default. Without a re-selection to make the patch
      must stay off: a re-entry with nowhere to go ends in the plugin's
      no_candidate 503, and the upstream's own 4xx/5xx would never reach
      the client (see ``sync_model_route_lb``).

    ``pool_has_provider`` records the rendered rule's main-tier
    composition on the CR (see ``LB_POOL_ANNOTATION``): the staging
    probe reads it back on the next event to know what pool this
    filter's redirect went live over.

    ``route_name`` is the Istio route name the patches match -- the
    namespace-qualified ingress name when the route lives outside the
    gateway namespace. ``ingress_name`` is the bare name and stays the
    re-entry marker value: the legacy fallback ingress matcher compares
    the bare value.

    One CR instead of two: both patches address the same route by exact
    name, and the gateway cannot match a set of routes any other way, so a
    per-route filter is the floor -- merging is what is left to save."""
    route_match = {
        "context": "GATEWAY",
        "routeConfiguration": {"vhost": {"route": {"name": route_name}}},
    }
    config_patches = [
        {
            "applyTo": "HTTP_ROUTE",
            "match": dict(route_match),
            "patch": {
                "operation": "MERGE",
                "value": {
                    "route": {"cluster_header": TARGET_CLUSTERS_HEADER},
                    "response_headers_to_remove": [ENVOY_RATELIMITED_HEADER],
                },
            },
        }
    ]
    if reselect:
        config_patches.append(
            {
                "applyTo": "HTTP_ROUTE",
                "match": dict(route_match),
                "patch": {
                    "operation": "MERGE",
                    # The LB re-selection variant keeps the path-restore
                    # header so a re-entry pass after an upstream path
                    # rewrite (for example ai-proxy adding a provider base
                    # path) restores the client's original :path before
                    # route matching and the next target's path transform.
                    # The response-side marker stays off so internal-redirect
                    # state is not leaked to clients, while
                    # x-higress-fallback-from stays on the request side for
                    # plugins that distinguish a re-entry from a first hop.
                    "value": get_4xx_5xx_fallback_value(
                        ingress_name or route_name,
                        extra_req_headers={
                            gpustack_fallback_path_header: (
                                f"%REQ({gpustack_original_path_header.upper()})%"
                            )
                        },
                        include_response_headers=False,
                        max_internal_redirects=max_internal_redirects,
                        fallback_status_codes=reentry_status_codes,
                    ),
                },
            }
        )
    annotations = {
        LB_POOL_ANNOTATION: (
            LB_POOL_PROVIDER if pool_has_provider else LB_POOL_INSTANCES
        )
    }
    if redirect_withdraw_after is not None:
        annotations[LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION] = redirect_withdraw_after
    return EnvoyFilter(
        metadata={
            "name": name,
            "namespace": namespace,
            "labels": {**managed_labels},
            "annotations": annotations,
        },
        spec={"configPatches": config_patches},
    )


def _managed_annotation_values(
    metadata: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str]]:
    annotations = (metadata or {}).get("annotations") or {}
    return (
        annotations.get(LB_POOL_ANNOTATION),
        annotations.get(LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION),
    )


def _merge_managed_annotations(
    existing_annotations: Optional[Dict[str, str]],
    pool_value: Optional[str],
    withdraw_value: Optional[str],
) -> Dict[str, str]:
    merged = dict(existing_annotations or {})
    if pool_value is not None:
        merged[LB_POOL_ANNOTATION] = pool_value
    else:
        merged.pop(LB_POOL_ANNOTATION, None)
    if withdraw_value is not None:
        merged[LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION] = withdraw_value
    else:
        merged.pop(LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION, None)
    return merged


async def _ensure_envoy_filter(
    namespace: str,
    ingress_name: str,
    istio_networking_api: NetworkingIstioIoV1Alpha3Api,
    present: bool,
    route_name: Optional[str] = None,
    max_internal_redirects: Optional[int] = None,
    reselect: bool = True,
    reentry_status_codes: Optional[List[str]] = None,
    pool_has_provider: bool = False,
    redirect_withdraw_after: Optional[str] = None,
) -> None:
    name = envoy_filter_name(ingress_name)
    if not present:
        try:
            await istio_networking_api.delete_envoyfilter(
                name=name, namespace=namespace
            )
            logger.info("Deleted LB EnvoyFilter %s in namespace %s.", name, namespace)
        except ApiException as e:
            if e.status != 404:
                raise
        return

    body = lb_route_envoy_filter(
        name=name,
        namespace=namespace,
        route_name=route_name or ingress_name,
        ingress_name=ingress_name,
        max_internal_redirects=max_internal_redirects,
        reselect=reselect,
        reentry_status_codes=reentry_status_codes,
        pool_has_provider=pool_has_provider,
        redirect_withdraw_after=redirect_withdraw_after,
    )
    try:
        await istio_networking_api.create_envoyfilter(namespace=namespace, body=body)
        logger.info("Created LB EnvoyFilter %s in namespace %s.", name, namespace)
    except ApiException as e:
        if e.status != 409:
            raise
        existing = EnvoyFilter.model_validate(
            await istio_networking_api.get_envoyfilter(namespace=namespace, name=name)
        )
        # Both parts matter: the spec is what the gateway runs, and the
        # managed annotations carry the staging probe's memory of the
        # published pool composition and any deferred withdrawal deadline.
        # An unchanged spec with a moved annotation must still reconcile,
        # or a subsequent transition stages against stale metadata.
        body_annotations = _managed_annotation_values(body.metadata)
        live_annotations = _managed_annotation_values(existing.metadata)
        if existing.spec != body.spec or live_annotations != body_annotations:
            existing.spec = body.spec
            if existing.metadata is None:
                existing.metadata = {}
            existing.metadata["annotations"] = _merge_managed_annotations(
                existing.metadata.get("annotations"),
                body_annotations[0],
                body_annotations[1],
            )
            await istio_networking_api.edit_envoyfilter(
                name=name, namespace=namespace, body=existing
            )
            logger.info("Updated LB EnvoyFilter %s in namespace %s.", name, namespace)


# The staging decision reads the live filter's TRIGGER WIDTH and the pool
# the last event published under it, so the probe's contract is named, not
# bare strings. Trigger values (LIVE_*): the exact connectivity code is
# narrower than the status classes -- a narrow trigger can never mask an
# application error, so it may install before the pool; the wide one may
# only follow the candidates that answer it. The values are substrings of
# the predicates the builder emits.
LIVE_ABSENT = "absent"  # no LB EnvoyFilter, or an unanswerable probe
LIVE_PLAIN = "plain"  # cluster_header only, no redirect policy
LIVE_503 = "redirect503"  # redirect, exact-code trigger (narrow)
LIVE_CLASS = "redirectclass"  # redirect, status-class trigger (the tier's codes)

# New-state trigger values for the staging matrix: what THIS event's
# rendered rule + gate + codes ask the filter to be.
NEW_NONE = "none"
NEW_503 = "503"
NEW_CLASS = "class"

# Annotation recording the main-tier composition of the last PUBLISHED
# rule alongside the filter that serves it. The filter body describes its
# own redirect, but whether the rule the pool runs on contains provider
# candidates is only knowable at render time — and a live narrow trigger
# over a published provider pool is the one plain -> 503 staging that
# must not run ahead (a provider load-shed would be answered
# no_candidate, losing Retry-After). Absent on filters predating it:
# read as instances-only, the one-event window of a legacy route being
# the cost of not freezing scale-up staging at upgrade time.
LB_POOL_ANNOTATION = "gpustack.ai/lb-pool"
LB_POOL_PROVIDER = "provider"
LB_POOL_INSTANCES = "instances"

# Wall-clock epoch deadline until which a live narrow 503 redirect stays
# armed after a managed-instance pool contracts to one cluster. The
# WasmPlugin candidate update (ECDS) and EnvoyFilter route patch (RDS)
# propagate to Envoy on independent streams; keeping the redirect armed
# across that settle window ensures any request still dispatched to a
# withdrawn instance re-enters and reaches the surviving peer instead of
# surfacing the withdrawn worker's 503.
LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION = "gpustack.ai/lb-redirect-withdraw-after"
LB_REDIRECT_WITHDRAW_DELAY_SECONDS: float = 10.0
# Settle window after flushing a single-cluster WasmPlugin rule before
# installing its cluster_header EnvoyFilter. During the window the model
# Ingress serves the single upstream directly via weighted_clusters while
# ai-proxy handles model mapping and protocol translation, avoiding an
# empty 503 NC if RDS reaches Envoy ahead of ECDS.
LB_ENVOY_FILTER_PUBLISH_DELAY_SECONDS: float = 3.0
_MIN_DEFERRED_RESCHEDULE_SECONDS: float = 0.05
# Per-route monotonic deadline and config digest for deferred EnvoyFilter
# installation while a newly published single-cluster Wasm rule settles.
_PENDING_ENVOY_FILTER_DEADLINES: Dict[int, Tuple[float, str]] = {}
# Route categories whose endpoints pass through gpustack-ai-proxy without
# modelMapping body rewrites (/v1/videos/sync, /v1/systemone).
_AI_PROXY_PASSTHROUGH_CATEGORIES = frozenset({"video", "decision"})


def clear_deferred_envoy_filter_deadline(route_id: int) -> None:
    """Drop any in-memory deferred EnvoyFilter publish deadline for a route."""
    _PENDING_ENVOY_FILTER_DEADLINES.pop(route_id, None)


def clear_all_deferred_envoy_filter_deadlines() -> None:
    """Drop all in-memory deferred EnvoyFilter publish deadlines."""
    _PENDING_ENVOY_FILTER_DEADLINES.clear()


def prune_deferred_envoy_filter_deadlines(live_route_ids: Iterable[int]) -> None:
    """Drop pending deadlines for route IDs that no longer exist."""
    live_ids = set(live_route_ids)
    for route_id in [
        rid for rid in _PENDING_ENVOY_FILTER_DEADLINES if rid not in live_ids
    ]:
        _PENDING_ENVOY_FILTER_DEADLINES.pop(route_id, None)


def has_pending_deferred_envoy_filter(route_id: int) -> bool:
    """Whether ``route_id`` currently has a deferred EnvoyFilter install
    pending (meaning its live model Ingress is serving via weighted_clusters
    without a ``cluster_header`` patch yet)."""
    return route_id in _PENDING_ENVOY_FILTER_DEADLINES


def _lb_rule_digest(
    rule_config: Dict[str, Any],
    new_trigger: str,
    new_valve: int,
    has_provider: bool,
) -> str:
    payload = json.dumps(
        {
            "rule": rule_config,
            "trigger": new_trigger,
            "valve": new_valve,
            "provider": has_provider,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


async def _has_overridden_model_mismatch(
    session: Optional[AsyncSession],
    candidate: Dict[str, Any],
    route: ModelRoute,
    effective_name: Optional[str],
) -> bool:
    """Return True when the single candidate relies on a target-level
    ``overridden_model_name`` that ``ai-proxy``'s base-model wildcard cannot
    supply on its own before the LB finisher's rewrite rule lands."""
    served_name = candidate.get("modelName")
    route_model_name = effective_name or getattr(route, "name", None)
    if served_name and route_model_name == served_name:
        return False
    categories = set(getattr(route, "categories", None) or ())
    if categories & _AI_PROXY_PASSTHROUGH_CATEGORIES:
        return True
    target_id = candidate.get("targetId")
    if session is None or target_id is None:
        return False
    try:
        parsed_id = int(target_id)
    except (TypeError, ValueError):
        return False
    target = await ModelRouteTarget.one_by_id(session, parsed_id)
    if target is None:
        return False
    if target.model_id is None:
        return bool(target.overridden_model_name)
    model = await Model.one_by_id(session, target.model_id)
    if model is None:
        return bool(target.overridden_model_name)
    model_categories = set(getattr(model, "categories", None) or ())
    if model_categories & _AI_PROXY_PASSTHROUGH_CATEGORIES:
        return True
    return bool(
        target.overridden_model_name and target.overridden_model_name != model.name
    )


async def _can_defer_envoy_filter(
    *,
    session: Optional[AsyncSession],
    route: ModelRoute,
    effective_name: Optional[str],
    rule_config: Optional[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    has_fallback: bool,
    schedule_reconcile: Optional[Callable[[int, float], None]],
    ingress_absent: Optional[bool],
) -> bool:
    """Whether installing the ``cluster_header`` EnvoyFilter can wait for the
    newly flushed WasmPlugin rule to reach Envoy while the model Ingress
    serves traffic directly through ``weighted_clusters``.

    Only single-cluster, non-provider, non-fallback, non-grouped managed
    instances without a LoRA/override model-name mismatch qualify: there is
    exactly one upstream cluster (matching the Ingress 100% weight with zero
    accounting or wrong-model split), and ``gpustack-ai-proxy`` maps any
    route alias to the deployment's base model name until ECDS arrives.
    """
    if (
        rule_config is None
        or schedule_reconcile is None
        or ingress_absent is None
        or LB_ENVOY_FILTER_PUBLISH_DELAY_SECONDS <= 0
        or has_fallback
        or rule_config.get("groups")
        or len(candidates) != 1
    ):
        return False
    candidate = candidates[0]
    if candidate.get("kind") == "provider":
        return False
    service_name = str(candidate.get("cluster") or "").rsplit("||", 1)[-1]
    from gpustack.server.replicas import cold_start

    if cold_start.is_entry_service_name(service_name):
        return False
    return not await _has_overridden_model_mismatch(
        session, candidate, route, effective_name
    )


class _LiveFilter(NamedTuple):
    trigger: str  # LIVE_*
    valve: int  # published max_internal_redirects, 0 without a redirect
    provider: bool  # published main tier contained a provider candidate
    withdraw_after: Optional[float] = None


def _parse_withdraw_after(annotations: Dict[str, Any]) -> Optional[float]:
    raw = annotations.get(LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION)
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _find_key(obj: Any, key: str) -> Optional[int]:
    """The first int under `key` in a nested dict/list body."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key and isinstance(v, int):
                return v
            found = _find_key(v, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_key(item, key)
            if found is not None:
                return found
    return None


def _probe_live_filter(obj: Any) -> _LiveFilter:
    """The redirect shape, published-pool composition and any deferred
    withdrawal deadline a fetched LB EnvoyFilter carries."""
    annotations = ((obj or {}).get("metadata") or {}).get("annotations") or {}
    provider = annotations.get(LB_POOL_ANNOTATION) == LB_POOL_PROVIDER
    withdraw_after = _parse_withdraw_after(annotations)
    seen_custom_response = False
    saw_class = False
    saw_exact = False
    valve = 0
    for patch in ((obj or {}).get("spec") or {}).get("configPatches") or []:
        value = ((patch or {}).get("patch") or {}).get("value") or {}
        if "typed_per_filter_config" not in value:
            continue
        seen_custom_response = True
        try:
            rendered = json.dumps(value)
        except (TypeError, ValueError):
            # An unclassifiable live redirect is read as the WIDE trigger:
            # the staging branches it unlocks replace the live matcher
            # before publishing a new rule under it, so the wide reading
            # can only pull an unknown trigger down early -- losing
            # re-entry for a window -- never leave a possibly-wide one
            # live over a pool that would mask application errors.
            saw_class = True
        else:
            saw_class = saw_class or "HttpResponseStatusCodeClassMatchInput" in rendered
            saw_exact = saw_exact or "HttpResponseStatusCodeMatchInput" in rendered
            found = _find_key(value, "max_internal_redirects")
            if found is not None:
                valve = max(valve, found)
    if not seen_custom_response:
        return _LiveFilter(LIVE_PLAIN, 0, provider, withdraw_after)
    # The class matcher wins when both inputs appear (the wider reading).
    trigger = LIVE_CLASS if saw_class else (LIVE_503 if saw_exact else LIVE_CLASS)
    return _LiveFilter(trigger, valve, provider, withdraw_after)


async def _lb_filter_probe(
    namespace: str, ingress_name: str, istio_networking_api: Any
) -> _LiveFilter:
    """Where the route's LB EnvoyFilter stands: see ``_LiveFilter`` and
    the LIVE_* constants.

    ABSENT is returned only for a confirmed 404 (or an API that cannot
    answer at all, which the production client never is): a timeout, a
    503, any read failure PROPAGATES. A guessed order is unsafe in both
    directions here -- reading a live wide matcher as absent would flush
    a tier-less rule under it (application errors drain into
    no_candidate), and the failed write of that same pass would leave
    the mismatch until some later event. The reconcile framework already
    has the right reaction to a raise: dispatch_route_reconcile aborts
    the pass, neither resource is written, and the retry starts from a
    fresh probe."""
    getter = getattr(istio_networking_api, "get_envoyfilter", None)
    if getter is None:
        return _LiveFilter(LIVE_ABSENT, 0, False)
    try:
        obj = await getter(namespace=namespace, name=envoy_filter_name(ingress_name))
    except ApiException as e:
        if e.status != 404:
            raise
        return _LiveFilter(LIVE_ABSENT, 0, False)
    if obj is None:
        return _LiveFilter(LIVE_ABSENT, 0, False)
    return _probe_live_filter(obj)


def _reentry_status_codes(
    rule_config: Optional[Dict[str, Any]],
    has_fallback: bool,
    fallback_codes: List[str],
) -> Optional[List[str]]:
    if rule_config is None:
        return None
    return fallback_codes if has_fallback else ["503"]


def _new_trigger(
    rule: Optional[Dict[str, Any]], reselect: bool, codes: Optional[List[str]]
) -> str:
    """What this event asks the redirect to be: no coverage, the narrow
    exact-code trigger, or the wide class trigger (the fallback tier's
    configured codes -- one class or both)."""
    if rule is None or not reselect:
        return NEW_NONE
    return NEW_503 if codes == ["503"] else NEW_CLASS


# Staging outcomes: write nothing early, write THIS event's filter first,
# prewrite the valve under the live narrow predicate (for a class install
# over a live 503 matcher with a growing ceiling) and install the target
# after the flush, or defer withdrawing a live 503 redirect after flushing
# a contracted managed-instance pool while Envoy converges.
STAGE_NONE = "none"
STAGE_TARGET = "target"
STAGE_CEILING = "ceiling"
STAGE_DEFER = "defer"


def _deferred_withdrawal_deadline(
    live: _LiveFilter,
    now: float,
    delay: float,
    explicit_disable: bool,
) -> Optional[float]:
    """Wall-clock deadline to keep a live narrow 503 redirect armed, or
    None when the withdrawal should finish on this pass.

    A fresh contraction stamps ``now + delay``; repeat reconciles inside
    the window keep the recorded deadline (clamped to ``now + delay`` so a
    backward clock jump cannot stall convergence) rather than extending it;
    once ``now`` reaches the deadline — or when re-selection is explicitly
    disabled with ``max_reselections: 0`` or the delay is zero — the
    redirect is withdrawn immediately after the rule flush.
    """
    if explicit_disable or delay <= 0:
        return None
    horizon = round(now + delay, 3)
    if live.withdraw_after is None:
        return horizon
    clamped = min(live.withdraw_after, horizon)
    return clamped if now < clamped else None


def _deferred_filter_kwargs(
    filter_kwargs: Dict[str, Any],
    live: _LiveFilter,
    deadline: float,
) -> Dict[str, Any]:
    """Filter kwargs that keep the live narrow 503 redirect armed with its
    withdrawal deadline recorded on the CR metadata."""
    deferred = dict(filter_kwargs)
    deferred["reselect"] = True
    deferred["reentry_status_codes"] = ["503"]
    deferred["max_internal_redirects"] = live.valve if live.valve > 0 else 3
    deferred["redirect_withdraw_after"] = f"{deadline:.3f}"
    return deferred


def _staging_decision(
    live: _LiveFilter,
    new_trigger: str,
    new_valve: int,
    new_has_provider: bool,
    *,
    defer_withdrawal: bool = False,
) -> str:
    """How to order the filter write against the matchRule flush.

    The invariant every branch serves: a staged write may only RELAX
    what the published rule lives under (wider re-entry, a higher
    ceiling, a more conservative pool annotation) and must never TIGHTEN
    coverage or WIDEN the predicate over a rule that cannot answer it.

    - NEW_CLASS (wide predicate): never installed early over a narrower
      live state -- without the tier's candidates published, a
      deterministic 400 drains into no_candidate. Two relaxations still
      go first: the predicate is ALREADY class and the ceiling grows (the
      live matcher must accommodate the new budgets before they take
      effect, or chains truncate into visible 503s) -- a class-over-class
      change is the tier's configured codes moving on a rule that already
      carries the tier, so a narrowed or widened predicate over it is
      safe either way; and the predicate is 503 with a growing ceiling
      (prewrite the ceiling under the NARROW code -- inert against the
      old rule -- then widen only after the pool that answers classes is
      published).
    - NEW_503 (narrow): installable ahead of the rule, it can never mask
      an application error -- except over a published provider pool,
      whose zero budget would drain a provider's genuine load-shed into
      no_candidate. A live class matcher is withdrawn to it first (the
      mirrored masking).
    - NEW_NONE (coverage withdrawn or never wanted): a live class goes
      down first (it masks whatever fresh rule outlives it); a live 503
      stays until the pool contracted around it -- UNLESS the new rule
      is provider-bearing, where the trigger's removal AND the provider
      annotation are both conservative: publishing a provider rule under
      a live 503 masks its load-sheds, and recording the provider ahead
      means a failed flush can only over-announce (suppressing staging),
      never under-report it (authorizing an unsafe one). When a
      managed-instance pool contracts to one cluster (``defer_withdrawal``),
      the live 503 redirect stays armed past the rule flush until the
      propagation window elapses so RDS never outruns ECDS.
    - LIVE_ABSENT (confirmed 404, the initial switch) never stages: a
      candidate-less cluster_header is permanent, a transient window is
      not. An unanswerable probe never reaches here -- it propagates and
      aborts the pass unrepaired.
    """
    if live.trigger == LIVE_ABSENT:
        return STAGE_NONE
    if new_trigger == NEW_CLASS:
        growing = new_valve > live.valve
        if growing and live.trigger == LIVE_CLASS:
            return STAGE_TARGET
        if growing and live.trigger == LIVE_503:
            return STAGE_CEILING
        return STAGE_NONE
    if new_trigger == NEW_503:
        if live.trigger == LIVE_CLASS:
            return STAGE_TARGET
        if live.trigger == LIVE_503:
            return STAGE_TARGET if new_valve > live.valve else STAGE_NONE
        return STAGE_NONE if live.provider else STAGE_TARGET
    # NEW_NONE: coverage is withdrawn or never wanted.
    if live.trigger == LIVE_CLASS:
        return STAGE_TARGET
    if new_has_provider:
        return STAGE_TARGET
    if live.trigger == LIVE_503 and defer_withdrawal:
        return STAGE_DEFER
    return STAGE_NONE


async def _apply_deferred_envoy_filter(
    *,
    route_id: int,
    filter_kwargs: Dict[str, Any],
    live: _LiveFilter,
    ingress_absent: Optional[bool],
    mapper_action: Optional[str],
    digest: str,
    schedule_reconcile: Callable[[int, float], None],
) -> None:
    """Defer installing ``cluster_header`` for a single-cluster route until
    its flushed WasmPlugin rule has settled on Envoy."""
    if mapper_action == "skipped":
        clear_deferred_envoy_filter_deadline(route_id)
        logger.warning(
            "Skipping LB EnvoyFilter for route %s because WasmPlugin %s was "
            "not updated",
            route_id,
            CONTEXT_CR_NAME,
        )
        if live.trigger != LIVE_ABSENT:
            await _ensure_envoy_filter(**{**filter_kwargs, "present": False})
        return

    delay = LB_ENVOY_FILTER_PUBLISH_DELAY_SECONDS
    stale_filter_removed = False
    if live.trigger != LIVE_ABSENT and ingress_absent is True:
        # A partial teardown can leave an EnvoyFilter behind after deleting
        # the Ingress and stripping the Wasm rule; remove it ahead of
        # recreating the Ingress so weighted_clusters serves cleanly until
        # the new Wasm rule settles.
        await _ensure_envoy_filter(**{**filter_kwargs, "present": False})
        stale_filter_removed = True

    now_mono = time.monotonic()
    pending = _PENDING_ENVOY_FILTER_DEADLINES.get(route_id)
    if (
        stale_filter_removed
        or pending is None
        or pending[1] != digest
        or mapper_action in ("create", "edit")
    ):
        _PENDING_ENVOY_FILTER_DEADLINES[route_id] = (now_mono + delay, digest)
        schedule_reconcile(route_id, delay)
        return

    if now_mono < pending[0]:
        remaining = min(
            delay,
            max(_MIN_DEFERRED_RESCHEDULE_SECONDS, pending[0] - now_mono),
        )
        schedule_reconcile(route_id, remaining)
        return

    if ingress_absent is True:
        # The settle window elapsed while the Ingress was still absent (e.g.
        # a transient Ingress creation failure on the prior pass). Keep the
        # filter absent so the Ingress is created cleanly first, and follow
        # up promptly once it exists instead of creating and deleting the
        # filter in a loop.
        schedule_reconcile(route_id, _MIN_DEFERRED_RESCHEDULE_SECONDS)
        return

    await _ensure_envoy_filter(**filter_kwargs)
    clear_deferred_envoy_filter_deadline(route_id)


async def _apply_post_flush_filter(
    *,
    route_id: int,
    rule_config: Optional[Dict[str, Any]],
    staging: str,
    filter_kwargs: Dict[str, Any],
    live: _LiveFilter,
    withdraw_deadline: Optional[float],
    defer_filter_eligible: bool,
    ingress_absent: Optional[bool],
    mapper_action: Optional[str],
    digest: Optional[str],
    schedule_reconcile: Optional[Callable[[int, float], None]],
) -> None:
    if rule_config is None:
        clear_deferred_envoy_filter_deadline(route_id)
        await _ensure_envoy_filter(**filter_kwargs)
        return
    if defer_filter_eligible and schedule_reconcile is not None and digest is not None:
        await _apply_deferred_envoy_filter(
            route_id=route_id,
            filter_kwargs=filter_kwargs,
            live=live,
            ingress_absent=ingress_absent,
            mapper_action=mapper_action,
            digest=digest,
            schedule_reconcile=schedule_reconcile,
        )
        return
    clear_deferred_envoy_filter_deadline(route_id)
    if mapper_action == "skipped" and (
        live.trigger == LIVE_ABSENT or ingress_absent is True
    ):
        logger.warning(
            "Skipping LB EnvoyFilter for route %s because WasmPlugin %s was "
            "not updated",
            route_id,
            CONTEXT_CR_NAME,
        )
        if live.trigger != LIVE_ABSENT and ingress_absent is True:
            await _ensure_envoy_filter(**{**filter_kwargs, "present": False})
        return
    if staging == STAGE_DEFER and withdraw_deadline is not None:
        # Keep the live narrow 503 redirect armed while Envoy loads the
        # contracted Wasm candidate rule, and schedule a follow-up reconcile
        # once the settle window elapses.
        await _ensure_envoy_filter(
            **_deferred_filter_kwargs(filter_kwargs, live, withdraw_deadline)
        )
        remaining = min(
            LB_REDIRECT_WITHDRAW_DELAY_SECONDS,
            max(
                _MIN_DEFERRED_RESCHEDULE_SECONDS,
                withdraw_deadline - time.time(),
            ),
        )
        if schedule_reconcile is not None:
            schedule_reconcile(route_id, remaining)
    elif staging != STAGE_TARGET:
        await _ensure_envoy_filter(**filter_kwargs)


async def sync_model_route_lb(
    cfg: Config,
    session: AsyncSession,
    collector: RouteArtifactCollector,
    istio_networking_api: NetworkingIstioIoV1Alpha3Api,
    model_route: ModelRoute,
    ingress_name: str,
    event_is_delete: bool,
    extensions_api: Optional[Any] = None,
    schedule_reconcile: Optional[Callable[[int, float], None]] = None,
    ingress_absent: Optional[bool] = None,
    effective_name: Optional[str] = None,
) -> None:
    """Reconcile one route's LB gateway artifacts. ``ingress_name`` is
    the bare mcp-handler style name (``ai-route-route-<id>.internal``);
    its namespace-qualified form addresses both the matchRule and the
    EnvoyFilter's route match, while the bare form names the filter CR
    and rides the re-entry marker (the legacy fallback matcher compares
    the bare value).

    The matchRule is declared on the collector (one flush per CR across
    the mapper sync and every plugin) and the EnvoyFilter — a
    single-owner, per-route resource — is written directly. The rule
    flush and the EnvoyFilter write are ordered so the route never
    serves weighted_clusters while the finisher rewrites (see the
    ordering note at the bottom) — whatever collector was passed in,
    shared or local to one plugin.
    """
    ingress_prefix = f"{cfg.get_namespace()}/"
    if cfg.get_namespace() == cfg.gateway_namespace:
        ingress_prefix = ""
    full_ingress_name = f"{ingress_prefix}{ingress_name}"

    rule_config: Optional[Dict[str, Any]] = None
    policy_config: Optional[LBPolicyConfig] = None
    fresh_route: Optional[ModelRoute] = None
    candidates: List[Dict[str, Any]] = []
    fallback_codes: List[str] = []
    main_clusters = 0
    has_fallback = False
    has_provider = False
    if not event_is_delete and lb_module_available(cfg):
        # fresh read: the event's model_route may predate the latest
        # meta write, and the policy rides route.meta now
        fresh_route = await ModelRoute.one_by_id(session, model_route.id)
        if fresh_route is not None and fresh_route.deleted_at is None:
            policy_config = lb_policy_from_meta(fresh_route.meta)
        # LB is the default routing engine: candidates are rendered for
        # every route with usable targets — weight splitting, rr and the
        # cluster choice are all delegated to the gateway plugin, with
        # the cluster_header EnvoyFilter displacing Envoy's own
        # weighted_clusters. ``meta["lb"]`` carries only the optional
        # extras (capabilities, health overrides), and
        # ``enabled: false`` is the single opt-out.
        if policy_config is None or policy_config.enabled:
            # Render from the fresh row only: the group definitions it
            # filters target memberships against ride route.meta, and an
            # event object predating the latest meta write would filter
            # against a stale group set. A row that is gone (a delete that
            # fired after this event was queued) renders nothing: the event
            # object must not publish candidates for a route that no longer
            # exists.
            rendered = (
                await render_route(session, fresh_route)
                if fresh_route is not None and fresh_route.deleted_at is None
                else None
            )
            if rendered is not None:
                candidates, model_mappers, fallback_codes = rendered
                rule_config = {
                    "candidates": candidates,
                    "modelMappers": model_mappers,
                }
                # The re-selection unit is the dispatch, and the plugin never
                # re-dispatches a CLUSTER it already tried, so the pool that
                # bounds a failure chain is the main tier's distinct cluster
                # count — not its target count: one model target already
                # stands for one cluster per instance, which is exactly the
                # shape that scales up under load.
                main_clusters = len(
                    {c["cluster"] for c in candidates if not c.get("fallback")}
                )
                has_fallback = any(c.get("fallback") for c in candidates)
                # Provider candidates are external endpoints that answer with
                # real application 5xx: a load-shed's 503 carries a backoff
                # hint, and replaying it at every pool member burns each peer
                # on an upstream that is shedding by design. The matcher
                # cannot single out Envoy's own connectivity replies either
                # -- that discriminator needs Envoy 1.38, the bundled
                # gateway ships 1.36 -- so the drain default stays with the
                # managed instances, whose own 503 means "unavailable, try a
                # peer". A pool that includes a provider keeps today's
                # behaviour: budgets off until set explicitly.
                has_provider = any(
                    c.get("kind") == "provider"
                    for c in candidates
                    if not c.get("fallback")
                )
                # A route without a fallback tier defaults to draining the
                # main pool when a dispatch fails: the transient failures of
                # scale-up (the window where the plugin's config lists a
                # cluster Envoy has not created yet, an endpoint dying
                # mid-rollout) re-enter the route and a healthy peer answers
                # them, instead of the client seeing Envoy's 503. A route
                # WITH a fallback tier keeps the budget off — configuring
                # the tier says the first failure belongs there, not another
                # main dispatch. The chain is finite without a ceiling (one
                # pass per cluster); the cap only keeps the rendered number
                # inside the field's own bounds.
                default_max_reselections = (
                    0
                    if has_fallback or has_provider
                    else min(max(main_clusters - 1, 0), 100)
                )
                if policy_config is not None:
                    # the per-route policy knobs ride the same rule — a
                    # matchRule config overrides the CR defaultConfig,
                    # so health/reject/maxBodyBytes take effect per
                    # route without a deployment-level precedence rule
                    used_groups = await _declared_group_names(
                        session, model_route.id, policy_config.group_names()
                    )
                    # A definition no target lists selects nothing; it is
                    # left out rather than rendered as a no-op so the
                    # plugin's config says exactly what is in force.
                    for group in policy_config.groups or []:
                        if group.name not in used_groups:
                            logger.warning(
                                "Route %s: LB group %r is defined but no target "
                                "lists it; not rendered",
                                model_route.id,
                                group.name,
                            )
                    rule_config.update(
                        policy_config.to_gateway_rule(
                            keep_groups=used_groups,
                            default_max_reselections=default_max_reselections,
                        )
                    )
                else:
                    # No policy section: the budgets take their effective
                    # values, but rendered explicitly so every LB rule
                    # states them -- the plugin's compiled-in default is not
                    # what any route should rest on.
                    rule_config.update(
                        maxReselections=default_max_reselections,
                        fallbackMaxReselections=0,
                    )

    collector.set_rules(
        cr_name=CONTEXT_CR_NAME,
        owner="lb",
        ingresses=[full_ingress_name],
        rules=(
            [
                WasmPluginMatchRule(
                    config=rule_config,
                    ingress=[full_ingress_name],
                    configDisable=False,
                )
            ]
            if rule_config is not None
            else []
        ),
    )
    # Order by direction, so the route never serves weighted_clusters
    # while the finisher rewrites the body: on create the matchRule must
    # land BEFORE the EnvoyFilter switches the route to cluster_header —
    # writing the filter first opens a window (and, if the rule flush
    # fails after its retries, a permanent state) where the route has no
    # candidates. On strip the rule goes BEFORE the filter delete: a
    # route still serving while the delete propagates answers the
    # candidate-less window with the plugin's no-header 503 (retryable),
    # never with the finisher's rewrite paired against Envoy's
    # independent weighted roll (a wrong-model 404). The caller removes
    # the ingress ahead of this pass whenever the route is going away
    # entirely (see sync_gateway), so the strip normally runs over a
    # route that no longer serves at all. The early flush is restricted
    # to this CR (only_cr), so it never touches another plugin's pending
    # declarations and stays correct whatever the registration order.
    # The flush runs for a local collector too: the alternative flush
    # site in ``reconcile_route`` (the bare-context fallback) is after
    # the EnvoyFilter write, which reopens the very window this ordering
    # closes.
    #
    # Once the route is live, the ordering follows what the LIVE filter
    # and PUBLISHED pool can wrongly answer while the two resources
    # disagree -- see ``_staging_decision`` for the full matrix (a staged
    # write may only relax what the published rule lives under: narrow
    # installs and ceiling growth run ahead, wide installs follow their
    # pool, live wide triggers are withdrawn first, and a provider join
    # records its annotation conservatively before the rule lands).
    # The redirect policy goes only where there is a re-selection to make.
    # A re-entry with nowhere to move the request ends in the plugin's
    # no_candidate 503, so on a route with neither a fallback tier nor a
    # main-tier budget the upstream's own 4xx/5xx -- a 400 for an
    # over-long prompt, a provider's 401, a 429 -- must pass through
    # untouched. A budget counts only with a second main-tier CLUSTER to
    # move to: the plugin never dispatches the same cluster twice, and one
    # target's instances are distinct clusters. The gate and the valve read
    # the budgets as they were rendered -- the effective numbers the plugin
    # runs with, whatever their source.
    effective_max = (rule_config or {}).get("maxReselections", 0)
    effective_fallback = (rule_config or {}).get("fallbackMaxReselections", 0)
    reselect = rule_config is not None and (
        has_fallback or (effective_max > 0 and main_clusters > 1)
    )
    # Without a fallback tier the re-entry trigger is the exact
    # connectivity code: the 503 that NC/UF/UH are synthesised under,
    # while every other application answer -- a 400 for an over-long
    # prompt, an engine's 500 -- reaches the client after the first
    # attempt, undrained and unmasked. An upstream 503 shares the code;
    # the drain default is kept off provider pools precisely because
    # their 503s are load-sheds (see the has_provider note). With a
    # fallback tier the trigger is the tier's configured codes (the
    # classes the fallback target declares): the tier is entered on
    # exactly those responses. No rule at all (a stripped route) has no
    # redirect to trigger either.
    reentry_codes = _reentry_status_codes(rule_config, has_fallback, fallback_codes)
    new_valve = 2 + effective_max + effective_fallback if reselect else 0
    new_trigger = _new_trigger(rule_config, reselect, reentry_codes)
    live = (
        await _lb_filter_probe(
            cfg.gateway_namespace, ingress_name, istio_networking_api
        )
        if rule_config is not None
        else _LiveFilter(LIVE_ABSENT, 0, False)
    )
    # The strip path (no rule at all) never stages: the flush below
    # strips the rule before the filter delete, so the rewrite coverage
    # comes down while the cluster_header patch is still in force.
    now = time.time()
    explicit_disable = policy_config is not None and policy_config.max_reselections == 0
    withdraw_deadline = (
        _deferred_withdrawal_deadline(
            live,
            now,
            LB_REDIRECT_WITHDRAW_DELAY_SECONDS,
            explicit_disable,
        )
        if rule_config is not None and schedule_reconcile is not None
        else None
    )
    staging = (
        _staging_decision(
            live,
            new_trigger,
            new_valve,
            has_provider,
            defer_withdrawal=withdraw_deadline is not None,
        )
        if rule_config is not None and ingress_absent is not True
        else STAGE_NONE
    )
    filter_kwargs = dict(
        namespace=cfg.gateway_namespace,
        ingress_name=ingress_name,
        route_name=full_ingress_name,
        istio_networking_api=istio_networking_api,
        present=rule_config is not None,
        reselect=reselect,
        reentry_status_codes=reentry_codes,
        pool_has_provider=has_provider,
        # The safety valve, counted in redirects: one per re-selection the
        # plugin may make in either tier, the hop into the fallback tier
        # (entering it is not a re-selection), and the re-entry on which
        # it answers an exhausted request itself. The initial pass needs
        # none, so with both budgets at 0 the chain is main, fallback,
        # terminal -- two redirects. Sized from the effective budgets.
        max_internal_redirects=new_valve if reselect else None,
    )
    defer_filter_eligible = (
        rule_config is not None
        and (live.trigger == LIVE_ABSENT or ingress_absent is True)
        and await _can_defer_envoy_filter(
            session=session,
            route=fresh_route or model_route,
            effective_name=effective_name,
            rule_config=rule_config,
            candidates=candidates,
            has_fallback=has_fallback,
            schedule_reconcile=schedule_reconcile,
            ingress_absent=ingress_absent,
        )
    )
    rule_digest = (
        _lb_rule_digest(rule_config, new_trigger, new_valve, has_provider)
        if defer_filter_eligible and rule_config is not None
        else None
    )
    if not defer_filter_eligible and staging in (STAGE_TARGET, STAGE_CEILING):
        # Both prewrites run ahead of the flush, and a staged ceiling
        # must never drop below the live one: the still-published budgets
        # may walk longer chains, and a smaller valve would truncate them
        # into visible 503s mid-window (the oversized valve is inert once
        # the rule lands -- the budgets, not the valve, bound the chain,
        # and the next un-staged write shrinks it back). CEILING carries
        # the live NARROW predicate instead of the class target: the
        # growing budgets need the higher ceiling before the new rule
        # takes effect, but the widening must trail the tier candidates
        # the flush publishes. Failing a prewrite leaves the old pair
        # untouched; failing the post-flush write leaves only inert
        # slack.
        prewrite = dict(filter_kwargs)
        if reselect:
            prewrite["max_internal_redirects"] = max(new_valve, live.valve)
        if staging == STAGE_CEILING:
            prewrite["reentry_status_codes"] = ["503"]
        await _ensure_envoy_filter(**prewrite)
    # Both directions flush here: create publishes the candidates before
    # the filter installs cluster_header; strip withdraws them before the
    # filter delete restores weighted_clusters.
    flush_results = await collector.flush(cfg, extensions_api, only_cr=CONTEXT_CR_NAME)
    await _apply_post_flush_filter(
        route_id=model_route.id,
        rule_config=rule_config,
        staging=staging,
        filter_kwargs=filter_kwargs,
        live=live,
        withdraw_deadline=withdraw_deadline,
        defer_filter_eligible=defer_filter_eligible,
        ingress_absent=ingress_absent,
        mapper_action=(flush_results or {}).get(CONTEXT_CR_NAME),
        digest=rule_digest,
        schedule_reconcile=schedule_reconcile,
    )
