"""The decision-service plugin's providers catalogue: how ``type=gpustack-lb-typesafe``
ModelProviders become the wasm plugin's ``defaultConfig.providers`` entries.

One entry per decision-service ModelProvider, id ``provider-{id}`` (the same
registry-name rule ai-proxy uses, so the McpBridge registry
``provider_registry()`` already maintains is the cluster behind it).

Every entry carries an explicit ``endpoint`` — a custom base url when the
provider config sets one, otherwise the TypeSafe hosted default
(``https://api.typesafe.ai``) — and the plugin-side ``type`` is uniformly
``systemone`` (the generic implementation; per review the plugin does not
distinguish flavors yet).

Every entry also carries an explicit ``clusters`` list: the plugin derives
``outbound|<port>||<host>`` from the endpoint only when no cluster is
configured, which matches a registry-generated name only when the registry
name equals the endpoint host — never the case for ``provider-{id}`` names.
The registry-generated form is ``outbound|<port>||<name>.<static|dns>``.

The catalogue is maintained per entry, the ai-proxy discipline: each half
has exactly one writer (Model events own ``gpustack-model-{id}`` entries,
ModelProvider events own ``provider-{id}`` ones), and a reconcile merges
its own entry into the live CR while every other entry, the static half
and the matchRules carry over untouched. A scoped sync never creates the
CR — creation belongs to the route plugin's create base, which renders the
full catalogue.
"""

import logging
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gpustack.config.config import Config
from gpustack.gateway.client.extensions_higress_io_v1_api import WasmPluginSpec
from gpustack.schemas.model_provider import (
    ModelProvider,
    ModelProviderTypeEnum,
    TypesafeConfig,
)
from gpustack.schemas.models import (
    DECISION_IMAGE_INPUT_ASSETS,
    DECISION_IMAGE_INPUT_META_KEY,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    decision_image_input,
    get_backend,
    is_decision_model,
    servable_instances,
)
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.users import Principal, is_default_cluster_principal
from gpustack.schemas.workers import Worker

if TYPE_CHECKING:
    from gpustack.gateway.utils import McpBridgeRegistry

logger = logging.getLogger(__name__)

# The wasm plugin ships as gpustack-lb-decision-service: CR name, module
# path and gateway_plugin override key all follow it.
DECISION_SERVICE_CR_NAME = "gpustack-lb-decision-service"

# The single provider type that feeds the decision-service plugin today.
# Kept as an explicit set (not a naming-prefix convention) plus one
# predicate so every consumer — discovery categorisation, the test
# endpoints, catalogue generation, event handling and the route-level
# decision image contract — answers "is this a decision provider" through
# the same place; a future decision-engine type joins this set instead of
# duplicating the checks.
DECISION_PROVIDER_TYPES = frozenset({ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE})


def is_decision_config(config: Any) -> bool:
    """Whether a provider config is a decision-service type.

    Such a provider feeds the decision-service plugin's providers catalogue
    and may also serve as an inference route target: the decision contract
    is then reached through the route as a passthrough (ai-proxy systemone)
    provider.
    """
    return isinstance(config, TypesafeConfig)


def model_decision_image_input(model: Any) -> Optional[str]:
    """The decision-API image spelling a deployment accepts, or None.

    ``model.meta`` carries the declaration ``apply_decision_image_input_meta``
    publishes; a decision deployment whose row predates that (or has not
    been healed by a whole-object PUT yet) still has a backend with a known
    contract, so the backend-derived spelling stands in for it. Every
    reader of the declaration goes through here so no path treats an
    images-only vLLM deployment as undeclared.

    Args:
        model: The deployment row (or the event-carried copy).

    Returns:
        ``"images"``-style declaration, or None when none is known.
    """
    declared = (model.meta or {}).get(DECISION_IMAGE_INPUT_META_KEY)
    if declared is not None:
        return declared
    if is_decision_model(model):
        return decision_image_input(get_backend(model))
    return None


# ---- route-level decision image contract for provider targets ----------
#
# Concurrency note: the writers that can change what a route's targets add
# up to (target writes, provider PUT/delete, model PUT/import, scheduler
# classification) do not share one lock protocol. The target write paths
# take the route's target-row lock against each other; a write landing
# concurrently from another writer can still be validated against this
# transaction's pre-write state. The residual -- a mixed route committed
# by two racing writers, or by the scheduler classifying a deployment a
# route did not know was a decision one -- is bounded rather than locked
# away: the derivation below always publishes the deployment's spelling for
# such a route, and the next write to the route refuses the mix. Full
# serialization would need a four-writer lock order for a mismatch whose
# worst case is one rejected image request.
#
# A decision deployment publishes the image spelling its API accepts via
# model.meta (``apply_decision_image_input_meta``) and the Model controller
# carries it onto the route row. A provider target has no Model row, so the
# spelling it serves -- the hosted TypeSafe one, ``assets`` -- is derived
# from the route's live targets here, by every writer that can change what
# those targets add up to: the API write path (next to ``lb_mode``), the
# route reconcile, and the provider delete / type change.


async def derive_decision_image_input(
    session: AsyncSession, route_id: int
) -> Optional[str]:
    """The decision-API image spelling the route's live targets add up to,
    or None when no target declares one.

    A decision deployment target's declaration (``model.meta``) wins over a
    typesafe provider target's: the Model controller's meta sync owns the
    key for model-created routes, so both writers must agree on the same
    value or they rewrite each other on every event. A route mixing the two
    is refused at target validation; the precedence only keeps a route that
    predates that check deterministic.

    Args:
        session: Database session.
        route_id: The route whose live (not soft-deleted) targets to read.

    Returns:
        The declaration of the first decision deployment target, ``assets``
        when a live typesafe provider target remains, else None.
    """
    targets = await ModelRouteTarget.all_by_field(session, "route_id", route_id)
    live = [target for target in targets if target.deleted_at is None]
    model_ids = {target.model_id for target in live if target.model_id is not None}
    if model_ids:
        models = await Model.all_by_fields(
            session=session,
            fields={},
            extra_conditions=[Model.id.in_(model_ids)],
        )
        for model in models:
            if model.deleted_at is not None:
                continue
            declared = model_decision_image_input(model)
            if declared is not None:
                return declared
    provider_ids = {
        target.provider_id for target in live if target.provider_id is not None
    }
    if provider_ids:
        providers = await ModelProvider.all_by_fields(
            session=session,
            fields={},
            extra_conditions=[ModelProvider.id.in_(provider_ids)],
        )
        if any(
            provider.deleted_at is None and is_decision_config(provider.config)
            for provider in providers
        ):
            return DECISION_IMAGE_INPUT_ASSETS
    return None


async def refresh_decision_image_input(session: AsyncSession, route_id: int) -> None:
    """Re-derive ``meta["decision_image_input"]`` for one route and persist it.

    Write-on-difference like the lb plugin's ``refresh_lb_mode``: the row is
    re-loaded by id (the event-carried instance may be detached) and the
    write goes through ``update()`` so the UPDATED event reaches the watch
    stream; a second pass finds the stored value equal and stops.

    Args:
        session: Database session.
        route_id: The route to refresh.
    """
    current = await ModelRoute.one_by_id(session, route_id)
    if current is None or current.deleted_at is not None:
        return
    declared = await derive_decision_image_input(session, route_id)
    meta = dict(current.meta or {})
    if declared is None:
        changed = meta.pop(DECISION_IMAGE_INPUT_META_KEY, None) is not None
    else:
        changed = meta.get(DECISION_IMAGE_INPUT_META_KEY) != declared
        meta[DECISION_IMAGE_INPUT_META_KEY] = declared
    if changed:
        await current.update(session, {"meta": meta})


async def assert_routes_accept_decision_contract(
    session: AsyncSession, route_ids: Iterable[int]
) -> None:
    """Refuse a provider's move onto the decision types while one of the
    routes targeting it already spells decision images another way.

    Target validation only runs on target writes, so the move would
    otherwise slip an assets-only provider next to an images-only vLLM
    decision deployment: the route would publish the deployment's spelling
    and every request the provider target answers would be rejected.

    Args:
        session: Database session.
        route_ids: Routes with a live target on the provider.

    Raises:
        InvalidException: When a route's live targets declare a spelling
            other than ``assets``. The message names no route: an
            ownerless (legacy) provider is visible across tenants.
    """
    from gpustack.api.exceptions import InvalidException

    # Names no route: an ownerless (legacy) provider is visible across
    # tenants, and the offending routes may belong to other Orgs.
    route_ids = list(route_ids)
    if not route_ids:
        return
    for route_id in route_ids:
        declared = await derive_decision_image_input(session, route_id)
        if declared is not None and declared != DECISION_IMAGE_INPUT_ASSETS:
            raise InvalidException(
                message=(
                    "cannot change to a decision-service type "
                    "(gpustack-lb-typesafe): a route targeting this provider "
                    "also targets a decision deployment that accepts images "
                    "via a different spelling. Split them into separate "
                    "routes first."
                )
            )


async def assert_model_routes_accept_contract(
    session: AsyncSession, model: Model
) -> None:
    """Refuse a deployment edit or import while a route targeting the
    deployment also holds a typesafe provider target and the deployment's
    new spelling is not ``assets``.

    Target validation runs on target writes only; a deployment edited (or
    re-imported) onto a backend that declares ``images`` would otherwise turn
    an existing route into the mixed one that validation forbids, and the
    route would publish the deployment's spelling for the provider target
    too. Call it after ``apply_decision_image_input_meta`` settled the
    deployment's declaration, before the write commits.

    Args:
        session: Database session.
        model: The deployment as it is about to be written.

    Raises:
        InvalidException: When such a route exists. Names no route: the
            deployment's routes may belong to other Orgs.
    """
    from gpustack.api.exceptions import InvalidException

    declared = model_decision_image_input(model)
    if declared is None or declared == DECISION_IMAGE_INPUT_ASSETS:
        return
    targets = await ModelRouteTarget.all_by_fields(
        session=session,
        fields={"model_id": model.id, "deleted_at": None},
    )
    route_ids = {target.route_id for target in targets}
    if not route_ids:
        return
    provider_targets = await ModelRouteTarget.all_by_fields(
        session=session,
        fields={"deleted_at": None},
        extra_conditions=[
            ModelRouteTarget.route_id.in_(route_ids),
            ModelRouteTarget.provider_id.isnot(None),
        ],
    )
    provider_ids = {target.provider_id for target in provider_targets}
    if not provider_ids:
        return
    providers = await ModelProvider.all_by_fields(
        session=session,
        fields={},
        extra_conditions=[ModelProvider.id.in_(provider_ids)],
    )
    decision_ids = {
        provider.id
        for provider in providers
        if provider.deleted_at is None and is_decision_config(provider.config)
    }
    if not decision_ids or not any(
        target.provider_id in decision_ids for target in provider_targets
    ):
        return
    raise InvalidException(
        message=(
            "this deployment would accept images via a spelling a route "
            "targeting it cannot serve: the route also targets a "
            "gpustack-lb-typesafe provider (images via 'assets' only). "
            "Split them into separate routes first."
        )
    )


async def provider_target_route_ids(
    session: AsyncSession,
    provider_id: int,
    dropping_model_names: Optional[Iterable[str]] = None,
) -> List[int]:
    """Ids of the routes with a live target on the provider, sorted.

    Args:
        session: Database session.
        provider_id: The provider whose targets to read.
        dropping_model_names: Advertised model names the caller is about to
            remove (their targets go with them): only routes with a target
            that survives the removal are returned, so a validation runs
            against the target set the write leaves behind.
    """
    dropping = set(dropping_model_names or ())
    targets = await ModelRouteTarget.all_by_fields(
        session=session,
        fields={"provider_id": provider_id, "deleted_at": None},
    )
    return sorted(
        {
            target.route_id
            for target in targets
            if target.overridden_model_name not in dropping
        }
    )


async def refresh_routes_decision_image_input(
    session: AsyncSession, route_ids: Iterable[int]
) -> None:
    """Refresh the decision image declaration of each route by id.

    The per-route refresh skips a route that no longer exists, so the id
    set may be collected before the write that removes the targets (a
    provider delete cascades them) and refreshed after it.

    Args:
        session: Database session.
        route_ids: Routes to refresh.
    """
    for route_id in route_ids:
        await refresh_decision_image_input(session, route_id)


class DecisionServiceOverride(BaseModel):
    """Deployment-level knobs of the plugin's defaultConfig — the only place
    they are configurable. Route sections never override them; operators
    inject them through ``gateway_plugin["gpustack-lb-decision-service"].config``."""

    model_config = ConfigDict(extra="forbid")

    decisionTimeoutMs: Optional[int] = Field(default=None, ge=1)
    maxStateBytes: Optional[int] = Field(default=None, ge=1)
    maxBodyBytes: Optional[int] = Field(default=None, ge=1)


def decision_default_config(cfg: Optional[Config]) -> Dict[str, Any]:
    """The CR defaultConfig's static half: the inert switch (the plugin is
    instantiated on every route but does nothing without a matchRule) plus
    the decision knobs, with operator overrides layered on top."""
    from gpustack.gateway.plugins import plugin_entry

    config: Dict[str, Any] = {
        "enabled": False,
        "decisionTimeoutMs": 3000,
        "maxStateBytes": 65536,
        "maxBodyBytes": 104857600,
    }
    entry = plugin_entry(DECISION_SERVICE_CR_NAME, cfg)
    if entry is not None and entry.config:
        try:
            override = DecisionServiceOverride.model_validate(entry.config)
        except Exception as e:
            logger.error(
                "Invalid gateway_plugin.%s.config; using defaults: %s",
                DECISION_SERVICE_CR_NAME,
                e,
            )
        else:
            config.update(override.model_dump(exclude_none=True))
    return config


def decision_provider_entry(provider: ModelProvider) -> Optional[Dict[str, Any]]:
    """One ModelProvider's catalogue entry.

    The McpBridge registry the provider machinery maintains
    (``provider-{id}``) supplies the cluster. The endpoint is the provider's
    custom base url, or the TypeSafe hosted default when none is set; the
    plugin-side ``type`` is uniformly ``systemone``.
    """
    from gpustack.gateway import utils as gateway_utils

    config = provider.config
    if not isinstance(config, TypesafeConfig):
        return None
    entry: Dict[str, Any] = {
        "id": gateway_utils.provider_registry_name(provider.id),
        "type": "systemone",
        "endpoint": config.get_base_url(),
    }
    if config.model:
        entry["model"] = config.model
    # Canonical credential form: the plugin tries the keys in order and
    # retries the callout with the next one on 401/403/429 (invalid or
    # quota-exhausted key); the legacy singular apiToken is deprecated.
    if provider.api_tokens:
        entry["apiTokens"] = list(provider.api_tokens)
    # The cluster always comes from the provider's own ``provider-{id}``
    # registry — the registry name never equals the endpoint host, so the
    # endpoint-derived name the plugin would fall back to never resolves.
    registry = gateway_utils.provider_registry(provider)
    if registry is None:
        # Without a registry the plugin would derive the cluster from the
        # endpoint host, which never matches a provider-{id} registry name
        # -- the entry could not resolve, so it is skipped rather than
        # deployed broken.
        logger.warning(
            "decision-service ModelProvider %s (id %s) has no registry; skipping "
            "the decision-service catalogue entry",
            provider.name,
            provider.id,
        )
        return None
    entry["clusters"] = [f"outbound|{registry.port}||{registry.get_service_name()}"]
    return entry


async def instance_workers_by_id(
    session: AsyncSession, instances: List[ModelInstance]
) -> Dict[int, Worker]:
    """The workers the given instances run on, keyed by id.

    The gateway registers each instance's registry with its worker (see
    ``ModelController._ensure_model_mcp_bridge``): under the WORKER/TUNNEL
    proxy modes the registered address is the worker's, so the catalogue
    must resolve the same worker-aware registry or its clusters reference
    registrations the bridge never made."""
    worker_ids = {i.worker_id for i in instances if i.worker_id}
    if not worker_ids:
        return {}
    workers = await Worker.all_by_fields(
        session,
        extra_conditions=[
            Worker.id.in_(worker_ids),
            # A soft-deleted worker is a gone worker: resolving it would
            # render a cluster against a bridge registration that no
            # longer exists, defeating the stale-instance skip below.
            Worker.deleted_at.is_(None),
        ],
    )
    return {worker.id: worker for worker in workers}


def decision_model_entry(
    model: Model,
    instances: List[ModelInstance],
    workers_by_id: Optional[Dict[int, Worker]] = None,
    api_tokens: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """One locally deployed decision Model's catalogue entry.

    Every servable RUNNING instance rides the entry as one cluster in the
    ``clusters`` list — the explicit form, which the plugin prefers over
    any endpoint-derived name — and it picks one uniformly at random per
    callout, so the decision traffic spreads across the replicas. The
    ``endpoint`` (:authority source) is still required by the plugin, and
    ``clusterNameHeader`` needs wasm 0.2.1+ (wheel 0.5.1+); older builds
    ignore it, and their callouts through a shared worker-proxy entrypoint
    cannot select the member — the wheel pin is the real floor.

    ``api_tokens`` is the deployment cluster's registration token: the
    clusters may point at worker-proxy entrypoints (the WORKER/TUNNEL
    proxy modes, a remote cluster gateway) that authenticate with it —
    the same credential ai-proxy attaches for the deployment's inference
    traffic (``cluster_registration_tokens``). A cluster without a token
    renders no ``apiTokens``, the anonymous callout a DIRECT instance
    (nothing between the gateway and the inference server) accepts.
    """
    from gpustack.gateway import utils as gateway_utils

    resolved = []
    for instance in instances:
        address = instance.worker_advertise_address or instance.worker_ip
        if not address or instance.port is None:
            continue
        # Worker-aware on purpose: the gateway registers each instance's
        # registry with its worker, and the WORKER/TUNNEL proxy modes point
        # it at the worker's address (a tunnel without its proxy address
        # registers nothing at all) — a worker-blind registry here would
        # name a cluster the bridge never registered.
        worker = None
        if instance.worker_id is not None:
            worker = (workers_by_id or {}).get(instance.worker_id)
            if worker is None:
                # A gone worker row means the instance is stale (a deleted
                # worker takes its instances with it): the worker-blind
                # fallback would name a dead address, so the instance is
                # skipped like any other unrenderable member.
                continue
        registry = gateway_utils.model_instance_registry(instance, worker=worker)
        if registry is None:
            continue
        resolved.append((instance, address, registry))
    if not resolved:
        return None

    def _cluster_name(registry) -> str:
        return f"outbound|{registry.port}||{registry.get_service_name()}"

    first_instance, first_address, _ = resolved[0]
    # The served model name is the natural decision-engine alias for a
    # local engine (vLLM/SGLang accept any name and ignore the
    # distinction); a route's decisionModel overrides it.
    entry: Dict[str, Any] = {
        "id": gateway_utils.model_ai_proxy_provider_id(model.id),
        "type": "systemone",
        "endpoint": f"http://{first_address}:{first_instance.port}",
        "model": model.name,
        "clusters": [_cluster_name(registry) for _, _, registry in resolved],
        # The worker proxy behind a shared entrypoint (WORKER/TUNNEL proxy
        # modes: every instance of a worker rides the one registry this
        # cluster names) selects the member by this header. The plugin
        # derives the value from the cluster it picks per callout — the
        # same segment-4 service name gpustack-set-header-pre-route
        # writes for routed traffic — so the value follows the pick by
        # construction and needs no per-cluster mapping here. Harmless —
        # ignored by the server — where the cluster points straight at
        # the instance.
        "clusterNameHeader": gateway_utils.router_header_key,
    }
    if api_tokens:
        # The token authenticates the callout at the worker-proxy
        # entrypoints the clusters may name; the plugin retries the
        # callout with the next entry on 401/403/429.
        entry["apiTokens"] = list(api_tokens)
    return entry


def _remote_cluster_entry(
    model: Model, registry: "McpBridgeRegistry", api_tokens: Optional[List[str]]
) -> Dict[str, Any]:
    """The entry a remote-cluster deployment renders: one cluster — the
    cluster gateway entrypoint its inference traffic is routed through —
    carrying the cluster's registration token. Shared by the single-model
    render and the batch render so the two cannot drift."""
    from gpustack.gateway import utils as gateway_utils

    entry: Dict[str, Any] = {
        "id": gateway_utils.model_ai_proxy_provider_id(model.id),
        "type": "systemone",
        "endpoint": f"http://{registry.domain}",
        "model": model.name,
        "clusters": [f"outbound|{registry.port}||{registry.get_service_name()}"],
    }
    if api_tokens:
        entry["apiTokens"] = list(api_tokens)
    return entry


async def decision_cluster_context(
    session: AsyncSession, cluster_ids: set
) -> Tuple[Dict[int, List[str]], Dict[int, "McpBridgeRegistry"]]:
    """One Cluster read for both halves of the cluster context: each
    cluster's registration token (the worker-proxy entrypoints and a
    remote gateway entry authenticate with it) and the gateway entrypoint
    of each *remote* cluster (a cluster whose system principal is the
    default one is local — its deployments are reached through their own
    instance registries, not a gateway). Two queries total, however many
    clusters are named."""
    from gpustack.gateway import utils as gateway_utils

    ids = [cluster_id for cluster_id in cluster_ids if cluster_id is not None]
    if not ids:
        return {}, {}
    clusters = await Cluster.all_by_fields(
        session,
        extra_conditions=[Cluster.id.in_(ids)],
    )
    tokens = {
        cluster.id: [cluster.registration_token]
        for cluster in clusters
        if cluster.registration_token
    }
    with_principal = [
        cluster for cluster in clusters if cluster.system_principal_id is not None
    ]
    principals = []
    if with_principal:
        principals = await Principal.all_by_fields(
            session,
            extra_conditions=[
                Principal.id.in_([c.system_principal_id for c in with_principal])
            ],
        )
    default_principal_ids = {
        p.id for p in principals if is_default_cluster_principal(p)
    }
    registries = {}
    for cluster in with_principal:
        if cluster.system_principal_id in default_principal_ids:
            continue
        # None for a remote cluster without a gateway endpoint: the
        # deployment renders through its instances instead.
        registry = gateway_utils.cluster_registry(cluster)
        if registry is not None:
            registries[cluster.id] = registry
    return tokens, registries


def decision_model_entries(
    models: List[Model],
    instances: List[ModelInstance],
    workers_by_id: Optional[Dict[int, Worker]] = None,
    api_tokens_by_cluster_id: Optional[Dict[int, List[str]]] = None,
    cluster_registry_by_id: Optional[Dict[int, Any]] = None,
) -> List[Dict[str, Any]]:
    """The locally deployed half of the catalogue: one entry per decision
    Model that has a RUNNING servable instance, model-id-sorted for a
    byte-stable CR. A model whose ``cluster_id`` maps to a cluster gateway
    in ``cluster_registry_by_id`` renders the gateway entry instead (the
    caller resolves those, so the batch stays synchronous); passing no map
    treats every model as local.

    A model whose instances are all down is absent rather than present with
    dead clusters: routes selecting it fail open (their rule is stripped)
    until an instance is back, which the model-event-driven catalogue sync
    re-renders. Every servable RUNNING instance enters the entry's
    ``clusters`` list (instance-id order, byte-stable) — the plugin spreads
    the callouts across them — with the lowest-id instance also serving the
    ``endpoint``.
    """
    instances_by_model: Dict[int, List[ModelInstance]] = {}
    for instance in instances:
        if instance.model_id is None:
            continue
        if instance.state != ModelInstanceStateEnum.RUNNING:
            continue
        if getattr(instance, "deleted_at", None) is not None:
            continue
        instances_by_model.setdefault(instance.model_id, []).append(instance)

    tokens_by_cluster = api_tokens_by_cluster_id or {}
    registries_by_cluster = cluster_registry_by_id or {}
    entries: List[Dict[str, Any]] = []
    for model in sorted(models, key=lambda m: m.id):
        if model.deleted_at is not None or not is_decision_model(model):
            continue
        registry = registries_by_cluster.get(model.cluster_id)
        if registry is not None:
            entries.append(
                _remote_cluster_entry(
                    model, registry, tokens_by_cluster.get(model.cluster_id)
                )
            )
            continue
        running = servable_instances(model, instances_by_model.get(model.id, []))
        candidates = sorted(
            running,
            key=lambda inst: inst.id if inst.id is not None else 0,
        )
        if not candidates:
            continue
        try:
            entry = decision_model_entry(
                model,
                candidates,
                workers_by_id,
                api_tokens=(api_tokens_by_cluster_id or {}).get(model.cluster_id),
            )
        except Exception as e:
            logger.warning(
                "decision-service catalogue entry for model %s (id %s) "
                "could not be built; skipping it: %s",
                model.name,
                model.id,
                e,
            )
            continue
        if entry is not None:
            entries.append(entry)
    return entries


def decision_model_referencing_route_ids(
    policies: List[Any], model_id: int
) -> "set[int]":
    """Route ids whose stored decision-service policy pins ``model_id`` —
    the local-target twin of ``decision_referencing_route_ids``: the routes
    a model event (instances up/down, category moved) has to re-reconcile."""
    return {
        policy.route_id
        for policy in policies or []
        if (policy.config or {}).get("modelId") == model_id
    }


def decision_provider_entries(providers: List[ModelProvider]) -> List[Dict[str, Any]]:
    """The full catalogue: one entry per decision-service ModelProvider,
    id-sorted for a byte-stable CR.

    One malformed provider must not block the rest: the catalogue spans
    every organization, so a bad entry is skipped with a warning and the
    valid endpoints and credentials still sync.

    There is deliberately NO synthetic hosted-default entry: every entry
    names a ModelProvider, whose endpoint is that provider's custom base
    url or the hosted default — one entry per configured provider, nothing
    invented.
    """
    entries: List[Dict[str, Any]] = []
    for provider in sorted(providers, key=lambda p: p.id):
        if not is_decision_config(provider.config):
            continue
        try:
            entry = decision_provider_entry(provider)
        except Exception as e:
            logger.warning(
                "decision-service catalogue entry for provider %s (id %s) "
                "could not be built; skipping it: %s",
                provider.name,
                provider.id,
                e,
            )
            continue
        if entry is not None:
            entries.append(entry)
    return entries


def decision_module_available(cfg: Optional[Config]) -> bool:
    """Whether the shipped plugins manifest can deploy the module. The
    module ships from gpustack-higress-plugins 0.5.1 (wasm 0.2.1); older
    installs keep the catalogue sync silent rather than failing every
    provider reconcile."""
    from gpustack.gateway.plugins import plugin_spec_overrides

    try:
        plugin_spec_overrides(DECISION_SERVICE_CR_NAME, cfg=cfg)
    except ValueError:
        return False
    return True


def _catalogue_sort_key(entry: Dict[str, Any]) -> Tuple[int, int, str]:
    """Order entries the way a full render does — provider entries first,
    model entries second, each by numeric id — so scoped writes and the
    route plugin's recreate base (the one remaining full render) converge
    on the same list instead of fighting over its order."""
    entry_id = str(entry.get("id", ""))
    for bucket, prefix in enumerate(("provider-", "gpustack-model-")):
        if entry_id.startswith(prefix):
            suffix = entry_id[len(prefix) :]
            return (bucket, int(suffix) if suffix.isdigit() else 0, entry_id)
    return (2, 0, entry_id)


def merge_decision_catalogue_entry(
    current: WasmPluginSpec,
    owned_id: str,
    entry: Optional[Dict[str, Any]],
) -> Tuple[WasmPluginSpec, bool]:
    """Replace ``owned_id``'s catalogue entry with ``entry`` (``None``
    removes it), keeping every other entry, the static half
    (url/sha256/phase/priority) and the matchRules untouched — the decision
    twin of ``compare_and_append_default_proxy_config``.

    Unlike the ai-proxy merge there is deliberately NO
    rules-referenced garbage collection: the CR's matchRules belong to the
    route plugin and a catalogue entry with no route referencing it yet is
    the normal, catalogue-first state. An owner removes its entry itself.

    Returns the merged spec and whether the providers list actually
    changed — the caller's route re-notification gate.

    There is deliberately no ``activeProviderId`` in a merged
    defaultConfig: an id that names no catalogue entry makes the plugin's
    config parse fail outright, and the routes select their provider
    through the matchRule's activeProviderId instead.
    """
    if current.defaultConfig is None:
        current.defaultConfig = {}
    providers = list(current.defaultConfig.get("providers") or [])
    merged = [e for e in providers if e.get("id") != owned_id]
    if entry is not None:
        merged.append(entry)
    merged.sort(key=_catalogue_sort_key)
    current.defaultConfig["providers"] = merged
    return current, merged != providers


async def _ensure_decision_entry(
    cfg: Optional[Config],
    extensions_api: Any,
    owned_id: str,
    entry: Optional[Dict[str, Any]],
) -> bool:
    """Merge one owned entry into the live CR, reporting whether it
    changed. An absent CR stays absent: the scoped syncs never create it
    (a spec without the static half is not deployable — the route plugin's
    create base owns creation, rendering the full catalogue)."""
    from gpustack.gateway import utils as gateway_utils

    changed = False

    def _diff(current_spec: Optional[WasmPluginSpec]) -> Optional[WasmPluginSpec]:
        nonlocal changed
        if current_spec is None:
            return None
        # May run again to look a write up, which then finds nothing to change.
        _, moved = merge_decision_catalogue_entry(current_spec, owned_id, entry)
        changed = changed or moved
        return current_spec

    # Positional binding: ensure_wasm_plugin invokes spec_diff(current_spec)
    # positionally, and a keyword-bound first argument collides with it.
    await gateway_utils.ensure_wasm_plugin(
        api=extensions_api,
        name=DECISION_SERVICE_CR_NAME,
        namespace=cfg.gateway_namespace,
        spec_diff=_diff,
    )
    return changed


async def render_decision_model_entry(
    session: AsyncSession,
    model_id: int,
) -> Optional[Dict[str, Any]]:
    """The DB half of the model entry sync: render ``gpustack-model-{id}``
    from the model's own rows.

    A deployment in a remote cluster renders one cluster — the cluster
    gateway entrypoint, exactly where inference traffic for that
    deployment is routed: its workers are reachable only through it, so a
    per-instance registry would name an unreachable private address while
    ordinary inference keeps working. The gateway routes on its side and
    the cluster's registration token authenticates at the entrypoint.

    Locally, every servable RUNNING instance contributes its registry to
    the ``clusters`` list. A model that is gone, soft-deleted, no longer a
    decision deployment, or with no renderable target renders to ``None``
    — removal — absent rather than present with dead clusters, the rule
    the full render applies too. Whether the row was a decision model
    does not have to be known up front: removing an id the catalogue never
    held is a no-op, which is what keeps an id-only DELETE at one entry
    instead of a whole-catalogue rebuild over the surviving rows."""
    model = await Model.one_by_id(session, model_id)
    if model is None or model.deleted_at is not None or not is_decision_model(model):
        return None
    # One Cluster read carries both halves of the context: the gateway
    # entrypoint (remote) and the registration token (either side).
    tokens, registries = await decision_cluster_context(session, {model.cluster_id})
    cluster_registry = registries.get(model.cluster_id)
    if cluster_registry is not None:
        return _remote_cluster_entry(
            model, cluster_registry, tokens.get(model.cluster_id)
        )
    instances = await ModelInstance.all_by_fields(
        session,
        fields={"model_id": model.id, "deleted_at": None},
    )
    workers_by_id = await instance_workers_by_id(session, instances)
    rendered = decision_model_entries([model], instances, workers_by_id, tokens)
    return rendered[0] if rendered else None


async def render_all_decision_model_entries(
    session: AsyncSession,
) -> List[Dict[str, Any]]:
    """Render every decision model's catalogue entry — the recreate base's
    full render. Bounded queries (one batch per data source, however many
    decision models exist), each entry rendered through the same helpers
    the single-model render uses so the batch and the scoped syncs cannot
    drift."""
    models = await Model.all_by_field(session, "deleted_at", None)
    decision_models = [m for m in models if is_decision_model(m)]
    if not decision_models:
        return []
    cluster_ids = {m.cluster_id for m in decision_models}
    tokens, registries = await decision_cluster_context(session, cluster_ids)
    # Remote deployments render their gateway entry without instance rows
    # (their workers are not in this database), so only the local ones
    # contribute to the instance fetch.
    local_model_ids = [m.id for m in decision_models if m.cluster_id not in registries]
    instances = []
    if local_model_ids:
        instances = await ModelInstance.all_by_fields(
            session,
            fields={"deleted_at": None},
            extra_conditions=[ModelInstance.model_id.in_(local_model_ids)],
        )
    workers_by_id = await instance_workers_by_id(session, instances)
    return decision_model_entries(models, instances, workers_by_id, tokens, registries)


async def ensure_decision_model_entry(
    cfg: Optional[Config],
    extensions_api: Any,
    model_id: int,
    entry: Optional[Dict[str, Any]],
) -> bool:
    """The CR half of the model entry sync: merge the rendered entry under
    ``gpustack-model-{id}`` and report whether it changed."""
    from gpustack.gateway import utils as gateway_utils

    if not decision_module_available(cfg):
        return False
    return await _ensure_decision_entry(
        cfg,
        extensions_api,
        gateway_utils.model_ai_proxy_provider_id(model_id),
        entry,
    )


async def sync_decision_model_entry(
    cfg: Optional[Config],
    session: AsyncSession,
    extensions_api: Any,
    model_id: int,
) -> bool:
    """Render and merge ONE model's catalogue entry in one call — the
    composition of :func:`render_decision_model_entry` and
    :func:`ensure_decision_model_entry`. The Model controller calls the
    halves separately so the route re-notification can run between them."""
    entry = await render_decision_model_entry(session, model_id)
    return await ensure_decision_model_entry(cfg, extensions_api, model_id, entry)


async def sync_decision_provider_entry(
    cfg: Optional[Config],
    session: AsyncSession,
    extensions_api: Any,
    provider_id: int,
) -> bool:
    """Reconcile ONE ``gpustack-lb-typesafe`` ModelProvider's catalogue
    entry under ``provider-{id}`` — the provider-events twin of
    :func:`sync_decision_model_entry`. A provider that is gone,
    soft-deleted, moved off the decision types, or without a renderable
    registry merges to removal."""
    from gpustack.gateway import utils as gateway_utils

    if not decision_module_available(cfg):
        return False
    entry = None
    provider = await ModelProvider.one_by_id(session, provider_id)
    if provider is not None and provider.deleted_at is None:
        if is_decision_config(provider.config):
            # None for a decision provider whose registry cannot resolve:
            # the entry could not be reached, so the catalogue must not
            # hold it.
            entry = decision_provider_entry(provider)
    return await _ensure_decision_entry(
        cfg,
        extensions_api,
        gateway_utils.provider_registry_name(provider_id),
        entry,
    )
