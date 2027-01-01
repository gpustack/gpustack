import asyncio
import ipaddress
import re
import logging
import copy
import math
import random
from contextlib import asynccontextmanager, contextmanager
from urllib.parse import urlparse
from weakref import WeakValueDictionary
from dataclasses import dataclass, field as dataclass_field
from functools import partial
from typing import (
    List,
    Iterable,
    Optional,
    Tuple,
    Union,
    Dict,
    Any,
    Literal,
    Callable,
    Awaitable,
    Set,
    AsyncIterator,
    Mapping,
)
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_fixed,
    wait_random_exponential,
)
from fastapi import HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlmodel import col, select
from starlette.datastructures import Headers
from gpustack.config.config import Config, get_global_config
from gpustack.gateway.plugins import plugin_entry
from gpustack.gateway.labels_annotations import managed_labels, match_labels
from gpustack.gateway import ai_proxy_types
from gpustack.gateway.client.networking_higress_io_v1_api import (
    NetworkingHigressIoV1Api,
    McpBridge,
    McpBridgeRegistry,
    McpBridgeSpec,
    McpBridgeProxy,
)
from gpustack.gateway.client.extensions_higress_io_v1_api import (
    WasmPlugin,
    WasmPluginSpec,
    ExtensionsHigressIoV1Api,
    WasmPluginMatchRule,
)
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    ENVOY_RATELIMITED_HEADER,
    RETRY_ELSEWHERE_HEADER,
    NetworkingIstioIoV1Alpha3Api,
    EnvoyFilter,
    get_ingress_fallback_envoyfilter,
    get_internal_headers_envoyfilter,
)
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    ModelInstance,
    ModelInstancePublic,
    RequestPriorityModeEnum,
    RoleNameEnum,
    RoleSpec,
    get_backend,
    get_engine_version,
    get_backend_family,
    is_image_or_video_model,
    is_omni_model,
    role_effective_model,
)
from gpustack.utils.command import (
    flatten_to_argv,
    safe_split,
    sglang_low_priority_values_first,
    BackendSeed,
    engine_version_schedules_by_priority,
    _iter_param_pairs,
    SGLANG_LOW_PRIORITY_VALUES_FIRST_FLAGS,
    SGLANG_PRIORITY_SCHEDULING_FLAGS,
    sglang_priority_scheduling_state,
    VLLM_SCHEDULING_POLICY_FLAGS,
    vllm_priority_scheduling_state,
)
from gpustack.validation.pd.effective import resolve_parameters
from gpustack.utils.model_instance_workers import (
    ModelInstanceEndpoint,
    get_model_instance_workloads,
    maintenance_inference_path_unavailable,
    model_instance_assigned_worker_ids,
    model_instance_endpoints,
    parse_model_instance_target,
    resolve_model_instance_endpoint,
)
from gpustack.schemas.model_provider import (
    ModelProvider,
    ModelProviderTypeEnum,
)
from gpustack.schemas.model_routes import ModelRoute
from gpustack.server.bus import EventType
from gpustack.server.db import async_session
from gpustack.server.services import WorkerService
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.workers import Worker
from gpustack.schemas.clusters import Cluster
from gpustack.utils.network import (
    PROXY_URL_SCHEMES,
    is_ipaddress,
    parse_provider_url,
)
from gpustack.utils.url_security import (
    URLSecurityError,
    validate_host_address,
    validate_port,
)
from kubernetes_asyncio import client as k8s_client
from kubernetes_asyncio.client import ApiException, V1IngressTLS
from gpustack import envs
from gpustack.envs import GATEWAY_MIRROR_INGRESS_NAME
from gpustack.api import auth as api_auth, tenant as api_tenant
from gpustack.api.exceptions import ForbiddenException, NotFoundException
from gpustack.schemas.principals import PrincipalType
from gpustack.websocket_proxy.message import ServerInfo, RegisteredClientInfo
from gpustack.websocket_proxy.proxy_server import ProxyTarget

logger = logging.getLogger(__name__)

default_mcp_bridge_name = "default"
gpustack_ai_proxy_name = "gpustack-ai-proxy"
gpustack_model_mapper_name = "gpustack-model-mapper"
gpustack_generic_proxy_router_name = "gpustack-model-router"
# Kinds of the shared gateway objects, used as the identity of their lock.
# Writers of one object must name it with the same constant, or they take
# different locks and the object is read-modify-written concurrently again.
MCP_BRIDGE_KIND = "McpBridge"
WASM_PLUGIN_KIND = "WasmPlugin"
model_ingress_prefix = "ai-route-model-"
model_route_ingress_prefix = "ai-route-route-"
# Prefix of the EnvoyFilter an LB route carries, ahead of its ingress name.
lb_envoy_filter_prefix = "gpustack-lb-"
provider_id_prefix = "provider-"
model_id_prefix = "model-"
# AI proxy provider id prefix for self-hosted deployments. One provider per
# Model (deployment), shared by every ModelRoute pointing at it. Supersedes the
# per-route ``ai-route-route-<route_id>`` ids, which the startup cleanup pass
# retires wholesale.
model_ai_proxy_provider_prefix = "gpustack-model-"
# Legacy per-route provider ids happen to reuse the route ingress prefix — alias
# it so call sites read as provider ids rather than as ingress names.
legacy_model_route_provider_prefix = model_route_ingress_prefix
# Provider ids the reconciler may garbage collect once no match rule references
# them: the per-deployment ids it owns, plus the legacy per-route ids those
# supersede.
_collectable_provider_prefixes = (
    model_ai_proxy_provider_prefix,
    legacy_model_route_provider_prefix,
)

router_header_key = "X-GPUStack-Model-Instance"
gpustack_original_path_header = "x-gpustack-original-path"
gpustack_fallback_path_header = "x-gpustack-fallback-path"

# Type alias for destination tuples
# Each tuple contains (weight: int, model_name: str, registry: McpBridgeRegistry)
DestinationTupleList = List[Tuple[int, str, McpBridgeRegistry]]


def is_lb_match_rule(rule) -> bool:
    """Whether a matchRule's config carries the LB plugin's shape
    (``candidates``). This is the LEGACY ownership signal: rules written
    through the route-plugin rule collector carry an explicit owner
    stamp (``x-gpustack-owner``) and are recycled by that, and only
    rules without the stamp — written before the collector existed, or
    by hand — fall back to this shape inference. It must stay in step
    with the gpustack-lb plugin's config contract: the fallback rule of
    the mapper sync (``modelMapping``-keyed) lists the main ingress just
    like an LB rule does, so an ingress-based predicate can never tell
    the two apart."""
    config = getattr(rule, "config", None)
    return isinstance(config, dict) and "candidates" in config


@dataclass
class ModelAIProxyGroup:
    """AI proxy grouping for one deployment (Model).

    The upstream services of a deployment are its model instances' registries,
    or the remote cluster gateway registry when the deployment lives in
    another cluster. They all accept the same credential — the registration
    token of the deployment's cluster — so one provider per Model is both
    necessary and sufficient, and it is shared by every route pointing at
    that Model. Model names the deployment serves (LoRA aliases, overrides)
    are not services: they are expressed on the mapper/lb CR, and they enter
    the group only as the identity keys of the entry's ``modelMapping``.

    The match rule is service-only: a deployment's service names are globally
    unique (``model-<id>-<inst>.<type>``), so one rule per Model selects its
    provider on every path that can reach it — the main ingress, the fallback
    ingress, and the LB plugin's request-time cluster selection alike (Envoy
    resolves ``cluster_name`` lazily from the LB-written header, which is what
    makes service matching work on cluster_header routes). Whether a target is
    a fallback therefore adds nothing to the rule set.
    """

    model_id: int
    api_tokens: List[str] = dataclass_field(default_factory=list)
    service_names: Set[str] = dataclass_field(default_factory=set)
    # The names this deployment serves, and the base name every other name
    # falls back to: the entry's ``modelMapping``, which makes the name a
    # function of the deployment a request was actually delivered to. See
    # :func:`ai_proxy_deployment_model_mapping`.
    base_model_name: Optional[str] = None
    served_names: Set[str] = dataclass_field(default_factory=set)
    # Declared on the deployment (``Model.native_anthropic_api``). One answer
    # per Model is not a simplification but a constraint: the provider entry is
    # per Model, while the image -- and so the API surfaces actually served --
    # is settled per instance, so a deployment spread over mismatched images
    # has to answer once for all of them.
    native_anthropic_api: bool = False
    # The inference engine behind the deployment as ai-proxy names it
    # (``vllm`` / ``sglang``), or None when the deployment does not run
    # exactly one engine the plugin knows. Resolved by
    # ``model_ai_proxy_engine``.
    engine: Optional[str] = None
    # The engine family ai-proxy should deliver the caller's request priority
    # to, or None for a deployment it cannot be scheduled by. See
    # :func:`request_priority_target`.
    request_priority_target: Optional[str] = None

    def provider_id(self) -> str:
        return model_ai_proxy_provider_id(self.model_id)


# Built-in backends ai-proxy's ``engine`` setting names. Only the engines the
# plugin accepts are listed: any other value is reported by the plugin and
# treated as unset, so rendering one would buy a log line and nothing else.
_ai_proxy_engines: Dict[str, str] = {
    BackendEnum.VLLM.value.lower(): "vllm",
    BackendEnum.SGLANG.value.lower(): "sglang",
}
# Roles that front the engine rather than run one: a router or KV conductor
# carries its own backend, which says nothing about the engine it fronts.
_ai_proxy_engine_fronting_roles = frozenset(
    {RoleNameEnum.ROUTER.value, RoleNameEnum.KV_CONDUCTOR.value}
)


def model_ai_proxy_engine(
    model: Model,
    backend_families: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """The ai-proxy ``engine`` of a deployment.

    Read from the backend each member *effectively* runs: the deployment's
    own backend for a role-less deployment, and ``get_backend(model, role)``
    per non-fronting role otherwise -- a role that names no backend inherits
    the deployment's, and an unset one is the vLLM default the scheduler
    places it with. An independent backend answers by the family it declares
    (``backend_family``), the same resolution the request-priority
    translation reads, so one that declares itself vLLM or SGLang is
    translated for like the built-in engine; one whose family cannot be
    named is no engine the plugin knows. The provider entry is per Model, so
    the answer has to hold for every instance of it: members that end up on
    different engines render nothing, as does anything the plugin does not
    know. The plugin then applies nothing that needs the engine, where a
    guessed value would normalise payloads to a dialect the engine does not
    speak.

    Fronting roles (router, KV conductor) are skipped: they carry a backend
    of their own that says nothing about the engine they front.
    """
    families = set()
    for role in model.roles or []:
        if role.name not in _ai_proxy_engine_fronting_roles:
            families.add(_known_backend_family(model, backend_families, role))
    if not families:
        families.add(_known_backend_family(model, backend_families))
    engines = {
        _ai_proxy_engines.get(family.strip().lower()) if family else None
        for family in families
    }
    if len(engines) != 1:
        return None
    (engine,) = engines
    return engine


# What ai-proxy writes for a ``requestPriorityTarget``. The names are the
# engine families', but what they decide is the direction the engine reads a
# priority in: ``vllm`` is the form for one that schedules the lower value
# first -- the priority negated, and a header only vLLM reads -- and
# ``sglang`` for one that schedules the higher value first. vLLM is always the
# former and SGLang by default the latter. An SGLang started with its
# direction inverted reads the former, so it is given that target; the header
# it carries is one SGLang does not read.
_LOW_VALUE_FIRST_TARGET = "vllm"
_HIGH_VALUE_FIRST_TARGET = "sglang"


@dataclass(frozen=True)
class _PriorityEngine:
    """What the gateway needs to know about one engine family's priority."""

    # What the deployment's own parameters say about priority scheduling in
    # the family: ``None`` where nothing does, and GPUStack then starts the
    # engine with it on; ``False`` only where the deployment chose otherwise.
    state: Callable[..., Optional[bool]]
    # The parameter that turns it on.
    parameter: str
    # What the engine does to a request's priority without that parameter.
    without: str
    # The direction that is the family's own.
    own_mode: RequestPriorityModeEnum
    # The direction no parameter starts the family on, so none can be asked
    # for it.
    unreadable_mode: Optional[RequestPriorityModeEnum]
    # The parameter that inverts the direction, where the family has one.
    inverted_by: Optional[str]


_PRIORITY_ENGINES = {
    "vllm": _PriorityEngine(
        state=vllm_priority_scheduling_state,
        parameter="--scheduling-policy priority",
        without="rejects a request that carries a non-zero priority",
        own_mode=RequestPriorityModeEnum.DECREASE,
        unreadable_mode=RequestPriorityModeEnum.INCREASE,
        inverted_by=None,
    ),
    "sglang": _PriorityEngine(
        state=sglang_priority_scheduling_state,
        parameter="--enable-priority-scheduling",
        without="drops the priority of a request",
        own_mode=RequestPriorityModeEnum.INCREASE,
        unreadable_mode=None,
        inverted_by="--schedule-low-priority-values-first",
    ),
}


@dataclass(frozen=True)
class _Engine:
    """One engine that finally schedules a deployment's requests.

    ``where`` is the role's name, or the empty string for the deployment's
    own engine. ``family`` is the family the gateway can translate a
    priority into -- ``vllm`` or ``sglang``, ``None`` for any other engine.
    ``spec`` is the model whose parameters the engine is started with, the
    role's own overrides where it has any. ``parameters`` is what the engine
    is started with: the backend version's defaults, then the deployment's
    own, so the last mention of a flag wins as it does for the engine.
    ``version`` is the engine release where the backend names one, ``None``
    for an independent backend's own key. ``argv`` is the command the worker
    seeds the engine with, the deployment's run command or else its backend
    version's.
    """

    where: str
    family: Optional[str]
    spec: Model
    parameters: List[str]
    version: Optional[str]
    argv: Optional[List[str]]


def _scheduling_engines(
    model: Model,
    backend_families: Optional[Mapping[str, str]] = None,
    backend_seeds: Optional[Mapping[Tuple[str, Optional[str]], BackendSeed]] = None,
) -> List[_Engine]:
    """The engines that finally schedule ``model``'s requests.

    A disaggregated deployment is entered through its router, which only
    forwards, so there the prefill and decode roles decide; an ordinary
    deployment has no engine roles and its own backend decides.

    ``backend_seeds`` maps ``(backend name, version)`` to what that version
    seeds the engine with, where the caller could load them. The run command
    seeds either shape of deployment: the worker starts the engine with it
    where the deployment has no command of its own. The default parameters
    are the PD plan's to apply -- it resolves them into each role's own
    words, the plan's defaults before the role's -- where a plain deployment
    starts on its own parameters and run command alone. Parameters are
    flattened as ``_flatten_backend_param`` flattens them, so a whole
    pasted line reads as the token stream the engine gets. Absent, only the
    deployment's own words are read.
    """
    roles = [
        role
        for role in model.roles or []
        if role.name not in (RoleNameEnum.ROUTER.value, RoleNameEnum.KV_CONDUCTOR.value)
    ]
    engines = []
    for role in roles or [None]:
        spec = role_effective_model(model, role.name) if role is not None else model
        known = _known_backend_family(model, backend_families, role)
        family = known.lower() if known else None
        if family not in _PRIORITY_ENGINES:
            # No form the gateway could translate a priority into.
            family = None
        if family == "vllm" and is_omni_model(spec, known):
            # Not known to take a priority.
            family = None
        if family == "sglang" and is_image_or_video_model(spec):
            # A diffusion deployment is started on another command path, one
            # that takes no scheduling flag; it drops the priority.
            family = None
        backend = get_backend(model, role)
        seed = (backend_seeds or {}).get((backend, spec.backend_version))
        command = spec.run_command or (seed.run_command if seed else None)
        if role is not None:
            # The PD plan resolves the backend version's defaults into the
            # role's own words the way :func:`resolve_parameters` composes
            # the launch plan the worker starts the role from: a default whose
            # flag the role re-states or suppresses is dropped, not stacked,
            # so a role that clears ``--schedule-low-priority-values-first``
            # (or the scheduling policy) reaches the engine with the option
            # gone -- higher-first -- rather than under the default the naive
            # concatenation would have left in front of it. A plain
            # deployment applies no version defaults and is read on its own
            # parameters alone.
            parameters, _ = resolve_parameters(
                role,
                model,
                defaults=list(seed.parameters) if seed else [],
                default_source="backend_default",
                required={},
            )
        else:
            parameters = flatten_to_argv(spec.backend_parameters)
        # The container entrypoint the worker prepends to the arguments
        # (``_get_configured_entrypoint``): a scheduling flag written there,
        # or on the plan's frozen role entrypoint, reaches the engine before
        # the run command and is read in that order.
        entrypoints = getattr(model, "_frozen_pd_entrypoints", None) or {}
        if role is not None and role.name in entrypoints:
            entry = entrypoints.get(role.name) or []
        else:
            entry = list(seed.entrypoint) if seed else []
        argv = [*entry, *(safe_split(command) if command else [])] or None
        engines.append(
            _Engine(
                where=role.name if role is not None else "",
                family=family,
                spec=spec,
                parameters=parameters,
                version=get_engine_version(model, role),
                argv=argv,
            )
        )
    return engines


def _sglang_engines(engines: List[_Engine], inverted: bool) -> List[_Engine]:
    """The SGLang engines started with their direction inverted, or without.

    Only SGLang has a parameter that inverts its direction; every other
    family reads a priority the one way, whatever it was started with.
    """
    return [
        engine
        for engine in engines
        if engine.family == "sglang"
        and sglang_low_priority_values_first(
            engine.parameters, engine.argv, tokenized=True
        )
        is inverted
    ]


def _priority_family(engines: List[_Engine]) -> Optional[str]:
    """The one family every engine belongs to, or ``None``.

    An engine that does not take a priority may reject a request carrying one,
    so a mixed group gets no translation at all rather than a value that is
    right for some of its members.
    """
    families = {engine.family for engine in engines}
    if len(families) == 1 and None not in families:
        return families.pop()
    return None


# The template variables a deployment can reference that always render to a
# structural scalar -- a path, an integer, an address -- and so can never stand
# for a scheduling flag however they are written out. Every other placeholder
# (an environment value like ``{{extra_flags}}``, an option name, an unset
# name) can expand to arbitrary text, so it is treated as flag-capable.
_SCALAR_TEMPLATE_VARIABLES = frozenset(
    {"model_path", "port", "worker_ip", "gpu_count", "gpu_ids"}
)


def _placeholder_is_flag_capable(word: str) -> bool:
    """Whether a token holds a placeholder that could render to a flag.

    A token whose every placeholder is a known scalar variable -- an address,
    a path, a count -- cannot introduce a scheduling flag; anything else might,
    because the engine's boolean flags take no value, so a placeholder written
    after one is really a bare token that can stand for flags of its own.
    """
    for name in re.findall(r"{{\s*([^{}]+?)\s*}}", word or ""):
        if name.split(".", 1)[0] not in _SCALAR_TEMPLATE_VARIABLES:
            return True
    return False


def _argv_templated(argv: Optional[List[str]]) -> bool:
    """Whether the words could change the scheduling policy once rendered.

    The worker renders the run command and the backend parameters alike
    before the engine sees them. A placeholder is held against the deployment
    wherever it can name a policy: as an option name, as a scheduling flag's
    value, or as any flag-capable token -- including one that follows a
    boolean flag (``--enable-prefix-caching {{flags}}``), which takes no value
    so the placeholder is really bare. A scalar variable's placeholder
    (``--host {{worker_ip}}``) names nothing about scheduling and is not held.
    """
    flags = (
        set(VLLM_SCHEDULING_POLICY_FLAGS)
        | set(SGLANG_PRIORITY_SCHEDULING_FLAGS)
        | set(SGLANG_LOW_PRIORITY_VALUES_FIRST_FLAGS)
    )
    words = argv or []
    for key, value in _iter_param_pairs(words, tokenized=True):
        if key in flags and value and _placeholder_is_flag_capable(value):
            return True
    return any(_placeholder_is_flag_capable(word) for word in words)


def _unknown_policy(engine: _Engine) -> bool:
    """Whether a placeholder stands where the policy would be read.

    The worker renders backend parameters and the run command alike before
    the engine sees them, and a ``{{policy}}`` may stand for a policy that
    turns priority scheduling off. Where nothing else names the policy, the
    engine's is not known.
    """
    return _argv_templated(engine.argv) or _argv_templated(engine.parameters)


def _policy_overridable(engine: _Engine) -> bool:
    """Whether a placeholder could still change a policy that read as set.

    The engine resolves the last mention of its flag, and the worker assembles
    the run command first and the deployment's own parameters after it, so the
    last concrete scheduling flag in that combined stream is the policy read. A
    flag-capable placeholder that comes after it -- a bare token, an option
    name, or the operand of a boolean flag that took none -- can render to a
    later flag that wins; one before the concrete flag cannot. A scalar
    variable's placeholder is never such a threat.
    """
    flags = (
        set(VLLM_SCHEDULING_POLICY_FLAGS)
        | set(SGLANG_PRIORITY_SCHEDULING_FLAGS)
        | set(SGLANG_LOW_PRIORITY_VALUES_FIRST_FLAGS)
    )
    stream = [*(engine.argv or []), *(engine.parameters or [])]
    last = -1
    for index, word in enumerate(stream):
        name = word.lstrip("-").partition("=")[0]
        if name in flags and "{{" not in word:
            last = index
    if last < 0:
        # Nothing concrete to override: the policy is unknown, not this
        # question's to answer. ``_state`` is only True here because the
        # last scheduling value was readable, so this is the ``None``
        # branch's concern elsewhere.
        return False
    return any(_placeholder_is_flag_capable(word) for word in stream[last + 1 :])


def _engine_where(where: str) -> str:
    """The start of a sentence naming an engine: a role's, or the deployment's."""
    return f"Role {where} is" if where else "The deployment is"


def _priority_mode(model: Model) -> RequestPriorityModeEnum:
    """The deployment's mode, ``OFF`` for anything that is not one.

    The column is NOT NULL, so this is not a stored spelling: a spec
    assembled in memory for validation, from a patch and whatever stands in
    for the stored row, may carry no mode at all.
    """
    try:
        return RequestPriorityModeEnum(getattr(model, "request_priority_mode", None))
    except ValueError:
        return RequestPriorityModeEnum.OFF


def _state(engine: _Engine) -> Optional[bool]:
    """What the engine is started with, as far as its command says.

    ``True`` where the deployment turned priority scheduling on, ``False``
    where it named the parameter another way, ``None`` where it said
    nothing and GPUStack's own flag is what would turn it on.
    """
    kind = _PRIORITY_ENGINES[engine.family]
    return kind.state(engine.parameters, engine.argv, tokenized=True)


def _turned_on_everywhere(engines: List[_Engine], family: str) -> bool:
    """Whether priority scheduling is on, on every engine of ``family``.

    Read off the command the engine is started with: on where it turns it
    on, off only where it names the parameter and sets it another way, and
    on again where it says nothing -- GPUStack starts the engine with it on,
    from the same ``request_priority_mode``; see
    ``extend_*_priority_scheduling_arguments``.
    """
    return all(
        # On where the deployment turned it on itself AND nothing after that
        # can take it back off; on where it said nothing only if GPUStack
        # adds the flag, which it does not for a command still to be
        # rendered, nor for an engine version from before the flag. An
        # independent backend is started through the family's launcher and
        # gets the flag as a built-in one does.
        #
        # The ``is True`` branch needs the same placeholder guard as the
        # ``is None`` one: ``_state`` reads the last flag it can see, and a
        # trailing bare placeholder -- ``--scheduling-policy priority
        # {{flags}}`` -- can expand to a later flag of its own that argparse
        # then wins with. A turned-on read that such a word follows is not
        # known turned on.
        (_state(engine) is True and not _policy_overridable(engine))
        or (
            _state(engine) is None
            and not _unknown_policy(engine)
            and engine_version_schedules_by_priority(family, engine.version)
        )
        for engine in engines
        if engine.family == family
    )


def _engines_before_the_flag(engines: List[_Engine], family: str) -> List[_Engine]:
    """The engines known to predate their flag, among those GPUStack starts.

    One the deployment left for GPUStack to start on priority scheduling,
    whatever the mode: the worker adds no flag to such a version, so no
    priority can be carried into it. A deployment that passed the flag
    itself is read as it stands, as the engine is started with it.
    """
    return [
        engine
        for engine in engines
        if engine.family == family
        and _state(engine) is None
        and not engine_version_schedules_by_priority(family, engine.version)
    ]


def _direction_readable(
    engines: List[_Engine],
    family: str,
    mode: RequestPriorityModeEnum,
) -> bool:
    """Whether the engines, as started, read a priority the way ``mode`` says.

    Every engine has to: handed one direction, an engine reading the other
    would put the least urgent caller first. For SGLang the direction is
    whichever way it was started; a family with no parameter to invert it
    reads its own way only.
    """
    kind = _PRIORITY_ENGINES[family]
    if mode == kind.unreadable_mode:
        return False
    if family != "sglang":
        return True
    low_value_first = _sglang_engines(engines, inverted=True)
    high_value_first = _sglang_engines(engines, inverted=False)
    if mode == RequestPriorityModeEnum.DECREASE:
        return bool(low_value_first) and not high_value_first
    if mode == RequestPriorityModeEnum.AUTO:
        # AUTO follows whichever way every engine was started, inverted
        # included; only a mix of the two is not one direction.
        return bool(low_value_first) != bool(high_value_first)
    return bool(high_value_first) and not low_value_first


def request_priority_target(
    model: Model,
    backend_families: Optional[Mapping[str, str]] = None,
    backend_seeds: Optional[Mapping[Tuple[str, Optional[str]], BackendSeed]] = None,
) -> Optional[str]:
    """The ``requestPriorityTarget`` of a deployment, or ``None`` for none.

    Read off ``Model.request_priority_mode``. ``OFF`` has the gateway leave a
    request's priority alone, so no engine is named and a priority a client
    put in the request reaches the engine as sent. ``AUTO`` names a target
    where priority scheduling is on every engine that finally schedules the
    request -- which, with the mode on, GPUStack itself sees to, unless the
    deployment set the engine's policy another way -- and follows whichever
    direction those engines read a priority in. ``INCREASE`` and ``DECREASE``
    state the direction instead of looking for it, and name a target whatever
    the parameters say -- that is what they are for.

    A target is named only where every engine belongs to one the gateway can
    translate for and reads a priority the way the mode says; see
    :func:`request_priority_problems` for what cannot be saved that way. It
    is then the direction that decides which, not the family: see the two
    targets above.
    """
    mode = _priority_mode(model)
    if mode == RequestPriorityModeEnum.OFF:
        return None
    engines = _scheduling_engines(model, backend_families, backend_seeds)
    family = _priority_family(engines)
    if family is None or not _direction_readable(engines, family, mode):
        # Cannot be saved this way; see request_priority_problems.
        return None
    if _engines_before_the_flag(engines, family):
        # The worker starts no such engine on priority scheduling, whatever
        # the mode says; see request_priority_problems.
        return None
    if mode == RequestPriorityModeEnum.AUTO and (
        not _turned_on_everywhere(engines, family)
        # SGLang's direction is read off the command too, and a placeholder
        # may stand for the parameter that inverts it; vLLM reads one way
        # whatever the command says.
        or any(
            _unknown_policy(engine) for engine in engines if engine.family == "sglang"
        )
    ):
        return None
    if family == _LOW_VALUE_FIRST_TARGET or _sglang_engines(engines, inverted=True):
        return _LOW_VALUE_FIRST_TARGET
    return _HIGH_VALUE_FIRST_TARGET


def request_priority_problems(
    model: Model,
    backend_families: Optional[Mapping[str, str]] = None,
    backend_seeds: Optional[Mapping[Tuple[str, Optional[str]], BackendSeed]] = None,
) -> List[str]:
    """Why ``Model.request_priority_mode`` cannot be used as set, if it cannot.

    Empty when it can. A problem is what no engine parameter put right
    afterwards would make work: an engine the gateway cannot translate for, a
    direction the family has no parameter to be started on, and an SGLang
    started the other way round from the direction the mode names. An engine
    not started with priority scheduling on is the operator's to change
    later, so that is a warning instead; see :func:`request_priority_warnings`.
    """
    mode = _priority_mode(model)
    if mode == RequestPriorityModeEnum.OFF:
        return []
    engines = _scheduling_engines(model, backend_families, backend_seeds)
    family = _priority_family(engines)
    if family is None:
        return [
            f"request_priority_mode \"{mode.value}\" needs every engine of "
            "the deployment to be vLLM or SGLang."
        ]
    before_the_flag = _engines_before_the_flag(engines, family)
    if before_the_flag:
        engine = before_the_flag[0]
        return [
            f"{_engine_where(engine.where)} {family} {engine.version}, from before "
            f"{_PRIORITY_ENGINES[family].parameter}: GPUStack does not start it "
            "with priority scheduling, so a caller's priority would be "
            "refused or dropped. Upgrade the engine, or set request_priority_mode "
            'to "OFF".'
        ]
    kind = _PRIORITY_ENGINES[family]
    if mode == kind.unreadable_mode:
        urgent = "lower" if family == "vllm" else "higher"
        return [
            f"{family} schedules the {urgent} priority value as the more urgent "
            f"one. Use request_priority_mode \"AUTO\" or "
            f"\"{kind.own_mode.value}\"."
        ]
    upright = _sglang_engines(engines, inverted=False)
    inverted = _sglang_engines(engines, inverted=True)
    decrease = RequestPriorityModeEnum.DECREASE.value
    if mode == RequestPriorityModeEnum.DECREASE and upright:
        return [
            f"{_engine_where(upright[0].where)} not started with "
            f"{kind.inverted_by}, so SGLang schedules the higher priority value "
            f"first and a \"{decrease}\" priority would put the least urgent "
            f"caller first. Add the parameter, or use request_priority_mode "
            f"\"AUTO\" or "
            f"\"{kind.own_mode.value}\"."
        ]
    if upright and inverted:
        # One direction for the whole group, whatever the mode: handed a
        # priority read one way by prefill and the other by decode, the least
        # urgent caller goes first on one of them.
        return [
            f"{_engine_where(inverted[0].where)} started with {kind.inverted_by} and "
            f"{_engine_where(upright[0].where)} not, so the engines read a priority "
            "in different directions. Start every SGLang engine of the deployment "
            "the same way."
        ]
    if inverted and mode not in (
        RequestPriorityModeEnum.DECREASE,
        RequestPriorityModeEnum.AUTO,
    ):
        return [
            f"{_engine_where(inverted[0].where)} started with {kind.inverted_by}, "
            "which inverts the direction of a priority: only "
            f'"AUTO" and "{decrease}" read it right. Remove the parameter, '
            f'or set request_priority_mode to "OFF", "AUTO" or "{decrease}".'
        ]
    return []


def request_priority_warnings(
    model: Model,
    backend_families: Optional[Mapping[str, str]] = None,
    backend_seeds: Optional[Mapping[Tuple[str, Optional[str]], BackendSeed]] = None,
) -> List[str]:
    """What leaves a deployment's priority unscheduled, or refused, though it
    can be saved.

    An engine the deployment itself started with priority scheduling off -- a
    vLLM given ``--scheduling-policy fcfs`` -- while the mode is on. GPUStack
    starts an engine on priority scheduling when the deployment says nothing,
    and does not override a policy the deployment sets. Under ``AUTO`` the
    gateway then publishes no priority for the deployment, and a caller's
    class has no effect there. Under a stated direction it still does -- the
    mode is the operator's word that the engine takes one -- and the engine
    does what it does with a priority it was not started for: vLLM refuses
    the request, SGLang drops the priority. This says which, with the way
    out of it.
    """
    mode = _priority_mode(model)
    if mode == RequestPriorityModeEnum.OFF:
        return []
    engines = _scheduling_engines(model, backend_families, backend_seeds)
    family = _priority_family(engines)
    if family is None:
        # request_priority_problems has that to say.
        return []
    kind = _PRIORITY_ENGINES[family]
    warnings = []
    for engine in engines:
        if engine.family != family:
            continue
        if not engine_version_schedules_by_priority(family, engine.version):
            # request_priority_problems has that to say.
            continue
        if _state(engine) is None and _unknown_policy(engine):
            warnings.append(
                f"{_engine_where(engine.where)} started with a run command or backend "
                "parameter that has a template placeholder, which may stand for a "
                + "scheduling policy; "
                f'under request_priority_mode "{mode.value}" the gateway carries no '
                "priority into it unless the deployment's backend parameters "
                f"name {kind.parameter}. Put the parameter there, or set "
                'request_priority_mode to "OFF".'
            )
            continue
        if _state(engine) is not False:
            continue
        if mode == RequestPriorityModeEnum.AUTO:
            consequence = "the gateway publishes no priority for the deployment"
        else:
            consequence = (
                f"the gateway still hands it the caller's priority, and {family} "
                f"{kind.without}"
            )
        warnings.append(
            f"{_engine_where(engine.where)} started with its own scheduling parameters, "
            "which leave priority scheduling off while request_priority_mode is "
            f'"{mode.value}": {consequence}. GPUStack does not override them. '
            f"Remove the parameter so GPUStack starts it with {kind.parameter}, "
            'or set request_priority_mode to "OFF".'
        )
    return warnings


_priority_warnings_logged: Set[Tuple[Any, str]] = set()


def log_request_priority_warnings(
    model: Model,
    backend_families: Optional[Mapping[str, str]] = None,
    backend_seeds: Optional[Mapping[Tuple[str, Optional[str]], BackendSeed]] = None,
) -> None:
    """Log :func:`request_priority_warnings`, once per model and message.

    The gateway configuration is rebuilt from the model on every event that
    touches it, and the same engine would otherwise be reported on each.
    """
    for warning in request_priority_warnings(model, backend_families, backend_seeds):
        key = (model.id, warning)
        if key in _priority_warnings_logged:
            continue
        _priority_warnings_logged.add(key)
        logger.warning("Model %s: %s", model.name, warning)


def _known_backend_family(
    model: Model,
    backend_families: Optional[Mapping[str, str]],
    role: Optional[RoleSpec] = None,
) -> Optional[str]:
    """The role's engine family, or ``None`` when it cannot be named.

    An independent backend whose definition was not resolved has no family to
    answer for. That is one more engine the gateway cannot name, not an
    error: the caller treats it like any other engine it does not know.
    """
    try:
        return get_backend_family(model, backend_families, role)
    except ValueError:
        return None


@dataclass
class RoutePrefix:
    prefixes: List[str]
    support_legacy: bool = False
    additional_versions: Optional[List[str]] = None
    strip_version: bool = False

    def flattened_prefixes(self) -> List[str]:
        versioned_prefixes = ["/v1"]
        if self.support_legacy:
            versioned_prefixes.append("/v1-openai")
        if self.additional_versions:
            versioned_prefixes.extend(self.additional_versions)
        flattened = []
        for versioned_prefix in versioned_prefixes:
            for prefix in self.prefixes:
                flattened.append(f"{versioned_prefix}{prefix}")
        if self.strip_version:
            flattened.extend(self.prefixes)
        return flattened

    def regex_prefixes(self) -> List[str]:
        """
        Returns regex patterns for the prefixes, considering versioning and legacy support.
        It supports removing -openai suffix from the versioned prefix with rewrite-target: /$1$3

        The trailing .* lives inside the third capturing group on purpose.
        The wasm capability plugins rewrite :path before the router runs,
        and the route's regex_rewrite (sharing this pattern) then fires on
        the already rewritten path: a greedy in-group tail keeps that
        second pass an identity on any capability target path (e.g.
        /compatible-api/v1/reranks), while characters matched outside the
        groups would be dropped by the /$1$3 substitution.
        """
        if self.strip_version:
            return [
                f"/()(?:v1)?(/)?({prefix.lstrip('/')}.*)" for prefix in self.prefixes
            ]
        versioned_prefixes = [f"/(v1){'(-openai)?' if self.support_legacy else '()'}"]
        if self.additional_versions:
            versioned_prefixes.extend(
                f"/({re.escape(additional_version.lstrip('/'))})()"
                for additional_version in self.additional_versions
            )
        return [
            f"{versioned_prefix}({prefix}.*)"
            for versioned_prefix in versioned_prefixes
            for prefix in self.prefixes
        ]


# Paths routed like OpenAI (model-name resolution / same ingress); includes vLLM extras.
openai_model_prefixes: List[RoutePrefix] = [
    RoutePrefix(
        [
            "/chat/completions",
            "/completions",
            "/responses",
            "/embeddings",
            "/audio/transcriptions",
            "/audio/speech",
            "/images/generations",
            "/images/edits",
        ],
        True,
    ),
    RoutePrefix(
        [
            "/audio/translations",
            "/images/variations",
            "/moderations",
            "/score",
        ]
    ),
    RoutePrefix(["/rerank"], additional_versions=["/v2"]),
    # Video generation (vLLM-Omni / SGLang Diffusion), synchronous and
    # asynchronous alike. The gateway treats the whole family as an
    # OpenAI-style model route: the request body of either create carries
    # ``model``, so model-name resolution and mapping apply.
    #
    # ``/videos/sync`` (multipart in, raw video bytes out) is passed through
    # by ai-proxy untouched -- no ApiName is registered for it upstream,
    # which also means neither the multipart body nor the binary response is
    # ever buffered by the gateway. ``/videos`` is the asynchronous protocol:
    # POST creates a job whose id only means something on the instance that
    # created it, and the follow-ups (GET /videos/{id}, GET
    # /videos/{id}/content, DELETE /videos/{id}) carry nothing but that id.
    # generic-proxy-router makes the id self-routing (``async_video_regexes``)
    # and gpustack-lb pins the follow-ups to the creating instance.
    #
    # Both spellings are listed, as ``anthropic_model_exact`` lists
    # ``/messages`` and ``/messages/count_tokens``: the plugins'
    # ``enableOnPathSuffix`` lists are exact-suffix matches, where
    # ``/v1/videos/sync`` is not ``/v1/videos``. On the Server the two split
    # the other way: ``/videos`` has its own router, ``/videos/sync`` rides
    # the generic model proxy (``routes/openai.py``).
    RoutePrefix(["/videos", "/videos/sync"]),
    # The Jev/System One decision API (decision-category deployments:
    # vLLM's /v1/systemone or any Jev-compatible server). Same dispatch
    # shape as the video route: the body carries ``model`` (the route
    # name -- GPUStack makes it required where the Jev contract has it
    # optional), so model-name resolution applies, and ai-proxy passes
    # the body and the typed-answers response through untouched.
    RoutePrefix(["/systemone"]),
    # vLLM serves these helpers at the worker root. strip_version keeps both
    # the versioned and bare spellings routable and rewrites them to that root.
    RoutePrefix(["/tokenize", "/detokenize"], strip_version=True),
]

anthropic_model_exact: List[RoutePrefix] = [
    RoutePrefix(["/messages", "/messages/count_tokens", "/complete"]),
]


# Self-routing asynchronous video job IDs, rendered into
# generic-proxy-router's ``defaultConfig`` (``videoRegexes`` and
# ``videoIdRewriteOnRouteNamePrefix``). Deployment-level like the plugin's
# ``aliasNameMapping``: nothing here is per route. Which routes take part is
# decided by that mapping -- a route id resolves to a model name only for a
# route that has an entry (``route_alias_enabled``) -- and by the route name
# check below, which limits the response rewrite to GPUStack model routes.
#
# A job's native id only exists on the instance that created it, and the
# OpenAI SDK's follow-ups carry nothing but the id: no model, no header. So
# the gateway makes the id self-describing when the create response passes
# through,
#
#     gpustack_<route-id>-<instance-id>_<native-id>
#     gpustack_<route-id>-provider-<id>_<native-id>
#
# The route id is the ``aliasNameMapping`` key -- the same one
# ``/model/proxy/{id}`` resolves through -- and the target is what the
# plugin's ``targetPatterns`` make of the serving cluster's service name. The
# pattern defaults are GPUStack's own registry naming (``model-<model>-
# <instance>`` -> the instance id, ``provider-<id>`` kept whole), shared with
# gpustack-lb, which reads every candidate through the same rules to match
# the pin a follow-up carries; nothing is rendered while the naming holds.
#
# On the way back in, a regex below extracts the two halves: the route id
# selects the model (for the route match and for ext-auth), the path is
# rewritten to the native id for the upstream, and the target is published
# for gpustack-lb as a pin onto the one instance that can answer. GET and
# DELETE only: the create is body-driven (``model`` is in the body) and
# needs no regex. The named groups ``target`` and ``origin`` and the
# ``{origin}`` placeholder are the plugin's contract.
async_video_regexes: List[Dict[str, str]] = [
    {
        "regex": r"^/v1/videos/gpustack_(?P<target>[^_]+)_(?P<origin>[^/]+)$",
        "path": "/v1/videos/{origin}",
    },
    {
        "regex": r"^/v1/videos/gpustack_(?P<target>[^_]+)_(?P<origin>[^/]+)/content$",
        "path": "/v1/videos/{origin}/content",
    },
]

# The follow-ups above as the instance receives them, with the native id.
_video_job_path = re.compile(r"/v1/videos/[^/]+(?:/content)?")


def unavailable_instance_status(method: str, path: str) -> int:
    """The status for a request whose target instance is not available.

    The gateway picks an instance before the request arrives, and an instance
    that stops in between leaves requests with a target nobody serves. Another
    replica can answer them, so they get 503: the gateway re-selects on it and
    clients retry it. A video job lives only on the instance that created it,
    so its follow-ups get 404 instead.

    Args:
        method: The HTTP method.
        path: The request path as sent to the instance, without a query.
    """
    if method.upper() != "POST" and _video_job_path.fullmatch(path):
        return status.HTTP_404_NOT_FOUND
    return status.HTTP_503_SERVICE_UNAVAILABLE


# The model category of a deployment that serves the OpenAI video protocol
# (SGLang Diffusion, vLLM-Omni). A route of such a deployment takes part in
# self-routing video job IDs whether or not generic proxy is on: a follow-up
# carries no model name, so the route id inside the id has to resolve
# through ``aliasNameMapping`` or the request has no route to match.
video_category = "video"


def is_video_route(model_route: Optional[ModelRoute]) -> bool:
    """Whether the route serves a video-generation deployment. ``None`` (the
    row is gone by the time the reconcile reads it) is not one."""
    if model_route is None:
        return False
    return video_category in (getattr(model_route, "categories", None) or [])


def route_alias_enabled(model_route: Optional[ModelRoute]) -> bool:
    """Whether the route needs an ``aliasNameMapping`` entry.

    Generic proxy makes ``/model/proxy/{route_id}/...`` addressable by route
    id. A video route needs the same entry for its job follow-ups, whose
    self-routing id names the route by id (``async_video_regexes``).
    """
    if model_route is None:
        return False
    return bool(getattr(model_route, "generic_proxy", False)) or is_video_route(
        model_route
    )


def get_default_mcpbridge_ref(
    mcp_bridge_name: str = default_mcp_bridge_name,
) -> k8s_client.V1TypedLocalObjectReference:
    # the name is hardcoded in Higress MCP Bridge controller
    return k8s_client.V1TypedLocalObjectReference(
        api_group='networking.higress.io',
        kind='McpBridge',
        name=mcp_bridge_name,
    )


def wrap_route(
    path: str,
    path_type: str,
    backend: Optional[k8s_client.V1IngressBackend] = None,
) -> k8s_client.V1HTTPIngressPath:
    if backend is None:
        backend = k8s_client.V1IngressBackend(
            resource=get_default_mcpbridge_ref(),
        )
    return k8s_client.V1HTTPIngressPath(
        path=path,
        path_type=path_type,
        backend=backend,
    )


def anthropic_routes() -> List[k8s_client.V1HTTPIngressPath]:
    routes = []
    for route_exact in anthropic_model_exact:
        for prefix in route_exact.regex_prefixes():
            routes.append(wrap_route(path=prefix, path_type="ImplementationSpecific"))
    return routes


def ingress_rule_for_model() -> k8s_client.V1IngressRule:
    paths: List[k8s_client.V1HTTPIngressPath] = []
    for route_prefix in openai_model_prefixes:
        for prefix in route_prefix.regex_prefixes():
            paths.append(wrap_route(path=prefix, path_type="ImplementationSpecific"))
    return k8s_client.V1IngressRule(http=k8s_client.V1HTTPIngressRuleValue(paths=paths))


def cluster_mcp_bridge_name(cluster_id: int) -> str:
    # higress_controller has hardcoded mcp bridge name to 'default'
    # the name should be based on cluster_id if higress_controller supports multiple mcp bridges
    return default_mcp_bridge_name


def model_mcp_bridge_name(cluster_id: int) -> str:
    return cluster_mcp_bridge_name(cluster_id)


def model_ai_proxy_provider_id(model_id: int) -> str:
    """AI proxy provider id for a self-hosted deployment (Model)."""
    return f"{model_ai_proxy_provider_prefix}{model_id}"


def legacy_model_route_provider_id(model_route_id: int) -> str:
    """AI proxy provider id written by versions that keyed providers per route.

    Superseded by ``model_ai_proxy_provider_id`` and retired wholesale by the
    startup cleanup pass (see cleanup_ai_proxy_config).
    """
    return f"{legacy_model_route_provider_prefix}{model_route_id}"


def model_route_ingress_name(model_route_id: int) -> str:
    return f"{model_route_ingress_prefix}{model_route_id}.internal"


def fallback_ingress_name(name: str) -> str:
    split_name = name.rsplit('.', 1)
    if len(split_name) == 1:
        return f"{name}.fallback"
    return f"{split_name[0]}.fallback.{split_name[1]}"


def route_ingress_names_for_plugins(
    model_route_id: int, resource_namespace: str, gateway_namespace: str
) -> Tuple[str, str]:
    """The (main, fallback) ingress names as WasmPlugin match rules store them.

    Higress qualifies an ingress reference with ``<namespace>/`` when the ingress
    lives outside the gateway's own namespace. The route reconciler and the
    startup pruner must spell the names identically or they will not match.
    """
    prefix = "" if resource_namespace == gateway_namespace else f"{resource_namespace}/"
    ingress_name = model_route_ingress_name(model_route_id)
    return (
        f"{prefix}{ingress_name}",
        f"{prefix}{fallback_ingress_name(ingress_name)}",
    )


def route_rule_ingress_names(
    route_ids: List[int], resource_namespace: str, gateway_namespace: str
) -> List[str]:
    """The expected ingress set for pruning mapper-CR match rules: main and
    fallback names together, spelled exactly as the reconciler writes them
    (see :func:`route_ingress_names_for_plugins`) so a live rule is never
    judged orphaned for the namespace qualification alone."""
    names: List[str] = []
    for route_id in route_ids:
        names.extend(
            route_ingress_names_for_plugins(
                model_route_id=route_id,
                resource_namespace=resource_namespace,
                gateway_namespace=gateway_namespace,
            )
        )
    return names


def model_ingress_name(model_id: int) -> str:
    return f"{model_ingress_prefix}{model_id}"


def cluster_worker_prefix(cluster_id: int) -> str:
    return f"cluster-{cluster_id}-worker-"


def model_prefix(model_id: int) -> str:
    return f"{model_id_prefix}{model_id}-"


def model_entry_name(model_id: int) -> str:
    """The upstream a deployment without running replicas has its requests sent to.

    See ``gpustack.server.replicas.cold_start``. No instance has the id 0.
    """
    return f"{model_prefix(model_id)}0"


def model_instance_prefix(
    model_instance: Union[ModelInstance, ModelInstancePublic],
) -> str:
    return f"{model_prefix(model_instance.model_id)}{model_instance.id}"


def _owns_endpoint(worker, instance, endpoint) -> bool:
    return (
        worker is not None
        and worker.id == endpoint.worker_id
        and worker.deleted_at is None
        and (instance.cluster_id is None or worker.cluster_id == instance.cluster_id)
    )


def model_instance_registry(
    model_instance: Union[ModelInstance, ModelInstancePublic],
    worker: Optional[Worker] = None,
    endpoint: Optional[ModelInstanceEndpoint] = None,
    include_draining: bool = False,
) -> Optional[McpBridgeRegistry]:
    if (
        model_instance.distributed_servers
        and model_instance.distributed_servers.workloads is not None
    ):
        if endpoint is None or not _owns_endpoint(worker, model_instance, endpoint):
            return None
        if endpoint not in model_instance_endpoints(
            model_instance, include_draining=include_draining
        ):
            return None
        model_instance = model_instance.model_copy(
            update={
                "worker_ip": worker.ip,
                "worker_advertise_address": worker.advertise_address,
                "port": endpoint.port,
            }
        )
    if worker is not None and maintenance_inference_path_unavailable(worker):
        return None
    name = model_instance_prefix(model_instance)
    if endpoint is not None:
        name = endpoint.registry_name
    if worker is not None:
        if worker.proxy_mode == ModelInstanceProxyModeEnum.WORKER:
            return _worker_reserve_proxy_registry(worker, name)
        elif worker.proxy_mode == ModelInstanceProxyModeEnum.TUNNEL:
            return _worker_tunnel_proxy_registry(worker, name)
    address = model_instance.worker_advertise_address or model_instance.worker_ip
    if not _is_valid_worker_endpoint(address, model_instance.port):
        return None
    domain = address
    port = model_instance.port
    registry_type = "dns"
    if is_ipaddress(address):
        domain = f"{address}:{model_instance.port}"
        port = 80
        registry_type = "static"
    return McpBridgeRegistry(
        domain=domain,
        port=port,
        name=name,
        protocol="http",
        type=registry_type,
    )


def _is_valid_worker_address(address: Optional[str]) -> bool:
    if not address:
        return False
    try:
        validate_host_address(
            address,
            field_name="worker address",
            block_metadata=True,
            block_private=False,
            block_loopback=True,
            block_unspecified=True,
            block_multicast=True,
        )
    except URLSecurityError:
        return False
    return True


def _is_valid_worker_endpoint(address: Optional[str], port: Optional[int]) -> bool:
    if port is None or not _is_valid_worker_address(address):
        return False
    try:
        validate_port(port, field_name="worker port")
    except URLSecurityError:
        return False
    return True


def _worker_reserve_proxy_registry(
    worker: Worker, name_override: Optional[str] = None
) -> McpBridgeRegistry:
    """Build an McpBridgeRegistry entry for a worker in DIRECT or WORKER proxy mode.

    Uses ``worker.advertise_address`` when available, otherwise falls back to
    ``worker.ip``. For raw IP addresses the registry type is set to ``static``
    and the host:port pair is encoded in the domain field; for hostnames the
    type is ``dns`` and the port is carried separately.

    Returns ``None`` if the worker has no resolvable address or port.
    """
    address = worker.advertise_address or worker.ip
    if not _is_valid_worker_endpoint(address, worker.port):
        return None
    domain = address
    port = worker.port
    registry_type = "dns"
    if is_ipaddress(address):
        domain = f"{address}:{worker.port}"
        port = 80
        registry_type = "static"
    return McpBridgeRegistry(
        domain=domain,
        port=port,
        name=name_override or f"{cluster_worker_prefix(worker.cluster_id)}{worker.id}",
        protocol="http",
        type=registry_type,
    )


def _worker_tunnel_proxy_registry(
    worker: Worker, name_override: Optional[str] = None
) -> Optional[McpBridgeRegistry]:
    """Build an McpBridgeRegistry entry for a worker in TUNNEL proxy mode.

    Points the registry at the server-side HTTP proxy address stored in
    ``worker.proxy_address``, which is populated by
    ``worker_websocket_connect_callback`` when the worker's WebSocket tunnel
    connects. The gateway routes inference requests to this proxy, which then
    tunnels them to the worker via the persistent WebSocket connection.

    Returns ``None`` if the worker has no proxy address (i.e. the WebSocket
    tunnel has not yet connected).
    """
    if worker.get_proxy_address() is None:
        return None
    # proxy address must be a valid URL and the netloc must be a valid IP.
    result = urlparse(worker.get_proxy_address())
    protocol = "http" if result.scheme == "http" else "https"
    port = result.port or (80 if protocol == "http" else 443)
    return McpBridgeRegistry(
        domain=f"{result.hostname}:{port}",
        port=80,
        name=name_override or f"{cluster_worker_prefix(worker.cluster_id)}{worker.id}",
        protocol=protocol,
        type="static",
    )


def cluster_registry(cluster: Cluster) -> Optional[McpBridgeRegistry]:
    if cluster.gateway_endpoint is None and cluster.reported_gateway_endpoint is None:
        return None
    return McpBridgeRegistry(
        domain=cluster.gateway_endpoint or cluster.reported_gateway_endpoint,
        port=80,
        name="cluster-gateway",
        protocol="http",
        type="static",
    )


def provider_registry_name(id: int) -> str:
    return f"{provider_id_prefix}{id}"


def provider_proxy_name(id: int) -> str:
    return f"{provider_registry_name(id)}-proxy"


# How each proxy scheme the write path accepts is rendered for Higress, whose
# ParseProxyType knows http/https/socks4/socks5 only: socks5h is httpx's
# spelling of "let the proxy resolve the name", which the gateway dials as
# SOCKS5. The second element is the scheme's default port, so a portless
# socks5 proxy is not dialed on the http(s) fallback.
PROXY_BRIDGE_RENDERING = {
    "http": ("HTTP", 80),
    "https": ("HTTPS", 443),
    "socks5": ("SOCKS5", 1080),
    "socks5h": ("SOCKS5", 1080),
}


def _authority_host(host: str) -> str:
    """A host as it appears in an authority: an IPv6 literal keeps brackets."""
    return f"[{host}]" if ":" in host else host


def provider_registry(provider: ModelProvider) -> Optional[McpBridgeRegistry]:
    try:
        # get_base_url() re-parses an operator-supplied endpoint itself
        # (openaiCustomUrl, claudeCustomUrl), so a malformed legacy value
        # raises here rather than in parse_provider_url.
        provider_url = provider.config.get_base_url()
        if provider_url is None:
            return None
        result = parse_provider_url(provider_url, "provider URL")
    except ValueError as e:
        # An unrenderable endpoint yields no registry. None is the controller's
        # existing "remove it" signal, so one provider cannot abort the pass
        # that renders every other provider's registry.
        logger.warning(
            f"Skipping provider {provider.name} ({provider.id}): {e}. "
            "Update the provider to restore its gateway registry."
        )
        return None
    protocol = "http" if result.scheme == "http" else "https"
    port = 443 if protocol == "https" else 80
    registry_type = (
        "static" if result.hostname and is_ipaddress(result.hostname) else "dns"
    )
    if registry_type == "static":
        # Build the authority from the parsed parts: netloc would keep a legacy
        # row's userinfo and render "host::80" for a trailing-colon URL.
        domain = f"{_authority_host(result.hostname)}:{result.port or port}"
    else:
        domain = result.hostname
        if result.port is not None:
            port = result.port
    registry_name = provider_registry_name(provider.id)
    # Take the proxy name from the same decision provider_proxy makes, not
    # from proxy_url: naming a proxy this pass refuses to render would leave
    # the registry pointing at an entry nobody creates. Its own warning is
    # suppressed because callers that need the proxy render it themselves.
    proxy = provider_proxy(provider, log_warning=False)
    proxyName = proxy.name if proxy is not None else None
    return McpBridgeRegistry(
        domain=domain,
        port=port,
        name=registry_name,
        protocol=protocol,
        type=registry_type,
        proxyName=proxyName,
    )


def provider_proxy(
    provider: ModelProvider, log_warning: bool = True
) -> Optional[McpBridgeProxy]:
    if not provider.proxy_url:
        # Empty is how the write path stores "no proxy" (validate_provider only
        # parses a truthy value), so it must not warn on every pass.
        return None
    try:
        proxy_url = parse_provider_url(
            provider.proxy_url,
            "proxy_url",
            PROXY_URL_SCHEMES,
            allow_credentials=True,
        )
    except ValueError as e:
        if log_warning:
            logger.warning(
                f"Skipping proxy for provider {provider.name} ({provider.id}): {e}. "
                "Traffic for this provider will go direct until the proxy URL "
                "is fixed."
            )
        return None
    # parse_provider_url() only accepts PROXY_URL_SCHEMES, which this maps.
    proxy_type, port = PROXY_BRIDGE_RENDERING[proxy_url.scheme]
    if proxy_url.port is not None:
        port = proxy_url.port
    # timeout in seconds
    connection_timeout = provider.proxy_timeout or 5
    return McpBridgeProxy(
        name=provider_proxy_name(provider.id),
        serverAddress=_authority_host(proxy_url.hostname),
        serverPort=port,
        type=proxy_type,
        # convert to milliseconds
        connectTimeout=connection_timeout * 1000,
    )


def provider_proxy_plugin_spec(
    *providers: ModelProvider,
) -> Tuple[List[Dict[str, Any]], List[WasmPluginMatchRule]]:
    provider_list = []
    match_rules = []
    sorted_providers: List[ModelProvider] = sorted(providers, key=lambda p: p.id)
    for provider in sorted_providers:
        # Imported lazily: the plugin package's __init__ pulls the route
        # plugin, which pulls this module -- a module-level import cycles.
        from gpustack.routes.plugins.decision_service.providers import (
            is_decision_config,
        )

        is_decision = is_decision_config(provider.config)
        registry = provider_registry(provider)
        if registry is None:
            continue
        service_name = registry.get_service_name()
        if is_decision:
            # A Jev decision service may also serve as an inference route
            # target. ai-proxy's systemone provider carries the decision
            # contract natively: the Host header pinned to the provider's
            # own endpoint (or the hosted TypeSafe default) so a
            # Cloudflare-fronted upstream never sees a mismatched
            # authority, the bearer credential from the static apiTokens,
            # and the both-fields image fallback normalized to the
            # assets-only spelling the hosted schema accepts. protocol
            # "original" keeps the paths exactly as the client sent them.
            dumped = ai_proxy_types.AIProxyDefaultConfig(
                id=provider_registry_name(provider.id),
                type=ModelProviderTypeEnum.OPENAI,
                apiTokens=provider.api_tokens or None,
                protocol="original",
                failover=ai_proxy_types.FailoverConfig(enabled=False),
                retryOnFailure=ai_proxy_types.EnableState(enabled=False),
            ).model_dump(exclude_none=True, exclude_unset=True)
            # The ModelProviderTypeEnum has no plugin-side systemone value;
            # the entry ships the plugin's own provider type name. The
            # endpoint/model ride the systemone provider's own keys
            # (systemoneEndpoint / systemoneModel): its Host header is
            # pinned to the endpoint's authority, so a self-hosted Jev
            # endpoint must land under the key the provider actually reads,
            # or the request goes out with the hosted default's Host. An
            # unset endpoint is omitted and the plugin's hosted TypeSafe
            # default applies.
            dumped["type"] = "systemone"
            if provider.config.endpoint:
                dumped["systemoneEndpoint"] = provider.config.endpoint
            if provider.config.model:
                dumped["systemoneModel"] = provider.config.model
            provider_list.append(dumped)
            match_rules.append(
                WasmPluginMatchRule(
                    config={"activeProviderId": provider_registry_name(provider.id)},
                    configDisable=False,
                    service=[service_name],
                )
            )
            continue
        default_config_data = {
            "id": provider_registry_name(provider.id),
            "apiTokens": provider.api_tokens,
            **provider.config.model_dump_with_default_override(),
            "type": provider.config.type.value,
        }
        # The entry is selected by the cluster the request is delivered to, so
        # its mapping is what decides the name that reaches the provider: every
        # model GPUStack declares for this provider maps to itself, and any
        # other name is refused at the gateway instead of being forwarded for
        # the provider to reject with a 404 that names a model the caller never
        # asked for.
        #
        # A passthrough entry (``protocol: original``) is left alone: the
        # plugin skips the whole body transform there, so neither a mapping nor
        # a deny could ever fire, and whatever the provider config carries for
        # those two keys stays as the operator wrote it. On every other entry
        # the server owns them, so a config that carries its own mapping or
        # sentinel cannot survive into the CR -- not even when the provider
        # declares no model at all.
        #
        # One provider's refusal stays that provider's: the entries of every
        # provider are rendered in this one pass, so a declared model that
        # resolves to this provider's sentinel costs this provider its gate
        # (back to forwarding undeclared names upstream) and leaves the rest
        # of the catalogue reconciled.
        if default_config_data.get("protocol") != "original":
            default_config_data.pop("modelMapping", None)
            default_config_data.pop("modelDenySentinel", None)
            sentinel = ai_proxy_model_deny_sentinel(provider.id)
            try:
                default_config_data["modelMapping"] = ai_proxy_provider_model_mapping(
                    [model.name for model in provider.models or []],
                    sentinel,
                )
                default_config_data["modelDenySentinel"] = sentinel
            except ValueError as e:
                logger.error(
                    "Model provider %s: no ai-proxy model gating rendered, so "
                    "a model this provider does not declare is forwarded "
                    "upstream instead of being refused at the gateway: %s",
                    provider.id,
                    e,
                )
        accessible_llm_model = next(
            (model.name for model in provider.models or [] if model.category == "llm"),
            None,
        )
        # Failover has more config
        if accessible_llm_model and len(provider.api_tokens) > 1:
            default_config_data["failover"] = ai_proxy_types.FailoverConfig(
                enabled=True,
                healthCheckModel=accessible_llm_model,
            )
        default_config = ai_proxy_types.AIProxyDefaultConfig.model_validate(
            default_config_data
        )
        provider_list.append(
            default_config.model_dump(by_alias=True, exclude_none=True)
        )
        active_config = ai_proxy_types.ActiveConfig(
            activeProviderId=provider_registry_name(provider.id),
        ).model_dump(exclude_none=True)
        match_rules.append(
            WasmPluginMatchRule(
                config=active_config,
                service=[service_name],
                configDisable=False,
            )
        )
    return provider_list, match_rules


def diff_registries(
    existing: List[McpBridgeRegistry],
    desired: List[McpBridgeRegistry],
    to_delete_prefix: Optional[str] = None,
    to_delete_names: Optional[List[str]] = None,
    to_keep_names: Optional[Set[str]] = None,
) -> Tuple[bool, List[McpBridgeRegistry]]:
    desired_map = {
        reg.name: idx for idx, reg in enumerate(desired) if reg.name is not None
    }
    to_delete_name_set = set(to_delete_names or [])
    total_list = []
    need_update = False
    for registry in existing:
        name = registry.name
        if name not in desired_map:
            # delete registries that match the delete prefix or an exact name.
            # ``name`` is Optional[str]; a nameless entry matches nothing and
            # is kept as unrelated, and so is one the caller asked to keep.
            if (
                name is not None
                and name not in (to_keep_names or ())
                and (
                    (to_delete_prefix is not None and name.startswith(to_delete_prefix))
                    or name in to_delete_name_set
                )
            ):
                need_update = True
            else:
                # keep unrelated registries
                total_list.append(registry)
        else:
            # update existing registries
            idx = desired_map.pop(name)
            if registry != desired[idx]:
                need_update = True
                registry = desired[idx]
            total_list.append(registry)
    # add new registries
    for idx in desired_map.values():
        need_update = True
        total_list.append(desired[idx])

    total_list.sort(key=lambda r: r.name or "")
    return need_update, total_list


def diff_proxies(
    existing: List[McpBridgeProxy],
    desired: List[McpBridgeProxy],
    to_delete_prefix: Optional[str] = None,
    to_delete_names: Optional[List[str]] = None,
) -> Tuple[bool, List[McpBridgeProxy]]:
    desired_map = {
        reg.name: idx for idx, reg in enumerate(desired) if reg.name is not None
    }
    to_delete_name_set = set(to_delete_names or [])
    total_list = []
    need_update = False
    for proxy in existing:
        name = proxy.name
        if name not in desired_map:
            # delete proxies that match the delete prefix or an exact name.
            # ``name`` is Optional[str]; a nameless entry matches nothing and
            # is kept as unrelated.
            if name is not None and (
                (to_delete_prefix is not None and name.startswith(to_delete_prefix))
                or name in to_delete_name_set
            ):
                need_update = True
            else:
                # keep unrelated proxies
                total_list.append(proxy)
        else:
            # update existing proxies
            idx = desired_map.pop(name)
            if proxy != desired[idx]:
                need_update = True
                proxy = desired[idx]
            total_list.append(proxy)
    # add new proxies
    for idx in desired_map.values():
        need_update = True
        total_list.append(desired[idx])

    total_list.sort(key=lambda r: r.name or "")
    return need_update, total_list


# The gateway's embedded apiserver checks resourceVersion on a replace, but
# not atomically: two replaces carrying the same version that arrive together
# are both accepted, and the later one drops what the earlier one wrote.
# Several objects are shared by concurrent reconciles -- every deployment's
# registries live in one McpBridge, every deployment's ai-proxy entry in one
# WasmPlugin -- so their read-modify-write is serialized per object here.
# Each lock belongs to one event loop. Startup publishes on a separate
# loop before the server loop starts. Writes from other replicas still
# require an atomic version check in the store. With weak values, the key
# and its loop reference disappear once the lock is no longer referenced.
_shared_object_locks: WeakValueDictionary[
    Tuple[asyncio.AbstractEventLoop, str, str, str], asyncio.Lock
] = WeakValueDictionary()

# The Kubernetes client has no default deadline. Bound how long one writer
# may hold the lock. This bounds holding, not waiting: a writer queued behind
# another one is not dropped while the holder finishes.
_SHARED_OBJECT_HOLD_TIMEOUT_SECONDS = 15


def shared_object_lock(kind: str, namespace: str, name: str) -> asyncio.Lock:
    """Return the lock serializing read-modify-write of one gateway object."""
    key = (asyncio.get_running_loop(), kind, namespace, name)
    lock = _shared_object_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _shared_object_locks[key] = lock
    return lock


@asynccontextmanager
async def hold_shared_object_lock(
    kind: str, namespace: str, name: str
) -> AsyncIterator[None]:
    """Serialize one read-modify-write of a shared gateway object.

    The deadline covers the time spent holding the lock, not the time spent
    waiting for it, so a writer queued behind a healthy one is not dropped.
    A writer that never answers gives up after the deadline and names the
    object it was writing, so the caller can tell a timeout from a conflict.
    """
    lock = shared_object_lock(kind, namespace, name)
    async with lock:
        try:
            async with asyncio.timeout(_SHARED_OBJECT_HOLD_TIMEOUT_SECONDS) as scope:
                yield
        except TimeoutError:
            if scope.expired():
                raise TimeoutError(
                    f"Gateway object {kind} {namespace}/{name} did not respond "
                    f"within {_SHARED_OBJECT_HOLD_TIMEOUT_SECONDS}s"
                ) from None
            raise


async def _read_mcp_bridge(
    client: NetworkingHigressIoV1Api, namespace: str, name: str
) -> Optional[McpBridge]:
    try:
        data = await client.get_mcpbridge(namespace, name)
    except ApiException as e:
        if e.status != 404:
            raise
        return None
    bridge = await asyncio.to_thread(McpBridge.model_validate, data)
    if bridge.spec is None:
        bridge.spec = McpBridgeSpec()
    return bridge


# The one route that names every upstream of the bridge, see
# _name_upstreams.
upstreams_ingress_name = "gpustack-upstreams"
_UPSTREAMS_MATCHER = "higress.io/regex-match-header-x-gpustack-upstreams"
# Text after the end of the text. Envoy refuses the whole route table over an
# expression it cannot read, so this has to stay one that every version takes.
_MATCHES_NOTHING = "$a"
_UPSTREAMS_WRITES = 10
_UPSTREAMS_TIDY_SECONDS = 600.0
_UPSTREAMS_FIRST_TIDY_SECONDS = 60.0
# Namespaces where the Server was told that it may not write the route.
_refused_upstreams: Set[str] = set()


def _service_names(registries: Optional[Iterable[McpBridgeRegistry]]) -> Set[str]:
    return {
        r.get_service_name_with_port() for r in registries or [] if r.name and r.type
    }


def _upstreams_namespace(gateway_namespace: str) -> str:
    """Where the routes of this GPUStack are. A gateway in another namespace reads
    them there too, but the Server may not write ingresses next to it."""
    cfg = get_global_config()
    return (cfg.get_namespace() if cfg else None) or gateway_namespace


def _upstreams_ingress(namespace: str, names: Set[str]) -> k8s_client.V1Ingress:
    server = next(
        (n for n in sorted(names) if n.startswith(("gpustack.", "gpustack-worker."))),
        "gpustack.static:80",
    )
    cfg = get_global_config()
    # Every share but the Server's is 0: that keeps the upstream in use, and
    # leaves it out of what Envoy may choose from.
    destinations = [f"100% {server}"]
    destinations += [f"0% {name}" for name in sorted(names - {server})]
    # Higress takes only one of two routes with the same path and condition. The
    # namespace keeps those of several GPUStacks behind one gateway apart.
    path = wrap_route(f"/{upstreams_ingress_name}/{namespace}", "Exact")
    return k8s_client.V1Ingress(
        api_version="networking.k8s.io/v1",
        kind="Ingress",
        metadata=k8s_client.V1ObjectMeta(
            name=upstreams_ingress_name,
            labels=managed_labels,
            annotations={
                _DESTINATION_ANNOTATION: "\n".join(destinations),
                _UPSTREAMS_MATCHER: _MATCHES_NOTHING,
            },
        ),
        spec=k8s_client.V1IngressSpec(
            ingress_class_name=cfg.gateway_ingress_class if cfg else "higress",
            rules=[
                k8s_client.V1IngressRule(
                    http=k8s_client.V1HTTPIngressRuleValue(paths=[path])
                )
            ],
        ),
    )


def _upstream_names(ingress: Optional[k8s_client.V1Ingress]) -> Set[str]:
    annotations = (ingress.metadata.annotations if ingress else None) or {}
    lines = annotations.get(_DESTINATION_ANNOTATION, "").splitlines()
    return {line.split()[-1] for line in lines if line.strip()}


def _is_same_route(one: k8s_client.V1Ingress, other: k8s_client.V1Ingress) -> bool:
    def facts(ingress: k8s_client.V1Ingress) -> Tuple[Any, ...]:
        annotations = ingress.metadata.annotations or {}
        return (
            annotations.get(_DESTINATION_ANNOTATION),
            annotations.get(_UPSTREAMS_MATCHER),
            ingress.spec.ingress_class_name,
            [p.path for r in ingress.spec.rules or [] if r.http for p in r.http.paths],
        )

    return facts(one) == facts(other)


async def _read_upstreams_ingress(
    api: k8s_client.NetworkingV1Api, namespace: str
) -> Optional[k8s_client.V1Ingress]:
    try:
        return await api.read_namespaced_ingress(
            name=upstreams_ingress_name, namespace=namespace
        )
    except ApiException as e:
        if e.status != 404:
            raise
        return None


async def _write_upstreams_ingress(
    api: k8s_client.NetworkingV1Api,
    namespace: str,
    existing: Optional[k8s_client.V1Ingress],
    names: Set[str],
) -> None:
    """Store the names, unless the route was written since ``existing`` was read."""
    body = _upstreams_ingress(namespace, names)
    if existing is None:
        await api.create_namespaced_ingress(namespace=namespace, body=body)
    elif not _is_same_route(existing, body):
        body.metadata.resource_version = existing.metadata.resource_version
        await api.replace_namespaced_ingress(
            name=upstreams_ingress_name, namespace=namespace, body=body
        )


@contextmanager
def _upstreams_ingress_may_be_refused(namespace: str):
    """Go on without the route where the Server has no right to it."""
    try:
        yield
        _refused_upstreams.discard(namespace)
    except ApiException as e:
        if e.status not in (401, 403):
            raise
        if namespace not in _refused_upstreams:
            logger.warning(
                "No permission for ingress %s in namespace %s: status %s. The gateway"
                " may keep the old address of an upstream that no route names.",
                upstreams_ingress_name,
                namespace,
                e.status,
            )
        _refused_upstreams.add(namespace)


async def _edit_upstream_names(
    client: NetworkingHigressIoV1Api,
    gateway_namespace: str,
    edit: Callable[[Set[str]], Awaitable[Set[str]]],
) -> None:
    """Change the names of the route. After a conflict ``edit`` decides again, from
    what is stored by then."""
    namespace = _upstreams_namespace(gateway_namespace)
    api = client.ingress_api
    with _upstreams_ingress_may_be_refused(namespace):
        for attempt in range(_UPSTREAMS_WRITES):
            try:
                async with hold_shared_object_lock(
                    "Ingress", namespace, upstreams_ingress_name
                ):
                    existing = await _read_upstreams_ingress(api, namespace)
                    names = await edit(_upstream_names(existing))
                    await _write_upstreams_ingress(api, namespace, existing, names)
                return
            except ApiException as e:
                if e.status != 409 or attempt == _UPSTREAMS_WRITES - 1:
                    raise
            await asyncio.sleep(random.uniform(0, 0.05) * attempt)


async def _name_upstreams(
    client: NetworkingHigressIoV1Api, gateway_namespace: str, needed: Set[str]
) -> None:
    """Have the gateway follow the address of these upstreams, used or not.

    The control plane of Higress (``onlyPushRouteCluster``, on by default) does
    not tell Envoy of a new address while no route names the upstream, and does
    not make up for it when an existing route turns to it: Envoy then asks the
    old address. Many upstreams have no route for a while, such as the entry of
    a deployment that has replicas at the moment.

    One ingress therefore names them all. No request can meet its condition, and
    if one did, it would only reach the Server, like any other without a route.

    This only adds. A name without an upstream does no harm, and only
    tidy_upstream_names takes one away.
    """

    async def add(names: Set[str]) -> Set[str]:
        return names | needed

    await _edit_upstream_names(client, gateway_namespace, add)


async def tidy_upstream_names(
    client: NetworkingHigressIoV1Api,
    gateway_namespace: str,
    unused: Set[str],
    bridge_name: str = default_mcp_bridge_name,
) -> Set[str]:
    """Take away the names whose upstreams are gone, and add missing ones.

    Args:
        unused: The names without an upstream at the last look. Only those that
            still have none go: the others may be of a Server that writes the
            bridge next.

    Returns:
        The names without an upstream at this look.
    """
    idle: Set[str] = set()

    async def live_names() -> Set[str]:
        bridge = await _read_mcp_bridge(client, gateway_namespace, bridge_name)
        return _service_names(bridge.spec.registries if bridge else None)

    async def tidy(names: Set[str]) -> Set[str]:
        nonlocal idle
        live = await live_names()
        idle = names - live
        return live | (idle - unused)

    await _edit_upstream_names(client, gateway_namespace, tidy)
    # An upstream may have come back before its name went. One that comes later
    # than this look is seen by its writer, who looks after writing the bridge.
    await _name_upstreams(client, gateway_namespace, await live_names())
    return idle


async def keep_upstream_names_tidy(
    cfg: Config,
    first: float = _UPSTREAMS_FIRST_TIDY_SECONDS,
    interval: float = _UPSTREAMS_TIDY_SECONDS,
) -> None:
    """The loop of the leading Server around tidy_upstream_names. It never ends."""
    from gpustack.gateway import get_async_k8s_config

    unused: Set[str] = set()
    async with k8s_client.ApiClient(get_async_k8s_config(cfg=cfg)) as api_client:
        client = NetworkingHigressIoV1Api(api_client)
        await asyncio.sleep(first)
        while True:
            try:
                unused = await tidy_upstream_names(
                    client, cfg.gateway_namespace, unused
                )
            except Exception as e:
                unused = set()
                logger.warning("Cannot tidy ingress %s: %s", upstreams_ingress_name, e)
            await asyncio.sleep(interval)


@retry(stop=stop_after_attempt(5), wait=wait_fixed(2), reraise=True)
async def ensure_mcp_bridge(
    client: NetworkingHigressIoV1Api,
    namespace: str,
    mcp_bridge_name: str,
    desired_registries: List[McpBridgeRegistry],
    to_delete_prefix: Optional[str] = None,
    to_delete_names: Optional[List[str]] = None,
    desired_proxies: List[McpBridgeProxy] = None,
    to_delete_proxies_prefix: Optional[str] = None,
    to_delete_proxies_names: Optional[List[str]] = None,
    to_keep_names: Optional[Set[str]] = None,
):
    """Bring one caller's share of the bridge up to date.

    Every deployment and provider has its upstreams in the same object, so a
    write is a read-modify-write of everybody's entries. The API server built
    into the all-in-one image accepts several writes of the same revision when
    they arrive together, and all but one of them are lost. Writers of this
    process therefore take turns, from the first read on.
    """

    before: Set[str] = set()

    def update(bridge: McpBridge) -> bool:
        nonlocal before
        before = _service_names(bridge.spec.registries)
        registry_need_update, registry_list = diff_registries(
            existing=bridge.spec.registries or [],
            desired=desired_registries,
            to_delete_prefix=to_delete_prefix,
            to_delete_names=to_delete_names,
            to_keep_names=to_keep_names,
        )
        proxy_need_update = False
        proxy_list = bridge.spec.proxies or []
        if desired_proxies is not None:
            proxy_need_update, proxy_list = diff_proxies(
                existing=bridge.spec.proxies or [],
                desired=desired_proxies,
                to_delete_prefix=to_delete_proxies_prefix,
                to_delete_names=to_delete_proxies_names,
            )
        if not registry_need_update and not proxy_need_update:
            return False
        registry_list.sort(key=lambda r: r.name or "")
        proxy_list.sort(key=lambda r: r.name or "")
        bridge.spec.registries = registry_list
        bridge.spec.proxies = proxy_list
        return True

    async with hold_shared_object_lock(MCP_BRIDGE_KIND, namespace, mcp_bridge_name):
        bridge = await _read_mcp_bridge(client, namespace, mcp_bridge_name)
        needs_write = bridge is None or await asyncio.to_thread(update, bridge)
        if not needs_write:
            await _name_upstreams(client, namespace, before)
            return
        if bridge is None:
            before = set()
            body = McpBridge(
                metadata={
                    "name": mcp_bridge_name,
                    "namespace": namespace,
                    "labels": managed_labels,
                },
                spec=McpBridgeSpec(
                    registries=desired_registries, proxies=desired_proxies
                ),
            )
            write, done = partial(client.create_mcpbridge, body=body), "Created"
        else:
            body = bridge
            write = partial(client.edit_mcpbridge, name=mcp_bridge_name, body=body)
            done = "Updated"
        after = _service_names(body.spec.registries)
        await _name_upstreams(client, namespace, before | after)
        await write(namespace=namespace)
        logger.info(f"{done} MCP Bridge {mcp_bridge_name} in namespace {namespace}.")
        # The leading Server may have taken a name away that was unused so far.
        await _name_upstreams(client, namespace, after)


# Higress' spelling of the TLS version enum on an Ingress: dots, not the
# underscores Envoy uses in the config these end up in. A value Higress cannot
# parse fails *open* -- the Ingress still applies, the listener keeps Higress'
# default floor of TLS 1.0, and the only trace is one line in the
# higress-controller log -- so the value is checked here rather than passed
# through and trusted.
tls_min_protocol_version_annotation = "higress.io/tls-min-protocol-version"
tls_max_protocol_version_annotation = "higress.io/tls-max-protocol-version"
tls_protocol_version_annotations = (
    tls_min_protocol_version_annotation,
    tls_max_protocol_version_annotation,
)
# Weakest first, so a position in this tuple is also the comparison that
# rejects an inverted min/max pair.
supported_tls_protocol_versions = ("TLSv1.0", "TLSv1.1", "TLSv1.2", "TLSv1.3")


def _normalized_tls_protocol_version(env_name: str, value: str) -> Optional[str]:
    """Map a configured TLS version onto Higress' spelling, or raise.

    Underscores are accepted because ``TLSv1_2`` is Envoy's own spelling and so
    the likeliest thing to reach for; it is normalized rather than rejected.
    """
    if not value:
        return None
    candidate = value.strip().replace("_", ".").lower()
    for supported in supported_tls_protocol_versions:
        if candidate == supported.lower():
            return supported
    raise ValueError(
        f"Invalid {env_name}: {value!r}. Valid values are "
        f"{', '.join(supported_tls_protocol_versions)}."
    )


def gateway_tls_annotations() -> Dict[str, str]:
    """TLS version bounds for the anchor Ingress, from the environment.

    Only the anchor is configured this way. Every generated LLM-route Ingress
    copies its bounds off the anchor instead
    (:func:`mirror_from_anchor_ingress`), the same way it already copies the
    hostname and the TLS secret -- so there is one place the bounds are set and
    no way for the routes to drift from the entrypoint they share a listener
    with.

    Empty unless configured, leaving each deployment on whatever Higress
    defaults to -- the behaviour deployments already have. Raises ValueError on
    an unusable configuration, which callers let propagate: a floor that was
    meant to be enforced and silently is not is worse than a startup failure.
    """
    minimum = _normalized_tls_protocol_version(
        "GPUSTACK_GATEWAY_TLS_MIN_PROTOCOL_VERSION",
        envs.GATEWAY_TLS_MIN_PROTOCOL_VERSION,
    )
    maximum = _normalized_tls_protocol_version(
        "GPUSTACK_GATEWAY_TLS_MAX_PROTOCOL_VERSION",
        envs.GATEWAY_TLS_MAX_PROTOCOL_VERSION,
    )
    if (
        minimum is not None
        and maximum is not None
        and supported_tls_protocol_versions.index(minimum)
        > supported_tls_protocol_versions.index(maximum)
    ):
        raise ValueError(
            f"GPUSTACK_GATEWAY_TLS_MIN_PROTOCOL_VERSION ({minimum}) is higher "
            f"than GPUSTACK_GATEWAY_TLS_MAX_PROTOCOL_VERSION ({maximum}); no "
            "TLS version would be accepted."
        )
    annotations: Dict[str, str] = {}
    if minimum is not None:
        annotations[tls_min_protocol_version_annotation] = minimum
    if maximum is not None:
        annotations[tls_max_protocol_version_annotation] = maximum
    return annotations


# When the gateway may send a request again. An engine must not work on the same
# request twice, and once a request was sent nobody knows whether it began. So
# only what never left the gateway counts: no connection was made, or the
# upstream turned the stream away unprocessed. A 502 or 503 does not count, that
# is also how a Worker reports an engine that broke off.
#
# Higress has no word for this. Its "error" and "timeout" stand for any 5xx, a
# broken connection included. What follows "http_" is handed to Envoy's retry_on
# as it is, though, which is how Envoy's own conditions get there. Without
# "non_idempotent" a POST would not be sent again in any case.
_RETRY_BEFORE_SENDING = "non_idempotent,http_connect-failure,http_refused-stream"

# With other Servers behind the gateway there is one more case: a Server that
# stops hands back the requests it holds, and says of each that no engine had it.
# Envoy takes the name of that header from the request. The gateway adds it after
# it dropped what the client sent, and does not pass it on.
#
# Envoy believes whoever answers, whatever the status. So this is only for routes
# that lead nowhere but to Servers, see ``cold_start.may_ask_another_server``: an
# engine or a provider that sent the header would be given the request again.
#
# More than one retry may be needed to reach the other Server: Envoy avoids the one
# that failed only for a few draws, and prefers whoever has the fewest requests.
_RETRY_ANNOTATION = "higress.io/proxy-next-upstream"
_RETRIES_ANNOTATION = "higress.io/proxy-next-upstream-tries"
_RETRIES = "2"
_RETRY_ELSEWHERE = {
    _RETRIES_ANNOTATION: "5",
    _RETRY_ANNOTATION: f"{_RETRY_BEFORE_SENDING},http_retriable-headers",
    "higress.io/request-header-control-add": (
        f"x-envoy-retriable-header-names {RETRY_ELSEWHERE_HEADER}"
    ),
}


def generate_model_ingress(
    ingress_name: str,
    namespace: str,
    route_name: str,
    destinations: str,
    hostname: Optional[str] = None,
    tls: Optional[List[V1IngressTLS]] = None,
    included_generic_route: Optional[bool] = False,
    included_proxy_route: Optional[bool] = False,
    extra_annotations: Optional[Dict[str, str]] = None,
    ingress_class_name: str = "higress",
    tls_protocol_annotations: Optional[Dict[str, str]] = None,
    retry_elsewhere: bool = False,
) -> k8s_client.V1Ingress:
    matcher_op = "exact"
    annotations = {
        "higress.io/rewrite-target": "/$1$3",
        "higress.io/destination": destinations,
        "higress.io/ignore-path-case": 'true',
        _RETRIES_ANNOTATION: _RETRIES,
        _RETRY_ANNOTATION: _RETRY_BEFORE_SENDING,
        # What an upstream says to the gateway or the Activator about retries is
        # not for clients. Envoy has read it by the time the route removes it.
        "higress.io/response-header-control-remove": ",".join(
            (
                ENVOY_RATELIMITED_HEADER,
                RETRY_ELSEWHERE_HEADER,
            )
        ),
        **higress_http_header_matcher(matcher_op, "x-higress-llm-model", route_name),
        # Copied off the anchor Ingress, not read from the environment: these
        # routes share a TLS listener with it, so a bound set on one and not the
        # other is a bound Higress may or may not end up applying.
        **(tls_protocol_annotations or {}),
    }
    if retry_elsewhere:
        annotations.update(_RETRY_ELSEWHERE)
    if extra_annotations is not None:
        annotations.update(extra_annotations)
    metadata = k8s_client.V1ObjectMeta(
        name=ingress_name,
        namespace=namespace,
        annotations=annotations,
        labels=managed_labels,
    )
    expected_rule = ingress_rule_for_model()

    if included_proxy_route:
        # to compatible with rewrite-target /$1$3, the first capturing group is empty.
        # The /\d+ variant strips the route-id segment from /model/proxy/<id>/<path>
        # so the upstream receives /<path>. The id-less variant preserves the legacy
        # /model/proxy/<path> + X-GPUStack-Model header form. The more specific rule
        # is listed first so Higress tries id-based matching before falling back.
        expected_rule.http.paths.append(
            wrap_route(
                r"/()model/proxy/\d+(/|$)(.*)",
                "ImplementationSpecific",
            )
        )
        expected_rule.http.paths.append(
            wrap_route(
                "/()model/proxy(/|$)(.*)",
                "ImplementationSpecific",
            )
        )
    if included_generic_route:
        expected_rule.http.paths.append(wrap_route("/", "Prefix"))
    # support for Anthropic API
    expected_rule.http.paths.extend(anthropic_routes())
    spec = k8s_client.V1IngressSpec(
        ingress_class_name=ingress_class_name, rules=[expected_rule]
    )
    if hostname is not None:
        hostname_rule = copy.deepcopy(expected_rule)
        hostname_rule.host = hostname
        spec.rules.append(hostname_rule)
    spec.tls = tls
    ingress = k8s_client.V1Ingress(
        api_version="networking.k8s.io/v1",
        kind="Ingress",
        metadata=metadata,
        spec=spec,
    )
    return ingress


def higress_metadata_equal(
    existing_metadata: Optional[k8s_client.V1ObjectMeta],
    expected_metadata: Optional[k8s_client.V1ObjectMeta],
) -> bool:
    existing_metadata = existing_metadata or k8s_client.V1ObjectMeta()
    expected_metadata = expected_metadata or k8s_client.V1ObjectMeta()
    if existing_metadata.annotations is None:
        existing_metadata.annotations = {}
    if expected_metadata.annotations is None:
        expected_metadata.annotations = {}
    compared_keys = set(
        k for k in expected_metadata.annotations if k.startswith("higress.io")
    )
    # Compared even where the expected set has dropped them, so clearing the
    # bounds takes the annotations back off the live object. Without this the
    # object is judged equal, no write happens, and a floor stays in force after
    # it was turned off -- the one direction that matters for a security
    # setting.
    #
    # This only decides *whether* to rewrite. What a rewrite then keeps is the
    # caller's business, and callers differ: ensure_model_ingress drops every
    # higress.io annotation it did not expect, so nothing hand-added survives a
    # rewrite there whatever triggered it.
    compared_keys.update(tls_protocol_version_annotations)
    for key in compared_keys:
        if existing_metadata.annotations.get(key) != expected_metadata.annotations.get(
            key
        ):
            return False
    return True


def ingress_tls_equal(
    existing: Optional[k8s_client.V1IngressTLS],
    expected: Optional[k8s_client.V1IngressTLS],
) -> bool:
    if (existing is None) != (expected is None):
        return False
    if existing and expected:
        if len(existing) != len(expected):
            return False
        for etls, xtls in zip(existing, expected):
            # only compares hosts and secret_name for tls equal
            if getattr(etls, 'hosts', None) != getattr(xtls, 'hosts', None):
                return False
            if getattr(etls, 'secret_name', None) != getattr(xtls, 'secret_name', None):
                return False
    return True


def mcp_ingress_equal(
    existing: k8s_client.V1Ingress, expected: k8s_client.V1Ingress
) -> bool:
    if not higress_metadata_equal(
        existing_metadata=existing.metadata, expected_metadata=expected.metadata
    ):
        return False
    if existing.spec is None or expected.spec is None:
        return False
    if not ingress_tls_equal(
        existing=getattr(existing.spec, 'tls', None),
        expected=getattr(expected.spec, 'tls', None),
    ):
        return False
    if len(existing.spec.rules or []) != len(expected.spec.rules or []):
        return False

    for existing_rule, expected_rule in zip(
        existing.spec.rules or [], expected.spec.rules or []
    ):
        if getattr(existing_rule, 'host', None) != getattr(expected_rule, 'host', None):
            return False
        if existing_rule.http is None or expected_rule.http is None:
            return False
        if len(existing_rule.http.paths or []) != len(expected_rule.http.paths or []):
            return False
        for existing_path, expected_path in zip(
            existing_rule.http.paths or [], expected_rule.http.paths or []
        ):
            if existing_path.path != expected_path.path:
                return False
            if existing_path.path_type != expected_path.path_type:
                return False
            if existing_path.backend.resource != expected_path.backend.resource:
                return False
    return True


def scale_weight(weight_instance_pairs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Scale weights based on the least common multiple of counts to maintain proportionality.
    """
    counts = [count for _, count in weight_instance_pairs if count > 0]
    if not counts:
        return weight_instance_pairs
    lcm_count = math.lcm(*counts)
    scaled = [
        (weight * lcm_count // count if count > 0 else 0, count)
        for weight, count in weight_instance_pairs
    ]
    return scaled


def hamilton_calculate_weight(
    weight_instance_pairs: List[Tuple[int, int]],
    max_weight: Optional[int] = 0,
) -> List[int]:
    """
    hamilton_calculate_weight to allocate percentage based on weight and instance count.
    The total should be 100.

    :param weight_instance_pairs: weight and instance count pairs
    :type weight_instance_pairs: List[Tuple[int, int]]
    :return: list of percentage for instance
    :rtype: List[int]
    """
    weight_instance_pairs = scale_weight(weight_instance_pairs)
    instances_info = []
    for weight, instance_count in weight_instance_pairs:
        for _ in range(instance_count):
            instances_info.append({'weight': weight, 'group_weight': weight})
    total_weight = sum(max(info['weight'], max_weight) for info in instances_info)
    if total_weight == 0:
        return []
    for info in instances_info:
        weight = max(info['weight'], max_weight)
        info['exact_quota'] = weight * 100 / total_weight
        info['floor_quota'] = int(info['exact_quota'])
        info['remainder'] = info['exact_quota'] - info['floor_quota']

    total_floor = sum(info['floor_quota'] for info in instances_info)
    remaining_seats = 100 - total_floor
    sorted_instances = sorted(instances_info, key=lambda x: -x['remainder'])
    for i in range(remaining_seats):
        sorted_instances[i]['floor_quota'] += 1
    return [info['floor_quota'] for info in instances_info]


def model_instances_registry_list(
    model_instances: List[Union[ModelInstance, ModelInstancePublic]],
    workers: Optional[Dict[int, Worker]] = None,
    downstream_model_name: Optional[str] = None,
    include_draining: bool = False,
) -> DestinationTupleList:
    registries: DestinationTupleList = []
    for model_instance in model_instances:
        if get_model_instance_workloads(model_instance) is not None:
            endpoints = model_instance_endpoints(
                model_instance, include_draining=include_draining
            )
            instance_registries = []
            for endpoint in endpoints:
                worker = (workers or {}).get(endpoint.worker_id)
                if _owns_endpoint(
                    worker, model_instance, endpoint
                ) and maintenance_inference_path_unavailable(worker):
                    continue
                instance_registries.append(
                    model_instance_registry(
                        model_instance,
                        worker=worker,
                        endpoint=endpoint,
                        include_draining=include_draining,
                    )
                )
            # Maintenance withdraws only its API; invalid ownership or runtime
            # facts still withdraw the complete generation.
            if any(registry is None for registry in instance_registries):
                continue
        else:
            registry = model_instance_registry(
                model_instance,
                worker=(workers or {}).get(model_instance.worker_id),
            )
            instance_registries = [registry] if registry is not None else []
        registries.extend(
            (1, downstream_model_name or model_instance.model_name, registry)
            for registry in instance_registries
        )
    return registries


def _is_pending_tunnel_worker(worker: Optional[Worker]) -> bool:
    return (
        worker is not None
        and worker.deleted_at is None
        and worker.proxy_mode == ModelInstanceProxyModeEnum.TUNNEL
        and worker.get_proxy_address() is None
    )


def _pending_tunnel_workload_service_names(
    model_instance: Union[ModelInstance, ModelInstancePublic],
    workers: Optional[Dict[int, Worker]],
) -> Set[str]:
    endpoint_names: Set[str] = set()
    has_pending_tunnel = False
    endpoints = model_instance_endpoints(
        model_instance, include_draining=True
    ) or _prospective_model_instance_endpoints(model_instance)
    for endpoint in endpoints:
        worker = (workers or {}).get(endpoint.worker_id)
        owns_endpoint = _owns_endpoint(worker, model_instance, endpoint)
        if not owns_endpoint:
            return set()
        if _is_pending_tunnel_worker(worker):
            has_pending_tunnel = True
            endpoint_names.add(f"{endpoint.registry_name}.static")
            continue
        name = _prospective_registry_service_name(endpoint, workers)
        if name is None:
            return set()
        endpoint_names.add(name)
    return endpoint_names if has_pending_tunnel else set()


def pending_tunnel_service_names(
    model_instances: List[Union[ModelInstance, ModelInstancePublic]],
    workers: Optional[Dict[int, Worker]] = None,
) -> Set[str]:
    """Return service names for instances on TUNNEL workers whose tunnel
    proxy address is not yet populated.

    A worker restarting, entering maintenance, or disconnecting in tunnel mode
    can clear ``proxy_address`` while its instances are in any lifecycle state.
    Keeping the deployment's static service names in ai-proxy across that
    window avoids stripping upstream credential injection while routing
    transitions onto or off the tunnel proxy.
    """
    names: Set[str] = set()
    for model_instance in model_instances:
        if get_model_instance_workloads(model_instance) is not None:
            names.update(
                _pending_tunnel_workload_service_names(model_instance, workers)
            )
            continue
        worker = (workers or {}).get(model_instance.worker_id)
        if _is_pending_tunnel_worker(worker):
            names.add(f"{model_instance_prefix(model_instance)}.static")
    return names


_DESTINATION_ANNOTATION = "higress.io/destination"


@retry(
    retry=retry_if_exception(lambda e: isinstance(e, ApiException) and e.status == 409),
    stop=stop_after_attempt(5),
    wait=wait_random_exponential(multiplier=0.05, max=1),
    reraise=True,
)
async def add_model_ingress_destinations(
    ingress_name: str,
    namespace: str,
    destinations: DestinationTupleList,
    networking_api: k8s_client.NetworkingV1Api,
    only_if: Optional[Callable[[], Awaitable[bool]]] = None,
    retry_elsewhere: bool = False,
) -> bool:
    """Add the upstreams a route is about to name to its existing ingress,
    keeping the ones it names now. Returns whether the ingress was written.

    The gateway builds an upstream cluster only once an ingress refers to it
    (Higress ``onlyPushRouteCluster``), while the LB plugin picks a cluster
    by name from its own rule. A rule that names a new replica before the
    ingress does sends requests to a cluster that does not exist yet: an
    empty 503, ``cluster_not_found``. Called before the rule is written;
    ``ensure_model_ingress`` afterwards settles the exact list, so a
    replica that went away leaves the ingress only after the rule. The
    weights written here are even and do not route anything: the LB
    plugin's cluster_header choice displaces them. ``only_if`` is asked
    only when there is something to write, and nothing is written unless it
    holds.

    Without ``retry_elsewhere`` the same write takes that retry off the route,
    also when no upstream is missing: the rule may send requests to a backup
    that the ingress does not name. The retry is only ever added by
    ``ensure_model_ingress``, once nothing else is named any more.
    """
    async with hold_shared_object_lock("Ingress", namespace, ingress_name):
        try:
            existing: k8s_client.V1Ingress = (
                await networking_api.read_namespaced_ingress(
                    name=ingress_name, namespace=namespace
                )
            )
        except ApiException as e:
            if e.status == 404:
                return False
            raise
        metadata = existing.metadata or k8s_client.V1ObjectMeta()
        annotations = dict(metadata.annotations or {})
        current = [
            line.split(None, 1)[1].strip()
            for line in annotations.get(_DESTINATION_ANNOTATION, "").splitlines()
            if len(line.split(None, 1)) == 2
        ]
        wanted = [
            registry.get_service_name_with_port() for _, _, registry in destinations
        ]
        missing = [name for name in dict.fromkeys(wanted) if name not in current]
        loses_retry = not retry_elsewhere and any(
            annotations.get(key) == value for key, value in _RETRY_ELSEWHERE.items()
        )
        if not (missing or loses_retry) or (
            only_if is not None and not await only_if()
        ):
            return False
        if missing:
            names = list(dict.fromkeys(current + missing))
            percentages = hamilton_calculate_weight([(1, len(names))])
            annotations[_DESTINATION_ANNOTATION] = "\n".join(
                f"{percentage}% {name}" for percentage, name in zip(percentages, names)
            )
        if loses_retry:
            for key in _RETRY_ELSEWHERE:
                annotations.pop(key, None)
            annotations[_RETRY_ANNOTATION] = _RETRY_BEFORE_SENDING
            annotations[_RETRIES_ANNOTATION] = _RETRIES
        metadata.annotations = annotations
        existing.metadata = metadata
        await networking_api.replace_namespaced_ingress(
            name=ingress_name, namespace=namespace, body=existing
        )
        logger.info(
            f"Prepared model ingress {ingress_name} for its LB rule, "
            f"added upstreams: {', '.join(missing) or 'none'}"
        )
        return True


def _prospective_model_instance_endpoints(
    model_instance: Union[ModelInstance, ModelInstancePublic],
) -> List[ModelInstanceEndpoint]:
    """Endpoints a managed instance will publish once it is RUNNING.

    Mirrors ``model_instance_endpoints`` without its readiness gate: the
    identity depends on the manifest's ids and allocated API ports, so it is
    stable while the generation is still starting.
    """
    workloads = get_model_instance_workloads(model_instance)
    if not workloads:
        return []
    component = workloads[0].component
    if component is not None:
        if component.kind == "vllm_hybrid":
            return [
                ModelInstanceEndpoint(
                    model_instance.model_id,
                    model_instance.id,
                    workload.worker_id,
                    workload.component.api_port,
                    component="vllm_hybrid",
                )
                for workload in workloads
                if workload.component is not None
                and workload.component.api_port is not None
            ]
        smg = next(
            (
                workload.component
                for workload in workloads
                if workload.component is not None
                and workload.component.kind == "sglang_smg"
            ),
            None,
        )
        if smg is not None and smg.api_port is not None:
            return [
                ModelInstanceEndpoint(
                    model_instance.model_id,
                    model_instance.id,
                    model_instance.worker_id,
                    smg.api_port,
                    component="sglang_smg",
                )
            ]
        return []
    endpoints = []
    for workload in workloads:
        for placement in workload.dp_rank_placements:
            if placement.node_rank == 0 and placement.api_port is not None:
                endpoints.append(
                    ModelInstanceEndpoint(
                        model_instance.model_id,
                        model_instance.id,
                        workload.worker_id,
                        placement.api_port,
                        dp_rank=placement.dp_rank,
                    )
                )
    return endpoints


def _prospective_registry_service_name(
    endpoint: ModelInstanceEndpoint,
    workers: Optional[Dict[int, Worker]],
) -> Optional[str]:
    """Resolve an endpoint's ai-proxy service name from its worker's proxy identity.

    Retains service names across maintenance and disconnected tunnel states so
    ai-proxy does not strip upstream credentials during withdrawal or recovery.
    """
    worker = (workers or {}).get(endpoint.worker_id)
    if worker is None or worker.deleted_at is not None:
        return None
    name = endpoint.registry_name
    if worker.proxy_mode == ModelInstanceProxyModeEnum.TUNNEL:
        return f"{name}.static"
    if worker.proxy_mode == ModelInstanceProxyModeEnum.WORKER:
        registry = _worker_reserve_proxy_registry(worker, name)
        return registry.get_service_name() if registry is not None else None
    address = worker.advertise_address or worker.ip
    if not _is_valid_worker_endpoint(address, endpoint.port):
        return None
    return f"{name}.{'static' if is_ipaddress(address) else 'dns'}"


def _legacy_ai_proxy_service_name(
    model_instance: Union[ModelInstance, ModelInstancePublic],
    workers: Optional[Dict[int, Worker]] = None,
) -> Optional[str]:
    """Resolve a legacy instance's ai-proxy service name.

    Retains credentials across maintenance, disconnected tunnels, and
    pre-port scheduling or initialization states while preserving host and
    port security validation.
    """
    worker = (
        (workers or {}).get(model_instance.worker_id)
        if model_instance.worker_id is not None
        else None
    )
    if worker is not None and worker.deleted_at is not None:
        worker = None
    name = model_instance_prefix(model_instance)
    if worker is not None:
        if worker.proxy_mode == ModelInstanceProxyModeEnum.TUNNEL:
            return f"{name}.static"
        if worker.proxy_mode == ModelInstanceProxyModeEnum.WORKER:
            registry = _worker_reserve_proxy_registry(worker, name)
            if registry is not None:
                return registry.get_service_name()
            address = worker.advertise_address or worker.ip
            if worker.port is None and _is_valid_worker_address(address):
                return f"{name}.{'static' if is_ipaddress(address) else 'dns'}"
            return None
    address = model_instance.worker_advertise_address or model_instance.worker_ip
    if not address and worker is not None:
        address = worker.advertise_address or worker.ip
    if model_instance.port is not None:
        if not _is_valid_worker_endpoint(address, model_instance.port):
            return None
    elif not _is_valid_worker_address(address):
        return None
    return f"{name}.{'static' if is_ipaddress(address) else 'dns'}"


def prospective_model_instance_service_names(
    model_instances: List[Union[ModelInstance, ModelInstancePublic]],
    workers: Optional[Dict[int, Worker]] = None,
) -> Set[str]:
    """Service names a managed instance will publish once it is RUNNING.

    ``model_instance_endpoints`` withdraws the whole generation until it is
    RUNNING and ready, which is the rule ingress destinations need. The
    service names themselves depend only on the manifest's ids and allocated
    API ports, so ai-proxy can attach the upstream credential before routing
    arrives. Legacy instances are left to the registry path, where an address
    is what makes the name resolvable.
    """
    names: Set[str] = set()
    for model_instance in model_instances:
        for endpoint in _prospective_model_instance_endpoints(model_instance):
            name = _prospective_registry_service_name(endpoint, workers)
            if name is not None:
                names.add(name)
    return names


def model_instances_ai_proxy_service_names(
    model_instances: List[Union[ModelInstance, ModelInstancePublic]],
    workers: Optional[Dict[int, Worker]] = None,
) -> Set[str]:
    """Resolve all ai-proxy service names for a deployment's instances.

    Unlike ``model_instances_registry_list`` (which governs live routing and
    McpBridge upstreams), this retains service names across maintenance,
    disconnected tunnel workers, draining teardown, and pre-port legacy
    initialization so upstream credential injection is not stripped while
    requests may still reach or begin reaching an instance.
    """
    names: Set[str] = set()
    for model_instance in model_instances:
        if get_model_instance_workloads(model_instance) is not None:
            endpoints = list(_prospective_model_instance_endpoints(model_instance))
            seen_keys = {
                (endpoint.worker_id, endpoint.registry_name) for endpoint in endpoints
            }
            for endpoint in model_instance_endpoints(
                model_instance, include_draining=True
            ):
                key = (endpoint.worker_id, endpoint.registry_name)
                if key not in seen_keys:
                    endpoints.append(endpoint)
                    seen_keys.add(key)
            for endpoint in endpoints:
                service_name = _prospective_registry_service_name(endpoint, workers)
                if service_name is not None:
                    names.add(service_name)
            continue
        service_name = _legacy_ai_proxy_service_name(model_instance, workers)
        if service_name is not None:
            names.add(service_name)
    return names


@retry(stop=stop_after_attempt(5), wait=wait_fixed(2))
async def ensure_model_ingress(
    ingress_name: str,
    ingress_class_name: str,
    route_name: str,
    namespace: str,
    destinations: DestinationTupleList,
    event_type: EventType,
    networking_api: k8s_client.NetworkingV1Api,
    included_generic_route: Optional[bool] = False,
    included_proxy_route: Optional[bool] = False,
    extra_annotations: Optional[Dict[str, str]] = None,
    retry_elsewhere: bool = False,
):
    """
    Ensure the model ingress resource in Kubernetes matches the desired state.

    Parameters:
        ingress_name (str): The name of the ingress resource.
        namespace (str): The Kubernetes namespace for the ingress resource.
        destinations (DestinationTupleList): Weighted list of MCP Bridge registries for traffic routing.
        route_name (str): The name of the model route for which ingress is managed.
        event_type (EventType): The event type (CREATED, UPDATED, DELETED) triggering reconciliation.
        networking_api (k8s_client.NetworkingV1Api): The Kubernetes networking API client.
        hostname (Optional[str]): The external hostname for ingress routing.
        tls_secret_name (Optional[str]): TLS secret name for HTTPS ingress.
        included_generic_route (bool): Whether to include a generic '/' route for fallback traffic. Used in worker gateway.
        included_proxy_route (bool): Whether to include a proxy route for model traffic (e.g., /model/proxy/{model_name}). Used in server gateway.
        retry_elsewhere (bool): Whether another Server may take what one that stops hands back.
    """
    async with hold_shared_object_lock("Ingress", namespace, ingress_name):
        if event_type == EventType.DELETED or not destinations:
            try:
                await networking_api.delete_namespaced_ingress(
                    name=ingress_name, namespace=namespace
                )
                logger.info(
                    f"Deleted model ingress {ingress_name} for model route {route_name}"
                )
            except ApiException as e:
                if e.status != 404:
                    logger.error(f"Failed to delete ingress {ingress_name}: {e}")
            return

        expected_destinations = '\n'.join(
            [
                f"{persentage}% {registry.get_service_name_with_port()}"
                for persentage, _, registry in destinations
            ]
        )
        try:
            existing_ingress: Optional[k8s_client.V1Ingress] = (
                await networking_api.read_namespaced_ingress(
                    name=ingress_name, namespace=namespace
                )
            )
        except ApiException as e:
            if e.status != 404:
                logger.error(f"Failed to get ingress {ingress_name}: {e}")
                return
            existing_ingress = None
        anchor = await mirror_from_anchor_ingress(
            network_v1_client=networking_api,
            gateway_namespace=namespace,
            target_ingress_name=GATEWAY_MIRROR_INGRESS_NAME,
        )
        hostname, tls = anchor.hostname, anchor.tls
        expected_ingress = generate_model_ingress(
            ingress_name=ingress_name,
            route_name=route_name,
            namespace=namespace,
            destinations=expected_destinations,
            hostname=hostname,
            tls=tls,
            included_generic_route=included_generic_route,
            included_proxy_route=included_proxy_route,
            extra_annotations=extra_annotations,
            ingress_class_name=ingress_class_name,
            tls_protocol_annotations=anchor.tls_protocol_annotations,
            retry_elsewhere=retry_elsewhere,
        )

        if existing_ingress is None:
            await networking_api.create_namespaced_ingress(
                namespace=namespace,
                body=expected_ingress,
            )
            logger.info(
                f"Created model ingress {ingress_name} for model route {route_name}"
            )
        else:
            is_equal = mcp_ingress_equal(
                existing=existing_ingress, expected=expected_ingress
            )
            if not is_equal:
                existing_ingress.spec = expected_ingress.spec
                metadata = existing_ingress.metadata or k8s_client.V1ObjectMeta()
                metadata.annotations = metadata.annotations or {}
                expected_higress_keys = set()
                for key, value in (expected_ingress.metadata.annotations or {}).items():
                    if key.startswith("higress.io"):
                        metadata.annotations[key] = value
                        expected_higress_keys.add(key)
                to_delete = [
                    key
                    for key in metadata.annotations.keys()
                    if key.startswith("higress.io") and key not in expected_higress_keys
                ]
                for key in to_delete:
                    del metadata.annotations[key]

                await networking_api.replace_namespaced_ingress(
                    name=ingress_name,
                    namespace=namespace,
                    body=existing_ingress,
                )
                logger.info(
                    f"Updated model ingress {ingress_name} for model route {route_name}"
                )


def _comparable_wasm_plugin_spec(spec: Optional[WasmPluginSpec]) -> Dict[str, Any]:
    """A spec as the gateway stores it, for telling whether a write changes it.

    The gateway drops an empty ``matchRules`` list when it stores the CR, so
    a spec rendered with no route rules never compares equal to the one read
    back. Treated as different, every reconcile rewrote the CR unchanged, and
    each rewrite made the gateway push its configuration again.
    """
    dumped = spec.model_dump(exclude_none=True) if spec else {}
    if dumped.get("matchRules") == []:
        dumped.pop("matchRules")
    return dumped


def _prepare_wasm_plugin_action(
    data: Optional[Dict[str, Any]],
    name: str,
    namespace: str,
    spec_diff: Callable[[Optional[WasmPluginSpec]], WasmPluginSpec],
    labels: Dict[str, str],
) -> Tuple[Literal["noop", "create", "edit"], Optional[WasmPlugin]]:
    """Validate, diff, and compare a WasmPlugin spec off the event loop."""
    current_plugin = WasmPlugin.model_validate(data) if data is not None else None
    current_spec = getattr(current_plugin, "spec", None)
    expected = spec_diff(copy.deepcopy(current_spec))
    if expected is None:
        return "noop", None
    if current_plugin is None:
        return (
            "create",
            WasmPlugin(
                metadata={
                    "name": name,
                    "namespace": namespace,
                    "labels": labels,
                },
                spec=expected,
            ),
        )
    if match_labels(current_plugin.metadata.get("labels", {}), labels):
        comparable_current = _comparable_wasm_plugin_spec(current_plugin.spec)
        comparable_expected = _comparable_wasm_plugin_spec(expected)
        if comparable_current != comparable_expected:
            current_plugin.spec = expected
            return "edit", current_plugin
    return "noop", None


@retry(stop=stop_after_attempt(5), wait=wait_fixed(2), reraise=True)
async def ensure_wasm_plugin(
    api: ExtensionsHigressIoV1Api,
    name: str,
    namespace: str,
    spec_diff: Callable[[Optional[WasmPluginSpec]], WasmPluginSpec],
    extra_labels: Optional[Dict[str, str]] = None,
):
    """Create or edit a WasmPlugin so that it matches what ``spec_diff`` renders.

    Many callers own a share of the same object, so a write is a
    read-modify-write of everybody's entries. The API server built into the
    all-in-one image accepts several writes of the same revision when they
    arrive together, and all but one of them are lost. Writers of this process
    therefore take turns, from the first read on. A write carries the revision
    that was read, so one of another process in between is refused with 409 and
    the retry starts over from what that process wrote. Two that arrive in the
    same moment are not refused, so every write is looked up once more and
    repeated if it is gone.
    """
    labels = copy.deepcopy(managed_labels)
    if extra_labels:
        labels.update(extra_labels)

    async def read() -> Optional[Dict[str, Any]]:
        try:
            return await api.get_wasmplugin(namespace=namespace, name=name)
        except ApiException as e:
            if e.status != 404:
                raise
            return None

    async def prepare(data: Optional[Dict[str, Any]]):
        return await asyncio.to_thread(
            _prepare_wasm_plugin_action, data, name, namespace, spec_diff, labels
        )

    async def confirm(written: Any):
        # Two writes of the same moment end up with the same new revision, so
        # only the content tells which of them was kept.
        if not isinstance(written, dict):
            return
        stored = await read()
        if stored is not None and stored == written:
            return
        if (await prepare(stored))[0] != "noop":
            raise RuntimeError(f"Another write replaced the one of WasmPlugin {name}")

    async with hold_shared_object_lock(WASM_PLUGIN_KIND, namespace, name):
        action, body = await prepare(await read())
        if action == "create" and body is not None:
            written = await api.create_wasmplugin(
                namespace=namespace,
                body=body,
            )
            await confirm(written)
            logger.info(f"Created WasmPlugin {name} in namespace {namespace}.")
        elif action == "edit" and body is not None:
            written = await api.edit_wasmplugin(
                namespace=namespace,
                name=name,
                body=body,
            )
            await confirm(written)
            logger.info(f"Updated WasmPlugin {name} in namespace {namespace}.")


async def cleanup_model_mapper(
    namespace: str,
    expected_ingresses: List[str],
    config: Optional[k8s_client.Configuration] = None,
    extra_labels: Optional[Dict[str, str]] = None,
    api: Optional[ExtensionsHigressIoV1Api] = None,
):
    """Prune mapper-CR match rules to those referencing ``expected_ingresses``.

    Pass ``api`` from a periodic caller to reuse its client; the ad-hoc
    one built from ``config`` is scoped to the call.
    """
    if api is not None:
        await _cleanup_model_mapper_rules(
            api, namespace, expected_ingresses, extra_labels
        )
        return
    async with k8s_client.ApiClient(config) as client:
        await _cleanup_model_mapper_rules(
            ExtensionsHigressIoV1Api(client),
            namespace,
            expected_ingresses,
            extra_labels,
        )


async def _cleanup_model_mapper_rules(
    api: ExtensionsHigressIoV1Api,
    namespace: str,
    expected_ingresses: List[str],
    extra_labels: Optional[Dict[str, str]],
):
    labels = copy.deepcopy(managed_labels)
    if extra_labels:
        labels.update(extra_labels)

    def spec_diff(current_spec: Optional[WasmPluginSpec]) -> WasmPluginSpec:
        if current_spec is None:
            return current_spec
        to_keep_rules: List[WasmPluginMatchRule] = []
        for rule in current_spec.matchRules or []:
            if any(ingress in expected_ingresses for ingress in rule.ingress):
                to_keep_rules.append(rule)
            else:
                logger.info(
                    f"Removing rule with ingress {rule.ingress} from model mapper plugin as it is not in expected ingresses."
                )
        to_keep_rules.sort(key=lambda r: r.ingress[0] if r.ingress else "")
        current_spec.matchRules = to_keep_rules
        return current_spec

    await ensure_wasm_plugin(
        api=api,
        name=gpustack_model_mapper_name,
        namespace=namespace,
        spec_diff=spec_diff,
        extra_labels=extra_labels,
    )


async def cleanup_ingresses(
    namespace: str,
    expected_names: List[str],
    config: k8s_client.Configuration,
    cleanup_prefix: str,
    reason: str = "orphaned",
    networking_api: Optional[k8s_client.NetworkingV1Api] = None,
):
    """Delete managed ingresses under ``cleanup_prefix`` not in ``expected_names``.

    Pass ``networking_api`` from a periodic caller to reuse its client;
    the ad-hoc one built from ``config`` is scoped to the call so a
    one-shot caller does not leak an unclosed session.
    """
    if networking_api is not None:
        await _cleanup_managed_ingresses(
            networking_api, namespace, expected_names, cleanup_prefix, reason
        )
        return
    async with k8s_client.ApiClient(config) as client:
        await _cleanup_managed_ingresses(
            k8s_client.NetworkingV1Api(client),
            namespace,
            expected_names,
            cleanup_prefix,
            reason,
        )


async def _cleanup_managed_ingresses(
    networking_api: k8s_client.NetworkingV1Api,
    namespace: str,
    expected_names: List[str],
    cleanup_prefix: str,
    reason: str,
):
    try:
        # Use label selector to filter only managed ingresses
        label_selector = ','.join([f"{k}={v}" for k, v in managed_labels.items()])
        ingresses = await networking_api.list_namespaced_ingress(
            namespace=namespace,
            label_selector=label_selector,
        )
        for ingress in ingresses.items:
            # name must be not None due to label selector
            name: str = ingress.metadata.name
            if name in expected_names or not name.startswith(cleanup_prefix):
                continue
            await networking_api.delete_namespaced_ingress(
                name=name, namespace=namespace
            )
            logger.info(
                f"Deleted {reason} model ingress {name} in namespace {namespace}."
            )
    except Exception as e:
        logger.error(f"Error cleaning up {reason} model ingresses: {e}")


async def ensure_model_mcp_bridge(
    event_type: EventType,
    model_id: int,
    model_instances: List[Union[ModelInstance, ModelInstancePublic]],
    networking_higress_api: NetworkingHigressIoV1Api,
    namespace: str,
    cluster_id: int,
    workers: Optional[Dict[int, Worker]] = None,
    extra_registries: Optional[List[McpBridgeRegistry]] = None,
) -> List[McpBridgeRegistry]:
    desired_registry: List[McpBridgeRegistry] = []
    to_delete_prefix: Optional[str] = model_prefix(model_id)
    if event_type != EventType.DELETED:
        desired_registry = [
            registry
            for _, _, registry in model_instances_registry_list(
                model_instances, workers, include_draining=True
            )
        ] + list(extra_registries or [])
    await ensure_mcp_bridge(
        client=networking_higress_api,
        namespace=namespace,
        mcp_bridge_name=model_mcp_bridge_name(cluster_id),
        desired_registries=desired_registry,
        to_delete_prefix=to_delete_prefix,
    )
    return desired_registry


@dataclass
class AnchorIngressSettings:
    """What a generated LLM-route Ingress copies off the anchor Ingress.

    The anchor is the entrypoint Ingress named by
    ``GPUSTACK_GATEWAY_MIRROR_INGRESS_NAME`` -- written by this server outside
    in-cluster mode, by the helm chart within it. Everything here describes the
    TLS listener the generated routes end up sharing with it, which is why it is
    mirrored rather than configured twice.
    """

    hostname: Optional[str] = None
    tls: Optional[List[V1IngressTLS]] = None
    tls_protocol_annotations: Dict[str, str] = dataclass_field(default_factory=dict)
    # One entry per rule of the anchor, None for a rule without a host: the
    # exact set of hosts (and host-less rules) a sibling Ingress has to serve
    # to shadow the anchor on one path without widening what the anchor exposes.
    hosts: List[Optional[str]] = dataclass_field(default_factory=list)


async def mirror_from_anchor_ingress(
    network_v1_client: k8s_client.NetworkingV1Api,
    gateway_namespace: str,
    target_ingress_name: str,
) -> AnchorIngressSettings:
    """
    Read the listener settings a generated ingress has to match from the anchor.

    Parameters:
        network_v1_client (k8s_client.NetworkingV1Api): The Kubernetes networking API client.
        gateway_namespace (str): The namespace where the gateway ingress resides.
        target_ingress_name (str): The name of the anchor ingress to mirror from.

    Returns:
        AnchorIngressSettings: hostname, TLS secret and TLS protocol bounds.
        Empty when the anchor does not exist.
    """
    try:
        ingress: k8s_client.V1Ingress = await network_v1_client.read_namespaced_ingress(
            name=target_ingress_name, namespace=gateway_namespace
        )
    except ApiException as e:
        if e.status == 404:
            logger.warning(
                f"Target ingress {target_ingress_name} not found in namespace {gateway_namespace} for TLS mirroring."
            )
            return AnchorIngressSettings()
        else:
            raise

    # ``metadata`` and ``spec`` are both optional on V1Ingress. Anything the API
    # server hands back has them, so this is not a case anyone should hit -- but
    # reading through them unguarded means one malformed object raises inside
    # every model-route reconcile instead of mirroring nothing, and the anchor is
    # read on each one.
    metadata = getattr(ingress, 'metadata', None)
    spec = getattr(ingress, 'spec', None)
    tls = getattr(spec, 'tls', None)
    hostname = None
    hosts: List[Optional[str]] = []
    for rule in getattr(spec, 'rules', None) or []:
        hosts.append(getattr(rule, 'host', None))
        if rule.host and hostname is None:
            hostname = rule.host
    anchor_annotations = getattr(metadata, 'annotations', None) or {}
    tls_protocol_annotations = {
        key: anchor_annotations[key]
        for key in tls_protocol_version_annotations
        if anchor_annotations.get(key)
    }
    return AnchorIngressSettings(
        hostname=hostname,
        tls=tls,
        tls_protocol_annotations=tls_protocol_annotations,
        hosts=hosts,
    )


# The server's /v2 API route: a sibling of the anchor Ingress on one path, so
# the gateway builds that route's filter chain without the inference Wasm
# plugins.
#
# Every Worker watch stream to the server rides the anchor's ``/`` route, and
# Envoy creates a context per request in every Wasm plugin in the chain. A
# context pins the VM generation it was created in, and Higress' proactive
# rebuild refuses to reclaim a generation that still has a live context -- so
# for as long as the stream stays open, that worker thread's old VMs pile up.
# A route-level ``FilterConfig{disabled: true}`` keeps a plugin out of the
# chain entirely: no context, nothing pinned. Higress 2.2.8 (Envoy 1.36) is
# the first release whose gateway honors it; older builds carry the field but
# were never verified to act on it.
API_ROUTE_PATH = "/v2"
API_INGRESS_SUFFIX = "-api"
API_ENVOYFILTER_SUFFIX = "-disable-wasm"
MINIMUM_HIGRESS_VERSION = (2, 2, 8)
# The label the Higress chart stamps on everything it deploys.
HIGRESS_VERSION_LABEL = "app.kubernetes.io/version"
# The plugins the /v2 route keeps. ext-auth answers for the gateway token and
# API keys, and the header transformer strips the identity headers a client
# must never be able to assert. The MCP provider is kept too: its source is
# not in this repository, so "inert on /v2" could not be verified here, and
# one more context is the cheaper mistake. Every other plugin the server
# publishes is inert on /v2 (it matches model-route paths) and costs a context
# per request for nothing. Literals, because ext_auth imports this module;
# tests pin the two to the names the plugin builders return.
WATCH_ISOLATION_RETAINED_PLUGINS = frozenset(
    {"gpustack-llm-ext-auth", "gpustack-header-transformer", "gpustack-mcp-provider"}
)


def api_ingress_name() -> str:
    return f"{GATEWAY_MIRROR_INGRESS_NAME}{API_INGRESS_SUFFIX}"


def api_envoyfilter_name() -> str:
    return f"{api_ingress_name()}{API_ENVOYFILTER_SUFFIX}"


def api_route_name(cfg: Config) -> str:
    """The Istio route name of the /v2 Ingress: namespaced when the Ingress
    lives outside the gateway's namespace, bare otherwise (Higress qualifies
    an Ingress name with its namespace only in the former case)."""
    if cfg.get_namespace() == cfg.gateway_namespace:
        return api_ingress_name()
    return f"{cfg.get_namespace()}/{api_ingress_name()}"


def disableable_watch_isolation_plugins(plugin_names: Iterable[str]) -> List[str]:
    """The published WasmPlugin resource names the /v2 route turns off.

    ``plugin_names`` are the resource names the server publishes (not the
    manifest names), so the mapping from one to the other -- ext-auth and the
    router are published under different names than their modules -- has
    already happened. Sorted, so the EnvoyFilter spec is the same whatever
    order the publication pass produced.
    """
    return sorted(
        {name for name in plugin_names if name not in WATCH_ISOLATION_RETAINED_PLUGINS}
    )


def parse_higress_version(value: Optional[str]) -> Optional[Tuple[int, int, int]]:
    """``2.2.8`` or ``v2.2.8`` as ``(2, 2, 8)``; None for anything else.

    A pre-release or build suffix (``2.2.8-rc.1``) is accepted and ignored.
    """
    if not value:
        return None
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(?:[-+][0-9A-Za-z.-]+)?", value.strip())
    if match is None:
        return None
    return (int(match[1]), int(match[2]), int(match[3]))


def higress_supports_watch_isolation(version: str) -> bool:
    parsed = parse_higress_version(version)
    return parsed is not None and parsed >= MINIMUM_HIGRESS_VERSION


def generate_api_ingress(
    name: str,
    namespace: str,
    registry: McpBridgeRegistry,
    ingress_class_name: str,
    hosts: List[Optional[str]],
    tls: Optional[List[V1IngressTLS]],
    tls_protocol_annotations: Mapping[str, str],
) -> k8s_client.V1Ingress:
    """The /v2 Ingress: one ``Prefix`` rule per rule of the anchor.

    Higress turns ``pathType: Prefix`` on a path other than ``/`` into an exact
    match on the path plus a prefix match on ``<path>/``, so ``/v2`` covers
    ``/v2`` and ``/v2/...`` and leaves ``/v2x`` to the anchor. Being longer,
    it wins over the anchor's ``/`` route.

    The backend and the ``higress.io/destination`` annotation are the anchor's
    own McpBridge route, so both Ingresses deliver to the same place and differ
    only in the filter chain. Hosts, TLS and the TLS protocol bounds are the
    anchor's, read off it by the caller: the two share a listener.
    """
    if not hosts:
        raise ValueError("hosts must not be empty")
    annotations = {
        "higress.io/destination": registry.get_service_name_with_port(),
        "higress.io/ignore-path-case": "false",
        **tls_protocol_annotations,
    }
    rules = [
        k8s_client.V1IngressRule(
            host=host,
            http=k8s_client.V1HTTPIngressRuleValue(
                paths=[
                    k8s_client.V1HTTPIngressPath(
                        path=API_ROUTE_PATH,
                        path_type="Prefix",
                        backend=k8s_client.V1IngressBackend(
                            resource=get_default_mcpbridge_ref()
                        ),
                    )
                ]
            ),
        )
        for host in hosts
    ]
    return k8s_client.V1Ingress(
        metadata=k8s_client.V1ObjectMeta(
            name=name,
            namespace=namespace,
            annotations=annotations,
            labels=managed_labels,
        ),
        spec=k8s_client.V1IngressSpec(
            ingress_class_name=ingress_class_name,
            rules=rules,
            tls=tls,
        ),
    )


def get_expected_match_list(
    route_name: str,
    ingress_prefix: str,
    ingress_name: str,
    fallback_model_name_to_registries: Dict[str, List[str]],
    model_name_to_registries: Optional[Dict[str, List[str]]] = None,
) -> List[WasmPluginMatchRule]:
    """Match rules the mapper sync owns: fallback traffic always, and —
    when ``model_name_to_registries`` is passed (the route is not using
    LB, either because the LB module is unavailable or the route opted
    out) — the legacy main-path model rewrite. With LB active on the
    route the main-path rewrite is the LB rule's job: its candidates
    carry one model name per cluster, which a route-name-keyed
    ``modelMapping`` cannot express when a single upstream serves several
    models and the rewrite must follow the LB selection."""
    match_list: List[WasmPluginMatchRule] = []
    ingress_name = f"{ingress_prefix}{ingress_name}"
    for model_name, service_names in (model_name_to_registries or {}).items():
        if route_name == model_name:
            # Skip self mapping
            continue
        # LB is not active for this route, so the legacy per-route
        # main-path rewrite keeps the upstream model name correct.
        match_list.append(
            WasmPluginMatchRule(
                config={"modelMapping": {route_name: model_name}},
                ingress=[ingress_name],
                configDisable=False,
                service=service_names,
            )
        )
    for model_name, service_names in fallback_model_name_to_registries.items():
        if route_name == model_name:
            # Skip self mapping
            continue
        # the fallback mapping should include both normal ingress and fallback ingress
        # as the normal ingress may not exist when only fallback model is set
        fallback_name = fallback_ingress_name(ingress_name)
        config = {"modelMapping": {route_name: model_name}}
        match_list.append(
            WasmPluginMatchRule(
                config=config,
                ingress=[ingress_name, fallback_name],
                configDisable=False,
                service=service_names,
            )
        )
    return match_list


def higress_http_header_matcher(
    operator: Literal["exact", "regex", "prefix"],
    header_key: str,
    header_value: str,
) -> Dict[str, str]:
    header_matcher = "match-header"
    return {
        f"higress.io/{operator}-{header_matcher}-{header_key}": header_value,
    }


async def cleanup_fallback_filters(
    namespace: str,
    expected_names: List[str],
    cleanup_prefix: str,
    reason: str = "orphaned",
    networking_istio_api: Optional[NetworkingIstioIoV1Alpha3Api] = None,
    k8s_config: Optional[k8s_client.Configuration] = None,
):
    if networking_istio_api is None:
        if k8s_config is None:
            raise ValueError(
                "Either networking_istio_api or k8s_config must be provided."
            )
        networking_istio_api = NetworkingIstioIoV1Alpha3Api(
            k8s_client.ApiClient(k8s_config)
        )
    try:
        label_selector = ','.join([f"{k}={v}" for k, v in managed_labels.items()])
        filters = await networking_istio_api.list_envoyfilters(
            namespace=namespace,
            label_selector=label_selector,
        )
        items: List[Dict[str, Any]] = filters.get('items', [])
        for filter_item in items:
            # name must be not None due to label selector
            name = filter_item.get("metadata", {}).get("name", None)
            if (
                name is None
                or name in expected_names
                or not name.startswith(cleanup_prefix)
            ):
                continue
            await networking_istio_api.delete_envoyfilter(
                name=name, namespace=namespace
            )
            logger.info(
                f"Deleted {reason} EnvoyFilter {name} in namespace {namespace}."
            )
    except Exception as e:
        logger.error(f"Error cleaning up {reason} EnvoyFilters: {e}")


async def cleanup_orphaned_fallback_filters(
    resource_namespace: str,
    gateway_namespace: str,
    expected_names: List[str],
    networking_istio_api: Optional[NetworkingIstioIoV1Alpha3Api] = None,
    k8s_config: Optional[k8s_client.Configuration] = None,
):
    """Prune the route fallback and LB filters no live route owns.

    ``expected_names`` are the ingress names of the live routes. The filters
    belong in the gateway namespace, the only one where they apply to the
    gateway workload, so any fallback filter found in a separate resource
    namespace is an orphan whatever its name.
    """
    expected_by_namespace = {gateway_namespace: expected_names}
    if resource_namespace != gateway_namespace:
        expected_by_namespace[resource_namespace] = []
    for namespace, expected in expected_by_namespace.items():
        await cleanup_fallback_filters(
            namespace=namespace,
            expected_names=expected,
            cleanup_prefix=model_route_ingress_prefix,
            reason="orphaned",
            networking_istio_api=networking_istio_api,
            k8s_config=k8s_config,
        )
    await cleanup_fallback_filters(
        namespace=gateway_namespace,
        expected_names=[f"{lb_envoy_filter_prefix}{name}" for name in expected_names],
        cleanup_prefix=f"{lb_envoy_filter_prefix}{model_route_ingress_prefix}",
        reason="orphaned",
        networking_istio_api=networking_istio_api,
        k8s_config=k8s_config,
    )


internal_headers_filter_name = "gpustack-internal-headers"


@retry(stop=stop_after_attempt(5), wait=wait_fixed(2), reraise=True)
async def ensure_internal_headers_filter(
    namespace: str, networking_istio_api: NetworkingIstioIoV1Alpha3Api
) -> bool:
    """Have the gateway drop its own internal headers from clients' requests.

    Returns:
        Whether it does. The gateway may not know EnvoyFilters yet, or not yet
        let GPUStack write them.
    """
    name = internal_headers_filter_name
    expected = get_internal_headers_envoyfilter(name, namespace, {**managed_labels})
    try:
        await networking_istio_api.create_envoyfilter(namespace, expected)
        return True
    except ApiException as e:
        if e.status in (403, 404):
            return False
        if e.status != 409:
            raise
    existing = EnvoyFilter.model_validate(
        await networking_istio_api.get_envoyfilter(namespace, name)
    )
    if existing.spec != expected.spec:
        existing.spec = expected.spec
        await networking_istio_api.edit_envoyfilter(namespace, name, existing)
    return True


@retry(stop=stop_after_attempt(5), wait=wait_fixed(2))
async def ensure_fallback_filter(
    event_type: EventType,
    ingress_name: str,
    namespace: str,
    networking_istio_api: NetworkingIstioIoV1Alpha3Api,
    fallback_status_codes: Optional[List[str]] = None,
    route_name: Optional[str] = None,
):
    """Ensure the per-route fallback redirect EnvoyFilter of the legacy
    (non-LB) fallback path, named after the route itself.

    An LB route does not use it: its redirect policy rides the LB
    reconciler's ``gpustack-lb-<route>`` filter, and the fallback plugin
    calls this with ``DELETED`` to remove the legacy CR (the cleanup matches
    every managed filter named after the route; the LB filter's prefix keeps
    it out of that set).

    ``namespace`` is the gateway's: an EnvoyFilter only applies to workloads
    in its own namespace. ``route_name`` is the Istio route name to match,
    namespace-qualified when the ingress lives outside the gateway namespace.
    """
    if event_type == EventType.DELETED:
        try:
            found = EnvoyFilter.model_validate(
                await networking_istio_api.get_envoyfilter(
                    namespace=namespace, name=ingress_name
                )
            )
            if not match_labels((found.metadata or {}).get("labels"), managed_labels):
                return
            await networking_istio_api.delete_envoyfilter(
                name=ingress_name, namespace=namespace
            )
            logger.info(
                f"Deleted event deleted fallback filter {ingress_name} in namespace {namespace}."
            )
        except ApiException as e:
            if e.status != 404:
                raise
        return
    existing_filter = None
    try:
        filter_dict = await networking_istio_api.get_envoyfilter(
            namespace=namespace, name=ingress_name
        )
        existing_filter = EnvoyFilter.model_validate(filter_dict)
    except ApiException as e:
        if e.status != 404:
            raise
    except Exception as e:
        raise e
    expected_filter = get_ingress_fallback_envoyfilter(
        ingress_name=ingress_name,
        namespace=namespace,
        labels={**managed_labels},
        extra_req_headers={
            gpustack_fallback_path_header: f'%REQ({gpustack_original_path_header.upper()})%'
        },
        fallback_status_codes=fallback_status_codes,
        route_name=route_name,
    )
    if existing_filter is None:
        await networking_istio_api.create_envoyfilter(
            namespace=namespace,
            body=expected_filter,
        )
        logger.info(
            f"Created fallback EnvoyFilter {ingress_name} in namespace {namespace}."
        )
    else:
        existing_spec_dict = existing_filter.spec.model_dump(exclude_none=True)
        expected_spec_dict = expected_filter.spec.model_dump(exclude_none=True)
        if existing_spec_dict != expected_spec_dict:
            existing_filter.spec = expected_filter.spec
            await networking_istio_api.edit_envoyfilter(
                name=ingress_name,
                namespace=namespace,
                body=existing_filter,
            )
            logger.info(
                f"Updated fallback EnvoyFilter {ingress_name} in namespace {namespace}."
            )


# The ai-proxy provider type GPUStack renders for its own model deployments.
# The plugin ships it from 2.0.3-patched7 (gpustack-higress-plugins 0.6.0);
# an older plugin treats an unknown type as a config error, so the wasm module
# and this value move together with the package pin.
ai_proxy_model_provider_type = "gpustack-model"

# Protocol families the plugin's ``upstreamProtocols`` names.
_ai_proxy_protocol_openai = "openai"
_ai_proxy_protocol_anthropic = "anthropic"

# The wildcard key of an ai-proxy ``modelMapping``, and the two shapes the
# plugin reads a key as besides an exact name: a ``k*`` prefix and a ``~``
# regex. A prefix rule is never generated -- it maps a whole family of names
# to one value, which could manufacture a name the entry never declared, the
# deny sentinel most of all. A regex rule is generated only in the anchored
# ``~^<escaped name>$`` form that matches one name and replaces it with
# itself, which is how a name the plugin could not read as an exact key is
# still expressed exactly.
ai_proxy_model_mapping_wildcard = "*"
_ai_proxy_model_mapping_prefix_suffix = "*"
_ai_proxy_model_mapping_regex_prefix = "~"

# The stem of the name an external provider entry maps every undeclared model
# to, and the value the plugin answers a local 404 for. Deliberately
# implausible as a real model id, and the plugin compares the *mapped* name
# against it, so a client can never reach it by asking for it. Per provider
# (see :func:`ai_proxy_model_deny_sentinel`) so that one provider's model list
# can never collide with another provider's gate.
ai_proxy_model_deny_sentinel_stem = "__gpustack_model_not_found"


def ai_proxy_model_deny_sentinel(provider_id: int) -> str:
    """The deny sentinel of one provider's entry.

    Scoped by provider id: a single shared sentinel would make one provider
    that declares a model by that name unusable for every other provider too,
    because the entries are rendered in one pass. The id keeps the value
    implausible as a real model id and keeps any collision confined to the
    provider that declared it.
    """
    return f"{ai_proxy_model_deny_sentinel_stem}_{provider_id}__"


def _ai_proxy_name_entry(name: str) -> Tuple[str, str]:
    """The ``modelMapping`` entry that maps one served name to itself.

    A name the plugin reads as a prefix (``k*``) or regex (``~``) rule cannot
    be a plain key, so it is written as an anchored regex key that matches
    that name and nothing else. ``$`` is doubled in the replacement because
    the plugin expands it as a template (``re.ReplaceAllString``): an
    unescaped one would drop or rewrite part of the name, and a crafted name
    could then resolve to the deny sentinel.
    """
    if name.endswith(_ai_proxy_model_mapping_prefix_suffix) or name.startswith(
        _ai_proxy_model_mapping_regex_prefix
    ):
        return f"~^{re.escape(name)}$", name.replace("$", "$$")
    return name, name


def _ai_proxy_identity_model_mapping(
    names: Iterable[str],
) -> Dict[str, str]:
    """Identity entries -- ``name -> name`` -- for the names an upstream serves.

    Every name the plugin could read as a prefix or regex rule is expressed
    exactly instead (see :func:`_ai_proxy_name_entry`), so a name an
    administrator declared is never handed to the backstop. Two names are
    skipped with a warning because no key can express them: an empty name is
    not a requestable model id, and ``*`` is the wildcard slot itself, which
    the plugin's exact lookup answers with the backstop before any rule is
    consulted.
    """
    mapping: Dict[str, str] = {}
    for name in names:
        if not name:
            logger.warning(
                "Skipping an empty model name while rendering the ai-proxy "
                "modelMapping: it is not a requestable model id."
            )
            continue
        if name == ai_proxy_model_mapping_wildcard:
            logger.warning(
                "Model name %r cannot be gated: it is the ai-proxy "
                "modelMapping wildcard, which the entry's backstop answers, "
                "so the entry skips it.",
                name,
            )
            continue
        key, value = _ai_proxy_name_entry(name)
        mapping[key] = value
    return mapping


def _ai_proxy_regex_replacement_is_literal(value: str) -> bool:
    """Whether the plugin would expand ``value`` as a replacement template.

    The plugin calls ``re.ReplaceAllString(model, value)``, which expands
    ``$name`` / ``${name}`` / ``$1`` and treats ``$$`` as a literal dollar.
    """
    index = 0
    while index < len(value):
        if value[index] == "$":
            if index + 1 < len(value) and value[index + 1] == "$":
                index += 2
                continue
            return False
        index += 1
    return True


def _ai_proxy_resolved_names(mapping: Dict[str, str]) -> Dict[str, str]:
    """The name each rendered entry resolves a request to, keyed by its key.

    The exact branch returns the value as written; the regex branch expands it
    as a replacement template, so ``$$`` collapses back to ``$``. Raises for
    an entry shape the generators must never produce: a prefix rule, an
    unanchored regex, or a regex whose replacement is not literal. Any of them
    could resolve a request to a name the entry never declared -- the deny
    sentinel above all.
    """
    resolved: Dict[str, str] = {}
    for key, value in mapping.items():
        if key == ai_proxy_model_mapping_wildcard:
            continue
        if key.endswith(_ai_proxy_model_mapping_prefix_suffix):
            raise ValueError(
                f"ai-proxy modelMapping key {key!r} is a prefix rule, which "
                "can map a family of names onto a value the entry never "
                "declared."
            )
        if key.startswith(_ai_proxy_model_mapping_regex_prefix):
            if not (key.startswith("~^") and key.endswith("$")):
                raise ValueError(
                    f"ai-proxy modelMapping key {key!r} is not an anchored "
                    "regex, so it can match names other than the one it "
                    "declares."
                )
            if not _ai_proxy_regex_replacement_is_literal(value):
                raise ValueError(
                    f"ai-proxy modelMapping value {value!r} is expanded as a "
                    "replacement template, so it can resolve to a name the "
                    "entry never declared."
                )
            resolved[key] = value.replace("$$", "$")
            continue
        resolved[key] = value
    return resolved


def ai_proxy_deployment_model_mapping(
    base_model_name: str,
    served_names: Iterable[str],
) -> Dict[str, str]:
    """The ``modelMapping`` of a self-hosted deployment's provider entry.

    Every name the deployment serves -- its base name and each LoRA adapter's
    ``<base>:<lora>`` name -- maps to itself, so the name the gateway already
    wrote for the candidate it selected reaches the engine untouched. Anything
    else, the route alias of a request that arrived before any rewrite ran
    included, takes the base name: the deployment serves it whatever the
    caller asked for, which is why a self-hosted entry carries no deny
    sentinel.

    The keys are the names ai-proxy sees *after* the gateway's own rewrite --
    the LB finisher's per-candidate ``modelName`` or the legacy mapper's
    target name -- because ai-proxy runs behind both (AUTHN/325 and AUTHN/340
    against its own UNSPECIFIED/100).
    """
    mapping = _ai_proxy_identity_model_mapping(served_names)
    _ai_proxy_resolved_names(mapping)
    mapping[ai_proxy_model_mapping_wildcard] = base_model_name
    return mapping


def ai_proxy_provider_model_mapping(
    declared_names: Iterable[str],
    sentinel: str,
) -> Dict[str, str]:
    """The ``modelMapping`` of an external provider's entry.

    Every model the provider declares in GPUStack maps to itself; every other
    name maps to ``sentinel``, which the plugin answers with a local 404
    naming the model the client asked for. Exact entries beat the wildcard in
    ai-proxy's lookup, so a declared model is never denied -- which is also
    why a provider that declares a model literally named like its own
    sentinel is refused here rather than rendered: its entry would map the
    name to itself and the deny check would then fire on it.

    Raises when a declared name resolves to this provider's sentinel, and for
    an entry shape the generators must never produce (see
    :func:`_ai_proxy_resolved_names`). The caller decides what one provider's
    refusal costs, because the entries of every provider are rendered in one
    pass.
    """
    declared = list(declared_names)
    mapping = _ai_proxy_identity_model_mapping(declared)
    resolved = _ai_proxy_resolved_names(mapping)
    # Every rendered entry resolves to the name it declares, and the sentinel
    # must not be one of them: a declared model that resolved to the sentinel
    # would be denied by the very entry that maps it to itself.
    if sentinel in resolved.values() or sentinel in mapping:
        raise ValueError(
            f"A model resolves to {sentinel!r}, which is this provider's "
            "ai-proxy model deny sentinel; rename the model."
        )
    mapping[ai_proxy_model_mapping_wildcard] = sentinel
    return mapping


# Manifest name, which is also the ``gateway_plugin`` key -- the same name
# ``plugin_spec_overrides`` resolves the module URL by. Kept beside the model
# that consumes it, as gateway/__init__.py does with ai-statistics'.
ai_proxy_plugin_name = "gpustack-ai-proxy"


class AiProxyOverride(BaseModel):
    """``gateway_plugin["gpustack-ai-proxy"].config``.

    Shaped like the CR's ``defaultConfig`` so field paths transcribe straight
    from the plugin's own Go config struct.

    The whitelist is load-bearing, not convenience: ai-proxy's defaultConfig
    carries ``providers`` with ``apiTokens``, so free-form passthrough would
    let an operator hand the plugin upstream credentials or rewrite provider
    selection without going through the management plane at all. Unknown
    fields fail validation instead of being ignored.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    # Whether ai-proxy rejects tool-call messages that arrive without the
    # assistant message that initiated them. The plugin's default is ``off``;
    # ``None`` here means "not configured", which leaves the key out of the
    # CR entirely so the plugin default governs.
    tool_call_validation: Optional[Literal["off", "strict"]] = Field(
        default=None, alias="toolCallValidation"
    )


# Headers whose value must never be recorded as a usage tag, whatever an
# operator lists: the standard carriers of a credential, and GPUStack's own
# ``X-GPUStack-*`` namespace — the auth token ``token_usage_plugin`` injects,
# the identity the ext-auth plugin asserts once it has verified a key, and
# whatever else is added there later. A recorded tag is returned by the
# audit API and written into exports, so a value that authenticates a caller
# must not be able to reach either through a configuration entry.
#
# An identifier is not refused for being an identifier: the caller's access
# key is looked up by it and authenticates nothing on its own (the secret
# key does), so a header that carries only that — Higress's ``X-Mse-Consumer``
# among them — is attribution like any other.
#
# ``x-hi-original-auth`` is refused because it is not an identifier: ai-proxy
# copies the caller's whole ``Authorization`` value into it so a fallback hop
# can re-authenticate, and an internal redirect replays the request headers
# as the previous pass left them, through the whole filter chain again. On
# that pass the header is on the request before the usage plugin reads it.
_CREDENTIAL_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "x-hi-original-auth",
    }
)
_GATEWAY_HEADER_PREFIX = "x-gpustack-"


class AttributionHeaderSpec(BaseModel):
    """One ``attributionHeaders[]`` entry: a request header and the tag name
    its value is stored under. ``attribute`` is optional — absent, the plugin
    stores the value under the header's own (lower-cased) name, which is
    what the default does for the user agent.

    A header is read from the request as the caller sent it, so it is
    attribution the caller controls: it can assert nothing about who they
    are, and a header that carries a credential is refused here rather than
    trusted to an operator's judgement.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    header: str = Field(min_length=1)
    # A tag key, so: no whitespace, and it starts with a letter or digit.
    attribute: Optional[str] = Field(
        default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
    )

    @model_validator(mode="after")
    def _refuse_credential_headers(self) -> "AttributionHeaderSpec":
        # HTTP header names are case-insensitive, so the comparison is too.
        name = self.header.strip().lower()
        if name in _CREDENTIAL_HEADERS or name.startswith(_GATEWAY_HEADER_PREFIX):
            raise ValueError(
                f"header {self.header!r} carries a credential or is the "
                "gateway's own; it cannot be recorded as a usage tag"
            )
        return self


class TokenUsageOverride(BaseModel):
    """``gateway_plugin["gpustack-token-usage"].config``.

    Shaped like the CR's ``defaultConfig``. ``attribution_headers`` is the
    list of request headers recorded as tags on every usage-detail row
    (``user_agent``, an app id, …). A header is read from the request as the
    caller sent it, so it is attribution the caller controls: a header that
    carries a credential is refused, not trusted to the operator.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    attribution_headers: Optional[List[AttributionHeaderSpec]] = Field(
        default=None, alias="attributionHeaders"
    )


# Recorded unless the operator replaces the list: the client's user agent
# is the first question asked of an audit row ("what was calling us"), and
# unlike an end-user header it asserts nothing about who the caller is. No
# ``attribute``: the tag is stored under the header's own name, ``user-agent``.
DEFAULT_ATTRIBUTION_HEADERS = [AttributionHeaderSpec(header="user-agent")]


def token_usage_override(cfg: Optional[Config]) -> TokenUsageOverride:
    entry = plugin_entry("gpustack-token-usage", cfg)
    if entry is None or not entry.config:
        return TokenUsageOverride()
    try:
        return TokenUsageOverride.model_validate(entry.config)
    except ValidationError as e:
        # Each problem with where it is and what is wrong with it: an entry
        # is refused for more than one reason, and "which field" alone does
        # not tell an operator what to change.
        problems = "; ".join(
            ".".join(str(part) for part in error["loc"]) + ": " + error["msg"]
            for error in e.errors()
        )
        raise ValueError(
            "Invalid gateway_plugin.gpustack-token-usage.config: " + problems
        ) from e


def attribution_headers(cfg: Optional[Config]) -> List[Dict[str, str]]:
    """The ``attributionHeaders`` CR value: the operator's list, else the default."""
    override = token_usage_override(cfg)
    specs = override.attribution_headers
    if specs is None:
        specs = DEFAULT_ATTRIBUTION_HEADERS
    # An unset ``attribute`` is left out of the CR rather than sent as null:
    # the plugin then stores under the header's own name, and the rendered
    # config reads the way an operator would write it.
    return [spec.model_dump(exclude_none=True) for spec in specs]


def ai_proxy_override(cfg: Optional[Config]) -> AiProxyOverride:
    entry = plugin_entry(ai_proxy_plugin_name, cfg)
    if entry is None or not entry.config:
        return AiProxyOverride()
    try:
        return AiProxyOverride.model_validate(entry.config)
    except ValidationError as e:
        # Field locations only: the validation error's own text embeds the
        # rejected input values, and a config that stumbled in carrying
        # ``providers``/``apiTokens`` would then ride this message into the
        # startup and controller logs.
        locations = ", ".join(
            ".".join(str(part) for part in error["loc"]) for error in e.errors()
        )
        raise ValueError(
            f"Invalid gateway_plugin.{ai_proxy_plugin_name}.config: "
            f"unsupported or misspelled field(s): {locations}"
        ) from e


def apply_ai_proxy_override(
    default_config: Dict[str, Any], cfg: Optional[Config]
) -> Dict[str, Any]:
    """Write the operator's ai-proxy settings into a ``defaultConfig`` dict.

    Called on every write path -- the init-time CR creation and the runtime
    reconcilers -- so the CR reflects config.yaml on the next reconcile rather
    than only after a restart. Match rules are left alone: the plugin copies
    the global config into each rule before applying its overrides, so the
    rule inherits the value written here.

    ``cfg=None`` is deliberately a no-op that leaves the current keys alone,
    not "unconfigured": several reconcilers write this CR, and one that cannot
    see the server config must not strip what a sibling wrote from it. A real
    Config whose entry is absent or empty *does* remove the key, so turning
    the switch off returns the CR to the plugin's own default.
    """
    if cfg is None:
        return default_config
    override = ai_proxy_override(cfg)
    if override.tool_call_validation is not None:
        default_config["toolCallValidation"] = override.tool_call_validation
    else:
        default_config.pop("toolCallValidation", None)
    return default_config


def ai_proxy_model_provider_config(
    id: str,
    api_tokens: Optional[List[str]] = None,
    native_anthropic_api: bool = False,
    engine: Optional[str] = None,
    request_priority_target: Optional[str] = None,
    base_model_name: Optional[str] = None,
    served_names: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Build the ``gpustack-model`` provider entry for a self-hosted upstream.

    ``api_tokens`` makes ai-proxy hold the upstream credential statically:
    ``apiTokens`` has the highest priority in the provider, so the credential
    no longer has to be injected per request by ``/token-auth``. Left empty,
    ai-proxy falls back to reading the inbound ``Authorization`` header.

    ``upstreamProtocols`` lists the protocol families the engine serves
    natively, and is always written: with the field absent the plugin loads
    both families, and a deployment whose engine has no ``/v1/messages`` route
    would have its Claude requests passed through to it. An inbound request
    in a family the entry does not list is translated instead (Claude to
    OpenAI chat, or the reverse), so ``native_anthropic_api`` adds
    ``anthropic`` to the list rather than topping up ``capabilities``.

    Decision deployments ride the same entry: ``/v1/systemone`` is in the
    type's own capability set, and its model mapping is settled upstream of
    ai-proxy.

    ``engine`` (``vllm`` / ``sglang``) is the key for what follows from the
    engine itself -- the payload dialect of multimodal embeddings and rerank
    bodies, and the request-priority direction. Omitted when the deployment
    does not run a single engine the plugin knows.

    ``request_priority_target`` names the engine the upstream runs, which is
    what lets ai-proxy turn the caller's request priority into that engine's
    scheduling input. Omitted, ai-proxy leaves the priority alone.

    ``base_model_name`` and ``served_names`` render the entry's
    ``modelMapping`` (see :func:`ai_proxy_deployment_model_mapping`), which
    makes the name a function of the deployment the request was actually
    delivered to. Both omitted leaves the mapping off, which is what an entry
    that predates the mapping -- or one written before the deployment's names
    were read -- carries. A mapping that cannot be rendered costs this
    deployment its mapping and nothing else: the entry keeps the credential
    and priority it exists for, and the failure is logged.
    """
    model_mapping = None
    if base_model_name:
        try:
            model_mapping = ai_proxy_deployment_model_mapping(
                base_model_name, served_names or []
            )
        except ValueError as e:
            logger.error(
                "Deployment %s: no ai-proxy modelMapping rendered, so a name "
                "the gateway rewrote for another deployment reaches this one "
                "unchanged: %s",
                id,
                e,
            )
    dumped = ai_proxy_types.AIProxyDefaultConfig(
        type=ModelProviderTypeEnum.OPENAI,
        id=id,
        apiTokens=api_tokens or None,
        upstreamProtocols=(
            [_ai_proxy_protocol_openai, _ai_proxy_protocol_anthropic]
            if native_anthropic_api
            else [_ai_proxy_protocol_openai]
        ),
        engine=engine,
        requestPriorityTarget=request_priority_target,
        modelMapping=model_mapping,
        failover=ai_proxy_types.FailoverConfig(enabled=False),
        retryOnFailure=ai_proxy_types.EnableState(enabled=False),
        # ``exclude_unset`` keeps the nested configs down to the flags set here,
        # matching the entries already in the CR; ``apiTokens`` and ``engine``
        # are omitted by ``exclude_none`` alone.
    ).model_dump(exclude_none=True, exclude_unset=True)
    # ModelProviderTypeEnum has no value for the plugin's own type: it is the
    # discriminator of user-created providers, which this is not. Assigned
    # over the existing key so the entry keeps its key order.
    dumped["type"] = ai_proxy_model_provider_type
    return dumped


def model_ai_proxy_plugin_spec(
    groups: Iterable[ModelAIProxyGroup],
) -> Tuple[List[Dict[str, Any]], List[WasmPluginMatchRule]]:
    """Build the providers and match rules of one reconcile, grouped by
    deployment.

    A rule is service-only and per deployment: services are globally unique
    per deployment, so one rule selects the provider on every path that can
    reach those services (main ingress, fallback ingress, LB-selected
    cluster). Service lists are sorted so an unchanged deployment produces a
    byte-identical CR and the reconciler's diff stays quiet.
    """
    providers: List[Dict[str, Any]] = []
    match_rules: List[WasmPluginMatchRule] = []
    for group in sorted(groups, key=lambda g: g.model_id):
        if not group.service_names:
            continue
        provider_id = group.provider_id()
        providers.append(
            ai_proxy_model_provider_config(
                provider_id,
                api_tokens=group.api_tokens,
                native_anthropic_api=group.native_anthropic_api,
                engine=group.engine,
                request_priority_target=group.request_priority_target,
                base_model_name=group.base_model_name,
                served_names=group.served_names,
            )
        )
        match_rules.append(
            WasmPluginMatchRule(
                config={"activeProviderId": provider_id},
                configDisable=False,
                service=sorted(group.service_names),
            )
        )
    return providers, match_rules


def compare_and_append_default_proxy_config(
    existing_providers: List[Dict[str, Any]],
    expected_providers: List[Dict[str, Any]],
    operating_id_prefix: Optional[str] = None,
    referenced_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Merge ``expected_providers`` into the existing list.

    An existing entry is dropped when it is owned by this reconcile
    (``operating_id_prefix``), when it is superseded by an expected entry with
    the same id, or — for the ids under ``_collectable_provider_prefixes`` — when
    ``referenced_ids`` says no remaining match rule points at it. That last rule
    garbage collects a deployment's provider once the last route stops targeting
    it, without any one route having to know about the others, and it retires a
    legacy per-route provider in the same write that replaces its rule.
    """
    expected_ids = {
        provider.get('id') for provider in expected_providers if provider.get('id')
    }
    to_keep_config = []
    for provider in existing_providers:
        provider_id: Optional[str] = provider.get('id', None)
        if provider_id is None:
            to_keep_config.append(provider)
            continue
        if operating_id_prefix is not None and provider_id.startswith(
            operating_id_prefix
        ):
            continue
        if provider_id in expected_ids:
            continue
        if (
            referenced_ids is not None
            and provider_id.startswith(_collectable_provider_prefixes)
            and provider_id not in referenced_ids
        ):
            continue
        to_keep_config.append(provider)
    return_providers = expected_providers.copy()
    return_providers.extend(to_keep_config)
    return_providers.sort(key=lambda p: p.get("id", ""))
    return return_providers


def _match_rule_provider_id(rule: WasmPluginMatchRule) -> Optional[str]:
    # ``config`` is Optional on the CR model, so a hand-edited ``config: null``
    # would otherwise raise on attribute access.
    return (rule.config or {}).get("activeProviderId", None)


def _match_rule_sort_key(rule: WasmPluginMatchRule) -> Tuple[str, str, str]:
    return (
        _match_rule_provider_id(rule) or "",
        ",".join(rule.ingress or []),
        ",".join(rule.service or []),
    )


def compare_and_append_proxy_match_rules(
    existing_rules: List[WasmPluginMatchRule],
    expected_rules: List[WasmPluginMatchRule],
    operating_id_prefix: Optional[str] = None,
    owned_provider_ids: Optional[Set[str]] = None,
    preserve_existing_services: bool = False,
) -> List[WasmPluginMatchRule]:
    """Merge ``expected_rules`` into the existing list.

    Ownership can be expressed two ways: by provider id prefix (external model
    providers, whose rules match on service only, are refreshed wholesale) or
    by exact provider id (``owned_provider_ids`` — the deployment entries this
    reconcile replaces, whatever form their previous rules took: the fresh
    per-deployment service-only rule, or the older per-route ingress-keyed
    one, which is how a legacy entry retires in the same write). Rules of
    providers nobody owns are never touched.

    When ``preserve_existing_services`` is True, owned rules are merged
    additively: existing matched service names are unioned onto the matching
    expected rule (and an existing owned rule with no replacement in
    ``expected_rules`` is retained) so pre-route-update writes never strip
    credentials from services that routes may still target.
    """
    to_keep_config: List[WasmPluginMatchRule] = []
    owned = owned_provider_ids or set()
    expected_provider_ids = {
        provider_id
        for provider_id in map(_match_rule_provider_id, expected_rules)
        if provider_id is not None
    }
    preserved_services_by_provider: Dict[str, Set[str]] = {}
    for rule in existing_rules:
        provider_id: Optional[str] = _match_rule_provider_id(rule)
        is_owned = provider_id is not None and (
            (
                operating_id_prefix is not None
                and provider_id.startswith(operating_id_prefix)
            )
            or provider_id in owned
        )
        if not is_owned:
            to_keep_config.append(rule)
            continue
        if preserve_existing_services:
            if provider_id in expected_provider_ids:
                preserved_services_by_provider.setdefault(provider_id, set()).update(
                    rule.service or []
                )
            else:
                to_keep_config.append(rule)

    return_rules: List[WasmPluginMatchRule] = []
    for rule in expected_rules:
        provider_id = _match_rule_provider_id(rule)
        extra_services = (
            preserved_services_by_provider.get(provider_id)
            if preserve_existing_services and provider_id is not None
            else None
        )
        if extra_services:
            merged_services = sorted(set(rule.service or []) | extra_services)
            return_rules.append(rule.model_copy(update={"service": merged_services}))
        else:
            return_rules.append(rule)

    return_rules.extend(to_keep_config)
    return_rules.sort(key=_match_rule_sort_key)
    return return_rules


async def cleanup_ai_proxy_config(
    providers: List[ModelProvider],
    models: List[Model],
    k8s_config: k8s_client.Configuration,
    namespace: str,
    cfg: Optional[Config] = None,
):
    """Prune the ai-proxy CR at startup, before the controllers replay routes.

    Kept: one entry per live external provider and one per live
    deployment. Dropped: everything else — including every legacy
    per-route entry. The pass is leader-gated (see Server's
    _start_leader_tasks): running it at all means this node holds
    leadership, so the control plane is already on this server
    version, which writes per-deployment entries only; the legacy
    entries are retired here in one deterministic write rather than
    racing per-route retirements against sibling reconciles. The
    accepted cost is the window until the replay writes each
    deployment's own entry — bounded by the upgrade's own recovery
    time, since a deployment whose instances are still restarting has
    no traffic to authorize anyway.
    """
    ids_to_keep = {model_ai_proxy_provider_id(model.id) for model in models}
    ids_to_keep.update({provider_registry_name(provider.id) for provider in providers})

    def should_keep_rule(
        rule: WasmPluginMatchRule, kept_provider_ids: Set[str]
    ) -> bool:
        return _match_rule_provider_id(rule) in kept_provider_ids

    def spec_diff(current_spec: Optional[WasmPluginSpec]) -> Optional[WasmPluginSpec]:
        if current_spec is None:
            return None
        default_config = current_spec.defaultConfig or {}
        filtered_providers = [
            p
            for p in default_config.get("providers", [])
            if p.get("id") and p.get("id") in ids_to_keep
        ]
        default_config["providers"] = filtered_providers
        # The operator's whitelisted settings ride this write too, so removing
        # one from config.yaml is recycled even if no model event reconciles
        # the CR afterwards.
        apply_ai_proxy_override(default_config, cfg)
        current_spec.defaultConfig = default_config
        filtered_provider_ids = {p["id"] for p in filtered_providers}
        filtered_rules = []
        for rule in current_spec.matchRules or []:
            if should_keep_rule(rule, filtered_provider_ids):
                filtered_rules.append(rule)
            else:
                logger.info(
                    f"Removing ai proxy rule with provider "
                    f"{_match_rule_provider_id(rule)} and ingress {rule.ingress} "
                    "as its route, deployment or provider no longer exists."
                )
        current_spec.matchRules = filtered_rules
        return current_spec

    async with k8s_client.ApiClient(k8s_config) as client:
        await ensure_wasm_plugin(
            api=ExtensionsHigressIoV1Api(client),
            name=gpustack_ai_proxy_name,
            namespace=namespace,
            spec_diff=spec_diff,
        )


# Generic-proxy router plugin: defaultConfig.aliasNameMapping is a flat
# ``{str(route_id): effective_model_name}`` dict. The plugin extracts the alias
# id between ``prefix`` and the next ``/`` in :path, looks it up in the
# mapping, and writes the resolved name into ``targetHeader``. The reconcilers
# below mutate that mapping per route; other keys in defaultConfig (prefix,
# targetHeader, any future config) are preserved verbatim.


def generic_proxy_router_diff_spec(
    current_spec: Optional[WasmPluginSpec],
    route_id: int,
    route_name: Optional[str],
) -> Optional[WasmPluginSpec]:
    """
    Set or remove ``aliasNameMapping[str(route_id)]`` on the plugin spec.
    Other entries stay untouched. Returns None if the plugin doesn't exist yet
    — init handles that.

    The entry serves two callers of the plugin's path-driven mode: the
    ``/model/proxy/{route_id}/...`` spelling of generic proxy, and the
    route-id half of a self-routing video job id (``async_video_regexes``).
    Pass ``route_name=None`` to remove the alias for this route (neither
    applies any more: generic proxy is off and the route is not a video
    route, or the route is deleted).

    Do NOT touch defaultConfigDisable here — flipping it rewrites Envoy's
    filter chain and tears down every live connection. Only the mapping
    changes between reconciliations; the enable flag is locked at plugin
    creation (see generic_proxy_router_plugin).
    """
    if current_spec is None:
        return current_spec
    default_config = dict(current_spec.defaultConfig or {})
    mapping = dict(default_config.get("aliasNameMapping") or {})
    key = str(route_id)
    if route_name is None:
        mapping.pop(key, None)
    else:
        mapping[key] = route_name
    default_config["aliasNameMapping"] = mapping
    current_spec.defaultConfig = default_config
    return current_spec


def cleanup_generic_proxy_router_spec_diff(
    current_spec: Optional[WasmPluginSpec],
    expected_route_ids: Set[int],
) -> Optional[WasmPluginSpec]:
    """
    Drop aliasNameMapping entries whose key is not in ``expected_route_ids``.
    Used on startup to prune entries for routes that were deleted or had
    generic_proxy toggled off while the server was down.
    """
    if current_spec is None:
        return current_spec
    default_config = dict(current_spec.defaultConfig or {})
    mapping = default_config.get("aliasNameMapping") or {}
    expected_keys = {str(rid) for rid in expected_route_ids}
    retained = {k: v for k, v in mapping.items() if k in expected_keys}
    default_config["aliasNameMapping"] = retained
    current_spec.defaultConfig = default_config
    return current_spec


async def cleanup_generic_proxy_router(
    routes: List[ModelRoute],
    k8s_config: Optional[k8s_client.Configuration] = None,
    *,
    namespace: str,
    api: Optional[ExtensionsHigressIoV1Api] = None,
):
    """Prune generic-proxy router entries to those of the routes that need one:
    generic_proxy routes and video routes (``route_alias_enabled``).

    Pass ``api`` from a periodic caller to reuse its client; the ad-hoc
    one built from ``k8s_config`` is scoped to the call.
    """
    expected_route_ids = {route.id for route in routes if route_alias_enabled(route)}
    if api is not None:
        await ensure_wasm_plugin(
            api=api,
            name=gpustack_generic_proxy_router_name,
            namespace=namespace,
            spec_diff=partial(
                cleanup_generic_proxy_router_spec_diff,
                expected_route_ids=expected_route_ids,
            ),
        )
        return
    async with k8s_client.ApiClient(k8s_config) as client:
        await ensure_wasm_plugin(
            api=ExtensionsHigressIoV1Api(client),
            name=gpustack_generic_proxy_router_name,
            namespace=namespace,
            spec_diff=partial(
                cleanup_generic_proxy_router_spec_diff,
                expected_route_ids=expected_route_ids,
            ),
        )


async def cleanup_mcpbridge_registry(
    providers: List[ModelProvider],
    model_instances: List[ModelInstance],
    workers: List[Worker],
    namespace: str,
    k8s_config: k8s_client.Configuration,
    model_ids: Iterable[int] = (),
    entry_upstream: Optional[McpBridgeRegistry] = None,
):
    """Drop the upstreams of providers, deployments and instances that are gone.

    Args:
        model_ids: The deployments that exist. Their entries for requests that
            wait for a replica stay: this runs before plugins are loaded, and
            on Servers that do not lead, so it cannot tell which of them are in
            use. The controller drops the ones that are not.
        entry_upstream: Where those entries lead from now on. For a gateway that
            starts together with this Server: whatever they led to besides it,
            such as an activator, ended with the last start. None leaves them.
    """
    worker_by_id = {worker.id: worker for worker in workers}
    networking_higress_api = NetworkingHigressIoV1Api(k8s_client.ApiClient(k8s_config))
    # cleanup providers
    desired_registries = []
    desired_proxies = []
    for provider in providers:
        registry = provider_registry(provider=provider)
        if registry is not None:
            desired_registries.append(registry)
        proxy = provider_proxy(provider=provider)
        if proxy is not None:
            desired_proxies.append(proxy)
    to_delete_prefix = provider_id_prefix
    await ensure_mcp_bridge(
        client=networking_higress_api,
        namespace=namespace,
        mcp_bridge_name=default_mcp_bridge_name,
        desired_registries=desired_registries,
        to_delete_prefix=to_delete_prefix,
        desired_proxies=desired_proxies,
        to_delete_proxies_prefix=provider_id_prefix,
    )
    # cleanup model instances
    to_delete_prefix = model_id_prefix
    desired_registries = [
        registry
        for _, _, registry in model_instances_registry_list(
            model_instances, worker_by_id, include_draining=True
        )
    ]
    entry_names = {model_entry_name(model_id) for model_id in model_ids}
    if entry_upstream is not None:
        bridge = await _read_mcp_bridge(
            networking_higress_api, namespace, default_mcp_bridge_name
        )
        desired_registries += [
            entry_upstream.model_copy(update={"name": registry.name})
            for registry in (bridge.spec.registries or [] if bridge else [])
            if registry.name in entry_names
        ]
    await ensure_mcp_bridge(
        client=networking_higress_api,
        namespace=namespace,
        mcp_bridge_name=default_mcp_bridge_name,
        desired_registries=desired_registries,
        to_delete_prefix=to_delete_prefix,
        to_keep_names=entry_names,
    )


def ai_proxy_diff_spec(
    current_spec: Optional[WasmPluginSpec],
    expected_providers: List[Dict[str, Any]],
    expected_match_rules: List[WasmPluginMatchRule],
    operating_id_prefix: Optional[str] = None,
    owned_provider_ids: Optional[Set[str]] = None,
    cfg: Optional[Config] = None,
    preserve_existing_services: bool = False,
) -> WasmPluginSpec:
    if current_spec is None:
        return current_spec
    if current_spec.defaultConfig is None:
        current_spec.defaultConfig = {}
    match_rules = compare_and_append_proxy_match_rules(
        existing_rules=current_spec.matchRules or [],
        expected_rules=expected_match_rules,
        operating_id_prefix=operating_id_prefix,
        owned_provider_ids=owned_provider_ids,
        preserve_existing_services=preserve_existing_services,
    )
    # Providers are merged against the *resulting* rules so a deployment
    # provider disappears together with the last rule referencing it.
    current_spec.defaultConfig["providers"] = compare_and_append_default_proxy_config(
        existing_providers=current_spec.defaultConfig.get("providers", []),
        expected_providers=expected_providers,
        operating_id_prefix=operating_id_prefix,
        referenced_ids={
            provider_id
            for provider_id in map(_match_rule_provider_id, match_rules)
            if provider_id
        },
    )
    apply_ai_proxy_override(current_spec.defaultConfig, cfg)
    current_spec.matchRules = match_rules
    return current_spec


async def resolve_instance_address_from_model_header(
    headers: Dict[str, str],
    method: str = "POST",
    uri: str = "",
) -> Tuple[Optional[str], int]:
    """Resolve a model identity; recognized invalid targets never use URI fallback.

    Non-model requests retain URI-based routing. Model targets require internal
    credentials and are rechecked against the current endpoints and Worker.
    A target that cannot serve the request now, whether missing, not visible to
    the caller or stopped, gets ``unavailable_instance_status``.
    The read session closes before any tunnel connection or response stream.
    """
    destination = Headers(headers).get(router_header_key)
    if not destination or not destination.startswith("model-"):
        return None, 0

    principal = await api_auth.authenticate_worker_by_request_headers(headers)
    if principal is None or principal.kind != PrincipalType.SYSTEM:
        raise HTTPException(
            status_code=403, detail="Model routing requires internal credentials"
        )
    try:
        target = parse_model_instance_target(destination)
    except ValueError as exc:
        raise HTTPException(
            status_code=404, detail="Invalid model destination"
        ) from exc
    unavailable_status = unavailable_instance_status(method, urlparse(uri).path)
    async with async_session() as session:
        instance = await ModelInstance.one_by_id(
            session, target.instance_id, refresh=True
        )
        await _assert_rank_destination_visible(
            session, principal, instance, unavailable_status
        )
        if instance.model_id != target.model_id:
            raise HTTPException(
                status_code=unavailable_status, detail="Model destination not found"
            )
        try:
            endpoint = resolve_model_instance_endpoint(instance, target)
        except ValueError as exc:
            raise HTTPException(
                status_code=unavailable_status, detail=str(exc)
            ) from exc
        worker = await Worker.one_by_id(session, endpoint.worker_id, refresh=True)
        if (
            worker is None
            or worker.deleted_at is not None
            or (
                instance.cluster_id is not None
                and worker.cluster_id != instance.cluster_id
            )
            or not worker.ip
            or maintenance_inference_path_unavailable(worker)
        ):
            raise HTTPException(
                status_code=unavailable_status,
                detail="Destination Worker is unavailable",
            )
        await _assert_rank_destination_binding(session, principal, instance, worker)
        return worker.ip, endpoint.port


async def _assert_rank_destination_visible(
    session, principal, instance, unavailable_status
):
    """Check tenant visibility before resolving endpoints or Worker state."""
    request = Request({"type": "http", "headers": []})
    try:
        ctx = await api_tenant.resolve_tenant_context(
            request, principal, session=session
        )
        api_tenant.assert_resource_visible(
            ctx, instance, not_found_message="Model destination not found"
        )
    except NotFoundException as exc:
        raise HTTPException(status_code=unavailable_status, detail=exc.message) from exc
    except ForbiddenException as exc:
        raise HTTPException(status_code=403, detail=exc.message) from exc


async def _assert_rank_destination_binding(session, principal, instance, worker):
    """Fence model routing to the current internal principal binding."""
    if principal.worker is not None:
        if (
            principal.worker.id != worker.id
            or worker.system_principal_id != principal.id
        ):
            raise HTTPException(
                status_code=403, detail="Destination belongs to another Worker"
            )
        return
    if principal.cluster is not None:
        cluster = await Cluster.one_by_id(session, instance.cluster_id, refresh=True)
        if cluster is None or cluster.system_principal_id != principal.id:
            raise HTTPException(
                status_code=403, detail="Cluster credential binding changed"
            )
        return
    if not api_auth.is_server_token_principal(principal):
        raise HTTPException(
            status_code=403, detail="System principal has no worker or cluster binding"
        )


def _same_ip_address(candidate: str, expected: Optional[str]) -> bool:
    """Compare two IP strings by parsed address, rejecting non-IP values."""
    if not candidate or not expected:
        return False
    try:
        return ipaddress.ip_address(candidate) == ipaddress.ip_address(expected)
    except ValueError:
        return False


def _matches_worker_address(host: str, worker: Worker) -> bool:
    """Whether ``host`` matches one of ``worker``'s registered IP addresses."""
    return any(
        _same_ip_address(host, address)
        for address in (worker.ip, worker.advertise_address)
        if address
    )


def _distributed_worker_ports(distributed, worker_id: int) -> Set[int]:
    """Return subordinate and managed-workload ports assigned to ``worker_id``."""
    ports: Set[int] = set()
    if distributed is None:
        return ports
    for subordinate in distributed.subordinate_workers or []:
        if subordinate.worker_id == worker_id:
            ports.update(subordinate.ports or [])
    for workload in distributed.workloads or []:
        if workload.worker_id != worker_id:
            continue
        component = workload.component
        if component is not None:
            ports.update(
                p for p in (component.api_port, component.metrics_port) if p is not None
            )
        ports.update(
            p.api_port
            for p in (workload.dp_rank_placements or [])
            if p.api_port is not None
        )
    return ports


def _instance_worker_ports(instance: ModelInstance, worker_id: int) -> Set[int]:
    """Return every serving or control port allocated to ``worker_id`` on ``instance``."""
    ports: Set[int] = set()
    if worker_id not in model_instance_assigned_worker_ids(instance):
        return ports
    if instance.worker_id == worker_id:
        if instance.port is not None:
            ports.add(instance.port)
        ports.update(instance.ports or [])
    for band in (instance.named_ports or {}).values():
        base = getattr(band, "base", None)
        if base is not None:
            count = max(getattr(band, "count", 1) or 1, 1)
            ports.update(range(base, base + count))
    ports.update(_distributed_worker_ports(instance.distributed_servers, worker_id))
    return ports


async def _allowed_worker_proxy_ports(session, worker: Worker) -> Set[int]:
    """Return all ports reachable on ``worker`` via a Worker-authenticated proxy hop."""
    allowed: Set[int] = set()
    if worker.port is not None:
        allowed.add(worker.port)
    stmt = select(ModelInstance).where(
        ModelInstance.cluster_id == worker.cluster_id,
        col(ModelInstance.deleted_at).is_(None),
    )
    instances = (await session.exec(stmt)).all()
    for instance in instances:
        allowed.update(_instance_worker_ports(instance, worker.id))
    return allowed


async def _authorize_model_routed_tunnel(session, principal, target: ProxyTarget):
    """Verify the tunnel client matched for a model-routed destination belongs to the caller."""
    if target.client_id is None:
        if target.has_tunnel:
            raise HTTPException(
                status_code=403,
                detail="Tunnel target has no bound client identity",
            )
        # Leave disconnected tunnels to the proxy's 502 Bad Gateway response.
        return
    target_worker = (
        await session.exec(
            select(Worker)
            .where(
                col(Worker.worker_uuid) == str(target.client_id),
                col(Worker.deleted_at).is_(None),
            )
            .order_by(Worker.id)
        )
    ).first()
    if target_worker is None or not _matches_worker_address(target.host, target_worker):
        raise HTTPException(
            status_code=403, detail="Tunnel target does not match destination Worker"
        )
    if principal.worker is not None:
        if (
            principal.worker.id != target_worker.id
            or target_worker.system_principal_id != principal.id
        ):
            raise HTTPException(
                status_code=403, detail="Destination belongs to another Worker"
            )
        return
    if principal.cluster is not None:
        cluster = await Cluster.one_by_id(
            session, target_worker.cluster_id, refresh=True
        )
        if (
            cluster is None
            or cluster.id != principal.cluster.id
            or cluster.system_principal_id != principal.id
        ):
            raise HTTPException(
                status_code=403, detail="Destination belongs to another Cluster"
            )
        return
    raise HTTPException(
        status_code=403, detail="System principal has no worker or cluster binding"
    )


async def _authorize_worker_uri_target(session, principal, target: ProxyTarget):
    """Bind non-model URI-routed requests to the Worker's own tunnel and allowed ports."""
    if principal.worker is None:
        raise HTTPException(
            status_code=403,
            detail="Non-model proxy routing requires a Worker credential",
        )
    worker = await Worker.one_by_field(session, "system_principal_id", principal.id)
    if (
        worker is None
        or worker.deleted_at is not None
        or worker.id != principal.worker.id
    ):
        raise HTTPException(
            status_code=403, detail="Worker credential binding is no longer active"
        )
    if not _matches_worker_address(target.host, worker):
        raise HTTPException(
            status_code=403, detail="Destination belongs to another Worker"
        )
    if target.client_id is None:
        if target.has_tunnel:
            raise HTTPException(
                status_code=403,
                detail="Tunnel target has no bound client identity",
            )
    elif str(target.client_id) != worker.worker_uuid:
        raise HTTPException(
            status_code=403, detail="Tunnel target belongs to another Worker"
        )
    if worker.port is not None and target.port == worker.port:
        return
    allowed_ports = await _allowed_worker_proxy_ports(session, worker)
    if target.port not in allowed_ports:
        raise HTTPException(
            status_code=403, detail="Target port is not allowed for this Worker"
        )


async def authorize_proxy_request_target(
    auth_context: Any, target: ProxyTarget
) -> None:
    """Enforce caller-to-tunnel binding and port restrictions on forward-proxy requests.

    * The derived gateway token may reach any tunnel target over HTTP (used by
      the built-in Prometheus scraper).
    * Model-routed requests (``X-GPUStack-Model-Instance``) have already passed
      tenant visibility and model/worker binding checks; the matched tunnel
      client is additionally verified against the caller's worker or cluster.
    * Non-model HTTP requests require a Worker SYSTEM principal and may only
      reach that exact Worker's tunnel on its management port or a port
      allocated to an active ModelInstance on that Worker. Cluster registration
      tokens are rejected on non-model paths.
    * ``CONNECT`` is rejected for all non-gateway principals even if enabled.
    """
    if not isinstance(auth_context, api_auth.ProxyAuthContext):
        raise HTTPException(status_code=403, detail="Proxy target authorization failed")
    if auth_context.is_gateway:
        if target.routed_by_header:
            raise HTTPException(
                status_code=403, detail="Model routing requires internal credentials"
            )
        return
    principal = auth_context.principal
    if principal is None or principal.kind != PrincipalType.SYSTEM:
        raise HTTPException(
            status_code=403, detail="Proxy target requires internal credentials"
        )
    if target.method == "CONNECT":
        raise HTTPException(
            status_code=403,
            detail="CONNECT tunneling is not allowed for this credential",
        )
    async with async_session() as session:
        if target.routed_by_header:
            await _authorize_model_routed_tunnel(session, principal, target)
            return
        await _authorize_worker_uri_target(session, principal, target)


async def worker_websocket_connect_callback(
    _server: Optional[ServerInfo],
    client: Optional[RegisteredClientInfo],
    proxy_address: Optional[str] = None,
    expected_proxy_address: Optional[str] = None,
) -> None:
    """Update ``worker.proxy_address`` in the database when a tunnel connects or disconnects.

    Called by ``MessageServerHandler`` as the ``callback_on_connect`` /
    ``callback_on_disconnect`` hook. On connect, ``proxy_address`` is the
    server-side HTTP proxy URL the gateway should route to; on disconnect it is
    ``None``, clearing the field only when the stored address still matches
    ``expected_proxy_address`` so a delayed disconnect on one process or
    replica cannot erase a newer tunnel registered on another.

    The live worker row is looked up by matching ``client.client_id`` against
    ``Worker.worker_uuid`` with ``deleted_at IS NULL`` under a row lock. If no
    matching live worker is found the callback logs an error and returns
    without modifying the database.
    """
    if client is None:
        return
    async with async_session() as session:
        stmt = (
            select(Worker)
            .where(
                col(Worker.worker_uuid) == str(client.client_id),
                col(Worker.deleted_at).is_(None),
            )
            .order_by(Worker.id)
            .with_for_update()
        )
        worker = (await session.exec(stmt)).first()
        if worker is None:
            logger.error(f"Worker with UUID {client.client_id} not found.")
            return
        if (
            expected_proxy_address is not None
            and worker.proxy_address != expected_proxy_address
        ):
            return
        if worker.proxy_address == proxy_address:
            return
        worker.proxy_address = proxy_address
        await WorkerService(session).update(worker)
