"""Rendering a group's router from the pd-mode catalog.

There is no universal router, and that is a finding rather than a limitation:
SGLang ships one, vLLM ships a fork of that one, vllm-ascend ships a Python
proxy example, and TileRT expects you to bring your own. What generalises is
the *catalog format*, not the binary — so this module is one renderer driven by
declarations, not a family of per-engine adapters. Adding an engine whose
router reuses a known peer style is a YAML change; only a genuinely new wire
style needs a branch here, which is why an unknown style fails at catalog load
rather than being rendered wrong.

Deliberately separate from `pd_injection`: prefill and decode are *engines*
that receive injected configuration on top of a command GPUStack already knows
how to build, while a managed router is a command GPUStack builds from nothing.
The two produce different things and the injector says so — it returns None for
the router rather than pretending it has a role entry, since `vllm-nixl`'s
catalog entry keeps the router under `router:` and not under `roles:`.
"""

import json
import logging
import shlex
from typing import (
    TYPE_CHECKING,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from pydantic import BaseModel

from gpustack.observability.trace_proxy import configure_engine_trace_proxy_env
from gpustack.observability.tracing import (
    allows_managed_engine_tracing,
    set_engine_trace_instance,
)
from gpustack.schemas.models import PDModeEnum
from gpustack.utils.command import (
    find_last_int_parameter,
    find_last_parameter,
    flatten_to_argv,
    is_parameter_key,
)

from gpustack.schemas.pd_modes import (
    PDMode,
    PDPeerJSONArg,
    PDPeerStyleEnum,
    PDRouter,
    PDRouterProtocolEnum,
)
from gpustack.utils.pd_router_launch import (
    is_isolated_catalog_router,
    resolve_router_launch,
)
from gpustack.utils.template import placeholders, render, render_values
from gpustack.utils.pd_router_command import (
    normalize_vllm_igw_policy,
    render_router_command_template,
    router_environment,
    uses_vllm_igw_policy,
    router_peer_url_host,
)

from gpustack.validation.pd.effective import (
    argument_groups,
    role_parameter_rows,
    suppressed_environment,
    suppressed_parameters,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from gpustack.schemas.models import ModelBase, ModelInstance


# vllm-router exposes tracing in its Python binding rather than CLI flags; fall
# back to the plain CLI if this helper entrypoint is unavailable.
_VLLM_ROUTER_TRACE_SCRIPT = """\
import os
import sys

try:
    from vllm_router.launch_router import launch_router, parse_router_args
except ImportError as exc:
    if exc.name in (None, "vllm_router", "vllm_router.launch_router"):
        os.execvp("vllm-router", ["vllm-router", *sys.argv[2:]])
    raise

args = parse_router_args(sys.argv[2:])
args.enable_trace = True
# vllm-router prepends http:// to bare host:port for plaintext tonic gRPC.
args.otlp_traces_endpoint = sys.argv[1]
launch_router(args)
"""


def apply_router_observability(
    mode: PDModeEnum,
    args: List[str],
    env: Dict[str, str],
    *,
    log_enabled: bool,
    trace_endpoint: Optional[str],
    instance: "ModelInstance",
    trace_headers: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Apply observability defaults to the final launch of a stock recipe Router."""
    if env.get("PYPI_PACKAGES_INSTALL"):
        return args

    options = {arg.partition("=")[0] for arg in args[1:]}
    if (
        mode == PDModeEnum.SGLANG_MOONCAKE
        and log_enabled
        and args[:3] == ["python3", "-m", "sglang_router.launch_router"]
    ):
        if "--log-level" not in options:
            # The dispatch event is DEBUG while tracing is disabled.
            env.setdefault("RUST_LOG", "smg=info,smg::observability::events=debug")
        return args if "--json-log" in options else [*args, "--json-log"]

    if (
        mode == PDModeEnum.VLLM_NIXL
        and trace_endpoint
        and args[:1] == ["vllm-router"]
        and options.isdisjoint(("--enable-trace", "--otlp-traces-endpoint"))
        and allows_managed_engine_tracing(env)
    ):
        if trace_headers:
            configure_engine_trace_proxy_env(
                env, trace_headers, instance.model_id, instance.id
            )
        set_engine_trace_instance(
            env, instance.id, instance.name, instance.model_id, "router"
        )
        return ["python3", "-c", _VLLM_ROUTER_TRACE_SCRIPT, trace_endpoint, *args[1:]]
    return args


class PeerAddress(NamedTuple):
    """One member of the group, as the router needs to address it.

    Carries the member's named port bands as well as its HTTP port, because
    some routers need a second port per peer and it is a *per-peer* value.
    SGLang's is the case that forced this: `--prefill URL BOOTSTRAP_PORT`
    takes each prefill's own bootstrap band, and the engine's fixed default
    (8998) collides the moment two prefills share a host — so the band is
    allocated per member and cannot come from the deployment scope, which has
    exactly one value for the whole render.
    """

    ip: str
    port: int
    ports: Mapping[str, int] = {}
    """Named port bands of this peer, base only, by declared name."""
    kv_events_count: int = 1
    """Number of consecutive publisher ports behind this peer's single URL."""


PeerMap = Mapping[str, Sequence[PeerAddress]]


class RouterPlan(BaseModel):
    """What a managed router needs in order to start."""

    image: Optional[str] = None
    command: List[str] = []
    user_parameters: List[str] = []
    """Operator-supplied argv at the end of the command, excluded from diagnostics."""
    env: Dict[str, str] = {}
    """Environment the router binary needs to come up, from the catalog. Not
    KV-transfer configuration — see `PDRouter.env`."""
    health_path: Optional[str] = None
    metrics: bool = False
    """Whether the router serves a Prometheus exposition. False is not a
    default to fall back on — vllm-ascend's proxy example has neither /metrics
    nor /v1/models, and polling them produced a ~1/s 404 storm in its log plus
    a permanent false alarm. So health checks degrade to process liveness and
    the PD-effectiveness ratio loses its denominator, both knowingly."""
    models_endpoint: bool = False


class RouterPeersUnavailable(Exception):
    """Raised when a managed router is asked to render without its peers.

    A hard failure on purpose. Every other way of handling this produces
    a router that starts and answers requests wrongly: an empty `--prefill`
    list makes vllm-router accept traffic it has nowhere to send, and a
    partial one silently halves the group. PD failures are invisible from the
    outside, so degrading here would be lying.
    """


def static_hybrid_router_variables(
    model: "ModelBase",
    instances: Sequence["ModelInstance"],
    group_id: Optional[str],
) -> Dict[str, int]:
    """Derive the common Engine scope required by a static Mooncake router.

    Args:
        model: The original deployment specification, before role projection.
        instances: Current deployment instances, including their allocated tasks.
        group_id: The Router's communication group.

    Returns:
        Transient rendering variables for a managed Hybrid Mooncake Router.
    """
    from gpustack.schemas.models import (
        find_role,
        role_effective_model,
    )
    from gpustack.utils.model_instance_workers import (
        get_model_instance_workloads,
        model_instance_endpoints,
    )

    disaggregation = getattr(model, "disaggregation", None)
    if disaggregation is None or disaggregation.mode.value != "vllm-mooncake":
        return {}
    router = find_role(model, "router")
    if router is not None and router.run_command:
        return {}
    endpoints = [
        (instance, endpoint)
        for instance in instances
        if instance.group_id == group_id
        and instance.role in ("prefill", "decode")
        and getattr(instance, "deleted_at", None) is None
        for endpoint in model_instance_endpoints(instance)
    ]
    if not any(endpoint.component == "vllm_hybrid" for _, endpoint in endpoints):
        return {}
    sizes = set()
    for instance, endpoint in endpoints:
        if endpoint.component == "vllm_hybrid":
            task = next(
                (
                    task
                    for task in get_model_instance_workloads(instance) or []
                    if task.worker_id == endpoint.worker_id
                ),
                None,
            )
            if task is None:
                raise ValueError(
                    f"Hybrid endpoint for instance {instance.id} on "
                    f"Worker {endpoint.worker_id} has no matching workload."
                )
            sizes.add(task.component.dp_size)
        elif endpoint.dp_rank is not None:
            sizes.add(1)
        else:
            effective = role_effective_model(model, instance.role)
            sizes.add(_internal_api_dp_size(effective, instance))
    if len(sizes) != 1:
        raise ValueError(
            "CUDA Mooncake shared APIs must have the same local DP size; "
            "the static router has only one --intra-node-data-parallel-size."
        )
    return {"intra_node_data_parallel_size": sizes.pop()}


def _internal_api_dp_size(model, instance) -> int:
    """An Internal API addresses the full DP group, including remote Engines."""
    parameters = model.backend_parameters
    names = ["data-parallel-size", "dp"]
    raw = find_last_parameter(parameters, names)
    if raw is not None:
        value = find_last_int_parameter(parameters, names)
        if value is not None and value > 0:
            return value
        raise ValueError("Cannot determine the Internal API data parallel size.")
    from gpustack.utils.vllm_topology import (
        parse_user_parallelism,
        validate_multinode_topology,
    )

    servers = instance.distributed_servers
    members = [instance] + list(servers.subordinate_workers or [] if servers else [])
    counts = [len(member.gpu_indexes or []) for member in members]
    parallelism = parse_user_parallelism(parameters, last_wins=True)
    return validate_multinode_topology(counts, parallelism).dp


def _static_hybrid_router_parameters(parameters, expected: int) -> List[str]:
    """Keep one platform-rendered DP flag while retaining other user options."""
    flag = "--intra-node-data-parallel-size"
    tokens = flatten_to_argv(parameters)
    result, overrides = [], []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        name, separator, value = token.partition("=")
        # Both supported wheels use argparse's unambiguous long-option prefixes.
        if len(name) > 2 and name.startswith("--") and flag.startswith(name):
            if not separator:
                index += 1
                value = tokens[index] if index < len(tokens) else ""
            try:
                overrides.append(int(value))
            except ValueError as exc:
                raise ValueError(f"{flag} requires an integer value.") from exc
        else:
            result.append(token)
        index += 1
    if overrides and overrides[-1] != expected:
        raise ValueError(f"{flag} must match the shared API local DP {expected}.")
    if not overrides:
        return list(parameters or [])
    return role_parameter_rows(result)


def _peer_scope(peer: PeerAddress) -> Dict[str, object]:
    """The variables visible while rendering ONE peer's address.

    Deliberately not merged with the deployment scope. The catalog first spelled
    these `{{ip}}` / `{{port}}`, and `{{port}}` already means "this member's own
    HTTP port" out there — so a merged scope would resolve a peer's address to
    the *router's* port. That is a wrong address rather than a failure, which is
    the class of bug this whole design keeps having to defend against. The
    `peer.` prefix makes the two scopes unmergeable by construction.

    The same reasoning is why a peer's named ports are `peer.ports.<name>` and
    not `ports.<name>`: the deployment scope already has a `ports.<name>`
    meaning the *router's* band of that name, and for a two-prefill group there
    is no single right answer there at all — each prefill has its own.
    """
    scope: Dict[str, object] = {"peer.ip": peer.ip, "peer.port": peer.port}
    for name, base in (peer.ports or {}).items():
        scope[f"peer.ports.{name}"] = base
    return scope


def _peer_url_scope(template: str, peer: PeerAddress) -> Dict[str, object]:
    """Bracket an IPv6 peer address where the template uses it as a URL host."""
    scope = _peer_scope(peer)
    if "://{{peer.ip}}" in template:
        scope["peer.ip"] = router_peer_url_host(peer.ip)
    return scope


def _render_peer_template(
    template: str, peer: PeerAddress, variables: Optional[Mapping[str, object]] = None
) -> str:
    scope = {**(variables or {}), **_peer_url_scope(template, peer)}
    for name in placeholders(template):
        if scope.get(name) is None or scope.get(name) == "":
            raise RouterPeersUnavailable(
                f"Peer {peer.ip}:{peer.port} has no value for '{name}'."
            )
    return render(template, scope, context="router peer address")


def _repeated_flag(
    spec: Mapping[str, str], peers: Sequence[PeerAddress], *, strict: bool
) -> List[str]:
    """`--prefill http://a:1 --prefill http://b:2` (vLLM router, SGLang router)."""
    flag = spec.get("flag")
    value = spec.get("value")
    if not flag or not value:
        return []
    args: List[str] = []
    for peer in peers:
        args.append(flag)
        rendered = (
            _render_peer_template(value, peer)
            if strict
            else render(
                value, _peer_url_scope(value, peer), context="router peer address"
            )
        )
        # A peer address is a positional pair for some routers
        # (`--prefill URL BOOTSTRAP_PORT`), and argv carries the split, not the
        # string. Splitting here rather than in the catalog keeps the catalog
        # writing one readable value per peer.
        args.extend(rendered.split())
    return args


def _parallel_lists(spec: Mapping[str, str], peers: Sequence[PeerAddress]) -> List[str]:
    """`--prefiller-hosts a b --prefiller-ports 1 2` (vllm-ascend's proxy).

    The two lists are positional against each other, so they are built from one
    iteration rather than two — a filter applied to one and not the other would
    pair each host with the wrong port and still start.
    """
    host_flag = spec.get("host_flag")
    port_flag = spec.get("port_flag")
    if not host_flag or not port_flag:
        return []
    hosts = [peer.ip for peer in peers]
    ports = [str(peer.port) for peer in peers]
    return [host_flag, *hosts, port_flag, *ports]


def _unique_peer_addresses(
    role: str, addresses: Sequence[PeerAddress]
) -> List[PeerAddress]:
    by_endpoint: Dict[Tuple[str, int], PeerAddress] = {}
    for address in addresses:
        endpoint = (router_peer_url_host(address.ip), address.port)
        if endpoint in by_endpoint and by_endpoint[endpoint].ports != address.ports:
            raise RouterPeersUnavailable(
                f"The {role} role has conflicting named ports for {endpoint[0]}:{endpoint[1]}."
            )
        by_endpoint[endpoint] = address
    return [by_endpoint[endpoint] for endpoint in sorted(by_endpoint)]


def _json_peer_payload(arg: PDPeerJSONArg, peers: PeerMap) -> Dict[str, object]:
    payload: Dict[str, object] = {}
    for name, field in arg.value.items():
        addresses = _require_peer_addresses(peers, field.each)
        values = [_render_peer_template(field.value, peer) for peer in addresses]
        if field.key is None:
            payload[name] = list(dict.fromkeys(values))
            continue
        keys = [_render_peer_template(field.key, peer) for peer in addresses]
        if len(set(keys)) != len(keys):
            raise RouterPeersUnavailable(
                f"Peers of role {field.each} produce duplicate keys in '{name}'."
            )
        payload[name] = dict(zip(keys, values))
    return payload


def render_router(
    mode: PDMode,
    variables: Mapping[str, object],
    peers: PeerMap,
    *,
    parameters: Optional[List[str]] = None,
    suppressed: Optional[Set[str]] = None,
) -> Optional[RouterPlan]:
    """Render the router of `mode` for a group whose peers are `peers`.

    Returns None when the mode declares no router GPUStack manages — either it
    has none at all, or its protocol is `user_provided`, where the image and
    command come from the role spec and rendering one here would override what
    the user typed.

    `variables` is the deployment scope (the router's own `worker_ip`, `port`,
    `ports.<name>`, `runner_image`, `model_name`, `group_id`). Peer addresses
    are NOT in it — see `_peer_scope`.
    """
    router = mode.router
    if router is None:
        return None
    if router.protocol == PDRouterProtocolEnum.USER_PROVIDED:
        return None
    if router.peers.style == PDPeerStyleEnum.USER_PROVIDED:
        return None

    from gpustack.worker.sglang_pd_router import TOKENIZER_TEMPLATE

    overrides = argument_groups(parameters or [])
    suppressed = suppressed or set()
    replaced = suppressed | {name for name, _ in overrides if name}
    native_sglang = router.peers.style == PDPeerStyleEnum.SGLANG_WORKER_URLS
    if native_sglang and any(name == "--tokenizer-path" for name, _ in overrides):
        replaced.add("--no-tokenizer")

    if router.peers.json_args:
        # Both representations must use the same endpoints and ordering.
        peers = {
            role: _unique_peer_addresses(role, peers.get(role) or [])
            for role in router.peers.required_roles
        }
    if native_sglang:
        peer_args = (
            [] if "--worker-urls" in replaced else _native_sglang_peer_args(peers)
        )
    else:
        peer_args = _router_peer_args(router, peers, "prefill", replaced)
        peer_args += _router_peer_args(router, peers, "decode", replaced)
    for arg in router.peers.json_args:
        if arg.flag not in replaced:
            payload = json.dumps(_json_peer_payload(arg, peers), separators=(",", ":"))
            peer_args.extend([arg.flag, payload])

    default_command = router.command
    if mode.name == "vllm-mooncake" and "intra_node_data_parallel_size" in variables:
        default_command = [
            *default_command,
            "--intra-node-data-parallel-size",
            str(variables["intra_node_data_parallel_size"]),
        ]
    replaced_command_flags = replaced | set(router.platform_owned_flags)
    command = [
        (
            part
            if router.sglang_kv_events and part == TOKENIZER_TEMPLATE
            else render(part, variables, context="router command")
        )
        for name, tokens in argument_groups(default_command, tokenized=True)
        if name not in replaced_command_flags
        for part in tokens
    ]
    command += peer_args
    user_parameters = [
        token
        for flag, tokens in overrides
        for token in _render_router_override(router, flag, tokens, variables, peers)
    ]
    if uses_vllm_igw_policy(mode.name, command + user_parameters):
        command, user_parameters = normalize_vllm_igw_policy(command, user_parameters)
        if any(name == "--policy" for name, _ in overrides):
            user_parameters += command[-2:]
            del command[-2:]
        elif "--policy" in suppressed:
            del command[-2:]

    return RouterPlan(
        image=render(router.image, variables, context="router image"),
        command=command + user_parameters,
        user_parameters=user_parameters,
        env={
            key: render(value, variables, context=f"router env '{key}'")
            for key, value in router.env.items()
        },
        health_path=router.health_path,
        metrics=router.capabilities.metrics,
        models_endpoint=router.capabilities.models_endpoint,
    )


def _native_sglang_peer_args(peers: PeerMap) -> List[str]:
    from gpustack.worker.sglang_pd_router import (
        SGLangPeerNotReady,
        render_sglang_worker_urls,
    )

    try:
        return render_sglang_worker_urls(peers)
    except SGLangPeerNotReady as exc:
        raise RouterPeersUnavailable(str(exc)) from exc


def _require_peer_addresses(peers: PeerMap, role: str) -> Sequence[PeerAddress]:
    addresses = peers.get(role)
    if not addresses:
        raise RouterPeersUnavailable(
            f"No {role} address is available for the router. The router is "
            f"created only after its dependencies report ready, so this "
            f"means a member was lost between that check and this render."
        )
    return addresses


def _router_peer_args(
    router: PDRouter, peers: PeerMap, role: str, replaced: Set[str]
) -> List[str]:
    spec = getattr(router.peers, role)
    if not spec:
        return []
    if router.peers.style == PDPeerStyleEnum.REPEATED_FLAG:
        if spec.get("flag") in replaced:
            return []
        addresses = _require_peer_addresses(peers, role)
        return _repeated_flag(spec, addresses, strict=bool(router.peers.json_args))
    if router.peers.style == PDPeerStyleEnum.PARALLEL_LISTS:
        if {spec.get("host_flag"), spec.get("port_flag")} <= replaced:
            return []
        addresses = _require_peer_addresses(peers, role)
        return [
            token
            for name, tokens in argument_groups(
                _parallel_lists(spec, addresses), tokenized=True
            )
            if name not in replaced
            for token in tokens
        ]
    raise RouterPeersUnavailable(f"Peer style '{router.peers.style}' has no renderer.")


def _render_router_override(
    router: PDRouter,
    flag: str,
    tokens: List[str],
    variables: Mapping[str, object],
    peers: PeerMap,
) -> List[str]:
    """Render the same live placeholders shown in the editable parameter list."""
    if not any(placeholders(token) for token in tokens):
        return tokens

    requested = set().union(*(placeholders(token) for token in tokens))
    scope = dict(variables)
    for arg in router.peers.json_args:
        if flag != arg.flag:
            continue
        needed = {name for name in arg.value if name + "_json" in requested}
        if needed:
            selected = arg.model_copy(
                update={"value": {k: arg.value[k] for k in needed}}
            )
            for name, value in _json_peer_payload(selected, peers).items():
                scope[name + "_json"] = json.dumps(value, separators=(",", ":"))

    lists = {}
    if flag == "--worker-urls" and "worker_urls" in requested:
        lists["{{worker_urls}}"] = _native_sglang_peer_args(peers)[1:]

    for role in ("prefill", "decode"):
        spec = getattr(router.peers, role) or {}
        if flag == spec.get("flag") and any(
            key.startswith("peer.") for key in requested
        ):
            return [
                _render_peer_template(token, peer, scope)
                for peer in _require_peer_addresses(peers, role)
                for token in tokens
            ]
        if flag == spec.get("host_flag") and role + "_hosts" in requested:
            lists["{{" + role + "_hosts}}"] = [
                peer.ip for peer in _require_peer_addresses(peers, role)
            ]
        if flag == spec.get("port_flag") and role + "_ports" in requested:
            lists["{{" + role + "_ports}}"] = [
                str(peer.port) for peer in _require_peer_addresses(peers, role)
            ]

    result = []
    for token in tokens:
        if token in lists:
            result.extend(lists[token])
            continue
        name, separator, value = token.partition("=")
        if separator and is_parameter_key(name) and value in lists:
            result.extend([name, *lists[value]])
            continue
        result.append(render(token, scope, context="router parameter"))
    return result


def is_managed_router(model, role_name: Optional[str]) -> bool:
    """Whether GPUStack assembles this Router's selected launch configuration."""
    return _managed_router(model, role_name) is not None


def _managed_router(model, role_name: Optional[str]) -> Optional[PDRouter]:
    from gpustack.schemas.models import RoleNameEnum, find_role
    from gpustack.server.pd.mode_catalog import pd_mode_for_model

    if role_name != RoleNameEnum.ROUTER.value or find_role(model, role_name) is None:
        return None
    disaggregation = getattr(model, "disaggregation", None)
    if disaggregation is None:
        return None
    mode = pd_mode_for_model(model)
    if mode is None or mode.router is None:
        return None
    launch = resolve_router_launch(model)
    if (
        mode.router.protocol == PDRouterProtocolEnum.USER_PROVIDED
        and not launch.command
    ):
        return None
    return mode.router


def managed_router_health_path(model, role_name: Optional[str]) -> Optional[str]:
    """Read the readiness path from the Router command's owner.

    Only a recipe command inherits the recipe executable's health endpoint.
    Role commands retain generic readiness unless configured via env.

    Measured on vllm-router 0.20.2: `/health` answers 200 with "RouterManager
    is healthy". Deliberately NOT `/health_generate`, which answers 503 "No
    routers with healthy workers available" on a group that is serving
    correctly -- it counts `regular` workers, and a disaggregated group has
    only `prefill` and `decode` ones.

    Returns None when no path is declared for the selected command.
    """
    if role_name != 'router':
        return None
    launch = resolve_router_launch(model)
    if launch.command:
        return None
    router = _managed_router(model, role_name)
    return router.health_path if router is not None else None


def _log_unresolved_router_version(model, mode_name: str, router) -> None:
    """Warn once at router launch when version-based selection fell back."""
    if getattr(model, "_frozen_pd_mode", None) is not None or router is None:
        return
    from gpustack.schemas.models import find_role
    from gpustack.schemas.pd_modes import (
        _normalize_router_version,
        pd_model_backend_selection,
    )
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.utils.version import version_in_range

    base_mode = get_pd_mode(mode_name)
    if base_mode is None or not base_mode.router_variants:
        return
    version, _ = pd_model_backend_selection(model)
    entrypoint = shlex.join(router.entrypoint or [])
    if version:
        normalized = _normalize_router_version(version)
        if any(
            version_in_range(normalized, variant.backend_versions) is None
            for variant in base_mode.router_variants
        ):
            logger.warning(
                "Could not parse backend version %r for PD mode '%s'; "
                "defaulting managed router launch to '%s'. Pin a numeric "
                "backend_version, runner image_name, or explicit router "
                "run_command if this image expects another router.",
                version,
                mode_name,
                entrypoint,
            )
        return
    router_role = find_role(model, "router")
    inherited_model = (
        None
        if router_role and (getattr(router_role, "backend", None) or "").strip()
        else model
    )
    opaque_image = (getattr(router_role, "image_name", None) or "").strip() or (
        getattr(inherited_model, "image_name", None) or ""
    ).strip()
    if opaque_image:
        logger.warning(
            "Could not derive SGLang version from custom image %r for PD mode "
            "'%s'; defaulting managed router launch to '%s'. Pin a versioned "
            "runner tag or explicit router run_command if this image expects "
            "another router.",
            opaque_image,
            mode_name,
            entrypoint,
        )


def apply_managed_router(
    model,
    role_name: Optional[str],
    *,
    peers: Optional[PeerMap] = None,
    variables: Optional[Mapping[str, object]] = None,
):
    """Turn a managed router's role-effective model into the shape the existing
    launch path already runs: a custom backend with an image and a command.

    Nothing new is taught to the worker. A managed router IS an image plus a
    command line, which is precisely what the custom backend already deploys,
    so expressing it that way means the container build, the port assignment,
    the health probe and the log capture all keep working with no router-shaped
    branch anywhere below this line.

    Called at two depths with different information, on purpose. The serve
    manager asks before the child process exists and passes no peers. It needs
    the backend choice for ports/registry and environment defaults for health
    checks. Runtime values and the command are rendered by the backend itself
    once its placement and peers are known.

    The result is never persisted — same rule as the projection it extends.
    A router's command holds its peers' addresses, and those change on every
    scale, so storing one would be storing a value that is wrong as soon as
    anything moves.
    """
    from gpustack.schemas.models import (
        BackendEnum,
        RoleEffectiveModel,
        find_role,
        role_effective_model,
    )
    from gpustack.server.pd.mode_catalog import pd_mode_for_model

    if not is_managed_router(model, role_name):
        return model

    projected = (
        model
        if isinstance(model, RoleEffectiveModel)
        else role_effective_model(model, role_name)
    )
    # A router runs a router binary, not an inference engine, so it must not
    # inherit the group's backend — a vLLM-shaped launch would try to serve the
    # model weights from the router's container.
    projected.backend = BackendEnum.CUSTOM

    launch = resolve_router_launch(model)
    if launch.version:
        projected.backend_version = launch.version
    # No engine command or parameters may escape the projection before runtime
    # rendering, including for recipes without a default Router invocation.
    projected.run_command = launch.command

    mode = pd_mode_for_model(model)
    # Resolve defaults for both launch phases and every command source. User
    # env overrides backend/recipe defaults; only the worker knows runtime values.
    role = find_role(model, role_name)
    suppressed_env = suppressed_environment(role)
    projected.env = router_environment(
        model,
        {
            key: value
            for key, value in {
                **(mode.router.env if not launch.uses_backend_command else {}),
                **launch.env,
            }.items()
            if key not in suppressed_env
        },
    )
    if peers is None or variables is None:
        return projected
    if is_isolated_catalog_router(model, role_name):
        from gpustack.worker.tokenizer_assets import SGLANG_TOKENIZER_DIR

        # The isolated Router reads model files only from its read-only
        # tokenizer mount, so that mount is its model path.
        variables = {**variables, "model_path": SGLANG_TOKENIZER_DIR}
    projected.env = render_values(projected.env, variables)

    disaggregation = model.disaggregation
    mode_name = disaggregation.mode.value
    declared = role.backend_parameters if role else None
    if (
        mode_name == "vllm-mooncake"
        and not launch.command
        and "intra_node_data_parallel_size" in variables
    ):
        declared = _static_hybrid_router_parameters(
            declared, variables["intra_node_data_parallel_size"]
        )
    custom_command = launch.command
    if custom_command:
        # User templates own every flag. Rendering catalog peer arguments here
        # would impose its CLI and bootstrap requirements on another binary.
        router = mode.router
        plan = RouterPlan(
            image=render(
                router.image or "{{runner_image}}", variables, context="router image"
            ),
        )
        projected.run_command = shlex.join(
            render_router_command_template(
                custom_command,
                variables,
                peers,
                env=projected.env,
            )
        )
    else:
        _log_unresolved_router_version(model, mode_name, mode.router)
        plan = render_router(
            mode,
            variables,
            peers,
            parameters=declared,
            suppressed=suppressed_parameters(role),
        )
        if plan is None:
            return projected
        # Keep rendered overrides separate so launch diagnostics can exclude
        # user values, including arbitrary arguments that may contain secrets.
        split_at = len(plan.command) - len(plan.user_parameters)
        projected.run_command = shlex.join(plan.command[:split_at])
        projected._rendered_router_parameters = plan.user_parameters
    if not (role and role.image_name):
        projected.image_name = plan.image
    projected.backend_parameters = list(declared or [])
    command = shlex.split(projected.run_command or "")
    overrides = flatten_to_argv(projected.backend_parameters)
    if custom_command and uses_vllm_igw_policy(mode_name, command + overrides):
        explicit_policy = any(
            name == "--policy"
            for name, _ in argument_groups(command + overrides, tokenized=True)
        )
        command, remaining = normalize_vllm_igw_policy(command, overrides)
        if "--policy" in suppressed_parameters(role) and not explicit_policy:
            del command[-2:]
        else:
            command[-1] = render(command[-1], variables, context="router policy")
        projected.run_command = shlex.join(command)
        if remaining != overrides:
            projected.backend_parameters = role_parameter_rows(remaining)

    return projected


def group_peer_addresses(
    instances: Sequence[object],
    group_id: Optional[str],
    worker_ip_by_id: Mapping[int, str],
) -> Dict[str, List[PeerAddress]]:
    """Collect `{role: [(ip, port), ...]}` for one generation.

    Scoped by `group_id` rather than by model id, and that is the pairing
    boundary doing its job: a router must not be able to resolve a member of
    another generation, which is what makes a cross-generation pair
    structurally impossible rather than merely unlikely (F7 3.3).

    Sorted, so that a re-render with an unchanged membership produces an
    unchanged command — otherwise every reconcile would look like a spec change
    to anything comparing commands.
    """
    from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE
    from gpustack.utils.pd_router_membership import active_router_peers

    peers: Dict[str, List[PeerAddress]] = {}
    for instance, ip, port, named in active_router_peers(
        instances, group_id, worker_ip_by_id
    ):
        events = (getattr(instance, 'named_ports', None) or {}).get('kv_events')
        peers.setdefault(instance.role, []).append(
            PeerAddress(ip, port, named, getattr(events, 'count', 1))
        )

    for instance in instances:
        if (
            getattr(instance, "group_id", None) == group_id
            and getattr(instance, "role", None) == KV_CONDUCTOR_ROLE
            and getattr(instance, "state", None) == "running"
            and getattr(instance, "draining_since", None) is None
            and getattr(instance, "deleted_at", None) is None
        ):
            ip = worker_ip_by_id.get(getattr(instance, "worker_id", None))
            port = getattr(instance, "port", None)
            if ip and port:
                named = {
                    name: band.base
                    for name, band in (
                        getattr(instance, "named_ports", None) or {}
                    ).items()
                    if getattr(band, "base", None) is not None
                }
                peers.setdefault("kv_conductor", []).append(
                    PeerAddress(ip, int(port), named)
                )

    for role in peers:
        # By address only. The named ports are a mapping and would not compare,
        # and two members never share an (ip, port) anyway — so sorting on the
        # pair is both total and stable.
        peers[role].sort(key=lambda peer: (peer.ip, peer.port))
    return peers
