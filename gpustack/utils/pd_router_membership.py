"""Canonical startup peers for managed PD routers."""

import json
import logging
import shlex
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from gpustack.schemas.pd_modes import (
    PDMode,
    PDPeerStyleEnum,
    PDRouter,
    PDRouterMembershipUpdateEnum,
    PDRouterProtocolEnum,
)
from gpustack.utils.pd_router_command import (
    references_router_peers,
    router_command_management,
    router_environment,
)

if TYPE_CHECKING:
    from gpustack.schemas.models import Model, RoleSpec
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan

logger = logging.getLogger(__name__)


def router_peer_defaults(router: PDRouter) -> List[str]:
    """The generated peer arguments with editable placeholders for live members."""
    peers = router.peers
    if not peers or peers.style == PDPeerStyleEnum.USER_PROVIDED:
        return []
    args = []
    if peers.style == PDPeerStyleEnum.SGLANG_WORKER_URLS:
        args.extend(("--worker-urls", "{{worker_urls}}"))
    else:
        for role in ("prefill", "decode"):
            spec = getattr(peers, role) or {}
            if peers.style == PDPeerStyleEnum.REPEATED_FLAG:
                if spec.get("flag") and spec.get("value"):
                    value = spec["value"].replace("{{ip}}", "{{peer.ip}}")
                    value = value.replace("{{port}}", "{{peer.port}}")
                    args.extend([spec["flag"], *value.split()])
            else:
                for field, suffix in (("host_flag", "hosts"), ("port_flag", "ports")):
                    if flag := spec.get(field):
                        args.extend((flag, "{{" + role + "_" + suffix + "}}"))
    for arg in peers.json_args:
        fields = ",".join(
            json.dumps(name) + ":{{" + name + "_json}}" for name in arg.value
        )
        args.extend((arg.flag, "{" + fields + "}"))
    return args


def instance_router_peers(
    instance: object,
    worker_ip_by_id: Optional[Mapping[int, str]] = None,
    *,
    include_encoder: bool = False,
) -> Iterator[Tuple[str, int, Dict[str, int]]]:
    """Resolve a serving PD member without falling back from managed tasks."""
    from gpustack.utils.model_instance_workers import model_instance_endpoints

    role = getattr(instance, "role", None)
    if role not in ("prefill", "decode") and not (
        include_encoder and role == "encoder"
    ):
        return
    if (
        getattr(instance, "state", None) != "running"
        or getattr(instance, "draining_since", None) is not None
        or getattr(instance, "deleted_at", None) is not None
    ):
        return
    servers = getattr(instance, "distributed_servers", None)
    managed = servers is not None and getattr(servers, "workloads", None) is not None
    addresses = worker_ip_by_id
    if addresses is None:
        addresses = {
            getattr(instance, "worker_id", None): getattr(instance, "worker_ip", None)
        }
        for worker in getattr(servers, "subordinate_workers", None) or []:
            addresses[worker.worker_id] = worker.worker_ip
    ports = {
        name: band.base
        for name, band in (getattr(instance, "named_ports", None) or {}).items()
        if getattr(band, "base", None) is not None
    }
    if not managed:
        ip = addresses.get(getattr(instance, "worker_id", None))
        port = getattr(instance, "port", None)
        if ip and port:
            yield ip, int(port), ports
        return
    try:
        endpoints = model_instance_endpoints(instance)
    except (AttributeError, TypeError, ValueError):
        return
    missing = sorted(
        {
            endpoint.worker_id
            for endpoint in endpoints
            if not addresses.get(endpoint.worker_id)
        }
    )
    if missing:
        logger.debug(
            "Skipping managed PD instance %s: no current address for Workers %s",
            getattr(instance, "id", None),
            missing,
        )
        return
    bootstrap = (getattr(instance, "named_ports", None) or {}).get("bootstrap")
    ranked_bootstrap = bootstrap is not None and getattr(bootstrap, "count", 1) > 1
    if ranked_bootstrap and any(
        endpoint.dp_rank is None or not 0 <= endpoint.dp_rank < bootstrap.count
        for endpoint in endpoints
    ):
        return
    for endpoint in endpoints:
        peer_ports = dict(ports)
        if ranked_bootstrap:
            peer_ports["bootstrap"] = bootstrap.base + endpoint.dp_rank
        yield addresses[endpoint.worker_id], endpoint.port, peer_ports


def active_router_peers(
    instances: Sequence[object],
    group_id: Optional[str],
    worker_ip_by_id: Optional[Mapping[int, str]] = None,
    *,
    include_encoder: bool = True,
) -> Iterator[Tuple[object, str, int, Dict[str, int]]]:
    """Yield reachable, non-draining GPU members of one generation."""
    for instance in instances:
        if getattr(instance, "group_id", None) != group_id:
            continue
        for ip, port, ports in instance_router_peers(
            instance, worker_ip_by_id, include_encoder=include_encoder
        ):
            yield instance, ip, port, ports


def router_peer_snapshot(
    instances: Sequence[object],
    group_id: Optional[str],
    worker_ip_by_id: Optional[Mapping[int, str]] = None,
    *,
    include_encoder: bool = True,
) -> List[Dict[str, Any]]:
    """Record peer identities, addresses and named ports used at startup.

    Identity and restart timestamps distinguish a fresh engine at the same
    URL, whose bootstrap metadata must be queried again at router startup.
    """
    result = []
    for instance, ip, port, ports in active_router_peers(
        instances, group_id, worker_ip_by_id, include_encoder=include_encoder
    ):
        restarted = getattr(instance, "last_restart_time", None)
        result.append(
            {
                "id": getattr(instance, "id", None),
                "role": instance.role,
                "ip": ip,
                "port": port,
                "ports": ports,
                "restart_count": getattr(instance, "restart_count", 0) or 0,
                "last_restart_time": restarted.isoformat() if restarted else None,
            }
        )
    return sorted(result, key=lambda peer: (peer["role"], peer["ip"], peer["port"]))


def startup_router_tracks_encoder(
    mode: Optional[PDMode], command: Optional[str]
) -> bool:
    """Check whether the Router command consumes Encoder startup peers."""
    if command:
        return references_router_peers(command, role="encoder")
    peers = mode.router.peers if mode and mode.router else None
    return bool(peers and "encoder" in peers.required_roles)


def membership_update_policy(
    model: "Model", mode: Optional[PDMode]
) -> PDRouterMembershipUpdateEnum:
    """Resolve catalog, restart or manual ownership of the Router's peers."""
    router = next((r for r in (model.roles or []) if r.name == "router"), None)
    if mode is None or mode.router is None or router is None:
        return PDRouterMembershipUpdateEnum.MANUAL
    from gpustack.utils.pd_router_launch import resolve_router_launch

    launch = resolve_router_launch(model)
    defaults = {} if launch.uses_backend_command else mode.router.env
    policy = router_command_management(
        launch.command, env=router_environment(model, {**defaults, **launch.env})
    )
    if policy == "manual":
        return PDRouterMembershipUpdateEnum.MANUAL
    if policy == "restart":
        return PDRouterMembershipUpdateEnum.RESTART
    if mode.router.membership_update == PDRouterMembershipUpdateEnum.DYNAMIC:
        from gpustack.validation.pd.effective import overridden_parameters

        if overridden_parameters(router).intersection(
            [
                *mode.router.platform_owned_flags,
                *mode.router.membership_api.requires_args,
            ]
        ):
            return PDRouterMembershipUpdateEnum.RESTART
    return mode.router.membership_update


def plan_membership_update_policy(
    plan: "PDDeploymentPlan",
    *,
    router_role: Optional["RoleSpec"] = None,
) -> PDRouterMembershipUpdateEnum:
    """Resolve the effective Router membership policy of a bound PD plan."""
    mode = plan.mode_spec
    executable = plan.roles.get("router")
    if mode is None or mode.router is None or executable is None:
        return PDRouterMembershipUpdateEnum.MANUAL
    if mode.router.protocol == PDRouterProtocolEnum.USER_PROVIDED:
        command = executable.run_command or shlex.join(executable.entrypoint or [])
        uses_backend_command = executable.command_source in (
            "backend_version",
            "backend_default",
        )
        defaults = {} if uses_backend_command else mode.router.env
        policy = router_command_management(command, env={**defaults, **executable.env})
        if policy == "manual":
            return PDRouterMembershipUpdateEnum.MANUAL
        if policy == "restart":
            return PDRouterMembershipUpdateEnum.RESTART
    if mode.router.membership_update == PDRouterMembershipUpdateEnum.DYNAMIC:
        from gpustack.validation.pd.effective import (
            argument_groups,
            suppressed_parameters,
        )

        overridden = (
            suppressed_parameters(router_role) if router_role is not None else set()
        ) | {
            flag
            for flag, _ in argument_groups(
                executable.backend_parameters or [], tokenized=True
            )
            if flag
        }
        required_flags = {
            flag
            for flag, _ in argument_groups(
                executable.required_args or [], tokenized=True
            )
            if flag
        }
        restricted = [
            *mode.router.platform_owned_flags,
            *mode.router.membership_api.requires_args,
        ]
        if overridden.intersection(restricted) or any(
            flag not in required_flags
            for flag in mode.router.membership_api.requires_args
        ):
            return PDRouterMembershipUpdateEnum.RESTART
    return mode.router.membership_update
