"""Motor Coordinator membership and readback under a bound Router launch."""

import asyncio
import hashlib
import json
import logging
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from weakref import WeakValueDictionary

import aiohttp
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.motor import MotorConductorEndpoint, MotorMembershipState
from gpustack.api.exceptions import ConflictException
from gpustack.schemas.models import Model, ModelInstance, role_effective_model
from gpustack.server.pd.motor_config import (
    HYBRID_FALLBACK_FEATURE,
    launch_fence,
    management_key,
)
from gpustack.utils.command import find_last_int_parameter
from gpustack.utils.motor_kv_conductor import motor_kv_event_port
from gpustack.utils.motor_parameters import validate_motor_engine_parameters
from gpustack.utils.pd_router_membership import active_router_peers
from gpustack.utils.pd_router_command import router_peer_url_host
from gpustack.utils.url_security import (
    allow_proxy_target,
    create_worker_tcp_connector,
)

logger = logging.getLogger(__name__)

_control_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()

_MOTOR_ADAPTER = "motor_v1"


def get_motor_state(router: ModelInstance) -> Optional[MotorMembershipState]:
    raw = (router.adapter_state or {}).get(_MOTOR_ADAPTER)
    return MotorMembershipState.model_validate(raw) if raw is not None else None


def set_motor_state(router: ModelInstance, state: MotorMembershipState) -> None:
    """Update the Motor namespace while the caller holds the instance row lock."""
    router.adapter_state = {
        **(router.adapter_state or {}),
        _MOTOR_ADAPTER: state.model_dump(mode="json"),
    }


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def desired_sources(
    model,
    router,
    instances,
    worker_ips,
    *,
    affinity: bool,
    hybrid_fallback: bool = False,
) -> Dict[str, Dict]:
    """Build one Motor endpoint per ready P/D engine of this frozen generation."""
    sources = {}
    seen = set()
    for engine, host, port, _ in active_router_peers(
        instances, router.group_id, worker_ips
    ):
        if (
            engine.role not in ("prefill", "decode")
            or engine.model_id != router.model_id
            or engine.pd_revision_id != router.pd_revision_id
        ):
            continue
        if engine.id in seen:
            raise ValueError("Motor requires one endpoint per engine")
        seen.add(engine.id)
        effective = role_effective_model(model, engine.role)
        servers = engine.distributed_servers
        if servers is not None and servers.subordinate_workers:
            raise ValueError("Motor requires a single Worker per engine")
        validate_motor_engine_parameters(effective.backend_parameters)
        # A device plugin may leave `gpu_indexes` empty while the claim
        # still names the devices the engine was given.
        claim = getattr(engine, "computed_resource_claim", None)
        cards = len(engine.gpu_indexes or []) or len(getattr(claim, "vram", None) or {})
        tp = find_last_int_parameter(
            effective.backend_parameters, ["tensor-parallel-size", "tp", "tp-size"]
        )
        tp = tp if tp is not None else cards
        if not 1 <= tp <= cards:
            raise ValueError("Motor engine allocation has no device")
        endpoint = {"id": 0, "ip": host, "business_port": str(port), "status": "normal"}
        if affinity and engine.role == "prefill":
            endpoint["kv_events_port"] = motor_kv_event_port(engine)
        identity = fingerprint(
            [
                engine.id,
                engine.restart_count,
                str(engine.last_restart_time),
                engine.worker_id,
                engine.role,
                endpoint,
            ]
        )
        dispatch_capabilities = ["prefill_handoff_decode"]
        if hybrid_fallback:
            dispatch_capabilities.append("decode_colocation")
        sources[identity] = {
            "job_name": f"gpustack-{engine.id}",
            "model_name": model.name,
            "role": engine.role,
            "status": "active",
            "engine_type": "vllm",
            "dispatch_capabilities": dispatch_capabilities,
            "parallel_config": {"tp_size": tp, "dp_size": 1},
            "enable_multi_endpoints": True,
            "endpoints": {host: {"0": endpoint}},
        }
    return sources


def allocate_ids(
    previous: Optional[MotorMembershipState], sources: Dict[str, Dict]
) -> Tuple[MotorMembershipState, List[Dict]]:
    state = previous.model_copy(deep=True) if previous else MotorMembershipState()
    state.identities = {
        identity: value
        for identity, value in state.identities.items()
        if identity in sources
    }
    desired = []
    for identity, member in sorted(sources.items()):
        if identity not in state.identities:
            if state.next_id > 2147483647:
                raise ValueError('Motor identity space exhausted. Recreate the Router.')
            state.identities[identity] = state.next_id
            state.next_id += 1
        desired.append({**member, 'id': state.identities[identity]})
    return state, desired


def _visible_member(member) -> Dict:
    endpoints = member['endpoints']
    if isinstance(endpoints, dict):
        endpoints = [
            endpoint for group in endpoints.values() for endpoint in group.values()
        ]
    if not isinstance(endpoints, list) or len(endpoints) != 1:
        raise ValueError('invalid Motor registry endpoints')
    endpoint = endpoints[0]
    if (
        type(endpoint.get('id')) is not int
        or endpoint['id'] != 0
        or endpoint.get('headless', False) is not False
    ):
        raise ValueError('invalid Motor registry endpoint identity')
    if not isinstance(endpoint.get('ip'), str) or type(
        endpoint.get('business_port')
    ) not in (int, str):
        raise ValueError('invalid Motor registry endpoint address')
    port = int(endpoint['business_port'])
    if not endpoint['ip'] or not 0 < port <= 65535:
        raise ValueError('invalid Motor registry endpoint address')
    return {
        'id': member['id'],
        'role': member['role'],
        'model_name': member['model_name'],
        'endpoints': [(0, endpoint['ip'], port)],
    }


def read_registry(payload) -> Dict[int, Dict]:
    """Validate every visible identity before trusting the remote snapshot."""
    try:
        entries = payload['instances']
        if (
            not isinstance(entries, list)
            or type(payload['count']) is not int
            or payload['count'] != len(entries)
        ):
            raise ValueError()
        result = {}
        for member in entries:
            identity = member['id']
            if (
                type(identity) is not int
                or not 0 < identity <= 2147483647
                or identity in result
            ):
                raise ValueError()
            if member['role'] not in ('prefill', 'decode') or not isinstance(
                member['model_name'], str
            ):
                raise ValueError()
            result[identity] = _visible_member(member)
        return result
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError('invalid Motor registry response') from exc


async def reconcile_membership(
    client, base: str, key: str, desired: List[Dict], *, proxy=None, proxy_token=None
) -> bool:
    """Read/diff/write/read; unchanged members keep their circuit breaker state."""
    headers = {'X-Motor-Management-Key': key}
    if proxy and proxy_token:
        # Request headers, not `proxy_headers`: aiohttp sends `proxy_headers`
        # only on a CONNECT tunnel, so a plain-HTTP hop would arrive without
        # its credential. The server's forward proxy drops this hop-by-hop
        # header before forwarding, so Motor never sees it.
        headers['Proxy-Authorization'] = f'Bearer {proxy_token}'

    async def request(method, path, body=None):
        with allow_proxy_target(proxy):
            async with client.request(
                method,
                base + path,
                json=body,
                headers=headers,
                proxy=proxy,
                timeout=aiohttp.ClientTimeout(total=15),
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise ValueError('Motor management request failed')
                payload = await response.json()
                if method == 'POST' and payload.get('status') != 'success':
                    raise ValueError('Motor rejected membership update')
                return payload

    current = read_registry(await request('GET', '/instances'))
    wanted = {member['id']: _visible_member(member) for member in desired}
    if not current and wanted:
        await request(
            'POST', '/instances/refresh', {'event': 'set', 'instances': desired}
        )
    else:
        stale = [
            identity
            for identity, member in current.items()
            if wanted.get(identity) != member
        ]
        if stale:
            removals = [
                {
                    'id': i,
                    'job_name': f'gpustack-retired-{i}',
                    'model_name': current[i]['model_name'],
                    'role': current[i]['role'],
                }
                for i in stale
            ]
            await request(
                'POST', '/instances/refresh', {'event': 'del', 'instances': removals}
            )
            current = read_registry(await request('GET', '/instances'))
            if any(i in current for i in stale):
                return False
        additions = [
            member
            for member in desired
            if current.get(member['id']) != wanted[member['id']]
        ]
        if additions:
            await request(
                'POST', '/instances/refresh', {'event': 'add', 'instances': additions}
            )
    return read_registry(await request('GET', '/instances')) == wanted


@dataclass(frozen=True)
class Reservation:
    model_id: int
    router_id: int
    fence: dict
    desired_fingerprint: str
    desired: List[Dict]
    key: str = field(default='', repr=False)
    hybrid_fallback: bool = False


async def control_ready(
    client, base: str, *, key=None, proxy=None, proxy_token=None
) -> bool:
    headers = (
        {'Proxy-Authorization': f'Bearer {proxy_token}'}
        if proxy and proxy_token
        else {}
    )
    if key:
        headers['X-Motor-Management-Key'] = key
    with allow_proxy_target(proxy):
        async with client.request(
            'GET',
            base + '/readiness',
            headers=headers,
            proxy=proxy,
            timeout=aiohttp.ClientTimeout(total=5),
            allow_redirects=False,
        ) as response:
            if response.status != 200:
                return False
            payload = await response.json()
            return isinstance(payload, dict) and payload.get('ready') is True


def control_eligible(instance) -> bool:
    return (
        instance is not None
        and instance.role == "router"
        and instance.state in ("initializing", "starting", "running")
        and instance.deleted_at is None
        and instance.draining_since is None
        and bool(
            instance.worker_id
            and instance.group_id
            and instance.port
            and instance.pd_revision_id
        )
        and "management" in (instance.named_ports or {})
    )


def conductor_endpoint(
    router, instances, worker_ips
) -> Optional[MotorConductorEndpoint]:
    eligible = [
        instance
        for instance in instances
        if instance.group_id == router.group_id
        and instance.pd_revision_id == router.pd_revision_id
        and instance.role == "kv-conductor"
        and instance.state == "running"
        and instance.deleted_at is None
        and instance.draining_since is None
        and instance.port
        and worker_ips.get(instance.worker_id)
    ]
    if len(eligible) != 1:
        return None
    (service,) = eligible
    return MotorConductorEndpoint(host=worker_ips[service.worker_id], port=service.port)


async def _control_inputs(session, model_id: int, router_id: int):
    from gpustack.server.pd.mode_catalog import pd_mode_for_model
    from gpustack.server.pd.router_membership import router_worker_ips
    from gpustack.server.pd.runtime import (
        bound_member_may_launch,
        load_pd_execution_model,
    )

    model = await Model.one_by_id(session, model_id, for_update=True, refresh=True)
    if model is None:
        raise ValueError("Motor Router launch is no longer active")
    members = await ModelInstance.all_by_field(
        session, "model_id", model_id, refresh=True, for_update=True
    )
    router = next((member for member in members if member.id == router_id), None)
    if (
        not control_eligible(router)
        or router.model_id != model.id
        or router.cluster_id != model.cluster_id
        or router.owner_principal_id != model.owner_principal_id
        or not bound_member_may_launch(model, router)
    ):
        raise ValueError("Motor Router launch is no longer active")
    projected = await load_pd_execution_model(session, model, router.pd_revision_id)
    mode = pd_mode_for_model(projected)
    if mode.router is None or mode.router.adapter != "motor_v1":
        raise ValueError("Motor Router is not bound to the managed adapter")
    ips = await router_worker_ips(session, model.cluster_id)
    features = projected.disaggregation.features
    affinity = "kv_event_routing" in features
    hybrid_fallback = HYBRID_FALLBACK_FEATURE in features
    if affinity and _conductor_moved(router, members, ips):
        raise _ConductorMoved(router.id)
    sources = desired_sources(
        projected,
        router,
        members,
        ips,
        affinity=affinity,
        hybrid_fallback=hybrid_fallback,
    )
    return router, sources, hybrid_fallback


class _ConductorMoved(Exception):
    def __init__(self, router_id: int) -> None:
        super().__init__("Motor Router is switching to its replacement KV Conductor")
        self.router_id = router_id


class _RouterAddressUnknown(ValueError):
    pass


def _conductor_moved(router, members, ips) -> bool:
    state = get_motor_state(router)
    previous = state.conductor_endpoint if state is not None else None
    if not previous or router.state != "running":
        return False
    endpoint = conductor_endpoint(router, members, ips)
    return endpoint is not None and previous != conductor_identity(endpoint)


async def _restart_motor_on_conductor_move(session, router_id: int) -> None:
    from gpustack.server.services import ModelInstanceService

    # Release the outer FOR UPDATE read transaction before deleting the router
    # in its own transaction so row locks are never committed mid-read, then
    # reload by id because rollback expires ORM attributes on AsyncSession.
    await session.rollback()
    current = await ModelInstance.one_by_id(session, router_id)
    if current is not None:
        await ModelInstanceService(session).delete(current)
    raise ValueError("Motor Router is switching to its replacement KV Conductor")


def conductor_identity(endpoint: MotorConductorEndpoint) -> str:
    return f"{endpoint.host}:{endpoint.port}"


async def reserve_membership(
    session, model_id: int, router_id: int, root: str
) -> Reservation:
    """Commit allocated identities before issuing network requests."""
    try:
        router, sources, hybrid_fallback = await _control_inputs(
            session, model_id, router_id
        )
    except _ConductorMoved as moved:
        await _restart_motor_on_conductor_move(session, moved.router_id)
        raise  # unreachable
    previous = get_motor_state(router)
    state, desired = allocate_ids(previous, sources)
    if state != previous:
        set_motor_state(router, state)
        session.add(router)
    result = Reservation(
        model_id,
        router_id,
        launch_fence(router),
        fingerprint(sources),
        desired,
        management_key(root, router),
        hybrid_fallback=hybrid_fallback,
    )
    await session.commit()
    return result


async def confirm_membership(session, reserved: Reservation) -> bool:
    """Fence remote observations against changes in the active group."""
    try:
        router, sources, _ = await _control_inputs(
            session, reserved.model_id, reserved.router_id
        )
    except _ConductorMoved as moved:
        await _restart_motor_on_conductor_move(session, moved.router_id)
        raise  # unreachable
    if (
        launch_fence(router) != reserved.fence
        or fingerprint(sources) != reserved.desired_fingerprint
    ):
        await session.rollback()
        return False
    state = get_motor_state(router)
    if state is None:
        await session.rollback()
        return False
    if state.confirmed_fingerprint != reserved.desired_fingerprint:
        set_motor_state(
            router,
            state.model_copy(
                update={"confirmed_fingerprint": reserved.desired_fingerprint}
            ),
        )
        session.add(router)
    await session.commit()
    return True


async def reconcile_motor_router(session, model, instances, dial) -> None:
    """Run native control on short independent transactions and report readiness.

    The caller's session must hold no row locks: each control transaction
    locks the Model and its instances on a session of its own.
    """
    from gpustack.config.config import get_global_config
    from gpustack.server.pd import membership as pd_membership

    router_ids = [member.id for member in instances if control_eligible(member)]
    bind = session.bind
    model_id = model.id
    lock = _control_locks.setdefault(model_id, asyncio.Lock())
    ready = bool(router_ids)
    any_readable = False
    reason = (
        "Waiting for Motor membership confirmation"
        if router_ids
        else "Waiting for Motor Router startup"
    )
    unreadable_router_ids = []
    async with lock:
        for router_id in router_ids:
            router_running = False
            try:
                async with AsyncSession(bind=bind, expire_on_commit=False) as control:
                    reserved = await reserve_membership(
                        control, model_id, router_id, get_global_config().jwt_secret_key
                    )
                    router = await ModelInstance.one_by_id(
                        control, router_id, refresh=True
                    )
                    if (
                        not control_eligible(router)
                        or launch_fence(router) != reserved.fence
                    ):
                        raise ValueError("Motor Router launch moved before control")
                    router_running = router.state == "running"
                    host, proxy, proxy_token = await dial(control, router)
                    await control.commit()
                    if not host:
                        raise _RouterAddressUnknown(
                            "Motor Router address is not known yet"
                        )
                    port = reserved.fence["named_ports"]["management"]["base"]
                    async with aiohttp.ClientSession(
                        connector=create_worker_tcp_connector(force_close=True)
                    ) as client:
                        base = f"http://{router_peer_url_host(host)}:{port}"
                        observed = await reconcile_membership(
                            client,
                            base,
                            reserved.key,
                            reserved.desired,
                            proxy=proxy,
                            proxy_token=proxy_token,
                        )
                        any_readable = True
                        roles = {member["role"] for member in reserved.desired}
                        roles_ready = (
                            bool(roles)
                            if reserved.hybrid_fallback
                            else roles == {"prefill", "decode"}
                        )
                        observed = (
                            observed
                            and roles_ready
                            and await control_ready(
                                client,
                                base,
                                key=reserved.key,
                                proxy=proxy,
                                proxy_token=proxy_token,
                            )
                        )
                    if not observed or not await confirm_membership(control, reserved):
                        ready = False
                        required_roles = (
                            "Prefill or Decode"
                            if reserved.hybrid_fallback
                            else "Prefill and Decode"
                        )
                        reason = (
                            "Waiting for Motor readiness with confirmed "
                            f"{required_roles} membership"
                        )
            except (
                ValueError,
                ConflictException,
                aiohttp.ClientError,
                TimeoutError,
            ) as exc:
                if router_running and isinstance(
                    exc, (aiohttp.ClientError, TimeoutError, _RouterAddressUnknown)
                ):
                    unreadable_router_ids.append(router_id)
                logger.warning(
                    "Motor membership reconciliation deferred for model %s Router %s: %s: %s",
                    model_id,
                    router_id,
                    type(exc).__name__,
                    exc,
                )
                ready = False
            except Exception as exc:
                # Exception messages can include configuration from bound SQL values.
                logger.error(
                    "Motor membership reconciliation failed for model %s Router %s: %s\n%s",
                    model_id,
                    router_id,
                    type(exc).__name__,
                    "".join(traceback.format_tb(exc.__traceback__)),
                )
                ready = False
    if unreadable_router_ids:
        reason = "Motor Router management endpoint is unreachable"
    pd_membership.record(
        model_id,
        pd_membership.MembershipOutcome(
            ok=ready,
            reason=None if ready else reason,
            unreadable=bool(unreadable_router_ids),
            unreadable_router_ids=unreadable_router_ids,
        ),
        # Motor readiness may stay false even when its management API is healthy.
        explain_persistent_failure=False,
        reset_restart_budget=any_readable,
    )
