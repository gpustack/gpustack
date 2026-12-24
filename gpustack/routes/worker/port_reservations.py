from collections import defaultdict
from typing import Annotated, Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request

from gpustack.api.auth import worker_auth
from gpustack.schemas.models import member_worker_ids
from gpustack.schemas.port_reservations import (
    ModelPortClaim,
    PortClaimResult,
    WorkerPortAvailability,
)
from gpustack.utils import network
from gpustack.worker.port_reservations import (
    model_instance_listener_ports,
    model_instance_ports,
    model_instance_workload_names,
    retiring_listener_ports,
)
from gpustack.utils.model_instance_workers import get_model_instance_workloads

router = APIRouter(dependencies=[Depends(worker_auth)])


def _instance(request: Request, instance_id: int):
    manager = request.app.state.serve_manager
    instance = manager._clientset.model_instances.get(id=instance_id, use_cache=False)
    if manager._worker_id not in member_worker_ids(instance):
        raise HTTPException(
            status_code=404, detail="Model instance is not assigned here"
        )
    # Tentative allocations must also be reaped if the coordinator disappears
    # before publishing ports or a watch misses the instance's deletion.
    with manager._model_instance_start_lock:
        manager._model_instance_by_instance_id.setdefault(instance_id, instance)
    return manager, instance


def _availability(
    manager, request, instance_id=None, *, reservation=False, retiring_instance_ids=()
) -> WorkerPortAvailability:
    port_range = manager._config.service_port_range
    start, end = network.parse_port_range(port_range)
    host = request.app.state.worker_ip_getter()
    generation, claim_version = (
        manager._port_reservations.claim_state(instance_id)
        if reservation
        else (uuid4(), None)
    )
    pending_cleanup = False
    retiring_containers = set()
    assigned_ports = set()
    if reservation:
        with manager._port_reservations.allocation(
            manager._clientset, manager._worker_id, model_instance_id=instance_id
        ) as taken:
            busy = set(taken)
            pending_cleanup = taken.pending_cleanup
    else:
        busy = manager._port_reservations.local_ports(
            instance_id, retiring_instance_ids=retiring_instance_ids
        )
        tracked = (
            manager._model_instance_by_instance_id.get(instance_id)
            if instance_id is not None
            else None
        )
        own_model_workloads = (
            model_instance_workload_names(tracked, manager._worker_id)
            if tracked is not None
            else None
        )
        own_model_restart_count = (
            (tracked.restart_count or 0) if tracked is not None else None
        )
        retiring_workloads = defaultdict(set)
        retiring_workload_ports = defaultdict(set)
        for retiring_id in retiring_instance_ids:
            retiring = manager._model_instance_by_instance_id.get(retiring_id)
            if retiring is not None:
                for name in model_instance_workload_names(retiring, manager._worker_id):
                    retiring_workloads[name].add(str(retiring_id))
                    retiring_workload_ports[name].update(
                        model_instance_listener_ports(
                            retiring, manager._worker_id, name
                        )
                    )
        live_retiring_workloads = set()
        runtime_busy, pending_cleanup = manager._port_reservations.runtime_ports(
            model_instance_id=instance_id,
            own_model_workloads=own_model_workloads,
            own_model_restart_count=own_model_restart_count,
            retiring_workloads=retiring_workloads,
            retiring_containers=retiring_containers,
            live_retiring_workloads=live_retiring_workloads,
        )
        for name in live_retiring_workloads:
            assigned_ports.update(retiring_workload_ports[name])
        busy.update(runtime_busy)
    # Claims recheck occupancy under the lock; the advisory socket scan must
    # leave allocations and cleanup free to proceed while it probes the range.
    occupied = set(busy)
    retiring_listeners = retiring_listener_ports(
        retiring_containers, start, end, assigned_ports=assigned_ports
    )
    busy.update(
        port
        for port in range(start, end + 1)
        if port not in occupied
        and port not in retiring_listeners
        and not network.is_port_available(port, host)
    )
    return WorkerPortAvailability(
        worker_id=manager._worker_id,
        generation=generation,
        claim_version=claim_version,
        port_range=port_range,
        unavailable_ports=sorted(busy),
        pending_cleanup=pending_cleanup,
    )


@router.get("/port-reservations")
def scheduling_availability(
    request: Request,
    exclude_instance_id: Optional[int] = Query(default=None, ge=1),
    retiring_instance_ids: Annotated[
        Optional[list[Annotated[int, Query(ge=1)]]], Query()
    ] = None,
) -> WorkerPortAvailability:
    """Read advisory capacity before a scheduler binds an instance to this Worker."""
    return _availability(
        request.app.state.serve_manager,
        request,
        exclude_instance_id,
        retiring_instance_ids=retiring_instance_ids or (),
    )


@router.get("/port-reservations/{instance_id}")
def availability(instance_id: int, request: Request) -> WorkerPortAvailability:
    manager, _ = _instance(request, instance_id)
    return _availability(manager, request, instance_id, reservation=True)


@router.post("/port-reservations/{instance_id}")
def reserve(
    instance_id: int, claim: ModelPortClaim, request: Request
) -> PortClaimResult:
    manager, instance = _instance(request, instance_id)
    if get_model_instance_workloads(instance) is not None and claim.restart_count != (
        instance.restart_count or 0
    ):
        raise HTTPException(status_code=409, detail="Port claim generation mismatch")
    ports = set(claim.ports)
    generation = claim.generations.get(manager._worker_id)
    if generation is None:
        raise HTTPException(status_code=409, detail="Missing worker port generation")
    if instance.port and ports != model_instance_ports(instance, manager._worker_id):
        raise HTTPException(
            status_code=409, detail="Published model ports cannot change"
        )
    result = manager._port_reservations.reserve_model(
        manager._clientset,
        manager._worker_id,
        instance_id,
        str(claim.token),
        ports,
        manager._config.service_port_range,
        request.app.state.worker_ip_getter(),
        generation=generation,
        replace_version=claim.replaces.get(manager._worker_id),
        recoverable=not bool(instance.port),
    )
    if result.accepted:
        # Reaping can run while the authoritative lookup or lock acquisition
        # is in flight. Keep every accepted claim visible to the next reap.
        with manager._model_instance_start_lock:
            manager._model_instance_by_instance_id.setdefault(instance_id, instance)
    return result


@router.delete("/port-reservations/{instance_id}", status_code=204)
def release(
    instance_id: int,
    token: Annotated[UUID, Header(alias="X-Claim-Token")],
    request: Request,
) -> None:
    manager, _ = _instance(request, instance_id)
    manager._port_reservations.release_claim(instance_id, str(token))
