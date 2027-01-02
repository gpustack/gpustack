"""Validate topology constraints and resolve per-role placement widths."""

import asyncio
import json
import logging
from collections import Counter
from typing import Any, List, Optional, Sequence, Set, Tuple, Union, Mapping

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.clusters import GatherStrategyEnum
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    ModelCreate,
    ModelSpecBase,
    ModelUpdate,
    get_backend,
    get_backend_family,
    role_takes_no_accelerator,
    find_role,
)
from gpustack.schemas.pd_mode_resolution import PDResolvedRole
from gpustack.schemas.workers import Worker
from gpustack.server.cluster_load import (
    resolve_worker_statuses,
    session_dialect_name,
)
from gpustack.validation.pd.common import (
    OWNER_SCOPE_UNSET,
    effective_model_spec,
    pd_catalog_owner,
    saved_pd_role,
    validation_role_model,
)

logger = logging.getLogger(__name__)


async def validate_gather_layer(
    session: AsyncSession,
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    cluster_id: Optional[int] = None,
    stored: Optional[Model] = None,
    owner_principal_id: Any = OWNER_SCOPE_UNSET,
    pd_plan=None,
) -> None:
    """Refuse a `gather.layer` this cluster has no rung for.

    The failure this prevents is silence, not a crash. The solver's
    `_enforced_gather` stands an unknown layer down and places the group as if
    nothing had been asked for — correct behaviour there (a layer renamed under
    a *running* deployment must not take it down) and exactly the wrong
    behaviour at submit time, where it would accept a `MustGather` under a
    promise nothing enforces.

    It is checked here rather than on `GatherSpec` because the answer depends
    on the cluster: the layer names are the cluster's own declaration, which a
    field validator on the model has no access to. `accelerator_domain` is
    subject to the same rule as every other name — valid only for a cluster
    that actually declared a layer called that.

    A cluster that cannot be read is left alone rather than guessed at:
    scheduling still stands the requirement down, so the cost is a missed
    refusal, not a wrong one.
    """
    model_in = effective_model_spec(model_in, stored)
    owner_principal_id = pd_catalog_owner(model_in, owner_principal_id, stored=stored)
    gather = getattr(model_in, "gather", None)
    layer = getattr(gather, "layer", None)
    if not layer:
        return

    from gpustack.schemas.clusters import Cluster
    from gpustack.topology.tree import NODE_LAYER, TopologyError
    from gpustack.topology.vocabulary import (
        gather_layer_names,
        validate_declaration,
    )

    if layer == NODE_LAYER:
        await _refuse_a_floor_no_member_can_meet(
            session,
            model_in,
            cluster_id,
            backend_families=backend_families,
            owner_principal_id=owner_principal_id,
            pd_plan=pd_plan,
        )
        return

    effective_cluster_id = cluster_id or getattr(model_in, "cluster_id", None)
    if effective_cluster_id is None:
        return
    cluster = await Cluster.one_by_id(session, effective_cluster_id)
    if cluster is None:
        return

    try:
        names = gather_layer_names(validate_declaration(cluster.topology))
    except TopologyError:
        # The cluster's own declaration is broken; refusing the *model* for it
        # would send the operator to the wrong page.
        return
    if layer not in names:
        raise BadRequestException(
            message=(
                f"gather layer {layer!r} is not a layer of this cluster. "
                f"Available: {', '.join(names)}."
            )
        )


async def _refuse_a_floor_no_member_can_meet(
    session: AsyncSession,
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    cluster_id: Optional[int],
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    owner_principal_id: Any = OWNER_SCOPE_UNSET,
    pd_plan=None,
) -> None:
    """Refuse «all members on one machine» when a member cannot fit on one.

    **The one contradiction cross-machine members introduce.** A floor at the
    host rung says every member of the group sits on a single machine; a role
    whose tensor-parallel width exceeds any machine in the cluster needs two.
    Both are things the operator asked for, and no placement satisfies them
    together.

    Caught here rather than left to the solver because the two answers read
    completely differently. At placement time it surfaces as a group that never
    leaves PENDING with a capacity sentence beside it -- and the cluster is not
    short of capacity, so the reader goes looking for cards that are already
    there. At submit time it is one sentence naming the two settings that
    disagree, while both are still on screen.

    Silent about everything it cannot be sure of: a parallel width the engine
    was never told, a cluster whose workers cannot be read, a backend whose
    width this does not know how to ask for. A refusal is only worth issuing
    when the contradiction is certain.
    """
    gather = getattr(model_in, "gather", None)
    if getattr(gather, "strategy", None) != GatherStrategyEnum.MUST_GATHER:
        # `PreferGather` at the host rung is a target, not a promise. A member
        # that has to span simply misses it and says so afterwards.
        return

    spanning, widest = await roles_that_must_span(
        session,
        model_in,
        cluster_id,
        backend_families=backend_families,
        owner_principal_id=owner_principal_id,
        pd_plan=pd_plan,
    )
    if spanning:
        requirements = ", ".join(
            f"{name!r} needs {width} GPUs" for name, width in spanning
        )
        raise BadRequestException(
            message=(
                f"Roles that must span machines: {requirements}. The widest worker "
                f"in this cluster has at most {widest} usable GPUs, "
                f"but this deployment also asks for every member to be on one "
                f"machine, and to be refused rather than placed outside it. "
                f"Lower the parallel size, or choose a looser topology floor."
            )
        )


async def roles_that_must_span(
    session: AsyncSession,
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    cluster_id: Optional[int] = None,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    backend_definitions: Optional[Mapping[str, Any]] = None,
    owner_principal_id: Any = OWNER_SCOPE_UNSET,
    pd_plan=None,
) -> Tuple[List[Tuple[str, int]], int]:
    """Which roles cannot fit one machine, and how wide the widest machine is.

    Arithmetic, not a placement solve — which is the whole reason it is safe to
    ask while a form is still being typed. It compares a width the operator has
    already stated against a fact about the cluster; it does not select
    candidates, does not consult free capacity, and its answer does not move
    while the rest of the form is filled in. It must not become the other
    thing: a verdict about a finished configuration, asked of a half finished
    one, which conflates «this tier does not fit» with «I cannot tell yet».

    Empty is the answer for everything it cannot be sure of — a width the
    engine was never told, a cluster whose workers cannot be read, a backend
    whose width this does not know how to ask for. Both callers treat «not
    sure» as «not spanning».
    """
    effective_cluster_id = cluster_id or getattr(model_in, "cluster_id", None)
    if effective_cluster_id is None:
        return [], 0

    # Widths first: a deployment that never stated one cannot span anything,
    # and asking the cluster about it would be a query for nothing.
    owner_principal_id = pd_catalog_owner(model_in, owner_principal_id)
    widths = []
    for spec in getattr(model_in, "roles", None) or []:
        width = await _role_gpu_width(
            session,
            model_in,
            spec.name,
            backend_families=backend_families,
            backend_definitions=backend_definitions,
            owner_principal_id=owner_principal_id,
            pd_plan=pd_plan,
        )
        if width:
            widths.append((spec.name, width))
    if not widths:
        return [], 0

    from gpustack.policies.worker_filters.pd_mode_filter import required_vendors

    wanted = required_vendors(model_in)
    if session_dialect_name(session) is not None:
        res = await session.exec(
            select(Worker.id, Worker.updated_at)
            .where(
                Worker.cluster_id == effective_cluster_id,
                Worker.deleted_at.is_(None),
            )
            .execution_options(autoflush=False)
        )
        light_rows = res.all() if res is not None else []
        statuses_by_id = await resolve_worker_statuses(session, light_rows)
        raw_statuses = [statuses_by_id.get(row[0]) for row in light_rows]
        if len(raw_statuses) > 100:
            widest = await asyncio.to_thread(
                _widest_gpu_capacity_from_raw_statuses, raw_statuses, wanted
            )
        else:
            widest = _widest_gpu_capacity_from_raw_statuses(raw_statuses, wanted)
    else:
        workers = await Worker.all_by_field(session, "cluster_id", effective_cluster_id)
        widest = max(
            (_worker_gpu_capacity(worker, wanted) for worker in workers),
            default=0,
        )
    if widest == 0:
        return [], 0

    return [(name, width) for name, width in widths if width > widest], widest


def _raw_status_gpu_capacity(raw_status: Any, wanted: Optional[Set[str]]) -> int:
    if wanted == set() or raw_status is None:
        return 0
    if isinstance(raw_status, (str, bytes, bytearray)):
        try:
            raw_status = json.loads(raw_status)
        except (TypeError, ValueError):
            return 0
    if isinstance(raw_status, dict):
        devices = raw_status.get("gpu_devices") or []
    else:
        devices = getattr(raw_status, "gpu_devices", None) or []
    if not isinstance(devices, list):
        return 0
    counts: Counter[str] = Counter()
    for device in devices:
        if isinstance(device, dict):
            vendor = (device.get("vendor") or "").lower()
        else:
            vendor = (getattr(device, "vendor", None) or "").lower()
        counts[vendor] += 1
    unknown = counts.pop("", 0)
    return unknown + max(
        (
            count
            for vendor, count in counts.items()
            if wanted is None or vendor in wanted
        ),
        default=0,
    )


def _widest_gpu_capacity_from_raw_statuses(
    raw_statuses: Sequence[Any], wanted: Optional[Set[str]]
) -> int:
    return max(
        (_raw_status_gpu_capacity(raw_status, wanted) for raw_status in raw_statuses),
        default=0,
    )


def _worker_gpu_capacity(worker: Worker, wanted: Optional[Set[str]]) -> int:
    """Count one eligible vendor partition, leaving unknown vendors possible."""
    if wanted == set():
        return 0
    devices = (worker.status and worker.status.gpu_devices) or []
    counts = Counter(
        (getattr(device, "vendor", None) or "").lower() for device in devices
    )
    unknown = counts.pop("", 0)
    # One member cannot combine vendors. Unreported vendors could still belong
    # to the eligible partition, so include them in this capacity upper bound.
    return unknown + max(
        (
            count
            for vendor, count in counts.items()
            if wanted is None or vendor in wanted
        ),
        default=0,
    )


async def _role_gpu_width(
    session: Optional[AsyncSession],
    model_in: ModelSpecBase,
    role_name: str,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    backend_definitions: Optional[Mapping[str, Any]] = None,
    owner_principal_id: Optional[int] = None,
    pd_plan=None,
) -> Optional[int]:
    """Ask the engine selector how many GPUs fit the role's launch inputs."""
    from gpustack.scheduler.evaluator import vllm_version_placement_model
    from gpustack.scheduler.metadata_errors import VLLMBackendUnavailable
    from gpustack.scheduler.scheduler import model_gpus_per_replica

    if role_takes_no_accelerator(model_in, role_name):
        return None
    try:
        projected = validation_role_model(model_in, role_name)
        resolved = saved_pd_role(pd_plan, role_name)
        if resolved is not None:
            backend = resolved.backend_family or resolved.backend
        else:
            backend = get_backend_family(
                model_in, backend_families, find_role(model_in, role_name)
            )
    except Exception:
        logger.debug(
            "Could not project model configuration for role '%s'",
            role_name,
            exc_info=True,
        )
        return None
    if backend not in (BackendEnum.VLLM, BackendEnum.SGLANG):
        return None
    try:
        if resolved is not None:
            projected = _frozen_role_width_model(projected, backend, resolved)
        elif backend == BackendEnum.VLLM:
            role_backend = get_backend(projected)
            lookup_kwargs: dict[str, Any] = {
                "owner_principal_id": owner_principal_id,
            }
            if backend_definitions and role_backend in backend_definitions:
                lookup_kwargs["definition"] = backend_definitions[role_backend]
            try:
                projected = await vllm_version_placement_model(
                    session,
                    projected,
                    backend,
                    role_name,
                    **lookup_kwargs,
                )
            except VLLMBackendUnavailable:
                logger.debug(
                    "Falling back to submitted launch inputs for role '%s'",
                    role_name,
                    exc_info=True,
                )
        return model_gpus_per_replica(projected, backend_family=backend)
    except Exception:
        logger.debug(
            "Could not resolve GPU width for role '%s'", role_name, exc_info=True
        )
        return None


def _frozen_role_width_model(
    model: ModelSpecBase, family: str, role: PDResolvedRole
) -> ModelSpecBase:
    """Overlay the saved launch onto the submitted placement and scaling inputs."""
    from gpustack.utils.command import sglang_run_command_args
    from gpustack.validation.pd.effective import role_parameter_rows

    parameters = role.backend_parameters
    if family == BackendEnum.SGLANG:
        parameters = [
            *(role.entrypoint or []),
            *sglang_run_command_args(role.run_command, role.env),
            *parameters,
        ]
    projected = model.model_copy(
        update={
            "backend": role.backend,
            "backend_version": role.backend_version,
            "image_name": role.pull_reference,
            "run_command": role.run_command,
            "backend_parameters": role_parameter_rows(parameters),
            "env": role.env,
        }
    )
    if family == BackendEnum.VLLM:
        projected._vllm_entrypoint_args = role.entrypoint or []
        projected._vllm_command_env = role.env
    return projected
