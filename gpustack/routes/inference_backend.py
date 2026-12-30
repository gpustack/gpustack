import asyncio
from dataclasses import dataclass
import json
import logging
import time
from typing import Any, List, Sequence, Set, Tuple, Optional, Dict

import yaml
from fastapi import APIRouter, Body
from gpustack_runner.runner import ServiceVersionedRunner
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError, StatementError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.responses import StreamingResponse

from gpustack.api.streaming import tenant_streaming
from gpustack.api.exceptions import (
    AlreadyExistsException,
    BadRequestException,
    ClientFacingValidationError,
    HTTPException,
    InternalServerErrorException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import (
    TenantContext,
    assert_cluster_visible,
    assert_org_owned_writable,
    bypass_tenant_filter,
    cluster_scoped_system,
    tenant_list_conditions,
    validate_owner_principal,
)
from gpustack.schemas import Worker
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.common import (
    MAX_DATABASE_ID,
    MIN_DATABASE_ID,
    DatabaseIdOrAll,
    Pagination,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.inference_backend import (
    InferenceBackend,
    InferenceBackendCreate,
    InferenceBackendListItem,
    InferenceBackendResponse,
    InferenceBackendUpdate,
    InferenceBackendsPublic,
    VersionConfig,
    VersionConfigDict,
    built_in_backend_names_by_service,
    deployed_backend_versions,
    InferenceBackendPublic,
    VersionListItem,
    is_built_in_backend,
    is_built_in_pd_router,
)
from gpustack.schemas.models import BackendEnum, Model, BackendSourceEnum
from gpustack.schemas.runner_source import (
    CUSTOM_RUNNER_SOURCE_NAME,
    InferenceRunnerSource,
    RunnerOverrideEntry,
    RunnerOverrideEntriesPublic,
    runner_entries_from_sources,
    runner_versions,
    merged_service_runners,
    normalize_runner_json,
)
from gpustack.schemas.inference_backend_source import (
    BUILTIN_BACKEND_SOURCE_NAME,
    CUSTOM_BACKEND_SOURCE_NAME,
    InferenceBackendSource,
    compute_disappearing_backend_versions,
    normalize_backend_yaml,
)
from gpustack.mixins.active_record import register_post_commit_hook
from gpustack.server.bus import event_bus
from gpustack.server.cache import (
    is_distributed_cache_enabled,
    register_cache_clear_hook,
)
from gpustack.server.cluster_load import (
    prepare_worker_cache_read,
    release_clean_read_transaction,
    resolve_worker_statuses,
    session_dialect_name,
    worker_cache_version,
)
from gpustack.server.db import async_session
from gpustack.server.deps import ListParamsDep, SessionDep, TenantContextDep
from gpustack.schemas.source import SourceContent, SourceTypeEnum
from gpustack.server.sources.routes import SourceConfigSpec
from gpustack.utils.inference_backend import version_config_matches_worker_gpu_types
from gpustack.utils.yaml_error import describe_yaml_error
from gpustack_runtime.detector.ascend import get_ascend_cann_variant
from gpustack_runtime.detector import ManufacturerEnum

logger = logging.getLogger(__name__)
router = APIRouter()


def filter_yaml_fields(yaml_data: Dict, filter_keys: List[str]) -> Dict:  # noqa: C901
    """
    Recursively remove specified keys from a nested YAML dict.

    Args:
        yaml_data: Dictionary parsed from YAML content.
        filter_keys: List of keys to remove wherever they appear.

    Returns:
        The same dict instance after filtering.
    """

    if not isinstance(yaml_data, dict):
        return yaml_data

    def _filter_in_place(obj: Dict):
        # Delete keys that should be filtered
        for key in list(obj.keys()):
            if key in filter_keys:
                try:
                    del obj[key]
                except Exception:
                    # Silently ignore any deletion issues
                    pass
                continue

            # Recurse into nested dicts
            val = obj.get(key)
            if isinstance(val, dict):
                _filter_in_place(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        _filter_in_place(item)

    _filter_in_place(yaml_data)
    return yaml_data


async def check_backend_in_use(
    session: SessionDep,
    backend_name: str,
    backend_version: Optional[str] = None,
    owner_principal_id: Optional[int] = None,
) -> Tuple[bool, List[str]]:
    """
    Check if a backend or specific backend version is being used by any models.

    Args:
        session: Database session
        backend_name: The name of the backend to check
        backend_version: Optional specific version to check. If None, checks all versions.
        owner_principal_id: Optional owner scope. If None, checks models across all
            owners for a Platform backend. Otherwise, checks only this owner's models.

    Returns:
        A tuple containing:
        - Boolean indicating if the backend/version is in use
        - List of model names that are using the backend/version
    """
    try:
        fields = {"backend": backend_name}
        if backend_version:
            fields["backend_version"] = backend_version
        if owner_principal_id is not None:
            fields["owner_principal_id"] = owner_principal_id

        models = await Model.all_by_fields(session, fields)
        models = [model for model in models if model.replicas > 0]
        model_names = [model.name for model in models]
        is_in_use = len(models) > 0

        return is_in_use, model_names
    except Exception as e:
        # A failed usage lookup is not evidence that deletion is safe. Block the
        # mutation and keep the database error in the cause chain for diagnosis.
        logger.exception("Error checking backend usage")
        raise InternalServerErrorException(
            message="Failed to verify whether the inference backend is in use"
        ) from e


async def _source_owned_versions(session: AsyncSession) -> Set[Tuple[str, str]]:
    """The ``(backend_name, version)`` pairs the community sources currently own.

    A version is source-owned when ``built_in_frameworks`` is not None — the very
    rule the upsert's smart merge uses to tell a source version from one the user
    added by hand. Not ``if config.built_in_frameworks``: a source version that
    declares no framework normalizes to ``[]``, and treating that as "not ours"
    would quietly exclude it from the check below.
    """
    owned: Set[Tuple[str, str]] = set()
    for backend in await InferenceBackend.all(session):
        if (
            backend.backend_source != BackendSourceEnum.COMMUNITY
            or backend.owner_principal_id is not None
            or not backend.version_configs
        ):
            continue
        for version, version_config in backend.version_configs.root.items():
            if version_config.built_in_frameworks is not None:
                owned.add((backend.backend_name, version))
    return owned


async def _reject_versions_in_use(
    session: AsyncSession, disappearing: Set[Tuple[str, str]]
) -> None:
    """Refuse when any of the ``(backend_name, version)`` pairs about to
    disappear is still carrying a deployment. Shared by the community-backend
    and the built-in-backend checks so one wording, and one definition of "in
    use", covers both.

    Every offending pair is named in one message: an admin whose document is
    missing three deployed versions should not have to submit three times to
    learn all three.
    """
    if not disappearing:
        return
    deployed = await deployed_backend_versions(session)
    blocked = [
        f"version name '{version}' of backend '{backend_name}' "
        f"(used by: {', '.join(sorted(deployed[(backend_name, version)]))})"
        for backend_name, version in sorted(disappearing)
        if (backend_name, version) in deployed
    ]
    if blocked:
        raise BadRequestException(
            message="Cannot remove versions that are currently being used by "
            f"deployed models: {'; '.join(blocked)}",
        )


async def _reject_taking_away_a_version_in_use(
    session: AsyncSession, proposed: List[SourceContent]
) -> None:
    """Refuse a source write that would take a running model's version away.

    Injected as the source configuration's ``pre_write_check``, so all three
    manual ways to shrink the merged set — a smaller document, the baseline
    switched off, a delete — are covered by this one check, judged against the
    merge the write would actually produce.

    The probe's automatic path deliberately isn't covered: one deployment must
    not be able to freeze official updates. Each reconcile carries its own
    deployments instead — a dropped community backend is downgraded rather than
    deleted, a pinned runner coordinate or draft model is kept — so that path
    takes nothing in use away either.
    """
    await _reject_versions_in_use(
        session,
        compute_disappearing_backend_versions(
            proposed, await _source_owned_versions(session)
        ),
    )


async def _reject_taking_away_a_runner_version_in_use(
    session: AsyncSession, proposed: List[SourceContent]
) -> None:
    """The same check for built-in backend versions, which the runner catalog
    supplies rather than ``version_configs``.

    It matters more here: a custom runner document replaces the packaged catalog
    outright, so a forgotten version leaves every model pinned to it with no
    image to schedule — a failure that surfaces at the next placement, far from
    the write that caused it.

    It compares ``(service, service_version)`` only, which is the coordinate a
    model actually pins. A document that keeps a version but only for the wrong
    platform or accelerator still passes here and still fails to resolve at
    placement; catching that would need the cluster's hardware inventory, which
    is a scheduling question rather than a write-time one.
    """
    names = built_in_backend_names_by_service()

    def named(versions: Set[Tuple[str, str]]) -> Set[Tuple[str, str]]:
        return {
            (names[service], version)
            for service, version in versions
            if service in names
        }

    overrides = await RunnerOverrideEntry.all(session)
    proposed_entries = runner_entries_from_sources(proposed)
    current = named(runner_versions(overrides))
    await _reject_versions_in_use(
        session, current - named(runner_versions(proposed_entries))
    )


# Community-backend source configuration, exposed through
# ``routes/ota_sources.py``. The leader's InferenceBackendController reconciles
# the source rows into the Platform-NULL community backends (smart-merge).
COMMUNITY_BACKEND_SPEC = SourceConfigSpec(
    source_cls=InferenceBackendSource,
    normalize=normalize_backend_yaml,
    builtin_name=BUILTIN_BACKEND_SOURCE_NAME,
    custom_name=CUSTOM_BACKEND_SOURCE_NAME,
    # URL-only: a community-backend source is offline-override / official, never
    # an inline document a user hand-writes.
    allowed_types=(SourceTypeEnum.URL,),
    pre_write_check=_reject_taking_away_a_version_in_use,
)

# The built-in-backend (runner) version source. URL-only and with no BUILTIN row
# — its baseline is the in-code gpustack-runner catalog. Reopened narrowly for
# offline / version-chasing overrides; a user never hand-writes version records
# (that footgun stays shut behind the absent FILE type).
# (Distinct from BUILTIN_BACKEND_SOURCE_NAME, which is the community source's own
# packaged-baseline row, not this runner source.)
BUILTIN_BACKEND_SPEC = SourceConfigSpec(
    source_cls=InferenceRunnerSource,
    normalize=normalize_runner_json,
    custom_name=CUSTOM_RUNNER_SOURCE_NAME,
    allowed_types=(SourceTypeEnum.URL,),
    pre_write_check=_reject_taking_away_a_runner_version_in_use,
)


def get_runner_versions_and_configs(
    backend_name: str, overrides: List[RunnerOverrideEntry], **kwargs
) -> Tuple[Dict[str, ServiceVersionedRunner], VersionConfigDict, Optional[str]]:
    """
    Get runner versions and version configs for a given backend.

    Args:
        backend_name: The name of the backend service
        overrides: Official override rows layered over the packaged catalog
        kwargs: Others keyword arguments to pass to merged_service_runners()

    Returns:
        A tuple containing:
        - List of version strings
        - VersionConfigDict with version configurations
        - Default version (first available version or None)
    """
    service = backend_name.lower()
    runners_list = merged_service_runners(
        overrides,
        service=service,
        **kwargs,
    )
    runner_versions: Dict[str, ServiceVersionedRunner] = {}
    version_configs = VersionConfigDict()
    default_version = None

    if runners_list and len(runners_list) > 0:
        for version in runners_list[0].versions:
            if version.version:
                runner_versions[version.version] = version
                backend_list = [
                    f"{backend_runner.backend}" for backend_runner in version.backends
                ]
                # No source badge: a built-in backend version is either packaged
                # or corrected by the official layer, and platform content is not
                # attributed to a source the user configured.
                version_configs.root[version.version] = VersionConfig(
                    built_in_frameworks=backend_list,
                )
                if default_version is None:
                    default_version = version.version

    return runner_versions, version_configs, default_version


def deduplicate_versions(versions: List[VersionListItem]) -> List[VersionListItem]:
    seen = set()
    result = []

    for item in versions:
        key = (item.version, item.is_deprecated)
        if key not in seen:
            seen.add(key)
            result.append(item)

    return result


def get_runner_deprecate(runners: List[ServiceVersionedRunner]) -> bool:
    """
    Check if all runners are deprecated.

    Args:
        runners: List of ServiceVersionedRunner objects

    Returns:
        True if all runners are deprecated, False otherwise.
        Returns False if the list is empty.
    """
    if not runners:
        return False
    return all(
        runner.backends[0].versions[0].variants[0].deprecated for runner in runners
    )


def _collect_worker_gpu_types(workers: List[Worker]) -> Optional[Set[str]]:
    """Collect normalized GPU framework types from workers with reported inventory.

    Returns ``None`` when no workers exist or none have reported real GPU
    inventory yet (e.g. ``status is None``, ``status.gpu_devices is None``
    before GPU detection completes, or pending/placeholder workers created
    with ``WorkerStatus.get_default_status()``), signalling that version filtering
    should not hide configured versions. Returns an empty set when at least one
    worker has reported real host hardware with an explicit empty GPU device list
    (CPU-only cluster).
    """
    if not workers:
        return None

    has_reported_inventory = False
    gpu_types: Set[str] = set()
    for worker in workers:
        status = worker.status
        if status is None or status.gpu_devices is None:
            continue
        if status.gpu_devices:
            for gpu in status.gpu_devices:
                gpu_type = (gpu.type or "").strip().lower()
                if gpu_type:
                    has_reported_inventory = True
                    gpu_types.add(gpu_type)
            continue
        state = getattr(worker, "state", None)
        if isinstance(state, WorkerStateEnum) and state.is_provisioning:
            continue
        cpu = getattr(status, "cpu", None)
        memory = getattr(status, "memory", None)
        if (cpu is not None and (cpu.total or 0) > 0) or (
            memory is not None and (memory.total or 0) > 0
        ):
            has_reported_inventory = True

    if not has_reported_inventory:
        return None
    return gpu_types


def _resolve_default_version(
    backend: InferenceBackend,
    root_configs: Optional[Dict[str, VersionConfig]],
    versions: List[VersionListItem],
    worker_gpu_types: Optional[Set[str]],
    runner_default_version: Optional[str] = None,
) -> Optional[str]:
    """Return the effective default version after GPU-type filtering.

    If a configured ``default_version`` was filtered out as incompatible with
    the cluster's GPU types, fall back only to a remaining compatible version
    (preferring ``runner_default_version`` when it is still available).
    """
    available_versions = {item.version for item in versions}
    fallback = (
        runner_default_version
        if runner_default_version and runner_default_version in available_versions
        else (versions[0].version if versions else None)
    )
    if (
        backend.default_version
        and worker_gpu_types is not None
        and root_configs
        and backend.default_version in root_configs
        and backend.default_version not in available_versions
    ):
        return fallback
    if backend.is_built_in:
        return backend.default_version or fallback
    return backend.default_version


_WORKER_GPU_INVENTORY_CACHE_TTL_SECONDS = 5.0
_WORKER_GPU_INVENTORY_LARGE_FLEET_TTL_SECONDS = 30.0
_WORKER_GPU_INVENTORY_HA_LARGE_FLEET_TTL_SECONDS = 10.0
_WORKER_GPU_INVENTORY_LARGE_FLEET_THRESHOLD = 500
_WORKER_GPU_INVENTORY_CACHE_THRESHOLD = 100
_WORKER_GPU_INVENTORY_TTL_CACHE: Dict[
    Tuple[Any, ...], Tuple[float, "_WorkerGPUInventory", float]
] = {}
_WORKER_GPU_INVENTORY_LOCKS: Dict[Tuple[int, Tuple[Any, ...]], asyncio.Lock] = {}


def _worker_gpu_inventory_lock(cache_key: Tuple[Any, ...]) -> asyncio.Lock:
    loop_key = (id(asyncio.get_running_loop()), cache_key)
    lock = _WORKER_GPU_INVENTORY_LOCKS.get(loop_key)
    if lock is None:
        if len(_WORKER_GPU_INVENTORY_LOCKS) >= 64:
            for stale_key in [
                k
                for k, existing in _WORKER_GPU_INVENTORY_LOCKS.items()
                if not existing.locked()
            ]:
                _WORKER_GPU_INVENTORY_LOCKS.pop(stale_key, None)
        lock = asyncio.Lock()
        _WORKER_GPU_INVENTORY_LOCKS[loop_key] = lock
    return lock


@dataclass
class _WorkerGPUInventory:
    gpu_types: Optional[Set[str]]
    raw_gpu_types: Set[str]
    query_conditions: Set[Tuple[Optional[str], Optional[str]]]


def invalidate_worker_gpu_inventory_cache() -> None:
    _WORKER_GPU_INVENTORY_TTL_CACHE.clear()


def _invalidate_worker_gpu_inventory_on_worker_event(_event: Any) -> None:
    invalidate_worker_gpu_inventory_cache()


register_post_commit_hook("worker", _invalidate_worker_gpu_inventory_on_worker_event)
event_bus.add_remote_event_listener(
    "worker", _invalidate_worker_gpu_inventory_on_worker_event
)
register_cache_clear_hook(invalidate_worker_gpu_inventory_cache)


def _decode_raw_status(raw_status: Any) -> Any:
    if not raw_status:
        return None
    if isinstance(raw_status, str):
        try:
            parsed = json.loads(raw_status)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None
    return raw_status


def _status_field(obj: Any, field: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(field)
    return getattr(obj, field, None)


def _parse_raw_worker_gpu_inventory(
    rows: Sequence[Tuple[Any, Any]],
) -> _WorkerGPUInventory:
    if not rows:
        return _WorkerGPUInventory(
            gpu_types=None, raw_gpu_types=set(), query_conditions=set()
        )

    has_reported_inventory = False
    gpu_types: Set[str] = set()
    raw_gpu_types: Set[str] = set()
    query_conditions: Set[Tuple[Optional[str], Optional[str]]] = set()
    ascend_value = ManufacturerEnum.ASCEND.value

    for state, raw_status in rows:
        status = _decode_raw_status(raw_status)
        if status is None:
            continue
        devices = _status_field(status, "gpu_devices")
        if devices is None:
            continue
        if isinstance(devices, list) and devices:
            for gpu in devices:
                if gpu is None:
                    continue
                raw_type = _status_field(gpu, "type")
                raw_gpu_types.add(raw_type)
                normalized = (raw_type or "").strip().lower()
                if normalized:
                    has_reported_inventory = True
                    gpu_types.add(normalized)
                variant = None
                vendor = _status_field(gpu, "vendor")
                arch_family = _status_field(gpu, "arch_family")
                if (
                    vendor == ManufacturerEnum.ASCEND or vendor == ascend_value
                ) and arch_family:
                    cann_variant = get_ascend_cann_variant(arch_family)
                    variant = cann_variant.lower() if cann_variant else None
                query_conditions.add((raw_type, variant))
            continue

        if isinstance(state, WorkerStateEnum) and state.is_provisioning:
            continue
        cpu_total = _status_field(_status_field(status, "cpu"), "total") or 0
        mem_total = _status_field(_status_field(status, "memory"), "total") or 0
        if cpu_total > 0 or mem_total > 0:
            has_reported_inventory = True

    return _WorkerGPUInventory(
        gpu_types=gpu_types if has_reported_inventory else None,
        raw_gpu_types=raw_gpu_types,
        query_conditions=query_conditions,
    )


async def _load_worker_gpu_inventory(
    session: AsyncSession,
    worker_fields: Dict[str, Any],
    worker_conditions: Sequence[Any],
    cache_key: Tuple[Any, ...],
) -> Optional[_WorkerGPUInventory]:
    if not session_dialect_name(session):
        return None
    now = time.monotonic()
    cached = _WORKER_GPU_INVENTORY_TTL_CACHE.get(cache_key)
    if cached is not None and (now - cached[0]) < cached[2]:
        return cached[1]

    # End any prior read transaction on all dialects before waiting on the
    # singleflight lock so concurrent cold-cache bursts do not hold pooled DB
    # connections while queued.
    await release_clean_read_transaction(session)
    async with _worker_gpu_inventory_lock(cache_key):
        now = time.monotonic()
        cached = _WORKER_GPU_INVENTORY_TTL_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < cached[2]:
            return cached[1]

        cache_version = await prepare_worker_cache_read(session, allow_commit=True)
        stmt = select(Worker.id, Worker.updated_at, Worker.state)
        for field_name, field_value in worker_fields.items():
            col_attr = getattr(Worker, field_name)
            if field_value is None:
                stmt = stmt.where(col_attr.is_(None))
            else:
                stmt = stmt.where(col_attr == field_value)
        if worker_conditions:
            stmt = stmt.where(*worker_conditions)
        res = await session.exec(stmt.execution_options(autoflush=False))
        light_rows = list(res.all()) if res is not None else []
        statuses_by_id = await resolve_worker_statuses(
            session, [(row[0], row[1]) for row in light_rows]
        )
        rows = [(row[2], statuses_by_id.get(row[0])) for row in light_rows]
        if len(rows) > _WORKER_GPU_INVENTORY_CACHE_THRESHOLD:
            inventory = await asyncio.to_thread(_parse_raw_worker_gpu_inventory, rows)
            if cache_version is not None and worker_cache_version() == cache_version:
                large_ttl = (
                    _WORKER_GPU_INVENTORY_HA_LARGE_FLEET_TTL_SECONDS
                    if is_distributed_cache_enabled()
                    else _WORKER_GPU_INVENTORY_LARGE_FLEET_TTL_SECONDS
                )
                ttl = (
                    large_ttl
                    if len(rows) >= _WORKER_GPU_INVENTORY_LARGE_FLEET_THRESHOLD
                    else _WORKER_GPU_INVENTORY_CACHE_TTL_SECONDS
                )
                _WORKER_GPU_INVENTORY_TTL_CACHE[cache_key] = (
                    time.monotonic(),
                    inventory,
                    ttl,
                )
        else:
            inventory = _parse_raw_worker_gpu_inventory(rows)
            _WORKER_GPU_INVENTORY_TTL_CACHE.pop(cache_key, None)
        return inventory


def merge_list_runners(  # noqa: C901
    backend_name: str,
    workers: List[Worker],
    overrides: List[RunnerOverrideEntry],
    query_conditions: Optional[Set[Tuple[Optional[str], Optional[str]]]] = None,
) -> Tuple[Dict[str, List[ServiceVersionedRunner]], VersionConfigDict, Optional[str]]:
    """
    Merge runner versions and configs from multiple workers.

    Extracts gpu.type and gpu.runtime_version from each worker's GPU devices
    and uses them as query conditions for merged_service_runners.

    Args:
        backend_name: The name of the backend service
        workers: List of workers to extract GPU information from
        overrides: Runner override rows to fill-gap merge with the packaged catalog
        query_conditions: Optional pre-extracted ``(gpu_type, variant)`` tuples

    Returns:
        A tuple containing:
        - Dict[str, List[ServiceVersionedRunner]]: Merged runner versions, grouped by version
        - VersionConfigDict: Merged version configurations
        - Optional[str]: Default version (from first query)
    """
    # Collect unique query conditions from all workers
    if query_conditions is None:
        query_conditions = set()
        for worker in workers:
            if worker.status and worker.status.gpu_devices:
                for gpu in worker.status.gpu_devices:
                    # Extract variant for Ascend GPUs. An unmapped SoC yields
                    # None, which queries without a variant.
                    variant = None
                    if gpu.vendor == ManufacturerEnum.ASCEND and gpu.arch_family:
                        cann_variant = get_ascend_cann_variant(gpu.arch_family)
                        variant = cann_variant.lower() if cann_variant else None

                    query_conditions.add((gpu.type, variant))

    merged_runner_versions: Dict[str, List[ServiceVersionedRunner]] = {}
    merged_version_configs = VersionConfigDict()
    merged_default_version = None

    # Loop through each unique query condition
    for idx, (gpu_type, variant) in enumerate(query_conditions):
        # Build kwargs for get_runner_versions_and_configs
        kwargs = {"backend": gpu_type}
        if variant:
            kwargs["backend_variant"] = variant

        # List all versions regardless of the detected runtime version.
        runner_versions, version_configs, default_version = (
            get_runner_versions_and_configs(backend_name, overrides, **kwargs)
        )

        # For the first condition, use its results as base
        if idx == 0:
            # Convert Dict[str, ServiceVersionedRunner] to Dict[str, List[ServiceVersionedRunner]]
            merged_runner_versions = {
                version: [runner] for version, runner in runner_versions.items()
            }
            merged_version_configs = version_configs
            merged_default_version = default_version
        else:
            # Merge runner versions (append to list if exists)
            for version, runner in runner_versions.items():
                if version in merged_runner_versions:
                    merged_runner_versions[version].append(runner)
                else:
                    merged_runner_versions[version] = [runner]

            # Merge version configs
            for version, config in version_configs.root.items():
                if version not in merged_version_configs.root:
                    # Add new version
                    merged_version_configs.root[version] = config
                else:
                    # Merge built_in_frameworks (deduplicate)
                    existing_frameworks = (
                        merged_version_configs.root[version].built_in_frameworks or []
                    )
                    new_frameworks = config.built_in_frameworks or []
                    merged_frameworks = list(set(existing_frameworks + new_frameworks))
                    merged_version_configs.root[version].built_in_frameworks = (
                        merged_frameworks
                    )

    return merged_runner_versions, merged_version_configs, merged_default_version


async def get_runner_override_entries(
    params: ListParamsDep,
) -> RunnerOverrideEntriesPublic:
    """Worker-facing read-only list of runner override entries.

    Workers fetch this fresh at deploy time (unpaginated); any row here replaces
    the packaged catalog outright in ``_resolve_image``, as it does on the server.
    Mounted on the worker client router in ``routes.py``.
    """
    async with async_session() as session:
        return await RunnerOverrideEntry.paginated_by_query(
            session=session,
            page=params.page,
            per_page=params.perPage,
        )


@router.get("/list", response_model=InferenceBackendResponse)
async def list_backend_configs(  # noqa: C901
    session: SessionDep,
    ctx: TenantContextDep,
    cluster_id: Optional[DatabaseIdOrAll] = None,
):
    """
    Get list of available backend configurations with version information.

    Returns both built-in backends and custom backends from database.
    Built-in backends are identified and enhanced with runner versions.
    Each backend item includes available versions.

    Hybrid: when an Org row and a Platform row share the same backend_name,
    the Org row's metadata + version_configs win, then Platform versions
    are merged in for any keys the Org didn't define.
    """
    items = []

    worker_fields = {"deleted_at": None}
    worker_conditions = []
    if cluster_id and cluster_id > 0:
        cluster = await Cluster.one_by_id(session, cluster_id)
        assert_cluster_visible(ctx, cluster, not_found_message="Cluster not found")
        if cluster.deleted_at is not None:
            raise NotFoundException(message="Cluster not found")
        worker_fields["cluster_id"] = cluster_id
    elif ctx is not None:
        worker_conditions = tenant_list_conditions(ctx, Worker)

    # Process all backends from database (includes both built-in and custom backends)
    try:
        cache_scope = (
            "list",
            cluster_id if (cluster_id and cluster_id > 0) else None,
            bypass_tenant_filter(ctx) if ctx is not None else None,
            cluster_scoped_system(ctx) if ctx is not None else None,
            getattr(ctx, "scoped_cluster_id", None) if ctx is not None else None,
            getattr(ctx, "scoped_cluster_owner_id", None) if ctx is not None else None,
            getattr(ctx, "current_principal_id", None) if ctx is not None else None,
        )
        inventory = await _load_worker_gpu_inventory(
            session, worker_fields, worker_conditions, cache_scope
        )
        workers = (
            []
            if inventory is not None
            else await Worker.all_by_fields(
                session, worker_fields, extra_conditions=worker_conditions
            )
        )

        overrides = await RunnerOverrideEntry.all(session)

        all_rows = await _fetch_visible_backend_rows(session, ctx)
        # A merged catalog combines Global rows with exactly one Org's
        # overrides. Platform-wide callers have no selected Org, so their
        # catalog contains only Global rows; /all retains separate Org rows.
        _, owner_id = _backend_read_scope(ctx)
        visible_rows = [
            b
            for b in all_rows
            if b.owner_principal_id is None or b.owner_principal_id == owner_id
        ]
        # Group by backend_name; collapse Platform + Org into one logical
        # backend with merged versions (Org wins on key collisions). With
        # the filter above, ``visible_rows`` contains at most one Org row
        # per backend_name, so the merge is well-defined.
        #
        # Use the worker's merge rules for command/env defaults as well as
        # versions. Merged copies cannot persist changes to the source rows.
        from gpustack.utils.inference_backend import merge_backend_definitions

        grouped: Dict[str, InferenceBackend] = {}
        for backend in visible_rows:
            existing = grouped.get(backend.backend_name)
            if existing is None:
                grouped[backend.backend_name] = backend
            else:
                owner = backend if backend.owner_principal_id is not None else existing
                platform = existing if owner is backend else backend
                grouped[backend.backend_name] = merge_backend_definitions(
                    platform, owner
                )
        worker_gpu_types = (
            inventory.gpu_types
            if inventory is not None
            else _collect_worker_gpu_types(workers)
        )
        runner_query_conditions = (
            inventory.query_conditions if inventory is not None else None
        )

        for backend in grouped.values():
            if (
                not backend.is_built_in
                and backend.backend_source == BackendSourceEnum.COMMUNITY
                and not backend.enabled
            ):
                continue
            effective_version_configs = backend.version_configs
            root_configs = (
                effective_version_configs.root if effective_version_configs else None
            )
            # Get versions from version_config, filtered to frameworks compatible
            # with the selected cluster's (or visible) workers' GPU types.
            versions: List[VersionListItem] = []
            rejected_versions: Set[str] = set()
            if root_configs:
                for version, version_config in root_configs.items():
                    if version_config_matches_worker_gpu_types(
                        version_config, worker_gpu_types
                    ):
                        versions.append(
                            VersionListItem(
                                **version_config.model_dump(exclude={'env'}),
                                version=version,
                                env=backend.get_backend_env(version),
                            )
                        )
                    else:
                        rejected_versions.add(version)

            if backend.is_built_in:
                # For built-in backends, add runner versions and use special show name
                runner_versions, version_configs, default_version = merge_list_runners(
                    backend.backend_name,
                    workers,
                    overrides,
                    query_conditions=runner_query_conditions,
                )
                # Merge runner versions with existing versions, excluding any
                # version key whose configured override was rejected above
                # (deployment prioritizes version_configs over built-in runners).
                for version, config in version_configs.root.items():
                    if version in rejected_versions:
                        continue
                    # Check if this version has any built-in frameworks
                    if config.built_in_frameworks:
                        # Versions are only marked deprecated when no worker is compatible with them.
                        is_deprecated = get_runner_deprecate(
                            runner_versions.get(version, [])
                        )
                        # Get environment for this specific version
                        version_env = backend.get_backend_env(version)
                        versions.append(
                            VersionListItem(
                                **config.model_dump(exclude={'env'}),
                                version=version,
                                is_deprecated=is_deprecated,
                                env=version_env,
                            )
                        )

                # Remove duplicates while preserving order
                versions = deduplicate_versions(versions)

                # Use the runner-derived default if the row didn't set one or if
                # its configured default was filtered out for this cluster;
                # local var so we don't mutate the ORM object.
                effective_default_version = _resolve_default_version(
                    backend,
                    root_configs,
                    versions,
                    worker_gpu_types,
                    runner_default_version=default_version,
                )

                backend_item = InferenceBackendListItem(
                    backend_name=backend.backend_name,
                    default_version=effective_default_version,
                    default_backend_param=backend.default_backend_param,
                    default_command_version=backend.resolve_target_version(),
                    default_run_command=backend.default_run_command,
                    versions=versions,
                    is_built_in=backend.is_built_in,
                    enabled=True,
                    backend_source=BackendSourceEnum.BUILT_IN,
                    default_env=backend.default_env,
                    parameter_format=backend.parameter_format,
                    common_parameters=backend.common_parameters,
                )
            else:
                effective_default_version = _resolve_default_version(
                    backend,
                    root_configs,
                    versions,
                    worker_gpu_types,
                )
                # For custom backends, use backend_name as show_name
                backend_item = InferenceBackendListItem(
                    backend_name=backend.backend_name,
                    backend_family=backend.backend_family,
                    default_version=effective_default_version,
                    default_backend_param=backend.default_backend_param,
                    default_command_version=backend.resolve_target_version(),
                    default_run_command=backend.default_run_command,
                    versions=versions,
                    is_built_in=False,
                    enabled=backend.enabled,
                    backend_source=backend.backend_source,
                    default_env=backend.default_env,
                    parameter_format=backend.parameter_format,
                    common_parameters=backend.common_parameters,
                    source_name=backend.source_name,
                    source_type=backend.source_type,
                )

            items.append(backend_item)

        # Ensure Custom backend is always included even if not in database
        custom_backend_item = InferenceBackendListItem(
            backend_name=BackendEnum.CUSTOM,
            default_version=None,
            default_backend_param=None,
            versions=[],
            is_built_in=False,
            enabled=True,
            backend_source=BackendSourceEnum.BUILT_IN,
            default_env=None,
        )
        items.append(custom_backend_item)

    except Exception as e:
        # A 200 with an empty list reads as "no backends available" in the UI.
        # The cause stays in the log: a database error carries SQL details.
        logger.exception(f"Failed to load backends from database: {e}")
        raise InternalServerErrorException(
            message="Failed to list backend configurations"
        ) from e

    return InferenceBackendResponse(items=items)


def _backend_read_scope(ctx: Optional[TenantContext]) -> Tuple[bool, Optional[int]]:
    """Return whether reads are unrestricted and the Org used for overrides.

    Cluster service accounts use their cluster's owner, never a caller-selected
    organization. Scoped callers can read Global rows plus that owner's rows.
    """
    if cluster_scoped_system(ctx):
        return False, ctx.scoped_cluster_owner_id
    if ctx is None or bypass_tenant_filter(ctx):
        return True, None
    return False, ctx.current_principal_id


def _is_backend_visible(ctx: Optional[TenantContext], backend: Any) -> bool:
    """Apply backend read scope to a detail row or an unprojected watch event."""
    if backend is None:
        return False
    unrestricted, owner_id = _backend_read_scope(ctx)
    if unrestricted:
        return True
    if not hasattr(backend, "owner_principal_id"):
        return False
    return backend.owner_principal_id is None or (
        owner_id is not None and backend.owner_principal_id == owner_id
    )


def _hybrid_backend_conditions(ctx) -> List:
    """Hybrid visibility filter for inference_backends.

    Platform rows (owner_principal_id IS NULL) are visible to everyone.
    Org rows are visible to:
    - their own Org's members (current_principal_id matches)
    - platform admin in "All" mode (no current_principal_id) — full bypass
    - cluster-bound system principals (worker / cluster service
      accounts) — Platform rows plus the cluster's owner Org's rows.
      Model deployments aren't shared across Orgs (cluster_access
      sharing serves GPU instances), so the owner Org is the only Org
      whose backend overrides this cluster ever serves.
    - the legacy ``config.token`` system principal (no cluster
      linkage) — full bypass
    Platform admin in act-as mode (current_principal_id is set) follows the
    same scope as a non-admin caller in that Org: Platform NULL +
    that Org's rows only. They DON'T see other Orgs' rows while
    pretending to be in this one.
    """
    from sqlalchemy import or_

    unrestricted, owner_id = _backend_read_scope(ctx)
    if unrestricted:
        return []

    or_clauses = [InferenceBackend.owner_principal_id.is_(None)]
    if owner_id is not None:
        or_clauses.append(InferenceBackend.owner_principal_id == owner_id)
    return [or_(*or_clauses)]


async def _fetch_visible_backend_rows(session, ctx) -> List[InferenceBackend]:
    """Hybrid-aware DB read: Platform rows always; Org rows scoped to ctx."""
    extra_conditions = _hybrid_backend_conditions(ctx)
    if extra_conditions:
        return await InferenceBackend.all_by_fields(
            session, fields={}, extra_conditions=extra_conditions
        )
    return await InferenceBackend.all(session)


def _enrich_built_in_with_runner_versions(
    db_backend: InferenceBackendPublic,
    backend_name: str,
    with_deprecated: bool,
    overrides: List[RunnerOverrideEntry],
) -> None:
    """Layer runner-discovered versions on top of the DB row in place."""
    _, runner_versions, default_version = get_runner_versions_and_configs(
        backend_name,
        overrides,
        with_deprecated=with_deprecated,
    )
    for runner_version, version_config in runner_versions.root.items():
        db_backend.built_in_version_configs[runner_version] = version_config
    if default_version and not db_backend.default_version:
        db_backend.default_version = default_version


def _migrate_community_built_in_versions(db_backend: InferenceBackendPublic) -> None:
    """Move version_configs entries that carry built_in_frameworks into the
    dedicated built_in_version_configs map (community backends only)."""
    if (
        db_backend.backend_source != BackendSourceEnum.COMMUNITY
        or not db_backend.version_configs
        or not db_backend.version_configs.root
    ):
        return
    versions_to_move = {
        version: config
        for version, config in db_backend.version_configs.root.items()
        if config.built_in_frameworks is not None
    }
    if not versions_to_move:
        return
    if not db_backend.built_in_version_configs:
        db_backend.built_in_version_configs = {}
    db_backend.built_in_version_configs.update(versions_to_move)
    for version in versions_to_move:
        del db_backend.version_configs.root[version]


def _collapse_by_backend_name(
    db_result_sorted: List[InferenceBackend],
) -> List[InferenceBackendPublic]:
    """Collapse Platform + Org rows that share a backend_name into one
    public-model entry. Used for the non-admin single-card view.

    - Org row wins on metadata + version_configs (Org keys override
      Platform keys, missing Org keys fall back to Platform).
    - **Exception: ``enabled``**. Use ``Platform.enabled OR Org.enabled``
      so a stale or accidental Org row with ``enabled=False`` cannot
      shadow a Platform-enabled backend. The tradeoff is that an Org
      can no longer "disable" a Platform-shared community backend in
      its own scope — disabling has to happen at the Platform level.
      That's a deliberate choice: keeping the Hybrid view simple and
      avoiding "I didn't disable it but it's gone" confusion is worth
      more than per-Org opt-out, which can be re-introduced later via
      an explicit ``override_enabled`` flag if needed.

    Returns ``InferenceBackendPublic`` copies rather than ORM rows so the
    read-time merge can never be flushed back to the database. The caller
    pays one ``model_dump`` per row, which is cheap relative to the DB
    read this is feeding.
    """
    by_name: Dict[str, InferenceBackendPublic] = {}
    for backend in db_result_sorted:
        existing = by_name.get(backend.backend_name)
        if existing is None:
            by_name[backend.backend_name] = InferenceBackendPublic(
                **backend.model_dump()
            )
            continue
        # `existing` is the public copy of whatever we saw first; `backend`
        # is the new ORM row. Decide which side is the Org row and merge.
        if backend.owner_principal_id is not None:
            org_row = backend
            platform_row = existing
            target = InferenceBackendPublic(**org_row.model_dump())
        else:
            org_row = existing
            platform_row = backend
            target = org_row
        merged_versions = {
            **(
                platform_row.version_configs.root
                if platform_row.version_configs
                else {}
            ),
            **(org_row.version_configs.root if org_row.version_configs else {}),
        }
        target.version_configs = VersionConfigDict(root=merged_versions)
        target.backend_family = org_row.backend_family or platform_row.backend_family
        target.enabled = bool(org_row.enabled) or bool(platform_row.enabled)
        target.icon = platform_row.icon
        by_name[backend.backend_name] = target
    return list(by_name.values())


async def merge_runner_versions_to_db(
    session: SessionDep,
    with_deprecated: bool = True,
    *,
    ctx=None,
) -> List[InferenceBackendPublic]:
    """Backends visible to the caller, with runner versions enriched in.

    Hybrid display rules:
    - **Platform admin**: one row per DB row (no collapse). Admin needs
      to manage Platform rows and Org rows separately, so they show as
      distinct cards (typically distinguished by an Owner tag in the UI).
    - **Non-admin**: collapsed single-card view per backend_name —
      Platform + Org rows fold into one entry, Org wins on metadata,
      versions union (Org overrides Platform). Org owners don't need
      to know about the underlying two-row Hybrid storage.
    """
    db_result = await _fetch_visible_backend_rows(session, ctx)
    # Sort by id ascending so the Org row (created later, larger id)
    # naturally wins during the non-admin collapse.
    db_result_sorted = sorted(db_result, key=lambda x: x.id if x.id else 0)

    # Show uncollapsed rows for admin-style views (managing every row
    # independently). Admin act-as mode behaves like the Org member —
    # they're acting *inside* that Org and want the collapsed
    # single-card UX too.
    # System principals (worker / cluster service accounts) also get
    # uncollapsed rows: they resolve Global versus Org configuration per
    # model and need to retain each visible row's ownership in their cache.
    is_system = (
        ctx is not None
        and ctx.user is not None
        and ctx.user.kind == PrincipalType.SYSTEM
    )
    is_admin_view = (
        ctx is None
        or is_system
        or (ctx.is_platform_admin and ctx.current_principal_id is None)
    )
    if is_admin_view:
        publics = [
            InferenceBackendPublic(**row.model_dump()) for row in db_result_sorted
        ]
    else:
        publics = _collapse_by_backend_name(db_result_sorted)

    built_in_names = set(built_in_backend_names_by_service().values())
    overrides = await RunnerOverrideEntry.all(session)
    merged_backends: List[InferenceBackendPublic] = []
    for public in publics:
        if public.backend_name in built_in_names:
            _enrich_built_in_with_runner_versions(
                public, public.backend_name, with_deprecated, overrides
            )
        else:
            _migrate_community_built_in_versions(public)
        merged_backends.append(public)

    return merged_backends


def _generate_framework_index_map(  # noqa: C901
    version_config_dicts: List[Dict[str, VersionConfig]],
) -> Dict[str, List[str]]:
    """
    Generate framework index map from a list of version config dictionaries.

    Args:
        version_config_dicts: List of dictionaries mapping version names to VersionConfig objects

    Returns:
        Dictionary mapping framework names to sorted lists of supported versions
    """
    framework_map = {}

    for version_configs in version_config_dicts:
        if not version_configs:
            continue

        for version, config in version_configs.items():
            if config.built_in_frameworks:
                for framework in config.built_in_frameworks:
                    if framework not in framework_map:
                        framework_map[framework] = []
                    if version not in framework_map[framework]:
                        framework_map[framework].append(version)
            if config.custom_framework:
                if config.custom_framework not in framework_map:
                    framework_map[config.custom_framework] = []
                framework_map[config.custom_framework].append(version)

    # Sort versions for each framework
    for framework in framework_map:
        framework_map[framework].sort()

    return framework_map


@router.get("", response_model=InferenceBackendsPublic)
async def get_inference_backends(  # noqa: C901
    ctx: TenantContextDep,
    params: ListParamsDep,
    search: str = None,
    include_deprecated: bool = False,
    community: Optional[bool] = None,
    backend_source: Optional[str] = None,
):
    """
    Get paginated list of inference backends with optional search and filters.

    Args:
        params: List parameters (page, perPage, watch, sort_by)
        search: Search keyword for backend_name and description
        include_deprecated: Include deprecated versions
        community: Filter community backends (True=community only with non-custom versions, False/None=all backends)
        backend_source: Filter by backend source (built-in, custom, or community)

    Returns:
        InferenceBackendsPublic: Paginated list of inference backends
    """
    fields = {}

    if params.watch:
        return StreamingResponse(
            tenant_streaming(
                InferenceBackend,
                ctx,
                fields=fields,
                visibility_filter=lambda backend: _is_backend_visible(ctx, backend),
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        merged_backends = await merge_runner_versions_to_db(
            session,
            with_deprecated=include_deprecated,
            ctx=ctx,
        )

        # Get worker GPU information for framework sorting
        inventory = await _load_worker_gpu_inventory(
            session, {"deleted_at": None}, (), ("all",)
        )
        if inventory is not None:
            framework_list = set(inventory.raw_gpu_types)
        else:
            workers = await Worker.all(session)
            framework_list = set()
            for worker in workers:
                if worker.status and worker.status.gpu_devices:
                    for gpu in worker.status.gpu_devices:
                        framework_list.add(gpu.type)

    # Single-pass filtering and transformation pipeline:
    # 1. Framework sorting (data transformation)
    # 2. Search filter (early rejection)
    # 3. Community filter (early rejection)
    # 4. Backend source filter (early rejection)
    # 5. Framework index map generation (final transformation)
    filter_backends = []
    for backend in merged_backends:
        # 1. Sort frameworks by support status (must be first as it modifies data structure)
        sorted_version_configs = {}
        for version, config in backend.built_in_version_configs.items():
            if config.built_in_frameworks:
                supported = [
                    framework
                    for framework in config.built_in_frameworks
                    if framework in framework_list
                ]
                unsupported = [
                    framework
                    for framework in config.built_in_frameworks
                    if framework not in framework_list
                ]
                config.built_in_frameworks = supported + unsupported

            sorted_version_configs[version] = config

        backend.built_in_version_configs = sorted_version_configs

        # 2. Apply search filter (early rejection to reduce subsequent processing)
        if search:
            lower_search = search.lower()
            if not (
                lower_search in backend.backend_name.lower()
                or (backend.description and lower_search in backend.description.lower())
            ):
                continue  # Skip backends that don't match search criteria

        # 3. Apply community filter (early rejection)
        if community is True:
            # Using in community_backends catalog
            if backend.backend_source != BackendSourceEnum.COMMUNITY:
                continue
            # Clear custom versions for community backends
            if backend.version_configs:
                backend.version_configs.root = {}
        else:
            # Using in common inference_backends view
            if (
                backend.backend_source == BackendSourceEnum.COMMUNITY
                and not backend.enabled
            ):
                continue

        # 4. Apply backend_source filter (early rejection)
        if backend_source:
            try:
                source_enum = BackendSourceEnum(backend_source)
                if backend.backend_source != source_enum:
                    continue
            except ValueError:
                # Invalid backend_source value, log warning but don't filter
                logger.warning(f"Invalid backend_source value: {backend_source}")

        # 5. Generate framework_index_map (must be last as it depends on processed data)
        version_config_dicts = []
        if backend.built_in_version_configs:
            version_config_dicts.append(backend.built_in_version_configs)
        if backend.version_configs and backend.version_configs.root:
            version_config_dicts.append(backend.version_configs.root)

        backend.framework_index_map = _generate_framework_index_map(
            version_config_dicts
        )

        # Backend passed all filters, add to result list
        filter_backends.append(backend)

    # Apply pagination to merged results
    total = len(filter_backends)
    paginated_backends = filter_backends
    total_page = int(total > 0)
    # perPage < 1 means no pagination, as in paginated_by_query.
    if params.perPage > 0:
        start_idx = (params.page - 1) * params.perPage
        end_idx = start_idx + params.perPage
        paginated_backends = filter_backends[start_idx:end_idx]
        total_page = max((total + params.perPage - 1) // params.perPage, 1)

    pagination = Pagination(
        page=params.page,
        perPage=params.perPage,
        total=total,
        totalPage=total_page,
    )

    # Create the response with the same structure as the original
    return InferenceBackendsPublic(
        items=paginated_backends,
        pagination=pagination,
    )


@router.get("/all", response_model=List[InferenceBackend])
async def get_all_inference_backends(
    session: SessionDep,
    ctx: TenantContextDep,
):
    backends = await merge_runner_versions_to_db(session, ctx=ctx)
    ret = []
    for backend in backends:
        if backend.backend_source == BackendSourceEnum.CUSTOM:
            ret.append(backend)
            continue
        for built_in_version, config in backend.built_in_version_configs.items():
            # if version in same, db version first
            if built_in_version not in backend.version_configs.root:
                backend.version_configs.root[built_in_version] = config

        ret.append(backend)

    return ret


def _assert_backend_visible(ctx, backend):
    """Hide rows outside the caller's Global-plus-Org read scope."""
    if not _is_backend_visible(ctx, backend):
        raise NotFoundException(message="Inference backend not found")


@router.get("/{id}", response_model=InferenceBackend)
async def get_inference_backend(session: SessionDep, ctx: TenantContextDep, id: int):
    """
    Get a specific inference backend by ID.
    """
    backend = await InferenceBackend.one_by_id(session, id)
    if not backend:
        raise NotFoundException(message=f"Inference backend {id} not found")
    _assert_backend_visible(ctx, backend)
    return backend


@router.get("/backend_name/{backend_name}", response_model=InferenceBackend)
async def get_inference_backend_by_name(
    session: SessionDep, ctx: TenantContextDep, backend_name: str
):
    """
    Get a specific inference backend by backend name. Resolves to the
    caller's Org row if one exists, else falls back to the Platform row.
    """
    _, owner_id = _backend_read_scope(ctx)
    if owner_id is not None:
        org_row = await InferenceBackend.one_by_fields(
            session,
            {
                "backend_name": backend_name,
                "owner_principal_id": owner_id,
            },
        )
        if org_row is not None:
            return org_row
    backend = await InferenceBackend.one_by_fields(
        session,
        {"backend_name": backend_name, "owner_principal_id": None},
    )
    if not backend:
        raise BadRequestException(message=f"Inference backend {backend_name} not found")
    return backend


def _reject_reserved_backend_name(
    backend_name: str, owner_principal_id: Optional[int]
) -> None:
    # Orgs may extend built-in engines. Router names are reserved in every scope.
    lookup_name = backend_name.strip()
    if is_built_in_pd_router(lookup_name) or (
        owner_principal_id is None and is_built_in_backend(lookup_name)
    ):
        raise BadRequestException(
            message=(
                f"Backend name {backend_name} duplicates with built-in backends "
                "(case-insensitive). Please use another name."
            ),
        )


@router.post("", response_model=InferenceBackend)
async def create_inference_backend(
    session: SessionDep,
    ctx: TenantContextDep,
    backend_in: InferenceBackendCreate,
):
    """
    Create a new inference backend.

    Hybrid scope:
    - Platform admin: owner_principal_id NULL (Platform) or any Org id.
    - Org owner / manager: owner_principal_id locked to their current Org.
      Same backend_name as a Platform built-in IS allowed for an Org row
      (extension/override) — the case-insensitive duplicate check only
      bites when creating a Platform row that conflicts with a built-in.
    """
    target_org_id = getattr(backend_in, "owner_principal_id", None)
    validate_owner_principal(
        target_org_id,
        ctx,
        resource_label="inference backend",
    )

    _reject_reserved_backend_name(backend_in.backend_name, target_org_id)
    await _ensure_owner_exists(session, ctx, target_org_id)

    backend_in.backend_source = BackendSourceEnum.CUSTOM
    backend_in.enabled = True
    # Composite unique on (backend_name, owner_principal_id) — uniqueness check
    # is scoped to the same tenant.
    existing = await InferenceBackend.one_by_fields(
        session,
        {
            "backend_name": backend_in.backend_name,
            "owner_principal_id": target_org_id,
        },
    )
    if existing:
        raise AlreadyExistsException(
            message=f"Inference backend with name '{backend_in.backend_name}' already exists.",
        )

    # Validate version names for custom backends before creating
    validate_custom_suffix(backend_in.backend_name, None)

    _reject_manual_built_in_frameworks(backend_in.version_configs)

    try:
        backend = InferenceBackend(
            backend_name=backend_in.backend_name,
            backend_family=backend_in.backend_family,
            version_configs=backend_in.version_configs,
            default_version=backend_in.default_version,
            default_backend_param=backend_in.default_backend_param,
            default_run_command=backend_in.default_run_command,
            default_entrypoint=backend_in.default_entrypoint,
            health_check_path=backend_in.health_check_path,
            description=backend_in.description,
            default_env=backend_in.default_env,
            enabled=backend_in.enabled,
            backend_source=backend_in.backend_source,
            parameter_format=backend_in.parameter_format,
            common_parameters=backend_in.common_parameters,
            owner_principal_id=target_org_id,
        )
        backend = await InferenceBackend.create(session, backend)
    except Exception as e:
        _log_route_failure("create inference backend", e)
        raise InternalServerErrorException(message="Failed to create inference backend")

    return backend


async def _redirect_global_edit_to_org_row(
    session,
    ctx,
    backend: InferenceBackend,
    backend_in: InferenceBackendUpdate,
) -> Tuple[Optional[InferenceBackend], bool]:
    """If the caller is in an Org context and the target is a Global
    row, route the write to that Org's row. Applies to admin acting-as
    too — when admin has switched to Default Org, "enable community
    backend" should land in Default's scope, not modify Platform.

    Returns:
    - the existing Org row if found (caller continues the update on it), OR
    - the freshly seeded Org row, flushed but not committed, with a second
      return value of ``True``. The caller validates the payload against it
      and commits it together with the update, so a rejected request leaves
      no Org row behind.
    Returns ``(None, False)`` when no redirect is needed (target already
    belongs to the caller's Org, or caller is in "All" mode).
    """
    if (
        cluster_scoped_system(ctx)
        or backend.owner_principal_id is not None
        or ctx.current_principal_id is None
        or backend_in.backend_name != backend.backend_name
    ):
        return None, False

    org_row = await InferenceBackend.one_by_fields(
        session,
        {
            "backend_name": backend.backend_name,
            "owner_principal_id": ctx.current_principal_id,
        },
    )
    if org_row is not None:
        return org_row, False

    # No Org row yet — seed one from the Platform row. The Org row
    # inherits is_built_in / backend_source from the Platform row it
    # extends: an Org-scoped vLLM is still vLLM (a BUILT_IN backend),
    # not a freshly invented custom backend. That keeps suffix-validation
    # and other built-in-aware code paths firing identically.
    #
    # version_configs is a deep copy of every Platform version, user-added
    # ones included. The Platform row can carry '-custom' versions a platform
    # admin added in "All" mode, and nothing re-inherits them once the Org
    # row exists, so dropping them here would silently remove those versions
    # for the Org. The payload is layered over this seed by the update that
    # follows, keeping the collision rule in one place.
    seed_version_configs = VersionConfigDict(
        root={
            version: config.model_copy(deep=True)
            for version, config in (
                backend.version_configs.root if backend.version_configs else {}
            ).items()
        }
    )
    new_row = InferenceBackend(
        backend_name=backend_in.backend_name,
        backend_family=backend_in.backend_family,
        version_configs=seed_version_configs,
        default_version=backend_in.default_version,
        default_backend_param=backend_in.default_backend_param,
        default_run_command=backend_in.default_run_command,
        default_entrypoint=backend_in.default_entrypoint,
        health_check_path=backend_in.health_check_path,
        description=backend_in.description,
        default_env=backend_in.default_env,
        enabled=True,
        is_built_in=backend.is_built_in,
        backend_source=backend.backend_source,
        parameter_format=backend_in.parameter_format,
        common_parameters=backend_in.common_parameters,
        icon=backend.icon,
        owner_principal_id=ctx.current_principal_id,
    )
    assert_org_owned_writable(ctx, new_row, resource_label="inference backend")
    # Flush without committing. The caller validates the payload against this
    # row and then commits it together with the update, so a request that
    # fails validation rolls the seed back instead of leaving a half-created
    # Org row behind.
    return await _seed_org_row(session, new_row), True


async def _seed_org_row(session, new_row: InferenceBackend) -> InferenceBackend:
    """Insert the seeded Org row, resolving the concurrent-first-edit race.

    The insert is flushed uncommitted, so two concurrent first edits from the
    same Org both miss the lookup above and both insert. The loser blocks on
    the ``(backend_name, owner_principal_id)`` unique index until the winner
    commits, then fails here with ``IntegrityError``. Re-read the winner's row
    and continue on it rather than surfacing a 500.

    Not every ``IntegrityError`` is that race — a NOT NULL or FK violation on
    the seed lands here too, and the winner lookup is what tells them apart.
    The original error is kept and chained, so a real constraint bug is not
    reported as a transient conflict.
    """
    lookup = {
        "backend_name": new_row.backend_name,
        "owner_principal_id": new_row.owner_principal_id,
    }
    last_error: Optional[Exception] = None
    for _ in range(2):
        try:
            return await InferenceBackend.create(session, new_row, auto_commit=False)
        except StatementError as e:
            # The bound parameters can hold environment values.
            e.hide_parameters = True
            if not isinstance(e, IntegrityError):
                raise
            last_error = e
            # The rollback expires every instance in the session, so the
            # winner is re-read fresh instead of reusing expired state.
            await session.rollback()
            winner = await InferenceBackend.one_by_fields(session, lookup)
            if winner is not None:
                return winner
            # The competing writer rolled back too. The seed object went back
            # to transient with the rollback, so the retry re-inserts it.
    logger.warning(
        "Failed to seed inference backend '%s' for org %s",
        new_row.backend_name,
        new_row.owner_principal_id,
        exc_info=last_error,
    )
    raise InternalServerErrorException(
        message=(
            f"Failed to create inference backend '{new_row.backend_name}' "
            "for this org"
        )
    ) from last_error


def _layer_payload_over_inherited(
    inherited: InferenceBackend,
    new_version_configs: Optional[VersionConfigDict],
) -> VersionConfigDict:
    """Assemble the versions for the first write on a freshly seeded Org row.

    The seed copies the Platform row wholesale, so nothing pre-exists on the
    Org row to remove: the payload adds or overrides versions, it does not
    replace them. Dropping the inherited entries the payload does not echo
    would undo the inheritance this row exists for, so every inherited entry
    stands and the payload takes every key it names.
    """
    final = {
        version: config.model_copy(deep=True)
        for version, config in (
            inherited.version_configs.root if inherited.version_configs else {}
        ).items()
    }
    if new_version_configs and new_version_configs.root:
        final.update(new_version_configs.root)
    return VersionConfigDict(root=final)


@router.put("/{id}", response_model=InferenceBackend)
async def update_inference_backend(  # noqa: C901
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    backend_in: InferenceBackendUpdate,
):
    """
    Update an existing inference backend.
    """
    backend = await InferenceBackend.one_by_id(session, id)
    if not backend:
        raise NotFoundException(message=f"Inference backend {id} not found")

    redirected, fresh_seeded = await _redirect_global_edit_to_org_row(
        session, ctx, backend, backend_in
    )
    if redirected is not None:
        # Continue the update flow against the Org row instead of the
        # Global row the caller targeted.
        backend = redirected

    assert_org_owned_writable(ctx, backend, resource_label="inference backend")

    # Check if updating to a name that already exists (excluding current backend)
    if backend_in.backend_name != backend.backend_name:
        raise BadRequestException(
            message="The name of inference-backend can not be modified",
        )

    # Validate that built-in backends cannot have default_version set
    if is_built_in_backend(backend.backend_name) and backend_in.default_version:
        raise BadRequestException(
            message=f"Built-in backend '{backend.backend_name}' cannot have default_version set. Default version is managed automatically.",
        )

    versions = None
    if "version_configs" in backend_in.model_fields_set:
        versions = backend_in.version_configs
    versions = await _prepare_backend_version_update(
        session, backend, versions, check_removals=not fresh_seeded
    )
    if versions is not None and fresh_seeded:
        # First write on the freshly seeded Org row: the seed copied the
        # Platform versions wholesale, so nothing pre-exists here to remove.
        # A replacement merge would drop the inherited entries the payload
        # does not echo and undo the seed, so layer the payload over the
        # inherited set instead.
        versions = _layer_payload_over_inherited(backend, versions)

    try:
        # Use a dict for changes to prevent version_config serialization errors and None field overrides issues.
        update_data = {
            "backend_name": backend_in.backend_name,
            "default_version": backend_in.default_version,
            "default_backend_param": backend_in.default_backend_param,
            "default_run_command": backend_in.default_run_command,
            "default_entrypoint": backend_in.default_entrypoint,
            "health_check_path": backend_in.health_check_path,
            "description": backend_in.description,
            "default_env": backend_in.default_env,
            # The stored row owns its source: a BUILT_IN row must not be
            # demoted to None/CUSTOM by the payload. A source that adopts a
            # row writes the new value itself.
            "backend_source": backend.backend_source,
            "parameter_format": backend_in.parameter_format,
            "common_parameters": backend_in.common_parameters,
        }
        if "backend_family" in backend_in.model_fields_set:
            update_data["backend_family"] = backend_in.backend_family
        if versions is not None:
            update_data["version_configs"] = versions
        if backend.backend_source == BackendSourceEnum.COMMUNITY:
            if backend_in.enabled is not None:
                update_data["enabled"] = backend_in.enabled

        await backend.update(session, update_data)
    except Exception as e:
        _log_route_failure("update inference backend", e)
        raise InternalServerErrorException(message="Failed to update inference backend")

    return backend


@router.delete("/{id}")
async def delete_inference_backend(session: SessionDep, ctx: TenantContextDep, id: int):
    """
    Delete an inference backend.
    """
    backend = await InferenceBackend.one_by_id(session, id)
    if not backend:
        raise NotFoundException(message=f"Inference backend {id} not found")
    assert_org_owned_writable(ctx, backend, resource_label="inference backend")

    # Protect Platform-curated rows (built-in / community at the global
    # scope). Org-scoped rows are always deletable by their owner — even
    # when they're a vLLM extension carrying source=BUILT_IN — because
    # they're the Org's own data, not platform-curated.
    if (
        backend.owner_principal_id is None
        and backend.backend_source != BackendSourceEnum.CUSTOM
        and backend.backend_source is not None
    ):
        raise BadRequestException(message="Cannot delete built-in or community backend")

    # Check if the backend is being used by any models
    is_in_use, model_names = await check_backend_in_use(
        session,
        backend.backend_name,
        owner_principal_id=backend.owner_principal_id,
    )
    if is_in_use:
        raise BadRequestException(
            message=f"Cannot delete backend '{backend.backend_name}' because it is currently being used by the following models: {', '.join(model_names)}",
        )

    try:
        await backend.delete(session)
    except Exception as e:
        _log_route_failure("delete inference backend", e)
        raise InternalServerErrorException(message="Failed to delete inference backend")


@router.post("/from-yaml", response_model=InferenceBackend)
async def create_inference_backend_from_yaml(  # noqa: C901
    session: SessionDep, ctx: TenantContextDep, payload: dict = Body(...)
):
    """
    Create an inference backend from YAML configuration.

    Expected YAML format:
    ```yaml
    backend_name: "my-backend-custom"
    backend_family: "vLLM"
    version_configs:
      "v1.0.0":
        image_name: "my-backend:v1.0.0"
        run_command: "python server.py --port {{port}} --model {{model_path}}"
      "v1.1.0":
        image_name: "my-backend:v1.1.0"
        run_command: "python server.py --port {{port}} --model {{model_path}}"
    default_version: "v1.1.0"
    default_backend_param: ["--max-tokens", "2048"]
    default_run_command: "python server.py"
    description: "My custom inference backend"
    health_check_path: "/health"
    allowed_proxy_uris: ["/v1/chat/completions", "/v1/completions"]
    ```
    """
    try:
        # Extract and parse YAML mapping
        req_yaml_data = _load_yaml_mapping(payload)

        # Validate required fields
        if not req_yaml_data.get("backend_name"):
            raise BadRequestException(message="backend_name is required in YAML")
        if not isinstance(req_yaml_data["backend_name"], str):
            raise BadRequestException(message="backend_name must be a string")

        target_org_id = _yaml_owner_principal_id(req_yaml_data)
        validate_owner_principal(
            target_org_id,
            ctx,
            resource_label="inference backend",
        )

        _reject_reserved_backend_name(req_yaml_data["backend_name"], target_org_id)
        await _ensure_owner_exists(session, ctx, target_org_id)
        req_yaml_data["backend_source"] = BackendSourceEnum.CUSTOM
        req_yaml_data["enabled"] = True

        # Composite uniqueness — same backend_name allowed across tenants.
        existing = await InferenceBackend.one_by_fields(
            session,
            {
                "backend_name": req_yaml_data["backend_name"],
                "owner_principal_id": target_org_id,
            },
        )
        if existing:
            raise AlreadyExistsException(
                message=f"Inference backend with name '{req_yaml_data['backend_name']}' already exists.",
            )

        allowed_keys = [
            "backend_name",
            "backend_family",
            "version_configs",
            "default_version",
            "default_backend_param",
            "default_run_command",
            "default_entrypoint",
            "health_check_path",
            "description",
            "default_env",
            "enabled",
            "backend_source",
            "parameter_format",
            "common_parameters",
        ]
        yaml_data = {k: req_yaml_data[k] for k in allowed_keys if k in req_yaml_data}

        if 'version_configs' in yaml_data:
            yaml_data['version_configs'] = _process_version_configs(
                yaml_data['version_configs']
            )
            _reject_manual_built_in_frameworks(yaml_data['version_configs'])

        # Validate version names for custom backends
        validate_custom_suffix(yaml_data['backend_name'], None)

        # Validate YAML data using Pydantic model to ensure field types are correct
        backend = InferenceBackend.model_validate(
            yaml_data, update={"owner_principal_id": target_org_id}
        )

        # Create the backend
        backend = await InferenceBackend.create(session, backend)

        return backend

    except ValidationError as e:
        raise BadRequestException(message=_format_yaml_validation_error(e))
    except HTTPException:
        raise
    except Exception as e:
        _log_route_failure("create inference backend from YAML", e)
        raise InternalServerErrorException(
            message="Failed to create inference backend from YAML"
        )


@router.put("/{id}/from-yaml", response_model=InferenceBackend)
async def update_inference_backend_from_yaml(  # noqa: C901
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    payload: dict = Body(...),
):
    """
    Update an existing inference backend from YAML configuration.

    Expected JSON format:
    ```json
    {
      "content": "backend_name: \"my-custom-backend\"\nversion_configs:\n  \"v1.0.0\":\n    image_name: \"my-backend:v1.0.0\"\n    run_command: \"python server.py --port {{port}} --model {{model_path}}\"\n  \"v1.1.0\":\n    image_name: \"my-backend:v1.1.0\"\n    run_command: \"python server.py --port {{port}} --model {{model_path}}\"\ndefault_version: \"v1.1.0\"\ndefault_backend_param: [\"--max-tokens\", \"2048\"]\ndefault_run_command: \"python server.py\"\ndescription: \"My custom inference backend\"\nhealth_check_path: \"/health\"\nallowed_proxy_uris: [\"/v1/chat/completions\", \"/v1/completions\"]"
    }
    """
    backend = await InferenceBackend.one_by_id(session, id)
    if not backend:
        raise NotFoundException(message=f"Inference backend {id} not found")
    assert_org_owned_writable(ctx, backend, resource_label="inference backend")

    try:
        # Extract and parse YAML mapping
        req_yaml_data = _load_yaml_mapping(payload)

        # Validate required fields
        if not req_yaml_data.get("backend_name"):
            raise BadRequestException(message="backend_name is required in YAML")

        # Check if updating to a name that already exists (excluding current backend)
        if req_yaml_data["backend_name"] != backend.backend_name:
            raise BadRequestException(
                message="The name of inference-backend can not be modified",
            )
        # The owner cannot be changed here, but a malformed one is still an error.
        _yaml_owner_principal_id(req_yaml_data)

        allowed_keys = [
            "backend_name",
            "backend_family",
            "version_configs",
            "default_backend_param",
            "default_run_command",
            "default_entrypoint",
            "health_check_path",
            "description",
            "default_env",
            "enabled",
            "backend_source",
            "parameter_format",
            "common_parameters",
        ]
        if not is_built_in_backend(backend.backend_name):
            allowed_keys.append("default_version")

        yaml_data = {k: req_yaml_data[k] for k in allowed_keys if k in req_yaml_data}

        versions = (
            _process_version_configs(yaml_data['version_configs'])
            if 'version_configs' in yaml_data
            else None
        )
        versions = await _prepare_backend_version_update(session, backend, versions)
        if versions is not None:
            yaml_data['version_configs'] = versions
            # Replacing a custom version list also replaces its default selection.
            # A metadata-only edit leaves both intact.
            if "default_version" in allowed_keys and backend.backend_source in (
                BackendSourceEnum.CUSTOM,
                None,
            ):
                yaml_data.setdefault("default_version", None)
        # Same ownership rule as the JSON route: the stored row keeps its
        # source, so /from-yaml cannot demote a BUILT_IN row either.
        if 'backend_source' in yaml_data:
            yaml_data['backend_source'] = backend.backend_source

        # Validate YAML data using Pydantic model to ensure field types are correct
        backend_in = InferenceBackendUpdate.model_validate(yaml_data)

        await backend.update(
            session, {key: getattr(backend_in, key) for key in yaml_data}
        )

        return backend

    except ValidationError as e:
        raise BadRequestException(message=_format_yaml_validation_error(e))
    except HTTPException:
        raise
    except Exception as e:
        _log_route_failure("update inference backend from YAML", e)
        raise InternalServerErrorException(
            message="Failed to update inference backend from YAML"
        )


def _format_yaml_validation_error(
    exc: ValidationError, *, prefix: Tuple[str, ...] = ()
) -> str:
    """Format validation errors with locations and reasons, omitting input values."""
    errors = exc.errors()
    context = errors[0].get("ctx") if len(errors) == 1 else None
    cause = context.get("error") if context else None
    if isinstance(cause, ClientFacingValidationError):
        return str(cause)
    lines = [f"Invalid YAML data ({len(errors)} validation errors):"]
    for err in errors:
        loc = prefix + tuple(err["loc"])
        lines.append(f"  {loc}: {err['msg']}")
    return "\n".join(lines)


def _load_yaml_mapping(payload: dict) -> dict:
    """Extract and parse a YAML mapping from the payload's 'content' field."""
    if (
        "content" not in payload
        or payload["content"] is None
        or payload["content"] == ""
    ):
        raise BadRequestException(message="Missing 'content' field in request body")
    yaml_content = payload["content"]
    if not isinstance(yaml_content, str):
        raise BadRequestException(message="'content' field must be a string")
    try:
        parsed = yaml.safe_load(yaml_content)
    except Exception as e:
        raise BadRequestException(
            message=f"Invalid YAML format: {describe_yaml_error(e)}"
        )
    if not isinstance(parsed, dict):
        raise BadRequestException(message="YAML content must be a mapping")
    return parsed


def _yaml_owner_principal_id(yaml_data: dict) -> Optional[int]:
    """Return the owner from the YAML mapping, which must be an integer or null."""
    owner_id = yaml_data.get("owner_principal_id")
    # bool is a subclass of int, and ``true`` would select principal 1.
    if owner_id is not None and (
        isinstance(owner_id, bool) or not isinstance(owner_id, int)
    ):
        raise BadRequestException(
            message="owner_principal_id must be an integer or null"
        )
    return owner_id


async def _ensure_owner_exists(
    session: AsyncSession, ctx: TenantContext, owner_principal_id: Optional[int]
) -> None:
    """Reject an owner that is not a live principal.

    Only a platform admin can name any owner. ``validate_owner_principal`` holds
    everyone else to their current one.
    """
    if owner_principal_id is None or not ctx.is_platform_admin:
        return
    owner = None
    if MIN_DATABASE_ID <= owner_principal_id <= MAX_DATABASE_ID:
        owner = await Principal.one_by_id(session, owner_principal_id)
    if owner is None or owner.deleted_at is not None:
        raise InvalidException(message=f"Principal {owner_principal_id} not found")


def _log_route_failure(action: str, exc: Exception) -> None:
    """Log an unexpected failure without the bound SQL parameters, which can hold
    environment values."""
    if isinstance(exc, StatementError):
        exc.hide_parameters = True
    logger.exception(f"Failed to {action}")


def _process_version_configs(
    version_configs_data: Optional[dict],
) -> VersionConfigDict:
    if version_configs_data is None:
        return VersionConfigDict()
    try:
        return VersionConfigDict.model_validate(version_configs_data)
    except ValidationError as e:
        raise BadRequestException(
            message=_format_yaml_validation_error(e, prefix=("version_configs",))
        )


def _reject_manual_built_in_frameworks(
    versions: VersionConfigDict,
    catalog_versions: Optional[Dict[str, VersionConfig]] = None,
) -> None:
    for version, config in versions.root.items():
        if config.built_in_frameworks is not None and version not in (
            catalog_versions or {}
        ):
            raise BadRequestException(
                message=(
                    f"version_configs.{version}.built_in_frameworks is managed by the catalog. "
                    f"Use version_configs.{version}.custom_framework for a custom version."
                )
            )


async def _built_in_catalog_versions(
    session: AsyncSession,
    backend_name: str,
) -> Dict[str, VersionConfig]:
    """The catalog versions a built-in engine row publishes.

    The authoritative list for deciding whether a submitted
    ``built_in_frameworks`` marker is genuine: the marker itself is
    client-supplied and a row stores only the user's versions, so neither can
    answer "is this a catalog version".
    """
    overrides = await RunnerOverrideEntry.all(session)
    _, catalog, _ = get_runner_versions_and_configs(backend_name, overrides)
    return catalog.root


async def _prepare_backend_version_update(
    session: AsyncSession,
    backend: InferenceBackend,
    versions: Optional[VersionConfigDict],
    check_removals: bool = True,
) -> Optional[VersionConfigDict]:
    """Validate and normalize a submitted version set for ``backend``.

    ``check_removals`` is off for the first write on a freshly seeded Org row:
    that write layers the payload over the inherited versions, so it cannot
    remove anything, and checking would reject a payload that merely omits an
    inherited version a model already pins.
    """
    if versions is not None and check_removals:
        await _validate_version_removal(session, backend, versions)

    if backend.backend_source == BackendSourceEnum.CUSTOM or (
        backend.backend_source is None and not backend.is_built_in
    ):
        if backend.source_name is None:
            validate_custom_suffix(backend.backend_name, None)
        if versions is not None:
            _reject_manual_built_in_frameworks(versions)
    if versions is None:
        return None

    if backend.backend_source == BackendSourceEnum.COMMUNITY:
        catalog_versions = _community_framework_versions(backend)
        custom_versions = VersionConfigDict(
            root={
                version: config
                for version, config in versions.root.items()
                if version not in catalog_versions
            }
        )
        validate_custom_suffix(None, custom_versions)
        return _merge_community_versions(backend, versions)

    if backend.backend_source != BackendSourceEnum.CUSTOM and (
        backend.backend_source is not None or backend.is_built_in
    ):
        # A catalog version is source-owned even when the payload carries no
        # marker: ``_clear_built_in_frameworks`` strips the marker on the way
        # in, so the stored row and the next GET come back without it. Read the
        # catalog whenever a marker claims ownership or a name needs the suffix
        # rule, and treat the catalog's own keys as exempt.
        if any(
            config.built_in_frameworks is not None
            or not (isinstance(version, str) and version.endswith("-custom"))
            for version, config in versions.root.items()
        ):
            catalog_versions = await _built_in_catalog_versions(
                session, backend.backend_name
            )
            # The submitted marker is client-supplied: reject it unless the
            # catalog really publishes that version, so it cannot be used to
            # dodge the suffix rule below.
            _reject_manual_built_in_frameworks(versions, catalog_versions)
            custom_versions = VersionConfigDict(
                root={
                    version: config
                    for version, config in versions.root.items()
                    if version not in catalog_versions
                }
            )
            validate_custom_suffix(None, custom_versions)
        _clear_built_in_frameworks(versions)
    return versions


async def _validate_version_removal(
    session,
    backend: InferenceBackend,
    new_version_configs: Optional[VersionConfigDict],
):
    """
    Check if any versions are being removed and validate they're not in use.
    """
    # Get current versions (empty dict if none)
    current_versions = {}
    if backend.version_configs and backend.version_configs.root:
        current_versions = {
            v: config
            for v, config in backend.version_configs.root.items()
            if config.built_in_frameworks is None
        }

    # Get new versions (empty dict if none)
    new_versions = {}
    if new_version_configs and new_version_configs.root:
        new_versions = new_version_configs.root

    # Find removed versions
    removed_versions = set(current_versions.keys()) - set(new_versions.keys())

    # Check if removed versions are in use
    for version in removed_versions:
        is_in_use, model_names = await check_backend_in_use(
            session,
            backend.backend_name,
            version,
            owner_principal_id=backend.owner_principal_id,
        )
        if is_in_use:
            raise BadRequestException(
                message=f"Cannot remove version name '{version}' of backend '{backend.backend_name}' because it is currently being used by the following models: {', '.join(model_names)}",
            )


def _clear_built_in_frameworks(version_configs: Optional[VersionConfigDict]):
    """
    Clear built_in_frameworks for all versions in version_configs.
    """
    if not version_configs or not version_configs.root:
        return

    for version_config in version_configs.root.values():
        version_config.built_in_frameworks = None


def _community_framework_versions(
    backend: InferenceBackend,
) -> Dict[str, VersionConfig]:
    return {
        key: version
        for key, version in (
            backend.version_configs.root if backend.version_configs else {}
        ).items()
        if version.built_in_frameworks is not None
    }


def _merge_community_versions(
    backend: InferenceBackend,
    submitted: Optional[VersionConfigDict],
) -> VersionConfigDict:
    """Keep the catalog's framework identity and the submitted editable settings."""
    versions = _community_framework_versions(backend)
    if submitted is None:
        return VersionConfigDict(root=versions)
    _reject_manual_built_in_frameworks(submitted, versions)
    for key, config in submitted.root.items():
        catalog_version = versions.get(key)
        if catalog_version is not None:
            config = config.model_copy(
                update={"built_in_frameworks": catalog_version.built_in_frameworks}
            )
        versions[key] = config
    return VersionConfigDict(root=versions)


def validate_custom_suffix(
    backend_name: Optional[str],
    version_configs: Optional[VersionConfigDict],
):
    """
    Validate custom suffix for backend names and version names.

    Rules:
    - Backend name: Must end with '-custom' if provided
    - Version name: Must end with '-custom' ONLY if it's a user-defined version
      (i.e., built_in_frameworks is None and custom_framework has value)
    """
    # Validate backend name
    if backend_name and not backend_name.endswith("-custom"):
        raise BadRequestException(
            message=f"Custom backend name '{backend_name}' must end with '-custom'",
        )

    # Validate version names
    if version_configs and version_configs.root:
        for version, config in version_configs.root.items():
            # Skip predefined versions. ``is not None``, not truthiness: a
            # catalog version that declares no framework normalizes to ``[]``,
            # which is still source-owned (see
            # ``_migrate_community_built_in_versions`` and the downgrade path
            # in ``reconcile_backend``).
            if config.built_in_frameworks is not None:
                continue

            # User-defined versions must have -custom suffix
            if not isinstance(version, str) or not version.endswith("-custom"):
                raise BadRequestException(
                    message=f"Custom backend version '{version}' must end with '-custom'",
                )
