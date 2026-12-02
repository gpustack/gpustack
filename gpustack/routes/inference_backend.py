import logging
import math
from typing import Any, List, Set, Tuple, Optional, Dict

import yaml
from fastapi import APIRouter, Body
from gpustack_runner.runner import ServiceVersionedRunner
from pydantic import ValidationError
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.responses import StreamingResponse

from gpustack.api.streaming import tenant_streaming
from gpustack.api.exceptions import (
    AlreadyExistsException,
    ForbiddenException,
    InternalServerErrorException,
    NotFoundException,
    BadRequestException,
)
from gpustack.api.tenant import (
    TenantContext,
    assert_org_owned_writable,
    bypass_tenant_filter,
    cluster_scoped_system,
    validate_owner_principal,
)
from gpustack.schemas import Worker
from gpustack.schemas.common import Pagination
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.inference_backend import (
    InferenceBackend,
    InferenceBackendCreate,
    InferenceBackendListItem,
    InferenceBackendResponse,
    InferenceBackendUpdate,
    InferenceBackendsPublic,
    SGLANG_ROUTER_FAMILY,
    SGLANG_ROUTER_PROGRAMS,
    SGLangRouterProgram,
    VersionConfig,
    VersionConfigDict,
    built_in_backend_names_by_service,
    deployed_backend_versions,
    InferenceBackendPublic,
    VersionListItem,
    is_built_in_backend,
    is_built_in_pd_router,
    is_built_in_kv_conductor,
)
from gpustack.schemas.models import BackendEnum, Model, BackendSourceEnum, find_role
from gpustack.schemas.runner_source import (
    CUSTOM_RUNNER_SOURCE_NAME,
    InferenceRunnerSource,
    RunnerOverrideEntry,
    RunnerOverrideEntriesPublic,
    proposed_runner_versions,
    runner_versions,
    merged_runners,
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
from gpustack.server.db import async_session
from gpustack.server.deps import ListParamsDep, SessionDep, TenantContextDep
from gpustack.server.pd_role_resolution import built_in_router_version_configs
from gpustack.schemas.source import SourceContent, SourceTypeEnum
from gpustack.server.sources.routes import SourceConfigSpec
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
    session: SessionDep, backend_name: str, backend_version: Optional[str] = None
) -> Tuple[bool, List[str]]:
    """
    Check if a backend or specific backend version is being used by any models.

    Args:
        session: Database session
        backend_name: The name of the backend to check
        backend_version: Optional specific version to check. If None, checks all versions.

    Returns:
        A tuple containing:
        - Boolean indicating if the backend/version is in use
        - List of model names that are using the backend/version
    """
    try:
        # Query models that use the specified backend
        if backend_version:
            # Check for specific backend and version combination
            models = await Model.all_by_fields(
                session, {"backend": backend_name, "backend_version": backend_version}
            )
        else:
            # Check for any models using this backend (any version)
            models = await Model.all_by_field(session, "backend", backend_name)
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

    current = named(runner_versions(await RunnerOverrideEntry.all(session)))
    await _reject_versions_in_use(
        session, current - named(proposed_runner_versions(proposed))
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


def merge_list_runners(  # noqa: C901
    backend_name: str, workers: List[Worker], overrides: List[RunnerOverrideEntry]
) -> Tuple[Dict[str, List[ServiceVersionedRunner]], VersionConfigDict, Optional[str]]:
    """
    Merge runner versions and configs from multiple workers.

    Extracts gpu.type and gpu.runtime_version from each worker's GPU devices
    and uses them as query conditions for merged_service_runners.

    Args:
        backend_name: The name of the backend service
        workers: List of workers to extract GPU information from
        overrides: Runner override rows to fill-gap merge with the packaged catalog

    Returns:
        A tuple containing:
        - Dict[str, List[ServiceVersionedRunner]]: Merged runner versions, grouped by version
        - VersionConfigDict: Merged version configurations
        - Optional[str]: Default version (from first query)
    """
    # Collect unique query conditions from all workers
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
    cluster_id: Optional[int] = None,
    group_router_families: bool = False,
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

    # Process all backends from database (includes both built-in and custom backends)
    try:
        if cluster_id and cluster_id > 0:
            workers = await Worker.all_by_field(session, "cluster_id", cluster_id)
        else:
            workers = await Worker.all(session)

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
        for backend in grouped.values():
            effective_version_configs = backend.version_configs
            # Get versions from version_config
            versions: List[VersionListItem] = []
            if effective_version_configs and effective_version_configs.root:
                versions = [
                    VersionListItem(
                        **version_config.model_dump(exclude={'env'}),
                        version=version,
                        env=backend.get_backend_env(version),
                    )
                    for version, version_config in effective_version_configs.root.items()
                ]

            if backend.is_built_in:
                # For built-in backends, add runner versions and use special show name
                if is_built_in_kv_conductor(backend.backend_name):
                    runner_versions = {}
                    version_configs = VersionConfigDict()
                    default_version = backend.default_version
                elif is_built_in_pd_router(backend.backend_name):
                    router_configs = _built_in_router_versions(
                        backend.backend_name,
                        overrides,
                        with_deprecated=False,
                        include_gateway_dependencies=group_router_families,
                    )
                    runner_versions = {}
                    version_configs = VersionConfigDict(root=router_configs)
                    default_version = next(iter(router_configs), None)
                else:
                    runner_versions, version_configs, default_version = (
                        merge_list_runners(backend.backend_name, workers, overrides)
                    )
                # Merge runner versions with existing versions
                for version, config in version_configs.root.items():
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

                # Use the runner-derived default if the row didn't set one;
                # local var so we don't mutate the ORM object.
                effective_default_version = backend.default_version or default_version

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
                if (
                    backend.backend_source == BackendSourceEnum.COMMUNITY
                    and not backend.enabled
                ):
                    continue
                # For custom backends, use backend_name as show_name
                backend_item = InferenceBackendListItem(
                    backend_name=backend.backend_name,
                    default_version=backend.default_version,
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

    if group_router_families:
        program_versions = {
            item.backend_name: item.versions or []
            for item in items
            if item.is_built_in and item.backend_name in SGLANG_ROUTER_PROGRAMS
        }
        if program_versions:
            items = [
                item
                for item in items
                if not (item.is_built_in and item.backend_name in program_versions)
            ]
            items.append(
                InferenceBackendListItem(
                    backend_name=SGLANG_ROUTER_FAMILY,
                    is_built_in=True,
                    enabled=True,
                    backend_source=BackendSourceEnum.BUILT_IN,
                    versions=[],
                    router_programs=_sglang_router_programs(program_versions),
                )
            )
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


def _built_in_router_versions(
    name: str,
    overrides: List[RunnerOverrideEntry],
    *,
    with_deprecated: bool,
    include_gateway_dependencies: bool = False,
) -> Dict[str, VersionConfig]:
    runners = (
        merged_runners(overrides, service='sglang', with_deprecated=with_deprecated)
        if name in SGLANG_ROUTER_PROGRAMS
        else []
    )
    return built_in_router_version_configs(
        name, runners, include_gateway_dependencies=include_gateway_dependencies
    )


def _sglang_router_programs(
    program_versions: Dict[str, List[VersionListItem]],
) -> List[SGLangRouterProgram]:
    return [
        SGLangRouterProgram(backend_name=name, versions=program_versions.get(name, []))
        for name in SGLANG_ROUTER_PROGRAMS
    ]


def _group_sglang_router_cards(
    backends: List[InferenceBackendPublic], *, platform_rows_only: bool
) -> List[InferenceBackendPublic]:
    programs, cards = {}, []
    for backend in backends:
        if (
            backend.is_built_in
            and backend.backend_name in SGLANG_ROUTER_PROGRAMS
            and (not platform_rows_only or backend.owner_principal_id is None)
        ):
            configs = {
                **(backend.built_in_version_configs or {}),
                **(backend.version_configs.root if backend.version_configs else {}),
            }
            programs[backend.backend_name] = [
                VersionListItem(version=version, **config.model_dump())
                for version, config in configs.items()
            ]
        else:
            cards.append(backend)
    if programs:
        cards.append(
            InferenceBackendPublic(
                id=None,
                created_at=None,
                updated_at=None,
                backend_name=SGLANG_ROUTER_FAMILY,
                is_built_in=True,
                enabled=True,
                backend_source=BackendSourceEnum.BUILT_IN,
                router_programs=_sglang_router_programs(programs),
            )
        )
    return cards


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
        if config.built_in_frameworks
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
        target.enabled = bool(org_row.enabled) or bool(platform_row.enabled)
        target.icon = platform_row.icon
        if platform_row.is_built_in and is_built_in_pd_router(target.backend_name):
            # A pre-upgrade Org may already have a community override for the
            # former sgl-router card. Its data remains scoped to that Org, but
            # the collapsed card now belongs to the built-in Router catalog.
            target.is_built_in = True
            target.backend_source = BackendSourceEnum.BUILT_IN
        by_name[backend.backend_name] = target
    return list(by_name.values())


async def merge_runner_versions_to_db(
    session: SessionDep,
    with_deprecated: bool = True,
    *,
    ctx=None,
    group_router_families: bool = False,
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
        if public.is_built_in and is_built_in_kv_conductor(public.backend_name):
            public.built_in_version_configs = {
                version: config
                for version, config in public.version_configs.root.items()
                if config.built_in_frameworks
            }
            public.version_configs = VersionConfigDict(
                root={
                    version: config
                    for version, config in public.version_configs.root.items()
                    if version not in public.built_in_version_configs
                }
            )
        elif public.is_built_in and is_built_in_pd_router(public.backend_name):
            public.built_in_version_configs = _built_in_router_versions(
                public.backend_name,
                overrides,
                with_deprecated=with_deprecated,
                include_gateway_dependencies=group_router_families,
            )
        elif public.backend_name in built_in_names:
            _enrich_built_in_with_runner_versions(
                public, public.backend_name, with_deprecated, overrides
            )
        else:
            _migrate_community_built_in_versions(public)
        merged_backends.append(public)

    return (
        _group_sglang_router_cards(merged_backends, platform_rows_only=is_admin_view)
        if group_router_families
        else merged_backends
    )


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


def _filter_community_backends(
    backends: List[InferenceBackendPublic],
    is_only_community: Optional[bool] = None,
) -> List[InferenceBackendPublic]:
    """
    Filter backends to only include community backends without custom frameworks.

    This function filters the backend list to only include backends with
    backend_source=COMMUNITY, and removes any versions that have custom_framework set.

    Args:
        backends: List of inference backends to filter

    Returns:
        List of community backends with non-custom framework versions only
    """
    filter_backends = []

    for backend in backends:
        if is_only_community:
            # using in community_backends catalog
            if backend.backend_source != BackendSourceEnum.COMMUNITY:
                continue
            backend.version_configs.root = {}
        else:
            # using in common inference_backends view
            if (
                backend.backend_source == BackendSourceEnum.COMMUNITY
                and not backend.enabled
            ):
                continue

        filter_backends.append(backend)

    return filter_backends


@router.get("", response_model=InferenceBackendsPublic)
async def get_inference_backends(  # noqa: C901
    ctx: TenantContextDep,
    params: ListParamsDep,
    search: str = None,
    include_deprecated: bool = False,
    community: Optional[bool] = None,
    backend_source: Optional[str] = None,
    group_router_families: bool = False,
):
    """
    Get paginated list of inference backends with optional search and filters.

    Args:
        params: List parameters (page, perPage, watch, sort_by)
        search: Search keyword for backend_name and description
        include_deprecated: Include deprecated versions
        community: Filter community backends (True=community only with non-custom versions, False/None=all backends)
        backend_source: Filter by backend source (built-in, custom, or community)
        group_router_families: Group built-in SGLang Router programs for interactive clients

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
            group_router_families=group_router_families,
        )

        # Get worker GPU information for framework sorting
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
                or any(
                    lower_search in program.backend_name.lower()
                    for program in backend.router_programs or []
                )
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
    start_idx = (params.page - 1) * params.perPage
    end_idx = start_idx + params.perPage
    paginated_backends = filter_backends[start_idx:end_idx]

    pagination = Pagination(
        page=params.page,
        perPage=params.perPage,
        total=total,
        totalPage=max(math.ceil(total / params.perPage), 1),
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
        if backend.backend_source == BackendSourceEnum.CUSTOM or is_built_in_pd_router(
            backend.backend_name
        ):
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

    # Platform-scoped rows can't shadow a built-in name (case-insensitive)
    # — the seeding controller owns those. Org-scoped rows MAY use the same
    # name to extend / override a built-in for that Org.
    if (
        is_built_in_kv_conductor(backend_in.backend_name)
        or is_built_in_pd_router(backend_in.backend_name)
        or (target_org_id is None and is_built_in_backend(backend_in.backend_name))
    ):
        raise BadRequestException(
            message=(
                f"Backend name {backend_in.backend_name} duplicates with built-in backends (case-insensitive). Please use another name."
            ),
        )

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
        raise InternalServerErrorException(
            message=f"Failed to create inference backend: {e}"
        )

    return backend


async def _redirect_global_edit_to_org_row(
    session,
    ctx,
    backend: InferenceBackend,
    backend_in: InferenceBackendUpdate,
) -> Optional[InferenceBackend]:
    """If the caller is in an Org context and the target is a Global
    row, route the write to that Org's row. Applies to admin acting-as
    too — when admin has switched to Default Org, "enable community
    backend" should land in Default's scope, not modify Platform.

    Returns:
    - the existing Org row if found (caller continues the update on it), OR
    - the freshly created Org row (early return; caller should propagate).
    Returns ``None`` when no redirect is needed (target already
    belongs to the caller's Org, or caller is in "All" mode).
    """
    if (
        cluster_scoped_system(ctx)
        or backend.owner_principal_id is not None
        or ctx.current_principal_id is None
    ):
        return None

    org_row = await InferenceBackend.one_by_fields(
        session,
        {
            "backend_name": backend.backend_name,
            "owner_principal_id": ctx.current_principal_id,
        },
    )
    if org_row is not None:
        return org_row

    # No Org row yet — seed one from the submitted payload. The Org row
    # inherits is_built_in / backend_source from the Platform row it
    # extends: an Org-scoped vLLM is still vLLM (a BUILT_IN backend),
    # not a freshly invented custom backend. That keeps suffix-validation
    # and other built-in-aware code paths firing identically.
    #
    # version_configs also inherits the Platform row's versions, with the
    # payload layered on top. A bare "enable" carries no versions, so the
    # catalog versions (community rows keep them here, tagged with
    # built_in_frameworks) would otherwise be lost — leaving the Org row
    # empty and its version blank in the uncollapsed "All" view, where the
    # disabled Platform row is filtered out and can't fill the gap.
    requested = backend_in.version_configs
    if backend.backend_source == BackendSourceEnum.COMMUNITY:
        requested = _merge_community_versions(backend, requested)
    seed_version_configs = VersionConfigDict(
        root={
            **(backend.version_configs.root if backend.version_configs else {}),
            **(requested.root if requested else {}),
        }
    ).model_copy(deep=True)
    new_row = InferenceBackend(
        backend_name=backend_in.backend_name,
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
    return await InferenceBackend.create(session, new_row)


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

    if is_built_in_pd_router(backend.backend_name) or is_built_in_kv_conductor(
        backend.backend_name
    ):
        return await _update_builtin_router_backend(session, ctx, backend, backend_in)
    redirected = await _redirect_global_edit_to_org_row(
        session, ctx, backend, backend_in
    )
    if redirected is not None:
        # Continue the update flow against the Org row instead of the
        # Global row the caller targeted. For a freshly created Org row
        # the downstream update is effectively a no-op rewrite of the
        # same payload — which is fine and keeps the response shape
        # consistent for both branches.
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
    versions = await _prepare_backend_version_update(session, backend, versions)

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
            "backend_source": backend_in.backend_source,
            "parameter_format": backend_in.parameter_format,
            "common_parameters": backend_in.common_parameters,
        }
        if versions is not None:
            update_data["version_configs"] = versions
        if backend.backend_source == BackendSourceEnum.COMMUNITY:
            update_data["backend_source"] = backend.backend_source
            if backend_in.enabled is not None:
                update_data["enabled"] = backend_in.enabled

        await backend.update(session, update_data)
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to update inference backend: {e}"
        )

    return backend


_EDITABLE_BUILTIN_ROUTER_FIELDS = {
    "description",
    "default_backend_param",
    "common_parameters",
    "default_env",
    "parameter_format",
}


async def _update_builtin_router_backend(
    session: AsyncSession,
    ctx: TenantContext,
    backend: InferenceBackend,
    backend_in: InferenceBackendUpdate,
) -> InferenceBackend:
    if backend_in.backend_name != backend.backend_name:
        raise BadRequestException(
            message="The name of inference-backend can not be modified"
        )
    # Lock the selected row before resolving an Org override so concurrent
    # edits of the Platform card cannot both create the same override.
    backend = await InferenceBackend.one_by_id(
        session, backend.id, for_update=True, refresh=True
    )
    if backend is None:
        raise NotFoundException(message="Inference backend not found")
    new_override = False
    if (
        backend.owner_principal_id is None
        and ctx.current_principal_id is not None
        and not cluster_scoped_system(ctx)
    ):
        override = InferenceBackend(
            backend_name=backend.backend_name,
            owner_principal_id=ctx.current_principal_id,
            default_backend_param=None,
            backend_source=backend.backend_source,
            icon=backend.icon,
            is_built_in=backend.is_built_in,
            enabled=backend.enabled,
        )
        assert_org_owned_writable(ctx, override, resource_label="inference backend")
        owned = await InferenceBackend.one_by_fields(
            session,
            {
                "backend_name": backend.backend_name,
                "owner_principal_id": override.owner_principal_id,
            },
        )
        if owned:
            backend = await InferenceBackend.one_by_id(
                session, owned.id, for_update=True, refresh=True
            )
            if backend is None:
                raise NotFoundException(message="Inference backend not found")
        else:
            backend, new_override = override, True
    assert_org_owned_writable(ctx, backend, resource_label="inference backend")

    changes = {
        name: getattr(backend_in, name)
        for name in _EDITABLE_BUILTIN_ROUTER_FIELDS & backend_in.model_fields_set
    }
    if "version_configs" in backend_in.model_fields_set:
        changes["version_configs"] = await _prepare_builtin_router_versions(
            session, backend, backend_in.version_configs
        )
    try:
        if new_override:
            for name, value in changes.items():
                setattr(backend, name, value)
            return await InferenceBackend.create(session, backend)
        await backend.update(session, changes)
    except Exception as exc:
        raise InternalServerErrorException(
            message="Failed to update inference backend"
        ) from exc
    return backend


async def _prepare_builtin_router_versions(
    session: AsyncSession,
    backend: InferenceBackend,
    versions: VersionConfigDict,
) -> VersionConfigDict:
    current = backend.version_configs.root if backend.version_configs else {}
    # Preserve existing catalog/source records and pre-upgrade version names.
    fixed = {
        name: config
        for name, config in current.items()
        if not name.endswith("-custom") or _router_catalog_metadata(config)
    }
    submitted = {}
    for name, config in versions.root.items():
        if name in fixed and config == fixed[name]:
            continue
        if not name.endswith("-custom"):
            raise BadRequestException(
                message=f"Custom Router version '{name}' must end with '-custom'"
            )
        if (
            is_built_in_kv_conductor(backend.backend_name)
            and config.kv_conductor is None
        ):
            raise BadRequestException(
                message=f"KV Conductor version '{name}' must declare its platform"
            )
        if name in fixed or _router_catalog_metadata(config):
            raise BadRequestException(
                message=f"Router version '{name}' cannot set catalog metadata"
            )
        submitted[name] = config

    removed = current.keys() - (fixed.keys() | submitted.keys())
    if removed:
        fields = (
            {"owner_principal_id": backend.owner_principal_id}
            if backend.owner_principal_id is not None
            else None
        )
        models = await Model.all_by_fields(
            session,
            fields=fields,
            extra_conditions=[Model.replicas > 0, Model.disaggregation.is_not(None)],
        )
        for model in models:
            role = find_role(
                model,
                (
                    "kv-conductor"
                    if is_built_in_kv_conductor(backend.backend_name)
                    else "router"
                ),
            )
            if (
                role
                and role.backend == backend.backend_name
                and role.backend_version in removed
            ):
                raise BadRequestException(
                    message=f"Router version '{role.backend_version}' is in use"
                )
    return VersionConfigDict(root={**fixed, **submitted})


def _router_catalog_metadata(config: VersionConfig) -> bool:
    return any(
        value is not None
        for value in (
            config.built_in_frameworks,
            config.bundles,
            config.source_name,
            config.source_type,
        )
    )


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
    is_in_use, model_names = await check_backend_in_use(session, backend.backend_name)
    if is_in_use:
        raise BadRequestException(
            message=f"Cannot delete backend '{backend.backend_name}' because it is currently being used by the following models: {', '.join(model_names)}",
        )

    try:
        await backend.delete(session)
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to delete inference backend: {e}"
        )


@router.post("/from-yaml", response_model=InferenceBackend)
async def create_inference_backend_from_yaml(  # noqa: C901
    session: SessionDep, ctx: TenantContextDep, payload: dict = Body(...)
):
    """
    Create an inference backend from YAML configuration.

    Expected YAML format:
    ```yaml
    backend_name: "my-backend-custom"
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
        # Extract YAML content from JSON payload
        yaml_content = payload.get("content")
        if not yaml_content:
            raise BadRequestException(message="Missing 'content' field in request body")

        # Parse YAML content
        req_yaml_data = yaml.safe_load(yaml_content)

        # Validate required fields
        if not req_yaml_data.get("backend_name"):
            raise BadRequestException(message="backend_name is required in YAML")

        target_org_id = req_yaml_data.get("owner_principal_id")
        validate_owner_principal(
            target_org_id,
            ctx,
            resource_label="inference backend",
        )

        # Platform rows can't shadow built-in names; Org rows may extend them.
        if (
            is_built_in_kv_conductor(req_yaml_data["backend_name"])
            or is_built_in_pd_router(req_yaml_data["backend_name"])
            or (
                target_org_id is None
                and is_built_in_backend(req_yaml_data["backend_name"])
            )
        ):
            raise BadRequestException(
                message=(
                    f"Backend name {req_yaml_data['backend_name']} duplicates with built-in backends (case-insensitive). Please use another name."
                ),
            )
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
        try:
            InferenceBackendCreate.model_validate(yaml_data)
        except ValidationError as e:
            raise BadRequestException(message=f"Invalid YAML data: {e}")

        # Create the backend
        backend = InferenceBackend(**yaml_data, owner_principal_id=target_org_id)
        backend = await InferenceBackend.create(session, backend)

        return backend

    except yaml.YAMLError as e:
        raise BadRequestException(message=f"Invalid YAML format: {e}")
    except BadRequestException:
        raise  # Re-raise BadRequestException without wrapping
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to create inference backend from YAML: {e.__str__()}"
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
    builtin_router = is_built_in_pd_router(
        backend.backend_name
    ) or is_built_in_kv_conductor(backend.backend_name)
    if not builtin_router:
        assert_org_owned_writable(ctx, backend, resource_label="inference backend")

    try:
        # Extract YAML content from JSON payload
        yaml_content = payload.get("content")
        if not yaml_content:
            raise BadRequestException(message="Missing 'content' field in request body")

        # Parse YAML content
        req_yaml_data = yaml.safe_load(yaml_content)

        # Validate required fields
        if not isinstance(req_yaml_data, dict) or not req_yaml_data.get("backend_name"):
            raise BadRequestException(message="backend_name is required in YAML")

        # Check if updating to a name that already exists (excluding current backend)
        if req_yaml_data["backend_name"] != backend.backend_name:
            raise BadRequestException(
                message="The name of inference-backend can not be modified",
            )

        if builtin_router:
            try:
                settings = InferenceBackendUpdate.model_validate(req_yaml_data)
            except ValidationError as exc:
                raise BadRequestException(
                    message="Invalid Router YAML configuration"
                ) from exc
            return await _update_builtin_router_backend(session, ctx, backend, settings)

        allowed_keys = [
            "backend_name",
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
        if backend.backend_source == BackendSourceEnum.COMMUNITY:
            yaml_data['backend_source'] = backend.backend_source

        # Validate YAML data using Pydantic model to ensure field types are correct
        try:
            InferenceBackendUpdate.model_validate(yaml_data)
        except ValidationError as e:
            raise BadRequestException(message=f"Invalid YAML data: {e}")

        # Update the backend from YAML data (after normalization)
        await backend.update(session, yaml_data)

        return backend

    except yaml.YAMLError as e:
        raise BadRequestException(message=f"Invalid YAML format: {e}")
    except BadRequestException:
        raise  # Re-raise BadRequestException without wrapping
    except (ForbiddenException, NotFoundException, InternalServerErrorException):
        raise  # Preserve the original fail-closed error and cause chain
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to update inference backend from YAML: {e}"
        )


def _process_version_configs(
    version_configs_data: Optional[dict],
) -> VersionConfigDict:
    return VersionConfigDict.model_validate(version_configs_data or {})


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


async def _prepare_backend_version_update(
    session: AsyncSession,
    backend: InferenceBackend,
    versions: Optional[VersionConfigDict],
) -> Optional[VersionConfigDict]:
    if versions is not None:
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
        validate_custom_suffix(None, versions)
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
            session, backend.backend_name, version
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
            # Skip predefined versions (built_in_frameworks has value)
            if config.built_in_frameworks:
                continue

            # User-defined versions must have -custom suffix
            if not isinstance(version, str) or not version.endswith("-custom"):
                raise BadRequestException(
                    message=f"Custom backend version '{version}' must end with '-custom'",
                )
