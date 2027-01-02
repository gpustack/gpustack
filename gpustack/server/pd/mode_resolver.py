"""Derive which PD recipe a deployment gets, instead of asking the user.

Recipes ship for three engine × accelerator cells (vLLM on NVIDIA,
vLLM on Ascend, SGLang on NVIDIA). Two of them have a single candidate and the
third has a declared `preferred`, so **no cell needs a question**: the answer
follows from the engine the user already picked and the accelerators the
cluster already has.

Three rules the shape of this module exists to enforce:

1. **Judgement is server-side.** The facts it needs -- which accelerators the
   cluster's ready workers report -- are not in the deploy form. A client that
   tried would be guessing from `provider` (Docker / Kubernetes), which is the
   infrastructure provider, not the vendor.
2. **A cell with no recipe is not a cell without PD.** `custom` injects
   nothing and stays eligible everywhere, so "unsupported" degrades to
   "write the connection parameters yourself", never to "PD unavailable".
3. **Never guess across vendors.** A PD group cannot straddle two vendors --
   the KV path differs (HCCL/MemFabric vs UCX/RDMA verbs) -- so a mixed
   cluster is a *placement* question, not a preference. When more than one
   vendor partition could host the group this returns the candidates and no
   answer, rather than picking the biggest one: the user may well want the
   idle Ascend partition even though NVIDIA has more cards.
"""

from dataclasses import dataclass
import hashlib
import hmac
import json
import logging
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set

from gpustack_runner.runner import Runner
from gpustack_runtime.detector.ascend import get_ascend_cann_variant
from sqlmodel import col, or_
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import __version__
from gpustack.api.exceptions import BadRequestException
from gpustack.config.config import get_global_config
from gpustack.policies.worker_filters.label_matching_filter import label_matching
from gpustack.scheduler.pd_artifact_platform import (
    worker_for_bound_engine,
    worker_matches_artifact_platform,
    worker_matches_kv_conductor,
)
from gpustack.schemas.inference_backend import (
    InferenceBackend,
    SGLANG_ROUTER_PROGRAMS,
    VersionConfigDict,
    is_sglang_router_family,
)
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    ModelSpecBase,
    PDCommitContext,
    PDModeEnum,
    RoleSpec,
    find_role,
    get_backend,
    get_backend_family,
    role_backend_field,
    role_takes_no_accelerator,
)
from gpustack.schemas.motor_artifacts import (
    EngineCoordinate,
    normalize_motor_chip,
    normalize_motor_engine,
)
from gpustack.schemas.pd_modes import PDMode, PDRecipe
from gpustack.schemas.role_images import RoleImageCatalog, active_role_images
from gpustack.schemas.runner_source import RunnerOverrideEntry, merged_runners
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.pd.launch_preview import populate_pd_launch_previews
from gpustack.server.pd.mode_catalog import (
    get_pd_modes,
    load_pd_mode_catalog,
)
from gpustack.server.pd.recipe_features import (
    apply_pd_recipe_feature_conditions,
    apply_pd_recipe_features,
    motor_catalog_with_companions,
    resolve_motor_conductor,
)
from gpustack.schemas.pd_mode_resolution import (
    PDDeploymentCandidate,
    PDDeploymentPlan,
    PDDeploymentResolution,
    PDModeEligibility,
    PDModeIneligibleCode,
    PDModeResolution,
    PDModeUnresolvedCode,
    PDResolvedRole,
    PDResolutionReason,
    PD_EXECUTION_SCHEMA_VERSION,
)
from gpustack.server.pd.role_resolution import (
    configure_sglang_event_routing,
    connector_dependencies_confirmed,
    finalize_vllm_event_prefill,
    observed_router_flags,
    refresh_resolved_engine_role,
    refresh_resolved_router_role,
    resolve_engine_role,
    resolve_router_role,
    verified_native_router_bundle,
)
from gpustack.utils.inference_backend import (
    backend_family_from_definition,
    independent_engine_backends,
    merge_backend_definitions,
    version_config_matches_worker_gpu_types,
)
from gpustack.utils.gpu import (
    copy_worker_with_gpu_devices,
    group_gpu_ids_by_worker,
    make_gpu_id,
)
from gpustack.utils.context_length import vllm_launch_arguments
from gpustack.utils.gpu_config import get_gpu_labels, is_gpu_in_maintenance
from gpustack.utils.envs import should_skip_model_evaluation
from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE
from gpustack.utils.pd_router_launch import has_explicit_pull_reference
from gpustack.utils.vllm_topology import manual_dp_enabled, validate_pd_lb_command
from gpustack.utils.version import (
    is_worker_version_compatible,
    pick_runtime_version,
    version_range_relation,
)
from gpustack.validation.pd.effective import (
    PDRoleConflict,
    argument_groups,
    role_parameter_rows,
)
from gpustack.validation.pd.pairing import (
    epd_image_input_supported,
    validate_role_pairing,
)
from gpustack.validation.pd.roles import (
    EPD_ENGINE_ROLES,
    validate_roles,
    validate_static_hybrid_local_dp,
)
from gpustack.validation.scheduler import skip_legacy_pairing

logger = logging.getLogger(__name__)

_TOKEN_TTL_SECONDS = 15 * 60

_PD_ADVISORY_CODES = {
    'engine_validation_warning',
    'image_input_unsupported',
    'image_input_unconfirmed',
}
_ROUTER_BUNDLE_CONFLICT_CODES = {
    'router_entrypoint_unverified',
    'sglang_router_bundle_unverified',
    'router_kv_events_unverified',
    'epd_native_router_required',
    'sglang_gateway_missing',
    'motor_artifact_unverified',
}
_PD_CONFLICT_CODES = _ROUTER_BUNDLE_CONFLICT_CODES | {
    'connector_dependency_missing',
    'feature_capability_unavailable',
    'sglang_events_engine_unverified',
    'motor_events_engine_unverified',
    'image_unresolved',
}
_ACKNOWLEDGEABLE_ARTIFACT_CODES = {
    'connector_dependency_unconfirmed',
    'image_identity_unconfirmed',
    'sglang_gateway_cli_unconfirmed',
}


def _digest(document: dict) -> str:
    canonical = json.dumps(
        document, sort_keys=True, separators=(',', ':'), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _resolution_signature_fields(
    resolution: Optional[PDDeploymentResolution],
) -> tuple[str, List[str]]:
    if resolution is None:
        raise ValueError("resolution is required to sign or verify a PD preview token")
    status = str(
        resolution.status.value
        if hasattr(resolution.status, 'value')
        else resolution.status
    )
    return status, sorted(reason.code for reason in resolution.reasons)


def _preview_signature(
    expires: int,
    deployment: ModelSpecBase,
    plan: PDDeploymentPlan,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
    model_id: Optional[int],
    context: Optional[PDCommitContext],
    resolution: PDDeploymentResolution,
) -> str:
    status, reason_codes = _resolution_signature_fields(resolution)
    scope = {
        'expires': expires,
        'owner_principal_id': owner_principal_id,
        'cluster_id': cluster_id,
        'model_id': model_id,
        'prior_revisions': context.model_dump() if context is not None else None,
        'deployment': ModelSpecBase.model_validate(deployment.model_dump()).model_dump(
            mode='json', exclude={'ready_replicas'}
        ),
        'plan': plan.model_dump(mode='json'),
        'resolution_status': status,
        'resolution_reasons': reason_codes,
    }
    secret = get_global_config().jwt_secret_key.encode()
    return hmac.new(
        secret, f'pd-preview/v1:{_digest(scope)}'.encode(), 'sha256'
    ).hexdigest()


def prepare_pd_preview_token(
    deployment: ModelSpecBase,
    plan: PDDeploymentPlan,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
    model_id: Optional[int] = None,
    context: Optional[PDCommitContext] = None,
    resolution: PDDeploymentResolution,
) -> str:
    """Sign the selected plan and input without including their values in the token."""
    expires = int(time.time()) + _TOKEN_TTL_SECONDS
    signature = _preview_signature(
        expires,
        deployment,
        plan,
        owner_principal_id=owner_principal_id,
        cluster_id=cluster_id,
        model_id=model_id,
        context=context,
        resolution=resolution,
    )
    return f'{expires}.{signature}'


def verify_pd_preview_token(
    token: str,
    deployment: ModelSpecBase,
    plan: PDDeploymentPlan,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
    model_id: Optional[int] = None,
    context: Optional[PDCommitContext] = None,
    resolution: PDDeploymentResolution,
) -> bool:
    """Verify the credential against current authorized inputs and resolution."""
    expiry, _, signature = token.partition('.')
    if not expiry.isascii() or not expiry.isdigit() or len(expiry) > 12:
        return False
    expires = int(expiry)
    if expires <= int(time.time()) or len(signature) != 64 or not signature.isascii():
        return False
    expected = _preview_signature(
        expires,
        deployment,
        plan,
        owner_principal_id=owner_principal_id,
        cluster_id=cluster_id,
        model_id=model_id,
        context=context,
        resolution=resolution,
    )
    return hmac.compare_digest(signature, expected)


def _failed_resolution(
    code: str, message: str, *, params: Optional[Dict[str, str]] = None
) -> PDDeploymentResolution:
    return PDDeploymentResolution(
        status='mismatch',
        reasons=[PDResolutionReason(code=code, message=message, params=params)],
    )


def _resolve_vendor(mode: PDMode, vendors: Set[str], requested: Optional[str]):
    if requested:
        return requested.lower()
    valid = vendors & _mode_vendors(mode) if _mode_vendors(mode) else vendors
    if len(valid) == 1:
        return next(iter(valid))
    if not vendors and len(_mode_vendors(mode)) == 1:
        return next(iter(_mode_vendors(mode)))
    return None


def _check_version(role, version, constraint, verified_version):
    if not constraint:
        return None
    relation = (
        version_range_relation(version, constraint)
        if verified_version and version
        else None
    )
    if relation == 'below_lower_bound':
        return PDResolutionReason(
            code='version_mismatch',
            role=role,
            setting='backend_version',
            message=(
                f"Version {version!r} does not satisfy {constraint!r}. "
                "It may not work properly; please review the configuration."
            ),
            params={'version': str(version), 'constraint': str(constraint)},
        )
    if relation == 'above_upper_bound':
        return PDResolutionReason(
            code='version_unverified_range',
            role=role,
            setting='backend_version',
            message=(
                f"Version {version!r} is outside the verified range ({constraint}). "
                "Please review the configuration."
            ),
            params={'version': str(version), 'constraint': str(constraint)},
        )
    if relation is None:
        return PDResolutionReason(
            code='version_unconfirmed',
            role=role,
            message=(
                "Custom image version is unverified and may be incompatible. "
                "Please review the configuration."
            ),
        )
    return None


def _engine_role_names(topology: Optional[str]) -> tuple:
    return EPD_ENGINE_ROLES if topology == "epd" else ("prefill", "decode")


_ENCODER_PARALLELISM_FLAGS = {
    "tensor-parallel-size",
    "tp",
    "tp-size",
    "data-parallel-size",
    "dp",
    "dp-size",
    "data-parallel-size-local",
    "dpl",
    "pipeline-parallel-size",
    "pp",
    "pp-size",
    "prefill-context-parallel-size",
    "pcp",
}


def _default_encoder_parallelism(
    model: ModelSpecBase, spec: RoleSpec, role: PDResolvedRole
) -> None:
    """Keep the default Encoder on one GPU when the operator leaves sizing open."""
    selector = spec.gpu_selector or model.gpu_selector
    if role.run_command or (
        selector and (selector.gpu_ids or selector.gpus_per_replica)
    ):
        return
    flags = {
        flag.lstrip("-").replace("_", "-")
        for flag, _ in argument_groups(
            [*(role.entrypoint or []), *role.backend_parameters], tokenized=True
        )
    }
    if spec.default_suppressions:
        flags.update(
            flag.lstrip("-").replace("_", "-")
            for flag in spec.default_suppressions.backend_parameters
        )
    if flags.isdisjoint(_ENCODER_PARALLELISM_FLAGS):
        role.backend_parameters.extend(("--tensor-parallel-size", "1"))
        role.parameter_sources["--tensor-parallel-size"] = "recipe"


def _vllm_resolved_arguments(role: PDResolvedRole) -> List[str]:
    return vllm_launch_arguments(
        role.backend_parameters,
        role.entrypoint,
        role.run_command,
        role.env,
        tokenized=True,
    )


def _check_engine_requirements(recipe: PDRecipe, name, role, issues) -> None:
    if recipe.router == "MindIE-Motor":
        from gpustack.utils.motor_parameters import validate_motor_engine_parameters

        validate_motor_engine_parameters(_vllm_resolved_arguments(role), tokenized=True)
    transport = recipe.mode_spec.transport
    ec_transport = "Mooncake"
    if recipe.mode_spec.name == "vllm-ascend-mooncake":
        transport = ec_transport = "Ascend Mooncake"
    if name != "encoder":
        _check_connector_dependency(name, role, transport, issues)
    if (
        recipe.topology == "epd"
        and recipe.mode_spec.name.startswith("vllm-")
        and (name == "encoder" or (name == "prefill" and transport != ec_transport))
    ):
        _check_connector_dependency(name, role, ec_transport, issues)


def _epd_image_input_advisory(meta: Optional[dict]) -> Optional[PDResolutionReason]:
    supported = epd_image_input_supported(meta)
    if supported is True:
        return None
    if supported is False:
        return PDResolutionReason(
            code='image_input_unsupported',
            message=(
                'Automatic detection suggests the model lacks image input support. '
                'Confirm that it accepts images before using E/P/D.'
            ),
            role='encoder',
        )
    return PDResolutionReason(
        code='image_input_unconfirmed',
        message='Confirm that the model accepts image input for E/P/D.',
        role='encoder',
    )


def _motor_engine_coordinates(
    roles: Dict[str, PDResolvedRole], runners: Dict[str, List[Runner]]
) -> Optional[List[EngineCoordinate]]:
    coordinates = []
    for name in ('prefill', 'decode'):
        role = roles[name]
        artifact = role.artifact
        if not artifact or not role.backend or not role.backend_version:
            return None
        chips = {
            normalize_motor_chip(item.backend_variant)
            for item in runners.get(name, runners.get(role.backend, []))
            if item.backend == 'cann'
            and item.backend_variant
            and item.platform == artifact.platform
            and item.service_version == role.backend_version
            and item.docker_image.removeprefix('docker.io/')
            == artifact.image_name.removeprefix('docker.io/')
        }
        if len(chips) != 1:
            return None
        engine = normalize_motor_engine(role.backend)
        coordinates.append(
            (
                engine,
                artifact.dependencies.get(engine, role.backend_version),
                chips.pop(),
            )
        )
    return coordinates


def _pd_backend_families(backends: Dict[str, InferenceBackend]) -> Dict[str, str]:
    """Read engine declarations from the owner's merged backend definitions."""
    return {
        name: backend_family_from_definition(name, definition)
        for name, definition in backends.items()
        if definition.backend_family is not None
    }


def _resolve_engine_roles_for_recipe(
    deployment: ModelSpecBase,
    recipe: PDRecipe,
    features: List[str],
    backends: Dict[str, InferenceBackend],
    runners: Dict[str, List[Runner]],
    candidate: PDDeploymentCandidate,
    issues: List[PDResolutionReason],
    role_backends: Dict[str, InferenceBackend],
) -> tuple[Dict[str, PDResolvedRole], Dict[str, bool]]:
    roles: Dict[str, PDResolvedRole] = {}
    known_versions: Dict[str, bool] = {}
    for name in _engine_role_names(recipe.topology):
        role = find_role(deployment, name)
        result, version_known = resolve_engine_role(
            deployment,
            role,
            recipe,
            role_backends.get(name, backends.get(get_backend(deployment, role))),
            runners,
            features=features,
            issues=issues,
        )
        if (
            recipe.topology == "epd"
            and name == "encoder"
            and recipe.mode_spec.name.startswith("vllm-")
        ):
            _default_encoder_parallelism(deployment, role, result)
        roles[name] = result
        known_versions[name] = version_known
        candidate.role_versions[name] = result.backend_version
        family = result.backend_family or result.backend
        if recipe.mode_spec.backends and family not in (
            *recipe.mode_spec.backends,
            'Custom',
        ):
            raise PDRoleConflict(
                'backend_mismatch',
                'Selected engine does not support this transport.',
                name,
            )
        requirement = recipe.requires.get(name) or recipe.mode_spec.backend_versions
        reason = _check_version(
            name, result.backend_version, requirement, version_known
        )
        if reason:
            issues.append(reason)
        _check_engine_requirements(recipe, name, result, issues)
    return roles, known_versions


def _apply_feature_when_conditions(
    deployment: ModelSpecBase,
    recipe: PDRecipe,
    features: List[str],
    router_role: RoleSpec,
    roles: Dict[str, PDResolvedRole],
    upstream: Optional[str],
    backends: Dict[str, InferenceBackend],
    known_versions: Dict[str, bool],
) -> PDRecipe:
    role_versions = {
        name: resolved.backend_version
        for name, resolved in roles.items()
        if known_versions.get(name, True)
    }
    if upstream is not None:
        role_versions['router'] = upstream
    router_flags = observed_router_flags(roles['router'])
    updated_mode, changed_roles = apply_pd_recipe_feature_conditions(
        recipe,
        features,
        router_flags=router_flags,
        role_versions=role_versions,
    )
    if 'kv_event_routing' in features and configure_sglang_event_routing(
        updated_mode, roles['prefill'], router_role, roles['router'], router_flags
    ):
        changed_roles.add('router')
    if not changed_roles:
        return recipe
    recipe = recipe.model_copy(update={'mode_spec': updated_mode})
    if 'router' in changed_roles:
        roles['router'] = refresh_resolved_router_role(
            deployment, router_role, recipe, roles['router']
        )
    for role_name in changed_roles - {'router'}:
        if role_name in roles:
            roles[role_name] = refresh_resolved_engine_role(
                deployment,
                find_role(deployment, role_name),
                recipe,
                backends,
                roles[role_name],
            )
    return recipe


def _resolve_recipe(
    deployment: ModelSpecBase,
    recipe: PDRecipe,
    backends: Dict[str, InferenceBackend],
    runners: Dict[str, List[Runner]],
    *,
    backend_families: Dict[str, str],
    role_backends: Dict[str, InferenceBackend],
    vendor: Optional[str],
    catalog_digest: str,
    role_catalog: RoleImageCatalog,
    router_platform: Optional[str] = None,
    router_platforms: Optional[Set[str]] = None,
    conductor_platforms: Optional[Set[str]] = None,
):
    candidate = PDDeploymentCandidate(router=recipe.router, status='satisfied')
    router_role = find_role(deployment, 'router') or RoleSpec(name='router')
    if is_sglang_router_family(router_role.backend):
        # The family is saved as user intent. The selected recipe owns the executable.
        router_role = router_role.model_copy(update={'backend': None})
    issues = candidate.reasons
    roles = {}
    known_versions = {}
    try:
        features = deployment.disaggregation.features
        if unknown := set(features) - recipe.features.keys():
            raise PDRoleConflict(
                'feature_unavailable',
                f'Features are unavailable in this recipe: {sorted(unknown)}.',
                'router',
                'features',
                params={'features': ', '.join(sorted(unknown))},
            )
        recipe = recipe.model_copy(
            update={'mode_spec': apply_pd_recipe_features(recipe, features)}
        )
        roles, known_versions = _resolve_engine_roles_for_recipe(
            deployment,
            recipe,
            features,
            backends,
            runners,
            candidate,
            issues,
            role_backends,
        )
        motor_engines = (
            _motor_engine_coordinates(roles, runners)
            if recipe.router == 'MindIE-Motor'
            else None
        )
        role_catalog = role_catalog.with_motor_coverage(recipe.motor_images)
        conductor_role = find_role(deployment, KV_CONDUCTOR_ROLE)
        router_catalog, pair_with_coordinator = motor_catalog_with_companions(
            role_catalog,
            recipe,
            features,
            router_role,
            conductor_role,
            router_platforms,
            conductor_platforms,
            motor_engines,
        )
        router, upstream = resolve_router_role(
            deployment,
            router_role,
            recipe,
            recipe.router,
            roles['prefill'],
            features=features,
            issues=issues,
            worker_platform=router_platform,
            role_catalog=router_catalog,
            cpu_platforms=router_platforms,
            motor_engines=motor_engines,
        )
        roles['router'] = router
        recipe = _apply_feature_when_conditions(
            deployment,
            recipe,
            features,
            router_role,
            roles,
            upstream,
            backends,
            known_versions,
        )
        router = roles['router']
        recipe = finalize_vllm_event_prefill(
            recipe,
            find_role(deployment, 'prefill'),
            roles['prefill'],
            router,
            version_known=known_versions['prefill'],
            issues=issues,
        )
        candidate.role_versions['router'] = router.backend_version
        reason = _check_version(
            'router',
            upstream,
            recipe.requires.get('router'),
            router.image_source != 'role',
        )
        if reason:
            issues.append(reason)
        resolve_motor_conductor(
            recipe,
            features,
            roles,
            deployment,
            conductor_role,
            role_catalog=role_catalog,
            platforms=conductor_platforms,
            engines=motor_engines,
            pair_with_coordinator=pair_with_coordinator,
            issues=issues,
        )
        if KV_CONDUCTOR_ROLE in roles:
            candidate.role_versions[KV_CONDUCTOR_ROLE] = roles[
                KV_CONDUCTOR_ROLE
            ].backend_version
        _validate_feature_requirements(
            recipe, features, roles, known_versions, upstream, issues
        )
        for warning in _validate_resolved_pairing(deployment, roles, backend_families):
            issues.append(
                PDResolutionReason(code="engine_validation_warning", message=warning)
            )
        if recipe.topology == 'epd' and (
            advisory := _epd_image_input_advisory(deployment.meta)
        ):
            issues.append(advisory)
    except PDRoleConflict as exc:
        candidate.status = 'mismatch'
        issues.insert(0, exc.reason)
        return candidate, None
    except (BadRequestException, ValueError) as exc:
        detail = getattr(exc, 'message', str(exc))
        candidate.status = 'mismatch'
        issues.insert(
            0,
            PDResolutionReason(
                code='invalid_configuration',
                message=detail,
                params={'detail': detail},
            ),
        )
        return candidate, None

    _describe_artifacts(roles, recipe, features, issues)
    if any(role.artifact is None for role in roles.values()):
        candidate.status = 'mismatch'
        return candidate, None
    if any(reason.code in _PD_CONFLICT_CODES for reason in issues):
        candidate.status = 'mismatch'
    elif any(reason.code not in _PD_ADVISORY_CODES for reason in issues):
        candidate.status = 'needs_confirmation'
    return candidate, PDDeploymentPlan(
        mode=recipe.mode_spec.name,
        topology=recipe.topology,
        router=recipe.router,
        vendor=vendor,
        features=deployment.disaggregation.features,
        catalog_digest=catalog_digest,
        mode_spec=recipe.mode_spec,
        roles=roles,
    )


def _has_explicit_pull_reference(role: PDResolvedRole) -> bool:
    return bool(role.artifact and has_explicit_pull_reference(role.artifact.image_name))


def resolution_can_commit(resolution: PDDeploymentResolution) -> bool:
    """Permit any resolution that produced a runnable deployment plan."""
    return resolution.plan is not None


def _describe_artifacts(roles, recipe, features, issues) -> None:
    router = roles["router"]
    packaged_vllm_launcher = (
        recipe.topology == "pd"
        and not features
        and recipe.router == router.backend == "vLLM Router"
        and router.image_source == "engine"
        and router.entrypoint == ["vllm-router"]
        and router.artifact
        and router.backend_version
        and router.artifact.dependencies.get("vllm-router") == router.backend_version
    )
    verified_motor_entrypoint = (
        recipe.router == 'MindIE-Motor'
        and router.artifact
        and router.bundle
        and router.bundle.name == 'motor'
        and router.bundle.args == ['-m', 'motor.coordinator.main']
    )
    for name, role in roles.items():
        if role.artifact is None:
            issues.append(
                PDResolutionReason(
                    code='image_unresolved',
                    role=name,
                    message='No image was resolved for this role.',
                )
            )
        elif not _has_explicit_pull_reference(role):
            issues.append(
                PDResolutionReason(
                    code='image_identity_unconfirmed',
                    role=name,
                    message='The image reference has no explicit tag or digest.',
                )
            )
    router_conflict = any(
        reason.code in _ROUTER_BUNDLE_CONFLICT_CODES and reason.role == 'router'
        for reason in issues
    )
    if (
        recipe.router != 'Custom'
        and not router_conflict
        and not packaged_vllm_launcher
        and not verified_motor_entrypoint
        and not verified_native_router_bundle(
            router.artifact,
            router.bundle,
            standalone=router.image_source == 'role_catalog',
        )
        and (not router.bundle or router.bundle.cli_flags is None)
    ):
        # SGLang E/P/D uses the same Gateway CLI as its P/D recipe. An older
        # Runner catalog can identify the bundled program by its package.
        legacy_gateway = (
            recipe.topology == 'epd'
            and recipe.router == router.backend == 'SGLang Model Gateway'
            and router.image_source == 'engine'
            and router.command_source == 'recipe'
            and router.artifact is not None
            and router.artifact.bundles is None
            and router.backend_version
            == router.artifact.dependencies.get('sglang-router')
            and router.backend_version is not None
        )
        issues.append(
            PDResolutionReason(
                code=(
                    'sglang_gateway_cli_unconfirmed'
                    if legacy_gateway
                    else 'router_bundle_unconfirmed'
                ),
                role='router',
                message='The source image has no confirmed Router entrypoint and CLI evidence.',
            )
        )


def _check_connector_dependency(name, role, transport, issues) -> None:
    confirmed = connector_dependencies_confirmed(role, transport)
    if confirmed is False:
        issues.append(
            PDResolutionReason(
                code='connector_dependency_missing',
                role=name,
                message=f'The probed image is missing the required {transport} package.',
                params={'transport': str(transport)},
            )
        )
        return
    if confirmed is None:
        issues.append(
            PDResolutionReason(
                code='connector_dependency_unconfirmed',
                role=name,
                message=f'Confirm that the image provides the {transport} package.',
                params={'transport': str(transport)},
            )
        )


def _validate_feature_requirements(
    recipe: PDRecipe,
    features: List[str],
    roles: Dict[str, PDResolvedRole],
    known_versions: Dict[str, bool],
    upstream: Optional[str],
    issues: List[PDResolutionReason],
) -> None:
    for feature in features:
        req = recipe.features[feature].requires
        for name, constraint in req.versions.items():
            if name not in roles:
                continue
            role = roles[name]
            ver = upstream if name == 'router' else role.backend_version
            ver_known = (
                role.image_source != 'role'
                if name == 'router'
                else known_versions.get(name, True)
            )
            relation = (
                version_range_relation(ver, constraint) if ver_known and ver else None
            )
            if relation == 'below_lower_bound':
                if not any(
                    reason.code == 'feature_capability_unavailable'
                    and reason.role == name
                    and reason.setting == feature
                    for reason in issues
                ):
                    issues.append(
                        PDResolutionReason(
                            code='feature_capability_unavailable',
                            role=name,
                            setting=feature,
                            message=(
                                f'Feature {feature!r} requires {name} version '
                                f'{constraint!r} (current version: {ver!r}).'
                            ),
                            params={
                                'feature': str(feature),
                                'version': str(ver),
                                'constraint': str(constraint),
                                'variant': 'version_mismatch',
                            },
                        )
                    )
            elif relation == 'above_upper_bound':
                issues.append(
                    PDResolutionReason(
                        code='version_unverified_range',
                        role=name,
                        setting='backend_version',
                        message=(
                            f'Version {ver!r} is outside the verified range '
                            f'({constraint}) for feature {feature!r}. '
                            'Please review the configuration.'
                        ),
                        params={'version': str(ver), 'constraint': str(constraint)},
                    )
                )
            elif relation is None:
                if not any(
                    reason.code == 'version_unconfirmed' and reason.role == name
                    for reason in issues
                ):
                    issues.append(
                        PDResolutionReason(
                            code='version_unconfirmed',
                            role=name,
                            message=(
                                'Custom image version is unverified and may be '
                                'incompatible. Please review the configuration.'
                            ),
                        )
                    )
        for name, requirement in req.roles.items():
            missing = set(requirement.capabilities) - set(roles[name].capabilities)
            if missing:
                if any(
                    reason.code == 'feature_capability_unavailable'
                    and reason.role == name
                    and reason.setting == feature
                    for reason in issues
                ):
                    continue
                issues.append(
                    PDResolutionReason(
                        code='feature_capability_unavailable',
                        role=name,
                        setting=feature,
                        message=(
                            f'Feature {feature!r} needs capabilities '
                            f'{sorted(missing)} on role {name!r}.'
                        ),
                        params={
                            'feature': str(feature),
                            'capabilities': ', '.join(sorted(missing)),
                        },
                    )
                )


def _validate_resolved_pairing(deployment, roles, backend_families) -> List[str]:
    vllm_args = {
        name: _vllm_resolved_arguments(role)
        for name, role in roles.items()
        if name in _engine_role_names(deployment.disaggregation.topology)
        and (role.backend_family or role.backend) == BackendEnum.VLLM
    }
    for name, arguments in vllm_args.items():
        role = roles[name]
        if not manual_dp_enabled(role.env):
            try:
                validate_pd_lb_command(
                    arguments, role_parameter_rows(role.backend_parameters)
                )
            except ValueError as exc:
                raise PDRoleConflict(
                    "invalid_configuration", str(exc), name, "backend_parameters"
                ) from exc
    if (
        deployment.disaggregation.mode == PDModeEnum.VLLM_MOONCAKE
        and not roles["router"].run_command
    ):
        validate_static_hybrid_local_dp(
            {
                name: arguments
                for name, arguments in vllm_args.items()
                if name in ("prefill", "decode")
            }
        )
    projected = [
        role.model_copy(
            update={
                'backend_parameters': role_parameter_rows(
                    roles[role.name].backend_parameters
                ),
                'backend_version': roles[role.name].backend_version,
                'env': {
                    **{
                        key: value
                        for key, value in roles[role.name].required_env.items()
                        if key in roles[role.name].env_sources
                    },
                    **roles[role.name].env,
                },
                'env_mode': 'replace',
            }
        )
        for role in deployment.roles
        if role.name in _engine_role_names(deployment.disaggregation.topology)
    ]
    warnings = []
    validate_role_pairing(
        deployment.model_copy(update={'roles': projected}),
        backend_families=backend_families,
        skip_compatibility=skip_legacy_pairing(deployment),
        warnings=warnings,
    )
    return warnings


def _ordered_choices(choices, requested, router_role):
    recipes = [
        recipe for recipe in choices if recipe.topology == (requested.topology or 'pd')
    ]
    explicit_router = False
    if router_role and is_sglang_router_family(router_role.backend):
        recipes = [
            recipe for recipe in recipes if recipe.router in SGLANG_ROUTER_PROGRAMS
        ]
    elif router_role and router_role.backend and router_role.backend != 'Custom':
        exact = [recipe for recipe in recipes if recipe.router == router_role.backend]
        if exact:
            recipes = exact
            explicit_router = True
    if not explicit_router:
        recipes = [recipe for recipe in recipes if recipe.status == 'active']
    # The mode's default Router is tried first. Among the others, the native
    # sgl-router comes before the remaining Routers.
    yield from sorted(
        recipes,
        key=lambda item: (not item.default, item.router != 'sgl-router', item.router),
    )


def _epd_runner_fallbacks(
    deployment: ModelSpecBase,
    candidate: PDDeploymentCandidate,
    plan: Optional[PDDeploymentPlan],
    runners: Dict[str, List[Runner]],
) -> Iterator[ModelSpecBase]:
    if plan is None or candidate.status != 'needs_confirmation':
        return
    automatic = {
        role.name
        for role in deployment.roles or []
        if role.name in EPD_ENGINE_ROLES
        and role_backend_field(role, 'backend_version', deployment.backend_version)
        is None
        and role_backend_field(role, 'run_command', deployment.run_command) is None
        and plan.roles[role.name].image_source == 'runner'
    }
    if not automatic or any(
        reason.code not in _ACKNOWLEDGEABLE_ARTIFACT_CODES
        or reason.role not in automatic
        for reason in candidate.reasons
        if reason.code not in _PD_ADVISORY_CODES
    ):
        return

    # A shared Auto version keeps the EC producer and consumer in lockstep.
    # A version can be retried only if every Auto role has a manifest for it.
    common = None
    for role in deployment.roles or []:
        if role.name not in automatic:
            continue
        backend = role_backend_field(role, 'backend', get_backend(deployment))
        versions = dict.fromkeys(
            runner.service_version
            for runner in runners.get(role.name, runners.get(backend, []))
        )
        common = (
            versions
            if common is None
            else {version: None for version in common if version in versions}
        )
    for version in common or ():
        if all(candidate.role_versions[role] == version for role in automatic):
            continue
        yield deployment.model_copy(
            update={
                'roles': [
                    (
                        role.model_copy(update={'backend_version': version})
                        if role.name in automatic
                        else role
                    )
                    for role in deployment.roles
                ]
            }
        )


def resolve_pd_deployment(  # noqa: C901
    deployment: ModelSpecBase,
    cluster_vendors: Set[str],
    backends: Dict[str, InferenceBackend],
    runners: Dict[str, List[Runner]],
    *,
    router_platform: Optional[str] = None,
    role_catalog: Optional[RoleImageCatalog] = None,
    router_platforms: Optional[Set[str]] = None,
    conductor_platforms: Optional[Set[str]] = None,
    catalog: Any = None,
    catalog_digest: Optional[str] = None,
    role_backends: Optional[Dict[str, InferenceBackend]] = None,
    stored: Optional[Model] = None,
    _compute_available_features: bool = True,
    _populate_previews: bool = True,
) -> PDDeploymentResolution:
    """Resolve a draft against the released catalog and already-scoped facts."""
    requested = deployment.disaggregation
    if requested is None:
        return _failed_resolution(
            'pd_required', 'Select a PD transport before resolving a deployment.'
        )
    if role_catalog is None:
        from gpustack.schemas.role_images import embedded_role_images

        role_catalog = embedded_role_images() or RoleImageCatalog(
            schema_version=1, images=[]
        )
    if catalog is None:
        catalog = load_pd_mode_catalog()
    mode = catalog.mode(requested.mode)
    router_role = find_role(deployment, 'router')
    choices = list(
        _ordered_choices(
            catalog.recipes.get(requested.mode, []), requested, router_role
        )
    )
    if not choices:
        return _failed_resolution(
            'recipe_unavailable',
            'No published recipe matches the selected topology and Router.',
        )
    vendors = {vendor.lower() for vendor in cluster_vendors}
    vendor = _resolve_vendor(mode, vendors, requested.vendor)
    allowed = _mode_vendors(mode)
    if (
        vendor
        and ((vendors and vendor not in vendors) or (allowed and vendor not in allowed))
    ) or (vendors and allowed and not vendors & allowed):
        return _failed_resolution(
            'vendor_mismatch',
            'The available accelerator vendors do not match the recipe.',
        )
    if vendor is None and len(vendors) > 1:
        return _failed_resolution(
            'multiple_vendors', 'Select one accelerator vendor for the group.'
        )
    try:
        backend_families = _pd_backend_families(backends)
        validate_roles(deployment, stored=stored, backend_families=backend_families)
    except (BadRequestException, ValueError) as exc:
        detail = getattr(exc, 'message', str(exc))
        return _failed_resolution('invalid_roles', detail, params={'detail': detail})

    digest = catalog_digest or _digest(catalog.model_dump(mode='json'))
    attempts = [
        _resolve_recipe(
            deployment,
            recipe,
            backends,
            runners,
            backend_families=backend_families,
            role_backends=role_backends or {},
            vendor=vendor,
            catalog_digest=digest,
            router_platform=router_platform,
            role_catalog=role_catalog,
            router_platforms=router_platforms,
            conductor_platforms=conductor_platforms,
        )
        for recipe in choices
    ]
    selected = next(
        (
            (candidate, plan)
            for candidate, plan in attempts
            if candidate.status == 'satisfied' and plan is not None
        ),
        None,
    )
    if (
        selected is None
        and requested.topology == 'epd'
        and requested.mode != PDModeEnum.CUSTOM
    ):
        for index, recipe in enumerate(choices):
            candidate, plan = attempts[index]
            for draft in _epd_runner_fallbacks(deployment, candidate, plan, runners):
                fallback = _resolve_recipe(
                    draft,
                    recipe,
                    backends,
                    runners,
                    backend_families=backend_families,
                    role_backends=role_backends or {},
                    vendor=vendor,
                    catalog_digest=digest,
                    router_platform=router_platform,
                    role_catalog=role_catalog,
                    router_platforms=router_platforms,
                    conductor_platforms=conductor_platforms,
                )
                if fallback[0].status == 'satisfied' and fallback[1] is not None:
                    attempts[index] = selected = fallback
                    break
            if selected is not None:
                break
    if selected is None:
        selected = next(
            (
                (candidate, plan)
                for candidate, plan in attempts
                if candidate.status == 'needs_confirmation' and plan is not None
            ),
            None,
        )
    if selected is None:
        selected = next(
            (attempt for attempt in attempts if attempt[1] is not None),
            None,
        )
    if selected is None:
        selected = next(
            (
                attempt
                for attempt in attempts
                if not any(
                    reason.code == 'feature_unavailable'
                    for reason in attempt[0].reasons
                )
            ),
            attempts[0],
        )
    candidate, plan = selected
    if plan is not None and _populate_previews:
        populate_pd_launch_previews(plan, deployment)
    available_features: List[str] = []
    if _compute_available_features and plan is not None:
        candidate_features = list(
            dict.fromkeys(name for recipe in choices for name in recipe.features)
        )
        for feature in candidate_features:
            if feature in requested.features:
                if candidate.status != 'mismatch':
                    available_features.append(feature)
                continue
            probe_deployment = deployment.model_copy(
                update={
                    'disaggregation': requested.model_copy(
                        update={'features': [*requested.features, feature]}
                    )
                }
            )
            probe = resolve_pd_deployment(
                probe_deployment,
                cluster_vendors,
                backends,
                runners,
                router_platform=router_platform,
                role_catalog=role_catalog,
                router_platforms=router_platforms,
                conductor_platforms=conductor_platforms,
                catalog=catalog,
                catalog_digest=digest,
                role_backends=role_backends,
                stored=stored,
                _compute_available_features=False,
                _populate_previews=False,
            )
            if probe.plan is not None and probe.status != 'mismatch':
                available_features.append(feature)
    from gpustack.utils.pd_router_membership import plan_membership_update_policy

    result = PDDeploymentResolution(
        status=candidate.status,
        plan=plan,
        membership_update=(
            plan_membership_update_policy(
                plan, router_role=find_role(deployment, 'router')
            )
            if plan is not None
            else None
        ),
        reasons=candidate.reasons,
        candidates=[item for item, _ in attempts],
        available_features=available_features,
    )
    return result


def _select_visible_pd_backends(
    by_scope: Dict[tuple[str, Optional[int]], InferenceBackend],
    owner_principal_id: int,
    names: Set[str],
) -> Dict[str, InferenceBackend]:
    result = {}
    for name in sorted(names):
        backend = merge_backend_definitions(
            by_scope.get((name, None)), by_scope.get((name, owner_principal_id))
        )
        if backend and (
            backend.enabled
            or backend.is_built_in
            or backend.backend_source != 'community'
        ):
            result[name] = backend
    return result


async def _visible_pd_backends(
    session: AsyncSession, owner_principal_id: int, names: Set[str]
) -> Dict[str, InferenceBackend]:
    if not names:
        return {}
    rows = await InferenceBackend.all_by_fields(
        session,
        extra_conditions=[
            col(InferenceBackend.backend_name).in_(names),
            or_(
                col(InferenceBackend.owner_principal_id).is_(None),
                col(InferenceBackend.owner_principal_id) == owner_principal_id,
            ),
        ],
    )
    by_scope = {(row.backend_name, row.owner_principal_id): row for row in rows}
    return _select_visible_pd_backends(by_scope, owner_principal_id, names)


def _worker_accelerators(workers):
    for worker in workers:
        status = worker.status
        if not status:
            continue
        architecture = status.kernel.architecture if status.kernel else None
        platform = {
            'x86_64': 'linux/amd64',
            'amd64': 'linux/amd64',
            'aarch64': 'linux/arm64',
            'arm64': 'linux/arm64',
        }.get(architecture)
        for device in status.gpu_devices or []:
            if is_gpu_in_maintenance(worker, device):
                continue
            yield worker, device, platform


def _worker_runners(
    workers: List[Worker],
    vendor: Optional[str],
    names: Set[str],
    overrides: List[RunnerOverrideEntry],
) -> Dict[str, List[Runner]]:
    catalog = {}
    coordinates = set()
    for _, device, platform in _worker_accelerators(workers):
        if vendor and (device.vendor or '').lower() != vendor:
            continue
        variant = (
            get_ascend_cann_variant(device.arch_family)
            if (device.vendor or '').lower() == 'ascend' and device.arch_family
            else None
        )
        coordinates.add((device.type, variant, platform, device.runtime_version))
    for name in names:
        runners = []
        for backend, variant, platform, runtime_version in sorted(
            coordinates, key=repr
        ):
            filters = {'service': name.lower(), 'backend': backend}
            if variant:
                filters['backend_variant'] = variant.lower()
            if platform:
                filters['platform'] = platform
            by_version = {}
            for runner in merged_runners(overrides, **filters):
                by_version.setdefault(runner.service_version, []).append(runner)
            for version_runners in by_version.values():
                runtime = pick_runtime_version(
                    {item.backend_version for item in version_runners}, runtime_version
                )
                runners.extend(
                    item for item in version_runners if item.backend_version == runtime
                )
        catalog[name] = [row for row in runners if not row.deprecated] + [
            row for row in runners if row.deprecated
        ]
    return catalog


def _workers_for_role(
    deployment: ModelSpecBase, role: RoleSpec, workers: List[Worker]
) -> List[Worker]:
    if role.name == KV_CONDUCTOR_ROLE:
        labels = role.worker_selector
    else:
        labels = (
            role.worker_selector
            if role.worker_selector is not None
            else deployment.worker_selector
        )
    selector = None
    if not role_takes_no_accelerator(deployment, role.name):
        selector = (
            role.gpu_selector
            if role.gpu_selector is not None
            else deployment.gpu_selector
        )
    gpu_ids = selector.gpu_ids if selector else None
    label_selector = getattr(selector, "label_selector", None) if selector else None
    selected_names = group_gpu_ids_by_worker(gpu_ids or [])
    matched: List[Worker] = []
    for worker in workers:
        if selected_names and worker.name not in selected_names:
            continue
        if not label_matching(labels or {}, worker.labels or {}):
            continue
        if role_takes_no_accelerator(deployment, role.name):
            matched.append(worker)
            continue
        selected_gpu_ids = set(selected_names[worker.name]) if selected_names else None
        status = getattr(worker, "status", None)
        devices = getattr(status, "gpu_devices", None) if status is not None else None
        if not devices:
            if not label_selector and (devices is None or not selected_gpu_ids):
                matched.append(worker)
            continue
        eligible = [
            gpu
            for gpu in devices
            if (
                selected_gpu_ids is None
                or (
                    getattr(gpu, "type", None)
                    and getattr(gpu, "index", None) is not None
                    and make_gpu_id(worker.name, gpu.type, gpu.index)
                    in selected_gpu_ids
                )
            )
            and not is_gpu_in_maintenance(worker, gpu)
            and (
                not label_selector
                or label_matching(label_selector, get_gpu_labels(worker, gpu))
            )
        ]
        if not eligible:
            continue
        if len(eligible) == len(devices):
            matched.append(worker)
        else:
            matched.append(copy_worker_with_gpu_devices(worker, eligible))
    return matched


def _shared_router_platform(workers: List[Worker]) -> Optional[str]:
    return next(
        (
            platform
            for platform in ('linux/amd64', 'linux/arm64')
            if workers
            and all(
                worker_matches_artifact_platform(worker, platform) for worker in workers
            )
        ),
        None,
    )


def _cpu_role_platforms(workers: List[Worker]) -> Set[str]:
    return {
        platform
        for platform in ('linux/amd64', 'linux/arm64')
        if any(worker_matches_artifact_platform(worker, platform) for worker in workers)
    }


def _execution_compatible_workers(
    workers: List[Worker], schema_version: int
) -> List[Worker]:
    return [
        worker
        for worker in workers
        if worker.worker_version
        and is_worker_version_compatible(worker.worker_version, __version__)
        and schema_version
        in (getattr(worker.status, 'pd_execution_versions', None) or [])
    ]


def _check_execution_workers(
    deployment: ModelSpecBase, result: PDDeploymentResolution, workers: List[Worker]
) -> None:
    plan = result.plan
    if plan is None:
        return
    compatible = _execution_compatible_workers(workers, plan.schema_version)
    engine_workers = [
        worker
        for worker, device, _ in _worker_accelerators(compatible)
        if (device.vendor or '').lower() == plan.vendor
    ]
    engine_roles = _engine_role_names(plan.topology)
    for name, resolved in plan.roles.items():
        pool = engine_workers if name in engine_roles else compatible
        role = find_role(deployment, name)
        if name == KV_CONDUCTOR_ROLE:
            pool = [
                worker
                for worker in pool
                if worker_matches_kv_conductor(deployment, worker)
            ]
        if role is not None:
            pool = _workers_for_role(deployment, role, pool)
        if resolved.backend_family:
            pool = [
                worker
                for worker in pool
                if worker_for_bound_engine(worker, resolved) is not None
            ]
        artifact = resolved.artifact
        platform = artifact.platform if artifact else None
        if any(worker_matches_artifact_platform(worker, platform) for worker in pool):
            continue
        if result.status == 'satisfied':
            result.status = 'needs_confirmation'
        result.reasons.append(
            PDResolutionReason(
                code='worker_unconfirmed',
                role=name,
                message=(
                    'No ready Worker in this placement has a routable IPv4 '
                    'address and supports the KV Conductor runtime and image platform.'
                    if name == KV_CONDUCTOR_ROLE
                    else 'No ready Worker in this placement supports the PD plan '
                    'schema, required features and image platform.'
                ),
            )
        )


@dataclass(frozen=True)
class PDModelProbe:
    """Pre-probed remote model facts so transactional resolution avoids network I/O."""

    image_input_checked: bool = False
    image_input_supported: Optional[bool] = None
    layout_config_checked: bool = False
    layout_config: Any = None
    fingerprint: Optional[str] = None


@dataclass
class PDResolutionContext:
    """Shared DB snapshot reused across multiple PD resolutions in one request."""

    workers_by_cluster: Dict[int, List[Worker]]
    backends_by_scope: Dict[tuple[str, Optional[int]], InferenceBackend]
    overrides: List[RunnerOverrideEntry]
    role_catalog: RoleImageCatalog
    catalog: Any = None
    catalog_digest: Optional[str] = None


def _probe_fingerprint(
    deployment: ModelSpecBase,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
) -> str:
    prefill = find_role(deployment, 'prefill')
    disaggregation = deployment.disaggregation
    document = {
        'owner_principal_id': owner_principal_id,
        'cluster_id': cluster_id,
        'source': getattr(deployment.source, 'value', deployment.source),
        'huggingface_repo_id': deployment.huggingface_repo_id,
        'huggingface_filename': deployment.huggingface_filename,
        'model_scope_model_id': deployment.model_scope_model_id,
        'model_scope_file_path': deployment.model_scope_file_path,
        'local_path': deployment.local_path,
        'env': deployment.env,
        'worker_selector': deployment.worker_selector,
        'gpu_selector': (
            deployment.gpu_selector.model_dump(mode='json')
            if deployment.gpu_selector is not None
            else None
        ),
        'disaggregation_mode': (
            getattr(disaggregation.mode, 'value', disaggregation.mode)
            if disaggregation is not None
            else None
        ),
        'disaggregation_topology': (
            disaggregation.topology if disaggregation is not None else None
        ),
        'disaggregation_vendor': (
            disaggregation.vendor if disaggregation is not None else None
        ),
        'prefill_worker_selector': prefill.worker_selector if prefill else None,
        'prefill_gpu_selector': (
            prefill.gpu_selector.model_dump(mode='json')
            if prefill and prefill.gpu_selector is not None
            else None
        ),
        'prefill_env': prefill.env if prefill else None,
    }
    return _digest(document)


def _probe_matches(
    probe: Optional[PDModelProbe],
    deployment: ModelSpecBase,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
) -> bool:
    if probe is None:
        return False
    if probe.fingerprint is None:
        return True
    return probe.fingerprint == _probe_fingerprint(
        deployment, owner_principal_id=owner_principal_id, cluster_id=cluster_id
    )


def _mode_needs_layout_probe(deployment: ModelSpecBase, catalog) -> bool:
    disaggregation = deployment.disaggregation
    if disaggregation is None:
        return False
    mode = catalog.mode(disaggregation.mode) if hasattr(catalog, 'mode') else None
    if mode is not None and mode.connector_variants:
        return True
    topology = disaggregation.topology or 'pd'
    return any(
        recipe.mode_spec.connector_variants
        for recipe in catalog.recipes.get(disaggregation.mode, [])
        if recipe.topology == topology
    )


def _required_pd_backend_names(deployment: ModelSpecBase, catalog=None) -> Set[str]:
    disaggregation = deployment.disaggregation
    if disaggregation is None:
        return set()
    engine_roles = _engine_role_names(disaggregation.topology)
    engine_names = {
        role.backend or get_backend(deployment)
        for role in deployment.roles or []
        if role.name in engine_roles
    }
    if disaggregation.topology == 'epd':
        # The image input probe reads the deployment even when all roles override it.
        engine_names.add(get_backend(deployment))
    return engine_names - {'Custom'}


async def _load_ready_cluster_workers(
    session: AsyncSession,
    *,
    cluster_id: Optional[int] = None,
    cluster_ids: Optional[Set[int]] = None,
) -> List[Worker]:
    from gpustack.scheduler.scheduler import (
        _hydrate_workers_by_ids,
        _load_light_worker_summaries,
    )
    from gpustack.server.cluster_load import session_dialect_name

    fields: Dict[str, Any] = {'state': WorkerStateEnum.READY}
    extra_conditions: List[Any] = [Worker.deleted_at.is_(None)]
    if cluster_ids is not None:
        if not cluster_ids:
            return []
        extra_conditions.append(col(Worker.cluster_id).in_(cluster_ids))
    elif cluster_id is not None:
        fields['cluster_id'] = cluster_id
    else:
        return []

    if session_dialect_name(session) is not None:
        light_workers = await _load_light_worker_summaries(
            session,
            fields=fields,
            extra_conditions=extra_conditions,
        )
        light_by_id = {
            w.id: w for w in light_workers if getattr(w, 'id', None) is not None
        }
        return await _hydrate_workers_by_ids(
            session, list(light_by_id.keys()), light_by_id=light_by_id
        )

    return await Worker.all_by_fields(
        session,
        fields,
        extra_conditions=extra_conditions,
    )


async def prepare_pd_plan_probe(
    session: AsyncSession,
    deployment: ModelSpecBase,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
) -> PDModelProbe:
    """Run any remote model config probes before acquiring a Model row lock."""
    fingerprint = _probe_fingerprint(
        deployment, owner_principal_id=owner_principal_id, cluster_id=cluster_id
    )
    disaggregation = deployment.disaggregation
    if disaggregation is None:
        return PDModelProbe(
            image_input_checked=True,
            layout_config_checked=True,
            fingerprint=fingerprint,
        )

    catalog = load_pd_mode_catalog()
    existing_image_input = epd_image_input_supported(deployment.meta)
    needs_epd_image_probe = (
        disaggregation.topology == 'epd'
        and existing_image_input is None
        and not should_skip_model_evaluation(deployment.env)
    )
    needs_layout_probe = _mode_needs_layout_probe(deployment, catalog)
    if not needs_epd_image_probe and not needs_layout_probe:
        return PDModelProbe(
            image_input_checked=True,
            image_input_supported=existing_image_input,
            layout_config_checked=True,
            layout_config=None,
            fingerprint=fingerprint,
        )

    workers = await _load_ready_cluster_workers(session, cluster_id=cluster_id)
    backends = await _visible_pd_backends(
        session, owner_principal_id, set(independent_engine_backends(deployment))
    )
    backend_families = _pd_backend_families(backends)
    image_input_supported = existing_image_input
    if needs_epd_image_probe:
        effective = await _resolve_epd_model_facts(
            deployment, workers, backend_families
        )
        image_input_supported = epd_image_input_supported(effective.meta)

    layout_config = None
    if needs_layout_probe:
        from gpustack.scheduler.scheduler import pd_layout_config
        from gpustack.schemas.model_sets import ModelSpec

        prefill_role = find_role(deployment, 'prefill')
        try:
            prefill_workers = (
                _workers_for_role(deployment, prefill_role, workers)
                if prefill_role is not None
                else []
            )
        except ValueError:
            prefill_workers = []
        mode = catalog.mode(disaggregation.mode) if hasattr(catalog, 'mode') else None
        vendors = {
            (device.vendor or '').lower()
            for _, device, _ in _worker_accelerators(workers)
        } - {''}
        vendor = (
            _resolve_vendor(mode, vendors, disaggregation.vendor)
            if mode is not None
            else None
        )
        matching_worker_names = {
            worker.name
            for worker, device, _ in _worker_accelerators(prefill_workers)
            if vendor is None or (device.vendor or '').lower() == vendor
        }
        layout_workers = [
            worker for worker in prefill_workers if worker.name in matching_worker_names
        ]
        model_spec = ModelSpec.model_validate(
            {**deployment.model_dump(), 'owner_principal_id': owner_principal_id}
        )
        layout_config = await pd_layout_config(
            model_spec, None, layout_workers, backend_families=backend_families
        )

    return PDModelProbe(
        image_input_checked=True,
        image_input_supported=image_input_supported,
        layout_config_checked=True,
        layout_config=layout_config,
        fingerprint=fingerprint,
    )


async def preload_pd_resolution_context(
    session: AsyncSession,
    items: Sequence[tuple[ModelSpecBase, int, Optional[int]]],
    *,
    catalog: Any = None,
) -> PDResolutionContext:
    """Preload workers, backends, overrides and role images once for a batch."""
    if catalog is None:
        catalog = load_pd_mode_catalog()
    catalog_digest = (
        _digest(catalog.model_dump(mode='json'))
        if hasattr(catalog, 'model_dump')
        else None
    )
    cluster_ids = {cluster_id for _, _, cluster_id in items if cluster_id is not None}
    workers_by_cluster: Dict[int, List[Worker]] = {}
    if cluster_ids:
        worker_rows = await _load_ready_cluster_workers(
            session, cluster_ids=cluster_ids
        )
        for worker in worker_rows:
            if worker.cluster_id is not None:
                workers_by_cluster.setdefault(worker.cluster_id, []).append(worker)

    backend_names: Set[str] = set()
    owner_ids: Set[int] = set()
    for deployment, owner_principal_id, _ in items:
        backend_names.update(_required_pd_backend_names(deployment, catalog))
        if owner_principal_id is not None:
            owner_ids.add(owner_principal_id)

    backends_by_scope: Dict[tuple[str, Optional[int]], InferenceBackend] = {}
    if backend_names:
        owner_condition = (
            or_(
                col(InferenceBackend.owner_principal_id).is_(None),
                col(InferenceBackend.owner_principal_id).in_(owner_ids),
            )
            if owner_ids
            else col(InferenceBackend.owner_principal_id).is_(None)
        )
        backend_rows = await InferenceBackend.all_by_fields(
            session,
            extra_conditions=[
                col(InferenceBackend.backend_name).in_(backend_names),
                owner_condition,
            ],
        )
        backends_by_scope = {
            (row.backend_name, row.owner_principal_id): row for row in backend_rows
        }

    overrides = await RunnerOverrideEntry.all_by_fields(
        session, {'owner_principal_id': None}
    )
    role_catalog = await active_role_images(session)
    return PDResolutionContext(
        workers_by_cluster=workers_by_cluster,
        backends_by_scope=backends_by_scope,
        overrides=overrides,
        role_catalog=role_catalog,
        catalog=catalog if hasattr(catalog, 'mode') else None,
        catalog_digest=catalog_digest,
    )


async def _load_resolution_workers_and_catalogs(
    session: AsyncSession,
    deployment: ModelSpecBase,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
    resolution_context: Optional[PDResolutionContext],
):
    if resolution_context is not None:
        workers = (
            resolution_context.workers_by_cluster.get(cluster_id, [])
            if cluster_id is not None
            else []
        )
    else:
        workers = await _load_ready_cluster_workers(session, cluster_id=cluster_id)
    catalog = (
        resolution_context.catalog
        if resolution_context is not None and resolution_context.catalog is not None
        else load_pd_mode_catalog()
    )
    required_backends = _required_pd_backend_names(deployment, catalog)
    if resolution_context is not None:
        backends = _select_visible_pd_backends(
            resolution_context.backends_by_scope,
            owner_principal_id,
            required_backends,
        )
        overrides = resolution_context.overrides
        role_catalog = resolution_context.role_catalog
    else:
        backends = await _visible_pd_backends(
            session, owner_principal_id, required_backends
        )
        overrides = await RunnerOverrideEntry.all_by_fields(
            session, {'owner_principal_id': None}
        )
        role_catalog = await active_role_images(session)
    return workers, catalog, backends, overrides, role_catalog


def _backend_for_role_workers(
    backend: InferenceBackend, workers: List[Worker], vendor: Optional[str]
) -> InferenceBackend:
    """Limit independent image choices to the role's accelerator partition."""
    gpu_types = {
        framework
        for _, device, _ in _worker_accelerators(workers)
        if (not vendor or (device.vendor or '').lower() == vendor)
        and (framework := (getattr(device, 'type', None) or '').strip().lower())
    }
    if not gpu_types:
        return backend
    configs = backend.version_configs.root
    compatible = {
        key: config
        for key, config in configs.items()
        if version_config_matches_worker_gpu_types(config, gpu_types)
    }
    if len(compatible) == len(configs):
        return backend
    default = backend.default_version
    if default in configs and default not in compatible:
        default = next(iter(compatible), None)
    return backend.model_copy(
        update={
            'version_configs': VersionConfigDict(root=compatible),
            'default_version': default,
        }
    )


def _collect_role_runners_and_workers(
    deployment: ModelSpecBase,
    workers: List[Worker],
    engine_roles: tuple[str, ...],
    vendor: Optional[str],
    overrides: List[RunnerOverrideEntry],
    backends: Dict[str, InferenceBackend],
):
    runners: Dict[str, List[Runner]] = {}
    role_backends: Dict[str, InferenceBackend] = {}
    router_platform = None
    router_workers = workers
    prefill_workers: List[Worker] = []
    for role in deployment.roles or []:
        if role.name not in engine_roles and role.name != 'router':
            continue
        selected = _workers_for_role(deployment, role, workers)
        if role.name == 'router':
            router_platform = _shared_router_platform(selected)
            router_workers = selected
            continue
        if role.name == 'prefill':
            prefill_workers = selected
        name = role.backend or get_backend(deployment)
        backend = backends.get(name)
        if backend and backend.backend_family:
            role_backends[role.name] = _backend_for_role_workers(
                backend, selected, vendor
            )
            # Independent versions select their own images, even when a
            # runner service happens to use the same name.
            runners[role.name] = []
            continue
        runners[role.name] = _worker_runners(
            selected, vendor, {name} - {'Custom'}, overrides
        ).get(name, [])
    return runners, role_backends, router_platform, router_workers, prefill_workers


async def load_pd_deployment_resolution(
    session: AsyncSession,
    deployment: ModelSpecBase,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
    stored: Optional[Model] = None,
    probe: Optional[PDModelProbe] = None,
    resolution_context: Optional[PDResolutionContext] = None,
    skip_remote_probes: bool = False,
    compute_available_features: bool = True,
) -> PDDeploymentResolution:
    """Resolve against a cluster and owner that the caller has authorized."""
    if deployment.disaggregation is None:
        return resolve_pd_deployment(deployment, set(), {}, {}, stored=stored)
    workers, catalog, backends, overrides, role_catalog = (
        await _load_resolution_workers_and_catalogs(
            session,
            deployment,
            owner_principal_id=owner_principal_id,
            cluster_id=cluster_id,
            resolution_context=resolution_context,
        )
    )
    vendors = {
        (device.vendor or '').lower() for _, device, _ in _worker_accelerators(workers)
    } - {''}
    disaggregation = deployment.disaggregation
    mode = catalog.mode(disaggregation.mode)
    vendor = _resolve_vendor(mode, vendors, disaggregation.vendor)
    engine_roles = _engine_role_names(disaggregation.topology)
    conductor_role = find_role(deployment, KV_CONDUCTOR_ROLE)
    try:
        runners, role_backends, router_platform, router_workers, prefill_workers = (
            _collect_role_runners_and_workers(
                deployment, workers, engine_roles, vendor, overrides, backends
            )
        )
    except ValueError as exc:
        return _failed_resolution(
            'invalid_gpu_selector', str(exc), params={'detail': str(exc)}
        )
    matched_probe = (
        probe
        if _probe_matches(
            probe,
            deployment,
            owner_principal_id=owner_principal_id,
            cluster_id=cluster_id,
        )
        else None
    )
    backend_families = _pd_backend_families(backends)
    if disaggregation.topology == "epd":
        if matched_probe is not None and matched_probe.image_input_checked:
            deployment = _apply_epd_image_input_fact(
                deployment, matched_probe.image_input_supported
            )
        elif not skip_remote_probes:
            deployment = await _resolve_epd_model_facts(
                deployment, workers, backend_families
            )
    try:
        conductor_workers = (
            _workers_for_role(deployment, conductor_role, workers)
            if conductor_role
            else workers
        )
    except ValueError as exc:
        return _failed_resolution(
            'invalid_gpu_selector', str(exc), params={'detail': str(exc)}
        )
    router_workers = _execution_compatible_workers(
        router_workers, PD_EXECUTION_SCHEMA_VERSION
    )
    conductor_workers = [
        worker
        for worker in _execution_compatible_workers(
            conductor_workers, PD_EXECUTION_SCHEMA_VERSION
        )
        if worker_matches_kv_conductor(deployment, worker)
    ]
    resolve_options: Dict[str, Any] = {}
    if resolution_context is not None and resolution_context.catalog is not None:
        resolve_options['catalog'] = resolution_context.catalog
    if resolution_context is not None and resolution_context.catalog_digest is not None:
        resolve_options['catalog_digest'] = resolution_context.catalog_digest
    result = resolve_pd_deployment(
        deployment,
        vendors,
        backends,
        runners,
        router_platform=router_platform,
        role_backends=role_backends,
        role_catalog=role_catalog,
        router_platforms=_cpu_role_platforms(router_workers) if workers else None,
        conductor_platforms=_cpu_role_platforms(conductor_workers) if workers else None,
        stored=stored,
        _compute_available_features=compute_available_features,
        **resolve_options,
    )
    layout_config = None
    if result.plan and result.plan.mode_spec.connector_variants:
        if matched_probe is not None and matched_probe.layout_config_checked:
            layout_config = matched_probe.layout_config
            _apply_frozen_model_connector(result.plan, layout_config)
        elif skip_remote_probes:
            _apply_frozen_model_connector(result.plan, None)
        else:
            layout_config = await _freeze_model_connector(
                deployment,
                result.plan,
                prefill_workers,
                owner_principal_id,
                backend_families,
            )
    if result.plan is not None:
        populate_pd_launch_previews(result.plan, deployment, model_config=layout_config)
    _check_execution_workers(deployment, result, workers)
    return result


def _apply_frozen_model_connector(plan: PDDeploymentPlan, config: Any) -> None:
    from gpustack.scheduler.scheduler import detect_pd_connector_variant

    variant = detect_pd_connector_variant(
        config, plan.roles['prefill'].backend_parameters, tokenized=True
    )
    mode = plan.mode_spec.model_copy(deep=True)
    connector = mode.connector_variants.get(
        variant, mode.connector_variants[mode.default_connector_variant]
    )
    for role in mode.roles.values():
        if (role.connector or {}).get('kv_connector') == '{{pd_connector}}':
            role.connector['kv_connector'] = connector
    plan.mode_spec = mode


async def _freeze_model_connector(
    deployment: ModelSpecBase,
    plan: PDDeploymentPlan,
    prefill_workers: List[Worker],
    owner_principal_id: int,
    backend_families: Dict[str, str],
) -> Any:
    """Resolve the recipe's layout placeholder before saving the plan."""
    from gpustack.scheduler.scheduler import pd_layout_config
    from gpustack.schemas.model_sets import ModelSpec

    matching_worker_names = {
        worker.name
        for worker, device, _ in _worker_accelerators(prefill_workers)
        if plan.vendor is None or (device.vendor or '').lower() == plan.vendor
    }
    workers = [
        worker for worker in prefill_workers if worker.name in matching_worker_names
    ]
    model = ModelSpec.model_validate(
        {**deployment.model_dump(), 'owner_principal_id': owner_principal_id}
    )
    config = await pd_layout_config(
        model, None, workers, backend_families=backend_families
    )
    _apply_frozen_model_connector(plan, config)
    return config


def _apply_epd_image_input_fact(
    deployment: ModelSpecBase, image_support: Optional[bool]
) -> ModelSpecBase:
    if epd_image_input_supported(deployment.meta) is not None or image_support is None:
        return deployment
    meta = {
        **(deployment.meta or {}),
        "input_modalities": ["image" if image_support else "text"],
    }
    return deployment.model_copy(update={"meta": meta})


async def _resolve_epd_model_facts(
    deployment: ModelSpecBase, workers: List[Worker], backend_families: Dict[str, str]
) -> ModelSpecBase:
    if epd_image_input_supported(
        deployment.meta
    ) is not None or should_skip_model_evaluation(deployment.env):
        return deployment
    from gpustack.scheduler.calculator import get_pretrained_config_with_workers

    try:
        config = await get_pretrained_config_with_workers(
            deployment,
            workers=workers,
            backend_family=get_backend_family(deployment, backend_families),
        )
    except (ValueError, OSError):
        logger.debug("E/P/D model configuration is unavailable")
        return deployment
    return _apply_epd_image_input_fact(deployment, epd_image_input_supported(config))


def _mode_vendors(mode: PDMode) -> Set[str]:
    if mode.gpu_filters is None or not mode.gpu_filters.vendor:
        return set()
    return {vendor.lower() for vendor in mode.gpu_filters.vendor}


def _fits_backend(mode: PDMode, backend: Optional[str]) -> bool:
    if not mode.backends or not backend:
        return True
    return backend in mode.backends


def _built_in_candidates(
    modes: List[PDMode], backend: Optional[str], vendor: str
) -> List[PDMode]:
    """Recipes that fit this engine on this one accelerator vendor.

    Excludes the unconstrained recipe (`custom`): it fits everything, so
    counting it would make every cell look supported and no cell look
    ambiguous.
    """
    return [
        mode
        for mode in modes
        if _mode_vendors(mode)
        and vendor in _mode_vendors(mode)
        and _fits_backend(mode, backend)
    ]


def _pick(candidates: List[PDMode]) -> Optional[PDMode]:
    if len(candidates) == 1:
        return candidates[0]
    preferred = [mode for mode in candidates if mode.preferred]
    if len(preferred) == 1:
        return preferred[0]
    # Every shipped cell has exactly one `preferred`, which a test asserts over
    # the packaged catalog -- nothing enforces it at load time, so an edit to
    # the YAML can reach here. Refusing beats picking by list order, which
    # would make the derived answer depend on how the file happens to be
    # sorted.
    logger.warning(
        "pd mode cell has %d candidates and %d preferred: %s",
        len(candidates),
        len(preferred),
        [mode.name for mode in candidates],
    )
    return None


def resolve_pd_mode(
    backend: Optional[str],
    cluster_vendors: Set[str],
    *,
    vendor: Optional[str] = None,
) -> PDModeResolution:
    """Resolve the recipe, and describe every option either way.

    `cluster_vendors` empty means unknown -- no worker has reported devices
    yet, or no cluster was picked. Nothing is narrowed on that: absence of
    evidence is not a mismatch, and scheduling will judge later.

    `vendor` is the caller's explicit accelerator choice, which is both the
    tie-break for a mixed cluster and a placement constraint on the group.
    """
    modes = get_pd_modes()
    cluster_vendors = {v.lower() for v in cluster_vendors if v}
    chosen = vendor.lower() if vendor else None

    if chosen and cluster_vendors and chosen not in cluster_vendors:
        return _resolution(
            modes,
            backend,
            # What the cluster actually has, not an empty set: `_resolution`
            # reads empty as "unconstrained" and would mark every
            # vendor-specific recipe eligible on the same response that says
            # the requested vendor is absent -- and admission would then accept
            # a mode no worker can run. Naming the real vendors makes the
            # recipes for them eligible, the rest not, and leaves `custom`
            # eligible as it must be.
            effective_vendors=cluster_vendors,
            cluster_vendors=cluster_vendors,
            mode=None,
            resolved_vendor=None,
            candidate_vendors=[],
            unresolved_reason=(
                f"This cluster reports no {chosen} accelerator "
                f"(it has: {', '.join(sorted(cluster_vendors))})."
            ),
            unresolved_code=PDModeUnresolvedCode.VENDOR_NOT_IN_CLUSTER,
            unresolved_params={
                "vendor": chosen,
                "vendors": ", ".join(sorted(cluster_vendors)),
            },
        )

    search_vendors = {chosen} if chosen else cluster_vendors

    # Unknown accelerators: describe the catalog, decide nothing.
    if not search_vendors:
        return _resolution(
            modes,
            backend,
            effective_vendors=set(),
            cluster_vendors=cluster_vendors,
            mode=None,
            resolved_vendor=None,
            candidate_vendors=[],
            unresolved_reason=(
                "The cluster's accelerators are not known yet, so the recipe "
                "cannot be derived."
            ),
            unresolved_code=PDModeUnresolvedCode.VENDORS_UNKNOWN,
        )

    per_vendor: Dict[str, List[PDMode]] = {
        v: _built_in_candidates(modes, backend, v) for v in sorted(search_vendors)
    }
    candidate_vendors = [v for v, found in per_vendor.items() if found]

    if not candidate_vendors:
        return _resolution(
            modes,
            backend,
            effective_vendors=search_vendors,
            cluster_vendors=cluster_vendors,
            mode=None,
            resolved_vendor=chosen,
            candidate_vendors=[],
            unresolved_reason=(
                f"No built-in recipe covers {backend or 'this engine'} on "
                f"{', '.join(sorted(search_vendors))}. Use pd mode 'custom' "
                f"to supply the connection parameters yourself."
            ),
            unresolved_code=PDModeUnresolvedCode.NO_BUILT_IN_RECIPE,
            unresolved_params={
                # The engine is a field the user filled in, so naming it beats
                # "this engine" -- but it is genuinely optional on the request,
                # and an empty string here would render as a hole in the
                # sentence. The client substitutes its own wording for "".
                "backend": backend or "",
                "vendors": ", ".join(sorted(search_vendors)),
            },
        )

    if len(candidate_vendors) > 1:
        # Deliberately no tie-break. See rule 3 in the module docstring.
        return _resolution(
            modes,
            backend,
            effective_vendors=search_vendors,
            cluster_vendors=cluster_vendors,
            mode=None,
            resolved_vendor=None,
            candidate_vendors=candidate_vendors,
            unresolved_reason=(
                "This cluster has more than one accelerator vendor that could "
                f"host the group ({', '.join(candidate_vendors)}), and a PD "
                "group cannot span vendors. Pick one."
            ),
            unresolved_code=PDModeUnresolvedCode.MULTIPLE_VENDORS,
            unresolved_params={"vendors": ", ".join(candidate_vendors)},
        )

    resolved_vendor = candidate_vendors[0]
    picked = _pick(per_vendor[resolved_vendor])
    return _resolution(
        modes,
        backend,
        effective_vendors={resolved_vendor},
        cluster_vendors=cluster_vendors,
        mode=picked.name if picked else None,
        resolved_vendor=resolved_vendor,
        candidate_vendors=candidate_vendors,
        unresolved_reason=(
            None if picked else "Several recipes fit and none is marked preferred."
        ),
        unresolved_code=(None if picked else PDModeUnresolvedCode.NO_PREFERRED_RECIPE),
    )


def _resolution(
    modes: List[PDMode],
    backend: Optional[str],
    *,
    effective_vendors: Set[str],
    cluster_vendors: Set[str],
    mode: Optional[str],
    resolved_vendor: Optional[str],
    candidate_vendors: List[str],
    unresolved_reason: Optional[str],
    unresolved_code: Optional[PDModeUnresolvedCode] = None,
    unresolved_params: Optional[Dict[str, str]] = None,
) -> PDModeResolution:
    """Attach the per-option verdicts to a decision already made.

    Ineligible options are described, not dropped: an option the user cannot
    pick still says the capability exists and what it would take to reach it.
    """
    options = []
    for entry in modes:
        wanted = _mode_vendors(entry)
        backend_ok = _fits_backend(entry, backend)
        vendor_ok = (
            not wanted or not effective_vendors or bool(wanted & effective_vendors)
        )

        # The prose and the code say the same thing, and both are sent: the
        # code is what a localized client renders, the prose is what an older
        # one falls back to and what a log reads. Assembling the params here
        # rather than shipping raw lists keeps "how a list of engines reads"
        # in one place instead of in every client.
        reason = None
        code = None
        params = None
        if not backend_ok:
            targets = " / ".join(entry.backends)
            reason = (
                f"Requires {targets}; the selected engine "
                f"is {backend}. Mixing engines across roles needs pd mode "
                f"'custom'."
            )
            code = PDModeIneligibleCode.BACKEND_MISMATCH
            # `backend` may be None when the caller has not picked one yet;
            # the half-sentence that replaces it is the client's to word, so
            # an empty string is sent rather than a server-side "this engine".
            params = {"targets": targets, "backend": backend or ""}
        elif not vendor_ok:
            required = " / ".join(sorted(wanted))
            present = ", ".join(sorted(effective_vendors))
            reason = (
                f"Requires {required} accelerators; "
                f"{'the chosen partition has' if resolved_vendor else 'this cluster reports'} "
                f"{present}."
            )
            code = PDModeIneligibleCode.VENDOR_MISMATCH
            params = {
                "runtime": required,
                "vendors": present,
                # Which of the two sentences to use. A partition was chosen
                # explicitly; without one the statement is about the cluster.
                "scope": "partition" if resolved_vendor else "cluster",
            }

        options.append(
            PDModeEligibility(
                name=entry.name,
                eligible=backend_ok and vendor_ok,
                recommended=entry.name == mode,
                ineligible_reason=reason,
                ineligible_code=code,
                ineligible_params=params,
            )
        )

    return PDModeResolution(
        mode=mode,
        vendor=resolved_vendor,
        unresolved_reason=unresolved_reason,
        unresolved_code=unresolved_code,
        unresolved_params=unresolved_params,
        candidate_vendors=candidate_vendors,
        cluster_vendors=sorted(cluster_vendors),
        options=options,
    )
