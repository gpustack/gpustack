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

import hashlib
import hmac
import json
import logging
import re
import time
from typing import Dict, Iterator, List, Optional, Set

from gpustack_runner.runner import Runner
from gpustack_runtime.detector.ascend import get_ascend_cann_variant
from sqlmodel import col, or_
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import __version__
from gpustack.api.exceptions import BadRequestException
from gpustack.config.config import get_global_config
from gpustack.policies.worker_filters.label_matching_filter import label_matching
from gpustack.scheduler.pd_artifact_platform import worker_matches_artifact_platform
from gpustack.schemas.inference_backend import (
    InferenceBackend,
    SGLANG_ROUTER_PROGRAMS,
    is_sglang_router_family,
)
from gpustack.schemas.models import (
    ModelSpecBase,
    PDCommitContext,
    PDModeEnum,
    RoleSpec,
    find_role,
    get_backend,
    role_backend_field,
)
from gpustack.schemas.pd_modes import PDMode, PDRecipe, PDRecipeRevision
from gpustack.schemas.runner_source import RunnerOverrideEntry, merged_runners
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.pd_mode_catalog import (
    get_pd_modes,
    load_pd_mode_catalog,
    related_pd_verifications,
)
from gpustack.server.pd_recipe_features import apply_pd_recipe_features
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
)
from gpustack.server.pd_role_resolution import (
    connector_dependencies_confirmed,
    finalize_vllm_event_prefill,
    resolve_engine_role,
    resolve_router_role,
)
from gpustack.utils.inference_backend import merge_backend_definitions
from gpustack.utils.gpu import group_gpu_ids_by_worker
from gpustack.utils.envs import should_skip_model_evaluation
from gpustack.utils.pd_router_launch import (
    NATIVE_VLLM_ROUTER_IMAGE,
    NATIVE_VLLM_ROUTER_VERSION,
    is_native_vllm_router_selection,
)
from gpustack.utils.version import (
    is_worker_version_compatible,
    pick_runtime_version,
    version_in_range,
)
from gpustack.validation.pd.effective import PDRoleConflict, argument_groups
from gpustack.validation.pd.pairing import (
    epd_image_input_supported,
    validate_role_pairing,
)
from gpustack.validation.pd.roles import (
    EPD_ENGINE_ROLES,
    validate_roles,
)

logger = logging.getLogger(__name__)

_TOKEN_TTL_SECONDS = 15 * 60

_PD_ADVISORY_CODES = {
    'image_input_unsupported',
    'image_input_unconfirmed',
    'router_compatibility_declared',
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


def _preview_signature(
    expires: int,
    deployment: ModelSpecBase,
    plan: PDDeploymentPlan,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
    model_id: Optional[int],
    context: Optional[PDCommitContext],
) -> str:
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
    )
    return hmac.compare_digest(signature, expected)


def _failed_resolution(code: str, message: str) -> PDDeploymentResolution:
    return PDDeploymentResolution(
        status='mismatch', reasons=[PDResolutionReason(code=code, message=message)]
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
    match = (
        version_in_range(version, constraint) if verified_version and version else None
    )
    if match is False:
        raise PDRoleConflict(
            'version_mismatch',
            f"Version {version!r} does not satisfy {constraint!r}.",
            role,
            'backend_version',
        )
    if match is None:
        return PDResolutionReason(
            code='version_unconfirmed',
            role=role,
            message=f'Confirm the image program version satisfies {constraint}.',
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
        flag.lstrip("-")
        for flag, _ in argument_groups(
            [*(role.entrypoint or []), *role.backend_parameters]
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


def _check_engine_requirements(recipe, revision, name, role, issues) -> None:
    if '--no-disable-hybrid-kv-cache-manager' in role.required_args and any(
        flag == '--disable-hybrid-kv-cache-manager'
        for flag, _ in argument_groups(role.backend_parameters)
    ):
        raise PDRoleConflict(
            'hybrid_cache_manager_required',
            'This recipe revision requires the hybrid KV-cache manager to remain enabled.',
            name,
            'backend_parameters',
        )
    if recipe.router == "MindIE-Motor":
        from gpustack.utils.motor_parameters import validate_motor_engine_parameters

        validate_motor_engine_parameters(role.backend_parameters)
    transport = revision.mode_spec.transport
    ec_transport = "Mooncake"
    if revision.mode_spec.name == "vllm-ascend-mooncake":
        transport = ec_transport = "Ascend Mooncake"
    if name != "encoder":
        _check_connector_dependency(name, role, transport, issues)
    if (
        recipe.topology == "epd"
        and revision.mode_spec.name.startswith("vllm-")
        and (name == "encoder" or (name == "prefill" and transport != ec_transport))
    ):
        _check_connector_dependency(name, role, ec_transport, issues)


def _check_required_manifests(
    revision: PDRecipeRevision, roles: Dict[str, PDResolvedRole]
) -> None:
    for name, manifest in revision.required_manifests.items():
        artifact = roles[name].artifact
        if artifact is None or artifact.manifest_digest != manifest:
            raise PDRoleConflict(
                'required_image_manifest_mismatch',
                f'This recipe revision requires a verified platform image manifest {manifest}.',
                name,
                'image_name',
            )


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


def _resolve_revision(
    deployment: ModelSpecBase,
    recipe: PDRecipe,
    revision: PDRecipeRevision,
    backends: Dict[str, InferenceBackend],
    runners: Dict[str, List[Runner]],
    *,
    vendor: Optional[str],
    catalog_digest: str,
    router_platform: Optional[str] = None,
):
    candidate = PDDeploymentCandidate(
        router=recipe.router, recipe_revision=revision.revision, status='satisfied'
    )
    router_role = find_role(deployment, 'router') or RoleSpec(name='router')
    if is_sglang_router_family(router_role.backend):
        # The family is saved as user intent. The selected recipe owns the executable.
        router_role = router_role.model_copy(update={'backend': None})
    issues = candidate.reasons
    roles = {}
    known_versions = {}
    try:
        features = deployment.disaggregation.features
        if unknown := set(features) - revision.features.keys():
            raise PDRoleConflict(
                'feature_unavailable',
                f'Features are unavailable in this recipe revision: {sorted(unknown)}.',
                'router',
                'features',
            )
        revision = revision.model_copy(
            update={'mode_spec': apply_pd_recipe_features(revision, features)}
        )
        for name in _engine_role_names(recipe.topology):
            role = find_role(deployment, name)
            result, version_known = resolve_engine_role(
                deployment, role, revision, backends, runners
            )
            if (
                recipe.topology == "epd"
                and name == "encoder"
                and revision.mode_spec.name.startswith("vllm-")
            ):
                _default_encoder_parallelism(deployment, role, result)
            roles[name] = result
            known_versions[name] = version_known
            candidate.role_versions[name] = result.backend_version
            if revision.mode_spec.backends and result.backend not in (
                *revision.mode_spec.backends,
                'Custom',
            ):
                raise PDRoleConflict(
                    'backend_mismatch',
                    'Selected engine does not support this transport.',
                    name,
                )
            requirement = (
                revision.requires.get(name) or revision.mode_spec.backend_versions
            )
            reason = _check_version(
                name, result.backend_version, requirement, version_known
            )
            if reason:
                issues.append(reason)
            _check_engine_requirements(recipe, revision, name, result, issues)
        router, upstream = resolve_router_role(
            deployment,
            router_role,
            revision,
            recipe.router,
            backends,
            roles['prefill'],
            worker_platform=router_platform,
        )
        roles['router'] = router
        revision = finalize_vllm_event_prefill(
            revision,
            find_role(deployment, 'prefill'),
            roles['prefill'],
            router,
            version_known=known_versions['prefill'],
        )
        candidate.role_versions['router'] = router.backend_version
        reason = _check_version(
            'router',
            upstream,
            revision.requires.get('router'),
            router.image_source != 'role',
        )
        if reason:
            issues.append(reason)
        _check_required_manifests(revision, roles)
        from gpustack.server.pd_recipe_features import resolve_motor_conductor
        from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE

        resolve_motor_conductor(
            revision,
            features,
            roles,
            deployment,
            find_role(deployment, KV_CONDUCTOR_ROLE),
            backends,
        )
        if KV_CONDUCTOR_ROLE in roles:
            candidate.role_versions[KV_CONDUCTOR_ROLE] = roles[
                KV_CONDUCTOR_ROLE
            ].backend_version
        _validate_feature_capabilities(revision, features, roles)
        _validate_resolved_pairing(deployment, roles)
        if recipe.topology == 'epd' and (
            advisory := _epd_image_input_advisory(deployment.meta)
        ):
            issues.append(advisory)
    except PDRoleConflict as exc:
        candidate.status = 'mismatch'
        issues.insert(0, exc.reason)
        return candidate, None
    except (BadRequestException, ValueError) as exc:
        candidate.status = 'mismatch'
        issues.insert(
            0,
            PDResolutionReason(
                code='invalid_configuration', message=getattr(exc, 'message', str(exc))
            ),
        )
        return candidate, None

    _describe_artifacts(roles, recipe, features, issues)
    if any(reason.code not in _PD_ADVISORY_CODES for reason in issues):
        candidate.status = 'needs_confirmation'
    if any(role.artifact is None for role in roles.values()):
        return candidate, None
    return candidate, PDDeploymentPlan(
        mode=revision.mode_spec.name,
        topology=recipe.topology,
        recipe_revision=revision.revision,
        router=recipe.router,
        vendor=vendor,
        features=deployment.disaggregation.features,
        catalog_digest=catalog_digest,
        mode_spec=revision.mode_spec,
        roles=roles,
    )


def _has_explicit_pull_reference(role: PDResolvedRole) -> bool:
    if role.artifact is None:
        return False
    image = role.artifact.image_name
    if re.search(r"\s", image):
        return False
    repository, separator, digest = image.partition("@")
    if separator:
        return bool(repository and re.fullmatch(r"sha256:[0-9a-f]{64}", digest))
    name, _, tag = image.rsplit("/", 1)[-1].partition(":")
    return bool(name and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", tag))


def resolution_can_commit(resolution: PDDeploymentResolution) -> bool:
    """Permit plans whose only unknowns an operator can explicitly confirm."""
    plan = resolution.plan
    if plan is None:
        return False
    if resolution.status == 'satisfied':
        return True
    if resolution.status != 'needs_confirmation':
        return False
    reasons = [
        reason for reason in resolution.reasons if reason.code not in _PD_ADVISORY_CODES
    ]
    if not reasons:
        return False
    for reason in reasons:
        resolved = plan.roles.get(reason.role or '')
        if (
            reason.code not in _ACKNOWLEDGEABLE_ARTIFACT_CODES
            or resolved is None
            or not _has_explicit_pull_reference(resolved)
        ):
            return False
    return True


def _describe_artifacts(roles, recipe, features, issues) -> None:
    router = roles["router"]
    declared_router = (
        (recipe.topology == "pd" or recipe.router == "SGLang Model Gateway")
        and not features
        and router.backend != recipe.router
        and router.image_source == "backend_version"
        and _has_explicit_pull_reference(router)
    )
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
    for name, role in roles.items():
        if role.artifact is None:
            issues.append(
                PDResolutionReason(
                    code='image_unresolved',
                    role=name,
                    message='No image was resolved for this role.',
                )
            )
        elif (
            not role.artifact.manifest_digest
            and not (
                name == 'router'
                and role.bundle
                and role.bundle.version == NATIVE_VLLM_ROUTER_VERSION
                and role.bundle.launch_mode == 'native_binary'
                and role.artifact.image_name.removeprefix('docker.io/')
                == NATIVE_VLLM_ROUTER_IMAGE
            )
            and not (name == "router" and declared_router)
            and not (recipe.router == "Custom" and _has_explicit_pull_reference(role))
        ):
            issues.append(
                PDResolutionReason(
                    code='image_identity_unconfirmed',
                    role=name,
                    message='The image reference has no confirmed platform manifest digest.',
                )
            )
    if declared_router:
        issues.append(
            PDResolutionReason(
                code="router_compatibility_declared",
                role="router",
                message="Router compatibility is based on the backend author's declaration.",
            )
        )
    elif (
        recipe.router != 'Custom'
        and not packaged_vllm_launcher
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
        raise PDRoleConflict(
            'connector_dependency_missing',
            f'The probed image is missing the required {transport} package.',
            name,
        )
    if confirmed is None:
        issues.append(
            PDResolutionReason(
                code='connector_dependency_unconfirmed',
                role=name,
                message=f'Confirm that the image provides the {transport} package.',
            )
        )


def _validate_feature_capabilities(revision, features, roles) -> None:
    for feature in features:
        for name, requirement in revision.features[feature].requires.roles.items():
            missing = set(requirement.capabilities) - set(roles[name].capabilities)
            if missing:
                raise PDRoleConflict(
                    'feature_capability_unavailable',
                    f'Feature {feature!r} needs capabilities {sorted(missing)} '
                    f'on role {name!r}.',
                    name,
                    feature,
                )


def _validate_resolved_pairing(deployment, roles) -> None:
    projected = [
        role.model_copy(
            update={
                'backend_parameters': roles[role.name].backend_parameters,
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
    validate_role_pairing(deployment.model_copy(update={'roles': projected}))


def _ordered_choices(choices, requested, router_role):
    recipes = [
        recipe for recipe in choices if recipe.topology == (requested.topology or 'pd')
    ]
    if router_role and is_sglang_router_family(router_role.backend):
        recipes = [
            recipe for recipe in recipes if recipe.router in SGLANG_ROUTER_PROGRAMS
        ]
    elif router_role and router_role.backend and router_role.backend != 'Custom':
        exact = [recipe for recipe in recipes if recipe.router == router_role.backend]
        if exact:
            recipes = exact
    for recipe in sorted(
        recipes,
        key=lambda item: (item.router != 'sgl-router', not item.default, item.router),
    ):
        for revision in reversed(recipe.revisions):
            if requested.recipe_revision is not None:
                if (
                    revision.revision == requested.recipe_revision
                    and revision.status != 'archived'
                ):
                    yield recipe, revision
            elif revision.status == 'active' and revision.auto_select:
                yield recipe, revision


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
            if getattr(runner, 'image_manifest_digest', None)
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
) -> PDDeploymentResolution:
    """Resolve a draft against the released catalog and already-scoped facts."""
    requested = deployment.disaggregation
    if requested is None:
        return _failed_resolution(
            'pd_required', 'Select a PD transport before resolving a deployment.'
        )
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
            'No published recipe matches the selected topology and revision.',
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
        validate_roles(
            deployment,
            router_backend=(
                backends.get(router_role.backend)
                if router_role and not is_native_vllm_router_selection(router_role)
                else None
            ),
        )
    except (BadRequestException, ValueError) as exc:
        return _failed_resolution('invalid_roles', getattr(exc, 'message', str(exc)))

    digest = _digest(catalog.model_dump(mode='json'))
    attempts = [
        _resolve_revision(
            deployment,
            recipe,
            revision,
            backends,
            runners,
            vendor=vendor,
            catalog_digest=digest,
            router_platform=router_platform,
        )
        for recipe, revision in choices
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
        for index, (recipe, revision) in enumerate(choices):
            candidate, plan = attempts[index]
            for draft in _epd_runner_fallbacks(deployment, candidate, plan, runners):
                fallback = _resolve_revision(
                    draft,
                    recipe,
                    revision,
                    backends,
                    runners,
                    vendor=vendor,
                    catalog_digest=digest,
                    router_platform=router_platform,
                )
                if fallback[0].status == 'satisfied' and fallback[1] is not None:
                    attempts[index] = selected = fallback
                    break
            if selected is not None:
                break
    selected = selected or next(
        (attempt for attempt in attempts if attempt[1] is not None), None
    )
    candidate, plan = selected or next(
        (attempt for attempt in attempts if attempt[0].status != 'mismatch'),
        attempts[0],
    )
    return PDDeploymentResolution(
        status=candidate.status,
        plan=plan,
        reasons=candidate.reasons,
        candidates=[item for item, _ in attempts],
        related_verifications=related_pd_verifications(plan) if plan else [],
    )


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
    if role.name == 'kv-conductor':
        labels, selector = role.worker_selector, None
    else:
        labels = (
            role.worker_selector
            if role.worker_selector is not None
            else deployment.worker_selector
        )
        selector = (
            role.gpu_selector
            if role.gpu_selector is not None
            else deployment.gpu_selector
        )
    gpu_ids = selector.gpu_ids if selector else None
    selected_names = group_gpu_ids_by_worker(gpu_ids or [])
    return [
        worker
        for worker in workers
        if (not selected_names or worker.name in selected_names)
        and label_matching(labels or {}, worker.labels or {})
    ]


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


def _check_execution_workers(
    deployment: ModelSpecBase, result: PDDeploymentResolution, workers: List[Worker]
) -> None:
    plan = result.plan
    if plan is None:
        return
    compatible = [
        worker
        for worker in workers
        if worker.worker_version
        and is_worker_version_compatible(worker.worker_version, __version__)
        and plan.schema_version
        in (getattr(worker.status, 'pd_execution_versions', None) or [])
    ]
    engine_workers = [
        worker
        for worker, device, _ in _worker_accelerators(compatible)
        if (device.vendor or '').lower() == plan.vendor
    ]
    engine_roles = _engine_role_names(plan.topology)
    for name, resolved in plan.roles.items():
        pool = engine_workers if name in engine_roles else compatible
        role = find_role(deployment, name)
        if role is not None:
            if name == 'kv-conductor':
                from gpustack.schemas.workers import PD_CONFIGURED_KV_CONDUCTOR
                from gpustack.utils.motor_kv_conductor import kv_conductor_host

                pool = [
                    worker
                    for worker in pool
                    if kv_conductor_host(getattr(worker, 'ip', None))
                    and PD_CONFIGURED_KV_CONDUCTOR
                    in (getattr(worker.status, 'pd_execution_features', None) or [])
                ]
            pool = _workers_for_role(deployment, role, pool)
        artifact = resolved.artifact
        platform = artifact.platform if artifact else None
        if any(worker_matches_artifact_platform(worker, platform) for worker in pool):
            continue
        result.status = 'needs_confirmation'
        result.reasons.append(
            PDResolutionReason(
                code='worker_unconfirmed',
                role=name,
                message=(
                    'No ready Worker in this placement supports configured KV '
                    'Conductor and its image platform.'
                    if name == 'kv-conductor' and role is not None
                    else 'No ready Worker in this placement supports the PD plan '
                    'schema and image platform.'
                ),
            )
        )


async def load_pd_deployment_resolution(
    session: AsyncSession,
    deployment: ModelSpecBase,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
) -> PDDeploymentResolution:
    """Resolve against a cluster and owner that the caller has authorized."""
    if deployment.disaggregation is None:
        return resolve_pd_deployment(deployment, set(), {}, {})
    workers = (
        await Worker.all_by_fields(
            session,
            {'cluster_id': cluster_id, 'state': WorkerStateEnum.READY},
            extra_conditions=[Worker.deleted_at.is_(None)],
        )
        if cluster_id is not None
        else []
    )
    vendors = {
        (device.vendor or '').lower() for _, device, _ in _worker_accelerators(workers)
    } - {''}
    disaggregation = deployment.disaggregation
    catalog = load_pd_mode_catalog()
    mode = catalog.mode(disaggregation.mode)
    vendor = _resolve_vendor(mode, vendors, disaggregation.vendor)
    engine_roles = _engine_role_names(disaggregation.topology)
    engine_names = {
        role.backend or get_backend(deployment)
        for role in deployment.roles or []
        if role.name in engine_roles
    }
    router_names = {
        recipe.router for recipe in catalog.recipes.get(disaggregation.mode, [])
    } - {'Custom'}
    router_role = find_role(deployment, 'router')
    conductor_role = find_role(deployment, 'kv-conductor')
    if conductor_role and conductor_role.backend != 'Custom':
        from gpustack.schemas.inference_backend import KV_CONDUCTOR_BACKEND

        router_names.add(conductor_role.backend or KV_CONDUCTOR_BACKEND)
    if (
        router_role
        and router_role.backend
        and router_role.backend != 'Custom'
        and not is_sglang_router_family(router_role.backend)
    ):
        router_names.add(router_role.backend)
    backends = await _visible_pd_backends(
        session, owner_principal_id, (engine_names - {'Custom'}) | router_names
    )
    overrides = (
        await RunnerOverrideEntry.all_by_fields(session, {'owner_principal_id': None})
        if workers
        else []
    )
    runners = {}
    router_platform = None
    prefill_workers = []
    for role in deployment.roles or []:
        if role.name not in engine_roles and role.name != 'router':
            continue
        try:
            selected = _workers_for_role(deployment, role, workers)
        except ValueError as exc:
            return _failed_resolution('invalid_gpu_selector', str(exc))
        if role.name == 'router':
            router_platform = _shared_router_platform(selected)
            continue
        if role.name == 'prefill':
            prefill_workers = selected
        name = role.backend or get_backend(deployment)
        runners[role.name] = _worker_runners(
            selected, vendor, {name} - {'Custom'}, overrides
        ).get(name, [])
    if disaggregation.topology == "epd":
        deployment = await _resolve_epd_model_facts(deployment, workers)
    result = resolve_pd_deployment(
        deployment, vendors, backends, runners, router_platform=router_platform
    )
    if result.plan and result.plan.mode_spec.connector_variants:
        await _freeze_model_connector(
            deployment, result.plan, prefill_workers, owner_principal_id
        )
    _check_execution_workers(deployment, result, workers)
    return result


async def _freeze_model_connector(
    deployment: ModelSpecBase,
    plan: PDDeploymentPlan,
    prefill_workers: List[Worker],
    owner_principal_id: int,
) -> None:
    """Resolve the recipe's layout placeholder before saving the plan."""
    from gpustack.scheduler.scheduler import (
        detect_pd_connector_variant,
        pd_layout_config,
    )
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
    config = await pd_layout_config(model, None, workers)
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


async def _resolve_epd_model_facts(
    deployment: ModelSpecBase, workers: List[Worker]
) -> ModelSpecBase:
    if epd_image_input_supported(
        deployment.meta
    ) is not None or should_skip_model_evaluation(deployment.env):
        return deployment
    from gpustack.scheduler.calculator import get_pretrained_config_with_workers

    try:
        config = await get_pretrained_config_with_workers(deployment, workers=workers)
    except (ValueError, OSError):
        logger.debug("E/P/D model configuration is unavailable")
        return deployment
    image_support = epd_image_input_supported(config)
    if image_support is None:
        return deployment
    meta = {
        **(deployment.meta or {}),
        "input_modalities": ["image" if image_support else "text"],
    }
    return deployment.model_copy(update={"meta": meta})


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
