"""Apply named changes to a fresh copy of a recipe's launch declarations."""

from typing import Dict, List, Optional, Set

from gpustack.schemas.models import ModelSpecBase, RoleSpec
from gpustack.schemas.pd_mode_resolution import PDResolutionReason, PDResolvedRole
from gpustack.schemas.pd_modes import (
    PDFeatureWhenClause,
    PDMode,
    PDRecipe,
    iter_placeholders,
)
from gpustack.schemas.role_images import (
    EngineCoordinate,
    NoCompatibleRoleImage,
    RoleImage,
    RoleImageCatalog,
    RoleImageSelection,
)
from gpustack.server.pd.conductor_resolution import (
    configured_conductor_plan,
    validate_conductor_role_inputs,
)
from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_PROGRAM, KV_CONDUCTOR_ROLE
from gpustack.utils.version import version_in_range
from gpustack.validation.pd.effective import PDRoleConflict, argument_groups

_PROTECTED_FLAGS = {
    '--disaggregation-mode',
    '--disaggregation-transfer-backend',
    '--kv-transfer-config',
    '--pd-disaggregation',
    '--vllm-pd-disaggregation',
    '--kv-connector',
    '--host',
    '--port',
}

PD_FEATURE_CAPABILITIES = frozenset(
    {
        'kv_events',
        'kv_event_discovery',
        'kv_event_routing',
        'conductor_query',
        'kv_index',
        'metrics',
        'models_endpoint',
    }
)


def _named_items(field: str, values) -> dict:
    if field in ('args', 'connection_args'):
        groups = argument_groups(values)
        named = dict(groups)
        if len(groups) != len(named):
            raise ValueError(f'feature {field} cannot target repeated options')
        return named
    if field == 'ports':
        return {item['name']: item for item in values}
    return dict(values)


def _serialize_items(field: str, items: dict):
    if field in ('args', 'connection_args'):
        return [token for group in items.values() for token in group]
    if field == 'ports':
        return list(items.values())
    return items


def _remove_items(field: str, items: dict, removal: List[str], protected: set) -> None:
    for name in removal:
        if name not in items:
            raise ValueError(f'feature cannot remove undeclared {field} entry {name!r}')
        if (field in ('args', 'connection_args') and name in protected) or (
            field in ('args', 'connection_args', 'env')
            and any(iter_placeholders(items[name]))
        ):
            raise ValueError(f'feature cannot remove platform setting {name!r}')
        del items[name]


def _add_items(field: str, items: dict, addition, protected: set) -> None:
    added = _named_items(field, addition)
    conflicts = added.keys() & items.keys()
    if field in ('args', 'connection_args'):
        conflicts |= added.keys() & protected
        if len(added) != len(argument_groups(addition)) or '' in added:
            raise ValueError(f'feature {field} must contain unique named options')
    if field == 'ports' and len(added) != len(addition):
        raise ValueError('feature ports must have unique names')
    if conflicts:
        raise ValueError(
            f'feature cannot overwrite {field} entries {sorted(conflicts)}'
        )
    items.update(added)


def _apply_role_changes(
    mode: dict,
    protected: set,
    blocks: list,
) -> Set[str]:
    roles = {**mode['roles'], 'router': mode['router']}
    changed_roles: Set[str] = set()
    for operation, apply in [('remove', _remove_items), ('add', _add_items)]:
        for name, block in blocks:
            for role, changes in getattr(block, operation).roles.items():
                target = roles.get(role)
                if target is None:
                    raise ValueError(f'feature {name!r} names undeclared role {role!r}')
                for field in changes.model_fields_set:
                    entries = getattr(changes, field)
                    if field not in target:
                        raise ValueError(
                            f'feature {name!r} cannot set {field} on {role!r}'
                        )
                    items = _named_items(field, target[field])
                    apply(
                        field,
                        items,
                        (
                            entries
                            if operation == 'remove'
                            else changes.model_dump()[field]
                        ),
                        protected,
                    )
                    target[field] = _serialize_items(field, items)
                    if field == 'connection_args':
                        target['command'] = []
                    changed_roles.add(role)
    return changed_roles


def _when_clause_matches(
    clause: PDFeatureWhenClause,
    *,
    router_flags: Optional[Set[str]] = None,
    role_versions: Optional[Dict[str, Optional[str]]] = None,
) -> bool:
    cond = clause.condition
    if cond.router_flags:
        if not router_flags or not (set(cond.router_flags) <= router_flags):
            return False
    if cond.versions:
        if not role_versions:
            return False
        for role_name, version_range in cond.versions.items():
            ver = role_versions.get(role_name)
            if not ver or version_in_range(ver, version_range) is not True:
                return False
    return True


def _protected_router_flags(mode_spec: PDMode) -> set:
    router = mode_spec.router
    if router is None:
        return set(_PROTECTED_FLAGS)
    return (
        _PROTECTED_FLAGS
        | set(router.platform_owned_flags)
        | set(router.membership_api.requires_args)
    )


def apply_pd_recipe_features(
    recipe: PDRecipe,
    features: List[str],
    *,
    router_flags: Optional[Set[str]] = None,
    role_versions: Optional[Dict[str, Optional[str]]] = None,
    apply_all_when: bool = False,
) -> PDMode:
    """Apply all removals before additions and revalidate the result."""
    if not features:
        return recipe.mode_spec
    if len(features) != len(set(features)):
        raise ValueError('feature names must be unique')
    unknown = set(features) - recipe.features.keys()
    if unknown:
        raise ValueError(f'unknown features {sorted(unknown)}')

    mode = recipe.mode_spec.model_dump()
    protected = _protected_router_flags(recipe.mode_spec)
    blocks = [(name, recipe.features[name]) for name in features]
    for name in features:
        for clause in recipe.features[name].when:
            if apply_all_when or (
                (router_flags is not None or role_versions is not None)
                and _when_clause_matches(
                    clause,
                    router_flags=router_flags,
                    role_versions=role_versions,
                )
            ):
                blocks.append((name, clause))
    _apply_role_changes(mode, protected, blocks)
    return PDMode.model_validate(mode)


def apply_pd_recipe_feature_conditions(
    recipe: PDRecipe,
    features: List[str],
    *,
    router_flags: Optional[Set[str]] = None,
    role_versions: Optional[Dict[str, Optional[str]]] = None,
) -> tuple[PDMode, Set[str]]:
    """Apply matching `when` clauses on top of a feature-applied recipe mode_spec."""
    if not features:
        return recipe.mode_spec, set()
    blocks = [
        (name, clause)
        for name in features
        if name in recipe.features
        for clause in recipe.features[name].when
        if _when_clause_matches(
            clause,
            router_flags=router_flags,
            role_versions=role_versions,
        )
    ]
    if not blocks:
        return recipe.mode_spec, set()
    mode = recipe.mode_spec.model_dump()
    protected = _protected_router_flags(recipe.mode_spec)
    changed_roles = _apply_role_changes(mode, protected, blocks)
    return PDMode.model_validate(mode), changed_roles


def _motor_variant_catalog(
    catalog: RoleImageCatalog, coordinator: RoleImage
) -> RoleImageCatalog:
    return catalog.model_copy(
        update={
            'images': [
                image
                for image in catalog.images
                if image.release == coordinator.release
                and image.motor == coordinator.motor
            ]
        }
    )


def motor_catalog_with_companions(
    catalog: RoleImageCatalog,
    recipe: PDRecipe,
    features: List[str],
    coordinator: RoleSpec,
    conductor: Optional[RoleSpec],
    router_platforms: Optional[Set[str]],
    conductor_platforms: Optional[Set[str]],
    engines: Optional[List[EngineCoordinate]],
) -> tuple[RoleImageCatalog, bool]:
    """Prefer catalog Coordinators with a compatible automatic Conductor."""
    router = recipe.mode_spec.router
    if (
        router is None
        or router.adapter != 'motor_v1'
        or 'kv_event_routing' not in features
        or coordinator.backend not in (None, 'MindIE-Motor')
        or (conductor is not None and bool(conductor.image_name))
    ):
        return catalog, False

    if coordinator.backend_version or coordinator.image_name:
        return catalog, True

    images = []
    for image, _ in catalog.programs('MindIE-Motor'):
        if router_platforms is not None and image.platform not in router_platforms:
            continue
        try:
            _select_conductor_image(
                _motor_variant_catalog(catalog, image),
                None,
                conductor_platforms,
                engines,
                preferred_platform=image.platform,
            )
        except PDRoleConflict:
            continue
        images.append(image)
    # Keep Coordinator diagnostics independent when no pair exists. Conductor
    # resolution can then explain why the selected Coordinator has no companion.
    return (catalog.model_copy(update={'images': images}) if images else catalog), True


def _catalog_coordinator_image(
    catalog: RoleImageCatalog, coordinator: PDResolvedRole
) -> Optional[RoleImage]:
    artifact = coordinator.artifact
    if artifact is None:
        return None
    return next(
        (
            image
            for image, _ in catalog.programs('MindIE-Motor')
            if (image.image, image.platform) == (artifact.image_name, artifact.platform)
        ),
        None,
    )


def _motor_events_engine_reason(
    name: str, role: PDResolvedRole, requirement: str
) -> Optional[PDResolutionReason]:
    artifact = role.artifact
    if not artifact:
        raise PDRoleConflict(
            'motor_events_engine_unverified',
            f'Motor KV Events requires an ARM64 vLLM-Ascend {requirement} Runner.',
            name,
            params={'variant': 'requirement', 'requirement': str(requirement)},
        )
    if role.image_source != 'runner':
        return PDResolutionReason(
            code='motor_events_engine_unverified',
            message=(
                'Motor KV Events is only verified with official vLLM-Ascend '
                'Runner images. Please review the configuration.'
            ),
            role=name,
            params={'variant': 'official_image'},
        )
    if artifact.platform != 'linux/arm64':
        return PDResolutionReason(
            code='motor_events_engine_unverified',
            message=(
                f'Motor KV Events requires an ARM64 vLLM-Ascend Runner '
                f'(current platform: {artifact.platform or "unknown"}).'
            ),
            role=name,
            params={
                'variant': 'platform',
                'platform': str(artifact.platform or 'unknown'),
            },
        )
    version_match = version_in_range(role.backend_version, requirement)
    if version_match is False:
        return PDResolutionReason(
            code='motor_events_engine_unverified',
            message=(
                f'Motor KV Events requires vLLM-Ascend {requirement} '
                f'(current version: {role.backend_version}).'
            ),
            role=name,
            params={
                'variant': 'version',
                'requirement': str(requirement),
                'version': str(role.backend_version),
            },
        )
    if version_match is None:
        return PDResolutionReason(
            code='motor_events_engine_unverified',
            message=(
                f'Unable to confirm vLLM-Ascend version satisfies '
                f'{requirement} for Motor KV Events.'
            ),
            role=name,
            params={
                'variant': 'version_unconfirmed',
                'requirement': str(requirement),
            },
        )
    return None


def resolve_motor_conductor(
    recipe: PDRecipe,
    features: List[str],
    roles: Dict[str, PDResolvedRole],
    deployment: ModelSpecBase,
    conductor: Optional[RoleSpec],
    *,
    role_catalog: RoleImageCatalog,
    platforms: Optional[Set[str]] = None,
    engines: Optional[List[EngineCoordinate]] = None,
    pair_with_coordinator: bool = False,
    issues: Optional[List[PDResolutionReason]] = None,
) -> None:
    """Add the CPU companion only to the enabled Motor plan."""
    router = recipe.mode_spec.router
    if recipe.mode_spec.name == 'custom':
        if conductor is None:
            return
        router_role = roles.get('router')
        if router_role is None or router_role.backend != 'MindIE-Motor':
            raise PDRoleConflict(
                'conductor_feature_required',
                'KV Conductor in custom transport requires MindIE-Motor as the Router.',
                KV_CONDUCTOR_ROLE,
                'backend',
                params={'variant': 'custom_transport'},
            )
        roles[KV_CONDUCTOR_ROLE] = configured_conductor_plan(
            deployment,
            conductor,
            inherited_router=None if conductor.image_name else router_role,
        )
        return
    if not router or router.adapter != 'motor_v1' or 'kv_event_routing' not in features:
        if conductor is not None:
            raise PDRoleConflict(
                'conductor_feature_required',
                'KV Conductor requires MindIE-Motor with KV Event Routing enabled.',
                KV_CONDUCTOR_ROLE,
                'backend',
                params={'variant': 'managed'},
            )
        return

    for name in ('prefill', 'decode'):
        role = roles[name]
        requirement = recipe.requires.get(name) or recipe.mode_spec.backend_versions
        reason = (
            _motor_events_engine_reason(name, role, requirement)
            if requirement
            else None
        )
        if reason is not None:
            if issues is not None:
                issues.append(reason)
            else:
                raise PDRoleConflict(
                    reason.code,
                    reason.message,
                    reason.role,
                    reason.setting,
                    params=reason.params,
                )
        flags = {
            flag for flag, _ in argument_groups(role.backend_parameters, tokenized=True)
        }
        if flags & {
            '--tokenizer',
            '--tokenizer-mode',
            '--tokenizer-revision',
            '--skip-tokenizer-init',
            '--no-enable-prefix-caching',
        }:
            raise PDRoleConflict(
                'motor_events_engine_settings_unsupported',
                'Motor KV Events requires prefix caching with the deployment tokenizer.',
                name,
            )

    roles['prefill'].capabilities = list(
        dict.fromkeys([*roles['prefill'].capabilities, 'kv_events'])
    )
    if conductor is None:
        conductor = RoleSpec(name=KV_CONDUCTOR_ROLE)

    validate_conductor_role_inputs(conductor)
    router_role = roles['router']
    selection = None
    inherited_router = None
    if not conductor.image_name:
        if router_role.image_source == 'role_catalog':
            coordinator = (
                _catalog_coordinator_image(role_catalog, router_role)
                if pair_with_coordinator
                else None
            )
            selection = _select_conductor_image(
                (
                    _motor_variant_catalog(role_catalog, coordinator)
                    if coordinator
                    else role_catalog
                ),
                None,
                platforms,
                engines,
                preferred_platform=coordinator.platform if coordinator else None,
            )
        else:
            inherited_router = router_role
    roles[KV_CONDUCTOR_ROLE] = configured_conductor_plan(
        deployment,
        conductor,
        selection=selection,
        inherited_router=inherited_router,
    )


def _select_conductor_image(
    role_catalog: RoleImageCatalog,
    version: Optional[str],
    platforms: Optional[Set[str]],
    engines: Optional[List[EngineCoordinate]],
    *,
    preferred_platform: Optional[str] = None,
) -> RoleImageSelection:
    try:
        selection = role_catalog.select(
            KV_CONDUCTOR_PROGRAM,
            version=version,
            platforms=platforms,
            engines=engines,
            preferred_platform=preferred_platform,
        )
    except ValueError as exc:
        variant = (
            'no_compatible' if isinstance(exc, NoCompatibleRoleImage) else 'multiple'
        )
        raise PDRoleConflict(
            'conductor_catalog_image_unavailable',
            str(exc),
            KV_CONDUCTOR_ROLE,
            'backend_version',
            params={'variant': variant},
        ) from exc
    if selection is None:
        raise PDRoleConflict(
            'conductor_catalog_image_unavailable',
            f'No published image for {KV_CONDUCTOR_PROGRAM}.',
            KV_CONDUCTOR_ROLE,
            'backend_version',
            params={'variant': 'no_published'},
        )
    return selection
