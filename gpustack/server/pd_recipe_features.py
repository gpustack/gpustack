"""Apply named changes to a fresh copy of a recipe's launch declarations."""

from typing import Dict, List, Optional

from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import ModelSpecBase, RoleSpec
from gpustack.schemas.pd_mode_resolution import PDResolvedRole
from gpustack.schemas.pd_modes import PDMode, PDRecipeRevision, iter_placeholders
from gpustack.server.pd_conductor_resolution import configured_conductor_plan
from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE, kv_conductor_role_plan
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


def apply_pd_recipe_features(revision: PDRecipeRevision, features: List[str]) -> PDMode:
    """Apply all removals before additions and revalidate the result."""
    if not features:
        return revision.mode_spec
    if len(features) != len(set(features)):
        raise ValueError('feature names must be unique')
    unknown = set(features) - revision.features.keys()
    if unknown:
        raise ValueError(f'unknown features {sorted(unknown)}')

    mode = revision.mode_spec.model_dump()
    router = revision.mode_spec.router
    protected = (
        _PROTECTED_FLAGS
        | set(router.platform_owned_flags)
        | set(router.membership_api.requires_args)
    )
    roles = {**mode['roles'], 'router': mode['router']}
    for operation, apply in [('remove', _remove_items), ('add', _add_items)]:
        for name in features:
            for role, changes in getattr(
                revision.features[name], operation
            ).roles.items():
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
    return PDMode.model_validate(mode)


def resolve_motor_conductor(
    revision: PDRecipeRevision,
    features: List[str],
    roles: Dict[str, PDResolvedRole],
    deployment: ModelSpecBase,
    conductor: Optional[RoleSpec],
    backends: Dict[str, InferenceBackend],
) -> None:
    """Add the CPU companion only to the enabled Motor plan."""
    router = revision.mode_spec.router
    if not router or router.adapter != 'motor_v1' or 'kv_event_routing' not in features:
        if conductor is not None:
            raise PDRoleConflict(
                'conductor_feature_required',
                'KV Conductor requires MindIE-Motor with KV Event Routing enabled.',
                KV_CONDUCTOR_ROLE,
                'backend',
            )
        return

    for name in ('prefill', 'decode'):
        role = roles[name]
        artifact = role.artifact
        if (
            not artifact
            or artifact.platform != 'linux/arm64'
            or not artifact.manifest_digest
            or role.backend_version != '0.30.0'
            or role.image_source != 'runner'
        ):
            raise PDRoleConflict(
                'motor_events_engine_unverified',
                'Motor KV Events requires the probed ARM64 vLLM-Ascend 0.30.0 Runner.',
                name,
            )
        flags = {flag for flag, _ in argument_groups(role.backend_parameters)}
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
    roles['router'].capabilities = list(
        dict.fromkeys([*roles['router'].capabilities, 'conductor_query'])
    )
    roles[KV_CONDUCTOR_ROLE] = (
        configured_conductor_plan(deployment, conductor, backends)
        if conductor is not None
        else kv_conductor_role_plan('linux/arm64')
    )
