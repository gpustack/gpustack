"""Compose configuration patches and preview changes to existing deployments.

Reuse the model write schemas and revision logic for edits and rollbacks.
"""

from datetime import datetime
from itertools import groupby
import shlex
from typing import TYPE_CHECKING, Annotated, Literal, Optional

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    WithJsonSchema,
    create_model,
    model_validator,
)
from sqlmodel import select

from gpustack.routes import models as model_routes
from gpustack.schemas.assistant import AssistantModelAction
from gpustack.schemas.model_evaluations import PlacementPreview
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import (
    GatherStrategyEnum,
    KVCacheModeEnum,
    Model,
    ModelPublic,
    ModelUpdate,
    PDCommitContext,
    PDModeEnum,
    RoleNameEnum,
    RoleSpec,
    SourceEnum,
    SpeculativeAlgorithmEnum,
    canonical_builtin_backend_name,
    role_effective_env,
)
from gpustack.server.assistant_stream import _project, _tool_error
from gpustack.server.db import async_session
from gpustack.server.model_revisions import (
    build_rollback_preview,
    deployment_spec,
    execution_spec,
    latest_revision,
)
from gpustack.utils.command import flatten_to_argv, is_parameter_key, safe_split
from gpustack.utils.redaction import redact_config

if TYPE_CHECKING:
    from gpustack.server.assistant_deployment import DeploymentPlanner
    from gpustack.server.assistant_tools import AssistantTools, _ModelChange

# Runtime command and image overrides belong in the deployment form.
_CONFIG_FIELDS = (
    "backend backend_version placement_strategy gpu_selector gpu_type_selector "
    "worker_selector distributed_inference_across_workers cpu_offloading "
    "restart_on_error native_anthropic_api extended_kv_cache speculative_config "
    "categories"
).split()


class _Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GPUSelectorEdit(_Edit):
    gpu_ids: Optional[list[str]] = None
    label_selector: Optional[dict[str, str]] = None
    gpus_per_replica: Optional[int] = None


class GPUTypeSelectorEdit(_Edit):
    type: Optional[str] = None
    accelerator_sliced_memory_percentage: Optional[int] = None
    accelerator_sliced_cores_percentage: Optional[int] = None
    accelerator_partitioned_profile: Optional[str] = None


class CacheEdit(_Edit):
    enabled: Optional[bool] = None
    mode: Optional[KVCacheModeEnum] = None
    cache_service_id: Optional[int] = None
    ram_ratio: Optional[float] = None
    ram_size: Optional[int] = None
    chunk_size: Optional[int] = None


class SpeculativeEdit(_Edit):
    enabled: Optional[bool] = None
    algorithm: Optional[SpeculativeAlgorithmEnum] = None
    draft_model: Optional[str] = None
    num_draft_tokens: Optional[int] = None
    ngram_min_match_length: Optional[int] = None
    ngram_max_match_length: Optional[int] = None


class ScalingRuleEdit(_Edit):
    start_cron: Optional[str] = None
    duration_seconds: Optional[int] = None
    replicas: int = Field(ge=0)
    name: Optional[str] = None


class ScalingScheduleEdit(_Edit):
    enabled: Optional[bool] = None
    paused: Optional[bool] = None
    baseline_replicas: Optional[int] = None
    rules: Optional[list[ScalingRuleEdit]] = None


class DisaggregationEdit(_Edit):
    mode: Optional[PDModeEnum] = None
    vendor: Optional[str] = None
    readiness: Optional[Literal["any_per_role", "all"]] = None
    kv_load_failure_policy: Optional[Literal["fail", "recompute"]] = None


class GatherEdit(_Edit):
    strategy: Optional[GatherStrategyEnum] = None
    layer: Optional[str] = None


class LoraEdit(_Edit):
    lora_name: str
    lora_repo_name: Optional[str] = None
    source: Optional[SourceEnum] = None
    huggingface_filename: Optional[str] = None
    model_scope_file_path: Optional[str] = None
    local_path: Optional[str] = None


class RoleResourcesEdit(_Edit):
    cpu: Optional[float] = None
    memory: Optional[int] = Field(default=None, description="Bytes")


def _normalize_parameters(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        parameters = {}
        for flag, values in value.items():
            if values is True:
                values = []
            elif values is False:
                values = None
            elif isinstance(values, (str, int, float)):
                values = [str(values)]
            elif isinstance(values, list):
                values = [
                    (
                        str(item)
                        if isinstance(item, (int, float)) and not isinstance(item, bool)
                        else item
                    )
                    for item in values
                ]
            parameters[flag] = values
        return parameters
    if isinstance(value, list) and all(isinstance(row, str) for row in value):
        argv = flatten_to_argv(value)
        if argv and (not is_parameter_key(argv[0]) or "--" in argv):
            raise ValueError("Supply backend flags with their values.")
        return {flag: values for flag, values, _, _ in _parameter_spans(argv)}
    return value


_ParameterValue = Annotated[
    Optional[list[str]],
    WithJsonSchema(
        {
            "type": ["string", "number", "array", "boolean", "null"],
            "items": {"type": ["string", "number"]},
        }
    ),
]
ParameterEdits = Annotated[
    dict[str, _ParameterValue], BeforeValidator(_normalize_parameters)
]
PARAMETER_DESCRIPTION = (
    "Flag map or list of flags. True or [] sets a switch. Null or false removes it."
)


class ConfigEdits(_Edit):
    gpu_selector: Optional[GPUSelectorEdit] = None
    gpu_type_selector: Optional[GPUTypeSelectorEdit] = None
    extended_kv_cache: Optional[CacheEdit] = None
    speculative_config: Optional[SpeculativeEdit] = None
    parameters: ParameterEdits = Field(
        default_factory=dict,
        description=PARAMETER_DESCRIPTION,
    )
    env: dict[str, Optional[str]] = Field(
        default_factory=dict,
        description="Set keys individually. Null removes a key.",
    )

    @model_validator(mode="before")
    @classmethod
    def accept_backend_parameters(cls, data):
        if isinstance(data, dict) and "backend_parameters" in data:
            data = data.copy()
            data.setdefault("parameters", data.pop("backend_parameters"))
        return data


class RoleEdits(ConfigEdits):
    replicas: Optional[int] = Field(default=None, ge=1)
    backend: Optional[str] = None
    backend_version: Optional[str] = None
    worker_selector: Optional[dict[str, str]] = None
    env_mode: Optional[Literal["merge", "replace"]] = None
    dependencies: Optional[list[str]] = None
    resources: Optional[RoleResourcesEdit] = None


class _DeploymentEdits(ConfigEdits):
    scaling_schedule: Optional[ScalingScheduleEdit] = None
    disaggregation: Optional[DisaggregationEdit] = None
    gather: Optional[GatherEdit] = None
    lora_list: Optional[list[LoraEdit]] = None
    roles: Optional[dict[RoleNameEnum, Optional[RoleEdits]]] = Field(
        default=None,
        description="prefill, decode, router. Null value removes a role.",
    )


DeploymentEdits = create_model(
    "DeploymentEdits",
    __base__=_DeploymentEdits,
    **{
        key: (Optional[ModelUpdate.model_fields[key].annotation], None)
        for key in _CONFIG_FIELDS
        if key not in ConfigEdits.model_fields
    },
)


def clear_switched_backend_fields(current: dict, patch: dict) -> None:
    if patch.get("backend") is None or not current.get("backend"):
        return
    if canonical_builtin_backend_name(current["backend"]) == patch["backend"]:
        return
    for field in ("run_command", "image_name", "backend_version"):
        if current.get(field) is not None:
            patch.setdefault(field, None)


def _parameter_spans(argv: list[str]):
    # Use the same option boundaries as the platform argument readers.
    end = argv.index("--") if "--" in argv else len(argv)
    starts = [index for index in range(end) if is_parameter_key(argv[index])]
    for start, stop in zip(starts, [*starts[1:], end]):
        flag, eq, value = argv[start].partition("=")
        values = ([value] if eq else []) + argv[start + 1 : stop]
        yield flag, values, start, stop


def _format_parameter(flag: str, values: list[str]) -> str:
    if len(values) == 1:
        return f"{flag}={shlex.quote(values[0])}"
    return " ".join([flag, *map(shlex.quote, values)])


def _unchanged_rows(entries, tokens, start, stop):
    for index, cells in groupby(tokens[start:stop], key=lambda cell: cell[0]):
        retained = [token for _, token in cells]
        original = entries[index]
        if retained == flatten_to_argv([original]):
            yield original
        else:
            # A pasted command can contain both retained and edited flags.
            first, *rest = retained
            if not is_parameter_key(first):
                yield from retained
                continue
            flag, eq, value = first.partition("=")
            head = f"{flag}={shlex.quote(value)}" if eq else flag
            yield " ".join([head, *map(shlex.quote, rest)])


def _patch_parameters(parameters: list[str], edits: dict) -> list[str]:
    for flag, values in edits.items():
        if not is_parameter_key(flag) or safe_split(flag) != [flag] or "=" in flag:
            raise ValueError("Invalid backend parameter name.")
        if (
            values is not None
            and len(values) > 1
            and any(value == "--" or is_parameter_key(value) for value in values)
        ):
            raise ValueError("Provide each backend flag separately.")

    tokens = [
        (idx, token)
        for idx, entry in enumerate(parameters)
        for token in flatten_to_argv([entry])
    ]
    argv = [token for _, token in tokens]
    spans = list(_parameter_spans(argv))
    occurrences = {}
    for flag, _, _, _ in spans:
        occurrences[flag] = occurrences.get(flag, 0) + 1
    remaining = edits.copy()
    result = []
    cursor = 0
    for flag, values, start, stop in spans:
        if flag not in edits:
            continue
        replacement = remaining.pop(flag, None)
        if (
            values == replacement
            and occurrences[flag] == 1
            and tokens[start][0] == tokens[stop - 1][0]
        ):
            continue
        result.extend(_unchanged_rows(parameters, tokens, cursor, start))
        if replacement is not None:
            result.append(_format_parameter(flag, replacement))
        cursor = stop
    end = argv.index("--") if "--" in argv else len(argv)
    additions = [
        _format_parameter(flag, values)
        for flag, values in remaining.items()
        if values is not None
    ]
    if cursor == 0 and not additions:
        return parameters
    result.extend(_unchanged_rows(parameters, tokens, cursor, end))
    result.extend(additions)
    result.extend(_unchanged_rows(parameters, tokens, end, len(tokens)))
    return result


def _parameters_by_flag(parameters):
    result = {}
    for flag, values, _, _ in _parameter_spans(flatten_to_argv(parameters)):
        result.setdefault(flag, []).append(_format_parameter(flag, values))
    return result


def merge_deployment_parameters(defaults, parameters, edits):
    """Keep catalog flags the deployment did not replace or remove."""
    overrides = dict.fromkeys(_parameters_by_flag(parameters))
    overrides.update(dict.fromkeys(edits))
    return _patch_parameters(defaults, overrides) + (parameters or [])


def role_user_parameters(role: dict, model: dict) -> Optional[list[str]]:
    """Resolve user flags before backend and recipe defaults are injected."""
    parameters = role.get("backend_parameters")
    if parameters is not None or role["name"] in ("router", "kv-conductor"):
        return parameters
    return model.get("backend_parameters")


def _role_pairs(current: dict, updated: dict):
    before = {role["name"]: role for role in current.get("roles") or []}
    after = {role["name"]: role for role in updated.get("roles") or []}
    for name in sorted(before.keys() | after.keys()):
        yield name, before.get(name), after.get(name)


def describe_parameter_changes(current: dict, patch: dict) -> list[dict]:
    def compare(previous, next_value, role=None):
        before = _parameters_by_flag(previous)
        after = _parameters_by_flag(next_value)
        return [
            {
                "role": role,
                "flag": flag,
                "before": before.get(flag, []),
                "after": after.get(flag, []),
            }
            for flag in before.keys() | after.keys()
            if before.get(flag) != after.get(flag)
        ]

    changes = []
    if "backend_parameters" in patch:
        changes = compare(
            current.get("backend_parameters"), patch["backend_parameters"]
        )
    if "roles" in patch or "backend_parameters" in patch:
        updated = {**current, **patch}
        for name, old, new in _role_pairs(current, updated):
            changes.extend(
                compare(
                    role_user_parameters(old, current) if old else None,
                    role_user_parameters(new, updated) if new else None,
                    name,
                )
            )
    return sorted(changes, key=lambda change: (change["role"] or "", change["flag"]))


def _role_env(role: dict, defaults: Optional[dict]) -> dict:
    if role["name"] == "kv-conductor":
        return role.get("env") or {}
    return role_effective_env(RoleSpec.model_construct(**role), defaults) or {}


def describe_env_changes(current: dict, patch: dict) -> list[dict]:
    """Compare unmasked values, reporting only the affected key names."""
    changes = []

    def compare(before, after, role=None):
        keys = sorted(
            key
            for key in before.keys() | after.keys()
            if before.get(key) != after.get(key)
        )
        if keys:
            changes.append({"role": role, "keys": keys})

    updated = {**current, **patch}
    if "env" in patch:
        compare(current.get("env") or {}, updated.get("env") or {})
    if "roles" in patch or "env" in patch:
        for name, old, new in _role_pairs(current, updated):
            compare(
                _role_env(old, current.get("env")) if old else {},
                _role_env(new, updated.get("env")) if new else {},
                name,
            )
    return changes


def _merge_object(original: dict, patch: dict) -> dict:
    result = original.copy()
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            value = _merge_object(result[key], value)
        result[key] = value
    return result


def _apply_edits(current: dict, edits: dict) -> dict:
    parameters = edits.pop("parameters", {})
    env = edits.pop("env", {})
    patch = {
        key: (
            _merge_object(current[key], value)
            if isinstance(value, dict) and isinstance(current.get(key), dict)
            else value
        )
        for key, value in edits.items()
    }
    if "backend" in patch:
        patch["backend"] = canonical_builtin_backend_name(patch["backend"])
        if patch["backend"] == current.get("backend"):
            del patch["backend"]
    if parameters:
        previous = current.get("backend_parameters") or []
        updated = _patch_parameters(previous, parameters)
        if updated != previous:
            patch["backend_parameters"] = updated
    if env:
        updated = {**(current.get("env") or {}), **env}
        updated = {key: value for key, value in updated.items() if value is not None}
        if updated or current.get("env") is not None:
            patch["env"] = updated
    return patch


def _edit_role(original: dict, changes: dict, model: dict) -> dict:
    # The first role override replaces the whole inherited argument list.
    base = {**original, "backend_parameters": role_user_parameters(original, model)}
    # A role override replaces its whole selector. Apply a partial edit
    # to the inherited pool so a count change keeps its allowed devices.
    if changes.get("gpu_selector") and original.get("gpu_selector") is None:
        base["gpu_selector"] = model.get("gpu_selector")
    env = changes.get("env")
    mode = changes.get("env_mode", original.get("env_mode"))
    inherits = mode == "merge" or (mode is None and original.get("env") is None)
    if env and inherits and original["name"] != "kv-conductor":
        inherited = model.get("env") or {}
        if any(value is None and key in inherited for key, value in env.items()):
            # Merge has no per-key tombstone. Preserve all other effective
            # entries in a replacement map only when inheritance must stop.
            base["env"] = _role_env({**original, "env_mode": mode}, inherited)
            changes["env_mode"] = "replace"
        elif mode is None and any(value is not None for value in env.values()):
            changes["env_mode"] = "merge"
    role_patch = _apply_edits(base, changes)
    clear_switched_backend_fields(original, role_patch)
    return {**original, **role_patch}


def compose_model_edits(current: dict, config: DeploymentEdits) -> dict:
    edits = config.model_dump(exclude_unset=True, mode="json")
    role_edits = edits.pop("roles", None)
    patch = _apply_edits(current, edits)
    if role_edits is not None:
        roles = {role["name"]: role for role in current.get("roles") or []}
        model = {**current, **patch}
        for name, changes in role_edits.items():
            if changes is None:
                roles.pop(name, None)
            else:
                original = roles.get(name, {"name": name})
                roles[name] = _edit_role(original, changes, model)
        patch["roles"] = list(roles.values()) or None
    return {key: value for key, value in patch.items() if current.get(key) != value}


def _can_restart_model(row: dict) -> bool:
    if not row.get("replicas") or row.get("deleted_at"):
        return False
    since = row.get("restarting_since")
    return not since or not model_routes.restart_guard_active(
        datetime.fromisoformat(since.replace("Z", "+00:00"))
    )


def _model_update_patch(row: dict, args: "_ModelChange") -> dict:
    patch = {
        key: getattr(args, key)
        for key in ("description", "backend_version")
        if key in args.model_fields_set and getattr(args, key) != row.get(key)
    }
    if args.config:
        patch.update(compose_model_edits(row, args.config))
    clear_switched_backend_fields(row, patch)
    return patch


def _schedule_owns_replicas(row: dict) -> bool:
    """Whether the schedule sets the count. Beside autoscaling it is a floor."""

    def enabled(field: str) -> bool:
        return bool((row.get(field) or {}).get("enabled"))

    return enabled("scaling_schedule") and not enabled("autoscaling_policy")


def _proposal_update(row: dict, args: "_ModelChange"):
    patch = _model_update_patch(row, args)
    resume = None
    replicas = row.get("replicas", 0)
    requested = args.replicas if args.replicas is not None else (replicas or 1)
    if args.start and requested != replicas:
        if _schedule_owns_replicas(row) or _schedule_owns_replicas({**row, **patch}):
            raise ValueError(
                "Scheduled scaling owns replicas. Resume or disable the schedule "
                "in the deployment's scaling controls."
            )
        if not requested:
            raise ValueError("Starting a deployment requires a positive replica count.")
        if (patch.get("roles", row.get("roles")) or []) and requested != 1:
            raise ValueError(
                "For PD deployments, enable the group with replicas=1 and set the "
                "counts on individual roles."
            )
        if replicas == 0:
            resume = requested
        else:
            patch["replicas"] = requested
    if not patch and resume is None:
        raise ValueError("Provide a deployment configuration change.")
    merged = ModelUpdate.model_validate(
        {**row, **patch, **({"replicas": resume} if resume is not None else {})}
    )
    patch = merged.model_dump(mode="json", include=set(patch))
    return patch, merged, resume


async def _propose_model_update(planner, row, args, *, stateless=False):
    try:
        patch, merged, resume = _proposal_update(row, args)
        current = ModelUpdate.model_validate(row)
        execution_changed = execution_spec(deployment_spec(current)) != execution_spec(
            deployment_spec(merged)
        )
    except ValueError as exc:
        return {
            **_tool_error(exc, planner.tools._secrets([row, args.model_dump()])),
            "next_action": (
                'Correct the reported error. For flag edits, use config.parameters '
                'such as {"--max-model-len": "8192"}. Call ask_user_questions '
                "if the user needs to choose a repair."
            ),
        }
    evaluation = None
    if set(patch) - {"description"} or resume is not None:
        evaluation = await planner.evaluate_configuration(merged, args.model_id)
        evaluation.pop("default_spec", None)
        if evaluation.get("compatible") is not True:
            evaluation["next_action"] = await planner.update_evaluation_hint(
                merged, evaluation
            )
            return evaluation

    before = _project(row, "replicas ready_replicas")
    before.update(redact_config({key: row.get(key) for key in patch}))
    after = redact_config(patch)
    if resume is not None:
        after["replicas"] = resume
    return _model_change_result(
        planner.tools,
        AssistantModelAction(
            type="update_model",
            model_id=row["id"],
            model_name=row["name"],
            patch=patch,
            before=before,
            after=after,
            expected_updated_at=row.get("updated_at"),
            execution_changed=execution_changed,
            can_restart=bool(patch) and _can_restart_model(row),
            resume_replicas=resume,
            parameter_changes=describe_parameter_changes(row, patch),
            env_changes=describe_env_changes(row, patch),
            changed_fields=list(after),
        ),
        args.operation,
        evaluation,
        row,
        stateless=stateless,
    )


def _model_change_result(
    tools: "AssistantTools", action, operation, evaluation, row, *, stateless
):
    if evaluation and evaluation.get("placement_preview"):
        action.placement_preview = PlacementPreview.model_validate(
            evaluation["placement_preview"]
        )
    if stateless:
        return tools._stateless_preview(
            {
                **action.model_dump(mode="json"),
                "evaluation": evaluation,
                "requires_confirmation": True,
            },
            row,
        )
    tools.actions.append(action)
    return {
        "proposed": operation,
        "model": action.model_name,
        **_project(evaluation or {}, "placement_preview"),
        "requires_confirmation": True,
    }


async def model_change(
    planner: "DeploymentPlanner", args: "_ModelChange", *, stateless: bool = False
) -> dict:
    tools = planner.tools
    row = await tools._read(planner.api, f"/models/{args.model_id}")
    if args.operation == "update":
        return await _propose_model_update(planner, row, args, stateless=stateless)
    if args.operation == "restart" and row.get("replicas") == 0:
        return {
            "error": "This deployment is paused. Propose an update with "
            "start=true to confirm a positive target replica count."
        }
    before = _project(row, "replicas ready_replicas description backend_version")
    after = {}
    changed = []
    rollback = {}
    evaluated_model = None
    replacement_id = args.model_id
    if args.operation == "scale":
        if row.get("roles") or _schedule_owns_replicas(row):
            return {"error": "Use the deployment scaling form for this model."}
        if args.replicas is None:
            return {"error": "Provide the desired replica count."}
        after = {"replicas": args.replicas}
        if args.replicas > row.get("replicas", 0):
            # Existing replicas stay in the resource view on scale-out.
            additional = args.replicas - row["replicas"]
            evaluated_model = ModelUpdate.model_validate(
                {**row, "replicas": additional}
            )
            replacement_id = None
    if args.operation == "rollback":
        if not args.revision:
            return {"error": "Provide an existing revision number."}
        model = ModelPublic.model_validate(row)
        preview = await _model_revision(model, args.revision)
        if preview is None:
            return {"error": "Model revision not found or deployment changed."}
        patch = {item.field: item.desired for item in preview.changes}
        changed = list(patch)
        if patch:
            evaluated_model = ModelUpdate.model_validate(
                {**row, **deployment_spec(model), **patch}
            )
        before.update(
            redact_config({item.field: item.current for item in preview.changes})
        )
        after = redact_config(patch)
        rollback = {
            "revision": preview.target_revision,
            "current_revision": preview.current_revision,
            "plan_changed": preview.plan_changed,
            "rollback_context": PDCommitContext(
                expected_saved_revision=preview.current_revision,
                expected_running_revision=preview.running_revision,
                expected_target_revision=preview.apply_target_revision,
            ),
            "env_changes": describe_env_changes(row, patch),
        }
    evaluation = None
    if evaluated_model is not None:
        evaluation = await planner.evaluate_configuration(
            evaluated_model, replacement_id
        )
        evaluation.pop("default_spec", None)
        if evaluation.get("compatible") is not True:
            return evaluation
    return _model_change_result(
        tools,
        AssistantModelAction(
            type=f"{args.operation}_model",
            model_id=row["id"],
            model_name=row["name"],
            before=before,
            after=after,
            changed_fields=changed,
            configuration_fingerprint=(
                row.get("configuration_fingerprint")
                if args.operation in ("scale", "restart", "delete")
                else None
            ),
            **rollback,
        ),
        args.operation,
        evaluation,
        row,
        stateless=stateless,
    )


async def _model_revision(model: ModelPublic, revision_number: int):
    async with async_session() as session:
        # Read existing history only. Bind the preview to the authorized
        # model snapshot even if a save races the model detail request.
        latest = await latest_revision(session, model.id, for_update=False)
        if latest is None:
            return None
        revision = (
            await session.exec(
                select(ModelRevision)
                .join(Model, Model.id == ModelRevision.model_id)
                .where(
                    ModelRevision.model_id == model.id,
                    Model.updated_at == model.updated_at,
                    ModelRevision.revision == revision_number,
                )
            )
        ).one_or_none()
        if revision is None:
            return None
        return build_rollback_preview(model, latest, revision, model.pd_revision_status)
