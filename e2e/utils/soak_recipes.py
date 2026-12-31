"""Recipe and target resolution for multi-model soak configurations.

A ``soak.targets`` section switches the soak from one configured deployment
to a set of manually deployed models, each attached read-only and each
carrying its own load configuration. The effective settings come from three
layers merged on the raw YAML dicts,

    soak common defaults < named recipe settings < target overrides,

with the CLI as a fourth layer that is only allowed to touch one target.
Merging happens before ``_dict_to_dataclass`` so the existing loader (and
its tolerance of unknown fields, which these layers must not inherit) is
reused unchanged for the final conversion.
"""

import hashlib
import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, get_args, get_origin

from e2e.utils.config import (
    SoakConfig,
    _dict_to_dataclass,
    parse_duration,
)
from e2e.utils.soak_deployment import _env_fingerprint

logger = logging.getLogger(__name__)

# Version of the LoadDriver request mix (REQUEST_CLASSES and friends in
# e2e/utils/load.py); recorded per run so cross-run comparisons can refuse
# to compare across mix changes.
MIX_VERSION = "v1"

TARGET_KEYS = ("name", "recipe", "route_name", "overrides")
RECIPE_KEYS = ("name", "settings")
LOAD_PROFILES = ("sustained", "step", "burst", "overload_recovery", "custom")
SWEEPS = ("none", "b0", "bn", "both")
SAMPLINGS = ("fixed", "mixed")
# The --soak-* options that apply to the whole scenario; with more than one
# target they would silently rewrite every model's load.
GLOBAL_SOAK_OPTIONS = (
    "--soak-duration",
    "--soak-replicas",
    "--soak-concurrency",
    "--soak-gpu-util",
    "--soak-coverage-kv-peak",
    "--soak-coverage-preemptions",
    "--soak-coverage-inflight-ratio",
)
SOAK_ENV_VARS = tuple(
    "E2E_SOAK_" + name
    for name in (
        "DURATION",
        "REPLICAS",
        "CONCURRENCY",
        "GPU_MEM_UTIL",
        "COVERAGE_KV_PEAK",
        "COVERAGE_PREEMPTIONS",
        "COVERAGE_INFLIGHT_RATIO",
    )
)


@dataclass
class SoakTargetSpec:
    """One model under soak and the load configuration resolved for it.

    ``legacy`` marks the implicit single target of a targets-less config,
    whose deployment the scenario may manage itself.
    """

    name: str
    route_name: str
    recipe: str
    soak: SoakConfig
    merged: dict
    legacy: bool = False
    # True when the config named the route itself; only then is a missing
    # route a failed precheck rather than a limitation to record.
    explicit_route: bool = False

    @classmethod
    def legacy_from(cls, e2e_config) -> "SoakTargetSpec":
        """The implicit single target of a targets-less config."""
        deployment = e2e_config.soak.deployment
        return cls(
            name=deployment.name,
            route_name=deployment.name,
            recipe="",
            soak=e2e_config.soak,
            merged={},
            legacy=True,
        )


def _deep_merge(base: dict, overlay: dict) -> dict:
    """Merge mapping values recursively; anything else replaces the base."""
    merged = dict(base)
    for key, value in (overlay or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _check_known_keys(cls, data, path: str, errors: List[str]) -> None:
    """Reject keys the dataclass loader would silently drop.

    ``_dict_to_dataclass`` ignores unknown fields, which is the right
    tolerance for a hand-edited top-level config but would turn a typo in a
    recipe or override into a silently missing setting.
    """
    if data is None:
        return
    if not isinstance(data, dict):
        errors.append(f"{path}: expected a mapping, got {type(data).__name__}")
        return
    field_types = {f.name: f.type for f in cls.__dataclass_fields__.values()}
    for key, value in data.items():
        if key not in field_types:
            errors.append(f"{path}.{key}: unknown field")
            continue
        field_type = field_types[key]
        if get_origin(field_type) is list:
            args = get_args(field_type)
            if args and hasattr(args[0], "__dataclass_fields__"):
                for index, item in enumerate(value or []):
                    _check_known_keys(args[0], item, f"{path}.{key}[{index}]", errors)
        elif get_origin(field_type) is dict:
            args = get_args(field_type)
            if (
                len(args) == 2
                and get_origin(args[1]) is list
                and hasattr(get_args(args[1])[0], "__dataclass_fields__")
            ):
                for name, items in (value or {}).items():
                    for index, item in enumerate(items or []):
                        _check_known_keys(
                            get_args(args[1])[0],
                            item,
                            f"{path}.{key}.{name}[{index}]",
                            errors,
                        )
        elif hasattr(field_type, "__dataclass_fields__"):
            _check_known_keys(field_type, value, f"{path}.{key}", errors)


def _ratio(value, low: float, high: float, path: str, errors: List[str]) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        errors.append(f"{path}: expected a number, got {value!r}")
    elif not low <= value <= high:
        errors.append(f"{path}: {value} outside [{low}, {high}]")


def _non_negative_number(value, path: str, errors: List[str]) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        errors.append(f"{path}: expected a number, got {value!r}")
    elif value < 0:
        errors.append(f"{path}: {value} below 0")


def _positive_int(value, path: str, errors: List[str], minimum: int = 1) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        errors.append(f"{path}: expected an integer, got {value!r}")
    elif value < minimum:
        errors.append(f"{path}: {value} below {minimum}")


def _duration(value, path: str, errors: List[str]) -> None:
    if not isinstance(value, str):
        errors.append(f"{path}: expected a duration string, got {value!r}")
        return
    try:
        parse_duration(value)
    except ValueError as e:
        errors.append(f"{path}: {e}")


def _validate_values(soak: SoakConfig, label: str, errors: List[str]) -> None:
    """Range and vocabulary checks a merged target config must pass."""
    _validate_top_level(soak, label, errors)
    _validate_load(soak.load, label, errors)
    _validate_diversity(soak.diversity, label, errors)
    _validate_anomalies(soak.anomalies, label, errors)
    _validate_benchmark(soak.benchmark, label, errors)


def _validate_top_level(soak: SoakConfig, label: str, errors: List[str]) -> None:
    _duration(soak.duration, f"{label}.duration", errors)
    _duration(soak.warmup, f"{label}.warmup", errors)
    _positive_int(soak.concurrency, f"{label}.concurrency", errors)
    _positive_int(soak.context_tokens, f"{label}.context_tokens", errors, minimum=0)
    for name in ("stream_ratio", "abort_ratio", "invalid_ratio"):
        _ratio(getattr(soak, name), 0.0, 1.0, f"{label}.{name}", errors)
    _ratio(
        soak.overload_error_budget, 0.0, 1.0, f"{label}.overload_error_budget", errors
    )
    if soak.anomalies.overlong_context > 0 and soak.context_tokens <= 0:
        errors.append(
            f"{label}.anomalies.overlong_context needs {label}.context_tokens "
            "to build an oversized prompt"
        )
    coverage = soak.coverage
    _ratio(
        coverage.kv_usage_peak, 0.0, 100.0, f"{label}.coverage.kv_usage_peak", errors
    )
    _positive_int(
        coverage.preemptions, f"{label}.coverage.preemptions", errors, minimum=0
    )
    _ratio(
        coverage.inflight_ratio, 0.0, 100.0, f"{label}.coverage.inflight_ratio", errors
    )
    _positive_int(
        coverage.overload_preemptions,
        f"{label}.coverage.overload_preemptions",
        errors,
        minimum=0,
    )
    _non_negative_number(
        coverage.overload_waiting_multiple,
        f"{label}.coverage.overload_waiting_multiple",
        errors,
    )
    _ratio(
        coverage.prefix_hit_rate,
        0.0,
        100.0,
        f"{label}.coverage.prefix_hit_rate",
        errors,
    )
    if not isinstance(coverage.burst_queued, bool):
        errors.append(f"{label}.coverage.burst_queued: expected true or false")


def _validate_load(load, label: str, errors: List[str]) -> None:
    if load.profile not in LOAD_PROFILES:
        errors.append(f"{label}.load.profile: {load.profile!r} not in {LOAD_PROFILES}")
    _ratio(load.step_floor, 0.0, 1.0, f"{label}.load.step_floor", errors)
    _positive_int(load.ramp_steps, f"{label}.load.ramp_steps", errors)
    for name in ("burst_every", "burst_duration", "recovery_window", "drain_timeout"):
        _duration(getattr(load, name), f"{label}.load.{name}", errors)
    if load.profile == "burst":
        try:
            if parse_duration(load.burst_duration) >= parse_duration(load.burst_every):
                errors.append(
                    f"{label}.load.burst_duration must be shorter than burst_every"
                )
        except ValueError:
            # The unparsable value was already reported above.
            pass
    for name in ("burst_multiplier", "overload_multiplier"):
        value = getattr(load, name)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append(f"{label}.load.{name}: expected a number, got {value!r}")
        elif value < 1:
            errors.append(f"{label}.load.{name}: {value} below 1")
    if load.profile == "custom" and not load.steps:
        errors.append(f"{label}.load.steps: required when profile is custom")
    for index, step in enumerate(load.steps):
        path = f"{label}.load.steps[{index}]"
        if not isinstance(step, dict):
            errors.append(f"{path}: expected a mapping")
            continue
        _positive_int(step.get("concurrency"), f"{path}.concurrency", errors)
        _duration(step.get("duration"), f"{path}.duration", errors)


def _validate_diversity(diversity, label: str, errors: List[str]) -> None:
    if diversity.sampling not in SAMPLINGS:
        errors.append(
            f"{label}.diversity.sampling: {diversity.sampling!r} not in {SAMPLINGS}"
        )
    for name in ("multi_turn_ratio", "batch_n_ratio"):
        _ratio(getattr(diversity, name), 0.0, 1.0, f"{label}.diversity.{name}", errors)


def _validate_anomalies(anomalies, label: str, errors: List[str]) -> None:
    total = 0.0
    for name in (
        "empty_input",
        "overlong_context",
        "bad_param_negative",
        "bad_param_type",
        "client_short_timeout",
    ):
        _ratio(getattr(anomalies, name), 0.0, 1.0, f"{label}.anomalies.{name}", errors)
        total += getattr(anomalies, name) or 0.0
    if total > 1.0:
        errors.append(f"{label}.anomalies: ratios sum to {round(total, 3)}, above 1.0")


def _validate_benchmark(benchmark, label: str, errors: List[str]) -> None:
    _duration(benchmark.every, f"{label}.benchmark.every", errors)
    for name in (
        "concurrency",
        "input_tokens",
        "output_tokens",
        "max_seconds",
        "stop_timeout",
    ):
        _positive_int(getattr(benchmark, name), f"{label}.benchmark.{name}", errors)
    for name in ("warmup", "min_successful_requests"):
        _positive_int(
            getattr(benchmark, name), f"{label}.benchmark.{name}", errors, minimum=0
        )
    if benchmark.sweep not in SWEEPS:
        errors.append(f"{label}.benchmark.sweep: {benchmark.sweep!r} not in {SWEEPS}")


def resolve_soak_targets(raw_soak: dict) -> List[SoakTargetSpec]:
    """Resolve the soak.targets/recipes sections into per-target configs.

    Args:
        raw_soak: The raw ``soak`` mapping from the YAML config.

    Returns:
        One spec per target, in file order.

    Raises:
        ValueError: Any structural problem — unknown recipe reference,
        duplicate or unnamed target, unknown field, or an out-of-range
        value. The message lists every problem found in one pass.
    """
    errors: List[str] = []
    targets_raw = raw_soak.get("targets")
    if not isinstance(targets_raw, list) or not targets_raw:
        raise ValueError("soak.targets must be a non-empty list when present")

    recipes: Dict[str, dict] = {}
    for entry in raw_soak.get("recipes") or []:
        if not isinstance(entry, dict) or not entry.get("name"):
            errors.append("soak.recipes: every recipe needs a name")
            continue
        unknown = [k for k in entry if k not in RECIPE_KEYS]
        if unknown:
            errors.append(f"recipe {entry['name']!r}: unknown keys {unknown}")
            continue
        settings = entry.get("settings") or {}
        if not isinstance(settings, dict):
            errors.append(f"recipe {entry['name']!r}: settings must be a mapping")
            continue
        recipes[entry["name"]] = settings

    base = {
        key: value
        for key, value in raw_soak.items()
        if key not in ("recipes", "targets")
    }

    specs: List[SoakTargetSpec] = []
    seen: Dict[str, int] = {}
    for index, entry in enumerate(targets_raw):
        path = f"soak.targets[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{path}: expected a mapping")
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{path}: every target needs a model name")
            continue
        if name in seen:
            errors.append(f"{path}: duplicate target {name!r}")
            continue
        seen[name] = index
        unknown = [k for k in entry if k not in TARGET_KEYS]
        if unknown:
            errors.append(f"{path} {name!r}: unknown keys {unknown}")
            continue
        recipe_name = entry.get("recipe", "")
        if recipe_name and recipe_name not in recipes:
            errors.append(
                f"{path} {name!r}: unknown recipe {recipe_name!r} "
                f"(known: {sorted(recipes)})"
            )
            continue
        route_name = entry.get("route_name") or name
        if not isinstance(route_name, str) or not route_name.strip():
            errors.append(f"{path} {name!r}: route_name must be a non-empty string")
            continue

        merged = base
        if recipe_name:
            merged = _deep_merge(merged, recipes[recipe_name])
        merged = _deep_merge(merged, entry.get("overrides") or {})
        # Targets attach read-only; the deployment section carries the
        # model name instead of describing one to create.
        merged = _deep_merge(merged, {"deployment": {"mode": "existing", "name": name}})
        _check_known_keys(SoakConfig, merged, f"target {name!r}", errors)
        soak = _dict_to_dataclass(SoakConfig, merged)
        _validate_values(soak, f"target {name!r}", errors)
        specs.append(
            SoakTargetSpec(
                name=name,
                route_name=route_name,
                recipe=recipe_name,
                soak=soak,
                merged=merged,
                explicit_route="route_name" in entry,
            )
        )

    if errors:
        raise ValueError("Invalid soak targets configuration:\n" + "\n".join(errors))
    return specs


def filter_soak_targets(
    specs: Sequence[SoakTargetSpec], requested: Optional[Sequence[str]]
) -> List[SoakTargetSpec]:
    """Keep the targets named by --soak-target; all of them when not given."""
    if not requested:
        return list(specs)
    by_name = {spec.name: spec for spec in specs}
    unknown = [name for name in requested if name not in by_name]
    if unknown:
        raise ValueError(
            f"--soak-target {unknown} not in soak.targets "
            f"(known: {sorted(by_name)})"
        )
    ordered = []
    for name in requested:
        spec = by_name[name]
        if spec not in ordered:
            ordered.append(spec)
    return ordered


def find_stale_env_overrides() -> List[str]:
    """E2E_SOAK_* variables that have no meaning in a targets config."""
    return [name for name in SOAK_ENV_VARS if os.environ.get(name)]


def apply_global_cli_overrides(
    specs: Sequence[SoakTargetSpec], options: Dict[str, object]
) -> None:
    """Apply the scenario-level --soak-* options to the resolved targets.

    With several targets the options are rejected: they would silently
    rewrite every model's load, and per-target values belong in
    ``target.overrides``. With exactly one target (the whole config, or what
    ``--soak-target`` left of it) they apply to that target, matching the
    convenience of the legacy single-model runs.

    Args:
        specs: Resolved targets, already filtered by --soak-target.
        options: Option name to given value; options that were not passed
            are absent or None. ``--soak-duration`` keeps its legacy
            truthiness test so an empty string stays "not given".
    """
    given = [
        name
        for name in GLOBAL_SOAK_OPTIONS
        # Same givenness test as the legacy single-model path: duration is
        # an optional string (empty means not given), the rest accept an
        # explicit 0 and are tested against None.
        if name in options
        and (
            bool(options[name])
            if name == "--soak-duration"
            else options[name] is not None
        )
    ]
    if not specs:
        return
    if len(specs) > 1:
        if given:
            raise ValueError(
                f"{', '.join(given)} would silently override every soak target; "
                "put per-target values in target.overrides or select one "
                "target with --soak-target"
            )
        return
    soak = specs[0].soak
    coverage = soak.coverage
    if options.get("--soak-duration"):
        soak.duration = options["--soak-duration"]
    if options.get("--soak-replicas") is not None:
        soak.replicas = options["--soak-replicas"]
    if options.get("--soak-concurrency") is not None:
        soak.concurrency = options["--soak-concurrency"]
    if options.get("--soak-gpu-util") is not None:
        soak.gpu_memory_utilization = options["--soak-gpu-util"]
    if options.get("--soak-coverage-kv-peak") is not None:
        coverage.kv_usage_peak = options["--soak-coverage-kv-peak"]
    if options.get("--soak-coverage-preemptions") is not None:
        coverage.preemptions = options["--soak-coverage-preemptions"]
    if options.get("--soak-coverage-inflight-ratio") is not None:
        coverage.inflight_ratio = options["--soak-coverage-inflight-ratio"]


def lookup_route(
    client, route_name: str, required: bool, model_id: Optional[int] = None
) -> Optional[dict]:
    """Read a target's route without touching it.

    The concurrency cap a route enforces (``max_running_requests``) lives
    on the route's target entries, not on the route itself, so the cap is
    read from the entries pointing at ``model_id`` — the lowest one when
    several do, since that is the ceiling the model actually serves under.

    Args:
        client: GPUStackClient to read with.
        route_name: Route to look up by name.
        required: True when the config named the route explicitly — a
            missing route is then a failed precheck, not a limitation to
            record. False lets a missing route answer None (many models
            serve through the gateway without a named route).
        model_id: Model the cap is resolved for; without it no cap is read.

    Returns:
        ``{"name", "max_running_requests"}`` or None when the route is
        absent and not required.
    """
    route = client.get_model_route_by_name(route_name)
    if route is None:
        if required:
            raise ValueError(
                f"Route {route_name!r} configured for the target not found"
            )
        return None
    cap = None
    if model_id is not None:
        entries = (
            client.list_model_route_targets(route_id=route.get("id")).get("items") or []
        )
        caps = [
            entry["max_running_requests"]
            for entry in entries
            if entry.get("model_id") == model_id
            and entry.get("max_running_requests") is not None
        ]
        if caps:
            cap = min(caps)
    return {"name": route.get("name"), "max_running_requests": cap}


def _instance_topology(instance: dict) -> dict:
    """Placement identity of one replica: what a fingerprint may move on."""
    return {
        "name": instance.get("name"),
        "worker_id": instance.get("worker_id"),
        "worker_ip": instance.get("worker_ip"),
        "gpu_ids": instance.get("gpu_ids") or [],
    }


def describe_deployment(model: dict, instances: list, route: Optional[dict]) -> dict:
    """Read-only deployment snapshot a run is compared against.

    Only identity and placement are included, for every replica the model
    has: ``state`` and ``restart_count`` change during a healthy run (the
    observer records them), so they must not move the fingerprint, and a
    replica transiently between states is still part of the deployment. A
    replaced replica gets a new name and does move it. Environment values
    enter as a digest only.
    """
    return {
        "model_id": model.get("id"),
        "model": (
            model.get("huggingface_repo_id")
            or model.get("model_scope_model_id")
            or model.get("name")
        ),
        "backend": model.get("backend") or "vLLM",
        "backend_version": model.get("backend_version"),
        "source": model.get("source"),
        "replicas": len(instances),
        "backend_parameters": list(model.get("backend_parameters") or []),
        "env_sha256": _env_fingerprint(model.get("env")),
        "gpu_selector": model.get("gpu_selector"),
        "worker_selector": model.get("worker_selector"),
        "route": (
            {
                "name": route.get("name"),
                "max_running_requests": route.get("max_running_requests"),
            }
            if route
            else None
        ),
        "instances": sorted(
            (_instance_topology(instance) for instance in instances),
            key=lambda item: json.dumps(item, sort_keys=True, default=str),
        ),
    }


def deployment_fingerprint(deployment: dict) -> str:
    """Stable digest of a deployment description."""
    canonical = json.dumps(deployment, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def find_colocated_models(client, model_id: int, instances: list) -> List[dict]:
    """Other running models with a replica on one of the target's workers.

    The soak can only quiet its own traffic; whatever else a worker runs is
    background load the report has to carry as a measurement limit, so the
    neighbors are recorded rather than guessed at.
    """
    workers = {
        instance.get("worker_id")
        for instance in instances
        if instance.get("worker_id") is not None
    }
    if not workers:
        return []
    neighbors: Dict[int, dict] = {}
    for item in _paginate(client.list_model_instances):
        other_id = item.get("model_id")
        if other_id is None or other_id == model_id:
            continue
        if item.get("state") != "running" or item.get("worker_id") not in workers:
            continue
        entry = neighbors.setdefault(other_id, {"model_id": other_id, "instances": []})
        entry["instances"].append(_instance_topology(item))
    names = {
        model.get("id"): model.get("name") for model in _paginate(client.list_models)
    }
    for entry in neighbors.values():
        entry["name"] = names.get(entry["model_id"])
        entry["instances"].sort(
            key=lambda item: json.dumps(item, sort_keys=True, default=str)
        )
    return [neighbors[key] for key in sorted(neighbors)]


def _paginate(list_call, per_page: int = 100, max_pages: int = 20) -> List[dict]:
    """Every item of a paginated list endpoint, best effort.

    The query parameter is the server's ``perPage`` (its ListParams
    spelling); the list_models client maps its own ``per_page`` argument to
    it, while list_model_instances forwards keywords verbatim, so the
    server-native name works for both.
    """
    items: List[dict] = []
    for page in range(1, max_pages + 1):
        result = list_call(page=page, perPage=per_page) or {}
        batch = result.get("items") or []
        items.extend(batch)
        if len(batch) < per_page:
            break
    return items


def safe_filename(name: str) -> str:
    """A model name usable inside a report file name."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def write_resolved(
    out_dir: Path,
    spec: SoakTargetSpec,
    deployment: dict,
    colocated: Sequence[dict],
) -> Path:
    """Record what a target run actually attached to and ran with.

    The file is the unit of comparison across runs: same deployment
    fingerprint, same effective config and same mix version, or the runs
    are not comparable.
    """
    soak_config = asdict(spec.soak)
    if isinstance(soak_config.get("deployment"), dict):
        env = soak_config["deployment"].get("env")
        if isinstance(env, dict):
            # This file is uploaded as an Allure artifact; env values can
            # hold tokens or passwords. Keep the keys for comparability.
            soak_config["deployment"]["env"] = {key: "***redacted***" for key in env}
    payload = {
        "target": spec.name,
        "recipe": spec.recipe,
        "route_name": spec.route_name,
        "mix_version": MIX_VERSION,
        "config": soak_config,
        "deployment_fingerprint": deployment_fingerprint(deployment),
        "deployment": deployment,
        "colocated_non_targets": list(colocated),
    }
    path = out_dir / f"resolved-{safe_filename(spec.name)}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
