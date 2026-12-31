"""Runner catalog canonicalization, diffing and release-matrix planning.

The planner runs in CI without a GPU: it compares a baseline runner
catalog with a candidate one and turns the added or changed coordinates
into validate jobs, classified against the release matrix and the
hardware routing contract in e2e/release_hardware.yaml. The
canonicalization here is the shared trust anchor — planner, pytest and
server all hash the catalog with the same rules, so a SHA256 pinned in a
dispatch payload proves all three looked at identical content.
"""

import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from e2e.utils.release_matrix import build_selection_plan, load_release_matrix
from e2e.utils.targets import EngineTarget
from gpustack.schemas.runner_source import normalize_runner_json

# The OTA source kind that carries runner overrides.
RUNNER_KIND = "built-in-backend"
RUNNER_CATALOG_FILENAME = "runner.py.json"

# Natural key of a runner entry, identical to the automatic-selection key.
NATURAL_KEY = (
    "service",
    "service_version",
    "backend",
    "backend_version",
    "backend_variant",
    "platform",
)
# Fields whose change makes an entry worth redeploying.
CONTENT_FIELDS = ("docker_image", "dependencies")

_ENGINE_NAMES = {"vllm": "vLLM", "sglang": "SGLang", "mindie": "MindIE"}


class PlanError(ValueError):
    """The requested plan cannot be built from the given inputs."""


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-")


def _natural_key(entry: dict) -> tuple:
    return tuple(str(entry.get(name) or "") for name in NATURAL_KEY)


def canonical_catalog_text(entries: List[dict]) -> str:
    """Stable serialization: entries sorted by natural key, keys sorted.

    Both the planner's candidate file and the server's stored content go
    through this before hashing, so a document whose entries were merely
    reordered hashes identically.
    """
    ordered = sorted((dict(entry) for entry in entries), key=_natural_key)
    return json.dumps(ordered, ensure_ascii=False, sort_keys=True)


def catalog_sha256(entries: List[dict]) -> str:
    """SHA256 of the canonical catalog serialization."""
    return hashlib.sha256(canonical_catalog_text(entries).encode("utf-8")).hexdigest()


def load_catalog_entries(path) -> List[dict]:
    """Read a runner catalog JSON file."""
    text = Path(path).read_text(encoding="utf-8")
    return _entries_from_document(text, str(path))


def packaged_catalog() -> List[dict]:
    """The runner catalog shipped inside the installed gpustack-runner."""
    from importlib.resources import files

    text = (
        files("gpustack_runner")
        .joinpath(RUNNER_CATALOG_FILENAME)
        .read_text(encoding="utf-8")
    )
    return _entries_from_document(text, RUNNER_CATALOG_FILENAME)


def _entries_from_document(text: str, origin: str) -> List[dict]:
    """Parse catalog text through the server's own normalization.

    The server stores every custom runner source normalized (optional
    fields filled with their defaults), so a document hashed as-written
    never matches what the server serves back. Running every catalog
    e2e touches — packaged, candidate file, server content — through
    the same normalization keeps one canonical SHA meaning the same
    entries everywhere. Strict mode makes schema drift a loud parse
    failure instead of a silently dropped field.
    """
    try:
        normalized = normalize_runner_json(text, strict=True)
    except ValueError as exc:
        raise PlanError(f"{origin} is not a readable runner catalog: {exc}") from exc
    return json.loads(normalized)


def installed_runner_package_version() -> str:
    """Version of the gpustack-runner providing the local catalog."""
    import importlib.metadata

    try:
        return importlib.metadata.version("gpustack-runner")
    except importlib.metadata.PackageNotFoundError:
        return ""


def diff_catalogs(baseline: List[dict], candidate: List[dict]) -> Dict[str, list]:
    """Classify every entry of the baseline/candidate pair.

    ADDED and CHANGED are the verifiable outcomes; DEPRECATED, REMOVED
    and UNCHANGED are recorded for the plan report but never deployed.
    """
    base = {_natural_key(entry): entry for entry in baseline}
    cand = {_natural_key(entry): entry for entry in candidate}
    result: Dict[str, list] = {
        "ADDED": [],
        "CHANGED": [],
        "DEPRECATED": [],
        "REMOVED": [],
        "UNCHANGED": [],
    }
    for key, entry in cand.items():
        old = base.get(key)
        if old is None:
            result["DEPRECATED" if entry.get("deprecated") else "ADDED"].append(entry)
        elif entry.get("deprecated") and not old.get("deprecated"):
            result["DEPRECATED"].append(entry)
        elif any(entry.get(f) != old.get(f) for f in CONTENT_FIELDS):
            result["CHANGED"].append(entry)
        elif entry != old:
            result["CHANGED"].append(entry)
        else:
            result["UNCHANGED"].append(entry)
    for key, entry in base.items():
        if key not in cand:
            result["REMOVED"].append(entry)
    return result


@dataclass
class HardwareRoute:
    """One machine contract from e2e/release_hardware.yaml."""

    runner_label: str
    gpu_type: str
    accelerator: str
    accelerator_variant: str = ""
    platform: str = ""
    docker_runtime: str = ""
    gpu_model: str = ""
    compute_capability: str = ""
    cache_dir: str = ""
    data_dir: str = ""
    min_free_gb: int = 0


def load_hardware_routes(path) -> List[HardwareRoute]:
    """Read the hardware routing contract."""
    import yaml

    document = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    routes = []
    for item in document.get("routes") or []:
        match = item.get("match") or {}
        routes.append(
            HardwareRoute(
                runner_label=item.get("runner_label", ""),
                gpu_type=item.get("gpu_type", ""),
                accelerator=match.get("accelerator", ""),
                accelerator_variant=match.get("accelerator_variant", "") or "",
                platform=match.get("platform", ""),
                docker_runtime=item.get("docker_runtime", ""),
                gpu_model=item.get("gpu_model", ""),
                compute_capability=str(item.get("compute_capability", "") or ""),
                cache_dir=item.get("cache_dir", ""),
                data_dir=item.get("data_dir", ""),
                min_free_gb=int(item.get("min_free_gb", 0)),
            )
        )
    if not routes:
        raise PlanError(f"No hardware routes in {path}")
    return routes


def route_for(
    routes: List[HardwareRoute],
    accelerator: str,
    accelerator_variant: str,
    platform: str,
) -> Optional[HardwareRoute]:
    """The route whose match block equals the coordinate."""
    for route in routes:
        if (
            route.accelerator == accelerator
            and route.accelerator_variant == (accelerator_variant or "")
            and route.platform == platform
        ):
            return route
    return None


@dataclass
class CoordinatePlan:
    """One verifiable coordinate and how (or whether) to run it."""

    engine: str
    engine_version: str
    accelerator: str
    accelerator_version: str
    accelerator_variant: str
    platform: str
    status: str
    reason: str = ""
    run_key: str = ""
    runner_label: str = ""
    route: Dict = field(default_factory=dict)


def _plan_coordinate(
    entry: dict, matrix_path: Optional[Path], routes: List[HardwareRoute]
) -> CoordinatePlan:
    engine = str(entry.get("service") or "").lower()
    engine_name = _ENGINE_NAMES.get(engine, str(entry.get("service") or ""))
    plan = CoordinatePlan(
        engine=engine,
        engine_version=str(entry.get("service_version") or ""),
        accelerator=str(entry.get("backend") or ""),
        accelerator_version=str(entry.get("backend_version") or ""),
        accelerator_variant=str(entry.get("backend_variant") or ""),
        platform=str(entry.get("platform") or ""),
        status="INCONCLUSIVE",
    )
    plan.run_key = _slug(
        "-".join(
            part
            for part in (
                f"{engine}{plan.engine_version}",
                f"{plan.accelerator}{plan.accelerator_version}",
                plan.accelerator_variant,
                plan.platform.replace("/", "-"),
            )
            if part
        )
    )
    matrix = load_release_matrix(matrix_path) if matrix_path else load_release_matrix()
    nodeids = [case.nodeid for case in matrix.cases if case.engine == engine]
    if not nodeids:
        plan.reason = f"no release coverage for engine {engine}"
        return plan
    target = EngineTarget(
        engine=engine_name,
        engine_version=plan.engine_version,
        accelerator=plan.accelerator,
        accelerator_version=plan.accelerator_version,
        accelerator_variant=plan.accelerator_variant,
        platform=plan.platform,
    )
    selection = build_selection_plan(matrix, target, nodeids)
    if selection.problems:
        plan.reason = "; ".join(problem.reason for problem in selection.problems)
        return plan
    if not selection.targets:
        plan.status = "UNSUPPORTED"
        plan.reason = "; ".join(
            f"{item.case_id}: {item.reason}" for item in selection.excluded
        )
        return plan
    route = route_for(routes, plan.accelerator, plan.accelerator_variant, plan.platform)
    if route is None:
        plan.status = "NO_HARDWARE"
        plan.reason = "no runner route for this coordinate"
        return plan
    plan.status = "SUPPORTED"
    plan.runner_label = route.runner_label
    plan.route = {
        "gpu_type": route.gpu_type,
        "docker_runtime": route.docker_runtime,
        "gpu_model": route.gpu_model,
        "compute_capability": route.compute_capability,
        "cache_dir": route.cache_dir,
        "data_dir": route.data_dir,
        "min_free_gb": route.min_free_gb,
    }
    return plan


def build_plan(
    baseline: Optional[List[dict]],
    candidate: List[dict],
    hardware_path,
    matrix_path=None,
    explicit: Optional[dict] = None,
) -> dict:
    """Plan validation coordinates for a manual target or a catalog diff.

    Args:
        baseline: Baseline catalog entries; None skips the diff (manual
            single-coordinate mode).
        candidate: Candidate catalog entries (the packaged one in auto
            mode — the workflow installs the candidate package first).
        hardware_path: e2e/release_hardware.yaml path.
        matrix_path: Optional release matrix path override.
        explicit: Manual target fields (engine, engine_version,
            accelerator, accelerator_version, accelerator_variant,
            platform); planning then covers exactly this coordinate.

    Returns:
        The plan document: coordinates with statuses, the GitHub matrix
        includes and the diff summary.
    """
    routes = load_hardware_routes(hardware_path)
    if explicit is not None:
        entry = {
            "service": explicit["engine"],
            "service_version": explicit["engine_version"],
            "backend": explicit["accelerator"],
            "backend_version": explicit["accelerator_version"],
            "backend_variant": explicit.get("accelerator_variant", ""),
            "platform": explicit.get("platform", "linux/amd64"),
        }
        # The manual target's fields are free-text dispatch inputs the
        # workflow forwards verbatim; a coordinate that is not an actual
        # catalog entry is rejected here rather than planned.
        if _natural_key(entry) not in {_natural_key(item) for item in candidate}:
            raise PlanError(
                f"Manual target {dict(zip(NATURAL_KEY, _natural_key(entry)))} "
                "is not in the candidate catalog"
            )
        entries = [entry]
        diff = None
    else:
        if baseline is None:
            raise PlanError("Auto mode requires a baseline catalog")
        diff = diff_catalogs(baseline, candidate)
        entries = diff["ADDED"] + diff["CHANGED"]
    coordinates = [_plan_coordinate(entry, matrix_path, routes) for entry in entries]
    supported = [item for item in coordinates if item.status == "SUPPORTED"]
    includes = [
        {
            "run_key": item.run_key,
            "runner_label": item.runner_label,
            "engine": item.engine,
            "engine_version": item.engine_version,
            "accelerator": item.accelerator,
            "accelerator_version": item.accelerator_version,
            "accelerator_variant": item.accelerator_variant,
            "platform": item.platform,
            **{f"route_{key}": value for key, value in item.route.items()},
        }
        for item in supported
    ]
    # NO_HARDWARE and INCONCLUSIVE cannot become matrix legs, but a diff
    # that covers only part of the planned coordinates must not report
    # overall success; aggregate gates on this list. UNSUPPORTED entries
    # are deliberately excluded by the release matrix and are not gaps.
    gaps = [
        {
            "run_key": item.run_key,
            "engine": item.engine,
            "engine_version": item.engine_version,
            "accelerator": item.accelerator,
            "accelerator_version": item.accelerator_version,
            "accelerator_variant": item.accelerator_variant,
            "platform": item.platform,
            "status": item.status,
            "reason": item.reason,
        }
        for item in coordinates
        if item.status in ("NO_HARDWARE", "INCONCLUSIVE")
    ]
    return {
        "catalog_sha256": catalog_sha256(candidate),
        "runner_package_version": installed_runner_package_version(),
        "diff": (
            None if diff is None else {name: len(items) for name, items in diff.items()}
        ),
        "coordinates": [vars(item) for item in coordinates],
        "matrix": {"include": includes},
        "verifiable": bool(includes),
        "gaps": gaps,
    }


def _parse_target(text: str) -> dict:
    """Parse engine=...,engine_version=...,key=value target arguments."""
    target = {}
    for part in text.split(","):
        key, sep, value = part.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise PlanError(f"Invalid target field {part!r} (expected key=value)")
        target[key.strip()] = value.strip()
    required = ("engine", "engine_version", "accelerator", "accelerator_version")
    missing = [name for name in required if name not in target]
    if missing:
        raise PlanError(f"Target is missing {', '.join(missing)}")
    return target


def main(argv: Optional[List[str]] = None) -> int:
    """CLI: export the packaged catalog, or write a plan document."""
    args = list(argv if argv is not None else sys.argv[1:])
    if not args or args[0] not in ("export", "plan"):
        print("usage: catalog_plan.py export [--out FILE]", file=sys.stderr)
        print(
            "       catalog_plan.py plan [--baseline FILE] --candidate FILE "
            "[--candidate packaged] --hardware FILE [--matrix FILE] "
            "[--target engine=...,engine_version=...] [--out FILE]",
            file=sys.stderr,
        )
        return 2
    command, args = args[0], args[1:]
    out = ""
    flags = {}
    positionals = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ("--out", "--baseline", "--candidate", "--hardware", "--matrix"):
            flags[arg] = args[index + 1]
            index += 2
        elif arg == "--target":
            flags[arg] = args[index + 1]
            index += 2
        else:
            positionals.append(arg)
            index += 1
    out = flags.get("--out", "")
    if command == "export":
        entries = packaged_catalog()
        text = json.dumps(entries, ensure_ascii=False, sort_keys=True, indent=2)
        if out:
            Path(out).write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0
    candidate = (
        packaged_catalog()
        if flags.get("--candidate") == "packaged"
        else load_catalog_entries(flags["--candidate"])
    )
    baseline = (
        load_catalog_entries(flags["--baseline"]) if "--baseline" in flags else None
    )
    explicit = _parse_target(flags["--target"]) if "--target" in flags else None
    plan = build_plan(
        baseline=baseline,
        candidate=candidate,
        hardware_path=flags["--hardware"],
        matrix_path=flags.get("--matrix"),
        explicit=explicit,
    )
    text = json.dumps(plan, ensure_ascii=False, indent=2)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
