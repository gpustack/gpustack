"""Declarative applicability and hardware requirements for release cases."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import yaml

from .targets import EngineTarget

SUPPORTED = "supported"
UNSUPPORTED = "UNSUPPORTED"
DEFAULT_MATRIX_PATH = Path(__file__).parent.parent / "release_matrix.yaml"
_MATCH_FIELDS = {
    "accelerator",
    "accelerator_variant",
    "platform",
    "engine_version",
    "gpu_model",
    "compute_capability",
}


@dataclass(frozen=True)
class HardwareRequirements:
    min_gpus: int = 1
    min_gpus_per_worker: int = 1


@dataclass(frozen=True)
class SupportRule:
    match: Dict[str, Tuple[str, ...]]
    status: str
    reason: str = ""
    hardware: HardwareRequirements = field(default_factory=HardwareRequirements)


@dataclass(frozen=True)
class ReleaseCase:
    case_id: str
    engine: str
    nodeid: str
    rules: Tuple[SupportRule, ...]


@dataclass(frozen=True)
class ExecutionTarget:
    engine_target: EngineTarget
    case_id: str
    nodeid: str
    hardware: HardwareRequirements

    @property
    def target_id(self) -> str:
        return f"{self.engine_target.target_id}/{self.case_id}"


@dataclass(frozen=True)
class Exclusion:
    case_id: str
    nodeid: str
    reason: str
    status: str = UNSUPPORTED


@dataclass(frozen=True)
class SelectionProblem:
    nodeid: str
    reason: str


@dataclass
class SelectionPlan:
    targets: List[ExecutionTarget] = field(default_factory=list)
    excluded: List[Exclusion] = field(default_factory=list)
    problems: List[SelectionProblem] = field(default_factory=list)
    out_of_scope: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ReleaseMatrix:
    cases: Tuple[ReleaseCase, ...]

    def by_nodeid(self) -> Dict[str, ReleaseCase]:
        return {case.nodeid: case for case in self.cases}


def base_nodeid(nodeid: str) -> str:
    value = nodeid.split("[", 1)[0]
    return value.removeprefix("e2e/")


def _strings(value, field_name: str) -> Tuple[str, ...]:
    values = value if isinstance(value, list) else [value]
    if not values or not all(isinstance(item, str) and item.strip() for item in values):
        raise ValueError(f"{field_name} must contain non-empty strings")
    return tuple(item.strip() for item in values)


def _hardware(data: Optional[dict], case_id: str) -> HardwareRequirements:
    data = data or {}
    unknown = set(data) - {"min_gpus", "min_gpus_per_worker"}
    if unknown:
        raise ValueError(
            f"Case {case_id} has unknown hardware fields: {sorted(unknown)}"
        )
    values = {name: data.get(name, 1) for name in ("min_gpus", "min_gpus_per_worker")}
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 1
        for value in values.values()
    ):
        raise ValueError(
            f"Case {case_id} hardware requirements must be positive integers"
        )
    return HardwareRequirements(**values)


def _rule(data: dict, case_id: str) -> SupportRule:
    if not isinstance(data, dict):
        raise ValueError(f"Case {case_id} rules must be mappings")
    unknown = set(data) - {"match", "status", "reason", "hardware"}
    if unknown:
        raise ValueError(f"Case {case_id} has unknown rule fields: {sorted(unknown)}")
    match = data.get("match")
    status = data.get("status")
    if not isinstance(match, dict) or not match:
        raise ValueError(f"Case {case_id} rules require a non-empty match")
    unknown_match = set(match) - _MATCH_FIELDS
    if unknown_match:
        raise ValueError(
            f"Case {case_id} has unknown match fields: {sorted(unknown_match)}"
        )
    if status not in (SUPPORTED, "unsupported"):
        raise ValueError(f"Case {case_id} rule status must be supported or unsupported")
    reason = str(data.get("reason") or "").strip()
    if status == "unsupported" and not reason:
        raise ValueError(f"Case {case_id} unsupported rules require a reason")
    if status == SUPPORTED and reason:
        raise ValueError(f"Case {case_id} supported rules cannot have a reason")
    return SupportRule(
        match={
            key: _strings(value, f"Case {case_id} match.{key}")
            for key, value in match.items()
        },
        status=status,
        reason=reason,
        hardware=_hardware(data.get("hardware"), case_id),
    )


def load_release_matrix(path: Optional[Path] = None) -> ReleaseMatrix:
    matrix_path = Path(path or DEFAULT_MATRIX_PATH)
    try:
        data = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Release matrix cannot be loaded: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Release matrix must be a mapping")
    if data.get("schema_version") != 1:
        raise ValueError("Release matrix schema_version must be 1")
    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Release matrix requires at least one case")
    cases = []
    seen_ids = set()
    seen_nodeids = set()
    for raw in raw_cases:
        if not isinstance(raw, dict) or set(raw) - {"id", "engine", "nodeid", "rules"}:
            raise ValueError("Release cases require only id, engine, nodeid and rules")
        case_id = str(raw.get("id") or "").strip()
        engine = str(raw.get("engine") or "").strip().lower()
        nodeid = base_nodeid(str(raw.get("nodeid") or "").strip())
        if not case_id or not engine or not nodeid:
            raise ValueError("Release cases require id, engine and nodeid")
        if case_id in seen_ids or nodeid in seen_nodeids:
            raise ValueError(f"Duplicate release matrix case: {case_id or nodeid}")
        raw_rules = raw.get("rules")
        if not isinstance(raw_rules, list) or not raw_rules:
            raise ValueError(f"Case {case_id} requires rules")
        cases.append(
            ReleaseCase(
                case_id=case_id,
                engine=engine,
                nodeid=nodeid,
                rules=tuple(_rule(rule, case_id) for rule in raw_rules),
            )
        )
        seen_ids.add(case_id)
        seen_nodeids.add(nodeid)
    return ReleaseMatrix(cases=tuple(cases))


def _matches(rule: SupportRule, target: EngineTarget) -> bool:
    return all(getattr(target, key) in values for key, values in rule.match.items())


def build_selection_plan(
    matrix: ReleaseMatrix, engine_target: EngineTarget, nodeids: Iterable[str]
) -> SelectionPlan:
    plan = SelectionPlan()
    cases = matrix.by_nodeid()
    requested = list(dict.fromkeys(base_nodeid(nodeid) for nodeid in nodeids))
    for nodeid in requested:
        case = cases.get(nodeid)
        if case is None:
            plan.problems.append(
                SelectionProblem(
                    nodeid=nodeid, reason="No release matrix case declares this test"
                )
            )
            continue
        if case.engine != engine_target.engine.lower():
            plan.out_of_scope.append(nodeid)
            continue
        rule = next(
            (rule for rule in case.rules if _matches(rule, engine_target)), None
        )
        if rule is None:
            plan.problems.append(
                SelectionProblem(
                    nodeid=nodeid,
                    reason=f"No support rule matches {engine_target.target_id}",
                )
            )
        elif rule.status == "unsupported":
            plan.excluded.append(
                Exclusion(case_id=case.case_id, nodeid=nodeid, reason=rule.reason)
            )
        else:
            plan.targets.append(
                ExecutionTarget(
                    engine_target=engine_target,
                    case_id=case.case_id,
                    nodeid=nodeid,
                    hardware=rule.hardware,
                )
            )
    return plan
