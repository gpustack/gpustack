"""Secret-free outcome reporting for runner release validation."""

import json
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import List, Optional

from .release_matrix import SelectionPlan, base_nodeid
from .targets import EngineTarget


class ReleaseStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNSUPPORTED = "UNSUPPORTED"
    NO_RUNNER = "NO_RUNNER"
    NO_HARDWARE = "NO_HARDWARE"
    INCONCLUSIVE = "INCONCLUSIVE"


class ReleaseReporter:
    def __init__(
        self,
        target: EngineTarget,
        selection: SelectionPlan,
        artifacts_dir: str,
        provenance: Optional[dict] = None,
    ):
        self.target = target
        self.selection = selection
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.provenance = dict(provenance or {})
        self.reconciliation: List[str] = []
        self.junit: Optional[dict] = None
        self.catalog_required = False
        self.runner: Optional[dict] = None
        self.hardware: Optional[dict] = None
        self.tests: List[dict] = []
        self.models: List[dict] = []
        self.early_status: Optional[ReleaseStatus] = None
        self.early_reasons: List[str] = []
        self._write()

    def set_runner(self, runner: dict) -> None:
        self.runner = runner
        self._write()

    def stop(self, status: ReleaseStatus, reason: str) -> None:
        if self.early_status is None:
            self.early_status = status
        if reason not in self.early_reasons:
            self.early_reasons.append(reason)
        self._write()

    def record_hardware(self, evidence: dict) -> None:
        self.hardware = evidence
        self._write()

    def record_test(
        self, nodeid: str, when: str, outcome: str, reason: str = ""
    ) -> None:
        self.tests.append(
            {
                "nodeid": nodeid,
                "case_id": self.case_id(nodeid),
                "when": when,
                "outcome": outcome,
                "reason": reason,
            }
        )
        self._write()

    def record_model(self, model: dict) -> None:
        self.models.append(model)
        self._write()

    def set_selection_evidence(self, selected_nodeids: List[str]) -> None:
        """Record the final parametrized selection that powers the run."""
        self.provenance["selected_test_count"] = len(selected_nodeids)
        self.provenance["selected_nodeids"] = list(selected_nodeids)
        self._write()

    def set_server_evidence(self, evidence: dict) -> None:
        """Merge shared-server image evidence into the provenance block."""
        self.provenance.update(evidence)
        self._write()

    def record_reconciliation(self, reason: str) -> None:
        """Record a JUnit reconciliation problem for the final decision."""
        if reason not in self.reconciliation:
            self.reconciliation.append(reason)
        self._write()

    def set_junit_evidence(self, path: str, problem: Optional[str]) -> None:
        """Record the JUnit report location and its reconciliation verdict."""
        self.junit = {"path": path, "problem": problem}
        self._write()

    def require_catalog(self) -> None:
        """Mark the run as one that must prove its runner catalog."""
        self.catalog_required = True

    def set_catalog_evidence(self, evidence: dict) -> None:
        """Record the effective server runner catalog in the provenance."""
        self.provenance["catalog"] = evidence
        self._write()

    def case_id(self, nodeid: str) -> str:
        base = base_nodeid(nodeid)
        target = next(
            (target for target in self.selection.targets if target.nodeid == base), None
        )
        return target.case_id if target else ""

    @property
    def tests_run(self) -> int:
        return sum(
            test["when"] == "call" and test["outcome"] != "skipped"
            for test in self.tests
        )

    @property
    def tests_skipped(self) -> int:
        return sum(
            test["when"] in ("setup", "call") and test["outcome"] == "skipped"
            for test in self.tests
        )

    def _selection_data(self) -> dict:
        return {
            "targets": [
                {
                    "case_id": target.case_id,
                    "nodeid": target.nodeid,
                    "target_id": target.target_id,
                    "hardware": asdict(target.hardware),
                }
                for target in self.selection.targets
            ],
            "excluded": [asdict(item) for item in self.selection.excluded],
            "problems": [asdict(item) for item in self.selection.problems],
            "out_of_scope": list(self.selection.out_of_scope),
        }

    def _catalog_problem(self) -> Optional[str]:
        """Why the required runner catalog evidence is untrustworthy."""
        if not self.catalog_required:
            return None
        catalog = self.provenance.get("catalog") or {}
        expected = catalog.get("expected_sha256")
        if not expected or expected != catalog.get("server_sha256"):
            return "Runner catalog evidence missing or hashes do not match"
        return None

    def _decide(self, exit_code: int) -> tuple[ReleaseStatus, List[str]]:
        if self.early_status is not None:
            return self.early_status, list(self.early_reasons)
        if self.selection.problems:
            return ReleaseStatus.INCONCLUSIVE, [
                problem.reason for problem in self.selection.problems
            ]
        if not self.selection.targets:
            if self.selection.excluded:
                return ReleaseStatus.UNSUPPORTED, [
                    f"{item.case_id}: {item.reason}" for item in self.selection.excluded
                ]
            return ReleaseStatus.INCONCLUSIVE, ["No release cases were requested"]
        failed = [test for test in self.tests if test["outcome"] == "failed"]
        if failed:
            return ReleaseStatus.FAIL, [
                f"{test['nodeid']} {test['when']} failed" for test in failed
            ]
        # Provenance and reconciliation gaps are judged after real failures
        # so an INCONCLUSIVE verdict never hides a FAIL.
        missing_provenance = [
            name
            for name in ("gpustack_git_sha", "server_image")
            if not str(self.provenance.get(name) or "").strip()
        ]
        if missing_provenance:
            return ReleaseStatus.INCONCLUSIVE, [
                f"Provenance incomplete: missing {', '.join(missing_provenance)}"
            ]
        catalog_problem = self._catalog_problem()
        if catalog_problem:
            return ReleaseStatus.INCONCLUSIVE, [catalog_problem]
        if self.reconciliation:
            return ReleaseStatus.INCONCLUSIVE, list(self.reconciliation)
        skipped = [
            test
            for test in self.tests
            if test["when"] in ("setup", "call") and test["outcome"] == "skipped"
        ]
        if skipped:
            return ReleaseStatus.INCONCLUSIVE, [
                f"{test['nodeid']}: {test['reason'] or 'skipped'}" for test in skipped
            ]
        if self.tests_run <= 0:
            return ReleaseStatus.INCONCLUSIVE, ["No executed tests"]
        passed = {
            base_nodeid(test["nodeid"])
            for test in self.tests
            if test["when"] == "call" and test["outcome"] == "passed"
        }
        uncovered = [
            target.case_id
            for target in self.selection.targets
            if target.nodeid not in passed
        ]
        if uncovered:
            return ReleaseStatus.INCONCLUSIVE, [
                "No passed test for release cases: " + ", ".join(uncovered)
            ]
        if any(not model.get("trusted") for model in self.models):
            return ReleaseStatus.FAIL, ["One or more models failed evidence validation"]
        if not self.models:
            return ReleaseStatus.INCONCLUSIVE, ["No validated models"]
        if exit_code != 0:
            return ReleaseStatus.FAIL, [f"pytest exit code is {exit_code}"]
        return ReleaseStatus.PASS, []

    def finish(self, exit_code: int) -> dict:
        status, reasons = self._decide(exit_code)
        final_exit_code = (
            exit_code if exit_code != 0 or status == ReleaseStatus.PASS else 1
        )
        summary = {
            "status": status.value,
            "exit_code": final_exit_code,
            "tests_run": self.tests_run,
            "tests_skipped": self.tests_skipped,
            "excluded_unsupported": len(self.selection.excluded),
            "validated_models": len(self.models),
            "trusted": status == ReleaseStatus.PASS,
            "reasons": reasons,
            "trust_errors": reasons,
        }
        self._write(summary)
        return summary

    def build_manifest(self, summary: Optional[dict] = None) -> dict:
        return {
            "schema_version": 3,
            "target": asdict(self.target),
            "provenance": self.provenance,
            "selection": self._selection_data(),
            "runner": self.runner,
            "hardware": self.hardware,
            "junit": self.junit,
            "tests": self.tests,
            "models": self.models,
            "summary": summary
            or {
                "status": ReleaseStatus.INCONCLUSIVE.value,
                "trusted": False,
                "reasons": ["Run has not finished"],
                "trust_errors": ["Run has not finished"],
            },
        }

    def _write(self, summary: Optional[dict] = None) -> None:
        manifest = self.build_manifest(summary)
        path = self.artifacts_dir / "run-manifest.json"
        path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
