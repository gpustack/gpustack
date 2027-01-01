"""Unit tests for release outcome classification and manifest schema."""

import json

from e2e.utils.release_matrix import (
    ExecutionTarget,
    Exclusion,
    HardwareRequirements,
    SelectionPlan,
    SelectionProblem,
)
from e2e.utils.release_report import ReleaseReporter, ReleaseStatus
from e2e.utils.targets import EngineTarget

NODEID = "tests/model/test_model.py::test_deploy"


def _target() -> EngineTarget:
    return EngineTarget(
        engine="vLLM",
        engine_version="0.32.0",
        accelerator="cuda",
        accelerator_version="12.9",
        platform="linux/amd64",
    )


def _execution_target() -> ExecutionTarget:
    return ExecutionTarget(
        engine_target=_target(),
        case_id="dense",
        nodeid=NODEID,
        hardware=HardwareRequirements(),
    )


def _reporter(tmp_path, selection=None, provenance=None) -> ReleaseReporter:
    if selection is None:
        selection = SelectionPlan(targets=[_execution_target()])
    if provenance is None:
        provenance = {
            "gpustack_git_sha": "a" * 40,
            "server_image": "gpustack/gpustack:dev",
        }
    return ReleaseReporter(
        target=_target(),
        selection=selection,
        artifacts_dir=str(tmp_path),
        provenance=provenance,
    )


def _pass(reporter: ReleaseReporter) -> None:
    reporter.record_test(NODEID, "setup", "passed")
    reporter.record_test(NODEID, "call", "passed")
    reporter.record_test(NODEID, "teardown", "passed")
    reporter.record_model({"name": "model-a", "trusted": True})


def test_pass_is_the_only_trusted_outcome(tmp_path):
    reporter = _reporter(tmp_path)
    _pass(reporter)

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "PASS"
    assert summary["trusted"] is True
    assert summary["exit_code"] == 0


def test_selected_test_skip_is_inconclusive_and_nonzero(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.record_test(NODEID, "call", "skipped", "missing audio")
    reporter.record_model({"name": "model-a", "trusted": True})

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "INCONCLUSIVE"
    assert summary["trusted"] is False
    assert summary["exit_code"] == 1
    assert summary["tests_skipped"] == 1
    assert "missing audio" in summary["reasons"][0]


def test_failure_takes_precedence_over_a_skip(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.record_test(NODEID, "call", "skipped", "missing input")
    reporter.record_test(NODEID, "teardown", "failed")

    summary = reporter.finish(exit_code=1)

    assert summary["status"] == "FAIL"
    assert summary["exit_code"] == 1


def test_selected_target_without_a_passed_test_is_inconclusive(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.record_test(NODEID, "setup", "passed")
    reporter.record_model({"name": "model-a", "trusted": True})

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "INCONCLUSIVE"
    assert "No executed tests" in summary["reasons"]


def test_missing_model_evidence_is_inconclusive(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.record_test(NODEID, "call", "passed")

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "INCONCLUSIVE"
    assert "No validated models" in summary["reasons"]


def test_untrusted_model_evidence_is_a_failure(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.record_test(NODEID, "call", "passed")
    reporter.record_model({"name": "model-a", "trusted": False})

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "FAIL"


def test_all_unsupported_selection_has_no_test_or_skip_count(tmp_path):
    selection = SelectionPlan(
        excluded=[Exclusion("fp8", NODEID, "not supported on Ascend")]
    )
    reporter = _reporter(tmp_path, selection)
    reporter.stop(ReleaseStatus.UNSUPPORTED, "No supported release cases")

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "UNSUPPORTED"
    assert summary["exit_code"] == 1
    assert summary["tests_run"] == 0
    assert summary["tests_skipped"] == 0
    assert summary["excluded_unsupported"] == 1


def test_no_runner_is_recorded_without_a_validator(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.stop(ReleaseStatus.NO_RUNNER, "No runner matches target")

    summary = reporter.finish(exit_code=0)
    manifest = json.loads((tmp_path / "run-manifest.json").read_text())

    assert summary["status"] == "NO_RUNNER"
    assert summary["exit_code"] == 1
    assert manifest["schema_version"] == 3
    assert manifest["summary"]["status"] == "NO_RUNNER"
    assert manifest["runner"] is None
    assert reporter.build_manifest(summary) == manifest


def test_no_hardware_keeps_preflight_evidence(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.record_hardware({"status": "NO_HARDWARE", "workers": [], "missing": []})
    reporter.stop(ReleaseStatus.NO_HARDWARE, "No matching GPU")

    summary = reporter.finish(exit_code=0)
    manifest = json.loads((tmp_path / "run-manifest.json").read_text())

    assert summary["status"] == "NO_HARDWARE"
    assert manifest["hardware"]["status"] == "NO_HARDWARE"


def test_matrix_problem_is_inconclusive_not_unsupported(tmp_path):
    selection = SelectionPlan(
        problems=[SelectionProblem(NODEID, "No support rule matches")]
    )
    reporter = _reporter(tmp_path, selection)

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "INCONCLUSIVE"
    assert summary["excluded_unsupported"] == 0


def test_existing_pytest_failure_exit_code_is_preserved(tmp_path):
    reporter = _reporter(tmp_path)
    _pass(reporter)

    summary = reporter.finish(exit_code=2)

    assert summary["status"] == "FAIL"
    assert summary["exit_code"] == 2


def test_manifest_does_not_record_credentials(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.stop(ReleaseStatus.NO_RUNNER, "No runner")
    reporter.finish(exit_code=0)

    content = (tmp_path / "run-manifest.json").read_text()

    for forbidden in ('"env"', '"api_key"', '"password"', '"token"'):
        assert forbidden not in content


def test_incomplete_provenance_is_inconclusive(tmp_path):
    reporter = _reporter(tmp_path, provenance={})
    _pass(reporter)

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "INCONCLUSIVE"
    assert "Provenance incomplete" in summary["reasons"][0]
    assert "gpustack_git_sha" in summary["reasons"][0]
    assert "server_image" in summary["reasons"][0]


def test_failure_beats_missing_provenance(tmp_path):
    reporter = _reporter(tmp_path, provenance={})
    reporter.record_test(NODEID, "call", "failed")

    summary = reporter.finish(exit_code=1)

    assert summary["status"] == "FAIL"


def test_reconciliation_problem_is_inconclusive(tmp_path):
    reporter = _reporter(tmp_path)
    _pass(reporter)
    reporter.record_reconciliation("JUnit report is missing: x")

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "INCONCLUSIVE"
    assert "JUnit report is missing" in summary["reasons"][0]


def test_failure_beats_a_reconciliation_problem(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.record_test(NODEID, "call", "failed")
    reporter.record_reconciliation("failed set mismatch")

    summary = reporter.finish(exit_code=1)

    assert summary["status"] == "FAIL"


def test_manifest_records_provenance_and_junit_blocks(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.set_selection_evidence(["tests/model/test_a.py::test_x[nvidia]"])
    reporter.set_server_evidence(
        {
            "server_container": "gpustack-e2e-run-1-shared-server",
            "server_image": "gpustack/gpustack:dev",
            "server_image_id": "sha256:aaa",
            "server_image_digest": "sha256:bbb",
        }
    )
    reporter.set_junit_evidence("/tmp/junit.xml", None)
    _pass(reporter)
    reporter.finish(exit_code=0)

    manifest = json.loads((tmp_path / "run-manifest.json").read_text())

    assert manifest["provenance"]["gpustack_git_sha"] == "a" * 40
    assert manifest["provenance"]["selected_test_count"] == 1
    assert manifest["provenance"]["selected_nodeids"] == [
        "tests/model/test_a.py::test_x[nvidia]"
    ]
    assert manifest["provenance"]["server_image"] == "gpustack/gpustack:dev"
    assert manifest["provenance"]["server_image_digest"] == "sha256:bbb"
    assert manifest["junit"] == {"path": "/tmp/junit.xml", "problem": None}


def test_required_catalog_evidence_gates_the_trust_decision(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.require_catalog()
    _pass(reporter)

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "INCONCLUSIVE"
    assert "catalog" in summary["reasons"][0]


def test_required_catalog_hash_mismatch_is_inconclusive(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.require_catalog()
    reporter.set_catalog_evidence(
        {
            "delivery": "custom-runner-source",
            "expected_sha256": "a" * 64,
            "server_sha256": "b" * 64,
        }
    )
    _pass(reporter)

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "INCONCLUSIVE"
    assert "do not match" in summary["reasons"][0]


def test_matching_catalog_evidence_keeps_a_pass(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.require_catalog()
    reporter.set_catalog_evidence(
        {
            "delivery": "custom-runner-source",
            "package_version": "0.1.34",
            "expected_sha256": "a" * 64,
            "server_sha256": "a" * 64,
            "entry_count": 120,
        }
    )
    _pass(reporter)

    summary = reporter.finish(exit_code=0)

    assert summary["status"] == "PASS"


def test_failure_beats_a_missing_catalog(tmp_path):
    reporter = _reporter(tmp_path)
    reporter.require_catalog()
    reporter.record_test(NODEID, "call", "failed")

    summary = reporter.finish(exit_code=1)

    assert summary["status"] == "FAIL"
