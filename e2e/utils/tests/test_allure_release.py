"""Unit tests for the Allure release-validation summary."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from e2e.conftest import pytest_sessionfinish
from e2e.utils.allure_release import write_release_summary
from e2e.utils.release_report import ReleaseStatus


def _manifest(status=ReleaseStatus.PASS.value) -> dict:
    return {
        "schema_version": 2,
        "target": {
            "engine": "vLLM",
            "engine_version": "0.32.0",
            "accelerator": "cuda",
            "accelerator_version": "12.9",
            "platform": "linux/amd64",
            "run_id": "run-123",
        },
        "selection": {
            "targets": [{"case_id": "dense", "nodeid": "tests/a.py::test_a"}],
            "excluded": [],
            "problems": [],
            "out_of_scope": [],
        },
        "runner": {"docker_image": "gpustack/runner:cuda12.9-vllm0.32.0"},
        "hardware": {"status": "PASS"},
        "tests": [{"nodeid": "tests/a.py::test_a", "outcome": "passed"}],
        "models": [{"model_name": "model-a", "trusted": True}],
        "summary": {
            "status": status,
            "exit_code": 0 if status == ReleaseStatus.PASS.value else 1,
            "tests_run": 0 if status == ReleaseStatus.NO_RUNNER.value else 1,
            "tests_skipped": 0,
            "validated_models": 1,
            "trusted": status == ReleaseStatus.PASS.value,
            "reasons": [] if status == ReleaseStatus.PASS.value else [status],
            "trust_errors": [] if status == ReleaseStatus.PASS.value else [status],
        },
    }


def _single_result(alluredir) -> dict:
    result_files = list(alluredir.glob("*-result.json"))
    assert len(result_files) == 1
    return json.loads(result_files[0].read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "release_status,allure_status",
    [
        (ReleaseStatus.PASS.value, "passed"),
        (ReleaseStatus.FAIL.value, "failed"),
        (ReleaseStatus.UNSUPPORTED.value, "broken"),
        (ReleaseStatus.NO_RUNNER.value, "broken"),
        (ReleaseStatus.NO_HARDWARE.value, "broken"),
        (ReleaseStatus.INCONCLUSIVE.value, "broken"),
    ],
)
def test_release_status_and_manifest_are_written(
    tmp_path, release_status, allure_status
):
    manifest = _manifest(release_status)
    target_id = "vllm-0.32.0-cuda12.9-linux-amd64"

    write_release_summary(str(tmp_path), target_id, manifest)

    result = _single_result(tmp_path)
    assert result["status"] == allure_status
    assert result["name"] == f"Runner Release Validation: {target_id}"
    assert result["stage"] == "finished"
    assert result["statusDetails"]["message"]
    parameters = {item["name"]: item["value"] for item in result["parameters"]}
    assert parameters == {
        "run_id": "run-123",
        "target_id": target_id,
        "release_status": release_status,
        "trusted": str(release_status == ReleaseStatus.PASS.value).lower(),
    }
    labels = {item["name"]: item["value"] for item in result["labels"]}
    assert labels["feature"] == "Runner Release Validation"
    assert labels["story"] == "Release Validation Summary"

    attachment = result["attachments"][0]
    assert attachment["name"] == "run-manifest.json"
    assert attachment["type"] == "application/json"
    attached_manifest = json.loads((tmp_path / attachment["source"]).read_text())
    assert attached_manifest == manifest


def test_no_runner_summary_needs_no_pytest_results(tmp_path):
    manifest = _manifest(ReleaseStatus.NO_RUNNER.value)
    manifest["runner"] = None
    manifest["hardware"] = None
    manifest["tests"] = []
    manifest["models"] = []
    manifest["summary"]["validated_models"] = 0

    write_release_summary(str(tmp_path), "target-a", manifest)

    result = _single_result(tmp_path)
    assert result["status"] == "broken"
    attachment = result["attachments"][0]
    attached_manifest = json.loads((tmp_path / attachment["source"]).read_text())
    assert attached_manifest["summary"]["status"] == "NO_RUNNER"
    assert attached_manifest["tests"] == []


def test_repeated_runs_have_unique_results_and_stable_history(tmp_path):
    first = _manifest()
    second = _manifest()
    second["target"]["run_id"] = "run-456"

    write_release_summary(str(tmp_path), "target-a", first)
    write_release_summary(str(tmp_path), "target-a", second)

    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in tmp_path.glob("*-result.json")
    ]
    assert len(results) == 2
    assert len({result["uuid"] for result in results}) == 2
    assert len({result["historyId"] for result in results}) == 1
    attachment_sources = {result["attachments"][0]["source"] for result in results}
    assert len(attachment_sources) == 2
    for source in attachment_sources:
        assert (tmp_path / source).is_file()


def test_allure_write_failure_does_not_change_release_exit_code(monkeypatch, tmp_path):
    summary = _manifest(ReleaseStatus.NO_RUNNER.value)["summary"]
    manifest = _manifest(ReleaseStatus.NO_RUNNER.value)
    reporter = Mock()
    reporter.finish.return_value = summary
    reporter.build_manifest.return_value = manifest
    reporter.target = SimpleNamespace(target_id="target-a")
    reporter.artifacts_dir = tmp_path
    reporter.provenance = {}
    config = Mock()
    config._release_reporter = reporter
    config.option = SimpleNamespace(xmlpath=None)
    config.getoption.return_value = str(tmp_path)
    session = SimpleNamespace(config=config, exitstatus=0)
    write_summary = Mock(side_effect=RuntimeError("Allure unavailable"))
    monkeypatch.setattr("e2e.conftest.write_release_summary", write_summary)

    pytest_sessionfinish(session, 0)

    assert session.exitstatus == 1
    reporter.finish.assert_called_once_with(exit_code=0)
    reporter.build_manifest.assert_called_once_with(summary)
    write_summary.assert_called_once_with(
        alluredir=str(tmp_path),
        target_id="target-a",
        manifest=manifest,
    )
