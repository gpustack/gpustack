"""Unit tests for JUnit reconciliation and its configure-time wiring."""

import subprocess
import sys
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

from e2e.utils.junit_reconcile import junit_identity, reconcile_junit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _case(suite: Element, classname: str, name: str, outcome: str = "passed") -> None:
    case = SubElement(suite, "testcase", attrib={"classname": classname, "name": name})
    if outcome == "failed":
        SubElement(case, "failure")
    elif outcome == "error":
        SubElement(case, "error")
    elif outcome == "skipped":
        SubElement(case, "skipped")


def _write_junit(path: Path, cases: list) -> None:
    suite = Element("testsuite", attrib={"name": "e2e"})
    for classname, name, outcome in cases:
        _case(suite, classname, name, outcome)
    path.write_text(tostring(suite).decode(), encoding="utf-8")


NODEID = "e2e/tests/model/test_a.py::TestDeploy::test_deploy[nvidia]"


def test_junit_identity_maps_a_parametrized_nodeid():
    assert junit_identity(NODEID) == (
        "e2e.tests.model.test_a.TestDeploy",
        "test_deploy[nvidia]",
    )
    assert junit_identity("e2e/tests/test_b.py::test_plain") == (
        "e2e.tests.test_b",
        "test_plain",
    )


def test_agreeing_report_reconciles(tmp_path):
    junit = tmp_path / "junit.xml"
    _write_junit(
        junit, [("e2e.tests.model.test_a.TestDeploy", "test_deploy[nvidia]", "passed")]
    )

    problem = reconcile_junit(junit, [NODEID], [])

    assert problem is None


def test_selected_test_missing_from_junit_is_a_problem(tmp_path):
    junit = tmp_path / "junit.xml"
    _write_junit(junit, [])

    problem = reconcile_junit(junit, [NODEID], [])

    assert problem is not None
    assert "missing from JUnit" in problem


def test_junit_testcase_outside_the_selection_is_a_problem(tmp_path):
    junit = tmp_path / "junit.xml"
    _write_junit(
        junit,
        [
            ("e2e.tests.model.test_a.TestDeploy", "test_deploy[nvidia]", "passed"),
            ("e2e.tests.model.test_a.TestDeploy", "test_rogue[nvidia]", "passed"),
        ],
    )

    problem = reconcile_junit(junit, [NODEID], [])

    assert problem is not None
    assert "outside the selection" in problem


def test_failed_set_mismatch_is_a_problem(tmp_path):
    junit = tmp_path / "junit.xml"
    _write_junit(
        junit, [("e2e.tests.model.test_a.TestDeploy", "test_deploy[nvidia]", "failed")]
    )

    problem = reconcile_junit(junit, [NODEID], [])

    assert problem is not None
    assert "failed set mismatch" in problem


def test_setup_or_teardown_failure_counts_as_the_testcase_failing(tmp_path):
    junit = tmp_path / "junit.xml"
    # A phase failure anywhere in setup/call/teardown aggregates to the
    # testcase being failed, matching the JUnit error element the plugin
    # writes for a setup or teardown error.
    records = [
        {"nodeid": NODEID, "when": "setup", "outcome": "passed"},
        {"nodeid": NODEID, "when": "call", "outcome": "passed"},
        {"nodeid": NODEID, "when": "teardown", "outcome": "failed"},
    ]

    _write_junit(
        junit, [("e2e.tests.model.test_a.TestDeploy", "test_deploy[nvidia]", "error")]
    )
    problem = reconcile_junit(junit, [NODEID], records)

    assert problem is None


def test_missing_junit_file_is_a_problem(tmp_path):
    problem = reconcile_junit(tmp_path / "absent.xml", [NODEID], [])

    assert problem is not None
    assert "missing" in problem


def test_unparsable_junit_file_is_a_problem(tmp_path):
    junit = tmp_path / "junit.xml"
    junit.write_text("<testsuite><testcase>", encoding="utf-8")

    problem = reconcile_junit(junit, [NODEID], [])

    assert problem is not None
    assert "cannot be parsed" in problem


def test_release_run_generates_junit_at_the_configured_default(tmp_path):
    """The junit default is applied before the JUnit plugin reads it.

    A real pytest subprocess in release mode must produce the report at
    <artifacts_dir>/junit.xml even though no --junitxml was passed: the
    plugin consumes the option during pytest_configure, so wiring that
    only touches collection would silently generate nothing.
    """
    artifacts = tmp_path / "artifacts"
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "\n".join(
            [
                "release_validation: true",
                'run_id: "junit-wiring-001"',
                "test_mode: deploy",
                f"test:\n  artifacts_dir: {artifacts}",
                "target:",
                "  engine: vllm",
                '  engine_version: "9.9.9"',
                "  accelerator: cuda",
                '  accelerator_version: "12.9"',
                "  platform: linux/amd64",
                "gpu:",
                "  type: nvidia",
                "ssh:",
                "  host: \"\"",
            ]
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            "e2e/pytest.ini",
            "e2e/tests/model/test_dense_smoke.py",
            "--collect-only",
            "--e2e-config",
            str(config_file),
            "-m",
            "runner_release and vllm",
            "-p",
            "no:cacheprovider",
            "--alluredir",
            str(tmp_path / "allure"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )

    junit_files = list(artifacts.rglob("junit.xml"))
    assert junit_files, (
        "release run produced no junit.xml under the artifacts dir; "
        f"pytest rc={result.returncode}\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
    )
    manifest_dir = junit_files[0].parent
    assert (manifest_dir / "run-manifest.json").exists()
