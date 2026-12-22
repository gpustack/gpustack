"""Exercise the sync workflow's read-only checks without GitHub credentials."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


WORKFLOW = (
    Path(__file__).resolve().parents[2]
    / ".github/workflows/sync-community-backends.yml"
)
JOBS = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)["jobs"]


def _run_step(job, step_id, cwd, **env):
    step = next(s for s in JOBS[job]["steps"] if s.get("id") == step_id)
    return subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=cwd,
        # Only pass the inputs for this step so it cannot inherit CI credentials.
        env={
            "PATH": f"{cwd}:{Path(sys.executable).parent}:{os.environ['PATH']}",
            **env,
        },
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("spec", ["backend_name: two", "broken: [", "", None])
def test_partial_catalog_is_rejected_until_backend_directory_is_removed(tmp_path, spec):
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist/community-inference-backends.yaml").write_text(
        "- backend_name: one\n"
    )
    (tmp_path / "one").mkdir()
    (tmp_path / "one/spec.yaml").write_text("backend_name: one")
    other = tmp_path / "two"
    other.mkdir()
    if spec is not None:
        (other / "spec.yaml").write_text(spec)

    result = _run_step("bundle", "verify", tmp_path)
    assert result.returncode != 0
    if spec is None:
        assert result.stderr.strip() == "Missing backend spec: two/spec.yaml"

    (other / "spec.yaml").unlink(missing_ok=True)
    other.rmdir()
    result = _run_step("bundle", "verify", tmp_path)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "changed,lookup,expected",
    [
        (True, "exit 1", "changed=true\nreconcile=true\n"),
        (False, "echo true", "reconcile=true\n"),
        (False, "echo false", "reconcile=false\n"),
        (False, "exit 1", None),
    ],
)
def test_reconcile_only_changes_or_an_open_sync_pr(tmp_path, changed, lookup, expected):
    name = "community-inference-backends.yaml"
    assets = tmp_path / "gpustack/assets"
    assets.mkdir(parents=True)
    (assets / name).write_text("original")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    (tmp_path / "catalog").mkdir()
    (tmp_path / "catalog" / name).write_text("updated" if changed else "original")
    gh = tmp_path / "gh"
    gh.write_text(f"#!/bin/sh\n{lookup}\n")
    gh.chmod(0o755)
    output = tmp_path / "output"
    result = _run_step(
        "propose",
        "diff",
        tmp_path,
        RUNNER_TEMP=str(tmp_path),
        GITHUB_OUTPUT=str(output),
        GITHUB_REPOSITORY="gpustack/gpustack",
        GITHUB_REPOSITORY_OWNER="gpustack",
        SYNC_BRANCH=JOBS["propose"]["env"]["SYNC_BRANCH"],
    )
    if expected is None:
        assert result.returncode != 0
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert output.read_text() == expected
