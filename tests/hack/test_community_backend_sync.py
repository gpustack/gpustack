"""Exercise the sync workflow's read-only checks without GitHub credentials."""

import os
from pathlib import Path
import shutil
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


@pytest.fixture
def community(tmp_path):
    (tmp_path / "hack").mkdir()
    shutil.copy(
        WORKFLOW.parents[2] / "hack/bundle_community_backends.py", tmp_path / "hack"
    )
    root = tmp_path / "community"
    backend = root / "one"
    backend.mkdir(parents=True)
    (backend / "spec.yaml").write_text(
        "backend_name: one\nversion_configs: {v1: {image_name: example:v1}}\n"
    )
    (backend / "logo.png").write_bytes(b"logo")
    return root


def test_only_community_data_is_bundled(tmp_path, community):
    (community / "scripts").mkdir()
    (community / "scripts/bundle.py").write_text("raise SystemExit(1)")
    (community / "yaml.py").write_text("raise SystemExit(1)")
    (community / "dist").mkdir()
    (community / "dist/community-inference-backends.yaml").write_text("stale")
    result = _run_step("bundle", "bundle", tmp_path)
    assert result.returncode == 0, result.stderr
    output = tmp_path / "dist/community-inference-backends.yaml"
    assert yaml.safe_load(output.read_text()) == [
        {
            "backend_name": "one",
            "version_configs": {"v1": {"image_name": "example:v1"}},
            "icon": "data:image/png;base64,bG9nbw==",
        }
    ]


@pytest.mark.parametrize("link", ["two", "one/spec.yaml", "one/logo.png"])
def test_bundle_rejects_symlinks(tmp_path, community, link):
    path = community / link
    if link == "two":
        path.symlink_to(community / "one", target_is_directory=True)
    else:
        path.rename(tmp_path / "outside")
        path.symlink_to(tmp_path / "outside")
    result = _run_step("bundle", "bundle", tmp_path)
    assert result.returncode != 0
    assert link in result.stderr
    assert not (tmp_path / "dist").exists()


@pytest.mark.parametrize(
    "invalid",
    [
        "missing spec",
        "invalid yaml",
        "duplicate",
        "missing image",
        "unknown version",
        "missing logo",
        "oversized logo",
    ],
)
def test_partial_catalog_is_rejected_until_backend_directory_is_removed(
    tmp_path, community, invalid
):
    other = community / "two"
    shutil.copytree(community / "one", other)
    source = other / "spec.yaml"
    logo = other / "logo.png"
    spec = yaml.safe_load(source.read_text())
    if invalid != "duplicate":
        spec["backend_name"] = "two"
    if invalid == "missing image":
        spec["version_configs"]["v1"] = {}
    if invalid == "unknown version":
        spec["default_version"] = "v2"
    source.write_text(yaml.safe_dump(spec))
    if invalid == "missing spec":
        source.unlink()
    if invalid == "invalid yaml":
        source.write_text("broken: [")
    if invalid == "missing logo":
        logo.unlink()
    if invalid == "oversized logo":
        logo.write_bytes(b"x" * 49135)

    result = _run_step("bundle", "bundle", tmp_path)
    assert result.returncode != 0
    assert not (tmp_path / "dist").exists()
    if invalid == "missing spec":
        assert "community/two/spec.yaml" in result.stderr

    shutil.rmtree(other)
    result = _run_step("bundle", "bundle", tmp_path)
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
