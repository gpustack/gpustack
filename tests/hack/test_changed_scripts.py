"""Changed-file discovery maps source paths to targeted lint and pytest scopes."""

from pathlib import Path
import subprocess

import pytest

from hack.changed_files import (
    ROOT,
    filter_python_lint_files,
    list_changed_files,
    main,
    map_changed_to_test_targets,
    resolve_base_ref,
)


def test_filter_python_lint_files_skips_migrations_generated_and_non_python():
    files = [
        "gpustack/api/auth.py",
        "gpustack/client/generated_model_client.py",
        "gpustack/migrations/versions/2026_11_26_1000-b6e37a509d24_v2_4_0_database_changes.py",
        "hack/lint-changed.sh",
        "README.md",
        "tests/hack/test_changed_scripts.py",
    ]
    assert filter_python_lint_files(files) == [
        "gpustack/api/auth.py",
        "tests/hack/test_changed_scripts.py",
    ]


def test_map_changed_to_test_targets_maps_packages_and_prunes_redundant_children():
    changed = [
        "gpustack/routes/models.py",
        "tests/routes/test_model_rename.py",
        "gpustack/codegen/templates/client.py.jinja",
        "gpustack/scheduler/scheduler.py",
        "gpustack/logging.py",
        "charts/gpustack-chart/Chart.yaml",
    ]
    targets = map_changed_to_test_targets(ROOT, changed)
    assert targets == [
        "tests/charts",
        "tests/client/test_codegen_freshness.py",
        "tests/k8s",
        "tests/routers",
        "tests/routes",
        "tests/scheduler",
        "tests/server/test_scale_perf_invariants.py",
        "tests/test_logging.py",
    ]


def test_map_changed_to_test_targets_includes_direct_test_files_only(tmp_path):
    (tmp_path / "tests" / "utils").mkdir(parents=True)
    (tmp_path / "tests" / "utils" / "test_foo.py").write_text("", encoding="utf-8")
    (tmp_path / "tests" / "utils" / "helpers.py").write_text("", encoding="utf-8")

    targets = map_changed_to_test_targets(
        Path(tmp_path),
        ["tests/utils/test_foo.py", "tests/utils/helpers.py", "README.md"],
    )
    assert targets == ["tests/utils/test_foo.py"]


def test_resolve_base_ref_fails_when_explicit_ref_does_not_exist(capsys):
    with pytest.raises(ValueError, match="origin/maim"):
        resolve_base_ref(ROOT, explicit="origin/maim")

    assert main(["--mode", "base-ref", "--base-ref", "origin/maim"]) == 1
    assert "origin/maim" in capsys.readouterr().err


def test_deleted_source_file_maps_to_tests_while_excluded_from_lint(tmp_path):
    repo = tmp_path / "repo"
    (repo / "gpustack" / "utils").mkdir(parents=True)
    (repo / "tests" / "utils").mkdir(parents=True)
    src = repo / "gpustack" / "utils" / "search.py"
    test = repo / "tests" / "utils" / "test_search.py"
    src.write_text("VALUE = 1\n", encoding="utf-8")
    test.write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    def git(*args):
        subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )

    git("init")
    git("config", "user.email", "dev@example.com")
    git("config", "user.name", "Dev")
    git("add", ".")
    git("commit", "-m", "init")
    base_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    src.unlink()

    # Uncommitted deletion: excluded from lint files, preserved for test mapping.
    assert list_changed_files(repo, base_sha, include_deleted=False) == []
    deleted_included = list_changed_files(repo, base_sha, include_deleted=True)
    assert deleted_included == ["gpustack/utils/search.py"]
    assert map_changed_to_test_targets(repo, deleted_included) == ["tests/utils"]

    # Committed deletion + deleted test file: deleted source still triggers tests/utils,
    # while a deleted test file is not passed directly to pytest.
    test_gone = repo / "tests" / "utils" / "test_removed.py"
    assert not test_gone.exists()
    git("add", "-A")
    git("commit", "-m", "remove search")

    assert (
        list_changed_files(
            repo, base_sha, include_working_tree=False, include_deleted=False
        )
        == []
    )
    committed_deleted = list_changed_files(
        repo, base_sha, include_working_tree=False, include_deleted=True
    )
    assert committed_deleted == ["gpustack/utils/search.py"]
    assert map_changed_to_test_targets(
        repo, [*committed_deleted, "tests/utils/test_removed.py"]
    ) == ["tests/utils"]


def test_map_changed_to_test_targets_runs_tenant_isolation_tests():
    assert map_changed_to_test_targets(ROOT, ["gpustack/api/auth.py"]) == [
        "tests/api",
        "tests/routes/test_route_auth_invariants.py",
        "tests/routes/test_tenant_isolation_matrix.py",
    ]
    assert map_changed_to_test_targets(ROOT, ["gpustack/api/route_invariants.py"]) == [
        "tests/routes/test_route_auth_invariants.py",
        "tests/routes/test_tenant_isolation_invariants.py",
    ]
    assert map_changed_to_test_targets(ROOT, ["gpustack/api/tenant.py"]) == [
        "tests/api",
        "tests/routes/test_route_auth_invariants.py",
        "tests/routes/test_tenant_isolation_invariants.py",
        "tests/routes/test_tenant_isolation_matrix.py",
    ]
    assert map_changed_to_test_targets(ROOT, ["gpustack/schemas/models.py"]) == [
        "tests/routes/test_tenant_isolation_invariants.py",
        "tests/routes/test_tenant_isolation_matrix.py",
        "tests/schemas",
    ]


def test_map_changed_to_test_targets_runs_scale_perf_invariants():
    assert map_changed_to_test_targets(
        ROOT, ["gpustack/server/worker_derived_cache.py"]
    ) == ["tests/server"]
    assert map_changed_to_test_targets(ROOT, ["gpustack/routes/clusters.py"]) == [
        "tests/routers",
        "tests/routes",
        "tests/server/test_scale_perf_invariants.py",
    ]
    assert map_changed_to_test_targets(ROOT, ["gpustack/scheduler/evaluator.py"]) == [
        "tests/scheduler",
        "tests/server/test_scale_perf_invariants.py",
    ]
    assert map_changed_to_test_targets(ROOT, ["gpustack/exporter/exporter.py"]) == [
        "tests/exporter",
        "tests/server/test_scale_perf_invariants.py",
    ]
