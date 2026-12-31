#!/usr/bin/env python3
"""Resolve git-changed files and map them to targeted lint and pytest paths."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from typing import Iterable, List, Optional, Sequence, Set

ROOT = Path(__file__).resolve().parents[1]

SPECIAL_TEST_MAP = {
    "gpustack/api/auth.py": [
        "tests/api",
        "tests/routes/test_route_auth_invariants.py",
        "tests/routes/test_tenant_isolation_matrix.py",
    ],
    "gpustack/api/route_invariants.py": [
        "tests/routes/test_route_auth_invariants.py",
        "tests/routes/test_tenant_isolation_invariants.py",
    ],
    "gpustack/api/tenant.py": [
        "tests/api",
        "tests/routes/test_route_auth_invariants.py",
        "tests/routes/test_tenant_isolation_invariants.py",
        "tests/routes/test_tenant_isolation_matrix.py",
    ],
    "gpustack/routes": [
        "tests/routes",
        "tests/routers",
        "tests/server/test_scale_perf_invariants.py",
    ],
    "gpustack/scheduler": [
        "tests/scheduler",
        "tests/server/test_scale_perf_invariants.py",
    ],
    "gpustack/exporter": [
        "tests/exporter",
        "tests/server/test_scale_perf_invariants.py",
    ],
    "gpustack/codegen": ["tests/client/test_codegen_freshness.py"],
    "gpustack/client": ["tests/client"],
    "gpustack/migrations": ["tests/migrations"],
    "gpustack/schemas": [
        "tests/schemas",
        "tests/routes/test_tenant_isolation_invariants.py",
        "tests/routes/test_tenant_isolation_matrix.py",
    ],
    "gpustack/mixins": ["tests/mixins"],
    "charts": ["tests/charts", "tests/k8s"],
    "pack": ["tests/pack"],
    "hack": ["tests/hack"],
}


def _git_ref_exists(repo_root: Path, ref: str) -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=repo_root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def resolve_base_ref(repo_root: Path, explicit: Optional[str] = None) -> str:
    """Resolve the comparison base ref, failing if an explicit ref does not exist."""
    if explicit is not None:
        if not explicit.strip() or not _git_ref_exists(repo_root, explicit):
            raise ValueError(
                f"explicit base ref {explicit!r} does not resolve to a valid git commit"
            )
        return explicit

    for ref in ("origin/main", "main", "HEAD~1", "HEAD"):
        if _git_ref_exists(repo_root, ref):
            return ref
    raise ValueError("could not resolve any git base ref")


def _run_git_lines(repo_root: Path, args: Sequence[str]) -> List[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def list_changed_files(
    repo_root: Path,
    base_ref: str,
    include_working_tree: bool = True,
    include_deleted: bool = False,
) -> List[str]:
    """Return sorted repository-relative files changed since base_ref."""
    diff_filter = "ACMRD" if include_deleted else "ACMR"
    paths: Set[str] = set()
    paths.update(
        _run_git_lines(
            repo_root,
            [
                "diff",
                "--name-only",
                f"--diff-filter={diff_filter}",
                f"{base_ref}...HEAD",
            ],
        )
    )
    if include_working_tree:
        paths.update(
            _run_git_lines(
                repo_root,
                ["diff", "--name-only", f"--diff-filter={diff_filter}", "HEAD"],
            )
        )
        paths.update(
            _run_git_lines(repo_root, ["ls-files", "--others", "--exclude-standard"])
        )
    if include_deleted:
        return sorted(paths)
    return sorted(p for p in paths if (repo_root / p).is_file())


def filter_python_lint_files(changed_files: Iterable[str]) -> List[str]:
    """Return Python files eligible for bugbear lint (excluding migrations/generated)."""
    result: List[str] = []
    for rel_path in changed_files:
        if not rel_path.endswith(".py"):
            continue
        parts = Path(rel_path).parts
        if "migrations" in parts:
            continue
        if Path(rel_path).name.startswith("generated_"):
            continue
        result.append(rel_path)
    return result


def _is_test_file(rel_path: str) -> bool:
    path = Path(rel_path)
    if not path.parts or path.parts[0] != "tests" or path.suffix != ".py":
        return False
    return path.name.startswith("test_") or path.name.endswith("_test.py")


def _prune_subsumed_paths(targets: Set[str]) -> List[str]:
    ordered = sorted(targets)
    pruned: List[str] = []
    for candidate in ordered:
        cand_path = Path(candidate)
        if any(
            existing != candidate and Path(existing) in cand_path.parents
            for existing in ordered
        ):
            continue
        pruned.append(candidate)
    return pruned


def map_changed_to_test_targets(
    repo_root: Path, changed_files: Iterable[str]
) -> List[str]:
    """Map changed (including deleted) source paths to existing pytest targets."""
    targets: Set[str] = set()

    for rel_path in changed_files:
        if _is_test_file(rel_path):
            if (repo_root / rel_path).is_file():
                targets.add(rel_path)
            continue

        matched_special = False
        for prefix, mapped in SPECIAL_TEST_MAP.items():
            if rel_path == prefix or rel_path.startswith(f"{prefix}/"):
                for target in mapped:
                    if (repo_root / target).exists():
                        targets.add(target)
                matched_special = True
                break
        if matched_special:
            continue

        parts = Path(rel_path).parts
        if len(parts) >= 2 and parts[0] == "gpustack":
            if len(parts) == 2 and parts[1].endswith(".py"):
                stem = Path(parts[1]).stem
                direct = f"tests/test_{stem}.py"
                if (repo_root / direct).is_file():
                    targets.add(direct)
            else:
                subpkg_tests = f"tests/{parts[1]}"
                if (repo_root / subpkg_tests).is_dir():
                    targets.add(subpkg_tests)

    return _prune_subsumed_paths(targets)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect changed files for fast local lint and test targets."
    )
    parser.add_argument(
        "--mode",
        choices=("base-ref", "files", "python-lint", "test-targets"),
        required=True,
    )
    parser.add_argument(
        "--base-ref",
        help="Explicit git base ref (defaults to origin/main > main > HEAD~1).",
    )
    parser.add_argument(
        "--committed-only",
        action="store_true",
        help="Only inspect committed changes in base_ref...HEAD.",
    )
    args = parser.parse_args(argv)

    try:
        base_ref = resolve_base_ref(ROOT, args.base_ref)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.mode == "base-ref":
        print(base_ref)
        return 0

    changed = list_changed_files(
        ROOT,
        base_ref,
        include_working_tree=not args.committed_only,
        include_deleted=(args.mode == "test-targets"),
    )
    if args.mode == "files":
        output = changed
    elif args.mode == "python-lint":
        output = filter_python_lint_files(changed)
    else:
        output = map_changed_to_test_targets(ROOT, changed)

    for line in output:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
