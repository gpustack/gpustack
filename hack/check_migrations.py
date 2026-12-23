#!/usr/bin/env python3
"""Validate deterministic Alembic migration guardrails for PRs and local checks.

Checks:
- Single Alembic head across gpustack/migrations/versions/.
- Released migration revisions (present in any stable vX.Y.Z release tag) are
  never modified, renamed, or deleted.
- Newly added or edited migration files define downgrade() with either a real
  body or an explicit comment/docstring explaining irreversibility.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import subprocess
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from alembic.config import Config
from alembic.script import ScriptDirectory


ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS_REL_DIR = "gpustack/migrations/versions"
STABLE_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def check_single_head(alembic_ini: Path) -> List[str]:
    """Return errors if Alembic does not resolve to exactly one head revision."""
    scripts = ScriptDirectory.from_config(Config(str(alembic_ini)))
    heads = scripts.get_heads()
    if len(heads) != 1:
        return [
            f"expected exactly 1 Alembic head, found {len(heads)}: {heads}. "
            "Rebase your migration's down_revision onto the current head."
        ]
    return []


def _parse_stable_tag(tag: str) -> Optional[Tuple[int, int, int]]:
    match = STABLE_TAG_RE.match(tag.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def list_stable_tags(repo_root: Path) -> List[str]:
    """Return all semantic stable release tags (vX.Y.Z) in ascending order."""
    result = subprocess.run(
        ["git", "tag", "--list", "v*.*.*"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    candidates: List[Tuple[Tuple[int, int, int], str]] = []
    for line in result.stdout.splitlines():
        parsed = _parse_stable_tag(line)
        if parsed is not None:
            candidates.append((parsed, line.strip()))
    candidates.sort(key=lambda item: item[0])
    return [tag for _, tag in candidates]


def find_latest_stable_tag(repo_root: Path) -> Optional[str]:
    """Return the highest semantic stable release tag (vX.Y.Z), or None."""
    tags = list_stable_tags(repo_root)
    return tags[-1] if tags else None


def collect_released_files_by_tag(
    repo_root: Path,
    tags: Iterable[str],
    rel_dir: str,
) -> Dict[str, str]:
    """Map every migration path present in any stable release tag to a release tag."""
    released: Dict[str, str] = {}
    for tag in tags:
        for rel_path in list_files_at_ref(repo_root, tag, rel_dir):
            released.setdefault(rel_path, tag)
    return released


def list_files_at_ref(repo_root: Path, ref: str, rel_dir: str) -> Set[str]:
    """Return repository-relative file paths under rel_dir at a git ref."""
    result = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", ref, "--", rel_dir],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def collect_changed_migration_paths(
    repo_root: Path,
    base_ref: str,
    include_working_tree: bool = False,
) -> List[Tuple[str, str]]:
    """Return (status, path) pairs for migrations changed since base_ref."""
    entries: List[Tuple[str, str]] = []
    commands = [
        [
            "git",
            "diff",
            "--name-status",
            "--no-renames",
            f"{base_ref}...HEAD",
            "--",
            MIGRATIONS_REL_DIR,
        ]
    ]
    if include_working_tree:
        commands.append(
            [
                "git",
                "diff",
                "--name-status",
                "--no-renames",
                "HEAD",
                "--",
                MIGRATIONS_REL_DIR,
            ]
        )

    seen: Set[Tuple[str, str]] = set()
    for cmd in commands:
        result = subprocess.run(
            cmd,
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            pair = (parts[0].strip(), parts[1].strip())
            if pair[1].endswith(".py") and pair not in seen:
                seen.add(pair)
                entries.append(pair)

    if include_working_tree:
        untracked = subprocess.run(
            [
                "git",
                "ls-files",
                "--others",
                "--exclude-standard",
                "--",
                MIGRATIONS_REL_DIR,
            ],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        for line in untracked.stdout.splitlines():
            path = line.strip()
            if path.endswith(".py") and ("A", path) not in seen:
                seen.add(("A", path))
                entries.append(("A", path))

    return entries


def check_released_immutability(
    changed_entries: Iterable[Tuple[str, str]],
    released_files: Union[Set[str], Dict[str, str]],
    release_tag: Optional[str] = None,
) -> List[str]:
    """Fail if any migration file already shipped in a stable release tag was altered."""
    errors: List[str] = []
    for status, rel_path in changed_entries:
        if isinstance(released_files, dict):
            origin_tag = released_files.get(rel_path)
            if origin_tag is not None:
                errors.append(
                    f"{rel_path}: released migration (present in {origin_tag}) must not be "
                    f"modified or deleted (git status: {status})."
                )
        elif rel_path in released_files:
            tag_label = release_tag or "a released tag"
            errors.append(
                f"{rel_path}: released migration (present in {tag_label}) must not be "
                f"modified or deleted (git status: {status})."
            )
    return errors


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_noop_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Return):
        return stmt.value is None or (
            isinstance(stmt.value, ast.Constant) and stmt.value.value is None
        )
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def check_downgrade_status(
    source: str, tree: Optional[ast.Module] = None
) -> Tuple[bool, bool]:
    """Return (has_downgrade, is_undocumented_noop) for a migration module."""
    parsed = tree if tree is not None else ast.parse(source)
    downgrade_fn = next(
        (
            node
            for node in parsed.body
            if isinstance(node, ast.FunctionDef) and node.name == "downgrade"
        ),
        None,
    )
    if downgrade_fn is None:
        return (False, False)

    stmts = downgrade_fn.body
    has_docstring = bool(stmts) and _is_docstring_stmt(stmts[0])
    effective_stmts = stmts[1:] if has_docstring else stmts
    is_noop = bool(effective_stmts) and all(_is_noop_stmt(s) for s in effective_stmts)
    if not is_noop or has_docstring:
        return (True, False)

    lines = source.splitlines()
    start = max(downgrade_fn.lineno - 1, 0)
    end = downgrade_fn.end_lineno or len(lines)
    has_comment = any("#" in line for line in lines[start:end])
    return (True, not has_comment)


def validate_migration_source(rel_path: str, source: str) -> List[str]:
    """Validate deterministic static guardrails on a new or edited migration file."""
    errors: List[str] = []
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        return [f"{rel_path}: syntax error: {exc}"]

    has_downgrade, undocumented_noop = check_downgrade_status(source, tree)
    if not has_downgrade:
        errors.append(f"{rel_path}: missing downgrade() function.")
    elif undocumented_noop:
        errors.append(
            f"{rel_path}: downgrade() is a no-op without a comment or docstring "
            "explaining why the migration is irreversible."
        )

    return errors


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check Alembic migration invariants and PR diff guardrails."
    )
    parser.add_argument(
        "--base-ref",
        help="Git base ref for diffing changed migration files (e.g. origin/main).",
    )
    parser.add_argument(
        "--released-tag",
        help=(
            "Explicit release tag for immutability check (defaults to the union "
            "of all stable vX.Y.Z tags)."
        ),
    )
    parser.add_argument(
        "--require-release-tag",
        action="store_true",
        help="Fail if no stable release tag is available locally.",
    )
    parser.add_argument(
        "--include-working-tree",
        action="store_true",
        help="Include staged, unstaged, and untracked working-tree migration files.",
    )
    args = parser.parse_args(argv)

    errors: List[str] = []
    errors.extend(check_single_head(ROOT / "alembic.ini"))

    if args.base_ref:
        changed = collect_changed_migration_paths(
            ROOT, args.base_ref, include_working_tree=args.include_working_tree
        )
        if changed:
            if args.released_tag:
                released_files = collect_released_files_by_tag(
                    ROOT, [args.released_tag], MIGRATIONS_REL_DIR
                )
                errors.extend(check_released_immutability(changed, released_files))
            else:
                stable_tags = list_stable_tags(ROOT)
                if stable_tags:
                    released_files = collect_released_files_by_tag(
                        ROOT, stable_tags, MIGRATIONS_REL_DIR
                    )
                    errors.extend(check_released_immutability(changed, released_files))
                elif args.require_release_tag:
                    errors.append(
                        "no stable vX.Y.Z release tag found; cannot verify released migration immutability."
                    )

            for status, rel_path in changed:
                if status == "D":
                    continue
                full_path = ROOT / rel_path
                if full_path.is_file():
                    errors.extend(
                        validate_migration_source(
                            rel_path, full_path.read_text(encoding="utf-8")
                        )
                    )

    if errors:
        print("Migration guardrail check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Migration guardrail check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
