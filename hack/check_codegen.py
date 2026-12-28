#!/usr/bin/env python3
"""Verify that generated API clients match gpustack/codegen templates.

Compares the generated file set and Python ASTs against gpustack/client/ so
hand-edits to generated_*.py or stale templates fail fast regardless of minor
formatter version differences.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
from typing import List, Optional, Sequence

from gpustack.codegen.generate import build_default_config, generate_to


ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "gpustack" / "client"


def _managed_files(directory: Path) -> set[str]:
    return {
        path.name
        for path in directory.iterdir()
        if path.is_file()
        and (path.name == "__init__.py" or path.name.startswith("generated_"))
    }


def _ast_signature(path: Path) -> str:
    return ast.dump(ast.parse(path.read_text(encoding="utf-8"), filename=path.name))


def check_codegen(client_dir: Path = CLIENT_DIR) -> List[str]:
    """Return error messages if client_dir drifts from gpustack.codegen output."""
    errors: List[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        generate_to(build_default_config(output_dir=str(tmp_dir)))

        expected = _managed_files(tmp_dir)
        actual = _managed_files(client_dir)

        for name in sorted(expected - actual):
            errors.append(
                f"missing generated client file: gpustack/client/{name} "
                "(run 'make generate && make lint')"
            )
        for name in sorted(actual - expected):
            errors.append(
                f"stale generated client file: gpustack/client/{name} "
                "(remove it or run 'make generate && make lint')"
            )

        for name in sorted(expected & actual):
            if _ast_signature(tmp_dir / name) != _ast_signature(client_dir / name):
                errors.append(
                    f"gpustack/client/{name} is out of sync with gpustack/codegen/ "
                    "(never hand-edit generated_*.py; update templates and run "
                    "'make generate && make lint')"
                )

    return errors


def main(argv: Optional[Sequence[str]] = None) -> int:
    _ = argv
    errors = check_codegen()
    if errors:
        print("Codegen freshness check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Codegen freshness check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
