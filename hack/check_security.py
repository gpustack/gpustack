#!/usr/bin/env python3
"""Deterministic AST security guardrails for gpustack Python code.

Checks:
- SEC-001: Reject jwt.decode() calls that disable signature/expiry/issuer/
  audience verification or allow the "none" algorithm (reported on the specific
  option or algorithm line so # nosec cannot mask sibling options).
- SEC-002: Reject shell=True subprocess invocations, os.system(), eval(),
  exec(), and unsafe yaml.load()/load_all()/unsafe_load()/unsafe_load_all()
  (recognizing module-level SafeLoader/CSafeLoader subclasses and aliases).
- SEC-003: Reject trust_remote_code=True anywhere in gpustack/.
- SEC-004: Reject unbounded UploadFile.read() calls (omitted size, None, or
  negative size) in handlers, respecting shadowed inner parameter names.
- SEC-005: Reject unbounded decompression helpers (zlib/gzip/bz2/lzma
  decompress, including direct imports) without explicit size caps.

Any intentional exception must carry an inline ``# nosec: <reason>`` comment on
the flagged line.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "gpustack"

NOSEC_RE = re.compile(r"#\s*nosec:\s*\S", re.IGNORECASE)

_DISABLED_JWT_OPTIONS = frozenset(
    {"verify_signature", "verify_exp", "verify_aud", "verify_iss"}
)
_SAFE_YAML_LOADERS = frozenset({"SafeLoader", "CSafeLoader", "BaseLoader"})
_DECOMPRESS_MODULES = frozenset({"zlib", "gzip", "bz2", "lzma"})
_SUBPROCESS_FUNCS = frozenset(
    {"run", "Popen", "call", "check_call", "check_output", "create_subprocess_shell"}
)


def _has_nosec(lines: Sequence[str], lineno: int) -> bool:
    if 1 <= lineno <= len(lines):
        return bool(NOSEC_RE.search(lines[lineno - 1]))
    return False


def _dotted_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _is_bool_literal(node: ast.AST, expected: bool) -> bool:
    return isinstance(node, ast.Constant) and node.value is expected


def _is_safe_loader_expr(node: ast.AST, safe_loaders: Set[str]) -> bool:
    """Return True if node resolves to a known SafeLoader/CSafeLoader type."""
    name = _dotted_name(node) or ""
    if name.rsplit(".", 1)[-1] in safe_loaders:
        return True
    # Recognize ``getattr(yaml, "CSafeLoader", yaml.SafeLoader)`` pattern.
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) == 3
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
        and node.args[1].value in _SAFE_YAML_LOADERS
        and _is_safe_loader_expr(node.args[2], safe_loaders)
    ):
        return True
    return False


def _collect_safe_yaml_loaders(tree: ast.Module) -> Set[str]:
    """Collect SafeLoader subclasses and safe loader aliases defined in module."""
    safe = set(_SAFE_YAML_LOADERS)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            if any(_is_safe_loader_expr(base, safe) for base in node.bases):
                safe.add(node.name)
        elif isinstance(node, ast.Assign) and _is_safe_loader_expr(node.value, safe):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    safe.add(target.id)
    return safe


def _is_unbounded_read_size(node: Optional[ast.AST]) -> bool:
    """Return True if a read() size argument is omitted, None, or negative."""
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        if node.value is None:
            return True
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value < 0
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        return node.operand.value > 0
    return False


def _check_jwt_decode(call: ast.Call, rel_path: str) -> List[Tuple[int, str]]:
    errors: List[Tuple[int, str]] = []
    for kw in call.keywords:
        if kw.arg == "options" and isinstance(kw.value, ast.Dict):
            for key_node, val_node in zip(kw.value.keys, kw.value.values):
                if (
                    isinstance(key_node, ast.Constant)
                    and key_node.value in _DISABLED_JWT_OPTIONS
                    and _is_bool_literal(val_node, False)
                ):
                    lineno = getattr(key_node, "lineno", call.lineno)
                    errors.append(
                        (
                            lineno,
                            f"{rel_path}:{lineno} [SEC-001]: jwt.decode disables "
                            f"{key_node.value!r}.",
                        )
                    )
        elif kw.arg == "algorithms" and isinstance(
            kw.value, (ast.List, ast.Tuple, ast.Set)
        ):
            for elt in kw.value.elts:
                if (
                    isinstance(elt, ast.Constant)
                    and isinstance(elt.value, str)
                    and elt.value.lower() == "none"
                ):
                    lineno = getattr(elt, "lineno", call.lineno)
                    errors.append(
                        (
                            lineno,
                            f"{rel_path}:{lineno} [SEC-001]: jwt.decode permits "
                            "the 'none' algorithm.",
                        )
                    )
    return errors


def _check_yaml_load(
    call: ast.Call, rel_path: str, func_name: str, safe_loaders: Set[str]
) -> List[Tuple[int, str]]:
    safe_alt = (
        "yaml.safe_load_all()" if func_name.endswith("_all") else "yaml.safe_load()"
    )
    if func_name in ("yaml.unsafe_load", "yaml.unsafe_load_all"):
        return [
            (
                call.lineno,
                f"{rel_path}:{call.lineno} [SEC-002]: {func_name}() is forbidden; "
                f"use {safe_alt}.",
            )
        ]
    loader_node = call.args[1] if len(call.args) >= 2 else None
    for kw in call.keywords:
        if kw.arg == "Loader":
            loader_node = kw.value
    if loader_node is None:
        return [
            (
                call.lineno,
                f"{rel_path}:{call.lineno} [SEC-002]: {func_name}() without a safe "
                f"Loader; use {safe_alt}.",
            )
        ]
    if not _is_safe_loader_expr(loader_node, safe_loaders):
        loader_name = _dotted_name(loader_node) or ast.unparse(loader_node)
        return [
            (
                call.lineno,
                f"{rel_path}:{call.lineno} [SEC-002]: {func_name}() uses unsafe "
                f"Loader {loader_name!r}; use {safe_alt}.",
            )
        ]
    return []


def _collect_decompress_aliases(
    tree: ast.Module,
) -> tuple[Dict[str, str], Dict[str, str]]:
    """Return (module_aliases, direct_decompress_aliases) imported in tree."""
    module_aliases: Dict[str, str] = {m: m for m in _DECOMPRESS_MODULES}
    direct_aliases: Dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _DECOMPRESS_MODULES:
                    module_aliases[alias.asname or alias.name] = alias.name
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module in _DECOMPRESS_MODULES
        ):
            for alias in node.names:
                if alias.name == "decompress":
                    direct_aliases[alias.asname or alias.name] = (
                        f"{node.module}.decompress"
                    )
    return module_aliases, direct_aliases


def _extract_read_size_arg(call: ast.Call) -> Optional[ast.AST]:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "size":
            return kw.value
    return None


def _check_call_node(
    call: ast.Call,
    rel_path: str,
    upload_param_names: Set[str],
    safe_yaml_loaders: Set[str],
    decompress_modules: Dict[str, str],
    direct_decompress: Dict[str, str],
) -> List[Tuple[int, str]]:
    errors: List[Tuple[int, str]] = []
    name = _dotted_name(call.func) or ""
    tail = name.rsplit(".", 1)[-1]

    if name in ("jwt.decode", "pyjwt.decode"):
        errors.extend(_check_jwt_decode(call, rel_path))

    if name in ("eval", "exec", "os.system"):
        errors.append(
            (
                call.lineno,
                f"{rel_path}:{call.lineno} [SEC-002]: forbidden dynamic/shell "
                f"execution call {name}().",
            )
        )

    if tail == "create_subprocess_shell":
        errors.append(
            (
                call.lineno,
                f"{rel_path}:{call.lineno} [SEC-002]: avoid shell subprocess execution "
                f"({name}); pass argument lists directly.",
            )
        )

    if tail in _SUBPROCESS_FUNCS:
        for kw in call.keywords:
            if kw.arg == "shell" and _is_bool_literal(kw.value, True):
                lineno = getattr(kw, "lineno", call.lineno)
                errors.append(
                    (
                        lineno,
                        f"{rel_path}:{lineno} [SEC-002]: subprocess call with "
                        "shell=True is forbidden.",
                    )
                )

    if name in (
        "yaml.load",
        "yaml.load_all",
        "yaml.unsafe_load",
        "yaml.unsafe_load_all",
    ):
        errors.extend(_check_yaml_load(call, rel_path, name, safe_yaml_loaders))

    for kw in call.keywords:
        if kw.arg == "trust_remote_code" and _is_bool_literal(kw.value, True):
            lineno = getattr(kw, "lineno", call.lineno)
            errors.append(
                (
                    lineno,
                    f"{rel_path}:{lineno} [SEC-003]: trust_remote_code=True is "
                    "forbidden.",
                )
            )

    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "read"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in upload_param_names
        and _is_unbounded_read_size(_extract_read_size_arg(call))
    ):
        errors.append(
            (
                call.lineno,
                f"{rel_path}:{call.lineno} [SEC-004]: unbounded UploadFile.read() "
                f"on {call.func.value.id!r}; pass an explicit positive byte limit.",
            )
        )

    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "decompress"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in decompress_modules
    ):
        canonical = f"{decompress_modules[call.func.value.id]}.decompress"
        errors.append(
            (
                call.lineno,
                f"{rel_path}:{call.lineno} [SEC-005]: unbounded {canonical}() call; "
                "enforce a maximum decompressed output size.",
            )
        )
    elif isinstance(call.func, ast.Name) and call.func.id in direct_decompress:
        canonical = direct_decompress[call.func.id]
        errors.append(
            (
                call.lineno,
                f"{rel_path}:{call.lineno} [SEC-005]: unbounded {canonical}() call; "
                "enforce a maximum decompressed output size.",
            )
        )

    return errors


def _update_upload_params(func: ast.AST, outer_upload_params: Set[str]) -> Set[str]:
    """Update visible UploadFile param names, removing shadowed inner parameters."""
    if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return outer_upload_params
    all_args = [
        *func.args.posonlyargs,
        *func.args.args,
        *func.args.kwonlyargs,
    ]
    if func.args.vararg is not None:
        all_args.append(func.args.vararg)
    if func.args.kwarg is not None:
        all_args.append(func.args.kwarg)

    shadowed = {arg.arg for arg in all_args}
    updated = set(outer_upload_params) - shadowed
    for arg in all_args:
        if arg.annotation is None:
            continue
        for sub in ast.walk(arg.annotation):
            if (isinstance(sub, ast.Name) and sub.id == "UploadFile") or (
                isinstance(sub, ast.Attribute) and sub.attr == "UploadFile"
            ):
                updated.add(arg.arg)
                break
    return updated


def check_source(rel_path: str, source: str) -> List[str]:
    """Run all deterministic AST security checks on a single Python module."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        return [f"{rel_path}: syntax error: {exc}"]

    lines = source.splitlines()
    safe_yaml_loaders = _collect_safe_yaml_loaders(tree)
    decompress_modules, direct_decompress = _collect_decompress_aliases(tree)
    raw_errors: List[Tuple[int, str]] = []

    def _visit(node: ast.AST, upload_params: Set[str]) -> None:
        current_uploads = upload_params
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            current_uploads = _update_upload_params(node, upload_params)
        elif isinstance(node, ast.Call):
            raw_errors.extend(
                _check_call_node(
                    node,
                    rel_path,
                    current_uploads,
                    safe_yaml_loaders,
                    decompress_modules,
                    direct_decompress,
                )
            )
        for child in ast.iter_child_nodes(node):
            _visit(child, current_uploads)

    _visit(tree, set())

    return [
        err for lineno, err in raw_errors if not (lineno and _has_nosec(lines, lineno))
    ]


def iter_default_files(repo_root: Path) -> List[Path]:
    """Return all non-migration, non-generated Python files under gpustack/."""
    pkg = repo_root / "gpustack"
    if not pkg.is_dir():
        return []
    return sorted(
        path
        for path in pkg.rglob("*.py")
        if "migrations" not in path.parts and not path.name.startswith("generated_")
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic AST security guardrails on gpustack Python files."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Optional repository-relative or absolute Python file paths to scan.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Scan all non-migration, non-generated Python files under gpustack/.",
    )
    args = parser.parse_args(argv)

    targets: List[Path]
    if args.all or not args.files:
        targets = iter_default_files(ROOT)
    else:
        targets = []
        for raw in args.files:
            path = Path(raw)
            resolved = path if path.is_absolute() else ROOT / path
            if resolved.is_file() and resolved.suffix == ".py":
                targets.append(resolved)

    errors: List[str] = []
    for path in targets:
        try:
            rel_path = str(path.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            rel_path = str(path)
        errors.extend(check_source(rel_path, path.read_text(encoding="utf-8")))

    if errors:
        print("Security guardrail check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"Security guardrail check passed ({len(targets)} file(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
