#!/usr/bin/env python3
"""Deterministic AST performance guardrails for gpustack control-plane code.

Checks:
- PERF-001: Reject opening async_session() / get_async_session() directly inside
  a function that already receives an AsyncSession / SessionDep parameter (can
  exhaust the shared DB connection pool under concurrency).
- PERF-002: Reject unbounded Worker.all(...) calls without explicit query
  options in control-plane modules (routes, server, scheduler).
- PERF-003: Reject synchronous blocking calls (time.sleep, blocking subprocess
  invocations, requests.*, urllib.request.urlopen) directly inside async def
  functions in control-plane modules.
- PERF-004: Reject ad-hoc register_post_commit_hook("worker", ...) calls outside
  the centralized WorkerDerivedCache and WorkerService modules.

Any intentional exception must carry an inline ``# noperf: <reason>`` comment
on the flagged line.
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

NOPERF_RE = re.compile(r"#\s*noperf:\s*\S", re.IGNORECASE)

_CONTROL_PLANE_DIRS = ("routes", "server", "scheduler", "api")
_WORKER_QUERY_DIRS = ("routes", "server", "scheduler")
_ALLOWED_WORKER_HOOK_FILES = frozenset(
    {
        "gpustack/server/worker_derived_cache.py",
        "gpustack/server/services.py",
    }
)

_SESSION_TYPE_NAMES = frozenset({"AsyncSession", "SessionDep"})
_SESSION_FACTORY_NAMES = frozenset({"async_session", "get_async_session"})
_BLOCKING_SUBPROCESS_FUNCS = frozenset(
    {"run", "call", "check_call", "check_output", "Popen"}
)
_BLOCKING_REQUESTS_FUNCS = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "options", "request"}
)


def _has_noperf(
    lines: Sequence[str], lineno: int, end_lineno: Optional[int] = None
) -> bool:
    last = end_lineno if end_lineno and end_lineno >= lineno else lineno
    for line_idx in range(max(1, lineno), min(len(lines), last) + 1):
        if NOPERF_RE.search(lines[line_idx - 1]):
            return True
    return False


def _dotted_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _norm_rel_path(rel_path: str) -> str:
    return rel_path.replace("\\", "/")


def _in_subdir(rel_path: str, subdirs: Tuple[str, ...]) -> bool:
    norm = _norm_rel_path(rel_path)
    return any(
        norm.startswith(f"gpustack/{sub}/") or f"/gpustack/{sub}/" in norm
        for sub in subdirs
    )


def _is_session_annotation(ann: Optional[ast.AST]) -> bool:
    """Return True if an annotation directly represents a DB session parameter.

    Handles ``AsyncSession``, ``SessionDep``, ``Optional[AsyncSession]``,
    ``Union[AsyncSession, None]``, ``AsyncSession | None``, and ``Annotated[...]``
    while ignoring ``Callable[[AsyncSession, ...], ...]``.
    """
    if ann is None:
        return False
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try:
            parsed = ast.parse(ann.value, mode="eval").body
        except SyntaxError:
            return ann.value.strip() in _SESSION_TYPE_NAMES
        return _is_session_annotation(parsed)
    if isinstance(ann, ast.Name):
        return ann.id in _SESSION_TYPE_NAMES
    if isinstance(ann, ast.Attribute):
        return ann.attr in _SESSION_TYPE_NAMES
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return _is_session_annotation(ann.left) or _is_session_annotation(ann.right)
    if isinstance(ann, ast.Subscript):
        base = _dotted_name(ann.value) or ""
        short = base.rsplit(".", 1)[-1]
        if short in ("Optional", "Union"):
            if isinstance(ann.slice, ast.Tuple):
                return any(_is_session_annotation(elt) for elt in ann.slice.elts)
            return _is_session_annotation(ann.slice)
        if short == "Annotated":
            if isinstance(ann.slice, ast.Tuple) and ann.slice.elts:
                return _is_session_annotation(ann.slice.elts[0])
            return _is_session_annotation(ann.slice)
    return False


def _session_param_names(func: ast.FunctionDef | ast.AsyncFunctionDef) -> Set[str]:
    all_args = (
        list(func.args.posonlyargs) + list(func.args.args) + list(func.args.kwonlyargs)
    )
    return {arg.arg for arg in all_args if _is_session_annotation(arg.annotation)}


def _branch_session_is_none_param(
    test: ast.AST,
) -> Tuple[Optional[str], Optional[bool]]:
    """Return ``(param_name, is_none_in_body)`` for ``if p is None`` / ``if p is not None``."""
    if (
        not isinstance(test, ast.Compare)
        or len(test.ops) != 1
        or len(test.comparators) != 1
    ):
        return None, None
    op = test.ops[0]
    if not isinstance(op, (ast.Is, ast.IsNot)):
        return None, None
    left, right = test.left, test.comparators[0]
    param: Optional[str] = None
    if (
        isinstance(left, ast.Name)
        and isinstance(right, ast.Constant)
        and right.value is None
    ):
        param = left.id
    elif (
        isinstance(right, ast.Name)
        and isinstance(left, ast.Constant)
        and left.value is None
    ):
        param = right.id
    if param is None:
        return None, None
    return param, isinstance(op, ast.Is)


def _record_import(node: ast.Import, aliases: Dict[str, Set[str]]) -> None:
    mod_buckets = {
        "time": "time_mod",
        "subprocess": "subprocess_mod",
        "requests": "requests_mod",
        "urllib": "urllib_mod",
    }
    for alias in node.names:
        local = alias.asname or alias.name.split(".")[0]
        if alias.name in mod_buckets:
            aliases[mod_buckets[alias.name]].add(local)
        elif alias.name == "urllib.request":
            if alias.asname:
                aliases["urllib_request_mod"].add(alias.asname)
            else:
                aliases["urllib_mod"].add("urllib")


def _record_import_from(node: ast.ImportFrom, aliases: Dict[str, Set[str]]) -> None:
    if node.level != 0 or not node.module:
        return
    for alias in node.names:
        local = alias.asname or alias.name
        if node.module == "time" and alias.name == "sleep":
            aliases["time_sleep"].add(local)
        elif node.module == "subprocess" and alias.name in _BLOCKING_SUBPROCESS_FUNCS:
            aliases["subprocess_fn"].add(local)
        elif node.module == "requests" and alias.name in _BLOCKING_REQUESTS_FUNCS:
            aliases["requests_fn"].add(local)
        elif node.module == "urllib" and alias.name == "request":
            aliases["urllib_request_mod"].add(local)
        elif node.module == "urllib.request" and alias.name == "urlopen":
            aliases["urllib_urlopen"].add(local)


def _collect_import_aliases(tree: ast.AST) -> Dict[str, Set[str]]:
    """Collect local aliases for blocking stdlib/HTTP modules and functions."""
    aliases: Dict[str, Set[str]] = {
        "time_mod": set(),
        "time_sleep": set(),
        "subprocess_mod": set(),
        "subprocess_fn": set(),
        "requests_mod": set(),
        "requests_fn": set(),
        "urllib_request_mod": set(),
        "urllib_urlopen": set(),
        "urllib_mod": set(),
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            _record_import(node, aliases)
        elif isinstance(node, ast.ImportFrom):
            _record_import_from(node, aliases)
    return aliases


def _is_blocking_call(node: ast.Call, aliases: Dict[str, Set[str]]) -> Optional[str]:
    dotted = _dotted_name(node.func)
    if not dotted:
        return None
    parts = dotted.split(".")
    if len(parts) == 1:
        name = parts[0]
        if name in aliases["time_sleep"]:
            return "time.sleep()"
        if name in aliases["subprocess_fn"]:
            return f"subprocess.{name}()"
        if name in aliases["requests_fn"]:
            return f"requests.{name}()"
        if name in aliases["urllib_urlopen"]:
            return "urllib.request.urlopen()"
        return None

    head, tail = parts[0], parts[-1]
    if len(parts) == 2:
        if head in aliases["time_mod"] and tail == "sleep":
            return "time.sleep()"
        if head in aliases["subprocess_mod"] and tail in _BLOCKING_SUBPROCESS_FUNCS:
            return f"subprocess.{tail}()"
        if head in aliases["requests_mod"] and tail in _BLOCKING_REQUESTS_FUNCS:
            return f"requests.{tail}()"
        if head in aliases["urllib_request_mod"] and tail == "urlopen":
            return "urllib.request.urlopen()"
    elif (
        len(parts) == 3
        and head in aliases["urllib_mod"]
        and parts[1] == "request"
        and tail == "urlopen"
    ):
        return "urllib.request.urlopen()"
    return None


def _is_session_factory_call(node: ast.Call) -> Optional[str]:
    dotted = _dotted_name(node.func)
    if not dotted:
        return None
    leaf = dotted.rsplit(".", 1)[-1]
    if leaf in _SESSION_FACTORY_NAMES:
        return dotted
    return None


def _check_perf_002(node: ast.Call, rel_path: str) -> Optional[Tuple[int, str]]:
    if _dotted_name(node.func) != "Worker.all":
        return None
    has_options = any(kw.arg == "options" for kw in node.keywords)
    if has_options:
        return None
    return (
        node.lineno,
        f"{rel_path}:{node.lineno}: PERF-002: unbounded Worker.all() without "
        "options= hydrates Worker.status for the entire fleet; pass explicit "
        "column projection / defer(Worker.status) or use a raw-SQL / "
        "WorkerDerivedCache loader",
    )


def _check_perf_004(node: ast.Call, rel_path: str) -> Optional[Tuple[int, str]]:
    norm = _norm_rel_path(rel_path)
    if any(
        norm == allowed or norm.endswith(f"/{allowed}")
        for allowed in _ALLOWED_WORKER_HOOK_FILES
    ):
        return None
    dotted = _dotted_name(node.func)
    if not dotted or dotted.rsplit(".", 1)[-1] != "register_post_commit_hook":
        return None
    topic_node: Optional[ast.AST] = node.args[0] if node.args else None
    if topic_node is None:
        for kw in node.keywords:
            if kw.arg == "topic":
                topic_node = kw.value
                break
    if (
        isinstance(topic_node, ast.Constant)
        and isinstance(topic_node.value, str)
        and topic_node.value == "worker"
    ):
        return (
            node.lineno,
            f"{rel_path}:{node.lineno}: PERF-004: register_post_commit_hook('worker', ...) "
            "must not be added ad-hoc; use WorkerDerivedCache in "
            "gpustack/server/worker_derived_cache.py",
        )
    return None


def _check_call(
    node: ast.Call,
    *,
    rel_path: str,
    in_async_fn: bool,
    in_worker_query_dir: bool,
    held_session_params: Set[str],
    fn_name: str,
    aliases: Dict[str, Set[str]],
) -> List[Tuple[int, Optional[int], str]]:
    errors: List[Tuple[int, Optional[int], str]] = []
    end_lineno = getattr(node, "end_lineno", None)
    if held_session_params:
        factory = _is_session_factory_call(node)
        if factory is not None:
            errors.append(
                (
                    node.lineno,
                    end_lineno,
                    f"{rel_path}:{node.lineno}: PERF-001: calling {factory}() "
                    f"inside {fn_name}() which already accepts a DB session can "
                    "deadlock the shared connection pool under concurrency",
                )
            )
    if in_worker_query_dir:
        for check_fn in (_check_perf_002, _check_perf_004):
            err = check_fn(node, rel_path)
            if err is not None:
                errors.append((err[0], end_lineno, err[1]))
    if in_async_fn:
        blocked = _is_blocking_call(node, aliases)
        if blocked is not None:
            errors.append(
                (
                    node.lineno,
                    end_lineno,
                    f"{rel_path}:{node.lineno}: PERF-003: synchronous blocking "
                    f"call {blocked} inside async def {fn_name}() stalls the "
                    "event loop; use async I/O or asyncio.to_thread()",
                )
            )
    return errors


def check_source(rel_path: str, source: str) -> List[str]:
    """Run deterministic AST performance guardrails on a single Python module."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        return [f"{rel_path}: syntax error: {exc}"]

    if not _in_subdir(rel_path, _CONTROL_PLANE_DIRS):
        return []

    in_worker_query_dir = _in_subdir(rel_path, _WORKER_QUERY_DIRS)
    lines = source.splitlines()
    aliases = _collect_import_aliases(tree)
    raw_errors: List[Tuple[int, Optional[int], str]] = []

    def _visit_nodes(
        nodes: Sequence[ast.AST],
        *,
        in_async_fn: bool,
        held_session_params: Set[str],
        fn_name: str,
    ) -> None:
        for child in nodes:
            _visit(
                child,
                in_async_fn=in_async_fn,
                held_session_params=held_session_params,
                fn_name=fn_name,
            )

    def _visit(
        node: ast.AST,
        *,
        in_async_fn: bool,
        held_session_params: Set[str],
        fn_name: str,
    ) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_nodes(
                node.body,
                in_async_fn=isinstance(node, ast.AsyncFunctionDef),
                held_session_params=_session_param_names(node),
                fn_name=node.name,
            )
            return

        if isinstance(node, ast.If) and held_session_params:
            param, is_none_in_body = _branch_session_is_none_param(node.test)
            if param in held_session_params and is_none_in_body is not None:
                _visit(
                    node.test,
                    in_async_fn=in_async_fn,
                    held_session_params=held_session_params,
                    fn_name=fn_name,
                )
                narrowed = held_session_params - {param}
                _visit_nodes(
                    node.body,
                    in_async_fn=in_async_fn,
                    held_session_params=(
                        narrowed if is_none_in_body else held_session_params
                    ),
                    fn_name=fn_name,
                )
                _visit_nodes(
                    node.orelse,
                    in_async_fn=in_async_fn,
                    held_session_params=(
                        held_session_params if is_none_in_body else narrowed
                    ),
                    fn_name=fn_name,
                )
                return

        if isinstance(node, ast.Call):
            raw_errors.extend(
                _check_call(
                    node,
                    rel_path=rel_path,
                    in_async_fn=in_async_fn,
                    in_worker_query_dir=in_worker_query_dir,
                    held_session_params=held_session_params,
                    fn_name=fn_name,
                    aliases=aliases,
                )
            )

        _visit_nodes(
            list(ast.iter_child_nodes(node)),
            in_async_fn=in_async_fn,
            held_session_params=held_session_params,
            fn_name=fn_name,
        )

    _visit(tree, in_async_fn=False, held_session_params=set(), fn_name="<module>")

    return [
        err
        for lineno, end_lineno, err in raw_errors
        if not (lineno and _has_noperf(lines, lineno, end_lineno))
    ]


def iter_default_files(repo_root: Path) -> List[Path]:
    """Return control-plane Python files under gpustack/{routes,server,scheduler,api}."""
    files: List[Path] = []
    for sub in _CONTROL_PLANE_DIRS:
        base = repo_root / "gpustack" / sub
        if not base.is_dir():
            continue
        files.extend(
            path
            for path in base.rglob("*.py")
            if not path.name.startswith("generated_")
        )
    return sorted(files)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run deterministic AST performance guardrails on gpustack "
            "control-plane Python files."
        )
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Optional repository-relative or absolute Python file paths to scan.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Scan all control-plane Python files under gpustack/.",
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
        print("Performance guardrail check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"Performance guardrail check passed ({len(targets)} file(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
