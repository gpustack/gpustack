"""Read-only search of installed source and static configuration metadata.

Disk access and AST/token parsing happen only in the cached index builders, which
the async entry points run in a thread pool. No configuration is instantiated and
no inspected Python module is executed.
"""

import ast
import asyncio
import io
import json
import math
import os
import re
import sys
import tokenize
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Literal, Optional, Tuple, get_args, get_origin

from starlette.concurrency import run_in_threadpool

import gpustack
from gpustack.utils.envs import redact_url_credentials
from gpustack.utils.path_security import PathSecurityError, resolve_safe_path

ALLOWED_SOURCE_SUBTREES = (
    "policies",
    "validation",
    "worker/backends",
    "server/controllers",
    "observability",
    "gateway",
    "config",
    "envs",
    "schemas",
    "utils",
)
_SECRET = re.compile(
    r"password|secret|token|credential|authorization|private_key|api_key", re.I
)
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_READ_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    SyntaxError,
    UnicodeError,
    tokenize.TokenError,
)
_INDEX_TASKS = {}
_CATALOG_LOCK = asyncio.Lock()
_SOURCE_LOCK = asyncio.Lock()


class _LocationError(ValueError):
    """A source location error safe to display without a host path."""


def _package_root() -> Path:
    return Path(gpustack.__file__).resolve().parent


def _allowed(relative: str) -> bool:
    return any(
        relative.startswith(part + "/") or relative == f"{part}.py"
        for part in ALLOWED_SOURCE_SUBTREES
    )


def _safe_path(root: Path, relative: str, *, source: bool = True) -> Path:
    parts = PurePosixPath(relative).parts
    if not parts:
        raise ValueError("Invalid package path.")
    try:
        path = resolve_safe_path(
            relative,
            base_dir=root,
            reject_absolute_relative=True,
            reject_dotdot_segments=True,
        )
    except PathSecurityError as exc:
        raise ValueError("Invalid package path.") from exc
    if source and (not relative.endswith(".py") or not _allowed(relative)):
        raise ValueError("Source path is not allowed.")
    resolved = path.relative_to(root.resolve()).as_posix()
    if source and (not resolved.endswith(".py") or not _allowed(resolved)):
        raise ValueError("Source path is not allowed.")
    return path


def _read_python(root: Path, relative: str, *, source: bool = True) -> Tuple[str, Any]:
    path = _safe_path(root, relative, source=source)
    with tokenize.open(path) as stream:
        text = stream.read()
    return text, ast.parse(text)


def _normalize(value: str) -> str:
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", value)
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


def _terms(value: str) -> set:
    return set(_normalize(value).split())


def _json_size(value: Any) -> int:
    # The default encoder also bounds callers that escape non-ASCII characters.
    return len(json.dumps(value, allow_nan=False).encode("utf-8"))


def _fit(result: dict, max_bytes: int) -> dict:
    """Keep metadata intact where possible, shortening text before dropping rows."""
    if _json_size(result) <= max_bytes:
        return result
    result["truncated"] = True
    fields = [
        (row, key)
        for row in reversed(result["items"])
        for key in ("snippet", "description")
        if row.get(key)
    ]
    if "query" in result:
        fields.append((result, "query"))
    for parent, key in fields:
        _shrink_field(result, parent, key, max_bytes)
        if _json_size(result) <= max_bytes:
            return result
    while result["items"] and _json_size(result) > max_bytes:
        result["items"].pop()
    if _json_size(result) > max_bytes:
        return {"available": False, "error": "max_bytes is too small."}
    return result


def _shrink_field(result: dict, parent: dict, key: str, budget: int):
    original = parent[key]
    if key == "snippet":
        lines = original.splitlines(keepends=True)
        target = next(
            (
                i
                for i, line in enumerate(lines)
                if line.startswith(f"{parent['line']}:")
            ),
            0,
        )

        def candidate(count):
            start = max(0, min(target - count // 2, len(lines) - count))
            return "".join(lines[start : start + count]).rstrip("\n")

        _fit_field(result, parent, key, budget, len(lines), candidate)
        if parent[key] or not lines:
            return
        original = lines[target].rstrip("\n")
    _fit_field(
        result, parent, key, budget, len(original), lambda count: original[:count]
    )


def _fit_field(
    result: dict, parent: dict, key: str, budget: int, length: int, candidate
):
    low, high = 0, length
    while low < high:
        middle = (low + high + 1) // 2
        parent[key] = candidate(middle)
        if _json_size(result) <= budget:
            low = middle
        else:
            high = middle - 1
    parent[key] = candidate(low)


def _validate_options(limit: int, max_bytes: int, max_lines: int = 1) -> Optional[dict]:
    if any(type(value) is not int for value in (limit, max_bytes, max_lines)):
        return {"available": False, "error": "Limits must be integers."}
    if limit < 1 or max_lines < 1 or max_bytes < 128:
        return {
            "available": False,
            "error": "Use positive limits and max_bytes >= 128.",
        }
    return None


def _static(expression: Optional[ast.AST]) -> Any:
    if expression is None:
        return None
    try:
        value = ast.literal_eval(expression)
        _json_size(value)
        return value
    except (ValueError, TypeError):
        return ast.unparse(expression)


def _safe_default(name: str, value: Any) -> Any:
    numeric_setting = isinstance(value, (int, float, bool)) and re.search(
        r"expire|timeout|ttl|limit|count|size|duration|seconds|minutes|enabled",
        name,
        re.I,
    )
    if _SECRET.search(name) and value is not None and not numeric_setting:
        return "[redacted]"
    if isinstance(value, Enum):
        return _safe_default(name, value.value)
    if isinstance(value, dict):
        return {str(key): _safe_default(str(key), item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_default(name, item) for item in value]
    if type(value) in (str, int, float, bool, type(None)):
        if isinstance(value, str) and redact_url_credentials(value) != value:
            return "[redacted]"
        return value
    return None


def _descriptions(doc: str) -> dict:
    result = {}
    name = None
    for line in doc.splitlines():
        match = re.match(r"\s+([a-z][a-z0-9_]*):\s*(.*)", line)
        if match:
            name, description = match.groups()
            result[name] = description
        elif name and line.strip():
            result[name] += " " + line.strip()
    return result


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _cli_metadata(tree: ast.AST) -> dict:
    result = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node.func) != "add_argument":
            continue
        flags = [
            arg.value
            for arg in node.args
            if isinstance(arg, ast.Constant)
            and isinstance(arg.value, str)
            and arg.value.startswith("--")
        ]
        if not flags:
            continue
        keywords = {kw.arg: kw.value for kw in node.keywords}
        name = _static(keywords.get("dest")) or flags[0][2:].replace("-", "_")
        result[name] = {
            "cli_flag": flags[0],
            "cli_flags": flags,
            "help": _static(keywords.get("help")) or "",
            "env_var": _cli_environment(keywords.get("default")),
        }
    return result


def _cli_environment(default: Optional[ast.AST]) -> Optional[str]:
    if not isinstance(default, ast.Call) or not default.args:
        return None
    name = _call_name(default.func)
    value = _static(default.args[0])
    if not isinstance(value, str):
        return None
    if name in ("get_gpustack_env", "get_gpustack_env_bool"):
        return "GPUSTACK_" + value
    return value if name == "getenv" else None


def _field_declarations(root: Path) -> Tuple[dict, dict]:
    fields, descriptions = {}, {}
    for relative, names in (
        ("schemas/config.py", {"SensitivePredefinedConfig", "PredefinedConfig"}),
        ("config/config.py", {"WorkerConfig", "Config"}),
    ):
        _, tree = _read_python(root, relative)
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef) or cls.name not in names:
                continue
            descriptions.update(_descriptions(ast.get_docstring(cls) or ""))
            for node in cls.body:
                if isinstance(node, ast.AnnAssign) and isinstance(
                    node.target, ast.Name
                ):
                    if not node.target.id.startswith("_"):
                        fields[node.target.id] = (node, relative)
    return fields, descriptions


def _declared_default(node: ast.AnnAssign) -> Tuple[Any, bool, dict]:
    value = node.value
    constraints = {}
    if isinstance(value, ast.Call) and _call_name(value.func) == "Field":
        keywords = {kw.arg: kw.value for kw in value.keywords}
        constraints = {
            key: _static(keywords[key])
            for key in ("gt", "ge", "lt", "le", "multiple_of")
            if key in keywords
        }
        if "default_factory" in keywords:
            return "<runtime default>", False, constraints
        value = keywords.get("default", value.args[0] if value.args else None)
    required = value is None or (
        isinstance(value, ast.Constant) and value.value is Ellipsis
    )
    return None if required else _static(value), required, constraints


def _literal_choices(annotation: Any) -> Optional[list]:
    if get_origin(annotation) is Literal:
        return list(get_args(annotation))
    for arg in get_args(annotation):
        choices = _literal_choices(arg)
        if choices is not None:
            return choices
    return None


def _declared_choices(annotation: ast.AST) -> Optional[list]:
    for node in ast.walk(annotation):
        if isinstance(node, ast.Subscript) and _call_name(node.value) == "Literal":
            values = (
                node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            )
            return [_static(value) for value in values]
    return None


def _field_constraints(field: Any, constraints: dict):
    for metadata in field.metadata:
        for name in ("gt", "ge", "lt", "le", "multiple_of"):
            value = getattr(metadata, name, None)
            if isinstance(value, (int, float)):
                constraints[name] = value
    choices = _literal_choices(field.annotation)
    if choices is not None:
        constraints["choices"] = choices


def _config_rows(root: Path, cli: dict) -> List[dict]:
    declarations, descriptions = _field_declarations(root)
    # Importing Config would execute envs and its getenv calls. The server has
    # already imported the class; standalone use falls back to declarations.
    module = sys.modules.get("gpustack.config.config")
    model = getattr(module, "Config", None)
    fields = getattr(model, "model_fields", {})
    rows = []
    for name, (node, relative) in declarations.items():
        default, required, constraints = _declared_default(node)
        annotation = ast.unparse(node.annotation)
        choices = _declared_choices(node.annotation)
        if choices is not None:
            constraints["choices"] = choices
        field = fields.get(name)
        if field is not None:
            required = field.is_required()
            annotation = str(field.annotation).replace("typing.", "")
            if field.default_factory is None and not required:
                default = _safe_default(name, field.default)
            _field_constraints(field, constraints)
        flag = cli.get(name, {})
        description = descriptions.get(name, "")
        help_text = flag.get("help", "")
        if help_text and help_text not in description:
            description = (description + " " + help_text).strip()
        rows.append(
            {
                "kind": "config",
                "name": name,
                "cli_flag": flag.get("cli_flag"),
                "cli_flags": flag.get("cli_flags", []),
                "env_var": flag.get("env_var") or "GPUSTACK_" + name.upper(),
                "type": annotation,
                "default": _safe_default(name, default),
                "required": required,
                "constraints": constraints,
                "description": description,
                "source": f"gpustack/{relative}:{node.lineno}",
            }
        )
    return rows


def _preceding_comments(text: str) -> dict:
    comments = {}
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT and not token.line[: token.start[1]].strip():
            comments[token.start[0]] = token.string.lstrip("# ")
    return comments


def _comment_block(comments: dict, line: int) -> str:
    lines = []
    while line - 1 in comments:
        line -= 1
        lines.append(comments[line])
    return " ".join(reversed(lines)).strip()


def _env_rows(root: Path) -> List[dict]:
    text, tree = _read_python(root, "envs/__init__.py")
    comments = _preceding_comments(text)
    constants, rows = {}, []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and isinstance(
                    node.value, ast.Constant
                ):
                    constants[target.id] = (node.value.value, node.lineno)
    for node in tree.body:
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [getattr(node, "target", None)]
        )
        name = next(
            (target.id for target in targets if isinstance(target, ast.Name)),
            getattr(node, "name", ""),
        )
        rows.extend(_assignment_env_rows(node, name, constants, comments))
    return rows


def _assignment_env_rows(
    node: ast.AST, name: str, constants: dict, comments: dict
) -> list:
    rows = []
    for call in ast.walk(node):
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "os"
            and call.func.attr == "getenv"
            and call.args
        ):
            continue
        arg = call.args[0]
        env, line = (
            constants.get(arg.id, (None, node.lineno))
            if isinstance(arg, ast.Name)
            else (_static(arg), node.lineno)
        )
        if not isinstance(env, str) or not env.startswith("GPUSTACK_"):
            continue
        default = next((kw.value for kw in call.keywords if kw.arg == "default"), None)
        if len(call.args) > 1:
            default = call.args[1]
        description = _comment_block(comments, node.lineno) or _comment_block(
            comments, line
        )
        value = _static(default)
        rows.append(
            {
                "kind": "env",
                "name": env,
                "module_variable": name,
                "cli_flag": None,
                "env_var": env,
                "type": None,
                "default": _safe_default(env, value),
                "description": description,
                "source": f"gpustack/envs/__init__.py:{call.lineno}",
            }
        )
    return rows


def _build_catalog() -> list:
    root = _package_root()
    _, cli_tree = _read_python(root, "cmd/start.py", source=False)
    rows = _config_rows(root, _cli_metadata(cli_tree)) + _env_rows(root)
    catalog = []
    for row in rows:
        identifiers = [
            _normalize(str(row.get(key) or ""))
            for key in ("name", "cli_flag", "env_var", "module_variable")
        ]
        identifiers.extend(_normalize(flag) for flag in row.get("cli_flags", []))
        catalog.append(
            (row, identifiers, " ".join(identifiers), _normalize(row["description"]))
        )
    return catalog


async def _cached_index(name: str, builder: Any, lock: asyncio.Lock) -> Any:
    task = _INDEX_TASKS.get(name)
    if task is not None and task.done():
        return task.result()
    async with lock:
        if name not in _INDEX_TASKS:
            task = asyncio.create_task(run_in_threadpool(builder))
            _INDEX_TASKS[name] = task

            def discard_failure(done: asyncio.Task) -> None:
                # Consume failures even after all waiting requests disconnect.
                if done.cancelled() or done.exception() is not None:
                    if _INDEX_TASKS.get(name) is done:
                        del _INDEX_TASKS[name]

            task.add_done_callback(discard_failure)
        task = _INDEX_TASKS[name]
    # A cancelled request must not cancel the shared build or release its slot.
    return await asyncio.shield(task)


async def lookup_runtime_config(
    query: str,
    *,
    kind: Optional[Literal["all", "config", "env", "cli"]] = "all",
    limit: int = 8,
    max_bytes: int = 4096,
) -> dict:
    """Search static config fields, CLI help and operational environment knobs.

    Args:
        query: Field, flag, environment variable or descriptive search text.
        kind: Restrict entries; cli selects config fields with a CLI flag.
        limit: Maximum number of matching entries.
        max_bytes: Maximum encoded JSON size, at least 128 bytes.

    Returns:
        Bounded metadata, or an available=False error without host paths.
    """
    error = _validate_options(limit, max_bytes)
    if error:
        return error
    kind = kind or "all"
    if kind not in ("all", "config", "env", "cli"):
        return {"available": False, "error": "Invalid config kind."}
    if not isinstance(query, str) or not query.strip():
        return {"available": False, "error": "A config query is required."}
    try:
        catalog = await _cached_index("config", _build_catalog, _CATALOG_LOCK)
    except _READ_ERRORS:
        return {
            "available": False,
            "error": "Static configuration source is unavailable.",
        }
    normalized, tokens = _normalize(query), _terms(query)
    matches = []
    for row, identifiers, names, description in catalog:
        if kind in ("env", "config") and row["kind"] != kind:
            continue
        if kind == "cli" and not row["cli_flag"]:
            continue
        score = _metadata_score(identifiers, names, description, normalized, tokens)
        if score:
            matches.append((score, row))
    matches.sort(key=lambda pair: (-pair[0], pair[1]["name"]))
    return _fit(
        {
            "query": query,
            "kind": kind,
            "total_matches": len(matches),
            "items": [deepcopy(row) for _, row in matches[:limit]],
            "truncated": len(matches) > limit,
        },
        max_bytes,
    )


def _metadata_score(
    identifiers: list, names: str, description: str, query: str, terms: set
) -> int:
    if not terms:
        return 0
    if query in identifiers:
        return 1000
    if any(value.startswith(query) for value in identifiers):
        return 500
    if query in names:
        return 200
    return sum(10 for term in terms if term in names) + sum(
        1 for term in terms if term in description
    )


@dataclass(frozen=True)
class _Scope:
    name: str
    start: int
    end: int


@dataclass
class _File:
    lines: List[str]
    scopes: List[_Scope]

    def scope(self, line: int) -> _Scope:
        matches = [scope for scope in self.scopes if scope.start <= line <= scope.end]
        return min(
            matches,
            key=lambda scope: scope.end - scope.start,
            default=_Scope("<module>", 1, len(self.lines)),
        )


@dataclass
class _SearchIndex:
    rows: List[dict]
    postings: Dict[str, set]
    idf: Dict[str, float]


@dataclass
class _SourceIndex:
    root: str
    files: Dict[str, _File]
    errors: _SearchIndex
    keywords: _SearchIndex


def _scopes(tree: ast.AST) -> List[_Scope]:
    result = []

    def visit(node: ast.AST, prefix: str = ""):
        if isinstance(node, _DEFINITIONS):
            prefix = f"{prefix}.{node.name}" if prefix else node.name
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            result.append(_Scope(prefix, start, node.end_lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, prefix)

    visit(tree)
    return result


def _source_paths(root: Path):
    for subtree in ALLOWED_SOURCE_SUBTREES:
        try:
            directory = (root / subtree).resolve()
        except (OSError, RuntimeError):
            directory = None
        if (
            directory is not None
            and directory.is_dir()
            and directory.is_relative_to(root)
            and _allowed(directory.relative_to(root).as_posix() + "/")
        ):
            for base, _, names in os.walk(directory, followlinks=False):
                for name in sorted(names):
                    if name.endswith(".py"):
                        yield (Path(base) / name).relative_to(root).as_posix()
            continue
        try:
            module_file = (root / f"{subtree}.py").resolve()
        except (OSError, RuntimeError):
            continue
        if (
            module_file.is_file()
            and module_file.is_relative_to(root)
            and _allowed(module_file.relative_to(root).as_posix())
        ):
            yield module_file.relative_to(root).as_posix()


def _default_expression(value: Optional[ast.AST]) -> Optional[ast.AST]:
    if not isinstance(value, ast.Call):
        return value
    name = _call_name(value.func)
    position = {"Field": 0, "getenv": 1}.get(name)
    if position is None:
        return None
    return next(
        (kw.value for kw in value.keywords if kw.arg == "default"),
        value.args[position] if len(value.args) > position else None,
    )


def _default_pairs(node: ast.AST) -> list:
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return [
            (_call_name(target), _default_expression(node.value)) for target in targets
        ]
    if isinstance(node, ast.Dict):
        return [
            (key.value, value)
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        ]
    return []


def _redacted_source(text: str, tree: ast.AST) -> List[str]:
    spans = set()
    for node in ast.walk(tree):
        for name, value in _default_pairs(node):
            for literal in ast.walk(value) if value is not None else ():
                if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
                    if _safe_default(name, literal.value) != literal.value:
                        spans.add(
                            (
                                literal.lineno,
                                literal.col_offset,
                                literal.end_lineno,
                                literal.end_col_offset,
                            )
                        )
    # AST columns are UTF-8 byte offsets, including in non-ASCII source files.
    lines = [line.encode("utf-8") for line in text.splitlines()]
    for start, column, end, end_column in sorted(spans, reverse=True):
        suffix = lines[end - 1][end_column:]
        lines[start - 1] = lines[start - 1][:column] + b'"[redacted]"'
        if start == end:
            lines[start - 1] += suffix
        else:
            lines[start : end - 1] = [b""] * (end - start - 1)
            lines[end - 1] = suffix
    return [line.decode("utf-8") for line in lines]


def _template(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return re.sub(r"%[-+#0-9.]*[sdrf]|\{[^{}]*\}", "<expr>", node.value)
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value if isinstance(part, ast.Constant) else "<expr>"
            for part in node.values
        )
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mod):
            return _template(node.left)
        if isinstance(node.op, ast.Add):
            return (_template(node.left) or "<expr>") + (
                _template(node.right) or "<expr>"
            )
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        return _template(node.func.value)
    return ""


def _error_expressions(node: ast.AST) -> list:
    if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
        return node.exc.args[:1]
    if isinstance(node, ast.Call):
        expressions = [
            kw.value for kw in node.keywords if kw.arg in ("message", "state_message")
        ]
        if isinstance(node.func, ast.Attribute) and node.func.attr in (
            "warning",
            "error",
            "exception",
            "critical",
        ):
            expressions.extend(node.args[:1])
        return expressions
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(_call_name(target) == "state_message" for target in targets):
            return [node.value] if node.value else []
    return []


def _error_rows(tree: ast.AST, relative: str, file: _File) -> list:
    rows, seen = [], set()
    for node in ast.walk(tree):
        for expression in _error_expressions(node):
            template = _template(expression)
            if not _terms(template.replace("<expr>", "")):
                continue
            key = expression.lineno, template
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "file": relative,
                    "line": expression.lineno,
                    "symbol": file.scope(expression.lineno).name,
                    "template": template,
                }
            )
    return rows


def _keyword_rows(tree: ast.AST, relative: str, file: _File) -> list:
    rows = {
        scope.name: {
            "file": relative,
            "line": scope.start,
            "symbol": scope.name,
            "text": scope.name,
        }
        for scope in file.scopes
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        scope = file.scope(node.lineno)
        row = rows.setdefault(
            scope.name,
            {"file": relative, "line": node.lineno, "symbol": scope.name, "text": ""},
        )
        row["text"] += " " + node.value
    return list(rows.values())


def _search_index(rows: list, field: str) -> _SearchIndex:
    postings = defaultdict(set)
    for index, row in enumerate(rows):
        text = row[field].replace("<expr>", "")
        row["terms"] = _terms(text)
        row["normalized"] = _normalize(text)
        row["normalized_symbol"] = _normalize(row["symbol"])
        if field == "template":
            row["chunks"] = [
                _normalize(chunk)
                for chunk in row[field].split("<expr>")
                if _normalize(chunk)
            ]
        for term in row["terms"]:
            postings[term].add(index)
    idf = {term: math.log1p(len(rows) / len(ids)) for term, ids in postings.items()}
    return _SearchIndex(rows, dict(postings), idf)


def _prebuilt_errors(root: Path, files: dict) -> list:
    """Read optional {"version": 1, "errors": [{file, line, template}]} metadata."""
    try:
        path = _safe_path(root, "source_error_index.json", source=False)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") != 1:
            return []
        return _validated_error_rows(payload.get("errors"), files)
    except _READ_ERRORS:
        return []


def _validated_error_rows(rows: Any, files: dict) -> list:
    if not isinstance(rows, list):
        return []
    result = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        relative, line, template = row.get("file"), row.get("line"), row.get("template")
        if not isinstance(relative, str) or relative not in files:
            continue
        file = files[relative]
        if type(line) is not int or not 1 <= line <= len(file.lines):
            continue
        if not isinstance(template, str) or not _terms(template.replace("<expr>", "")):
            continue
        result.append(
            {
                "file": relative,
                "line": line,
                "template": template,
                "symbol": file.scope(line).name,
            }
        )
    return result


def _build_source_index() -> _SourceIndex:
    root = _package_root()
    files, errors, keywords = {}, [], []
    for relative in _source_paths(root):
        try:
            text, tree = _read_python(root, relative)
        except _READ_ERRORS:
            continue
        name = "gpustack/" + relative
        file = _File(_redacted_source(text, tree), _scopes(tree))
        files[name] = file
        errors.extend(_error_rows(tree, name, file))
        keywords.extend(_keyword_rows(tree, name, file))
    errors = _prebuilt_errors(root, files) or errors
    return _SourceIndex(
        str(root),
        files,
        _search_index(errors, "template"),
        _search_index(keywords, "text"),
    )


def _location_parts(location: str, root: str) -> Tuple[str, str]:
    if re.search(r"[\\\x00-\x1f\x7f]", location) or ".." in location:
        raise _LocationError("Invalid source location.")
    path, separator, target = location.rpartition(":")
    if not separator or not path or not target:
        raise _LocationError("Use a source path followed by :line or :symbol.")
    if path.startswith(root + "/"):
        path = path[len(root) + 1 :]
    elif path.startswith("/"):
        match = re.search(r"/(?:site|dist)-packages/gpustack/(.+)$", path)
        if not match:
            raise _LocationError("Source path is not allowed.")
        path = match[1]
    if "/" not in path and not path.endswith(".py"):
        path = path.replace(".", "/") + ".py"
    path = path.removeprefix("gpustack/")
    if not _allowed(path) or not path.endswith(".py"):
        raise _LocationError("Source path is not allowed.")
    return "gpustack/" + path, target


def _snippet(
    file: _File, line: int, max_lines: int, scope: Optional[_Scope] = None
) -> Tuple[str, bool]:
    scope = scope or file.scope(line)
    start = max(scope.start, min(line - max_lines // 2, scope.end - max_lines + 1))
    end = min(scope.end, start + max_lines - 1)
    snippet = "\n".join(
        f"{number}: {file.lines[number - 1]}" for number in range(start, end + 1)
    )
    return snippet, start > scope.start or end < scope.end


def _locate(index: _SourceIndex, location: str, max_lines: int) -> Tuple[list, bool]:
    path, target = _location_parts(location, index.root)
    file = index.files.get(path)
    if file is None:
        raise _LocationError("Source file is unavailable or not allowed.")
    if target.isdecimal():
        line = int(target)
        if not 1 <= line <= len(file.lines):
            raise _LocationError("Source line is outside the file.")
        scope = file.scope(line)
    else:
        scope = next((scope for scope in file.scopes if scope.name == target), None)
        scope = scope or next(
            (scope for scope in file.scopes if scope.name.rsplit(".", 1)[-1] == target),
            None,
        )
        if scope is None:
            raise _LocationError("Source symbol was not found.")
        line = scope.start
    snippet, truncated = _snippet(file, line, max_lines, scope)
    return [
        {"file": path, "line": line, "symbol": scope.name, "snippet": snippet}
    ], truncated


def _rank_source(index: _SearchIndex, query: str, *, errors: bool) -> list:
    terms, normalized = _terms(query), _normalize(query)
    candidates = set()
    for term in terms:
        candidates.update(index.postings.get(term, ()))
    scored = []
    for position in candidates:
        row = index.rows[position]
        matched = terms & row["terms"]
        score = sum(index.idf[term] for term in matched)
        if errors:
            chunks = row["chunks"]
            coverage = sum(len(chunk) for chunk in chunks if chunk in normalized)
            score *= len(matched) / len(row["terms"])
            score += 10 * coverage / max(1, sum(map(len, chunks)))
        else:
            name = row["normalized_symbol"]
            score += 100 if name == normalized else 20 if normalized in name else 0
        scored.append((score, row))
    return sorted(scored, key=lambda item: (-item[0], item[1]["file"], item[1]["line"]))


def _source_matches(
    index: _SourceIndex, query: str, mode: str, limit: int, max_lines: int
) -> Tuple[list, int, bool]:
    ranked = _rank_source(
        index.errors if mode == "error_text" else index.keywords,
        query,
        errors=mode == "error_text",
    )
    rows, clipped = [], len(ranked) > limit
    for score, row in ranked[:limit]:
        result = {key: row[key] for key in ("file", "line", "symbol")}
        result["score"] = round(score, 4)
        if mode == "error_text":
            result["template"] = row["template"]
        if mode == "keyword" or not rows:
            result["snippet"], truncated = _snippet(
                index.files[row["file"]], row["line"], max_lines
            )
            clipped |= truncated
        rows.append(result)
    return rows, len(ranked), clipped


async def inspect_gpustack_source(
    *,
    mode: Literal["location", "error_text", "keyword"] = "error_text",
    location: Optional[str] = None,
    error_text: Optional[str] = None,
    keyword: Optional[str] = None,
    limit: int = 3,
    max_bytes: int = 4096,
    max_lines: int = 80,
) -> dict:
    """Locate allowlisted code by source location, error template or keyword.

    Args:
        mode: Select location, error_text or keyword search.
        location: Package-relative path or dotted module followed by :line/:symbol.
        error_text: An emitted error message; only static templates are returned.
        keyword: A symbol, docstring term or technical string to find.
        limit: Maximum number of matches.
        max_bytes: Maximum encoded JSON size, at least 128 bytes.
        max_lines: Maximum lines per function/class snippet.

    Returns:
        Available, mode, total_matches, items and truncated, or a clean error.
    """
    error = _validate_options(limit, max_bytes, max_lines)
    if error:
        return error
    if mode not in ("location", "error_text", "keyword"):
        return {"available": False, "error": "Invalid source inspection mode."}
    query = {"location": location, "error_text": error_text, "keyword": keyword}[mode]
    if not isinstance(query, str) or not query.strip():
        return {"available": False, "error": f"A {mode} input is required."}
    try:
        index = await _cached_index("source", _build_source_index, _SOURCE_LOCK)
        if not index.files:
            return {"available": False, "error": "GPUStack source is unavailable."}
        if mode == "location":
            rows, truncated = _locate(index, query, max_lines)
            total = len(rows)
        else:
            rows, total, truncated = _source_matches(
                index, query, mode, limit, max_lines
            )
    except _LocationError as exc:
        return {"available": False, "error": str(exc)}
    except _READ_ERRORS:
        return {"available": False, "error": "GPUStack source is unavailable."}
    return _fit(
        {
            "available": True,
            "mode": mode,
            "total_matches": total,
            "items": rows,
            "truncated": truncated,
        },
        max_bytes,
    )
