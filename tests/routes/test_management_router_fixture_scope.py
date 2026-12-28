"""Prevent per-test mounting of the full management_router in the test suite."""

import ast
from pathlib import Path


TESTS_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_SCOPES = frozenset({"module", "session"})


def _is_management_router_arg(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "management_router") or (
        isinstance(node, ast.Attribute) and node.attr == "management_router"
    )


def _is_include_management_router_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if not (
        isinstance(node.func, ast.Attribute) and node.func.attr == "include_router"
    ):
        return False
    return any(_is_management_router_arg(arg) for arg in node.args) or any(
        _is_management_router_arg(kw.value) for kw in node.keywords
    )


def _fixture_scope(func: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    for decorator in func.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue
        target = decorator.func
        is_fixture = (isinstance(target, ast.Name) and target.id == "fixture") or (
            isinstance(target, ast.Attribute) and target.attr == "fixture"
        )
        if not is_fixture:
            continue
        for kw in decorator.keywords:
            if kw.arg == "scope" and isinstance(kw.value, ast.Constant):
                return str(kw.value.value)
        if decorator.args and isinstance(decorator.args[0], ast.Constant):
            return str(decorator.args[0].value)
        return "function"
    return None


def find_unscoped_management_router_mounts(source: str, filename: str) -> list[str]:
    """Return violations where include_router(management_router) runs per test."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    def visit(node: ast.AST, enclosing_scope: str | None) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = _fixture_scope(node)
            for child in ast.iter_child_nodes(node):
                visit(child, scope)
            return
        if _is_include_management_router_call(node):
            if enclosing_scope not in ALLOWED_SCOPES:
                violations.append(
                    f"{filename}:{node.lineno} mounts management_router outside a "
                    "module- or session-scoped fixture; reuse management_app from "
                    "tests/routes/conftest.py or mount inside a module-scoped fixture"
                )
        for child in ast.iter_child_nodes(node):
            visit(child, enclosing_scope)

    visit(tree, None)
    return violations


def test_management_router_is_mounted_only_in_shared_fixtures():
    violations: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("*.py")):
        rel = path.relative_to(TESTS_ROOT.parent).as_posix()
        violations.extend(
            find_unscoped_management_router_mounts(
                path.read_text(encoding="utf-8"), rel
            )
        )
    assert not violations, "\n".join(violations)


def test_guardrail_flags_function_scoped_and_allows_module_scoped_mounts():
    bad = """
import pytest

@pytest.fixture
def api():
    app.include_router(management_router)
"""
    bad_kw = """
import pytest

@pytest.fixture
def api():
    app.include_router(router=management_router)
"""
    good = """
import pytest

@pytest.fixture(scope="module")
def shared_app():
    app.include_router(management_router)
"""
    assert len(find_unscoped_management_router_mounts(bad, "bad.py")) == 1
    assert len(find_unscoped_management_router_mounts(bad_kw, "bad_kw.py")) == 1
    assert find_unscoped_management_router_mounts(good, "good.py") == []
