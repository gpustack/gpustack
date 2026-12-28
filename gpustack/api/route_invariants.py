"""Introspection helpers for route authentication and authorization invariants.

Shared between GPUStack and extension plugins so every mounted FastAPI router
or app can enforce the same authentication, scope, and write-authorization
contracts in tests.
"""

from collections import Counter
from typing import (
    Callable,
    Counter as CounterType,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
    Type,
)

from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute, APIWebSocketRoute

from gpustack.schemas.principals import OrgRole

WRITE_HTTP_METHODS: FrozenSet[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
HttpRouteKey = Tuple[str, str]
RouteSignature = Tuple[str, str, Tuple[str, ...]]


def collect_dependency_callables(dependant: Dependant) -> Set[Callable]:
    """Collect every unique callable in a FastAPI dependency tree.

    Args:
        dependant: Root FastAPI Dependant attached to an HTTP or WebSocket route.

    Returns:
        Set of dependency callables reachable from the route.
    """
    calls: Set[Callable] = set()
    stack = list(dependant.dependencies)
    visited: Set[int] = {id(dep) for dep in stack}
    while stack:
        dep = stack.pop()
        if dep.call is not None:
            calls.add(dep.call)
        for sub_dep in dep.dependencies:
            sub_id = id(sub_dep)
            if sub_id not in visited:
                visited.add(sub_id)
                stack.append(sub_dep)
    return calls


def route_signature(route: object) -> RouteSignature:
    """Build a canonical ``(type_name, path, sorted_methods)`` key for a route.

    Args:
        route: Starlette or FastAPI route object.

    Returns:
        Canonical tuple identifying the route's type, path, and HTTP methods.
    """
    return (
        type(route).__name__,
        getattr(route, "path", "") or "",
        tuple(sorted(getattr(route, "methods", None) or ())),
    )


def find_extra_routes(
    app_routes: Iterable[object],
    base_routes: Iterable[object],
) -> CounterType[RouteSignature]:
    """Return route signatures present in ``app_routes`` beyond ``base_routes``.

    Uses multiset subtraction so duplicate registrations sharing an existing
    signature in ``base_routes`` are preserved instead of silently dropped.

    Args:
        app_routes: Full route list mounted on an application.
        base_routes: Baseline routes already audited separately (e.g. ``api_router``).

    Returns:
        Counter of extra route signatures and their excess registration counts.
    """
    app_counts = Counter(route_signature(route) for route in app_routes)
    base_counts = Counter(route_signature(route) for route in base_routes)
    return app_counts - base_counts


def find_unexpected_route_types(
    routes: Iterable[object],
    allowed_types: Tuple[Type[object], ...] = (APIRoute, APIWebSocketRoute),
) -> List[str]:
    """Return class names of routes not matching ``allowed_types``.

    Args:
        routes: Starlette or FastAPI route objects to inspect.
        allowed_types: Permitted route classes.

    Returns:
        List of unexpected route type names in registration order.
    """
    return [
        type(route).__name__ for route in routes if not isinstance(route, allowed_types)
    ]


def find_unauthenticated_http_routes(
    routes: Iterable[object],
    auth_dependencies: FrozenSet[Callable],
) -> CounterType[HttpRouteKey]:
    """Count HTTP routes lacking any dependency in ``auth_dependencies``.

    Args:
        routes: Routes to inspect; non-APIRoute entries are ignored.
        auth_dependencies: Callables considered valid HTTP authenticators.

    Returns:
        Counter of ``(method, path)`` pairs with no matching auth dependency.
    """
    unauthenticated: CounterType[HttpRouteKey] = Counter()
    for route in routes:
        if not isinstance(route, APIRoute):
            continue
        deps = collect_dependency_callables(route.dependant)
        if not (deps & auth_dependencies):
            for method in route.methods:
                unauthenticated[(method, route.path)] += 1
    return unauthenticated


def find_unauthenticated_websocket_routes(
    routes: Iterable[object],
    auth_dependencies: FrozenSet[Callable],
) -> CounterType[str]:
    """Count WebSocket routes lacking any dependency in ``auth_dependencies``.

    Args:
        routes: Routes to inspect; non-APIWebSocketRoute entries are ignored.
        auth_dependencies: Callables considered valid WebSocket authenticators.

    Returns:
        Counter of WebSocket route paths with no matching auth dependency.
    """
    unauthenticated: CounterType[str] = Counter()
    for route in routes:
        if not isinstance(route, APIWebSocketRoute):
            continue
        deps = collect_dependency_callables(route.dependant)
        if not (deps & auth_dependencies):
            unauthenticated[route.path] += 1
    return unauthenticated


def find_routes_with_dependency(
    routes: Iterable[object],
    dependency: Callable,
) -> CounterType[HttpRouteKey]:
    """Count HTTP routes whose dependency graph includes ``dependency``.

    Args:
        routes: Routes to inspect; non-APIRoute entries are ignored.
        dependency: Target FastAPI dependency callable.

    Returns:
        Counter of ``(method, path)`` pairs wired with ``dependency``.
    """
    matched: CounterType[HttpRouteKey] = Counter()
    for route in routes:
        if not isinstance(route, APIRoute):
            continue
        deps = collect_dependency_callables(route.dependant)
        if dependency in deps:
            for method in route.methods:
                matched[(method, route.path)] += 1
    return matched


def has_required_org_role(
    deps: Iterable[Callable],
    allowed_roles: FrozenSet[OrgRole],
    *,
    allow_system: bool = True,
) -> bool:
    """Return True if any dependency restricts callers to a subset of ``allowed_roles``.

    An empty ``required_org_roles`` frozenset (for example
    ``require_org_role(allow_system=True)``) rejects all non-admin organization
    users and therefore satisfies ``required <= allowed_roles``. By contrast,
    ``allow_system=True`` broadens access to SYSTEM principals without relaxing
    the role check, so callers that forbid SYSTEM principals pass
    ``allow_system=False``.

    Args:
        deps: Collected dependency callables for a route.
        allowed_roles: Organization roles permitted for the operation.
        allow_system: Whether dependencies marked ``allow_system=True`` satisfy
            the check.

    Returns:
        True when at least one ``require_org_role`` dependency satisfies both
        the role subset and system-principal constraints.
    """
    for dep in deps:
        required: Optional[FrozenSet[OrgRole]] = getattr(
            dep, "required_org_roles", None
        )
        if required is None:
            continue
        if not allow_system and getattr(dep, "allow_system", False):
            continue
        if required <= allowed_roles:
            return True
    return False


def find_broad_management_write_routes(
    routes: Iterable[object],
    *,
    privileged_dependencies: FrozenSet[Callable],
    allowed_org_roles: FrozenSet[OrgRole] = frozenset({OrgRole.OWNER}),
    allow_system: bool = True,
    write_methods: FrozenSet[str] = WRITE_HTTP_METHODS,
) -> CounterType[HttpRouteKey]:
    """Count write routes not gated at router level by admin, system, or org-role deps.

    Routes returned here rely on handler-level authorization or intentionally
    accept any authenticated caller (including plain organization members).

    Args:
        routes: Routes to inspect; non-APIRoute entries are ignored.
        privileged_dependencies: Callables that restrict the route to platform
            admins or dedicated system principals.
        allowed_org_roles: Organization roles sufficient at the router gate.
        allow_system: Whether ``require_org_role(..., allow_system=True)``
            dependencies satisfy the role gate.
        write_methods: HTTP methods considered mutating or state-changing.

    Returns:
        Counter of ``(method, path)`` pairs lacking router-level privileged authz.
    """
    broad_writes: CounterType[HttpRouteKey] = Counter()
    for route in routes:
        if not isinstance(route, APIRoute):
            continue
        methods = set(route.methods) & write_methods
        if not methods:
            continue
        deps = collect_dependency_callables(route.dependant)
        if (deps & privileged_dependencies) or has_required_org_role(
            deps, allowed_org_roles, allow_system=allow_system
        ):
            continue
        for method in methods:
            broad_writes[(method, route.path)] += 1
    return broad_writes
