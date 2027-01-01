"""Structural tenant-awareness and coverage invariants across routes and schemas."""

from __future__ import annotations

import importlib
import pkgutil
from types import SimpleNamespace
from typing import Annotated, FrozenSet, Set

from fastapi import APIRouter, Depends
from fastapi.routing import APIRoute
import pytest
from sqlalchemy.dialects import postgresql
from sqlmodel import SQLModel

from gpustack.api.auth import get_admin_user
from gpustack.api.exceptions import (
    ForbiddenException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.route_invariants import HttpRouteKey, collect_dependency_callables
from gpustack.api.tenant import (
    TenantContext,
    assert_org_owned_writable,
    assert_resource_visible,
    get_tenant_context,
    require_platform_admin,
    tenant_list_conditions,
    validate_owner_principal,
)
from gpustack.routes.routes import v1_base_router
import gpustack.schemas
from gpustack.schemas.clusters import CloudCredential
from gpustack.schemas.principals import OrgRole, PrincipalType
from tests.routes.test_tenant_isolation_matrix import RUNTIME_ISOLATION_COVERED_TABLES

# Non-admin routes mounted on v1_base_router whose handlers intentionally do not
# take a TenantContext parameter (nor a route-local sub-dependency using one).
# Adding a new non-tenant handler under v1_base_router requires explicit review
# and justification here.
AUDITED_NON_TENANT_BASE_ROUTES: FrozenSet[HttpRouteKey] = frozenset(
    {
        # Read-only platform catalogs (no tenant-owned rows).
        ("GET", "/benchmark-profiles/default-config"),
        ("GET", "/cache-providers"),
        ("GET", "/cache-providers/{name}"),
        ("GET", "/draft-models"),
        ("GET", "/pd-modes"),
        ("GET", "/pd-recipes"),
        ("GET", "/request-priority-classes"),
        ("GET", "/request-priority-classes/{class_id}"),
        # Platform-level metrics configuration.
        ("GET", "/metrics/config"),
        ("GET", "/metrics/default-config"),
        # Self-scoped user routes keyed strictly by the authenticated user.id.
        ("GET", "/users/me"),
        ("PUT", "/users/me"),
        ("GET", "/users/me/organizations"),
        # Resolves TenantContext inside the handler via resolve_tenant_context().
        ("GET", "/dashboard/overview"),
        # Stateless provider connectivity checks (no DB queries; SSRF-guarded).
        ("POST", "/model-providers/get-models"),
        ("POST", "/model-providers/test-decision-model"),
        ("POST", "/model-providers/test-model"),
        # Global group directory pickers (no tenant ownership; gated by
        # require_org_role(OrgRole.OWNER)).
        ("GET", "/groups"),
        ("GET", "/groups/{group_id}"),
        # Worker bootstrap registration authorized via cluster/worker principal.
        ("POST", "/workers"),
    }
)

# SQLModel tables carrying an ``owner_principal_id`` column that are not
# user-facing CRUD resources in ``RUNTIME_ISOLATION_COVERED_TABLES``.
# Every newly added tenant-owned table must either join the runtime isolation
# matrix in ``test_tenant_isolation_matrix.py`` or be explicitly classified here.
AUDITED_SPECIALIZED_TENANT_TABLES: FrozenSet[str] = frozenset(
    {
        # Telemetry, usage, audit, and archive tables (queried via dedicated
        # usage/monitoring routes rather than generic CRUD endpoints).
        "benchmark_monitoring_payloads",
        # Tombstones of deleted API keys: written by the delete paths, read
        # by the usage flush to attribute reports still in flight; no route.
        "deleted_api_keys",
        "metered_usage",
        "metered_usage_archive",
        "model_usage_details",
        "model_usage_details_archive",
        "model_usages",
        "resource_events",
        "resource_events_archive",
        # Platform-curated OTA / source catalog tables (managed via admin-only
        # /ota-sources; owner_principal_id is excluded from public payloads).
        "cache_provider_sources",
        "catalog_model_entries",
        "catalog_sources",
        "inference_backend_sources",
        "inference_runner_sources",
        "router_image_sources",
        "router_override_entries",
        "runner_override_entries",
        # Read-only SQL views (scoped via dedicated visibility queries).
        "gpu_devices_view",
        "non_admin_user_models",
        # Internal authentication table (never exposed through CRUD routes).
        "user_passwords",
    }
)


def _route_handler_consumes_tenant_context(route: APIRoute) -> bool:
    """Return True if the route endpoint or a named route-local dependency takes TenantContext.

    Router-level and decorator ``dependencies=[Depends(...)]`` entries have
    ``dep.name is None`` and do not pass ``ctx`` to the endpoint handler.
    Inspecting only named FastAPI ``Dependant`` entries (which already resolve
    postponed annotations from ``from __future__ import annotations``) catches
    handlers mounted on a role-gated or helper-gated router that forget to
    filter queries by ``ctx``.
    """
    for dep in route.dependant.dependencies:
        if dep.name is None:
            continue
        call = dep.call
        if call is get_tenant_context:
            return True
        if call is not None and getattr(call, "__module__", "").startswith(
            "gpustack.routes."
        ):
            if get_tenant_context in collect_dependency_callables(dep):
                return True
    return False


def _discover_owner_principal_tables() -> Set[str]:
    for modinfo in pkgutil.walk_packages(
        gpustack.schemas.__path__, gpustack.schemas.__name__ + "."
    ):
        importlib.import_module(modinfo.name)

    def _walk_subclasses(cls: type) -> Set[type]:
        out: Set[type] = set()
        for sub in cls.__subclasses__():
            out.add(sub)
            out.update(_walk_subclasses(sub))
        return out

    tables: Set[str] = set()
    for cls in _walk_subclasses(SQLModel):
        if not cls.__module__.startswith("gpustack."):
            continue
        table = getattr(cls, "__table__", None)
        tablename = getattr(cls, "__tablename__", None)
        if tablename and table is not None and "owner_principal_id" in table.columns:
            tables.add(tablename)
    return tables


def test_v1_base_router_handlers_consume_tenant_context_or_are_audited():
    """Every non-admin route on v1_base_router must consume TenantContext or be audited."""
    without_ctx: Set[HttpRouteKey] = set()

    for route in v1_base_router.routes:
        if not isinstance(route, APIRoute):
            continue
        deps = collect_dependency_callables(route.dependant)
        if get_admin_user in deps or require_platform_admin in deps:
            continue
        if _route_handler_consumes_tenant_context(route):
            continue
        for method in route.methods - {"HEAD", "OPTIONS"}:
            without_ctx.add((method, route.path))

    unexpected = sorted(without_ctx - AUDITED_NON_TENANT_BASE_ROUTES)
    assert not unexpected, (
        "Non-admin v1_base_router route handler(s) do not consume TenantContext: "
        f"{unexpected}. Inject TenantContextDep and enforce tenant filtering, "
        "gate with require_platform_admin, or—if strictly non-tenant—audit in "
        "AUDITED_NON_TENANT_BASE_ROUTES."
    )

    stale = sorted(AUDITED_NON_TENANT_BASE_ROUTES - without_ctx)
    assert (
        not stale
    ), f"Remove stale entries from AUDITED_NON_TENANT_BASE_ROUTES: {stale}"


def test_every_owner_principal_table_is_covered_by_isolation_matrix_or_audited():
    """Every SQLModel table with owner_principal_id must be matrix-tested or classified."""
    discovered = _discover_owner_principal_tables()
    overlap = sorted(
        RUNTIME_ISOLATION_COVERED_TABLES & AUDITED_SPECIALIZED_TENANT_TABLES
    )
    assert not overlap, f"Tables listed in both runtime and specialized sets: {overlap}"

    accounted = RUNTIME_ISOLATION_COVERED_TABLES | AUDITED_SPECIALIZED_TENANT_TABLES
    uncovered = sorted(discovered - accounted)
    assert not uncovered, (
        "Tenant-owned table(s) with owner_principal_id are not covered by "
        f"cross-tenant isolation tests: {uncovered}. Add them to "
        "TENANT_RESOURCE_SPECS in test_tenant_isolation_matrix.py or classify "
        "non-CRUD tables in AUDITED_SPECIALIZED_TENANT_TABLES."
    )

    stale = sorted(accounted - discovered)
    assert not stale, f"Remove stale table entries: {stale}"


def _ctx(
    *,
    kind: PrincipalType = PrincipalType.USER,
    is_admin: bool = False,
    principal_id: int | None = 202,
    org_role: OrgRole | None = OrgRole.OWNER,
    personal: bool = False,
    scoped_cluster_id: int | None = None,
    scoped_cluster_owner_id: int | None = None,
) -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(id=2002, kind=kind, is_admin=is_admin),
        is_platform_admin=is_admin,
        current_principal_id=principal_id,
        org_role=org_role,
        current_is_personal_scope=personal,
        scoped_cluster_id=scoped_cluster_id,
        scoped_cluster_owner_id=scoped_cluster_owner_id,
    )


@pytest.mark.parametrize(
    "caller_ctx",
    [
        _ctx(principal_id=202, org_role=OrgRole.OWNER),
        _ctx(principal_id=303, org_role=None, personal=True),
        _ctx(
            kind=PrincipalType.SYSTEM,
            principal_id=None,
            org_role=None,
            scoped_cluster_id=22,
            scoped_cluster_owner_id=202,
        ),
    ],
    ids=["other-org-owner", "personal-scope", "other-cluster-system"],
)
def test_tenant_primitives_deny_cross_tenant_read_and_write(caller_ctx):
    org_a_row = SimpleNamespace(id=1, owner_principal_id=101, cluster_id=11)

    with pytest.raises(NotFoundException):
        assert_resource_visible(caller_ctx, org_a_row)

    with pytest.raises(ForbiddenException):
        assert_org_owned_writable(caller_ctx, org_a_row)


def test_tenant_primitives_enforce_role_global_and_list_boundaries():
    org_a_member = _ctx(principal_id=101, org_role=OrgRole.MEMBER)
    org_a_row = SimpleNamespace(id=1, owner_principal_id=101)
    global_row = SimpleNamespace(id=2, owner_principal_id=None)

    # Org member cannot mutate infra-level org rows (allow_member=False) or global rows.
    with pytest.raises(ForbiddenException):
        assert_org_owned_writable(org_a_member, org_a_row, allow_member=False)
    with pytest.raises(ForbiddenException):
        assert_org_owned_writable(
            _ctx(principal_id=101, org_role=OrgRole.OWNER), global_row
        )

    # Cross-org or global creation is rejected for non-admins.
    with pytest.raises(InvalidException):
        validate_owner_principal(101, _ctx(principal_id=202, org_role=OrgRole.OWNER))
    with pytest.raises(InvalidException):
        validate_owner_principal(None, _ctx(principal_id=202, org_role=OrgRole.OWNER))

    # Scoped system principal on a table without cluster_id gets fail-closed false().
    scoped_sys = _ctx(
        kind=PrincipalType.SYSTEM,
        principal_id=None,
        org_role=None,
        scoped_cluster_id=22,
        scoped_cluster_owner_id=202,
    )
    conds = tenant_list_conditions(scoped_sys, CloudCredential)
    assert len(conds) == 1
    compiled = str(
        conds[0].compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )
    assert compiled.lower() == "false"


def test_route_handler_consumes_tenant_context_ignores_router_dependencies():
    """Unnamed router-level dependencies must not satisfy handler TenantContext checks."""

    async def _route_module_gate(
        ctx: Annotated[TenantContext, Depends(get_tenant_context)],
    ) -> int:
        return ctx.current_principal_id or 0

    _route_module_gate.__module__ = "gpustack.routes.synthetic_test"

    router_direct_gate = APIRouter(dependencies=[Depends(get_tenant_context)])

    @router_direct_gate.get("/direct-gate")
    async def _handler_without_ctx_direct():
        return {}

    router_module_gate = APIRouter(dependencies=[Depends(_route_module_gate)])

    @router_module_gate.get("/module-gate")
    async def _handler_without_ctx_module():
        return {}

    router_with_param = APIRouter()

    @router_with_param.get("/named-ctx")
    async def _handler_with_named_ctx(
        ctx: Annotated[TenantContext, Depends(get_tenant_context)],
    ):
        return {}

    @router_with_param.get("/named-subdep")
    async def _handler_with_named_subdep(
        owner_id: int = Depends(_route_module_gate),
    ):
        return {"owner_id": owner_id}

    assert not _route_handler_consumes_tenant_context(router_direct_gate.routes[0])
    assert not _route_handler_consumes_tenant_context(router_module_gate.routes[0])
    assert _route_handler_consumes_tenant_context(router_with_param.routes[0])
    assert _route_handler_consumes_tenant_context(router_with_param.routes[1])
