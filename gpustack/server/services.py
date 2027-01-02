import logging
from datetime import datetime, timezone
from uuid import uuid4
from typing import (
    Dict,
    FrozenSet,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
)
from cachetools import LRUCache
from sqlalchemy import delete, event as sa_event, func, or_, inspect
from sqlalchemy.exc import IntegrityError
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy.orm.attributes import get_history, set_committed_value

from gpustack.api.exceptions import (
    ConflictException,
    ForbiddenException,
    HTTPException,
    InternalServerErrorException,
    NotFoundException,
)
from gpustack.gpu_instances.principal_cleanup import (
    delete_principal_namespaces,
    user_gpu_service_blockers,
)

from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.deleted_api_keys import DELETED_API_KEY_RETENTION, DeletedApiKey
from gpustack.schemas.benchmark import (
    Benchmark,
    BenchmarkStateEnum,
    BenchmarkTargetModeEnum,
)
from gpustack.schemas.cache_services import (
    CacheService,
    CacheServiceInstance,
    CacheServiceInstanceCreate,
)
from gpustack.schemas.links import (
    ModelRoutePrincipalLink,
    ModelInstanceModelFileLink,
    ModelInstanceDraftModelFileLink,
)
from gpustack.schemas.inference_backend import is_built_in_backend, is_custom_backend
from gpustack.schemas.model_files import ModelFile
from gpustack.schemas.models import (
    find_role,
    frozen_backend_family,
    BackendEnum,
    get_backend,
    ROUTER_DEFAULT_MEMORY,
    Model,
    ModelInstance,
    ModelSource,
    ModelInstanceStateEnum,
    ModelInstanceWorkload,
    ModelInstanceLegacyStop,
    ModelInstanceUpdate,
    DistributedServers,
    ModelInstanceWorkloadStateEnum,
    RouterCPURejection,
    member_worker_ids,
)
from gpustack.schemas.model_routes import (
    ModelRoute,
    MyModel,
    ModelRouteTarget,
    TargetStateEnum,
    AccessPolicyEnum,
    effective_route_name,
)
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
    get_platform_principal_id,
    platform_principal_id,
)
from gpustack.schemas.users import AuthProviderEnum, User
from gpustack.schemas.revoked_sessions import RevokedSession
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack import envs
from gpustack.utils.network import is_heartbeat_offline
from gpustack.utils.name import router_recovery_workload_name
from gpustack.server.cache import (
    delete_cache_by_key,
    invalidate_cache_by_key_sync,
    is_distributed_cache_enabled,
    locked_cached,
)
from gpustack.mixins.active_record import register_post_commit_hook
from gpustack.server.bus import Event, EventType, changed_scalar, event_bus
from gpustack.server.db import async_session
from gpustack.server.cache_services import (
    report_cache_warnings,
    resolve_instance_cache_config_safe,
)
from gpustack.server.cache_service_resources import cache_ram_by_worker
from gpustack.server.coordinator.leadership import leader_epoch
from gpustack.server.worker_allocated_cache import (
    invalidate_cache_workers_ram,
    invalidate_worker_gpu_configs,
    invalidate_workers_allocated,
)
from gpustack.utils.usage_snapshots import propagate_user_rename
from gpustack.utils.inference_backend import resolve_backend_family_name
from gpustack.validation.scheduler import EngineValidation
from gpustack.utils.model_instance_workers import (
    requires_group_recovery,
    get_model_instance_workloads,
    has_model_instance_stop_barrier,
    requires_model_instance_stop_barrier,
    assigned_managed_workload_worker_ids,
    get_model_instance_worker_match,
    model_instance_workloads_stopped,
    model_instance_legacy_stop,
    router_cpu_rejection,
    maintenance_inference_path_unavailable,
    managed_workload_serving_apis,
    model_instance_endpoints,
    requires_group_recovery_for_model,
    has_group_recovery_layout,
    independent_recovery_backend,
)

logger = logging.getLogger(__name__)

# States in which a benchmark's load generator may still be sending requests.
# The terminal states (COMPLETED, STOPPED, ERROR) end its model access.
# UNREACHABLE is excluded as well: a benchmark in that state cannot return to
# an active state.
_LIVE_BENCHMARK_STATES = (
    BenchmarkStateEnum.PENDING,
    BenchmarkStateEnum.QUEUED,
    BenchmarkStateEnum.RUNNING,
)


class RouteTargetResolution(NamedTuple):
    """Routing decision for a single ModelRouteTarget."""

    model_id: int
    overridden_model_name: Optional[str]
    weight: int


class _AccessibleModelScopes(NamedTuple):
    """Cached per-user accessible route names partitioned by tenant context."""

    is_admin: bool
    all_names: FrozenSet[str]
    unscoped: FrozenSet[str]
    personal: FrozenSet[str]
    by_principal: Dict[int, FrozenSet[str]]


_EMPTY_ACCESSIBLE_MODEL_SCOPES = _AccessibleModelScopes(
    is_admin=False,
    all_names=frozenset(),
    unscoped=frozenset(),
    personal=frozenset(),
    by_principal={},
)


def _route_effective_name(route, principal_by_id: Dict[int, Principal]) -> str:
    owner = (
        principal_by_id.get(route.owner_principal_id)
        if route.owner_principal_id
        else None
    )
    return effective_route_name(
        route.name,
        getattr(owner, "name", None),
        getattr(owner, "id", None) == platform_principal_id(),
    )


def _auth_cache_ttl() -> int:
    """Use a longer TTL for post-commit-invalidated auth caches on single-node
    servers so thousands of worker credentials do not churn the DB every 10m."""
    if is_distributed_cache_enabled():
        return envs.SERVER_CACHE_TTL_SECONDS
    return envs.AUTH_CACHE_TTL_SECONDS


def _is_active_user_principal(user: Optional[User]) -> bool:
    """Return True when ``user`` is a non-deleted USER-kind principal with an id."""
    return (
        user is not None
        and user.id is not None
        and user.deleted_at is None
        and user.kind == PrincipalType.USER
    )


def _raise_user_gpu_service_conflict(blockers: List[str]) -> None:
    raise ConflictException(
        message=(
            "User still owns GPU Service resources: "
            f"{', '.join(blockers)}. Remove them before deleting."
        )
    )


class UserService:

    def __init__(self, session: Optional[AsyncSession] = None):
        """Initialize with a session; ``session=None`` is only supported for
        lazy-session cached reads via ``get_by_id``."""
        self.session = session

    @locked_cached(ttl=_auth_cache_ttl)
    async def get_by_id(self, user_id: int) -> Optional[User]:
        options = [
            selectinload(User.worker).defer(Worker.status),
            selectinload(User.cluster),
        ]
        if self.session is not None:
            result = await User.one_by_id(self.session, user_id, options=options)
            if result is None:
                return None
            if result.worker is not None:
                # detach worker to avoid lazy loading
                self.session.expunge(result.worker)
            if result.cluster is not None:
                # detach cluster too — the cached User outlives this session
                # and tenant-context resolution reads cluster.id /
                # cluster.owner_principal_id on later requests; an instance
                # still tied to the closed session risks DetachedInstanceError
                # if anything expires it.
                self.session.expunge(result.cluster)
            self.session.expunge(result)
            return result
        async with async_session() as session:
            result = await User.one_by_id(session, user_id, options=options)
            if result is None:
                return None
            if result.worker is not None:
                session.expunge(result.worker)
            if result.cluster is not None:
                session.expunge(result.cluster)
            session.expunge(result)
            return result

    @locked_cached()
    async def get_by_username(self, username: str) -> Optional[User]:
        # ``username`` is the wire-level name for the storage column
        # ``name`` (k8s-style identifier). The cache key passes
        # through the legacy parameter name so OAuth2 password
        # callers don't need to know about the rename.
        #
        # Scoped to ``kind == USER``: login is USER-only, and since USER
        # now has its own name partition a same-named ORG must not be
        # returned here (it would otherwise shadow a real user login).
        # Persisted SYSTEM principals never reach this path — they
        # authenticate via API token (``get_by_id``) or in-memory.
        #
        # ``cluster`` / ``worker`` are eager-loaded for parity with
        # ``get_by_id``; for a USER row they resolve to None.
        result = await User.one_by_fields(
            self.session,
            {"name": username, "kind": PrincipalType.USER},
            options=[selectinload(User.cluster), selectinload(User.worker)],
        )
        if result is None:
            return None
        self.session.expunge(result)
        return result

    async def update(
        self,
        user: User,
        source: Union[dict, SQLModel, None] = None,
        *,
        auto_commit: bool = True,
    ):
        old_name = user.name
        result = await user.update(self.session, source, auto_commit=False)
        # Refresh denormalized ``user_name`` snapshots on usage rows so
        # dashboards reflect the new name. Bundled in the same
        # transaction as the user-row write so a rollback rolls back
        # both. See :func:`propagate_user_rename` for scope notes.
        if user.name != old_name:
            await propagate_user_rename(self.session, user.id, user.name)
        # ``auto_commit=False`` defers the commit to the caller so
        # this write can share a transaction with other writes; the
        # caller is then also responsible for invoking
        # :meth:`invalidate_cache` *after* it commits. Invalidating
        # here would evict the entry while the row write is still
        # uncommitted, letting a concurrent read refill the cache
        # from the pre-commit row and leave stale data past the commit.
        if auto_commit:
            await self.session.commit()
            await self.invalidate_cache(user, old_name=old_name)
        return result

    async def invalidate_cache(
        self, user: User, *, old_name: Optional[str] = None
    ) -> None:
        """Drop this user's read-through cache entries.

        Meant to run after a commit; :meth:`update` calls it inline
        when ``auto_commit=True``, otherwise the caller invokes it
        once its enclosing transaction has committed. Accepts the
        pre-update ``old_name`` so a rename can drop the entry keyed
        by the previous username too.
        """
        await delete_cache_by_key(self.get_by_id, user.id)
        await delete_cache_by_key(self._get_user_accessible_model_scopes, user.id)
        await delete_cache_by_key(self.get_by_username, user.name)
        if old_name and old_name != user.name:
            await delete_cache_by_key(self.get_by_username, old_name)

    async def is_only_active_admin(self, user: User) -> bool:
        """Return True when ``user`` is the sole active admin user."""
        if not (user.is_admin and user.is_active):
            return False
        admin_count = (
            await self.session.exec(
                select(func.count(Principal.id)).where(
                    Principal.kind == PrincipalType.USER,
                    Principal.deleted_at.is_(None),
                    Principal.is_admin.is_(True),
                    Principal.is_active.is_(True),
                )
            )
        ).one_or_none() or 0
        return admin_count <= 1

    async def _assert_not_only_active_admin(self, user: User) -> None:
        """Ensure deleting ``user`` does not remove the last active admin account."""
        if await self.is_only_active_admin(user):
            raise ConflictException(message="Cannot delete the only admin user")

    async def delete(self, user: User, *, check_only_admin: bool = False):
        # Capture identity fields before any commit during namespace cleanup
        # can expire the ORM instance.
        if not _is_active_user_principal(user):
            raise NotFoundException(message="User not found")
        user_id = user.id
        user_name = user.name

        if check_only_admin:
            await self._assert_not_only_active_admin(user)

        blockers = await user_gpu_service_blockers(self.session, user_id)
        if blockers:
            _raise_user_gpu_service_conflict(blockers)

        # Tear down Kubernetes namespaces before recording API key tombstones
        # or deleting the user row so a cleanup failure leaves DB state intact.
        await delete_principal_namespaces(self.session, user)

        # Re-fetch and lock the principal row inside the final delete
        # transaction to guard against resources or admin changes racing in
        # during Kubernetes network I/O.
        locked = await User.one_by_id(
            self.session, user_id, for_update=True, refresh=True
        )
        if not _is_active_user_principal(locked):
            raise NotFoundException(message="User not found")

        blockers = await user_gpu_service_blockers(self.session, locked.id)
        if blockers:
            _raise_user_gpu_service_conflict(blockers)

        if check_only_admin:
            await self._assert_not_only_active_admin(locked)

        # The keys have to be read before the delete and invalidated by hand:
        # ``Principal.api_keys`` is ``lazy="noload"``, so ``_handle_cascade_delete``
        # sees an empty list and ``ApiKey.delete`` — which would otherwise drop
        # each entry — never runs. The rows themselves do go: both principal FKs
        # on ``api_keys`` carry ``ON DELETE CASCADE`` in the schema the
        # migrations build (``c45e397531d1``, ``7c5e3f9a2d18``), whatever the
        # model's own ``user_id`` declaration says — nothing ever builds this
        # table from the model. That is exactly why the cache is what's left:
        # losing this loop leaves every key of a deleted user authenticating
        # from its cached entry for the rest of the TTL.
        #
        # The same rows are what a usage report still in flight resolves by,
        # so each gets its tombstone first, in this transaction: the delete's
        # commit takes the rows and keeps the copies. The tombstone table has
        # no foreign keys, so the cascade cannot reach them. The read covers
        # both foreign keys the cascade follows -- the key's user, and the
        # principal it acts as (an Org is a principal too).
        locked_name = locked.name
        apikeys = await APIKeyService(self.session).get_by_principal_id(locked.id)
        await DeletedApiKeyService(self.session).record(apikeys)
        result = await locked.delete(self.session)
        await delete_cache_by_key(self.get_by_id, user_id)
        await delete_cache_by_key(self._get_user_accessible_model_scopes, user_id)
        await delete_cache_by_key(self.get_by_username, locked_name)
        if user_name and user_name != locked_name:
            await delete_cache_by_key(self.get_by_username, user_name)
        for apikey in apikeys:
            await delete_cache_by_key(
                APIKeyService.get_by_access_key, apikey.access_key
            )
        return result

    async def model_allowed_for_user(
        self, model_name: str, user_id: Optional[int], api_key: Optional[ApiKey]
    ) -> bool:
        limited_model_names: Optional[Set[str]] = (
            set(api_key.allowed_model_names)
            if api_key is not None
            and api_key.allowed_model_names is not None
            and len(api_key.allowed_model_names) > 0
            else None
        )
        principal_id: Optional[int] = (
            getattr(api_key, "owner_principal_id", None)
            if api_key is not None
            else None
        )
        # The in-memory server-token principal has no id, and no model grants.
        accessible_model_names: Set[str] = (
            await self.get_user_accessible_model_names(
                user_id, principal_id=principal_id
            )
            if user_id is not None
            else set()
        )
        if model_name not in accessible_model_names:
            # A SYSTEM principal's access is not in the cached set: it follows
            # benchmark state, so it is read per request and takes effect
            # when a benchmark starts and ends.
            accessible_model_names = (
                accessible_model_names
                | await self.get_system_principal_model_names(user_id)
            )
        allowed = model_name in intersection_nullable_set(
            accessible_model_names, limited_model_names
        )
        if not allowed:
            logger.info(
                "Access denied: model_name=%r user_id=%s principal_id=%s "
                "accessible=%s limited=%s",
                model_name,
                user_id,
                principal_id,
                sorted(accessible_model_names),
                sorted(limited_model_names) if limited_model_names else None,
            )
        return allowed

    async def get_system_principal_model_names(
        self, user_id: Optional[int]
    ) -> Set[str]:
        """Model names a SYSTEM principal may call for inference.

        A worker's SYSTEM principal may call the routes driven by its own
        route-mode benchmarks while they are live. Those benchmarks send
        their load through the gateway with the worker token. Every other
        principal gets an empty set here, including a cluster's SYSTEM
        principal and a USER. Worker and cluster tokens are held by whoever
        runs the cluster, which can be a non-platform Org, so they must not
        reach other Orgs' routes.

        Only the effective name recorded on the benchmark snapshot is
        returned. It is the name the load generator sends, and a bare name
        resolves to the platform Org's route, not to the benchmarked one.

        Args:
            user_id: The caller's principal id.

        Returns:
            The model names the principal may call.
        """
        if user_id is None:
            return set()
        principal = await self.get_by_id(user_id)
        if principal is None or principal.kind != PrincipalType.SYSTEM:
            return set()
        snapshots = (
            await self.session.exec(
                select(Benchmark.snapshot)
                .join(Worker, Worker.id == Benchmark.worker_id)
                .where(
                    Worker.system_principal_id == user_id,
                    Worker.deleted_at.is_(None),
                    Benchmark.target_mode == BenchmarkTargetModeEnum.ROUTE,
                    Benchmark.state.in_(_LIVE_BENCHMARK_STATES),
                    Benchmark.deleted_at.is_(None),
                )
            )
        ).all()
        names: Set[str] = set()
        for snapshot in snapshots:
            route_name = getattr(snapshot, "route_name", None)
            if not route_name:
                continue
            names.add(route_name)
        return names

    async def _resolve_route_owner_principals(self, routes) -> Dict[int, Principal]:
        principal_ids = {
            r.owner_principal_id for r in routes if r.owner_principal_id is not None
        }
        if not principal_ids:
            return {}
        rows = (
            await self.session.exec(
                select(Principal).where(Principal.id.in_(principal_ids))
            )
        ).all()
        return {p.id: p for p in rows}

    async def _build_admin_accessible_model_scopes(self) -> _AccessibleModelScopes:
        routes = await ModelRoute.all_by_field(self.session, "deleted_at", None)
        principal_by_id = await self._resolve_route_owner_principals(routes)
        all_names: Set[str] = set()
        unscoped: Set[str] = set()
        by_principal: Dict[int, Set[str]] = {}
        route_name_by_id: Dict[int, str] = {}
        for r in routes:
            name = _route_effective_name(r, principal_by_id)
            all_names.add(name)
            if r.id is not None:
                route_name_by_id[r.id] = name
            if r.access_policy in (AccessPolicyEnum.PUBLIC, AccessPolicyEnum.AUTHED):
                unscoped.add(name)
            if r.owner_principal_id is not None:
                by_principal.setdefault(r.owner_principal_id, set()).add(name)
        if route_name_by_id:
            grant_rows = (
                await self.session.exec(
                    select(
                        ModelRoutePrincipalLink.route_id,
                        ModelRoutePrincipalLink.principal_id,
                    ).where(ModelRoutePrincipalLink.deleted_at.is_(None))
                )
            ).all()
            for route_id, granted_principal_id in grant_rows:
                name = route_name_by_id.get(route_id)
                if name is not None:
                    by_principal.setdefault(granted_principal_id, set()).add(name)
        return _AccessibleModelScopes(
            is_admin=True,
            all_names=frozenset(all_names),
            unscoped=frozenset(unscoped),
            personal=frozenset(),
            by_principal={k: frozenset(v) for k, v in by_principal.items()},
        )

    async def _build_non_admin_accessible_model_scopes(
        self, user_id: int
    ) -> _AccessibleModelScopes:
        routes = await MyModel.all_by_fields(
            self.session, {"user_id": user_id, "deleted_at": None}
        )
        principal_by_id = await self._resolve_route_owner_principals(routes)
        all_names: Set[str] = set()
        unscoped: Set[str] = set()
        personal: Set[str] = set()
        by_principal: Dict[int, Set[str]] = {}
        for r in routes:
            name = _route_effective_name(r, principal_by_id)
            all_names.add(name)
            if r.via_principal_id is None:
                unscoped.add(name)
            elif r.via_principal_kind in ("USER", "GROUP"):
                personal.add(name)
            else:
                by_principal.setdefault(r.via_principal_id, set()).add(name)
        return _AccessibleModelScopes(
            is_admin=False,
            all_names=frozenset(all_names),
            unscoped=frozenset(unscoped),
            personal=frozenset(personal),
            by_principal={k: frozenset(v) for k, v in by_principal.items()},
        )

    @locked_cached()
    async def _get_user_accessible_model_scopes(
        self, user_id: int
    ) -> _AccessibleModelScopes:
        # Each accessible route contributes only its Org-effective name
        # (`<owner-name>/<route>` for non-platform Orgs, the raw name for
        # the platform Org). That is the name `/v1/models` publishes and the
        # gateway's ingress matcher routes on. A route's raw name alone
        # addresses the platform Org's route of that name, so granting it
        # for another Org's route would authorize a different route.
        user: User = await self.get_by_id(user_id)
        if user is None or user.kind == PrincipalType.SYSTEM:
            # SYSTEM principals hold no standing model grants. Their benchmark
            # access is resolved per request by
            # `get_system_principal_model_names`.
            return _EMPTY_ACCESSIBLE_MODEL_SCOPES
        if user.is_admin:
            return await self._build_admin_accessible_model_scopes()
        return await self._build_non_admin_accessible_model_scopes(user.id)

    async def get_user_accessible_model_names(
        self, user_id: int, principal_id: Optional[int] = None
    ) -> Set[str]:
        """Return Org-effective model route names accessible to ``user_id``.

        Args:
            user_id: The caller's principal id.
            principal_id: Optional acting principal id (for example, an API
                key's ``owner_principal_id``). When set, results are restricted
                to routes visible in that principal's context, matching
                ``/v1/models`` and ``/v2/my-models``.

        Returns:
            The set of Org-effective route names the caller may access.
        """
        scopes = await self._get_user_accessible_model_scopes(user_id)
        if principal_id is None:
            return set(scopes.all_names)
        if scopes.is_admin:
            return set(
                scopes.unscoped | scopes.by_principal.get(principal_id, frozenset())
            )
        if principal_id == user_id:
            return set(scopes.unscoped | scopes.personal)
        return set(scopes.unscoped | scopes.by_principal.get(principal_id, frozenset()))


async def provision_bootstrap_admin_orgs(session: AsyncSession, user: User) -> None:
    """Add the bootstrap admin as OWNER of the platform Org.

    Caller commits.
    """
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    platform_id = await get_platform_principal_id(session)
    session.add(
        PrincipalMembership(
            parent_principal_id=platform_id,
            member_principal_id=user.id,
            role=OrgRole.OWNER,
            created_at=now,
            updated_at=now,
        )
    )


async def _insert_group_or_refetch(
    session: AsyncSession,
    name: str,
    provider: AuthProviderEnum,
    now: datetime,
) -> Optional[Principal]:
    """Insert a new GROUP-principal, or re-fetch if a concurrent
    transaction beat us to it.

    SAVEPOINT-wraps the insert so an IntegrityError from
    ``uix_principals_group_name`` (PG partial unique; MySQL falls
    back to a plain index) doesn't roll back the caller's
    transaction — we re-read the winning row instead.

    Returns ``None`` when the winning row's source disagrees with
    ``provider`` (cross-source adoption is refused). Raises only if
    IntegrityError fired but no row is visible on re-read.
    """
    grp = Principal(
        kind=PrincipalType.GROUP,
        name=name,
        source=provider,
        created_at=now,
        updated_at=now,
    )
    try:
        async with session.begin_nested():
            session.add(grp)
            await session.flush([grp])
        return grp
    except IntegrityError:
        existing = (
            await session.exec(
                select(Principal).where(
                    Principal.kind == PrincipalType.GROUP,
                    Principal.deleted_at.is_(None),
                    Principal.name == name,
                )
            )
        ).first()
        if existing is None:
            raise
        if existing.source != provider:
            logger.warning(
                "Group '%s' exists with source '%s'; refusing to adopt "
                "for provider '%s' sync.",
                name,
                existing.source,
                provider,
            )
            return None
        return existing


async def sync_user_group_memberships(
    session: AsyncSession,
    user_principal_id: int,
    provider: AuthProviderEnum,
    group_names: List[str],
) -> None:
    """Authoritatively reconcile a user's Group memberships from an IdP.

    Called from OIDC / SAML callbacks with the user's group set as the
    IdP currently sees it. Resolves each name to a Group-principal
    (creating one with ``kind=GROUP`` for names we've never seen),
    then diffs against the user's current Group memberships **scoped
    to** ``source == provider``:

    - Names present in the IdP but not on the user → insert (or revive
      a soft-deleted row) with ``source=provider``.
    - Memberships present locally with matching source but absent from
      the IdP → soft-delete.
    - Admin-curated memberships (``source=Local``) and memberships
      sourced by a *different* IdP are never touched. The same group
      can have one Local membership and one OIDC-sourced membership
      side by side for the same user; that's how the bookkeeping
      survives mixed setups.

    Group entities themselves are never deleted by this function — a
    Group may have outstanding (Org → Group) bindings the admin
    relies on; lifecycle for Group rows lives on the ``/groups`` admin
    surface. Provider must be ``OIDC`` or ``SAML``; ``Local`` would
    be a logic error and is rejected.

    Caller commits.
    """
    if provider == AuthProviderEnum.Local:
        raise InternalServerErrorException(
            message="sync_user_group_memberships is not for Local provider"
        )

    # De-dupe + drop blanks. Caller (auth ``_coerce_group_claim``)
    # already trims and drops empty entries; we defensively re-check
    # so direct callers of this service (tests, future SCIM endpoint,
    # ...) can't slip an empty / duplicate name through.
    wanted_names: List[str] = []
    seen = set()
    for name in group_names:
        if not name or name in seen:
            continue
        seen.add(name)
        wanted_names.append(name)

    # Cross-source name matches are refused, not adopted — the IdP
    # claim is skipped so the user's other groups still sync.
    desired_group_ids: Set[int] = set()
    if wanted_names:
        existing = (
            await session.exec(
                select(Principal).where(
                    Principal.kind == PrincipalType.GROUP,
                    Principal.deleted_at.is_(None),
                    Principal.name.in_(wanted_names),
                )
            )
        ).all()
        existing_by_name = {p.name: p for p in existing}

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        for name in wanted_names:
            grp = existing_by_name.get(name)
            if grp is not None and grp.source != provider:
                logger.warning(
                    "Skipping group sync for '%s': exists with source "
                    "'%s' but provider is '%s'.",
                    name,
                    grp.source,
                    provider,
                )
                continue
            if grp is None:
                grp = await _insert_group_or_refetch(session, name, provider, now)
                if grp is None:
                    continue
            desired_group_ids.add(grp.id)

    # Memberships this sync owns: this user's rows with matching
    # provider on both the membership and the parent group. The
    # group-source filter keeps legacy mis-attached rows out of the
    # diff so first sync after upgrade doesn't silently delete them.
    user_pm_stmt = (
        select(PrincipalMembership)
        .join(Principal, Principal.id == PrincipalMembership.parent_principal_id)
        .where(
            PrincipalMembership.member_principal_id == user_principal_id,
            PrincipalMembership.source == provider,
            Principal.kind == PrincipalType.GROUP,
            Principal.source == provider,
        )
    )
    owned_rows: List[PrincipalMembership] = list(
        (await session.exec(user_pm_stmt)).all()
    )
    owned_by_group: dict[int, PrincipalMembership] = {
        m.parent_principal_id: m for m in owned_rows
    }

    now = datetime.now(timezone.utc).replace(tzinfo=None)

    # Adds + revives.
    for gid in desired_group_ids:
        existing = owned_by_group.get(gid)
        if existing is None:
            session.add(
                PrincipalMembership(
                    parent_principal_id=gid,
                    member_principal_id=user_principal_id,
                    role=None,
                    source=provider,
                    created_at=now,
                    updated_at=now,
                )
            )
        elif existing.deleted_at is not None:
            existing.deleted_at = None
            existing.updated_at = now
            session.add(existing)

    # Removals: anything we own but the IdP no longer claims.
    for gid, row in owned_by_group.items():
        if gid in desired_group_ids:
            continue
        if row.deleted_at is not None:
            continue
        row.deleted_at = now
        row.updated_at = now
        session.add(row)


class APIKeyService:
    def __init__(self, session: Optional[AsyncSession] = None):
        """Initialize with a session; ``session=None`` is only supported for
        lazy-session cached reads via ``get_by_access_key``."""
        self.session = session

    @locked_cached(ttl=_auth_cache_ttl)
    async def get_by_access_key(self, access_key: str) -> Optional[ApiKey]:
        """Look up a live key by its access key, for authentication.

        ``deleted_at IS NULL`` is part of the predicate, not a caller's
        responsibility. This is the query behind ``/token-auth``'s credential
        path, which is what every request falls back to when the gateway's own
        local key table cannot answer -- and that table is built with the same
        filter (``build_local_auth_tables``). Without it here, a soft-deleted
        row keeps authenticating on the fallback path forever while the gateway
        has already stopped honouring it, so revocation never converges.

        No caller soft-deletes a key today: ``ApiKey.delete()`` hard-deletes
        unless asked otherwise, and an owner's removal never reaches the row
        through the ORM at all -- ``Principal.api_keys`` is ``lazy="noload"``,
        so the cascade reads an empty list. The filter is here because a
        revocation that depends on which delete path ran is not a revocation --
        the first ``soft=True`` caller must not silently keep the credential
        alive on the one path that still answers when the gateway cannot.
        """
        fields = {"access_key": access_key, "deleted_at": None}
        if self.session is not None:
            result = await ApiKey.one_by_fields(self.session, fields)
            if result is None:
                return None
            self.session.expunge(result)
            return result
        async with async_session() as session:
            result = await ApiKey.one_by_fields(session, fields)
            if result is None:
                return None
            session.expunge(result)
            return result

    async def get_by_user_id(self, user_id: int) -> List[ApiKey]:
        results = await ApiKey.all_by_field(self.session, "user_id", user_id)
        if results is None:
            return []
        for result in results:
            self.session.expunge(result)
        return results

    async def get_by_principal_id(self, principal_id: int) -> List[ApiKey]:
        """The keys deleting ``principal_id`` cascades away from ``api_keys``.

        Both foreign keys into ``principals`` carry ``ON DELETE CASCADE``:
        the key's user, and the principal it acts as -- an Org is a
        principal too, and its keys name it as owner. Detached like
        ``get_by_user_id``, for callers that read the rows after the cascade
        has taken them.
        """
        results = await ApiKey.all_by_fields(
            self.session,
            fields={},
            extra_conditions=[
                or_(
                    ApiKey.user_id == principal_id,
                    ApiKey.owner_principal_id == principal_id,
                )
            ],
        )
        if results is None:
            return []
        for result in results:
            self.session.expunge(result)
        return results

    async def update(self, api_key: ApiKey, source: Union[dict, SQLModel, None] = None):
        result = await api_key.update(self.session, source)
        await delete_cache_by_key(self.get_by_access_key, api_key.access_key)
        return result

    async def delete(self, api_key: ApiKey):
        result = await api_key.delete(self.session)
        await delete_cache_by_key(self.get_by_access_key, api_key.access_key)
        return result


class DeletedApiKeyService:
    """Writes and purges the tombstones of deleted API keys.

    ``record`` runs in the caller's transaction and does not commit: the
    hard delete that follows commits both, so a key is never removed without
    its identity being kept for the usage reports still in flight, nor left
    with a tombstone while it is still there.

    Every ``DELETE`` names one row a plain read has just found, by primary
    key, and the ids go in ascending order. Under InnoDB's REPEATABLE READ a
    ``DELETE`` that matches nothing takes a gap lock, and a multi-row
    ``IN (...)`` over a large share of the table is planned as a scan that
    locks every row it passes, tombstones other transactions have not
    committed yet included; the tombstone ``INSERT`` of a concurrent delete
    then waits on those locks. The UI's batch delete sends one request per
    key in parallel, so either could deadlock it, and MySQL would abort the
    request with the key still live. A plain read takes no lock, a single-id
    equality is an index lookup that locks that row alone, and one order
    keeps two deletes of overlapping rows from waiting on each other.
    """

    def __init__(self, session: AsyncSession):
        self.session = session

    async def record(self, api_keys: Iterable[ApiKey]) -> int:
        """Copy each key's identity into ``deleted_api_keys``; return the count.

        A tombstone already under the same id is replaced. Ids are the keys'
        own, and a database that reuses one (SQLite without AUTOINCREMENT,
        MySQL before 8.0 after a restart) means the newer key is the one
        in-flight reports name. Every write also purges the tombstones past
        ``DELETED_API_KEY_RETENTION``.
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        api_keys = list(api_keys)
        await self._drop_tombstones_under([api_key.id for api_key in api_keys])
        for api_key in api_keys:
            self.session.add(
                DeletedApiKey(
                    id=api_key.id,
                    access_key=api_key.access_key,
                    name=api_key.name,
                    is_custom=api_key.is_custom,
                    user_id=api_key.user_id,
                    owner_principal_id=api_key.owner_principal_id,
                    deleted_at=now,
                )
            )
        await self.purge(now)
        return len(api_keys)

    async def _drop_tombstones_under(self, ids: List[int]) -> int:
        """Delete the tombstones under ``ids`` that exist; none when none do."""
        if not ids:
            return 0
        existing = (
            await self.session.exec(
                select(DeletedApiKey.id).where(DeletedApiKey.id.in_(ids))
            )
        ).all()
        return await self._delete(existing)

    async def purge(self, now: Optional[datetime] = None) -> int:
        """Delete the tombstones past their retention; return how many went."""
        if now is None:
            now = datetime.now(timezone.utc).replace(tzinfo=None)
        expired = (
            await self.session.exec(
                select(DeletedApiKey.id).where(
                    DeletedApiKey.deleted_at < now - DELETED_API_KEY_RETENTION
                )
            )
        ).all()
        return await self._delete(expired)

    async def _delete(self, ids: List[int]) -> int:
        """``DELETE`` one id per statement, in ascending order; nothing when empty."""
        deleted = 0
        for id in sorted(ids):
            result = await self.session.exec(
                delete(DeletedApiKey).where(DeletedApiKey.id == id)
            )
            deleted += int(result.rowcount or 0)
        return deleted


class ClusterService:
    def __init__(self, session: Optional[AsyncSession] = None):
        self.session = session

    @locked_cached(ttl=60)
    async def get_by_id(self, cluster_id: int) -> Optional[Cluster]:
        if self.session is not None:
            result = await Cluster.one_by_id(self.session, cluster_id)
            if result is None:
                return None
            self.session.expunge(result)
            return result
        async with async_session() as session:
            result = await Cluster.one_by_id(session, cluster_id)
            if result is None:
                return None
            session.expunge(result)
            return result


def _invalidate_cluster_cache_on_commit(event: Event) -> None:
    if event.id is not None:
        invalidate_cache_by_key_sync(
            ClusterService.get_by_id, event.id, sync_coordinator=True
        )


register_post_commit_hook("cluster", _invalidate_cluster_cache_on_commit)


class PrincipalService:
    """Cached principal (user / org / group) lookups by id.

    Mirrors ``ClusterService`` — an in-memory, TTL'd, coordinator-invalidated
    cache shared across sessions (the result is expunged so it's detached and
    safe to hold). Intended for hot paths that only need a principal's ``name``,
    e.g. the resource-event logger resolving owner / consumer / creator names on
    every event. Rename staleness is bounded by the cache TTL, which is fine for
    display / audit names.
    """

    def __init__(self, session: AsyncSession):
        self.session = session

    @locked_cached()
    async def get_by_id(self, principal_id: int) -> Optional[Principal]:
        result = await Principal.one_by_id(self.session, principal_id)
        if result is None:
            return None
        self.session.expunge(result)
        return result


def _gpu_configs_history_changed(worker: Worker, state_dict: dict) -> bool:
    if "gpu_device_configs" not in state_dict:
        return False
    attr_history = get_history(worker, "gpu_device_configs")
    return bool(attr_history.deleted) or any(
        val is not None for val in attr_history.added
    )


def _worker_old_cluster_name_key(
    worker: Worker, committed: dict
) -> Tuple[Optional[int], str]:
    old_cluster_id = worker.cluster_id
    if "cluster_id" in committed:
        hist = get_history(worker, "cluster_id")
        if hist.deleted:
            old_cluster_id = hist.deleted[0]
    old_name = worker.name
    if "name" in committed:
        hist = get_history(worker, "name")
        if hist.deleted:
            old_name = hist.deleted[0]
    return (old_cluster_id, old_name)


class WorkerService:
    def __init__(self, session: Optional[AsyncSession] = None):
        """Initialize with a session; ``session=None`` is only supported for
        lazy-session cached reads via ``get_by_id``."""
        self.session = session

    async def get_workers_for_update(
        self,
        worker_ids: List[int],
        extra_conditions: Optional[List] = None,
    ) -> List[Worker]:
        """Read live workers under row locks for a label read-modify-write.

        Args:
            worker_ids: Workers to lock.
            extra_conditions: Caller-provided tenant or cluster scope.

        Returns:
            Matching workers in ID order, refreshed from the database.
        """
        statement = (
            select(Worker)
            .where(
                Worker.id.in_(worker_ids),
                Worker.deleted_at.is_(None),
                *(extra_conditions or []),
            )
            .order_by(Worker.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        result = await self.session.exec(statement)
        return list(result.all())

    # Short TTL bounds cross-instance staleness for high-frequency worker status
    # and syncer batch writes that skip coordinator broadcast.
    @locked_cached(ttl=15)
    async def get_by_id(self, worker_id: int) -> Optional[Worker]:
        if self.session is not None:
            result = await Worker.one_by_id(self.session, worker_id)
            if result is None:
                return None
            self.session.expunge(result)
            return result
        async with async_session() as session:
            result = await Worker.one_by_id(session, worker_id)
            if result is None:
                return None
            session.expunge(result)
            return result

    @locked_cached()
    async def get_by_cluster_id_name(
        self, cluster_id: int, name: str
    ) -> Optional[Worker]:
        result = await Worker.one_by_fields(
            self.session, fields={"cluster_id": cluster_id, "name": name}
        )
        if result is None:
            return None
        self.session.expunge(result)
        return result

    @locked_cached()
    async def get_by_name(self, name: str) -> Optional[Worker]:
        result = await Worker.one_by_field(self.session, "name", name)
        if result is None:
            return None
        self.session.expunge(result)
        return result

    async def update(
        self, worker: Worker, source: Union[dict, SQLModel, None] = None, **kwargs
    ):
        state = inspect(worker)
        gpu_configs_changed = (
            (isinstance(source, dict) and "gpu_device_configs" in source)
            or (
                source is not None
                and not isinstance(source, dict)
                and hasattr(source, "gpu_device_configs")
            )
            or _gpu_configs_history_changed(worker, state.dict)
        )
        old_key = _worker_old_cluster_name_key(worker, state.committed_state)
        result = await worker.update(self.session, source, **kwargs)
        await delete_cache_by_key(self.get_by_id, worker.id, sync_coordinator=True)
        await delete_cache_by_key(self.get_by_name, worker.name, sync_coordinator=False)
        for cluster_id, name in {old_key, (worker.cluster_id, worker.name)}:
            await delete_cache_by_key(
                self.get_by_cluster_id_name, cluster_id, name, sync_coordinator=False
            )
        if gpu_configs_changed:
            await invalidate_worker_gpu_configs([worker.id])
        return result

    async def batch_update(
        self,
        workers: List[Worker],
        source: Union[dict, SQLModel, None] = None,
        *,
        sync_coordinator: bool = True,
        publish_event_ids: Optional[Set[int]] = None,
        evict_by_id_cache: bool = True,
        **kwargs,
    ) -> int:
        if not workers:
            return 0

        old_keys = []
        gpu_configs_changed_ids = []
        for worker in workers:
            state = inspect(worker)
            if _gpu_configs_history_changed(worker, state.dict):
                gpu_configs_changed_ids.append(worker.id)
            old_keys.append(_worker_old_cluster_name_key(worker, state.committed_state))
        if publish_event_ids is None:
            updated = await Worker.batch_update(self.session, workers)
        else:
            updated = await Worker.batch_update(
                self.session, workers, publish_event_ids=publish_event_ids
            )

        for w, old_key in zip(workers, old_keys):
            if evict_by_id_cache:
                await delete_cache_by_key(
                    self.get_by_id, w.id, sync_coordinator=sync_coordinator
                )
            await delete_cache_by_key(self.get_by_name, w.name, sync_coordinator=False)

            for cluster_id, name in {old_key, (w.cluster_id, w.name)}:
                await delete_cache_by_key(
                    self.get_by_cluster_id_name,
                    cluster_id,
                    name,
                    sync_coordinator=False,
                )

        if gpu_configs_changed_ids:
            await invalidate_worker_gpu_configs(gpu_configs_changed_ids)

        return updated

    @staticmethod
    def assert_model_cohort_stopped(
        worker: Worker, instances: List[ModelInstance]
    ) -> None:
        """Preserve a cohort member's credentials until its own stop is proven."""
        groups = {}
        for instance in instances:
            groups.setdefault(instance.model_id, []).append(instance)
        for members in groups.values():
            if worker.id not in assigned_managed_workload_worker_ids(members):
                continue
            if any(
                get_model_instance_worker_match(instance, worker_id=worker.id).matched
                and (
                    not has_model_instance_stop_barrier(instance)
                    or not model_instance_workloads_stopped(instance)
                )
                for instance in members
            ):
                raise ConflictException(
                    message="Stop all assigned managed model tasks before deleting or rebinding this worker."
                )

    async def delete(self, worker: Worker, **kwargs):
        # Admission and rank reports lock Worker before Instance. Preserve that
        # order while keeping its credentials until physical stopping is proven.
        worker = await Worker.one_by_id(
            self.session,
            worker.id,
            for_update=True,
            options=[selectinload(Worker.system_principal)],
            refresh=True,
        )
        if worker is None:
            return
        instances = await ModelInstance.all_by_field(
            self.session, "cluster_id", worker.cluster_id, for_update=True, refresh=True
        )
        self.assert_model_cohort_stopped(worker, instances)
        worker_id = worker.id
        worker_name = worker.name
        worker_cluster_id = worker.cluster_id
        if kwargs.get("soft"):
            worker.state = WorkerStateEnum.DELETING
        result = await worker.delete(self.session, **kwargs)
        await delete_cache_by_key(self.get_by_id, worker_id, sync_coordinator=True)
        await delete_cache_by_key(self.get_by_name, worker_name, sync_coordinator=False)
        await delete_cache_by_key(
            self.get_by_cluster_id_name,
            worker_cluster_id,
            worker_name,
            sync_coordinator=False,
        )
        await invalidate_worker_gpu_configs([worker_id])
        return result


_worker_commit_gen: LRUCache[int, int] = LRUCache(
    maxsize=envs.SERVER_CACHE_LOCKS_MAX_SIZE
)


def get_worker_commit_gen(worker_id: int) -> int:
    """Return the monotonic count of local ORM commits observed for ``worker_id``."""
    return _worker_commit_gen.get(worker_id, 0)


def _invalidate_user_cache_on_commit(event: Event) -> None:
    if event.id is not None:
        invalidate_cache_by_key_sync(
            UserService.get_by_id, event.id, sync_coordinator=False
        )
    data = getattr(event, "data", None)
    username = getattr(data, "username", None) or getattr(data, "name", None)
    if username:
        invalidate_cache_by_key_sync(
            UserService.get_by_username, username, sync_coordinator=False
        )
    changed = getattr(event, "changed_fields", None)
    if isinstance(changed, dict):
        for field in ("username", "name"):
            raw = changed.get(field)
            if isinstance(raw, tuple) and len(raw) == 2:
                old_name = changed_scalar(raw[0])
                if old_name and old_name != username:
                    invalidate_cache_by_key_sync(
                        UserService.get_by_username,
                        old_name,
                        sync_coordinator=False,
                    )


def _invalidate_api_key_cache_on_commit(event: Event) -> None:
    data = getattr(event, "data", None)
    access_key = getattr(data, "access_key", None)
    if access_key:
        invalidate_cache_by_key_sync(
            APIKeyService.get_by_access_key, access_key, sync_coordinator=False
        )


register_post_commit_hook("principal", _invalidate_user_cache_on_commit)
register_post_commit_hook("apikey", _invalidate_api_key_cache_on_commit)


def _invalidate_worker_cache_on_commit(event: Event) -> None:
    if event.id is None:
        return
    from gpustack.server.cluster_load import invalidate_worker_status_snapshot

    _worker_commit_gen[event.id] = _worker_commit_gen.get(event.id, 0) + 1
    invalidate_cache_by_key_sync(
        WorkerService.get_by_id, event.id, sync_coordinator=False
    )
    invalidate_worker_status_snapshot(event.id)
    data = getattr(event, "data", None)
    changed = getattr(event, "changed_fields", None)
    principal_id = getattr(data, "system_principal_id", None)
    should_evict_principal = event.type in (EventType.CREATED, EventType.DELETED) or (
        isinstance(changed, dict)
        and ("deleted_at" in changed or "system_principal_id" in changed)
    )
    if should_evict_principal:
        if principal_id is not None:
            invalidate_cache_by_key_sync(
                UserService.get_by_id, principal_id, sync_coordinator=False
            )
        if isinstance(changed, dict):
            raw = changed.get("system_principal_id")
            if isinstance(raw, tuple) and len(raw) == 2:
                old_pid = changed_scalar(raw[0])
                if old_pid is not None and old_pid != principal_id:
                    invalidate_cache_by_key_sync(
                        UserService.get_by_id, old_pid, sync_coordinator=False
                    )


register_post_commit_hook("worker", _invalidate_worker_cache_on_commit)
event_bus.add_remote_event_listener("worker", _invalidate_worker_cache_on_commit)


async def collect_route_cache_names(
    session: AsyncSession, route_id: int, route_name: str
) -> Set[str]:
    """Names to invalidate when a route's resolution may change.

    Caches are keyed by the request string. The resolver accepts an explicit
    Org prefix even for a platform route advertised under its raw name.
    """
    names = {route_name}
    route = await ModelRoute.one_by_id(session, route_id)
    if route:
        owner = await Principal.one_by_id(session, route.owner_principal_id)
        if owner and owner.name:
            names.add(f"{owner.name}/{route_name}")
    return names


class ModelRouteService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def _route_by_request_name(self, name: str) -> Optional[ModelRoute]:
        """Resolve a request model name to the route it addresses.

        Names follow ``effective_route_name``, the scheme the gateway's
        ingress matcher dispatches on, and resolve exactly as
        ``resolve_route_targets`` does: ``<owner-name>/<route>`` whose prefix
        is a live Org addresses that Org's route only. Any other name,
        including one whose prefix is not a live Org, is a literal name in
        the platform Org, which is how a platform route whose own name
        contains ``/`` (a migrated model name such as ``vendor/model``)
        resolves. A same-named route of any other Org never answers for the
        name.
        """
        owner_name, _, route_name = name.partition("/")
        if route_name:
            # Route owners are always ORG principals — USER / SYSTEM / GROUP
            # never own routes. Scope the lookup accordingly so a same-named
            # non-ORG principal can't be mis-resolved as the prefix owner.
            owner = (
                await self.session.exec(
                    select(Principal).where(
                        Principal.name == owner_name,
                        Principal.kind == PrincipalType.ORG,
                        Principal.deleted_at.is_(None),
                    )
                )
            ).first()
            if owner is not None:
                return await ModelRoute.one_by_fields(
                    self.session,
                    {"name": route_name, "owner_principal_id": owner.id},
                )
        return await ModelRoute.one_by_fields(
            self.session,
            {"name": name, "owner_principal_id": platform_principal_id()},
        )

    @locked_cached()
    async def get_live_target_model_ids(self, route_id: int) -> List[Optional[int]]:
        """Return the distinct model ids of a route's live targets.

        Provider targets contribute None. A list is returned so that empty and
        mixed results are cached as well (locked_cached skips None).
        """
        route_targets = await ModelRouteTarget.all_by_fields(
            self.session,
            fields={"route_id": route_id, "deleted_at": None},
        )
        return list(dict.fromkeys(target.model_id for target in route_targets))

    @locked_cached()
    async def get_model_auth_info_by_name(
        self, name: str
    ) -> Optional[Tuple[AccessPolicyEnum, str]]:
        # The policy must come from the route the gateway routes this name
        # to, so resolve it by the same owner-scoped scheme.
        route = await self._route_by_request_name(name)
        if route is None:
            return None
        route_targets = await ModelRouteTarget.all_by_fields(
            self.session,
            fields={"route_id": route.id},
        )
        if len(route_targets) == 0:
            return None
        models = await Model.all_by_fields(
            session=self.session,
            fields={},
            extra_conditions=[
                Model.id.in_(
                    [e.model_id for e in route_targets if e.model_id is not None]
                )
            ],
        )
        # set a default static token to avoid empty token response for public maas model route
        registration_token = "static_token_not_found"
        for model in models:
            cluster = await Cluster.one_by_id(self.session, model.cluster_id)
            if cluster.registration_token is not None:
                registration_token = cluster.registration_token
                break

        return route.access_policy, registration_token

    @locked_cached()
    async def get_model_auth_info_by_id(
        self, route_id: int
    ) -> Optional[Tuple[AccessPolicyEnum, str]]:
        """Resolve ``(access_policy, effective_name)`` for a model route by id.

        Applies the same target-presence gate as
        :meth:`get_model_auth_info_by_name` while resolving the route's
        effective model name directly from the record and its owning Org.
        """
        route = await ModelRoute.one_by_id(self.session, route_id)
        if route is None or route.deleted_at is not None:
            return None
        route_targets = await ModelRouteTarget.all_by_fields(
            self.session,
            fields={"route_id": route.id},
        )
        if len(route_targets) == 0:
            return None
        is_platform = (
            route.owner_principal_id is None
            or route.owner_principal_id == platform_principal_id()
        )
        owner = None
        if not is_platform:
            owner = await Principal.one_by_id(self.session, route.owner_principal_id)
            if owner is None or owner.deleted_at is not None:
                return None
        model_name = effective_route_name(
            route.name,
            getattr(owner, "name", None),
            is_platform,
        )
        return route.access_policy, model_name

    @locked_cached()
    async def resolve_route_targets(self, name: str) -> List[RouteTargetResolution]:
        """Resolve a request model name to routing decisions, honoring an
        optional `<owner-name>/<route>` principal prefix.
        """
        owner_principal_id: Optional[int] = None
        raw_name = name
        if "/" in name:
            owner_name, _, rest = name.partition("/")
            if rest:
                # Route owners are always ORG principals — USER /
                # SYSTEM / GROUP never own routes. Scope the lookup
                # accordingly so a same-named non-ORG principal (e.g.
                # a GROUP under the partitioned name model) can't be
                # mis-resolved as the URL prefix owner.
                owner = (
                    await self.session.exec(
                        select(Principal).where(
                            Principal.name == owner_name,
                            Principal.kind == PrincipalType.ORG,
                            Principal.deleted_at.is_(None),
                        )
                    )
                ).first()
                if owner is not None:
                    owner_principal_id = owner.id
                    raw_name = rest
                # If the principal name didn't match, fall through and
                # try the literal name (handles edge cases like a route
                # called "literal/with/slashes" before the prefix
                # convention existed).
        # A raw (unprefixed) name is the platform Org's namespace by the
        # effective-route-name scheme; non-platform Orgs are addressed only
        # via their `<owner-name>/<route>` prefix. Scope an unprefixed lookup
        # to platform-owned routes so a raw name resolves within the platform
        # Org rather than a same-named route in another Org.
        if owner_principal_id is None:
            owner_principal_id = platform_principal_id()
        target_fields = {
            "route_name": raw_name,
            "state": TargetStateEnum.ACTIVE,
            "deleted_at": None,
        }
        targets = await ModelRouteTarget.all_by_fields(
            self.session,
            fields=target_fields,
        )
        # Narrow to the resolved owner's route (the parsed prefix owner, or
        # the platform Org for a raw name) by joining through the parent
        # ModelRoute's ``owner_principal_id``.
        if owner_principal_id is not None and len(targets) > 0:
            route_ids = {t.route_id for t in targets if t.route_id is not None}
            owner_routes = await ModelRoute.all_by_fields(
                self.session,
                fields={
                    "owner_principal_id": owner_principal_id,
                    "deleted_at": None,
                },
            )
            allowed_route_ids = {r.id for r in owner_routes if r.id in route_ids}
            targets = [t for t in targets if t.route_id in allowed_route_ids]
        return [
            RouteTargetResolution(
                model_id=target.model_id,
                overridden_model_name=target.overridden_model_name,
                weight=target.weight,
            )
            for target in targets
            if target.model_id is not None
        ]

    @locked_cached()
    async def get_by_name(self, name: str) -> Optional[ModelRoute]:
        """Resolve a request model name to its ``ModelRoute`` row.

        Uses the same owner-scoped resolution as
        :meth:`get_model_auth_info_by_name` and ``resolve_route_targets``,
        so attribution resolves to the route the request was routed to.
        """
        return await self._route_by_request_name(name)

    async def update(
        self,
        model_route: ModelRoute,
        source: Union[dict, SQLModel, None] = None,
        auto_commit: bool = True,
    ):
        # Read the old name without a query: a query here could autoflush a
        # route the caller already changed and drop its change history.
        old_name = model_route.name
        result = await model_route.update(self.session, source, auto_commit=auto_commit)
        await self.evict_route_caches(model_route, old_name)
        return result

    async def evict_route_caches(
        self, model_route: ModelRoute, *old_names: str, defer: bool = False
    ) -> None:
        """Evict raw and Org-prefixed lookups under current and former names.

        Inside a larger write, defer eviction until the outer transaction
        ends. Releasing a savepoint still leaves concurrent readers able to
        repopulate the caches with the old committed state.
        """
        names = await collect_route_cache_names(
            self.session, model_route.id, model_route.name
        )
        for old_name in old_names:
            if old_name and old_name != model_route.name:
                names |= await collect_route_cache_names(
                    self.session, model_route.id, old_name
                )
        await self._evict_route_lookups(model_route.id, names, defer=defer)

    async def _evict_route_lookups(
        self, route_id: int, names: Set[str], *, defer: bool
    ) -> None:
        lookups = [
            (method, name)
            for name in names
            for method in (
                ModelRouteService.get_model_auth_info_by_name,
                ModelRouteService.resolve_route_targets,
                ModelRouteService.get_by_name,
            )
        ]
        lookups.append((ModelRouteService.get_live_target_model_ids, route_id))
        lookups.append((ModelRouteService.get_model_auth_info_by_id, route_id))
        if defer:
            self._defer_route_evictions(lookups)
            return
        for method, key in lookups:
            await delete_cache_by_key(method, key)

    def _defer_route_evictions(self, lookups) -> None:
        pending = self.session.info.get("pending_route_evictions")
        if pending is None:
            pending = self.session.info["pending_route_evictions"] = set()

            @sa_event.listens_for(self.session.sync_session, "after_transaction_end")
            def invalidate(_session, transaction):
                if transaction.parent is not None:
                    return
                for method, key in pending:
                    invalidate_cache_by_key_sync(method, key)
                pending.clear()

        pending.update(lookups)

    async def delete(self, model_route: ModelRoute, auto_commit: bool = True):
        # Owner principal must be resolved before the cascade removes the route.
        names = await collect_route_cache_names(
            self.session, model_route.id, model_route.name
        )
        result = await model_route.delete(self.session, auto_commit=auto_commit)
        await self._evict_route_lookups(model_route.id, names, defer=not auto_commit)
        return result


class ModelService:
    def __init__(self, session: AsyncSession):
        self.session = session

    @locked_cached()
    async def get_by_id(self, model_id: int) -> Optional[Model]:
        result = await Model.one_by_id(self.session, model_id)
        if result is None:
            return None
        self.session.expunge(result)
        return result

    @locked_cached()
    async def get_by_name(self, name: str) -> Optional[Model]:
        result = await Model.one_by_field(self.session, "name", name)
        if result is None:
            return None
        self.session.expunge(result)
        return result

    async def update(
        self,
        model: Model,
        source: Union[dict, SQLModel, None] = None,
        *,
        auto_commit: bool = True,
    ):
        if isinstance(source, SQLModel):
            source = {key: getattr(source, key) for key in source.model_fields_set}
        if model.replicas == 0 and source and (source.get('replicas') or 0) > 0:
            instances = await ModelInstance.all_by_field(
                self.session, 'model_id', model.id
            )
            if any(
                has_model_instance_stop_barrier(instance)
                and instance.draining_since is not None
                for instance in instances
            ):
                # Physical teardown cannot be cancelled. Keep the whole old
                # group behind the restart barrier before forming replacements.
                source = {
                    **source,
                    'restarting_since': model.restarting_since
                    or datetime.now(timezone.utc),
                }
        result = await model.update(self.session, source, auto_commit=auto_commit)
        await delete_cache_by_key(self.get_by_id, model.id)
        await delete_cache_by_key(self.get_by_name, model.name)
        return result

    async def stop_instances(
        self,
        model: Model,
        instances: List[ModelInstance],
        source: Optional[dict] = None,
    ) -> None:
        """Commit model operation intent and all child stop requests together.

        Args:
            model: Parent model locked by the caller when changing its intent.
            instances: Old instances whose tasks must stop before deletion.
            source: Optional parent fields to commit with the child requests.
        """
        service = ModelInstanceService(self.session)
        try:
            locked = []
            for instance in sorted(instances, key=lambda item: item.id):
                current = await ModelInstance.one_by_id(
                    self.session, instance.id, for_update=True, refresh=True
                )
                if current is not None and current.model_id == model.id:
                    locked.append(current)
            await service.request_stop(locked, auto_commit=False)
            if source:
                await model.update(self.session, source, auto_commit=False)
            await self.session.commit()
        except Exception:
            await self.session.rollback()
            raise
        await service.invalidate_instances(locked)
        if source:
            await Model._invalidate_cached_all()
            await delete_cache_by_key(self.get_by_id, model.id)
            await delete_cache_by_key(self.get_by_name, model.name)

    async def delete(self, model: Model) -> bool:
        """Return False while workload stop confirmation prevents record deletion."""
        model = await Model.one_by_id(
            self.session, model.id, for_update=True, refresh=True
        )
        if model is None:
            return True
        instances = await ModelInstance.all_by_field(
            self.session, "model_id", model.id, for_update=True, refresh=True
        )
        managed = (
            [
                instance
                for instance in instances
                if has_model_instance_stop_barrier(instance)
            ]
            if any(
                requires_model_instance_stop_barrier(instance) for instance in instances
            )
            else []
        )
        pending = await ModelInstanceService(self.session).pending_stop_instances(
            managed, retire_unreachable=True
        )
        if managed and (
            model.deleted_at is None or pending or len(managed) != len(instances)
        ):
            if (
                model.deleted_at is None
                or model.replicas != 0
                or any(instance.draining_since is None for instance in instances)
                or any(
                    get_model_instance_workloads(instance) is not None
                    and not instance.distributed_servers.stop_requested
                    for instance in managed
                )
                or len(managed) != len(instances)
            ):
                await self.stop_instances(
                    model,
                    instances,
                    {
                        "deleted_at": model.deleted_at or datetime.now(timezone.utc),
                        "replicas": 0,
                    },
                )
            return False
        # ORM cascade bypasses child service caches; collect ids and route
        # names (raw + owner-name-prefixed effective) BEFORE deleting so
        # we can invalidate them explicitly below.
        instance_ids = list(
            (
                await self.session.exec(
                    select(ModelInstance.id).where(ModelInstance.model_id == model.id)
                )
            ).all()
        )
        route_names: Set[str] = set()
        route_ids: Set[int] = set()
        stmt = (
            select(
                ModelRouteTarget.route_name,
                ModelRouteTarget.route_id,
                Principal.name,
                Principal.id,
            )
            .join(ModelRoute, ModelRoute.id == ModelRouteTarget.route_id)
            .join(Principal, Principal.id == ModelRoute.owner_principal_id)
            .where(ModelRouteTarget.model_id == model.id)
        )
        for r_name, route_id, owner_name, p_id in (await self.session.exec(stmt)).all():
            if route_id is not None:
                route_ids.add(route_id)
            if not r_name:
                continue
            route_names.add(r_name)
            route_names.add(
                effective_route_name(
                    r_name, owner_name, p_id == platform_principal_id()
                )
            )

        route_service = ModelRouteService(self.session)
        # A route this model created (enable_model_route, plus the LoRA child
        # routes) must not outlive the model: while one exists, the
        # unique-name lookup in create_model resolves it and rejects a new
        # model of that name. Delete it in the same transaction as the model,
        # unless targets other than this model's still point at it — a shared
        # route stays, and ModelRouteTargetController owns it from there.
        created_routes = await ModelRoute.all_by_fields(
            self.session,
            fields={"created_model_id": model.id, "deleted_at": None},
        )
        for route in created_routes or []:
            other_targets = (
                await self.session.exec(
                    select(func.count())
                    .select_from(ModelRouteTarget)
                    .where(
                        ModelRouteTarget.route_id == route.id,
                        ModelRouteTarget.deleted_at.is_(None),
                        or_(
                            ModelRouteTarget.model_id.is_(None),
                            ModelRouteTarget.model_id != model.id,
                        ),
                    )
                )
            ).one()
            if other_targets == 0:
                await route_service.delete(route, auto_commit=False)

        for instance in instances:
            await instance.delete(self.session, auto_commit=False)
        await model.delete(self.session)
        await delete_cache_by_key(self.get_by_id, model.id)
        await delete_cache_by_key(self.get_by_name, model.name)

        instance_service = ModelInstanceService(self.session)
        await delete_cache_by_key(instance_service.get_running_instances, model.id)
        for instance_id in instance_ids:
            await delete_cache_by_key(instance_service.get_by_id, instance_id)
        await invalidate_workers_allocated(instances)

        for route_name in route_names:
            await delete_cache_by_key(route_service.resolve_route_targets, route_name)
            await delete_cache_by_key(
                route_service.get_model_auth_info_by_name, route_name
            )
        for route_id in route_ids:
            await delete_cache_by_key(route_service.get_live_target_model_ids, route_id)
            await delete_cache_by_key(route_service.get_model_auth_info_by_id, route_id)

        return True


class CacheServiceService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def delete(self, cache_service: CacheService) -> None:
        # The parent commits all instance deletions in one transaction.
        await cache_service.delete(self.session)
        await invalidate_cache_workers_ram()


class CacheServiceInstanceService:
    """Mutate cache instances and invalidate reservations after commit."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(
        self, instance: Union[CacheServiceInstance, CacheServiceInstanceCreate]
    ) -> CacheServiceInstance:
        result = await CacheServiceInstance.create(self.session, instance)
        await invalidate_cache_workers_ram()
        return result

    async def update(
        self,
        instance: CacheServiceInstance,
        source: Union[dict, SQLModel, None] = None,
    ) -> None:
        reservations = cache_ram_by_worker([instance])
        await instance.update(self.session, source)
        # With no patch, the caller may have mutated the instance before entry.
        if source is None or reservations != cache_ram_by_worker([instance]):
            await invalidate_cache_workers_ram()

    async def delete(self, instance: CacheServiceInstance) -> None:
        await instance.delete(self.session)
        await invalidate_cache_workers_ram()


def format_workload_failure(
    workload: ModelInstanceWorkload,
    worker_name: Optional[str] = None,
) -> str:
    """Describe a failed workload and name the node to inspect.

    ``worker_name`` is optional: resolving it needs a lookup, and a message
    without it must stay readable rather than render an empty placeholder. A
    blank or whitespace-only name is treated as absent.
    """
    label = f'"{workload.name}"'
    if workload.component is not None:
        label = f"{label} ({workload.component.kind})"

    where = f"Worker {workload.worker_id}"
    if worker_name and worker_name.strip():
        where = f"{where} ({worker_name})"

    ranks = ", ".join(
        f"dp_rank={placement.dp_rank}/node_rank={placement.node_rank}"
        for placement in workload.dp_rank_placements
    )
    detail = f" ({ranks})" if ranks else ""

    return (
        f"Workload {label} on {where} has {workload.state.value}{detail}. "
        "Check the workload logs on that worker."
    )


class ModelInstanceService:
    def __init__(self, session: AsyncSession):
        self.session = session

    @locked_cached()
    async def get_by_id(self, id: int) -> Optional[ModelInstance]:
        result = await ModelInstance.one_by_id(self.session, id)
        if result is None:
            return None
        self.session.expunge(result)
        return result

    @locked_cached()
    async def get_running_instances(self, model_id: int) -> List[ModelInstance]:
        results = await ModelInstance.all_by_fields(
            self.session,
            fields={
                "model_id": model_id,
                "state": ModelInstanceStateEnum.RUNNING,
                "draining_since": None,
            },
        )
        if results is None:
            return []

        for result in results:
            self.session.expunge(result)
        return results

    async def create(self, model_instance):
        await self._prepare_recovery_policy(model_instance, None)
        # Denormalize the shared-cache connection info onto the instance so
        # the worker can inject engine config without a server round-trip.
        model = await Model.one_by_id(self.session, model_instance.model_id)
        if model is not None:
            # The degrading variant: replica creation must not fail on a
            # resolution error — the instance starts without the shared
            # cache instead (same contract as the scheduler's re-resolve).
            model_instance.cache_config = await resolve_instance_cache_config_safe(
                self.session, model, role=model_instance.role
            )
        result = await ModelInstance.create(self.session, model_instance)
        await delete_cache_by_key(self.get_running_instances, model_instance.model_id)
        await invalidate_workers_allocated([model_instance])
        return result

    async def batch_create(self, model_instances: List[ModelInstance]):
        """Create every instance in ONE transaction.

        The mirror of ``batch_delete``, and it exists for the same reason that
        one does: a PD group's members have to appear together. Kueue's
        pod-group admission counts the members it can see against the declared
        total, so a group whose rows land one commit at a time is repeatedly
        seen as incomplete. The group's feasibility verdict also has to be
        settled before any member row exists, which a per-row loop cannot
        express.

        Cache resolution is per instance and per the same degrading contract
        as ``create``: a group must not fail to form because a shared cache
        could not be resolved.
        """
        if not model_instances:
            return []

        model_ids = {mi.model_id for mi in model_instances}
        models = {}
        for model_id in model_ids:
            models[model_id] = await Model.one_by_id(self.session, model_id)

        try:
            created = []
            for model_instance in model_instances:
                await self._prepare_recovery_policy(model_instance, None)
                model = models.get(model_instance.model_id)
                if model is not None:
                    model_instance.cache_config = (
                        await resolve_instance_cache_config_safe(
                            self.session, model, role=model_instance.role
                        )
                    )
                result = await ModelInstance.create(
                    self.session, model_instance, auto_commit=False
                )
                created.append(result)
            await self.session.commit()
        except Exception as e:
            await self.session.rollback()
            names = [mi.name for mi in model_instances]
            raise InternalServerErrorException(
                message=f"Failed to create model instances {names}: {e}"
            )

        # Past the commit, so past the point where anything can be undone. The
        # cache work below used to sit inside the block above, where a failure
        # in it rolled back a transaction that had already landed -- a no-op --
        # and then told the caller the members had not been created. For a
        # group that is the worst answer available: the rows exist, and a
        # caller acting on "not created" creates them again.
        #
        # create(auto_commit=False) returns before invalidating cached_all, so
        # the batch has to do it or subscribe()'s replay snapshot will not
        # carry the new rows. A failure there is reported rather than raised:
        # a stale cache is a pass of lag that the next invalidation clears,
        # and losing a created group to it is not a trade worth making.
        try:
            await ModelInstance._invalidate_cached_all()
            for model_id in model_ids:
                await delete_cache_by_key(self.get_running_instances, model_id)
            await invalidate_workers_allocated(model_instances)
        except Exception as e:
            logger.warning(
                "Model instances %s were created, but a cache could not be "
                "invalidated: %s. Readers may lag by a pass.",
                [mi.name for mi in model_instances],
                e,
            )

        return created

    async def update(
        self, model_instance: ModelInstance, source: Union[dict, SQLModel, None] = None
    ):
        source = await self._prepare_recovery_policy(model_instance, source)
        result = await model_instance.update(self.session, source)
        await delete_cache_by_key(self.get_running_instances, model_instance.model_id)
        await delete_cache_by_key(self.get_by_id, model_instance.id)
        await invalidate_workers_allocated([model_instance])
        return result

    async def ensure_recovery_policy(self, instance: ModelInstance) -> None:
        """Backfill a bound legacy round before exposing it to a Worker."""
        if (
            has_group_recovery_layout(instance)
            and instance.distributed_servers.group_recovery is None
        ):
            await self.update(instance, {})

    async def prepare_router_cpu_recovery(
        self,
        instance: ModelInstance,
        update: ModelInstanceUpdate,
        message: str,
        worker: Optional[Worker],
        principal_id: int,
    ) -> dict:
        """Atomically fence an admission failure reported by the assigned Worker."""
        if (
            worker is None
            or worker.deleted_at is not None
            or worker.cluster_id != instance.cluster_id
            or worker.system_principal_id != principal_id
        ):
            raise ForbiddenException(message="CPU rejection requires a bound Worker")
        if (
            instance.worker_id != worker.id
            or update.worker_id != worker.id
            or (update.restart_count or 0) != (instance.restart_count or 0)
            or instance.draining_since is not None
            or instance.spans_workers
            or get_model_instance_workloads(instance) is not None
            or instance.state
            not in (
                ModelInstanceStateEnum.STARTING,
                ModelInstanceStateEnum.RUNNING,
                ModelInstanceStateEnum.UNREACHABLE,
                ModelInstanceStateEnum.ERROR,
            )
        ):
            raise ConflictException(
                message="CPU rejection does not match the active Router"
            )
        # Do not apply unrelated fields from a legacy snapshot, including a
        # snapshot that was read before the Server installed the stop barrier.
        if model_instance_legacy_stop(instance) is not None:
            return {}
        source = {"state": ModelInstanceStateEnum.ERROR, "state_message": message}
        supports_recovery = worker.status is not None and getattr(
            worker.status, "supports_router_cpu_recovery", False
        )
        if not supports_recovery:
            return source
        model = await Model.one_by_id(self.session, instance.model_id, refresh=True)
        if (
            model is None
            or model.deleted_at is not None
            or not model.restart_on_error
            or model.replicas == 0
            or model.restarting_since is not None
            or model.stale
        ):
            return source

        servers = await self._legacy_stop_servers(instance, {worker.id: principal_id})
        previous = router_cpu_rejection(instance)
        servers.router_cpu_rejection = RouterCPURejection(
            worker_ids=sorted({worker.id, *(previous.worker_ids if previous else [])}),
            message=message,
        )
        source["distributed_servers"] = servers
        return source

    async def _prepare_recovery_policy(self, instance, source):
        fields = (
            {key: getattr(source, key) for key in source.model_fields_set}
            if isinstance(source, SQLModel)
            else dict(source or {})
        )
        # A shallow ORM copy shares attribute history with the attached row.
        # Policy calculation must not mark incoming values as already persisted.
        values = {key: getattr(instance, key) for key in type(instance).model_fields}
        candidate = ModelInstance(**{**values, **fields})
        if not has_group_recovery_layout(candidate):
            return source
        servers = candidate.distributed_servers.model_copy(deep=True)
        new_round = (candidate.restart_count or 0) != (instance.restart_count or 0)
        if not new_round and instance.distributed_servers is not None:
            servers.group_recovery = instance.distributed_servers.group_recovery
            servers.recovery_backend = instance.distributed_servers.recovery_backend
        if new_round:
            # An old launch snapshot must not select the next launch's policy.
            servers.group_recovery = None
            servers.recovery_backend = None
            servers.legacy_stop = None
            servers.stop_epoch = None
            servers.maintenance_pending_worker_ids = []
            fields['model_config_snapshot'] = None
            candidate.model_config_snapshot = None
        candidate.distributed_servers = servers
        if servers.group_recovery is None:
            from gpustack.server.pd.runtime import load_pd_execution_model

            model = await Model.one_by_id(self.session, instance.model_id, refresh=True)
            if model is None:
                raise ConflictException(
                    message='Model is unavailable for launch policy'
                )
            revision_id = instance.pd_revision_id
            try:
                effective = await load_pd_execution_model(
                    self.session, model, revision_id
                )
            except ConflictException:
                # An existing member can report its state without a usable
                # plan. A launch still requires a resolved recovery policy.
                if not (
                    instance.id is not None
                    and revision_id is not None
                    and candidate.pd_revision_id == revision_id
                    and candidate.group_id == instance.group_id
                    and candidate.worker_id == instance.worker_id
                    and not new_round
                    and candidate.state
                    in (
                        ModelInstanceStateEnum.RUNNING,
                        ModelInstanceStateEnum.UNREACHABLE,
                        ModelInstanceStateEnum.ERROR,
                    )
                    and (source is None or fields)
                ):
                    raise
                if source is None:
                    return None
                return {**fields, 'distributed_servers': servers}
            role = find_role(effective, candidate.role)
            backend = get_backend(effective, role)
            family = (
                frozen_backend_family(effective, role)
                or await resolve_backend_family_name(
                    self.session, backend, model.owner_principal_id, cached=False
                )
                if candidate.role != 'router' and backend == candidate.backend
                else backend
            )
            servers.group_recovery = requires_group_recovery(
                candidate, effective, backend_family=family
            )
            if (
                not is_built_in_backend(candidate.backend)
                and servers.legacy_stop is None
            ):
                servers.recovery_backend = independent_recovery_backend(
                    candidate, effective, backend_family=family
                )
        if (
            new_round
            and instance.distributed_servers is not None
            and instance.distributed_servers.group_recovery is False
            and servers.group_recovery
            and not model_instance_workloads_stopped(instance)
        ):
            return {
                'state': ModelInstanceStateEnum.ERROR,
                'state_message': 'Stopping all members before changing recovery policy',
                'distributed_servers': await self._legacy_stop_servers(instance),
            }
        if not new_round and servers == instance.distributed_servers:
            return source
        fields['distributed_servers'] = servers
        if source is None:
            for key, value in fields.items():
                setattr(instance, key, value)
            return None
        return fields

    async def reconcile_managed_instance(
        self, instance_id: int, restart_count: int, *, allow_restart: bool = True
    ) -> Optional[float]:
        """Recover an SMG alone, or stop and advance a managed or legacy model group.

        Returns the remaining restart backoff, if a timer is needed. This owns
        its transaction; callers must not have pending writes in the session.

        Args:
            instance_id: Instance to reconcile from authoritative state.
            restart_count: Generation observed by the controller.
            allow_restart: Whether the current deployment specification permits recovery.
        """
        instance = await ModelInstance.one_by_id(
            self.session, instance_id, for_update=True, refresh=True
        )
        source, due = {}, None
        if (
            instance is not None
            and instance.deleted_at is None
            and (instance.restart_count or 0) == restart_count
        ):
            workloads = get_model_instance_workloads(instance)
            if workloads is None:
                source, due = await self._legacy_recovery(instance, allow_restart)
            else:
                # A non-SMG failure withdraws the generation before surviving
                # tasks stop; the restart fence advances only after teardown.
                failure = next(
                    (
                        item
                        for item in workloads
                        if (
                            item.component is None
                            or item.component.kind != "sglang_smg"
                        )
                        and (
                            item.state == ModelInstanceWorkloadStateEnum.FAILED
                            or (
                                item.state == ModelInstanceWorkloadStateEnum.STOPPED
                                and instance.draining_since is None
                            )
                        )
                    ),
                    None,
                )
                if (
                    failure is not None
                    and instance.state != ModelInstanceStateEnum.ERROR
                ):
                    worker = await WorkerService(self.session).get_by_id(
                        failure.worker_id
                    )
                    source = {
                        "state": ModelInstanceStateEnum.ERROR,
                        "state_message": format_workload_failure(
                            failure,
                            worker.name if worker is not None else None,
                        ),
                    }
                elif (
                    instance.state == ModelInstanceStateEnum.ERROR
                    and instance.draining_since is None
                    and allow_restart
                ):
                    source, due = await self._managed_restart(instance, workloads)
                elif any(
                    item.component is not None and item.component.kind == "sglang_smg"
                    for item in workloads
                ):
                    source, due = await self._managed_smg_reconcile(
                        instance, workloads, allow_restart=allow_restart
                    )
                elif (
                    instance.state
                    in (
                        ModelInstanceStateEnum.STARTING,
                        ModelInstanceStateEnum.UNREACHABLE,
                    )
                    and instance.draining_since is None
                    and await self._managed_instance_ready(instance, workloads)
                ):
                    source = {
                        "state": ModelInstanceStateEnum.RUNNING,
                        "state_message": "",
                    }
        if source and any(
            getattr(instance, key) != value for key, value in source.items()
        ):
            await self.update(instance, source)
        else:
            # Release the row lock before routing or other external work runs.
            await self.session.commit()
        return due

    async def _legacy_recovery(self, instance, allow_restart):
        if (
            router_cpu_rejection(instance) is not None
            and model_instance_legacy_stop(instance) is not None
        ):
            if allow_restart and instance.draining_since is None:
                return await self._managed_restart(instance, None)
            return {}, None
        model = await Model.one_by_id(self.session, instance.model_id, refresh=True)
        if model is None:
            return {}, None
        if not await requires_group_recovery_for_model(
            self.session, instance, model, cached=False
        ):
            return {}, None
        if instance.draining_since is not None:
            return {}, None
        failed = next(
            (
                worker
                for worker in instance.distributed_servers.subordinate_workers
                if worker.state == ModelInstanceStateEnum.ERROR
            ),
            None,
        )
        if instance.state != ModelInstanceStateEnum.ERROR and failed is None:
            return {}, None
        if model_instance_legacy_stop(instance) is None:
            return {
                'state': ModelInstanceStateEnum.ERROR,
                'state_message': (
                    instance.state_message
                    if instance.state == ModelInstanceStateEnum.ERROR
                    else (
                        f'Worker {failed.worker_id}: '
                        f'{failed.state_message or "Inference server failed."}'
                    )
                ),
                'distributed_servers': await self._legacy_stop_servers(instance),
            }, None
        if allow_restart:
            return await self._managed_restart(instance, None)
        return {}, None

    async def _legacy_stop_servers(self, instance, bindings=None):
        workers = sorted(member_worker_ids(instance))
        if bindings is None:
            bindings = {}
            for worker_id in workers:
                worker = await Worker.one_by_id(self.session, worker_id, refresh=True)
                bindings[worker_id] = getattr(worker, 'system_principal_id', None)
        servers = (
            instance.distributed_servers.model_copy(deep=True)
            if instance.distributed_servers
            else DistributedServers()
        )
        servers.legacy_stop = ModelInstanceLegacyStop(
            token=uuid4(),
            restart_count=instance.restart_count or 0,
            worker_ids=workers,
            worker_principal_ids={
                worker_id: bindings[worker_id] for worker_id in workers
            },
        )
        return servers

    async def _managed_instance_ready(
        self, instance: ModelInstance, workloads: List[ModelInstanceWorkload]
    ) -> bool:
        members = set(member_worker_ids(instance))
        servers = instance.distributed_servers
        if (
            not workloads
            or servers is None
            or {item.worker_id for item in workloads} != members
        ):
            return False
        pending = set(servers.maintenance_pending_worker_ids)
        if any(
            item.component is not None and item.component.kind == "vllm_hybrid"
            for item in workloads
        ):
            apis = [w for w in workloads if w.component and w.component.api_port]
            ready = (
                len(workloads) == len(members)
                and all(
                    w.component is not None and w.component.kind == "vllm_hybrid"
                    for w in workloads
                )
                and bool(apis)
                and all(w.component.ready or w.worker_id in pending for w in apis)
            )
        elif any(item.component is not None for item in workloads):
            engines = [
                w
                for w in workloads
                if w.component is not None and w.component.kind == "sglang_engine"
            ]
            smgs = [
                w
                for w in workloads
                if w.component is not None and w.component.kind == "sglang_smg"
            ]
            mains = [w for w in engines if w.component.api_port is not None]
            ready = (
                len(engines) == len(members)
                and {w.worker_id for w in engines} == members
                and len(mains) == 1
                and mains[0].worker_id == instance.worker_id
                and mains[0].component.ready
                and len(smgs) == 1
                and smgs[0].worker_id == instance.worker_id
                and (smgs[0].component.ready or smgs[0].worker_id in pending)
                and not smgs[0].component.stop_requested
                and all(w.component is not None for w in workloads)
            )
        else:
            mains = [
                (item.worker_id, placement)
                for item in workloads
                for placement in item.dp_rank_placements
                if placement.node_rank == 0
            ]
            ready = bool(mains) and all(
                placement.ready or worker_id in pending
                for worker_id, placement in mains
            )
        if not ready or any(
            item.state != ModelInstanceWorkloadStateEnum.RUNNING for item in workloads
        ):
            return False
        return await self._managed_workers_ready(members, instance=instance)

    async def managed_maintenance_paths_unavailable(
        self, instance: ModelInstance, worker: Worker
    ) -> bool:
        """Check serving paths while the caller holds the instance and Worker locks.

        Workload observations remain unchanged. The triggering Worker's locked
        facts are reused, and other API owners are read from current storage.
        """
        owners = {
            endpoint.worker_id
            for endpoint in model_instance_endpoints(
                instance.model_copy(update={"state": ModelInstanceStateEnum.RUNNING})
            )
        }
        if worker.id not in owners or not maintenance_inference_path_unavailable(
            worker
        ):
            return False
        others = owners - {worker.id}
        workers = (
            await Worker.all_by_ids(self.session, others, refresh=True)
            if others
            else []
        )
        by_id = {item.id: item for item in workers}
        by_id[worker.id] = worker
        return not any(
            self._managed_inference_path_available(by_id.get(worker_id))
            for worker_id in owners
        )

    @staticmethod
    def _managed_worker_ready(
        worker: Worker,
        *,
        allow_maintenance_disconnect: bool = False,
        allow_maintenance_offline: bool = False,
    ) -> bool:
        return (
            worker.deleted_at is None
            and worker.state in (WorkerStateEnum.READY, WorkerStateEnum.MAINTENANCE)
            and (
                (
                    allow_maintenance_offline
                    and worker.state == WorkerStateEnum.MAINTENANCE
                )
                or not is_heartbeat_offline(worker, envs.WORKER_HEARTBEAT_GRACE_PERIOD)[
                    0
                ]
            )
            and (
                not worker.unreachable
                or (
                    allow_maintenance_disconnect
                    and worker.state == WorkerStateEnum.MAINTENANCE
                )
            )
        )

    @classmethod
    def _managed_inference_path_available(cls, worker: Optional[Worker]) -> bool:
        if worker is None or worker.deleted_at is not None:
            return False
        if worker.state == WorkerStateEnum.MAINTENANCE:
            return not maintenance_inference_path_unavailable(worker)
        return cls._managed_worker_ready(worker)

    async def _managed_workers_ready(
        self, members: Set[int], *, instance: Optional[ModelInstance] = None
    ) -> bool:
        servers = instance.distributed_servers if instance is not None else None
        if instance is not None and (servers is None or not servers.workloads):
            return False
        workers = await Worker.all_by_ids(self.session, members, refresh=True)
        if {worker.id for worker in workers} != members:
            return False
        pending = set(servers.maintenance_pending_worker_ids) if servers else set()
        retained_running = instance is not None and (
            instance.state == ModelInstanceStateEnum.UNREACHABLE or bool(pending)
        )
        # Retained headless processes have no public inference path to restore.
        # Include every declared API owner, including unconfirmed endpoints.
        headless = (
            members
            - {
                item.worker_id
                for item in get_model_instance_workloads(instance) or []
                if managed_workload_serving_apis(item)
            }
            if instance is not None
            and instance.state == ModelInstanceStateEnum.UNREACHABLE
            else set()
        )
        if not all(
            self._managed_worker_ready(
                worker,
                allow_maintenance_disconnect=retained_running,
                allow_maintenance_offline=worker.id in pending or worker.id in headless,
            )
            for worker in workers
        ):
            return False
        if instance is None:
            return True
        owners = {
            endpoint.worker_id
            for endpoint in model_instance_endpoints(
                instance.model_copy(update={"state": ModelInstanceStateEnum.RUNNING})
            )
        }
        return any(
            worker.id in owners and self._managed_inference_path_available(worker)
            for worker in workers
        )

    async def _managed_smg_reconcile(
        self,
        instance: ModelInstance,
        workloads: List[ModelInstanceWorkload],
        *,
        allow_restart: bool,
    ) -> Tuple[dict, Optional[float]]:
        if instance.draining_since is not None or instance.state not in (
            ModelInstanceStateEnum.RUNNING,
            ModelInstanceStateEnum.STARTING,
            ModelInstanceStateEnum.UNREACHABLE,
        ):
            return {}, None
        smgs = [
            w for w in workloads if w.component and w.component.kind == "sglang_smg"
        ]
        if len(smgs) != 1:
            return {}, None
        smg = smgs[0]
        # Lost contact is not evidence that the CPU process failed. Wait for
        # the owning Worker to observe it again unless a stop was already issued.
        if (
            smg.state == ModelInstanceWorkloadStateEnum.UNKNOWN
            and not smg.component.stop_requested
        ):
            return {}, None
        if not smg.component.stop_requested and smg.state not in (
            ModelInstanceWorkloadStateEnum.FAILED,
            ModelInstanceWorkloadStateEnum.STOPPED,
            ModelInstanceWorkloadStateEnum.UNKNOWN,
        ):
            if instance.state in (
                ModelInstanceStateEnum.STARTING,
                ModelInstanceStateEnum.UNREACHABLE,
            ) and await self._managed_instance_ready(instance, workloads):
                return {
                    "state": ModelInstanceStateEnum.RUNNING,
                    "state_message": "",
                }, None
            return {}, None
        model = await Model.one_by_id(self.session, instance.model_id, refresh=True)
        if (
            model is None
            or model.deleted_at is not None
            or model.replicas == 0
            or model.restarting_since is not None
        ):
            return {}, None
        servers = instance.distributed_servers.model_copy(deep=True)
        replacement = next(w for w in servers.workloads if w.name == smg.name)
        replacement.component.ready = False
        replacement.component.stop_requested = True
        source = {
            "state": ModelInstanceStateEnum.STARTING,
            "state_message": "SMG is unavailable.",
            "distributed_servers": servers,
        }
        if not model.restart_on_error:
            source["state_message"] = "SMG unavailable; automatic recovery is disabled."
        if not allow_restart or not await self._managed_smg_restart_allowed(
            instance, workloads, smg, model
        ):
            return source, None
        component = smg.component
        count = component.attempt
        delay = min(10 * 2 ** min(count - 1, 5), 300) if count else 0
        now = datetime.now(timezone.utc)
        remaining = (
            delay - (now - component.last_restart_time).total_seconds()
            if component.last_restart_time is not None
            else 0
        )
        if remaining > 0:
            return source, remaining
        replacement.name = (
            f"{instance.name}-r{instance.restart_count or 0}-smg-a{count + 1}"
        )
        replacement.state = ModelInstanceWorkloadStateEnum.PENDING
        replacement.component.attempt = count + 1
        servers.smg_create_attempt = None
        replacement.component.stop_requested = False
        replacement.component.last_restart_time = now
        source["state_message"] = ""
        return source, None

    async def _managed_smg_restart_allowed(
        self,
        instance: ModelInstance,
        workloads: List[ModelInstanceWorkload],
        smg: ModelInstanceWorkload,
        model: Optional[Model],
    ) -> bool:
        if (
            smg.state != ModelInstanceWorkloadStateEnum.STOPPED
            or model is None
            or model.deleted_at is not None
            or not model.restart_on_error
            or model.replicas == 0
            or model.restarting_since is not None
            or (model.stale and (instance.group_id or not instance.spec_digest))
        ):
            return False
        engines = [
            w for w in workloads if w.component and w.component.kind == "sglang_engine"
        ]
        mains = [w for w in engines if w.component.api_port is not None]
        members = set(member_worker_ids(instance))
        if (
            len(engines) != len(members)
            or {w.worker_id for w in engines} != members
            or len(mains) != 1
            or mains[0].worker_id != instance.worker_id
            or not mains[0].component.ready
            or smg.worker_id != instance.worker_id
            or any(w.state != ModelInstanceWorkloadStateEnum.RUNNING for w in engines)
            or not await self._managed_workers_ready(members)
        ):
            return False
        if instance.spec_digest:
            from gpustack.server.controllers import model_members_stale

            if await model_members_stale(self.session, model, [instance]):
                return False
        return True

    async def _model_for_managed_restart(self, instance: ModelInstance):
        from gpustack.server.pd.runtime import (
            bound_member_may_launch,
            load_pd_execution_model,
        )

        model = await Model.one_by_id(self.session, instance.model_id, refresh=True)
        if (
            model is None
            or model.deleted_at is not None
            or model.replicas == 0
            or model.restarting_since is not None
        ):
            return None
        revision_id = getattr(instance, "pd_revision_id", None)
        if revision_id is not None:
            if not bound_member_may_launch(model, instance):
                return None
            try:
                return await load_pd_execution_model(self.session, model, revision_id)
            except ConflictException as exc:
                logger.warning(
                    "Skipping managed restart for model %s instance %s "
                    "(bound PD revision %s): %s",
                    instance.model_id,
                    instance.id,
                    revision_id,
                    exc.message,
                )
                return None
        if instance.group_id and model.stale:
            return None
        return model

    async def _managed_restart(
        self, instance: ModelInstance, workloads: Optional[List[ModelInstanceWorkload]]
    ) -> Tuple[dict, Optional[float]]:
        if workloads is None and not model_instance_workloads_stopped(instance):
            return {}, None
        if workloads is not None and any(
            item.state != ModelInstanceWorkloadStateEnum.STOPPED for item in workloads
        ):
            return {}, None
        model = await self._model_for_managed_restart(instance)
        if model is None or not model.restart_on_error:
            return {}, None
        count = instance.restart_count or 0
        delay = min(10 * 2 ** min(count - 1, 5), 300) if count else 0
        now = datetime.now(timezone.utc)
        remaining = (
            delay - (now - instance.last_restart_time).total_seconds()
            if instance.last_restart_time is not None
            else 0
        )
        if remaining > 0:
            return {}, remaining
        # Registration precedes every create. An unregistered task cannot be
        # running; late reports for this generation fail after the locked bump.
        servers = instance.distributed_servers.model_copy(deep=True)
        servers.workloads = []
        servers.smg_create_attempt = None
        servers.maintenance_pending_worker_ids = []
        source = {
            "restart_count": count + 1,
            "last_restart_time": now,
            "state": ModelInstanceStateEnum.SCHEDULED,
            "state_message": "",
            "distributed_servers": servers,
        }
        if workloads is None:
            servers.workloads = None
            servers.legacy_stop = None
            servers.stop_epoch = None
            for worker in servers.subordinate_workers or []:
                worker.state = ModelInstanceStateEnum.PENDING
                worker.state_message = None
                worker.pid = None
            source['pid'] = None
            if rejection := router_cpu_rejection(instance):
                # The stop ACK is committed before any Worker or claim changes.
                servers.router_cpu_rejection = rejection.model_copy(
                    update={"retry_pending": True}
                )
                source.update(
                    # Runtime deletion is scoped by name, not Worker. Give each
                    # handoff a name distinct from all previous generations.
                    name=router_recovery_workload_name(instance.id, count + 1),
                    state=ModelInstanceStateEnum.PENDING,
                    state_message=rejection.message,
                    worker_id=None,
                    worker_name=None,
                    worker_ip=None,
                    worker_advertise_address=None,
                    worker_ifname=None,
                    port=None,
                    ports=None,
                    named_ports=None,
                    router_peer_snapshot=None,
                    model_config_snapshot=None,
                    computed_resource_claim=None,
                )
            return source, None
        from gpustack.scheduler.evaluator import ordinary_replica_launch
        from gpustack.utils.vllm_topology import vllm_lb_mode

        family, plan = get_backend(model), None
        if instance.role is None:
            launch = await ordinary_replica_launch(self.session, model, cached=False)
            if launch.error:
                # Keep the stopped generation and its reservations intact until
                # a valid launch can take ownership of them.
                return {"state_message": launch.error}, None
            family, plan = launch.family, launch.plan
            if servers.sglang_routing_plan and servers.sglang_routing_plan != plan:
                source.update(port=None, ports=None, named_ports=None)
            servers.sglang_routing_plan = plan
        configuration_changed = False
        if not instance.group_id and instance.spec_digest:
            from gpustack.server.controllers import (
                matches_model_spec,
                model_spec_digest,
            )

            source['spec_digest'] = await model_spec_digest(self.session, model)
            configuration_changed = not await matches_model_spec(
                self.session, model, instance.spec_digest
            ) or await self._draft_model_changed(instance, model)
            if configuration_changed:
                # Every old task has stopped; preparation can reserve a new layout.
                source.update(
                    await self._managed_restart_configuration(
                        instance, model, backend_family=family
                    )
                )
                source.update(
                    port=None,
                    ports=None,
                    named_ports=None,
                    backend=get_backend(model),
                    backend_version=model.backend_version,
                    api_detected_backend_version=None,
                )
        sglang_engines = any(
            item.component is not None and item.component.kind == "sglang_engine"
            for item in workloads
        )
        # An Engine manifest also identifies layouts whose independent
        # backend declaration changed without changing the model spec.
        sglang_layout = sglang_engines and (
            family == BackendEnum.SGLANG
            or (
                instance.backend == get_backend(model)
                and is_custom_backend(instance.backend)
            )
        )
        single_entry = (
            vllm_lb_mode(model.backend_parameters) == 'internal'
            if family == BackendEnum.VLLM
            else plan is None or plan.router is None
        )
        if (
            instance.role is None
            and not instance.group_id
            and model.disaggregation is None
            and single_entry
            and (configuration_changed or sglang_layout)
        ):
            # All old tasks have stopped before the next launch changes its layout.
            servers.workloads = None
            servers.orchestration_mode = "legacy"
            source.update(port=None, ports=None, named_ports=None)
            claim = instance.computed_resource_claim
            if claim is not None and sglang_engines:
                source["computed_resource_claim"] = claim.model_copy(
                    update={"ram": max(0, (claim.ram or 0) - ROUTER_DEFAULT_MEMORY)}
                )
        return source, None

    async def _draft_model_changed(self, instance: ModelInstance, model: Model) -> bool:
        """Whether other draft weights are to be fetched than the instance has.

        They are fetched even while speculative decoding is off, when they are
        no part of what the engine is started with.
        """
        from gpustack.utils.model_source import get_draft_model_source

        wanted = await get_draft_model_source(self.session, model)
        own = instance.draft_model_source
        return (own and own.model_source_index) != (
            wanted and wanted.model_source_index
        )

    async def _managed_restart_configuration(
        self,
        instance: ModelInstance,
        model: Model,
        *,
        backend_family: Optional[str] = None,
    ) -> dict:
        """Rebind launch inputs and file associations after every old task stops."""
        from gpustack.utils.model_source import get_draft_model_source

        draft_source = await get_draft_model_source(self.session, model)
        worker = await Worker.one_by_id(self.session, instance.worker_id)
        # Adopting a changed spec starts a new launch decision on the same worker.
        validation = EngineValidation.for_model(model)
        cache_config = await resolve_instance_cache_config_safe(
            self.session,
            model,
            worker=worker,
            spans_workers=instance.spans_workers,
            backend_family=backend_family,
            validation=validation,
        )
        if cache_config is not None:
            report_cache_warnings(model, validation, cache_config.cache_service_id)
        # Cached files remain reusable; only this instance's old associations go.
        for link in (ModelInstanceModelFileLink, ModelInstanceDraftModelFileLink):
            await self.session.execute(
                delete(link).where(link.model_instance_id == instance.id)
            )
        set_committed_value(instance, 'model_files', [])
        set_committed_value(instance, 'draft_model_files', [])
        return {
            **model.model_dump(include=set(ModelSource.model_fields)),
            'draft_model_source': draft_source,
            'cache_config': cache_config,
            'scheduler_validation_result': validation,
            'resolved_path': None,
            'draft_model_resolved_path': None,
            'download_progress': None,
            'draft_model_download_progress': None,
            'mounted_loras': [],
            'model_config_snapshot': None,
        }

    async def delete(self, model_instance: ModelInstance) -> bool:
        """Return whether the row is absent, or False while stopping is pending."""
        current = await ModelInstance.one_by_id(
            self.session, model_instance.id, for_update=True, refresh=True
        )
        if current is None:
            return True
        model_instance = current
        if requires_model_instance_stop_barrier(model_instance):
            deleted = await self.batch_delete([model_instance])
            return model_instance.name in deleted
        await model_instance.delete(self.session)
        await delete_cache_by_key(self.get_running_instances, model_instance.model_id)
        await delete_cache_by_key(self.get_by_id, model_instance.id)
        await invalidate_workers_allocated([model_instance])
        return True

    async def batch_delete(
        self,
        model_instances: List[ModelInstance],
        *,
        require_all_stopped: bool = False,
        retire_unreachable: bool = False,
    ):
        if not model_instances:
            return []

        names = []
        ids = set()
        try:
            locked = []
            guarded = any(
                requires_model_instance_stop_barrier(m) for m in model_instances
            )
            for m in sorted(model_instances, key=lambda instance: instance.id):
                expected = m.restart_count or 0
                m = await ModelInstance.one_by_id(
                    self.session, m.id, for_update=True, refresh=True
                )
                if m is None or (m.restart_count or 0) != expected:
                    continue
                locked.append(m)
            guarded = guarded or any(
                requires_model_instance_stop_barrier(m) for m in locked
            )
            if guarded:
                await self.request_stop(locked, auto_commit=False)
            pending = (
                await self.pending_stop_instances(
                    locked, retire_unreachable=retire_unreachable
                )
                if guarded
                else []
            )
            await self.request_stop(pending, auto_commit=False)
            deletable = (
                []
                if require_all_stopped
                and (pending or len(locked) != len(model_instances))
                else [m for m in locked if m not in pending]
            )
            for m in deletable:
                await m.delete(self.session, auto_commit=False)
                names.append(m.name)
                ids.add(m.model_id)
            ids.update(m.model_id for m in pending)
            await self.session.commit()

            # delete(auto_commit=False) returns before invalidating cached_all,
            # so the batch commit must do it. Otherwise subscribe()'s replay
            # snapshot keeps serving the deleted rows and watch reconnects
            # resurrect them as ghost CREATED events.
            await ModelInstance._invalidate_cached_all()

            for id in ids:
                await delete_cache_by_key(self.get_running_instances, id)
            for instance in model_instances:
                await delete_cache_by_key(self.get_by_id, instance.id)
            await invalidate_workers_allocated(model_instances)

            return names
        except Exception as e:
            await self.session.rollback()
            if isinstance(e, HTTPException):
                raise
            raise InternalServerErrorException(
                message=f"Failed to delete model instances {names}: {e}"
            )

    async def pending_stop_instances(
        self,
        instances: List[ModelInstance],
        *,
        retire_unreachable: bool = False,
    ) -> List[ModelInstance]:
        """Wait for live Workers; explicit deployment teardown may retire lost ones.

        Retired ownership is only used to delete the old records. It does not
        fabricate stop reports or permit automatic recovery of disconnected runs.
        Reconnecting Workers clean up tasks no longer owned by an instance.
        """
        pending = [
            instance
            for instance in instances
            if has_model_instance_stop_barrier(instance)
            and not model_instance_workloads_stopped(instance)
        ]
        if not retire_unreachable or not pending:
            return pending
        members = {
            worker_id
            for instance in pending
            for worker_id in member_worker_ids(instance)
        }
        workers = await Worker.all_by_ids(self.session, members, refresh=True)
        available = {
            worker.id
            for worker in workers
            if worker.deleted_at is None
            and not worker.unreachable
            and worker.state != WorkerStateEnum.UNREACHABLE
            and not is_heartbeat_offline(worker, envs.WORKER_HEARTBEAT_GRACE_PERIOD)[0]
        }
        return [
            instance
            for instance in pending
            if not model_instance_workloads_stopped(
                instance, retired_worker_ids=members - available
            )
        ]

    async def request_stop(
        self, instances: List[ModelInstance], *, auto_commit: bool = True
    ) -> None:
        """Release physical teardown without deleting manifests or claims."""
        now = datetime.now(timezone.utc)
        guarded_models = {
            instance.model_id
            for instance in instances
            if requires_model_instance_stop_barrier(instance)
        }
        to_guard = [
            instance
            for instance in instances
            if instance.model_id in guarded_models
            and not has_model_instance_stop_barrier(instance)
        ]
        bindings = {}
        for worker_id in sorted(
            {wid for instance in to_guard for wid in member_worker_ids(instance)}
        ):
            worker = await Worker.one_by_id(self.session, worker_id, refresh=True)
            bindings[worker_id] = getattr(worker, "system_principal_id", None)
        for instance in instances:
            source = {}
            if instance in to_guard:
                workers = sorted(member_worker_ids(instance))
                if not workers and (
                    instance.pid is not None
                    or instance.port
                    or instance.ports
                    or instance.named_ports
                    or instance.state
                    not in (
                        ModelInstanceStateEnum.PENDING,
                        ModelInstanceStateEnum.SCHEDULED,
                    )
                ):
                    raise ConflictException(
                        message="Cannot prove an unassigned legacy instance has no tasks"
                    )
                source["distributed_servers"] = await self._legacy_stop_servers(
                    instance, bindings
                )
            if (
                get_model_instance_workloads(instance) is not None
                and not instance.distributed_servers.stop_requested
            ):
                servers = instance.distributed_servers.model_copy(deep=True)
                servers.stop_requested = True
                servers.stop_epoch = None
                source["distributed_servers"] = servers
            elif (
                "distributed_servers" not in source
                and instance.distributed_servers is not None
                and instance.distributed_servers.stop_epoch is not None
            ):
                # As above: a teardown does not wait for what a drain waits for.
                source["distributed_servers"] = instance.distributed_servers.model_copy(
                    update={"stop_epoch": None}
                )
            if instance.draining_since is None:
                source["draining_since"] = now
            if source:
                await instance.update(self.session, source, auto_commit=False)
        if auto_commit:
            await self.session.commit()
            await self.invalidate_instances(instances)

    async def stop_drained(self, instance_ids: Iterable[int]) -> List[int]:
        """Stop replicas whose drain is over, keeping each row until it is gone.

        The row holds the devices and ports, so it goes only after the owning
        Workers report the runtime absent. A Worker that is lost, or that
        cannot report, is retired the way an explicit teardown retires it.

        Only the leader decides this, and each replica is told once: the order
        stays as it is, with the epoch it was given in, until the replica is gone.

        Args:
            instance_ids: Draining instances to stop.

        Returns:
            The ids whose rows no longer exist.
        """
        absent, locked = [], []
        for instance_id in sorted(instance_ids):
            instance = await ModelInstance.one_by_id(
                self.session, instance_id, for_update=True, refresh=True
            )
            if instance is None:
                absent.append(instance_id)
            elif instance.draining_since is not None:
                locked.append(instance)
        epoch = await leader_epoch(self.session) if locked else None
        if locked and epoch is None:
            logger.warning(
                "Not stopping replicas %s: this server no longer leads",
                [row.name for row in locked],
            )
            await self.session.rollback()
            return absent
        for row in locked:
            servers = None
            if get_model_instance_workloads(row) is not None:
                if not row.distributed_servers.stop_requested:
                    servers = row.distributed_servers.model_copy(deep=True)
                    servers.stop_requested = True
            elif model_instance_legacy_stop(row) is None:
                members = member_worker_ids(row)
                workers = await Worker.all_by_ids(self.session, members, refresh=True)
                if members and len(workers) == len(set(members)):
                    if all(worker.system_principal_id for worker in workers):
                        servers = await self._legacy_stop_servers(row)
            if servers is not None:
                servers.stop_epoch = epoch
                await row.update(
                    self.session, {"distributed_servers": servers}, auto_commit=False
                )
        pending = await self.pending_stop_instances(locked, retire_unreachable=True)
        await self.session.commit()
        await self.invalidate_instances(locked)
        pending_ids = {instance.id for instance in pending}
        stopped = [i for i in locked if i.id not in pending_ids]
        ids = {instance.name: instance.id for instance in stopped}
        deleted = await self.batch_delete(stopped, retire_unreachable=True)
        return absent + [ids[name] for name in deleted]

    async def resume_drained(
        self, instance_ids: Iterable[int], *, auto_commit: bool = True
    ) -> List[ModelInstance]:
        """Return draining replicas to service that nobody asked to stop yet.

        The deployment then has more replicas than it needs if a replacement was
        created meanwhile, and its next reconcile removes the one that serves
        least.

        Args:
            instance_ids: Draining instances to keep.
            auto_commit: Leave the commit, and ``invalidate_instances`` after
                it, to the caller when False.

        Returns:
            The instances that serve again.
        """
        resumed = []
        for instance_id in sorted(instance_ids):
            instance = await ModelInstance.one_by_id(
                self.session, instance_id, for_update=True, refresh=True
            )
            if (
                instance is None
                or instance.draining_since is None
                # A sleeping engine that drains is being removed for its devices.
                or instance.sleep_status is not None
                or model_instance_legacy_stop(instance) is not None
                or (
                    get_model_instance_workloads(instance) is not None
                    and instance.distributed_servers.stop_requested
                )
            ):
                continue
            await instance.update(
                self.session, {"draining_since": None}, auto_commit=False
            )
            resumed.append(instance)
        if auto_commit:
            await self.session.commit()
            await self.invalidate_instances(resumed)
        return resumed

    async def invalidate_instances(self, instances: List[ModelInstance]) -> None:
        await ModelInstance._invalidate_cached_all()
        for model_id in {instance.model_id for instance in instances}:
            await delete_cache_by_key(self.get_running_instances, model_id)
        for instance in instances:
            await delete_cache_by_key(self.get_by_id, instance.id)
        await invalidate_workers_allocated(instances)

    async def batch_update(
        self,
        model_instances: List[ModelInstance],
        source: Union[dict, SQLModel, None] = None,
    ):
        if not model_instances:
            return []

        names = [mi.name for mi in model_instances]
        ids = set()
        try:
            for m in model_instances:
                prepared = await self._prepare_recovery_policy(m, source)
                await m.update(self.session, prepared, auto_commit=False)
                ids.add(m.model_id)
            await self.session.commit()

            # Per-instance update() invalidates cached_all at flush time, i.e.
            # before this manual commit — a concurrent read in that window could
            # repopulate it with pre-commit state. Invalidate again after commit
            # so the replay snapshot reflects the committed rows.
            await ModelInstance._invalidate_cached_all()

            for id in ids:
                await delete_cache_by_key(self.get_running_instances, id)
            await invalidate_workers_allocated(model_instances)

            return names
        except Exception as e:
            await self.session.rollback()
            raise InternalServerErrorException(
                message=f"Failed to update model instances {names}: {e}"
            )


class ModelFileService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_resolved_path(self, path: str) -> List[ModelFile]:
        results = await ModelFile.all_by_fields(
            self.session,
        )
        filtered_results = []
        for result in results:
            self.session.expunge(result)
            if not result.tokenizer_only and path in result.resolved_paths:
                filtered_results.append(result)

        return filtered_results

    async def get_by_source_index(self, source_index: str) -> List[ModelFile]:
        results = await ModelFile.all_by_field(
            self.session, "source_index", source_index
        )
        if results is None:
            return None

        for result in results:
            self.session.expunge(result)
        return results

    async def create(self, model_file: ModelFile):
        return await ModelFile.create(self.session, model_file)


_HA_REVOKED_SESSION_CACHE_TTL_SECONDS = 15


def _revoked_session_cache_ttl() -> int:
    ttl = envs.SERVER_CACHE_TTL_SECONDS
    if is_distributed_cache_enabled():
        return (
            min(_HA_REVOKED_SESSION_CACHE_TTL_SECONDS, ttl)
            if ttl > 0
            else _HA_REVOKED_SESSION_CACHE_TTL_SECONDS
        )
    return ttl


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


async def _commit_or_rollback(session: AsyncSession) -> None:
    try:
        await session.commit()
    except Exception:
        await session.rollback()
        raise


async def _upsert_revoked_session(
    session: AsyncSession, sid: str, expires_at: datetime
) -> None:
    existing = await session.get(RevokedSession, sid)
    if existing is not None:
        if expires_at > _normalize_utc(existing.expires_at):
            existing.expires_at = expires_at
            session.add(existing)
            await _commit_or_rollback(session)
        return

    session.add(RevokedSession(sid=sid, expires_at=expires_at))
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        existing = await session.get(RevokedSession, sid)
        if existing is None:
            session.add(RevokedSession(sid=sid, expires_at=expires_at))
            await _commit_or_rollback(session)
        elif expires_at > _normalize_utc(existing.expires_at):
            existing.expires_at = expires_at
            session.add(existing)
            await _commit_or_rollback(session)
    except Exception:
        await session.rollback()
        raise


class RevokedSessionService:
    """Manage server-side session revocation records and cache invalidation."""

    def __init__(self, session: Optional[AsyncSession] = None):
        """Initialize with an optional session; ``session=None`` opens a short-lived
        session only on cache misses or writes."""
        self.session = session

    @locked_cached(ttl=_revoked_session_cache_ttl)
    async def is_revoked(self, sid: str) -> bool:
        if self.session is not None:
            row = (
                await self.session.exec(
                    select(RevokedSession.sid).where(RevokedSession.sid == sid)
                )
            ).first()
            return row is not None
        async with async_session() as session:
            row = (
                await session.exec(
                    select(RevokedSession.sid).where(RevokedSession.sid == sid)
                )
            ).first()
            return row is not None

    async def revoke(self, sid: str, expires_at: datetime) -> None:
        normalized = _normalize_utc(expires_at)
        if self.session is not None:
            await _upsert_revoked_session(self.session, sid, normalized)
        else:
            async with async_session() as session:
                await _upsert_revoked_session(session, sid, normalized)
        await delete_cache_by_key(self.is_revoked, sid, sync_coordinator=True)

    async def cleanup_expired(self, now: Optional[datetime] = None) -> int:
        cutoff = _normalize_utc(now) if now is not None else datetime.now(timezone.utc)
        stmt = delete(RevokedSession).where(RevokedSession.expires_at < cutoff)
        if self.session is not None:
            result = await self.session.exec(stmt)
            await _commit_or_rollback(self.session)
            return result.rowcount or 0
        async with async_session() as session:
            result = await session.exec(stmt)
            await _commit_or_rollback(session)
            return result.rowcount or 0


def intersection_nullable_set(set1: Set[str], set2: Optional[Set[str]]) -> Set[str]:
    if set2 is None:
        return set1
    return set1.intersection(set2)


async def delete_accessible_model_cache(
    *user_ids: int,
):
    for user_id in user_ids:
        await delete_cache_by_key(
            UserService._get_user_accessible_model_scopes, user_id
        )


async def revoke_model_access_cache(
    session: AsyncSession,
    model: Optional[ModelRoute] = None,
    extra_user_ids: Optional[set[int]] = None,
):
    user_ids = set()
    if model is None:
        # Cache-bust everyone — restrict to actual users so we don't
        # waste time invalidating ORG / GROUP keys that never existed.
        result = await session.exec(
            select(User.id).where(User.kind == PrincipalType.USER)
        )
        user_ids = set(result.all())
    else:
        # Users with a direct grant on this route's ACL — i.e. their
        # USER-principal appears in ``model_route_principals`` for this
        # route. Group / Org grants are intentionally not expanded
        # here: this helper invalidates per-user caches and the broader
        # invalidation path uses ``model=None`` (cache-bust everyone).
        stmt = (
            select(User.id)
            .join(
                ModelRoutePrincipalLink,
                ModelRoutePrincipalLink.principal_id == User.id,
            )
            .where(ModelRoutePrincipalLink.route_id == model.id)
        )
        user_ids = set((await session.exec(stmt)).all())
    if extra_user_ids:
        user_ids.update(extra_user_ids)
    await delete_accessible_model_cache(*user_ids)
