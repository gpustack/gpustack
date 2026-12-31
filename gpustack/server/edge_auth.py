"""Edge-authenticated route family contract for ``/token-auth``.

The API gateway identifies every matched ingress by Envoy's ``route_name`` and
forwards it to ``/token-auth`` via ``X-GPUStack-Route-Name``. This module
defines the contract that maps a route name (or, for older gateway plugins that
do not send the header, a request path) to a typed :class:`ResourceRef` and a
server-side :class:`Decision`, while also declaring the gateway-side rule
groups, key-flag evaluators, and event watches that the gateway auth reconciler
will consume.
"""

from dataclasses import dataclass, field
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    TYPE_CHECKING,
    Union,
)

from gpustack.extension import Plugin, PluginContext, plugin_needs_instantiation

if TYPE_CHECKING:
    from fastapi import Request
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.schemas.api_keys import ApiKey
    from gpustack.schemas.users import User


_DEFAULT_EDGE_AUTH_FAMILIES = Plugin.edge_auth_families.__func__


@dataclass(frozen=True)
class RouteMatch:
    """Route-name selectors for an :class:`EdgeAuthFamily`.

    ``regexes`` are the gateway plugin's run-gate patterns (declared here so
    both sides share one contract). ``prefixes`` are matched server-side
    against the route-name leaf (after the last ``/``) to choose the owning
    family.
    """

    regexes: Tuple[str, ...] = ()
    prefixes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PathMatch:
    """Fallback path selectors when ``X-GPUStack-Route-Name`` is absent."""

    prefixes: Tuple[str, ...] = ()
    exact: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ResourceRef:
    """Typed identifier of the resource a gateway route addresses."""

    kind: str
    id: Union[int, str]


@dataclass
class Decision:
    """Server-side authorization verdict returned by a family's ``authorize``.

    ``server_auth`` translates a :class:`Decision` into the HTTP response and
    its fixed set of gateway headers. Families cannot inject arbitrary headers.
    """

    allowed: bool
    consumer: Optional[str] = None
    priority: Optional[int] = None
    anonymous: bool = False
    cacheable: bool = True
    reason: Optional[str] = None


@dataclass
class EdgeAuthContext:
    """Resolved request and caller context passed to ``family.authorize``."""

    request: "Request"
    session: "AsyncSession"
    user: Optional["User"]
    api_key: Optional["ApiKey"]
    auth_method: str
    key_ref: Optional[str]
    resource: ResourceRef
    raw_path: str


@dataclass(frozen=True)
class RuleGroup:
    """Declarative rule-group spec for the gateway auth reconciler."""

    tier: str
    match_route_prefix: str
    list_field: str
    ids: Callable[[Any], Awaitable[Sequence[Union[int, str]]]]
    extra_rule_fields: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WatchSpec:
    """Event-bus watch declaration for resources that affect a family's rules."""

    model: type
    label: str
    relevant: Optional[Callable[[Any], bool]] = None


@dataclass
class EdgeAuthFamily:
    """One family of edge-authenticated routes owned by core or a plugin."""

    name: str
    route_match: RouteMatch
    path_match: PathMatch
    parse_resource: Callable[[str], Optional[ResourceRef]]
    authorize: Callable[[EdgeAuthContext], Awaitable[Decision]]
    rule_groups: Tuple[RuleGroup, ...] = ()
    key_flag_evaluators: Dict[str, Callable[[Any], bool]] = field(default_factory=dict)
    watches: Tuple[WatchSpec, ...] = ()


def route_name_leaf(route_name: str) -> str:
    """Return the route-name leaf after any ``<namespace>/`` qualification."""
    return route_name.rsplit("/", 1)[-1]


def _get_plugin_contexts(request: "Request") -> Optional[Dict[str, PluginContext]]:
    state = getattr(getattr(request, "app", None), "state", None)
    return getattr(state, "plugin_contexts", None)


def collect_plugin_edge_auth_families(request: "Request") -> List[EdgeAuthFamily]:
    """Collect :class:`EdgeAuthFamily` declarations from loaded static plugins.

    Uses the same ``app.state.plugin_contexts`` registry populated during app
    assembly and consulted by ``gpustack.api.auth``. Legacy instance-based
    plugins are skipped: new capabilities land on the static shape only.
    """
    contexts = _get_plugin_contexts(request)
    if not contexts:
        return []
    families: List[EdgeAuthFamily] = []
    for ctx in contexts.values():
        if ctx.plugin_cls is None or plugin_needs_instantiation(ctx.plugin_cls):
            continue
        hook = ctx.plugin_cls.edge_auth_families
        if getattr(hook, "__func__", None) is _DEFAULT_EDGE_AUTH_FAMILIES:
            continue
        declared = hook(ctx)
        if declared:
            families.extend(declared)
    return families


def select_family_by_route_name(
    families: Sequence[EdgeAuthFamily], route_name: str
) -> Optional[EdgeAuthFamily]:
    """Select the family whose ``route_match.prefixes`` has the longest match
    on the leaf of ``route_name``.
    """
    leaf = route_name_leaf(route_name)
    best_family: Optional[EdgeAuthFamily] = None
    best_len = 0
    for family in families:
        for prefix in family.route_match.prefixes:
            if prefix and len(prefix) > best_len and leaf.startswith(prefix):
                best_family = family
                best_len = len(prefix)
    return best_family


def select_family_by_path(
    families: Sequence[EdgeAuthFamily], raw_path: str
) -> Optional[EdgeAuthFamily]:
    """Fallback family selection by path when the route-name header is absent.

    Exact matches take precedence over prefix matches; among prefix matches the
    longest matching prefix wins.
    """
    if not raw_path:
        return None
    for family in families:
        if raw_path in family.path_match.exact:
            return family
    best_family: Optional[EdgeAuthFamily] = None
    best_len = 0
    for family in families:
        for prefix in family.path_match.prefixes:
            if prefix and len(prefix) > best_len and raw_path.startswith(prefix):
                best_family = family
                best_len = len(prefix)
    return best_family
