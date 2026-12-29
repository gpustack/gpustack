"""Tenant-aware entry point for resource watch streams."""

from inspect import isawaitable
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    List,
    Optional,
    Tuple,
    Union,
)

from gpustack.api.tenant import (
    TenantContext,
    bypass_tenant_filter,
    cluster_scoped_system,
    tenant_stream_filter,
)
from gpustack.server.bus import Event

StreamFilter = Callable[[Any], Union[bool, Awaitable[bool]]]


def _combine_filters(visibility: StreamFilter, business: StreamFilter) -> StreamFilter:
    async def after_visibility(result: Awaitable[bool], data: Any) -> bool:
        if not await result:
            return False
        matched = business(data)
        return await matched if isawaitable(matched) else matched

    def matches(data: Any) -> Union[bool, Awaitable[bool]]:
        visible = visibility(data)
        if isawaitable(visible):
            return after_visibility(visible, data)
        return business(data) if visible else False

    return matches


def _tenant_route_key(
    ctx: TenantContext,
    model: Any,
    has_custom_visibility: bool,
) -> Optional[Tuple[str, Any]]:
    """Derive a safe EventBus routing key from the default tenant policy.

    Custom visibility filters may admit rows outside a single cluster or owner
    (e.g. shared clusters or global catalog entries), so routing stays
    unindexed when a caller supplies one.
    """
    if has_custom_visibility:
        return None
    if cluster_scoped_system(ctx):
        if (
            hasattr(model, "cluster_id")
            and hasattr(model, "owner_principal_id")
            and ctx.scoped_cluster_id is not None
        ):
            return ("cluster_id", ctx.scoped_cluster_id)
        return None
    if (
        not bypass_tenant_filter(ctx)
        and ctx.current_principal_id is not None
        and hasattr(model, "owner_principal_id")
    ):
        return ("owner_principal_id", ctx.current_principal_id)
    return None


def tenant_streaming(
    model: Any,
    ctx: TenantContext,
    *,
    visibility_filter: Optional[StreamFilter] = None,
    fields: Optional[dict] = None,
    fuzzy_fields: Optional[dict] = None,
    filter_func: Optional[StreamFilter] = None,
    options: Optional[List] = None,
    event_transform: Optional[Callable[[Event], Awaitable[None]]] = None,
    send_delete_for_previously_delivered: bool = False,
    send_delete_on_unmatch: bool = False,
    route_key: Optional[Tuple[str, Any]] = None,
    extra_topics: Optional[Iterable[str]] = None,
    use_cache: bool = True,
    event_filter: Optional[Callable[[Event], bool]] = None,
) -> AsyncGenerator[str, None]:
    """Stream resource events within an explicit tenant context.

    Args:
        model: Resource model providing the underlying event stream.
        ctx: Resolved caller context; required even for custom visibility.
        visibility_filter: Custom authorization for shared or parent-owned
            resources. Defaults to owner/cluster scoping for owner-bearing models.
        fields: Exact-match business filters.
        fuzzy_fields: Fuzzy-match business filters.
        filter_func: Additional business predicate, ANDed with authorization.
        options: Relationship loading options for the initial replay.
        event_transform: Public event enrichment after authorization.
        send_delete_for_previously_delivered: Allow ID-only removals for rows
            previously visible to this subscriber. Requires stable ownership.

    Returns:
        Serialized events filtered before public projection, for both replay
        and subsequent bus events. Async predicates can consult parent resources.
    """
    if ctx is None:
        raise ValueError("Tenant watch streams require a tenant context")
    has_custom_visibility = visibility_filter is not None
    if visibility_filter is None:
        if not hasattr(model, "owner_principal_id"):
            raise ValueError(f"{model.__name__} requires an explicit visibility filter")
        visibility_filter = tenant_stream_filter(ctx, model)
    if filter_func is not None:
        visibility_filter = _combine_filters(visibility_filter, filter_func)
    if route_key is None and not send_delete_for_previously_delivered:
        route_key = _tenant_route_key(ctx, model, has_custom_visibility)
    return model.streaming(
        fields=fields,
        fuzzy_fields=fuzzy_fields,
        filter_func=visibility_filter,
        options=options,
        event_transform=event_transform,
        send_delete_for_previously_delivered=send_delete_for_previously_delivered,
        send_delete_on_unmatch=send_delete_on_unmatch,
        route_key=route_key,
        extra_topics=extra_topics,
        use_cache=use_cache,
        **({"event_filter": event_filter} if event_filter is not None else {}),
    )
