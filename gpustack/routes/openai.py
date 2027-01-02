import json
import re
import random
import asyncio
from contextlib import aclosing
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Coroutine,
    List,
    Optional,
    Tuple,
    Union,
    Dict,
)
import aiohttp
import logging

from multidict import CIMultiDict
from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from openai.types import Model as OAIModel
from openai.pagination import SyncPage
from pydantic import TypeAdapter
from sqlmodel import or_, select
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.datastructures import UploadFile
from gpustack_runtime.envs import to_bool

from gpustack.api.exceptions import (
    BadRequestException,
    NotFoundException,
    InternalServerErrorException,
    OpenAIAPIError,
    OpenAIAPIErrorResponse,
    OpenAIAPIException,
    ServiceUnavailableException,
    GatewayTimeoutException,
    TooManyRequestsException,
)
from gpustack.api.responses import StreamInterrupted, StreamingResponseWithStatusCode
from gpustack import envs
from gpustack.exporter.proxy_metrics import count_proxied_request
from gpustack.http_proxy.load_balancer import LoadBalancer
from gpustack.observability.tracing import current_inference_span, set_span_error
from gpustack.routes.model_common import build_category_conditions
from gpustack.schemas.audio import (
    AUDIO_SPEECH_ENDPOINTS,
    parse_audio_speech_characters,
)
from gpustack.schemas.images import IMAGE_GENERATION_ENDPOINTS, ImageRequestParams
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.videos import VIDEO_SYNC_ENDPOINTS, VideoRequestParams
from gpustack.schemas.models import Model, servable_instances, ModelInstance
from gpustack.server.cache import delete_cache_by_key
from gpustack.utils.model_instance_workers import (
    get_model_instance_workloads,
    model_instance_endpoints,
    maintenance_inference_path_unavailable,
)
from gpustack.schemas.model_routes import (
    FallbackStatusEnum,
    ModelRoute,
    ModelRouteTarget,
    MyModel,
    TargetStateEnum,
    effective_route_name,
)
from gpustack.schemas.principals import Principal, platform_principal_id
from gpustack.schemas.workers import Worker
from gpustack.routes.model_routes import (
    _model_route_grant_conditions,
    _my_model_visibility_sql,
)
from gpustack.server.replicas import cold_start
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, CurrentUserDep, TenantContextDep
from gpustack.server.services import (
    ModelInstanceService,
    ModelRouteService,
    ModelService,
    RouteTargetResolution,
    WorkerService,
    UserService,
)
from gpustack.server.worker_request import (
    GATE_HEADERS,
    filter_headers,
    get_worker_http_clients,
    is_event_stream,
    request_to_worker,
    stream_to_worker,
)
from gpustack.gateway.utils import (
    model_instance_prefix,
    openai_model_prefixes,
    router_header_key,
)

logger = logging.getLogger(__name__)

_STREAM_BOOL = TypeAdapter(bool)


# A worker that is down or unroutable fails the connect quickly; the total
# budget is for generation, which can legitimately run long. This bounds the
# socket the server itself opens: the worker's for a direct-mode worker, the
# local proxy listener's for a tunnel-mode one, whose connect through the
# tunnel has its own timeouts in the websocket proxy.
_WORKER_CONNECT_TIMEOUT = 10


def _proxy_timeout() -> aiohttp.ClientTimeout:
    return aiohttp.ClientTimeout(
        total=envs.PROXY_TIMEOUT, sock_connect=_WORKER_CONNECT_TIMEOUT
    )


async def _get_dispatch_worker(
    session: AsyncSession, worker_id: int
) -> Optional[Worker]:
    """Return the worker to dispatch to, with a current tunnel address.

    The cached worker can predate its tunnel reconnecting: the cache entry is
    dropped when the address is written, but a read that raced the write can
    put the old row back for the cache's whole TTL. A tunnel-mode worker
    without an address cannot be dispatched to at all, so that case is
    re-read from the database before it is treated as disconnected.

    The re-read is one attempt, in the request's own transaction: where that
    reads from a snapshot (REPEATABLE READ, the MySQL default) it can still
    miss an address committed after the transaction began. That request gets a
    503, and the next one sees the address.
    """
    service = WorkerService(session)
    worker = await service.get_by_id(worker_id)
    if (
        worker is None
        or getattr(worker, "proxy_mode", None) != ModelInstanceProxyModeEnum.TUNNEL
        or worker.proxy_address
    ):
        return worker
    fresh = await Worker.one_by_id(session, worker_id, refresh=True)
    if fresh is not None and fresh.proxy_address:
        await delete_cache_by_key(service.get_by_id, worker_id, sync_coordinator=False)
        session.expunge(fresh)
        return fresh
    return worker


load_balancer = LoadBalancer()

_MAX_INFLIGHT_MESSAGE = "max inflight requests reached, please retry later"
# Requests this process has in flight per (route target, model instance), for
# targets with ``max_running_requests`` only. Each Server replica counts its own.
_inflight_by_target: Dict[Tuple[Any, ...], int] = {}


class _TargetInflightLease:
    """Idempotent lease tracking one in-flight server-proxied request on an
    instance of a route target with ``max_running_requests`` configured."""

    __slots__ = ("_key", "_released")

    def __init__(self, key: Tuple[Any, ...]):
        self._key = key
        self._released = False
        _inflight_by_target[key] = _inflight_by_target.get(key, 0) + 1

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        remaining = _inflight_by_target.get(self._key, 1) - 1
        if remaining <= 0:
            _inflight_by_target.pop(self._key, None)
        else:
            _inflight_by_target[self._key] = remaining

    def __del__(self) -> None:
        self.release()


async def _reserve_instance(
    session: AsyncSession, model: Model, target: RouteTargetResolution
) -> Tuple[ModelInstance, Optional[_TargetInflightLease]]:
    """Pick an instance of the target and take one of its request slots.

    ``max_running_requests`` applies to each instance of a target, as it does at
    the gateway, where every endpoint of an instance is a candidate with its own
    limit. A target without a limit needs no slot.

    Raises:
        TooManyRequestsException: Every instance is at its limit.
        ServiceUnavailableException: No instance is running.
    """
    limit = getattr(target, "max_running_requests", None)
    if limit is None:
        instance = await get_running_instance(
            session, model, target.overridden_model_name
        )
        return instance, None

    def slot_key(instance: ModelInstance) -> Tuple[Any, ...]:
        return (target.target_id, target.model_id, instance.id)

    capacity: Dict[int, int] = {}

    def has_headroom(instance: ModelInstance, endpoint_count: int) -> bool:
        capacity[instance.id] = limit * endpoint_count
        return _inflight_by_target.get(slot_key(instance), 0) < capacity[instance.id]

    while True:
        instance = await get_running_instance(
            session, model, target.overridden_model_name, has_headroom=has_headroom
        )
        # Another request may have taken the last slot during the await. There is
        # none between this check and the lease.
        key = slot_key(instance)
        if _inflight_by_target.get(key, 0) < capacity[instance.id]:
            return instance, _TargetInflightLease(key)


async def _select_target(
    session: AsyncSession, route_targets: List[RouteTargetResolution]
) -> Tuple[
    RouteTargetResolution, Optional[ModelInstance], Optional[_TargetInflightLease]
]:
    """Draw a target, passing over those whose instances are all at their limit.

    Returns:
        The target, with the instance and the slot reserved on it. Both are None
        where the target has no limit or no running instance yet.
    """
    # Weighted target selection mirrors the Higress gateway path (ModelRouteTarget.weight).
    # random.choices raises on an all-zero weight vector, so fall back to uniform there.
    weighted = [t for t in route_targets if t.weight > 0]
    pool = weighted or list(await _without_starts(session, route_targets))
    while pool:
        if weighted:
            target = random.choices(pool, weights=[t.weight for t in pool], k=1)[0]
        else:
            target = random.choice(pool)
        if getattr(target, "max_running_requests", None) is None:
            return target, None, None
        model = await ModelService(session).get_by_id(target.model_id)
        if not model:
            return target, None, None
        try:
            instance, lease = await _reserve_instance(session, model, target)
        except TooManyRequestsException:
            pool.remove(target)
            continue
        except ServiceUnavailableException:
            # The caller decides whether the deployment starts for the request.
            return target, None, None
        return target, instance, lease
    raise TooManyRequestsException(
        message=_MAX_INFLIGHT_MESSAGE,
        is_openai_exception=True,
    )


def _target_resolution(target: ModelRouteTarget) -> RouteTargetResolution:
    return RouteTargetResolution(
        model_id=target.model_id,
        overridden_model_name=target.overridden_model_name,
        weight=target.weight,
        target_id=getattr(target, "id", None),
        max_running_requests=getattr(target, "max_running_requests", None),
    )


# Endpoints served by a dedicated server router (e.g. rerank.router), so the
# auto-registration must skip them to avoid duplicate /v1/<endpoint> registration.
# /videos is routed like an OpenAI model path on the gateway (see
# openai_model_prefixes) but has its own job router on the Server; /videos/sync
# stays on the generic model proxy.
_server_managed_elsewhere = {"/rerank", "/videos"}

# vLLM serves these at the worker root rather than under /v1. The gateway
# strips the version for both spellings; the direct worker proxy must do the
# same when it rebuilds the upstream path.
_root_model_endpoints = {
    prefix.lstrip("/")
    for route_prefix in openai_model_prefixes
    if route_prefix.strip_version
    for prefix in route_prefix.prefixes
}


def get_api_router() -> APIRouter:
    """Full OpenAI-compatible endpoint set, mounted at /v1."""
    router = APIRouter()
    router.add_api_route("/models", list_models, methods=["GET"])
    # Must come before the next route, which would match "/models/" with an empty id.
    router.add_api_route(
        "/models/", list_models, methods=["GET"], include_in_schema=False
    )
    router.add_api_route("/models/{model:path}", retrieve_model, methods=["GET"])
    for rp in openai_model_prefixes:
        for endpoint in rp.prefixes:
            if endpoint in _server_managed_elsewhere:
                continue
            router.add_api_route(endpoint, proxy_request_by_model, methods=["POST"])
    return router


def get_legacy_api_router() -> APIRouter:
    """Legacy subset, mounted at /v1-openai. Frozen — new endpoints go to /v1 only."""
    router = APIRouter()
    router.add_api_route("/models", list_models, methods=["GET"])
    for rp in openai_model_prefixes:
        if not rp.support_legacy:
            continue
        for endpoint in rp.prefixes:
            if endpoint in _server_managed_elsewhere:
                continue
            router.add_api_route(endpoint, proxy_request_by_model, methods=["POST"])
    return router


async def list_models(
    request: Request,
    user: CurrentUserDep,
    session: SessionDep,
    ctx: TenantContextDep,
    categories: List[str] = Query(
        [],
        description="Model categories to filter by.",
    ),
    with_meta: Optional[bool] = Query(
        None,
        description="Include model meta information.",
    ),
):
    target_class = ModelRoute if user.is_admin else MyModel
    statement = select(target_class).where(target_class.ready_targets > 0)
    if target_class == MyModel:
        # Non-admin users should only see their own private models when filtering by categories.
        statement = statement.where(target_class.user_id == user.id)
        # Apply the same Personal vs Org-act-as partition as
        # ``/v2/my-models``: otherwise the Playground happily lists
        # (and lets the user invoke) a model that the My Models page
        # — under the same view — has hidden. Org-mediated grants
        # surface only in the matching Org context; user/group
        # grants surface in Personal.
        vis = _my_model_visibility_sql(ctx)
        if vis is not None:
            statement = statement.where(vis)
    else:
        # Admin act-as: mirror what a member of the current Org would see
        # (own + PUBLIC/AUTHED + cross-tenant grants) rather than the whole
        # ModelRoute table. Admin "All" mode (no current_principal_id) yields
        # no conditions, so every ready route stays visible there.
        for condition in _model_route_grant_conditions(ctx):
            statement = statement.where(condition)

    if categories:
        conditions = build_category_conditions(session, target_class, categories)
        statement = statement.where(or_(*conditions))

    routes = (await session.exec(statement)).all()
    principal_by_id = await _prefetch_owner_principals(session, routes)
    models = [
        _route_to_oai_model(route, principal_by_id, with_meta) for route in routes
    ]
    api_key = getattr(request.state, "api_key", None)
    if api_key is not None and api_key.allowed_model_names:
        allowed_names = set(api_key.allowed_model_names)
        models = [model for model in models if model.id in allowed_names]
    return SyncPage[OAIModel](data=models, object="list")


async def retrieve_model(
    model: str,
    request: Request,
    user: CurrentUserDep,
    session: SessionDep,
    ctx: TenantContextDep,
) -> OAIModel:
    # Reads from list_models to apply the same access rules.
    page = await list_models(request, user, session, ctx, categories=[], with_meta=None)
    for oai_model in page.data:
        if oai_model.id == model:
            return oai_model
    raise NotFoundException(message="Model not found", is_openai_exception=True)


def _route_to_oai_model(
    route, principal_by_id: Dict[int, Principal], with_meta: Optional[bool]
) -> OAIModel:
    # Wrap the route name through ``effective_route_name`` so non-platform
    # owners get a `<name>/` prefix in the published id — this matches the
    # gateway's ingress dispatch.
    owner = (
        principal_by_id.get(route.owner_principal_id)
        if route.owner_principal_id
        else None
    )
    return OAIModel(
        id=effective_route_name(
            route.name,
            getattr(owner, "name", None),
            getattr(owner, "id", None) == platform_principal_id(),
        ),
        object="model",
        created=int(route.created_at.timestamp()),
        owned_by="gpustack",
        meta=route.meta if with_meta else None,
    )


async def _prefetch_owner_principals(
    session: AsyncSession, routes
) -> Dict[int, Principal]:
    """Bulk-load owner principals so each route's published id is
    owner-name-prefixed for non-platform owners. Empty when all routes
    belong to the platform Org."""
    principal_ids = {
        r.owner_principal_id for r in routes if r.owner_principal_id is not None
    }
    if not principal_ids:
        return {}
    rows = (
        await session.exec(select(Principal).where(Principal.id.in_(principal_ids)))
    ).all()
    return {p.id: p for p in rows}


async def _capture_image_request_params(
    request: Request, endpoint: str, body_json: Optional[Dict[str, Any]]
) -> None:
    """Keep the ``n`` and ``size`` of an image generation request for metering.

    Image usage is metered per image, which the response alone cannot always
    tell (streamed responses, ``size`` is only on the request).
    ``request.form()`` is cached by Starlette, so this re-read is free.

    Args:
        request: The inference request.
        endpoint: The OpenAI endpoint path after the ``v1`` prefix.
        body_json: The parsed JSON body, or ``None`` for a multipart request.
    """
    if endpoint not in IMAGE_GENERATION_ENDPOINTS:
        return
    request.state.image_request_params = ImageRequestParams.from_mapping(
        body_json if body_json is not None else await request.form()
    )


async def _refuse_stopped_route(
    session, model_name: str, has_active_primary: bool
) -> None:
    """Raise when the route's deployments were stopped on purpose.

    An ACTIVE 5xx fallback counts as a backup although it takes no normal
    traffic, so it keeps serving a route whose primaries were stopped.
    """
    if not cold_start.gate_installed():
        return
    route = await ModelRouteService(session).get_by_name(model_name)
    if route is None:
        return
    targets = await ModelRouteTarget.all_by_field(session, "route_id", route.id)
    has_backup = has_active_primary or any(
        _is_active_5xx_fallback(target) for target in targets
    )
    await cold_start.refuse_stopped_route(session, targets, has_backup=has_backup)


def _is_active_5xx_fallback(target: ModelRouteTarget) -> bool:
    """Whether a target can stand in for primaries that cannot serve."""
    return (
        target.model_id is not None
        and getattr(target, "deleted_at", None) is None
        and getattr(target, "state", None) == TargetStateEnum.ACTIVE
        and FallbackStatusEnum.ERROR_500
        in (getattr(target, "fallback_status_codes", None) or [])
    )


async def _attribute_unavailable_route(
    model_route_service: ModelRouteService, model_route: ModelRoute
) -> None:
    """Attribute an unavailable route when it has exactly one local model."""
    span = current_inference_span()
    if not span.is_recording() or getattr(model_route, "deleted_at", None) is not None:
        return

    try:
        model_ids = await model_route_service.get_live_target_model_ids(model_route.id)
    except Exception:
        logger.warning(
            "Failed to load targets for unavailable model route %s",
            model_route.id,
            exc_info=True,
        )
        return

    if len(model_ids) == 1 and model_ids[0] is not None:
        span.set_attribute("gpustack.model_id", model_ids[0])


async def _capture_video_request_params(
    request: Request, endpoint: str, body_json: Optional[Dict[str, Any]]
) -> None:
    """Keep duration, count, and raw dimensions of a sync video request for metering.

    ``POST /v1/videos/sync`` returns a raw binary ``video/mp4`` stream without
    JSON metadata, so metering reads the parameters captured here once the
    response finishes cleanly. ``request.form()`` is cached by Starlette.
    """
    if endpoint not in VIDEO_SYNC_ENDPOINTS:
        return
    request.state.video_request_params = VideoRequestParams.from_mapping(
        body_json if body_json is not None else await request.form()
    )


async def _capture_audio_request_params(
    request: Request,
    endpoint: str,
    body_json: Optional[Dict[str, Any]],
) -> None:
    """Keep the ``input`` character count of a TTS request for metering."""
    if endpoint not in AUDIO_SPEECH_ENDPOINTS:
        return
    params = body_json if body_json is not None else await request.form()
    request.state.audio_speech_characters = parse_audio_speech_characters(params)


def _worker_proxy_path(endpoint: str) -> str:
    return endpoint if endpoint in _root_model_endpoints else f"v1/{endpoint}"


async def proxy_request_by_model(
    request: Request,
    user: CurrentUserDep,
):
    """
    Proxy the request to the model instance that is running the model specified in the
    request body.

    Uses an inline session instead of SessionDep so the session is released
    after the initial lookups, preventing long-lived streaming inference
    responses from holding a database connection.
    """
    endpoint = re.sub(r"^.*/(?:v1|v1-openai)/", "", request.url.path).lstrip("/")
    model_name, stream, body_json, form_data = await parse_request_body(request)
    await _capture_image_request_params(request, endpoint, body_json)
    await _capture_video_request_params(request, endpoint, body_json)
    await _capture_audio_request_params(request, endpoint, body_json)

    target_lease: Optional[_TargetInflightLease] = None
    hand_off_to_stream = False
    try:
        async with async_session() as session:
            # Every caller is checked, including the benchmark proxy's worker
            # principal: `model_allowed_for_user` grants a worker only the routes
            # its own live route-mode benchmarks drive, so the proxy cannot reach
            # any other Org's models.
            if not await UserService(session).model_allowed_for_user(
                model_name=model_name,
                user_id=user.id,
                api_key=getattr(request.state, "api_key", None),
            ):
                raise NotFoundException(
                    message="Model not found",
                    is_openai_exception=True,
                )
            model_route_service = ModelRouteService(session)
            route_targets = await _targets_for_request(
                session, request, model_route_service, model_name
            )
            request.state.stream = stream
            target, instance, target_lease = await _select_target(
                session, route_targets
            )
            model = await ModelService(session).get_by_id(target.model_id)
            if not model:
                raise NotFoundException(
                    message="Model not found",
                    is_openai_exception=True,
                )
            request.state.model = model
            request.state.overridden_model_name = target.overridden_model_name
            span = current_inference_span()
            span.set_attribute("gpustack.model_id", model.id)

            # Resolve the route id so downstream middleware (usage recording) can
            # attribute the request to the route it entered through. The lookup
            # is @locked_cached so repeat hits within the same session are cheap.
            model_route = await model_route_service.get_by_name(model_name)
            request.state.model_route_id = model_route.id if model_route else None

            mutate_request(request, model_name, body_json, form_data)

            held = await _held_by_gate(
                session, request, model, endpoint, body_json, form_data
            )
            if held is not None:
                return held
            if instance is None:
                instance, target_lease = await _reserve_instance(session, model, target)
            instance, rank_endpoint = await _select_managed_endpoint(session, instance)
            span.set_attribute("gpustack.model_instance_id", instance.id)
            span.set_attribute("gpustack.model_instance_name", instance.name)
            lookup_worker_id = (
                rank_endpoint.worker_id if rank_endpoint else instance.worker_id
            )
            access = getattr(request.state, "inference_access", None)
            if access is not None:
                access.update(
                    model_route_id=request.state.model_route_id,
                    model_id=model.id,
                    model_instance_id=instance.id,
                    worker_id=lookup_worker_id,
                )
            worker: Worker = await _get_dispatch_worker(session, lookup_worker_id)
            if not worker or getattr(worker, "deleted_at", None) is not None:
                raise InternalServerErrorException(
                    message=f"Worker with ID {lookup_worker_id} not found",
                    is_openai_exception=True,
                )
        extra_headers = {
            router_header_key: (
                f"{rank_endpoint.registry_name}.static"
                if rank_endpoint
                else f"{model_instance_prefix(instance)}.static"
            ),
        }
        path = _worker_proxy_path(endpoint)
        logger.debug(
            "Proxying instance %s to Worker %s at %s:%s",
            instance.id,
            worker.id,
            worker.ip,
            rank_endpoint.port if rank_endpoint else instance.port,
        )

        try:
            headers, data = _prepare_proxy_request(
                request,
                body_json,
                form_data,
                extra_headers,
                add_stream_options=stream,
            )
            proxy_client, no_proxy_client = get_worker_http_clients(request.app.state)
            if stream:
                stream_gen = _counted_stream(
                    model.id,
                    instance.id,
                    _stream_response(
                        worker,
                        request.method,
                        path,
                        headers,
                        data,
                        proxy_client,
                        no_proxy_client,
                    ),
                    target_lease=target_lease,
                )
                response = StreamingResponseWithStatusCode(
                    stream_gen,
                    media_type="text/event-stream",
                )
                hand_off_to_stream = True
                return response
            else:
                # raise_on_error=False: a non-2xx here is an answer, not a transport
                # failure. The engine's own rejection (an unsupported parameter, a
                # malformed body) carries the status and message the caller needs,
                # and raising would flatten every 4xx into the 503 below. The
                # streaming branch forwards the same statuses for the same reason.
                with count_proxied_request(model.id, instance.id):
                    result = await _request_until_disconnect(
                        request,
                        request_to_worker(
                            worker=worker,
                            method=request.method,
                            path=path,
                            proxy_client=proxy_client,
                            no_proxy_client=no_proxy_client,
                            data=data,
                            headers=headers,
                            timeout=_proxy_timeout(),
                            raise_on_error=False,
                        ),
                    )
                return _worker_response(result)
        except HTTPException as exc:
            raise OpenAIAPIException(
                status_code=exc.status_code, reason="InvalidRequest", message=exc.detail
            ) from exc
        except asyncio.TimeoutError as e:
            error_message = f"Request to worker {worker.id} timed out"
            if str(e):
                error_message += f": {e}"
            raise GatewayTimeoutException(
                message=error_message,
                is_openai_exception=True,
            )
        except Exception as e:
            error_message = "An unexpected error occurred"
            if str(e):
                error_message += f": {e}"
            raise ServiceUnavailableException(
                message=error_message,
                is_openai_exception=True,
            )
    finally:
        if target_lease is not None and not hand_off_to_stream:
            target_lease.release()


def _worker_response(
    result: Optional[Tuple[aiohttp.ClientResponse, Optional[bytes]]],
) -> Response:
    if result is None:
        return Response(status_code=499)
    resp, body = result
    # aiohttp has decoded the body. Forward only end-to-end headers that
    # still describe the returned content and let Starlette set its length.
    return Response(
        status_code=resp.status,
        headers=_worker_response_headers(resp.headers),
        content=body,
    )


def _check_assistant_deployment(
    request: Request, targets: List[RouteTargetResolution]
) -> None:
    deployment_id = getattr(request.state, "assistant_deployment_id", None)
    if deployment_id is not None and any(
        target.model_id != deployment_id or target.overridden_model_name is not None
        for target in targets
    ):
        raise ServiceUnavailableException(
            message="The assistant deployment route has changed",
            is_openai_exception=True,
        )


async def _request_until_disconnect(
    request: Request,
    upstream: Coroutine[Any, Any, Tuple[aiohttp.ClientResponse, Optional[bytes]]],
) -> Optional[Tuple[aiohttp.ClientResponse, Optional[bytes]]]:
    # The inbound body has already been buffered, so receiving here cannot
    # consume upload data needed by the worker request.
    async def wait_for_disconnect() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    work = asyncio.create_task(upstream)
    watcher = asyncio.create_task(wait_for_disconnect())
    try:
        done, _ = await asyncio.wait(
            {work, watcher}, return_when=asyncio.FIRST_COMPLETED
        )
        if watcher in done:
            watcher.result()
            return None
        return work.result()
    finally:
        work.cancel()
        watcher.cancel()
        await asyncio.gather(work, watcher, return_exceptions=True)


async def parse_request_body(request: Request):
    model_name = None
    stream = False
    body_json = None
    form_data = None
    content_type = request.headers.get("content-type", "application/json").lower()

    if request.method == "GET":
        model_name = request.query_params.get("model")
    elif content_type.startswith("multipart/form-data"):
        form_data, model_name, stream = await parse_form_data(request)
    else:
        body_json, model_name, stream = await parse_json_body(request)

    if not model_name:
        raise BadRequestException(
            message="Missing 'model' field",
            is_openai_exception=True,
        )

    return model_name, stream, body_json, form_data


async def parse_form_data(request: Request) -> Tuple[aiohttp.FormData, str, bool]:
    try:
        form = await request.form()
        model_name = form.get("model")
        stream = to_bool(form.get("stream"))

        # Keep text-only multipart requests multipart: some inference engines
        # do not parse application/x-www-form-urlencoded request bodies.
        form_data = aiohttp.FormData(default_to_multipart=True)
        for key, value in form.multi_items():
            if isinstance(value, UploadFile):
                form_data.add_field(
                    key,
                    await value.read(),
                    filename=value.filename,
                    content_type=value.content_type,
                )
            else:
                form_data.add_field(key, value)

        return form_data, model_name, stream
    except Exception as e:
        raise BadRequestException(
            message=f"We could not parse the form body of your request: {e}",
            is_openai_exception=True,
        )


async def parse_json_body(request: Request):
    try:
        body_json = await request.json()
        model_name = body_json.get("model")
        stream = body_json.get("stream", False)
        if stream is None:
            # OpenAI clients can send null, but some engines require a boolean.
            stream = body_json["stream"] = False
        elif isinstance(stream, str):
            # Match the engine's boolean aliases when choosing the SSE relay.
            stream = body_json["stream"] = _STREAM_BOOL.validate_python(stream)
        return body_json, model_name, stream
    except Exception as e:
        raise BadRequestException(
            message=f"We could not parse the JSON body of your request: {e}",
            is_openai_exception=True,
        )


async def _proxy_endpoint_workers(session, instances):
    worker_ids = {
        worker_id
        for instance in instances
        for worker_id in (
            [endpoint.worker_id for endpoint in model_instance_endpoints(instance)]
            if get_model_instance_workloads(instance) is not None
            else [instance.worker_id]
        )
        if worker_id is not None
    }
    workers = await Worker.all_by_ids(session, worker_ids, refresh=True)
    return {worker.id: worker for worker in workers}


def _proxy_endpoints(instance, workers):
    endpoints = (
        model_instance_endpoints(instance)
        if get_model_instance_workloads(instance) is not None
        else [None]
    )
    available = []
    for endpoint in endpoints:
        worker = workers.get(endpoint.worker_id if endpoint else instance.worker_id)
        if (
            worker is None
            or worker.deleted_at is not None
            or (
                instance.cluster_id is not None
                and worker.cluster_id != instance.cluster_id
            )
        ):
            return []
        if maintenance_inference_path_unavailable(worker, via_worker_proxy=True):
            continue
        available.append(endpoint)
    return available


async def _select_managed_endpoint(session, instance):
    rank_endpoint = None
    if get_model_instance_workloads(instance) is not None:
        instance = await ModelInstance.one_by_id(session, instance.id, refresh=True)
        workers = await _proxy_endpoint_workers(session, [instance]) if instance else {}
        endpoints = _proxy_endpoints(instance, workers) if instance else []
        if not endpoints:
            raise ServiceUnavailableException(
                message="No running rank endpoints available",
                is_openai_exception=True,
            )
        rank_endpoint = random.choice(endpoints)
    return instance, rank_endpoint


def _prepare_proxy_request(
    request: Request,
    body_json: Optional[dict],
    form_data: Optional[aiohttp.FormData],
    extra_headers: Optional[dict] = None,
    add_stream_options: bool = False,
) -> Tuple[Dict[str, str], Optional[Union[bytes, aiohttp.FormData]]]:
    """
    Prepare headers and body for proxy requests.

    Returns (headers, data) tuple.
    """
    headers = filter_headers(
        request.headers,
        internal_inference=getattr(request.state, "internal_inference", False),
    )
    # Restore the server-assigned X-Request-Id if a client-supplied Connection
    # header nominated it as hop-by-hop, preserving correlation with worker spans.
    inference_request_id = getattr(request.state, "inference_request_id", None)
    if (
        inference_request_id
        and request.headers.get("x-request-id") == inference_request_id
        and not any(key.lower() == "x-request-id" for key in headers)
    ):
        headers["x-request-id"] = inference_request_id
    if extra_headers:
        headers.update(extra_headers)

    if add_stream_options and body_json and "stream_options" not in body_json:
        # Defaults to include usage.
        # TODO Record usage without client awareness.
        body_json["stream_options"] = {"include_usage": True}

    # Convert body to data
    data = (
        form_data
        if form_data
        else (json.dumps(body_json).encode() if body_json else None)
    )

    # When using data=bytes (instead of json=), aiohttp doesn't set Content-Type
    if body_json and not form_data:
        headers["Content-Type"] = "application/json"

    return headers, data


async def _counted_stream(
    model_id: int,
    instance_id: int,
    stream: AsyncGenerator[Tuple[Union[bytes, str], Dict[str, str], int], None],
    target_lease: Optional[_TargetInflightLease] = None,
) -> AsyncGenerator[Tuple[Union[bytes, str], Dict[str, str], int], None]:
    """Count a streamed request until its last chunk or the client's departure."""
    try:
        with count_proxied_request(model_id, instance_id):
            async with aclosing(stream) as chunks:
                async for chunk in chunks:
                    yield chunk
    finally:
        if target_lease is not None:
            target_lease.release()


async def _stream_response(
    worker: Worker,
    method: str,
    path: str,
    headers: Dict[str, str],
    data: Optional[Union[bytes, aiohttp.FormData]],
    proxy_client: aiohttp.ClientSession,
    no_proxy_client: aiohttp.ClientSession,
) -> AsyncGenerator[Tuple[Union[bytes, str], Dict[str, str], int], None]:
    """
    Stream response from worker. Yields (chunk, headers, status) tuples.

    An error after the first chunk ends an SSE response with an error event. Any
    other response, such as streamed audio, has no place for one, so the
    connection is closed instead.
    """
    yielded_any = False
    event_stream = True
    try:
        async with aclosing(
            stream_to_worker(
                worker=worker,
                method=method,
                path=path,
                proxy_client=proxy_client,
                no_proxy_client=no_proxy_client,
                data=data,
                headers=headers,
                timeout=_proxy_timeout(),
            )
        ) as upstream:
            async for chunk, resp_headers, resp_status in upstream:
                if not yielded_any:
                    event_stream = is_event_stream(
                        CIMultiDict(resp_headers).get("content-type")
                    )
                yielded_any = True
                yield chunk, _without_gate_headers(resp_headers), resp_status
    except aiohttp.ClientError as e:
        set_span_error(current_inference_span(), type(e).__name__)
        logger.error(f"Error streaming from worker {worker.id}: {e}", exc_info=True)
        if not event_stream:
            raise StreamInterrupted("Worker response interrupted") from e
        error_response = OpenAIAPIErrorResponse(
            error=OpenAIAPIError(
                message="Service unavailable. Please retry your requests after a brief wait.",
                code=status.HTTP_503_SERVICE_UNAVAILABLE,
                type="ServiceUnavailable",
            ),
        )
        yield _error_chunk(
            error_response, yielded_any
        ), {}, status.HTTP_503_SERVICE_UNAVAILABLE
    except Exception as e:
        set_span_error(current_inference_span(), type(e).__name__)
        logger.error(f"Error streaming from worker {worker.id}: {e}", exc_info=True)
        if not event_stream:
            raise StreamInterrupted("Worker response interrupted") from e
        error_response = OpenAIAPIErrorResponse(
            error=OpenAIAPIError(
                message="Internal server error.",
                code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                type="InternalServerError",
            ),
        )
        yield _error_chunk(
            error_response, yielded_any
        ), {}, status.HTTP_500_INTERNAL_SERVER_ERROR


def _error_chunk(error_response: OpenAIAPIErrorResponse, mid_stream: bool) -> str:
    """
    Render an error body for the streaming proxy. Once the SSE stream has
    started (mid_stream), the error must be sent as an SSE data event so the
    client keeps parsing; before any chunk is sent it is returned as raw JSON
    with an error status code.
    """
    error_json = error_response.model_dump_json()
    return f"data: {error_json}\n\n" if mid_stream else error_json


def _without_gate_headers(headers) -> Dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in GATE_HEADERS}


# Headers that describe the worker-to-server transfer of the body. They must be
# dropped when relaying the answer: aiohttp auto-decompresses, which strands a
# stale Content-Encoding and Content-Length on the decoded bytes, and the
# remaining two are hop-by-hop and belong to the server-to-worker leg only.
_EXCLUDED_WORKER_RESPONSE_HEADERS = frozenset(
    {
        "content-length",
        "content-encoding",
        "transfer-encoding",
        "connection",
        *GATE_HEADERS,
    }
)


def _worker_response_headers(headers) -> Dict[str, str]:
    """Worker response headers that are safe to relay to the caller as-is."""
    return {
        key: value
        for key, value in headers.items()
        if key.lower() not in _EXCLUDED_WORKER_RESPONSE_HEADERS
    }


async def _targets_for_request(
    session: AsyncSession,
    request: Request,
    model_route_service: ModelRouteService,
    model_name: str,
) -> List[RouteTargetResolution]:
    """The targets a request may be sent to, or the error that says why none."""
    route_targets = await model_route_service.resolve_route_targets(model_name)
    _check_assistant_deployment(request, route_targets)
    await _refuse_stopped_route(session, model_name, bool(route_targets))
    if not route_targets:
        route_targets = await _targets_of_unready_route(
            session, model_route_service, model_name
        )
        _check_assistant_deployment(request, route_targets)
    return route_targets


async def _targets_of_unready_route(
    session: AsyncSession, model_route_service: ModelRouteService, model_name: str
) -> List[RouteTargetResolution]:
    """The targets to serve a route none of whose targets is ACTIVE, or the
    error that says why there are none."""
    # resolve_route_targets filters on TargetStateEnum.ACTIVE, so an
    # empty result means either no such route or every target sitting
    # UNAVAILABLE because its model is not servable (any worker that
    # misses /healthz does that to every model on it; a group with a
    # role at zero ready members does it too). 404 would tell the
    # caller a deployed model is gone and not to retry, so split them.
    unready_route = await model_route_service.get_by_name(model_name)
    if unready_route is None:
        raise NotFoundException(
            message="Model not found",
            is_openai_exception=True,
        )
    targets = await ModelRouteTarget.all_by_fields(
        session, fields={"route_id": unready_route.id, "deleted_at": None}
    )
    primary_targets = [
        target
        for target in targets
        if not getattr(target, "fallback_status_codes", None)
    ]
    fallback_5xx_targets = [
        target
        for target in targets
        if FallbackStatusEnum.ERROR_500
        in (getattr(target, "fallback_status_codes", None) or [])
    ]
    route_targets = await _targets_serving_ahead_of_state(
        session, primary_targets
    ) or await _targets_to_start(session, primary_targets)
    if not route_targets and fallback_5xx_targets:
        active_fallbacks = [
            _target_resolution(target)
            for target in fallback_5xx_targets
            if _is_active_5xx_fallback(target)
        ]
        route_targets = active_fallbacks or await _targets_serving_ahead_of_state(
            session, fallback_5xx_targets
        )
    if not route_targets:
        await _attribute_unavailable_route(model_route_service, unready_route)
        raise ServiceUnavailableException(
            message="No running instances available",
            is_openai_exception=True,
        )
    return route_targets


async def _targets_to_start(
    session: AsyncSession, targets: List[ModelRouteTarget]
) -> List[RouteTargetResolution]:
    """The route's targets whose deployments start for a request, though the
    targets do not say so yet. A backup is not started."""
    if not cold_start.gate_installed():
        return []
    return [
        _target_resolution(target)
        for target in targets
        if target.model_id is not None
        and not target.fallback_status_codes
        and cold_start.takes_over(
            await ModelService(session).get_by_id(target.model_id)
        )
    ]


async def _without_starts(
    session: AsyncSession, targets: List[RouteTargetResolution]
) -> List[RouteTargetResolution]:
    """Those that serve already. Without weights none is started beside them."""
    if len(targets) < 2 or not cold_start.gate_installed():
        return targets
    models = ModelService(session)
    return [
        target
        for target in targets
        if not cold_start.takes_over(await models.get_by_id(target.model_id))
    ] or targets


async def _held_by_gate(
    session: AsyncSession,
    request: Request,
    model: Model,
    endpoint: str,
    body_json: Optional[dict],
    form_data: Optional[aiohttp.FormData],
) -> Optional[Response]:
    """Hand an admitted cold start to the independently running Activator.

    Returns:
        None where a replica serves, or nothing starts the deployment. Nor does a
        request that a limit may apply to, since only the gateway enforces those.
    """
    if (
        request.method != "POST"
        or getattr(request.state, "internal_inference", False)
        or getattr(request.state, "assistant_deployment_id", None) is not None
        or not cold_start.takes_over(model)
        or servable_instances(
            model, await ModelInstanceService(session).get_running_instances(model.id)
        )
    ):
        return None
    user = getattr(request.state, "user", None)
    api_key = getattr(request.state, "api_key", None)
    caller = cold_start.Caller(
        getattr(request.state, "model_route_id", None),
        user.id if user is not None else None,
        api_key.id if api_key is not None else None,
    )
    if await cold_start.is_limited(caller):
        return None
    if form_data is not None:
        parts = form_data()
        body, content_type = await parts.as_bytes(), parts.headers["Content-Type"]
    else:
        _, body = _prepare_proxy_request(
            request, body_json, None, add_stream_options=request.state.stream
        )
        content_type = "application/json"
    return cold_start.GateResponse(
        model.id, f"/{_worker_proxy_path(endpoint)}", body or b"", content_type, caller
    )


async def _targets_serving_ahead_of_state(
    session: AsyncSession, targets: List[ModelRouteTarget]
) -> List[RouteTargetResolution]:
    """The route's targets whose deployments already serve, though the
    targets do not say so yet.

    A target turns ACTIVE when a status pass over its deployment notices the
    first ready replica, and every Server learns of it a moment after that.
    A request that arrives in between -- often one the gateway hands here
    because it has no route for a new deployment yet -- would be told there is
    nothing running, while the replica it needs has been RUNNING for most of a
    second. Disaggregated groups are left out: their readiness is a property
    of the whole group, which only the status pass decides.
    """
    serving = []
    for target in targets:
        if target.model_id is None:
            continue
        model = await ModelService(session).get_by_id(target.model_id)
        if model is None or model.deleted_at is not None or model.roles:
            continue
        running = await ModelInstanceService(session).get_running_instances(model.id)
        if servable_instances(model, running):
            serving.append(_target_resolution(target))
    return serving


async def get_running_instance(
    session: AsyncSession,
    model: Model,
    overridden_model_name: Optional[str] = None,
    has_headroom: Optional[Callable[[ModelInstance, int], bool]] = None,
):
    """Pick a RUNNING instance, narrowing by ``mounted_loras`` when a
    LoRA ``overridden_model_name`` is given. The filter is needed
    because ``mounted_loras`` is a one-shot snapshot taken at STARTING
    and never hot-reloaded

    ``has_headroom`` is asked with each instance and its number of usable
    endpoints; 429 is raised when it accepts none of them.
    """
    running_instances = await ModelInstanceService(session).get_running_instances(
        model.id
    )
    # Narrow to the members that can answer a whole request. For a
    # disaggregated group that is the router alone: balancing across the group
    # does not fail, it answers most requests wrongly — a prefill returns after
    # one token and a decode runs without the prefix its KV was meant to carry,
    # both with a 200.
    running_instances = servable_instances(model, running_instances)
    if not running_instances:
        raise ServiceUnavailableException(
            message="No running instances available",
            is_openai_exception=True,
        )
    if overridden_model_name:
        running_instances = [
            inst
            for inst in running_instances
            if inst.mounted_loras
            and any(m.lora_name == overridden_model_name for m in inst.mounted_loras)
        ]
        if not running_instances:
            raise ServiceUnavailableException(
                message=(
                    f"No running instances with LoRA '{overridden_model_name}' mounted. "
                    f"Restart instances after updating lora_list to apply changes."
                ),
                is_openai_exception=True,
            )
    workers = await _proxy_endpoint_workers(session, running_instances)
    endpoint_counts = {
        instance.id: len(_proxy_endpoints(instance, workers))
        for instance in running_instances
    }
    running_instances = [
        instance for instance in running_instances if endpoint_counts[instance.id]
    ]
    if not running_instances:
        raise ServiceUnavailableException(
            message="No running instances available",
            is_openai_exception=True,
        )
    if has_headroom is not None:
        running_instances = [
            instance
            for instance in running_instances
            if has_headroom(instance, endpoint_counts[instance.id])
        ]
        if not running_instances:
            raise TooManyRequestsException(
                message=_MAX_INFLIGHT_MESSAGE,
                is_openai_exception=True,
            )
    return await load_balancer.get_instance(running_instances)


def mutate_request(
    request: Request,
    model_name: str,
    body_json: Optional[dict],
    form_data: Optional[aiohttp.FormData],
):
    model: Model = request.state.model
    override = getattr(request.state, "overridden_model_name", None) or model.name
    if model_name != override:
        if body_json is not None:
            body_json["model"] = override
        elif form_data is not None:
            form_data.add_field("model", override)
