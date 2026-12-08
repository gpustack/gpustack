import json
import re
import random
import asyncio
from contextlib import aclosing
from typing import Any, AsyncGenerator, Coroutine, List, Optional, Tuple, Union, Dict
import aiohttp
import logging

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from openai.types import Model as OAIModel
from openai.pagination import SyncPage
from sqlmodel import or_, select
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.datastructures import UploadFile
from gpustack_runtime.envs import to_bool

from gpustack.api.auth import (
    OptionalCaller,
    credentials_exception,
    inference_scope,
)
from gpustack.api.exceptions import (
    BadRequestException,
    NotFoundException,
    InternalServerErrorException,
    OpenAIAPIError,
    OpenAIAPIErrorResponse,
    OpenAIAPIException,
    ServiceUnavailableException,
    GatewayTimeoutException,
)
from gpustack.api.responses import StreamingResponseWithStatusCode
from gpustack.api.tenant import resolve_tenant_context
from gpustack import envs
from gpustack.config.config import get_global_config
from gpustack.http_proxy.load_balancer import LoadBalancer
from gpustack.observability.tracing import current_inference_span, set_span_error
from gpustack.routes.model_common import build_category_conditions
from gpustack.schemas.models import Model, servable_instances
from gpustack.utils.model_instance_workers import (
    get_model_instance_workloads,
    model_instance_endpoints,
    maintenance_inference_path_unavailable,
)
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    MyModel,
    effective_route_name,
)
from gpustack.schemas.principals import Principal, platform_principal_id
from gpustack.schemas.workers import Worker
from gpustack.routes.model_routes import (
    _model_route_grant_conditions,
    _my_model_visibility_sql,
)
from gpustack.server.db import async_session
from gpustack.server.deps import OptionalCallerDep, SessionDep
from gpustack.server.services import (
    ModelInstanceService,
    ModelRouteService,
    ModelService,
    RouteTargetResolution,
    WorkerService,
    UserService,
)
from gpustack.server.worker_request import request_to_worker, stream_to_worker
from gpustack.gateway.utils import (
    model_instance_prefix,
    openai_model_prefixes,
    router_header_key,
)

logger = logging.getLogger(__name__)

load_balancer = LoadBalancer()


# Endpoints served by a dedicated server router (e.g. rerank.router), so the
# auto-registration must skip them to avoid duplicate /v1/<endpoint> registration.
# /videos is routed like an OpenAI model path on the gateway (see
# openai_model_prefixes) but has its own job router on the Server; /videos/sync
# stays on the generic model proxy.
_server_managed_elsewhere = {"/rerank", "/videos"}


# NOTE: inference_router has no router-level authentication dependency. Any new
# endpoint registered on get_api_router() or get_legacy_api_router() MUST call
# authorize_inference_request (or reuse proxy_request_by_model / list_models);
# otherwise it will be exposed without authentication.
def get_api_router() -> APIRouter:
    """Full OpenAI-compatible endpoint set, mounted at /v1."""
    router = APIRouter()
    router.add_api_route("/models", list_models, methods=["GET"])
    for rp in openai_model_prefixes:
        for endpoint in rp.prefixes:
            if endpoint in _server_managed_elsewhere:
                continue
            router.add_api_route(endpoint, proxy_request_by_model, methods=["POST"])
    return router


# NOTE: Frozen legacy surface. Any endpoint here MUST also go through
# authorize_inference_request or reuse proxy_request_by_model / list_models.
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


def _is_openai_public_access_enabled(request: Request) -> bool:
    app = getattr(request, "app", None)
    state = getattr(app, "state", None) if app is not None else None
    cfg = getattr(state, "server_config", None) if state is not None else None
    if cfg is None:
        cfg = get_global_config()
    if cfg is None:
        return False
    return bool(getattr(cfg, "openai_public_access", False))


async def authorize_inference_request(
    request: Request,
    session: AsyncSession,
    caller: OptionalCaller,
    model_name: str,
    route: Optional[ModelRoute],
    public_access_enabled: bool,
    internal_inference: bool = False,
) -> None:
    """Authorize a model-inference call against route policy and caller identity."""
    if route is None:
        if caller.user is None:
            raise caller.error or credentials_exception()
        inference_scope(request, caller.user)
        raise NotFoundException(
            message="Model not found",
            is_openai_exception=True,
        )

    public_bypass = (
        public_access_enabled
        and getattr(route, "access_policy", None) == AccessPolicyEnum.PUBLIC
    )
    if public_bypass:
        if caller.user is None and caller.has_credentials:
            logger.debug(
                "Ignoring invalid credentials for public model route %r: %s",
                model_name,
                getattr(caller.error, "message", "unauthorized"),
            )
        return

    if caller.user is None:
        raise caller.error or credentials_exception()

    inference_scope(request, caller.user)
    if not internal_inference and not (
        await UserService(session).model_allowed_for_user(
            model_name=model_name,
            user_id=caller.user.id,
            api_key=caller.api_key,
        )
    ):
        raise NotFoundException(
            message="Model not found",
            is_openai_exception=True,
        )


async def _list_public_models(
    session: AsyncSession,
    categories: List[str],
    with_meta: Optional[bool],
) -> SyncPage[OAIModel]:
    statement = select(ModelRoute).where(
        ModelRoute.ready_targets > 0,
        ModelRoute.access_policy == AccessPolicyEnum.PUBLIC,
        ModelRoute.deleted_at.is_(None),
    )
    if categories:
        conditions = build_category_conditions(session, ModelRoute, categories)
        statement = statement.where(or_(*conditions))

    routes = (await session.exec(statement)).all()
    principal_by_id = await _prefetch_owner_principals(session, routes)
    models = [
        _route_to_oai_model(route, principal_by_id, with_meta) for route in routes
    ]
    return SyncPage[OAIModel](data=models, object="list")


async def _list_authenticated_models(
    request: Request,
    session: AsyncSession,
    caller: OptionalCaller,
    categories: List[str],
    with_meta: Optional[bool],
) -> SyncPage[OAIModel]:
    user = caller.user
    inference_scope(request, user)
    headers = getattr(request, "headers", None)
    org_header = headers.get("x-organization-id") if headers is not None else None
    ctx = await resolve_tenant_context(
        request,
        user,
        x_organization_id=org_header,
        session=session,
    )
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
    api_key = caller.api_key or getattr(request.state, "api_key", None)
    if api_key is not None and api_key.allowed_model_names:
        allowed_names = set(api_key.allowed_model_names)
        models = [model for model in models if model.id in allowed_names]
    return SyncPage[OAIModel](data=models, object="list")


async def list_models(
    request: Request,
    caller: OptionalCallerDep,
    session: SessionDep,
    categories: List[str] = Query(
        [],
        description="Model categories to filter by.",
    ),
    with_meta: Optional[bool] = Query(
        None,
        description="Include model meta information.",
    ),
):
    public_access_enabled = _is_openai_public_access_enabled(request)
    if caller.user is None:
        if not public_access_enabled or caller.has_credentials:
            raise caller.error or credentials_exception()
        return await _list_public_models(session, categories, with_meta)
    return await _list_authenticated_models(
        request, session, caller, categories, with_meta
    )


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


async def _parse_model_request_body(request: Request, caller: OptionalCaller):
    try:
        return await parse_request_body(request)
    except BadRequestException:
        if caller.user is None:
            raise caller.error or credentials_exception()
        raise


async def proxy_request_by_model(
    request: Request,
    caller: OptionalCallerDep,
):
    """
    Proxy the request to the model instance that is running the model specified in the
    request body.

    Uses an inline session instead of SessionDep so the session is released
    after the initial lookups, preventing long-lived streaming inference
    responses from holding a database connection.
    """
    public_access_enabled = _is_openai_public_access_enabled(request)
    if not public_access_enabled and caller.user is None:
        raise caller.error or credentials_exception()

    endpoint = re.sub(r"^.*/(?:v1|v1-openai)/", "", request.url.path)
    model_name, stream, body_json, form_data = await _parse_model_request_body(
        request, caller
    )

    async with async_session() as session:
        model_route_service = ModelRouteService(session)
        model_route = await model_route_service.get_by_name(model_name)
        await authorize_inference_request(
            request=request,
            session=session,
            caller=caller,
            model_name=model_name,
            route=model_route,
            public_access_enabled=public_access_enabled,
            internal_inference=bool(
                getattr(request.state, "internal_inference", False)
            ),
        )
        route_targets: List[RouteTargetResolution] = (
            await model_route_service.resolve_route_targets(model_name)
        )
        if not route_targets:
            # resolve_route_targets filters on TargetStateEnum.ACTIVE, so an
            # empty result means either no such route or every target sitting
            # UNAVAILABLE because its model is not servable (any worker that
            # misses /healthz does that to every model on it; a group with a
            # role at zero ready members does it too). 404 would tell the
            # caller a deployed model is gone and not to retry, so split them.
            if model_route is None:
                raise NotFoundException(
                    message="Model not found",
                    is_openai_exception=True,
                )
            raise ServiceUnavailableException(
                message="No running instances available",
                is_openai_exception=True,
            )
        request.state.stream = stream
        # Weighted target selection mirrors the Higress gateway path (ModelRouteTarget.weight).
        # random.choices raises on an all-zero weight vector, so fall back to uniform there.
        target_weights = [t.weight for t in route_targets]
        if sum(target_weights) > 0:
            target = random.choices(route_targets, weights=target_weights, k=1)[0]
        else:
            target = random.choice(route_targets)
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

        # Attribute the request to the route resolved above.
        request.state.model_route_id = model_route.id if model_route else None

        mutate_request(request, model_name, body_json, form_data)

        instance = await get_running_instance(
            session, model, target.overridden_model_name
        )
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
        worker: Worker = await WorkerService(session).get_by_id(lookup_worker_id)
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
    path = f"v1/{endpoint}"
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
        if stream:
            return StreamingResponseWithStatusCode(
                _stream_response(
                    worker,
                    request.method,
                    path,
                    headers,
                    data,
                    request.app.state.http_client,
                    request.app.state.http_client_no_proxy,
                ),
                media_type="text/event-stream",
            )
        else:
            # raise_on_error=False: a non-2xx here is an answer, not a transport
            # failure. The engine's own rejection (an unsupported parameter, a
            # malformed body) carries the status and message the caller needs,
            # and raising would flatten every 4xx into the 503 below. The
            # streaming branch forwards the same statuses for the same reason.
            result = await _request_until_disconnect(
                request,
                request_to_worker(
                    worker=worker,
                    method=request.method,
                    path=path,
                    proxy_client=request.app.state.http_client,
                    no_proxy_client=request.app.state.http_client_no_proxy,
                    data=data,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=envs.PROXY_TIMEOUT),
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
        from gpustack.schemas.models import ModelInstance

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
    """
    yielded_any = False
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
                timeout=aiohttp.ClientTimeout(total=envs.PROXY_TIMEOUT),
            )
        ) as upstream:
            async for chunk, resp_headers, resp_status in upstream:
                yielded_any = True
                yield chunk, resp_headers, resp_status
    except aiohttp.ClientError as e:
        set_span_error(current_inference_span(), type(e).__name__)
        logger.error(f"Error streaming from worker {worker.id}: {e}", exc_info=True)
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


def filter_headers(headers, *, internal_inference: bool = False):
    excluded = {
        "content-length",
        "host",
        "content-type",
        "transfer-encoding",
        "authorization",
    }
    if not internal_inference:
        # The Worker leg gets its trace context from the platform.
        excluded.update(("traceparent", "tracestate", "x-gpustack-request-id"))
    return {key: value for key, value in headers.items() if key.lower() not in excluded}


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
    }
)


def _worker_response_headers(headers) -> Dict[str, str]:
    """Worker response headers that are safe to relay to the caller as-is."""
    return {
        key: value
        for key, value in headers.items()
        if key.lower() not in _EXCLUDED_WORKER_RESPONSE_HEADERS
    }


async def get_running_instance(
    session: AsyncSession,
    model: Model,
    overridden_model_name: Optional[str] = None,
):
    """Pick a RUNNING instance, narrowing by ``mounted_loras`` when a
    LoRA ``overridden_model_name`` is given. The filter is needed
    because ``mounted_loras`` is a one-shot snapshot taken at STARTING
    and never hot-reloaded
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
    running_instances = [
        instance
        for instance in running_instances
        if _proxy_endpoints(instance, workers)
    ]
    if not running_instances:
        raise ServiceUnavailableException(
            message="No running instances available",
            is_openai_exception=True,
        )
    return await load_balancer.get_instance(running_instances)


def mutate_request(
    request: Request,
    model_name: str,
    body_json: Optional[dict],
    form_data: Optional[aiohttp.FormData],
):
    path = request.url.path
    model: Model = request.state.model
    if (
        path == "/v1/rerank"
        and body_json
        and model.env
        and model.env.get("GPUSTACK_APPLY_QWEN3_RERANKER_TEMPLATES", False)
    ):
        apply_qwen3_reranker_templates(body_json)

    override = getattr(request.state, "overridden_model_name", None) or model.name
    if model_name != override:
        if body_json is not None:
            body_json["model"] = override
        elif form_data is not None:
            form_data.add_field("model", override)


def apply_qwen3_reranker_templates(body_json: dict):
    """
    Apply Qwen3 reranker templates to the request body.
    See instructions in https://huggingface.co/Qwen/Qwen3-Reranker-0.6B.
    Note: Once vLLM supports built-in template rendering for this model, this can be removed.
    """
    prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    query_template = "{prefix}<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n"
    document_template = "<Document>: {doc}{suffix}"
    if "query" in body_json and "documents" in body_json:
        query = body_json["query"]
        documents = body_json["documents"]
        body_json["query"] = query_template.format(prefix=prefix, query=query)
        body_json["documents"] = [
            document_template.format(doc=doc, suffix=suffix) for doc in documents
        ]
