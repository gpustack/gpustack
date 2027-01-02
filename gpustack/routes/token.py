import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, Annotated, Tuple
from cachetools import LRUCache
from fastapi.security import HTTPAuthorizationCredentials
from fastapi import APIRouter, Request, Response, Depends
from sqlmodel.ext.asyncio.session import AsyncSession
from gpustack.api.exceptions import (
    NotFoundException,
    ForbiddenException,
    UnauthorizedException,
    BadRequestException,
)
from gpustack.server.services import (
    APIKeyService,
    ModelRouteService,
    UserService,
)
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.users import User
from gpustack.schemas.models import AccessPolicyEnum
from gpustack.server.deps import SessionDep
from gpustack.api.auth import (
    api_key_header_auth,
    basic_auth,
    cookie_auth,
    bearer_auth,
    authenticate_gateway_asserted_identity,
    authenticate_request,
    credentials_exception,
    gateway_token_auth,
    inference_scope,
    is_policy_rejection,
    verify_worker_token,
    GATEWAY_API_KEY_ID_HEADER,
    GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
    GATEWAY_ASSERTED_KEY_REF_HEADER,
    GATEWAY_DOWNSTREAM_CONN_HEADER,
    GATEWAY_REQUEST_PRIORITY_HEADER,
    GATEWAY_ROUTE_NAME_HEADER,
    SESSION_COOKIE_NAME,
)
from gpustack.security import (
    JWTManager,
    AUTH_CACHE_HEADER,
    is_legacy_token_access_key,
    is_valid_format,
    parse_hyphen_uuid,
)
from gpustack.schemas.principals import resolve_request_priority
from gpustack.schemas.request_priority_classes import request_priority_class_values
from gpustack.server.edge_auth import (
    Decision,
    EdgeAuthContext,
    EdgeAuthFamily,
    PathMatch,
    ResourceRef,
    RouteMatch,
    collect_plugin_edge_auth_families,
    route_name_leaf,
    select_family_by_path,
    select_family_by_route_name,
)
from gpustack.server.gateway_auth_reconciler import gateway_ref_indexable

logger = logging.getLogger(__name__)

router = APIRouter()

# Naming contract shared with the ext-auth Wasm plugin's ``config.go``
# constants (``modelRouteIngressPrefix``, ``modelRouteFallbackSuffix``,
# ``modelRouteSuffix``) and ``gpustack.gateway.utils.model_route_ingress_name``.
MODEL_ROUTE_FAMILY_NAME = "model_route"
MODEL_ROUTE_RESOURCE_KIND = "model_route"
MODEL_ROUTE_INGRESS_PREFIX = "ai-route-route-"
MODEL_ROUTE_FALLBACK_SUFFIX = ".fallback.internal"
MODEL_ROUTE_SUFFIX = ".internal"
_MAX_ROUTE_ID = 2**31 - 1

# Bounded set of unparsable route names already logged at DEBUG so repeated
# malformed headers do not flood logs or grow memory unboundedly.
_logged_unparsable_route_names: LRUCache = LRUCache(maxsize=1024)


# DO NOT make these module-level singletons — see issue #5121. Raising the
# same instance repeatedly keeps every prior call-stack alive on the
# instance's ``__traceback__`` (the instance lives forever as a module
# attribute), retaining every ``frame.f_locals`` (Request, AsyncSession,
# user, api_key, ...) and burning ~30 KB per request. Always raise a freshly
# constructed instance instead.
def model_name_missing_exception() -> BadRequestException:
    return BadRequestException(
        message="Missing 'model' field",
        is_openai_exception=True,
    )


def model_not_found_exception() -> NotFoundException:
    return NotFoundException(
        message="Model not found",
        is_openai_exception=True,
    )


def _build_consumer(access_key: Optional[str], user: User) -> str:
    """The caller identity that travels upstream as ``X-Mse-Consumer``.

    Single definition on purpose: the gateway plugin rebuilds this string
    locally for PUBLIC routes, where it never calls this endpoint at all, and
    the two must agree byte for byte or access-log attribution and the
    rate-limit consumer dimension silently drift apart.

    Cookie/basic identities and deployment tokens have no public access key.
    Omit their internal marker so logs and rate limits identify them by user.
    """
    if is_legacy_token_access_key(access_key):
        return f"gpustack-{user.id}"
    return f"{access_key}.gpustack-{user.id}"


def _priority_headers(priority: Optional[int]) -> dict:
    """The response headers carrying ``priority``, empty when there is none.

    Absent rather than ``0``: the gateway treats a header that is present as
    the caller's configured priority, and ``0`` is one of those -- a caller
    with no priority stays on the engine's own baseline instead.
    """
    if priority is None:
        return {}
    return {GATEWAY_REQUEST_PRIORITY_HEADER: str(priority)}


def _api_key_id_header(api_key: Optional[ApiKey]) -> dict:
    """The response header naming the key the caller was authenticated as.

    Only for a key. A cookie session and an anonymous caller have none, and a
    deployment token is a key row whose consumer names the user alone -- its
    id means nothing to a usage report, so it answers without the header the
    same way it answers without a key ref. The in-memory server-token
    principal has no row and so no id.
    """
    if (
        api_key is None
        or api_key.id is None
        or is_legacy_token_access_key(api_key.access_key)
    ):
        return {}
    return {GATEWAY_API_KEY_ID_HEADER: str(api_key.id)}


def _granted_class_id(api_key) -> Optional[int]:
    """The class this key names, or None when it inherits its owner's.

    A request that carried no key -- a cookie session, or anonymous on a
    PUBLIC route -- has no class of its own to read.
    """
    return None if api_key is None else api_key.request_priority_class_id


async def _caller_priority(session, user, api_key) -> Optional[int]:
    """The priority the caller's request runs with.

    The key's class and the user's are looked up together: two ids out of a
    small table, once per request, so that a class re-valued by an
    administrator takes effect on the next request rather than on the next
    restart.
    """
    if user is None:
        return None
    if api_key is None:
        # No key, so no key policy to apply: a cookie session or a Basic
        # credential runs at the user's class, not at the baseline a CEILING
        # key would start from.
        user_class_id = getattr(user, "request_priority_class_id", None)
        values = await request_priority_class_values(session, [user_class_id])
        return values.get(user_class_id)
    key_class_id = _granted_class_id(api_key)
    user_class_id = getattr(user, "request_priority_class_id", None)
    values = await request_priority_class_values(session, [key_class_id, user_class_id])
    return resolve_request_priority(
        values.get(key_class_id),
        values.get(user_class_id),
        getattr(user, "request_priority_policy", None),
    )


async def _marker_caller(
    session: object, marker: dict
) -> Tuple[Optional[int], Optional[ApiKey]]:
    """``(priority, key)`` for the caller a verified marker names, as of now.

    A marker carries the caller's priority as it was when the marker was
    minted, while the bound is enforced when each request runs: a class
    lowered or re-valued since the mint must not ride the marker for the
    rest of its five minutes, and a class granted after it takes effect on
    the next request rather than on the marker's expiry. Callers with a
    gateway table entry read the live value there; the caller without one
    arrives here, where the marker's identity has just been checked against
    the model and the connection it was minted on, and the caller's own
    rows are read with it.

    The answer is the caller's current standing, and a caller without
    current standing answers as nothing rather than as the snapshot: a
    deleted or inactive user, a key that is revoked or past its
    ``expires_at`` -- judged as ``authenticate_gateway_asserted_identity``
    judges them -- and a consumer the marker does not spell a caller by. A
    cookie session or a Basic credential names no key in the consumer at
    all, and runs at the user's class, as it does on any other request.

    The key is read by the row id the marker carries, not by the access key
    alone: access keys are not history, and a key deleted and recreated
    under the same one belongs to someone else. A marker from before the
    binding -- a rolling upgrade -- falls back to the access-key read,
    checked to name the marker's own user. The row comes back with the
    priority so the hit can name the key exactly as a fresh authentication
    does; a caller without current standing answers ``(None, None)``.
    """
    consumer = marker.get("consumer")
    if not isinstance(consumer, str):
        return None, None
    access_key, _, tail = consumer.rpartition(".")
    if not tail.startswith("gpustack-"):
        return None, None
    user_id = tail[len("gpustack-") :]
    if not user_id.isdigit():
        return None, None
    # Direct unit-test callers may pass lightweight session/service stubs;
    # dispatch through cached services whenever a real AsyncSession is active.
    user_service = UserService(session) if isinstance(session, AsyncSession) else None
    key_service = APIKeyService(session) if isinstance(session, AsyncSession) else None
    user = (
        await user_service.get_by_id(int(user_id))
        if user_service is not None and hasattr(user_service, "get_by_id")
        else await User.one_by_id(session, int(user_id))
    )
    if user is None or not user.is_active:
        return None, None
    api_key = None
    if access_key:
        key_id = marker.get("key")
        if isinstance(key_id, int):
            api_key = (
                await key_service.get_by_id(key_id)
                if key_service is not None and hasattr(key_service, "get_by_id")
                else await ApiKey.one_by_id(session, key_id)
            )
            # The row behind the id must still be the key the marker was
            # minted for: same access key, same owner.
            if (
                api_key is None
                or api_key.access_key != access_key
                or api_key.user_id != user.id
            ):
                return None, None
        else:
            api_key = (
                await key_service.get_by_access_key(access_key)
                if key_service is not None and hasattr(key_service, "get_by_access_key")
                else await ApiKey.one_by_fields(session, {"access_key": access_key})
            )
            if api_key is None or api_key.user_id != user.id:
                return None, None
        if api_key.deleted_at is not None or (
            api_key.expires_at is not None
            and api_key.expires_at <= datetime.now(timezone.utc)
        ):
            return None, None
    return await _caller_priority(session, user, api_key), api_key


async def _resolve_caller(
    request: Request, session: SessionDep
) -> Tuple[Optional[User], Optional[ApiKey], str, bool]:
    """Who is calling, in the two shapes this endpoint now accepts.

    Form B first: the gateway verified the credential itself and asserts the
    identity, so there is nothing to authenticate here and the request carries
    no credential at all. Everything the gateway cannot verify locally arrives
    as form A, which is the original path, unchanged.

    Failing to identify the caller is not an error -- a PUBLIC route serves
    anonymous requests -- so the unauthenticated outcome is a None user with the
    ``'none'`` consumer, and the policy check downstream decides.

    Returns ``(user, api_key, consumer, identity_asserted)``.
    """
    user, api_key = await authenticate_gateway_asserted_identity(request, session)
    if user is not None:
        return (
            user,
            api_key,
            _build_consumer(getattr(api_key, "access_key", None), user),
            True,
        )

    cookie_token = await cookie_auth(request)
    x_api_key = await api_key_header_auth(request)
    try:
        user = await authenticate_request(
            request=request,
            basic_credentials=await basic_auth(request),
            bearer_token=await bearer_auth(request),
            x_api_key=x_api_key,
            cookie_token=cookie_token,
            session=session,
        )
    except UnauthorizedException as e:
        if is_policy_rejection(e):
            # A hook denied an authenticated request with a 401. Kept apart
            # from the anonymous fallback below: serving the request anyway
            # would turn a policy denial into anonymous success.
            raise
        logger.debug("Unauthenticated request to server token-auth endpoint")
        return None, None, "none", False
    except Exception as e:
        logger.error(f"Error during authentication: {e}")
        raise e
    api_key = getattr(request.state, "api_key", None)
    return (
        user,
        api_key,
        _build_consumer(getattr(api_key, "access_key", None), user),
        False,
    )


def parse_model_route_resource(route_name: str) -> Optional[ResourceRef]:
    """Parse an Envoy model-route name into ``ResourceRef("model_route", id)``.

    Mirrors the ext-auth plugin's route-name parser (``config.go``
    ``modelRouteIngressPrefix``, ``modelRouteFallbackSuffix``,
    ``modelRouteSuffix``): takes the leaf after the last ``/``, requires
    ``ai-route-route-``, strips ``.fallback.internal`` then ``.internal``, and
    parses a positive 32-bit integer id. Returns ``None`` for anything else.
    """
    leaf = route_name_leaf(route_name)
    if not leaf.startswith(MODEL_ROUTE_INGRESS_PREFIX):
        return None
    body = leaf[len(MODEL_ROUTE_INGRESS_PREFIX) :]
    if body.endswith(MODEL_ROUTE_FALLBACK_SUFFIX):
        body = body[: -len(MODEL_ROUTE_FALLBACK_SUFFIX)]
    elif body.endswith(MODEL_ROUTE_SUFFIX):
        body = body[: -len(MODEL_ROUTE_SUFFIX)]
    else:
        return None
    if not body or not body.isascii() or not body.isdigit():
        return None
    route_id = int(body)
    if route_id <= 0 or route_id > _MAX_ROUTE_ID:
        return None
    return ResourceRef(kind=MODEL_ROUTE_RESOURCE_KIND, id=route_id)


async def _evaluate_model_route_policy(
    request: Request,
    session: SessionDep,
    user: Optional[User],
    api_key: Optional[ApiKey],
    consumer: str,
    policy: AccessPolicyEnum,
    model_name: str,
) -> Decision:
    if user is None:
        if policy == AccessPolicyEnum.PUBLIC:
            return Decision(
                allowed=True,
                consumer=consumer,
                priority=None,
                anonymous=True,
                cacheable=True,
            )
        logger.debug(
            "Unauthenticated request to access model %s with policy %s",
            model_name,
            policy,
        )
        return Decision(
            allowed=False,
            anonymous=False,
            reason=f"Authentication required for model {model_name}",
        )

    if policy != AccessPolicyEnum.PUBLIC:
        try:
            # inference_scope raises if the API key lacks inference permission.
            await inference_scope(request, user)
        except ForbiddenException as e:
            return Decision(allowed=False, reason=e.message)
        if not await UserService(session).model_allowed_for_user(
            model_name=model_name,
            user_id=user.id,
            api_key=api_key,
        ):
            return Decision(
                allowed=False,
                reason=f"Not allowed to access model {model_name}",
            )

    # The caller's inference request priority, for the gateway to hand to
    # ai-proxy. Published on every answer for an identified caller, table
    # entry or not: a key awaiting its digest has no entry to read from.
    priority = await _caller_priority(session, user, api_key)
    return Decision(
        allowed=True,
        consumer=consumer,
        priority=priority,
        anonymous=(policy == AccessPolicyEnum.PUBLIC),
        cacheable=True,
    )


async def _authorize_model_route(ctx: EdgeAuthContext) -> Decision:
    """Built-in ``model_route`` family authorizer keyed by route id."""
    if not isinstance(ctx.resource.id, int):
        raise (
            credentials_exception() if ctx.user is None else model_not_found_exception()
        )
    info = await ModelRouteService(session=ctx.session).get_model_auth_info_by_id(
        ctx.resource.id
    )
    if info is None:
        raise (
            credentials_exception() if ctx.user is None else model_not_found_exception()
        )
    policy, model_name = info
    consumer = (
        "none"
        if ctx.user is None
        else _build_consumer(getattr(ctx.api_key, "access_key", None), ctx.user)
    )
    return await _evaluate_model_route_policy(
        request=ctx.request,
        session=ctx.session,
        user=ctx.user,
        api_key=ctx.api_key,
        consumer=consumer,
        policy=policy,
        model_name=model_name,
    )


async def _authorize_legacy_model_route(
    request: Request,
    session: SessionDep,
    user: Optional[User],
    api_key: Optional[ApiKey],
    consumer: str,
) -> Tuple[Decision, str]:
    """Legacy model-name authorization path when no route-name family matches."""
    model_name = request.headers.get("x-higress-llm-model")
    if model_name is None or model_name == "":
        logger.debug(
            "Missing x-higress-llm-model header for token authentication",
        )
        raise (
            credentials_exception() if user is None else model_name_missing_exception()
        )
    pair = await ModelRouteService(session=session).get_model_auth_info_by_name(
        model_name
    )
    if pair is None:
        raise credentials_exception() if user is None else model_not_found_exception()
    policy = pair[0]
    decision = await _evaluate_model_route_policy(
        request=request,
        session=session,
        user=user,
        api_key=api_key,
        consumer=consumer,
        policy=policy,
        model_name=model_name,
    )
    return decision, model_name


MODEL_ROUTE_FAMILY = EdgeAuthFamily(
    name=MODEL_ROUTE_FAMILY_NAME,
    route_match=RouteMatch(
        regexes=(rf"^(?:[^/]+/)?{MODEL_ROUTE_INGRESS_PREFIX}",),
        prefixes=(MODEL_ROUTE_INGRESS_PREFIX,),
    ),
    path_match=PathMatch(),
    parse_resource=parse_model_route_resource,
    authorize=_authorize_model_route,
)


def _extract_raw_path(request: Request) -> str:
    for header in (
        "x-envoy-original-path",
        "x-original-uri",
        "x-forwarded-uri",
        "x-gpustack-original-path",
    ):
        value = request.headers.get(header)
        if value:
            return value.split("?", 1)[0]
    url = getattr(request, "url", None)
    return getattr(url, "path", "") or ""


def _resolve_edge_auth_target(
    request: Request,
) -> Tuple[Optional[EdgeAuthFamily], Optional[ResourceRef], str]:
    """Resolve ``(family, resource, raw_path)`` from the request headers."""
    raw_path = _extract_raw_path(request)
    route_name = request.headers.get(GATEWAY_ROUTE_NAME_HEADER)
    families = [MODEL_ROUTE_FAMILY, *collect_plugin_edge_auth_families(request)]
    if route_name:
        family = select_family_by_route_name(families, route_name)
        if family is None:
            return None, None, raw_path
        resource = family.parse_resource(route_name)
        if resource is None:
            if route_name not in _logged_unparsable_route_names:
                _logged_unparsable_route_names[route_name] = True
                logger.debug(
                    "Unparsable route name %r for edge auth family %r; "
                    "falling back to legacy model-name lookup",
                    route_name,
                    family.name,
                )
            return None, None, raw_path
        return family, resource, raw_path

    family = select_family_by_path(families, raw_path)
    if family is None:
        return None, None, raw_path
    resource = family.parse_resource(raw_path)
    if resource is None:
        return None, None, raw_path
    return family, resource, raw_path


def _resource_claim(resource: ResourceRef) -> dict:
    return {"kind": resource.kind, "id": resource.id}


def _marker_matches_request_key(request: Request, data: dict) -> bool:
    """Reject a cache marker when the request explicitly names a different key."""
    consumer = data.get("consumer")
    if not isinstance(consumer, str):
        return False
    marker_ak, _, _ = consumer.rpartition(".")
    asserted_ak = request.headers.get(GATEWAY_ASSERTED_ACCESS_KEY_HEADER)
    if asserted_ak and marker_ak != asserted_ak:
        return False
    asserted_ref = request.headers.get(GATEWAY_ASSERTED_KEY_REF_HEADER)
    if asserted_ref:
        marker_key = data.get("key")
        if marker_key is None or str(marker_key) != asserted_ref:
            return False
    x_api_key = request.headers.get("x-api-key")
    if x_api_key:
        valid, req_ak, _ = is_valid_format(x_api_key)
        if valid and parse_hyphen_uuid(req_ak) is None and marker_ak != req_ak:
            return False
    return True


async def _try_cache_hit(
    request: Request,
    session: SessionDep,
    jwt_manager: JWTManager,
    cached: Optional[str],
    request_conn: str,
    family: Optional[EdgeAuthFamily],
    resource: Optional[ResourceRef],
) -> Optional[Response]:
    """Validate and honour a server-signed auth-cache marker if it matches."""
    if not cached:
        return None
    request_model = request.headers.get("x-higress-llm-model")
    if family is None and not request_model:
        return None
    try:
        data = jwt_manager.decode_jwt_data(cached)
        if not isinstance(data, dict) or not isinstance(data.get("consumer"), str):
            return None
        # This is where an unresolved caller's marker is honoured on its
        # fallback pass: the plugin cannot verify a server-signed marker
        # (the two use different keys) so it forwards it here, and the
        # server resolves it. A resolved caller's marker never reaches this
        # point -- the plugin verifies its own and never asks.
        #
        # The marker rides the upstream request, so a worker or third-party
        # provider that received one could otherwise replay it here on a
        # connection of its own. Binding it to the connection it was minted
        # on is what stops that: the plugin sends the current connection on
        # every call, and only the genuine fallback -- an internal redirect
        # on the same client connection -- carries the one the marker names.
        # An empty binding binds nothing, so it is refused rather than
        # matched, which is also the plugin's posture when no address is
        # available.
        if family is not None and resource is not None:
            if data.get("family") != family.name or data.get(
                "resource"
            ) != _resource_claim(resource):
                return None
            target_label = f"{family.name}:{resource.kind}:{resource.id}"
        else:
            if (
                not request_model
                or "model" not in data
                or data.get("model") != request_model
            ):
                return None
            target_label = f"model {request_model!r}"

        if not _marker_matches_request_key(request, data):
            return None

        marker_conn = data.get("conn") or ""
        if marker_conn and marker_conn == request_conn:
            logger.debug(
                "Gateway auth-cache hit for consumer %r on %s; "
                "honoured on its minting connection, re-authentication "
                "skipped",
                data.get("consumer"),
                target_label,
            )
            priority, marker_key = await _marker_caller(session, data)
            return Response(
                status_code=200,
                headers={
                    "X-Mse-Consumer": data["consumer"],
                    # The priority is re-read from the caller's own
                    # rows rather than trusted as the marker's
                    # snapshot: the bound is enforced when each
                    # request runs, and a class lowered, withdrawn
                    # or granted since the mint reaches this caller
                    # on the next request rather than at the
                    # marker's expiry. The key id comes off that
                    # same re-read, so a hit names the key exactly
                    # as the authentication that minted the marker
                    # did.
                    **_priority_headers(priority),
                    **_api_key_id_header(marker_key),
                },
            )
        # Target matches but the connection binding does not, so the
        # marker is not honoured and the request falls through to normal
        # authentication. Two shapes, logged apart because only one is
        # notable: an absent binding is benign -- a marker minted with no
        # source.address, or by a server predating this field during a
        # rolling upgrade -- while a *present but different* connection is
        # what a marker replayed from elsewhere looks like, and should be
        # rare enough in isolation to be worth an INFO line.
        if not marker_conn:
            logger.debug(
                "Gateway auth-cache marker for consumer %r on %s "
                "carries no connection binding; not honoured",
                data.get("consumer"),
                target_label,
            )
        else:
            logger.info(
                "Gateway auth-cache marker for consumer %r on %s "
                "presented on a different connection than it was minted "
                "on; not honoured",
                data.get("consumer"),
                target_label,
            )
    except Exception:
        pass
    return None


def _infer_auth_method(
    request: Request, user: Optional[User], identity_asserted: bool
) -> str:
    if user is None:
        return "anonymous"
    if identity_asserted:
        return "gateway_asserted"
    auth_header = (request.headers.get("authorization") or "").lower()
    if auth_header.startswith("basic "):
        return "basic"
    if auth_header.startswith("bearer "):
        return "bearer"
    if request.headers.get("x-api-key"):
        return "api_key"
    if request.cookies.get(SESSION_COOKIE_NAME) or getattr(
        request.state, "session_authenticated", False
    ):
        return "cookie"
    return "credential"


def _outgoing_key_ref(
    user: Optional[User], api_key: Optional[ApiKey], identity_asserted: bool
) -> Optional[str]:
    if (
        not identity_asserted
        and api_key is not None
        and api_key.id is not None
        and gateway_ref_indexable(api_key, user)
    ):
        return str(api_key.id)
    return None


def _build_auth_response(
    *,
    decision: Decision,
    user: Optional[User],
    api_key: Optional[ApiKey],
    consumer: str,
    key_ref: Optional[str],
    jwt_manager: JWTManager,
    request_conn: str,
    family_name: Optional[str],
    resource: Optional[ResourceRef],
    legacy_model_name: Optional[str],
) -> Response:
    """Translate a :class:`Decision` into the ``/token-auth`` HTTP response.

    Single response builder for both route-name families and the legacy
    model-name path so headers are controlled exclusively by core and stay
    byte-identical across paths.
    """
    if user is None and not (decision.allowed and decision.anonymous):
        if decision.reason:
            logger.debug("Unauthenticated edge auth denied: %s", decision.reason)
        raise credentials_exception()

    if not decision.allowed:
        logger.info(
            "Edge auth denied for consumer %r (family=%r, resource=%r): %s",
            consumer,
            family_name,
            resource,
            decision.reason or "forbidden",
        )
        raise ForbiddenException(message=decision.reason or "Forbidden")

    resolved_consumer = decision.consumer if decision.consumer is not None else consumer
    # Neither the upstream credential nor a cookie override travels here any
    # more. ai-proxy holds the credential statically in ``apiTokens``, and the
    # gateway plugin drops client cookies itself via
    # ``upstream_request.headers_to_remove``.
    headers = {
        "X-Mse-Consumer": resolved_consumer,
        **_priority_headers(decision.priority),
        **_api_key_id_header(api_key),
    }
    if decision.cacheable:
        # ``conn`` binds this marker to the connection the plugin observed so a
        # marker leaked upstream cannot be replayed from another connection.
        # Empty when the plugin had no address to send; such a marker never
        # satisfies the verify path.
        claims: dict = {
            "consumer": resolved_consumer,
            "conn": request_conn,
            # The key row this caller was authenticated as, not just its access
            # key: access keys can be recreated under the same name by a
            # different owner.
            **({"key": api_key.id} if api_key is not None else {}),
            **(
                {"priority": decision.priority} if decision.priority is not None else {}
            ),
        }
        if family_name is not None and resource is not None:
            claims["family"] = family_name
            claims["resource"] = _resource_claim(resource)
        elif legacy_model_name is not None:
            claims["model"] = legacy_model_name
        headers[AUTH_CACHE_HEADER] = jwt_manager.create_token(
            claims,
            expires_delta=timedelta(minutes=5),
        )
    if key_ref is not None:
        # Form A only, and only for the gateway itself: hands the plugin a
        # handle it can cache and later re-assert for a credential it cannot
        # verify locally, gated on ``gateway_ref_indexable``.
        headers[GATEWAY_ASSERTED_KEY_REF_HEADER] = key_ref
    return Response(status_code=200, headers=headers)


@router.get("")
async def server_auth(
    request: Request,
    session: SessionDep,
):
    jwt_manager: JWTManager = request.app.state.jwt_manager
    cached = request.headers.get(AUTH_CACHE_HEADER)
    request_conn = request.headers.get(GATEWAY_DOWNSTREAM_CONN_HEADER, "")
    family, resource, raw_path = _resolve_edge_auth_target(request)

    cached_response = await _try_cache_hit(
        request=request,
        session=session,
        jwt_manager=jwt_manager,
        cached=cached,
        request_conn=request_conn,
        family=family,
        resource=resource,
    )
    if cached_response is not None:
        return cached_response

    user, api_key, consumer, identity_asserted = await _resolve_caller(request, session)

    if user is None:
        gateway_token_auth(request)

    auth_method = _infer_auth_method(request, user, identity_asserted)
    key_ref = _outgoing_key_ref(user, api_key, identity_asserted)

    legacy_model_name: Optional[str] = None
    if family is not None and resource is not None:
        ctx = EdgeAuthContext(
            request=request,
            session=session,
            user=user,
            api_key=api_key,
            auth_method=auth_method,
            key_ref=key_ref,
            resource=resource,
            raw_path=raw_path,
        )
        decision = await family.authorize(ctx)
    else:
        decision, legacy_model_name = await _authorize_legacy_model_route(
            request=request,
            session=session,
            user=user,
            api_key=api_key,
            consumer=consumer,
        )

    return _build_auth_response(
        decision=decision,
        user=user,
        api_key=api_key,
        consumer=consumer,
        key_ref=key_ref,
        jwt_manager=jwt_manager,
        request_conn=request_conn,
        family_name=family.name if family is not None else None,
        resource=resource,
        legacy_model_name=legacy_model_name,
    )


async def worker_auth(
    request: Request,
    bearer_token: Annotated[
        Optional[HTTPAuthorizationCredentials], Depends(bearer_auth)
    ] = None,
    x_api_key: Annotated[Optional[str], Depends(api_key_header_auth)] = None,
):
    model_name = request.headers.get("X-Higress-Llm-Model")
    if model_name is None:
        logger.warning("Missing X-Higress-Llm-Model header for token authentication")
        raise credentials_exception()
    if not verify_worker_token(
        request, bearer_token, x_api_key, allow_registration_token=True
    ):
        raise credentials_exception()
    return Response(
        status_code=200,
        headers={
            "X-Mse-Consumer": "gpustack-server",
        },
    )
