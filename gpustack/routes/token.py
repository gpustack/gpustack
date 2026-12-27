import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, Annotated, Tuple
from urllib.parse import quote
from fastapi.security import HTTPAuthorizationCredentials
from fastapi import APIRouter, Request, Response, Depends
from gpustack.api.exceptions import (
    NotFoundException,
    ForbiddenException,
    UnauthorizedException,
    BadRequestException,
)
from gpustack.server.services import ModelRouteService, UserService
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
    GATEWAY_API_KEY_ID_HEADER,
    GATEWAY_API_KEY_IS_CUSTOM_HEADER,
    GATEWAY_API_KEY_NAME_HEADER,
    GATEWAY_ASSERTED_KEY_REF_HEADER,
    GATEWAY_CONSUMER_PRINCIPAL_ID_HEADER,
    GATEWAY_DOWNSTREAM_CONN_HEADER,
    GATEWAY_REQUEST_PRIORITY_HEADER,
)
from gpustack.security import JWTManager, AUTH_CACHE_HEADER, is_legacy_token_access_key
from gpustack.schemas.principals import resolve_request_priority
from gpustack.schemas.request_priority_classes import request_priority_class_values
from gpustack.server.gateway_auth_reconciler import gateway_ref_indexable

logger = logging.getLogger(__name__)

router = APIRouter()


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


def _api_key_identity_headers(api_key: Optional[ApiKey]) -> dict:
    """Verified API-key identity headers for ``gpustack-token-usage``.

    ``api_key.name`` is percent-encoded so non-ASCII key names travel safely in
    HTTP response headers without triggering latin-1 encoding errors.
    """
    key_id = getattr(api_key, "id", None)
    if api_key is None or key_id is None:
        return {}
    is_custom = bool(getattr(api_key, "is_custom", False))
    headers = {
        GATEWAY_API_KEY_ID_HEADER: str(key_id),
        GATEWAY_API_KEY_IS_CUSTOM_HEADER: "true" if is_custom else "false",
    }
    key_name = getattr(api_key, "name", None)
    if isinstance(key_name, str) and key_name:
        headers[GATEWAY_API_KEY_NAME_HEADER] = quote(key_name, safe="")
    owner_principal_id = getattr(api_key, "owner_principal_id", None)
    if owner_principal_id is not None:
        headers[GATEWAY_CONSUMER_PRINCIPAL_ID_HEADER] = str(owner_principal_id)
    return headers


def _marker_api_key_identity_headers(marker: dict) -> dict:
    """Verified API-key identity headers recovered from a signed auth marker."""
    key_id = marker.get("key")
    key_is_custom = marker.get("key_is_custom")
    if (
        not isinstance(key_id, int)
        or isinstance(key_id, bool)
        or key_id <= 0
        or not isinstance(key_is_custom, bool)
    ):
        return {}
    headers = {
        GATEWAY_API_KEY_ID_HEADER: str(key_id),
        GATEWAY_API_KEY_IS_CUSTOM_HEADER: "true" if key_is_custom else "false",
    }
    key_name = marker.get("key_name")
    if isinstance(key_name, str) and key_name:
        headers[GATEWAY_API_KEY_NAME_HEADER] = quote(key_name, safe="")
    consumer_id = marker.get("consumer_principal_id")
    if (
        isinstance(consumer_id, int)
        and not isinstance(consumer_id, bool)
        and consumer_id > 0
    ):
        headers[GATEWAY_CONSUMER_PRINCIPAL_ID_HEADER] = str(consumer_id)
    return headers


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


async def _marker_priority(session, marker: dict) -> Optional[int]:
    """What the caller a verified marker names is worth now.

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
    checked to name the marker's own user.
    """
    consumer = marker.get("consumer")
    if not isinstance(consumer, str):
        return None
    access_key, _, tail = consumer.rpartition(".")
    if not tail.startswith("gpustack-"):
        return None
    user_id = tail[len("gpustack-") :]
    if not user_id.isdigit():
        return None
    user = await User.one_by_id(session, int(user_id))
    if user is None or not user.is_active:
        return None
    api_key = None
    if access_key:
        key_id = marker.get("key")
        if isinstance(key_id, int):
            api_key = await ApiKey.one_by_id(session, key_id)
            # The row behind the id must still be the key the marker was
            # minted for: same access key, same owner.
            if (
                api_key is None
                or api_key.access_key != access_key
                or api_key.user_id != user.id
            ):
                return None
        else:
            api_key = await ApiKey.one_by_fields(session, {"access_key": access_key})
            if api_key is None or api_key.user_id != user.id:
                return None
        if api_key.deleted_at is not None or (
            api_key.expires_at is not None
            and api_key.expires_at <= datetime.now(timezone.utc)
        ):
            return None
    return await _caller_priority(session, user, api_key)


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


@router.get("")
async def server_auth(
    request: Request,
    session: SessionDep,
):
    jwt_manager: JWTManager = request.app.state.jwt_manager
    cached = request.headers.get(AUTH_CACHE_HEADER)
    request_model = request.headers.get("x-higress-llm-model")
    request_conn = request.headers.get(GATEWAY_DOWNSTREAM_CONN_HEADER, "")
    if cached and request_model:
        try:
            data = jwt_manager.decode_jwt_data(cached)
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
            marker_conn = data.get("conn") or ""
            if data.get("model") == request_model:
                if marker_conn and marker_conn == request_conn:
                    logger.debug(
                        "Gateway auth-cache hit for consumer %r on model %r; "
                        "honoured on its minting connection, re-authentication "
                        "skipped",
                        data.get("consumer"),
                        request_model,
                    )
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
                            # marker's expiry.
                            **_priority_headers(await _marker_priority(session, data)),
                            **_marker_api_key_identity_headers(data),
                        },
                    )
                # Model matches but the connection binding does not, so the
                # marker is not honoured and the request falls through to normal
                # authentication. Two shapes, logged apart because only one is
                # notable: an absent binding is benign -- a marker minted with no
                # source.address, or by a server predating this field during a
                # rolling upgrade -- while a *present but different* connection is
                # what a marker replayed from elsewhere looks like, and should be
                # rare enough in isolation to be worth an INFO line.
                if not marker_conn:
                    logger.debug(
                        "Gateway auth-cache marker for consumer %r on model %r "
                        "carries no connection binding; not honoured",
                        data.get("consumer"),
                        request_model,
                    )
                else:
                    logger.info(
                        "Gateway auth-cache marker for consumer %r on model %r "
                        "presented on a different connection than it was minted "
                        "on; not honoured",
                        data.get("consumer"),
                        request_model,
                    )
        except Exception:
            pass

    user, api_key, consumer, identity_asserted = await _resolve_caller(request, session)

    if user is None:
        gateway_token_auth(request)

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
    # ``pair[1]`` is the cluster registration token, no longer read here: see
    # the response headers below.
    policy = pair[0]

    if user is None and policy != AccessPolicyEnum.PUBLIC:
        logger.debug(
            f"Unauthenticated request to access model {model_name} with policy {policy}",
        )
        raise credentials_exception()

    if policy != AccessPolicyEnum.PUBLIC:
        # llm_scope will raise exception if the api key is not allowed to access llm.
        inference_scope(request, user)
        if not await UserService(session).model_allowed_for_user(
            model_name=model_name,
            user_id=user.id,
            api_key=api_key,
        ):
            raise ForbiddenException(
                message=f"Not allowed to access model {model_name}"
            )
    # The caller's inference request priority, for the gateway to hand to
    # ai-proxy. Published on every answer for an identified caller, table
    # entry or not: a key awaiting its digest has no entry to read from.
    priority = await _caller_priority(session, user, api_key)
    # No ``token`` claim: the upstream credential is held statically by
    # ai-proxy's ``apiTokens`` and no longer travels per request.
    #
    # ``conn`` binds this marker to the connection the plugin observed. It is
    # only consulted for a marker the plugin has to forward here -- an
    # unresolved caller's -- and it is the sole thing the verify path above adds
    # to the model check, so a marker leaked upstream cannot be replayed from
    # another connection. Empty when the plugin had no address to send; such a
    # marker simply never satisfies the verify path, matching the plugin's own
    # "no address, no marker" behaviour.
    key_id = getattr(api_key, "id", None)
    key_name = getattr(api_key, "name", None)
    key_is_custom = bool(getattr(api_key, "is_custom", False))
    key_owner_principal_id = getattr(api_key, "owner_principal_id", None)
    cache_token = jwt_manager.create_token(
        {
            "consumer": consumer,
            "model": model_name,
            "conn": request_conn,
            # The key row this caller was authenticated as, not just its
            # access key: access keys can be recreated under the same name
            # by a different owner, and a hit must then not resolve the
            # replacement row for this marker's user.
            **({"key": key_id} if key_id is not None else {}),
            **(
                {
                    **(
                        {"key_name": key_name}
                        if isinstance(key_name, str) and key_name
                        else {}
                    ),
                    "key_is_custom": key_is_custom,
                }
                if key_id is not None
                else {}
            ),
            **(
                {"consumer_principal_id": key_owner_principal_id}
                if key_id is not None and key_owner_principal_id is not None
                else {}
            ),
            **({"priority": priority} if priority is not None else {}),
        },
        expires_delta=timedelta(minutes=5),
    )
    # Neither the upstream credential nor a cookie override travels here any
    # more. ai-proxy holds the credential statically in ``apiTokens``, and the
    # gateway plugin drops client cookies itself via
    # ``upstream_request.headers_to_remove`` -- it relays no response header it
    # was not told to, so both of these were being sent only to be discarded,
    # the first of them a cluster-wide credential on every authorization.
    headers = {
        "X-Mse-Consumer": consumer,
        AUTH_CACHE_HEADER: cache_token,
        **_priority_headers(priority),
        **_api_key_identity_headers(api_key),
    }
    if (
        not identity_asserted
        and api_key is not None
        and api_key.id is not None
        and gateway_ref_indexable(api_key, user)
    ):
        # Form A only, and only for the gateway itself: it hands the plugin a
        # handle it can cache and later re-assert for a credential it cannot
        # verify locally. It must never reach the upstream model -- it would
        # land in the access log -- so it is deliberately absent from the
        # plugin's allowed_upstream_headers.
        #
        # Gated on the same predicate that decides the plugin's ``refs`` table,
        # because a ref the gateway cannot look up does active harm: it mints a
        # marker naming that ref, then rejects its own marker on the fallback
        # pass and falls back to a credential ai-proxy has already replaced.
        headers[GATEWAY_ASSERTED_KEY_REF_HEADER] = str(api_key.id)
    return Response(status_code=200, headers=headers)


async def worker_auth(
    request: Request,
    bearer_token: Annotated[
        Optional[HTTPAuthorizationCredentials], Depends(bearer_auth)
    ] = None,
    x_api_key: Annotated[Optional[str], Depends(api_key_header_auth)] = None,
):
    token: str = request.app.state.token
    registration_token = request.app.state.config.token
    model_name = request.headers.get("X-Higress-Llm-Model")
    if model_name is None:
        logger.warning("Missing X-Higress-Llm-Model header for token authentication")
        raise credentials_exception()
    token_value = (bearer_token.credentials if bearer_token else None) or x_api_key
    if token_value is None:
        raise credentials_exception()
    if token_value != token and token_value != registration_token:
        raise credentials_exception()
    return Response(
        status_code=200,
        headers={
            "X-Mse-Consumer": "gpustack-server",
        },
    )
