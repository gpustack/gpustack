import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache, partial
import hmac
import inspect
import ipaddress
import logging
from pathlib import Path
from fastapi import Depends, FastAPI, Request, WebSocket
from fastapi.encoders import jsonable_encoder
from fastapi.routing import APIRoute
from starlette.datastructures import Headers
from starlette.requests import cookie_parser
from starlette.types import Scope
from gpustack.config.config import Config, get_global_config
from gpustack.schemas.config import GatewayModeEnum
from gpustack.server.db import async_session
from typing import (
    Annotated,
    Callable,
    Iterable,
    Optional,
    Set,
    Tuple,
    List,
    Dict,
    Union,
)
from fastapi.security import (
    APIKeyCookie,
    APIKeyHeader,
    HTTPAuthorizationCredentials,
    HTTPBasic,
    HTTPBasicCredentials,
    HTTPBearer,
)
from fastapi.security.utils import get_authorization_scheme_param
from sqlalchemy import update
from sqlmodel.ext.asyncio.session import AsyncSession
from gpustack.api.exceptions import (
    ForbiddenException,
    InternalServerErrorException,
    UnauthorizedException,
    HTTPException,
)
from gpustack.schemas.api_keys import ApiKey, PermissionScope
from gpustack.schemas.users import User
from gpustack.schemas.workers import Worker
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.security import (
    JWTManager,
    LEGACY_TOKEN_ACCESS_KEY,
    is_legacy_token_access_key,
    is_valid_format,
    new_secret_key_digest,
    parse_hyphen_uuid,
    secret_key_digest_usable,
    session_revocation_key,
    verify_hashed_secret,
    verify_secret_key_digest,
    get_key_pair,
)
from gpustack.server.cache import delete_cache_by_key, get_cache_by_key_sync
from gpustack.server.passwords import verify_password
from gpustack.server.services import APIKeyService, RevokedSessionService, UserService
from gpustack.server.trace_db import (
    DB_ERRORS,
    database_error,
    in_trace_upload,
    read_trace_db,
)
from gpustack.extension import Plugin, PluginContext, plugin_needs_instantiation
from gpustack.websocket_proxy.authenticator import (
    Authenticator as WebsocketAuthenticator,
)

logger = logging.getLogger(__name__)

# The base no-op ``on_authenticated``. Comparing the underlying function
# lets the per-request dispatch skip plugins that do not override the
# hook without paying a coroutine per request.
_DEFAULT_ON_AUTHENTICATED = Plugin.on_authenticated.__func__

SESSION_COOKIE_NAME = "gpustack_session"
OIDC_ID_TOKEN_COOKIE_NAME = "gpustack_oidc_id_token"
OIDC_STATE_COOKIE_NAME = "gpustack_oidc_state"
SSO_LOGIN_COOKIE_NAME = "gpustack_sso_login"
SYSTEM_USER_PREFIX = "system/"
SYSTEM_WORKER_USER_PREFIX = "system/worker/"
GATEWAY_AUTH_TOKEN_HEADER = "X-GPUStack-Auth-Token"
GATEWAY_HOP_HEADER = "X-GPUStack-Gateway-Hop"
# Identity the gateway plugin says it has already verified locally, sent
# *instead of* the credential. Both are request headers a client must never be
# able to set: the transformer plugin strips them at priority 810, before
# ext-auth injects the trusted values at 360 in the same AUTHN phase.
GATEWAY_ASSERTED_ACCESS_KEY_HEADER = "X-GPUStack-Access-Key"
GATEWAY_ASSERTED_KEY_REF_HEADER = "X-GPUStack-Key-Ref"
# The inference request priority the server answers ``/token-auth`` with, for
# a caller the gateway could not resolve from its own tables. The gateway
# relays it to ai-proxy, which turns it into the engine's scheduling input.
# Server-produced like the consumer: the gateway strips any client copy.
GATEWAY_REQUEST_PRIORITY_HEADER = "X-GPUStack-Request-Priority"
# The client connection the gateway plugin observed for this request, used to
# bind an auth-cache marker to it. The server never derives this -- only the
# plugin can read source.address -- so it embeds whatever the plugin sends at
# mint time and compares against whatever it sends on the pass that presents the
# marker. Trustworthy for the same reason as the two above: the plugin sets it
# fresh from source.address on every authorization call, overwriting any
# client-supplied copy, so it names the connection the client is actually on.
GATEWAY_DOWNSTREAM_CONN_HEADER = "X-GPUStack-Downstream-Conn"
basic_auth = HTTPBasic(auto_error=False)
bearer_auth = HTTPBearer(auto_error=False)
api_key_header_auth = APIKeyHeader(name="X-API-Key", auto_error=False)
cookie_auth = APIKeyCookie(name=SESSION_COOKIE_NAME, auto_error=False)
_gateway_auth_header = APIKeyHeader(name=GATEWAY_AUTH_TOKEN_HEADER, auto_error=False)


# DO NOT make this a module-level singleton — see issue #5121.
# ``raise existing_instance`` writes the current call-stack traceback onto
# the instance's ``__traceback__``. Because the instance is a module-level
# attribute it is never garbage-collected, and its ``__traceback__`` keeps
# every frame in that call stack alive (along with every frame.f_locals,
# i.e. the entire per-request object stack). Always raise a freshly
# constructed instance instead.
def credentials_exception() -> UnauthorizedException:
    return UnauthorizedException(message="Invalid authentication credentials")


def gateway_token_auth(
    request: Request,
    token: Annotated[Optional[str], Depends(_gateway_auth_header)] = None,
):
    """Verify that a request came from the API gateway.

    What this token authorizes grew with the move of authentication to the
    gateway: it used to say only "this request came from the gateway", and it
    now also lets the caller assert an identity to ``/token-auth`` -- see
    :func:`authenticate_gateway_asserted_identity`.

    Holding it is still much less than being able to act as someone. This
    endpoint answers with a consumer name and a marker, not with inference: a
    client that presents the token and an asserted identity learns who the
    server would call them, and nothing more. Reaching a model that way needs a
    marker the gateway will accept, and the gateway signs those with a
    *different* key -- while stripping any identity header a client sends.

    That other key is the one worth guarding. ``auth_cache.signing_key`` sits in
    the same WasmPlugin resource as this token, and forging markers with it is
    impersonation outright. Read access to the gateway namespace is therefore
    closer to platform-level authority than it looks, which is worth knowing
    before granting it -- the API key documentation says so where it tells an
    operator to edit that resource.

    Rotating this token means rotating ``jwt_secret_key``, which also
    invalidates every user session. A dedicated derivation is the change to make
    if it ever needs rotating on its own, the way the marker signing key already
    has one.
    """
    if not token:
        token = request.headers.get(GATEWAY_AUTH_TOKEN_HEADER)
    if not token:
        raise UnauthorizedException(message="Missing authentication token")
    cfg: Config = request.app.state.server_config
    if token != cfg.get_derived_gateway_token():
        raise UnauthorizedException(message="Invalid gateway token")


def is_trusted_gateway_hop(scope: Scope, cfg: Config) -> bool:
    """Return whether exactly one valid tracing-only hop marker is present."""
    values = Headers(scope=scope).getlist(GATEWAY_HOP_HEADER)
    if len(values) != 1 or not values[0]:
        return False
    expected = cfg.get_derived_gateway_hop_marker()
    return hmac.compare_digest(values[0].encode("utf-8"), expected.encode("utf-8"))


def client_ip_getter(request: Request) -> str:
    if request.app.state.server_config.gateway_mode != GatewayModeEnum.disabled:
        try:
            gateway_token_auth(request)
            # X-Forwarded-For is the only forwarded header consulted, and
            # only from the right. The gateway's Envoy listeners run with
            # use_remote_address enabled, so Envoy itself appends the
            # downstream address it observed to the END of X-Forwarded-For
            # before any filter runs or anything is forwarded upstream — a
            # client-supplied value can therefore only ever sit to the LEFT
            # of that appended entry, which makes the rightmost entry (and,
            # walking left, every entry a configured trusted proxy appended)
            # a fact about the connection rather than a client-supplied
            # claim. The gateway token checked above is what ties the
            # request to that gateway; without it the headers are ignored
            # entirely. X-Real-IP is deliberately not read: nothing in the
            # gateway chain overwrites it, so preferring it would let any
            # client assert an arbitrary source address behind a valid
            # gateway token.
            xff = request.headers.get("X-Forwarded-For")
            if xff:
                trusted_cidrs = getattr(
                    request.app.state.server_config,
                    "trusted_proxy_cidrs",
                    None,
                )
                ip = _client_ip_from_xff(xff, trusted_cidrs)
                if ip:
                    return ip
        except UnauthorizedException:
            pass
    return request.client.host if request.client else ""


@lru_cache(maxsize=16)
def _trusted_proxy_networks(
    cidrs: Optional[Tuple[str, ...]],
) -> Tuple[Union[ipaddress.IPv4Network, ipaddress.IPv6Network], ...]:
    return tuple(ipaddress.ip_network(cidr, strict=False) for cidr in (cidrs or ()))


def _parse_forwarded_entry(
    entry: str,
) -> Optional[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]]:
    """Parse one X-Forwarded-For entry to an address, or None.

    An optional ``;params`` suffix and an optional trailing port
    (``1.2.3.4:5678``, ``[2001:db8::1]:443``) are stripped; a bracketed IPv6
    without a port keeps only the brackets stripped.
    """
    ip = entry.strip()
    if not ip:
        return None
    ip = ip.split(";", 1)[0].strip()
    if not ip:
        return None
    if ip.startswith("[") and "]" in ip:
        host, _, rest = ip.partition("]")
        if rest.startswith(":"):
            ip = host[1:]
        elif not rest:
            ip = host[1:]
        else:
            return None
    elif ip.count(":") == 1 and not ip.startswith(":"):
        # An IPv4 entry with a trailing port; a bare IPv6 has more than one
        # colon and falls through to the address parse below.
        ip = ip.rsplit(":", 1)[0]
    try:
        return ipaddress.ip_address(ip)
    except ValueError:
        return None


def _client_ip_from_xff(xff: str, trusted_cidrs: Optional[List[str]]) -> Optional[str]:
    """Resolve the client IP from X-Forwarded-For, walking from the right.

    The rightmost entry is the address the nearest trusted proxy appended
    (the gateway's own observation when the request reached it directly);
    entries further left are only trusted when they fall inside
    ``trusted_proxy_cidrs`` — the networks of proxies an operator declared as
    correctly appending X-Forwarded-For. The walk stops at the first entry
    outside them: that is the client. An unparseable entry, or a chain that
    is trusted all the way through, cannot be verified and yields None so the
    caller falls back to the connection address rather than guess.
    """
    trusted = _trusted_proxy_networks(tuple(trusted_cidrs) if trusted_cidrs else None)
    for entry in reversed(xff.split(",")):
        ip = _parse_forwarded_entry(entry)
        if ip is None:
            return None
        if not any(ip in network for network in trusted):
            return str(ip)
    return None


@asynccontextmanager
async def _optional_session(session: Optional[AsyncSession]):
    """Yield the caller-provided session as-is, or open (and close) a fresh one."""
    if session is not None:
        yield session  # caller owns it, don't close here
    else:
        async with async_session() as s:
            yield s  # opened here, closed on exit


_AUTHORIZATION_HEADER_BYTES = b"authorization"
_X_API_KEY_HEADER_BYTES = b"x-api-key"
_COOKIE_HEADER_BYTES = b"cookie"
_SESSION_COOKIE_BYTES = SESSION_COOKIE_NAME.encode("latin-1")


def _scan_scope_headers(
    raw_headers,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    auth_str: Optional[str] = None
    x_api_key: Optional[str] = None
    cookie_token: Optional[str] = None
    cookie_bytes_parts: Optional[List[bytes]] = None
    for k, v in raw_headers:
        kl = k if k.islower() else k.lower()
        if kl == _AUTHORIZATION_HEADER_BYTES:
            if auth_str is None:
                auth_str = v.decode("latin-1")
        elif kl == _X_API_KEY_HEADER_BYTES:
            if x_api_key is None and v:
                x_api_key = v.decode("latin-1")
        elif kl == _COOKIE_HEADER_BYTES:
            if cookie_bytes_parts is None:
                cookie_bytes_parts = [v]
            else:
                cookie_bytes_parts.append(v)
    if cookie_bytes_parts:
        raw_cookie = (
            cookie_bytes_parts[0]
            if len(cookie_bytes_parts) == 1
            else b"; ".join(cookie_bytes_parts)
        )
        if _SESSION_COOKIE_BYTES in raw_cookie:
            cookie_token = (
                cookie_parser(raw_cookie.decode("latin-1")).get(SESSION_COOKIE_NAME)
                or None
            )
    return auth_str, x_api_key, cookie_token


async def _extract_request_credentials(
    request: Request,
) -> Tuple[
    Optional[HTTPBasicCredentials],
    Optional[HTTPAuthorizationCredentials],
    Optional[str],
    Optional[str],
]:
    """Extract auth credentials from ``request`` in a single pass over raw headers.

    Avoids FastAPI invoking four separate security sub-dependencies
    (``basic_auth``, ``bearer_auth``, ``api_key_header_auth``, ``cookie_auth``)
    and recursively re-walking them on every authenticated route.
    """
    scope = getattr(request, "scope", None)
    if isinstance(scope, dict):
        auth_str, x_api_key, cookie_token = _scan_scope_headers(
            scope.get("headers") or ()
        )
    else:
        auth_str = None
        x_api_key = None
        cookie_token = None
        headers = getattr(request, "headers", None) or {}
        if hasattr(headers, "get"):
            auth_str = headers.get("Authorization") or headers.get("authorization")
            x_api_key = headers.get("X-API-Key") or headers.get("x-api-key") or None
        cookies = getattr(request, "cookies", None)
        if cookies and hasattr(cookies, "get"):
            cookie_token = cookies.get(SESSION_COOKIE_NAME) or None

    basic_credentials: Optional[HTTPBasicCredentials] = None
    bearer_token: Optional[HTTPAuthorizationCredentials] = None
    if auth_str:
        scheme, param = get_authorization_scheme_param(auth_str)
        scheme_lower = scheme.lower()
        if scheme_lower == "bearer":
            if param:
                bearer_token = HTTPAuthorizationCredentials(
                    scheme=scheme, credentials=param
                )
        elif scheme_lower == "basic":
            basic_credentials = await basic_auth(request)

    return basic_credentials, bearer_token, x_api_key, cookie_token


async def get_current_user(
    request: Request,
    basic_credentials: Optional[HTTPBasicCredentials] = None,
    bearer_token: Optional[HTTPAuthorizationCredentials] = None,
    x_api_key: Optional[str] = None,
    cookie_token: Optional[str] = None,
) -> User:
    if hasattr(request.state, "user"):
        return request.state.user
    if (
        basic_credentials is None
        and bearer_token is None
        and x_api_key is None
        and cookie_token is None
    ):
        (
            basic_credentials,
            bearer_token,
            x_api_key,
            cookie_token,
        ) = await _extract_request_credentials(request)
    authenticate = partial(
        authenticate_request,
        request,
        basic_credentials=basic_credentials,
        bearer_token=bearer_token,
        x_api_key=x_api_key,
        cookie_token=cookie_token,
    )
    # Direct Worker uploads can miss the API's credential cache. The dedicated
    # receiver already resolved this identity before entering this dependency.
    if in_trace_upload() and not hasattr(request.state, "user"):
        return await read_trace_db("worker_auth", authenticate)
    return await authenticate()


# Expose only ``request: Request`` to FastAPI's dependency resolver so every
# route avoids four recursive security sub-dependencies per request, while
# direct Python callers (e.g. unit tests) can still pass credential kwargs.
get_current_user.__signature__ = inspect.Signature(
    parameters=[
        inspect.Parameter(
            "request",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=Request,
        )
    ],
    return_annotation=User,
)


async def authenticate_request(
    request: Request,
    basic_credentials: Optional[HTTPBasicCredentials] = None,
    bearer_token: Optional[HTTPAuthorizationCredentials] = None,
    x_api_key: Optional[str] = None,
    cookie_token: Optional[str] = None,
    session: Optional[AsyncSession] = None,
) -> User:
    if hasattr(request.state, "user"):
        return request.state.user
    api_key: Optional[ApiKey] = None
    user = None
    error: Optional[HTTPException] = None
    try:
        server_config: Config = request.app.state.server_config
        if basic_credentials and is_system_user(basic_credentials.username):
            try:
                user = await authenticate_system_principal(
                    server_config, basic_credentials
                )
            except HTTPException as e:
                error = e
            if session is None and not _has_authenticated_hooks(request):
                return await _settle_authentication(request, None, user, api_key, error)
            # Same short-scoped session as the other branches: the
            # ``on_authenticated`` hooks run inside it and may query their
            # own tables without opening a second connection.
            async with _optional_session(session) as auth_session:
                return await _settle_authentication(
                    request, auth_session, user, api_key, error
                )
        elif (
            (bearer_token or x_api_key)
            and not basic_credentials
            and session is None
            and not _has_authenticated_hooks(request)
        ):
            # API-key authentication hits in-memory caches on steady-state
            # worker traffic; defer opening a DB session until a cache miss.
            user, api_key, error = await _resolve_request_identity(
                request,
                None,
                None,
                None,
                bearer_token,
                x_api_key,
            )
            return await _settle_authentication(request, None, user, api_key, error)
        elif basic_credentials or cookie_token or bearer_token or x_api_key:
            used_session_cookie = bool(
                cookie_token
                and not basic_credentials
                and not bearer_token
                and not x_api_key
            )
            # Scoped to just the auth lookup (not Depends(get_session)) so the
            # connection/transaction isn't held open for the lifetime of the
            # request -- otherwise a long-lived StreamingResponse (SSE watch,
            # streaming inference proxy) leaves it idle-in-transaction until
            # the stream ends, which can be hours. See #5678.
            async with _optional_session(session) as auth_session:
                user, api_key, error = await _resolve_request_identity(
                    request,
                    auth_session,
                    basic_credentials,
                    cookie_token,
                    bearer_token,
                    x_api_key,
                )
                return await _settle_authentication(
                    request,
                    auth_session,
                    user,
                    api_key,
                    error,
                    used_session_cookie=used_session_cookie,
                )
    except HTTPException:
        raise
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to authenticate user: {e}")

    raise credentials_exception()


async def _resolve_request_identity(
    request: Request,
    session: Optional[AsyncSession],
    basic_credentials: Optional[HTTPBasicCredentials],
    cookie_token: Optional[str],
    bearer_token: Optional[HTTPAuthorizationCredentials],
    x_api_key: Optional[str],
) -> Tuple[Optional[User], Optional[ApiKey], Optional[HTTPException]]:
    """Resolve presented credentials into an identity.

    Explicit per-request credentials (Basic, Bearer, X-API-Key) take precedence
    over ambient session cookies when both are sent on the same request.

    Returns ``(user, api_key, error)``; every failure is an outcome
    rather than a raise, so the ``on_authenticated`` hooks observe the
    same result the client will get.
    """
    api_key: Optional[ApiKey] = None
    user = None
    try:
        if basic_credentials:
            user = await authenticate_basic_user(session, basic_credentials)
        elif bearer_token or x_api_key:
            token = (bearer_token.credentials if bearer_token else None) or x_api_key
            if token is not None:
                user, api_key = await get_user_from_api_token(session, token)
        elif cookie_token:
            jwt_manager: JWTManager = request.app.state.jwt_manager
            user = await get_user_from_jwt_token(session, jwt_manager, cookie_token)
    except HTTPException as e:
        return None, None, e
    except Exception as e:
        return (
            None,
            None,
            InternalServerErrorException(message=f"Failed to authenticate user: {e}"),
        )
    return user, api_key, None


async def _settle_authentication(
    request: Request,
    session: Optional[AsyncSession],
    user: Optional[User],
    api_key: Optional[ApiKey],
    error: Optional[HTTPException],
    *,
    used_session_cookie: bool = False,
) -> User:
    """Finish the auth funnel once an outcome exists.

    A deactivated account becomes a failure outcome here (one check for
    both resolution branches), the resolved identity is attached to
    ``request.state`` — the same place the rest of the request pipeline
    reads it from — before the ``on_authenticated`` hooks observe it,
    and whatever the request should fail with is raised only after the
    hooks ran: a hook can reject an admitted request, but never rewrite
    the identity it saw.
    """
    if error is None and user is not None and not user.is_active:
        error = UnauthorizedException(message="User account is deactivated")
    if error is None and user is not None:
        request.state.user = user
        if api_key is not None:
            request.state.api_key = api_key
    elif error is None:
        # Credentials that resolved to nothing: the hooks observe the
        # same 401 the client is about to get.
        error = credentials_exception()
    if _has_authenticated_hooks(request):
        if session is None:
            async with async_session() as hook_session:
                await _run_authenticated_hooks(request, hook_session, error)
        else:
            await _run_authenticated_hooks(request, session, error)
    if error is not None:
        raise error
    if used_session_cookie:
        request.state.session_authenticated = True
    return user


# Flags an exception as a policy denial raised by an ``on_authenticated``
# hook. ``/token-auth`` maps a plain 401 onto anonymous access (PUBLIC models
# serve it), so it has to tell a 401 a hook *chose* apart from the 401 of a
# missing or invalid credential: the first is a denial that must reach the
# client, the second is the anonymous fallback.
_POLICY_REJECTION_FLAG = "_gpustack_policy_rejection"


def _mark_policy_rejection(exc: HTTPException) -> None:
    setattr(exc, _POLICY_REJECTION_FLAG, True)


def is_policy_rejection(exc: BaseException) -> bool:
    """Whether ``exc`` is a policy denial an ``on_authenticated`` hook
    raised, rather than an authentication failure."""
    return getattr(exc, _POLICY_REJECTION_FLAG, False) is True


def _get_plugin_contexts(request: Request) -> Optional[Dict[str, PluginContext]]:
    state = getattr(getattr(request, "app", None), "state", None)
    return getattr(state, "plugin_contexts", None)


def _has_authenticated_hooks(request: Request) -> bool:
    contexts = _get_plugin_contexts(request)
    if not contexts:
        return False
    for ctx in contexts.values():
        if ctx.plugin_cls is None or plugin_needs_instantiation(ctx.plugin_cls):
            continue
        hook = ctx.plugin_cls.on_authenticated
        if getattr(hook, "__func__", None) is not _DEFAULT_ON_AUTHENTICATED:
            return True
    return False


async def authorize_login(request: Request, session: AsyncSession, user: User) -> None:
    """Let plugins check the resolved login before group sync and JWT issuance."""
    if not _get_plugin_contexts(request) or not user.is_active:
        return
    request.state.user = user
    try:
        await _run_authenticated_hooks(request, session, None)
    except Exception:
        if hasattr(request.state, "user"):
            del request.state.user
        raise


async def _run_authenticated_hooks(
    request: Request, session: AsyncSession, error: Optional[HTTPException]
) -> None:
    """Dispatch ``Plugin.on_authenticated`` in entry-point order.

    Static plugins only — new capabilities land on the static shape.
    Fail-closed: on an admitted request an unexpected hook crash
    surfaces as a 500 instead of letting the request through; on an
    already-failed one it is only logged, so it cannot mask the real
    auth error.
    """
    contexts = _get_plugin_contexts(request)
    if not contexts:
        return
    for name, ctx in contexts.items():
        if ctx.plugin_cls is None or plugin_needs_instantiation(ctx.plugin_cls):
            continue
        hook = ctx.plugin_cls.on_authenticated
        if getattr(hook, "__func__", None) is _DEFAULT_ON_AUTHENTICATED:
            continue
        try:
            await hook(ctx, request, session, error)
        except HTTPException as e:
            if error is None:
                # A hook rejected an admitted request; marked so a caller
                # that maps a 401 onto anonymous access keeps treating it
                # as the denial it is (see ``is_policy_rejection``).
                _mark_policy_rejection(e)
                raise
            logger.warning(
                "on_authenticated hook of plugin %s raised HTTP %s on an "
                "already-failed auth; keeping the original error",
                name,
                e.status_code,
            )
        except Exception as exc:
            # Plugin exceptions may contain SQL parameters or credentials.
            if in_trace_upload() and isinstance(exc, DB_ERRORS):
                failure = database_error("worker_auth", exc)
            else:
                tb = exc.__traceback__
                while tb.tb_next is not None:
                    tb = tb.tb_next
                logger.error(
                    "on_authenticated hook of plugin %s crashed (%s) at %s:%d",
                    name,
                    type(exc).__name__,
                    Path(tb.tb_frame.f_code.co_filename).name,
                    tb.tb_lineno,
                )
                failure = InternalServerErrorException(
                    message="Authentication policy hook failed"
                )
            if error is None:
                raise failure from None


async def get_admin_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    if not current_user.is_admin:
        raise ForbiddenException(message="No permission to access")
    return current_user


def is_server_token_principal(principal: Principal) -> bool:
    """The in-memory principal minted by ``authenticate_system_principal``
    for callers presenting the server token via legacy Basic auth
    (pre-2.0 workers). Never persisted — ``id`` stays None — and trusted
    platform-wide, since the server token is the platform-level secret."""
    return (
        principal is not None
        and principal.kind == PrincipalType.SYSTEM
        and principal.id is None
        and principal.name.startswith(SYSTEM_WORKER_USER_PREFIX)
    )


def require_system_route_access(
    allowed_routes: Iterable[Tuple[str, Callable]],
    *,
    cluster_routes: Iterable[Tuple[str, Callable]] = (),
) -> Callable:
    """Build a default-deny management gate for ordinary SYSTEM principals.

    Authorization uses the dispatched endpoint and HTTP method, including when
    user and worker routers share a path. Users and the platform server token
    retain their existing role and resource checks. An allowed route must still
    enforce the service account's resource scope inside its handler.
    Cluster-only routes additionally require a cluster-linked principal.
    """
    allowed = frozenset(allowed_routes)
    cluster_allowed = frozenset(cluster_routes)

    async def dependency(
        request: Request,
        user: Annotated[Principal, Depends(get_current_user)],
    ) -> Principal:
        if (
            user.kind == PrincipalType.SYSTEM
            and not is_server_token_principal(user)
            and (request.method, request.scope.get("endpoint")) not in allowed
            and not (
                getattr(user, "cluster", None) is not None
                and (request.method, request.scope.get("endpoint")) in cluster_allowed
            )
        ):
            raise ForbiddenException(
                message="Service accounts cannot access this management endpoint"
            )
        return user

    return dependency


async def get_cluster_principal(
    current_principal: Annotated[Principal, Depends(get_current_user)],
) -> Principal:
    # A SYSTEM principal that the *cluster* claims (1:1 via
    # ``Cluster.system_principal_id``) is the cluster bootstrap
    # account. ``current_principal.cluster`` is the back-populated
    # relationship — eagerly loaded by ``UserService.get_by_username``
    # so this check is a cheap attribute read. The legacy server-token
    # principal has no cluster row but holds the platform secret, so
    # it passes too.
    if current_principal.kind == PrincipalType.SYSTEM and (
        current_principal.cluster is not None
        or is_server_token_principal(current_principal)
    ):
        return current_principal
    return await get_admin_user(current_principal)


async def get_worker_principal(
    current_principal: Annotated[Principal, Depends(get_current_user)],
) -> Principal:
    if current_principal.kind == PrincipalType.SYSTEM and (
        current_principal.worker is not None
        or is_server_token_principal(current_principal)
    ):
        return current_principal
    return await get_admin_user(current_principal)


def is_system_user(username: str) -> bool:
    return username.startswith(SYSTEM_USER_PREFIX)


async def authenticate_system_principal(
    config: Config,
    credentials: HTTPBasicCredentials,
) -> Optional[Principal]:
    if credentials.username.startswith(SYSTEM_WORKER_USER_PREFIX):
        if credentials.password == config.token:
            # In-memory principal — never persisted. SYSTEM kind is what
            # downstream tenant filters gate on; the worker / cluster
            # client gates accept it via ``is_server_token_principal``.
            # NOTE: must NOT set ``is_admin=True`` — the schema rejects
            # the platform-superuser flag on non-USER principals at
            # construction (PrincipalBase.model_post_init), which is
            # also why this principal carries its trust through its
            # SYSTEM kind + unpersisted identity instead.
            return Principal(
                name=credentials.username,
                kind=PrincipalType.SYSTEM,
            )
    return None


async def authenticate_basic_user(
    session: AsyncSession,
    basic_credentials: HTTPBasicCredentials,
) -> Optional[User]:
    try:
        user = await authenticate_user(
            session, basic_credentials.username, basic_credentials.password
        )
        return user
    except Exception:
        return None


def get_access_token(
    bearer_token: Optional[HTTPAuthorizationCredentials],
    oauth2_bearer_token: Optional[str],
    cookie_token: Optional[str],
) -> str:
    if bearer_token:
        return bearer_token.credentials
    elif oauth2_bearer_token:
        return oauth2_bearer_token
    elif cookie_token:
        return cookie_token
    else:
        raise credentials_exception()


async def get_user_from_jwt_token(
    session: Optional[AsyncSession], jwt_manager: JWTManager, access_token: str
) -> Optional[User]:
    try:
        payload = jwt_manager.decode_jwt_token(access_token)
        username = payload.get("sub")
    except Exception:
        logger.debug("Failed to decode JWT token")
        return None

    if username is None:
        return None

    revocation_key = session_revocation_key(payload, access_token)
    try:
        if await RevokedSessionService(session).is_revoked(revocation_key):
            return None
        user = await UserService(session).get_by_username(username)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to get user: {e}")

    return user


_backfill_tasks: Set[asyncio.Task] = set()
_backfill_in_flight: Set[int] = set()
# Keys whose stored digest this build cannot parse. Warned about once per key per
# process: the condition is per-request, and a polling worker would otherwise
# flood the log with the same line.
_warned_unusable_digest: Set[int] = set()


def _schedule_secret_key_digest_backfill(api_key: ApiKey, secret_key: str) -> None:
    """Write ``secret_key_digest`` for a key that has no usable one.

    Off the request path on purpose: this is a pure optimization -- a key without
    a digest keeps working through argon2 -- and the first wave after an upgrade
    would otherwise put a DB write in front of a batch of authentications. For the
    same reason nothing here may raise: the caller has already authenticated the
    request, and turning that into a 500 over a missed optimization would be
    absurd.

    Each key converges after one successful verification, so this is a one-time
    cost per key rather than anything the steady state pays.
    """
    try:
        digest = new_secret_key_digest(
            secret_key=secret_key,
            is_custom=api_key.is_custom,
            access_key=api_key.access_key,
        )
        if digest is None or api_key.id is None:
            # Whatever the eligibility test refuses stays on argon2: the legacy
            # cluster token always, and a custom key while
            # ``GATEWAY_AUTH_ALLOW_CUSTOM_KEYS`` is off. Nothing here knows
            # which -- backfilling a custom key is the same code path as
            # backfilling a generated one, and has to stay that way, since the
            # switch can be turned back on and keys created while it was off
            # have to converge without being touched by hand.
            return
        if api_key.id in _backfill_in_flight:
            return
        # Hold a reference: a bare create_task may be collected mid-flight.
        task = asyncio.create_task(
            _backfill_secret_key_digest(
                api_key.id,
                api_key.access_key,
                digest,
                expected_current=api_key.secret_key_digest,
            )
        )
        # Marked in flight only once the task exists, and safe to do after
        # ``create_task`` because the coroutine cannot run -- and so cannot reach
        # its ``finally`` -- before this synchronous function yields.
        _backfill_in_flight.add(api_key.id)
        _backfill_tasks.add(task)
        task.add_done_callback(_backfill_tasks.discard)
    except Exception:
        logger.exception(
            f"Failed to schedule secret key digest backfill for {api_key.id}"
        )


async def _backfill_secret_key_digest(
    api_key_id: int,
    access_key: str,
    digest: str,
    expected_current: Optional[str] = None,
) -> None:
    """Store ``digest`` for ``api_key_id``, unless the row moved under us.

    The update is a compare-and-set against the value the caller read, so
    concurrent authentications of the same key collapse into one effective write,
    and a value another process wrote in the meantime is never clobbered.
    ``expected_current`` is NULL for a key that predates the column and the old
    string when replacing one this build cannot parse -- an unusable value is
    worth nothing, so leaving it in place would pin the key to argon2 forever.

    ``updated_at`` is assigned its own value on purpose: the column carries
    ``onupdate``, which fires on a bulk UPDATE too, and naming it in the SET
    clause is what suppresses that. Otherwise the first wave after an upgrade
    would restamp every API key -- a user-visible change, and one the API sorts
    on -- for a derived column the user never set.
    """
    try:
        async with async_session() as session:
            guard = (
                ApiKey.secret_key_digest.is_(None)
                if expected_current is None
                else ApiKey.secret_key_digest == expected_current
            )
            await session.execute(
                update(ApiKey)
                .where(ApiKey.id == api_key_id, guard)
                .values(secret_key_digest=digest, updated_at=ApiKey.updated_at)
            )
            await session.commit()
            # ``APIKeyService.get_by_access_key`` is cached, so without this the
            # next requests would keep re-verifying through argon2 until the entry
            # expired, and keep rescheduling this backfill.
            await delete_cache_by_key(
                APIKeyService(session).get_by_access_key, access_key
            )
    except Exception:
        # Purely an optimization: the key keeps verifying through argon2, and the
        # next request retries. Keep the traceback -- a failure here is either a
        # DB problem or a bug, and both need the stack to diagnose.
        logger.exception(f"Failed to backfill secret key digest for {api_key_id}")
    finally:
        _backfill_in_flight.discard(api_key_id)


async def _verify_secret_against_key(api_key: ApiKey, plaintexts: List[str]) -> bool:
    """Check the credential's presentations against the row's verifiers.

    The digest goes first when the row carries a usable one: it covers the
    same plaintext as the argon2 hash and costs microseconds. argon2 is the
    permanent fallback, so a missing or unparsable value costs the request
    the slow path instead of locking a valid key out.
    """
    if secret_key_digest_usable(api_key.secret_key_digest):
        # A few microseconds, and cheap enough to stay on the event loop.
        # Only secrets this server generated ever get a digest, so a fast
        # hash here is not a downgrade -- see security.new_secret_key_digest.
        return any(
            verify_secret_key_digest(api_key.secret_key_digest, plaintext)
            for plaintext in plaintexts
        )

    if api_key.secret_key_digest and api_key.id not in _warned_unusable_digest:
        _warned_unusable_digest.add(api_key.id)
        logger.warning(
            f"API key {api_key.id} has an unusable secret_key_digest; "
            "verifying via argon2 and replacing the value. The column held "
            "something this version cannot parse."
        )
    # argon2 verification is synchronous and CPU-bound; run it off the
    # event loop so concurrent requests keep flowing instead of
    # serializing behind each hash.
    for plaintext in plaintexts:
        verified = await asyncio.to_thread(
            verify_hashed_secret, api_key.hashed_secret_key, plaintext
        )
        if verified:
            # The plaintext is in hand exactly here, and only here, for a key
            # that predates the digest column. Fill it in so the next request
            # takes the fast path.
            _schedule_secret_key_digest_backfill(api_key, plaintext)
            return True
    return False


async def verify_api_key(api_key: ApiKey, plaintexts: List[str]) -> bool:
    """Check a live key against the credential presentations allowed by its caller."""
    if api_key.expires_at is not None and api_key.expires_at <= datetime.now(
        timezone.utc
    ):
        return False
    return await _verify_secret_against_key(api_key, plaintexts)


_OPENAPI_AUTH_SCHEMES = (
    basic_auth,
    bearer_auth,
    api_key_header_auth,
    cookie_auth,
)


def _dependant_uses_current_user(dependant) -> bool:
    stack = [dependant]
    seen = set()
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if getattr(current, "call", None) is get_current_user:
            return True
        stack.extend(getattr(current, "dependencies", ()) or ())
    return False


def apply_auth_openapi_security(app: FastAPI) -> None:
    """Attach HTTPBasic/HTTPBearer/APIKeyHeader/APIKeyCookie OpenAPI security
    metadata to routes depending on ``get_current_user`` without adding
    per-request runtime security sub-dependencies."""
    base_openapi = app.openapi

    def _custom_openapi():
        if app.openapi_schema is not None:
            return app.openapi_schema
        schema = base_openapi()
        secured_ops = set()
        for route in app.routes:
            if not isinstance(route, APIRoute) or not route.include_in_schema:
                continue
            if _dependant_uses_current_user(route.dependant):
                for method in route.methods or ():
                    secured_ops.add((route.path_format, method.lower()))
        if secured_ops:
            security_schemes = schema.setdefault("components", {}).setdefault(
                "securitySchemes", {}
            )
            scheme_requirements = []
            for scheme in _OPENAPI_AUTH_SCHEMES:
                security_schemes.setdefault(
                    scheme.scheme_name,
                    jsonable_encoder(scheme.model, by_alias=True, exclude_none=True),
                )
                scheme_requirements.append({scheme.scheme_name: []})
            paths = schema.get("paths", {})
            for path, method in secured_ops:
                operation = paths.get(path, {}).get(method)
                if not isinstance(operation, dict):
                    continue
                op_security = operation.setdefault("security", [])
                for req in scheme_requirements:
                    if req not in op_security:
                        op_security.append(req)
        app.openapi_schema = schema
        return schema

    app.openapi = _custom_openapi


async def _get_api_token_candidates(
    session: Optional[AsyncSession], access_key: str
) -> List[ApiKey]:
    """An exact key owns its credential; legacy markers are independent candidates."""
    if access_key and parse_hyphen_uuid(access_key) is None:
        cached_key = get_cache_by_key_sync(APIKeyService.get_by_access_key, access_key)
        if cached_key is not None:
            return [cached_key]
        api_key = await APIKeyService(session).get_by_access_key(access_key)
        if api_key is not None:
            return [api_key]

    service = APIKeyService(session)

    # Both representations can coexist, so a lookup hit alone cannot choose
    # which deployment-token row owns the presented secret.
    candidates = []
    for marker in (LEGACY_TOKEN_ACCESS_KEY, ""):
        api_key = await service.get_by_access_key(marker)
        if api_key is not None:
            candidates.append(api_key)
    return candidates


async def get_user_from_api_token(
    session: Optional[AsyncSession], token: str
) -> Tuple[Optional[Principal], Optional[ApiKey]]:
    try:
        access_key, secret_key = get_key_pair(token)
        candidates = await _get_api_token_candidates(session, access_key)
        if not candidates:
            return None, None

        # ``get_by_access_key`` returns a detached ApiKey with all columns
        # already loaded, so reading its fields no longer needs the DB
        # connection. Hand the pooled connection back *before* the argon2
        # verify: the verify is deliberately expensive and CPU-bound, and
        # holding a connection idle across it starves the pool under load.
        # rollback() is safe -- this lookup is read-only.
        if session is not None:
            await session.rollback()

        for api_key in candidates:
            # Deployment-token rows can hash the UUID-wrapped secret or the
            # whole configured token. Standard-shaped tokens reaching this
            # fallback need one argon2 verify per row, against the whole string.
            # An exact access-key match always hashes the secret portion alone.
            plaintexts = [secret_key]
            if is_legacy_token_access_key(api_key.access_key):
                valid, parsed_access, _ = is_valid_format(token)
                if valid and parse_hyphen_uuid(parsed_access) is None:
                    plaintexts = [token]
                elif token != secret_key:
                    plaintexts.append(token)

            if await verify_api_key(api_key, plaintexts):
                user: Optional[User] = get_cache_by_key_sync(
                    UserService.get_by_id, api_key.user_id
                )
                if user is None:
                    user = await UserService(session).get_by_id(
                        user_id=api_key.user_id,
                    )
                if user is None:
                    return None, None
                return user, api_key
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to get user: {e}")

    return None, None


# ``api_keys.id`` is a 32-bit serial. A larger value parses fine as a Python
# int and only fails at the driver, as a DataError the caller would surface as
# a 500 -- so the range is part of "is this a key ref", not a database concern.
_MAX_KEY_REF = 2**31 - 1


def _parse_key_ref(key_ref: str) -> Optional[int]:
    try:
        key_id = int(key_ref)
    except ValueError:
        logger.debug("Ignoring asserted identity: key ref is not an id")
        return None
    if not 0 < key_id <= _MAX_KEY_REF:
        logger.debug("Ignoring asserted identity: key ref is out of range")
        return None
    return key_id


async def authenticate_gateway_asserted_identity(
    request: Request, session: AsyncSession
) -> Tuple[Optional[User], Optional[ApiKey]]:
    """Resolve an identity the gateway states it has already authenticated.

    The gateway plugin verifies the secret locally for keys that carry a
    ``secret_key_digest`` and then calls ``/token-auth`` with the identity in a
    header and no credential at all, so this stands in for authentication on
    that path -- the server only evaluates policy afterwards.

    The assertion is honoured *only* behind ``gateway_token_auth``. That check
    is the whole trust boundary here: authentication no longer happens on this
    path, so without it any client could name any ``access_key`` and nothing
    else would stop it. A missing or wrong gateway token makes this a no-op and
    the caller falls through to ordinary credential authentication, which is
    also what a client forging the header gets.

    Returns ``(None, None)`` whenever the assertion cannot be honoured -- no
    header, no gateway token, or a key that is gone, expired, or owned by a
    deactivated principal. The caller then treats the request as
    unauthenticated, which is what the credential path would have done for a
    revoked key anyway; on a PUBLIC route that still means allowed with the
    ``'none'`` consumer, exactly as today.

    An honoured assertion settles through the same funnel as the credential
    path: identity attached to ``request.state``, then the
    ``on_authenticated`` hooks. The gateway verified the credential, not
    the policy, so plugin policy applies to an asserted identity exactly as
    it does to a presented one, and a hook rejection propagates from here.
    """
    # No gateway, no gateway assertions. Defence in depth rather than a check
    # that carries weight on its own -- the gateway token below is the boundary
    # -- but with the gateway disabled these headers can only be a client's, so
    # there is no reason to be reachable. Mirrors client_ip_getter, which gates
    # its own trust in gateway-set headers the same way.
    server_config: Config = request.app.state.server_config
    if server_config.gateway_mode == GatewayModeEnum.disabled:
        return None, None

    access_key = request.headers.get(GATEWAY_ASSERTED_ACCESS_KEY_HEADER)
    key_ref = request.headers.get(GATEWAY_ASSERTED_KEY_REF_HEADER)
    if not access_key and not key_ref:
        return None, None
    try:
        gateway_token_auth(request)
    except UnauthorizedException:
        logger.debug("Ignoring asserted identity: gateway token missing or invalid")
        return None, None

    api_key: Optional[ApiKey] = None
    if access_key:
        api_key = await APIKeyService(session).get_by_access_key(access_key)
    else:
        key_id = _parse_key_ref(key_ref)
        if key_id is None:
            return None, None
        # Detached like the access-key branch above, which goes through a cached
        # service that expunges. Harmless either way under
        # ``expire_on_commit=False``, but two paths returning objects with
        # different session affinity is a difference waiting to matter.
        api_key = await ApiKey.one_by_id(session, key_id)
        if api_key is not None:
            session.expunge(api_key)
    if api_key is None:
        return None, None
    # The access-key branch is already filtered by ``get_by_access_key``; the
    # ref branch reads the row by id and is not. Checked here so both branches
    # -- and the gateway's own table, which the assertion came from -- agree on
    # what a deleted key is.
    if api_key.deleted_at is not None:
        return None, None
    if api_key.expires_at is not None and api_key.expires_at <= datetime.now(
        timezone.utc
    ):
        return None, None

    user: Optional[User] = await UserService(session).get_by_id(user_id=api_key.user_id)
    if user is None or not user.is_active:
        return None, None
    # A SYSTEM principal is never something the gateway is in a position to
    # assert: those keys are kept out of its tables precisely because one of
    # them -- the cluster registration token -- is what ai-proxy puts into
    # ``Authorization`` on every fallback trip. If one ever reached the tables
    # anyway, the plugin would authenticate that credential as the system
    # identity and assert it here, and policy would then be evaluated for the
    # platform's own subject. Filtering on the gateway side is the primary
    # defence; refusing it here means a lapse there cannot escalate. Nothing
    # legitimate is lost: workers authenticate with a credential, not an
    # assertion.
    if user.kind == PrincipalType.SYSTEM:
        logger.warning(
            "Refusing a gateway-asserted identity for SYSTEM principal "
            f"{user.id}: these keys must never reach the gateway's tables."
        )
        return None, None

    # Settle through the same funnel as the credential path: identity
    # attached to request.state, then the ``on_authenticated`` hooks. The
    # gateway verified the credential, not the policy, so an asserted
    # identity is subject to exactly the plugin policy a presented one is,
    # and a hook rejection propagates from here.
    await _settle_authentication(request, session, user, api_key, None)
    return user, api_key


async def authenticate_user(
    session: AsyncSession, username: str, password: str
) -> User:
    user = await UserService(session).get_by_username(username)
    if not user:
        raise UnauthorizedException(message="Incorrect username or password")

    if not await verify_password(session, user.id, password):
        raise UnauthorizedException(message="Incorrect username or password")

    if not user.is_active:
        raise UnauthorizedException(message="User account is deactivated")

    return user


async def worker_auth(
    request: Request,
    bearer_token: Annotated[
        Optional[HTTPAuthorizationCredentials], Depends(bearer_auth)
    ] = None,
    x_api_key: Annotated[Optional[str], Depends(api_key_header_auth)] = None,
) -> None:
    """Require a worker or registration token for worker management APIs."""
    token_value = (bearer_token.credentials if bearer_token else None) or x_api_key
    if not token_value:
        raise UnauthorizedException(message="Invalid authentication credentials")
    token = request.app.state.token
    config: Config = request.app.state.config
    registration_token = config.token
    if token_value in [token, registration_token]:
        return
    raise UnauthorizedException(message="Invalid authentication credentials")


async def worker_proxy_auth(
    request: Request,
    bearer_token: Annotated[
        Optional[HTTPAuthorizationCredentials], Depends(bearer_auth)
    ] = None,
    x_api_key: Annotated[Optional[str], Depends(api_key_header_auth)] = None,
) -> None:
    """Require internal credentials on every Worker inference proxy target."""
    await worker_auth(request, bearer_token, x_api_key)


def get_scopes(
    request: Request, _current_user: Annotated[User, Depends(get_current_user)]
) -> List[str]:
    api_key: ApiKey = getattr(request.state, "api_key", None)
    if api_key is not None:
        return api_key.scope
    return [PermissionScope.ALL]


async def inference_scope(
    request: Request, _current_user: Annotated[User, Depends(get_current_user)]
):
    scopes = get_scopes(request, _current_user)
    if PermissionScope.ALL not in scopes and PermissionScope.INFERENCE not in scopes:
        raise ForbiddenException(
            message="API key does not have permission to access inference features"
        )


async def management_scope(
    request: Request, _current_user: Annotated[User, Depends(get_current_user)]
):
    scopes = get_scopes(request, _current_user)
    if PermissionScope.ALL not in scopes and PermissionScope.MANAGEMENT not in scopes:
        raise ForbiddenException(
            message="API key does not have permission to access management features"
        )


async def authenticate_worker_by_request_headers(
    header_dict: Dict[str, str],
    validate_proxy: Optional[bool] = None,
) -> Optional[Principal]:
    """
    Authenticate a worker based on request headers, used for both WebSocket and non-WebSocket requests.
    For WebSocket requests, the Bearer token is expected in the "Authorization" header.
    For non-WebSocket requests (e.g. HTTP requests to the proxy), the Bearer token can be in either "Authorization"
    or "Proxy-Authorization" header, with "Proxy-Authorization" taking precedence if both are present.
    """
    headers = Headers(header_dict)
    authorization: Optional[str] = None
    if validate_proxy:
        authorization = headers.get("Proxy-Authorization")
    elif validate_proxy is not None:
        authorization = headers.get("Authorization")
    else:
        # if validate_proxy is None, it means we are in a context where both headers could be used (e.g. WebSocket connection from the proxy)
        # in this case we give precedence to Proxy-Authorization if it exists, otherwise fall back to Authorization
        authorization = headers.get("Proxy-Authorization") or headers.get(
            "Authorization"
        )
    async with async_session() as session:
        scheme, credentials = get_authorization_scheme_param(authorization)
        if not (authorization and scheme and credentials) or scheme.lower() != "bearer":
            return None
        bearer_token = HTTPAuthorizationCredentials(
            scheme=scheme, credentials=credentials
        )
        user, _ = await get_user_from_api_token(session, bearer_token.credentials)
        if user is None:
            return None
        # ``user.worker`` is populated by ``UserService.get_by_id`` via
        # selectinload — no extra fetch needed.
        return user


async def authenticate_proxy_request_headers(header_dict: Dict[str, str]) -> bool:
    """Authenticate a request to the server's forward proxy (tunnel mode).

    Every proxied request must authenticate, metrics scrapes included: the
    proxy reaches hosts the caller cannot, so a request that names its own
    target must carry an internal credential.

    Accepts a Bearer token in ``Proxy-Authorization`` (the hop credential,
    preferred) or ``Authorization`` (end-to-end, as sent by Prometheus's
    ``authorization`` scrape-config section through a forward proxy). The
    credential is either:

    * the derived gateway token — designed to be transmitted and compared
      server-side (see ``Config.get_derived_gateway_token``), held by the
      gateway and the built-in Prometheus scraper, or
    * a SYSTEM principal's API key, the same check worker WebSocket registration
      and ``pd.membership`` hops use (``Proxy-Authorization`` rides this
      path too).

    The gateway token authenticates the hop only, never the target.
    Whenever it rides ``Authorization`` — an end-to-end header the proxy
    forwards — it is consumed here, whichever credential ends up
    authenticating the request. A token in ``Proxy-Authorization`` needs
    no such handling: hop-by-hop headers are stripped before forwarding.
    """
    headers = Headers(header_dict)
    authorization = headers.get("Proxy-Authorization") or headers.get("Authorization")
    scheme, credentials = get_authorization_scheme_param(authorization)
    if scheme.lower() != "bearer" or not credentials:
        return False
    gateway_token = get_global_config().get_derived_gateway_token()

    # compare_digest raises TypeError on str arguments containing
    # non-ASCII characters, and a client-supplied header can carry them;
    # comparing the UTF-8 encodings keeps the comparison constant-time.
    auth_header = headers.get("Authorization")
    if auth_header:
        _, auth_credentials = get_authorization_scheme_param(auth_header)
        if auth_credentials and hmac.compare_digest(
            auth_credentials.encode("utf-8"), gateway_token.encode("utf-8")
        ):
            for key in [k for k in header_dict if k.lower() == "authorization"]:
                del header_dict[key]

    if hmac.compare_digest(credentials.encode("utf-8"), gateway_token.encode("utf-8")):
        return True
    principal = await authenticate_worker_by_request_headers(
        header_dict, validate_proxy=None
    )
    return principal is not None and principal.kind == PrincipalType.SYSTEM


class BearerTokenAuthenticator(WebsocketAuthenticator):
    """Websocket authenticator that verifies bearer tokens via the main server."""

    token: Optional[str]

    def __init__(
        self,
        token: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
    ):
        self.token = token
        if not self.token and headers:
            parsed_headers = Headers(headers)
            self.token = parsed_headers.get("Authorization", "").replace("Bearer ", "")

    def inject_headers(
        self,
        headers: Dict[str, str],
    ) -> None:
        # No need to inject headers for outgoing connections from the proxy
        for key in list(headers.keys()):
            if key.lower() == "authorization":
                headers.pop(key)
        if self.token:
            headers.setdefault("Authorization", f"Bearer {self.token}")

    async def authenticate(self, websocket: WebSocket) -> bool:
        user = await authenticate_worker_by_request_headers(
            websocket.headers, validate_proxy=False
        )
        if user is None:
            return False
        if user.worker is None:
            logger.debug(
                f"Authenticated user {user.id} with bearer token but it is not associated with any worker"
            )
            return False
        # The principal and its worker come from a cache that outlives a
        # change of the worker's address, so the worker row bound to the
        # principal is read again: the tunnel may only claim the addresses
        # the worker has now.
        async with async_session() as session:
            worker = await Worker.one_by_field(session, "system_principal_id", user.id)
        if worker is None:
            logger.debug(
                f"Authenticated user {user.id} with bearer token but it is no longer bound to a worker"
            )
            return False
        if websocket.headers.get("x-client-id") != worker.worker_uuid:
            logger.debug(
                f"Authenticated worker {worker.id} with bearer token but client_id {websocket.headers.get('x-client-id')} does not match worker_uuid {worker.worker_uuid}"
            )
            return False
        websocket.scope["user"] = user
        websocket.scope["worker"] = worker
        return True
