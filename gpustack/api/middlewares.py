from datetime import datetime, timezone
import functools
import http.cookies
import json
import logging
import re
import time
from typing import Optional, Set, Union
from uuid import uuid4
from fastapi import Request, status
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
)
from jwt import InvalidTokenError
from starlette._utils import get_route_path
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import ClientDisconnect, cookie_parser
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types import CompletionUsage
from openai.types.audio.transcription_create_response import (
    Transcription,
)
from openai.types.create_embedding_response import (
    Usage as EmbeddingUsage,
)
from gpustack.api.exceptions import ErrorResponse, request_error_log_path
from gpustack.observability.tracing import (
    trace_inference_http,
    trace_log_fields,
)
from gpustack.routes.rerank import RerankResponse, RerankUsage
from gpustack.schemas.images import ImageGenerationChunk, ImagesResponse
from gpustack.schemas.model_usage import OperationEnum
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.models import Model
from gpustack.schemas.users import User
from gpustack.security import JWTManager
from gpustack import envs
from gpustack.api.auth import SESSION_COOKIE_NAME

from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    accumulate_gateway_metrics,
)
from gpustack.api.types.openai_ext import CreateEmbeddingResponseExt, CompletionExt

logger = logging.getLogger(__name__)
inference_access_logger = logging.getLogger("gpustack.inference.access")

GPUSTACK_REQUEST_ID_HEADER = "X-GPUStack-Request-Id"
_VLLM_PD_RESPONSE_ID = re.compile(
    r"(?:chatcmpl-|cmpl-)"
    r"(___prefill_addr_[A-Za-z0-9_.:\[\]-]{1,256}"
    r"___decode_addr_[A-Za-z0-9_.:\[\]-]{1,256}_[0-9a-fA-F]{32})"
)


class InferenceAccessMiddleware:
    """Assign a request ID before authentication and optionally log responses."""

    def __init__(self, app: ASGIApp, paths: Set[str], *, log_access: bool = False):
        self.app = app
        self.paths = paths
        self.log_access = log_access

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        path = get_route_path(scope)
        if path not in self.paths:
            await self.app(scope, receive, send)
            return

        request_id = str(uuid4())
        headers = MutableHeaders(scope=scope)
        # Public callers cannot choose the platform trace or sampling decision.
        for name in ("traceparent", "tracestate"):
            del headers[name]
        headers["X-Request-Id"] = request_id
        del headers[GPUSTACK_REQUEST_ID_HEADER]
        access = {"request_id": request_id, "method": "POST", "path": path}
        state = scope.setdefault("state", {})
        state["inference_request_id"] = request_id
        if self.log_access:
            state["inference_access"] = access
        start = time.monotonic()

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                access["response_code"] = message["status"]
                MutableHeaders(scope=message)[GPUSTACK_REQUEST_ID_HEADER] = request_id
            await send(message)

        async def record_access(scope: Scope, receive: Receive, send: Send) -> None:
            try:
                await self.app(scope, receive, send)
            except ClientDisconnect:
                raise
            except Exception:
                if "response_code" not in access:
                    response = PlainTextResponse(
                        "Internal Server Error",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    )
                    await response(scope, receive, send)
                raise
            finally:
                access["duration"] = round((time.monotonic() - start) * 1000)
                if self.log_access:
                    inference_access_logger.info(
                        "POST %s %s request_id=%s",
                        path,
                        access.get("response_code", "-"),
                        request_id,
                        extra={**access, **trace_log_fields()},
                    )

        tracer = getattr(scope["app"].state, "inference_tracer", None)
        if tracer is None:
            await record_access(scope, receive, send_with_request_id)
        else:
            await trace_inference_http(
                record_access,
                scope,
                receive,
                send_with_request_id,
                tracer,
                f"POST {path}",
                {
                    "http.request.method": "POST",
                    "http.route": path,
                    "gpustack.request_id": request_id,
                },
            )


@functools.lru_cache(maxsize=1)
def _warn_about_missing_start_time() -> None:
    """Per-process warn-once for the RequestTimeMiddleware misconfiguration.

    ``lru_cache`` keeps the latch encapsulated inside the function — there's
    no module-level mutable state to track or reset in tests.
    """
    logger.warning(
        "request.state.start_time missing in record_model_usage; "
        "RequestTimeMiddleware may not be registered or runs after "
        "ModelUsageMiddleware. Falling back to now() — started_at and "
        "completed_at on the audit row will be equal until this is fixed."
    )


_SESSION_COOKIE_PREFIX = f"{SESSION_COOKIE_NAME}="
# Shared state key between outer ModelUsageMiddleware (which buffers
# non-streaming 200 responses) and inner RequestTimeMiddleware (which stays
# inside ModelUsageMiddleware so unhandled middleware errors still reach
# InferenceAccessMiddleware and registered exception handlers).
_USAGE_RESPONSE_BUFFERED_KEY = "_usage_response_buffered"

_MODEL_USAGE_PATHS = {
    "/v1-openai/chat/completions": (ChatCompletion, OperationEnum.CHAT_COMPLETION),
    "/v1/chat/completions": (ChatCompletion, OperationEnum.CHAT_COMPLETION),
    "/v1-openai/completions": (CompletionExt, OperationEnum.COMPLETION),
    "/v1/completions": (CompletionExt, OperationEnum.COMPLETION),
    "/v1-openai/embeddings": (CreateEmbeddingResponseExt, OperationEnum.EMBEDDING),
    "/v1/embeddings": (CreateEmbeddingResponseExt, OperationEnum.EMBEDDING),
    "/v1-openai/images/generations": (ImagesResponse, OperationEnum.IMAGE_GENERATION),
    "/v1/images/generations": (ImagesResponse, OperationEnum.IMAGE_GENERATION),
    "/v1-openai/images/edits": (ImagesResponse, OperationEnum.IMAGE_GENERATION),
    "/v1/images/edits": (ImagesResponse, OperationEnum.IMAGE_GENERATION),
    "/v1-openai/audio/speech": (FileResponse, OperationEnum.AUDIO_SPEECH),
    "/v1/audio/speech": (FileResponse, OperationEnum.AUDIO_SPEECH),
    "/v1-openai/audio/transcriptions": (
        Transcription,
        OperationEnum.AUDIO_TRANSCRIPTION,
    ),
    "/v1/audio/transcriptions": (Transcription, OperationEnum.AUDIO_TRANSCRIPTION),
    "/v1/rerank": (RerankResponse, OperationEnum.RERANK),
}


class RequestTimeMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        scope.setdefault("state", {})["start_time"] = datetime.now(timezone.utc)
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as e:
            if response_started and not scope.get("state", {}).get(
                _USAGE_RESPONSE_BUFFERED_KEY
            ):
                raise
            request = Request(scope)
            # Log the full traceback so unexpected errors don't disappear
            # behind the generic 500 response. The exception is otherwise
            # serialized only via str(e), which often hides the real cause
            # (validation errors, attribute errors with terse repr, etc.).
            logger.exception(
                "Unhandled exception in request %s %s",
                request.method,
                request_error_log_path(request),
            )
            response = JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(
                    code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    reason="Internal Server Error",
                    message=f"Unexpected error occurred: {e}",
                ).model_dump(),
            )
            await response(scope, receive, send)


async def _record_non_streaming_usage(
    request: Request,
    response_body: bytes,
    content_type: Optional[str],
    response_class,
    operation: OperationEnum,
) -> None:
    if not content_type:
        return
    try:
        usage = None
        if content_type.lower().startswith("application/json"):
            response_dict = json.loads(response_body)
            _capture_pd_coordinator_id(request, response_dict)
            response_instance = response_class(**response_dict)
            if hasattr(response_instance, "usage"):
                usage = response_instance.usage

        await record_model_usage(request, usage, operation)
    except Exception as e:
        # Parser and validation errors can include the model response.
        logger.error("Error processing model usage (%s)", type(e).__name__)


async def _process_streaming_chunk_bytes(
    chunk: bytes,
    request: Request,
    response_class,
    operation: OperationEnum,
) -> bytes:
    try:
        parts = [
            processed_chunk
            async for processed_chunk in process_chunk(
                chunk, request, response_class, operation
            )
        ]
        return b"".join(parts)
    except Exception as e:
        logger.error("Error processing streaming response (%s)", type(e).__name__)
        return chunk


def _stream_response_class_for(response_class):
    if response_class is ChatCompletion:
        return ChatCompletionChunk
    if response_class is ImagesResponse:
        return ImageGenerationChunk
    return response_class


class _ModelUsageResponder:
    """Intercept ASGI response messages on tracked inference routes."""

    def __init__(
        self,
        scope: Scope,
        send: Send,
        response_class,
        operation: OperationEnum,
    ):
        self._scope = scope
        self._send = send
        self._response_class = response_class
        self._operation = operation
        self._request: Optional[Request] = None
        self._passthrough = False
        self._is_stream = False
        self._stream_response_class = response_class
        self._start_message: Optional[Message] = None
        self._body_chunks: list[bytes] = []

    async def __call__(self, message: Message) -> None:
        if self._passthrough:
            await self._send(message)
            return

        msg_type = message["type"]
        if msg_type == "http.response.start":
            await self._handle_start(message)
        elif msg_type == "http.response.body":
            await self._handle_body(message)
        else:
            if self._start_message is not None:
                # ASGI extensions such as http.response.pathsend replace the
                # response body; flush start headers first without emitting
                # body frames beforehand.
                await self._finish_non_streaming(send_body=False)
                self._passthrough = True
            await self._send(message)

    def _clear_buffered_state(self) -> None:
        self._start_message = None
        self._body_chunks.clear()
        state = self._scope.get("state")
        if state is not None:
            state.pop(_USAGE_RESPONSE_BUFFERED_KEY, None)

    async def _finish_non_streaming(self, *, send_body: bool) -> None:
        start_message = self._start_message
        response_body = b"".join(self._body_chunks)
        self._clear_buffered_state()
        content_type = Headers(raw=start_message.get("headers", ())).get("content-type")
        await _record_non_streaming_usage(
            self._request,
            response_body,
            content_type,
            self._response_class,
            self._operation,
        )
        await self._send(start_message)
        if send_body:
            await self._send(
                {
                    "type": "http.response.body",
                    "body": response_body,
                    "more_body": False,
                }
            )

    async def _handle_start(self, message: Message) -> None:
        if message["status"] != 200:
            self._clear_buffered_state()
            self._passthrough = True
            await self._send(message)
            return

        self._request = Request(self._scope)
        self._is_stream = bool(getattr(self._request.state, "stream", False))
        if self._is_stream:
            self._stream_response_class = _stream_response_class_for(
                self._response_class
            )
            await self._send(message)
        else:
            self._start_message = message
            self._scope.setdefault("state", {})[_USAGE_RESPONSE_BUFFERED_KEY] = True

    async def _handle_body(self, message: Message) -> None:
        chunk = message.get("body", b"")
        more_body = message.get("more_body", False)
        if self._is_stream:
            if not chunk:
                await self._send(message)
                return
            out = await _process_streaming_chunk_bytes(
                chunk, self._request, self._stream_response_class, self._operation
            )
            await self._send(
                {
                    "type": "http.response.body",
                    "body": out,
                    "more_body": more_body,
                }
            )
            return

        if chunk:
            self._body_chunks.append(chunk)
        if not more_body:
            await self._finish_non_streaming(send_body=True)


class ModelUsageMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        route_info = _MODEL_USAGE_PATHS.get(get_route_path(scope))
        if route_info is None:
            await self.app(scope, receive, send)
            return

        response_class, operation = route_info
        responder = _ModelUsageResponder(scope, send, response_class, operation)
        await self.app(scope, receive, responder)


def _capture_pd_coordinator_id(request: Request, response: Union[dict, str]) -> None:
    if getattr(request.state, "pd_coordinator_id_checked", False):
        return
    access = getattr(request.state, "inference_access", None)
    if access is None:
        return
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except (ValueError, RecursionError):
            return

    response_id = response.get("id") if isinstance(response, dict) else None
    if not isinstance(response_id, str) or not response_id:
        return

    request.state.pd_coordinator_id_checked = True
    match = _VLLM_PD_RESPONSE_ID.fullmatch(response_id)
    if match:
        access["pd_coordinator_id"] = match[1]


async def _resolve_direct_consumer_org(
    request: Request, user: User, raw_header: str
) -> Union[str, None]:
    """Validate a cookie-authed request's ``X-Organization-Id`` before it can
    become ``consumer_principal_id`` on a usage row.

    The direct (non-gateway) inference path has no api_key, so the raw client
    header would otherwise flow straight into ``consumer_principal_id`` — and
    a spoofed / stale id (a principal that doesn't exist) would violate the FK
    to ``principals`` and roll back the entire usage flush batch, dropping
    every user's buffered usage for that window.

    Resolve it through the same ``get_tenant_context`` the API routes use: it
    validates existence + membership (and applies api_key precedence), and its
    ``current_principal_id`` is the validated active principal. Return it as a
    string, or ``None`` on any failure (bad id / not a member) so the collector
    falls back to attributing the usage to the caller themselves. Best-effort —
    attribution must never break usage recording.
    """
    from gpustack.api.tenant import resolve_tenant_context
    from gpustack.server.db import async_session

    try:
        async with async_session() as session:
            ctx = await resolve_tenant_context(
                request, user, x_organization_id=raw_header, session=session
            )
        cpid = ctx.current_principal_id
        return str(cpid) if cpid is not None else None
    except Exception as e:
        logger.debug(f"Ignoring unresolved X-Organization-Id for usage: {e}")
        return None


async def record_model_usage(
    request: Request,
    usage: Union[CompletionUsage, EmbeddingUsage, RerankUsage, None],
    operation: OperationEnum,
):
    total_tokens = getattr(usage, 'total_tokens', 0) or 0
    prompt_tokens = getattr(usage, 'prompt_tokens', total_tokens) or total_tokens
    completion_tokens = (
        getattr(usage, 'completion_tokens', total_tokens - prompt_tokens)
        or total_tokens - prompt_tokens
    )
    prompt_token_details = (
        getattr(usage, "prompt_tokens_details", None) if usage else None
    )
    input_cached_tokens = 0
    if prompt_token_details:
        if isinstance(prompt_token_details, dict):
            input_cached_tokens = prompt_token_details.get("cached_tokens", 0) or 0
        else:
            input_cached_tokens = getattr(prompt_token_details, "cached_tokens", 0) or 0

    user: User = request.state.user
    model: Model = request.state.model
    api_key: ApiKey | None = getattr(request.state, "api_key", None)

    # Active tenant of this call. An api_key pins the consumer to its owner
    # (resolved downstream from ``api_key.owner_principal_id``), so it takes
    # precedence — when a key is present we ignore the header entirely. That
    # also means the gateway path never depends on this: its inference is
    # api_key-authed, so ``organization_id`` is ignored downstream and needs no
    # guarding here. Only the direct (cookie-authed) path — the Playground,
    # whose fetch wrapper attaches ``X-Organization-Id`` — reaches the header
    # branch below, and there the value is client-controlled. Validate it
    # before it becomes ``consumer_principal_id`` (which FKs ``principals``): an
    # unvalidated id straight from the header would let a spoofed / stale value
    # violate that FK and roll back the whole usage flush batch.
    organization_id = None
    if api_key is None:
        raw_organization_id = request.headers.get("x-organization-id")
        if raw_organization_id:
            organization_id = await _resolve_direct_consumer_org(
                request, user, raw_organization_id
            )

    # Reaching this function means the canonical usage chunk was observed,
    # so the report is ``completed=True``. Wall-clock anchors come from
    # RequestTimeMiddleware (start) and now (completion); the unified
    # flusher uses ``completed_at`` to choose the billing period.
    now = datetime.now(timezone.utc)
    started_at = getattr(request.state, "start_time", None)
    first_response_at = getattr(request.state, "first_token_time", None)
    ttft_ms = None
    if started_at is not None and first_response_at is not None:
        ttft_ms = max(0, int((first_response_at - started_at).total_seconds() * 1000))
    if started_at is None:
        # Falling back to ``now`` means request duration collapses to ~0,
        # which silently breaks SLO/latency analytics built off of
        # (completed_at - started_at). Surface the misconfiguration once
        # without flooding the log on every request.
        _warn_about_missing_start_time()
        started_at = now
    metric = ModelUsageMetrics(
        model=model.name,
        input_token=prompt_tokens,
        output_token=completion_tokens,
        total_token=total_tokens,
        input_cached_token=input_cached_tokens,
        request_count=1,
        completed=True,
        started_at=int(started_at.timestamp() * 1000),
        completed_at=int(now.timestamp() * 1000),
        ttft_ms=ttft_ms,
        request_id=getattr(request.state, "inference_request_id", None),
        user_id=user.id if user is not None else None,
        model_id=model.id,
        model_route_id=getattr(request.state, "model_route_id", None),
        # Capture cluster_id at request time so it survives a later model
        # delete; the unified flusher prefers this over re-reading the
        # live model row.
        cluster_id=getattr(model, "cluster_id", None),
        access_key=api_key.access_key if api_key is not None else None,
        operation=operation,
        organization_id=organization_id,
    )
    await accumulate_gateway_metrics([metric])


async def process_chunk(
    chunk,
    request,
    response_class,
    operation: OperationEnum,
):
    if not hasattr(request.state, 'first_token_time'):
        request.state.first_token_time = datetime.now(timezone.utc)

    # each chunk may contain multiple data lines
    lines = chunk.decode("utf-8").split("\n\n")
    for line in lines[:-1]:
        if not line.startswith('data: '):
            # skip non-data SSE messages
            yield f"{line}\n\n".encode("utf-8")
            continue

        data = line.split('data: ')[-1]
        if data.startswith('[DONE]'):
            yield "data: [DONE]\n\n".encode("utf-8")
            continue

        if '"usage":' in data:
            response_dict = json.loads(data)
            _capture_pd_coordinator_id(request, response_dict)
            response_chunk = response_class(**response_dict)

            if is_usage_chunk(response_chunk):
                await record_model_usage(request, response_chunk.usage, operation)

                # Fill rate metrics. These are extended info not included in OAI APIs.
                # llama-box provides them out-of-the-box. Align with other backends here.
                if should_add_metrics(response_dict):
                    add_metrics(response_dict, request, response_chunk)

            yield f"data: {json.dumps(response_dict, separators=(',', ':'))}\n\n".encode(
                "utf-8"
            )
        else:
            if "___prefill_addr_" in line:
                _capture_pd_coordinator_id(request, line.removeprefix("data: "))
            yield f"{line}\n\n".encode("utf-8")


def should_add_metrics(response_dict):
    if not isinstance(response_dict, dict):
        return False

    usage = response_dict.get('usage', {})

    return 'prompt_tokens' in usage and 'tokens_per_second' not in usage


def add_metrics(response_dict, request, response_chunk):
    now = datetime.now(timezone.utc)
    time_to_first_token_ms = (
        request.state.first_token_time - request.state.start_time
    ).total_seconds() * 1000

    tokens_after_first = max(response_chunk.usage.completion_tokens - 1, 1)
    time_per_output_token_ms = (
        (now - request.state.first_token_time).total_seconds()
        * 1000
        / tokens_after_first
    )

    tokens_per_second = (
        1000 / time_per_output_token_ms if time_per_output_token_ms > 0 else 0
    )

    response_dict['usage'].update(
        {
            "time_to_first_token_ms": time_to_first_token_ms,
            "time_per_output_token_ms": time_per_output_token_ms,
            "tokens_per_second": tokens_per_second,
        }
    )


def _build_session_cookie_header(value: str, *, secure: bool = False) -> bytes:
    cookie: http.cookies.SimpleCookie = http.cookies.SimpleCookie()
    cookie[SESSION_COOKIE_NAME] = value
    max_age = envs.JWT_TOKEN_EXPIRE_MINUTES * 60
    cookie[SESSION_COOKIE_NAME]["max-age"] = max_age
    cookie[SESSION_COOKIE_NAME]["expires"] = max_age
    cookie[SESSION_COOKIE_NAME]["path"] = "/"
    cookie[SESSION_COOKIE_NAME]["httponly"] = True
    cookie[SESSION_COOKIE_NAME]["samesite"] = "lax"
    if secure:
        cookie[SESSION_COOKIE_NAME]["secure"] = True
    return cookie.output(header="").strip().encode("latin-1")


def _response_sets_session_cookie(raw_headers) -> bool:
    for value in Headers(raw=raw_headers).getlist("set-cookie"):
        if value.lstrip().startswith(_SESSION_COOKIE_PREFIX):
            return True
    return False


def _maybe_refresh_session_cookie(scope: Scope, token: str) -> Optional[bytes]:
    app = scope.get("app")
    jwt_manager: Optional[JWTManager] = (
        getattr(app.state, "jwt_manager", None) if app is not None else None
    )
    if jwt_manager is None:
        return None
    try:
        payload = jwt_manager.decode_jwt_token(token)
        if payload['exp'] - time.time() < 15 * 60:
            new_token = jwt_manager.create_jwt_token(username=payload['sub'])
            return _build_session_cookie_header(
                new_token, secure=scope.get("scheme") == "https"
            )
    except (InvalidTokenError, KeyError):
        pass
    return None


class RefreshTokenMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        cookie_values = Headers(scope=scope).getlist("cookie")
        if not cookie_values:
            await self.app(scope, receive, send)
            return
        cookie_header = (
            cookie_values[0] if len(cookie_values) == 1 else "; ".join(cookie_values)
        )
        if SESSION_COOKIE_NAME not in cookie_header:
            await self.app(scope, receive, send)
            return

        token = cookie_parser(cookie_header).get(SESSION_COOKIE_NAME)
        if not token:
            await self.app(scope, receive, send)
            return

        set_cookie_bytes = _maybe_refresh_session_cookie(scope, token)
        if set_cookie_bytes is None:
            await self.app(scope, receive, send)
            return

        async def send_with_refreshed_cookie(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = message.get("headers", ())
                if not _response_sets_session_cookie(raw_headers):
                    headers = list(raw_headers)
                    headers.append((b"set-cookie", set_cookie_bytes))
                    message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_refreshed_cookie)


def is_usage_chunk(
    chunk: Union[ChatCompletionChunk, CompletionExt, ImageGenerationChunk],
) -> bool:
    choices = getattr(chunk, "choices", None)

    if not choices and chunk.usage:
        return True

    for choice in choices or []:
        if choice.finish_reason is not None and chunk.usage:
            return True

    return False
