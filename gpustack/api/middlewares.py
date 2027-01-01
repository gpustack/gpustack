from datetime import datetime, timezone
import functools
import http.cookies
import json
import logging
import re
import time
from typing import Any, Optional, Set, Union
from uuid import uuid4
from fastapi import Request, status
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
)
from jwt import InvalidTokenError
from pydantic import ValidationError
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
from gpustack.schemas.images import (
    ImageGenerationChunk,
    ImagesResponse,
    compute_image_usage,
    COMPLETED_IMAGE_EVENTS,
    finished_image_indexes,
    terminal_image_count,
)
from gpustack.schemas.audio import (
    compute_audio_speech_usage,
    compute_audio_transcription_usage,
    parse_audio_subtitle_duration_ms,
    parse_audio_transcription_duration_ms,
)
from gpustack.schemas.videos import compute_video_usage
from gpustack.schemas.model_usage import OperationEnum
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.models import Model
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.users import User
from gpustack.security import (
    JWTManager,
    parse_session_jwt_claims,
    session_revocation_key,
)
from gpustack.api.auth import (
    GATEWAY_HOP_HEADER,
    OIDC_ID_TOKEN_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    SSO_LOGIN_COOKIE_NAME,
    is_trusted_gateway_hop,
)

from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    ReportsClosedError,
    accumulate_gateway_metrics,
)
from gpustack.server.services import RevokedSessionService, UserService
from gpustack.server.worker_request import is_event_stream
from gpustack.api.types.openai_ext import CreateEmbeddingResponseExt, CompletionExt
from gpustack.utils.asgi import get_route_path

logger = logging.getLogger(__name__)
inference_access_logger = logging.getLogger("gpustack.inference.access")

GPUSTACK_REQUEST_ID_HEADER = "X-GPUStack-Request-Id"
GATEWAY_HOP_TRUSTED_STATE = "gateway_hop_trusted"
_VLLM_PD_RESPONSE_ID = re.compile(
    r"(?:chatcmpl-|cmpl-)"
    r"(___prefill_addr_[A-Za-z0-9_.:\[\]-]{1,256}"
    r"___decode_addr_[A-Za-z0-9_.:\[\]-]{1,256}_[0-9a-fA-F]{32})"
)


_GATEWAY_HOP_HEADER_BYTES = GATEWAY_HOP_HEADER.lower().encode("latin-1")


class GatewayHopMiddleware:
    """Trust and remove the gateway tracing marker at the server boundary."""

    def __init__(self, app: ASGIApp, cfg: Any):
        self.app = app
        self.cfg = cfg

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        # Fast path: skip Starlette Header/MutableHeaders allocation when the
        # gateway hop header is absent (the common case for direct worker traffic).
        raw_headers = scope.get("headers") or ()
        has_hop_header = any(
            k == _GATEWAY_HOP_HEADER_BYTES or k.lower() == _GATEWAY_HOP_HEADER_BYTES
            for k, _ in raw_headers
        )
        if not has_hop_header:
            scope.setdefault("state", {})[GATEWAY_HOP_TRUSTED_STATE] = False
            await self.app(scope, receive, send)
            return

        # Decide trust before removing every copy so no downstream forwarding
        # path can expose the tracing-only secret to workers or providers.
        trusted = is_trusted_gateway_hop(scope, self.cfg)
        scope.setdefault("state", {})[GATEWAY_HOP_TRUSTED_STATE] = trusted
        del MutableHeaders(scope=scope)[GATEWAY_HOP_HEADER]
        await self.app(scope, receive, send)


def _prepare_inference_headers(
    scope: Scope,
    gateway_downstream: bool,
    *,
    rewrite_request_headers: bool = True,
) -> str:
    headers = MutableHeaders(scope=scope)
    if not rewrite_request_headers:
        del headers[GPUSTACK_REQUEST_ID_HEADER]
        return str(uuid4())
    trusted_gateway = gateway_downstream and bool(
        scope.get("state", {}).get(GATEWAY_HOP_TRUSTED_STATE, False)
    )
    request_id = headers.get("X-Request-Id") if trusted_gateway else None
    request_id = request_id or str(uuid4())
    # Only a marked gateway hop may choose the trace parent and request ID.
    context_headers = ["tracestate"]
    if gateway_downstream:
        context_headers.append("baggage")
    if not trusted_gateway:
        context_headers.append("traceparent")
    for name in context_headers:
        del headers[name]
    headers["X-Request-Id"] = request_id
    del headers[GPUSTACK_REQUEST_ID_HEADER]
    return request_id


class InferenceAccessMiddleware:
    """Assign a request ID before authentication and optionally log responses."""

    def __init__(
        self,
        app: ASGIApp,
        paths: Set[str],
        *,
        log_access: bool = False,
        gateway_downstream: bool = False,
        rewrite_request_headers: bool = True,
    ):
        self.app = app
        self.paths = paths
        self.log_access = log_access
        self.gateway_downstream = gateway_downstream
        self.rewrite_request_headers = rewrite_request_headers

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        path = get_route_path(scope)
        if path not in self.paths:
            await self.app(scope, receive, send)
            return

        request_id = _prepare_inference_headers(
            scope,
            self.gateway_downstream,
            rewrite_request_headers=self.rewrite_request_headers,
        )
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


_COMPANION_SSO_COOKIE_NAMES = (
    SSO_LOGIN_COOKIE_NAME,
    OIDC_ID_TOKEN_COOKIE_NAME,
)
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
    "/v1-openai/audio/translations": (
        Transcription,
        OperationEnum.AUDIO_TRANSCRIPTION,
    ),
    "/v1/audio/translations": (Transcription, OperationEnum.AUDIO_TRANSCRIPTION),
    "/v1/rerank": (RerankResponse, OperationEnum.RERANK),
}
_VIDEO_SYNC_PATHS = frozenset({"/v1/videos/sync", "/v1-openai/videos/sync"})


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


def _response_id(response_dict: Any) -> Optional[str]:
    """The model's own id for the response, or ``None`` when the body has none."""
    if not isinstance(response_dict, dict):
        return None
    response_id = response_dict.get("id")
    if not isinstance(response_id, str) or not response_id:
        return None
    return response_id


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
        generated_image_count = None
        audio_duration_ms = None
        response_id = None
        if content_type.lower().startswith("application/json"):
            response_dict = json.loads(response_body)
            _capture_pd_coordinator_id(request, response_dict)
            response_id = _response_id(response_dict)
            if operation == OperationEnum.AUDIO_TRANSCRIPTION:
                audio_duration_ms = parse_audio_transcription_duration_ms(response_dict)
            response_instance = response_class(**response_dict)
            if hasattr(response_instance, "usage"):
                usage = response_instance.usage
            if isinstance(response_instance, ImagesResponse):
                if response_instance.data is not None:
                    generated_image_count = len(response_instance.data)
        elif operation == OperationEnum.AUDIO_TRANSCRIPTION and response_body:
            # SRT / WebVTT subtitle responses carry timestamps from which we can
            # approximate duration when the caller did not request verbose_json.
            tail_bytes = response_body[-16384:]
            audio_duration_ms = parse_audio_subtitle_duration_ms(
                tail_bytes.decode("utf-8", errors="ignore")
            )

        await record_model_usage(
            request,
            usage,
            operation,
            generated_image_count=generated_image_count,
            audio_duration_ms=audio_duration_ms,
            upstream_response_id=response_id,
        )
    except Exception as e:
        # Parser and validation errors can include the model response.
        logger.error("Error processing model usage (%s)", type(e).__name__)


async def _record_raw_stream_usage(request: Request, operation: OperationEnum) -> None:
    """Record a streamed response that carries no usage of its own."""
    try:
        await record_model_usage(request, None, operation)
    except Exception as e:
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
        self._is_raw_stream = False
        self._status_code = 200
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
        self._status_code = message["status"]
        if self._status_code != 200:
            self._clear_buffered_state()
            self._passthrough = True
            await self._send(message)
            return

        self._request = Request(self._scope)
        content_type = Headers(raw=message.get("headers", ())).get("content-type")
        stream = bool(getattr(self._request.state, "stream", False))
        self._is_stream = stream and is_event_stream(content_type)
        # Streamed audio is neither SSE to parse nor a body to buffer. A JSON
        # answer to a streaming request is complete and carries its usage, so
        # it takes the buffered path.
        self._is_raw_stream = (
            stream
            and not self._is_stream
            and not content_type.lower().startswith("application/json")
        )
        if self._is_raw_stream:
            await self._send(message)
        elif self._is_stream:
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
        if self._is_raw_stream:
            if chunk and not hasattr(self._request.state, "first_token_time"):
                self._request.state.first_token_time = datetime.now(timezone.utc)
            # Record before the terminal frame, like streamed images below.
            if not more_body:
                await _record_raw_stream_usage(self._request, self._operation)
            await self._send(message)
            return

        if self._is_stream:
            out_message = message
            if chunk:
                out = await _process_streaming_chunk_bytes(
                    chunk, self._request, self._stream_response_class, self._operation
                )
                out_message = {
                    "type": "http.response.body",
                    "body": out,
                    "more_body": more_body,
                }
            # Record streamed image usage before forwarding the terminal frame
            # (more_body=False): once the terminal frame reaches the ASGI
            # server, uvicorn signals http.disconnect and Starlette's
            # StreamingResponse disconnect listener can cancel this task while
            # usage recording awaits organization resolution.
            if not more_body and self._operation == OperationEnum.IMAGE_GENERATION:
                await _record_streamed_image_usage(self._request, self._status_code)
            await self._send(out_message)
            return

        if chunk:
            self._body_chunks.append(chunk)
        if not more_body:
            await self._finish_non_streaming(send_body=True)


class _VideoSyncUsageResponder:
    """Pass through a sync video stream without buffering its binary payload.

    Usage is recorded right before forwarding the terminal ASGI body frame
    (``more_body=False``) on 2xx responses, mirroring streamed image metering:
    a mid-stream client disconnect or non-2xx response never reaches the
    terminal frame and is therefore not metered.
    """

    def __init__(self, scope: Scope, send: Send):
        self._scope = scope
        self._send = send
        self._track = False

    async def __call__(self, message: Message) -> None:
        msg_type = message["type"]
        if msg_type == "http.response.start":
            status_code = message.get("status", 0)
            self._track = 200 <= status_code < 300
            await self._send(message)
            return
        if msg_type == "http.response.body":
            if self._track and not message.get("more_body", False):
                self._track = False
                try:
                    await record_model_usage(
                        Request(self._scope),
                        None,
                        OperationEnum.VIDEO_GENERATION,
                        completed=True,
                    )
                except Exception:
                    logger.exception("Error recording sync video usage")
            await self._send(message)
            return
        await self._send(message)


class ModelUsageMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = get_route_path(scope)
        if scope.get("method", "").upper() == "POST" and path in _VIDEO_SYNC_PATHS:
            responder = _VideoSyncUsageResponder(scope, send)
            await self.app(scope, receive, responder)
            return

        route_info = _MODEL_USAGE_PATHS.get(path)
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
    generated_image_count: Optional[int] = None,
    audio_duration_ms: Optional[int] = None,
    completed: bool = True,
    upstream_response_id: Optional[str] = None,
):
    """Report one direct-path inference request to the usage collector.

    Args:
        request: The inference request; ``request.state`` carries the
            resolved user / model / api key.
        usage: The OpenAI-style usage block from the response, if any.
        operation: The inference operation the request path maps to.
        generated_image_count: For image generation, the number of images
            the response returned. ``None`` (e.g. streamed responses) falls
            back to the ``n`` the request asked for.
        completed: False for an image stream that failed or ended early
            without a usage event; its partial image counts still apply.
        upstream_response_id: The model's own id for the response, taken
            verbatim from the response body. ``None`` when the response
            carries none.
    """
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

    # Wall-clock anchors come from RequestTimeMiddleware (start) and now
    # (completion); the unified flusher uses ``completed_at`` to choose the
    # billing period.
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
        completed=completed,
        started_at=int(started_at.timestamp() * 1000),
        completed_at=int(now.timestamp() * 1000),
        ttft_ms=ttft_ms,
        request_id=getattr(request.state, "inference_request_id", None),
        upstream_response_id=upstream_response_id,
        # The middleware knows the path outright; the operation above is its
        # classification, and the path is what gets stored as the fact. Read
        # like the state attributes beside it: a caller may hand over a
        # request that carries neither, and neither is worth losing the row.
        request_path=getattr(getattr(request, "url", None), "path", None),
        # Upper-cased here too: ASGI passes the method through as sent, and
        # the stored form is upper-case whatever the caller wrote.
        request_method=(
            request.method.upper() if getattr(request, "method", None) else None
        ),
        user_id=user.id if user is not None else None,
        model_id=model.id,
        model_route_id=getattr(request.state, "model_route_id", None),
        # Capture cluster_id at request time so it survives a later model
        # delete; the unified flusher prefers this over re-reading the
        # live model row.
        cluster_id=getattr(model, "cluster_id", None),
        # The key's row id, beside its access key, so the flush resolves the
        # key this request used even if it was deleted and recreated under
        # the same value before then.
        api_key_id=api_key.id if api_key is not None else None,
        access_key=api_key.access_key if api_key is not None else None,
        operation=operation,
        organization_id=organization_id,
    )
    if operation == OperationEnum.IMAGE_GENERATION:
        metric.media_count, metric.media_pixels = compute_image_usage(
            getattr(request.state, "image_request_params", None),
            generated_image_count,
        )
    elif operation == OperationEnum.VIDEO_GENERATION:
        (
            metric.media_count,
            metric.output_duration_ms,
            metric.media_width,
            metric.media_height,
        ) = compute_video_usage(getattr(request.state, "video_request_params", None))
    elif operation == OperationEnum.AUDIO_SPEECH:
        metric.input_characters = compute_audio_speech_usage(
            getattr(request.state, "audio_speech_characters", None)
        )
    elif operation == OperationEnum.AUDIO_TRANSCRIPTION:
        metric.input_duration_ms = compute_audio_transcription_usage(audio_duration_ms)
    try:
        await accumulate_gateway_metrics([metric])
    except ReportsClosedError:
        # The client gets its answer all the same.
        logger.warning("A request that ended during the shutdown is not recorded.")


# Final image frames without ``finish_reason``; see terminal_image_count.
_FINAL_IMAGE_FRAME = re.compile(
    r'"type"\s*:\s*"image(?:_generation\.completed|_edit\.completed)?"'
)


async def _record_streamed_image_usage(request: Request, status_code: int) -> None:
    """Meter an image generation stream that reached its end.

    A stream that failed (non-2xx or an ``error`` event) or ended without
    ``[DONE]`` is metered only for the images it finished, and not at all
    when it finished none. The requested ``n`` is used only for a clean,
    terminated stream without per-image chunks.

    Args:
        request: The inference request; ``request.state`` carries what the
            stream reported.
        status_code: The HTTP status of the upstream response.
    """
    failed = not 200 <= status_code < 300 or getattr(
        request.state, "image_stream_failed", False
    )
    usage = getattr(request.state, "image_stream_usage", None)
    # A usage event marks a finished stream even if [DONE] never follows.
    done = usage is not None or getattr(request.state, "stream_done", False)
    generated_image_count = _streamed_image_count(request)
    if not generated_image_count and (failed or not done):
        return
    try:
        await record_model_usage(
            request,
            usage,
            OperationEnum.IMAGE_GENERATION,
            generated_image_count=generated_image_count,
            completed=done and not failed,
        )
    except Exception as e:
        logger.error("Error recording streamed image usage (%s)", type(e).__name__)


def _track_streamed_images(request: Request, data: str) -> None:
    """Remember which images an image generation stream has finished, and
    whether it reported an error."""
    try:
        payload = json.loads(data.strip())
    except ValueError:
        return
    _track_image_payload(request, payload)


def _track_image_payload(request: Request, payload: Any) -> None:
    if not isinstance(payload, dict):
        return
    # Some backends send ``"error": null`` on every chunk.
    if payload.get("error"):
        request.state.image_stream_failed = True
    delivered = terminal_image_count(payload)
    if delivered:
        request.state.streamed_images_delivered = (
            getattr(request.state, "streamed_images_delivered", 0) + delivered
        )
        return
    # No set until an image finishes, so a clean stream can fall back to ``n``.
    finished_indexes = finished_image_indexes(payload)
    if not finished_indexes:
        return
    finished = getattr(request.state, "streamed_images_finished", None)
    if finished is None:
        finished = set()
        request.state.streamed_images_finished = finished
    finished.update(finished_indexes)


def _streamed_image_count(request: Request) -> Optional[int]:
    """Images an image stream finished, or ``None`` when it finished none.

    ``None`` lets the metering of a clean stream fall back to the requested ``n``.
    """
    finished = getattr(request.state, "streamed_images_finished", None)
    delivered = getattr(request.state, "streamed_images_delivered", None)
    if finished is None and delivered is None:
        return None
    return len(finished or ()) + (delivered or 0)


def _scan_image_event(request: Request, data: str, *, has_usage: bool) -> Any:
    """Track final images and errors, skipping base64 progress chunks."""
    if not (
        '"finish_reason"' in data
        or '"error"' in data
        or _FINAL_IMAGE_FRAME.search(data)
    ):
        return None

    if not has_usage:
        _track_streamed_images(request, data)
        return None

    try:
        payload = json.loads(data)
    except ValueError:
        # Only image tracking tolerates non-JSON whitespace. Count the image
        # if stripping helps, then preserve the usage parser's original error.
        if data[0].isspace() or data[-1].isspace():
            _track_streamed_images(request, data)
        raise
    _track_image_payload(request, payload)
    return payload


def _keep_image_event_usage(
    request: Request, operation: OperationEnum, response_dict: Any
) -> bool:
    """Keep the usage of an image event that is not an image chunk.

    OpenAI's ``image_*.completed`` events carry usage in their own shape. The
    usage still marks the stream as finished. Any other image chunk that
    fails the schema is forwarded as is and logged, not metered from.

    Returns:
        Whether the chunk was an image stream chunk and was handled.
    """
    if operation != OperationEnum.IMAGE_GENERATION:
        return False
    if (
        not isinstance(response_dict, dict)
        or response_dict.get("type") not in COMPLETED_IMAGE_EVENTS
    ):
        logger.warning("Image stream chunk does not match the schema; forwarded as is")
        return True
    if response_dict.get("usage"):
        request.state.image_stream_usage = response_dict["usage"]
    return True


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

        # The payload is everything after the field name. Generated text inside
        # the JSON can itself contain "data: ", so the line is not split on it.
        data = line.removeprefix('data: ')
        if data.startswith('[DONE]'):
            request.state.stream_done = True
            yield "data: [DONE]\n\n".encode("utf-8")
            continue

        has_usage = '"usage":' in data
        response_dict = None
        if operation == OperationEnum.IMAGE_GENERATION:
            response_dict = _scan_image_event(request, data, has_usage=has_usage)

        if has_usage:
            if response_dict is None:
                response_dict = json.loads(data)
            _capture_pd_coordinator_id(request, response_dict)
            try:
                response_chunk = response_class(**response_dict)
            except ValidationError:
                if not _keep_image_event_usage(request, operation, response_dict):
                    raise
                yield f"{line}\n\n".encode("utf-8")
                continue

            if is_usage_chunk(response_chunk):
                if operation == OperationEnum.IMAGE_GENERATION:
                    # A client can still drop the stream after this event;
                    # keep it for the stream-end record instead of billing now.
                    request.state.image_stream_usage = response_chunk.usage
                else:
                    await record_model_usage(
                        request,
                        response_chunk.usage,
                        operation,
                        upstream_response_id=_response_id(response_dict),
                    )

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


def _build_cookie_header(
    name: str, value: str, *, max_age: int, secure: bool = False
) -> bytes:
    cookie: http.cookies.SimpleCookie = http.cookies.SimpleCookie()
    cookie[name] = value
    cookie[name]["max-age"] = max_age
    cookie[name]["expires"] = max_age
    cookie[name]["path"] = "/"
    cookie[name]["httponly"] = True
    cookie[name]["samesite"] = "lax"
    if secure:
        cookie[name]["secure"] = True
    return cookie.output(header="").strip().encode("latin-1")


def _response_sets_cookie(set_cookies: list[str], name: str) -> bool:
    prefix = f"{name}="
    return any(value.lstrip().startswith(prefix) for value in set_cookies)


_LOGOUT_PATHS = frozenset({"/auth/logout", "/auth/saml/logout/callback"})


def _is_renewable_session_user(user: Optional[User], uid: int, username: str) -> bool:
    return (
        user is not None
        and user.id == uid
        and user.kind == PrincipalType.USER
        and user.deleted_at is None
        and user.is_active
        and user.name == username
    )


async def _verify_refreshable_session(
    revocation_key: str, uid: int, username: str
) -> Optional[User]:
    try:
        if await RevokedSessionService().is_revoked(revocation_key):
            return None
        user = await UserService().get_by_id(uid)
    except Exception:
        logger.warning(
            "Failed to verify session state during cookie refresh; skipping renewal",
            exc_info=True,
        )
        return None
    if not _is_renewable_session_user(user, uid, username):
        return None
    return user


async def _maybe_refresh_session_cookies(
    scope: Scope, cookies: dict[str, str], token: str
) -> Optional[list[tuple[str, bytes]]]:
    app = scope.get("app")
    jwt_manager: Optional[JWTManager] = (
        getattr(app.state, "jwt_manager", None) if app is not None else None
    )
    if jwt_manager is None:
        return None
    try:
        payload = jwt_manager.decode_jwt_token(token)
        parsed = parse_session_jwt_claims(payload)
        if parsed is None:
            return None
        username, uid, purpose = parsed
        if purpose is not None or uid is None:
            return None
        # Renew once remaining lifetime falls below 15 minutes, or half the
        # configured lifetime for shorter sessions so fresh tokens are not
        # re-signed on every request.
        max_age = jwt_manager.expires_in_seconds
        renewal_window = min(15 * 60, max_age / 2)
        if payload['exp'] - time.time() < renewal_window:
            revocation_key = session_revocation_key(payload, token)
            user = await _verify_refreshable_session(revocation_key, uid, username)
            if user is None:
                return None
            secure = scope.get("scheme") == "https"
            new_token = jwt_manager.create_jwt_token(
                username=user.name,
                sid=revocation_key,
                user_id=user.id,
            )
            refreshed = [
                (
                    SESSION_COOKIE_NAME,
                    _build_cookie_header(
                        SESSION_COOKIE_NAME,
                        new_token,
                        max_age=max_age,
                        secure=secure,
                    ),
                )
            ]
            # Slide companion SSO cookies alongside the session so logout can
            # still reach the IdP for active users.
            for cookie_name in _COMPANION_SSO_COOKIE_NAMES:
                cookie_value = cookies.get(cookie_name)
                if cookie_value:
                    refreshed.append(
                        (
                            cookie_name,
                            _build_cookie_header(
                                cookie_name,
                                cookie_value,
                                max_age=max_age,
                                secure=secure,
                            ),
                        )
                    )
            return refreshed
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

        raw_headers = scope.get("headers") or ()
        if not any(k == b"cookie" or k.lower() == b"cookie" for k, _ in raw_headers):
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

        cookies = cookie_parser(cookie_header)
        token = cookies.get(SESSION_COOKIE_NAME)
        if not token:
            await self.app(scope, receive, send)
            return

        if get_route_path(scope).rstrip("/") in _LOGOUT_PATHS:
            await self.app(scope, receive, send)
            return

        async def send_with_refreshed_cookie(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_code = message.get("status", 500)
                state = scope.get("state") or {}
                raw_headers = message.get("headers", ())
                set_cookies = Headers(raw=raw_headers).getlist("set-cookie")
                # Renew only when the request authenticated via the session
                # cookie, succeeded, and the endpoint did not set or clear the
                # session cookie itself. Evaluate renewal when response headers
                # are emitted so long-running requests use remaining lifetime
                # at response time rather than request entry.
                if (
                    200 <= status_code < 400
                    and state.get("session_authenticated") is True
                    and not _response_sets_cookie(set_cookies, SESSION_COOKIE_NAME)
                ):
                    refreshed_cookies = await _maybe_refresh_session_cookies(
                        scope, cookies, token
                    )
                    if refreshed_cookies:
                        headers = list(raw_headers)
                        for cookie_name, cookie_bytes in refreshed_cookies:
                            if (
                                cookie_name == SESSION_COOKIE_NAME
                                or not _response_sets_cookie(set_cookies, cookie_name)
                            ):
                                headers.append((b"set-cookie", cookie_bytes))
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
