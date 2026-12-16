"""Handle Assistant HTTP requests, SSE framing and client disconnects.

Run each conversation turn in server.assistant_runtime.
"""

import asyncio
import json
import logging
from contextlib import aclosing
from pathlib import Path
import traceback
from typing import Annotated, Optional

import anyio
from fastapi import APIRouter, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Send

from gpustack.api.exceptions import (
    ForbiddenException,
    HTTPException,
    InternalServerErrorException,
)
from gpustack.routes.model_provider import (
    _assert_provider_egress_allowed,
    _is_provider_default_endpoint,
)
from gpustack.schemas.assistant import (
    AssistantChatRequest,
    AssistantChatResponse,
    AssistantDeployment,
    AssistantMentions,
    AssistantModel,
    AssistantModels,
)
from gpustack.schemas.model_provider import ModelProvider
from gpustack.server.assistant import Assistant, get_selected_provider
from gpustack.server.deps import TenantContextDep

_MAX_CHAT_BYTES = 32 * 1024 * 1024


class _AssistantRoute(APIRoute):
    """Bound the inbound JSON before FastAPI buffers it, including chunked uploads."""

    def get_route_handler(self):
        handler = super().get_route_handler()
        if (
            self.body_field is None
            or self.body_field.field_info.annotation is not AssistantChatRequest
        ):
            return handler

        async def chat(request: Request) -> Response:
            remaining = _MAX_CHAT_BYTES

            async def receive():
                nonlocal remaining
                message = await request.receive()
                remaining -= len(message.get("body", b""))
                if remaining < 0:
                    raise StarletteHTTPException(413, "Assistant request is too large")
                return message

            try:
                return await handler(Request(request.scope, receive))
            except RequestValidationError as exc:
                # A list-level validation error can include the entire conversation.
                raise RequestValidationError(
                    [
                        {key: err[key] for key in ("loc", "type", "msg")}
                        for err in exc.errors()[:5]
                    ]
                ) from None

        return chat


router = APIRouter(route_class=_AssistantRoute)
logger = logging.getLogger(__name__)


@router.get("/models", response_model=AssistantModels)
async def list_assistant_models(
    request: Request, ctx: TenantContextDep
) -> AssistantModels:
    return await Assistant(request, ctx).list_models(
        allow_direct_provider=_allows_direct_provider(request)
    )


@router.get("/mentions", response_model=AssistantMentions)
async def list_assistant_mentions(
    request: Request,
    ctx: TenantContextDep,
    q: Annotated[Optional[str], Query(max_length=80)] = None,
) -> AssistantMentions:
    return await Assistant(request, ctx).list_mentions(q)


async def _resolve_selection(
    request: Request, assistant: Assistant, selection: AssistantModel
):
    if isinstance(selection, AssistantDeployment):
        await assistant.validate_deployment(selection)
        return selection
    if not _allows_direct_provider(request):
        raise ForbiddenException(
            message="A model-restricted API key cannot use a provider directly"
        )
    provider = await get_selected_provider(assistant.ctx, selection)
    await _check_provider_egress(provider)
    return provider


def _allows_direct_provider(request: Request) -> bool:
    api_key = getattr(request.state, "api_key", None)
    return not (api_key and api_key.allowed_model_names)


async def _check_provider_egress(provider: ModelProvider) -> None:
    endpoint, _ = provider.config.get_chat_url()
    await _assert_provider_egress_allowed(
        None if _is_provider_default_endpoint(provider.config, endpoint) else endpoint,
        provider.proxy_url,
    )


@router.post("/test", status_code=204)
async def test_assistant_model(
    request: Request, ctx: TenantContextDep, selection: AssistantModel
) -> Response:
    assistant = Assistant(request, ctx)
    target = await _resolve_selection(request, assistant, selection)
    await assistant.test_model(target, selection.model)
    return Response(status_code=204)


@router.post(
    "/chat", response_model=AssistantChatResponse, response_model_exclude_unset=True
)
async def chat_with_assistant(
    request: Request, ctx: TenantContextDep, chat: AssistantChatRequest
) -> AssistantChatResponse:
    assistant = Assistant(request, ctx)
    target, model = await _chat_target(request, assistant, chat)
    task = asyncio.create_task(assistant.chat(target, model, chat))
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=1)
            if not task.done() and await request.is_disconnected():
                return Response(status_code=499)
        return await task
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Assistant internal error stack=%s", _failure_frames(exc))
        raise InternalServerErrorException() from None
    finally:
        if not task.done():
            await _cancel_chat(task)


async def _chat_target(request, assistant, chat):
    target = await _resolve_selection(request, assistant, chat.selection)
    return target, chat.selection.model


def _failure_frames(exc: BaseException) -> list[str]:
    # Exception strings can contain upstream bodies, user input or SQL
    # parameters. Log exception types and frame locations without values.
    stack = []
    pending = [exc]
    seen = set()
    while pending and len(seen) < 8:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        stack.append(type(error).__name__)
        stack.extend(
            f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"
            for frame in traceback.extract_tb(error.__traceback__)
        )
        if isinstance(error, BaseExceptionGroup):
            pending.extend(error.exceptions[:3])
        if cause := error.__cause__ or error.__context__:
            pending.append(cause)
    return stack


async def _cancel_chat(task: asyncio.Task) -> None:
    # Starlette cancels the streaming task group on disconnect. Give the model
    # task a bounded chance to close its clients without repeated cancellation.
    with anyio.CancelScope(shield=True):
        task.cancel()
        _, pending = await asyncio.wait({task}, timeout=5)
        if pending:
            task.cancel()
            logger.warning("Assistant cleanup timed out")


class _AssistantStreamingResponse(StreamingResponse):
    media_type = "text/event-stream"

    async def stream_response(self, send: Send) -> None:
        # A failed ASGI send leaves the iterator suspended at its last yield.
        async with aclosing(self.body_iterator):
            await super().stream_response(send)


@router.post(
    "/chat/stream",
    response_class=_AssistantStreamingResponse,
    responses={
        200: {
            "description": (
                "Server-Sent Events. Each `data:` line contains a JSON object with "
                "`type` and `data` fields. Frames end with a blank line. "
                "Idle streams can send `: keep-alive` comments.\n\n"
                "| Type | Data |\n"
                "| --- | --- |\n"
                "| `text` | String containing a visible text delta. |\n"
                "| `text_commit` | String replacing the current provisional text, "
                "or an empty string to clear it. |\n"
                "| `thinking` | String containing a reasoning delta. |\n"
                "| `tool` | Object with `name` and `call_id` and optional "
                "`scope` and `retry_of`. |\n"
                "| `tool_result` | Object with `name`, `call_id`, and `ok`, "
                "and optional `summary`, `error`, `error_kind`, `warning`, "
                "and `retryable`. |\n"
                "| `done` | Terminal event carrying an `AssistantChatResponse` "
                "object with unset fields omitted. |\n"
                "| `error` | Terminal event carrying an error message string. |"
            ),
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
async def stream_assistant_chat(
    request: Request, ctx: TenantContextDep, chat: AssistantChatRequest
):
    assistant = Assistant(request, ctx)
    target, model = await _chat_target(request, assistant, chat)

    async def events():
        queue = asyncio.Queue(maxsize=8)

        async def emit(event, data):
            await queue.put({"type": event, "data": data})

        async def run():
            try:
                reply = await assistant.chat(target, model, chat, emit)
                await emit("done", reply.model_dump(mode="json", exclude_unset=True))
            except HTTPException as exc:
                details = exc.details or {}
                logger.info(
                    "Assistant stream failed status=%s category=%s upstream_status=%s stack=%s",
                    exc.status_code,
                    details.get("code"),
                    details.get("upstream_status"),
                    _failure_frames(exc),
                )
                await emit("error", exc.message)
            except Exception as exc:
                logger.error(
                    "Assistant stream internal error stack=%s",
                    _failure_frames(exc),
                )
                await emit(
                    "error", "An internal error interrupted the assistant request."
                )

        task = asyncio.create_task(run())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=1)
                except TimeoutError:
                    if await request.is_disconnected():
                        return
                    if not queue.empty():
                        continue
                    if task.done():
                        return
                    yield ": keep-alive\n\n"
                    continue
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                if event["type"] in ("done", "error"):
                    return
        finally:
            await _cancel_chat(task)

    return _AssistantStreamingResponse(
        events(),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
