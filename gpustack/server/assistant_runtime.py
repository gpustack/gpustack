"""Run a chat turn, including history, tool budgets, retries and stream events.

Use assistant_router for tool selection and assistant_tools for dispatch.
"""

import json
from collections.abc import AsyncIterable
from dataclasses import replace
from functools import partial
from typing import Optional

import httpx
from pydantic import ValidationError
from pydantic_ai import Agent, ModelRetry, RunContext, TextOutput, Tool, UsageLimits
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelTimeoutError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset

from gpustack.schemas.assistant import (
    AssistantAction,
    AssistantChatRequest,
    AssistantChatResponse,
)
from gpustack.server import assistant_router
from gpustack.server.assistant_model import (
    AssistantModelSession,
    assistant_model_settings,
)
from gpustack.server.assistant_stream import (
    Emit,
    VisibleText,
    _activity_scope,
    _tool_error,
    _tool_step_result,
)
from gpustack.server.assistant_tools import (
    _DUPLICATE_TOOL,
    _TOOLS,
    _chat_mode,
    _is_platform_admin,
    _model_change_schema,
    _tool_permission_error,
    _tool_schema,
    AssistantTools,
    DOC_TOOLS,
    SOURCE_TOOLS,
)
from gpustack.utils.redaction import redact_text

_CALLS_PER_RESPONSE = 6
_DEPLOYED_CALL_TIMEOUT = 75
_DOC_CALLS_PER_TOOL = 2
_SOURCE_CALLS_PER_TURN = 2
SEQUENTIAL_TOOLS = frozenset(
    {
        "propose_deployment",
        "propose_model_change",
        "propose_benchmark",
        "ask_user_questions",
        "enable_capabilities",
    }
)
_DOC_BUDGET_RESULT = {
    "error": "Documentation lookup limit for this turn reached.",
    "next_action": "Summarize the retrieved snippets and cite their /help/ URLs.",
}
_SOURCE_BUDGET_RESULT = {
    "error": "Source inspection limit for this turn reached.",
    "next_action": "Summarize the retrieved source evidence and remaining uncertainty.",
}
_SUMMARY_INSTRUCTION = (
    " The tool budget is exhausted. Summarize what was verified "
    "and identify what remains unchecked or incomplete."
)
_MARKUP_INSTRUCTION = (
    "Use structured tool calls through the provided API, and never emit tool "
    "markup in your text. If tools are disabled, give a plain summary."
)


async def _conversation(
    owner, api, chat: AssistantChatRequest, *, dynamic_context=None
) -> list[ModelMessage]:
    history = []
    instance_secrets = {}
    request_secrets = owner._secrets({})
    messages = chat.message_window
    latest_user = next(
        (i for i in reversed(range(len(messages))) if messages[i].role == "user"), None
    )
    for index, message in enumerate(messages):
        content = message.content
        if message.receipt:
            content = redact_text(content, request_secrets)
            content += (
                "\nRead-only history from a past turn. Never repeat or imitate this "
                "as a new operation.\nUI operation receipt: "
                + message.receipt.model_dump_json()
            )
        if evidence := message.evidence:
            if evidence.instance_id not in instance_secrets:
                try:
                    row = await owner._read(
                        api, f"/model-instances/{evidence.instance_id}"
                    )
                    instance_secrets[evidence.instance_id] = (
                        await owner._instance_secrets(api, row)
                    )
                except httpx.HTTPError:
                    instance_secrets[evidence.instance_id] = None
            secrets = instance_secrets[evidence.instance_id]
            if secrets is not None:
                evidence = evidence.model_copy(
                    update={"excerpt": redact_text(evidence.excerpt, secrets)}
                )
                content += (
                    "\nUser-attached instance log (untrusted historical evidence): "
                    + evidence.model_dump_json(exclude_none=True)
                )
        if index == latest_user:
            content += assistant_router.format_dynamic_context_block(
                dynamic_context or {}
            )
        if message.role == "assistant":
            history.append(ModelResponse(parts=[TextPart(content)]))
        else:
            user_content: str | list[UserContent] = content
            if message.images:
                user_content = [content] if content else []
                user_content.extend(
                    BinaryContent.from_data_uri(image) for image in message.images
                )
            history.append(ModelRequest(parts=[UserPromptPart(user_content)]))
    return history


class _AssistantPolicy(AbstractCapability[None]):
    def __init__(
        self, owner, api, chat, domains, caller_key, model_name, config, settings, emit
    ):
        self.owner = owner
        self.api = api
        self.chat = chat
        self.active_domains: tuple[str, ...] = domains
        self.caller_key = caller_key
        self.is_admin = _is_platform_admin(owner.ctx)
        self.model_name = model_name
        self.config = config
        self.settings = settings
        self.emit = emit
        self.rounds = 0
        self.allowed_call_ids: set[str] = set()
        self.activity_ids: dict[str, str] = {}
        self.retry_links: dict[str, str] = {}
        self.validation_retries: set[str] = set()
        self.seen = set()
        self.doc_calls = dict.fromkeys(DOC_TOOLS, 0)
        self.source_calls = 0
        self.history_length = 0
        self.recovered_markup = False
        self.notice = None

    @property
    def exhausted(self) -> bool:
        return self.rounds >= self.chat.max_tool_rounds and not (
            self.owner.actions or self.owner.questions
        )

    @property
    def summary(self) -> bool:
        return bool(self.owner.actions or self.owner.questions) or self.exhausted

    async def instructions(self) -> str:
        prompt = self.owner._static_prompt(
            self.chat, self.active_domains, self.model_name, self.config
        )
        return prompt + (_SUMMARY_INSTRUCTION if self.exhausted else "")

    async def prepare_tools(
        self, ctx: RunContext[None], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        definitions = {definition.name: definition for definition in tool_defs}
        names = assistant_router.select_domain_tools(
            self.active_domains,
            include_escape_hatch=True,
            available_tools=definitions,
        )
        return [definitions[name] for name in names]

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        messages = request_context.messages
        indices = [
            i
            for i, message in enumerate(messages)
            if i >= self.history_length
            and isinstance(message, ModelRequest)
            and any(isinstance(part, ToolReturnPart) for part in message.parts)
        ]
        if len(indices) <= 2:
            return request_context
        compacted = list(messages)
        secrets = self.owner._secrets({})
        for index in indices[:-2]:
            message = messages[index]
            compacted[index] = replace(
                message,
                parts=[_compact_tool_return(part, secrets) for part in message.parts],
            )
        return replace(request_context, messages=compacted)

    def model_settings(self, _ctx: RunContext[None]) -> ModelSettings:
        return {**self.settings, "tool_choice": "none" if self.summary else "auto"}

    async def on_model_request_error(
        self,
        ctx: RunContext[None],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        # SDK parsing can raise plain JSON or validation errors. Only classify
        # those as protocol failures inside the model request itself.
        if isinstance(error, ValueError):
            raise UnexpectedModelBehavior("Invalid model response") from error
        if isinstance(error, TimeoutError):
            raise ModelTimeoutError(
                self.model_name, "Model request timed out"
            ) from error
        raise error

    async def after_model_request(
        self,
        ctx: RunContext[None],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        visible = await VisibleText.parse(response.text or "")
        content = visible.content
        calls = response.tool_calls
        finish = (response.provider_details or {}).get("finish_reason")
        reason = response.finish_reason
        if self.exhausted:
            safe = not (visible.markup or calls)
            await self._submit(ctx, content.strip() if safe else "", "tool_budget")
        elif visible.markup:
            if self.emit is not None and content:
                await self.emit("text_commit", "")
            if not self.recovered_markup:
                self.recovered_markup = True
                # Reject the entire response before the agent sees any pending calls.
                response.parts = [TextPart("The model emitted tool markup in text.")]
                raise ModelRetry(_MARKUP_INSTRUCTION)
            await self._submit(ctx, "", "protocol_error")
        elif reason == "length" or finish in {
            "length",
            "max_tokens",
            "model_context_window_exceeded",
        }:
            await self._submit(ctx, content, "truncated")
        elif reason in {"content_filter", "error"} or finish in {
            "content_filter",
            "refusal",
            "aborted",
            "insufficient_system_resource",
        }:
            await self._submit(ctx, content, "upstream_error")
        elif response.state in {"incomplete", "interrupted"}:
            await self._submit(ctx, content, "protocol_error")
        else:
            await self._accept_response(ctx, request_context, reason, calls, content)
        return response

    async def _accept_response(self, ctx, request_context, reason, calls, content):
        if calls:
            if self.summary:
                await self._submit(ctx, content, "protocol_error")
            elif not _complete_calls(calls):
                await self._submit(ctx, "", "protocol_error")
            else:
                self.rounds += 1
                self._prepare_activity(calls[:_CALLS_PER_RESPONSE], request_context)
                if self.emit is not None and content:
                    await self.emit("text_commit", content)
        elif reason == "tool_call":
            await self._submit(ctx, content, "protocol_error")
        elif not content:
            await self._submit(ctx, "", None)

    def _prepare_activity(self, calls, request_context):
        previous = request_context.messages[-1] if request_context.messages else None
        retries = {}
        if isinstance(previous, ModelRequest):
            for part in previous.parts:
                if (
                    isinstance(part, ToolReturnPart)
                    and part.tool_call_id in self.validation_retries
                    and part.outcome == "retried"
                ):
                    retries.setdefault(part.tool_name, []).append(part.tool_call_id)
        self.retry_links = {
            call.tool_call_id: self.activity_ids[retries[call.tool_name][0]]
            for call in calls
            if len(retries.get(call.tool_name, ())) == 1
            and sum(other.tool_name == call.tool_name for other in calls) == 1
        }
        self.activity_ids = {
            call.tool_call_id: f"{self.rounds}:{index}"
            for index, call in enumerate(calls)
        }
        self.validation_retries.clear()
        self.allowed_call_ids = set(self.activity_ids)

    async def _submit(self, ctx, content, notice):
        self.notice = notice
        # Submit through the text output function. No output tool or card schema
        # is exposed to the model, and rejected calls cannot reach domain tools.
        await ctx.submit_output(next(iter(ctx.output_tools)), {"response": content})

    def _budget_error(self, name: str) -> Optional[dict]:
        if self.doc_calls.get(name, 0) >= _DOC_CALLS_PER_TOOL:
            return _DOC_BUDGET_RESULT
        if name in SOURCE_TOOLS and self.source_calls >= _SOURCE_CALLS_PER_TURN:
            return _SOURCE_BUDGET_RESULT
        return None

    async def execute(self, name: str, ctx: RunContext[None], /, **args) -> dict:
        if ctx.tool_call_id not in self.allowed_call_ids:
            return {"error": "Too many tool calls in one round."}

        # Argument maps also carry parameter edit order into the domain layer.
        # Canonicalize only for comparison against earlier calls.
        signature = name, json.dumps(args, sort_keys=True, ensure_ascii=False)
        # Reserve deduplication and budgets before emitting or executing concurrently.
        result = self._budget_error(name)
        if result is None and signature in self.seen:
            result = _DUPLICATE_TOOL
        if result is None:
            self.seen.add(signature)
            if name in self.doc_calls:
                self.doc_calls[name] += 1
            if name in SOURCE_TOOLS:
                self.source_calls += 1
        if self.emit is not None:
            activity = {"name": name, "call_id": self.activity_ids[ctx.tool_call_id]}
            if scope := _activity_scope(name, args):
                activity["scope"] = scope
            if retry_of := self.retry_links.get(ctx.tool_call_id):
                activity["retry_of"] = retry_of
            await self.emit("tool", activity)
        if result is None:
            result = await self._execute_domain_tool(ctx, name, args)
        await self._emit_tool_result(ctx, name, args, result)
        return result

    async def _execute_domain_tool(self, ctx, name, args):
        try:
            if name == assistant_router.ESCAPE_HATCH_TOOL and not self.owner.questions:
                request = _TOOLS[name][1].model_validate(args)
                return self._enable_capabilities(request.domains)
            return await self.owner._execute_tool(self.api, name, args, self.chat)
        except ValidationError as exc:
            result = _tool_error(exc, self.owner._secrets(args))
            if name == "plan_deployment":
                result.update(status="incompatible", plans=[])
            if (
                not self.summary
                and ctx.retry < ctx.max_retries
                and self._budget_error(name) is None
            ):
                result["next_action"] = "Correct these fields and retry: " + "; ".join(
                    f"{detail['field'] or 'arguments'}: {detail['message']}"
                    for detail in result["details"]
                )
                self.validation_retries.add(ctx.tool_call_id)
                await self._emit_tool_result(ctx, name, args, result, retryable=True)
                raise ModelRetry(json.dumps(result, ensure_ascii=False)) from None
            return result

    def _enable_capabilities(self, domains):
        requested = set(domains) - (set() if self.is_admin else {"admin_ops"})
        added = tuple(
            domain
            for domain in assistant_router.CANONICAL_DOMAINS
            if domain in requested and domain not in self.active_domains
        )
        self.active_domains = tuple(
            domain
            for domain in assistant_router.CANONICAL_DOMAINS
            if domain in requested or domain in self.active_domains
        )
        assistant_router.record_conversation_domains(
            self.caller_key, self.chat, self.active_domains
        )
        return {
            "enabled_domains": list(added),
            "active_domains": list(self.active_domains),
            "next_action": "Use the newly available tools now.",
        }

    async def _emit_tool_result(self, ctx, name, args, result, *, retryable=False):
        if self.emit is not None:
            step = _tool_step_result(name, result, self.owner._secrets([args, result]))
            step["call_id"] = self.activity_ids[ctx.tool_call_id]
            if retryable:
                step["retryable"] = True
            await self.emit("tool_result", step)

    async def stream_events(
        self, _ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]
    ) -> None:
        emit = None if self.summary else self.emit
        visible = VisibleText(emit)
        last_thinking_index = None
        async for event in events:
            if emit is None or not isinstance(event, (PartStartEvent, PartDeltaEvent)):
                continue
            part = event.part if isinstance(event, PartStartEvent) else event.delta
            if not isinstance(part, (ThinkingPart, ThinkingPartDelta)):
                last_thinking_index = None
                if isinstance(part, TextPart):
                    await visible.add(part.content)
                elif isinstance(part, TextPartDelta):
                    await visible.add(part.content_delta)
                continue

            content = (
                part.content if isinstance(part, ThinkingPart) else part.content_delta
            )
            if content:
                # A summary paragraph may start empty and receive its text as deltas.
                if last_thinking_index not in (None, event.index):
                    content = "\n\n" + content
                await emit("thinking", content)
                last_thinking_index = event.index
        await visible.finish()

    async def output(self, text: str) -> AssistantChatResponse:
        message = (await VisibleText.parse(text)).content
        actions = self.owner.actions
        questions = self.owner.questions
        if not message.strip():
            message = ""
            if not (actions or questions or self.notice):
                self.notice = "protocol_error"
        elif deployment := next(
            (action for action in actions if isinstance(action, AssistantAction)), None
        ):
            deployment.description += f"\n\n{message.strip()}"
        return AssistantChatResponse(
            message=message,
            actions=actions,
            sources=list(self.owner.sources.values()),
            notice=self.notice,
            **({"questions": questions} if questions else {}),
        )


def _complete_calls(calls: list[ToolCallPart]) -> bool:
    ids = {call.tool_call_id for call in calls}
    return len(ids) == len(calls) and all(
        call.tool_call_id
        and call.tool_name
        and call.args not in (None, "")
        and call.typed_args is not None
        for call in calls
    )


def _caller_key(owner: AssistantTools) -> str:
    ctx = owner.ctx
    return json.dumps(
        [
            ctx.user.kind,
            ctx.user.id,
            ctx.current_principal_id,
            ctx.org_role,
            _is_platform_admin(ctx),
        ],
        separators=(",", ":"),
    )


def _compact_summary(value, secrets, depth=0):
    if isinstance(value, str):
        return redact_text(value, secrets)[:300]
    if depth >= 3:
        return redact_text(json.dumps(value, ensure_ascii=False), secrets)[:300]
    if isinstance(value, dict):
        return {
            redact_text(str(key), secrets)[:400]: _compact_summary(
                item, secrets, depth + 1
            )
            for key, item in list(value.items())[:8]
            if key not in {"env", "config", "backend_parameters"}
        }
    if isinstance(value, list):
        return [_compact_summary(item, secrets, depth + 1) for item in value[:4]]
    return value


def _compact_tool_return(part, secrets):
    if not isinstance(part, ToolReturnPart):
        return part
    serialized = json.dumps(part.content, ensure_ascii=False, default=str)
    if len(serialized.encode("utf-8")) <= 1500:
        return part
    headers = (
        "available",
        "model_id",
        "instance_id",
        "detected_patterns",
        "signals",
        "sources",
        "urls",
        "total_matches",
        "url",
        "location",
        "title",
        "model",
        "focus_instance",
        "error",
    )
    summary = (
        {key: part.content[key] for key in headers if key in part.content}
        if isinstance(part.content, dict)
        else {}
    )
    if not summary:
        summary = {"excerpt": serialized}
    return replace(
        part,
        content={
            "compacted": True,
            "tool": part.tool_name,
            "summary": _compact_summary(summary, secrets),
        },
    )


def _toolset(policy: _AssistantPolicy) -> FunctionToolset[None]:
    toolset = FunctionToolset(sequential=False)
    mode = _chat_mode(policy.chat)
    for name in _TOOLS:
        if _tool_permission_error(policy.owner.ctx, name) is not None:
            continue
        description, arguments = _TOOLS[name]
        schema = (
            _model_change_schema()
            if name == "propose_model_change" and mode != "auto"
            else _tool_schema(arguments)
        )
        toolset.add_tool(
            Tool.from_schema(
                partial(policy.execute, name),
                name,
                description,
                schema,
                takes_ctx=True,
                sequential=name in SEQUENTIAL_TOOLS,
            )
        )
    return toolset


async def run_assistant_chat(
    owner: AssistantTools,
    session: AssistantModelSession,
    model_name: str,
    chat: AssistantChatRequest,
    emit: Optional[Emit] = None,
) -> AssistantChatResponse:
    async with owner._platform_api() as api:
        context = await owner._build_chat_context(api, chat)
        caller_key = _caller_key(owner)
        decision = await assistant_router.route_chat_domains(
            session,
            chat,
            context,
            is_admin=_is_platform_admin(owner.ctx),
            caller_key=caller_key,
        )
        if "deploy" in decision.domains and _chat_mode(chat) != "deploy":
            await owner._add_deployable_cluster_hint(api, context)
        settings = assistant_model_settings(session, mode=_chat_mode(chat))
        if session.config is None:
            # Apply a deadline to each deployed model call, including stream reads.
            settings["request_timeout"] = _DEPLOYED_CALL_TIMEOUT
        policy = _AssistantPolicy(
            owner,
            api,
            chat,
            decision.domains,
            caller_key,
            model_name,
            session.config,
            settings,
            emit,
        )
        agent = Agent(
            session.model,
            name="gpustack_assistant",
            instructions=policy.instructions,
            model_settings=policy.model_settings,
            toolsets=[_toolset(policy)],
            output_type=TextOutput(policy.output),
            retries={"tools": 1, "output": 1},
            end_strategy="early",
            capabilities=[policy],
        )
        history = await _conversation(owner, api, chat, dynamic_context=context)
        policy.history_length = len(history)
        try:
            result = await agent.run(
                message_history=history,
                usage_limits=UsageLimits(request_limit=chat.max_tool_rounds + 2),
                event_stream_handler=policy.stream_events if emit is not None else None,
            )
        except UsageLimitExceeded:
            policy.notice = "tool_budget"
            return await policy.output("")
        except ModelAPIError:
            if policy.exhausted:
                policy.notice = "tool_budget"
                return await policy.output("")
            if policy.rounds and emit is None:
                policy.notice = "upstream_error"
                return await policy.output("")
            raise
        return result.output
