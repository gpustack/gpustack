import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from pydantic_ai.exceptions import (
    ModelConnectionError,
    ModelRequestTimeout,
    ModelTimeoutError,
    UnexpectedModelBehavior,
)
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import DeltaThinkingPart, DeltaToolCall, FunctionModel
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from starlette.requests import Request

from gpustack.api.tenant import TenantContext
from gpustack.schemas.assistant import (
    AssistantBenchmarkAction,
    AssistantChatRequest,
    AssistantSource,
)
from gpustack.schemas.model_provider import DeepseekConfig
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
from gpustack.server import (
    assistant_config,
    assistant_docs,
    assistant_optimization,
    assistant_router,
    assistant_runtime,
    assistant_source,
)
from gpustack.server.assistant_model import AssistantModelSession
from gpustack.server.assistant_runtime import run_assistant_chat
from gpustack.server.assistant_stream import _tool_step_result
from gpustack.server.assistant_tools import AssistantTools, UI_ONLY_TOOLS

_SELECTION = {"source": "provider", "provider_id": 1, "model": "fixture"}


@pytest.fixture(autouse=True)
def classifier(monkeypatch):
    # Runtime cases script the main model; classification has its own response.
    classify = AsyncMock(
        return_value=ModelResponse(
            parts=[TextPart(json.dumps({"domains": ["troubleshoot", "optimize"]}))]
        )
    )
    monkeypatch.setattr(assistant_router, "model_request", classify)
    monkeypatch.setattr(
        assistant_router,
        "DEFAULT_DOMAIN_CACHE",
        assistant_router._DomainStickinessCache(),
    )
    return classify


def _owner(org_role: OrgRole = OrgRole.OWNER) -> AssistantTools:
    request = Request({"type": "http", "app": None, "headers": []})
    ctx = TenantContext(
        user=Principal(id=11, name="assistant-tester", kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=2,
        org_role=org_role,
    )
    return AssistantTools(request, ctx)


def _chat(content="Please help.", **kwargs) -> AssistantChatRequest:
    return AssistantChatRequest(
        messages=[{"role": "user", "content": content}],
        selection=_SELECTION,
        **kwargs,
    )


def _call(name: str, call_id: str, **args) -> ToolCallPart:
    return ToolCallPart(name, args, tool_call_id=call_id)


def _returns(messages):
    return [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]


def _session(function=None, stream_function=None) -> AssistantModelSession:
    return AssistantModelSession(
        FunctionModel(function=function, stream_function=stream_function),
        DeepseekConfig(type="deepseek"),
    )


@pytest.mark.asyncio
async def test_agent_orders_calls_and_caps_each_response(
    monkeypatch,
):
    owner = _owner()
    executed = []

    async def read(_api, name, args):
        await asyncio.sleep(0)
        executed.append(args.cluster_id)
        return {"position": len(executed)}

    monkeypatch.setattr(owner, "_read_tool", read)
    calls = 0

    def reply(messages, info):
        nonlocal calls
        calls += 1
        assert any(tool.name == "get_resources" for tool in info.function_tools)
        if calls == 1:
            return ModelResponse(
                parts=[
                    TextPart("I will check."),
                    *(
                        _call("get_resources", str(i), cluster_id=i)
                        for i in range(1, 8)
                    ),
                ]
            )
        results = _returns(messages)
        assert [result.tool_call_id for result in results] == list("1234567")
        assert [result.content for result in results] == [
            *({"position": i} for i in range(1, 7)),
            {"error": "Too many tool calls in one round."},
        ]
        return ModelResponse(parts=[TextPart("Checks complete.")])

    result = await run_assistant_chat(owner, _session(reply), "fixture", _chat())
    assert executed == list(range(1, 7))
    assert calls == 2
    assert result.message == "Checks complete."
    assert result.choices == []


@pytest.mark.asyncio
async def test_corrected_args_execute_and_reordered_duplicate_does_not(monkeypatch):
    owner = _owner()
    read = AsyncMock(return_value={"verified": True})
    execute = AsyncMock(wraps=owner._execute_tool)
    monkeypatch.setattr(owner, "_read_tool", read)
    monkeypatch.setattr(owner, "_execute_tool", execute)
    responses = iter(
        [
            [_call("get_resources", "bad", cluster_id="bad")],
            [_call("get_resources", "fixed", deployable_only=True, cluster_id=2)],
            [_call("get_resources", "duplicate", cluster_id=2, deployable_only=True)],
            [TextPart("Verified.")],
        ]
    )
    returns = []

    def reply(messages, info):
        returns.extend(_returns(messages))
        return ModelResponse(parts=next(responses))

    result = await run_assistant_chat(owner, _session(reply), "fixture", _chat())
    assert result.message == "Verified."
    assert read.await_count == 1
    assert read.await_args.args[2].cluster_id == 2
    assert list(execute.await_args.args[2]) == [
        "deployable_only",
        "cluster_id",
    ]
    assert "Invalid arguments" in str(returns[0].content)
    assert returns[1].content == {"verified": True}
    assert "Duplicate tool call" in returns[2].content["error"]


@pytest.mark.asyncio
async def test_agent_finalizes_questions_without_running_later_reads(monkeypatch):
    owner = _owner()
    read = AsyncMock()
    monkeypatch.setattr(owner, "_resources", read)
    questions = [
        {
            "question": "Which profile?",
            "options": [{"label": "Latency"}, {"label": "Throughput"}],
        }
    ]

    def reply(messages, info):
        if results := _returns(messages):
            assert "Wait for the user's answers" in results[-1].content["error"]
            assert info.model_settings["tool_choice"] == "none"
            return ModelResponse(parts=[TextPart("Choose a profile.")])
        return ModelResponse(
            parts=[
                _call("ask_user_questions", "ask", questions=questions),
                _call("get_resources", "read"),
            ]
        )

    result = await run_assistant_chat(
        owner, _session(reply), "fixture", _chat(max_tool_rounds=1)
    )
    read.assert_not_called()
    assert result.message == "Choose a profile."
    assert result.notice is None
    assert [question.question for question in result.questions] == ["Which profile?"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["deploy", "optimize"])
async def test_plans_let_model_ask_localized_questions_without_fallback(
    monkeypatch, mode
):
    owner = _owner()
    clusters = [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}]
    monkeypatch.setattr(owner, "_deployable_clusters", AsyncMock(return_value=clusters))
    monkeypatch.setattr(
        owner,
        "_read",
        AsyncMock(return_value={"categories": ["llm"], "ready_replicas": 1}),
    )
    if mode == "deploy":
        call = _call("plan_deployment", "plan", model_query="Qwen/Test")
        question = "どのクラスタを使用しますか？"
        options = ["A", "B"]
    else:
        call = _call("plan_benchmark", "plan", model_id=1)
        question = "何を測定しますか？"
        options = ["遅延", "スループット", "カスタム"]

    def reply(messages, info):
        if not (results := _returns(messages)):
            return ModelResponse(parts=[call])
        result = results[0].content
        if result["status"] == "questions_prepared":
            assert info.model_settings["tool_choice"] == "none"
            return ModelResponse(parts=[TextPart("<think>hidden</think>")])
        assert result["status"] == "needs_choice"
        assert not {"choices", "questions"} & result.keys()
        assert "ask_user_questions in the user's language" in result["next_action"]
        if mode == "deploy":
            assert result["clusters"] == clusters
        else:
            assert result["datasets"] == ["Random", "ShareGPT"]
            assert [
                (row["goal"], row["request_rate"]) for row in result["presets"]
            ] == [("latency", 1), ("throughput", 10), ("custom", 5)]
        assert info.model_settings["tool_choice"] == "auto"
        return ModelResponse(
            parts=[
                _call(
                    "ask_user_questions",
                    "ask",
                    questions=[
                        {
                            "question": question,
                            "options": [{"label": label} for label in options],
                        }
                    ],
                )
            ]
        )

    result = await run_assistant_chat(
        owner,
        _session(reply),
        "fixture",
        _chat("お願いします", mode=mode, locale="en-US"),
    )
    assert result.message == ""
    assert result.notice is None
    assert not result.choices and not result.actions
    assert result.questions[0].question == question
    assert [option.label for option in result.questions[0].options] == options


@pytest.mark.asyncio
async def test_budget_summary_uses_verified_state_and_cannot_execute(monkeypatch):
    owner = _owner()

    async def resources(_api, _args):
        owner.sources["GPU"] = AssistantSource(name="GPU", summary="One visible.")
        return {"verified": True}

    read = AsyncMock(side_effect=resources)
    monkeypatch.setattr(owner, "_resources", read)

    def reply(messages, info):
        if _returns(messages):
            assert info.model_settings["tool_choice"] == "none"
            assert "The tool budget is exhausted" in info.instructions
            return ModelResponse(
                parts=[
                    TextPart("Request accepted."),
                    _call("get_resources", "last", cluster_id=2),
                ]
            )
        return ModelResponse(parts=[_call("get_resources", "first", cluster_id=1)])

    result = await run_assistant_chat(
        owner, _session(reply), "fixture", _chat(max_tool_rounds=1)
    )
    assert read.await_count == 1
    assert result.notice == "tool_budget"
    assert result.message == ""
    assert [source.name for source in result.sources] == ["GPU"]


@pytest.mark.asyncio
async def test_max_rounds_include_argument_retries_and_allow_one_markup_recovery(
    monkeypatch,
):
    owner = _owner()
    read = AsyncMock(return_value={"verified": True})
    monkeypatch.setattr(owner, "_resources", read)
    rounds = 50
    requests = 0

    def reply(_messages, info):
        nonlocal requests
        requests += 1
        if requests == 1:
            return ModelResponse(parts=[TextPart("<tool_call>get_resources")])
        if requests <= rounds + 1:
            cluster_id = "invalid" if requests == 2 else requests
            return ModelResponse(
                parts=[_call("get_resources", str(requests), cluster_id=cluster_id)]
            )
        assert info.model_settings["tool_choice"] == "none"
        return ModelResponse(parts=[TextPart("Verified the requested clusters.")])

    result = await run_assistant_chat(
        owner, _session(reply), "fixture", _chat(max_tool_rounds=rounds)
    )
    assert requests == rounds + 2
    assert read.await_count == rounds - 1
    assert result.notice == "tool_budget"
    assert result.message == "Verified the requested clusters."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool,args",
    [
        ("plan_deployment", {"model_query": "Qwen/Test"}),
        ("evaluate_deployment", {"cluster_id": 1, "repo_id": "Qwen/Test"}),
        ("propose_deployment", {"plan_id": "plan_1"}),
        ("get_model_config", {"model_id": 5}),
        ("propose_model_change", {"model_id": 5, "operation": "restart"}),
        ("plan_benchmark", {"model_id": 5}),
        ("propose_benchmark", {"model_id": 5}),
    ],
)
async def test_domain_guards_owner_only_tools_for_members(tool, args):
    owner = _owner(OrgRole.MEMBER)
    api = AsyncMock(spec=httpx.AsyncClient)
    result = await owner._execute_tool(api, tool, args, _chat())
    assert "organization owner" in result["error"]
    stateless = await owner.call_stateless_tool(api, tool, args)
    if tool in UI_ONLY_TOOLS:
        assert "only available in the Web UI" in stateless["error"]
    else:
        assert "organization owner" in stateless["error"]
    assert not api.mock_calls
    assert not owner.actions


@pytest.mark.asyncio
async def test_member_doc_tools_enforce_independent_turn_budgets(monkeypatch, tmp_path):
    index = tmp_path / "search" / "search_index.json"
    index.parent.mkdir()
    content = "GPUStack latency and throughput reference. " * 200
    locations = ["faq/", "faq/#one", "faq/#two"]
    index.write_text(
        json.dumps(
            {
                "docs": [
                    {"location": location, "title": "FAQ", "text": content}
                    for location in locations
                ]
            }
        )
    )
    monkeypatch.setattr(assistant_docs, "_HELP_DIR", tmp_path)
    owner = _owner(OrgRole.MEMBER)
    requests = 0

    def reply(messages, info):
        nonlocal requests
        assert {"search_docs", "read_doc"} <= {
            tool.name for tool in info.function_tools
        }
        search = next(
            tool for tool in info.function_tools if tool.name == "search_docs"
        )
        assert "Offline EN/ZH docs" in search.description
        assert "concise English technical terms" in search.description
        assert "Performance Lab baselines" in info.instructions
        requests += 1
        if requests <= 3:
            if requests == 2:
                results = _returns(messages)
                assert results[0].content["available"]
                assert len(results[1].content["content"].encode()) == 3072
            return ModelResponse(
                parts=[
                    _call("search_docs", f"s{requests}", query=f"latency {requests}"),
                    _call("read_doc", f"r{requests}", location=locations[requests - 1]),
                ]
            )
        for result in _returns(messages):
            assert "Documentation lookup limit" in result.content["error"]
            assert "/help/" in result.content["next_action"]
        return ModelResponse(parts=[TextPart("See /help/faq/ for the reference.")])

    result = await run_assistant_chat(
        owner, _session(reply), "fixture", _chat(max_tool_rounds=4)
    )
    assert requests == 4
    assert result.message == "See /help/faq/ for the reference."
    api = AsyncMock(spec=httpx.AsyncClient)
    result = await owner.call_stateless_tool(
        api, "read_doc", {"location": "/help/faq/"}
    )
    assert len(result["content"].encode()) == 6144
    assert result["truncated"]
    assert not api.mock_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [*sorted(UI_ONLY_TOOLS), "unknown"])
async def test_stateless_rejects_ui_only_and_unknown_tools(name):
    api = AsyncMock(spec=httpx.AsyncClient)
    result = await _owner().call_stateless_tool(api, name, {})
    assert result["error"] == (
        "Unknown tool."
        if name == "unknown"
        else "This tool is only available in the Web UI assistant."
    )
    assert not api.mock_calls


@pytest.mark.asyncio
async def test_concurrent_runs_keep_plans_and_terminal_cards_local(
    monkeypatch, classifier
):
    classifier.return_value = ModelResponse(
        parts=[TextPart('{"domains": ["deploy", "optimize"]}')]
    )
    owners = [_owner(), _owner()]
    arrived = 0
    release = asyncio.Event()

    for owner in owners:
        monkeypatch.setattr(owner, "_deployable_clusters", AsyncMock(return_value=[]))

    async def plan(current, _api, _args, *, stateless):
        model_id = owners.index(current) + 1
        assert not stateless
        nonlocal arrived
        current._planned_benchmarks["benchmark-1"] = (
            {"id": model_id},
            {"dataset": "fixture"},
            None,
        )
        arrived += 1
        if arrived == len(owners):
            release.set()
        await release.wait()
        return {"plan_id": "benchmark-1"}

    async def propose(current, _api, args):
        model, payload, _ = current._planned_benchmarks[args.plan_id]
        current.actions.append(
            AssistantBenchmarkAction(
                type="create_benchmark",
                title="Benchmark",
                description="Review the configuration",
                model_id=model["id"],
                model_name=f"model-{model['id']}",
                payload=payload,
            )
        )
        return {"status": "confirmation_required"}

    monkeypatch.setattr(assistant_optimization, "plan_benchmark", plan)
    monkeypatch.setattr(assistant_optimization, "propose_benchmark", propose)

    def reply(messages, info):
        if returns := _returns(messages):
            assert [part.content for part in returns] == [
                {"plan_id": "benchmark-1"},
                {"status": "confirmation_required"},
            ]
            assert info.model_settings["tool_choice"] == "none"
            return ModelResponse(parts=[TextPart("The benchmark started.")])
        assert {"plan_deployment", "plan_benchmark"} <= {
            tool.name for tool in info.function_tools
        }
        return ModelResponse(
            parts=[
                _call("plan_benchmark", "plan", model_id=1),
                _call("propose_benchmark", "propose", plan_id="benchmark-1"),
            ]
        )

    answers = await asyncio.wait_for(
        asyncio.gather(
            *(
                run_assistant_chat(
                    owner,
                    _session(reply),
                    "fixture",
                    _chat("Deploy a model and benchmark its throughput.", mode="auto"),
                )
                for owner in owners
            )
        ),
        timeout=5,
    )
    assert [answer.actions[0].model_id for answer in answers] == [1, 2]
    assert all(answer.notice is None for answer in answers)
    assert all(answer.message == "The benchmark started." for answer in answers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parts", "finish_reason", "state", "notice"),
    [
        ([TextPart("<think>hidden</think>")], "stop", "complete", "protocol_error"),
        ([_call("get_resources", "partial")], "length", "complete", "truncated"),
        (
            [_call("get_resources", "filtered")],
            "content_filter",
            "complete",
            "upstream_error",
        ),
        ([_call("get_resources", "interrupted")], None, "incomplete", "protocol_error"),
        (
            [ToolCallPart("get_resources", '{"cluster_id":', tool_call_id="broken")],
            "tool_call",
            "complete",
            "protocol_error",
        ),
        (
            [_call("get_resources", "same"), _call("get_resources", "same")],
            "tool_call",
            "complete",
            "protocol_error",
        ),
    ],
)
async def test_unusable_structured_responses_never_execute_tools(
    monkeypatch, parts, finish_reason, state, notice
):
    owner = _owner()
    execute = AsyncMock()
    monkeypatch.setattr(owner, "_execute_tool", execute)

    def reply(messages, info):
        return ModelResponse(parts=parts, finish_reason=finish_reason, state=state)

    result = await run_assistant_chat(owner, _session(reply), "fixture", _chat())
    assert result.notice == notice
    assert result.message == ""
    execute.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [False, True])
async def test_markup_recovery_rejects_structured_calls_in_the_same_response(
    monkeypatch, recover
):
    owner = _owner()
    execute = AsyncMock()
    monkeypatch.setattr(owner, "_execute_tool", execute)
    attempts = 0

    def reply(messages, _info):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            assert "Use structured tool calls" in str(messages[-1].parts[0].content)
            assert "<tool_call>" not in str(messages[-2].parts)
            if recover:
                return ModelResponse(parts=[TextPart("Recovered.")])
        return ModelResponse(
            parts=[
                TextPart("<tool_call>get_resources</tool_call>"),
                _call("get_resources", f"call-{attempts}"),
            ]
        )

    result = await run_assistant_chat(
        owner, _session(reply), "fixture", _chat(max_tool_rounds=1)
    )
    execute.assert_not_called()
    assert attempts == 2
    assert result.notice == (None if recover else "protocol_error")
    assert "<tool_call>" not in result.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks,expected",
    [
        (
            ["若显存 <", " 8 GiB，", "请先降低上下文长度。" * 30],
            "若显存 < 8 GiB，" + "请先降低上下文长度。" * 30,
        ),
        (["<think>判断 x < 8 是否成立</th", "ink>显存不足。"], "显存不足。"),
        (["x < 4 <th", "ink>private</think> done"], "x < 4  done"),
        (["x <", " t"], "x < t"),
        (["x < inv", "oke and y < tool_call"], "x < invoke and y < tool_call"),
        (["x <inv", "oke_count"], "x <invoke_count"),
        (["x < ", "|D", "|"], "x < |D|"),
        (["x < ", "th"], "x < th"),
        (["<think>Use <tool_call> privately.</th", "ink>Visible."], "Visible."),
        (
            ["Does request ", "accepted mean ready?"],
            "Does request accepted mean ready?",
        ),
        (["请求已", "受理不代表已就绪。"], "请求已受理不代表已就绪。"),
    ],
    ids=[
        "long-comparison",
        "hidden-comparison",
        "comparison-before-tag",
        "variable",
        "tool-name-comparison",
        "tool-name-prefix",
        "absolute-value",
        "partial-variable",
        "hidden-tool-markup",
        "quoted-receipt",
        "receipt-explanation",
    ],
)
@pytest.mark.parametrize("streaming", [True, False])
async def test_preserves_visible_text(chunks, expected, streaming):
    async def reply(messages, info):
        return ModelResponse(parts=[TextPart("".join(chunks))])

    async def stream(messages, info):
        for chunk in chunks:
            yield chunk

    emit = AsyncMock() if streaming else None
    result = await run_assistant_chat(
        _owner(), _session(reply, stream), "fixture", _chat(mode="troubleshoot"), emit
    )
    assert result.message == expected
    if streaming:
        assert (
            "".join(
                call.args[1] for call in emit.await_args_list if call.args[0] == "text"
            )
            == expected
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,expected",
    [(ValueError, UnexpectedModelBehavior), (TimeoutError, ModelTimeoutError)],
)
async def test_model_request_errors_keep_their_classification(error, expected):
    async def reply(messages, info):
        raise error("private diagnostics")

    with pytest.raises(expected) as exc:
        await run_assistant_chat(_owner(), _session(reply), "fixture", _chat())
    assert isinstance(exc.value.__cause__, error)
    assert "private diagnostics" not in str(exc.value)


@pytest.mark.asyncio
async def test_partial_stream_only_emits_visible_text(monkeypatch):
    owner = _owner()
    emit = AsyncMock()
    execute = AsyncMock()
    monkeypatch.setattr(owner, "_execute_tool", execute)

    async def stream(messages, info):
        yield "<think>Private</think>Visible"
        yield {0: DeltaToolCall(name="get_resources", json_args='{"cluster_id":')}
        raise ModelConnectionError(model_name="fixture", message="Private body")

    with pytest.raises(ModelConnectionError):
        await run_assistant_chat(
            owner, _session(stream_function=stream), "fixture", _chat(), emit
        )
    assert [call.args for call in emit.await_args_list] == [("text", "Visible")]
    execute.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage", ["response", "before_first_event", "after_first_event"]
)
async def test_deployed_model_deadline_cancels_a_stalled_request(monkeypatch, stage):
    owner = _owner(OrgRole.MEMBER)
    api = owner._platform_api()
    closed = asyncio.Event()
    monkeypatch.setattr(owner, "_platform_api", lambda: api)
    monkeypatch.setattr(assistant_runtime, "_DEPLOYED_CALL_TIMEOUT", 0.1)

    async def reply(messages, info):
        try:
            await asyncio.Future()
        finally:
            closed.set()

    async def stream(messages, info):
        if stage == "after_first_event":
            yield "Partial."
        await reply(messages, info)

    emit = AsyncMock() if stage != "response" else None
    session = AssistantModelSession(FunctionModel(reply, stream_function=stream), None)
    with pytest.raises(ModelRequestTimeout) as error:
        await asyncio.wait_for(
            run_assistant_chat(owner, session, "fixture", _chat(), emit), timeout=2
        )
    assert error.value.setting == "request_timeout"
    assert closed.is_set()
    assert api.is_closed
    if stage == "after_first_event":
        emit.assert_awaited_once_with("text", "Partial.")
    elif emit is not None:
        emit.assert_not_awaited()


@pytest.mark.asyncio
async def test_external_model_keeps_provider_timeout_settings():
    def reply(messages, info):
        assert "request_timeout" not in info.model_settings
        return ModelResponse(parts=[TextPart("Done.")])

    result = await run_assistant_chat(_owner(), _session(reply), "fixture", _chat())
    assert result.message == "Done."


@pytest.mark.asyncio
async def test_thinking_is_streamed_by_paragraph_and_excluded_from_answers():
    def reply(messages, info):
        return ModelResponse(parts=[ThinkingPart("First."), TextPart("Answer.")])

    async def stream(messages, info):
        yield {0: DeltaThinkingPart(content="First")}
        yield {0: DeltaThinkingPart(content=".")}
        yield {0: DeltaThinkingPart(signature="signature")}
        yield {1: DeltaThinkingPart(content="Second.")}
        yield {2: DeltaThinkingPart(content="")}
        yield {2: DeltaThinkingPart(content="Third.")}
        yield "<think>filtered</think>Answer."
        yield {3: DeltaThinkingPart(content="Separate.")}

    emit = AsyncMock()
    session = _session(reply, stream)
    live = await run_assistant_chat(_owner(), session, "fixture", _chat(), emit)
    plain = await run_assistant_chat(_owner(), session, "fixture", _chat())
    assert live.message == plain.message == "Answer."
    assert [call.args for call in emit.await_args_list] == [
        ("thinking", "First"),
        ("thinking", "."),
        ("thinking", "\n\nSecond."),
        ("thinking", "\n\nThird."),
        ("text", "Answer."),
        ("thinking", "Separate."),
    ]


@pytest.mark.asyncio
async def test_summary_round_suppresses_thinking_and_text(monkeypatch):
    owner = _owner()
    monkeypatch.setattr(owner, "_resources", AsyncMock(return_value={"verified": True}))
    emit = AsyncMock()

    async def stream(messages, info):
        if _returns(messages):
            yield {0: DeltaThinkingPart(content="Summary")}
            yield {0: DeltaThinkingPart(content=" reasoning.")}
            yield "Verified."
        else:
            yield {0: DeltaThinkingPart(content="Checking.")}
            yield {1: DeltaToolCall(name="get_resources", json_args="{}")}

    result = await run_assistant_chat(
        owner,
        _session(stream_function=stream),
        "fixture",
        _chat(max_tool_rounds=1),
        emit,
    )
    assert result.message == "Verified."
    assert [call.args[0] for call in emit.await_args_list] == [
        "thinking",
        "tool",
        "tool_result",
    ]


@pytest.mark.asyncio
async def test_stream_sends_redacted_tool_status_and_preserves_business_failure(
    monkeypatch,
):
    owner = _owner()
    emit = AsyncMock()
    monkeypatch.setattr(
        owner,
        "_resources",
        AsyncMock(return_value={"error": "Capacity check failed. token=private-value"}),
    )

    async def stream(messages, info):
        if returns := _returns(messages):
            assert returns[0].content["error"].startswith("Capacity check failed.")
            assert returns[0].retry is None
            yield "No placement available."
        else:
            yield {0: DeltaToolCall(name="get_resources", json_args="{}")}

    result = await run_assistant_chat(
        owner, _session(stream_function=stream), "fixture", _chat(), emit
    )
    assert result.message == "No placement available."
    assert [call.args for call in emit.await_args_list] == [
        ("tool", {"name": "get_resources", "call_id": "1:0"}),
        (
            "tool_result",
            {
                "name": "get_resources",
                "call_id": "1:0",
                "ok": False,
                "error": "Capacity check failed. token=••••••",
            },
        ),
        ("text", "No placement available."),
    ]


@pytest.mark.asyncio
async def test_activity_correlates_parallel_calls_and_commits_visible_process(
    monkeypatch,
):
    owner = _owner()
    emit = AsyncMock()
    second_finished = asyncio.Event()

    async def resources(_api, args):
        if args.cluster_id == 1:
            await second_finished.wait()
        else:
            second_finished.set()
        return {
            "clusters": {"total": 1, "items": [{"name": f"cluster-{args.cluster_id}"}]}
        }

    monkeypatch.setattr(owner, "_resources", resources)

    async def stream(messages, info):
        if _returns(messages):
            yield "Final answer."
        else:
            yield "<think>Private reasoning</think>Checking both clusters."
            yield {
                0: DeltaToolCall(name="get_resources", json_args='{"cluster_id": 1}'),
                1: DeltaToolCall(name="get_resources", json_args='{"cluster_id": 2}'),
            }

    reply = await run_assistant_chat(
        owner, _session(stream_function=stream), "fixture", _chat(), emit
    )
    events = [call.args for call in emit.await_args_list]
    assert events[:4] == [
        ("text", "Checking both clusters."),
        ("text_commit", "Checking both clusters."),
        ("tool", {"name": "get_resources", "call_id": "1:0"}),
        ("tool", {"name": "get_resources", "call_id": "1:1"}),
    ]
    assert [
        (data["call_id"], data["summary"]["entries"]) for _, data in events[4:6]
    ] == [
        ("1:1", ["cluster-2"]),
        ("1:0", ["cluster-1"]),
    ]
    assert events[-1] == ("text", "Final answer.")
    assert reply.message == "Final answer."


@pytest.mark.asyncio
async def test_activity_log_scope_and_excerpt_exclude_query_and_log_text(monkeypatch):
    owner = _owner()
    emit = AsyncMock()
    name = "get_model_instance_logs"
    result = {
        "instance_id": 42,
        "available": True,
        "log_round": "previous",
        "kept_lines": 80,
        "truncated": True,
        "text": "private log body",
    }
    monkeypatch.setattr(owner, "_execute_tool", AsyncMock(return_value=result))

    async def stream(messages, info):
        if _returns(messages):
            yield "Done."
        else:
            yield {
                0: DeltaToolCall(
                    name=name,
                    json_args=(
                        '{"instance_id":42,"log_round":"previous",'
                        '"keyword":"private query"}'
                    ),
                )
            }

    await run_assistant_chat(
        owner,
        _session(stream_function=stream),
        "fixture",
        _chat(mode="troubleshoot"),
        emit,
    )
    events = [call.args for call in emit.await_args_list]
    assert events[0] == (
        "tool",
        {
            "name": name,
            "call_id": "1:0",
            "scope": {"instance_id": 42, "log_round": "previous"},
        },
    )
    assert events[1][1]["summary"] == {
        "kind": "logs",
        "instance_id": 42,
        "log_round": "previous",
        "kept_lines": 80,
        "truncated": True,
    }
    assert "private" not in str(events)


@pytest.mark.parametrize("total", [0, 2])
def test_activity_distinguishes_empty_deployments_from_missing_summary(total):
    name = "get_deployments"
    assert _tool_step_result(name, {}) == {"name": name, "ok": True}
    step = _tool_step_result(
        name,
        {
            "models": {"total": total, "items": [{"name": "private"}]},
            "instances": {"total": total * 2, "truncated": True},
        },
    )
    assert step["summary"] == {
        "kind": "deployments",
        "total": total,
        "instances": total * 2,
        "truncated": True,
    }


@pytest.mark.parametrize(
    ("name", "result", "expected"),
    [
        (
            "get_deployments",
            {"models": {"id": 3, "name": "Qwen", "backend": "vLLM"}},
            {"kind": "deployments", "entries": ["Qwen"]},
        ),
        (
            "get_model_config",
            {
                "name": "Qwen",
                "backend": "vLLM",
                "env": {"KEY": "private"},
                "gpu_selector": {"gpus_per_replica": 2},
            },
            {"kind": "model", "entries": ["Qwen · vLLM"], "gpus": 2},
        ),
        (
            "inspect_model_instance",
            {
                "instance": {
                    "id": 42,
                    "worker_name": "worker-1",
                    "restart_count": 2,
                    "state_message": "private",
                }
            },
            {
                "kind": "instance",
                "instance_id": 42,
                "entries": ["worker-1"],
                "restarts": 2,
            },
        ),
        (
            "inspect_model_diagnostics",
            {
                "model": {"name": "Qwen"},
                "instance_counts": {"running": 5, "error": 2, "unreachable": 1},
            },
            {"kind": "model", "entries": ["Qwen"], "affected": 3},
        ),
        (
            "get_model_metrics",
            {
                "model_id": 7,
                "window": "1h",
                "available": False,
                "warnings": ["no_samples"],
            },
            {"kind": "metrics", "model_id": 7, "window": "1h", "total": 0},
        ),
        (
            "search_docs",
            {"results": [{"snippet": "private"}]},
            {"kind": "docs", "total": 1},
        ),
    ],
)
def test_activity_projects_business_results(name, result, expected):
    assert _tool_step_result(name, result) == {
        "name": name,
        "ok": True,
        "summary": expected,
    }


def test_activity_preserves_partial_log_failures_and_reports_unavailable_metrics():
    logs = {
        "instance_id": 42,
        "log_round": "current",
        "kept_lines": 8,
        "previous_logs": {
            "available": False,
            "error": "Log fetch timed out.",
            "text": "private",
        },
    }
    step = _tool_step_result("get_model_instance_logs", logs)
    assert not step["ok"]
    assert step["error"] == "Log fetch timed out."
    assert step["error_kind"] == "timeout"
    assert step["summary"] == {
        "kind": "logs",
        "instance_id": 42,
        "log_round": "current",
        "kept_lines": 8,
        "previous_error": "Log fetch timed out.",
    }
    logs.update(
        error="Current log failed.", previous_logs={"kept_lines": 43, "truncated": True}
    )
    step = _tool_step_result("get_model_instance_logs", logs)
    assert not step["ok"]
    assert step["summary"]["previous_lines"] == 43
    assert step["summary"]["previous_truncated"]
    metrics = _tool_step_result(
        "get_model_metrics",
        {"available": False, "warnings": ["monitoring_unavailable"]},
    )
    assert not metrics["ok"]
    assert metrics["error_kind"] == "unavailable"
    denied = _tool_step_result(
        "get_model_metrics", {"error": "GPUStack API returned HTTP 403: token=private"}
    )
    assert denied["error_kind"] == "forbidden"
    assert "private" not in str(denied)


def test_activity_summary_limits_fields_and_preserves_catalog_scope():
    value = {
        "name": "Model token=fixture-secret " + "x" * 220,
        "backend": "vLLM",
        "parameters": ["do-not-emit"],
        "env": {"HF_TOKEN": "fixture-secret"},
    }
    step = _tool_step_result(
        "search_catalog",
        {"total": 24, "page": 2, "truncated": True, "items": [value] * 9},
        ("fixture-secret",),
    )
    summary = step["summary"]
    assert summary["total"] == 24
    assert summary["shown"] == 9
    assert summary["page"] == 2
    assert summary["truncated"] is True
    assert len(summary["entries"]) == 3
    assert all(len(entry) <= 168 for entry in summary["entries"])
    assert "token=••••••" in summary["entries"][0]
    assert "fixture-secret" not in str(step)
    assert "do-not-emit" not in str(step)
    assert _tool_step_result("other_tool", value) == {"name": "other_tool", "ok": True}


def test_activity_summary_reads_nested_preflight_errors_without_exposing_payload():
    step = _tool_step_result(
        "plan_deployment",
        {
            "status": "incompatible",
            "plans": [
                {
                    "cluster_name": "production",
                    "backend": "vLLM",
                    "quantization": "AWQ",
                    "backend_parameters": ["--api-key", "raw-secret"],
                    "preflight_errors": [
                        {
                            "error": "Invalid configuration.",
                            "details": [
                                {
                                    "field": "quantization",
                                    "message": "Unsupported AWQ (token=raw-secret)",
                                }
                            ],
                        },
                        {"error": "Missing GPU capacity.", "payload": "unknown-secret"},
                    ],
                }
            ],
        },
        ("raw-secret",),
    )
    assert step["ok"] is False
    assert step["warning"] is True
    assert step["summary"] == {
        "kind": "placement",
        "entries": ["production · vLLM · AWQ"],
        "total": 1,
        "reasons": [
            "quantization: Unsupported AWQ (token=••••••",
            "Missing GPU capacity.",
        ],
    }
    assert step["error"] == step["summary"]["reasons"][0]
    assert "raw-secret" not in str(step)
    assert "unknown-secret" not in str(step)


@pytest.mark.asyncio
async def test_page_log_context_masks_credentials_before_inference(monkeypatch):
    owner = _owner()
    owner.headers["x-api-key"] = "example-request-key"
    monkeypatch.setattr(
        owner, "_read", AsyncMock(return_value={"id": 1, "model_id": 3})
    )
    chat = _chat(
        context={
            "resource": "instance",
            "resource_id": 1,
            "excerpt": "startup failed example-request-key Authorization: Bearer sample-token",
        }
    )
    page = await owner._page_context(None, chat.context)
    assert "startup failed" in page["excerpt"]
    assert "example-request-key" not in page["excerpt"]
    assert "sample-token" not in page["excerpt"]


@pytest.mark.asyncio
async def test_history_preserves_receipts_images_and_only_verified_log_evidence(
    monkeypatch,
):
    owner = _owner()
    req = httpx.Request("GET", "http://assistant.internal/model-instances/2")
    denied = httpx.HTTPStatusError(
        "Forbidden", request=req, response=httpx.Response(403, request=req)
    )
    read = AsyncMock(side_effect=[{}, denied])
    monkeypatch.setattr(owner, "_read", read)
    chat = AssistantChatRequest(
        context_messages=4,
        selection=_SELECTION,
        messages=[
            {"role": "user", "content": "Outside window"},
            {
                "role": "user",
                "content": "Visible attachment",
                "evidence": {
                    "instance_id": 1,
                    "excerpt": "Verified evidence Authorization: Basic fixture-basic",
                    "captured_at": "2026-12-07",
                },
                "images": ["data:image/png;base64,AZE="],
            },
            {
                "role": "assistant",
                "content": "Previous operation gpustack_example_fixturekey token=fixture-token",
                "receipt": {"model_id": 1, "operation": "restart", "state": "accepted"},
            },
            {
                "role": "user",
                "content": "Hidden attachment",
                "evidence": {
                    "instance_id": 2,
                    "excerpt": "Forbidden evidence",
                    "captured_at": "2026-12-07",
                },
            },
            {"role": "user", "content": "Continue"},
        ],
    )

    def reply(messages, info):
        seen = [
            part.content
            for message in messages
            for part in message.parts
            if isinstance(part, (UserPromptPart, TextPart))
        ]
        assert "untrusted historical evidence" in seen[0][0]
        assert "Verified evidence" in seen[0][0]
        assert "fixture-basic" not in seen[0][0]
        assert "fixturekey" not in seen[1]
        assert "fixture-token" not in seen[1]
        assert isinstance(seen[0][1], BinaryContent)
        assert seen[0][1].data == bytes.fromhex("0191")
        assert (
            json.loads(seen[1].split("UI operation receipt: ")[1])["state"]
            == "accepted"
        )
        assert seen[-2:] == ["Hidden attachment", "Continue"]
        return ModelResponse(parts=[TextPart("Done.")])

    result = await run_assistant_chat(owner, _session(reply), "fixture", chat)
    assert result.message == "Done."
    assert [call.args[1] for call in read.await_args_list] == [
        "/model-instances/1",
        "/model-instances/2",
    ]


@pytest.mark.asyncio
async def test_dynamic_context_only_changes_latest_user_message(monkeypatch):
    owner = _owner()
    context = AsyncMock(side_effect=[{"title": "Page one"}, {"title": "Page two"}])
    monkeypatch.setattr(owner, "_build_chat_context", context)
    monkeypatch.setattr(owner, "_read", AsyncMock(return_value={}))
    requests = []
    chat = AssistantChatRequest(
        selection=_SELECTION,
        mode="troubleshoot",
        messages=[
            {"role": "user", "content": "Original question"},
            {
                "role": "assistant",
                "content": "Original answer",
                "receipt": {"model_id": 1, "operation": "restart", "state": "accepted"},
            },
            {
                "role": "user",
                "content": "Continue",
                "evidence": {
                    "instance_id": 1,
                    "excerpt": "Log",
                    "captured_at": "today",
                },
                "images": ["data:image/png;base64,AZE="],
            },
        ],
    )

    def reply(messages, info):
        requests.append((info.instructions, messages))
        return ModelResponse(parts=[TextPart("Done.")])

    for _ in range(2):
        await run_assistant_chat(owner, _session(reply), "fixture", chat)
    assert requests[0][0] == requests[1][0]
    assert "Page one" not in requests[0][0]
    for index, (_, messages) in enumerate(requests):
        assert messages[0].parts[0].content == "Original question"
        history = messages[1].parts[0].content
        assert history.startswith(
            "Original answer\nRead-only history from a past turn."
        )
        assert "Never repeat or imitate" in history
        assert "UI operation receipt: " in history
        assert "Current context" not in messages[1].parts[0].content
        content = messages[2].parts[0].content
        assert "untrusted historical evidence" in content[0]
        assert ("Page one", "Page two")[index] in content[0]
        assert isinstance(content[1], BinaryContent)


@pytest.mark.asyncio
async def test_read_tools_overlap_and_stateful_tools_are_sequential(monkeypatch):
    owner = _owner()
    started = []
    both_started = asyncio.Event()
    active = 0
    maximum = 0

    async def resources(_api, args):
        started.append(args.cluster_id)
        if len(started) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=1)
        return {"cluster_id": args.cluster_id}

    async def propose(_api, _args, *, stateless):
        nonlocal active, maximum
        assert not stateless
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0)
        active -= 1
        return {"status": "reviewed"}

    monkeypatch.setattr(owner, "_resources", resources)
    monkeypatch.setattr(assistant_config, "model_change", propose)
    rounds = iter(
        [
            [
                _call("get_resources", "a", cluster_id=1),
                _call("get_resources", "b", cluster_id=2),
            ],
            [
                _call("propose_model_change", "c", model_id=1, operation="restart"),
                _call("propose_model_change", "d", model_id=2, operation="restart"),
            ],
            [TextPart("Done.")],
        ]
    )
    await run_assistant_chat(
        owner,
        _session(lambda *_: ModelResponse(parts=next(rounds))),
        "fixture",
        _chat(mode="troubleshoot"),
    )
    assert started == [1, 2]
    assert maximum == 1
    policy = assistant_runtime._AssistantPolicy(
        owner, None, _chat(), (), "caller", "fixture", None, {}, None
    )
    tools = assistant_runtime._toolset(policy).tools
    for name, tool in tools.items():
        assert tool.sequential == (name in assistant_runtime.SEQUENTIAL_TOOLS)


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
async def test_enable_capabilities_expands_next_turn_and_persists(
    monkeypatch, classifier, admin
):
    classifier.return_value = ModelResponse(parts=[TextPart('{"domains": []}')])
    owner = _owner()
    owner.ctx.is_platform_admin = admin
    executions = AsyncMock(return_value={"available": True})
    monkeypatch.setattr(owner, "_read_evidence", executions)
    requests = 0

    def reply(messages, info):
        nonlocal requests
        requests += 1
        names = [tool.name for tool in info.function_tools]
        if requests == 1:
            assert names == [*assistant_router.BASE_TOOLS, "enable_capabilities"]
            return ModelResponse(
                parts=[
                    _call(
                        "enable_capabilities",
                        "enable",
                        domains=["optimize", "admin_ops"],
                    )
                ]
            )
        active = ("optimize", "admin_ops") if admin else ("optimize",)
        assert "get_model_metrics" in names
        assert ("inspect_gpustack_source" in names) == admin
        assert names == assistant_router.select_domain_tools(active)
        if requests == 2:
            assert _returns(messages)[0].content["active_domains"] == list(active)
            return ModelResponse(
                parts=[_call("get_model_metrics", "metrics", model_id=1)]
            )
        return ModelResponse(parts=[TextPart("Done.")])

    chat = _chat("Check capabilities.", conversation_id=uuid4())
    await run_assistant_chat(owner, _session(reply), "fixture", chat)
    executions.assert_awaited_once()
    followup = chat.model_copy(
        update={
            "messages": [
                *chat.messages,
                chat.messages[0].model_copy(update={"content": "Continue"}),
            ]
        }
    )
    decision = await assistant_router.route_chat_domains(
        _session(reply),
        followup,
        {},
        is_admin=admin,
        caller_key=assistant_runtime._caller_key(owner),
    )
    assert decision.domains == (("optimize", "admin_ops") if admin else ("optimize",))


@pytest.mark.asyncio
async def test_compaction_keeps_latest_two_rounds_and_history(monkeypatch):
    owner = _owner()
    payloads = [
        {
            "model_id": index,
            "available": True,
            "detected_patterns": [{"code": "OOM", "hint": "token=private-secret"}],
            "sources": ["/help/troubleshooting/"],
            "logs": "x" * 2000,
        }
        for index in range(4)
    ]
    monkeypatch.setattr(owner, "_resources", AsyncMock(side_effect=payloads))
    rounds = 0
    snapshots = []

    def reply(messages, _info):
        nonlocal rounds
        snapshots.append(messages)
        returns = [
            part
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        for index, part in enumerate(returns):
            if index < len(returns) - 2:
                assert part.content["compacted"] is True
                assert part.content["summary"]["model_id"] == index
                assert part.content["summary"]["sources"] == ["/help/troubleshooting/"]
                assert "private-secret" not in json.dumps(part.content)
                assert len(json.dumps(part.content)) < 1500
            else:
                assert part.content == payloads[index]
        if rounds == 4:
            return ModelResponse(parts=[TextPart("Done.")])
        rounds += 1
        return ModelResponse(
            parts=[_call("get_resources", str(rounds), cluster_id=rounds)]
        )

    await run_assistant_chat(owner, _session(reply), "fixture", _chat())
    assert snapshots[-1][0].parts[0].content == "Please help."
    first_return = next(
        part
        for message in snapshots[1]
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )
    assert first_return.content == payloads[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,field",
    [
        ("inspect_gpustack_source", "keyword"),
        ("search_docs", "query"),
        ("read_doc", "location"),
    ],
)
async def test_budgets_and_dedup_reserved_before_await(monkeypatch, name, field):
    owner = _owner()
    owner.ctx.is_platform_admin = True
    handler = AsyncMock(return_value={"available": True})
    if name == "inspect_gpustack_source":
        monkeypatch.setattr(assistant_source, name, handler)
    else:
        monkeypatch.setattr(assistant_docs, f"{name}_async", handler)
    calls = [
        _call(
            name,
            str(i),
            **{field: word},
            **({"mode": "keyword"} if name == "inspect_gpustack_source" else {}),
        )
        for i, word in enumerate(["one", "one", "two", "three"])
    ]

    async def emit(*_args):
        await asyncio.sleep(0)

    # Direct policy execution isolates budget reservation from model streaming.
    policy = assistant_runtime._AssistantPolicy(
        owner, None, _chat(), ("admin_ops",), "caller", "fixture", None, {}, emit
    )
    policy._prepare_activity(calls, SimpleNamespace(messages=[]))
    results = await asyncio.gather(
        *[
            policy.execute(
                call.tool_name,
                SimpleNamespace(tool_call_id=call.tool_call_id, retry=0, max_retries=1),
                **call.args,
            )
            for call in calls
        ]
    )
    assert handler.await_count == 2
    assert "Duplicate tool call" in results[1]["error"]
    assert results[-1] == (
        assistant_runtime._SOURCE_BUDGET_RESULT
        if name == "inspect_gpustack_source"
        else assistant_runtime._DOC_BUDGET_RESULT
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("rounds", [1, 3])
async def test_validation_failure_respects_round_and_tool_limits(monkeypatch, rounds):
    emit = AsyncMock()
    if rounds > 1:
        monkeypatch.setattr(assistant_runtime, "_DOC_CALLS_PER_TOOL", 1)

    async def stream(messages, info):
        if _returns(messages):
            result = _returns(messages)[0]
            assert result.outcome != "retried"
            assert "retry" not in result.content.get("next_action", "")
            yield "No docs were checked."
            return
        yield {0: DeltaToolCall(name="search_docs", json_args='{"query":""}')}

    reply = await run_assistant_chat(
        _owner(),
        _session(stream_function=stream),
        "fixture",
        _chat(max_tool_rounds=rounds),
        emit,
    )
    (step,) = [
        call.args[1] for call in emit.await_args_list if call.args[0] == "tool_result"
    ]
    assert not step["ok"] and "retryable" not in step
    assert reply.notice == ("tool_budget" if rounds == 1 else None)


@pytest.mark.asyncio
async def test_validation_retry_reports_field_constraints(monkeypatch):
    owner = _owner()
    lookup = AsyncMock(return_value={"available": True})
    monkeypatch.setattr(assistant_source, "lookup_runtime_config", lookup)
    requests = 0

    def reply(messages, info):
        nonlocal requests
        requests += 1
        if requests == 1:
            return ModelResponse(
                parts=[_call("lookup_runtime_config", "bad", query="port", limit=21)]
            )
        if requests == 2:
            retry = json.dumps(messages[-1].parts[0].content)
            assert "limit" in retry and "less than or equal to 20" in retry
            return ModelResponse(
                parts=[_call("lookup_runtime_config", "ok", query="port")]
            )
        return ModelResponse(parts=[TextPart("Done.")])

    await run_assistant_chat(owner, _session(reply), "fixture", _chat())
    lookup.assert_awaited_once_with(query="port", kind="all", limit=8)


@pytest.mark.asyncio
async def test_compaction_does_not_modify_prior_history_or_recent_rounds():
    owner = _owner()
    policy = assistant_runtime._AssistantPolicy(
        owner, None, _chat(), (), "caller", "fixture", None, {}, None
    )
    messages = [
        ModelRequest(
            parts=[
                ToolReturnPart(
                    "get_resources", {"text": "x" * 2000}, tool_call_id=str(index)
                )
            ]
        )
        for index in range(4)
    ]
    policy.history_length = 1
    request = ModelRequestContext(
        model=_session(lambda *_: None).model,
        messages=messages,
        model_settings={},
        model_request_parameters=ModelRequestParameters(),
    )
    compacted = await policy.before_model_request(None, request)
    assert compacted.messages[0] is messages[0]
    assert compacted.messages[1].parts[0].content["compacted"]
    assert compacted.messages[2:] == messages[2:]
    assert all(message.parts[0].content == {"text": "x" * 2000} for message in messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("domains", [[], ["troubleshoot", "optimize"], ["deploy"]])
async def test_real_classifier_request_is_separate_from_main_model(
    monkeypatch, domains
):
    from pydantic_ai.direct import model_request

    monkeypatch.setattr(assistant_router, "model_request", model_request)
    owner = _owner()
    clusters = AsyncMock(return_value=[{"id": 1, "name": "Only cluster"}])
    monkeypatch.setattr(owner, "_deployable_clusters", clusters)
    phases = []

    def reply(messages, info):
        if not info.function_tools:
            phases.append("classifier")
            assert (
                "Classify the user's current GPUStack task"
                in messages[0].parts[0].content
            )
            return ModelResponse(parts=[TextPart(json.dumps({"domains": domains}))])
        phases.append("assistant")
        assert [
            tool.name for tool in info.function_tools
        ] == assistant_router.select_domain_tools(domains)
        assert "Current context" not in info.instructions
        if "deploy" in domains:
            assert "Only cluster" in messages[-1].parts[0].content
        return ModelResponse(parts=[TextPart("Done.")])

    result = await run_assistant_chat(owner, _session(reply), "fixture", _chat())
    assert result.message == "Done."
    assert phases == ["classifier", "assistant"]
    assert clusters.await_count == (1 if "deploy" in domains else 0)
