"""Tool calling tests through GPUStack's OpenAI-compatible API."""

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Generator, List, Optional

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import wait_for_model_ready

TOOL_CALL_BACKEND_PARAMETERS = [
    "--enable-auto-tool-choice",
    "--tool-call-parser=hermes",
]

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather for a location.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City and state, for example Boston, MA.",
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                },
            },
            "required": ["location", "unit"],
            "additionalProperties": False,
        },
    },
}

CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression to evaluate.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}

SEARCH_RECORDS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_records",
        "description": "Search records with structured filters.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "filters": {
                    "type": "object",
                    "properties": {
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "active": {"type": "boolean"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["tags", "active", "limit"],
                    "additionalProperties": False,
                },
                "note": {"type": ["string", "null"]},
            },
            "required": ["query", "filters", "note"],
            "additionalProperties": False,
        },
    },
}

WEATHER_TOOL_CHOICE = {
    "type": "function",
    "function": {"name": "get_current_weather"},
}


def _attach_json(value, name: str) -> None:
    allure.attach(
        json.dumps(value, indent=2, ensure_ascii=False),
        name=name,
        attachment_type=allure.attachment_type.JSON,
    )


def _chat_completion(
    gpustack_client: GPUStackClient,
    model_name: str,
    messages: List[dict],
    tools: Optional[List[dict]] = None,
    **kwargs,
) -> dict:
    request = {
        "model": model_name,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "max_tokens": 256,
        "temperature": 0,
        **kwargs,
    }
    _attach_json(request, "Chat completion request")
    response = gpustack_client.chat_completion(**request)
    _attach_json(response, "Chat completion response")

    assert response.get("model") == model_name
    assert response.get("choices"), "Response has no choices"
    usage = response.get("usage") or {}
    assert usage.get("prompt_tokens", 0) > 0
    assert usage.get("completion_tokens", 0) >= 0
    assert usage.get("total_tokens") == (
        usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
    )
    return response


def _assert_tool_call(
    call: dict,
    expected_name: str,
    expected_arguments: Optional[Dict] = None,
) -> dict:
    assert call.get("id"), "Tool call has no ID"
    assert call.get("type") == "function"
    function = call.get("function") or {}
    assert function.get("name") == expected_name
    raw_arguments = function.get("arguments")
    assert isinstance(raw_arguments, str), "Tool arguments must be a JSON string"
    arguments = json.loads(raw_arguments)
    assert isinstance(arguments, dict), "Tool arguments must decode to an object"
    if expected_arguments is not None:
        assert arguments == expected_arguments
    return arguments


def _assert_single_tool_call(
    response: dict,
    expected_name: str,
    expected_arguments: Optional[Dict] = None,
    expected_finish_reason: str = "tool_calls",
) -> dict:
    choice = response["choices"][0]
    assert choice.get("finish_reason") == expected_finish_reason
    calls = choice["message"].get("tool_calls") or []
    assert len(calls) == 1, f"Expected one tool call, got {len(calls)}"
    return _assert_tool_call(calls[0], expected_name, expected_arguments)


def _assemble_stream_tool_calls(
    chunks: List[dict], expected_finish_reason: str = "tool_calls"
) -> List[dict]:
    assembled: Dict[int, dict] = {}
    finish_reasons = []

    for chunk in chunks:
        for choice in chunk.get("choices", []):
            finish_reason = choice.get("finish_reason")
            if finish_reason is not None:
                finish_reasons.append(finish_reason)
            for delta_call in choice.get("delta", {}).get("tool_calls") or []:
                index = delta_call.get("index")
                assert isinstance(index, int), "Streaming tool call has no index"
                call = assembled.setdefault(
                    index,
                    {"id": "", "type": "function", "name": "", "arguments": ""},
                )
                if delta_call.get("id"):
                    assert not call["id"] or call["id"] == delta_call["id"]
                    call["id"] = delta_call["id"]
                if delta_call.get("type"):
                    assert delta_call["type"] == "function"
                function = delta_call.get("function") or {}
                call["name"] += function.get("name") or ""
                call["arguments"] += function.get("arguments") or ""

    assert finish_reasons and finish_reasons[-1] == expected_finish_reason
    calls = [
        {
            "id": call["id"],
            "type": call["type"],
            "function": {
                "name": call["name"],
                "arguments": call["arguments"],
            },
        }
        for _, call in sorted(assembled.items())
    ]
    assert calls, "Streaming response contains no tool calls"
    return calls


def _assert_no_tool_call(response: dict) -> None:
    choice = response["choices"][0]
    message = choice["message"]
    assert choice.get("finish_reason") == "stop"
    assert not message.get("tool_calls")
    assert message.get("content") or message.get("reasoning_content")


PARALLEL_WEATHER_PROMPT = (
    "Call get_current_weather twice in parallel: once with location "
    "'Beijing, CN' and unit 'celsius', and once with location 'Boston, MA' "
    "and unit 'fahrenheit'."
)


def _parallel_weather_calls(
    gpustack_client: GPUStackClient,
    model_name: str,
    tool_choice,
) -> List[dict]:
    """Issue the parallel weather request and return the parsed tool calls."""
    response = _chat_completion(
        gpustack_client,
        model_name,
        messages=[{"role": "user", "content": PARALLEL_WEATHER_PROMPT}],
        tools=[WEATHER_TOOL],
        tool_choice=tool_choice,
    )
    choice = response["choices"][0]
    assert choice.get("finish_reason") == "tool_calls"
    return choice["message"].get("tool_calls") or []


def _assert_parallel_weather_calls(calls: List[dict]) -> None:
    """Both requested calls are present with distinct IDs and exact arguments."""
    assert len(calls) == 2, f"Expected two tool calls, got {len(calls)}"
    assert len({call.get("id") for call in calls}) == 2
    arguments = [_assert_tool_call(call, "get_current_weather") for call in calls]
    assert {argument.get("location") for argument in arguments} == {
        "Beijing, CN",
        "Boston, MA",
    }
    units_by_location = {
        argument.get("location"): argument.get("unit") for argument in arguments
    }
    assert units_by_location == {
        "Beijing, CN": "celsius",
        "Boston, MA": "fahrenheit",
    }


@allure.feature("Model Deployment")
@allure.story("Tool Calling with vLLM")
@pytest.mark.model
@pytest.mark.vllm
@pytest.mark.runner
@pytest.mark.runner_release
class TestVLLMToolCall:
    @pytest.fixture(scope="class")
    @classmethod
    def tool_call_model(
        cls,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
    ) -> Generator[dict, None, None]:
        name = model_name(e2e_config, "e2e-test-vllm-tool-call")
        existing = gpustack_client.get_model_by_name(name)
        if existing is not None:
            assert existing.get("backend") == "vLLM"
            assert existing.get("source") == e2e_config.models.source
            actual_parameters = existing.get("backend_parameters") or []
            assert all(
                parameter in actual_parameters
                for parameter in TOOL_CALL_BACKEND_PARAMETERS
            ), f"Model {name} was not deployed with tool calling enabled"

        model_helper.stop_running_models(
            exclude_ids=[existing["id"]] if existing else None
        )
        model, created = model_helper.get_or_deploy_model(
            repo_id=e2e_config.models.default_model,
            source=e2e_config.models.source,
            name=name,
            backend="vLLM",
            backend_version=resolve_backend_version(e2e_config, "vLLM"),
            backend_parameters=TOOL_CALL_BACKEND_PARAMETERS,
            replicas=1,
            wait=False,
            timeout=e2e_config.models.deploy_timeout,
        )
        try:
            model = wait_for_model_ready(
                gpustack_client,
                model["id"],
                timeout=e2e_config.models.deploy_timeout,
            )
            model_helper.validate_ready_model(model)
            _attach_json(model, "Tool call model")
            yield model
        finally:
            if created and e2e_config.test.cleanup:
                model_helper.delete_model_and_wait(model["id"])

    @allure.title("Select and call a tool with a non-streaming request")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.smoke
    def test_non_streaming_tool_call(
        self,
        gpustack_client: GPUStackClient,
        tool_call_model,
    ):
        response = _chat_completion(
            gpustack_client,
            tool_call_model["name"],
            messages=[
                {
                    "role": "user",
                    "content": (
                        "What is the weather in Boston? Use location exactly "
                        "'Boston, MA' and unit exactly 'fahrenheit'."
                    ),
                }
            ],
            tools=[WEATHER_TOOL, CALCULATOR_TOOL],
            tool_choice="auto",
        )
        _assert_single_tool_call(response, "get_current_weather")
        arguments = json.loads(
            response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        )
        assert arguments.get("location") == "Boston, MA"
        assert arguments.get("unit") == "fahrenheit"

    @allure.title("Answer a normal question without calling a tool")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.smoke
    def test_no_tool_call_when_not_needed(
        self,
        gpustack_client: GPUStackClient,
        tool_call_model,
    ):
        response = _chat_completion(
            gpustack_client,
            tool_call_model["name"],
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            tools=[WEATHER_TOOL, CALCULATOR_TOOL],
            tool_choice="auto",
        )
        _assert_no_tool_call(response)

    @allure.title("Assemble a tool call from streaming deltas")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.smoke
    def test_streaming_tool_call(
        self,
        gpustack_client: GPUStackClient,
        tool_call_model,
    ):
        request = {
            "model": tool_call_model["name"],
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Call the weather tool with location exactly 'Paris, FR' "
                        "and unit exactly 'celsius'."
                    ),
                }
            ],
            "tools": [WEATHER_TOOL],
            "tool_choice": WEATHER_TOOL_CHOICE,
            "stream": True,
            "max_tokens": 256,
            "temperature": 0,
        }
        _attach_json(request, "Streaming chat completion request")
        chunks = list(gpustack_client.chat_completion_stream_chunks(**request))
        _attach_json(chunks, "Streaming chunks")
        calls = _assemble_stream_tool_calls(chunks, expected_finish_reason="stop")
        _attach_json(calls, "Assembled tool calls")
        assert len(calls) == 1
        _assert_tool_call(
            calls[0],
            "get_current_weather",
            {"location": "Paris, FR", "unit": "celsius"},
        )

    @allure.title("Return independent parallel tool calls in auto mode")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.regression
    def test_parallel_tool_calls_auto(
        self,
        gpustack_client: GPUStackClient,
        tool_call_model,
    ):
        """Verify the model issues both requested calls on its own initiative.

        Auto mode leaves the number of calls to the model, which reliably
        produces both. Required mode is covered by a separate case because
        vLLM's required grammar truncates parallel calls (issue #60769).
        """
        calls = _parallel_weather_calls(
            gpustack_client, tool_call_model["name"], tool_choice="auto"
        )
        _assert_parallel_weather_calls(calls)

    @allure.title("Return independent parallel tool calls in required mode")
    @allure.severity(allure.severity_level.CRITICAL)
    @allure.issue(
        "https://github.com/vllm-project/vllm/issues/60769",
        "vLLM required-mode grammar truncates parallel calls",
    )
    @pytest.mark.regression
    @pytest.mark.xfail(
        strict=True,
        reason=(
            "vLLM's Hermes required grammar rejects the newline between "
            "parallel calls, so generation stops after the first call and "
            "only one of the two requested calls is returned "
            "(https://github.com/vllm-project/vllm/issues/60769)"
        ),
    )
    def test_parallel_tool_calls_required(
        self,
        gpustack_client: GPUStackClient,
        tool_call_model,
    ):
        """Verify that required mode returns every requested tool call.

        https://github.com/vllm-project/vllm/issues/60769
        vLLM's Hermes required grammar rejects the newline between parallel
        calls, so generation stops after the first call. Auto mode returns
        both. strict=True turns the fixed behavior into XPASS so removing
        this marker once the upstream fix lands is not missed.
        """
        calls = _parallel_weather_calls(
            gpustack_client, tool_call_model["name"], tool_choice="required"
        )
        _assert_parallel_weather_calls(calls)

    @allure.title("Preserve complex structured tool arguments")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.regression
    def test_complex_tool_arguments(
        self,
        gpustack_client: GPUStackClient,
        tool_call_model,
    ):
        expected = {
            "query": 'GPUStack "vLLM" 北京',
            "filters": {
                "tags": ["gpu", "推理"],
                "active": True,
                "limit": 3,
            },
            "note": None,
        }
        response = _chat_completion(
            gpustack_client,
            tool_call_model["name"],
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Call search_records using these exact argument values: "
                        + json.dumps(expected, ensure_ascii=False)
                    ),
                }
            ],
            tools=[SEARCH_RECORDS_TOOL],
            tool_choice={
                "type": "function",
                "function": {"name": "search_records"},
            },
        )
        _assert_single_tool_call(
            response,
            "search_records",
            expected,
            expected_finish_reason="stop",
        )

    @allure.title("Use a simulated tool result in the next conversation turn")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.regression
    def test_multi_turn_tool_result(
        self,
        gpustack_client: GPUStackClient,
        tool_call_model,
    ):
        messages = [
            {
                "role": "user",
                "content": "Call calculate with expression exactly '6 * 7'.",
            }
        ]
        first_response = _chat_completion(
            gpustack_client,
            tool_call_model["name"],
            messages=messages,
            tools=[CALCULATOR_TOOL],
            tool_choice={
                "type": "function",
                "function": {"name": "calculate"},
            },
        )
        _assert_single_tool_call(
            first_response,
            "calculate",
            {"expression": "6 * 7"},
            expected_finish_reason="stop",
        )
        assistant_message = first_response["choices"][0]["message"]
        call = assistant_message["tool_calls"][0]
        messages.extend(
            [
                assistant_message,
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": "calculate",
                    "content": "42",
                },
            ]
        )
        final_response = _chat_completion(
            gpustack_client,
            tool_call_model["name"],
            messages=messages,
            tools=[CALCULATOR_TOOL],
            tool_choice="none",
        )
        _assert_no_tool_call(final_response)
        assert "42" in final_response["choices"][0]["message"]["content"]

    @allure.title("Honor tool_choice none, named function and required")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.regression
    @pytest.mark.parametrize(
        "tool_choice",
        ["none", WEATHER_TOOL_CHOICE, "required"],
        ids=["none", "named_function", "required"],
    )
    def test_tool_choice(
        self,
        gpustack_client: GPUStackClient,
        tool_call_model,
        tool_choice,
    ):
        response = _chat_completion(
            gpustack_client,
            tool_call_model["name"],
            messages=[
                {
                    "role": "user",
                    "content": "Use the available tools to get the weather in Tokyo.",
                }
            ],
            tools=[WEATHER_TOOL, CALCULATOR_TOOL],
            tool_choice=tool_choice,
        )
        if tool_choice == "none":
            _assert_no_tool_call(response)
            return

        calls = response["choices"][0]["message"].get("tool_calls") or []
        expected_finish_reason = "tool_calls" if tool_choice == "required" else "stop"
        assert response["choices"][0].get("finish_reason") == expected_finish_reason
        assert calls
        for call in calls:
            arguments = _assert_tool_call(call, "get_current_weather")
            assert arguments.get("location")

    @allure.title("Isolate concurrent streaming and non-streaming tool calls")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.regression
    def test_concurrent_tool_calls(
        self,
        gpustack_client: GPUStackClient,
        tool_call_model,
    ):
        cities = [f"City-{index}" for index in range(10)]
        requests = [
            {
                "model": tool_call_model["name"],
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Call get_current_weather with location exactly '{city}' "
                            "and unit exactly 'celsius'."
                        ),
                    }
                ],
                "tools": [WEATHER_TOOL],
                "tool_choice": WEATHER_TOOL_CHOICE,
                "stream": index % 2 == 0,
                "max_tokens": 256,
                "temperature": 0,
            }
            for index, city in enumerate(cities)
        ]
        _attach_json(requests, "Concurrent tool call requests")

        def request_city(city: str, request: dict) -> tuple:
            if not request["stream"]:
                response = gpustack_client.chat_completion(**request)
                arguments = _assert_single_tool_call(
                    response,
                    "get_current_weather",
                    {"location": city, "unit": "celsius"},
                    expected_finish_reason="stop",
                )
                call = response["choices"][0]["message"]["tool_calls"][0]
                return city, call["id"], arguments

            chunks = list(gpustack_client.chat_completion_stream_chunks(**request))
            calls = _assemble_stream_tool_calls(chunks, expected_finish_reason="stop")
            assert len(calls) == 1
            arguments = _assert_tool_call(
                calls[0],
                "get_current_weather",
                {"location": city, "unit": "celsius"},
            )
            return city, calls[0]["id"], arguments

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [
                executor.submit(request_city, city, request)
                for city, request in zip(cities, requests)
            ]
            results = [future.result() for future in futures]

        _attach_json(results, "Concurrent tool call results")
        assert [result[0] for result in results] == cities
        assert len({result[1] for result in results}) == len(cities)
        assert all(
            result[2] == {"location": result[0], "unit": "celsius"}
            for result in results
        )
