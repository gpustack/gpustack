"""OpenAI API contract suite of the Dense core matrix (A1-A5), per backend.

Five contract surfaces, each a hard verdict with no non-empty-only
checks: chat non-streaming and streaming, text completions
non-streaming and streaming, and the /v1/models listing. The chat
stream case additionally proves the first streamed chunk announces the
assistant role. The completions cases pin the /v1/completions endpoint
to the same strictness as chat: multiple text chunks, the usage-only
chunk, additive usage and the [DONE] sentinel.

The two backend classes are separate release matrix nodeids on purpose
(the matrix declares each case under exactly one engine) and each
requests only its own session fixture, so selecting one engine's marker
never deploys the other engine's model.

The chat fixed task reuses the tracer's marker echo; the completions
task is a counting continuation, which is native next-token behavior
for any model and therefore stays inside a 0.6B capability envelope at
temperature 0.
"""

import logging

import allure
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.openai_verify import (
    assert_chat_stream_role,
    verify_chat_answer,
    verify_chat_answer_stream,
    verify_completion_answer,
    verify_completion_answer_stream,
    verify_models_listing,
)

logger = logging.getLogger(__name__)

CHAT_PROMPT = (
    "The access code for this test is ALPHA-42-DELTA. "
    "Reply with the access code and nothing else."
)
CHAT_ANSWER = "ALPHA-42-DELTA"
CHAT_MAX_TOKENS = 512  # Qwen3 thinking output precedes the answer.

COMPLETION_PROMPT = "Count upward, one number per line: 1, 2, 3, 4, 5, 6,"
COMPLETION_NEXT = "7"
COMPLETION_MAX_TOKENS = 64


def _verify_chat_nonstream(gpustack_client: GPUStackClient, model: str) -> None:
    verify_chat_answer(
        gpustack_client, model, CHAT_PROMPT, CHAT_ANSWER, max_tokens=CHAT_MAX_TOKENS
    )


def _verify_chat_stream(gpustack_client: GPUStackClient, model: str) -> None:
    result = verify_chat_answer_stream(
        gpustack_client, model, CHAT_PROMPT, CHAT_ANSWER, max_tokens=CHAT_MAX_TOKENS
    )
    with allure.step("The first streamed chunk announces the assistant role"):
        assert_chat_stream_role(result)


def _verify_completions_nonstream(gpustack_client: GPUStackClient, model: str) -> None:
    verify_completion_answer(
        gpustack_client,
        model,
        COMPLETION_PROMPT,
        COMPLETION_NEXT,
        max_tokens=COMPLETION_MAX_TOKENS,
    )


def _verify_completions_stream(gpustack_client: GPUStackClient, model: str) -> None:
    verify_completion_answer_stream(
        gpustack_client,
        model,
        COMPLETION_PROMPT,
        COMPLETION_NEXT,
        max_tokens=COMPLETION_MAX_TOKENS,
    )


@allure.feature("Model Deployment")
@allure.story("Dense core matrix")
@pytest.mark.model
@pytest.mark.dense
@pytest.mark.openai_api
@pytest.mark.vllm
@pytest.mark.runner
@pytest.mark.runner_release
class TestVLLMDenseOpenAIAPI:
    """vLLM arm of the Dense OpenAI API contract suite."""

    @allure.title("vLLM dense OpenAI API: chat non-streaming contract")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_chat_nonstream_contract(
        self, gpustack_client: GPUStackClient, dense_vllm_model
    ):
        _verify_chat_nonstream(gpustack_client, dense_vllm_model["name"])

    @allure.title("vLLM dense OpenAI API: chat streaming contract")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_chat_stream_contract(
        self, gpustack_client: GPUStackClient, dense_vllm_model
    ):
        _verify_chat_stream(gpustack_client, dense_vllm_model["name"])

    @allure.title("vLLM dense OpenAI API: completions non-streaming contract")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_completions_nonstream_contract(
        self, gpustack_client: GPUStackClient, dense_vllm_model
    ):
        _verify_completions_nonstream(gpustack_client, dense_vllm_model["name"])

    @allure.title("vLLM dense OpenAI API: completions streaming contract")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_completions_stream_contract(
        self, gpustack_client: GPUStackClient, dense_vllm_model
    ):
        _verify_completions_stream(gpustack_client, dense_vllm_model["name"])

    @allure.title("vLLM dense OpenAI API: /v1/models listing contract")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_models_listing_contract(
        self, gpustack_client: GPUStackClient, dense_vllm_model
    ):
        verify_models_listing(gpustack_client, dense_vllm_model["name"])


@allure.feature("Model Deployment")
@allure.story("Dense core matrix")
@pytest.mark.model
@pytest.mark.dense
@pytest.mark.openai_api
@pytest.mark.sglang
@pytest.mark.runner
@pytest.mark.runner_release
class TestSGLangDenseOpenAIAPI:
    """SGLang arm of the Dense OpenAI API contract suite."""

    @allure.title("SGLang dense OpenAI API: chat non-streaming contract")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_chat_nonstream_contract(
        self, gpustack_client: GPUStackClient, dense_sglang_model
    ):
        _verify_chat_nonstream(gpustack_client, dense_sglang_model["name"])

    @allure.title("SGLang dense OpenAI API: chat streaming contract")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_chat_stream_contract(
        self, gpustack_client: GPUStackClient, dense_sglang_model
    ):
        _verify_chat_stream(gpustack_client, dense_sglang_model["name"])

    @allure.title("SGLang dense OpenAI API: completions non-streaming contract")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_completions_nonstream_contract(
        self, gpustack_client: GPUStackClient, dense_sglang_model
    ):
        _verify_completions_nonstream(gpustack_client, dense_sglang_model["name"])

    @allure.title("SGLang dense OpenAI API: completions streaming contract")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_completions_stream_contract(
        self, gpustack_client: GPUStackClient, dense_sglang_model
    ):
        _verify_completions_stream(gpustack_client, dense_sglang_model["name"])

    @allure.title("SGLang dense OpenAI API: /v1/models listing contract")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_models_listing_contract(
        self, gpustack_client: GPUStackClient, dense_sglang_model
    ):
        verify_models_listing(gpustack_client, dense_sglang_model["name"])
