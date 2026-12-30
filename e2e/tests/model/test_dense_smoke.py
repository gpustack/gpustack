"""P0 tracer case of the Dense core matrix, one arm per backend.

TestVLLMDenseSmoke / TestSGLangDenseSmoke register as independent release
matrix nodeids on purpose: the matrix selects by base nodeid and declares
each case under exactly one engine, so a single parametrized case could
not represent both. Each class requests only its own session fixture, so a
run selected with one engine's marker (``-m "dense and vllm"``) never
deploys the other engine's model.

The tracer proves the whole strict chain with one request per surface:
the /v1/models listing contract, a fixed-answer non-streaming chat with a
complete usage block, and a streaming chat verified down to the final
usage-only chunk and the [DONE] sentinel. The follow-up Dense suites
(OpenAI API contract, inference correctness, load) build on the
StreamResult contract frozen in e2e.utils.client.
"""

import logging

import allure
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.openai_verify import (
    verify_chat_answer,
    verify_chat_answer_stream,
    verify_models_listing,
)

logger = logging.getLogger(__name__)

# The fixed task is a marker echo: repeating a verbatim code stays inside
# a 0.6B model's capability at temperature 0, so a failure points at the
# serving stack rather than the model.
TRACER_PROMPT = (
    "The access code for this test is ALPHA-42-DELTA. "
    "Reply with the access code and nothing else."
)
TRACER_ANSWER = "ALPHA-42-DELTA"

# Qwen3 emits its reasoning before the answer, so leave headroom for the
# thinking section on top of the echo itself.
TRACER_MAX_TOKENS = 512


def _run_dense_tracer(gpustack_client: GPUStackClient, model: dict) -> None:
    """Drive the strict P0 chain against one deployed dense model."""
    name = model["name"]

    with allure.step("The deployment is listed by /v1/models exactly once"):
        verify_models_listing(gpustack_client, name)

    with allure.step("A fixed-answer chat completion carries complete usage"):
        verify_chat_answer(
            gpustack_client,
            name,
            TRACER_PROMPT,
            TRACER_ANSWER,
            max_tokens=TRACER_MAX_TOKENS,
        )

    with allure.step("The same answer streams with usage and the [DONE] sentinel"):
        verify_chat_answer_stream(
            gpustack_client,
            name,
            TRACER_PROMPT,
            TRACER_ANSWER,
            max_tokens=TRACER_MAX_TOKENS,
        )


@allure.feature("Model Deployment")
@allure.story("Dense core matrix")
@pytest.mark.model
@pytest.mark.dense
@pytest.mark.openai_api
@pytest.mark.inference_correctness
@pytest.mark.vllm
@pytest.mark.runner
@pytest.mark.smoke
@pytest.mark.runner_release
class TestVLLMDenseSmoke:
    """vLLM arm of the Dense core matrix P0 tracer."""

    @allure.title("vLLM dense P0 tracer: listing, chat, usage, stream, [DONE]")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_dense_p0_tracer(
        self,
        gpustack_client: GPUStackClient,
        dense_vllm_model,
    ):
        _run_dense_tracer(gpustack_client, dense_vllm_model)


@allure.feature("Model Deployment")
@allure.story("Dense core matrix")
@pytest.mark.model
@pytest.mark.dense
@pytest.mark.openai_api
@pytest.mark.inference_correctness
@pytest.mark.sglang
@pytest.mark.runner
@pytest.mark.smoke
@pytest.mark.runner_release
class TestSGLangDenseSmoke:
    """SGLang arm of the Dense core matrix P0 tracer."""

    @allure.title("SGLang dense P0 tracer: listing, chat, usage, stream, [DONE]")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_dense_p0_tracer(
        self,
        gpustack_client: GPUStackClient,
        dense_sglang_model,
    ):
        _run_dense_tracer(gpustack_client, dense_sglang_model)
