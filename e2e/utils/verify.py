"""Allure-wrapped verification helpers shared across E2E tests."""

import json

import allure

from .client import GPUStackClient
from .models import ModelHelper


def verify_model_inference(
    model_helper: ModelHelper,
    model_name: str,
    prompt: str = "What is 2+2?",
) -> None:
    """Send a chat completion to a model and verify the response content.

    Args:
        model_helper: Model helper bound to an authenticated client
        model_name: Model name (or route name)
        prompt: Test prompt
    """
    with allure.step(f"Send a chat completion request to model {model_name}"):
        response = model_helper.verify_model_inference(
            model_name=model_name,
            prompt=prompt,
        )
        allure.attach(
            json.dumps(response, indent=2),
            name="Inference response",
            attachment_type=allure.attachment_type.JSON,
        )

        with allure.step("Verify the response content is not empty"):
            assert response["choices"][0]["message"]["content"], "Empty response"


def verify_model_embedding(model_helper: ModelHelper, model_name: str) -> None:
    """Send an embedding request to a model and verify the response.

    Args:
        model_helper: Model helper bound to an authenticated client
        model_name: Model name (or route name)
    """
    with allure.step(f"Send an embedding request to model {model_name}"):
        response = model_helper.verify_embedding(model_name=model_name)
        embedding = response["data"][0]["embedding"]
        allure.attach(
            json.dumps(
                {
                    "model": response.get("model"),
                    "dimensions": len(embedding),
                    "usage": response.get("usage"),
                },
                indent=2,
            ),
            name="Embedding response summary",
            attachment_type=allure.attachment_type.JSON,
        )

        with allure.step("Verify the embedding vector is not empty"):
            assert embedding, "Empty embedding vector"
            assert any(v != 0 for v in embedding), "All-zero embedding vector"


def verify_model_rerank(model_helper: ModelHelper, model_name: str) -> None:
    """Send a rerank request to a model and verify the ranked results.

    Args:
        model_helper: Model helper bound to an authenticated client
        model_name: Model name (or route name)
    """
    with allure.step(f"Send a rerank request to model {model_name}"):
        response = model_helper.verify_rerank(model_name=model_name)
        allure.attach(
            json.dumps(response, indent=2),
            name="Rerank response",
            attachment_type=allure.attachment_type.JSON,
        )

        with allure.step("Verify the results are ranked by relevance score"):
            scores = [result["relevance_score"] for result in response["results"]]
            assert scores == sorted(
                scores, reverse=True
            ), f"Results not ranked by relevance score: {scores}"


def verify_model_streaming(gpustack_client: GPUStackClient, model_name: str) -> None:
    """Stream a chat completion and verify the SSE chunk flow.

    Args:
        gpustack_client: Authenticated GPUStack client
        model_name: Model name (or route name)
    """
    with allure.step(f"Send a streaming chat completion request to model {model_name}"):
        content, chunks = gpustack_client.chat_completion_stream(
            model=model_name,
            messages=[{"role": "user", "content": "Count from 1 to 5"}],
            max_tokens=50,
        )
        allure.attach(
            json.dumps(chunks, indent=2),
            name="Streaming chunks",
            attachment_type=allure.attachment_type.JSON,
        )
        allure.attach(
            content,
            name="Assembled streaming output",
            attachment_type=allure.attachment_type.TEXT,
        )

        with allure.step("Verify the response was streamed across multiple chunks"):
            # A real stream delivers a multi-token answer across multiple
            # chunks; a single chunk would mean the response was buffered.
            content_chunks = [
                chunk
                for chunk in chunks
                if chunk.get("choices")
                and chunk["choices"][0].get("delta", {}).get("content")
            ]
            assert (
                len(content_chunks) > 1
            ), f"Expected multiple streamed chunks, got {len(content_chunks)}"

        with allure.step("Verify the finish reason"):
            choice_chunks = [chunk for chunk in chunks if chunk.get("choices")]
            finish_reason = choice_chunks[-1]["choices"][0]["finish_reason"]
            assert finish_reason in (
                "stop",
                "length",
            ), f"Unexpected finish_reason: {finish_reason}"

        with allure.step("Verify the assembled output is not empty"):
            assert content, "Empty assembled streaming output"
