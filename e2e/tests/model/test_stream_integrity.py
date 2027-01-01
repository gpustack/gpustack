"""Gateway streaming integrity on long-lived SSE responses (gpustack#7119).

A stream that the gateway keeps open long enough to cross its idle and
keepalive handling must still deliver every generated token: the regression
this guards dropped the content between keepalives and left only the tail
of the response. The check pairs the assembled content length against the
engine-reported usage, so a gateway that silently drops chunks fails even
though the stream itself finishes cleanly.
"""

import logging

import allure
import pytest

from e2e.utils.client import GPUStackClient

logger = logging.getLogger(__name__)

# Long enough that generation outlasts the gateway's inter-chunk idle
# handling many times over, on any GPU this suite runs on.
LONG_STREAM_MAX_TOKENS = 2048
MIN_COMPLETION_TOKENS = 512

# A long prompt keeps the head of the response behind a slow prefill, which
# exercises the first-byte path separately from the streaming body; the
# counting instruction keeps the model generating up to the token ceiling
# instead of concluding early.
LONG_PROMPT = (
    "Consider this passage: "
    + "The quick brown fox jumps over the lazy dog. " * 220
    + "Now ignore the passage and count from 1 to 2000, one number per "
    "line. Output numbers only: no commentary, no summary, and do not "
    "stop before you have to."
)


@allure.feature("Model")
@allure.story("Stream Integrity")
@pytest.mark.model
@pytest.mark.vllm
@pytest.mark.runner
@pytest.mark.regression
@pytest.mark.slow
class TestStreamIntegrity:
    """Long gateway streams arrive complete and self-consistent."""

    @pytest.mark.parametrize(
        "prompt_label,prompt",
        [
            ("short-prompt", "Tell me a very long, detailed story."),
            ("long-prompt", LONG_PROMPT),
        ],
    )
    @allure.title("Long gateway stream delivers all generated content")
    def test_long_stream_content_matches_usage(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
        prompt_label: str,
        prompt: str,
    ):
        """Content length must be consistent with the engine's own usage."""
        result = gpustack_client.chat_completion_stream_result(
            model=live_shared_vllm_model["name"],
            messages=[{"role": "user", "content": prompt}],
            max_tokens=LONG_STREAM_MAX_TOKENS,
            stream_options={"include_usage": True},
        )

        assert result.done_received, "Stream never sent the [DONE] sentinel"
        assert result.finish_reason in (
            "stop",
            "length",
        ), f"Stream ended abnormally: {result.finish_reason}"
        usage = result.usage or {}
        completion_tokens = usage.get("completion_tokens") or 0
        assert completion_tokens >= MIN_COMPLETION_TOKENS, (
            f"Engine only generated {completion_tokens} tokens; the stream "
            "is not long enough to exercise gateway keepalive handling"
        )

        # Any real text emits at least one character per token (English is
        # typically ~4); a gateway that drops inter-keepalive chunks leaves
        # a fragment far below this floor while usage stays full.
        content = result.content or ""
        assert len(content) >= max(200, completion_tokens // 2), (
            f"Stream delivered {len(content)} characters for "
            f"{completion_tokens} completion tokens; content was dropped "
            "between gateway keepalives"
        )
