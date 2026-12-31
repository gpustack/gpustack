"""Unit tests for the strict Dense contract judges.

The judges under test are pure functions over a response dict or a
StreamResult, so every negative scenario — a stream that ends without
[DONE], a stream without the usage-only chunk, a usage block whose parts
do not add up — is exercised against controlled input. This is what makes
the strictness trustworthy before it ever meets a real backend: a judge
that cannot fail on synthetic bad input cannot be trusted to fail on real
bad input either.
"""

import pytest

from e2e.utils.client import StreamResult
from e2e.utils.openai_verify import (
    assert_chat_contract,
    assert_chat_stream_role,
    assert_code_completion,
    assert_completion_contract,
    assert_completion_stream_contract,
    assert_models_listing_contract,
    assert_stream_contract,
    assert_usage_contract,
)

ANSWER = "ALPHA-42-DELTA"
COUNTING_NEXT = "7"


def _delta_chunk(content=None, finish_reason=None):
    delta = {} if content is None else {"content": content}
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _usage_chunk(prompt_tokens=9, completion_tokens=5, total_tokens=None):
    if total_tokens is None:
        total_tokens = prompt_tokens + completion_tokens
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }


def _stream_result(chunks, done_received=True):
    """Assemble a StreamResult the way chat_completion_stream_result does."""
    content = "".join(
        choice.get("delta", {}).get("content") or ""
        for chunk in chunks
        for choice in chunk.get("choices", [])
    )
    usage = next(
        (chunk["usage"] for chunk in reversed(chunks) if chunk.get("usage")), None
    )
    finish_reason = next(
        (
            choice.get("finish_reason")
            for chunk in reversed(chunks)
            for choice in chunk.get("choices", [])
            if choice.get("finish_reason")
        ),
        None,
    )
    return StreamResult(
        chunks=list(chunks),
        content=content,
        usage=usage,
        finish_reason=finish_reason,
        done_received=done_received,
    )


def _healthy_stream():
    return [
        _delta_chunk("The access code is "),
        _delta_chunk(ANSWER),
        _delta_chunk(finish_reason="stop"),
        _usage_chunk(),
    ]


class TestAssertUsageContract:
    @pytest.mark.parametrize(
        "usage",
        [
            {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14},
            {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        ],
        ids=["typical", "minimal"],
    )
    def test_accepts_complete_usage(self, usage):
        assert_usage_contract(usage)

    @pytest.mark.parametrize(
        "usage",
        [
            None,
            {"prompt_tokens": 0, "completion_tokens": 5, "total_tokens": 5},
            {"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9},
            {
                "prompt_tokens": 9,
                "completion_tokens": 5,
                "total_tokens": 9,
            },
            {"prompt_tokens": 9, "completion_tokens": 5},
            {"prompt_tokens": "9", "completion_tokens": 5, "total_tokens": 14},
        ],
        ids=[
            "not-an-object",
            "zero-prompt-tokens",
            "zero-completion-tokens",
            "total-not-additive",
            "missing-total",
            "string-tokens",
        ],
    )
    def test_rejects_incomplete_or_inconsistent_usage(self, usage):
        with pytest.raises(AssertionError):
            assert_usage_contract(usage)


class TestAssertStreamContract:
    def test_accepts_a_compliant_stream(self):
        assert_stream_contract(_stream_result(_healthy_stream()), ANSWER)

    @pytest.mark.parametrize(
        "result, expected_answer",
        [
            (_stream_result(_healthy_stream(), done_received=False), ANSWER),
            (_stream_result(_healthy_stream()[:3]), ANSWER),
            (
                _stream_result(
                    _healthy_stream()[:2]
                    + [
                        _usage_chunk(total_tokens=13),
                        _delta_chunk(finish_reason="stop"),
                    ]
                ),
                ANSWER,
            ),
            (_stream_result([_delta_chunk(ANSWER), _usage_chunk()]), ANSWER),
            (_stream_result(_healthy_stream()), "BRAVO-99-NOT-THERE"),
        ],
        ids=[
            "stream-ended-without-done",
            "no-usage-only-chunk",
            "usage-total-not-additive",
            "single-content-chunk",
            "fixed-answer-missing",
        ],
    )
    def test_rejects_protocol_violations(self, result, expected_answer):
        with pytest.raises(AssertionError):
            assert_stream_contract(result, expected_answer)

    def test_rejects_unexpected_finish_reason(self):
        chunks = [
            _delta_chunk("The access code is "),
            _delta_chunk(ANSWER),
            _delta_chunk(finish_reason="content_filter"),
            _usage_chunk(),
        ]
        with pytest.raises(AssertionError, match="finish_reason"):
            assert_stream_contract(_stream_result(chunks), ANSWER)


class TestAssertChatContract:
    def _response(self):
        return {
            "model": "dense-test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"code {ANSWER}"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14},
        }

    def test_accepts_a_compliant_response(self):
        assert_chat_contract(self._response(), "dense-test", ANSWER)

    @pytest.mark.parametrize(
        "mutate, match",
        [
            (lambda r: r.update(model="other-model"), "names model"),
            (
                lambda r: r["choices"][0]["message"].update(content=""),
                "Empty message content",
            ),
            (lambda r: r.pop("usage"), "usage"),
            (
                lambda r: r["choices"][0].update(finish_reason=None),
                "finish_reason",
            ),
        ],
        ids=[
            "wrong-model-name",
            "empty-content",
            "missing-usage",
            "missing-finish-reason",
        ],
    )
    def test_rejects_contract_violations(self, mutate, match):
        response = self._response()
        mutate(response)
        with pytest.raises(AssertionError, match=match):
            assert_chat_contract(response, "dense-test", ANSWER)


class TestAssertModelsListingContract:
    def _listing(self, ids):
        return {"object": "list", "data": [{"id": i, "object": "model"} for i in ids]}

    def test_accepts_a_listing_with_the_model_exactly_once(self):
        assert_models_listing_contract(self._listing(["a", "dense-test"]), "dense-test")

    @pytest.mark.parametrize(
        "ids, model, match",
        [
            (["a", "b"], "dense-test", "exactly once"),
            (["dense-test", "dense-test"], "dense-test", "exactly once"),
        ],
        ids=["model-missing", "model-duplicated"],
    )
    def test_rejects_bad_listings(self, ids, model, match):
        with pytest.raises(AssertionError, match=match):
            assert_models_listing_contract(self._listing(ids), model)

    def test_rejects_non_list_payload(self):
        with pytest.raises(AssertionError, match="data"):
            assert_models_listing_contract({"object": "list", "data": {}}, "dense-test")

    def test_rejects_wrong_object_type(self):
        with pytest.raises(AssertionError, match="object"):
            assert_models_listing_contract(
                {"object": "model", "data": []}, "dense-test"
            )


def _text_chunk(text=None, finish_reason=None):
    return {
        "id": "cmpl-test",
        "object": "text_completion",
        "choices": [{"index": 0, "text": text or "", "finish_reason": finish_reason}],
    }


def _completion_stream_result(chunks, done_received=True):
    """Assemble a StreamResult the way completion_stream_result does."""
    content = "".join(
        choice.get("text") or ""
        for chunk in chunks
        for choice in chunk.get("choices", [])
    )
    usage = next(
        (chunk["usage"] for chunk in reversed(chunks) if chunk.get("usage")), None
    )
    finish_reason = next(
        (
            choice.get("finish_reason")
            for chunk in reversed(chunks)
            for choice in chunk.get("choices", [])
            if choice.get("finish_reason")
        ),
        None,
    )
    return StreamResult(
        chunks=list(chunks),
        content=content,
        usage=usage,
        finish_reason=finish_reason,
        done_received=done_received,
    )


def _healthy_completion_stream():
    return [
        _text_chunk("Count upward: 1, 2, 3, 4, 5, 6, "),
        _text_chunk(COUNTING_NEXT),
        _text_chunk(finish_reason="stop"),
        _usage_chunk(),
    ]


class TestAssertChatStreamRole:
    def _chunks(self, first_delta):
        return [
            {"choices": [{"index": 0, "delta": first_delta, "finish_reason": None}]},
            _delta_chunk("content"),
        ]

    def test_accepts_assistant_role_on_the_first_chunk(self):
        assert_chat_stream_role(
            _stream_result(self._chunks({"role": "assistant", "content": ""}))
        )

    def test_rejects_missing_role(self):
        with pytest.raises(AssertionError, match="assistant"):
            assert_chat_stream_role(_stream_result(self._chunks({})))

    def test_rejects_roleless_stream(self):
        with pytest.raises(AssertionError, match="choice-bearing"):
            assert_chat_stream_role(_stream_result([_usage_chunk()]))


class TestAssertCompletionContract:
    def _response(self):
        return {
            "model": "dense-test",
            "choices": [
                {
                    "index": 0,
                    "text": f"... 5, 6, {COUNTING_NEXT}, 8",
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14},
        }

    def test_accepts_a_compliant_response(self):
        assert_completion_contract(self._response(), "dense-test", COUNTING_NEXT)

    @pytest.mark.parametrize(
        "mutate, match",
        [
            (lambda r: r.update(model="other-model"), "names model"),
            (lambda r: r["choices"][0].update(text=""), "Empty completion text"),
            (lambda r: r.pop("usage"), "usage"),
            (
                lambda r: r["choices"][0].update(text="no numbers here"),
                "Expected",
            ),
        ],
        ids=[
            "wrong-model-name",
            "empty-text",
            "missing-usage",
            "expected-continuation-missing",
        ],
    )
    def test_rejects_contract_violations(self, mutate, match):
        response = self._response()
        mutate(response)
        with pytest.raises(AssertionError, match=match):
            assert_completion_contract(response, "dense-test", COUNTING_NEXT)


class TestAssertCompletionStreamContract:
    def test_accepts_a_compliant_stream(self):
        assert_completion_stream_contract(
            _completion_stream_result(_healthy_completion_stream()), COUNTING_NEXT
        )

    @pytest.mark.parametrize(
        "result, expected_text",
        [
            (
                _completion_stream_result(_healthy_completion_stream(), False),
                COUNTING_NEXT,
            ),
            (
                _completion_stream_result(_healthy_completion_stream()[:3]),
                COUNTING_NEXT,
            ),
            (
                _completion_stream_result(
                    [_text_chunk(f"...6, {COUNTING_NEXT}"), _usage_chunk()]
                ),
                COUNTING_NEXT,
            ),
            (_completion_stream_result(_healthy_completion_stream()), "42"),
        ],
        ids=[
            "stream-ended-without-done",
            "no-usage-only-chunk",
            "single-text-chunk",
            "expected-continuation-missing",
        ],
    )
    def test_rejects_protocol_violations(self, result, expected_text):
        with pytest.raises(AssertionError):
            assert_completion_stream_contract(result, expected_text)


class TestAssertCodeCompletion:
    FENCED_ANSWER = (
        "<think>Let me write it.</think>\nHere you go:\n"
        "```python\ndef add_two(a):\n    return a + 2\n```\n"
    )
    BARE_ANSWER = "def add_two(a):\n    return a + 2"

    def test_accepts_fenced_code_after_thinking(self):
        assert_code_completion(self.FENCED_ANSWER, "add_two")

    def test_accepts_a_bare_definition(self):
        assert_code_completion(self.BARE_ANSWER, "add_two")

    def test_rejects_broken_syntax(self):
        broken = "```python\ndef add_two(a):\n    return a +\n```"
        with pytest.raises(AssertionError, match="does not parse"):
            assert_code_completion(broken, "add_two")

    def test_rejects_a_different_function(self):
        other = "```python\ndef something_else(a):\n    return a\n```"
        with pytest.raises(AssertionError, match="defines no function"):
            assert_code_completion(other, "add_two")


class TestCodeCompletionBehaviorAndSandbox:
    SKELETON_ECHO = 'def add_two(a):\n    """Return a plus two."""\n'

    @pytest.mark.parametrize(
        "code",
        [
            SKELETON_ECHO,
            "def add_two(a):\n    pass\n",
            "def add_two(a):\n    ...\n",
        ],
    )
    def test_rejects_prompt_skeleton_and_stub_bodies(self, code):
        with pytest.raises(AssertionError, match="empty or stub body"):
            assert_code_completion(code, "add_two")

    def test_rejects_wrong_function_body_with_cases(self):
        cases = [((3,), 5), ((-1,), 1)]
        assert_code_completion(
            "def add_two(a):\n    return a + 2\n", "add_two", cases=cases
        )
        with pytest.raises(AssertionError, match="failed cases"):
            assert_code_completion(
                "def add_two(a):\n    return a + 1\n", "add_two", cases=cases
            )
        with pytest.raises(AssertionError, match="failed cases"):
            assert_code_completion(
                "def add_two(a):\n    return None\n",
                "add_two",
                cases=cases,
            )

    def test_strips_decorators_defaults_and_annotations_before_exec(self):
        code = (
            "def bad_default():\n    raise RuntimeError('default evaluated')\n"
            "@undefined_decorator\n"
            "def add_two(a: undefined_annotation = bad_default()):\n"
            "    return a + 2\n"
        )
        assert_code_completion(code, "add_two", cases=[((3,), 5)], timeout=5.0)

    def test_infinite_loop_is_killed_by_timeout(self):
        with pytest.raises(AssertionError, match="timed out"):
            assert_code_completion(
                "def add_two(a):\n    while True:\n        pass\n",
                "add_two",
                cases=[((3,), 5)],
                timeout=1.5,
            )

    def test_sandbox_passes_minimal_env_without_parent_secrets(self, monkeypatch):
        monkeypatch.setenv("E2E_SECRET_SENTINEL_TOKEN", "super-secret-token")
        code = (
            "def add_two(a):\n"
            "    import os\n"
            "    leaked = os.environ.get('E2E_SECRET_SENTINEL_TOKEN')\n"
            "    return -1 if leaked is not None else a + 2\n"
        )
        assert_code_completion(code, "add_two", cases=[((3,), 5)])

    @pytest.mark.parametrize(
        "body",
        [
            "    raise SystemExit\n",
            "    import sys\n    sys.exit(0)\n",
        ],
    )
    def test_early_system_exit_cannot_skip_cases_and_pass(self, body):
        with pytest.raises(AssertionError, match="failed cases"):
            assert_code_completion(
                "def add_two(a):\n" + body,
                "add_two",
                cases=[((3,), 5), ((-1,), 1)],
            )
