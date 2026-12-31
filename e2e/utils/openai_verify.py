"""Strict OpenAI-compatible API contract checks for the Dense core matrix.

The ``assert_*`` functions are pure judges over a response dict or a
StreamResult: they take no client and perform no I/O, so their verdicts
can be exercised against controlled SSE inputs (the negative scenarios in
e2e/utils/tests/test_openai_verify.py) without a server. The
``verify_*`` wrappers add the request, the Allure steps and the
attachments around them.

Unlike e2e.utils.verify, nothing here accepts a merely non-empty answer:
every check is a hard verdict on a protocol obligation or a fixed fact.
"""

import ast
import copy
import json
import re
import subprocess
import sys
from typing import List, Optional, Tuple

import allure

from .attach import attach_json
from .client import GPUStackClient, StreamResult

VALID_FINISH_REASONS = ("stop", "length")


def assert_usage_contract(usage) -> None:
    """A complete usage block: positive parts that add up to the total."""
    assert isinstance(usage, dict), f"usage is not an object: {usage!r}"
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")
    assert (
        isinstance(prompt_tokens, int) and prompt_tokens > 0
    ), f"prompt_tokens must be a positive integer, got {prompt_tokens!r}"
    assert (
        isinstance(completion_tokens, int) and completion_tokens > 0
    ), f"completion_tokens must be a positive integer, got {completion_tokens!r}"
    assert (
        isinstance(total_tokens, int) and total_tokens > 0
    ), f"total_tokens must be a positive integer, got {total_tokens!r}"
    assert total_tokens == prompt_tokens + completion_tokens, (
        f"total_tokens {total_tokens} != prompt_tokens {prompt_tokens} + "
        f"completion_tokens {completion_tokens}"
    )


def assert_chat_contract(response: dict, model: str, expected_content: str) -> None:
    """The strict Dense verdict on one non-streaming chat completion."""
    assert (
        response.get("model") == model
    ), f"Response names model {response.get('model')!r} instead of {model!r}"
    choices = response.get("choices")
    assert (
        isinstance(choices, list) and choices
    ), f"choices must be a non-empty list, got {choices!r}"
    choice = choices[0]
    message = choice.get("message")
    assert isinstance(message, dict), f"message is not an object: {message!r}"
    content = message.get("content")
    assert isinstance(content, str) and content, "Empty message content"
    assert (
        choice.get("finish_reason") in VALID_FINISH_REASONS
    ), f"Unexpected finish_reason: {choice.get('finish_reason')!r}"
    assert expected_content in content, (
        f"Expected fixed answer {expected_content!r} in response content: "
        f"{content!r}"
    )
    assert_usage_contract(response.get("usage"))


def assert_stream_contract(result: StreamResult, expected_content: str) -> None:
    """The strict Dense verdict on one streaming chat completion.

    Every clause is a separate protocol obligation: the content actually
    streamed across multiple chunks, a usage-only chunk arrived at the end
    of the stream, the usage block is complete and additive, the finish
    reason is a real one, the assembled content carries the fixed answer,
    and the ``[DONE]`` sentinel was read from the wire — never inferred
    from the connection merely closing.
    """
    content_chunks = [
        chunk
        for chunk in result.chunks
        if chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("content")
    ]
    assert len(content_chunks) > 1, (
        f"Expected the answer to stream across multiple chunks, got "
        f"{len(content_chunks)}"
    )

    usage_only_chunks = [
        chunk
        for chunk in result.chunks
        if chunk.get("usage") and not chunk.get("choices")
    ]
    assert usage_only_chunks, "No final usage-only chunk (empty choices) in the stream"

    assert result.usage is not None, "Stream carried no usage block"
    assert_usage_contract(result.usage)

    assert (
        result.finish_reason in VALID_FINISH_REASONS
    ), f"Unexpected finish_reason: {result.finish_reason!r}"

    assert result.done_received, (
        "Stream ended without the [DONE] sentinel; a normal completion must "
        "deliver data: [DONE] before closing"
    )

    assert expected_content in result.content, (
        f"Expected fixed answer {expected_content!r} in assembled stream "
        f"content: {result.content!r}"
    )


def assert_models_listing_contract(listing: dict, model: str) -> None:
    """/v1/models answers a list in which the deployed model appears once."""
    assert (
        listing.get("object") == "list"
    ), f"/v1/models object must be 'list', got {listing.get('object')!r}"
    data = listing.get("data")
    assert isinstance(data, list), f"/v1/models data must be a list, got {data!r}"
    occurrences = [item.get("id") for item in data].count(model)
    assert occurrences == 1, (
        f"Model {model!r} must appear exactly once in /v1/models, "
        f"found {occurrences}"
    )


def verify_models_listing(gpustack_client: GPUStackClient, model_name: str) -> None:
    """List OpenAI models and verify the listing contract."""
    with allure.step(f"List OpenAI models and verify the contract for {model_name}"):
        listing = gpustack_client.openai_list_models()
        attach_json(listing, "OpenAI model listing")
        assert_models_listing_contract(listing, model_name)


def verify_chat_answer(
    gpustack_client: GPUStackClient,
    model_name: str,
    prompt: str,
    expected_content: str,
    max_tokens: int = 512,
) -> dict:
    """Non-streaming chat completion with a hard verdict on the fixed answer.

    Returns:
        The full response dict, for callers that assert further.
    """
    with allure.step(f"Ask {model_name} a fixed-fact question (non-streaming)"):
        response = gpustack_client.chat_completion(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0,
        )
        attach_json(response, "Chat completion response")
        assert_chat_contract(response, model_name, expected_content)
        return response


def verify_chat_answer_stream(
    gpustack_client: GPUStackClient,
    model_name: str,
    prompt: str,
    expected_content: str,
    max_tokens: int = 512,
) -> StreamResult:
    """Streaming chat completion with the full strict stream verdict.

    The request always carries ``stream_options.include_usage`` so the
    final usage-only chunk is part of the protocol under test.

    Returns:
        The StreamResult the verdicts were checked against.
    """
    with allure.step(f"Ask {model_name} the same question over SSE"):
        result = gpustack_client.chat_completion_stream_result(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0,
            stream_options={"include_usage": True},
        )
        attach_json(
            {
                "chunk_count": len(result.chunks),
                "content": result.content,
                "usage": result.usage,
                "finish_reason": result.finish_reason,
                "done_received": result.done_received,
            },
            "Strict stream result",
        )
        assert_stream_contract(result, expected_content)
        return result


def assert_chat_stream_role(result: StreamResult) -> None:
    """The first choice-bearing chat chunk announces the assistant role."""
    first = next((chunk for chunk in result.chunks if chunk.get("choices")), None)
    assert first is not None, "Stream carried no choice-bearing chunk"
    role = first["choices"][0].get("delta", {}).get("role")
    assert (
        role == "assistant"
    ), f"First streamed chunk must carry delta.role 'assistant', got {role!r}"


def assert_completion_contract(response: dict, model: str, expected_text: str) -> None:
    """The strict Dense verdict on one non-streaming text completion."""
    assert (
        response.get("model") == model
    ), f"Response names model {response.get('model')!r} instead of {model!r}"
    choices = response.get("choices")
    assert (
        isinstance(choices, list) and choices
    ), f"choices must be a non-empty list, got {choices!r}"
    choice = choices[0]
    text = choice.get("text")
    assert isinstance(text, str) and text, "Empty completion text"
    assert (
        choice.get("finish_reason") in VALID_FINISH_REASONS
    ), f"Unexpected finish_reason: {choice.get('finish_reason')!r}"
    assert (
        expected_text in text
    ), f"Expected {expected_text!r} in completion text: {text!r}"
    assert_usage_contract(response.get("usage"))


def assert_completion_stream_contract(result: StreamResult, expected_text: str) -> None:
    """The strict Dense verdict on one streaming text completion.

    Mirrors assert_stream_contract on the completions flavor: the text
    streamed across multiple chunks, a usage-only chunk arrived, the
    usage adds up, the finish reason is real, [DONE] was read from the
    wire, and the assembled text carries the expected continuation.
    """
    text_chunks = [
        chunk
        for chunk in result.chunks
        if chunk.get("choices") and chunk["choices"][0].get("text")
    ]
    assert len(text_chunks) > 1, (
        f"Expected the completion to stream across multiple chunks, got "
        f"{len(text_chunks)}"
    )

    usage_only_chunks = [
        chunk
        for chunk in result.chunks
        if chunk.get("usage") and not chunk.get("choices")
    ]
    assert usage_only_chunks, "No final usage-only chunk (empty choices) in the stream"

    assert result.usage is not None, "Stream carried no usage block"
    assert_usage_contract(result.usage)

    assert (
        result.finish_reason in VALID_FINISH_REASONS
    ), f"Unexpected finish_reason: {result.finish_reason!r}"

    assert result.done_received, (
        "Stream ended without the [DONE] sentinel; a normal completion must "
        "deliver data: [DONE] before closing"
    )

    assert expected_text in result.content, (
        f"Expected {expected_text!r} in assembled completion text: "
        f"{result.content!r}"
    )


_FENCED_CODE_RE = re.compile(r"```(?:\w+)?\s*\n(.*?)```", re.DOTALL)


def extract_completion_code(content: str, function_name: str) -> str:
    """Pull the candidate code out of a chat answer.

    A thinking model answers with prose plus one or more fenced blocks,
    and the final block is the answer, so prefer the last fence; fall
    back to the tail starting at the last occurrence of the function
    signature for answers that skip the fences.
    """
    fenced = _FENCED_CODE_RE.findall(content)
    if fenced:
        return fenced[-1]
    position = content.rfind(f"def {function_name}")
    if position != -1:
        return content[position:]
    return content


_SANDBOX_DONE_MARKER = "__E2E_CASES_DONE__"

_SANDBOX_RUNNER = (
    "import json, sys\n"
    "payload = json.loads(sys.stdin.read())\n"
    "namespace = {}\n"
    "exec(compile(payload['code'], '<generated>', 'exec'), namespace)\n"
    "fn = namespace[payload['function_name']]\n"
    "for args, expected in payload['cases']:\n"
    "    got = fn(*args)\n"
    "    if got != expected:\n"
    "        print(f'{args} -> {got!r}, expected {expected!r}', file=sys.stderr)\n"
    "        sys.exit(1)\n"
    f"print({_SANDBOX_DONE_MARKER!r})\n"
)

# python -I ignores PYTHON* variables and user site-packages, but does not
# clear the environment: pass a minimal env so generated code cannot read
# runner credentials or tokens from os.environ.
_SANDBOX_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}


def _extract_target_module(code: str, function_name: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise AssertionError(
            f"Extracted code does not parse ({exc}): {code!r}"
        ) from exc
    target = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == function_name
        ),
        None,
    )
    assert target is not None, f"Answer defines no function {function_name!r}: {code!r}"

    body = target.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    assert body and not all(
        isinstance(node, ast.Pass)
        or (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and node.value.value is Ellipsis
        )
        for node in body
    ), f"Function {function_name!r} has only an empty or stub body: {code!r}"

    clean = copy.deepcopy(target)
    clean.decorator_list = []
    clean.returns = None
    for arg in list(clean.args.args) + list(clean.args.kwonlyargs):
        arg.annotation = None
    if clean.args.vararg is not None:
        clean.args.vararg.annotation = None
    if clean.args.kwarg is not None:
        clean.args.kwarg.annotation = None
    clean.args.defaults = [
        d if isinstance(d, ast.Constant) else ast.Constant(value=None)
        for d in clean.args.defaults
    ]
    clean.args.kw_defaults = [
        d if (d is None or isinstance(d, ast.Constant)) else ast.Constant(value=None)
        for d in clean.args.kw_defaults
    ]
    module = ast.Module(body=[clean], type_ignores=[])
    return ast.unparse(ast.fix_missing_locations(module))


def run_function_cases(
    module_code: str,
    function_name: str,
    cases: List[Tuple[tuple, object]],
    timeout: float = 10.0,
) -> None:
    """Evaluate ``function_name(*args) == expected`` in a timed subprocess.

    Runs under ``python -I`` with a minimal env and a hard timeout, and
    requires a completion marker printed after every case ran (so a bare
    ``SystemExit(0)`` in generated code cannot skip cases and pass). The
    child still has the test user's filesystem/process permissions for the
    bounded window — accepted residual risk for fixed suite prompts on
    dedicated test hosts with no credentials in env.
    """
    payload = json.dumps(
        {"code": module_code, "function_name": function_name, "cases": cases}
    )
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_RUNNER],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=_SANDBOX_ENV,
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"Function {function_name!r} timed out after {timeout}s on {cases}"
        ) from exc
    done = _SANDBOX_DONE_MARKER in result.stdout.splitlines()
    assert result.returncode == 0 and done, (
        f"Function {function_name!r} failed cases or exited before completion "
        f"{cases}: {result.stderr.strip() or result.stdout.strip()}"
    )


def assert_code_completion(
    content: str,
    function_name: str,
    cases: Optional[List[Tuple[tuple, object]]] = None,
    timeout: float = 10.0,
) -> None:
    """A code answer defining a non-stub function, optionally I/O checked.

    Without ``cases`` the judge is purely structural (parseable AST plus a
    non-empty, non-stub body, which rejects echoing the prompt's docstring
    skeleton). With ``cases`` the extracted function is also run in a timed
    subprocess against ``(args, expected)`` pairs, rejecting wrong bodies.
    """
    code = extract_completion_code(content, function_name)
    module_code = _extract_target_module(code, function_name)
    if cases is not None:
        run_function_cases(module_code, function_name, cases, timeout=timeout)


def verify_completion_answer(
    gpustack_client: GPUStackClient,
    model_name: str,
    prompt: str,
    expected_text: str,
    max_tokens: int = 128,
) -> dict:
    """Non-streaming text completion with a hard verdict on the continuation.

    Returns:
        The full response dict, for callers that assert further.
    """
    with allure.step(f"Complete a fixed prompt on {model_name} (non-streaming)"):
        response = gpustack_client.completion(
            model=model_name,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0,
        )
        attach_json(response, "Text completion response")
        assert_completion_contract(response, model_name, expected_text)
        return response


def verify_completion_answer_stream(
    gpustack_client: GPUStackClient,
    model_name: str,
    prompt: str,
    expected_text: str,
    max_tokens: int = 128,
) -> StreamResult:
    """Streaming text completion with the full strict stream verdict.

    Returns:
        The StreamResult the verdicts were checked against.
    """
    with allure.step(f"Complete the same prompt on {model_name} over SSE"):
        result = gpustack_client.completion_stream_result(
            model=model_name,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0,
            stream_options={"include_usage": True},
        )
        attach_json(
            {
                "chunk_count": len(result.chunks),
                "content": result.content,
                "usage": result.usage,
                "finish_reason": result.finish_reason,
                "done_received": result.done_received,
            },
            "Strict completion stream result",
        )
        assert_completion_stream_contract(result, expected_text)
        return result


def verify_multi_turn_memory(
    gpustack_client: GPUStackClient,
    model_name: str,
    fact: str = "42",
    max_tokens: int = 512,
) -> list:
    """A two-turn conversation that must still remember turn one's fact.

    The second turn only makes sense against the first turn's history,
    so a serving stack that drops or scrambles message history cannot
    pass: the answer must contain the fact the user planted.

    Returns:
        The two response dicts, for callers that attach or assert more.
    """
    messages = [
        {"role": "user", "content": f"My favorite number is {fact}. Remember it."}
    ]
    with allure.step("Plant a fact in the first turn"):
        first = gpustack_client.chat_completion(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0,
        )
        attach_json(first, "First-turn response")
        assert first["choices"][0]["message"]["content"], "Empty first answer"

    messages.append(first["choices"][0]["message"])
    messages.append(
        {
            "role": "user",
            "content": "What is my favorite number? Answer with just the number.",
        }
    )
    with allure.step("Second turn must recall the planted fact"):
        second = gpustack_client.chat_completion(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0,
        )
        attach_json(second, "Second-turn response")
        answer = second["choices"][0]["message"]["content"]
        assert (
            fact in answer
        ), f"Second turn forgot the planted fact {fact!r}; answer: {answer!r}"
    return [first, second]
