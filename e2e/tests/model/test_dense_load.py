"""Sequential and concurrent load gates of the Dense core matrix, per backend.

Two gates on one deployed model per backend:

- Sequential: a fixed task repeated back to back, every round judged for
  the answer, the response structure, the usage and (when streaming) the
  [DONE] sentinel — sustained correctness, not just survival.
- Concurrent: a burst of mixed streaming and non-streaming requests, each
  carrying a unique ticket marker. Every response must contain its own
  marker and no other request's marker, which is the cross-request
  isolation evidence of the Dense matrix (the session-isolation
  correctness case is only regression cover). Request errors and
  unexpected 5xx are counted and must be zero.

Performance is recorded (latency percentiles in the Allure census) but
never gated: these are correctness-under-load gates, not benchmarks.

The concurrency level comes from --dense-concurrency (default 16; the
full regression pass runs 32).
"""

import logging
import secrets
import time
from concurrent.futures import ThreadPoolExecutor

import allure
import pytest

from e2e.utils.attach import attach_evidence
from e2e.utils.client import GPUStackClient
from e2e.utils.openai_verify import (
    VALID_FINISH_REASONS,
    assert_chat_contract,
    assert_usage_contract,
)

logger = logging.getLogger(__name__)

SEQUENTIAL_ROUNDS = 20
LOAD_MAX_TOKENS = 512  # Qwen3 thinking output precedes the ticket echo.


def _ticket(nonce: str, index: int) -> str:
    return f"LOAD-{nonce}-{index:03d}"


def _ticket_prompt(marker: str) -> str:
    return (
        f"The ticket for this request is {marker}. "
        "Reply with the ticket and nothing else."
    )


def _percentile(values: list, fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


def _latency_summary(latencies: list) -> str:
    return (
        f"latency p50/p95/max: {_percentile(latencies, 0.50):.2f}s/"
        f"{_percentile(latencies, 0.95):.2f}s/{max(latencies):.2f}s"
    )


def _check_marker_ownership(content: str, own: str, all_markers: list) -> None:
    """The answer carries its own ticket and nobody else's."""
    assert own in content, f"Response lost its own ticket {own!r}: {content!r}"
    foreign = [marker for marker in all_markers if marker != own and marker in content]
    assert (
        not foreign
    ), f"Response leaked another request's ticket {foreign}: {content!r}"


def _send_nonstream(
    gpustack_client: GPUStackClient, model: str, marker: str
) -> tuple[float, str]:
    started = time.perf_counter()
    response = gpustack_client.chat_completion(
        model=model,
        messages=[{"role": "user", "content": _ticket_prompt(marker)}],
        max_tokens=LOAD_MAX_TOKENS,
        temperature=0,
    )
    assert_chat_contract(response, model, marker)
    return time.perf_counter() - started, response["choices"][0]["message"]["content"]


def _send_stream(
    gpustack_client: GPUStackClient, model: str, marker: str
) -> tuple[float, str]:
    started = time.perf_counter()
    result = gpustack_client.chat_completion_stream_result(
        model=model,
        messages=[{"role": "user", "content": _ticket_prompt(marker)}],
        max_tokens=LOAD_MAX_TOKENS,
        temperature=0,
        stream_options={"include_usage": True},
    )
    assert result.done_received, "Stream ended without [DONE] under load"
    assert (
        result.finish_reason in VALID_FINISH_REASONS
    ), f"Unexpected finish_reason under load: {result.finish_reason!r}"
    assert_usage_contract(result.usage)
    return time.perf_counter() - started, result.content


def _run_sequential(gpustack_client: GPUStackClient, model: str) -> None:
    nonce = secrets.token_hex(2).upper()
    markers = [_ticket(nonce, i) for i in range(SEQUENTIAL_ROUNDS)]
    latencies, failures = [], []

    for index, marker in enumerate(markers):
        mode = "stream" if index % 2 else "nonstream"
        try:
            if mode == "stream":
                elapsed, content = _send_stream(gpustack_client, model, marker)
            else:
                elapsed, content = _send_nonstream(gpustack_client, model, marker)
            _check_marker_ownership(content, marker, markers)
            latencies.append(elapsed)
        except (
            Exception
        ) as exc:  # noqa: B042 - census below reports the failure verbatim
            failures.append(
                {"round": index, "mode": mode, "marker": marker, "error": str(exc)}
            )

    outcome = "PASS" if not failures else "FAIL"
    attach_evidence(
        "Sequential load census",
        summary=[
            f"Outcome: {outcome} — {SEQUENTIAL_ROUNDS - len(failures)}/"
            f"{SEQUENTIAL_ROUNDS} rounds correct "
            f"({SEQUENTIAL_ROUNDS // 2} stream + {SEQUENTIAL_ROUNDS // 2} non-stream)",
            "Every round must answer with its own ticket, keep the usage "
            "additive and deliver [DONE] on streams.",
            _latency_summary(latencies) if latencies else "no successful round",
        ],
        data={"failures": failures, "latencies_s": [round(v, 3) for v in latencies]},
    )
    assert not failures, f"{len(failures)}/{SEQUENTIAL_ROUNDS} sequential rounds failed"


def _run_concurrent(
    gpustack_client: GPUStackClient, model: str, concurrency: int
) -> None:
    # The shared httpx session is created lazily; warm it up before the
    # pool so thread-safety is not racing session creation.
    gpustack_client.openai_list_models()
    nonce = secrets.token_hex(2).upper()
    markers = [_ticket(nonce, i) for i in range(concurrency)]

    def one_request(index: int) -> dict:
        marker = markers[index]
        mode = "stream" if index % 2 else "nonstream"
        record = {"index": index, "mode": mode, "marker": marker}
        try:
            if mode == "stream":
                elapsed, content = _send_stream(gpustack_client, model, marker)
            else:
                elapsed, content = _send_nonstream(gpustack_client, model, marker)
            _check_marker_ownership(content, marker, markers)
            record.update(latency_s=round(elapsed, 3), ok=True)
        except (
            Exception
        ) as exc:  # noqa: B042 - census below reports the failure verbatim
            record.update(ok=False, error=str(exc))
        return record

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        records = list(pool.map(one_request, range(concurrency)))

    failures = [r for r in records if not r.get("ok")]
    latencies = [r["latency_s"] for r in records if r.get("ok")]
    outcome = "PASS" if not failures else "FAIL"
    attach_evidence(
        "Concurrent load census",
        summary=[
            f"Outcome: {outcome} — {concurrency - len(failures)}/{concurrency} "
            f"requests correct "
            f"({concurrency // 2} stream + {concurrency - concurrency // 2} non-stream)",
            "Every request must answer with its own unique ticket and must "
            "not leak any other request's ticket; request errors and "
            "unexpected 5xx must be zero.",
            _latency_summary(latencies) if latencies else "no successful request",
        ],
        data=records,
    )
    assert not failures, (
        f"{len(failures)}/{concurrency} concurrent requests failed: "
        f"{[f.get('error') for f in failures[:3]]}"
    )


def _check_post_load_health(gpustack_client: GPUStackClient, model: dict) -> None:
    """The deployment must still be intact once the burst drains."""
    # The API reports enum values in lowercase ('running'); compare
    # case-insensitively so the check tracks the semantic state, not the
    # wire casing.
    fresh = gpustack_client.get_model(model["id"])
    state = (fresh.get("state") or "").upper()
    assert state == "RUNNING", f"Model state after load: {state!r}"

    listed = gpustack_client.list_model_instances(model_id=model["id"])
    instances = listed.get("items") or []
    assert instances, "No model instances after load"
    states = {(instance.get("state") or "").upper() for instance in instances}
    assert states == {"RUNNING"}, f"Instance states after load: {states}"


@allure.feature("Model Deployment")
@allure.story("Dense core matrix")
@pytest.mark.model
@pytest.mark.dense
@pytest.mark.concurrency
@pytest.mark.vllm
@pytest.mark.runner
@pytest.mark.runner_release
class TestVLLMDenseLoad:
    """vLLM arm of the Dense sequential and concurrent load gates."""

    @allure.title("vLLM dense load: 20 sequential judged rounds")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_dense_sequential_stability(
        self, gpustack_client: GPUStackClient, dense_vllm_model
    ):
        _run_sequential(gpustack_client, dense_vllm_model["name"])

    @allure.title("vLLM dense load: concurrent burst with ticket ownership")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_dense_concurrent_load(
        self, gpustack_client: GPUStackClient, request, dense_vllm_model
    ):
        concurrency = request.config.getoption("--dense-concurrency")
        with allure.step(f"Fire {concurrency} mixed requests concurrently"):
            _run_concurrent(gpustack_client, dense_vllm_model["name"], concurrency)
        with allure.step("The deployment is healthy after the burst"):
            _check_post_load_health(gpustack_client, dense_vllm_model)


@allure.feature("Model Deployment")
@allure.story("Dense core matrix")
@pytest.mark.model
@pytest.mark.dense
@pytest.mark.concurrency
@pytest.mark.sglang
@pytest.mark.runner
@pytest.mark.runner_release
class TestSGLangDenseLoad:
    """SGLang arm of the Dense sequential and concurrent load gates."""

    @allure.title("SGLang dense load: 20 sequential judged rounds")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_dense_sequential_stability(
        self, gpustack_client: GPUStackClient, dense_sglang_model
    ):
        _run_sequential(gpustack_client, dense_sglang_model["name"])

    @allure.title("SGLang dense load: concurrent burst with ticket ownership")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_dense_concurrent_load(
        self, gpustack_client: GPUStackClient, request, dense_sglang_model
    ):
        concurrency = request.config.getoption("--dense-concurrency")
        with allure.step(f"Fire {concurrency} mixed requests concurrently"):
            _run_concurrent(gpustack_client, dense_sglang_model["name"], concurrency)
        with allure.step("The deployment is healthy after the burst"):
            _check_post_load_health(gpustack_client, dense_sglang_model)
