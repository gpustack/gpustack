"""Unit tests for load profiles and the LoadDriver admission gate."""

import json
import random
import threading
import time

import httpx
import pytest

from e2e.utils.config import SoakAnomalyConfig, SoakDiversityConfig, SoakLoadConfig
from e2e.utils.load import (
    REQUEST_CLASSES,
    JsonlWriter,
    LoadDriver,
    LoadProfile,
    RequestRecord,
    draw_request_plan,
    rejection_error_class,
    request_outcome,
)
from e2e.utils.route_errors import CAP_REJECT_ERROR


def _load(**overrides) -> SoakLoadConfig:
    load = SoakLoadConfig()
    for key, value in overrides.items():
        setattr(load, key, value)
    return load


def test_sustained_profile_keeps_the_legacy_constant_ceiling():
    profile = LoadProfile.from_config(_load(), concurrency=8, duration_s=600)

    assert [(s.kind, s.concurrency) for s in profile.segments] == [("baseline", 8)]
    assert profile.max_concurrency == 8
    assert profile.target_concurrency(0) == 8
    assert profile.target_concurrency(599) == 8
    # Past the end (a drain that outlives the run) the ceiling holds.
    assert profile.target_concurrency(10_000) == 8


def test_step_profile_ramps_monotonically_from_the_floor_to_the_ceiling():
    profile = LoadProfile.from_config(
        _load(profile="step", step_floor=0.25, ramp_steps=5),
        concurrency=8,
        duration_s=600,
    )

    values = [segment.concurrency for segment in profile.segments]
    assert values[0] == 2  # ceil(8 * 0.25)
    assert values[-1] == 8
    assert values == sorted(values)
    assert all(segment.kind == "step" for segment in profile.segments)
    span = 600 / 5
    assert [segment.start for segment in profile.segments] == [
        index * span for index in range(5)
    ]


def test_burst_profile_raises_the_ceiling_only_inside_burst_windows():
    profile = LoadProfile.from_config(
        _load(
            profile="burst", burst_every="2m", burst_duration="30s", burst_multiplier=4
        ),
        concurrency=2,
        duration_s=550,
    )

    assert profile.max_concurrency == 8
    for elapsed, expected in (
        (0, 2),
        (95, 8),
        (121, 2),
        (215, 8),
        (455, 8),
        (481, 2),
        (540, 2),
    ):
        assert profile.target_concurrency(elapsed) == expected, elapsed
    kinds = [segment.kind for segment in profile.segments]
    assert kinds.count("burst") == 4
    # quiet window, burst, ..., final quiet window
    assert kinds[0] == "baseline" and kinds[-1] == "baseline"


def test_overload_recovery_profile_splits_the_run_in_three():
    profile = LoadProfile.from_config(
        _load(profile="overload_recovery", overload_multiplier=3.0),
        concurrency=4,
        duration_s=600,
    )

    assert [(s.kind, s.start, s.end) for s in profile.segments] == [
        ("baseline", 0, 150),
        ("overload", 150, 450),
        ("recovery", 450, 600),
    ]
    assert profile.target_concurrency(0) == 4
    assert profile.target_concurrency(300) == 12
    assert profile.target_concurrency(500) == 4


def test_custom_profile_holds_the_last_step_when_steps_run_out():
    profile = LoadProfile.from_config(
        _load(
            profile="custom",
            steps=[
                {"concurrency": 2, "duration": "1m"},
                {"concurrency": 6, "duration": "30s", "kind": "overload"},
            ],
        ),
        concurrency=8,
        duration_s=180,
    )

    assert [(s.kind, s.start, s.end, s.concurrency) for s in profile.segments] == [
        ("custom", 0.0, 60.0, 2),
        ("overload", 60.0, 90.0, 6),
        # the steps ran out; the last ceiling holds for the rest of the run
        ("overload", 90.0, 180, 6),
    ]


def test_custom_profile_truncates_steps_that_overrun_the_duration():
    profile = LoadProfile.from_config(
        _load(
            profile="custom",
            steps=[
                {"concurrency": 2, "duration": "1m"},
                {"concurrency": 6, "duration": "10m", "kind": "overload"},
            ],
        ),
        concurrency=8,
        duration_s=180,
    )

    assert [(s.kind, s.start, s.end, s.concurrency) for s in profile.segments] == [
        ("custom", 0.0, 60.0, 2),
        ("overload", 60.0, 180, 6),
    ]


def test_unknown_profile_and_burst_window_mistakes_are_refused():
    with pytest.raises(ValueError, match="Unknown load profile"):
        LoadProfile.from_config(_load(profile="wave"), concurrency=4, duration_s=60)

    with pytest.raises(ValueError, match="shorter than burst_every"):
        LoadProfile.from_config(
            _load(profile="burst", burst_every="30s", burst_duration="30s"),
            concurrency=4,
            duration_s=600,
        )


class _FakeLoadDriver(LoadDriver):
    """A LoadDriver whose requests are local sleeps, not HTTP."""

    def __init__(self, *args, request_seconds=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self._request_seconds = request_seconds
        self._lock_stats = threading.Lock()
        self.requests = 0
        self.max_inflight_seen = 0
        self._inflight_fake = 0

    def _send(self, client, rng, worker):
        with self._lock_stats:
            self.requests += 1
            self._inflight_fake += 1
            self.max_inflight_seen = max(self.max_inflight_seen, self._inflight_fake)
        time.sleep(self._request_seconds)
        with self._lock_stats:
            self._inflight_fake -= 1
        return RequestRecord(
            started_at=time.time(),
            worker=worker,
            kind="short",
            stream=False,
            aborted=False,
            expected_client_error=False,
        )


def _driver(tmp_path, concurrency=4, request_seconds=0.1, **kwargs):
    writer = JsonlWriter(tmp_path / "requests.jsonl")
    segments = JsonlWriter(tmp_path / "segments.jsonl")
    driver = _FakeLoadDriver(
        "http://server",
        "key",
        "model",
        concurrency,
        0.0,
        0.0,
        0.0,
        20261211,
        writer,
        request_seconds=request_seconds,
        segments_writer=segments,
        **kwargs,
    )
    return driver, writer, segments


def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_gate_admits_the_configured_concurrency_and_no_more(tmp_path):
    driver, writer, _ = _driver(tmp_path, concurrency=4)
    driver.start()
    try:
        assert _wait_until(lambda: driver.max_inflight_seen == 4)
        time.sleep(0.3)
        assert driver.max_inflight_seen == 4
        assert driver.inflight() <= 4
    finally:
        driver.stop(timeout=5.0)
    writer.close()


def test_quiesce_drains_blocks_and_resume_reopens(tmp_path):
    driver, writer, segments = _driver(tmp_path, concurrency=4)
    driver.start()
    assert _wait_until(lambda: driver.requests >= 8)
    result = driver.quiesce(timeout=5.0)

    assert result["drained"] is True
    assert result["inflight_at_stop"] >= 1
    assert result["drain_seconds"] < 5.0
    paused_requests = driver.requests
    time.sleep(0.3)
    assert driver.requests == paused_requests, "requests continued while quiesced"

    driver.resume()
    assert _wait_until(lambda: driver.requests > paused_requests)
    driver.stop(timeout=5.0)
    writer.close()
    segments.close()

    records = [
        json.loads(line)
        for line in (tmp_path / "segments.jsonl").read_text().splitlines()
    ]
    assert [record["kind"] for record in records] == [
        "baseline",
        "drain",
        "baseline",
    ]
    assert records[1]["concurrency"] == 0
    assert all(record["ended_at"] >= record["started_at"] for record in records)


def test_quiesce_reports_an_undrained_window(tmp_path):
    release = threading.Event()
    driver, writer, _ = _driver(tmp_path, concurrency=2, request_seconds=60.0)
    driver.start()
    assert _wait_until(lambda: driver.inflight() == 2)

    result = driver.quiesce(timeout=0.3)

    assert result["drained"] is False
    assert result["inflight_at_stop"] == 2
    assert driver.inflight() == 2

    release.set()
    driver.stop(timeout=5.0)
    writer.close()


def test_stop_works_while_quiesced(tmp_path):
    driver, writer, segments = _driver(tmp_path, concurrency=4)
    driver.start()
    assert _wait_until(lambda: driver.requests >= 4)
    assert driver.quiesce(timeout=5.0)["drained"] is True

    started = time.monotonic()
    driver.stop(timeout=5.0)

    assert time.monotonic() - started < 5.0
    assert not any(thread.is_alive() for thread in driver._threads)
    writer.close()
    segments.close()
    records = [
        json.loads(line)
        for line in (tmp_path / "segments.jsonl").read_text().splitlines()
    ]
    # the drain segment opened by the quiesce is the one closed by the stop
    assert [record["kind"] for record in records] == ["baseline", "drain"]


def test_quiesce_and_resume_misuse_is_refused(tmp_path):
    driver, writer, _ = _driver(tmp_path, concurrency=1, request_seconds=0.05)

    with pytest.raises(RuntimeError, match="not quiesced"):
        driver.resume()

    driver.start()
    assert _wait_until(lambda: driver.requests >= 1)
    assert driver.quiesce(timeout=5.0)["drained"] is True
    with pytest.raises(RuntimeError, match="already quiesced"):
        driver.quiesce(timeout=1.0)
    driver.resume()
    driver.stop(timeout=5.0)
    writer.close()


def test_step_profile_never_exceeds_its_peak(tmp_path):
    profile = LoadProfile.from_config(
        _load(profile="step", step_floor=0.25, ramp_steps=4),
        concurrency=8,
        duration_s=2.0,
    )
    driver, writer, _ = _driver(
        tmp_path, concurrency=8, request_seconds=0.02, profile=profile
    )
    driver.start()
    time.sleep(2.2)
    driver.stop(timeout=5.0)
    writer.close()

    assert driver.max_inflight_seen <= profile.max_concurrency
    # the ramp moved the ceiling well above its floor within two seconds
    assert driver.max_inflight_seen >= 3


# ---------- P1b: request diversity and anomaly injection ----------


def test_disabled_features_draw_the_legacy_sequence():
    """With every knob at its default the plan consumes no extra RNG
    values, so a run stays request-for-request comparable to a P1a one."""
    for diversity, anomalies in (
        (None, None),
        (SoakDiversityConfig(), SoakAnomalyConfig()),
    ):
        for seed in (1, 2, 3):
            rng_plan = random.Random(seed)
            rng_legacy = random.Random(seed)
            for _ in range(200):
                plan = draw_request_plan(
                    rng_plan, 0.8, 0.01, 0.002, diversity, anomalies, 0
                )
                kind = rng_legacy.choices(
                    [spec[0] for spec in REQUEST_CLASSES],
                    weights=[spec[1] for spec in REQUEST_CLASSES],
                )[0]
                invalid = rng_legacy.random() < 0.002
                stream = not invalid and rng_legacy.random() < 0.8
                aborted = stream and rng_legacy.random() < 0.01
                assert (plan.kind, plan.invalid, plan.stream, plan.aborted) == (
                    kind,
                    invalid,
                    stream,
                    aborted,
                )
                assert plan.anomaly == ""
                assert plan.turns == 0
                assert plan.batch_n == 0
                assert plan.sampling is None


def test_anomaly_classes_hit_their_ratios_as_independent_trials():
    enabled = {
        "empty_input": 0.1,
        "bad_param_negative": 0.1,
        "bad_param_type": 0.1,
        "client_short_timeout": 0.1,
    }
    anomalies = SoakAnomalyConfig(**enabled)
    rng = random.Random(20261211)
    hits = dict.fromkeys(enabled, 0)
    draws = 20000
    for _ in range(draws):
        plan = draw_request_plan(rng, 0.8, 0.01, 0.0, None, anomalies, 0)
        if plan.anomaly:
            hits[plan.anomaly] += 1
    for name, count in hits.items():
        assert 0.085 * draws < count < 0.115 * draws, name


def test_overlong_context_needs_a_window_to_overshoot():
    anomalies = SoakAnomalyConfig(overlong_context=1.0)
    rng = random.Random(7)

    plans = [
        draw_request_plan(rng, 0.8, 0.0, 0.0, None, anomalies, 0) for _ in range(50)
    ]

    assert all(plan.anomaly == "" for plan in plans)


def test_multi_turn_and_batch_draws():
    rng = random.Random(11)
    sessions = [
        draw_request_plan(
            rng, 0.8, 0.0, 0.0, SoakDiversityConfig(multi_turn_ratio=1.0), None, 0
        )
        for _ in range(50)
    ]
    assert all(2 <= plan.turns <= 4 for plan in sessions)

    rng = random.Random(12)
    batches = [
        draw_request_plan(
            rng, 0.8, 0.0, 0.0, SoakDiversityConfig(batch_n_ratio=1.0), None, 0
        )
        for _ in range(50)
    ]
    assert all(plan.batch_n in (2, 4) for plan in batches)


def test_sampling_families_are_drawn_only_when_mixed():
    rng = random.Random(13)
    fixed = [
        draw_request_plan(
            rng, 0.0, 0.0, 0.0, SoakDiversityConfig(sampling="fixed"), None, 0
        )
        for _ in range(20)
    ]
    assert all(plan.sampling is None for plan in fixed)

    rng = random.Random(14)
    drawn = {
        json.dumps(
            draw_request_plan(
                rng, 0.0, 0.0, 0.0, SoakDiversityConfig(sampling="mixed"), None, 0
            ).sampling,
            sort_keys=True,
        )
        for _ in range(500)
    }
    allowed = {"temperature", "top_p", "top_k", "presence_penalty"}
    assert len(drawn) >= 3
    assert all(set(json.loads(item)) <= allowed for item in drawn)


@pytest.mark.parametrize(
    "error, anomaly, invalid, finish, expected",
    [
        ("", "", False, "", "ok"),
        ("aborted", "", False, "", "aborted"),
        ("http_4xx", "", True, "", "expected_4xx"),
        ("http_4xx", "", False, "", "http_4xx"),
        ("http_4xx", "bad_param_type", False, "", "expected_4xx"),
        ("http_4xx", "empty_input", False, "", "expected_4xx"),
        # a contract breach is a real finding, not an expectation
        ("http_5xx", "bad_param_negative", False, "", "http_5xx"),
        ("timeout", "client_short_timeout", False, "", "expected_timeout"),
        ("timeout", "bad_param_type", False, "", "timeout"),
        # an overlong prompt answered by truncation is an observation
        ("", "overlong_context", False, "length", "overlong_truncated"),
        ("", "overlong_context", False, "stop", "ok"),
        # the route shedding load at a known cap is the contract answer
        ("capped_429", "", False, "", "capped_429"),
    ],
)
def test_request_outcome_classification(error, anomaly, invalid, finish, expected):
    assert request_outcome(error, anomaly, invalid, finish) == expected


# The body of the documented cap rejection, as the gateway sends it.
_CAP_BODY = json.dumps({"error": dict(CAP_REJECT_ERROR)})
_OTHER_429_BODY = json.dumps({"error": {"message": "too many", "code": 429}})


@pytest.mark.parametrize(
    "status, body, route_cap, expected",
    [
        (429, _CAP_BODY, 8, "capped_429"),
        # the same documented 429 without a known cap is not expected:
        # the run cannot tell shedding from failure
        (429, _CAP_BODY, None, "http_4xx"),
        # a 429 with any other body is a failure even at a known cap
        (429, _OTHER_429_BODY, 8, "http_4xx"),
        (429, "not json", 8, "http_4xx"),
        (500, _CAP_BODY, 8, "http_5xx"),
        (200, "", 8, ""),
    ],
)
def test_rejection_error_class_needs_the_cap_and_the_documented_body(
    status, body, route_cap, expected
):
    assert rejection_error_class(status, body, route_cap) == expected


def test_capped_429_stays_out_of_failures_and_server_errors(tmp_path):
    driver, writer = _configured_driver(tmp_path, route_cap=8)
    client = _CaptureClient(
        respond=lambda body: _FakeResponse(status_code=429, text=_CAP_BODY)
    )
    rng = random.Random(6)

    record = driver._send(client, rng, 0)
    outcome = driver._record(record)
    writer.close()

    assert (record.status, record.error) == (429, "capped_429")
    assert outcome == "capped_429"
    assert driver.snapshot() == {"capped_429": 1}
    # the observer's incident window must not see the cap rejections
    assert driver.recent_server_errors(60) == 0


class _FakeResponse:
    def __init__(self, status_code=200, data=None, text=""):
        self.status_code = status_code
        self._data = data or {}
        self.text = text

    def json(self):
        return self._data


def _ok_data(contents=("reply",), finish="stop"):
    return {
        "choices": [
            {"message": {"content": content}, "finish_reason": finish}
            for content in contents
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


class _CaptureClient:
    """HTTP client that records bodies and answers from a callable."""

    def __init__(self, respond=None):
        self.bodies = []
        self._respond = respond or (lambda body: _FakeResponse(data=_ok_data()))

    def post(self, path, json=None):
        self.bodies.append(json)
        return self._respond(json)

    def close(self):
        pass


def _configured_driver(tmp_path, **kwargs):
    writer = JsonlWriter(tmp_path / "requests.jsonl")
    driver = LoadDriver(
        "http://server",
        "key",
        "model",
        concurrency=2,
        stream_ratio=0.0,
        abort_ratio=0.0,
        invalid_ratio=0.0,
        seed=20261211,
        writer=writer,
        **kwargs,
    )
    return driver, writer


def test_bad_param_anomaly_sends_the_broken_body_and_expects_4xx(tmp_path):
    driver, writer = _configured_driver(
        tmp_path, anomalies=SoakAnomalyConfig(bad_param_type=1.0)
    )
    client = _CaptureClient(
        respond=lambda body: _FakeResponse(status_code=422, text="bad")
    )
    rng = random.Random(3)

    record = driver._send(client, rng, 0)
    outcome = driver._record(record)
    writer.close()

    assert client.bodies[0]["max_tokens"] == "many"
    assert record.anomaly == "bad_param_type"
    assert record.status == 422
    assert outcome == "expected_4xx"
    assert driver.snapshot()["expected_4xx"] == 1


def test_injected_timeout_stays_out_of_server_errors_and_backoff(tmp_path):
    driver, writer = _configured_driver(
        tmp_path, anomalies=SoakAnomalyConfig(client_short_timeout=1.0)
    )

    class _TimingOut:
        def post(self, path, json=None):
            raise httpx.ReadTimeout("client read timeout")

        def close(self):
            pass

    driver._short_timeout_client = lambda: _TimingOut()
    rng = random.Random(4)

    record = driver._send(_CaptureClient(), rng, 0)
    outcome = driver._record(record)
    writer.close()

    assert record.error == "timeout"
    assert outcome == "expected_timeout"
    assert driver.snapshot()["expected_timeout"] == 1
    # the observer's incident window must not see the injected timeouts
    assert driver.recent_server_errors(60) == 0


def test_multi_turn_session_accumulates_history_within_the_request(tmp_path):
    driver, writer = _configured_driver(
        tmp_path, diversity=SoakDiversityConfig(multi_turn_ratio=1.0)
    )
    client = _CaptureClient()
    rng = random.Random(5)

    record = driver._send(client, rng, 0)
    writer.close()

    assert 2 <= record.turns <= 4
    assert record.error == ""
    assert len(client.bodies) == record.turns
    # each turn carries the whole conversation so far
    lengths = [len(body["messages"]) for body in client.bodies]
    assert lengths[0] == 1 and lengths == sorted(lengths)
    assert lengths[-1] == 2 * record.turns - 1


def test_batch_request_needs_every_choice_non_empty(tmp_path):
    driver, writer = _configured_driver(
        tmp_path, diversity=SoakDiversityConfig(batch_n_ratio=1.0)
    )
    rng = random.Random(6)
    client = _CaptureClient(
        respond=lambda body: _FakeResponse(
            data=(
                _ok_data(contents=("first", "second"))
                if body.get("n") == 2
                else _ok_data(contents=("first", "", "third", "fourth"))
            )
        )
    )

    record = driver._send(client, rng, 0)
    writer.close()

    assert client.bodies[0]["n"] in (2, 4)
    assert record.choices == client.bodies[0]["n"]
    expected_empty = client.bodies[0]["n"] == 4
    assert (record.error == "empty_response") is expected_empty


def test_overlong_answered_by_truncation_is_an_observation(tmp_path):
    driver, writer = _configured_driver(
        tmp_path, anomalies=SoakAnomalyConfig(overlong_context=1.0), context_tokens=512
    )
    client = _CaptureClient(
        respond=lambda body: _FakeResponse(data=_ok_data(finish="length"))
    )
    rng = random.Random(7)

    record = driver._send(client, rng, 0)
    outcome = driver._record(record)
    writer.close()

    # At least one word per window token: whatever the tokenizer's ratio
    # (>= 1 for English narrative), the prompt is guaranteed to overshoot.
    content = client.bodies[0]["messages"][0]["content"]
    assert len(content.split()) >= 512
    assert record.error == ""
    assert outcome == "overlong_truncated"


class _FakeStreamResponse:
    status_code = 200

    def __init__(self, lines):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_lines(self):
        return iter(self._lines)


class _StreamClient:
    def __init__(self, lines):
        self._lines = lines

    def stream(self, *args, **kwargs):
        return _FakeStreamResponse(self._lines)


@pytest.mark.parametrize(
    "lines,expected_error",
    [
        pytest.param(
            [
                'data: {"choices":[{"delta":{"content":"hi"}}]}',
                'data: {"error":{"message":"engine boom"}}',
                "data: [DONE]",
            ],
            "stream_error",
            id="content-then-error-then-done",
        ),
        pytest.param(
            [
                'data: {"choices":[{"delta":{"content":"hi"}}]}',
                "data: [DONE]",
            ],
            "stream_no_finish",
            id="done-without-finish-reason",
        ),
        pytest.param(
            [
                'data: {"choices":[{"delta":{"content":"hi"}}]}',
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
                "data: [DONE]",
            ],
            "",
            id="clean-stream",
        ),
    ],
)
def test_stream_error_chunk_and_missing_finish_reason_fail(
    tmp_path, lines, expected_error
):
    from e2e.utils.load import EXPECTED_OUTCOMES, request_outcome

    driver, _ = _configured_driver(tmp_path)
    record = RequestRecord(
        started_at=time.time(),
        worker=0,
        kind="short",
        stream=True,
        aborted=False,
        expected_client_error=False,
    )

    driver._send_stream(_StreamClient(lines), {}, record)

    assert record.error == expected_error
    outcome = request_outcome(record.error, "", False, record.finish_reason or "")
    assert (outcome in EXPECTED_OUTCOMES) == (expected_error == "")


def test_aborted_stream_with_error_chunk_records_error(tmp_path):
    from e2e.utils.load import EXPECTED_OUTCOMES, request_outcome

    driver, _ = _configured_driver(tmp_path)
    record = RequestRecord(
        started_at=time.time(),
        worker=0,
        kind="short",
        stream=True,
        aborted=True,
        expected_client_error=False,
    )
    lines = [
        'data: {"error":{"message":"error before abort break"}}',
        'data: {"choices":[{"delta":{"content":"partial"}}]}',
        "data: [DONE]",
    ]

    driver._send_stream(_StreamClient(lines), {}, record)

    assert record.error == "stream_error"
    assert (
        request_outcome(record.error, "", False, record.finish_reason or "")
        not in EXPECTED_OUTCOMES
    )


def test_aborted_clean_stream_still_records_aborted(tmp_path):
    from e2e.utils.load import EXPECTED_OUTCOMES, request_outcome

    driver, _ = _configured_driver(tmp_path)
    record = RequestRecord(
        started_at=time.time(),
        worker=0,
        kind="short",
        stream=True,
        aborted=True,
        expected_client_error=False,
    )
    lines = [
        'data: {"choices":[{"delta":{"content":"partial"}}]}',
        'data: {"choices":[{"delta":{"content":"more"}}]}',
    ]

    driver._send_stream(_StreamClient(lines), {}, record)

    assert record.error == "aborted"
    assert (
        request_outcome(record.error, "", False, record.finish_reason or "")
        in EXPECTED_OUTCOMES
    )


def test_malformed_sse_data_line_becomes_stream_error(tmp_path):
    from e2e.utils.load import EXPECTED_OUTCOMES, request_outcome

    driver, _ = _configured_driver(tmp_path)
    record = RequestRecord(
        started_at=time.time(),
        worker=0,
        kind="short",
        stream=True,
        aborted=False,
        expected_client_error=False,
    )
    lines = [
        'data: {"choices":[{"delta":{"content":"hi"}}]}',
        "data: {malformed json",
        "data: [DONE]",
    ]

    driver._send_stream(_StreamClient(lines), {}, record)

    assert record.error == "stream_error"
    assert "malformed" in record.error_detail
    assert (
        request_outcome(record.error, "", False, record.finish_reason or "")
        not in EXPECTED_OUTCOMES
    )
