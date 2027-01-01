import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiohttp
import pytest

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.observability import request_traces
from gpustack.observability.request_traces import get_request_trace

_REQUEST = "a0000000-0000-4000-8000-000000000001"
_OTHER_REQUEST = "a0000000-0000-4000-8000-000000000002"
_TRACE = "ab000000000000000000000000000001"
_NS = 1_000_000_000


def _attributes(**values):
    keys = {
        str: "stringValue",
        int: "intValue",
        bool: "boolValue",
        float: "doubleValue",
    }

    def encode(value):
        if isinstance(value, list):
            # Tempo leaves the values of an empty list out.
            return {
                "arrayValue": {"values": [encode(v) for v in value]} if value else {}
            }
        return {keys[type(value)]: value}

    return [{"key": k, "value": encode(v)} for k, v in values.items()]


def _span(service, id, parent, name, start, duration, **attrs):
    span = {
        "spanId": base64.b64encode(id.to_bytes(8, "big")).decode(),
        "name": name,
        "startTimeUnixNano": str(start * _NS),
        "endTimeUnixNano": str((start + duration) * _NS),
        "attributes": _attributes(**attrs),
    }
    if parent:
        span["parentSpanId"] = base64.b64encode(parent.to_bytes(8, "big")).decode()
    return {
        "resource": {"attributes": _attributes(**{"service.name": service})},
        "scopeSpans": [{"spans": [span]}],
    }


def _client(body, status=200):
    async def read(_size):
        yield json.dumps(body).encode()

    client = MagicMock()
    client.get.return_value.__aenter__.return_value = SimpleNamespace(
        status=status, content=SimpleNamespace(iter_chunked=read)
    )
    return request_traces.TempoQueryClient(client)


@pytest.mark.asyncio
async def test_search_uses_its_filters_and_never_caches_by_endpoint():
    client = _client({"traces": []})
    url = "http://tempo/api/search"
    for query in ('{span.gpustack.model_id=42}', '{span.gpustack.model_id=43}'):
        params = {"q": query, "limit": 20}
        assert await client.get_json(url, params) == {"traces": []}
        assert client.http.get.call_args.kwargs["params"] == params
        assert client.http.get.call_args.kwargs["allow_redirects"] is False
    assert client.http.get.call_count == 2
    assert not client._responses


@pytest.mark.asyncio
async def test_missing_search_endpoint_is_a_service_error():
    with pytest.raises(ServiceUnavailableException):
        await _client({}, status=404).get_json("http://tempo/api/search", {"q": "{}"})


@pytest.mark.asyncio
async def test_query_cache_reuses_bytes_but_filters_each_model():
    batch = _span(
        "gpustack.worker",
        1,
        None,
        "POST inference proxy",
        100,
        1,
        **{"gpustack.model_id": 42, "gpustack.request_id": _REQUEST},
    )
    client = _client({"batches": [batch]})
    detail = await get_request_trace(client, "http://tempo", 42, _TRACE, _REQUEST)
    assert await get_request_trace(client, "http://tempo", 99, _TRACE, None) is None
    client.http.get.assert_called_once()
    # Callers cannot alter the cached response or another caller's result.
    detail.request.request_id = "changed"
    again = await get_request_trace(client, "http://tempo", 42, _TRACE, None)
    assert again.request.request_id == _REQUEST


@pytest.mark.asyncio
async def test_concurrent_detail_reads_share_one_fetch_and_return_independent_payloads():
    client = _client({})
    started, release = asyncio.Event(), asyncio.Event()

    async def read(_size):
        started.set()
        await release.wait()
        yield b'{"batches": []}'

    client.http.get.return_value.__aenter__.return_value.content.iter_chunked = read
    url = "http://tempo/api/traces/1"
    first = asyncio.create_task(client.get_json(url))
    await started.wait()
    cancelled = asyncio.create_task(client.get_json(url))
    second = asyncio.create_task(client.get_json(url))
    await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    release.set()
    a, b = await asyncio.gather(first, second)
    a["batches"].append("changed")
    assert b == {"batches": []}
    assert client.http.get.call_count == 1


@pytest.mark.asyncio
async def test_query_cache_expires_and_is_scoped_to_receiver_and_client():
    from cachetools import TTLCache

    now = [0]
    http = _client({"batches": []}).http
    client = request_traces.TempoQueryClient(http)
    client._responses = TTLCache(
        maxsize=1024, ttl=2, timer=lambda: now[0], getsizeof=len
    )
    url = "http://tempo/api/traces/1"
    await client.get_json(url)
    await client.get_json(url)
    assert http.get.call_count == 1
    now[0] = 3
    await client.get_json(url)
    await client.get_json("http://other/api/traces/1")
    await request_traces.TempoQueryClient(http).get_json(url)
    assert http.get.call_count == 4
    missing_http = _client({}, status=404).http
    missing = request_traces.TempoQueryClient(missing_http)
    assert await missing.get_json(url) is None
    assert await missing.get_json(url) is None
    assert missing_http.get.call_count == 2


@pytest.mark.asyncio
async def test_query_cache_is_bounded_and_cleared_on_close():
    from cachetools import TTLCache
    from unittest.mock import AsyncMock

    http = _client({"value": "a" * 20}).http
    http.close = AsyncMock()
    client = request_traces.TempoQueryClient(http)
    client._responses = TTLCache(maxsize=70, ttl=2, getsizeof=len)
    for trace_id in (1, 2, 1, 3, 2):
        await client.get_json(f"http://tempo/api/traces/{trace_id}")
    assert http.get.call_count == 4
    assert client._responses.currsize <= 70
    client._responses = TTLCache(maxsize=1, ttl=2, getsizeof=len)
    for _ in range(2):
        await client.get_json("http://tempo/api/traces/1")
    assert http.get.call_count == 6
    await client.close()
    assert not client._responses
    http.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_query_decoding_and_grouping_run_off_event_loop(monkeypatch):
    from threading import get_ident

    loop_thread = get_ident()
    threads = []
    for name in ("_detail_spans", "_requests"):
        original = getattr(request_traces, name)

        def checked(*args, _original=original, **kwargs):
            threads.append(get_ident())
            return _original(*args, **kwargs)

        monkeypatch.setattr(request_traces, name, checked)
    original_loads = json.loads

    def checked_loads(*args, **kwargs):
        threads.append(get_ident())
        return original_loads(*args, **kwargs)

    monkeypatch.setattr(request_traces.json, "loads", checked_loads)
    batch = _span(
        "gpustack.worker", 1, None, "proxy", 100, 1, **{"gpustack.model_id": 42}
    )
    client = _client({"batches": [batch]})
    assert await get_request_trace(client, "http://tempo", 42, _TRACE, None)
    assert len(threads) >= 3
    assert all(thread != loop_thread for thread in threads)


@pytest.mark.asyncio
async def test_cancelled_query_cpu_work_keeps_its_slot_until_finished():
    import threading

    client = request_traces.TempoQueryClient(MagicMock())
    client._cpu_slots = asyncio.Semaphore(1)
    started, release, second_started = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def blocking():
        started.set()
        release.wait(2)

    first = asyncio.create_task(client.run(blocking))
    second = None
    try:
        while not started.is_set():
            await asyncio.sleep(0.001)
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()
        second = asyncio.create_task(client.run(second_started.set))
        await asyncio.sleep(0.02)
        assert not first.done()
        assert not second_started.is_set()
    finally:
        release.set()
        await asyncio.gather(
            first, *([second] if second else []), return_exceptions=True
        )
    assert first.cancelled()
    assert second_started.is_set()


@pytest.mark.asyncio
async def test_query_network_io_does_not_take_cpu_slots():
    client = _client({"batches": []})
    client._cpu_slots = asyncio.Semaphore(1)
    await client._cpu_slots.acquire()
    task = asyncio.create_task(client.get_json("http://tempo/api/traces/1"))
    try:
        await asyncio.sleep(0.01)
        client.http.get.assert_called_once()
        assert not task.done()
    finally:
        client._cpu_slots.release()
        await task


@pytest.mark.asyncio
async def test_reads_are_bounded_across_concurrent_detail_requests():
    client = _client({})
    release = asyncio.Event()
    active = peak = 0

    async def read(_size):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await release.wait()
            yield b'{"batches": []}'
        finally:
            active -= 1

    client.http.get.return_value.__aenter__.return_value.content.iter_chunked = read
    tasks = [
        asyncio.create_task(client.get_json(f"http://tempo/api/traces/{i}"))
        for i in range(15)
    ]
    try:
        await asyncio.sleep(0.02)
        assert active == request_traces._TRACE_READ_CONCURRENCY
    finally:
        release.set()
        await asyncio.gather(*tasks)
    assert peak == request_traces._TRACE_READ_CONCURRENCY


@pytest.mark.asyncio
async def test_detail_follows_only_the_selected_request_branch():
    batches = [
        _span("external", 1, None, "client", 90, 100),
        _span(
            "gpustack.higress",
            2,
            1,
            "egress",
            100,
            4,
            **{"gpustack.request_id": _REQUEST, "http.status_code": "200"},
        ),
        _span(
            "gpustack.higress",
            3,
            2,
            "router outbound|80||model-42-8.static egress",
            100,
            4,
            **{"gpustack.request_id": _REQUEST},
        ),
        _span(
            "gpustack.worker",
            4,
            3,
            "POST inference proxy",
            100,
            3,
            **{
                "gpustack.model_id": 42,
                "gpustack.model_instance_id": 8,
                "gpustack.model_instance_name": "removed-instance",
                "gpustack.request_id": _REQUEST,
                "http.route": "/v1/chat/completions",
                "gpustack.stream": True,
                "gpustack.cancelled": True,
                "gen_ai.prompt": "private prompt",
            },
        ),
        _span(
            "vllm",
            5,
            4,
            "llm_request",
            101,
            2,
            **{
                "gen_ai.usage.prompt_tokens": 10,
                "gen_ai.usage.completion_tokens": 25,
                "gen_ai.latency.time_in_model_decode": 1.2,
                "gen_ai.latency.time_to_first_token": 0.125,
            },
        ),
        _span(
            "gpustack.server",
            6,
            1,
            "POST /v1/chat/completions",
            110,
            2,
            **{"gpustack.model_id": 78, "gpustack.request_id": _OTHER_REQUEST},
        ),
    ]
    # Tempo can return the Worker and engine resource batches first.
    client = _client({"batches": [*batches[3:5], *batches[:3], batches[5]]})
    detail = await get_request_trace(client, "http://tempo", 42, _TRACE, _REQUEST)
    assert detail.span_count == 4
    assert {int(span.id, 16) for span in detail.spans} == {2, 3, 4, 5}
    assert detail.request.instance_name == "removed-instance"
    assert detail.request.outcome == "cancelled"
    assert detail.request.status_code == 200
    assert detail.request.observed_by == "gpustack.higress"
    assert detail.request.duration_ms == 4000
    assert detail.request.engine.ttft_ms == 125
    assert detail.request.engine_by_phase is None
    assert detail.request.engine.tpot_ms == 50
    assert detail.request.engine.queue_ms is None
    engine = next(span.engine for span in detail.spans if span.name == "llm_request")
    assert engine.decode_ms == 1200
    assert engine.tpot_ms == 50
    assert all(span.engine is None for span in detail.spans if span.role != "engine")
    assert "private prompt" not in detail.model_dump_json()
    assert (
        await get_request_trace(client, "http://tempo", 42, _TRACE, _OTHER_REQUEST)
        is None
    )
    assert await get_request_trace(client, "http://tempo", 43, _TRACE, _REQUEST) is None


def _pool_wait(**attrs):
    request = {"gpustack.model_id": 42, "gpustack.request_id": _REQUEST}
    return {
        "batches": [
            _span("gpustack.server", 1, None, "POST /v1", 100, 9, **request),
            _span("gpustack.server", 2, 1, "pool.drain_previous", 101, 3, **attrs),
        ]
    }


@pytest.mark.asyncio
async def test_detail_shows_what_a_wait_for_a_gpu_was_about():
    shown = {
        "gpustack.pool.id": "pool-1",
        "gpustack.pool.switch_id": 7,
        "gpustack.pool.queue_position": 2,
        "gpustack.pool.wait_seconds": 1.5,
        "gpustack.pool.drained_models": ["qwen", "bge"],
        "gpustack.pool.gpu_uuid": "GPU-1",
    }
    hidden = {
        "gpustack.pool.switch_state": "committed",
        "gpustack.pool.other": "secret",
        "gen_ai.prompt": "secret",
        "http.request.header.authorization": ["secret"],
    }
    client = _client(_pool_wait(**shown, **hidden))
    detail = await get_request_trace(client, "http://tempo", 42, _TRACE, _REQUEST)
    server, wait = detail.spans
    assert server.attributes is None
    assert wait.attributes == shown
    assert "secret" not in detail.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sent, shown",
    [
        ({"gpustack.pool.drained_models": []}, {"gpustack.pool.drained_models": []}),
        (
            {"gpustack.pool.drained_models": ["a" * 500, 5] + ["b"] * 100},
            {"gpustack.pool.drained_models": ["a" * 160] + ["b"] * 31},
        ),
        (
            {
                "gpustack.pool.id": ["not", "text"],
                "gpustack.pool.switch_id": "1",
                "gpustack.pool.queue_position": True,
                "gpustack.pool.wait_seconds": -1.0,
                "gpustack.pool.drained_models": "one",
                "gpustack.pool.gpu_uuid": 3,
            },
            None,
        ),
    ],
)
async def test_detail_only_shows_attributes_of_the_expected_form(sent, shown):
    client = _client(_pool_wait(**sent))
    detail = await get_request_trace(client, "http://tempo", 42, _TRACE, _REQUEST)
    assert detail.spans[1].attributes == shown


@pytest.mark.asyncio
async def test_detail_exposes_pd_phases_and_explicit_span_errors():
    entry = _span(
        "gpustack.worker",
        1,
        None,
        "POST inference proxy",
        100,
        10,
        **{"gpustack.model_id": 42, "gpustack.request_id": _REQUEST},
    )
    router = _span("vllm-router", 2, 1, "POST /v1/chat/completions", 100, 10)
    batches = [entry, router]
    for dispatch_id, phase in [(3, "prefill"), (5, "decode"), (7, "unknown")]:
        dispatch = _span(
            "vllm-router",
            dispatch_id,
            2,
            "POST /v1/chat/completions",
            101,
            4,
            **{"vllm.request_phase": phase},
        )
        service = f"vllm.{phase}" if phase != "unknown" else "custom-engine"
        engine = _span(service, dispatch_id + 1, dispatch_id, "llm_request", 102, 3)
        if phase == "decode":
            engine["scopeSpans"][0]["spans"][0]["status"] = {"code": 2}
        batches.extend([engine, dispatch])
    batches.append(
        _span(
            "custom",
            9,
            2,
            "custom-call",
            101,
            1,
            **{"vllm.request_phase": "decode"},
        )
    )

    detail = await get_request_trace(
        _client({"batches": batches}), "http://tempo", 42, _TRACE, _REQUEST
    )

    spans = {int(span.id, 16): span for span in detail.spans}
    assert [(spans[i].name, spans[i].service) for i in (4, 6, 8)] == [
        ("llm_request", "vllm.prefill"),
        ("llm_request", "vllm.decode"),
        ("llm_request", "custom-engine"),
    ]
    assert {i: span.phase for i, span in spans.items() if span.phase} == {
        3: "prefill",
        4: "prefill",
        5: "decode",
        6: "decode",
    }
    assert spans[6].status == "error"
    assert spans[4].status == "unset"


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["vllm", "sglang"])
@pytest.mark.parametrize("prefill_retry", [False, True])
async def test_detail_keeps_metrics_by_pd_phase(backend, prefill_retry):
    def worker(id, model_id, request_id):
        return _span(
            "gpustack.worker",
            id,
            None,
            "POST inference proxy",
            100,
            6,
            **{"gpustack.model_id": model_id, "gpustack.request_id": request_id},
        )

    def engine(service, id, parent, input_tokens, output_tokens, ttft):
        return _span(
            service,
            id,
            parent,
            "llm_request",
            101,
            3,
            **{
                "gen_ai.usage.prompt_tokens": input_tokens,
                "gen_ai.usage.completion_tokens": output_tokens,
                "gen_ai.latency.time_to_first_token": ttft,
                "gen_ai.latency.time_in_queue": 0.012,
                "gen_ai.latency.time_in_model_prefill": 0.050,
                "gen_ai.latency.time_in_model_decode": 0.250,
            },
        )

    batches = [worker(1, 42, _REQUEST), worker(10, 43, _OTHER_REQUEST)]
    batches.append(engine(f"{backend}.prefill", 11, 10, 999, 99, 1.0))
    for i, (phase, output, ttft) in enumerate(
        (("prefill", 0, 0.125), ("decode", 2, 0.375)), 1
    ):
        parent = 1
        service = f"{backend}.{phase}"
        if backend == "vllm":
            parent = 3 + i
            service = "custom-engine"
            batches.append(
                _span(
                    "vllm-router",
                    parent,
                    1,
                    "POST /v1/chat/completions",
                    100,
                    5,
                    **{"vllm.request_phase": phase},
                )
            )
        batches.append(engine(service, 5 + i, parent, 21, output, ttft))
        if phase == "prefill" and prefill_retry:
            batches.append(engine(service, 8, parent, 21, 1, 0.250))

    detail = await get_request_trace(
        _client({"batches": batches}), "http://tempo", 42, _TRACE, _REQUEST
    )
    row = detail.request
    assert row.engine is None
    phases = row.engine_by_phase
    if prefill_retry:
        assert phases.prefill is None
    else:
        assert phases.prefill.ttft_ms == 125
        assert (phases.prefill.input_tokens, phases.prefill.output_tokens) == (21, 0)
    assert phases.decode.ttft_ms == 375
    assert phases.decode.queue_ms == 12
    assert phases.decode.prefill_ms == 50
    assert phases.decode.decode_ms == 250
    assert phases.decode.tpot_ms == 250
    assert (phases.decode.input_tokens, phases.decode.output_tokens) == (21, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reported", "module", "service", "raw"),
    [
        ("unknown_service", "vllm.llm_engine", "vllm", "unknown_service"),
        ("unknown_service:python", "vllm.llm_engine", "vllm", "unknown_service:python"),
        ("custom-engine", "vllm.llm_engine", "custom-engine", None),
        ("unknown_service", "other.engine", "unknown_service", None),
    ],
)
async def test_detail_resolves_unnamed_vllm_from_reported_resource_metadata(
    reported, module, service, raw
):
    entry = _span(
        "gpustack.worker",
        1,
        None,
        "POST inference proxy",
        100,
        3,
        **{"gpustack.model_id": 42, "gpustack.request_id": _REQUEST},
    )
    engine = _span(reported, 2, 1, "llm_request", 101, 2)
    engine["resource"]["attributes"].extend(
        _attributes(**{"vllm.instrumenting_module_name": module})
    )
    detail = await get_request_trace(
        _client({"batches": [entry, engine]}), "http://tempo", 42, _TRACE, _REQUEST
    )
    assert detail.spans[1].service == service
    assert detail.spans[1].reported_service == raw


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, aiohttp.ClientConnectionError, TimeoutError])
async def test_unavailable_tempo_does_not_report_empty_results(failure):
    client = _client({}, status=503)
    if failure:
        client.http.get.side_effect = failure
    with pytest.raises(ServiceUnavailableException) as error:
        await get_request_trace(client, "http://tempo", 42, _TRACE, None)
    assert error.value.status_code == 503
    assert error.value.details is None


@pytest.mark.asyncio
async def test_stream_error_preserves_the_committed_http_status():
    worker = _span(
        "gpustack.worker",
        2,
        1,
        "POST inference proxy",
        100,
        4,
        **{"gpustack.model_id": 42, "http.response.status_code": 200},
    )
    worker["scopeSpans"][0]["spans"][0]["status"] = {"code": "STATUS_CODE_ERROR"}
    gateway = _span(
        "gpustack.higress",
        1,
        None,
        "egress",
        99,
        6,
        **{"gpustack.request_id": _REQUEST, "http.status_code": "200"},
    )
    detail = await get_request_trace(
        _client({"batches": [worker, gateway]}), "http://tempo", 42, _TRACE, _REQUEST
    )
    assert detail.request.outcome == "error"
    assert detail.request.status_code == 200


def _sglang_thread_span(root, id, name, thread_label, *, error=False):
    root_span = root["scopeSpans"][0]["spans"][0]
    root_id = int.from_bytes(base64.b64decode(root_span["spanId"]), "big")
    service = next(
        attr["value"]["stringValue"]
        for attr in root["resource"]["attributes"]
        if attr["key"] == "service.name"
    )
    batch = _span(
        service,
        id,
        root_id,
        name,
        102,
        2,
        **{"thread_label": thread_label, "host_id": "node-1", "pid": 1234},
    )
    batch["resource"] = root["resource"]
    if error:
        batch["scopeSpans"][0]["spans"][0]["status"] = {"code": "STATUS_CODE_ERROR"}
    return batch


@pytest.mark.asyncio
@pytest.mark.parametrize("prefill_failed", [True, False])
async def test_in_stream_pd_engine_error_marks_outcome_as_error(prefill_failed):
    gateway = _span(
        "gpustack.higress",
        1,
        None,
        "egress",
        99,
        6,
        **{"gpustack.request_id": _REQUEST, "http.status_code": "200"},
    )
    worker = _span(
        "gpustack.worker",
        2,
        1,
        "POST inference proxy",
        100,
        5,
        **{"gpustack.model_id": 42, "http.response.status_code": 200},
    )
    prefill = _native_request("sglang.prefill", 3, 2, role="prefill")
    prefill_tok = _sglang_thread_span(
        prefill, 13, "Prefill Tokenizer", "Prefill Tokenizer"
    )
    prefill_sched = _sglang_thread_span(
        prefill,
        14,
        "Prefill Scheduler [TP 0]",
        "Prefill Scheduler",
        error=prefill_failed,
    )
    decode = _native_request("sglang.decode", 4, 2, role="decode")
    decode_tok = _sglang_thread_span(decode, 15, "Decode Tokenizer", "Decode Tokenizer")
    decode_sched = _sglang_thread_span(
        decode,
        16,
        "Decode Scheduler [TP 0]",
        "Decode Scheduler",
        error=True,
    )
    batches = [
        gateway,
        worker,
        prefill,
        prefill_tok,
        prefill_sched,
        decode,
        decode_tok,
        decode_sched,
    ]

    detail = await get_request_trace(
        _client({"batches": batches}), "http://tempo", 42, _TRACE, _REQUEST
    )
    assert detail.request.outcome == "error"
    assert detail.request.status_code == 200


@pytest.mark.asyncio
async def test_in_stream_sglang_non_pd_engine_error_marks_outcome_as_error():
    gateway = _span(
        "gpustack.higress",
        1,
        None,
        "egress",
        99,
        6,
        **{"gpustack.request_id": _REQUEST, "http.status_code": "200"},
    )
    worker = _span(
        "gpustack.worker",
        2,
        1,
        "POST inference proxy",
        100,
        5,
        **{"gpustack.model_id": 42, "http.response.status_code": 200},
    )
    req = _native_request("sglang", 3, 2, role="engine")
    tok = _sglang_thread_span(req, 13, "Tokenizer", "Tokenizer")
    sched = _sglang_thread_span(req, 14, "Scheduler [TP 0]", "Scheduler", error=True)
    batches = [gateway, worker, req, tok, sched]

    detail = await get_request_trace(
        _client({"batches": batches}), "http://tempo", 42, _TRACE, _REQUEST
    )
    row = detail.request
    assert row.outcome == "error"
    assert row.status_code == 200


@pytest.mark.asyncio
async def test_in_stream_vllm_engine_error_marks_outcome_as_error():
    gateway = _span(
        "gpustack.higress",
        1,
        None,
        "egress",
        99,
        6,
        **{"gpustack.request_id": _REQUEST, "http.status_code": "200"},
    )
    worker = _span(
        "gpustack.worker",
        2,
        1,
        "POST inference proxy",
        100,
        5,
        **{"gpustack.model_id": 42, "http.response.status_code": 200},
    )
    engine = _span("vllm", 3, 2, "llm_request", 101, 4)
    engine["scopeSpans"][0]["spans"][0]["status"] = {"code": "STATUS_CODE_ERROR"}
    batches = [gateway, worker, engine]

    detail = await get_request_trace(
        _client({"batches": batches}), "http://tempo", 42, _TRACE, _REQUEST
    )
    row = detail.request
    assert row.outcome == "error"
    assert row.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_mode", ["worker_attr", "gateway_499"])
async def test_cancelled_stream_with_engine_error_stays_cancelled(cancel_mode):
    gateway_attrs = {
        "gpustack.request_id": _REQUEST,
        "http.status_code": "499" if cancel_mode == "gateway_499" else "200",
    }
    worker_attrs = {"gpustack.model_id": 42, "http.response.status_code": 200}
    if cancel_mode == "worker_attr":
        worker_attrs["gpustack.cancelled"] = True
    gateway = _span("gpustack.higress", 1, None, "egress", 99, 6, **gateway_attrs)
    worker = _span(
        "gpustack.worker", 2, 1, "POST inference proxy", 100, 5, **worker_attrs
    )
    decode = _native_request("sglang.decode", 3, 2, role="decode")
    decode_sched = _sglang_thread_span(
        decode, 13, "Decode Scheduler [TP 0]", "Decode Scheduler", error=True
    )
    batches = [gateway, worker, decode, decode_sched]

    detail = await get_request_trace(
        _client({"batches": batches}), "http://tempo", 42, _TRACE, _REQUEST
    )
    assert detail.request.outcome == "cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["same_phase_retry", "platform_fallback", "platform_pre_header_fallback"]
)
async def test_retried_engine_error_with_successful_attempt_stays_success(mode):
    gateway = _span(
        "gpustack.higress",
        1,
        None,
        "egress",
        99,
        10,
        **{"gpustack.request_id": _REQUEST, "http.status_code": "200"},
    )
    if mode == "same_phase_retry":
        worker = _span(
            "gpustack.worker",
            2,
            1,
            "POST inference proxy",
            100,
            9,
            **{"gpustack.model_id": 42, "http.response.status_code": 200},
        )
        prefill_fail = _native_request("sglang.prefill", 3, 2, role="prefill")
        prefill_fail_tok = _sglang_thread_span(
            prefill_fail, 13, "Prefill Tokenizer", "Prefill Tokenizer"
        )
        prefill_fail_sched = _sglang_thread_span(
            prefill_fail,
            14,
            "Prefill Scheduler [TP 0]",
            "Prefill Scheduler",
            error=True,
        )
        prefill_ok = _native_request("sglang.prefill", 4, 2, role="prefill")
        prefill_ok_tok = _sglang_thread_span(
            prefill_ok, 15, "Prefill Tokenizer", "Prefill Tokenizer"
        )
        prefill_ok_sched = _sglang_thread_span(
            prefill_ok, 16, "Prefill Scheduler [TP 0]", "Prefill Scheduler"
        )
        decode_ok = _native_request("sglang.decode", 5, 2, role="decode")
        decode_ok_sched = _sglang_thread_span(
            decode_ok, 17, "Decode Scheduler [TP 0]", "Decode Scheduler"
        )
        batches = [
            gateway,
            worker,
            prefill_fail,
            prefill_fail_tok,
            prefill_fail_sched,
            prefill_ok,
            prefill_ok_tok,
            prefill_ok_sched,
            decode_ok,
            decode_ok_sched,
        ]
    elif mode == "platform_fallback":
        failed_worker = _span(
            "gpustack.worker",
            2,
            1,
            "POST inference proxy",
            100,
            2,
            **{"gpustack.model_id": 42, "http.response.status_code": 503},
        )
        failed_engine = _span("vllm", 3, 2, "llm_request", 100, 1)
        failed_engine["scopeSpans"][0]["spans"][0]["status"] = {
            "code": "STATUS_CODE_ERROR"
        }
        ok_worker = _span(
            "gpustack.worker",
            4,
            1,
            "POST inference proxy",
            103,
            5,
            **{"gpustack.model_id": 42, "http.response.status_code": 200},
        )
        batches = [gateway, failed_worker, failed_engine, ok_worker]
    else:
        failed_worker = _span(
            "gpustack.worker",
            2,
            1,
            "POST inference proxy",
            100,
            2,
            **{"gpustack.model_id": 42},
        )
        failed_worker["scopeSpans"][0]["spans"][0]["status"] = {
            "code": "STATUS_CODE_ERROR"
        }
        failed_req = _native_request("sglang", 3, 2, role="engine")
        failed_sched = _sglang_thread_span(
            failed_req, 13, "Scheduler [TP 0]", "Scheduler", error=True
        )
        ok_worker = _span(
            "gpustack.worker",
            4,
            1,
            "POST inference proxy",
            103,
            5,
            **{"gpustack.model_id": 42, "http.response.status_code": 200},
        )
        batches = [gateway, failed_worker, failed_req, failed_sched, ok_worker]

    detail = await get_request_trace(
        _client({"batches": batches}), "http://tempo", 42, _TRACE, _REQUEST
    )
    assert detail.request.outcome == "success"
    assert detail.request.status_code == 200


@pytest.mark.asyncio
async def test_internal_engine_subspan_error_without_request_root_error_stays_success():
    gateway = _span(
        "gpustack.higress",
        1,
        None,
        "egress",
        99,
        6,
        **{"gpustack.request_id": _REQUEST, "http.status_code": "200"},
    )
    worker = _span(
        "gpustack.worker",
        2,
        1,
        "POST inference proxy",
        100,
        5,
        **{"gpustack.model_id": 42, "http.response.status_code": 200},
    )
    prefill = _native_request("sglang.prefill", 3, 2, role="prefill")
    subspan = _span(
        "sglang.prefill",
        4,
        3,
        "Req bootstrap",
        101,
        1,
        **{
            "rid": "room",
            "module": "sglang::mooncake",
            "gen_ai.usage.prompt_tokens": 12,
        },
    )
    subspan["resource"] = prefill["resource"]
    subspan["scopeSpans"][0]["spans"][0]["status"] = {"code": "STATUS_CODE_ERROR"}
    batches = [gateway, worker, prefill, subspan]

    detail = await get_request_trace(
        _client({"batches": batches}), "http://tempo", 42, _TRACE, _REQUEST
    )
    assert detail.request.outcome == "success"
    assert detail.request.status_code == 200


@pytest.mark.asyncio
async def test_direct_trace_keeps_the_name_of_its_selected_engine():
    gateway = _span(
        "gpustack.higress",
        1,
        None,
        "router outbound|80||model-42-8.static egress",
        100,
        4,
        **{"gpustack.request_id": _REQUEST},
    )
    engine = _span("vllm", 2, 1, "llm_request", 101, 3)
    engine["resource"]["attributes"].extend(
        _attributes(
            **{
                "gpustack.engine_instance_id": "8",
                "gpustack.engine_instance_name": "removed-8",
            }
        )
    )
    other = _span("vllm", 3, 1, "llm_request", 101, 3)
    other["resource"]["attributes"].extend(
        _attributes(
            **{
                "gpustack.engine_instance_id": "90",
                "gpustack.engine_instance_name": "unrelated",
            }
        )
    )

    detail = await get_request_trace(
        _client({"batches": [gateway, engine, other]}),
        "http://tempo",
        42,
        _TRACE,
        _REQUEST,
    )

    assert detail.request.instance_id == 8
    assert detail.request.instance_name == "removed-8"


def _native_request(service, id, parent=None, *, role="engine", model_id=42):
    name = "llm_request"
    attrs = {"gen_ai.usage.prompt_tokens": 21}
    if service.startswith("sglang"):
        phase = role if role in ("prefill", "decode") else ""
        name = f"{phase} Req aaaaaaaa"
        attrs = {"rid": "aaaaaaab1234", "module": "sglang::request"}
    if role == "router":
        name = "POST /v1/chat/completions"
        attrs = {
            "http.request.method": "POST",
            "url.path": "/v1/chat/completions",
            "http.response.status_code": 200,
        }
    batch = _span(service, id, parent, name, 102, 2, **attrs)
    batch["resource"]["attributes"].extend(
        _attributes(
            **{
                "gpustack.model_id": str(model_id),
                "gpustack.engine_role": role,
                "gpustack.engine_instance_id": str(id + 10),
                "gpustack.engine_instance_name": f"removed-instance-{id}",
            }
        )
    )
    if role == "router":
        batch["scopeSpans"][0]["spans"][0]["kind"] = "SPAN_KIND_SERVER"
    return batch


@pytest.mark.asyncio
@pytest.mark.parametrize("service", ["vllm", "sglang"])
async def test_direct_engine_trace_selects_the_native_entry(service):
    engine = _native_request(service, 2, 1)
    upstream = _span("test-client", 1, None, "client call", 100, 5)
    phase = _span(service, 3, 2, "tokenize", 102, 1)
    # Workload resource attributes also appear on internal stages.
    phase["resource"] = engine["resource"]
    internal = _span(
        service,
        4,
        None,
        " Req bootstrap",
        103,
        1,
        rid="room",
        module="sglang::mooncake",
    )
    internal["resource"] = engine["resource"]
    batches = [upstream, engine, phase, internal]
    detail = await get_request_trace(
        _client({"batches": batches}), "http://tempo", 42, _TRACE, None
    )
    row = detail.request
    assert row.instance_id == 12
    assert row.request_id is None
    assert row.entry_span_id == "0000000000000002"
    assert row.observation_source == "engine"
    assert row.instance_name == "removed-instance-2"
    assert row.status_code is None
    assert row.outcome == "unknown"
    assert row.request_metrics is None
    assert row.has_engine
    assert row.duration_ms == 2000
    assert [span.id for span in detail.spans] == [
        "0000000000000002",
        "0000000000000003",
    ]


@pytest.mark.asyncio
async def test_router_and_platform_requests_do_not_duplicate_engine_entries():
    router = _native_request("vllm-router", 2, 1, role="router")
    dispatch = _span("vllm-router", 3, 2, "POST /v1/chat/completions", 102, 2)
    dispatch["resource"] = router["resource"]
    engine = _native_request("vllm.decode", 4, 3, role="decode")
    batches = [engine, dispatch, router]
    row = (
        await get_request_trace(
            _client({"batches": batches}), "http://tempo", 42, _TRACE, None
        )
    ).request
    assert row.observation_source == "router"
    assert row.path == "/v1/chat/completions"
    assert row.status_code == 200
    assert row.has_engine
    platform = _span(
        "gpustack.worker",
        1,
        None,
        "POST inference proxy",
        100,
        4,
        **{"gpustack.model_id": 42, "gpustack.request_id": _REQUEST},
    )
    row = (
        await get_request_trace(
            _client({"batches": [platform, *batches]}),
            "http://tempo",
            42,
            _TRACE,
            _REQUEST,
        )
    ).request
    assert row.observation_source == "platform"
    assert row.request_id == _REQUEST
    assert row.duration_ms == 4000
    detail = await get_request_trace(
        _client({"batches": [platform, *batches]}),
        "http://tempo",
        42,
        _TRACE,
        None,
        "0000000000000002",
    )
    assert detail.request == row


@pytest.mark.asyncio
async def test_direct_pd_entries_share_a_trace_but_have_distinct_details():
    prefill = _native_request("sglang.prefill", 2, 1, role="prefill")
    decode = _native_request("sglang.decode", 3, 1, role="decode")
    foreign = _native_request("sglang", 4, model_id=43)
    batches = [prefill, decode, foreign]
    client = _client({"batches": batches})
    for entry, phase in [(2, "prefill"), (3, "decode")]:
        detail = await get_request_trace(
            client, "http://tempo", 42, _TRACE, None, f"{entry:016x}"
        )
        assert detail.request.engine_phase == phase
        assert len(detail.spans) == 1
        assert detail.spans[0].phase == phase
    assert (
        await get_request_trace(
            client, "http://tempo", 42, _TRACE, None, "0000000000000004"
        )
        is None
    )


@pytest.mark.asyncio
async def test_oversized_trace_detail_is_rejected(monkeypatch):
    monkeypatch.setattr(request_traces, "_MAX_RESPONSE_BYTES", 8)
    with pytest.raises(ServiceUnavailableException, match="too large"):
        await get_request_trace(
            _client({"batches": []}), "http://tempo", 42, _TRACE, None
        )


def test_public_inference_paths_cover_all_inference_router_post_routes():
    from gpustack.gateway.utils import openai_model_prefixes, anthropic_model_exact
    from gpustack.observability.tracing import PUBLIC_INFERENCE_PATHS
    from gpustack.routes.routes import inference_router

    router_post_paths = {
        route.path for route in inference_router.routes if "POST" in route.methods
    }
    declared_paths = {
        path
        for route in [*openai_model_prefixes, *anthropic_model_exact]
        for path in route.flattened_prefixes()
    }
    assert PUBLIC_INFERENCE_PATHS == declared_paths
    assert router_post_paths <= PUBLIC_INFERENCE_PATHS
    assert "/v1-openai/chat/completions" in PUBLIC_INFERENCE_PATHS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "/v1-openai/chat/completions",
        "/v2/rerank",
        "/v1/complete",
        "/v1/messages/count_tokens",
    ],
)
async def test_inference_paths_are_preserved_for_platform_and_router_spans(path):
    platform_span = _span(
        "gpustack.server",
        1,
        None,
        f"POST {path}",
        100,
        2,
        **{
            "gpustack.model_id": 42,
            "gpustack.model_instance_id": 7,
            "gpustack.request_id": _REQUEST,
            "http.route": path,
            "http.response.status_code": 200,
        },
    )
    router_span = {
        "resource": {
            "attributes": _attributes(
                **{
                    "service.name": "vllm-router",
                    "gpustack.model_id": "42",
                    "gpustack.engine_instance_id": "9",
                    "gpustack.engine_role": "router",
                }
            )
        },
        "scopeSpans": [
            {
                "spans": [
                    {
                        "spanId": base64.b64encode((2).to_bytes(8, "big")).decode(),
                        "name": f"POST {path}",
                        "kind": "SPAN_KIND_SERVER",
                        "startTimeUnixNano": str(105 * _NS),
                        "endTimeUnixNano": str(106 * _NS),
                        "attributes": _attributes(
                            **{
                                "http.request.method": "POST",
                                "url.path": path,
                                "http.response.status_code": 200,
                            }
                        ),
                    }
                ]
            }
        ],
    }
    client = _client({"batches": [platform_span, router_span]})
    for entry, source in [(1, "platform"), (2, "router")]:
        detail = await get_request_trace(
            client, "http://tempo", 42, _TRACE, None, f"{entry:016x}"
        )
        assert detail.request.observation_source == source
        assert detail.request.path == path


@pytest.mark.asyncio
async def test_detached_pd_router_subtrees_merge_into_platform_request():
    """When a router drops its entry middleware span on cold start, its client
    and engine spans reference a missing parent ID. Request grouping and detail
    projections must attach those subtrees to the aligned platform branch
    instead of splitting one request into separate detached engine rows."""
    platform = [
        _span(
            "gpustack.higress",
            1,
            None,
            "egress",
            100,
            6,
            **{
                "gpustack.request_id": _REQUEST,
                "http.method": "POST",
                "upstream_cluster": "outbound|80||model-42-19.static",
                "http.status_code": "200",
            },
        ),
        _span(
            "gpustack.higress",
            2,
            1,
            "router outbound|80||model-42-19.static egress",
            100,
            6,
            **{"gpustack.request_id": _REQUEST},
        ),
        _span(
            "gpustack.worker",
            3,
            2,
            "POST inference proxy",
            100,
            5,
            **{
                "gpustack.model_id": 42,
                "gpustack.model_instance_id": 19,
                "gpustack.request_id": _REQUEST,
                "http.route": "/v1/chat/completions",
            },
        ),
    ]
    router_resource = {
        "attributes": _attributes(
            **{
                "service.name": "vllm-router",
                "gpustack.model_id": "42",
                "gpustack.engine_role": "router",
                "gpustack.engine_instance_id": "19",
            }
        )
    }
    prefill_router = _span(
        "vllm-router",
        4,
        99,
        "POST /v1/chat/completions",
        101,
        2,
        **{"vllm.request_phase": "prefill"},
    )
    prefill_router["resource"] = router_resource
    prefill_engine = _span(
        "vllm.prefill",
        5,
        4,
        "llm_request",
        101,
        1,
        **{
            "gen_ai.usage.prompt_tokens": 18,
            "gen_ai.latency.time_in_model_prefill": 0.25,
        },
    )
    prefill_engine["resource"]["attributes"].extend(
        _attributes(
            **{
                "gpustack.model_id": "42",
                "gpustack.engine_role": "prefill",
                "gpustack.engine_instance_id": "20",
            }
        )
    )
    decode_router = _span(
        "vllm-router",
        6,
        99,
        "POST /v1/chat/completions",
        103,
        2,
        **{"vllm.request_phase": "decode"},
    )
    decode_router["resource"] = router_resource
    decode_engine = _span(
        "vllm.decode",
        7,
        6,
        "llm_request",
        103,
        2,
        **{
            "gen_ai.usage.completion_tokens": 11,
            "gen_ai.latency.time_in_model_decode": 0.5,
            "gen_ai.latency.time_to_first_token": 0.1,
        },
    )
    decode_engine["resource"]["attributes"].extend(
        _attributes(
            **{
                "gpustack.model_id": "42",
                "gpustack.engine_role": "decode",
                "gpustack.engine_instance_id": "21",
            }
        )
    )
    batches = [
        *platform,
        prefill_router,
        prefill_engine,
        decode_router,
        decode_engine,
    ]
    grouped = request_traces._requests(
        request_traces._detail_spans({"batches": batches}), 42
    )
    assert len(grouped) == 1
    row = request_traces._summarize(_TRACE, *grouped[0])
    assert row.observation_source == "platform"
    assert row.request_id == _REQUEST
    assert row.outcome == "success"
    assert row.has_engine is True
    assert row.engine_by_phase is not None
    assert row.engine_by_phase.prefill.prefill_ms == 250
    assert row.engine_by_phase.prefill.input_tokens == 18
    assert row.engine_by_phase.decode.decode_ms == 500
    assert row.engine_by_phase.decode.output_tokens == 11

    detail = await get_request_trace(
        _client({"batches": batches}), "http://tempo", 42, _TRACE, _REQUEST
    )
    assert detail is not None
    assert detail.span_count == 7
    assert {int(span.id, 16) for span in detail.spans} == {1, 2, 3, 4, 5, 6, 7}
    assert detail.request == row

    scoped = await get_request_trace(
        _client({"batches": batches}),
        "http://tempo",
        42,
        _TRACE,
        _REQUEST,
        entry_span_id=f"{1:016x}",
        scope="platform",
    )
    assert scoped is not None
    assert scoped.span_count == 7
    assert {int(span.id, 16) for span in scoped.spans} == {1, 2, 3, 4, 5, 6, 7}
    assert scoped.request.observation_source == "platform"
    assert scoped.request.outcome == "success"
    assert scoped.request.has_engine is True
    assert scoped.request.engine_by_phase is not None
    assert scoped.request.engine_by_phase.prefill.prefill_ms == 250
    assert scoped.request.engine_by_phase.prefill.input_tokens == 18
    assert scoped.request.engine_by_phase.decode.decode_ms == 500
    assert scoped.request.engine_by_phase.decode.output_tokens == 11


@pytest.mark.asyncio
async def test_detached_subtrees_align_by_start_and_skip_foreign_or_unaligned():
    """Start-time alignment attaches a detached router subtree (even with an
    inflated router end timestamp) to the first sequential request only, while
    ignoring foreign-model spans and leaving non-overlapping subtrees separate."""
    first = _span(
        "gpustack.higress",
        1,
        None,
        "egress",
        100,
        4,
        **{
            "http.method": "POST",
            "upstream_cluster": "outbound|80||model-42-19.static",
            "gpustack.request_id": _REQUEST,
            "http.status_code": 200,
        },
    )
    second = _span(
        "gpustack.higress",
        2,
        None,
        "egress",
        120,
        4,
        **{
            "http.method": "POST",
            "upstream_cluster": "outbound|80||model-42-19.static",
            "gpustack.request_id": _OTHER_REQUEST,
            "http.status_code": 200,
        },
    )
    # Detached router span starts inside the first request but closes late,
    # overlapping the second request's window.
    inflated_router = _span(
        "vllm-router",
        3,
        99,
        "POST /v1/chat/completions",
        101,
        40,
        **{"vllm.request_phase": "decode"},
    )
    inflated_router["resource"]["attributes"].extend(
        _attributes(
            **{
                "gpustack.model_id": "42",
                "gpustack.engine_role": "router",
                "gpustack.engine_instance_id": "19",
            }
        )
    )
    attached_engine = _span(
        "vllm.decode",
        4,
        3,
        "llm_request",
        101,
        2,
        **{"gen_ai.usage.completion_tokens": 9},
    )
    attached_engine["resource"]["attributes"].extend(
        _attributes(
            **{
                "gpustack.model_id": "42",
                "gpustack.engine_role": "decode",
                "gpustack.engine_instance_id": "21",
            }
        )
    )
    # Foreign model span inside the first window must never merge.
    foreign_engine = _native_request("vllm", 5, 99, model_id=43)
    # Non-overlapping detached span for the same model stays a separate row.
    unaligned_engine = _span(
        "vllm.decode",
        6,
        98,
        "llm_request",
        180,
        2,
        **{"gen_ai.usage.completion_tokens": 4},
    )
    unaligned_engine["resource"]["attributes"].extend(
        _attributes(
            **{
                "gpustack.model_id": "42",
                "gpustack.engine_role": "decode",
                "gpustack.engine_instance_id": "21",
            }
        )
    )
    batches = [
        first,
        second,
        inflated_router,
        attached_engine,
        foreign_engine,
        unaligned_engine,
    ]
    grouped = request_traces._requests(
        request_traces._detail_spans({"batches": batches}), 42
    )
    rows = [request_traces._summarize(_TRACE, *item) for item in grouped]
    by_req = {row.request_id: row for row in rows}
    assert len(rows) == 3
    assert by_req[_REQUEST].has_engine is True
    assert by_req[_REQUEST].engine.output_tokens == 9
    assert by_req[_OTHER_REQUEST].has_engine is False
    assert by_req[None].observation_source == "engine"
    assert by_req[None].engine.output_tokens == 4

    first_detail = await get_request_trace(
        _client({"batches": batches}),
        "http://tempo",
        42,
        _TRACE,
        _REQUEST,
        entry_span_id=f"{1:016x}",
        scope="platform",
    )
    assert first_detail is not None
    assert first_detail.request.has_engine is True
    assert first_detail.request.engine.output_tokens == 9

    second_detail = await get_request_trace(
        _client({"batches": batches}),
        "http://tempo",
        42,
        _TRACE,
        _OTHER_REQUEST,
        entry_span_id=f"{2:016x}",
        scope="platform",
    )
    assert second_detail is not None
    assert second_detail.request.has_engine is False
