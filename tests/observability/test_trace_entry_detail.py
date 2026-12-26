import pytest

from gpustack.observability.request_traces import TracePagePosition, get_request_trace
from gpustack.observability.trace_search import search_trace_entries
from tests.observability.test_tempo_request_traces import (
    _REQUEST,
    _TRACE,
    _attributes,
    _client,
    _native_request,
    _span,
    _tempo_client,
)

_GATEWAY_SPAN_NAME = "model-2-8.static:80/(v1)(-openai)?(/chat/completions.*).*"


def _gateway(id, parent, cluster, status, *, flags="-", method=True):
    attrs = {
        "upstream_cluster": cluster,
        "http.status_code": status,
        "response_flags": flags,
        "gpustack.request_id": _REQUEST,
    }
    if method:
        attrs["http.method"] = "POST"
    return _span(
        "gpustack.higress",
        id,
        parent,
        _GATEWAY_SPAN_NAME if method else f"router {cluster} egress",
        100 + id,
        2,
        **attrs,
    )


async def _detail(client, model, entry, scope):
    return await get_request_trace(
        client, "http://tempo", model, _TRACE, None, f"{entry:016x}", scope=scope
    )


def _span_ids(detail):
    return [int(span.id, 16) for span in detail.spans]


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "code"), [("0", 0), ("200", 200)])
async def test_platform_detail_uses_fallback_target_and_disconnect(status, code):
    primary = _gateway(1, None, "outbound|80||model-2-8.static", "400")
    fallback = _gateway(2, 1, "outbound|80||model-1-12-dp0.dns", status, flags="UT, DC")
    dispatch = _gateway(3, 2, "outbound|80||model-1-12-dp0.dns", "499", method=False)
    terminal = _gateway(4, 2, "inbound|80||", "503")
    foreign = _gateway(5, 2, "outbound|80||model-2-8.static", "400", method=False)
    client = _client({"batches": [dispatch, primary, fallback, terminal, foreign]})

    detail = await _detail(client, 1, 2, "platform")
    assert detail.request.entry_span_id == "0000000000000002"
    assert detail.request.request_id == _REQUEST
    assert detail.request.instance_id == 12
    assert detail.request.outcome == "cancelled"
    assert detail.request.status_code == code
    assert detail.request.response_flags == "UT, DC"
    assert not detail.request.usage_ambiguous
    assert _span_ids(detail) == [2, 3]
    assert detail.spans[0].parent_id is None
    assert detail.spans[0].name == "Higress inference"
    detail = await _detail(client, 2, 1, "platform")
    assert detail.request.status_code == 400
    assert not detail.request.usage_ambiguous
    assert detail.spans[0].name == _GATEWAY_SPAN_NAME
    assert await _detail(client, 2, 2, "platform") is None
    assert await _detail(client, 1, 3, "platform") is None
    assert await _detail(client, 1, 4, "platform") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("served", [True, False])
async def test_platform_detail_of_a_request_that_waited(served):
    """The gateway sent it to the Server, which found the replica later."""
    cluster = "outbound|80||model-1-0.static"
    status = 200 if served else 503
    ingress = _gateway(1, None, cluster, str(status))
    dispatch = _gateway(2, 1, cluster, str(status), method=False)
    held = _span(
        "gpustack.server",
        3,
        2,
        "POST cold start entry",
        103,
        2,
        **{"gpustack.model_id": 1, "http.response.status_code": status},
    )
    spans = [ingress, dispatch, held]
    if served:
        target = {"gpustack.model_id": 1, "gpustack.model_instance_id": 12}
        name = "POST inference proxy"
        spans.append(_span("gpustack.worker", 4, 3, name, 104, 1, **target))
    client = _client({"batches": spans})

    detail = await _detail(client, 1, 1, "platform")
    assert _span_ids(detail) == list(range(1, len(spans) + 1))
    assert detail.request.instance_id == (12 if served else None)
    assert detail.request.outcome == ("success" if served else "error")
    assert not detail.request.usage_ambiguous
    assert await _detail(client, 1, 3, "platform") is None


@pytest.mark.asyncio
async def test_platform_detail_keeps_higress_dispatch_with_post_method_and_engine():
    cluster = "outbound|80||model-42-8.static"
    ingress = _gateway(1, None, cluster, "200")
    dispatch = _gateway(2, 1, cluster, "200")
    dispatch["scopeSpans"][0]["spans"][0]["name"] = f"router {cluster} egress"
    engine = _native_request("vllm", 3, 2)
    client = _client({"batches": [ingress, dispatch, engine]})

    detail = await _detail(client, 42, 1, "platform")

    assert _span_ids(detail) == [1, 2, 3]
    assert detail.request.has_engine
    assert not detail.request.usage_ambiguous
    assert await _detail(client, 42, 2, "platform") is None


@pytest.mark.asyncio
async def test_detail_separates_same_model_entries_with_a_shared_request_id():
    first_target = "outbound|80||model-1-12.static"
    second_target = "outbound|80||model-1-13-w1.dns"
    first = _gateway(1, None, first_target, "200")
    failed_attempt = _gateway(2, 1, first_target, "504", method=False)
    successful_retry = _gateway(3, 1, first_target, "200", method=False)
    second = _gateway(4, 1, second_target, "400")
    second_dispatch = _gateway(5, 4, second_target, "400", method=False)
    client = _client(
        {"batches": [second_dispatch, second, failed_attempt, successful_retry, first]}
    )

    detail = await _detail(client, 1, 1, "platform")
    assert detail.request.outcome == "success"
    assert detail.request.instance_id == 12
    assert detail.request.usage_ambiguous
    assert _span_ids(detail) == [1, 2, 3]
    detail = await _detail(client, 1, 4, "platform")
    assert detail.request.outcome == "error"
    assert detail.request.instance_id == 13
    assert detail.request.usage_ambiguous
    assert _span_ids(detail) == [4, 5]


@pytest.mark.asyncio
async def test_native_details_choose_exact_entry_under_platform():
    gateway = _gateway(1, None, "outbound|80||model-42-12.static", "200")
    router = _native_request("vllm-router", 2, 1, role="router")
    router["scopeSpans"][0]["spans"][0]["attributes"] += _attributes(
        request_id="router-request", response_flags="DC, UT"
    )
    dispatch = _native_request("vllm-router", 3, 2, role="router")
    dispatch["scopeSpans"][0]["spans"][0]["kind"] = "SPAN_KIND_CLIENT"
    prefill = _native_request("sglang.prefill", 4, 3, role="prefill")
    decode = _native_request("vllm.decode", 5, 3, role="decode")
    foreign = _native_request("vllm", 6, 3, model_id=43)
    foreign_partial = _native_request("vllm", 7, 3, model_id=43)
    foreign_partial["resource"]["attributes"] = [
        attr
        for attr in foreign_partial["resource"]["attributes"]
        if attr["key"] != "gpustack.engine_instance_id"
    ]
    client = _client(
        {
            "batches": [
                prefill,
                router,
                foreign,
                dispatch,
                gateway,
                decode,
                foreign_partial,
            ]
        }
    )

    legacy = await _detail(client, 42, 2, None)
    assert legacy.request.entry_span_id == "0000000000000001"

    detail = await _detail(client, 42, 2, "router")
    assert detail.request.entry_span_id == "0000000000000002"
    assert detail.request.observation_source == "router"
    assert detail.request.request_id == "router-request"
    assert detail.request.instance_id == 12
    assert detail.request.status_code == 200
    assert detail.request.response_flags == "DC, UT"
    assert detail.request.outcome == "cancelled"
    assert _span_ids(detail) == [2, 3, 4, 5]

    detail = await _detail(client, 42, 4, "engine")
    assert detail.request.engine_phase == "prefill"
    assert detail.request.request_id == "aaaaaaab1234"
    assert _span_ids(detail) == [4]
    detail = await _detail(client, 42, 5, "engine")
    assert detail.request.engine_phase == "decode"
    assert _span_ids(detail) == [5]

    assert await _detail(client, 42, 3, "router") is None
    assert await _detail(client, 42, 4, "router") is None
    assert await _detail(client, 42, 6, "engine") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("service", "module", "model_id", "path", "observed_by", "expected_path"),
    [
        (
            None,
            "vllm.engine",
            42,
            "/v1/chat/completions",
            "vllm",
            "/v1/chat/completions",
        ),
        ("unknown_service:python", "vllm.engine", 42, "/internal", "vllm", None),
        ("unknown_service", "vllm.engine", 42, None, "vllm", None),
        (
            "custom-engine",
            "vllm.engine",
            42,
            "/v1/chat/completions?secret=token",
            "custom-engine",
            None,
        ),
        (None, "other.engine", 42, None, None, None),
        (None, "vllm.engine", 43, None, None, None),
        ("gpustack.server", "vllm.engine", 42, None, None, None),
    ],
)
async def test_engine_search_and_detail_share_vllm_service_and_path(
    service, module, model_id, path, observed_by, expected_path
):
    batch = _native_request("vllm", 2, model_id=model_id)
    resource = batch["resource"]["attributes"]
    resource[:] = [attr for attr in resource if attr["key"] != "service.name"]
    resource.extend(_attributes(**{"vllm.instrumenting_module_name": module}))
    if service is not None:
        resource.extend(_attributes(**{"service.name": service}))
    span = batch["scopeSpans"][0]["spans"][0]
    if path is not None:
        span["attributes"].extend(_attributes(**{"http.route": path}))
    search_span = {
        "spanID": span["spanId"],
        "name": span["name"],
        "startTimeUnixNano": span["startTimeUnixNano"],
        "durationNanos": "2000000000",
        "attributes": [*resource, *span["attributes"]],
    }
    traces = [{"traceID": _TRACE, "spanSets": [{"spans": [search_span], "matched": 1}]}]
    client = _tempo_client(traces, {_TRACE: [batch]})

    page = await search_trace_entries(
        client,
        "http://tempo",
        42,
        position=TracePagePosition(start=90, end=110, before=110),
        page_size=10,
        scope="engine",
        instance_id=None,
        identifier=None,
        http_status=None,
    )
    detail = await _detail(client, 42, 2, "engine")

    if observed_by is None:
        assert page.items == []
        assert detail is None
    else:
        (row,) = page.items
        assert row.entry_span_id == detail.request.entry_span_id
        assert row.observed_by == detail.request.observed_by == observed_by
        assert row.path == detail.request.path == expected_path
    query = client.http.get.call_args_list[0].kwargs["params"]["q"]
    assert "resource.vllm.instrumenting_module_name" in query


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_platform_detail_accepts_server_ingress_without_higress(cancelled):
    server = _span(
        "gpustack.server",
        1,
        None,
        "POST /v1/chat/completions",
        100,
        5,
        **{
            "http.request.method": "POST",
            "http.route": "/v1/chat/completions",
            "http.response.status_code": 200,
            "gpustack.request_id": _REQUEST,
            "gpustack.model_id": 42,
            "gpustack.cancelled": cancelled,
        },
    )
    server["scopeSpans"][0]["spans"][0]["kind"] = "SPAN_KIND_SERVER"
    engine = _native_request("vllm", 2, 1)
    client = _client({"batches": [server, engine]})

    detail = await _detail(client, 42, 1, "platform")
    assert detail.request.path == "/v1/chat/completions"
    assert detail.request.status_code == 200
    assert detail.request.response_flags == ("DC" if cancelled else None)
    assert detail.request.outcome == ("cancelled" if cancelled else "success")
    assert detail.request.has_engine
    assert _span_ids(detail) == [1, 2]
    assert await _detail(client, 43, 1, "platform") is None
    assert (
        await get_request_trace(
            client, "http://tempo", 42, _TRACE, None, scope="platform"
        )
        is None
    )
