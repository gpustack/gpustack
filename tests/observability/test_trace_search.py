import asyncio
import base64
import re
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.observability import request_traces, trace_search
from gpustack.observability.request_traces import (
    TempoQueryClient,
    TracePagePosition,
    _Span,
)
from gpustack.observability.trace_search import (
    NATIVE_FIELDS,
    PLATFORM_FIELDS,
    _entry_row,
    matches_http_status,
    native_predicate,
    platform_predicate,
    search_trace_entries,
)

TRACE_ID = "7aa51dd6415cde19d997cb2e027d8719"
_CHAT = "/v1/chat/completions"


@pytest.fixture
def gateway_span():
    return _Span(
        id="d80f7644cbfb8d6f",
        parent_id=None,
        name="POST model-2-8.static",
        service="gpustack.higress",
        start=1_766_000_000_123_456_789,
        duration=12_345_678,
        status="unset",
        attrs={
            "gpustack.request_id": "252f03fc-acf2-9742-ab13-fdc2ac89d6ef",
            "http.method": "POST",
            "upstream_cluster": "outbound|80||model-1-12.static",
            "http.status_code": "200",
        },
        kind="client",
    )


def test_platform_predicate_keeps_attribution_on_one_span():
    predicate = platform_predicate(1, 12, "4xx")

    assert "{" not in predicate
    assert 'resource.service.name="gpustack.higress"' in predicate
    assert 'span.http.method="POST"' in predicate
    assert 'span.gpustack.request_id=~".+"' in predicate
    assert 'span.upstream_cluster=~"^outbound' in predicate
    assert "model-1-12(-dp[0-9]+|-w[0-9]+)?[.](static|dns)$" in predicate
    assert 'span.http.status_code=~"^0*4[0-9][0-9]$"' in predicate
    assert 'resource.service.name="gpustack.server"&&span:kind=server' in predicate
    assert "span.http.route!=nil" in predicate
    assert "span.gpustack.model_id=1&&span.gpustack.model_instance_id=12" in predicate
    assert (
        "span.http.response.status_code>=400&&span.http.response.status_code<500"
        in predicate
    )


def test_platform_predicate_reads_zero_and_disconnected_status():
    unfiltered = platform_predicate(1, None, None)
    assert 'span.http.status_code=~"^(0+|0*[1-5][0-9][0-9])$"' in unfiltered
    disconnected = platform_predicate(1, None, "disconnected")
    assert 'span.response_flags=~"(^|.*,)' in disconnected
    assert "span.gpustack.cancelled=true" in disconnected


@pytest.mark.parametrize("http_status", [None, "2xx", "disconnected"])
def test_gateway_status_comes_from_a_string_predicate_only(http_status):
    predicate = platform_predicate(1, None, http_status)

    assert "span.http.status_code" not in PLATFORM_FIELDS
    assert predicate.count("span.http.status_code") == 1
    assert 'span.http.status_code=~"' in predicate


@pytest.mark.parametrize(
    "target",
    [
        "outbound|80||model-1-12.static",
        "outbound|9123||model-1-12.dns",
        "outbound|80||model-1-12-dp0.static",
        "outbound|9123||model-1-12-w10.dns",
    ],
)
def test_platform_row_uses_cluster_for_fallback_and_projects_entry(
    gateway_span, target
):
    span = replace(
        gateway_span,
        attrs={
            **gateway_span.attrs,
            "upstream_cluster": target,
            "http.url": "https://example.com/v1/completions?api_key=secret",
            "url.path": "/v1/completions?api_key=secret",
            "http.route": "/internal/inference",
        },
    )

    assert _entry_row("platform", TRACE_ID, span, 2) is None
    row = _entry_row("platform", TRACE_ID, span, 1)
    assert row is not None
    assert row.trace_id == TRACE_ID
    assert row.entry_span_id == gateway_span.id
    assert row.request_id == span.request_id
    assert row.instance_id == 12
    assert row.started_at_ms == 1_766_000_000_123
    assert row.duration_ms == 12.345678
    assert row.status_code == 200
    assert row.path is None
    assert row.outcome is None
    assert row.has_engine is None


@pytest.mark.parametrize(
    "attrs",
    [
        {"upstream_cluster": None},
        {"upstream_cluster": "outbound|80||"},
        {"upstream_cluster": "outbound|80||model-10-12.static"},
        {"upstream_cluster": "outbound|80||model-1-12.static.other"},
        {"upstream_cluster": "outbound|80||model-1-12-dp0-w0.static"},
        {"upstream_cluster": "outbound|80||model-0-12.static"},
        {"upstream_cluster": "outbound|80||model-1-0-dp0.static"},
        {"upstream_cluster": "outbound|80||model-1-01.static"},
        {"http.method": None},
        {"http.method": "GET"},
        {"http.status_code": None, "response_flags": "DC"},
        {"http.status_code": "not an HTTP status"},
        {"gpustack.request_id": ""},
    ],
)
def test_platform_row_requires_managed_inference_entry(gateway_span, attrs):
    span = replace(gateway_span, attrs={**gateway_span.attrs, **attrs})
    assert _entry_row("platform", TRACE_ID, span, 1) is None


@pytest.mark.parametrize(
    ("status", "flags", "code", "filters"),
    [
        ("0", "DC", 0, {"disconnected"}),
        (0, "DC", 0, {"disconnected"}),
        ("200", "DC, UT", 200, {"2xx", "disconnected"}),
        ("302", "-", 302, {"3xx"}),
        ("499", "-", 499, {"4xx"}),
        ("504", "URX,UT", 504, {"5xx"}),
        ("200", "DCX,UT", 200, {"2xx"}),
    ],
)
def test_platform_row_keeps_http_status_and_disconnect_independent(
    gateway_span, status, flags, code, filters
):
    span = replace(
        gateway_span,
        attrs={
            **gateway_span.attrs,
            "http.status_code": status,
            "response_flags": flags,
        },
    )

    row = _entry_row("platform", TRACE_ID, span, 1)
    assert row is not None
    assert row.status_code == code
    assert row.response_flags == flags
    assert {
        criteria
        for criteria in ("2xx", "3xx", "4xx", "5xx", "disconnected")
        if matches_http_status(row, criteria)
    } == filters


@pytest.mark.parametrize("cluster", ["model-1-0.static", "model-1-0.dns"])
@pytest.mark.parametrize("status", ["200", "503"])
def test_a_request_that_waited_is_listed_once_without_an_instance(
    gateway_span, cluster, status
):
    """The Server that held it adds a span of its own, which is no other request."""
    attrs = {"upstream_cluster": f"outbound|80||{cluster}", "http.status_code": status}
    entry = replace(gateway_span, attrs={**gateway_span.attrs, **attrs})
    held = replace(
        gateway_span,
        id="0000000000000009",
        parent_id=entry.id,
        name="POST cold start entry",
        service="gpustack.server",
        kind="server",
        attrs={
            "http.request.method": "POST",
            "gpustack.model_id": 1,
            "http.response.status_code": int(status),
        },
    )
    rows = [_entry_row("platform", TRACE_ID, span, 1) for span in (entry, held)]
    assert rows[1] is None
    assert rows[0].entry_span_id == entry.id
    assert rows[0].status_code == int(status)
    assert (rows[0].instance_id, rows[0].instance_name) == (None, None)


def test_platform_row_accepts_public_server_entry_only(gateway_span):
    span = replace(
        gateway_span,
        name="POST /v1/chat/completions",
        service="gpustack.server",
        kind="server",
        attrs={
            "gpustack.request_id": "native-request",
            "gpustack.model_id": 1,
            "gpustack.model_instance_id": 12,
            "gpustack.model_instance_name": "instance-name",
            "gpustack.cancelled": True,
            "gpustack.stream": True,
            "http.request.method": "POST",
            "http.route": "/v1/chat/completions",
            "http.response.status_code": 200,
        },
    )

    row = _entry_row("platform", TRACE_ID, span, 1)
    assert row is not None
    assert row.path == "/v1/chat/completions"
    assert row.instance_id == 12
    assert row.instance_name == "instance-name"
    assert row.stream is True
    assert row.status_code == 200
    assert matches_http_status(row, "disconnected")
    assert _entry_row("platform", TRACE_ID, span, 10) is None
    assert (
        _entry_row("platform", TRACE_ID, replace(span, service="gpustack.worker"), 1)
        is None
    )
    assert _entry_row("platform", TRACE_ID, replace(span, kind="client"), 1) is None
    assert (
        _entry_row(
            "platform",
            TRACE_ID,
            replace(span, attrs={**span.attrs, "http.route": "/internal/benchmark"}),
            1,
        )
        is None
    )


def _observation(role, name, *, attrs=None, **overrides):
    span = _Span(
        id="0000000000000002",
        parent_id="0000000000000001",
        service="custom-native-service",
        name=name,
        start=1_123_456_789,
        duration=12_345_000,
        status="unset",
        attrs=attrs or {},
        resource={
            "gpustack.model_id": "42",
            "gpustack.engine_instance_id": "8",
            "gpustack.engine_instance_name": "historic-instance",
            "gpustack.engine_role": role,
        },
    )
    return replace(span, **overrides)


def _router(**overrides):
    return replace(
        _observation(
            "router",
            f"POST {_CHAT}",
            kind="server",
            attrs={
                "http.request.method": "POST",
                "http.route": _CHAT,
                "http.response.status_code": 200,
                "request_id": "router-id",
            },
        ),
        **overrides,
    )


def test_router_predicate_constrains_identity_ingress_and_http_status():
    predicate = native_predicate("router", 42, 8, "2xx")

    assert (
        '(resource.gpustack.model_id="42"||resource.gpustack.model_id=42)' in predicate
    )
    assert (
        '(resource.gpustack.engine_instance_id="8"||'
        "resource.gpustack.engine_instance_id=8)" in predicate
    )
    assert 'resource.gpustack.engine_role="router"&&span:kind=server' in predicate
    assert 'span.http.request.method="POST"' in predicate
    assert "(span.http.route!=nil||span.url.path!=nil)" in predicate
    assert "span.http.response.status_code>=200" in predicate
    assert "span.http.response.status_code<300" in predicate
    assert 'span.http.response.status_code=~"0*2[0-9][0-9]"' in predicate
    assert "span:kind" in NATIVE_FIELDS


def test_engine_predicate_constrains_managed_request_signatures():
    predicate = native_predicate("engine", 42, None, None)

    assert 'resource.gpustack.engine_role=~"engine|prefill|decode"' in predicate
    assert "resource.gpustack.engine_instance_id>0" in predicate
    assert 'name="llm_request"' in predicate
    assert 'span.module="sglang::request"&&span.rid=~".+"' in predicate


def test_router_row_preserves_local_http_response_and_request_id():
    row = _entry_row("router", TRACE_ID, _router(), 42)

    assert row.trace_id == TRACE_ID
    assert row.entry_span_id == "0000000000000002"
    assert row.observation_source == "router"
    assert row.request_id == "router-id"
    assert row.path == _CHAT
    assert row.status_code == 200
    assert row.observed_by == "custom-native-service"
    assert row.started_at_ms == 1123
    assert row.duration_ms == 12.345
    assert row.instance_id == 8
    assert row.instance_name == "historic-instance"
    assert row.outcome is None
    assert row.has_engine is None


@pytest.mark.parametrize(
    ("status", "expected"), [(499, 499), ("499", 499), ("0499", 499), (0, None)]
)
def test_router_row_preserves_observed_http_status(status, expected):
    span = _router(
        attrs={
            "http.request.method": "POST",
            "url.path": _CHAT,
            "http.response.status_code": status,
            "response_flags": "DC,UT",
        }
    )

    row = _entry_row("router", TRACE_ID, span, 42)

    assert row.path == _CHAT
    assert row.status_code == expected
    assert row.response_flags == "DC,UT"


@pytest.mark.parametrize(
    ("changes", "attrs"),
    [
        ({"kind": "client"}, {}),
        ({"service": "gpustack.server"}, {}),
        ({"service": ""}, {}),
        ({}, {"http.route": "/workers"}),
        ({}, {"http.route": f"{_CHAT}?secret=token"}),
        ({}, {"http.request.method": "GET"}),
    ],
)
def test_router_row_rejects_non_ingress(changes, attrs):
    router = _router()
    span = replace(router, **changes, attrs={**router.attrs, **attrs})

    assert _entry_row("router", TRACE_ID, span, 42) is None


@pytest.mark.parametrize(
    ("role", "name", "attrs", "request_id"),
    [
        ("prefill", "llm_request", {"gen_ai.request.id": "native"}, "native"),
        (
            "decode",
            "decode Req abcd",
            {
                "module": "sglang::request",
                "rid": "short-rid",
                "gen_ai.request.id": "long-rid",
            },
            "short-rid",
        ),
        ("engine", "llm_request", {}, None),
    ],
)
def test_engine_row_retains_its_own_pd_phase_and_request_id(
    role, name, attrs, request_id
):
    span = _observation(
        role,
        name,
        attrs={**attrs, "http.response.status_code": 200},
    )

    row = _entry_row("engine", TRACE_ID, span, 42)

    assert row.observation_source == "engine"
    assert row.engine_phase == (role if role in ("prefill", "decode") else None)
    assert row.request_id == request_id
    assert row.status_code is None
    assert row.response_flags is None
    assert row.has_engine is None
    assert row.outcome is None


@pytest.mark.parametrize(
    ("name", "attrs"),
    [
        ("tokenize", {"rid": "short-rid"}),
        ("decode Req room", {"module": "sglang::mooncake", "rid": "room"}),
        ("decode Req ", {"module": "sglang::request", "rid": ""}),
        ("decode Req idle", {"module": "sglang::request", "rid": 123}),
    ],
)
def test_engine_row_rejects_internal_spans(name, attrs):
    span = _observation("decode", name, attrs=attrs)

    assert _entry_row("engine", TRACE_ID, span, 42) is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gpustack.model_id", "420"),
        ("gpustack.model_id", None),
        ("gpustack.engine_instance_id", "0"),
        ("gpustack.engine_instance_id", None),
        ("gpustack.engine_role", "router"),
        ("gpustack.engine_role", None),
    ],
)
def test_engine_row_rechecks_managed_resource_scope(key, value):
    span = _observation("engine", "llm_request")
    span = replace(span, resource={**span.resource, key: value})

    assert _entry_row("engine", TRACE_ID, span, 42) is None


def _entry(
    number,
    *,
    model=42,
    instance=7,
    request_id="shared",
    status="200",
    start=100111000000,
):
    attrs = {
        "service.name": "gpustack.higress",
        "http.method": "POST",
        "gpustack.request_id": request_id,
        "upstream_cluster": f"outbound|80||model-{model}-{instance}.dns",
        "http.status_code": status,
        "response_flags": "DC" if status == "0" else "-",
    }
    return {
        "spanID": f"{number:016x}",
        "startTimeUnixNano": str(start),
        "durationNanos": "2300000",
        "attributes": [
            {"key": k, "value": {"stringValue": v}} for k, v in attrs.items()
        ],
    }


def _trace(trace_id, *spans, matched=None):
    return {
        "traceID": trace_id,
        "startTimeUnixNano": "100000000000",
        "spanSets": [{"spans": list(spans), "matched": matched or len(spans)}],
    }


def _grouped_trace(trace_id, *spans):
    trace = _trace(trace_id)
    trace["spanSets"] = [{"spans": [span], "matched": 1} for span in spans]
    return trace


def _client(*traces):
    client = TempoQueryClient(Mock())
    client.get_json = AsyncMock(return_value={"traces": list(traces)})
    return client


async def _page(
    client,
    cursor=None,
    page_size=10,
    q=None,
    instance=None,
    status=None,
    scope="platform",
):
    position = (
        TracePagePosition.model_validate_json(base64.urlsafe_b64decode(cursor))
        if cursor
        else TracePagePosition(start=90, end=110, before=110)
    )
    return await search_trace_entries(
        client,
        "http://tempo",
        42,
        position=position,
        page_size=page_size,
        identifier=q,
        instance_id=instance,
        scope=scope,
        http_status=status,
    )


@pytest.mark.asyncio
async def test_platform_search_only_reads_metadata_and_rechecks_each_entry():
    first = _entry(1, status="0")
    grouped = _grouped_trace("001a", first, _entry(2, model=420), _entry(3), first)
    client = _client()

    def search_fragments(url, params):
        # Tempo preserves separate entries when they form distinct groups.
        if " | by(span:id) | select(" in params["q"]:
            return {"traces": [grouped]}
        return {"traces": [_trace("001a", first)]}

    client.get_json.side_effect = search_fragments
    page = await _page(client)
    assert [(r.trace_id, r.entry_span_id, r.status_code) for r in page.items] == [
        ("1a", "0000000000000003", 200),
        ("1a", "0000000000000001", 0),
    ]
    assert all(r.outcome is None and r.has_engine is None for r in page.items)
    assert page.items[0].started_at_ms == 100111
    assert page.items[0].duration_ms == 2.3
    assert page.next_cursor is None
    client.get_json.assert_awaited_once()
    url, params = client.get_json.await_args.args
    assert url == "http://tempo/api/search"
    assert " | by(span:id) | select(span:id," in params["q"]
    assert "most_recent=true" in params["q"]


@pytest.mark.asyncio
async def test_platform_search_excludes_higress_dispatch_with_post_method():
    ingress = _entry(1)
    dispatch = _entry(2)
    dispatch["name"] = "router outbound|80||model-42-7.dns egress"
    client = _client(_grouped_trace("ab", ingress, dispatch))

    page = await _page(client)

    assert [row.entry_span_id for row in page.items] == [ingress["spanID"]]
    assert not page.items[0].usage_ambiguous
    assert page.next_cursor is None
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_same_second_and_partial_trace_use_only_search_across_pages():
    client = _client(
        _grouped_trace("b", _entry(1), _entry(2, start=100111000001)),
        _trace("a", _entry(4, start=100111000002)),
    )
    cursor = None
    for expected in (4, 2, 1):
        page = await _page(client, cursor, page_size=1)
        assert [r.entry_span_id for r in page.items] == [f"{expected:016x}"]
        cursor = page.next_cursor
    assert cursor is None
    assert {call.args[0] for call in client.get_json.await_args_list} == {
        "http://tempo/api/search"
    }


@pytest.fixture
def small_batches(monkeypatch):
    """Ask Tempo for no more than a page, so that a few traces fill a query."""
    monkeypatch.setattr(trace_search, "_SLICE_TRACES", (1, 1024))


def _block_client(*blocks):
    client = _client()
    fragments = []
    for block in blocks:
        metadata = []
        for trace in block:
            started = int(trace["startTimeUnixNano"])
            ended = max(
                int(span["startTimeUnixNano"]) + int(span["durationNanos"])
                for group in trace["spanSets"]
                for span in group["spans"]
            )
            metadata.append((started, ended, trace))
        fragments.append(
            (min(t[0] for t in metadata), max(t[1] for t in metadata), metadata)
        )

    def search(url, params):
        start, end = params["start"] * 10**9, params["end"] * 10**9
        overlapping = {}
        for block_start, block_end, block in fragments:
            if block_end < start or block_start > end:
                continue
            for started, ended, trace in block:
                if ended < start or started > end:
                    continue
                groups = trace["spanSets"]
                if "trace:duration>span:duration" in params["q"]:
                    groups = [
                        group
                        for group in groups
                        if any(
                            ended - started > int(span["durationNanos"])
                            for span in group["spans"]
                        )
                    ]
                if groups:
                    # Tempo merges the matching fragments before ranking traces.
                    combined = overlapping.setdefault(
                        trace["traceID"], {**trace, "spanSets": []}
                    )
                    combined["startTimeUnixNano"] = str(
                        min(started, int(combined["startTimeUnixNano"]))
                    )
                    combined["spanSets"].extend(groups)
        ordered = sorted(
            overlapping.values(),
            key=lambda trace: int(trace["startTimeUnixNano"]),
            reverse=True,
        )
        return {"traces": ordered[: params["limit"]]}

    client.get_json.side_effect = search
    return client


def _sliced_client(*traces):
    client = _client()

    def search(url, params):
        start, end = params["start"] * 10**9, params["end"] * 10**9
        overlapping = []
        for trace in traces:
            groups = [
                group
                for group in trace["spanSets"]
                if any(
                    int(span["startTimeUnixNano"]) <= end
                    and int(span["startTimeUnixNano"]) + int(span["durationNanos"])
                    >= start
                    for span in group["spans"]
                )
            ]
            if groups:
                overlapping.append({**trace, "spanSets": groups})
        overlapping.sort(
            key=lambda trace: int(trace["startTimeUnixNano"]), reverse=True
        )
        return {"traces": overlapping[: params["limit"]]}

    client.get_json.side_effect = search
    return client


@pytest.mark.usefixtures("small_batches")
@pytest.mark.asyncio
@pytest.mark.parametrize("page_size", [3, 10])
@pytest.mark.parametrize("cross_block", [False, True])
async def test_pd_entries_survive_pagination(page_size, cross_block):
    def span(number, second, role):
        return {
            "spanID": f"{number:016x}",
            "name": "llm_request",
            "startTimeUnixNano": str(second * 10**9 + 500_000),
            "durationNanos": "32000000",
            "attributes": [
                {"key": key, "value": {"stringValue": value}}
                for key, value in {
                    "service.name": f"vllm.{role}",
                    "gpustack.engine_role": role,
                    "gpustack.model_id": "42",
                    "gpustack.engine_instance_id": "7",
                    "gen_ai.request.id": f"req-{number}",
                }.items()
            ],
        }

    def fragment(trace_id, *spans):
        return {
            **_grouped_trace(f"{trace_id:x}", *spans),
            "startTimeUnixNano": spans[0]["startTimeUnixNano"],
        }

    prefill = span(1, 91, "prefill")
    decode = span(14, 108, "decode")
    ordinary = [fragment(i, span(i, 91 + i, "engine")) for i in range(2, 14)]
    if cross_block:
        blocks = [[fragment(1, prefill)], ordinary, [fragment(1, decode)]]
    else:
        blocks = [[fragment(1, prefill, decode), *ordinary]]
    client = _block_client(*blocks)

    seen = []
    cursor = None
    for _ in range(5):
        page = await _page(client, cursor, page_size=page_size, scope="engine")
        seen.extend((r.request_id, r.engine_phase) for r in page.items)
        cursor = page.next_cursor
        if cursor is None:
            break
    assert cursor is None
    assert seen == [
        ("req-14", "decode"),
        *((f"req-{i}", None) for i in range(13, 1, -1)),
        ("req-1", "prefill"),
    ]


@pytest.mark.usefixtures("small_batches")
@pytest.mark.asyncio
async def test_batch_search_keeps_new_entries_from_old_traces():
    early_root = _grouped_trace(
        "9", _entry(1, start=91 * 10**9), _entry(5, start=108 * 10**9)
    )
    early_root["startTimeUnixNano"] = str(91 * 10**9)
    client = _sliced_client(
        early_root,
        _timed_trace(2, 96 * 10**9),
        _timed_trace(3, 100 * 10**9),
        _timed_trace(4, 101 * 10**9),
    )

    cursor = None
    for expected in ([5, 4], [3, 2], [1]):
        page = await _page(client, cursor, page_size=2)
        assert [int(row.entry_span_id, 16) for row in page.items] == expected
        cursor = page.next_cursor
    assert cursor is None
    assert any(call.args[1]["start"] > 90 for call in client.get_json.await_args_list)


@pytest.mark.usefixtures("small_batches")
@pytest.mark.asyncio
async def test_older_traces_can_fill_a_page_with_later_entries():
    # The first query only sees newer roots, while earlier roots contain
    # enough later entries to fill the whole page.
    traces = []
    for i in range(1, 16):
        span = _entry(i, start=(107 if i <= 8 else 100) * 10**9 + i)
        trace = _trace(f"{i:x}", span)
        trace["startTimeUnixNano"] = str((91 if i <= 8 else 100) * 10**9 + i)
        traces.append(trace)
    client = _sliced_client(*traces)
    cursor = None
    seen = []
    for _ in range(5):
        page = await _page(client, cursor, page_size=3)
        seen.extend(int(row.entry_span_id, 16) for row in page.items)
        cursor = page.next_cursor
    assert seen == [*range(8, 0, -1), *range(15, 8, -1)]
    assert cursor is None


@pytest.mark.asyncio
async def test_entry_cursor_skips_consumed_rows_when_a_newer_trace_arrives():
    traces = [_timed_trace(i, 100 * 10**9 + i) for i in range(1, 31)]
    first = await _page(_sliced_client(*traces))
    client = _sliced_client(*traces, _timed_trace(31, 100 * 10**9 + 31))
    second = await _page(client, first.next_cursor)
    assert [int(row.entry_span_id, 16) for row in second.items] == list(
        range(20, 10, -1)
    )


@pytest.mark.usefixtures("small_batches")
@pytest.mark.asyncio
async def test_dense_same_second_keeps_all_entries():
    client = _sliced_client(*(_trace(str(i), _entry(i)) for i in range(1, 6)))

    page = await _page(client, page_size=2)

    assert [int(row.entry_span_id, 16) for row in page.items] == [5, 4]
    assert page.next_cursor is not None
    expanded = [
        call.args[1]
        for call in client.get_json.await_args_list
        if call.args[1]["limit"] > 3
    ]
    assert expanded
    assert all(p["limit"] <= 6 for p in expanded)
    seen = [5, 4]
    while page.next_cursor:
        page = await _page(client, page.next_cursor, page_size=2)
        seen.extend(int(row.entry_span_id, 16) for row in page.items)
        assert len(seen) <= 5
    assert seen == [5, 4, 3, 2, 1]


def _timed_trace(number, start, *, duration=None, **kwargs):
    span = _entry(number, start=start, **kwargs)
    if duration is not None:
        span["durationNanos"] = str(duration)
    return {**_trace(f"{number:x}", span), "startTimeUnixNano": str(start)}


@pytest.mark.usefixtures("small_batches")
@pytest.mark.asyncio
async def test_long_entries_overlapping_newer_batches_do_not_exhaust_search_budget():
    client = _sliced_client(
        *(_timed_trace(i, 90 * 10**9 + i, duration=15 * 10**9) for i in range(1, 41))
    )

    page = await _page(client)

    assert [int(row.entry_span_id, 16) for row in page.items] == list(range(40, 30, -1))
    assert page.next_cursor
    assert client.get_json.await_count < trace_search._MAX_SEARCH_REQUESTS


@pytest.mark.usefixtures("small_batches")
@pytest.mark.asyncio
async def test_entry_pages_use_ten_candidates_and_one_lookahead():
    client = _sliced_client(
        *(_timed_trace(i, (90 + i) * 10**9 + 1) for i in range(1, 41))
    )

    cursor = TracePagePosition(start=90, end=135, before=135).encode()
    for newest, limits in (
        (40, [11, 2001]),
        (30, [12, 2001]),
        (20, [12, 2001]),
        (10, [12]),
    ):
        client.get_json.reset_mock()
        page = await _page(client, cursor)
        assert [int(row.entry_span_id, 16) for row in page.items] == list(
            range(newest, newest - 10, -1)
        )
        cursor = page.next_cursor
        assert bool(cursor) == (newest != 10)
        calls = client.get_json.await_args_list
        assert all(call.args[0].endswith("/api/search") for call in calls)
        assert [call.args[1]["limit"] for call in calls] == limits


@pytest.mark.usefixtures("small_batches")
@pytest.mark.asyncio
async def test_rejected_candidates_continue_from_the_next_batch():
    traces = [
        _timed_trace(i, (90 + i) * 10**9 + 1, model=420 if i in (17, 19) else 42)
        for i in range(1, 20)
    ]
    client = _sliced_client(*traces)

    first = await _page(client)
    assert first.next_cursor
    expected = [18, *range(16, 7, -1)]
    assert [int(row.entry_span_id, 16) for row in first.items] == expected
    calls = [c.args[1] for c in client.get_json.await_args_list]
    assert calls[0]["limit"] == 11
    assert any(c["end"] == 100 and c["limit"] == 11 for c in calls[1:])
    second = await _page(client, first.next_cursor)
    assert [int(row.entry_span_id, 16) for row in second.items] == list(range(7, 0, -1))
    assert second.next_cursor is None


@pytest.mark.usefixtures("small_batches")
@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("keep", [0, 2])
async def test_batch_budget_resumes_after_completed_candidates(
    monkeypatch, timeout, keep
):
    traces = [
        _timed_trace(
            i, (90 + i) * 10**9 + 1, model=42 if i <= 9 or i > 19 - keep else 420
        )
        for i in range(1, 20)
    ]
    client = _sliced_client(*traces)
    if timeout:
        search = client.get_json.side_effect

        def delayed(url, params):
            if params["end"] < 110:
                raise TimeoutError
            return search(url, params)

        client.get_json.side_effect = delayed
    else:
        monkeypatch.setattr(trace_search, "_MAX_SEARCH_REQUESTS", 2)

    first = await _page(client)
    assert [int(row.entry_span_id, 16) for row in first.items] == list(
        range(19, 19 - keep, -1)
    )
    assert first.next_cursor and first.next_cursor != first.cursor
    second = await _page(_sliced_client(*traces), first.next_cursor)
    assert [int(row.entry_span_id, 16) for row in second.items] == list(range(9, 0, -1))
    assert second.next_cursor is None


@pytest.mark.asyncio
@pytest.mark.parametrize("dense_count", [1024, 1025])
async def test_saturated_opening_second_keeps_newer_entries_within_search_budget(
    dense_count,
):
    start = 90
    end = start + 24 * 60 * 60
    opening = [
        {
            **_trace(f"{i:x}", _entry(i, start=start * 10**9 + 1)),
            "startTimeUnixNano": str(start * 10**9),
        }
        for i in range(1, dense_count + 1)
    ]
    # These entries are newer, but Tempo caps the result by trace start time.
    newer = [
        {
            **_trace(f"{i:x}", _entry(i, start=(start + 1) * 10**9)),
            "startTimeUnixNano": str((start - 1) * 10**9),
        }
        for i in range(dense_count + 1, dense_count + 4)
    ]
    client = _sliced_client(*opening, *newer)
    cursor = TracePagePosition(start=start, end=end, before=end).encode()

    page = await _page(client, cursor, page_size=2)

    assert [int(row.entry_span_id, 16) for row in page.items] == [
        dense_count + 3,
        dense_count + 2,
    ]
    assert page.next_cursor is not None
    assert client.get_json.await_count < trace_search._MAX_SEARCH_REQUESTS

    second = await _page(client, page.next_cursor, page_size=2)
    # All opening traces have identical timestamps, so compare normalized IDs.
    newest_opening = max(range(1, dense_count + 1), key=lambda i: f"{i:x}")
    assert [int(row.entry_span_id, 16) for row in second.items] == [
        dense_count + 1,
        newest_opening,
    ]


@pytest.mark.usefixtures("small_batches")
@pytest.mark.asyncio
async def test_distinct_nanoseconds_use_the_skipped_count_within_a_second():
    client = _sliced_client(*(_timed_trace(i, 100 * 10**9 + i) for i in range(1, 1101)))
    cursor = None
    for i in range(6):
        client.get_json.reset_mock()
        page = await _page(client, cursor)
        ids = [int(row.entry_span_id, 16) for row in page.items]
        assert ids == list(range(1100 - 10 * i, 1090 - 10 * i, -1))
        cursor = page.next_cursor
        assert cursor
        calls = [call.args[1] for call in client.get_json.await_args_list]
        assert calls[0]["limit"] == (i + 1) * 10 + 1
        assert calls[1]["start"] == 100
        assert len(calls) <= 3


def _traffic_client(requests, *, delay=None):
    """Answer for (number, trace start, entry start, entry end, trace end)."""
    client = _client()

    async def search(url, params):
        if delay:
            await delay(params)
        start, end = params["start"] * 10**9, params["end"] * 10**9
        late = re.search(r"trace:duration-span:duration>(\d+)ns", params["q"])
        found = [
            request
            for request in requests
            if request[1] <= end
            and request[4] >= start
            and (
                late is None
                or (request[4] - request[1]) - (request[3] - request[2])
                > int(late.group(1))
            )
        ]
        found.sort(key=lambda request: request[1], reverse=True)
        traces = []
        for number, began, entry, entry_end, ended in found[: params["limit"]]:
            span = _entry(number, start=entry, request_id=f"req-{number}")
            span["durationNanos"] = str(entry_end - entry)
            trace = _trace(f"{number:x}", span)
            trace["startTimeUnixNano"] = str(began)
            trace["durationMs"] = (ended - began) // 10**6
            traces.append(trace)
        return {"traces": traces}

    client.get_json.side_effect = search
    return client


def _newest(requests):
    return [
        request[0]
        for request in sorted(
            requests, key=lambda item: (item[2], f"{item[0]:x}"), reverse=True
        )
    ]


@pytest.mark.asyncio
async def test_a_busy_hour_is_paged_without_gaps_or_doubles():
    # 20,000 requests in one hour that take a minute each, so that hundreds run at
    # any moment. Some start in the same nanosecond, some traces outlast their
    # entry, and some entries begin long after their trace.
    hour = 1_000_000
    end = hour + 3 * 3600
    requests = []
    for i in range(1, 20_001):
        began = hour * 10**9 + (i - i % 4 // 3) * 180_000_000
        entry = began + (50 * 10**9 if i % 500 == 0 else 0)
        done = entry + 60 * 10**9
        requests.append((i, began, entry, done, done + (i % 7 == 0) * 10**9))
    client = _traffic_client(requests)
    cursor = TracePagePosition(start=end - 86400, end=end, before=end).encode()
    seen = []
    for number in range(12):
        client.get_json.reset_mock()
        page = await _page(client, cursor, page_size=100)
        seen.extend(int(row.trace_id, 16) for row in page.items)
        cursor = page.next_cursor
        assert client.get_json.await_count <= (6 if number == 0 else 4)
        assert max(c.args[1]["limit"] for c in client.get_json.await_args_list) < 2100
    assert seen == _newest(requests)[:1200]


@pytest.mark.asyncio
async def test_slices_grow_over_quiet_time_and_stop_when_the_page_is_full():
    end = 10_000_000
    old = [
        (i, *[(end - 20_000 - i) * 10**9] * 2, *[(end - 19_990 - i) * 10**9] * 2)
        for i in range(1, 21)
    ]
    client = _traffic_client(old)
    position = TracePagePosition(start=end - 30 * 86400, end=end, before=end)

    page = await _page(client, position.encode())

    assert [int(row.trace_id, 16) for row in page.items] == _newest(old)[:10]
    calls = [call.args[1] for call in client.get_json.await_args_list]
    assert [call["end"] - call["start"] for call in calls] == [900, 3600, 14400, 57600]
    # Each slice begins where the one before ended.
    assert [call["end"] for call in calls[1:]] == [c["start"] for c in calls[:-1]]


@pytest.mark.asyncio
async def test_a_slow_slice_halves_the_next_one(monkeypatch):
    monkeypatch.setattr(trace_search, "_SLOW_SLICE_SECONDS", 0)
    end = 10_000_000
    client = _traffic_client([])
    position = TracePagePosition(start=end - 2000, end=end, before=end)

    page = await _page(client, position.encode())

    assert page.items == [] and page.next_cursor is None
    calls = [call.args[1] for call in client.get_json.await_args_list]
    assert [c["end"] - c["start"] for c in calls[:4]] == [900, 450, 225, 112]


@pytest.mark.asyncio
@pytest.mark.parametrize("found", [0, 3])
async def test_a_search_out_of_time_returns_its_rows_and_where_to_go_on(
    monkeypatch, found
):
    monkeypatch.setattr(trace_search, "_TEMPO_QUERY_TIMEOUT", 0.2)
    end = 10_000_000
    requests = [
        (i, *[(end - 100 - i) * 10**9] * 2, *[(end - 99 - i) * 10**9] * 2)
        for i in range(1, found + 1)
    ] + [(9, *[(end - 5000) * 10**9] * 2, *[(end - 4999) * 10**9] * 2)]

    async def never_answers_for_older_slices(params):
        if params["end"] < end:
            await asyncio.sleep(60)

    position = TracePagePosition(start=end - 86400, end=end, before=end)
    page = await _page(
        _traffic_client(requests, delay=never_answers_for_older_slices),
        position.encode(),
    )
    assert [int(row.trace_id, 16) for row in page.items] == list(range(1, found + 1))
    assert page.next_cursor

    rest = await _page(_traffic_client(requests), page.next_cursor)
    assert [int(row.trace_id, 16) for row in rest.items] == [9]
    assert rest.next_cursor is None


@pytest.mark.asyncio
async def test_a_batch_with_nothing_before_the_cursor_ends_in_the_search_limit(
    monkeypatch,
):
    async def consumed(client, base_url, query, position, limit, **kwargs):
        """Traces that all began after the cursor, and more of them to read."""
        return {"a": _trace("a", _entry(9))}, 5 * 10**9

    monkeypatch.setattr(trace_search, "_search_metadata", consumed)
    monkeypatch.setattr(trace_search, "_open_starts", lambda *args: [])
    monkeypatch.setattr(trace_search, "_open_entry_starts", lambda *args: [])

    with pytest.raises(ServiceUnavailableException) as exc:
        await _page(_client(), page_size=2)
    assert exc.value.details == {"code": "trace_search_limit"}


@pytest.mark.usefixtures("small_batches")
@pytest.mark.asyncio
@pytest.mark.parametrize("budget", ["traces", "requests"])
async def test_exhausted_search_budget_returns_search_limit_error(monkeypatch, budget):
    if budget == "traces":
        monkeypatch.setattr(request_traces, "_MAX_SEARCH_LIMIT", 4)
    else:
        monkeypatch.setattr(trace_search, "_MAX_SEARCH_REQUESTS", 1)
    client = _sliced_client(*(_trace(str(i), _entry(i)) for i in range(1, 6)))

    with pytest.raises(ServiceUnavailableException) as exc:
        await _page(client, page_size=2)

    assert exc.value.details == {"code": "trace_search_limit"}


@pytest.mark.asyncio
async def test_incomplete_tempo_jobs_do_not_produce_a_partial_page():
    client = _client()
    client.get_json.return_value = {
        "traces": [_trace("1", _entry(1))],
        "metrics": {"totalJobs": 2, "completedJobs": 1},
    }

    with pytest.raises(ServiceUnavailableException, match="incomplete") as exc:
        await _page(client)

    assert exc.value.details is None


@pytest.mark.asyncio
async def test_truncated_spanset_retries_metadata_or_fails_explicitly():
    truncated = {"traces": [_trace("1", _entry(1), matched=5)]}
    client = _client()
    client.get_json.side_effect = [
        truncated,
        {"traces": [_trace("1", *(_entry(i) for i in range(1, 6)))]},
    ]
    assert len((await _page(client)).items) == 5
    first, retry = client.get_json.await_args_list
    assert first.args[1]["spss"] < retry.args[1]["spss"]
    client.get_json.side_effect = [truncated, truncated]
    with pytest.raises(ServiceUnavailableException, match="narrow"):
        await _page(client)


@pytest.mark.asyncio
async def test_grouped_spans_resume_a_trace_across_many_pages():
    trace = _grouped_trace("ab", *(_entry(i) for i in range(1, 258)), _entry(1))
    client = _client(trace)
    cursor = None
    seen = []
    for _ in range(26):
        page = await _page(client, cursor)
        seen.extend(int(row.entry_span_id, 16) for row in page.items)
        cursor = page.next_cursor
        if not cursor:
            break
    assert cursor is None
    assert seen == list(range(257, 0, -1))
    assert all(
        call.args[0].endswith("/api/search") for call in client.get_json.await_args_list
    )


@pytest.mark.parametrize("instance", [None, 1234])
@pytest.mark.parametrize("status", ["2xx", "disconnected"])
def test_long_platform_id_keeps_disconnect_instance_and_tempo_filters(instance, status):
    identifier = "z" * 255
    search = trace_search._EntrySearch("platform", 42, instance, status, identifier)
    query = search.query()
    predicate, projection = query.split(" | by(span:id) | select(")
    assert f'span.gpustack.request_id="{identifier}"' in predicate
    assert "span.gpustack.model_id=42" in predicate
    if status == "2xx":
        assert "span.http.response.status_code>=200" in predicate
        assert "span.gpustack.cancelled" in projection
    else:
        assert "span.gpustack.cancelled=true" in predicate
    if instance is None:
        assert "span.gpustack.model_instance_id" in projection
    else:
        assert f"span.gpustack.model_instance_id={instance}" in predicate
    assert len(query.encode()) <= 1024


@pytest.mark.parametrize("scope", ["router", "engine"])
@pytest.mark.parametrize("size", [200, 255])
def test_long_native_ids_keep_an_exact_tempo_predicate(scope, size):
    identifier = "z" * size
    query = trace_search._EntrySearch(scope, 2**63 - 1, None, None, identifier).query()
    assert 'resource.gpustack.model_id=' in query
    assert f'span.gen_ai.request.id="{identifier}"' in query
    other = "rid" if scope == "engine" else "request_id"
    assert f'span.{other}="{identifier}"' in query
    assert len(query.encode()) <= 1024


@pytest.mark.asyncio
async def test_scoped_identifier_matches_trace_and_request_with_row_filters():
    client = _client(
        _trace("ab", _entry(1), _entry(2, instance=8)),
        _trace("cd", _entry(3, request_id="00AB"), _entry(4)),
        _trace("ef", _entry(5, status="404", request_id="00AB")),
    )
    page = await _page(client, q="00AB", status="2xx", instance=7)
    assert {r.trace_id for r in page.items} == {"ab", "cd"}
    query = client.get_json.await_args.args[1]["q"]
    assert 'span.gpustack.request_id="00AB"' in query and "trace:id=" in query
    assert "model-42-" in query


@pytest.mark.asyncio
async def test_scoped_identifier_escapes_literals_and_remains_bounded():
    identifier = '"\\\n你好' * 50
    client = _client(_trace("ab", _entry(1, request_id=identifier), _entry(2)))
    page = await _page(client, q=identifier)
    assert [r.request_id for r in page.items] == [identifier]
    query = client.get_json.await_args.args[1]["q"]
    assert query.isascii() and len(query) <= 1024


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["platform", "router", "engine"])
@pytest.mark.parametrize(
    "identifier", [None, "f" * 32, '"\\\n你好' * 50], ids=["none", "hex", "fallback"]
)
async def test_scoped_search_preserves_grouping_within_the_tempo_scanner_limit(
    scope, identifier
):
    client = _client()
    model_id = 2**63 - 1
    await search_trace_entries(
        client,
        "http://tempo",
        model_id,
        position=TracePagePosition(start=90, end=110, before=110),
        page_size=10,
        identifier=identifier,
        instance_id=model_id,
        scope=scope,
        http_status={"platform": "disconnected", "router": "2xx", "engine": None}[
            scope
        ],
    )
    query = client.get_json.await_args.args[1]["q"]
    assert len(query.encode()) <= 1024
    assert " | by(span:id) | select(" in query
    if identifier == "f" * 32:
        assert f'trace:id="{identifier}"' in query
    else:
        assert "trace:id=" not in query


@pytest.mark.asyncio
async def test_span_time_and_identity_are_independent_of_the_trace_root():
    trace = _trace("aaa", _entry(1), _entry(2))
    trace["startTimeUnixNano"] = "89000000000"
    trace["spanSet"] = trace.pop("spanSets")[0]
    trace["spanSet"]["spans"][1]["startTimeUnixNano"] = "110000000000"
    page = await _page(_client(trace))
    assert [row.entry_span_id for row in page.items] == ["0000000000000001"]
    assert not page.items[0].usage_ambiguous


def _served_by(instance, request_id="shared", name=None):
    """What Tempo projects of the span of the Worker that answered a request."""
    values = {
        "service.name": {"stringValue": "gpustack.worker"},
        "gpustack.request_id": {"stringValue": request_id},
        "gpustack.model_instance_id": {"intValue": str(instance)},
        "gpustack.model_instance_name": {"stringValue": name or f"m-{instance}"},
    }
    return {
        "spanID": f"{instance + 100:016x}",
        "startTimeUnixNano": "100112000000",
        "durationNanos": "1000000",
        "attributes": [{"key": k, "value": v} for k, v in values.items()],
    }


def _waiting_client(entries, answer):
    """Tempo with ``entries``, whose Worker spans are what ``answer`` returns."""
    client = _client()

    async def search(url, params):
        if 'resource.service.name="gpustack.worker"' in params["q"]:
            return answer(params)
        return {"traces": entries}

    client.get_json.side_effect = search
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("served_by", "instance"),
    [
        ([_served_by(8)], (8, "m-8")),
        ([], (None, None)),
        # Two calls of one request to the same replica.
        ([_served_by(8), _served_by(8)], (8, "m-8")),
        # Sent again to another replica.
        ([_served_by(8), _served_by(9)], (None, None)),
        # Another request of the same trace.
        ([_served_by(8, "other")], (None, None)),
    ],
)
async def test_the_list_names_the_replica_that_answered_after_a_wait(
    served_by, instance
):
    entry = _trace("ab", _entry(1, instance=0))
    client = _waiting_client(
        [entry], lambda _: {"traces": [_grouped_trace("ab", *served_by)]}
    )
    (row,) = (await _page(client)).items
    assert (row.instance_id, row.instance_name) == instance
    assert client.get_json.await_count == 2


@pytest.mark.asyncio
async def test_the_replica_is_only_looked_up_where_the_gateway_named_none():
    client = _client(_trace("ab", _entry(1, instance=7)))
    (row,) = (await _page(client)).items
    assert row.instance_id == 7
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_page_of_waiting_requests_is_looked_up_in_bounded_queries():
    ids = [f"{0xA0 + number:x}" * 16 for number in range(50)]
    entries = [
        _trace(id, _entry(1, instance=0, request_id=f"r-{id}", start=100111000000 + n))
        for n, id in enumerate(ids)
    ]
    queries = []

    def answer(params):
        queries.append(params["q"])
        traces = [id for id in ids if f'"{id}"' in params["q"]]
        assert len(traces) <= params["limit"]
        return {"traces": [_trace(id, _served_by(8, f"r-{id}")) for id in traces]}

    page = await _page(_waiting_client(entries, answer), page_size=50)
    assert [row.instance_id for row in page.items] == [8] * 50
    assert len(queries) == 5
    assert all(len(query.encode()) <= 1024 for query in queries)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [ServiceUnavailableException("Trace query failed"), TimeoutError(), None],
)
async def test_the_list_does_without_the_replica_if_tempo_fails(failure):
    def answer(_):
        if failure is None:
            return {"traces": [{"spans": []}]}
        raise failure

    client = _waiting_client([_trace("ab", _entry(1, instance=0))], answer)
    (row,) = (await _page(client)).items
    assert (row.entry_span_id, row.instance_id) == (f"{1:016x}", None)
