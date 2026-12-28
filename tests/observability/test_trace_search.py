from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from gpustack.api.exceptions import BadRequestException, ServiceUnavailableException
from gpustack.observability.request_traces import TempoQueryClient, _Span
from gpustack.observability.trace_search import (
    _entry_row,
    _matches_http_status,
    search_platform_requests,
)

TRACE_ID = "7aa51dd6415cde19d997cb2e027d8719"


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

    assert _entry_row(TRACE_ID, span, 2) is None
    row = _entry_row(TRACE_ID, span, 1)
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
        {"http.method": None},
        {"http.method": "GET"},
        {"http.status_code": None, "response_flags": "DC"},
        {"http.status_code": "not an HTTP status"},
        {"gpustack.request_id": ""},
    ],
)
def test_platform_row_requires_managed_inference_entry(gateway_span, attrs):
    span = replace(gateway_span, attrs={**gateway_span.attrs, **attrs})
    assert _entry_row(TRACE_ID, span, 1) is None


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

    row = _entry_row(TRACE_ID, span, 1)
    assert row is not None
    assert row.status_code == code
    assert row.response_flags == flags
    assert {
        criteria
        for criteria in ("2xx", "3xx", "4xx", "5xx", "disconnected")
        if _matches_http_status(row, criteria)
    } == filters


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

    row = _entry_row(TRACE_ID, span, 1)
    assert row is not None
    assert row.path == "/v1/chat/completions"
    assert row.instance_id == 12
    assert row.instance_name == "instance-name"
    assert row.stream is True
    assert row.status_code == 200
    assert _matches_http_status(row, "disconnected")
    assert _entry_row(TRACE_ID, span, 10) is None
    assert _entry_row(TRACE_ID, replace(span, service="gpustack.worker"), 1) is None
    assert _entry_row(TRACE_ID, replace(span, kind="client"), 1) is None
    assert (
        _entry_row(
            TRACE_ID,
            replace(span, attrs={**span.attrs, "http.route": "/internal/benchmark"}),
            1,
        )
        is None
    )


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
        "startTimeUnixNano": spans[0]["startTimeUnixNano"],
        "spanSets": [{"spans": list(spans), "matched": matched or len(spans)}],
    }


def _grouped_trace(trace_id, *spans):
    trace = _trace(trace_id, *spans)
    trace["spanSets"] = [{"spans": [span], "matched": 1} for span in spans]
    return trace


def _client(*traces):
    client = TempoQueryClient(Mock())
    client.get_json = AsyncMock(return_value={"traces": list(traces)})
    return client


async def _samples(
    client, *, limit=20, q=None, status=None, minimum=None, instance=None
):
    return await search_platform_requests(
        client,
        "http://tempo",
        42,
        start=90,
        end=110,
        limit=limit,
        identifier=q,
        http_status=status,
        min_duration_ms=minimum,
        instance_id=instance,
    )


@pytest.mark.asyncio
async def test_instance_filter_is_applied_by_tempo_and_rechecked_on_platform_entries():
    server = _entry(4)
    server["attributes"] = [
        {"key": key, "value": {"stringValue": value}}
        for key, value in {
            "service.name": "gpustack.server",
            "kind": "server",
            "http.request.method": "POST",
            "http.route": "/v1/chat/completions",
            "gpustack.request_id": "native",
        }.items()
    ] + [
        {"key": key, "value": {"intValue": value}}
        for key, value in {
            "gpustack.model_id": 42,
            "gpustack.model_instance_id": 7,
            "http.response.status_code": 200,
        }.items()
    ]
    client = _client(
        _grouped_trace(
            "ab", _entry(1), _entry(2, instance=70), _entry(3, model=43), server
        )
    )
    sample = await _samples(client, instance=7, status="2xx", minimum=1)
    assert [(r.request_id, r.instance_id) for r in sample.items] == [
        ("native", 7),
        ("shared", 7),
    ]
    client.get_json.assert_awaited_once()
    query = client.get_json.await_args.args[1]["q"]
    assert "model-42-7(" in query
    assert "span.gpustack.model_instance_id=7" in query
    assert "duration>=1ms" in query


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
    page = await _samples(client)
    assert [(r.trace_id, r.entry_span_id, r.status_code) for r in page.items] == [
        ("1a", "0000000000000003", 200),
        ("1a", "0000000000000001", 0),
    ]
    assert all(r.outcome is None and r.has_engine is None for r in page.items)
    assert page.items[0].started_at_ms == 100111
    assert page.items[0].duration_ms == 2.3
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

    page = await _samples(client)

    assert [row.entry_span_id for row in page.items] == [ingress["spanID"]]
    assert not page.items[0].usage_ambiguous
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_span_time_and_identity_are_independent_of_the_trace_root():
    trace = _trace("aaa", _entry(1), _entry(2))
    trace["startTimeUnixNano"] = "89000000000"
    trace["spanSet"] = trace.pop("spanSets")[0]
    trace["spanSet"]["spans"][1]["startTimeUnixNano"] = "110000000000"
    page = await _samples(_client(trace))
    assert [row.entry_span_id for row in page.items] == ["0000000000000001"]
    # A filter removes the second attempt from the list, not from the set
    # of possible owners of a request-level usage report.
    assert page.items[0].usage_ambiguous


@pytest.mark.asyncio
async def test_dense_second_is_sampled_once_without_fetching_details_or_filling():
    client = _client(
        *[_trace(f"{n:x}", _entry(n, request_id=str(n))) for n in range(1, 21)]
    )
    sample = await _samples(client)
    assert len(sample.items) == 20
    client.get_json.assert_awaited_once()
    params = client.get_json.await_args.args[1]
    assert params == {"q": params["q"], "start": 90, "end": 110, "limit": 21, "spss": 1}
    assert "cursor" not in sample.model_dump()
    assert sample.next_query is None


@pytest.mark.asyncio
async def test_load_more_preserves_start_and_moves_past_complete_seconds():
    client = _client(
        *[
            _trace(f"{n:x}", _entry(n, start=(100 + n) * 1_000_000_000))
            for n in range(1, 4)
        ]
    )
    sample = await _samples(client, limit=2)
    assert [r.started_at_ms for r in sample.items] == [103000, 102000]
    assert sample.next_query.model_dump() == {
        "start": 90,
        "original_end": 110,
        "end": 102,
        "page_size": 2,
    }
    assert not sample.truncated
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_more_in_the_same_second_only_widens_the_next_user_search():
    client = _client(*[_trace(f"{n:x}", _entry(n)) for n in range(1, 4)])
    sample = await _samples(client, limit=2)
    assert sample.next_query.model_dump() == {
        "start": 90,
        "original_end": 110,
        "end": 101,
        "page_size": 4,
    }
    assert not sample.truncated
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_full_second_gets_one_wider_search_then_restores_normal_batch_size():
    client = _client(*[_trace(f"{n:x}", _entry(n)) for n in range(1, 22)])
    sample = await _samples(client)
    assert sample.next_query.model_dump() == {
        "start": 90,
        "original_end": 110,
        "end": 101,
        "page_size": 200,
    }
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_saturated_second_is_reported_and_earlier_seconds_remain_available():
    client = _client(*[_trace(f"{n:x}", _entry(n)) for n in range(1, 202)])
    sample = await _samples(client, limit=200)
    assert sample.truncated
    assert sample.next_query.end == 100
    assert sample.next_query.page_size == 20
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("counts", [(76, 72, 65), (73, 72, 63)])
async def test_limit_across_seconds_preserves_the_oldest_partial_second(counts):
    traces = []
    for second in (2, 1, 0):
        for n in range(counts[second]):
            i = len(traces) + 1
            traces.append(_trace(f"{i:x}", _entry(i, start=(90 + second) * 10**9 + n)))
    client = _client(*traces[:201])
    sample = await _samples(client, limit=200)
    assert len(sample.items) == 200
    assert not sample.truncated
    assert sample.next_query.model_dump() == {
        "start": 90,
        "original_end": 110,
        "end": 91,
        "page_size": 200,
    }
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("root,expected_end", [(110.0, 109), (108.5, 108)])
async def test_saturated_out_of_range_traces_advance_to_older_entries(
    root, expected_end
):
    traces = [
        dict(
            _trace(f"{i:x}", _entry(i, start=110_000_000_000)),
            startTimeUnixNano=str(int(root * 10**9)),
        )
        for i in range(1, 202)
    ]
    client = _client(*traces)
    sample = await _samples(client, limit=200)
    assert sample.items == []
    assert sample.truncated
    assert sample.next_query.model_dump() == {
        "start": 90,
        "end": expected_end,
        "original_end": 110,
        "page_size": 20,
    }
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_mixed_out_of_range_entries_can_continue_past_the_overlap():
    traces = [
        dict(
            _trace(f"{n:x}", _entry(n, start=110_400_000_000)),
            startTimeUnixNano="108500000000",
        )
        for n in range(1, 201)
    ]
    traces.append(
        dict(
            _trace("abc", _entry(201, start=89_000_000_000)),
            startTimeUnixNano="89000000000",
        )
    )
    client = _client(*traces)
    sample = await _samples(client, limit=200)
    assert not sample.items and sample.truncated
    assert sample.next_query.model_dump() == {
        "start": 90,
        "original_end": 110,
        "end": 108,
        "page_size": 20,
    }
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("completed,partial", [(1, True), (9, False)])
async def test_incomplete_search_keeps_rows_and_signals_partial_coverage(
    completed, partial
):
    client = _client(_trace("ab", _entry(1)))
    client.get_json.return_value["metrics"] = {
        "completedJobs": completed,
        "totalJobs": 9,
    }
    sample = await _samples(client)
    assert len(sample.items) == 1 and sample.next_query is None
    assert sample.truncated is partial
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_early_stop_after_tempo_fills_lookahead_is_not_a_partial_search():
    client = _client(
        _trace("1", _entry(1)), _trace("2", _entry(2, start=99_000_000_000))
    )
    client.get_json.return_value["metrics"] = {"completedJobs": 1, "totalJobs": 9}
    sample = await _samples(client, limit=1)
    assert not sample.truncated
    assert sample.next_query.end == 100
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_old_trace_starts_do_not_cut_off_the_top_of_the_search():
    client = _client(
        *[_trace(f"{n:x}", _entry(n, start=89_000_000_000)) for n in range(1, 202)]
    )
    sample = await _samples(client, limit=200)
    assert not sample.items
    assert sample.next_query is None
    assert sample.truncated


@pytest.mark.asyncio
async def test_filtered_boundary_does_not_discard_earlier_candidates():
    client = _client(
        _trace("1", _entry(1, start=110_000_000_000)),
        _trace("2", _entry(2)),
    )
    sample = await _samples(client, limit=1)
    assert len(sample.items) == 1
    assert sample.next_query.model_dump() == {
        "start": 90,
        "original_end": 110,
        "end": 110,
        "page_size": 2,
    }
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_exact_request_id_and_duration_filter_the_same_platform_entry():
    candidate = _entry(1, request_id="00ab", status="503")
    client = _client(
        _trace("ab", _entry(2, status="503")),
        _trace("cc", _entry(3, request_id="00ab", status="200")),
        _trace("dd", dict(candidate, durationNanos="1999999")),
        _trace("ee", dict(candidate, durationNanos="2000000")),
    )
    sample = await _samples(client, q="00ab", minimum=2, status="5xx")
    assert [r.trace_id for r in sample.items] == ["ee"]
    client.get_json.assert_awaited_once()
    query = client.get_json.await_args.args[1]["q"]
    assert 'span.gpustack.request_id="00ab"' in query and "trace:id=" not in query
    assert 'span.http.status_code=~"^0*5[0-9][0-9]$"' in query
    assert "span.http.response.status_code>=500" in query
    assert "duration>=2ms" in query
    assert "model-42-" in query and "span.gpustack.model_id=42" in query


@pytest.mark.asyncio
async def test_same_request_id_on_different_entries_has_no_unique_usage():
    client = _client(_grouped_trace("1a", _entry(1), _entry(2)))
    sample = await _samples(client, limit=1, q="shared")
    assert len(sample.items) == 1
    assert sample.items[0].usage_ambiguous


@pytest.mark.asyncio
async def test_no_native_entries_or_foreign_model_backfill():
    native = _entry(1)
    native["attributes"][0]["value"]["stringValue"] = "vllm"
    client = _client(_trace("1a", native), _trace("1b", _entry(2, model=43)))
    assert not (await _samples(client, limit=2)).items
    client.get_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_long_request_id_and_disconnect_keep_exact_tempo_predicates():
    identifier = "a" * 255
    client = _client(_trace("1", _entry(1, request_id=identifier, status="0")))
    assert len((await _samples(client, q=identifier, status="disconnected")).items) == 1
    query = client.get_json.await_args.args[1]["q"]
    assert f'span.gpustack.request_id="{identifier}"' in query
    assert "span.gpustack.cancelled=true" in query
    assert "span.response_flags=~" in query
    assert len(query.encode()) <= 1024


@pytest.mark.asyncio
async def test_malformed_search_payload_is_not_an_empty_result():
    client = _client({"traceID": "ab"})
    with pytest.raises(ServiceUnavailableException):
        await _samples(client)


@pytest.mark.asyncio
async def test_oversize_escaped_identifier_never_broadens_the_query():
    client = _client()
    with pytest.raises(BadRequestException) as error:
        await _samples(client, q="中" * 255)
    assert error.value.details == {"code": "trace_request_id_too_long"}
    client.get_json.assert_not_awaited()


@pytest.mark.asyncio
async def test_identifier_special_characters_are_literal():
    identifier = 'A"\\\n中文'
    client = _client(_trace("ab", _entry(1, request_id=identifier)))
    sample = await _samples(client, q=identifier)
    assert [r.request_id for r in sample.items] == [identifier]
    predicate = client.get_json.await_args.args[1]["q"]
    assert 'span.gpustack.request_id="A\\"\\\\\\n中文"' in predicate
