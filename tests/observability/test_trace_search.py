import asyncio
import base64
import threading
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.observability import request_traces, trace_search
from gpustack.observability.request_traces import (
    TracePagePosition,
    _Span,
)
from gpustack.observability.trace_search import _entry_row
from gpustack.schemas.request_trace_entry import RequestTraceEntry as Entry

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
    assert request_traces.has_disconnect_flag(flags) == ("disconnected" in filters)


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
    assert request_traces.has_disconnect_flag(row.response_flags)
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


_START = 1_234_567_890_123_456_789


def _attrs(attributes, **values):
    for key, value in values.items():
        attr = attributes.add(key=key)
        attr.value.string_value = value


def _otlp_batch():
    data = ExportTraceServiceRequest()
    for i, role in enumerate(("platform", "router", "prefill", "decode"), 1):
        group = data.resource_spans.add()
        resource = group.resource.attributes
        item = group.scope_spans.add().spans.add(
            name="request",
            trace_id=bytes.fromhex("0" * 30 + "ad"),
            span_id=i.to_bytes(8, "big"),
            start_time_unix_nano=_START,
            end_time_unix_nano=_START + 54321,
            kind=2,
        )
        if role == "platform":
            _attrs(resource, **{"service.name": "gpustack.higress"})
            _attrs(
                item.attributes,
                **{
                    "http.method": "POST",
                    "gpustack.request_id": "gateway",
                    "upstream_cluster": "outbound|80||model-42-8.static",
                    "http.status_code": "200",
                    "response_flags": "UC, DC",
                },
            )
            continue
        _attrs(
            resource,
            **{
                "service.name": role,
                "gpustack.model_id": "42",
                "gpustack.engine_instance_id": "8",
                "gpustack.engine_role": role,
            },
        )
        if role == "router":
            _attrs(
                item.attributes,
                **{
                    "http.request.method": "POST",
                    "http.route": "/v1/chat/completions",
                    "http.response.status_code": "429",
                    "request_id": "router",
                },
            )
        else:
            _attrs(
                item.attributes,
                module="sglang::request",
                rid="native",
                **{"gen_ai.request.id": "other"},
            )
    return data


@pytest_asyncio.fixture
async def session(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as connection:
        await connection.run_sync(Entry.__table__.create)
    monkeypatch.setattr(trace_search, "async_session", lambda: AsyncSession(engine))
    async with AsyncSession(engine) as session:
        yield session
    await engine.dispose()


async def _index_page(session, scope, *, size=10, cursor=None, model=42, **filters):
    second = _START // 10**9
    position = (
        TracePagePosition.model_validate_json(base64.urlsafe_b64decode(cursor))
        if cursor
        else TracePagePosition(start=second, end=second + 1)
    )
    return await trace_search.search_index(
        session,
        model,
        scope=scope,
        position=position,
        page_size=size,
        **dict(
            {"instance_id": None, "identifier": None, "http_status": None}, **filters
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters",
    [
        {},
        {"http_status": "2xx"},
        {"http_status": "5xx"},
        {"http_status": "disconnected"},
        {"instance_id": 7},
        {"instance_id": 7, "http_status": "4xx"},
        {"identifier": TRACE_ID},
        {"identifier": "request-42", "instance_id": 7},
    ],
)
async def test_trace_pages_ignore_mysql_expiry_index(filters):
    session = Mock(spec=AsyncSession)
    session.exec.return_value = Mock()
    session.exec.return_value.all.return_value = []
    await _index_page(session, "platform", **filters)

    stmt = session.exec.await_args.args[0]
    hint = "IGNORE INDEX (ix_trace_expiry)"
    for dialect in (mysql.dialect(), postgresql.dialect()):
        sql = str(stmt.compile(dialect=dialect, compile_kwargs={"literal_binds": True}))
        assert (hint in sql) == (dialect.name == "mysql")
        if "instance_id" in filters:
            assert "request_trace_entries.instance_id = 7" in sql
        if filters.get("http_status") == "5xx":
            assert "request_trace_entries.status_class = 5" in sql


@pytest.mark.asyncio
async def test_accepted_entries_deduplicate_and_keep_scope_filters(session):
    rows = trace_search._project_batch(_otlp_batch())
    assert [r["scope"] for r in rows] == ["platform", "router", "engine", "engine"]
    assert [r["status_class"] for r in rows] == [2, 4, None, None]
    await trace_search._insert_entries(rows[:2])
    await trace_search._insert_entries(rows + rows)
    entry = (await _index_page(session, "platform", http_status="disconnected")).items[
        0
    ]
    assert entry.status_code == 200 and entry.request_id == "gateway"
    assert entry.duration_ms == 0.054321
    assert entry.started_at_ms == _START // 10**6
    assert len((await _index_page(session, "platform", http_status="2xx")).items) == 1
    assert not (await _index_page(session, "platform", model=43)).items
    assert not (await _index_page(session, "router", http_status="2xx")).items
    assert not (await _index_page(session, "router", instance_id=7)).items
    assert len((await _index_page(session, "router", http_status="4xx")).items) == 1
    assert not (await _index_page(session, "engine", identifier="other")).items
    for identifier in ("native", "00AD"):
        page = await _index_page(session, "engine", identifier=identifier)
        assert [r.engine_phase for r in page.items] == ["decode", "prefill"]
        assert page.next_cursor is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["2xx", "3xx", "4xx", "5xx"])
async def test_instance_and_status_filters_keep_page_boundaries(session, status):
    batch = _otlp_batch()
    del batch.resource_spans[1:]
    gateway = batch.resource_spans[0].scope_spans[0].spans[0]
    attrs = {a.key: a.value for a in gateway.attributes}

    def entry(i, code, instance=8):
        attrs["http.status_code"].string_value = str(code)
        (row,) = trace_search._project_batch(batch)
        return dict(row, trace_id=f"{i:x}", instance_id=instance)

    start = int(status[0]) * 100
    codes = [0, start - 1, start, start + 99]
    if start < 500:
        codes.append(start + 100)
    await trace_search._insert_entries(
        [entry(i, code) for i, code in enumerate(codes, 1)] + [entry(10, start, 9)]
    )
    filters = dict(size=1, instance_id=8, http_status=status)
    first = await _index_page(session, "platform", **filters)
    assert [r.status_code for r in first.items] == [start + 99]
    assert first.next_cursor
    last = await _index_page(session, "platform", cursor=first.next_cursor, **filters)
    assert [r.status_code for r in last.items] == [start]
    assert last.next_cursor is None


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [1, 10, 50])
async def test_complete_pages_with_tied_starts_and_late_decode(session, size):
    row = trace_search._project_batch(_otlp_batch())[-1]
    rows = [
        dict(row, trace_id=f"{i // 3 + 1:x}", entry_span_id=f"{i:016x}")
        for i in range(1, 102)
    ]
    rows[0]["started_ns"] += 1
    await trace_search._insert_entries(rows[::-1])
    expected = sorted(
        [(r["started_ns"], r["trace_id"], r["entry_span_id"]) for r in rows],
        reverse=True,
    )
    cursor = None
    found = []
    while True:
        page = await _index_page(session, "engine", size=size, cursor=cursor)
        found.extend((e.trace_id, e.entry_span_id) for e in page.items)
        assert len(found) <= len(rows)
        if not page.next_cursor:
            break
        assert len(page.items) == size
        cursor = page.next_cursor
    assert found == [key[1:] for key in expected]


@pytest.mark.asyncio
async def test_cleanup_by_time_and_capacity(session, monkeypatch):
    monkeypatch.setattr(trace_search.time, "time_ns", lambda: _START + 100)
    monkeypatch.setattr(trace_search, "tempo_retention_ns", lambda: 100)
    monkeypatch.setattr(trace_search, "_DELETE_BATCH", 2)
    row = trace_search._project_batch(_otlp_batch())[0]
    rows = [
        dict(row, trace_id=f"{i + 5:x}", started_ns=_START + i) for i in range(-2, 11)
    ]
    await trace_search._insert_entries(rows)
    await trace_search.prune_entries()
    assert min((await session.exec(select(Entry.started_ns))).all()) == _START
    monkeypatch.setattr(
        trace_search.envs,
        "TRACE_INDEX_MAX_BYTES",
        10 * trace_search.envs.TRACE_INDEX_ENTRY_BYTES,
    )
    await trace_search.prune_entries()
    await trace_search.prune_entries()
    starts = (
        await session.exec(select(Entry.started_ns).order_by(Entry.started_ns))
    ).all()
    assert starts == list(range(_START + 2, _START + 11))


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [2, 3])
async def test_concurrent_pruners_keep_the_same_newest_rows(
    session, monkeypatch, replicas
):
    monkeypatch.setattr(trace_search.time, "time_ns", lambda: _START + 100)
    monkeypatch.setattr(trace_search, "tempo_retention_ns", lambda: 100)
    monkeypatch.setattr(trace_search, "_DELETE_BATCH", 1)
    monkeypatch.setattr(
        trace_search.envs,
        "TRACE_INDEX_MAX_BYTES",
        10 * trace_search.envs.TRACE_INDEX_ENTRY_BYTES,
    )
    row = trace_search._project_batch(_otlp_batch())[0]
    await trace_search._insert_entries(
        [dict(row, trace_id=f"{i + 1:x}", started_ns=_START + i) for i in range(11)]
    )

    # All replicas count the same rows. Resume the slow ones after the first
    # replica has already reclaimed the excess.
    counted = asyncio.Barrier(replicas)
    finished = asyncio.Event()
    execute = AsyncSession.exec

    async def delay_after_count(self, statement, *args, **kwargs):
        result = await execute(self, statement, *args, **kwargs)
        if "count(" in str(statement).lower():
            if await counted.wait():
                await finished.wait()
        return result

    async def prune():
        try:
            await trace_search.prune_entries()
        finally:
            finished.set()

    monkeypatch.setattr(AsyncSession, "exec", delay_after_count)
    await asyncio.wait_for(asyncio.gather(*(prune() for _ in range(replicas))), 5)
    starts = (
        await session.exec(select(Entry.started_ns).order_by(Entry.started_ns))
    ).all()
    assert starts == list(range(_START + 2, _START + 11))


@pytest.mark.asyncio
async def test_capacity_cutoff_preserves_entries_tied_at_the_boundary(
    session, monkeypatch
):
    monkeypatch.setattr(trace_search.time, "time_ns", lambda: _START + 100)
    monkeypatch.setattr(trace_search, "tempo_retention_ns", lambda: 100)
    monkeypatch.setattr(
        trace_search.envs,
        "TRACE_INDEX_MAX_BYTES",
        10 * trace_search.envs.TRACE_INDEX_ENTRY_BYTES,
    )
    row = trace_search._project_batch(_otlp_batch())[0]
    starts = [-1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    await trace_search._insert_entries(
        [
            dict(row, trace_id=f"{i + 1:x}", started_ns=_START + t)
            for i, t in enumerate(starts)
        ]
    )
    await trace_search.prune_entries()
    kept = (
        await session.exec(select(Entry.started_ns).order_by(Entry.started_ns))
    ).all()
    assert kept == [_START + t for t in starts[1:]]


@pytest.mark.asyncio
async def test_partial_rejection_skips_index_batch(caplog):
    sink = trace_search.TraceIndex()
    response = ExportTraceServiceResponse()
    response.partial_success.rejected_spans = 1
    await sink.accept(_otlp_batch(), response)
    assert not sink.pending
    assert "partial Tempo rejection" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("serialized", [True, False])
async def test_projection_failure_keeps_valid_entries(monkeypatch, serialized):
    sink = trace_search.TraceIndex()
    batch = _otlp_batch()
    project = trace_search._project

    def fail_engine(span, trace_id, scope, model_id):
        if scope == "engine":
            raise ValueError
        return project(span, trace_id, scope, model_id)

    monkeypatch.setattr(trace_search, "_project", fail_engine)
    await sink.accept(
        batch.SerializeToString() if serialized else batch, ExportTraceServiceResponse()
    )
    assert [row["scope"] for row in sink.pending] == ["platform", "router"]


@pytest.mark.asyncio
async def test_undecodable_batch_is_logged(caplog):
    sink = trace_search.TraceIndex()
    await sink.accept(b"invalid protobuf", ExportTraceServiceResponse())
    assert not sink.pending
    assert "Failed to decode trace batch" in caplog.text


@pytest.mark.asyncio
async def test_cancelled_projection_holds_slot_until_thread_finishes(monkeypatch):
    sink = trace_search.TraceIndex()
    sink._projection_slots = asyncio.Semaphore(1)
    started, release = threading.Event(), threading.Event()

    def project(batch):
        started.set()
        assert release.wait(timeout=5)
        return [{"batch": batch}]

    monkeypatch.setattr(trace_search, "_project_batch", project)
    result = ExportTraceServiceResponse()
    first = asyncio.create_task(sink.accept(b"first", result))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        for _ in range(2):
            first.cancel()
            await asyncio.sleep(0)
            assert sink._projection_slots.locked()
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
    assert first.cancelled()
    await asyncio.wait_for(sink.accept(b"second", result), timeout=2)
    assert list(sink.pending) == [{"batch": b"second"}]


@pytest.mark.asyncio
async def test_flush_during_decode_keeps_the_incoming_batch(monkeypatch):
    sink = trace_search.TraceIndex()
    drained = sink.pending

    async def decode(function, *args):
        sink.pending = type(drained)()
        return function(*args)

    monkeypatch.setattr(trace_search.asyncio, "to_thread", decode)
    await sink.accept(_otlp_batch(), ExportTraceServiceResponse())
    assert not drained
    assert len(sink.pending) == 4


@pytest.mark.asyncio
async def test_shutdown_drains_pending_rows_and_retries_one_failed_write(monkeypatch):
    sink = trace_search.TraceIndex()
    insert = AsyncMock(side_effect=[RuntimeError(), None])
    monkeypatch.setattr(trace_search, "_insert_entries", insert)
    monkeypatch.setattr(trace_search.asyncio, "sleep", AsyncMock())
    await sink.accept(_otlp_batch(), ExportTraceServiceResponse())
    sink.stopped.set()
    await sink.run()
    assert insert.await_count == 2
    assert len(insert.await_args.args[0]) == 4
    assert not sink.pending


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [11, 12])
async def test_platform_usage_ambiguity_survives_pagination_and_filters(
    session, second
):
    row = trace_search._project_batch(_otlp_batch())[0]
    rows = [
        dict(
            row,
            entry_span_id=f"{i:016x}",
            started_ns=_START - i,
            request_id="shared" if i in (10, second) else f"unique-{i}",
            instance_id=i,
        )
        for i in range(1, 21)
    ]
    await trace_search._insert_entries(
        rows
        + [
            dict(rows[0], trace_id="ce", model_id=43),
            dict(rows[1], trace_id="de", scope="router"),
        ]
    )
    first = await _index_page(session, "platform")
    last = await _index_page(session, "platform", cursor=first.next_cursor)
    assert not last.next_cursor
    for item in first.items + last.items:
        assert item.usage_ambiguous == (item.request_id == "shared")
    filtered = await _index_page(session, "platform", instance_id=second)
    assert filtered.items[0].usage_ambiguous


@pytest.mark.parametrize("value", ["", "12GiB", "0", "-1", "1000", "1279"])
def test_invalid_budget_cannot_empty_trace_index(monkeypatch, caplog, value):
    monkeypatch.setenv("GPUSTACK_TRACE_INDEX_MAX_BYTES", value)
    assert trace_search.envs._trace_index_max_bytes() == 24 * 1024**3
    assert "GPUSTACK_TRACE_INDEX_MAX_BYTES" in caplog.text
    monkeypatch.setenv("GPUSTACK_TRACE_INDEX_MAX_BYTES", "1280")
    assert trace_search.envs._trace_index_max_bytes() == 1280


@pytest.mark.parametrize("span_id", [bytes(8), b"x" * 7, b"x" * 9])
def test_invalid_span_id_only_discards_its_own_entry(span_id):
    batch = _otlp_batch()
    batch.resource_spans[0].scope_spans[0].spans[0].span_id = span_id
    assert [r["scope"] for r in trace_search._project_batch(batch)] == [
        "router",
        "engine",
        "engine",
    ]


def test_project_normalizes_attributes_without_truncating_ids():
    batch = _otlp_batch()
    gateway = batch.resource_spans[0].scope_spans[0].spans[0]
    attrs = {a.key: a.value for a in gateway.attributes}
    attrs["gpustack.request_id"].string_value = "a" * 256
    attrs["response_flags"].string_value = "UC," * 100 + "DC"
    attrs["http.status_code"].string_value = "0"
    engine = batch.resource_spans[2]
    engine.resource.attributes[0].value.string_value = "b" * 300
    attrs = {a.key: a.value for a in engine.scope_spans[0].spans[0].attributes}
    attrs["rid"].string_value = "x" * 255
    platform, router, prefill, decode = trace_search._project_batch(batch)
    assert platform["request_id"] is None
    assert platform["status_code"] == 0 and platform["status_class"] is None
    assert len(platform["response_flags"]) <= 255 and platform["disconnected"]
    assert len(prefill["observed_by"]) == 255
    assert prefill["request_id"] == "x" * 255
    assert router["request_id"] == "router" and decode["request_id"] == "native"
    assert "alternate_id" not in prefill


def test_invalid_service_does_not_discard_sibling_groups():
    batch = _otlp_batch()
    batch.resource_spans[2].resource.attributes[0].value.int_value = 123
    assert [r["scope"] for r in trace_search._project_batch(batch)] == [
        "platform",
        "router",
        "engine",
    ]


@pytest.mark.asyncio
async def test_overflow_preserves_queued_records(monkeypatch, caplog):
    monkeypatch.setattr(trace_search, "_MAX_PENDING", 4)
    sink = trace_search.TraceIndex()
    await sink.accept(_otlp_batch(), ExportTraceServiceResponse())
    batch = _otlp_batch()
    for group in batch.resource_spans:
        group.scope_spans[0].spans[0].start_time_unix_nano += 10**9
    await sink.accept(batch, ExportTraceServiceResponse())
    assert len(sink.pending) == 4
    assert {row["started_ns"] for row in sink.pending} == {_START}
    assert "Trace index queue full, dropping 4 entries" in caplog.text


@pytest.mark.asyncio
async def test_write_failure_is_logged_after_retry(monkeypatch, caplog):
    sink = trace_search.TraceIndex()
    insert = AsyncMock(side_effect=RuntimeError)
    monkeypatch.setattr(trace_search, "_insert_entries", insert)
    monkeypatch.setattr(trace_search.asyncio, "sleep", AsyncMock())
    await sink.accept(_otlp_batch(), ExportTraceServiceResponse())
    sink.stopped.set()
    await sink.run()
    assert insert.await_count == 2
    assert "Failed to store 4 trace entries" in caplog.text


@pytest.mark.asyncio
async def test_cleanup_runs_at_startup_and_every_thirty_minutes(monkeypatch):
    prune = AsyncMock()
    sleep = AsyncMock(side_effect=asyncio.CancelledError)
    monkeypatch.setattr(trace_search, "prune_entries", prune)
    monkeypatch.setattr(trace_search.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await trace_search.TraceIndex().cleanup()
    prune.assert_awaited_once()
    sleep.assert_awaited_once_with(1800)


@pytest.mark.asyncio
async def test_gen_ai_request_id_remains_searchable_when_it_is_the_primary_id(session):
    batch = _otlp_batch()
    engine = batch.resource_spans[2]
    engine.resource.attributes[0].value.string_value = "vllm.prefill"
    span = engine.scope_spans[0].spans[0]
    span.name = "llm_request"
    del span.attributes[:]
    _attrs(span.attributes, **{"gen_ai.request.id": "vllm-primary"})
    await trace_search._insert_entries(trace_search._project_batch(batch))
    page = await _index_page(session, "engine", identifier="vllm-primary")
    assert [item.request_id for item in page.items] == ["vllm-primary"]
    assert not (await _index_page(session, "engine", identifier="other")).items
