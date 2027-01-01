from types import SimpleNamespace
import ssl
import time
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm.evaluator import _EvaluatorCompiler

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.config.config import Config
from gpustack.observability import request_traces as tempo_request_traces
from gpustack.routes import request_traces
from gpustack.routes.routes import management_router
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.app import create_app
from gpustack.server.db import get_session

_TRACE_URL = "/v2/models/42/request-traces"
_TRACE_ID = "abcd0000000000000000000000000000"


@pytest.fixture(scope="module")
def trace_app():
    app = FastAPI()
    app.include_router(management_router)
    register_handlers(app)
    return app


@pytest.fixture
def trace_client(monkeypatch, trace_app):
    ctx = TenantContext(
        user=SimpleNamespace(id=7, kind=PrincipalType.USER),
        is_platform_admin=True,
        current_principal_id=11,
        org_role=None,
    )
    cfg = SimpleNamespace(
        effective_trace_otlp_endpoint=None,
        get_trace_query_url=Mock(return_value=None),
        log_otlp_endpoint=None,
    )
    trace_app.dependency_overrides[get_current_user] = lambda: ctx.user
    trace_app.dependency_overrides[get_tenant_context] = lambda: ctx
    trace_app.dependency_overrides[get_session] = lambda: None
    monkeypatch.setattr(request_traces, "get_global_config", lambda: cfg)
    monkeypatch.setattr(
        request_traces.Model,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(owner_principal_id=11)),
    )
    trace_app.state.tempo_query_client = None
    with TestClient(trace_app) as client:
        yield client, ctx, cfg
    trace_app.dependency_overrides.clear()


@pytest.mark.parametrize("tracing", [False, True])
@pytest.mark.parametrize("logs", [False, True])
@pytest.mark.parametrize("client_ready", [False, True, None])
def test_capabilities_report_trace_availability(
    trace_client, monkeypatch, tracing, logs, client_ready
):
    client, _, cfg = trace_client
    if tracing:
        cfg.effective_trace_otlp_endpoint = "tempo:4317"
        cfg.get_trace_query_url.return_value = "http://tempo:3200"
    if logs:
        cfg.log_otlp_endpoint = "https://loki.test/otlp/v1/logs"
    monkeypatch.setattr(
        client.app.state, "http_client_no_proxy", object(), raising=False
    )
    monkeypatch.setattr(
        client.app.state,
        "tempo_query_client",
        object() if client_ready else None,
        raising=False,
    )
    if client_ready is None:
        monkeypatch.delattr(client.app.state, "tempo_query_client")
    response = client.get(f"{_TRACE_URL}/capabilities")
    assert response.status_code == 200
    assert response.json() == {
        "tracing_enabled": tracing,
        "trace_query_configured": tracing and bool(client_ready),
    }
    if tracing and not client_ready:
        response = client.get(f"{_TRACE_URL}/{_TRACE_ID}")
        assert response.status_code == 503
        assert response.json()["message"] == "Trace query client is unavailable"


@pytest.mark.parametrize(
    "suffix",
    [
        "/capabilities",
        "",
        "?scope=platform",
        f"/{_TRACE_ID}",
        f"/{_TRACE_ID}?scope=engine&entry_span_id=0000000000000001",
    ],
)
@pytest.mark.parametrize("model_owner", [11, None])
@pytest.mark.parametrize(
    "role,principal_id,personal,is_admin,system,expected",
    [
        (OrgRole.OWNER, 11, False, False, None, 200),
        (OrgRole.OWNER, 12, False, False, None, 404),
        (OrgRole.MEMBER, 11, False, False, None, 403),
        (OrgRole.MEMBER, 12, False, False, None, 403),
        (None, 11, True, False, None, 403),
        (None, 11, False, True, None, 200),
        (None, 12, False, True, None, 404),
        (None, None, False, True, None, 200),
        (None, None, False, False, "worker", 403),
        (None, None, False, False, "server", 403),
    ],
)
def test_query_routes_check_role_and_model_visibility(
    trace_client,
    monkeypatch,
    model_owner,
    suffix,
    role,
    principal_id,
    personal,
    is_admin,
    system,
    expected,
):
    client, ctx, cfg = trace_client
    monkeypatch.setattr(
        request_traces.Model,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(owner_principal_id=model_owner)),
    )
    if model_owner is None and expected == 200 and principal_id is not None:
        expected = 404
    ctx.org_role = role
    ctx.current_principal_id = principal_id
    ctx.current_is_personal_scope = personal
    ctx.is_platform_admin = is_admin
    if personal:
        ctx.user.id = principal_id
    if system:
        ctx.user.kind = PrincipalType.SYSTEM
        ctx.user.name = "system/worker/test"
        ctx.user.id = None if system == "server" else 7
    # Capabilities is available without Tempo. The list and detail resolve
    # caller/model visibility before checking the missing Tempo configuration.
    client.app.state.tempo_query_client = object()
    if expected == 200 and suffix != "/capabilities":
        expected = 503
    assert client.get(_TRACE_URL + suffix).status_code == expected
    if expected in (403, 404):
        cfg.get_trace_query_url.assert_not_called()


@pytest.mark.parametrize("view", ["list", "detail"])
def test_owner_only_gets_own_branch_of_exact_trace(trace_client, monkeypatch, view):
    client, ctx, cfg = trace_client
    ctx.is_platform_admin = False
    ctx.org_role = OrgRole.OWNER
    cfg.effective_trace_otlp_endpoint = "tempo:4317"
    cfg.get_trace_query_url.return_value = "http://tempo:3200"
    client.app.state.tempo_query_client = tempo_request_traces.TempoQueryClient(Mock())
    now = time.time_ns()
    own_span_id = "0000000000000002"
    foreign_span_id = "0000000000000001"

    def span(span_id, parent_id, model_id, request_id):
        return {
            "spanId": span_id,
            "parentSpanId": parent_id,
            "name": request_id,
            "startTimeUnixNano": str(now - 500_000_000),
            "endTimeUnixNano": str(now),
            "attributes": [
                {"key": "gpustack.model_id", "value": {"intValue": model_id}},
                {"key": "gpustack.request_id", "value": {"stringValue": request_id}},
            ],
        }

    payload = {
        "batches": [
            {
                "resource": {
                    "attributes": [
                        {
                            "key": "service.name",
                            "value": {"stringValue": "gpustack.server"},
                        },
                    ],
                },
                "scopeSpans": [
                    {
                        "spans": [
                            span(foreign_span_id, None, 99, "foreign-request"),
                            span(own_span_id, foreign_span_id, 42, "own-request"),
                        ],
                    },
                ],
            }
        ]
    }

    if view == "list":
        payload = _search_result(
            _search_entry(1, "own-request", model_id=99, start=now - 500_000_000),
            _search_entry(2, "own-request", start=now - 500_000_000),
        )
    client.app.state.tempo_query_client.get_json = AsyncMock(return_value=payload)
    session = SimpleNamespace(
        exec=AsyncMock(return_value=[("own-request", 8, True, 9, 10, 200, None)])
    )
    client.app.dependency_overrides[get_session] = lambda: session

    detail_url = f"{_TRACE_URL}/{_TRACE_ID}"
    response = (
        client.get(_TRACE_URL, params={"q": "own-request"})
        if view == "list"
        else client.get(detail_url)
    )
    assert response.status_code == 200, response.text
    result = response.json()
    if view == "list":
        (row,) = result["items"]
        client.app.state.tempo_query_client.get_json.assert_awaited_once()
    else:
        row = result["request"]
        (own_span,) = result["spans"]
        assert own_span["id"] == own_span_id
        assert own_span["parent_id"] is None
        assert result["span_count"] == 1
        assert (
            client.get(
                detail_url, params={"entry_span_id": foreign_span_id}
            ).status_code
            == 404
        )
        assert (
            client.get(detail_url, params={"request_id": "foreign-request"}).status_code
            == 404
        )
    assert row["request_id"] == "own-request"
    assert row["entry_span_id"] == own_span_id
    assert row["request_metrics"] == {
        "ttft_ms": 8,
        "input_tokens": 9,
        "output_tokens": 10,
    }
    session.exec.assert_awaited_once()
    statement = session.exec.await_args.args[0].compile()
    assert statement.params["model_id_1"] == 42
    assert "owner_principal_id_1" not in statement.params
    assert statement.params["request_id_1"] == ["own-request"]


def _search_entry(number, request_id, model_id=42, start=100_000_000_000):
    attrs = {
        "service.name": "gpustack.higress",
        "http.method": "POST",
        "http.status_code": "200",
        "upstream_cluster": f"outbound|80||model-{model_id}-7.dns",
        "gpustack.request_id": request_id,
    }
    return {
        "spanID": f"{number:016x}",
        "name": "request",
        "startTimeUnixNano": str(start),
        "durationNanos": "32000000",
        "attributes": [
            {"key": k, "value": {"stringValue": v}} for k, v in attrs.items()
        ],
    }


def _search_result(*spans, trace_id=_TRACE_ID):
    return {
        "traces": [
            {
                "traceID": trace_id,
                "startTimeUnixNano": spans[0]["startTimeUnixNano"],
                "spanSets": [{"matched": 1, "spans": [span]} for span in spans],
            }
        ]
    }


@pytest.fixture
def search_client(trace_client):
    client, _, cfg = trace_client
    cfg.effective_trace_otlp_endpoint = "tempo:4317"
    cfg.get_trace_query_url.return_value = "http://tempo:3200"
    tempo = client.app.state.tempo_query_client = tempo_request_traces.TempoQueryClient(
        Mock()
    )
    tempo.get_json = AsyncMock(return_value={"traces": []})
    session = SimpleNamespace(exec=AsyncMock(return_value=[]))
    client.app.dependency_overrides[get_session] = lambda: session
    return client, tempo, session


def test_followup_accepts_small_clock_skew_between_replicas(search_client, monkeypatch):
    client, tempo, _ = search_client
    monkeypatch.setattr(request_traces, "time", SimpleNamespace(time=lambda: 100000))
    params = {"start": 13603, "end": 100003, "page_size": 40}
    assert client.get(_TRACE_URL, params=params).status_code == 200
    assert tempo.get_json.await_args.args[1]["end"] == 100003


@pytest.mark.parametrize(
    "page_size,times",
    [
        (20, [(t, t) for t in range(100, 121)] + [(93, 113), (91, 91)]),
        (3, [(100, 100)] * 7 + [(91, 107)] * 8),
        (20, [(t, t + (t % 26 + 5 if t % 5 == 0 else 0)) for t in range(100, 220)]),
    ],
)
def test_older_traces_can_fill_a_page_with_later_entries(
    search_client, page_size, times
):
    client, tempo, _ = search_client
    traces = []
    # Tempo limits by trace start. A fallback can enter this model much later.
    for i, (root, entry) in enumerate(times + [(94, 250)], 1):
        span = _search_entry(i, str(i), start=entry * 10**9 + i)
        trace = _search_result(span, trace_id=f"{i:x}")["traces"][0]
        trace["startTimeUnixNano"] = str(root * 10**9 + i)
        traces.append(trace)
    traces.sort(key=lambda trace: int(trace["startTimeUnixNano"]), reverse=True)

    def search(url, params):
        assert url.endswith("/api/search")
        candidates = [
            t for t in traces if int(t["startTimeUnixNano"]) < params["end"] * 10**9
        ]
        return {"traces": candidates[: params["limit"]]}

    tempo.get_json.side_effect = search
    params = {"start": 90, "end": 250, "page_size": page_size}
    seen = set()
    for batch in range(1, 16):
        response = client.get(_TRACE_URL, params=params)
        assert response.status_code == 200
        assert tempo.get_json.await_count == batch
        sample = response.json()
        assert not sample["truncated"]
        starts = [row["started_at_ms"] for row in sample["items"]]
        assert starts == sorted(starts, reverse=True)
        seen.update(row["request_id"] for row in sample["items"])
        params = sample["next_query"]
        if not params:
            break
        assert params["original_end"] == 250
    assert params is None
    assert seen == {str(i) for i in range(1, len(times) + 1)}


@pytest.mark.parametrize(
    "params",
    [
        {"original_end": 110},
        {"start": 90, "end": 100, "original_end": 99},
        {"start": 90, "end": 100, "original_end": 90 + 7 * 86400 + 1},
        {"start": 90, "end": 100, "original_end": 10**350},
        {"start": 90, "end": 100, "original_end": 3600},
    ],
)
def test_invalid_followup_range_never_queries_tempo(search_client, monkeypatch, params):
    client, tempo, _ = search_client
    monkeypatch.setattr(request_traces, "time", SimpleNamespace(time=lambda: 3000))
    assert client.get(_TRACE_URL, params=params).status_code == 400
    tempo.get_json.assert_not_awaited()


def test_custom_trace_query_preserves_exact_time_bounds(search_client, monkeypatch):
    client, tempo, _ = search_client
    search = AsyncMock(return_value=request_traces.RequestTraceSamples(items=[]))
    monkeypatch.setattr(request_traces, "search_platform_requests", search)
    end = int(time.time()) - 300
    start = end - 23
    params = dict(
        start=start,
        end=end,
        page_size=9,
        instance_id=7,
        scope="platform",
        q="req-1",
        http_status="disconnected",
        min_duration_ms=500,
    )
    response = client.get(_TRACE_URL, params=params)
    assert response.status_code == 200
    assert response.json() == {"items": [], "next_query": None, "truncated": False}
    search.assert_awaited_once_with(
        tempo,
        "http://tempo:3200",
        42,
        start=start,
        end=end,
        original_end=None,
        limit=9,
        instance_id=7,
        identifier="req-1",
        http_status="disconnected",
        min_duration_ms=500,
    )


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [
        ("548C943A36F8D9EC", "548C943A36F8D9EC"),
        ("0000000000000000548c943a36f8d9ec", "0000000000000000548c943a36f8d9ec"),
        ("8559ada689f94d5bafbe6de1d37447e9", "8559ada689f94d5bafbe6de1d37447e9"),
        (
            "a0000000-0000-4000-8000-000000000001",
            "a0000000-0000-4000-8000-000000000001",
        ),
        ("  Tenant-a/0012  ", "  Tenant-a/0012  "),
        ("a" * 255, "a" * 255),
        ("", None),
    ],
)
def test_trace_list_accepts_copied_identifiers(
    trace_client, monkeypatch, identifier, expected
):
    client, _, cfg = trace_client
    cfg.effective_trace_otlp_endpoint = "tempo:4317"
    cfg.get_trace_query_url.return_value = "http://tempo:3200"
    client.app.state.tempo_query_client = object()
    search = AsyncMock(return_value=request_traces.RequestTraceSamples(items=[]))
    monkeypatch.setattr(request_traces, "search_platform_requests", search)

    response = client.get(_TRACE_URL, params={"q": identifier, "page_size": 10})
    assert response.status_code == 200
    assert search.await_args.kwargs["identifier"] == expected


def test_trace_list_rejects_oversized_identifier_before_querying_tempo(
    trace_client, monkeypatch
):
    client, _, cfg = trace_client
    cfg.effective_trace_otlp_endpoint = "tempo:4317"
    cfg.get_trace_query_url.return_value = "http://tempo:3200"
    client.app.state.tempo_query_client = object()
    search = AsyncMock()
    monkeypatch.setattr(request_traces, "search_platform_requests", search)

    response = client.get(_TRACE_URL, params={"q": "a" * 256})

    assert response.status_code == 400
    assert response.json()["message"] == (
        "Trace search identifier must be at most 255 characters"
    )
    assert response.json()["details"]["code"] == "trace_request_id_too_long"
    search.assert_not_called()


def test_unknown_identifier_returns_empty_sample(search_client):
    client, tempo, session = search_client
    response = client.get(_TRACE_URL, params={"q": "chatcmpl-example"})
    assert response.status_code == 200
    assert response.json() == {"items": [], "next_query": None, "truncated": False}
    tempo.get_json.assert_awaited_once()
    session.exec.assert_not_awaited()


@pytest.mark.parametrize(
    "params",
    [
        {"scope": "platform", "outcome": "error"},
        {"no_engine": "true"},
        {"scope": "engine"},
        {"scope": "router", "http_status": "2xx"},
        {"cursor": "obsolete"},
    ],
)
def test_unsupported_filters_do_not_silently_expand_scope(search_client, params):
    client, tempo, session = search_client
    assert client.get(_TRACE_URL, params=params).status_code == 400
    tempo.get_json.assert_not_awaited()
    session.exec.assert_not_awaited()


@pytest.mark.parametrize(
    "params",
    [
        {"instance_id": 0},
        {"instance_id": -1},
        {"instance_id": 2_147_483_648},
        {"page_size": 0},
        {"page_size": 201},
        {"min_duration_ms": -1},
        {"min_duration_ms": 2_147_483_648},
        {"http_status": "error"},
    ],
)
def test_out_of_bounds_filters_never_reach_tempo(search_client, params):
    client, tempo, _ = search_client
    assert client.get(_TRACE_URL, params=params).status_code == 422
    tempo.get_json.assert_not_awaited()


@pytest.mark.parametrize("identifier", ["0" + "a" * 31, "a" * 31, "0" * 31 + "2"])
def test_platform_search_preserves_usage_for_short_trace_ids(search_client, identifier):
    client, tempo, session = search_client
    tempo.get_json.return_value = _search_result(
        _search_entry(12, "req"), trace_id=identifier
    )
    session.exec.return_value = [("req", 7, True, 3, 4, None, "/v1/chat/completions")]
    response = client.get(_TRACE_URL, params=dict(q="req", start=90, end=110))
    assert response.status_code == 200
    (row,) = response.json()["items"]
    assert row["trace_id"] == identifier.lstrip("0")
    assert row["path"] == "/v1/chat/completions"
    assert row["status_code"] == 200
    assert row["request_metrics"]["ttft_ms"] == 7
    session.exec.assert_awaited_once()


@pytest.mark.parametrize(
    "filters", [{"http_status": "5xx"}, {"instance_id": 7}, {"min_duration_ms": 1000}]
)
def test_filtered_failure_cannot_inherit_successful_retry_metrics(
    search_client, filters
):
    client, tempo, session = search_client
    entry = _search_entry(1, "shared")
    entry["durationNanos"] = "2100000000"
    for attr in entry["attributes"]:
        if attr["key"] == "http.status_code":
            attr["value"]["stringValue"] = "503"
    tempo.get_json.return_value = _search_result(entry)
    session.exec.return_value = [("shared", 57, True, 101, 32, 200, None)]
    response = client.get(_TRACE_URL, params={"start": 90, "end": 110, **filters})
    assert response.status_code == 200
    (row,) = response.json()["items"]
    assert row["status_code"] == 503
    assert row["request_metrics"] is None
    tempo.get_json.assert_awaited_once()


def test_sample_queries_usage_once_for_unambiguous_ids(search_client):
    client, tempo, session = search_client
    tempo.get_json.return_value = _search_result(
        _search_entry(3, "unique"),
        _search_entry(2, "shared"),
        _search_entry(1, "shared"),
    )
    session.exec.return_value = [("unique", 10, True, 3, 4, 200, None)]
    response = client.get(_TRACE_URL, params={"start": 90, "end": 110})
    assert response.status_code == 200
    items = response.json()["items"]
    assert {r["request_id"] for r in items} == {"shared", "unique"}
    for item in items:
        if item["request_id"] == "shared":
            assert item["request_metrics"] is None
        else:
            assert item["request_metrics"] == {
                "ttft_ms": 10,
                "input_tokens": 3,
                "output_tokens": 4,
            }
    session.exec.assert_awaited_once()
    assert session.exec.await_args.args[0].compile().params["request_id_1"] == [
        "unique"
    ]


@pytest.mark.parametrize("entry_id", [1, 2])
def test_platform_detail_omits_usage_for_a_shared_request_id(trace_client, entry_id):
    from tests.observability.test_trace_entry_detail import _gateway

    client, _, cfg = trace_client
    cfg.effective_trace_otlp_endpoint = "tempo:4317"
    cfg.get_trace_query_url.return_value = "http://tempo:3200"
    tempo = tempo_request_traces.TempoQueryClient(Mock())
    batches = [
        _gateway(1, None, "outbound|80||model-42-7.static", "200"),
        _gateway(2, 1, "outbound|80||model-42-8.static", "400"),
    ]
    tempo.get_json = AsyncMock(return_value={"batches": batches})
    client.app.state.tempo_query_client = tempo
    session = SimpleNamespace(exec=AsyncMock())
    client.app.dependency_overrides[get_session] = lambda: session

    entry_span_id = f"{entry_id:016x}"
    response = client.get(
        f"{_TRACE_URL}/{_TRACE_ID}",
        params={"scope": "platform", "entry_span_id": entry_span_id},
    )
    assert response.status_code == 200
    row = response.json()["request"]
    assert row["entry_span_id"] == entry_span_id
    assert row["request_metrics"] is None
    assert "usage_ambiguous" not in row
    session.exec.assert_not_awaited()
    tempo.get_json.assert_awaited_once()
    assert tempo.get_json.await_args.args[0].endswith(f"/api/traces/{_TRACE_ID}")


def test_scoped_engine_detail_uses_exact_entry_and_skips_usage(
    trace_client, monkeypatch
):
    client, _, cfg = trace_client
    cfg.effective_trace_otlp_endpoint = "tempo:4317"
    cfg.get_trace_query_url.return_value = "http://tempo:3200"
    client.app.state.tempo_query_client = object()
    entry_id = "abcd000000000001"
    row = request_traces.RequestTraceRecord(
        trace_id=_TRACE_ID,
        entry_span_id=entry_id,
        request_id="native-1",
        observation_source="engine",
        started_at_ms=0,
        duration_ms=10,
        observed_by="vllm",
        path=None,
        status_code=None,
        outcome="unknown",
        stream=None,
        instance_id=7,
        has_engine=True,
        engine=None,
    )
    lookup = AsyncMock(
        return_value=request_traces.RequestTraceDetail(
            request=row, spans=[], span_count=0
        )
    )
    monkeypatch.setattr(request_traces, "get_request_trace", lookup)
    url = f"{_TRACE_URL}/{_TRACE_ID}"
    assert client.get(url, params={"scope": "engine"}).status_code == 400
    response = client.get(url, params={"scope": "engine", "entry_span_id": entry_id})
    assert response.status_code == 200
    assert lookup.await_args.kwargs["scope"] == "engine"
    assert response.json()["request"]["request_metrics"] is None


def test_trace_list_defaults_to_one_search_for_20_samples_in_24_hours(search_client):
    client, tempo, session = search_client
    response = client.get(_TRACE_URL)
    assert response.status_code == 200
    assert response.json() == {"items": [], "next_query": None, "truncated": False}
    tempo.get_json.assert_awaited_once()
    url, params = tempo.get_json.await_args.args
    assert url == "http://tempo:3200/api/search"
    assert params["limit"] == 21
    assert params["end"] - params["start"] == 86400
    session.exec.assert_not_awaited()


@pytest.mark.parametrize("client_state", ["ready", "unavailable", "missing"])
def test_trace_queries_use_the_dedicated_tls_client(
    trace_client, monkeypatch, client_state
):
    client, _, cfg = trace_client
    cfg.effective_trace_otlp_endpoint = "tempo:4317"
    cfg.get_trace_query_url.return_value = "https://tempo:3200"
    client.app.state.http_client_no_proxy = object()
    credentials_available = client_state == "ready"
    tls_client = object() if credentials_available else None
    monkeypatch.setattr(
        client.app.state, "tempo_query_client", tls_client, raising=False
    )
    if client_state == "missing":
        monkeypatch.delattr(client.app.state, "tempo_query_client", raising=False)
    search = AsyncMock(return_value=None)
    monkeypatch.setattr(request_traces, "get_request_trace", search)

    response = client.get(f"{_TRACE_URL}/{_TRACE_ID}")

    if credentials_available:
        assert response.status_code == 404
        assert search.await_args.args[0] is tls_client
    else:
        assert response.status_code == 503
        search.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mutual_tls", [False, True])
async def test_tempo_connection_pool_is_independent_and_closed_with_app(
    tmp_path, monkeypatch, mutual_tls
):
    cfg = Config(
        data_dir=str(tmp_path),
        gateway_mode="disabled",
        jwt_secret_key="test-key",
        trace_otlp_endpoint="tempo:4317",
        trace_query_url="https://tempo:3200" if mutual_tls else "http://tempo:3200",
        trace_query_tls_dir=str(tmp_path) if mutual_tls else None,
    )
    context = ssl.create_default_context()
    load_cert_chain = Mock()
    monkeypatch.setattr(context, "load_cert_chain", load_cert_chain)
    create_context = Mock(return_value=context)
    monkeypatch.setattr(
        "gpustack.observability.tempo.ssl.create_default_context", create_context
    )

    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        tempo = app.state.tempo_query_client
        shared = app.state.http_client_no_proxy
        assert tempo.http.connector is not shared.connector
        assert not tempo.http.connector.force_close
        assert shared.connector.force_close
        assert not tempo.http.trust_env

    assert tempo.http.closed
    if mutual_tls:
        create_context.assert_called_once_with(cafile=str(tmp_path / "ca.crt"))
        load_cert_chain.assert_called_once_with(
            tmp_path / "client.crt", tmp_path / "client.key"
        )
    else:
        create_context.assert_not_called()
        load_cert_chain.assert_not_called()


@pytest.mark.parametrize("query", [None, "missing-id"])
def test_incomplete_tempo_search_does_not_report_no_matches(search_client, query):
    client, tempo, session = search_client
    tempo.get_json.return_value = {
        "traces": [],
        "metrics": {"completedJobs": 1, "totalJobs": 9},
    }
    response = client.get(_TRACE_URL, params={"q": query} if query else {})
    assert response.status_code == 503
    assert response.json()["message"] == "Trace query returned incomplete data"
    session.exec.assert_not_awaited()
    tempo.get_json.assert_awaited_once()


@pytest.mark.parametrize(
    ("flags", "stream", "usage_status", "keep_ttft"),
    [
        ("DC", None, 500, True),
        ("UC, DC", True, None, True),
        ("DC", None, 503, False),
        ("-", None, 500, True),
        ("UC", True, None, True),
        (None, True, 500, True),
        (None, None, None, True),
        ("-", True, 503, False),
        (None, False, 500, False),
    ],
)
def test_interrupted_response_preserves_only_observed_first_chunk_latency(
    search_client, flags, stream, usage_status, keep_ttft
):
    client, tempo, session = search_client
    entry = _search_entry(1, "interrupted")
    if flags:
        entry["attributes"].append(
            {"key": "response_flags", "value": {"stringValue": flags}}
        )
    if stream is not None:
        entry["attributes"].append(
            {"key": "gpustack.stream", "value": {"boolValue": stream}}
        )
    tempo.get_json.return_value = _search_result(entry)
    session.exec.return_value = [("interrupted", 27, False, 9, 4, usage_status, None)]
    response = client.get(_TRACE_URL, params={"start": 90, "end": 110})
    assert response.status_code == 200
    (row,) = response.json()["items"]
    if keep_ttft:
        assert row["request_metrics"] == {
            "ttft_ms": 27,
            "input_tokens": None,
            "output_tokens": None,
        }
    else:
        assert row["request_metrics"] is None


@pytest.mark.parametrize(
    ("window", "seconds"), [("5m", 300), ("3h", 10800), ("7d", 604800)]
)
def test_trace_search_supports_the_monitoring_presets(
    trace_client, monkeypatch, window, seconds
):
    client, _, cfg = trace_client
    cfg.effective_trace_otlp_endpoint = "tempo:4317"
    cfg.get_trace_query_url.return_value = "http://tempo:3200"
    client.app.state.tempo_query_client = object()
    search = AsyncMock(return_value=request_traces.RequestTraceSamples(items=[]))
    monkeypatch.setattr(request_traces, "search_platform_requests", search)

    response = client.get(_TRACE_URL, params={"window": window})
    assert response.status_code == 200
    assert (
        search.await_args.kwargs["end"] - search.await_args.kwargs["start"] == seconds
    )

    response = client.get(_TRACE_URL, params={"window": "8d"})
    assert response.status_code == 400
    assert search.await_count == 1


@pytest.mark.parametrize(
    "offsets", [(None, -600), (-300, -600), (-604900, -10), (-10, 600)]
)
def test_invalid_trace_range_never_queries_tempo(trace_client, monkeypatch, offsets):
    client, _, _ = trace_client
    search = AsyncMock()
    monkeypatch.setattr(request_traces, "search_platform_requests", search)
    now = int(time.time())
    params = {
        key: now + offset
        for key, offset in zip(("start", "end"), offsets)
        if offset is not None
    }
    response = client.get(_TRACE_URL, params=params)
    assert response.status_code == 400
    search.assert_not_awaited()


@pytest.mark.parametrize("view", ["list", "detail"])
@pytest.mark.parametrize("usage_owner", [11, None, 99])
def test_trace_views_use_gateway_request_metrics(
    trace_client, monkeypatch, view, usage_owner
):
    client, ctx, cfg = trace_client
    ctx.is_platform_admin = False
    ctx.org_role = OrgRole.OWNER
    cfg.effective_trace_otlp_endpoint = "tempo:4317"
    cfg.get_trace_query_url.return_value = "http://tempo:3200"
    client.app.state.tempo_query_client = object()
    trace_id = "548c943a36f8d9ec"
    request_ids = [f"f0000000-0000-4000-8000-{index:012d}" for index in range(5)]
    rows = [
        request_traces.RequestTraceRecord(
            trace_id=trace_id,
            request_id=request_id,
            started_at_ms=0,
            duration_ms=200,
            observed_by="gpustack.higress",
            path="/v1/chat/completions",
            status_code=200,
            outcome="success",
            stream=True,
            instance_id=7,
            has_engine=True,
            engine={"ttft_ms": 95, "input_tokens": 13, "output_tokens": 99},
        )
        for request_id in request_ids
    ]
    metrics = [
        (request_ids[0], 123, True, 21, 2),
        (request_ids[1], 27, False, 9, 4),
        (request_ids[2], 70, False, 99, 0),
        (request_ids[2], 200, True, 21, 3),
        (request_ids[3], None, True, 21, 0),
    ]
    usage = [
        ModelUsageDetails(
            model_id=42,
            owner_principal_id=usage_owner,
            request_id=request_id,
            status_code=200,
            ttft_ms=ttft,
            completed=completed,
            prompt_token_count=inputs,
            completion_token_count=outputs,
        )
        for request_id, ttft, completed, inputs, outputs in metrics
    ]
    usage.extend(
        [
            ModelUsageDetails(
                **{**usage[0].model_dump(), "model_id": 43, "ttft_ms": 999}
            ),
            ModelUsageDetails(
                **{
                    **usage[0].model_dump(),
                    "request_id": "another-request",
                    "ttft_ms": 999,
                }
            ),
        ]
    )

    async def select_metrics(statement):
        matches = _EvaluatorCompiler(ModelUsageDetails).process(statement.whereclause)
        selected = [row for row in usage if matches(row)]
        assert all(row.model_id == 42 for row in selected)
        expected_ids = request_ids[:1] if view == "detail" else request_ids
        assert all(row.request_id in expected_ids for row in selected)
        return [
            (
                row.request_id,
                row.ttft_ms,
                row.completed,
                row.prompt_token_count,
                row.completion_token_count,
                row.status_code,
                row.request_path,
            )
            for row in selected
        ]

    session = SimpleNamespace(exec=AsyncMock(side_effect=select_metrics))
    client.app.dependency_overrides[get_session] = lambda: session

    url = _TRACE_URL
    params = {}
    if view == "detail":
        monkeypatch.setattr(
            request_traces,
            "get_request_trace",
            AsyncMock(
                return_value=request_traces.RequestTraceDetail(
                    request=rows[0], spans=[], span_count=0
                )
            ),
        )
        url += f"/{trace_id}"
        params["request_id"] = request_ids[0]
    else:
        monkeypatch.setattr(
            request_traces,
            "search_platform_requests",
            AsyncMock(return_value=request_traces.RequestTraceSamples(items=rows)),
        )

    response = client.get(url, params=params)
    assert response.status_code == 200
    data = response.json()
    expected = {"ttft_ms": 123, "input_tokens": 21, "output_tokens": 2}
    if view == "detail":
        assert data["request"]["request_metrics"] == expected
        assert data["request"]["engine"]["ttft_ms"] == 95
    else:
        assert [row["request_metrics"] for row in data["items"]] == [
            expected,
            {"ttft_ms": 27, "input_tokens": None, "output_tokens": None},
            None,
            {"ttft_ms": None, "input_tokens": 21, "output_tokens": 0},
            None,
        ]
    session.exec.assert_awaited_once()
    statement = session.exec.await_args.args[0].compile()
    assert "model_usage_details.model_id =" in str(statement)
    assert "model_usage_details.owner_principal_id" not in str(statement)
    assert statement.params["model_id_1"] == 42
    assert set(statement.params["request_id_1"]) == set(
        request_ids[:1] if view == "detail" else request_ids
    )


def test_native_trace_detail_selects_the_entry_without_querying_usage(
    trace_client, monkeypatch
):
    client, _, cfg = trace_client
    cfg.effective_trace_otlp_endpoint = "tempo:4317"
    cfg.get_trace_query_url.return_value = "http://tempo:3200"
    http = client.app.state.tempo_query_client = object()
    trace_id = "abcd0000000000000000000000000000"
    entry_span_id = "abcdef0000000001"
    detail = request_traces.RequestTraceDetail(
        request=request_traces.RequestTraceRecord(
            trace_id=trace_id,
            entry_span_id=entry_span_id,
            observation_source="engine",
            request_id=None,
            started_at_ms=0,
            duration_ms=123,
            observed_by="vllm",
            path=None,
            status_code=None,
            outcome="unknown",
            stream=None,
            instance_id=7,
            has_engine=True,
            engine=None,
        ),
        spans=[],
        span_count=0,
    )
    lookup = AsyncMock(return_value=detail)
    monkeypatch.setattr(request_traces, "get_request_trace", lookup)
    session = SimpleNamespace(exec=AsyncMock())
    client.app.dependency_overrides[get_session] = lambda: session
    url = f"{_TRACE_URL}/{trace_id}"

    response = client.get(
        url, params={"entry_span_id": entry_span_id.upper(), "request_id": "Tenant/001"}
    )
    assert response.status_code == 200
    assert response.json()["request"]["entry_span_id"] == entry_span_id
    lookup.assert_awaited_once_with(
        http, "http://tempo:3200", 42, trace_id, "Tenant/001", entry_span_id, scope=None
    )
    session.exec.assert_not_awaited()
    assert client.get(url, params={"entry_span_id": "invalid"}).status_code == 422


@pytest.mark.asyncio
async def test_missing_managed_ingest_credentials_fail_startup(tmp_path):
    cfg = Config(
        data_dir=str(tmp_path),
        gateway_mode="disabled",
        jwt_secret_key="test-key",
        trace_otlp_endpoint="tempo:4317",
        trace_ingest_url="https://tempo:4318/v1/traces",
        trace_otlp_tls_dir=str(tmp_path / "missing-credentials"),
    )
    app = create_app(cfg)
    with pytest.raises(FileNotFoundError):
        async with app.router.lifespan_context(app):
            pytest.fail("Server must not advertise an unusable authenticated receiver")
    assert app.state.http_client.closed
    assert app.state.http_client_no_proxy.closed
