"""Where a deployment without replicas sends its requests, and who may wake it."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.testclient import TestClient

from gpustack.api.auth import GATEWAY_AUTH_TOKEN_HEADER, GATEWAY_ENTRY_TOKEN_HEADER
from gpustack.gateway.client import McpBridgeRegistry
from gpustack.gateway.utils import router_header_key
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.model_routes import TargetStateEnum
from gpustack.schemas.models import (
    AutoscalingPolicy,
    ModelStateEnum,
    ScalingRunIntentEnum,
    ScalingSchedule,
    ScalingStatus,
    ScalingStoppedByEnum,
)
from gpustack.server.replicas import cold_start
from gpustack.server import controllers

TOKEN = "gateway-token"


class Gate:
    def __init__(self, covered=True):
        self.covered = covered
        self.handled = []

    def prepares(self, model):
        return True

    def covers(self, model):
        return self.covered

    async def handle(self, model_id, scope, receive, send):
        self.handled.append(model_id)
        await PlainTextResponse("held")(scope, receive, send)


@pytest.fixture
def config(monkeypatch):
    config = SimpleNamespace(
        gateway_mode=GatewayModeEnum.embedded,
        get_derived_entry_token=lambda: TOKEN,
    )
    monkeypatch.setattr(cold_start, "get_global_config", lambda: config)
    monkeypatch.setattr(
        "gpustack.gateway.get_gpustack_higress_registry",
        lambda cfg: McpBridgeRegistry(
            type="static", name="gpustack", port=80, domain="127.0.0.1:30080"
        ),
    )
    return config


@pytest.fixture
def gate(config):
    gate = Gate()
    cold_start.install_gate(gate)
    yield gate
    cold_start.install_gate(None)


def _model(replicas=0, status=None, schedule=None, policy=None, id=7, state=None):
    return SimpleNamespace(
        id=id,
        name="m",
        replicas=replicas,
        scaling_status=status,
        scaling_schedule=schedule,
        autoscaling_policy=policy,
        deleted_at=None,
        state=state,
        ready_replicas=0,
    )


def _target(id, weight=0, fallback=None, model_id=7):
    return SimpleNamespace(
        id=id,
        weight=weight,
        fallback_status_codes=fallback,
        model_id=model_id,
        provider_id=None,
        deleted_at=None,
    )


def _entry(model_id):
    return McpBridgeRegistry(
        type="static", name=f"model-{model_id}-0", port=80, domain="127.0.0.1:1"
    )


def _instance(model_id):
    return McpBridgeRegistry(
        type="static", name=f"model-{model_id}-30", port=80, domain="10.0.0.1:1"
    )


def _provider():
    return McpBridgeRegistry(
        type="dns", name="provider-9", port=443, domain="api.example.com"
    )


@pytest.mark.parametrize(
    "mode, upstreams, expected",
    [
        ("external", [_entry(7)], True),
        ("incluster", [_entry(7), _entry(8)], True),
        ("embedded", [_entry(7)], False),
        ("external", [_instance(7)], False),
        ("external", [_provider()], False),
        ("external", [_entry(7), _instance(8)], False),
        ("external", [_entry(7), _provider()], False),
        ("external", [], False),
    ],
)
def test_only_a_route_of_entries_may_ask_another_server(mode, upstreams, expected):
    config = SimpleNamespace(gateway_mode=GatewayModeEnum(mode))
    destinations = [(1, "m", registry) for registry in upstreams]
    assert cold_start.may_ask_another_server(config, destinations) is expected


@pytest.mark.asyncio
async def test_what_a_gate_tells_the_gateway_is_not_for_direct_callers(gate):
    async def handle(model_id, scope, receive, send):
        headers = {
            "x-gpustack-retry-elsewhere": "true",
            "x-envoy-ratelimited": "true",
            "Retry-After": "10",
        }
        await PlainTextResponse("ends", 503, headers)(scope, receive, send)

    gate.handle = handle
    caller = cold_start.Caller(route_id=1, user_id=1, api_key_id=None)
    answer = cold_start.GateResponse(7, "/v1/x", b"{}", "application/json", caller)
    response = TestClient(answer).post("/v1-openai/x")
    assert response.status_code == 503
    assert response.headers["retry-after"] == "10"
    assert not [name for name in response.headers if name.startswith("x-")]


@pytest.mark.parametrize(
    "url,raw_path",
    [
        ("/v1/%78?api-version=1%2F2&arg=a+b", b"/v1/%78"),
        ("/v1-openai/x?api-version=1%2F2&arg=a+b", b"/v1/x"),
    ],
)
def test_direct_gate_preserves_query_and_original_encoding(gate, url, raw_path):
    async def handle(model_id, scope, receive, send):
        assert scope["raw_path"] == raw_path
        assert scope["query_string"] == b"api-version=1%2F2&arg=a+b"
        await PlainTextResponse("ok")(scope, receive, send)

    gate.handle = handle
    caller = cold_start.Caller(1, 1, None)
    answer = cold_start.GateResponse(7, "/v1/x", b"{}", "application/json", caller)
    assert TestClient(answer).post(url).text == "ok"


@pytest.mark.asyncio
async def test_a_covered_deployment_is_routed_to_the_server(gate):
    destinations = await controllers.calculate_model_destinations(None, _model())
    ((weight, name, registry),) = destinations
    assert (weight, name) == (1, "m")
    assert registry.get_service_name() == "model-7-0.static"
    assert registry.domain == "127.0.0.1:30080"


def test_without_a_gate_nothing_is_covered(config):
    assert not cold_start.covers(_model())
    assert not cold_start.prepares(_model())


def test_only_a_main_target_is_kept_for_a_covered_deployment(gate):
    """A backup is asked because something failed, so it has to be ready."""
    model = _model(state=ModelStateEnum.PENDING)
    derive = controllers.derive_route_target_state
    assert derive(_target(1), model) == TargetStateEnum.ACTIVE
    assert derive(_target(1, fallback=["5xx"]), model) == TargetStateEnum.UNAVAILABLE
    gate.covered = False
    assert derive(_target(1), model) == TargetStateEnum.UNAVAILABLE


@pytest.mark.parametrize(
    "targets, expected",
    [
        # Weighted: every target keeps its share, idle or not.
        ([(1, 80, _entry(1)), (2, 20, _instance(2))], [1, 2]),
        # Unweighted: an idle deployment must not win for being the least busy.
        ([(1, 0, _entry(1)), (2, 0, _instance(2))], [2]),
        ([(1, None, _instance(1)), (2, None, _instance(2))], [1, 2]),
        # Nobody serves: only one deployment is started.
        ([(5, 0, _entry(1)), (3, 0, _entry(2))], [3]),
    ],
)
def test_which_targets_of_a_route_are_used(targets, expected):
    rendered = [
        (_target(id, weight=weight), [(1, "m", registry)])
        for id, weight, registry in targets
    ]
    chosen = cold_start.choose_targets(rendered)
    assert [target.id for target, _ in chosen] == expected


def _status(intent, by=None):
    return ScalingStatus(run_intent=intent, stopped_by=by)


SCHEDULE = ScalingSchedule.model_construct(enabled=True, paused=False)
Intent, By = ScalingRunIntentEnum, ScalingStoppedByEnum


@pytest.mark.parametrize(
    "model, code",
    [
        (_model(), "model_stopped"),
        (_model(status=_status(Intent.STOPPED, By.USER)), "model_stopped"),
        (_model(status=_status(Intent.STOPPED, By.SCHEDULE)), "scheduled_off"),
        (_model(schedule=SCHEDULE), "scheduled_off"),
        # Beside autoscaling the schedule stops nothing.
        (
            _model(schedule=SCHEDULE, policy=AutoscalingPolicy(enabled=True)),
            "model_stopped",
        ),
        (_model(1, status=_status(Intent.SLEEP_HELD, By.USER)), "model_asleep"),
        (_model(status=_status(Intent.ACTIVE)), None),
        (_model(2), None),
    ],
)
def test_why_a_deployment_is_stopped(model, code):
    assert cold_start.stop_code(model) == code


models_read = []


@pytest.fixture
def stored(monkeypatch):
    """Deployments by id, as the route checks read them."""
    models = {}
    models_read.clear()

    async def one_by_id(session, id):
        models_read.append(id)
        return models.get(id)

    monkeypatch.setattr(cold_start.Model, "one_by_id", one_by_id)
    return models


BACKUP = _target(9, fallback=["5xx"], model_id=9)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy, withheld", [(AutoscalingPolicy(enabled=True), True), (None, False)]
)
async def test_a_backup_does_not_stand_in_for_a_deliberate_stop(
    gate, stored, policy, withheld
):
    """Deployments without a scaling policy keep the routing they always had."""
    stored[7] = _model(status=_status(Intent.STOPPED, By.USER), policy=policy)
    targets = [_target(1), BACKUP]
    assert await cold_start.withholds_route(None, targets) is withheld
    if withheld:
        with pytest.raises(cold_start.OpenAIAPIException) as refused:
            await cold_start.refuse_stopped_route(None, targets, has_backup=True)
        assert refused.value.status_code == 503
        assert refused.value.reason == "model_stopped"
    else:
        await cold_start.refuse_stopped_route(None, targets, has_backup=True)
    with pytest.raises(cold_start.OpenAIAPIException):
        await cold_start.refuse_stopped_route(None, targets, has_backup=False)
    # Once for each of the three questions, also with a backup.
    assert models_read == [7, 7, 7]


@pytest.mark.asyncio
async def test_a_route_is_not_stopped_while_one_of_its_deployments_is_not(gate, stored):
    stored[7] = _model(
        status=_status(Intent.STOPPED, By.USER), policy=AutoscalingPolicy()
    )
    stored[8] = _model(1, id=8)
    targets = [_target(1), _target(2, model_id=8)]
    assert not await cold_start.withholds_route(None, targets)
    await cold_start.refuse_stopped_route(None, targets, has_backup=False)


@pytest.mark.asyncio
async def test_without_a_gate_a_stopped_route_is_left_alone(config, stored):
    stored[7] = _model(
        status=_status(Intent.STOPPED, By.USER), policy=AutoscalingPolicy()
    )
    assert not await cold_start.withholds_route(None, [_target(1), BACKUP])
    await cold_start.refuse_stopped_route(None, [_target(1)], has_backup=False)


@pytest.mark.parametrize(
    "headers, answer",
    [
        ({router_header_key: "model-7-0.static", "token": TOKEN}, "held"),
        ({router_header_key: "model-7-0.dns", "token": TOKEN}, "held"),
        # Reached the Server directly, with headers a client made up.
        ({router_header_key: "model-7-0.static"}, None),
        ({router_header_key: "model-7-0.static", "token": "guess"}, None),
        ({router_header_key: "model-7-0.static", "gateway": TOKEN}, None),
        ({router_header_key: "model-7-30.static", "token": TOKEN}, "app"),
        ({router_header_key: "xmodel-7-0.static", "token": TOKEN}, "app"),
        ({"token": TOKEN}, "app"),
    ],
)
def test_only_the_gateway_can_reach_the_gate(gate, headers, answer):
    app = cold_start.ColdStartMiddleware(PlainTextResponse("app"))
    sent = {
        {
            "token": GATEWAY_ENTRY_TOKEN_HEADER,
            "gateway": GATEWAY_AUTH_TOKEN_HEADER,
        }.get(name, name): value
        for name, value in headers.items()
    }
    response = TestClient(app).post("/v1/chat/completions", headers=sent)
    assert gate.handled == ([7] if answer == "held" else [])
    if answer:
        assert response.text == answer
        return
    # The gateway has removed what the caller sent, so a 401 would be wrong.
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.json()["error"]["type"] == cold_start.GATEWAY_NOT_READY


def test_no_gateway_no_entry(gate, config):
    config.gateway_mode = GatewayModeEnum.disabled
    app = cold_start.ColdStartMiddleware(PlainTextResponse("app"))
    headers = {router_header_key: "model-7-0.static", GATEWAY_ENTRY_TOKEN_HEADER: TOKEN}
    assert TestClient(app).post("/", headers=headers).text == "app"


ENTRY = {router_header_key: "model-7-0.static", GATEWAY_ENTRY_TOKEN_HEADER: TOKEN}
TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"


@pytest.mark.parametrize(
    "path, traced",
    [("/v1/chat/completions", True), ("/v1/files", False)],
)
def test_a_held_request_continues_the_trace_of_the_gateway(gate, path, traced):
    provider = TracerProvider(shutdown_on_exit=False)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = FastAPI()
    app.state.inference_tracer = provider.get_tracer(__name__)
    app.add_middleware(cold_start.ColdStartMiddleware)
    headers = {**ENTRY, "traceparent": f"00-{TRACE}-00f067aa0ba902b7-01"}
    assert TestClient(app).post(path, headers=headers).text == "held"
    assert gate.handled == [7]
    spans = exporter.get_finished_spans()
    assert len(spans) == traced
    for span in spans:
        assert f"{span.context.trace_id:032x}" == TRACE
        assert f"{span.parent.span_id:016x}" == "00f067aa0ba902b7"
        assert span.attributes["gpustack.model_id"] == 7
        assert span.attributes["http.response.status_code"] == 200


@pytest.mark.parametrize(
    "address, expected",
    [
        (None, ("static", "127.0.0.1:80", 80)),
        ("127.0.0.1:10165", ("static", "127.0.0.1:10165", 80)),
        ("10.0.0.1:9,10.0.0.2:9", ("static", "10.0.0.1:9,10.0.0.2:9", 80)),
        ("waiting.ns.svc:8080", ("dns", "waiting.ns.svc", 8080)),
        # The gateway cannot use these.
        ("waiting.ns.svc", ("static", "127.0.0.1:80", 80)),
        ("a.ns.svc:80,b.ns.svc:81", ("static", "127.0.0.1:80", 80)),
    ],
)
def test_a_gate_may_have_its_entries_lead_elsewhere(
    gate, monkeypatch, address, expected
):
    """Only the address differs, so no route has to change with it."""
    own = McpBridgeRegistry(
        name="gpustack", type="static", domain="127.0.0.1:80", port=80, protocol="http"
    )
    monkeypatch.setattr(
        "gpustack.gateway.get_gpustack_higress_registry", lambda cfg: own
    )
    gate.entry_address = lambda: address
    entry = cold_start.entry_registry(7)
    assert (entry.type, entry.domain, entry.port) == expected
    assert (entry.name, entry.protocol) == ("model-7-0", "http")


def test_the_entry_of_a_gate_that_names_no_address_leads_to_the_servers(gate, config):
    assert not hasattr(gate, "entry_address")
    assert cold_start.entry_registry(7).domain


@pytest.mark.parametrize(
    "headers, model_id",
    [
        ({router_header_key: "model-12-0.static", GATEWAY_ENTRY_TOKEN_HEADER: "t"}, 12),
        ({router_header_key: "model-12-0.dns", GATEWAY_ENTRY_TOKEN_HEADER: "t"}, 12),
        (
            {router_header_key: "model-12-3.static", GATEWAY_ENTRY_TOKEN_HEADER: "t"},
            None,
        ),
        (
            {router_header_key: "model-12-0.static", GATEWAY_ENTRY_TOKEN_HEADER: "x"},
            None,
        ),
        ({router_header_key: "model-12-0.static"}, None),
        ({GATEWAY_ENTRY_TOKEN_HEADER: "t"}, None),
    ],
)
def test_which_requests_came_through_an_entry(headers, model_id):
    assert cold_start.entered_model(Headers(headers), "t") == model_id


def test_direct_gate_receives_admitted_identity_without_caller_credentials(gate):
    caller = cold_start.Caller(1, 5, 6)

    async def handle(model_id, scope, receive, send):
        headers = Headers(scope=scope)
        assert set(headers).isdisjoint(
            {
                "authorization",
                "cookie",
                "x-api-key",
                "proxy-authorization",
                "x-hi-original-auth",
            }
        )
        assert headers.getlist("x-inference-option") == ["first", "second"]
        assert scope[cold_start.CALLER_KEY] == caller
        assert (await receive())["body"] == b"{}"
        await PlainTextResponse("held")(scope, receive, send)

    gate.handle = handle
    response = TestClient(
        cold_start.GateResponse(7, "/v1/x", b"{}", "application/json", caller)
    ).post(
        "/v1/x",
        headers=[
            ("Authorization", "Bearer sample"),
            ("Cookie", "session=sample"),
            ("X-API-Key", "sample"),
            ("Proxy-Authorization", "Basic sample"),
            ("X-Hi-Original-Auth", "sample"),
            ("X-Inference-Option", "first"),
            ("X-Inference-Option", "second"),
        ],
    )
    assert response.text == "held"
