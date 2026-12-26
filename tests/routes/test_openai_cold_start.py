"""Requests the gateway sends to the Server's own API, because it does not know yet
that their deployment starts for a request."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from starlette.responses import Response
from starlette.testclient import TestClient

from gpustack.api import middlewares
from gpustack.api.exceptions import register_handlers
from gpustack.gateway.utils import router_header_key
from gpustack.routes import openai as openai_route
from gpustack.schemas.config import GatewayModeEnum
from gpustack.server import cold_start
from gpustack.server.services import RouteTargetResolution
from tests.utils.mock import mock_async_session


class Gate:
    """Holds what it covers, and remembers what it was asked."""

    def __init__(self):
        self.covered = {7}
        self.asked = []
        self.callers = []
        self.limited = False

    def prepares(self, model):
        return model.id in self.covered

    covers = prepares

    async def limits(self, caller):
        self.callers.append(caller)
        if isinstance(self.limited, Exception):
            raise self.limited
        return self.limited

    async def handle(self, model_id, scope, receive, send):
        request = Request(scope, receive)
        self.asked.append((model_id, request, await request.body()))
        headers = {"x-envoy-ratelimited": "true", "x-gpustack-lb-reject": "a", "x": "y"}
        await Response("held", 202, headers)(scope, receive, send)


@pytest.fixture
def world(monkeypatch):
    """A route with one deployment at rest, and whatever a test makes of it."""
    config = SimpleNamespace(gateway_mode=GatewayModeEnum.embedded)
    monkeypatch.setattr(cold_start, "get_global_config", lambda: config)
    world = SimpleNamespace(
        gate=Gate(),
        config=config,
        active=[RouteTargetResolution(7, None, 0)],
        targets=[],
        running={},
        allowed=True,
        state={},
    )
    cold_start.install_gate(world.gate)
    route = SimpleNamespace(id=1, name="alias")

    def model(id):
        return SimpleNamespace(
            id=id, name=f"m{id}", env=None, deleted_at=None, roles=None
        )

    for owner, name, read in (
        (openai_route.UserService, "model_allowed_for_user", lambda **_: world.allowed),
        (
            openai_route.ModelRouteService,
            "resolve_route_targets",
            lambda _: world.active,
        ),
        (openai_route.ModelRouteService, "get_by_name", lambda _: route),
        (
            openai_route.ModelRouteTarget,
            "all_by_fields",
            lambda *_, **__: world.targets,
        ),
        (openai_route.ModelService, "get_by_id", model),
        (
            openai_route.ModelInstanceService,
            "get_running_instances",
            lambda id: world.running.get(id, []),
        ),
        (cold_start, "refuse_stopped_route", lambda *_, **__: None),
        (openai_route.ModelRouteTarget, "all_by_field", lambda *_: []),
    ):
        monkeypatch.setattr(owner, name, AsyncMock(side_effect=read))
    monkeypatch.setattr(openai_route, "async_session", mock_async_session)
    monkeypatch.setattr(openai_route, "servable_instances", lambda _, found: found)

    app = FastAPI()
    register_handlers(app)

    @app.post("/v1/{path:path}")
    async def serve(request: Request):
        for name, value in world.state.items():
            setattr(request.state, name, value)
        return await openai_route.proxy_request_by_model(request, SimpleNamespace(id=1))

    world.client = TestClient(app, raise_server_exceptions=False)
    yield world
    cold_start.install_gate(None)


def ask(world, **fields):
    headers = {router_header_key: "model-9-0.static", "x-higress-llm-model": "other"}
    body = {"model": "alias", **fields}
    return world.client.post("/v1/chat/completions", json=body, headers=headers)


def _target(model_id, fallback=None):
    return SimpleNamespace(
        model_id=model_id,
        overridden_model_name=None,
        weight=0,
        fallback_status_codes=fallback,
    )


@pytest.mark.parametrize("noticed", [True, False])
def test_a_request_waits_although_the_gateway_does_not_know_the_entry(world, noticed):
    if not noticed:
        world.active, world.targets = [], [_target(7)]
    response = ask(world, stream=True)
    assert (response.status_code, response.text) == (202, "held")
    # What only the gateway is to read stays here.
    assert response.headers["x"] == "y"
    assert not {"x-envoy-ratelimited", "x-gpustack-lb-reject"} & set(response.headers)

    ((model_id, request, body),) = world.gate.asked
    assert (model_id, request.url.path) == (7, "/v1/chat/completions")
    # The engine knows the model by its own name, and is asked for the usage.
    assert json.loads(body) == {
        "model": "m7",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert int(request.headers["content-length"]) == len(body)
    assert not {router_header_key.lower(), "x-higress-llm-model"} & (
        set(request.headers)
    )


def test_an_upload_waits_as_well(world):
    response = world.client.post(
        "/v1/audio/transcriptions",
        data={"model": "alias"},
        files={"file": ("a.wav", b"\x00\xff", "audio/wav")},
    )
    assert response.text == "held"
    ((_, request, body),) = world.gate.asked
    assert request.headers["content-type"].startswith("multipart/form-data; boundary=")
    assert b"\x00\xff" in body and b"m7" in body


@pytest.mark.parametrize(
    "case, status",
    [
        ("nothing starts it", 503),
        ("only a backup", 503),
        ("no gateway", 503),
        ("a benchmark", 503),
        ("the assistant", 503),
        ("a stranger", 404),
    ],
)
def test_nothing_else_reaches_the_gate(world, case, status):
    if case == "nothing starts it":
        world.gate.covered = set()
    elif case == "only a backup":
        world.active, world.targets = [], [_target(7, ["5xx"])]
    elif case == "no gateway":
        world.config.gateway_mode = GatewayModeEnum.disabled
    elif case == "a benchmark":
        world.state = {"internal_inference": True}
    elif case == "the assistant":
        world.state = {"assistant_deployment_id": 7}
    else:
        world.allowed = False
    assert ask(world).status_code == status
    assert world.gate.asked == []


def test_a_deployment_that_serves_is_preferred_over_starting_one(world, monkeypatch):
    world.active = [RouteTargetResolution(id, None, 0) for id in (7, 8)]
    monkeypatch.setattr(openai_route.random, "choice", lambda found: found[0])
    ask(world)
    assert world.gate.asked == []


def test_a_replica_that_runs_gets_the_request(world, monkeypatch):
    world.running = {7: [SimpleNamespace(id=70)]}
    ask(world)
    assert world.gate.asked == []


@pytest.mark.parametrize("stream", [False, True])
def test_what_the_gate_answers_is_counted_once(world, monkeypatch, stream):
    recorded = AsyncMock()
    monkeypatch.setattr(middlewares, "record_model_usage", recorded)
    usage = {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
    answer = {"id": "a", "created": 1, "model": "m7", "choices": [], "usage": usage}

    async def handle(model_id, scope, receive, send):
        if stream:
            chunk = {**answer, "object": "chat.completion.chunk"}
            body, kind = (
                f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                "event-stream",
            )
            await Response(body, media_type=f"text/{kind}")(scope, receive, send)
        else:
            body = json.dumps({**answer, "object": "chat.completion"})
            await Response(body, media_type="application/json")(scope, receive, send)

    world.gate.handle = handle
    world.client.app.add_middleware(middlewares.ModelUsageMiddleware)
    response = world.client.post(
        "/v1/chat/completions", json={"model": "alias", "stream": stream}
    )
    assert response.status_code == 200
    assert recorded.await_count == 1
    request, counted = recorded.await_args.args[:2]
    assert (request.state.model.id, counted.total_tokens) == (7, 7)


@pytest.mark.parametrize("limited", [True, RuntimeError("no database")])
def test_nothing_starts_for_a_caller_whose_limits_the_gateway_would_check(
    world, limited
):
    """Nor where it is not known whether there are any."""
    world.gate.limited = limited
    world.state = {"user": SimpleNamespace(id=5), "api_key": SimpleNamespace(id=6)}
    response = ask(world)
    assert response.status_code == 503
    assert "No running instances available" in response.text
    assert world.gate.asked == []
    assert world.gate.callers == [cold_start.Caller(1, 5, 6)]


def test_the_gate_learns_who_asks(world):
    world.state = {"user": SimpleNamespace(id=5)}
    assert ask(world).status_code == 202
    ((_, request, _),) = world.gate.asked
    assert request.scope[cold_start.CALLER_KEY] == cold_start.Caller(1, 5, None)
