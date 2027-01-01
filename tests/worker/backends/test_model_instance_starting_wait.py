from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from gpustack.api.exceptions import HTTPException
from gpustack.client.generated_http_client import HTTPClient
from gpustack.client.model_instance_client import ModelInstanceClient
from gpustack.schemas.models import (
    ModelInstance,
    ModelInstancePublic,
    ModelInstanceStateEnum,
    SourceEnum,
)
from gpustack.server.bus import Event, EventType
from gpustack.server.coordinator.base import encode_watch_event
from gpustack.worker.backends.base import ModelInstanceStateError
from gpustack.worker.backends.vllm import VLLMServer
from tests.utils.model import new_model_instance


def _server(worker_id):
    server = VLLMServer.__new__(VLLMServer)
    server._model_instance = ModelInstance(
        name="instance",
        model_id=1,
        model_name="model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        worker_id=1,
    )
    server._worker = SimpleNamespace(id=worker_id)
    return server


def _event(state):
    return Event(type=EventType.UPDATED, data={"state": state})


@pytest.mark.parametrize(
    "state",
    [
        ModelInstanceStateEnum.ERROR,
        ModelInstanceStateEnum.RUNNING,
        ModelInstanceStateEnum.UNREACHABLE,
    ],
)
def test_main_worker_stops_waiting_when_starting_cannot_be_reached(state):
    with pytest.raises(ModelInstanceStateError):
        _server(worker_id=1)._stop_when_starting(_event(state))


@pytest.mark.parametrize("worker_id", [1, 2])
def test_waiting_records_why_it_stopped(worker_id, caplog):
    """The raised error carries no message, so the log is the only record."""
    server = _server(worker_id=worker_id)
    event = Event(
        type=EventType.UPDATED,
        data={
            "state": ModelInstanceStateEnum.ERROR,
            "state_message": "Inference server exited or unhealthy.",
        },
    )

    with pytest.raises(ModelInstanceStateError):
        server._stop_when_starting(event)

    assert "Inference server exited or unhealthy." in caplog.text


@pytest.mark.parametrize(
    "state",
    [ModelInstanceStateEnum.RUNNING, ModelInstanceStateEnum.UNREACHABLE],
)
def test_follower_keeps_waiting_under_a_live_main_worker(state):
    assert _server(worker_id=2)._stop_when_starting(_event(state)) is False


@pytest.mark.parametrize(
    "state",
    [ModelInstanceStateEnum.INITIALIZING, ModelInstanceStateEnum.DOWNLOADING],
)
def test_main_worker_keeps_waiting_before_starting(state):
    assert _server(worker_id=1)._stop_when_starting(_event(state)) is False


def _router_server():
    server = _server(worker_id=1)
    server._model_instance = new_model_instance(1, 'router', 1, worker_id=1)
    server._model_instance.source = SourceEnum.LOCAL_PATH
    server._model_instance.local_path = '/models/router'
    server._model_instance.role = 'router'
    server._model_instance.restart_count = 3
    return server


@pytest.mark.parametrize('worker_id, generation', [(1, 3), (2, 3), (1, 4)])
def test_router_start_wait_keeps_the_launch_assignment(worker_id, generation):
    server = _router_server()
    current = server._model_instance.model_copy(
        update={
            'worker_id': worker_id,
            'restart_count': generation,
            'state': ModelInstanceStateEnum.STARTING,
            'resolved_path': '/models/router',
        }
    )
    event = Event(type=EventType.UPDATED, data=current.model_dump())

    if (worker_id, generation) == (1, 3):
        assert server._stop_when_starting(event)
    else:
        with pytest.raises(ModelInstanceStateError):
            server._stop_when_starting(event)


def test_router_backend_status_uses_the_launch_generation():
    server = _router_server()
    observed = server._model_instance
    server._clientset = MagicMock()
    server._clientset.model_instances.get.return_value = observed.model_copy(
        update={'restart_count': 4}
    )

    server._update_model_instance(observed.id, state=ModelInstanceStateEnum.ERROR)

    update = server._clientset.model_instances.update.call_args.kwargs['model_update']
    assert update.state == ModelInstanceStateEnum.ERROR
    assert update.restart_count == 3


def test_standalone_catalog_router_allows_starting_without_resolved_path(monkeypatch):
    from gpustack.utils import pd_router_launch

    server = _router_server()
    server._model_spec = object()
    monkeypatch.setattr(
        pd_router_launch, "standalone_router_model_files", lambda model, role: "none"
    )
    current = server._model_instance.model_copy(
        update={
            "state": ModelInstanceStateEnum.STARTING,
            "resolved_path": None,
            "draft_model_resolved_path": None,
        }
    )
    event = Event(type=EventType.UPDATED, data=current.model_dump())

    assert server._stop_when_starting(event) is True
    assert server._model_path is None


def test_tokenizer_router_still_rejects_starting_without_resolved_path(monkeypatch):
    from gpustack.utils import pd_router_launch

    server = _router_server()
    server._model_spec = object()
    monkeypatch.setattr(
        pd_router_launch,
        "standalone_router_model_files",
        lambda model, role: "tokenizer",
    )
    current = server._model_instance.model_copy(
        update={
            "state": ModelInstanceStateEnum.STARTING,
            "resolved_path": None,
            "draft_model_resolved_path": None,
        }
    )
    event = Event(type=EventType.UPDATED, data=current.model_dump())

    with pytest.raises(ValueError, match="without a resolved model path"):
        server._stop_when_starting(event)


@pytest.mark.parametrize("lost", ["dropped", "closed"])
def test_waiting_for_starting_outlasts_the_server_it_was_connected_to(
    lost, monkeypatch
):
    """The wait follows one Server's watch stream. That Server going away is
    no reason for the replica to fail: another one answers the next request,
    and the replica starts once it is told it may."""
    server = _server(worker_id=1)
    server._stop_when_starting = lambda event: event.data["state"] == "starting"
    calls = []

    def watch(callback=None, stop_condition=None, params=None, *, on_activity=None):
        calls.append(params)
        on_activity()
        if len(calls) == 1:
            stop_condition(_event(ModelInstanceStateEnum.INITIALIZING))
            if lost == "dropped":
                raise httpx.RemoteProtocolError(
                    "Server disconnected without sending a response."
                )
            return
        stop_condition(_event(ModelInstanceStateEnum.STARTING))

    server._clientset = SimpleNamespace(
        model_instances=SimpleNamespace(
            watch=MagicMock(side_effect=watch), get=MagicMock()
        )
    )
    monkeypatch.setattr("time.sleep", lambda s: None)

    server._until_model_instance_starting()

    assert len(calls) == 2


@pytest.mark.parametrize("data", [{"id": 1}, {"state": "starting"}])
def test_a_deleted_replica_does_not_start(data):
    with pytest.raises(ModelInstanceStateError):
        _server(worker_id=1)._stop_when_starting(
            Event(type=EventType.DELETED, data=data)
        )


class _Http:
    """What stands between the Worker and the Servers, as a script of answers."""

    def __init__(self, *watches, instance=200):
        self.watches = list(watches)
        self.instance = instance

    def __call__(self, request):
        if "watch" not in request.url.params:
            if self.instance == 404:
                body = {"code": 404, "reason": "NotFound", "message": "gone"}
                return httpx.Response(404, json=body)
            return httpx.Response(200, json=_public("initializing"))
        answer = self.watches.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            # A stream, as the body of a real answer is not there yet either.
            return httpx.Response(answer, stream=httpx.ByteStream(b"<html>"))
        event = Event(type=EventType.CREATED, data=_public(answer))
        return httpx.Response(200, text=encode_watch_event(event) + "\n\n")


def _public(state):
    instance = new_model_instance(1, "instance", 1, worker_id=1, state=state)
    instance.resolved_path = "/models/a"
    now = datetime(2026, 1, 1)
    public = ModelInstancePublic.model_validate(
        {
            **instance.model_dump(),
            "source": SourceEnum.LOCAL_PATH,
            "local_path": "/models/a",
            "created_at": now,
            "updated_at": now,
        }
    )
    return public.model_dump(mode="json")


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr("time.sleep", lambda s: setattr(clock, "now", clock.now + s))
    monkeypatch.setattr(
        "gpustack.worker.instance_watch.time.monotonic", lambda: clock.now
    )
    return clock


def _waiting_server(http):
    server = _server(worker_id=1)
    server._model_instance.id = 1
    client = HTTPClient(base_url="http://server")
    client.set_httpx_client(
        httpx.Client(base_url="http://server", transport=httpx.MockTransport(http))
    )
    server._clientset = SimpleNamespace(model_instances=ModelInstanceClient(client))
    return server


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_a_server_that_cannot_answer_is_waited_out(status, clock):
    server = _waiting_server(_Http(status, status, "starting"))

    server._until_model_instance_starting()

    assert server._model_path == "/models/a"


def test_a_server_that_stays_away_ends_the_wait(clock):
    server = _waiting_server(_Http(*[503] * 200))

    with pytest.raises(HTTPException) as error:
        server._until_model_instance_starting()

    assert error.value.status_code == 503
    assert 120 <= clock.now < 130


def test_a_refused_watch_is_not_repeated(clock):
    server = _waiting_server(_Http(403))

    with pytest.raises(HTTPException):
        server._until_model_instance_starting()

    assert clock.now == 0


def test_a_replica_deleted_while_no_server_was_there_ends_the_wait(clock):
    server = _waiting_server(_Http(503, instance=404))

    with pytest.raises(ModelInstanceStateError):
        server._until_model_instance_starting()


def test_silence_ends_a_watch_later_than_two_heartbeats():
    from gpustack.client import generated_model_instance_client as module
    from gpustack.mixins.active_record import _HEARTBEAT_INTERVAL_SECONDS

    timeouts = []

    def http(request):
        timeouts.append(request.extensions["timeout"])
        return httpx.Response(200, text="")

    _waiting_server(http)._clientset.model_instances.watch()

    assert timeouts[0]["read"] == module.WATCH_IDLE_TIMEOUT_SECONDS
    assert timeouts[0]["read"] > 2 * _HEARTBEAT_INTERVAL_SECONDS


def test_heartbeats_keep_a_quiet_watch_reconnect_budget_fresh(clock):
    calls = 0

    class Heartbeats(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(5):
                clock.now += 30
                yield b"\n"
            raise httpx.RemoteProtocolError("watch disconnected")

    def transport(request):
        nonlocal calls
        if "watch" not in request.url.params:
            return httpx.Response(200, json=_public("initializing"))
        calls += 1
        if calls <= 2:
            return httpx.Response(503, stream=httpx.ByteStream(b"unavailable"))
        if calls == 3:
            return httpx.Response(200, stream=Heartbeats())
        event = Event(type=EventType.UPDATED, data=_public("starting"))
        return httpx.Response(200, text=encode_watch_event(event) + "\n")

    server = _waiting_server(transport)
    server._until_model_instance_starting()

    assert calls == 4
    assert clock.now == 154  # Initial backoff 1 + 2, then 1 after the quiet watch.
    assert server._model_path == "/models/a"


def test_a_watch_connection_refreshes_the_deadline_before_its_first_frame(clock):
    calls = 0

    def transport(request):
        nonlocal calls
        if "watch" not in request.url.params:
            return httpx.Response(200, json=_public("initializing"))
        calls += 1
        if calls == 1:
            return httpx.Response(503, stream=httpx.ByteStream(b"unavailable"))
        if calls == 2:
            clock.now += 119
            return httpx.Response(200, text="")
        event = Event(type=EventType.UPDATED, data=_public("starting"))
        return httpx.Response(200, text=encode_watch_event(event) + "\n")

    _waiting_server(transport)._until_model_instance_starting()

    assert calls == 3
    assert clock.now == 121
