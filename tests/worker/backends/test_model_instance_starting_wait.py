from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gpustack.schemas.models import ModelInstance, ModelInstanceStateEnum, SourceEnum
from gpustack.server.bus import Event, EventType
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
