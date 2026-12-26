"""The Worker endpoint through which the Server changes an engine's sleep."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gpustack.api.exceptions import register_handlers
from gpustack.routes.worker import model_instances
from gpustack.schemas.models import ModelInstanceLifecycleResult

BODY = {"action": "SLEEP", "sleep_level": "L1", "restart_count": 0}


class Manager:
    def __init__(self, local=True, answer="asleep"):
        self.local, self.answer, self.asked = local, answer, []

    def local_model_instance(self, instance_id):
        return SimpleNamespace(id=instance_id) if self.local else None

    def change_sleep(self, instance, request):
        self.asked.append((instance.id, request.action))
        if self.answer is None:
            return None
        return ModelInstanceLifecycleResult(outcome=self.answer)


def _client(manager):
    app = FastAPI()
    register_handlers(app)
    app.state.token = "worker-token"
    app.state.config = SimpleNamespace(token="registration-token")
    app.state.serve_manager = manager
    app.include_router(model_instances.router)
    return TestClient(app)


@pytest.mark.parametrize("header", [None, "Bearer nope"])
def test_only_the_server_may_ask(header):
    manager = Manager()
    headers = {"Authorization": header} if header else {}
    response = _client(manager).post(
        "/worker/model-instances/3/lifecycle", json=BODY, headers=headers
    )
    assert response.status_code == 401
    assert manager.asked == []


@pytest.mark.parametrize(
    "manager, status",
    [
        (Manager(), 200),
        (Manager(local=False), 404),
        (Manager(answer=None), 409),
    ],
)
def test_the_answer_tells_what_happened(manager, status):
    response = _client(manager).post(
        "/worker/model-instances/3/lifecycle",
        json=BODY,
        headers={"Authorization": "Bearer worker-token"},
    )
    assert response.status_code == status
    if status == 200:
        assert response.json()["outcome"] == "asleep"
        assert manager.asked == [(3, "SLEEP")]


def test_an_unknown_action_is_refused():
    manager = Manager()
    response = _client(manager).post(
        "/worker/model-instances/3/lifecycle",
        json={"action": "NAP"},
        headers={"Authorization": "Bearer worker-token"},
    )
    assert response.status_code == 422
    assert manager.asked == []
