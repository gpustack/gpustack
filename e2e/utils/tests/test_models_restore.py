"""Unit tests for the stop/restore bookkeeping of borrowed models."""

from e2e.utils.models import ModelHelper


class _StubClient:
    def __init__(self, models):
        self.models = {model["id"]: dict(model) for model in models}
        self.updates = []

    def list_models(self):
        return {"items": [dict(model) for model in self.models.values()]}

    def get_model(self, model_id):
        return self.models[model_id]

    def list_model_instances(self, model_id=None):
        return {"items": []}

    def update_model(self, model_id, **kwargs):
        self.updates.append((model_id, kwargs))
        self.models[model_id].update(kwargs)
        return self.models[model_id]


def _running_model(model_id, replicas):
    return {"id": model_id, "name": f"model-{model_id}", "replicas": replicas}


def test_stopped_models_are_restored_to_their_original_replicas():
    client = _StubClient(
        [_running_model(1, 2), _running_model(2, 1), _running_model(3, 0)]
    )
    helper = ModelHelper(client)

    stopped = helper.stop_running_models(exclude_ids=[])
    assert len(stopped) == 2
    assert all(model["replicas"] == 0 for model in client.models.values())

    restored = helper.restore_stopped_models()

    assert sorted(name.split(" (")[0] for name in restored) == [
        "model-1",
        "model-2",
    ]
    assert client.models[1]["replicas"] == 2
    assert client.models[2]["replicas"] == 1
    assert client.models[3]["replicas"] == 0  # never touched, never restored


def test_a_model_deleted_while_stopped_is_skipped_not_fatal():
    client = _StubClient([_running_model(1, 3)])
    helper = ModelHelper(client)
    helper.stop_running_models()
    del client.models[1]

    assert helper.restore_stopped_models() == []


def test_a_model_already_back_at_its_count_is_left_alone():
    client = _StubClient([_running_model(1, 2)])
    helper = ModelHelper(client)
    helper.stop_running_models()
    client.update_model(1, replicas=2)

    assert helper.restore_stopped_models() == []
    # The stop itself, then the manual scale-up; restore added nothing.
    assert client.updates == [(1, {"replicas": 0}), (1, {"replicas": 2})]


def test_a_model_stuck_at_zero_after_a_stop_timeout_is_restored(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise TimeoutError("scale-down wait timed out")

    monkeypatch.setattr("e2e.utils.models.wait_for_model_stopped", raise_timeout)
    client = _StubClient([_running_model(1, 2)])
    helper = ModelHelper(client)

    assert helper.stop_running_models() == []
    assert client.models[1]["replicas"] == 0

    restored = helper.restore_stopped_models()

    assert len(restored) == 1
    assert client.models[1]["replicas"] == 2
