"""Pods leave through the Eviction API, as far as disruption budgets let them."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from kubernetes.client import ApiException
from urllib3.exceptions import MaxRetryError

from gpustack.worker import eviction

BUDGET = {
    "message": "Cannot evict pod as it would violate the pod's disruption budget.",
    "details": {"causes": [{"message": "The disruption budget web needs 2 pods"}]},
}


class Api:
    """A cluster with some Pods, and an answer for those that do not go."""

    def __init__(self, *names, leaving=()):
        self.pods = [
            SimpleNamespace(
                metadata=SimpleNamespace(
                    name=name,
                    uid=f"uid-{name}",
                    deletion_timestamp=(
                        datetime.now(timezone.utc) if name in leaving else None
                    ),
                )
            )
            for name in names
        ]
        self.errors = {}
        self.evicted = []
        self.selectors = []

    def list_namespaced_pod(self, namespace, label_selector):
        self.selectors.append(label_selector)
        return SimpleNamespace(items=self.pods)

    def create_namespaced_pod_eviction(self, name, namespace, body):
        assert body.metadata.name == name
        self.evicted.append((name, body.delete_options.preconditions.uid))
        if name in self.errors:
            raise self.errors[name]


def error(status, body=None):
    found = ApiException(status=status, reason="Refused")
    found.body = json.dumps(body) if body else None
    return found


@pytest.fixture
def cluster(monkeypatch):
    def use(api):
        monkeypatch.setattr(eviction, "_core_api", lambda: api)
        return api

    return use


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(seconds=1000.0)
    monkeypatch.setattr(
        eviction, "time", SimpleNamespace(monotonic=lambda: now.seconds)
    )
    return now


def test_every_pod_is_evicted_by_its_uid(cluster):
    api = cluster(Api("a", "b", "c", leaving=("b",)))
    eviction.WorkloadEvictor().evict("engine")
    assert api.evicted == [("a", "uid-a"), ("c", "uid-c")]
    assert api.selectors[0].endswith("/workload=engine")


def test_a_pod_that_is_gone_already_does_not_hold_up_the_others(cluster):
    api = cluster(Api("a", "b"))
    api.errors["a"] = error(404)
    eviction.WorkloadEvictor().evict("engine")
    assert [name for name, _ in api.evicted] == ["a", "b"]


@pytest.mark.parametrize(
    "call", ["list_namespaced_pod", "create_namespaced_pod_eviction"]
)
def test_a_cluster_that_does_not_answer_is_asked_again_later(cluster, clock, call):
    api = cluster(Api("a"))
    working = getattr(api, call)

    def unreachable(**_):
        raise MaxRetryError(None, "/api")

    setattr(api, call, unreachable)
    evictor = eviction.WorkloadEvictor()
    with pytest.raises(eviction.EvictionRefused, match="does not answer"):
        evictor.evict("engine")
    setattr(api, call, working)
    with pytest.raises(eviction.EvictionRefused):
        evictor.evict("engine")
    assert api.evicted == []
    clock.seconds += 10
    evictor.evict("engine")
    assert api.evicted == [("a", "uid-a")]


def test_a_refused_eviction_is_asked_for_again_less_and_less_often(cluster, clock):
    api = cluster(Api("a"))
    api.errors["a"] = error(429, BUDGET)
    evictor = eviction.WorkloadEvictor()
    start, asked = clock.seconds, []
    while clock.seconds < start + 1300:
        before = len(api.evicted)
        with pytest.raises(eviction.EvictionRefused, match="budget web needs 2 pods"):
            evictor.evict("engine")
        if len(api.evicted) > before:
            asked.append(clock.seconds - start)
        clock.seconds += 5
    assert asked == [0, 10, 30, 70, 150, 310, 610, 910, 1210]

    api.errors.clear()
    clock.seconds += 300
    evictor.evict("engine")
    # The next refusal starts from the shortest pause again.
    api.errors["a"] = error(429, BUDGET)
    for _ in range(2):
        with pytest.raises(eviction.EvictionRefused):
            evictor.evict("engine")
        clock.seconds += 10
    assert len(api.evicted) == len(asked) + 3


@pytest.mark.parametrize("status, is_error", [(403, True), (429, False)])
def test_a_missing_permission_is_told_from_a_disruption_budget(
    cluster, caplog, status, is_error
):
    """Both keep the Pod, but only one of them ends without an administrator."""
    api = cluster(Api("a", "b"))
    api.errors["a"] = api.errors["b"] = error(status)
    with caplog.at_level("INFO", logger=eviction.__name__):
        with pytest.raises(eviction.EvictionRefused, match=f"{status} Refused") as e:
            eviction.WorkloadEvictor().evict("engine")
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == is_error
    for text in (*errors, *([str(e.value)] if is_error else [])):
        assert "pods/eviction RBAC permission" in text
    assert ("RBAC" in str(e.value)) is is_error


def test_a_refusal_that_nobody_asks_about_any_more_is_forgotten(cluster, clock):
    api = cluster(Api("a"))
    api.errors["a"] = error(429, BUDGET)
    evictor = eviction.WorkloadEvictor()
    with pytest.raises(eviction.EvictionRefused):
        evictor.evict("engine")

    api.errors.clear()
    evictor.evict("other")
    assert set(evictor._refusals) == {"engine"}

    clock.seconds += 2 * eviction._LONGEST_PAUSE + 1
    evictor.evict("other")
    assert evictor._refusals == {}
