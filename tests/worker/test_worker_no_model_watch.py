"""Regression tests verifying workers do not open cluster-wide Model watch streams
and fetch assigned models on demand with bounded TTL caching."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

from gpustack.worker.runtime_metrics_aggregator import RuntimeMetricsAggregator
from gpustack.worker.worker import Worker


def _make_aggregator(instances, *, model_by_id=None, watch_started=False):
    worker = SimpleNamespace(
        id=7,
        name="worker-7",
        ip="10.0.0.7",
        cluster_id=1,
        me=True,
    )
    model_map = model_by_id or {}

    def _get_model(id, use_cache=True):
        return model_map[id]

    models_client = SimpleNamespace(
        _watch_started=watch_started,
        get=Mock(side_effect=_get_model),
        list=Mock(return_value=SimpleNamespace(items=list(model_map.values()))),
    )
    client = SimpleNamespace(
        workers=SimpleNamespace(get=Mock(return_value=worker)),
        model_instances=SimpleNamespace(
            list=Mock(return_value=SimpleNamespace(items=instances))
        ),
        models=models_client,
    )
    agg = RuntimeMetricsAggregator(
        cache={}, worker_id_getter=lambda: 7, clientset=client
    )
    return agg, client


def test_worker_startup_does_not_schedule_cluster_wide_model_watch():
    source = inspect.getsource(Worker.start_async)
    assert "watch_models" not in source
    assert "watch_model_instances_event" in source


def test_idle_worker_makes_zero_model_requests_in_runtime_metrics():
    agg, client = _make_aggregator([])
    instances, models = agg._list_worker_models(7)
    assert instances.items == []
    assert models.items == []
    client.models.list.assert_not_called()
    client.models.get.assert_not_called()


def test_active_worker_fetches_only_assigned_models_and_caches_locally():
    m10 = SimpleNamespace(id=10, name="model-10")
    m20 = SimpleNamespace(id=20, name="model-20")
    mi1 = SimpleNamespace(id=1, model_id=10)
    mi2 = SimpleNamespace(id=2, model_id=10)
    mi3 = SimpleNamespace(id=3, model_id=20)
    agg, client = _make_aggregator(
        [mi1, mi2, mi3], model_by_id={10: m10, 20: m20}, watch_started=False
    )

    _, models1 = agg._list_worker_models(7)
    assert [m.id for m in models1.items] == [10, 20]
    assert client.models.get.call_count == 2
    client.models.list.assert_not_called()

    # Second pass reuses the per-worker assigned-model TTL cache with 0 API calls.
    _, models2 = agg._list_worker_models(7)
    assert [m.id for m in models2.items] == [10, 20]
    assert client.models.get.call_count == 2

    # When instance on model 20 leaves, model 20 is pruned from the local cache.
    client.model_instances.list.return_value = SimpleNamespace(items=[mi1])
    _, models3 = agg._list_worker_models(7)
    assert [m.id for m in models3.items] == [10]
    assert 20 not in agg._assigned_model_cache
