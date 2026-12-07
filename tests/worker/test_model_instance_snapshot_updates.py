from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from gpustack.client.model_instance_client import ModelInstanceClient
from gpustack.schemas.models import (
    DistributedServers,
    ModelConfigSnapshot,
    ModelInstancePublic,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    SourceEnum,
)
from gpustack.worker.backends.base import InferenceServer
from gpustack.worker.runtime_metrics_aggregator import RuntimeMetricsAggregator
from gpustack.worker.serve_manager import ServeManager


def _client(snapshot):
    now = datetime.now(timezone.utc)
    public = ModelInstancePublic(
        id=11,
        name="mi-1",
        model_id=1,
        model_name="m1",
        worker_id=1,
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/m1",
        created_at=now,
        updated_at=now,
        model_config_snapshot=snapshot,
        distributed_servers=DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)]
        ),
    )
    http_client = MagicMock()
    http_client.put.return_value = httpx.Response(
        200,
        json=public.model_dump(mode="json"),
        request=httpx.Request("PUT", "http://server/model-instances/11"),
    )
    transport = MagicMock()
    transport.get_httpx_client.return_value = http_client
    api = ModelInstanceClient(transport)
    api.get = MagicMock(return_value=public)
    owner = SimpleNamespace(
        _backend_family=None,
        _clientset=SimpleNamespace(model_instances=api),
        _model_instance=public,
        _worker=SimpleNamespace(id=2),
    )
    return owner, http_client


@pytest.mark.parametrize(
    "cached_snapshot", [None, ModelConfigSnapshot(backend_parameters=["--old"])]
)
@pytest.mark.parametrize(
    "writer", ["backend", "manager", "metrics", "subordinate_error"]
)
def test_unrelated_updates_do_not_supply_configuration_snapshot(
    cached_snapshot, writer
):
    owner, http_client = _client(cached_snapshot)
    if writer == "subordinate_error":
        InferenceServer._update_subordinate_worker_error(owner, "worker failed")
    else:
        cls = {
            "backend": InferenceServer,
            "manager": ServeManager,
            "metrics": RuntimeMetricsAggregator,
        }[writer]
        kwargs = (
            {"expected_instance": owner._model_instance} if writer == "metrics" else {}
        )
        cls._update_model_instance(
            owner, 11, state=ModelInstanceStateEnum.RUNNING, **kwargs
        )

    http_client.put.assert_called_once()
    payload = json.loads(http_client.put.call_args.kwargs["content"])
    assert payload.get("model_config_snapshot") is None
    if writer == "subordinate_error":
        assert (
            payload["distributed_servers"]["subordinate_workers"][0]["state"] == "error"
        )
    else:
        assert payload["state"] == "running"


def test_explicit_startup_update_includes_configuration_snapshot():
    owner, http_client = _client(ModelConfigSnapshot(backend_parameters=["--old"]))
    snapshot = ModelConfigSnapshot(backend_parameters=[], env={})
    InferenceServer._update_model_instance(owner, 11, model_config_snapshot=snapshot)
    payload = json.loads(http_client.put.call_args.kwargs["content"])
    assert (
        ModelConfigSnapshot.model_validate(payload["model_config_snapshot"]) == snapshot
    )


def test_managed_startup_snapshot_uses_the_generation_fenced_report():
    from gpustack.schemas.models import ModelInstanceMemberReport

    owner, http_client = _client(None)
    owner._worker.id = 1
    owner._model_instance.distributed_servers.workloads = []
    owner._model_instance.distributed_servers.orchestration_mode = "managed"
    snapshot = ModelConfigSnapshot(
        backend_parameters=['--current'], env={'MODE': 'test'}
    )
    InferenceServer._update_model_instance(owner, 11, model_config_snapshot=snapshot)
    payload = json.loads(http_client.put.call_args.kwargs['content'])
    report = ModelInstanceMemberReport.model_validate(payload)
    assert report.restart_count == 0
    assert report.workloads is None
    assert report.observations is None
    assert report.model_config_snapshot == snapshot
    assert 'distributed_servers' not in payload


@pytest.mark.parametrize('group_recovery', [False, True])
@pytest.mark.parametrize('matching', [False, True])
def test_legacy_launch_checks_actual_configuration_against_server_policy(
    group_recovery, matching
):
    from gpustack.schemas.models import BackendEnum, DistributedServerCoordinateModeEnum
    from tests.utils.model import new_model

    owner, _ = _client(None)
    instance = owner._model_instance
    instance.backend = BackendEnum.VLLM
    instance.distributed_servers.mode = (
        DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    )
    instance.distributed_servers.group_recovery = group_recovery
    config_is_elastic = group_recovery != matching
    model = new_model(
        1,
        'model',
        huggingface_repo_id='org/repo',
        backend_parameters=['--enable-elastic-ep'] if config_is_elastic else [],
    )
    owner._clientset.models = SimpleNamespace(get=MagicMock(return_value=model))
    owner._config = SimpleNamespace(data_dir='/worker')
    if matching:
        InferenceServer.get_model(owner)
        assert (
            owner._model_config_snapshot.backend_parameters == model.backend_parameters
        )
    else:
        with pytest.raises(RuntimeError, match='differs from recovery policy'):
            InferenceServer.get_model(owner)
        assert not hasattr(owner, '_model_config_snapshot')
    owner._clientset.model_instances.get.assert_called_once_with(id=11, use_cache=False)


@pytest.mark.parametrize("declared_family", [None, "vLLM"])
def test_generic_recovery_round_reads_instance_only_if_engine_changed(declared_family):
    from gpustack.schemas.models import BackendEnum, DistributedServerCoordinateModeEnum
    from tests.utils.model import new_model

    owner, _ = _client(None)
    instance = owner._model_instance
    instance.backend = "vendor"
    servers = instance.distributed_servers
    servers.mode = DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    servers.group_recovery = False
    servers.recovery_backend = BackendEnum.CUSTOM
    model = new_model(1, "model", huggingface_repo_id="org/repo", backend="vendor")
    owner._clientset.models = SimpleNamespace(get=MagicMock(return_value=model))
    owner._config = SimpleNamespace(data_dir="/worker")
    owner.inference_backend = SimpleNamespace(
        backend_name="vendor", backend_family=declared_family
    )
    if declared_family is None:
        InferenceServer.get_model(owner)
        owner._clientset.model_instances.get.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="Restart the deployment"):
            InferenceServer.get_model(owner)
        owner._clientset.model_instances.get.assert_called_once_with(
            id=11, use_cache=False
        )


def test_same_round_cannot_launch_another_engine_with_the_same_recovery_policy():
    from gpustack.schemas.models import BackendEnum, DistributedServerCoordinateModeEnum
    from tests.utils.model import new_model

    owner, _ = _client(None)
    instance = owner._model_instance
    instance.backend = "vendor"
    servers = instance.distributed_servers
    servers.mode = DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    servers.group_recovery = True
    servers.recovery_backend = BackendEnum.VLLM
    model = new_model(1, "model", huggingface_repo_id="org/repo", backend="vendor")
    owner._clientset.models = SimpleNamespace(get=MagicMock(return_value=model))
    owner.inference_backend = SimpleNamespace(
        backend_name="vendor", backend_family=BackendEnum.SGLANG
    )
    with pytest.raises(RuntimeError, match="Restart the deployment"):
        InferenceServer.get_model(owner)


@pytest.mark.parametrize('policy', [False, True])
def test_starting_watch_preserves_the_confirmed_round_policy(policy):
    from gpustack.schemas.models import BackendEnum, DistributedServerCoordinateModeEnum
    from gpustack.server.bus import Event, EventType

    owner, _ = _client(None)
    instance = owner._model_instance
    instance.backend = BackendEnum.VLLM
    instance.distributed_servers.mode = (
        DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    )
    instance.distributed_servers.group_recovery = policy
    data = instance.model_dump()
    data['distributed_servers']['group_recovery'] = None
    data.update(state=ModelInstanceStateEnum.STARTING, resolved_path='/model')
    assert InferenceServer._stop_when_starting(
        owner, Event(type=EventType.UPDATED, data=data)
    )
    assert owner._model_instance.distributed_servers.group_recovery is policy
