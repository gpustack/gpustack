"""A running PD generation keeps its launch contract across catalog edits."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.api.exceptions import BadRequestException
from gpustack.routes import model_instances
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import (
    BackendEnum,
    DisaggregationSpec,
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    PDRevisionState,
    PortBand,
    RequestPriorityModeEnum,
    RoleSpec,
)
from gpustack.server import cache_services, controllers, services
from gpustack.server.model_revisions import deployment_spec
from gpustack.server.pd import runtime
from gpustack.server.pd.mode_resolver import resolve_pd_deployment
from tests.pd_role_catalog import role_catalog
from tests.server.test_cache_service_injection import (
    asset_providers,
    managed_cache_service,
    patch_lookups,
    shared_cache_model,
)
from tests.server.test_route_ai_proxy_grouping import _run_sync, _target
from tests.utils.model import new_model, new_model_instance


@pytest.fixture
def bound(monkeypatch):
    """Use a real serialized plan and replace only the catalog and database reads."""
    name = "vendor-custom"
    now = datetime.now(timezone.utc)
    model = new_model(
        5,
        "bound",
        huggingface_repo_id="org/model",
        cluster_id=3,
        owner_principal_id=7,
        created_at=now,
        updated_at=now,
        backend=name,
        disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="pd"),
        roles=[RoleSpec(name=role) for role in ("prefill", "decode", "router")],
        pd_revision_state=PDRevisionState(
            running_revision_id=11, execution_id="active"
        ),
    )
    backend = InferenceBackend(
        backend_name=name,
        backend_family=BackendEnum.VLLM,
        owner_principal_id=7,
        version_configs=VersionConfigDict(
            root={"nightly": {"image_name": "example/engine:nightly"}}
        ),
    )
    instance = new_model_instance(
        9, "prefill", model.id, worker_id=1, gpu_indexes=[0, 1]
    )
    instance.role = "prefill"
    instance.group_id = "5-active"
    instance.pd_revision_id = 11
    instance.backend = name
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(
        ModelInstance, "all_by_field", AsyncMock(return_value=[instance])
    )

    def save(live_family=BackendEnum.SGLANG):
        result = resolve_pd_deployment(
            model, {"nvidia"}, {name: backend}, {}, role_catalog=role_catalog()
        )
        assert result.plan is not None, result.reasons
        revision = ModelRevision(
            id=11,
            revision=1,
            model_id=model.id,
            spec=deployment_spec(model),
            plan=result.plan.model_dump(mode="json"),
        )
        reader = AsyncMock(return_value=revision)
        monkeypatch.setattr(runtime, "model_revision_by_id", reader)
        live = backend.model_copy(update={"backend_family": live_family})
        monkeypatch.setattr(
            InferenceBackend, "one_by_fields", AsyncMock(return_value=live)
        )
        monkeypatch.setattr(
            InferenceBackend, "cached_all", AsyncMock(return_value=[live])
        )
        return reader

    return model, instance, save


@pytest.mark.asyncio
async def test_external_registration_validates_against_bound_engine(bound):
    model, instance, save = bound
    model.roles[0].backend_parameters = [
        "--data-parallel-external-lb",
        "--dp=2",
        "--tp=1",
    ]
    save()
    instance.distributed_servers = DistributedServers(workloads=[])
    instance.named_ports = {"_vllm_external_api": PortBand(base=41000, count=2)}
    ranks = [
        SimpleNamespace(dp_rank=i, node_rank=0, gpu_indexes=[i], api_port=41000 + i)
        for i in (0, 1)
    ]
    workloads = [SimpleNamespace(worker_id=1, component=None, dp_rank_placements=ranks)]
    await model_instances._validate_workload_layout(None, instance, workloads)
    ranks[1].api_port = 41009
    with pytest.raises(BadRequestException):
        await model_instances._validate_workload_layout(None, instance, workloads)


@pytest.mark.asyncio
@pytest.mark.parametrize("live_family", [BackendEnum.SGLANG, None])
async def test_recovery_keeps_bound_family_across_restart(bound, live_family):
    model, instance, save = bound
    save(live_family)
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, gpu_indexes=[0, 1])
        ],
    )
    service = services.ModelInstanceService(None)
    await service._prepare_recovery_policy(instance, None)
    assert instance.distributed_servers.recovery_backend == BackendEnum.VLLM
    assert instance.distributed_servers.group_recovery is True
    restart = await service._prepare_recovery_policy(instance, {"restart_count": 1})
    assert restart["distributed_servers"].recovery_backend == BackendEnum.VLLM


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "priority", [RequestPriorityModeEnum.AUTO, RequestPriorityModeEnum.OFF]
)
async def test_proxy_uses_running_engine_even_with_priority_off(
    bound, monkeypatch, priority
):
    model, instance, save = bound
    model.request_priority_mode = priority
    reader = save()
    model.pd_revision_state.target_revision_id = 12
    result = await _run_sync(monkeypatch, model, [_target(1)])
    reader.assert_awaited_once_with(None, model.id, instance.pd_revision_id)
    (provider,) = result["kwargs"]["expected_providers"]
    assert provider["engine"] == "vllm"
    assert provider.get("requestPriorityTarget") == (
        "vllm" if priority == RequestPriorityModeEnum.AUTO else None
    )


@pytest.mark.asyncio
async def test_cache_refresh_batches_unrelated_bound_deployments(bound, monkeypatch):
    model, instance, save = bound
    reader = save()
    models, members, revisions = [], [], []
    for i in range(1, 101):
        models.append(model.model_copy(update={"id": i}))
        members.append(
            instance.model_copy(
                update={
                    "model_id": i,
                    "group_id": f"{i}-active",
                    "pd_revision_id": 100 + i,
                }
            )
        )
        revisions.append(
            reader.return_value.model_copy(update={"id": 100 + i, "model_id": i})
        )
    monkeypatch.setattr(Model, "all_by_fields", AsyncMock(return_value=models))
    monkeypatch.setattr(controllers.Worker, "all_by_fields", AsyncMock(return_value=[]))
    resolve = AsyncMock()
    monkeypatch.setattr(controllers, "resolve_instance_cache_config_safe", resolve)
    session = AsyncMock()
    session.exec.side_effect = [
        SimpleNamespace(all=lambda: members),
        SimpleNamespace(all=lambda: revisions),
    ]
    service = managed_cache_service(cluster_id=model.cluster_id)
    await controllers.CacheServiceController(MagicMock())._refresh_attached_snapshots(
        session, service
    )
    assert session.exec.await_count == 2
    reader.assert_not_awaited()
    resolve.assert_not_awaited()


@pytest.mark.asyncio
async def test_bound_cache_uses_frozen_family_on_placement_and_refresh(
    bound, monkeypatch
):
    model, instance, save = bound
    model.roles[0].extended_kv_cache = shared_cache_model().extended_kv_cache
    reader = save()
    session = AsyncMock()
    session.exec.return_value = SimpleNamespace(all=lambda: [reader.return_value])
    instance.worker_id = 2
    service = managed_cache_service(cluster_id=model.cluster_id)
    worker = SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None)
    provider = next(p for p in asset_providers() if p.name == "LMCache")
    monkeypatch.setattr(
        cache_services, "get_cache_provider", AsyncMock(return_value=provider)
    )
    instance.state = ModelInstanceStateEnum.SCHEDULED
    monkeypatch.setattr(Model, "all_by_fields", AsyncMock(return_value=[model]))
    monkeypatch.setattr(
        ModelInstance, "all_by_fields", AsyncMock(return_value=[instance])
    )
    monkeypatch.setattr(
        controllers.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    update = AsyncMock()
    monkeypatch.setattr(services.ModelInstanceService, "update", update)
    controller = controllers.CacheServiceController(MagicMock())
    with patch_lookups(service, worker=worker):
        execution = await runtime.load_pd_execution_model(
            None, model, instance.pd_revision_id
        )
        snapshot = await cache_services.resolve_instance_cache_config(
            None, execution, worker=worker, role=instance.role
        )
        assert snapshot.injected, snapshot.reason
        assert "--kv-transfer-config" in snapshot.args
        await controller._refresh_attached_snapshots(session, service)
    update.assert_awaited_once_with(instance)
    assert instance.cache_config == snapshot

    # A saved detach does not take effect until the running group is replaced.
    instance.state = ModelInstanceStateEnum.RUNNING
    model.roles[0].extended_kv_cache = None
    with patch_lookups(service, worker=worker, instances=[]):
        await controller._refresh_attached_snapshots(session, service)
    assert instance.cache_config.endpoint_live is False
    with patch_lookups(service, worker=worker):
        await controller._refresh_attached_snapshots(session, service)
    assert instance.cache_config.endpoint_live is True
    assert instance.cache_config.args == snapshot.args
