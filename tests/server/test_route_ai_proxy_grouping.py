from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.gateway.client.networking_higress_io_v1_api import McpBridgeRegistry
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget, TargetStateEnum
from gpustack.schemas.models import (
    LoraListEntry,
    ModelInstance,
    ModelInstanceStateEnum,
    RoleNameEnum,
    RoleSpec,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum, WorkerStatus
from gpustack.server.bus import Event, EventType
from gpustack.server.controllers import (
    ModelController,
    WorkerController,
    calculate_model_ai_proxy_services,
    calculate_destinations,
    calculate_model_destinations,
    notify_model_ai_proxy_change,
    notify_model_route_target,
    sync_model_ai_proxy,
)
from tests.utils.model import new_model, new_model_instance

CLUSTER_ID = 3
MODEL_ID = 5


class _Registry:
    def __init__(self, name):
        self.name = name

    def get_service_name(self):
        return self.name


def _cluster(id: int = CLUSTER_ID, token: str = "cluster-token") -> Cluster:
    # ``system_principal_id`` stays None so ``get_cluster_registry`` returns
    # None and destinations are built from the deployment's own instances.
    return Cluster(id=id, name=f"cluster-{id}", registration_token=token)


def _running_instance(id: int, model_id: int = MODEL_ID):
    instance = new_model_instance(
        id,
        f"instance-{id}",
        model_id,
        worker_id=id,
        state=ModelInstanceStateEnum.RUNNING,
    )
    instance.worker_ip = f"10.0.0.{id}"
    instance.port = 8000
    return instance


def _target(id: int, overridden_model_name=None, weight: int = 1, model_id=MODEL_ID):
    return ModelRouteTarget(
        id=id,
        route_id=id,
        name=f"t-{id}",
        route_name=f"r-{id}",
        model_id=model_id,
        overridden_model_name=overridden_model_name,
        weight=weight,
        state=TargetStateEnum.ACTIVE,
    )


def _model(model_id: int = MODEL_ID):
    model = new_model(model_id, "base", huggingface_repo_id="repo/base")
    model.cluster_id = CLUSTER_ID
    return model


def _destinations(*services):
    return [(1, "base", _Registry(s)) for s in services]


class _Cfg:
    gateway_namespace = "higress-system"


async def _run_sync(monkeypatch, model, targets, destinations_by_override=None):
    """Run sync_model_ai_proxy with the model and its referencing targets
    mocked; returns the (providers, rules, owned) handed to the CR diff."""
    captured = {}

    async def fake_ensure(api, name, namespace, spec_diff, extra_labels=None):
        captured["name"] = name
        captured["kwargs"] = dict(spec_diff.keywords)

    async def fake_services(session, model, instances=None):
        destinations = (
            destinations_by_override.get(None, [])
            if destinations_by_override is not None
            else _destinations("model-5-1.static")
        )
        return {registry.get_service_name() for _, _, registry in destinations}

    instance_patch = (
        nullcontext()
        if isinstance(ModelInstance.all_by_field, AsyncMock)
        else patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[]),
        )
    )
    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(return_value=targets),
        ),
        instance_patch,
        patch(
            "gpustack.server.controllers.calculate_model_ai_proxy_services",
            fake_services,
        ),
        patch(
            "gpustack.server.controllers.Cluster.one_by_id",
            AsyncMock(return_value=_cluster()),
        ),
        patch(
            "gpustack.server.controllers.mcp_handler.ensure_wasm_plugin",
            side_effect=fake_ensure,
        ),
    ):
        await sync_model_ai_proxy(
            cfg=_Cfg(), session=None, extensions_api=object(), model_id=model.id
        )
    return captured


@pytest.mark.asyncio
async def test_lora_names_never_enter_the_rule(monkeypatch):
    """Model names a deployment serves — LoRA aliases, overrides — never
    become service names: the rule carries the deployment's own registries,
    identical whatever the targets alias. They ride the provider entry's
    modelMapping instead (see the mapping tests below)."""
    model = _model()
    targets = [
        _target(1),
        _target(2, overridden_model_name="base:adapter-a"),
        _target(3, overridden_model_name="base:adapter-b"),
    ]

    captured = await _run_sync(monkeypatch, model, targets)

    (rule,) = captured["kwargs"]["expected_match_rules"]
    assert rule.config["activeProviderId"] == "gpustack-model-5"
    assert set(rule.service) == {"model-5-1.static"}
    # legacy per-route ids never ride this write — the startup cleanup
    # pass owns their retirement
    assert captured["kwargs"]["owned_provider_ids"] == {"gpustack-model-5"}
    (provider,) = captured["kwargs"]["expected_providers"]
    assert provider["apiTokens"] == ["cluster-token"]


@pytest.mark.asyncio
async def test_the_entry_maps_every_name_the_deployment_serves(monkeypatch):
    """The entry is selected by the cluster a request was delivered to, so
    the names the gateway writes for the candidate it picked have to survive,
    and anything else has to become a name this deployment serves. The LoRA
    names are the ``<base>:<lora>`` form a LoRA child route's target carries,
    which is what the gateway's own rewrite writes into the body."""
    model = _model()
    model.lora_list = [
        LoraListEntry(lora_name="adapter-a"),
        LoraListEntry(lora_name="base:adapter-b"),
    ]

    captured = await _run_sync(monkeypatch, model, [_target(1)])

    (provider,) = captured["kwargs"]["expected_providers"]
    assert provider["modelMapping"] == {
        "base": "base",
        "base:adapter-a": "base:adapter-a",
        "base:adapter-b": "base:adapter-b",
        "*": "base",
    }
    # A deployment serves its base name whatever the caller asked for, so
    # there is nothing to deny on a self-hosted entry.
    assert "modelDenySentinel" not in provider


@pytest.mark.asyncio
async def test_an_adapter_edit_moves_the_mapping(monkeypatch):
    """A deployment edit that changes the names it serves arrives as a model
    event, and the entry is rebuilt from the row, so an adapter added or
    removed moves the mapping with it."""
    model = _model()
    model.lora_list = [LoraListEntry(lora_name="adapter-a")]
    before = await _run_sync(monkeypatch, model, [_target(1)])
    model.lora_list = [LoraListEntry(lora_name="adapter-b")]
    after = await _run_sync(monkeypatch, model, [_target(1)])

    assert "base:adapter-a" in before["kwargs"]["expected_providers"][0]["modelMapping"]
    assert after["kwargs"]["expected_providers"][0]["modelMapping"] == {
        "base": "base",
        "base:adapter-b": "base:adapter-b",
        "*": "base",
    }


@pytest.mark.asyncio
async def test_alias_target_alone_gates_the_rule(monkeypatch):
    """The route reference read is an existence gate: a single aliased
    target referencing the deployment is enough for the rule to exist,
    and the rule it produces is the deployment's base services."""
    model = _model()
    targets = [_target(2, overridden_model_name="base:adapter-a")]

    captured = await _run_sync(monkeypatch, model, targets)

    (rule,) = captured["kwargs"]["expected_match_rules"]
    assert set(rule.service) == {"model-5-1.static"}


@pytest.mark.asyncio
async def test_deleted_reference_strips_the_rule(monkeypatch):
    """Only a non-deleted target keeps the rule: a deleted target leaves the
    expected rule set empty while the provider id stays owned — the write
    strips the deployment's rule and the provider goes unreferenced."""
    model = _model()
    deleted = _target(1)
    deleted.deleted_at = datetime.now(timezone.utc)

    captured = await _run_sync(monkeypatch, model, [deleted])

    assert captured["kwargs"]["expected_match_rules"] == []
    assert captured["kwargs"]["expected_providers"] == []
    assert captured["kwargs"]["owned_provider_ids"] == {"gpustack-model-5"}


@pytest.mark.asyncio
async def test_starting_instance_is_scheduled_before_the_target_is_active():
    """A STARTING instance with a resolvable registry gets its ai-proxy rule
    while its route target is still UNAVAILABLE, so the upstream credential is
    injected from the moment the ingress starts routing to the new service.
    The ingress itself keeps waiting for RUNNING."""
    model = _model()
    starting = _running_instance(1)
    starting.state = ModelInstanceStateEnum.STARTING
    unavailable = _target(1)
    unavailable.state = TargetStateEnum.UNAVAILABLE
    captured = {}

    async def fake_ensure(api, name, namespace, spec_diff, extra_labels=None):
        captured["kwargs"] = dict(spec_diff.keywords)

    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(return_value=[unavailable]),
        ),
        patch(
            "gpustack.server.controllers.get_cluster_registry",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[starting]),
        ),
        patch(
            "gpustack.server.controllers.Worker.all_by_fields",
            AsyncMock(return_value=[]),
        ),
        patch(
            "gpustack.server.controllers.Cluster.one_by_id",
            AsyncMock(return_value=_cluster()),
        ),
        patch(
            "gpustack.server.controllers.mcp_handler.ensure_wasm_plugin",
            side_effect=fake_ensure,
        ),
    ):
        assert await calculate_model_destinations(None, model) == []
        assert await calculate_model_ai_proxy_services(None, model) == {
            "model-5-1.static"
        }
        await sync_model_ai_proxy(
            cfg=_Cfg(), session=None, extensions_api=object(), model_id=model.id
        )

    (rule,) = captured["kwargs"]["expected_match_rules"]
    assert rule.service == ["model-5-1.static"]
    assert rule.config["activeProviderId"] == "gpustack-model-5"
    (provider,) = captured["kwargs"]["expected_providers"]
    assert provider["apiTokens"] == ["cluster-token"]


@pytest.mark.asyncio
async def test_starting_managed_instance_gets_prospective_ai_proxy_services():
    """A managed STARTING instance publishes no endpoints yet, so the registry
    path cannot name its services; ai-proxy must derive them from the
    workload manifest or the ingress can expose them before the rule exists.
    The ingress still waits for RUNNING."""
    from gpustack.schemas.models import DistributedServers, ModelInstanceWorkload
    from tests.utils.model import new_model_instance_workload

    model = _model()
    starting = new_model_instance(
        1, "instance-1", MODEL_ID, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    starting.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload.model_validate(
                new_model_instance_workload(
                    name="engine",
                    state="running",
                    dp_rank_placements=[
                        dict(
                            dp_rank=rank,
                            node_rank=0,
                            gpu_indexes=[rank],
                            api_port=41000 + rank,
                            ready=False,
                        )
                        for rank in (0, 1)
                    ],
                )
            )
        ]
    )
    worker = Worker(
        id=1,
        name="worker-a",
        state=WorkerStateEnum.READY,
        hostname="worker-a",
        ip="10.0.0.1",
        ifname="eth0",
        port=10150,
        worker_uuid="uuid-a",
        status=WorkerStatus.get_default_status(),
        proxy_mode=ModelInstanceProxyModeEnum.DIRECT,
    )

    with (
        patch(
            "gpustack.server.controllers.get_cluster_registry",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[starting]),
        ),
        patch(
            "gpustack.server.controllers.Worker.all_by_fields",
            AsyncMock(return_value=[worker]),
        ),
    ):
        assert await calculate_model_destinations(None, model) == []
        assert await calculate_model_ai_proxy_services(None, model) == {
            "model-5-1-dp0.static",
            "model-5-1-dp1.static",
        }


def test_prospective_service_names_match_running_endpoints():
    """The prospective derivation must name exactly the services a RUNNING
    generation publishes, so the pre-written rule is the one routing uses."""
    from gpustack.gateway.utils import prospective_model_instance_service_names
    from gpustack.utils.model_instance_workers import model_instance_endpoints
    from tests.routes.test_worker_proxy import (
        hybrid_instance,
        rank_instance,
        sglang_component_instance,
    )

    rank = rank_instance.__wrapped__()
    hybrid = hybrid_instance.__wrapped__(rank_instance.__wrapped__())
    sglang = sglang_component_instance.__wrapped__(rank_instance.__wrapped__())
    for instance in (rank, hybrid, sglang):
        workers = {
            worker_id: Worker(
                id=worker_id,
                name=f"worker-{worker_id}",
                state=WorkerStateEnum.READY,
                hostname=f"worker-{worker_id}",
                ip=f"10.0.0.{worker_id}",
                ifname="eth0",
                port=10150,
                worker_uuid=f"uuid-{worker_id}",
                status=WorkerStatus.get_default_status(),
                proxy_mode=ModelInstanceProxyModeEnum.DIRECT,
            )
            for worker_id in {
                endpoint.worker_id for endpoint in model_instance_endpoints(instance)
            }
        }
        actual = {
            f"{endpoint.registry_name}.static"
            for endpoint in model_instance_endpoints(instance)
        }
        assert prospective_model_instance_service_names([instance], workers) == actual


@pytest.mark.asyncio
async def test_native_anthropic_api_comes_from_the_deployment(monkeypatch):
    """The selector is read straight off the Model -- no lookup, and each
    deployment answers for itself."""
    model = _model()
    model.native_anthropic_api = True

    captured = await _run_sync(monkeypatch, model, [_target(1)])

    (provider,) = captured["kwargs"]["expected_providers"]
    assert provider["type"] == "gpustack-model"
    assert provider["upstreamProtocols"] == ["openai", "anthropic"]


@pytest.mark.asyncio
async def test_engine_comes_from_the_deployment_backend(monkeypatch):
    model = _model()
    model.backend = "SGLang"

    captured = await _run_sync(monkeypatch, model, [_target(1)])

    (provider,) = captured["kwargs"]["expected_providers"]
    assert provider["engine"] == "sglang"


@pytest.mark.asyncio
async def test_notify_model_ai_proxy_change_publishes_model_events(monkeypatch):
    """Reference transitions enqueue the affected models: a live model
    gets a Model event (the Model controller owns the ai-proxy rebuild);
    a deleted model needs none — its own delete event strips the entry."""
    live_model = _model()
    publish = AsyncMock()

    async def fake_one_by_id(session, id, **kw):
        return live_model if id == MODEL_ID else None

    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            new=fake_one_by_id,
        ),
        patch("gpustack.server.controllers.event_bus.publish", publish),
    ):
        await notify_model_ai_proxy_change(session=None, model_ids={MODEL_ID, 404})

    assert publish.await_count == 1
    topic, event = publish.await_args.args
    assert topic == "model_reconcile"
    assert event.data.id == MODEL_ID


@pytest.mark.asyncio
async def test_all_zero_weight_targets_still_yield_destinations():
    """Weight 0 on every target is the LB scoring / round-robin mode, not
    "no traffic": the gateway plugin selects among candidates, but the
    route's ingress must still exist, so the registries flatten to an
    equal placeholder share instead of being dropped entirely (a plain
    flatten yields no destinations and the ingress is deleted)."""
    model = _model()

    with (
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(return_value=[_target(1, weight=0), _target(2, weight=0)]),
        ),
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.Cluster.one_by_id",
            AsyncMock(return_value=_cluster()),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[_running_instance(1), _running_instance(2)]),
        ),
        patch(
            "gpustack.server.controllers.Worker.all_by_fields",
            AsyncMock(return_value=[]),
        ),
    ):
        destinations, _ = await calculate_destinations(
            session=None, model_route=ModelRoute(id=1, name="base")
        )

    # Both targets share the deployment's two instances (4 registry
    # entries in all): an equal 25% split, not an empty list.
    assert [weight for weight, _, _ in destinations] == [25, 25, 25, 25]


@pytest.mark.asyncio
async def test_fallback_target_stays_out_of_main_destinations():
    """A fallback target is entered only after the main tier fails.

    The main ingress's destinations are what Envoy load-balances over, so a
    fallback target listed there takes a share of every healthy request --
    and while it is down, a share of the route's 503s. It belongs to the
    fallback destination list alone.
    """
    main_model = _model(MODEL_ID)
    fallback_model = _model(MODEL_ID + 1)

    async def model_by_id(session, id, **kwargs):
        return {MODEL_ID: main_model, MODEL_ID + 1: fallback_model}.get(id)

    async def instances_by_model(session, field, value, **kwargs):
        if value == MODEL_ID:
            return [_running_instance(1)]
        return [_running_instance(2, model_id=MODEL_ID + 1)]

    main_target = _target(1, weight=0)
    fallback_target = _target(2, weight=0, model_id=MODEL_ID + 1)
    fallback_target.fallback_status_codes = ["5xx"]

    with (
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(return_value=[main_target, fallback_target]),
        ),
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(side_effect=model_by_id),
        ),
        patch(
            "gpustack.server.controllers.Cluster.one_by_id",
            AsyncMock(return_value=_cluster()),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(side_effect=instances_by_model),
        ),
        patch(
            "gpustack.server.controllers.Worker.all_by_fields",
            AsyncMock(return_value=[]),
        ),
    ):
        destinations, fallback = await calculate_destinations(
            session=None, model_route=ModelRoute(id=1, name="base")
        )

    assert [registry.get_service_name() for _, _, registry in destinations] == [
        f"model-{MODEL_ID}-1.static"
    ]
    assert [registry.get_service_name() for _, _, registry in fallback] == [
        f"model-{MODEL_ID + 1}-2.static"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed_field, should_notify",
    [
        ("native_anthropic_api", True),
        ("replicas", True),
        ("description", False),
        ("worker_proxy_address", True),
        ("worker_proxy_mode", True),
    ],
)
async def test_native_anthropic_api_edit_reaches_the_route(
    changed_field, should_notify
):
    """``native_anthropic_api`` is consumed where the route's provider entry is
    built, and that only runs off a route event -- so the Model controller has
    to treat it as route-affecting or flipping the selector would change nothing
    until the deployment happened to scale."""
    model = new_model(MODEL_ID, "base", huggingface_repo_id="repo/base")
    model.cluster_id = CLUSTER_ID
    hydrated = new_model(MODEL_ID, "base", huggingface_repo_id="repo/base")

    publish = AsyncMock()
    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=hydrated),
        ),
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_fields",
            AsyncMock(return_value=[_target(1)]),
        ),
        patch("gpustack.server.controllers.event_bus.publish", publish),
    ):
        await notify_model_route_target(
            session=None,
            model=model,
            event=Event(
                type=EventType.UPDATED,
                data=model,
                changed_fields={changed_field: (None, "x")},
            ),
        )

    assert publish.await_count == (1 if should_notify else 0)


class _NullSession:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *args):
        return False


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['proxy_address', 'state', 'unreachable', 'labels'])
async def test_worker_recovery_fanout_wakes_models_and_rebuilds_tunnel_routes(field):
    """A tunnel worker's proxy address coming back is the last event of the
    outage ordering: the instances are RUNNING again and ``ready_replicas``
    has already settled, so the fan-out from ``_notify_relatives`` is the
    only trigger left that can rebuild the gateway route. The
    route-target notification is made directly rather than riding the model
    event, whose ``changed_fields`` the coordinator drops on the wire -- a
    bare event is filtered out by ``notify_model_route_target`` and the
    route stays missing indefinitely."""
    worker = Worker(
        id=1,
        name="tunnel-worker",
        state=WorkerStateEnum.READY,
        hostname="host-b",
        ip="10.0.0.2",
        ifname="eth0",
        port=10128,
        worker_uuid="uuid-b",
        status=WorkerStatus.get_default_status(),
        proxy_mode=ModelInstanceProxyModeEnum.TUNNEL,
        proxy_address="http://10.0.0.2:10129",
    )
    instance = new_model_instance(1, "instance-1", MODEL_ID, worker_id=1)
    instance.model = _model()

    publish = AsyncMock()
    with (
        patch(
            "gpustack.server.controllers.async_session",
            return_value=_NullSession(),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_fields",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            'gpustack.server.controllers.Model.all_by_fields',
            AsyncMock(return_value=[_model()]),
        ),
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=_model()),
        ),
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_fields",
            AsyncMock(return_value=[_target(1)]),
        ),
        patch("gpustack.server.controllers.event_bus.publish", publish),
    ):
        controller = WorkerController.__new__(WorkerController)
        await controller._notify_relatives(
            Event(
                type=EventType.UPDATED,
                data=worker,
                changed_fields={
                    field: {
                        'proxy_address': (None, worker.proxy_address),
                        'state': (WorkerStateEnum.UNREACHABLE, WorkerStateEnum.READY),
                        'unreachable': (True, False),
                        'labels': ({}, {'env': 'test'}),
                    }[field]
                },
            )
        )

    # One bare model event per model on the worker. The direct
    # route-target notification only fires when it carries the synthetic
    # ``worker_*`` fields; for a plain state or unreachable flip the bare
    # model event alone reaches the route through the Model controller.
    assert publish.await_count == (
        2 if field == "proxy_address" else 0 if field == "labels" else 1
    )
    if field != 'labels':
        assert publish.await_args_list[0].args[1].data.id == MODEL_ID
    if field == 'proxy_address':
        assert "model" in publish.await_args_list[1].args[1].changed_fields


@pytest.mark.asyncio
async def test_pd_group_weights_only_the_router():
    """A role-bearing group splits no traffic onto its prefill or decode.

    The registry side (``_ensure_model_mcp_bridge``) already narrows to the
    router, so a weight naming a GPU member points at an upstream Envoy has no
    cluster for. Measured on a 1P1D Ascend group: the annotation read
    ``34% router / 33% prefill / 33% decode``, the router's third answered
    correctly and the other two never returned at all.
    """
    model = new_model(MODEL_ID, "asc-pd", model_scope_model_id="Qwen/Qwen3-30B-A3B")
    model.cluster_id = CLUSTER_ID
    model.roles = [
        RoleSpec(name=RoleNameEnum.PREFILL.value, replicas=1),
        RoleSpec(name=RoleNameEnum.DECODE.value, replicas=1),
        RoleSpec(name=RoleNameEnum.ROUTER.value, replicas=1),
    ]
    prefill = _running_instance(1)
    prefill.role = RoleNameEnum.PREFILL.value
    decode = _running_instance(2)
    decode.role = RoleNameEnum.DECODE.value
    router = _running_instance(3)
    router.role = RoleNameEnum.ROUTER.value

    with (
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(return_value=[_target(1)]),
        ),
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.Cluster.one_by_id",
            AsyncMock(return_value=_cluster()),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[prefill, decode, router]),
        ),
        patch(
            "gpustack.server.controllers.Worker.all_by_fields",
            AsyncMock(return_value=[]),
        ),
    ):
        destinations, _ = await calculate_destinations(
            session=None, model_route=ModelRoute(id=1, name="asc-pd")
        )

    assert [registry.get_service_name() for _, _, registry in destinations] == [
        f"model-{MODEL_ID}-3.static"
    ]


@pytest.mark.asyncio
async def test_group_without_a_running_router_weights_nothing():
    """No router running means no destination, not a fall back to the members.

    There is no member of a group that answers a whole request on its own, so
    an empty destination list is the honest answer and the route reports the
    deployment as unavailable.
    """
    model = new_model(MODEL_ID, "asc-pd", model_scope_model_id="Qwen/Qwen3-30B-A3B")
    model.cluster_id = CLUSTER_ID
    model.roles = [
        RoleSpec(name=RoleNameEnum.PREFILL.value, replicas=1),
        RoleSpec(name=RoleNameEnum.DECODE.value, replicas=1),
        RoleSpec(name=RoleNameEnum.ROUTER.value, replicas=1),
    ]
    prefill = _running_instance(1)
    prefill.role = RoleNameEnum.PREFILL.value
    decode = _running_instance(2)
    decode.role = RoleNameEnum.DECODE.value

    with (
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(return_value=[_target(1)]),
        ),
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.Cluster.one_by_id",
            AsyncMock(return_value=_cluster()),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[prefill, decode]),
        ),
        patch(
            "gpustack.server.controllers.Worker.all_by_fields",
            AsyncMock(return_value=[]),
        ),
    ):
        destinations, fallback = await calculate_destinations(
            session=None, model_route=ModelRoute(id=1, name="asc-pd")
        )

    assert destinations == []
    assert fallback == []


@pytest.mark.asyncio
async def test_legacy_registry_failure_does_not_block_existing_target_notification(
    monkeypatch,
):
    from unittest.mock import MagicMock
    from gpustack.server import controllers

    order = []
    monkeypatch.setattr(
        controllers,
        '_model_gateway_registry_inputs',
        AsyncMock(return_value=([], {})),
    )
    monkeypatch.setattr(
        controllers,
        'notify_model_route_target',
        AsyncMock(side_effect=lambda **kwargs: order.append('notify')),
    )
    monkeypatch.setattr(
        controllers,
        'sync_categories_and_meta',
        AsyncMock(side_effect=lambda *args: order.append('categories')),
    )

    async def registry(**kwargs):
        order.append('registry')
        raise RuntimeError('MCP unavailable')

    monkeypatch.setattr(controllers.mcp_handler, 'ensure_model_mcp_bridge', registry)
    controller = controllers.ModelController.__new__(controllers.ModelController)
    controller._disable_gateway = False
    controller._config = MagicMock()
    controller._higress_extension_api = object()
    controller._higress_network_api = object()
    controller._sync_model_ai_proxy = AsyncMock()
    model = _model()
    with pytest.raises(RuntimeError, match='MCP unavailable'):
        await controller._sync_model_gateway(
            None, model, Event(type=EventType.UPDATED, data=model)
        )
    assert order == ['categories', 'registry', 'notify']
    controllers._model_gateway_registry_inputs.assert_awaited_once()
    controller._sync_model_ai_proxy.assert_not_awaited()


@pytest.mark.asyncio
async def test_routes_learn_of_a_replica_after_its_upstream_and_credential(
    monkeypatch,
):
    """A route written ahead of the upstream or the credential it relies on
    answers 503 or 401 until the other catches up."""
    from unittest.mock import MagicMock
    from gpustack.server import controllers

    order = []
    monkeypatch.setattr(
        controllers,
        'notify_model_route_target',
        AsyncMock(side_effect=lambda **kwargs: order.append('route')),
    )
    monkeypatch.setattr(controllers, 'sync_categories_and_meta', AsyncMock())
    controller = controllers.ModelController.__new__(controllers.ModelController)
    controller._disable_gateway = False
    controller._config = MagicMock()
    controller._ensure_model_mcp_bridge = AsyncMock(
        side_effect=lambda *args: order.append('upstream')
    )
    controller._sync_model_ai_proxy = AsyncMock(
        side_effect=lambda *args: order.append('credential')
    )
    controller._sync_decision_catalogue = AsyncMock()
    model = _model()
    await controller._sync_model_gateway(
        None, model, Event(type=EventType.UPDATED, data=model)
    )
    assert order == ['upstream', 'credential', 'route']


@pytest.mark.asyncio
async def test_managed_rank_and_component_services_use_cluster_credentials(monkeypatch):
    services = [
        'model-5-1-dp0.static',
        'model-5-1-dp1.static',
        'model-5-2.static',
    ]
    captured = await _run_sync(
        monkeypatch,
        _model(),
        [_target(1)],
        destinations_by_override={None: _destinations(*services)},
    )
    (provider,) = captured['kwargs']['expected_providers']
    (rule,) = captured['kwargs']['expected_match_rules']
    assert provider['apiTokens'] == ['cluster-token']
    assert sorted(rule.service) == sorted(services)
    assert rule.config['activeProviderId'] == provider['id']


@pytest.mark.asyncio
async def test_missing_cluster_token_warns_without_exposing_credentials(
    monkeypatch, caplog
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from gpustack.server.controllers import cluster_registration_tokens
    from gpustack.schemas.clusters import Cluster

    monkeypatch.setattr(
        Cluster,
        'one_by_id',
        AsyncMock(return_value=SimpleNamespace(registration_token=None)),
    )
    assert await cluster_registration_tokens(MagicMock(), 1) == []
    assert 'has no registration token' in caplog.text


@pytest.mark.asyncio
async def test_sync_model_ai_proxy_retains_rule_during_worker_to_tunnel_switch():
    """Switching a worker into TUNNEL mode sets proxy_mode before the tunnel
    connects and populates proxy_address. Routing must still wait for the
    tunnel, while ai-proxy must retain the deployment's static service rule
    so upstream requests carry cluster credentials as soon as tunnel routing
    activates."""
    model = _model()
    instance = _running_instance(1)
    worker = Worker(
        id=1,
        name="worker-b",
        state=WorkerStateEnum.READY,
        hostname="worker-b",
        ip="10.0.0.2",
        ifname="eth0",
        port=10150,
        worker_uuid="uuid-b",
        status=WorkerStatus.get_default_status(),
        proxy_mode=ModelInstanceProxyModeEnum.TUNNEL,
        proxy_address=None,
    )
    captured = {}

    async def fake_ensure(api, name, namespace, spec_diff, extra_labels=None):
        captured["kwargs"] = dict(spec_diff.keywords)

    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(return_value=[_target(1)]),
        ),
        patch(
            "gpustack.server.controllers.get_cluster_registry",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            "gpustack.server.controllers.Worker.all_by_fields",
            AsyncMock(return_value=[worker]),
        ),
        patch(
            "gpustack.server.controllers.Cluster.one_by_id",
            AsyncMock(return_value=_cluster()),
        ),
        patch(
            "gpustack.server.controllers.mcp_handler.ensure_wasm_plugin",
            side_effect=fake_ensure,
        ),
    ):
        assert await calculate_model_destinations(None, model) == []
        await sync_model_ai_proxy(
            cfg=_Cfg(), session=None, extensions_api=object(), model_id=model.id
        )

    (provider,) = captured["kwargs"]["expected_providers"]
    (rule,) = captured["kwargs"]["expected_match_rules"]
    assert provider["apiTokens"] == ["cluster-token"]
    assert rule.service == [f"model-{MODEL_ID}-1.static"]


@pytest.mark.asyncio
async def test_pending_tunnel_ai_proxy_skips_maintenance_and_stopped_instances():
    """Maintenance-drained workers and non-running instances must not keep an
    ai-proxy rule alive while waiting for a tunnel address."""
    from gpustack.schemas.workers import Maintenance

    model = _model()
    running = _running_instance(1)
    starting = _running_instance(2)
    starting.state = ModelInstanceStateEnum.STARTING
    maint_worker = Worker(
        id=1,
        name="worker-maint",
        state=WorkerStateEnum.MAINTENANCE,
        hostname="worker-maint",
        ip="10.0.0.2",
        ifname="eth0",
        port=10150,
        worker_uuid="uuid-m",
        status=WorkerStatus.get_default_status(),
        proxy_mode=ModelInstanceProxyModeEnum.TUNNEL,
        proxy_address=None,
        maintenance=Maintenance(enabled=True, message="draining"),
    )
    starting_worker = Worker(
        id=2,
        name="worker-starting",
        state=WorkerStateEnum.READY,
        hostname="worker-starting",
        ip="10.0.0.3",
        ifname="eth0",
        port=10150,
        worker_uuid="uuid-s",
        status=WorkerStatus.get_default_status(),
        proxy_mode=ModelInstanceProxyModeEnum.TUNNEL,
        proxy_address=None,
    )

    with (
        patch(
            "gpustack.server.controllers.get_cluster_registry",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[running, starting]),
        ),
        patch(
            "gpustack.server.controllers.Worker.all_by_fields",
            AsyncMock(return_value=[maint_worker, starting_worker]),
        ),
    ):
        assert await calculate_model_ai_proxy_services(None, model) == set()


def test_pending_tunnel_service_names_preserves_multi_workload_endpoints():
    """When one endpoint of a multi-workload instance is on a pending TUNNEL
    worker, ai-proxy keeps both that endpoint's static service and sibling
    ready endpoints."""
    from gpustack.gateway.utils import pending_tunnel_service_names
    from tests.routes.test_worker_proxy import hybrid_instance, rank_instance

    instance = hybrid_instance.__wrapped__(rank_instance.__wrapped__())
    workers = {
        1: Worker(
            id=1,
            name="worker-a",
            cluster_id=instance.cluster_id,
            state=WorkerStateEnum.READY,
            hostname="worker-a",
            ip="10.0.0.1",
            ifname="eth0",
            port=10150,
            worker_uuid="uuid-a",
            status=WorkerStatus.get_default_status(),
            proxy_mode=ModelInstanceProxyModeEnum.DIRECT,
        ),
        2: Worker(
            id=2,
            name="worker-b",
            cluster_id=instance.cluster_id,
            state=WorkerStateEnum.READY,
            hostname="worker-b",
            ip="10.0.0.2",
            ifname="eth0",
            port=10150,
            worker_uuid="uuid-b",
            status=WorkerStatus.get_default_status(),
            proxy_mode=ModelInstanceProxyModeEnum.TUNNEL,
            proxy_address=None,
        ),
    }
    services = pending_tunnel_service_names([instance], workers)
    assert services == {"model-1-7-w1.static", "model-1-7-w2.static"}


@pytest.mark.asyncio
async def test_sync_model_ai_proxy_skips_unchanged_cached_spec(monkeypatch):
    """Repeated reconciles with an identical ai-proxy entry skip WasmPlugin reads."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    model = _model()
    target = SimpleNamespace(
        deleted_at=None,
        state=TargetStateEnum.ACTIVE,
    )
    ensure = AsyncMock()
    monkeypatch.setattr(
        "gpustack.server.controllers.Model.one_by_id", AsyncMock(return_value=model)
    )
    monkeypatch.setattr(
        "gpustack.server.controllers.ModelRouteTarget.all_by_field",
        AsyncMock(return_value=[target]),
    )
    monkeypatch.setattr(
        "gpustack.server.controllers.ModelInstance.all_by_field",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "gpustack.server.controllers.calculate_model_ai_proxy_services",
        AsyncMock(return_value={"model-42-0.static"}),
    )
    monkeypatch.setattr(
        "gpustack.server.controllers.cluster_registration_tokens",
        AsyncMock(return_value=["tok"]),
    )
    monkeypatch.setattr(
        "gpustack.server.controllers.mcp_handler.ensure_wasm_plugin", ensure
    )

    clock = [1000.0]
    monkeypatch.setattr("gpustack.server.controllers.time.monotonic", lambda: clock[0])
    cfg = SimpleNamespace(gateway_namespace="ns")
    cache = {}
    await sync_model_ai_proxy(
        cfg, MagicMock(), MagicMock(), MODEL_ID, synced_cache=cache
    )
    await sync_model_ai_proxy(
        cfg, MagicMock(), MagicMock(), MODEL_ID, synced_cache=cache
    )
    assert ensure.await_count == 1

    # Somebody else may have changed the plugin in the meantime.
    clock[0] += 300
    await sync_model_ai_proxy(
        cfg, MagicMock(), MagicMock(), MODEL_ID, synced_cache=cache
    )
    assert ensure.await_count == 2

    # Changing the service set invalidates the cache and triggers a write.
    monkeypatch.setattr(
        "gpustack.server.controllers.calculate_model_ai_proxy_services",
        AsyncMock(return_value={"model-42-1.static"}),
    )
    await sync_model_ai_proxy(
        cfg, MagicMock(), MagicMock(), MODEL_ID, synced_cache=cache
    )
    assert ensure.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("row", ["gone", "soft_deleted"])
async def test_a_deleted_model_leaves_nothing_in_the_digest_cache(monkeypatch, row):
    model = _model()
    if row == "soft_deleted":
        model.deleted_at = datetime.now(timezone.utc)
    ensure = AsyncMock()
    prefix = "gpustack.server.controllers."
    monkeypatch.setattr(
        prefix + "Model.one_by_id",
        AsyncMock(return_value=None if row == "gone" else model),
    )
    monkeypatch.setattr(
        prefix + "ModelRouteTarget.all_by_field", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(prefix + "mcp_handler.ensure_wasm_plugin", ensure)
    cache = {MODEL_ID: "digest of the time it was there", 6: "another"}

    await sync_model_ai_proxy(_Cfg(), None, None, MODEL_ID, synced_cache=cache)

    ensure.assert_awaited_once()
    assert cache == {6: "another"}


@pytest.mark.asyncio
async def test_a_deleted_model_that_had_no_entry_is_forgotten_too(monkeypatch):
    prefix = "gpustack.server.controllers."
    row = AsyncMock(return_value=_model())
    monkeypatch.setattr(prefix + "Model.one_by_id", row)
    monkeypatch.setattr(
        prefix + "ModelRouteTarget.all_by_field", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(prefix + "mcp_handler.ensure_wasm_plugin", AsyncMock())
    cache = {}
    await sync_model_ai_proxy(_Cfg(), None, None, MODEL_ID, synced_cache=cache)
    assert MODEL_ID in cache

    row.return_value = None
    await sync_model_ai_proxy(_Cfg(), None, None, MODEL_ID, synced_cache=cache)
    assert cache == {}


@pytest.mark.asyncio
async def test_a_failed_write_is_not_taken_for_the_state_of_the_gateway(monkeypatch):
    """Going back to the former content has to be written after a write whose
    outcome is unknown."""
    prefix = "gpustack.server.controllers."
    monkeypatch.setattr(prefix + "Model.one_by_id", AsyncMock(return_value=_model()))
    monkeypatch.setattr(
        prefix + "ModelRouteTarget.all_by_field", AsyncMock(return_value=[_target(1)])
    )
    monkeypatch.setattr(
        prefix + "ModelInstance.all_by_field", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        prefix + "cluster_registration_tokens", AsyncMock(return_value=["tok"])
    )
    services = AsyncMock(return_value={"model-5-1.static"})
    monkeypatch.setattr(prefix + "calculate_model_ai_proxy_services", services)
    ensure = AsyncMock()
    monkeypatch.setattr(prefix + "mcp_handler.ensure_wasm_plugin", ensure)
    cache = {}
    await sync_model_ai_proxy(_Cfg(), None, None, MODEL_ID, synced_cache=cache)

    services.return_value = {"model-5-2.static"}
    ensure.side_effect = RuntimeError("timed out")
    with pytest.raises(RuntimeError):
        await sync_model_ai_proxy(_Cfg(), None, None, MODEL_ID, synced_cache=cache)

    services.return_value = {"model-5-1.static"}
    ensure.side_effect = None
    await sync_model_ai_proxy(_Cfg(), None, None, MODEL_ID, synced_cache=cache)
    assert ensure.await_count == 3


@pytest.mark.asyncio
async def test_a_delete_that_carries_only_the_id_strips_the_credential(monkeypatch):
    @asynccontextmanager
    async def session():
        yield None

    monkeypatch.setattr("gpustack.server.controllers.async_session", session)
    sync = AsyncMock()
    monkeypatch.setattr("gpustack.server.controllers.sync_model_ai_proxy", sync)
    controller = ModelController.__new__(ModelController)
    controller._disable_gateway = False
    controller._config = None
    controller._higress_extension_api = None
    controller._ai_proxy_cache = {}
    controller._sync_decision_entry = AsyncMock()
    event = Event(type=EventType.DELETED, data=None)
    event.id = MODEL_ID

    await controller._reconcile(event)

    assert sync.await_args.kwargs["model_id"] == MODEL_ID


@pytest.mark.asyncio
async def test_a_versioned_pd_target_is_read_from_the_frozen_plan(monkeypatch):
    """The engines of a versioned PD deployment run on the plan saved at
    commit, not on the backend definitions as they stand: the gateway reads
    its priority target off the execution model, and composes no seed from
    the live definitions -- a default changed after the commit (SGLang's
    direction among them) must not move the translation out from under the
    running engines."""
    from gpustack.schemas.models import RequestPriorityModeEnum
    from gpustack.server import controllers

    model = _model()
    model.request_priority_mode = RequestPriorityModeEnum.AUTO
    model.roles = [RoleSpec(name="prefill"), RoleSpec(name="decode")]
    model.pd_revision_state = object()
    frozen = _model()
    frozen.roles = [
        RoleSpec(name="prefill", backend_parameters=["--enable-priority-scheduling"]),
        RoleSpec(name="decode", backend_parameters=["--enable-priority-scheduling"]),
    ]

    captured = {}

    def fake_target(priority_model, families, seeds):
        captured["model"] = priority_model
        captured["seeds"] = seeds
        return "sglang"

    async def seeds_never_loaded(*args, **kwargs):  # pragma: no cover
        raise AssertionError("a frozen PD plan needs no live seed")

    async def fake_families(session, m, *args, **kwargs):
        return {}

    async def fake_execution(session, m, revision_id):
        return frozen

    async def noop_warnings(*args, **kwargs):
        return None

    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(return_value=[_target(1)]),
        ),
        patch(
            "gpustack.server.controllers.calculate_model_ai_proxy_services",
            AsyncMock(return_value={"model-5-1.static"}),
        ),
        patch(
            "gpustack.server.controllers.Cluster.one_by_id",
            AsyncMock(return_value=_cluster()),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[_running_instance(1)]),
        ),
        patch(
            "gpustack.server.controllers.execution_revision_id",
            return_value=42,
        ),
        patch(
            "gpustack.server.controllers.load_pd_execution_model",
            AsyncMock(side_effect=fake_execution),
        ),
        patch(
            "gpustack.server.controllers.load_model_backend_families",
            AsyncMock(side_effect=fake_families),
        ),
        patch(
            "gpustack.server.controllers.load_model_backend_seeds",
            AsyncMock(side_effect=seeds_never_loaded),
        ),
        patch.object(
            controllers.mcp_handler, "log_request_priority_warnings", noop_warnings
        ),
        patch.object(
            controllers.mcp_handler,
            "model_ai_proxy_engine",
            lambda m, backend_families: "sglang",
        ),
        patch.object(controllers.mcp_handler, "request_priority_target", fake_target),
        patch.object(controllers.mcp_handler, "ensure_wasm_plugin", AsyncMock()),
    ):
        await sync_model_ai_proxy(
            cfg=_Cfg(), session=None, extensions_api=object(), model_id=model.id
        )

    assert captured["model"] is frozen
    assert captured["seeds"] is None


@pytest.mark.asyncio
async def test_a_plain_priority_target_still_reads_the_live_seed(monkeypatch):
    """The frozen-plan read is a PD-deployment concern only: a deployment with
    no bound execution keeps composing its seed from the live definitions."""
    from gpustack.schemas.models import RequestPriorityModeEnum
    from gpustack.utils.command import BackendSeed
    from gpustack.server import controllers

    model = _model()
    model.request_priority_mode = RequestPriorityModeEnum.AUTO
    model.pd_revision_state = None
    seeds = {("vLLM", None): BackendSeed(parameters=["--scheduling-policy", "fcfs"])}
    captured = {}

    def fake_target(priority_model, families, seed_arg):
        captured["model"] = priority_model
        captured["seeds"] = seed_arg
        return None

    async def noop_warnings(*args, **kwargs):
        return None

    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(return_value=[_target(1)]),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[]),
        ),
        patch(
            "gpustack.server.controllers.calculate_model_ai_proxy_services",
            AsyncMock(return_value={"model-5-1.static"}),
        ),
        patch(
            "gpustack.server.controllers.Cluster.one_by_id",
            AsyncMock(return_value=_cluster()),
        ),
        patch(
            "gpustack.server.controllers.load_model_backend_families",
            AsyncMock(return_value={}),
        ),
        patch(
            "gpustack.server.controllers.load_model_backend_seeds",
            AsyncMock(return_value=seeds),
        ),
        patch.object(
            controllers.mcp_handler, "log_request_priority_warnings", noop_warnings
        ),
        patch.object(
            controllers.mcp_handler,
            "model_ai_proxy_engine",
            lambda m, backend_families: "vllm",
        ),
        patch.object(controllers.mcp_handler, "request_priority_target", fake_target),
        patch.object(controllers.mcp_handler, "ensure_wasm_plugin", AsyncMock()),
    ):
        await sync_model_ai_proxy(
            cfg=_Cfg(), session=None, extensions_api=object(), model_id=model.id
        )

    assert captured["model"] is model
    assert captured["seeds"] == seeds


@pytest.mark.asyncio
async def test_a_waiting_request_keeps_the_name_that_the_deployment_serves(
    monkeypatch,
):
    """The request that starts a deployment goes through the same provider entry
    as every later one: an alias becomes the deployment's name on the way to
    whoever holds it, and a LoRA name stays."""
    from unittest.mock import MagicMock

    from gpustack.server.replicas import cold_start

    model = _model()
    model.lora_list = [LoraListEntry(lora_name="adapter-a")]
    name = f"model-{MODEL_ID}-0"
    monkeypatch.setattr(cold_start, "_gate", MagicMock())
    monkeypatch.setattr(
        cold_start,
        "entry_registry",
        lambda model_id: McpBridgeRegistry(name=name, type="static"),
    )
    nobody = AsyncMock(return_value=(None, [], {}))
    prefix = "gpustack.server.controllers."
    monkeypatch.setattr(prefix + "_load_model_destination_inputs", nobody)
    services = await calculate_model_ai_proxy_services(None, model)
    assert services == {f"{name}.static"}

    captured = await _run_sync(
        monkeypatch,
        model,
        [_target(1, overridden_model_name="base:adapter-a")],
        {None: _destinations(*services)},
    )

    (rule,) = captured["kwargs"]["expected_match_rules"]
    assert set(rule.service) == services
    (provider,) = captured["kwargs"]["expected_providers"]
    assert provider["modelMapping"] == {
        "base": "base",
        "base:adapter-a": "base:adapter-a",
        "*": "base",
    }
