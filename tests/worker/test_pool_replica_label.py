"""A pool replica's container, from its launch to its removal, with everything
the Worker knows of itself and of the replica read from the Server's answers."""

import threading
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio
from gpustack_runtime.deployer import WorkloadPlan

import gpustack.worker.backends.base as base_module
from gpustack.client.generated_clientset import ClientSet
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DistributedServers,
    ModelInstance,
    ModelInstancePublic,
    SourceEnum,
)
from gpustack.schemas.workers import (
    WorkerPublic,
    WorkerRegistrationPublic,
    WorkerStatus,
)
from gpustack.worker import (
    instance_watch,
    serve_manager,
    worker_manager,
    workload_cleaner,
)
from gpustack.worker.backends.custom import CustomServer
from gpustack.worker.serve_manager import ServeManager
from gpustack.worker.worker import Worker as WorkerProcess
from tests.utils.model import new_model_instance, new_model_instance_workload

UUID = "0f6b1c52-7a0e-4f5e-9d55-6a1f0e3a7c11"
NOW = datetime.now(timezone.utc)
RECORD = dict(
    id=1,
    name="worker-1",
    hostname="worker-host",
    ip="127.0.0.1",
    ifname="eth0",
    port=10150,
    worker_uuid=UUID,
    created_at=NOW,
    updated_at=NOW,
)


class Server:
    """Answers as the routes do: with the public schemas, as JSON."""

    def __init__(self):
        replica = new_model_instance(7, "pooled", 1, worker_id=1)
        replica.computed_resource_claim = ComputedResourceClaim(
            ram=0, vram={0: 1}, gpu_uuids={0: "GPU-a"}
        )
        replica.source, replica.local_path = SourceEnum.LOCAL_PATH, "/m"
        replica.created_at = replica.updated_at = NOW
        self.asked, self.outages = 0, []
        self.replicas = [ModelInstancePublic.model_validate(replica.model_dump())]

    def __call__(self, request):
        path = request.url.path.rstrip("/")
        worker = WorkerPublic(**RECORD, status=None)
        items = self.replicas if path.endswith("/model-instances") else [worker]
        if path.endswith("/workers/1"):
            return httpx.Response(200, text=worker.model_dump_json())
        if path.endswith("/model-instances/7"):
            self.asked += 1
            if self.outages:
                self.outages.pop()()
            if not self.replicas:
                return httpx.Response(
                    404, json=dict(code=404, reason="NotFound", message="gone")
                )
            return httpx.Response(200, text=self.replicas[0].model_dump_json())
        page = dict(page=1, perPage=100, total=len(items), totalPage=1)
        return httpx.Response(
            200,
            json={
                "items": [item.model_dump(mode="json") for item in items],
                "pagination": page,
            },
        )

    def clientset(self):
        clientset = ClientSet("http://server", enable_cache=False)
        clientset.http_client.set_httpx_client(
            httpx.Client(
                base_url="http://server/v2", transport=httpx.MockTransport(self)
            )
        )
        return clientset


@pytest.fixture
def server():
    return Server()


@pytest_asyncio.fixture
async def worker(server, config, tmp_path, monkeypatch):
    """A Worker process that has just registered."""
    cfg = config.model_copy(update={"data_dir": str(tmp_path)})
    manager = worker_manager.WorkerManager.__new__(worker_manager.WorkerManager)
    manager._cfg, manager._is_embedded = cfg, False
    status = WorkerStatus.get_default_status()
    manager._collector = Mock()
    manager._collector.timed_collect.return_value = SimpleNamespace(
        model_dump=lambda: {**RECORD, "status": status.model_dump()}
    )
    answer = WorkerRegistrationPublic(**RECORD, status=status, token="t")
    registration = Mock(aclose=AsyncMock())
    registration.create_async = AsyncMock(
        return_value=WorkerRegistrationPublic.model_validate_json(
            answer.model_dump_json()
        )
    )
    monkeypatch.setattr(
        worker_manager, "registration_client", Mock(return_value=registration)
    )
    monkeypatch.setattr(worker_manager, "ensure_server_tls_trust", AsyncMock())
    await manager._register_worker()

    process = WorkerProcess.__new__(WorkerProcess)
    process._config = cfg
    process._worker_manager = SimpleNamespace(
        register_with_server=AsyncMock(return_value=(server.clientset(), None))
    )
    await process._register()
    return process


def _launch_managed(process, server, monkeypatch):
    """The container of a replica whose workloads are registered before they run,
    such as vLLM with an external load balancer."""
    server.replicas[0].distributed_servers = DistributedServers(
        orchestration_mode="managed", workloads=[new_model_instance_workload(1)]
    )
    created = []
    monkeypatch.setattr(serve_manager, "create_workload", created.append)
    manager = ServeManager.__new__(ServeManager)
    manager._config = process._config
    manager._worker_id_getter = process.worker_id
    manager._clientset_getter = server.clientset
    manager._model_instance_start_lock = threading.Lock()
    manager._managed_stopping = {}
    replica = server.clientset().model_instances.list().items[0]
    item = replica.distributed_servers.workloads[0]
    assert manager._create_registered_plans(
        ModelInstance.model_validate(replica.model_dump()),
        [item],
        [WorkloadPlan(name=item.name)],
        {item.name: []},
        {item.name: item.state},
    )
    return SimpleNamespace(name=item.name, labels=created[0].labels)


def _launch(process, server, monkeypatch, prepared=lambda: None):
    """The container the engine backend asks for, as the runtime lists it."""
    monkeypatch.setattr(base_module, "transform_workload_plan", lambda _c, w, _f: w)
    clientset = server.clientset()
    backend = CustomServer.__new__(CustomServer)
    backend._clientset, backend._config = clientset, process._config
    backend._fallback_registry = None
    backend._model = SimpleNamespace(gpu_type_selector=None)
    backend._worker = clientset.workers.get(process.worker_id())
    replica = clientset.model_instances.list().items[0]
    backend._model_instance = ModelInstance.model_validate(replica.model_dump())
    prepared()
    plan = backend._transform_workload_plan(WorkloadPlan(name="pooled"))
    return SimpleNamespace(name="pooled", labels=plan.labels)


@pytest.mark.asyncio
@pytest.mark.parametrize("launch", [_launch, _launch_managed])
@pytest.mark.parametrize("gone", [True, False], ids=["departed", "live"])
async def test_only_the_container_of_a_departed_replica_is_removed(
    server, worker, monkeypatch, gone, launch
):
    container = launch(worker, server, monkeypatch)
    if gone:
        server.replicas = []
    removed = []
    monkeypatch.setattr(workload_cleaner, "list_workloads", lambda: [container])
    monkeypatch.setattr(workload_cleaner, "delete_workload", removed.append)

    workload_cleaner.WorkloadCleaner(
        worker.worker_id, server.clientset, worker.worker_uuid
    ).cleanup_departed_pool_replicas()

    assert (container.labels or {}).get("gpustack.ai/pool-replica") == f"{UUID}.7"
    assert removed == ([container.name] if gone else [])


def test_the_server_keeps_the_uuid_of_a_worker_out_of_its_public_record(server):
    response = server.clientset().http_client.get_httpx_client().get("/workers/1")
    assert "worker_uuid" not in response.json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        None,
        {"draining_since": NOW},
        {"restart_count": 1},
        {"worker_id": 2},
        "deleted",
    ],
)
async def test_no_container_for_a_replica_given_up_while_it_was_prepared(
    server, worker, monkeypatch, change
):
    def give_up():
        if change == "deleted":
            server.replicas = []
        elif change:
            server.replicas = [server.replicas[0].model_copy(update=change)]

    if change is None:
        assert _launch(worker, server, monkeypatch, give_up).name == "pooled"
        return
    with pytest.raises(SystemExit):
        _launch(worker, server, monkeypatch, give_up)


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds):
        clock.now += seconds

    monkeypatch.setattr(
        instance_watch,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep),
    )
    return clock


def _late(clock):
    clock.now += 6


def _broken(clock):
    raise httpx.ConnectError("Temporary failure in name resolution")


@pytest.mark.asyncio
@pytest.mark.parametrize("outage", [_broken, _late])
async def test_a_launch_asks_again_until_the_server_tells_how_things_are(
    server, worker, monkeypatch, clock, outage
):
    """An answer held up by a broken connection shows the replica as it was."""
    server.outages = [lambda: outage(clock)] * 2
    assert _launch(worker, server, monkeypatch).name == "pooled"
    assert server.asked == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outages, error",
    [
        ([_late], TimeoutError),
        ([_late, _broken], (TimeoutError, httpx.ConnectError)),
        ([_broken], httpx.ConnectError),
    ],
    ids=["always late", "late and broken in turn", "no answer"],
)
async def test_a_launch_gives_up_asking_after_one_limit(
    server, worker, monkeypatch, clock, outages, error
):
    server.outages = [lambda o=o: o(clock) for o in outages * 100]
    with pytest.raises(error):
        _launch(worker, server, monkeypatch)
    limit = instance_watch.RECONNECT_SECONDS
    assert limit <= clock.now <= limit + instance_watch._MAX_BACKOFF_SECONDS + 6


@pytest.mark.asyncio
async def test_a_late_answer_is_taken_outside_a_pool(
    server, worker, monkeypatch, clock
):
    server.replicas[0].computed_resource_claim.gpu_uuids = None
    server.outages = [lambda: _late(clock)] * 100
    assert _launch(worker, server, monkeypatch).name == "pooled"
    assert server.asked == 1
