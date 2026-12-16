from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from gpustack.api.exceptions import register_handlers
from gpustack.routes.worker import port_reservations as routes
from gpustack.schemas.models import DistributedServers
from gpustack.worker.port_reservations import WorkerPortReservations
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model_instance


@pytest.fixture
def app(tmp_path, monkeypatch):
    clientset = MagicMock()
    instance = new_model_instance(7, "model", 1, worker_id=1)
    clientset.model_instances.get.return_value = instance
    clientset.model_instances.list.return_value = SimpleNamespace(items=[])
    clientset.cache_service_instances.list.return_value = SimpleNamespace(items=[])
    config = SimpleNamespace(
        token="registration-token",
        log_dir=str(tmp_path),
        service_port_range="40000-40063",
    )
    manager = ServeManager(lambda: 1, lambda: clientset, config)
    app = FastAPI()
    app.state.config = config
    app.state.token = "worker-token"
    app.state.serve_manager = manager
    app.state.worker_ip_getter = lambda: "127.0.0.1"
    app.include_router(routes.router)
    register_handlers(app)
    monkeypatch.setattr("gpustack.utils.network.is_port_available", lambda *args: True)
    return app


def _client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app),
        base_url="http://worker",
        headers={"Authorization": "Bearer worker-token"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
async def test_coordination_requires_worker_management_token(app, method):
    async with _client(app) as client:
        client.headers["Authorization"] = "Bearer inference-only-key"
        response = await client.request(method, "/port-reservations/7")
    assert response.status_code == 401
    app.state.serve_manager._clientset.model_instances.get.assert_not_called()


@pytest.mark.asyncio
async def test_snapshot_contains_local_claims_cache_and_socket_occupancy(
    app, monkeypatch
):
    manager = app.state.serve_manager
    registry = manager._port_reservations
    registry.cache_ports[1] = (40021, 40029)
    registry.model_claims[8] = ("another-attempt", {40022})
    monkeypatch.setattr(
        "gpustack.utils.network.is_port_available", lambda port, host: port != 40023
    )
    async with _client(app) as client:
        response = await client.get("/port-reservations/7")
    assert response.status_code == 200
    assert response.json()["unavailable_ports"] == [40021, 40022, 40023, 40029]
    assert response.json()["pending_cleanup"]
    assert 7 in manager._model_instance_by_instance_id
    manager._clientset.model_instances.get.assert_called_once_with(
        id=7, use_cache=False
    )


@pytest.mark.asyncio
async def test_claim_is_atomic_idempotent_and_fenced_until_cancelled(app):
    token = str(uuid4())
    registry = app.state.serve_manager._port_reservations
    generations = {1: str(registry.claim_generation(7))}
    payload = {
        "token": token,
        "ports": list(range(40019, 40029)),
        "generations": generations,
    }
    async with _client(app) as client:
        for _ in range(2):
            response = await client.post("/port-reservations/7", json=payload)
            assert response.json()["accepted"]
        registry.cache_ports[9] = (40030,)
        response = await client.post(
            "/port-reservations/7",
            json={"token": str(uuid4()), "ports": [40030], "generations": generations},
        )
        assert not response.json()["accepted"]
        await client.delete(
            "/port-reservations/7", headers={"X-Claim-Token": str(uuid4())}
        )
        assert registry.model_claims[7][1] == set(payload["ports"])
        response = await client.delete(
            "/port-reservations/7", headers={"X-Claim-Token": token}
        )
        assert response.status_code == 204
        assert 7 not in registry.model_claims
        response = await client.post("/port-reservations/7", json=payload)
        assert not response.json()["accepted"]


@pytest.mark.asyncio
async def test_published_claim_cannot_be_recovered(app):
    instance = app.state.serve_manager._clientset.model_instances.get.return_value
    async with _client(app) as client:
        snapshot = (await client.get("/port-reservations/7")).json()
        claim = {
            "token": str(uuid4()),
            "ports": [40020],
            "generations": {1: snapshot["generation"]},
        }
        assert (await client.post("/port-reservations/7", json=claim)).json()[
            "accepted"
        ]
        snapshot = (await client.get("/port-reservations/7")).json()
        instance.port = 40020
        instance.ports = [40020]
        claim.update(token=str(uuid4()), replaces={1: snapshot["claim_version"]})
        response = await client.post("/port-reservations/7", json=claim)
    assert response.status_code == 200
    assert not response.json()["accepted"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["unassigned", "published", "out_of_range"])
async def test_claim_rejects_invalid_placement_or_ports(app, kind):
    manager = app.state.serve_manager
    instance = manager._clientset.model_instances.get.return_value
    if kind == "unassigned":
        instance.worker_id = 2
    if kind == "published":
        instance.port = 40001
        instance.ports = [40001]
    ports = [39999] if kind == "out_of_range" else [40020]
    async with _client(app) as client:
        response = await client.post(
            "/port-reservations/7",
            json={
                "token": str(uuid4()),
                "ports": ports,
                "generations": {1: str(manager._port_reservations.claim_generation(7))},
            },
        )
    assert response.status_code == {"unassigned": 404, "published": 409}.get(kind, 200)
    if kind == "out_of_range":
        assert not response.json()["accepted"]
    assert not manager._port_reservations.model_claims


@pytest.mark.asyncio
async def test_worker_restart_rejects_claim_from_an_earlier_generation(app):
    manager = app.state.serve_manager
    async with _client(app) as client:
        snapshot = (await client.get("/port-reservations/7")).json()
        assert not snapshot["pending_cleanup"]
        payload = {
            "token": str(uuid4()),
            "ports": [40020],
            "generations": {1: snapshot["generation"]},
        }
        manager._port_reservations = WorkerPortReservations()
        response = await client.post("/port-reservations/7", json=payload)
        assert response.status_code == 200
        assert not response.json()["accepted"]
        fresh = (await client.get("/port-reservations/7")).json()
        payload["generations"] = {1: fresh["generation"]}
        response = await client.post("/port-reservations/7", json=payload)
        assert response.json()["accepted"]


@pytest.mark.asyncio
@pytest.mark.parametrize('restart_count', [None, 0, 6, 7])
@pytest.mark.parametrize('instance_restart_count', [None, 0, 7])
async def test_managed_port_claim_requires_current_instance_generation(
    app, restart_count, instance_restart_count
):
    manager = app.state.serve_manager
    instance = manager._clientset.model_instances.get.return_value
    instance.restart_count = instance_restart_count
    instance.distributed_servers = DistributedServers(workloads=[])
    async with _client(app) as client:
        snapshot = (await client.get('/port-reservations/7')).json()
        payload = {
            'token': str(uuid4()),
            'ports': [40020],
            'generations': {1: snapshot['generation']},
        }
        if restart_count is not None:
            payload['restart_count'] = restart_count
        response = await client.post('/port-reservations/7', json=payload)
    if restart_count == (instance_restart_count or 0):
        assert response.status_code == 200
        assert response.json()['accepted']
        assert manager._port_reservations.model_claims[7][1] == {40020}
    else:
        assert response.status_code == 409
        assert response.json()['detail'] == 'Port claim generation mismatch'
        assert not manager._port_reservations.model_claims


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
@pytest.mark.parametrize("missing", ["not_found", "none"])
async def test_deleted_instance_returns_not_found(app, method, missing):
    from gpustack.api.exceptions import NotFoundException

    manager = app.state.serve_manager
    if missing == "not_found":
        manager._clientset.model_instances.get.side_effect = NotFoundException(
            "Model instance not found"
        )
    else:
        manager._clientset.model_instances.get.return_value = None
    async with _client(app) as client:
        response = await client.request(
            method,
            "/port-reservations/7",
            headers={"X-Claim-Token": str(uuid4())},
            json={"token": str(uuid4()), "ports": [40020]},
        )
    assert response.status_code == 404
    assert not manager._model_instance_by_instance_id
    assert not manager._port_reservations.model_claims


@pytest.mark.asyncio
async def test_socket_scan_does_not_hold_the_allocation_lock(app, monkeypatch):
    registry = app.state.serve_manager._port_reservations

    def probe(port, host):
        acquired = registry.lock.acquire(blocking=False)
        assert acquired, "Socket probes must leave the allocation lock available"
        registry.lock.release()
        return True

    monkeypatch.setattr("gpustack.utils.network.is_port_available", probe)
    async with _client(app) as client:
        response = await client.get("/port-reservations/7")
    assert response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/port-reservations", "/port-reservations/7"])
async def test_availability_includes_terminating_k8s_pod_host_ports(
    app, monkeypatch, path
):
    registry = app.state.serve_manager._port_reservations
    terminating_pod = SimpleNamespace(
        name="deleted-model-abc",
        labels={},
        _k_pod=SimpleNamespace(
            metadata=SimpleNamespace(
                name="deleted-model-abc",
                deletion_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
            status=SimpleNamespace(phase="Pending"),
            spec=SimpleNamespace(
                host_network=True,
                containers=[
                    SimpleNamespace(
                        ports=[SimpleNamespace(host_port=40001, container_port=40001)]
                    )
                ],
                init_containers=[],
            ),
        ),
    )

    def list_unlocked():
        acquired = registry.lock.acquire(blocking=False)
        assert acquired, "Kubernetes workload reads must leave the lock available"
        registry.lock.release()
        return [terminating_pod]

    monkeypatch.setattr(
        "gpustack.worker.port_reservations.KubernetesDeployer.is_supported",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        "gpustack.worker.port_reservations._list_kubernetes_workloads",
        list_unlocked,
    )

    async with _client(app) as client:
        response = await client.get(path)
    assert response.status_code == 200
    body = response.json()
    assert 40001 in body["unavailable_ports"]
    assert body["pending_cleanup"]


@pytest.mark.asyncio
async def test_scheduling_availability_excludes_tracked_instance_own_k8s_pod(
    app, monkeypatch
):
    manager = app.state.serve_manager
    instance = manager._clientset.model_instances.get.return_value
    manager._model_instance_by_instance_id[7] = instance
    own_pod = SimpleNamespace(
        name=instance.name,
        labels={},
        _k_pod=SimpleNamespace(
            metadata=SimpleNamespace(name=instance.name, deletion_timestamp=None),
            status=SimpleNamespace(phase="Running"),
            spec=SimpleNamespace(
                host_network=True,
                containers=[
                    SimpleNamespace(
                        ports=[SimpleNamespace(host_port=40000, container_port=40000)]
                    )
                ],
                init_containers=[],
            ),
        ),
    )
    other_pod = SimpleNamespace(
        name="deleted-model-xyz",
        labels={},
        _k_pod=SimpleNamespace(
            metadata=SimpleNamespace(
                name="deleted-model-xyz",
                deletion_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
            status=SimpleNamespace(phase="Pending"),
            spec=SimpleNamespace(
                host_network=True,
                containers=[
                    SimpleNamespace(
                        ports=[SimpleNamespace(host_port=40001, container_port=40001)]
                    )
                ],
                init_containers=[],
            ),
        ),
    )
    monkeypatch.setattr(
        "gpustack.worker.port_reservations.KubernetesDeployer.is_supported",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        "gpustack.worker.port_reservations._list_kubernetes_workloads",
        lambda: [own_pod, other_pod],
    )

    async with _client(app) as client:
        response = await client.get("/port-reservations?exclude_instance_id=7")
    assert response.status_code == 200
    assert response.json()["unavailable_ports"] == [40001]
    assert response.json()["pending_cleanup"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/port-reservations", "/port-reservations/7"])
async def test_availability_fails_closed_when_k8s_workloads_unreadable(
    app, monkeypatch, path
):
    monkeypatch.setattr(
        "gpustack.worker.port_reservations.KubernetesDeployer.is_supported",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        "gpustack.worker.port_reservations._list_kubernetes_workloads",
        MagicMock(side_effect=RuntimeError("Kubernetes API unavailable")),
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app, raise_app_exceptions=False),
        base_url="http://worker",
        headers={"Authorization": "Bearer worker-token"},
    ) as client:
        response = await client.get(path)
    assert response.status_code == 500


@pytest.mark.asyncio
@pytest.mark.parametrize("kubernetes", [False, True])
async def test_replacement_snapshot_preserves_unrelated_reservations_and_listeners(
    app, monkeypatch, kubernetes
):
    import psutil
    from gpustack.worker import port_reservations

    manager = app.state.serve_manager
    registry = manager._port_reservations
    registry.model_ports[7] = {40000, 40001, 40002, 40003, 40004}
    registry.model_claims[8] = ("retiring-attempt", {40005})
    registry.model_claims[10] = ("unrelated-attempt", {40002})
    registry.cache_ports[7] = (40003,)
    retiring = manager._clientset.model_instances.get.return_value
    manager._model_instance_by_instance_id[7] = retiring
    container_id = "a" * 64
    workload = SimpleNamespace(
        name=retiring.name,
        state="Running",
        labels={"gpustack.ai/model-instance-id": "7"},
        loggable=[SimpleNamespace(token=container_id)],
        _k_pod=SimpleNamespace(
            status=SimpleNamespace(
                phase="Running",
                container_statuses=[
                    SimpleNamespace(container_id=f"containerd://{container_id}")
                ],
            ),
        ),
    )
    monkeypatch.setattr(
        port_reservations, "_is_kubernetes_deployer", lambda: kubernetes
    )
    monkeypatch.setattr(
        port_reservations, "_list_kubernetes_workloads", lambda: [workload]
    )
    monkeypatch.setattr(port_reservations, "list_workloads", lambda: [workload])

    def cgroup(path):
        if path.parent.name == "100":
            return f"0::/system.slice/docker-{container_id}.scope"
        return "0::/system.slice/unrelated.service"

    monkeypatch.setattr(port_reservations.Path, "read_text", cgroup)
    monkeypatch.setattr(
        psutil,
        "net_connections",
        lambda **_: [
            SimpleNamespace(
                laddr=SimpleNamespace(port=port), status=psutil.CONN_LISTEN, pid=pid
            )
            for port, pid in ((40000, 100), (40001, 700), (40004, 100), (40004, None))
        ],
    )
    monkeypatch.setattr(
        "gpustack.utils.network.is_port_available",
        lambda port, host: port not in (40000, 40001, 40004, 40006),
    )

    async with _client(app) as client:
        response = await client.get(
            "/port-reservations", params={"retiring_instance_ids": [7, 8]}
        )
    assert response.status_code == 200, response.text
    assert response.json()["unavailable_ports"] == [40001, 40002, 40003, 40004, 40006]
    assert registry.model_ports[7] == {40000, 40001, 40002, 40003, 40004}
    assert registry.model_claims[8][1] == {40005}
    manager._clientset.model_instances.get.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runtime,runtime_state,owner,listener_pid,released",
    [
        ("docker", "Running", "7", None, True),
        ("docker", "Running", "7", 101, True),
        ("docker", "Running", "7", 700, False),
        ("docker", "Running", "9", None, False),
        ("docker", "Inactive", "7", None, False),
        ("docker", None, "7", None, False),
        ("kubernetes", "Running", "7", None, True),
        ("kubernetes", "Running", "7", 101, True),
        ("kubernetes", "Running", "7", 700, False),
        ("kubernetes", "Running", "9", None, False),
        ("kubernetes", "Pending", "7", None, False),
        ("kubernetes", "Succeeded", "7", 101, False),
        ("kubernetes", "Failed", "7", None, False),
        ("kubernetes", None, "7", 101, False),
    ],
)
async def test_replacement_snapshot_with_isolated_pid_namespace(
    app, monkeypatch, runtime, runtime_state, owner, listener_pid, released
):
    import psutil
    from gpustack.worker import port_reservations

    manager = app.state.serve_manager
    retiring = manager._clientset.model_instances.get.return_value
    retiring.port = 40000
    retiring.ports = [40000, 40001, 40002, 40004]
    manager._model_instance_by_instance_id[7] = retiring
    registry = manager._port_reservations
    registry.model_ports[7] = set(retiring.ports)
    registry.model_claims[9] = ("unrelated-attempt", {40001})
    registry.cache_ports[1] = (40002,)
    container_id = "a" * 64
    workload = SimpleNamespace(
        name=retiring.name,
        state=runtime_state if runtime == "docker" else "Running",
        labels={"gpustack.ai/model-instance-id": owner},
        loggable=[SimpleNamespace(token=container_id)],
        _k_pod=SimpleNamespace(
            status=SimpleNamespace(
                phase=runtime_state,
                container_statuses=[
                    SimpleNamespace(container_id=f"containerd://{container_id}")
                ],
            ),
            spec=SimpleNamespace(
                host_network=True,
                containers=[
                    SimpleNamespace(ports=[SimpleNamespace(container_port=40000)])
                ],
            ),
        ),
    )
    monkeypatch.setattr(
        port_reservations, "_is_kubernetes_deployer", lambda: runtime == "kubernetes"
    )
    monkeypatch.setattr(
        port_reservations, "_list_kubernetes_workloads", lambda: [workload]
    )
    monkeypatch.setattr(
        port_reservations, "list_workloads", lambda: [workload] if runtime_state else []
    )

    def cgroup(path):
        if path.parent.name == "101":
            raise PermissionError(path)
        return "0::/system.slice/unrelated.service"

    monkeypatch.setattr(port_reservations.Path, "read_text", cgroup)
    listeners = {40000: listener_pid, 40001: None, 40002: None, 40003: None, 40004: 700}
    monkeypatch.setattr(
        psutil,
        "net_connections",
        lambda **_: [
            SimpleNamespace(
                laddr=SimpleNamespace(port=port), status=psutil.CONN_LISTEN, pid=pid
            )
            for port, pid in listeners.items()
        ],
    )
    monkeypatch.setattr(
        "gpustack.utils.network.is_port_available",
        lambda port, host: port not in listeners,
    )

    async with _client(app) as client:
        response = await client.get(
            "/port-reservations", params={"retiring_instance_ids": [7]}
        )

    assert response.status_code == 200, response.text
    assert response.json()["unavailable_ports"] == (
        [40001, 40002, 40003, 40004] if released else list(listeners)
    )
