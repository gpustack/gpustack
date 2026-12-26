import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from kubernetes_asyncio import client, watch
from kubernetes_asyncio.client.exceptions import ApiException

from gpustack.schemas.config import GatewayModeEnum
from gpustack.server import gateway_pod_monitor
from gpustack.server.gateway_pod_monitor import GatewayPodMonitor


def _pod(restarts=1, uid="pod-1", reason="OOMKilled", name="higress-gateway"):
    return client.V1Pod(
        metadata=client.V1ObjectMeta(namespace="edge", name="gateway-0", uid=uid),
        status=client.V1PodStatus(
            container_statuses=[
                client.V1ContainerStatus(
                    name=name,
                    image="gateway",
                    image_id="gateway",
                    ready=True,
                    restart_count=restarts,
                    last_state=client.V1ContainerState(
                        terminated=client.V1ContainerStateTerminated(
                            reason=reason, exit_code=137
                        )
                    ),
                )
            ]
        ),
    )


def test_warn_once_per_gateway_restart_and_pod_uid(config, caplog):
    monitor = GatewayPodMonitor(config)
    monitor._observe(_pod())
    monitor._observe(_pod())
    monitor._observe(_pod(restarts=2))
    monitor._observe(_pod(uid="pod-2"))

    assert len(caplog.records) == 3
    assert all(record.levelno == logging.WARNING for record in caplog.records)
    assert "OOMKilled" in caplog.messages[0]
    assert "namespace=edge pod=gateway-0 uid=pod-1" in caplog.messages[0]
    assert (
        "container=higress-gateway restart_count=1 exit_code=137" in caplog.messages[0]
    )
    assert "restart_count=2" in caplog.messages[1]
    assert "uid=pod-2" in caplog.messages[2]


@pytest.mark.parametrize("container_id", ["containerd://first", None])
def test_termination_moving_to_last_state_is_reported_once(
    config, caplog, container_id
):
    monitor = GatewayPodMonitor(config)
    pod = _pod(restarts=0)
    container = pod.status.container_statuses[0]
    container.state, container.last_state = container.last_state, None
    container.state.terminated.container_id = container_id
    monitor._observe(pod)
    container.last_state, container.state = container.state, None
    monitor._observe(pod)  # Backoff before the restart count advances.
    container.restart_count = 1
    monitor._observe(pod)
    assert len(caplog.records) == 1


def test_ignore_sigkill_sidecar_and_pending_pod(config, caplog):
    monitor = GatewayPodMonitor(config)
    monitor._observe(_pod(reason="Error"))
    monitor._observe(_pod(reason=None))
    monitor._observe(_pod(name="sidecar"))
    monitor._observe(client.V1Pod(metadata=client.V1ObjectMeta(uid="pending")))
    assert not caplog.records


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [GatewayModeEnum.incluster, GatewayModeEnum.external])
async def test_watch_resumes_from_list_without_repeating_warnings(
    mode, monkeypatch, caplog
):
    config = SimpleNamespace(gateway_mode=mode, gateway_namespace="edge")
    monkeypatch.setattr(
        gateway_pod_monitor, "get_async_k8s_config", lambda cfg: client.Configuration()
    )
    pods = client.V1PodList(
        items=[_pod()], metadata=client.V1ListMeta(resource_version="42")
    )
    list_pods = AsyncMock(side_effect=[pods, pods, asyncio.CancelledError()])
    monkeypatch.setattr(client.CoreV1Api, "list_namespaced_pod", list_pods)

    async def events(self, func, **kwargs):
        assert caplog.records  # The initial list already reported the first OOM.
        assert kwargs["namespace"] == "edge"
        assert kwargs["label_selector"] == "app=higress-gateway"
        assert kwargs["resource_version"] == "42"
        yield {"type": "MODIFIED", "object": _pod()}
        yield {"type": "MODIFIED", "object": _pod(restarts=2)}
        raise ApiException(status=410)

    monkeypatch.setattr(watch.Watch, "stream", events)
    with pytest.raises(asyncio.CancelledError):
        await GatewayPodMonitor(config).start()
    assert list_pods.await_args.kwargs["namespace"] == "edge"
    assert list_pods.await_args.kwargs["label_selector"] == "app=higress-gateway"
    assert len(caplog.records) == 2
    assert "restart_count=1" in caplog.messages[0]
    assert "restart_count=2" in caplog.messages[1]


@pytest.mark.asyncio
async def test_incomplete_pod_identity_preserves_deduplication(
    config, caplog, monkeypatch
):
    monitor = GatewayPodMonitor(config)
    monitor._observe(_pod())
    pods = client.V1PodList(
        items=[client.V1Pod(), _pod(uid=None), _pod(uid="pod-2")],
        metadata=client.V1ListMeta(resource_version="42"),
    )
    api = SimpleNamespace(list_namespaced_pod=AsyncMock(return_value=pods))

    async def events(self, func, **kwargs):
        yield {"type": "MODIFIED", "object": _pod()}

    monkeypatch.setattr(watch.Watch, "stream", events)
    await monitor._list_and_watch(api)
    assert len(caplog.records) == 2
    assert "uid=pod-2" in caplog.messages[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [None, client.V1ListMeta()])
async def test_missing_list_version_preserves_oom_across_retries(
    config, metadata, monkeypatch, caplog
):
    monitor = GatewayPodMonitor(config)
    pods = client.V1PodList(items=[_pod()], metadata=metadata)
    api = SimpleNamespace(list_namespaced_pod=AsyncMock(return_value=pods))
    monkeypatch.setattr(watch.Watch, "stream", Mock(side_effect=AssertionError))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="resourceVersion"):
            await monitor._list_and_watch(api)
    assert len(caplog.records) == 1
    assert "OOMKilled" in caplog.messages[0]


@pytest.mark.asyncio
async def test_forbidden_pod_access_disables_only_the_monitor(monkeypatch, caplog):
    config = SimpleNamespace(
        gateway_mode=GatewayModeEnum.incluster, gateway_namespace="edge"
    )
    monkeypatch.setattr(
        gateway_pod_monitor, "get_async_k8s_config", lambda cfg: client.Configuration()
    )
    list_pods = AsyncMock(side_effect=ApiException(status=403))
    monkeypatch.setattr(client.CoreV1Api, "list_namespaced_pod", list_pods)
    await GatewayPodMonitor(config).start()
    assert len(caplog.records) == 1
    assert "list and watch pods in namespace edge" in caplog.messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [GatewayModeEnum.embedded, GatewayModeEnum.disabled])
async def test_skip_non_kubernetes_gateway(mode, monkeypatch):
    get_config = Mock()
    monkeypatch.setattr(gateway_pod_monitor, "get_async_k8s_config", get_config)
    await GatewayPodMonitor(SimpleNamespace(gateway_mode=mode)).start()
    get_config.assert_not_called()
