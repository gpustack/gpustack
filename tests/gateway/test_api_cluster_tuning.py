from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from kubernetes_asyncio.client.exceptions import ApiException

from gpustack import envs
from gpustack.config.config import Config, GatewayModeEnum
from gpustack.gateway import (
    ensure_api_cluster_buffer_envoyfilter,
    get_gpustack_higress_registry,
)
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    get_api_cluster_buffer_envoyfilter,
)
from gpustack.gateway.labels_annotations import managed_labels
from gpustack.gateway.utils import (
    api_cluster_buffer_envoyfilter_name,
    api_envoyfilter_name,
    api_upstream_cluster_names,
)


def _cfg(
    tmp_path: Path,
    *,
    gateway_mode: GatewayModeEnum = GatewayModeEnum.embedded,
    gateway_namespace: str = "higress-system",
    namespace: str = "gpustack-system",
    service_discovery_name: str = "gpustack-server-cluster-ip",
    api_port: int = 30080,
    server_url: str | None = None,
) -> Config:
    return Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode=gateway_mode,
        gateway_namespace=gateway_namespace,
        namespace=namespace,
        service_discovery_name=service_discovery_name,
        api_port=api_port,
        server_url=server_url,
        token="test-token" if server_url else None,
        disable_builtin_observability=True,
    )


def _managed_filter_dict(buffer_limit_bytes: int = 262144) -> dict:
    ef = get_api_cluster_buffer_envoyfilter(
        name=api_cluster_buffer_envoyfilter_name(),
        namespace="higress-system",
        cluster_names=["outbound|80||gpustack.static"],
        buffer_limit_bytes=buffer_limit_bytes,
        labels={**managed_labels},
    )
    return ef.model_dump(exclude_none=True)


def _unmanaged_filter_dict() -> dict:
    return {
        "apiVersion": "networking.istio.io/v1alpha3",
        "kind": "EnvoyFilter",
        "metadata": {
            "name": api_cluster_buffer_envoyfilter_name(),
            "namespace": "higress-system",
            "labels": {"owner": "operator"},
        },
        "spec": {"configPatches": []},
    }


@pytest.fixture
def istio_api(monkeypatch):
    api = SimpleNamespace(
        get_envoyfilter=AsyncMock(
            side_effect=ApiException(status=404, reason="Not Found")
        ),
        create_envoyfilter=AsyncMock(),
        edit_envoyfilter=AsyncMock(),
        delete_envoyfilter=AsyncMock(),
    )
    monkeypatch.setattr(
        "gpustack.gateway.NetworkingIstioIoV1Alpha3Api", lambda *a, **kw: api
    )
    return api


class TestApiClusterNamingAndBuilder:
    def test_filter_name_does_not_collide_with_watch_isolation_prefix(self):
        name = api_cluster_buffer_envoyfilter_name()
        assert name == "gpustack-api-cluster-buffer"
        assert not name.startswith(api_envoyfilter_name())

    def test_upstream_clusters_embedded(self, tmp_path):
        cfg = _cfg(tmp_path, gateway_mode=GatewayModeEnum.embedded)
        registry = get_gpustack_higress_registry(cfg)
        assert api_upstream_cluster_names(cfg, registry) == [
            "outbound|80||gpustack.static"
        ]

    def test_upstream_clusters_incluster_includes_dns_and_k8s_service(self, tmp_path):
        cfg = _cfg(
            tmp_path,
            gateway_mode=GatewayModeEnum.incluster,
            namespace="inference",
            service_discovery_name="gpustack-server-cluster-ip",
            api_port=80,
        )
        registry = get_gpustack_higress_registry(cfg)
        assert api_upstream_cluster_names(cfg, registry) == [
            "outbound|80||gpustack.dns",
            "outbound|80||gpustack-server-cluster-ip.inference.svc.cluster.local",
        ]

    def test_builder_emits_cluster_merge_patches(self):
        ef = get_api_cluster_buffer_envoyfilter(
            name="gpustack-api-cluster-buffer",
            namespace="higress-system",
            cluster_names=[
                "outbound|80||gpustack.dns",
                "outbound|80||gpustack-server-cluster-ip.gpustack.svc.cluster.local",
            ],
            buffer_limit_bytes=262144,
            labels={**managed_labels},
        )
        dumped = ef.model_dump(exclude_none=True)
        assert dumped["spec"]["priority"] == 10
        patches = dumped["spec"]["configPatches"]
        assert len(patches) == 2
        assert patches[0] == {
            "applyTo": "CLUSTER",
            "match": {
                "context": "GATEWAY",
                "cluster": {"name": "outbound|80||gpustack.dns"},
            },
            "patch": {
                "operation": "MERGE",
                "value": {"per_connection_buffer_limit_bytes": 262144},
            },
        }
        assert (
            patches[1]["match"]["cluster"]["name"]
            == "outbound|80||gpustack-server-cluster-ip.gpustack.svc.cluster.local"
        )

    @pytest.mark.parametrize(
        ("clusters", "limit"),
        [
            ([], 262144),
            (["outbound|80||gpustack.static"], 0),
            (["outbound|80||gpustack.static"], -1),
        ],
    )
    def test_builder_rejects_invalid_inputs(self, clusters, limit):
        with pytest.raises(ValueError):
            get_api_cluster_buffer_envoyfilter(
                name="gpustack-api-cluster-buffer",
                namespace="higress-system",
                cluster_names=clusters,
                buffer_limit_bytes=limit,
            )


class TestEnsureApiClusterBufferEnvoyFilter:
    @pytest.mark.asyncio
    async def test_creates_when_absent(self, tmp_path, istio_api, monkeypatch):
        monkeypatch.setattr(envs, "GATEWAY_API_CONNECTION_BUFFER_LIMIT_BYTES", 262144)
        await ensure_api_cluster_buffer_envoyfilter(_cfg(tmp_path), MagicMock())
        istio_api.create_envoyfilter.assert_awaited_once()
        body = istio_api.create_envoyfilter.await_args.kwargs["body"]
        assert body.metadata["name"] == "gpustack-api-cluster-buffer"
        assert (
            body.spec.configPatches[0].patch.value["per_connection_buffer_limit_bytes"]
            == 262144
        )

    @pytest.mark.asyncio
    async def test_skips_worker_role(self, tmp_path, istio_api):
        cfg = _cfg(
            tmp_path,
            gateway_mode=GatewayModeEnum.disabled,
            server_url="http://server:80",
        )
        await ensure_api_cluster_buffer_envoyfilter(cfg, MagicMock())
        istio_api.get_envoyfilter.assert_not_awaited()
        istio_api.create_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_noop_when_already_matching(self, tmp_path, istio_api, monkeypatch):
        monkeypatch.setattr(envs, "GATEWAY_API_CONNECTION_BUFFER_LIMIT_BYTES", 262144)
        istio_api.get_envoyfilter = AsyncMock(return_value=_managed_filter_dict(262144))
        await ensure_api_cluster_buffer_envoyfilter(_cfg(tmp_path), MagicMock())
        istio_api.create_envoyfilter.assert_not_awaited()
        istio_api.edit_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_updates_when_buffer_limit_changes(
        self, tmp_path, istio_api, monkeypatch
    ):
        monkeypatch.setattr(envs, "GATEWAY_API_CONNECTION_BUFFER_LIMIT_BYTES", 131072)
        istio_api.get_envoyfilter = AsyncMock(return_value=_managed_filter_dict(262144))
        await ensure_api_cluster_buffer_envoyfilter(_cfg(tmp_path), MagicMock())
        istio_api.edit_envoyfilter.assert_awaited_once()
        body = istio_api.edit_envoyfilter.await_args.kwargs["body"]
        assert (
            body.spec.configPatches[0].patch.value["per_connection_buffer_limit_bytes"]
            == 131072
        )

    @pytest.mark.asyncio
    async def test_leaves_unmanaged_filter_alone(
        self, tmp_path, istio_api, monkeypatch
    ):
        monkeypatch.setattr(envs, "GATEWAY_API_CONNECTION_BUFFER_LIMIT_BYTES", 262144)
        istio_api.get_envoyfilter = AsyncMock(return_value=_unmanaged_filter_dict())
        await ensure_api_cluster_buffer_envoyfilter(_cfg(tmp_path), MagicMock())
        istio_api.create_envoyfilter.assert_not_awaited()
        istio_api.edit_envoyfilter.assert_not_awaited()
        istio_api.delete_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_deletes_managed_filter_when_disabled(
        self, tmp_path, istio_api, monkeypatch
    ):
        monkeypatch.setattr(envs, "GATEWAY_API_CONNECTION_BUFFER_LIMIT_BYTES", 0)
        istio_api.get_envoyfilter = AsyncMock(return_value=_managed_filter_dict(262144))
        await ensure_api_cluster_buffer_envoyfilter(_cfg(tmp_path), MagicMock())
        istio_api.delete_envoyfilter.assert_awaited_once_with(
            namespace="higress-system", name="gpustack-api-cluster-buffer"
        )

    @pytest.mark.asyncio
    async def test_does_not_delete_unmanaged_filter_when_disabled(
        self, tmp_path, istio_api, monkeypatch
    ):
        monkeypatch.setattr(envs, "GATEWAY_API_CONNECTION_BUFFER_LIMIT_BYTES", 0)
        istio_api.get_envoyfilter = AsyncMock(return_value=_unmanaged_filter_dict())
        await ensure_api_cluster_buffer_envoyfilter(_cfg(tmp_path), MagicMock())
        istio_api.delete_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [403, 404])
    async def test_ignores_missing_crd_or_rbac_on_create(
        self, tmp_path, istio_api, monkeypatch, status
    ):
        monkeypatch.setattr(envs, "GATEWAY_API_CONNECTION_BUFFER_LIMIT_BYTES", 262144)
        istio_api.create_envoyfilter = AsyncMock(
            side_effect=ApiException(status=status, reason="Unavailable")
        )
        await ensure_api_cluster_buffer_envoyfilter(_cfg(tmp_path), MagicMock())

    @pytest.mark.asyncio
    async def test_ignores_rbac_403_on_get(self, tmp_path, istio_api, monkeypatch):
        monkeypatch.setattr(envs, "GATEWAY_API_CONNECTION_BUFFER_LIMIT_BYTES", 262144)
        istio_api.get_envoyfilter = AsyncMock(
            side_effect=ApiException(status=403, reason="Forbidden")
        )
        await ensure_api_cluster_buffer_envoyfilter(_cfg(tmp_path), MagicMock())
        istio_api.create_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reraises_unexpected_api_error(
        self, tmp_path, istio_api, monkeypatch
    ):
        monkeypatch.setattr(envs, "GATEWAY_API_CONNECTION_BUFFER_LIMIT_BYTES", 262144)
        istio_api.create_envoyfilter = AsyncMock(
            side_effect=ApiException(status=500, reason="Internal Error")
        )
        with pytest.raises(ApiException):
            await ensure_api_cluster_buffer_envoyfilter(_cfg(tmp_path), MagicMock())
