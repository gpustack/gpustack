"""Verify ensure_model_ingress and ensure_fallback_filter retry and re-raise
non-404 Kubernetes ApiExceptions."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from kubernetes_asyncio.client import ApiException
from tenacity import wait_none

from gpustack.gateway.utils import ensure_fallback_filter, ensure_model_ingress
from gpustack.server.bus import EventType


def _patch_fast_retry(monkeypatch, fn):
    monkeypatch.setattr(fn.retry, "wait", wait_none())


@pytest.mark.asyncio
async def test_ensure_model_ingress_delete_retries_transient_503_and_succeeds(
    monkeypatch,
):
    _patch_fast_retry(monkeypatch, ensure_model_ingress)
    api = MagicMock()
    api.delete_namespaced_ingress = AsyncMock(
        side_effect=[ApiException(status=503, reason="Service Unavailable"), None]
    )

    await ensure_model_ingress(
        ingress_name="ai-route-route-1",
        ingress_class_name="higress",
        route_name="route-1",
        namespace="gpustack",
        destinations=[],
        event_type=EventType.DELETED,
        networking_api=api,
    )
    assert api.delete_namespaced_ingress.await_count == 2


@pytest.mark.asyncio
async def test_ensure_model_ingress_delete_reraises_api_exception_after_exhausting_retries(
    monkeypatch,
):
    _patch_fast_retry(monkeypatch, ensure_model_ingress)
    api = MagicMock()
    api.delete_namespaced_ingress = AsyncMock(
        side_effect=ApiException(status=500, reason="Internal Error")
    )

    with pytest.raises(ApiException) as exc_info:
        await ensure_model_ingress(
            ingress_name="ai-route-route-1",
            ingress_class_name="higress",
            route_name="route-1",
            namespace="gpustack",
            destinations=[],
            event_type=EventType.DELETED,
            networking_api=api,
        )
    assert exc_info.value.status == 500
    assert api.delete_namespaced_ingress.await_count == 5


@pytest.mark.asyncio
async def test_ensure_model_ingress_read_retries_transient_503_and_creates(
    monkeypatch,
):
    _patch_fast_retry(monkeypatch, ensure_model_ingress)
    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(
        side_effect=[
            ApiException(status=503, reason="Service Unavailable"),
            ApiException(status=404, reason="Not Found"),
        ]
    )
    api.create_namespaced_ingress = AsyncMock()
    registry = MagicMock()
    registry.get_service_name_with_port.return_value = "svc.gpustack.svc:80"

    monkeypatch.setattr(
        "gpustack.gateway.utils.mirror_from_anchor_ingress",
        AsyncMock(
            return_value=MagicMock(hostname=None, tls=None, tls_protocol_annotations={})
        ),
    )

    await ensure_model_ingress(
        ingress_name="ai-route-route-2",
        ingress_class_name="higress",
        route_name="route-2",
        namespace="gpustack",
        destinations=[(100, "m", registry)],
        event_type=EventType.CREATED,
        networking_api=api,
    )
    assert api.read_namespaced_ingress.await_count == 2
    api.create_namespaced_ingress.assert_awaited_once()


@pytest.mark.asyncio
async def test_ensure_fallback_filter_reraises_api_exception_instead_of_retry_error(
    monkeypatch,
):
    _patch_fast_retry(monkeypatch, ensure_fallback_filter)
    istio_api = MagicMock()
    istio_api.get_envoyfilter = AsyncMock(
        side_effect=ApiException(status=503, reason="Service Unavailable")
    )

    with pytest.raises(ApiException) as exc_info:
        await ensure_fallback_filter(
            event_type=EventType.DELETED,
            ingress_name="ai-route-route-1",
            namespace="higress-system",
            networking_istio_api=istio_api,
        )
    assert exc_info.value.status == 503
    assert istio_api.get_envoyfilter.await_count == 5
