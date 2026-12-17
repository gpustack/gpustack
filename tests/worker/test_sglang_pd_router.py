"""Unit tests for native SGLang sgl-router peer rendering and readiness probes."""

import httpx
import pytest

from gpustack.worker.pd_router import PeerAddress
from gpustack.worker.sglang_pd_router import (
    SGLangPeerNotReady,
    render_sglang_worker_urls,
    validate_sglang_peer_readiness,
)


def _peers():
    return {
        "prefill": [PeerAddress("10.0.0.1", 40101, {"bootstrap": 40300})],
        "decode": [PeerAddress("10.0.0.2", 40102)],
    }


def test_render_sglang_worker_urls_formats_ipv4_and_ipv6():
    peers = {
        "prefill": [PeerAddress("2001:db8::1", 40101, {"bootstrap": 40300})],
        "decode": [PeerAddress("10.0.0.2", 40102)],
    }
    assert render_sglang_worker_urls(peers) == [
        "--worker-urls",
        "http://[2001:db8::1]:40101",
        "http://10.0.0.2:40102",
    ]


@pytest.mark.parametrize("missing", ["prefill", "decode"])
def test_render_sglang_worker_urls_requires_both_roles(missing):
    peers = _peers()
    peers[missing] = []
    with pytest.raises(SGLangPeerNotReady, match=missing):
        render_sglang_worker_urls(peers)


def test_validate_sglang_peer_readiness_accepts_healthy_pd_group():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.host == "10.0.0.1" and request.url.path == "/server_info":
            return httpx.Response(
                200,
                json={
                    "disaggregation_mode": "prefill",
                    "disaggregation_bootstrap_port": 40300,
                },
            )
        if request.url.host == "10.0.0.2" and request.url.path == "/server_info":
            return httpx.Response(200, json={"disaggregation_mode": "decode"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        validate_sglang_peer_readiness(_peers(), client=client)


@pytest.mark.parametrize(
    "prefill_info,expected_error",
    [
        (
            {"disaggregation_mode": "decode", "disaggregation_bootstrap_port": 40300},
            "wrong PD role",
        ),
        (
            {"disaggregation_mode": "prefill", "disaggregation_bootstrap_port": 8998},
            "invalid bootstrap port",
        ),
        ({"disaggregation_mode": "prefill"}, "invalid bootstrap port"),
    ],
)
def test_validate_sglang_peer_readiness_rejects_bad_server_info(
    prefill_info, expected_error
):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.host == "10.0.0.1":
            return httpx.Response(200, json=prefill_info)
        return httpx.Response(200, json={"disaggregation_mode": "decode"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(SGLangPeerNotReady, match=expected_error):
            validate_sglang_peer_readiness(_peers(), client=client)


def test_validate_sglang_peer_readiness_rejects_unhealthy_peer():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(SGLangPeerNotReady, match="not ready"):
            validate_sglang_peer_readiness(_peers(), client=client)
