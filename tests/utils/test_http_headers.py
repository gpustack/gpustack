from starlette.datastructures import Headers

from gpustack.utils.http_headers import (
    connection_header_tokens,
    filter_proxy_request_headers,
)


def test_connection_header_tokens_handles_multi_value_headers():
    headers = Headers(
        raw=[
            (b"connection", b"keep-alive, X-Custom-Hop"),
            (b"connection", b"X-Another-Hop"),
        ]
    )
    assert connection_header_tokens(headers) == {
        "keep-alive",
        "x-custom-hop",
        "x-another-hop",
    }


def test_filter_proxy_request_headers_strips_credentials_hop_by_hop_and_internal():
    headers = {
        "Authorization": "Bearer user-token",
        "Proxy-Authorization": "Basic proxy-creds",
        "Cookie": "gpustack_session=jwt-value",
        "X-API-Key": "gpustack_secret_key",
        "X-Hi-Original-Auth": "Bearer orig-token",
        "X-GPUStack-Auth-Token": "gateway-token",
        "X-GPUStack-Auth-Cache": "cache-marker",
        "X-GPUStack-Gateway-Hop": "hop-marker",
        "X-GPUStack-Request-Id": "req-1",
        "Connection": "X-Hop-Secret, upgrade",
        "X-Hop-Secret": "drop-me",
        "Upgrade": "websocket",
        "Transfer-Encoding": "chunked",
        "Accept": "application/json",
        "X-SMG-Routing-Key": "conv-1",
        "X-Data-Parallel-Rank": "2",
    }

    assert filter_proxy_request_headers(headers) == {
        "Accept": "application/json",
        "X-SMG-Routing-Key": "conv-1",
        "X-Data-Parallel-Rank": "2",
    }

    assert filter_proxy_request_headers(
        headers,
        allowed_internal_headers=("x-gpustack-request-id",),
    ) == {
        "X-GPUStack-Request-Id": "req-1",
        "Accept": "application/json",
        "X-SMG-Routing-Key": "conv-1",
        "X-Data-Parallel-Rank": "2",
    }
