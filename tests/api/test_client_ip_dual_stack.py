from types import SimpleNamespace

import pytest
from starlette.requests import Request

from gpustack.api.auth import _client_ip_from_xff, client_ip_getter
from gpustack.schemas.config import GatewayModeEnum

_GATEWAY_TOKEN = 'derived-gateway-token'


def _make_request(
    *,
    headers=(),
    client_host='10.255.0.1',
    gateway_mode=GatewayModeEnum.embedded,
    trusted_proxy_cidrs=None,
) -> Request:
    cfg = SimpleNamespace(
        gateway_mode=gateway_mode,
        trusted_proxy_cidrs=trusted_proxy_cidrs,
        get_derived_gateway_token=lambda: _GATEWAY_TOKEN,
    )
    scope = {
        'type': 'http',
        'method': 'GET',
        'path': '/v1/models',
        'headers': [
            (k.lower().encode('latin-1'), v.encode('latin-1')) for k, v in headers
        ],
        'query_string': b'',
        'client': (client_host, 54321) if client_host is not None else None,
        'app': SimpleNamespace(state=SimpleNamespace(server_config=cfg)),
    }
    return Request(scope)


@pytest.mark.parametrize(
    'xff,trusted_cidrs,expected',
    [
        (
            '198.51.100.7, ::ffff:10.0.0.5',
            ['10.0.0.0/8'],
            '198.51.100.7',
        ),
        (
            '::ffff:198.51.100.7, [::ffff:10.0.0.5]:41234',
            ['10.0.0.0/8'],
            '198.51.100.7',
        ),
        (
            '198.51.100.7, 10.0.0.5',
            ['::ffff:10.0.0.0/104'],
            '198.51.100.7',
        ),
        (
            '::ffff:203.0.113.9',
            None,
            '203.0.113.9',
        ),
    ],
)
def test_client_ip_from_xff_normalizes_ipv4_mapped_addresses_and_cidrs(
    xff, trusted_cidrs, expected
):
    assert _client_ip_from_xff(xff, trusted_cidrs) == expected


def test_client_ip_getter_normalizes_dual_stack_peer_and_preserves_testclient():
    mapped_peer_req = _make_request(
        client_host='::ffff:192.168.50.169',
        gateway_mode=GatewayModeEnum.disabled,
    )
    assert client_ip_getter(mapped_peer_req) == '192.168.50.169'

    gateway_mapped_xff_req = _make_request(
        headers=[
            ('X-GPUStack-Auth-Token', _GATEWAY_TOKEN),
            ('X-Forwarded-For', '::ffff:198.51.100.42, ::ffff:10.10.0.2'),
        ],
        trusted_proxy_cidrs=['10.0.0.0/8'],
    )
    assert client_ip_getter(gateway_mapped_xff_req) == '198.51.100.42'

    testclient_req = _make_request(
        client_host='testclient',
        gateway_mode=GatewayModeEnum.disabled,
    )
    assert client_ip_getter(testclient_req) == 'testclient'
