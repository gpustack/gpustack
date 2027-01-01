"""What the gateway accepts as the address of an upstream."""

import pytest

from gpustack.utils.network import check_gateway_upstream


@pytest.mark.parametrize("port", ["1", "80", "65535"])
def test_a_name_with_a_port_is_accepted(port):
    check_gateway_upstream(f"lb.internal:{port}")


@pytest.mark.parametrize("port", ["", "0", "65536", "http", "-1", "²"])
def test_a_name_without_a_usable_port_is_refused(port):
    with pytest.raises(ValueError):
        check_gateway_upstream(f"lb.internal:{port}")


@pytest.mark.parametrize("host", ["10.0.0.1", "[fd00::1]"])
def test_every_ip_address_needs_a_usable_port(host):
    check_gateway_upstream(f"{host}:1,{host}:65535")
    for port in ("", ":", ":0", ":65536", ":http"):
        with pytest.raises(ValueError):
            check_gateway_upstream(f"{host}:80,{host}{port}")


def test_an_ipv6_address_without_brackets_is_refused():
    with pytest.raises(ValueError, match="brackets"):
        check_gateway_upstream("fd00::1:8080")
