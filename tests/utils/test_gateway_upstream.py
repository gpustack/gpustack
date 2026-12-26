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
