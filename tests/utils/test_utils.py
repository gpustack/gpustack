import pytest

from gpustack.utils.network import format_url_host, host_cidr, normalize_route_path


def test_normalize_route_path():
    assert (
        normalize_route_path("/api/v1") == "/api/v1"
    ), "Failed on already correct path"

    assert normalize_route_path("api/v1") == "/api/v1", "Failed to add leading slash"

    assert normalize_route_path("") == "/", "Failed on empty string input"

    assert normalize_route_path("/") == "/", "Failed on root path"


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("10.0.0.5", "10.0.0.5"),
        ("fd00::10", "[fd00::10]"),
        ("::ffff:10.0.0.5", "[::ffff:10.0.0.5]"),
        ("[fd00::10]", "[fd00::10]"),
        ("worker-1.example.com", "worker-1.example.com"),
    ],
)
def test_format_url_host_brackets_only_ipv6_literals(host, expected):
    assert format_url_host(host) == expected


@pytest.mark.parametrize(
    ("ip", "expected"),
    [
        ("10.0.0.5", "10.0.0.5/32"),
        ("fd00::10", "fd00::10/128"),
        ("worker-1.example.com", "worker-1.example.com/32"),
    ],
)
def test_host_cidr_uses_single_host_prefix_of_address_family(ip, expected):
    assert host_cidr(ip) == expected
