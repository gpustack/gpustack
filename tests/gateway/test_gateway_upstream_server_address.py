"""Static upstream addressing for an external gateway reaching GPUStack servers."""

import argparse
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from gpustack.cmd.start import parse_args, setup_start_cmd
from gpustack.config.config import Config
from gpustack.gateway import get_gpustack_higress_registry
from gpustack.schemas.config import GatewayModeEnum
from gpustack.server.replicas.cold_start import entry_registry


@pytest.fixture(autouse=True)
def _mock_higress_check(monkeypatch):
    monkeypatch.setattr(
        "gpustack.config.config.platform.is_supported_higress",
        lambda *args, **kwargs: True,
    )


def _cfg(tmp_path, **kwargs) -> Config:
    defaults = {
        "data_dir": str(tmp_path),
        "token": "test-token",
        "jwt_secret_key": "test-secret",
        "advertise_address": "10.0.0.16",
        "api_port": 28080,
        "gateway_mode": GatewayModeEnum.external,
    }
    defaults.update(kwargs)
    return Config.model_validate(defaults)


def test_external_gateway_uses_upstream_server_address_for_entries(
    tmp_path,
):
    cfg = _cfg(
        tmp_path, gateway_upstream_server_address=" 10.0.0.10:8080 , 10.0.0.11:8080 "
    )
    assert cfg.gateway_upstream_server_address == "10.0.0.10:8080,10.0.0.11:8080"

    gpustack_reg = get_gpustack_higress_registry(cfg)
    assert gpustack_reg.name == "gpustack"
    assert gpustack_reg.type == "static"
    assert gpustack_reg.port == 80
    assert gpustack_reg.domain == "10.0.0.10:8080,10.0.0.11:8080"

    entry_reg = entry_registry(42, cfg)
    assert entry_reg.name == "model-42-0"
    assert entry_reg.type == "static"
    assert entry_reg.port == 80
    assert entry_reg.domain == "10.0.0.10:8080,10.0.0.11:8080"


def test_external_gateway_without_gateway_upstream_server_address_keeps_advertise_address(
    tmp_path,
):
    cfg = _cfg(tmp_path, gateway_upstream_server_address=None)
    assert get_gpustack_higress_registry(cfg).domain == "10.0.0.16:28080"
    assert entry_registry(7, cfg).domain == "10.0.0.16:28080"

    blank_cfg = _cfg(tmp_path, gateway_upstream_server_address="   ")
    assert blank_cfg.gateway_upstream_server_address is None
    assert get_gpustack_higress_registry(blank_cfg).domain == "10.0.0.16:28080"


def test_non_external_gateway_modes_ignore_gateway_upstream_server_address(tmp_path):
    embedded = _cfg(
        tmp_path,
        gateway_mode=GatewayModeEnum.embedded,
        gateway_upstream_server_address="10.0.0.10:8080,10.0.0.11:8080",
    )
    assert get_gpustack_higress_registry(embedded).domain == "127.0.0.1:28080"

    incluster = _cfg(
        tmp_path,
        gateway_mode=GatewayModeEnum.incluster,
        service_discovery_name="gpustack",
        namespace="gpustack-system",
        gateway_upstream_server_address="10.0.0.10:8080",
    )
    reg = get_gpustack_higress_registry(incluster)
    assert reg.type == "dns"
    assert reg.domain == "gpustack.gpustack-system.svc"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("lb.internal:8080", "lb.internal:8080"),
        ("[::1]:8080,10.0.0.2:9090", "[::1]:8080,10.0.0.2:9090"),
    ],
)
def test_gateway_upstream_server_address_accepts_hostnames_and_ipv6(
    tmp_path, raw, expected
):
    cfg = _cfg(tmp_path, gateway_upstream_server_address=raw)
    assert cfg.gateway_upstream_server_address == expected


@pytest.mark.parametrize(
    "server_address, advertise_address, domain, port",
    [
        ("lb.internal:8080", "10.0.0.16", "lb.internal", 8080),
        ("a.internal:8080,b.internal:8080", "10.0.0.16", "a.internal,b.internal", 8080),
        (None, "server.internal", "server.internal", 28080),
        ("lb1.dc-2.k8s.internal:80", "10.0.0.16", "lb1.dc-2.k8s.internal", 80),
        ("xn--bcher-kva.example:80", "10.0.0.16", "xn--bcher-kva.example", 80),
    ],
)
def test_dns_names_become_a_dns_upstream(
    tmp_path, server_address, advertise_address, domain, port
):
    """A static upstream takes nothing but IP addresses, and a DNS one takes the
    port apart from the names."""
    cfg = _cfg(
        tmp_path,
        gateway_upstream_server_address=server_address,
        advertise_address=advertise_address,
    )

    for registry in (get_gpustack_higress_registry(cfg), entry_registry(42, cfg)):
        assert (registry.type, registry.domain, registry.port) == ("dns", domain, port)
    service = get_gpustack_higress_registry(cfg).get_service_name_with_port()
    assert service == f"gpustack.dns:{port}"


@pytest.mark.parametrize(
    "bad",
    [
        "10.0.0.10",
        "10.0.0.10:0",
        "10.0.0.10:70000",
        "http://10.0.0.10:8080",
        "10.0.0.10:8080,",
        "10.0.0.10:8080,10.0.0.11",
        "10.0.0.10:8080/path",
        "user@10.0.0.10:8080",
        "lb.internal:8080,10.0.0.10:8080",
        "a.internal:8080,b.internal:9090",
        "haproxy:8080",
    ],
)
def test_gateway_upstream_server_address_rejects_malformed_entries(tmp_path, bad):
    with pytest.raises(ValidationError):
        _cfg(tmp_path, gateway_upstream_server_address=bad)


@pytest.mark.parametrize("host", ["haproxy", "lb.k8s", "server.dc1", "lb.xn--p1ai"])
def test_a_name_that_the_gateway_ignores_is_refused_with_the_reason(tmp_path, host):
    """Higress logs "invalid domain format" for these and builds no upstream, so
    every request that needs a Server would fail."""
    with pytest.raises(ValidationError, match="last part has only letters"):
        _cfg(tmp_path, gateway_upstream_server_address=f"{host}:8080")


def test_start_cli_parses_gateway_upstream_server_address(monkeypatch, tmp_path):
    monkeypatch.delenv("GPUSTACK_GATEWAY_UPSTREAM_SERVER_ADDRESS", raising=False)
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    setup_start_cmd(subparsers)
    args = parser.parse_args(
        [
            "start",
            "--data-dir",
            str(tmp_path),
            "--gateway-mode",
            "external",
            "--gateway-upstream-server-address",
            "10.0.0.10:28080,10.0.0.11:28080",
        ]
    )
    cfg = parse_args(args)
    assert cfg.gateway_upstream_server_address == "10.0.0.10:28080,10.0.0.11:28080"


def test_the_address_of_a_gate_can_have_several_dns_names(tmp_path, monkeypatch):
    gate = SimpleNamespace(entry_address=lambda: "a.internal:10165,b.internal:10165")
    monkeypatch.setattr("gpustack.server.replicas.cold_start._gate", gate)

    registry = entry_registry(42, _cfg(tmp_path))

    assert (registry.type, registry.port) == ("dns", 10165)
    assert registry.domain == "a.internal,b.internal"
