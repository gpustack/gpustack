import argparse

import pytest

from gpustack.cmd import usage_ingest
from gpustack.cmd.start import set_server_options, setup_start_cmd
from gpustack.cmd.usage_ingest import setup_usage_ingest_cmd
from gpustack.config.config import Config


def _parse(argv, setup=setup_start_cmd, command="start"):
    parser = argparse.ArgumentParser()
    setup(parser.add_subparsers(dest="command"))
    return parser.parse_args([command, *argv])


@pytest.mark.parametrize(
    ("argv", "expected_port", "expected_disabled"),
    [
        ([], 30081, False),
        (["--usage-ingest-port", "31000"], 31000, False),
        (["--disable-usage-ingest"], 30081, True),
    ],
)
def test_usage_ingest_options_reach_config(
    tmp_path, monkeypatch, argv, expected_port, expected_disabled
):
    monkeypatch.delenv("GPUSTACK_USAGE_INGEST_PORT", raising=False)
    monkeypatch.delenv("GPUSTACK_DISABLE_USAGE_INGEST", raising=False)
    config_data = {"data_dir": str(tmp_path / "data")}

    set_server_options(_parse(argv), config_data)

    cfg = Config(**config_data)
    assert cfg.usage_ingest_port == expected_port
    assert cfg.disable_usage_ingest is expected_disabled


def test_serve_usage_parses_the_server_command_line():
    """The s6 service hands the service the container's own arguments, so it
    must accept every ``gpustack start`` option and derive the same config."""
    args = _parse(
        ["--usage-ingest-port", "31000", "--api-port", "30080"],
        setup=setup_usage_ingest_cmd,
        command="serve-usage",
    )

    assert args.func is usage_ingest.run
    assert args.usage_ingest_port == 31000
    assert args.api_port == 30080


def test_usage_ingest_config_skips_the_external_auth_provider(tmp_path, monkeypatch):
    """Config resolves the external-auth provider on construction, and OIDC
    fetches its discovery document to do so; the ingest service must not depend
    on the IdP being reachable to start, nor need the provider at all."""
    from gpustack.cmd.start import parse_args

    monkeypatch.setenv("GPUSTACK_OIDC_ISSUER", "https://idp.example.com")
    monkeypatch.setenv("GPUSTACK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GPUSTACK_GATEWAY_MODE", "disabled")

    cfg = parse_args(_parse([]), for_ingest=True)

    assert cfg.oidc_issuer is None
    assert cfg.external_auth_type is None


def test_usage_ingest_config_ignores_the_servers_tls_files(tmp_path, monkeypatch):
    """The ingest pod inherits the server's ConfigMap but not its volume
    mounts, so a TLS file path that is valid for the server would fail
    Config's existence check there. The service speaks plain HTTP and must
    not carry the setting at all."""
    from gpustack.cmd.start import parse_args

    missing = str(tmp_path / "mounts" / "ca.crt")
    monkeypatch.setenv("GPUSTACK_SSL_CA_CERTFILE", missing)
    monkeypatch.setenv("GPUSTACK_SSL_CERTFILE", missing)
    monkeypatch.setenv("GPUSTACK_SSL_KEYFILE", missing)
    monkeypatch.setenv("GPUSTACK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GPUSTACK_GATEWAY_MODE", "disabled")

    cfg = parse_args(_parse([]), for_ingest=True)

    assert (cfg.ssl_ca_certfile, cfg.ssl_certfile, cfg.ssl_keyfile) == (
        None,
        None,
        None,
    )


def test_trace_ingest_uses_the_servers_port_and_skips_interactive_auth(
    tmp_path, monkeypatch
):
    from gpustack.cmd import trace_ingest
    from gpustack.cmd.start import parse_args

    monkeypatch.setenv("GPUSTACK_GATEWAY_MODE", "disabled")
    monkeypatch.setenv("GPUSTACK_OIDC_ISSUER", "https://idp.invalid")
    args = _parse(
        ["--trace-ingest-port", "31082", "--data-dir", str(tmp_path)],
        setup=trace_ingest.setup_trace_ingest_cmd,
        command="serve-traces",
    )
    assert args.func is trace_ingest.run
    cfg = parse_args(args, for_ingest=True)
    assert cfg.trace_ingest_port == 31082
    assert cfg.oidc_issuer is None
