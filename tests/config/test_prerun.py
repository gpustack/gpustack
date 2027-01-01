import argparse
from functools import partial
from pathlib import Path
import json
import logging
import re
from unittest.mock import Mock

import pytest
import yaml

from gpustack import envs
from gpustack.cmd import prerun
from gpustack.cmd.prerun import check_ports_availability, prepare_s6_overlay
from gpustack.config.config import Config
from gpustack.gateway import embedded_config
from gpustack.observability import alloy, tempo
from gpustack.utils.s6_services import S6Service

HIGRESS_CONFIGMAP_PATH = Path("configmaps/higress-config.yaml")
HIGRESS_FILTER_PATH = Path("envoyfilters/gpustack-otel-tracing.yaml")
# An empty list would make every private address internal to Envoy.
NO_INTERNAL_ADDRESSES = {
    "cidr_ranges": [{"address_prefix": "192.0.2.1", "prefix_len": 32}]
}
TEMPO_PORT_FIELDS = (
    "builtin_tempo_otlp_port",
    "builtin_tempo_otlp_http_port",
    "builtin_tempo_http_port",
    "builtin_tempo_grpc_port",
)


def test_prepare_s6_overlay_enables_dependency_only_services(tmp_path):
    s6_base_path = tmp_path / "s6-rc.d"
    user_contents = s6_base_path / "user" / "contents.d"
    user_contents.mkdir(parents=True)

    stale_migration = user_contents / "gpustack-migration"
    stale_migration.write_text("")

    # prepare_s6_overlay should cleanup the base dir and generate base on the input services
    prepare_s6_overlay(["postgres"], ["gpustack-migration"], s6_base_path)

    assert (user_contents / "postgres").exists()
    assert (user_contents / "gpustack-migration").exists()


def test_prepare_s6_overlay_cleans_dependency_only_services(tmp_path):
    s6_base_path = tmp_path / "s6-rc.d"
    user_contents = s6_base_path / "user" / "contents.d"
    user_contents.mkdir(parents=True)
    (user_contents / "gpustack-migration").write_text("")

    prepare_s6_overlay(["postgres"], [], s6_base_path)

    assert (user_contents / "postgres").exists()
    assert not (user_contents / "gpustack-migration").exists()


def test_disabled_plugin_service_marker_is_removed_on_the_next_start(tmp_path):
    base = tmp_path / "s6-rc.d"
    state = tmp_path / "data" / "s6-plugin-services"
    contents = base / "user" / "contents.d"
    contents.mkdir(parents=True)
    (contents / "manual-service").touch()
    assert not state.exists()
    prepare_s6_overlay([], [], base, plugin_state_path=state)
    assert not state.exists()

    prepare_s6_overlay(
        ["plugin-a", "plugin-b"],
        [],
        base,
        plugin_names=["plugin-a", "plugin-b"],
        plugin_state_path=state,
    )
    assert (contents / "plugin-a").is_file()
    assert (contents / "plugin-b").is_file()

    prepare_s6_overlay(
        ["plugin-b"],
        [],
        base,
        plugin_names=["plugin-b"],
        plugin_state_path=state,
    )
    assert not (contents / "plugin-a").exists()
    assert (contents / "plugin-b").is_file()
    assert (contents / "manual-service").is_file()


@pytest.mark.parametrize(
    "service_name, enabled",
    [
        ("gateway", []),
        ("gateway", ["gateway"]),
        ("pipeline-apiserver", []),
        ("gpustack-migration", []),
        ("gpustack", []),
    ],
)
def test_plugins_cannot_claim_core_s6_service_names(
    tmp_path, monkeypatch, service_name, enabled
):
    class ContainerPlugin(prerun.Plugin):
        @classmethod
        def prepare_container_services(cls, cfg, s6_base_path, enabled_services):
            return [S6Service(service_name)]

    monkeypatch.setattr(
        prerun, "iter_plugin_classes", lambda: [("example", ContainerPlugin)]
    )
    with pytest.raises(
        ValueError,
        match=f"Plugin 'example' returned reserved s6 service '{service_name}'",
    ):
        prerun.prepare_plugin_services(Mock(spec=Config), tmp_path, enabled)


def test_builtin_tempo_config_and_service(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(run_dir))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="disabled",
        disable_builtin_observability=True,
        builtin_tempo_otlp_port=13417,
        builtin_tempo_http_port=13200,
    )
    s6_base = tmp_path / "s6-rc.d"
    service = s6_base / "user" / "contents.d" / "tempo"
    active = tempo.prepare_builtin_tempo(cfg)
    services = prerun.determine_enabled_services(cfg, tempo_active=active)
    prepare_s6_overlay(services, [], s6_base)

    config = yaml.safe_load((run_dir / "tempo" / "config.yaml").read_text())
    assert service.exists()
    assert "tempo" not in prerun.determine_dependency_services(cfg)
    assert "grafana" not in services
    tls = Path(cfg.get_trace_tls_dir())
    receiver_tls = {
        "cert_file": str(tls / "server.crt"),
        "key_file": str(tls / "server.key"),
        "client_ca_file": str(tls / "ca.crt"),
    }
    assert config["server"] == {
        "http_listen_address": "127.0.0.1",
        "http_listen_port": 13200,
        "http_tls_config": {
            **receiver_tls,
            "client_auth_type": "RequireAndVerifyClientCert",
        },
        "grpc_listen_address": "127.0.0.1",
        "grpc_listen_port": 9095,
        "grpc_tls_config": {
            **receiver_tls,
            "client_auth_type": "RequireAndVerifyClientCert",
        },
    }
    receiver = config["distributor"]["receivers"]["otlp"]["protocols"]
    assert receiver == {
        "grpc": {"endpoint": "127.0.0.1:13417", "tls": receiver_tls},
        "http": {"endpoint": "127.0.0.1:4318", "tls": receiver_tls},
    }
    assert config["storage"]["trace"] == {
        "backend": "local",
        "blocklist_poll": "1m",
        "wal": {"path": str(tmp_path / "data" / "tempo" / "wal")},
        "local": {"path": str(tmp_path / "data" / "tempo" / "blocks")},
    }
    assert config["compactor"]["compaction"] == {"block_retention": "168h"}
    assert config["ingester"]["flush_all_on_shutdown"] is True
    assert {
        port
        for port, service_name in prerun.ports_for_services(cfg).items()
        if service_name == "tempo"
    } == {13417, 4318, 13200, 9095}
    with pytest.raises(Exception, match="Port conflict: 9095"):
        prerun.ports_for_services(cfg.model_copy(update={"port": 9095}))

    assert cfg.effective_trace_otlp_endpoint == "127.0.0.1:13417"

    remote = cfg.model_copy(update={"builtin_tempo_otlp_listen_address": "10.0.0.5"})
    assert tempo.prepare_builtin_tempo(remote)
    remote_config = yaml.safe_load((run_dir / "tempo" / "config.yaml").read_text())
    assert remote_config["distributor"]["receivers"]["otlp"]["protocols"] == {
        "grpc": {"endpoint": "10.0.0.5:13417", "tls": receiver_tls},
        "http": {"endpoint": "127.0.0.1:4318", "tls": receiver_tls},
    }

    external = cfg.model_copy(update={"trace_otlp_endpoint": "collector:4317"})
    active = tempo.prepare_builtin_tempo(external)
    services = prerun.determine_enabled_services(external, tempo_active=active)
    prepare_s6_overlay(services, [], s6_base)
    assert not service.exists()
    assert "tempo" not in prerun.ports_for_services(external).values()


@pytest.mark.parametrize(
    "value,expected",
    [
        ("", "168h"),
        ("+1h30.5m", "+1h30.5m"),
        ("1.5h", "1.5h"),
        ("7days", "168h"),
        ("1h unknown", "168h"),
        ("0s", "168h"),
        ("-1h", "168h"),
        ("9223372036854775807ns", "9223372036854775807ns"),
        ("9223372036854775808ns", "168h"),
    ],
)
def test_builtin_tempo_retention(tmp_path, monkeypatch, caplog, value, expected):
    run_dir = tmp_path / "run"
    env_name = "GPUSTACK_BUILTIN_TEMPO_RETENTION"
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(run_dir))
    monkeypatch.setattr(
        envs, "BUILTIN_TEMPO_RETENTION", value or envs.BUILTIN_TEMPO_RETENTION_DEFAULT
    )
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config(data_dir=str(tmp_path / "data"), gateway_mode="disabled")

    assert tempo.prepare_builtin_tempo(cfg)

    config = yaml.safe_load((run_dir / "tempo" / "config.yaml").read_text())
    assert config["compactor"]["compaction"]["block_retention"] == expected
    assert (env_name in caplog.text) is bool(value and value != expected)


def test_disable_tracing_environment_skips_tempo_service_and_ports(
    tmp_path, monkeypatch
):
    run_dir = tmp_path / "run"
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(run_dir))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setenv("GPUSTACK_DISABLE_TRACING", "true")
    cfg = Config(data_dir=str(tmp_path / "data"), gateway_mode="disabled")

    assert not tempo.prepare_builtin_tempo(cfg)
    assert not (run_dir / "tempo").exists()
    assert "tempo" not in prerun.ports_for_services(cfg).values()
    assert cfg.effective_trace_otlp_endpoint is None

    probed = []

    def port_available(port):
        probed.append(port)
        return True

    monkeypatch.setattr(prerun, "is_port_available", port_available)
    check_ports_availability(cfg, *prerun.determine_enabled_services(cfg))
    assert cfg.port in probed
    assert set(probed).isdisjoint(getattr(cfg, field) for field in TEMPO_PORT_FIELDS)


def test_tempo_config_write_failure_aborts_prerun(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        database_url="postgresql://user:pass@database.example/db",
        gateway_mode="disabled",
        disable_builtin_observability=True,
    )
    s6_base = tmp_path / "s6-rc.d"
    prepare_s6_overlay(["tempo"], [], s6_base)
    monkeypatch.setattr(prerun, "parse_args", lambda args: cfg)
    monkeypatch.setattr(prerun, "is_port_available", lambda port: True)

    def fail_to_write(path, content):
        raise PermissionError("Tempo config is not writable")

    monkeypatch.setattr(tempo, "write_text_atomically", fail_to_write)

    with pytest.raises(SystemExit) as error:
        prerun.run(argparse.Namespace(s6_base_path=str(s6_base)))

    assert error.value.code == 1
    assert "Tempo config is not writable" in caplog.text


@pytest.fixture
def mock_prerun_setup(monkeypatch):
    def configure(cfg):
        prepare_logs = Mock(return_value=False)
        prepare_tempo = Mock(return_value=False)
        monkeypatch.setattr(prerun, "parse_args", Mock(return_value=cfg))
        monkeypatch.setattr(prerun, "setup_logging", Mock())
        monkeypatch.setattr(prerun, "prepare_log_collection", prepare_logs)
        monkeypatch.setattr(prerun, "prepare_builtin_tempo", prepare_tempo)
        monkeypatch.setattr(prerun, "determine_enabled_services", Mock(return_value=[]))
        monkeypatch.setattr(
            prerun, "migrate_hardcode_postgres_data_and_password", Mock()
        )
        monkeypatch.setattr(
            prerun, "determine_dependency_services", Mock(return_value=[])
        )
        monkeypatch.setattr(prerun, "prepare_s6_overlay", Mock())
        monkeypatch.setattr(prerun, "check_ports_availability", Mock())
        monkeypatch.setattr(prerun, "reserve_ports_against_ephemeral", Mock())
        return prepare_logs, prepare_tempo

    return configure


@pytest.mark.parametrize(
    "patterns", ['"secret"', '["secret"', '["secret", ""]', '["secret", 1]']
)
def test_prerun_rejects_invalid_docker_log_redaction_patterns(
    tmp_path, monkeypatch, caplog, mock_prerun_setup, patterns
):
    monkeypatch.setattr(envs, "LOG_REDACT_PATTERNS", patterns)
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        database_url="postgresql://user:pass@database.example/db",
        gateway_mode="disabled",
        disable_builtin_observability=True,
        log_otlp_endpoint="http://collector/v1/logs",
    )
    prepare_logs, prepare_tempo = mock_prerun_setup(cfg)

    with pytest.raises(SystemExit) as error:
        prerun.run(argparse.Namespace(s6_base_path=str(tmp_path / "s6-rc.d")))

    assert error.value.code == 1
    assert (
        "Failed to pre-check the configuration: GPUSTACK_LOG_REDACT_PATTERNS"
        in caplog.text
    )
    assert "secret" not in caplog.text
    prepare_logs.assert_not_called()
    prepare_tempo.assert_not_called()


@pytest.mark.parametrize(
    ("endpoint", "pod_release"),
    [(None, None), ("http://collector/v1/logs", "inference")],
)
def test_prerun_skips_redaction_check_without_docker_owned_export(
    tmp_path, monkeypatch, mock_prerun_setup, endpoint, pod_release
):
    monkeypatch.setattr(envs, "LOG_REDACT_PATTERNS", '"secret"')
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        database_url="postgresql://user:pass@database.example/db",
        gateway_mode="disabled",
        disable_builtin_observability=True,
        log_otlp_endpoint=endpoint,
        log_pod_release=pod_release,
    )
    prepare_logs, prepare_tempo = mock_prerun_setup(cfg)

    prerun.run(argparse.Namespace(s6_base_path=str(tmp_path / "s6-rc.d")))

    prepare_logs.assert_called_once_with(cfg)
    prepare_tempo.assert_called_once_with(cfg)


def test_incluster_receiver_waits_for_resolved_api_port(
    tmp_path, monkeypatch, mock_prerun_setup
):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "kubernetes")
    monkeypatch.delenv("GPUSTACK_GATEWAY_CONFIG", raising=False)
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="incluster",
        api_port=31472,
        database_url="postgresql://user:pass@database.example/db",
        disable_builtin_observability=True,
        trace_otlp_endpoint="collector:4317",
        trace_ingest_url="https://collector:4318/v1/traces",
    )
    mock_prerun_setup(cfg)
    prerun.run(argparse.Namespace(s6_base_path=str(tmp_path / "s6-rc.d")))
    assert (tmp_path / "gateway/.env").read_text() == "GPUSTACK_API_PORT=31472\n"


def test_helm_servers_use_the_service_without_a_container_tempo(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(run_dir))
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "kubernetes")
    endpoint = "gpustack-tempo.inference.svc.cluster.local:4317"
    query_url = "https://gpustack-tempo.inference.svc.cluster.local:3200"
    cfg = Config(
        data_dir=str(tmp_path / "server-data"),
        gateway_mode="disabled",
        trace_otlp_endpoint=endpoint,
        trace_query_url=query_url,
    )

    active = tempo.prepare_builtin_tempo(cfg)
    services = prerun.determine_enabled_services(cfg, tempo_active=active)

    assert not active
    assert "tempo" not in services
    assert "tempo" not in prerun.ports_for_services(cfg).values()
    assert not (run_dir / "tempo" / "config.yaml").exists()
    assert cfg.effective_trace_otlp_endpoint == endpoint
    assert cfg.get_trace_query_url() == query_url


@pytest.mark.parametrize("port_field", TEMPO_PORT_FIELDS)
def test_check_ports_availability_warns_on_busy_tempo_port(
    tmp_path, monkeypatch, caplog, port_field
):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config(data_dir=str(tmp_path / "data"), gateway_mode="disabled")
    services = prerun.determine_enabled_services(cfg, tempo_active=True)
    busy_port = getattr(cfg, port_field)
    monkeypatch.setattr(prerun, "is_port_available", lambda port: port != busy_port)
    monkeypatch.setattr(prerun, "is_port_reusable", lambda port: False)

    check_ports_availability(cfg, *services)

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        f"Port {busy_port}" in message
        and "'tempo'" in message
        and f"GPUSTACK_{port_field.upper()}" in message
        and "GPUSTACK_DISABLE_TRACING" in message
        for message in warnings
    )


@pytest.mark.parametrize("service", ["gpustack", "tempo"])
def test_check_ports_availability_accepts_a_timewait_only_port(
    monkeypatch, caplog, service
):
    """A recreated container leaves TIME_WAIT sockets on the fixed service
    ports; the check must not fail a port the services can rebind."""
    monkeypatch.setattr(prerun, "ports_for_services", lambda cfg: {50000: service})
    monkeypatch.setattr(prerun, "is_port_available", lambda port, host=None: False)
    monkeypatch.setattr(prerun, "is_port_reusable", lambda port: True)

    with caplog.at_level(logging.INFO, logger=prerun.__name__):
        check_ports_availability(None, service)

    assert "residual TCP state" in caplog.text
    assert [record.levelno for record in caplog.records] == [logging.INFO]


def test_busy_trace_receiver_port_fails_preflight_with_configuration_hint(
    monkeypatch, caplog
):
    monkeypatch.setattr(
        prerun, "ports_for_services", lambda cfg: {30082: "trace-ingest"}
    )
    monkeypatch.setattr(prerun, "is_port_available", lambda port: False)
    monkeypatch.setattr(prerun, "is_port_reusable", lambda port: False)

    with pytest.raises(Exception, match="not available"):
        check_ports_availability(None, "trace-ingest")

    assert "30082" in caplog.text
    assert "GPUSTACK_TRACE_INGEST_PORT" in caplog.text
    assert "GPUSTACK_DISABLE_TRACING=true" in caplog.text


def test_check_ports_availability_fails_a_port_held_by_a_live_listener(
    monkeypatch, caplog
):
    monkeypatch.setattr(prerun, "ports_for_services", lambda cfg: {50000: "gpustack"})
    monkeypatch.setattr(prerun, "is_port_available", lambda port, host=None: False)
    monkeypatch.setattr(prerun, "is_port_reusable", lambda port: False)

    with pytest.raises(Exception, match="not available"):
        check_ports_availability(None)

    assert "Port 50000 required for service 'gpustack' is not available." in caplog.text
    assert [record.levelno for record in caplog.records] == [logging.ERROR]


@pytest.fixture
def collector_path(tmp_path, monkeypatch):
    run = tmp_path / "run"
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(run))
    template = (
        Path(__file__).parents[2] / "pack/rootfs/etc/gpustack/logging/docker.alloy.tmpl"
    )
    monkeypatch.setattr(alloy, "ALLOY_LOG_TEMPLATE", template)
    return run / "logging" / "config.alloy"


@pytest.mark.parametrize("traces,logs", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("both", [False, True])
def test_managed_alloy_prerun(
    tmp_path, monkeypatch, collector_path, caplog, traces, logs, both
):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(alloy, "_DOCKER_MOUNTINFO", tmp_path / "missing")
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        database_url="postgresql://database/test",
        gateway_mode="disabled",
        disable_builtin_observability=True,
        enable_worker=both,
        managed_trace_export=traces,
        managed_log_export=logs,
        builtin_tempo_otlp_http_port=13418,
    )
    monkeypatch.setattr(prerun, "parse_args", lambda args: cfg)
    monkeypatch.setattr(prerun, "setup_logging", Mock())
    monkeypatch.setattr(prerun, "reserve_ports_against_ephemeral", Mock())
    available = Mock(return_value=True)
    monkeypatch.setattr(prerun, "is_port_available", available)
    s6 = tmp_path / "s6-rc.d"
    prerun.run(argparse.Namespace(s6_base_path=str(s6)))
    services = s6 / "user/contents.d"
    assert (services / "alloy").exists() and (services / "tempo").exists()
    assert cfg.server_role() == (
        Config.ServerRole.BOTH if both else Config.ServerRole.SERVER
    )
    probed = {call.args[0] for call in available.call_args_list}
    assert 19318 in probed and 13418 in probed
    assert probed.intersection({14317, 14318}) == ({14317, 14318} if traces else set())
    token_path = collector_path.with_name("managed-token")
    token = token_path.read_text()
    assert token.isascii() and len(token) >= 32 and token == token.strip()
    assert token_path.stat().st_mode & 0o777 == 0o600
    assert collector_path.stat().st_mode & 0o777 == 0o600
    rendered = collector_path.read_text()
    assert token not in rendered + caplog.text + cfg.model_dump_json()
    assert str(token_path) in rendered
    assert "convert.nonsensitive" not in rendered
    assert "token = local.file.managed_token.content" in rendered
    assert "is_secret = true" in rendered
    assert rendered.count("otelcol.auth.bearer.managed.handler") == int(traces) + int(
        logs
    )
    assert ("headers = {}" in rendered) is logs
    assert ('endpoint = "127.0.0.1:14317"' in rendered) is traces
    assert ('endpoint = "127.0.0.1:14318"' in rendered) is traces
    assert ("http://127.0.0.1:19318/v1/traces" in rendered) is traces
    assert ("http://127.0.0.1:19318/v1/logs" in rendered) is logs
    assert ('gpustack.logs "export"' in rendered) is logs
    assert ("managed = true" in rendered) is logs
    assert ("gpustack.logs.export.engine" in rendered) is logs
    if traces:
        assert cfg.effective_trace_otlp_endpoint == "127.0.0.1:14317"
        assert cfg.get_trace_ingest_url() == "https://127.0.0.1:14318/v1/traces"
        assert cfg.get_trace_query_url() == "https://127.0.0.1:3200"
        assert "https://127.0.0.1:13418" in rendered
        assert "otelcol.exporter.otlphttp.tempo.input" in rendered
        assert "otelcol.exporter.otlphttp.managed.input" in rendered
        assert "compression = \"none\"" in rendered
        assert rendered.count("enabled = false") == 2
        assert rendered.count("client_ca_file") == 2
        for name in ("server.crt", "server.key", "client.crt", "client.key", "ca.crt"):
            cert_path = Path(cfg.get_trace_tls_dir()) / name
            assert cert_path.is_file() and str(cert_path) in rendered


@pytest.mark.parametrize("managed_trace", [True, False])
def test_docker_mixed_direct_and_managed_signals(
    tmp_path, monkeypatch, collector_path, managed_trace
):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(alloy, "_DOCKER_MOUNTINFO", tmp_path / "missing")
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="disabled",
        managed_trace_export=managed_trace,
        managed_log_export=not managed_trace,
        log_otlp_endpoint="https://logs.example/v1/logs" if managed_trace else None,
        log_otlp_authorization="Bearer direct" if managed_trace else None,
        trace_otlp_endpoint=None if managed_trace else "trace.example:4317",
    )
    assert tempo.prepare_builtin_tempo(cfg) is managed_trace
    assert alloy.prepare_log_collection(cfg)
    rendered = collector_path.read_text()
    assert ("Bearer direct" in rendered) is managed_trace
    assert ("https://logs.example/v1/logs" in rendered) is managed_trace
    assert ("managed = true" in rendered) is not managed_trace
    assert ("127.0.0.1:19318/v1/logs" in rendered) is not managed_trace
    assert ("127.0.0.1:19318/v1/traces" in rendered) is managed_trace
    if not managed_trace:
        assert cfg.effective_trace_otlp_endpoint == "trace.example:4317"


def test_managed_token_rotates_and_is_removed_on_opt_out(
    tmp_path, monkeypatch, collector_path
):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(alloy, "_DOCKER_MOUNTINFO", tmp_path / "missing")
    cfg = Config(data_dir=str(tmp_path / "data"), managed_log_export=True)
    token = collector_path.with_name("managed-token")
    assert alloy.prepare_log_collection(cfg)
    first = token.read_text()
    assert alloy.prepare_log_collection(cfg)
    assert token.read_text() != first
    assert not alloy.prepare_log_collection(
        cfg.model_copy(update={"managed_log_export": False})
    )
    assert not token.exists() and not collector_path.exists()


@pytest.mark.parametrize("worker", [True, False])
def test_managed_exports_skip_worker_trace_and_chart(
    tmp_path, monkeypatch, collector_path, worker
):
    if worker:
        monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    else:
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "kubernetes")
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        server_url="http://server" if worker else None,
        token="test" if worker else None,
        gateway_mode="disabled",
        managed_log_export=not worker,
        managed_trace_export=True,
    )
    token = collector_path.with_name("managed-token")
    if not worker:
        token.parent.mkdir(parents=True)
        token.write_text("mounted")
    assert not alloy.prepare_log_collection(cfg)
    assert not collector_path.exists()
    assert (not token.exists()) if worker else token.read_text() == "mounted"
    assert not {19318, 14317, 14318}.intersection(prerun.ports_for_services(cfg))


def test_standalone_docker_worker_uses_only_local_log_credentials(
    tmp_path, monkeypatch, collector_path
):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(alloy, "_DOCKER_MOUNTINFO", tmp_path / "missing")
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        server_url="https://trusted.test",
        token="registration-secret",
        managed_log_export=True,
        managed_trace_export=True,
        gateway_mode="disabled",
    )
    assert alloy.prepare_log_collection(cfg)
    rendered = collector_path.read_text()
    token = collector_path.with_name("managed-token")
    assert token.stat().st_mode & 0o777 == 0o600
    assert token.read_text() not in rendered and cfg.token not in rendered
    assert (
        "trusted.test" not in rendered
        and "otelcol.auth.bearer.managed.handler" in rendered
    )
    assert "gpustack.logs.export.engine" in rendered
    assert "gpustack.logs.export.higress" not in rendered
    assert "/v1/traces" not in rendered and "127.0.0.1:19318/v1/logs" in rendered
    assert {19318, 14317, 14318}.intersection(prerun.ports_for_services(cfg)) == {19318}
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "kubernetes")
    assert not alloy.prepare_log_collection(cfg)
    assert not {19318, 14317, 14318}.intersection(prerun.ports_for_services(cfg))


def test_managed_application_logs_need_socket_but_keep_file_sources(
    tmp_path, monkeypatch, collector_path, caplog
):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        f"17 16 8:1 /docker/containers/{'a' * 64}/hosts /etc/hosts rw - ext4 /dev/root rw\n"
    )
    monkeypatch.setattr(alloy, "_DOCKER_MOUNTINFO", mountinfo)
    monkeypatch.setattr(
        alloy.runtime_envs, "GPUSTACK_RUNTIME_DOCKER_HOST", f"unix://{tmp_path}/missing"
    )
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="embedded",
        managed_log_export=True,
    )
    assert alloy.prepare_log_collection(cfg)
    rendered = collector_path.read_text()
    assert "Docker socket unavailable" in caplog.text
    assert "loki.source.docker" not in rendered
    assert "gpustack.logs.export.higress" in rendered
    assert "gpustack.logs.export.engine" in rendered


@pytest.mark.parametrize("port", [14317, 14318, 19318])
def test_managed_ports_reject_conflicts(tmp_path, monkeypatch, collector_path, port):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="disabled",
        managed_trace_export=True,
    )
    with pytest.raises(Exception, match=f"Port conflict: {port}"):
        prerun.ports_for_services(cfg.model_copy(update={"port": port}))
    monkeypatch.setattr(prerun, "is_port_available", lambda p: p != port)
    monkeypatch.setattr(prerun, "is_port_reusable", lambda p: False)
    with pytest.raises(Exception, match="required ports"):
        check_ports_availability(cfg, "alloy", "tempo")


def test_managed_config_refuses_symlink_escape(tmp_path, monkeypatch, collector_path):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    collector_path.parent.parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    collector_path.parent.symlink_to(outside)
    cfg = Config(data_dir=str(tmp_path / "data"), managed_log_export=True)
    with pytest.raises(ValueError, match="managed Docker telemetry"):
        alloy.prepare_log_collection(cfg)
    assert not list(outside.iterdir())


def test_managed_trace_requires_tempo_credentials(
    tmp_path, monkeypatch, collector_path
):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config(data_dir=str(tmp_path / "data"), managed_trace_export=True)
    with pytest.raises(ValueError, match="managed Docker telemetry"):
        alloy.prepare_log_collection(cfg)
    assert (
        not collector_path.exists()
        and not collector_path.with_name("managed-token").exists()
    )


@pytest.mark.parametrize("worker", [False, True])
def test_log_collector_is_independent_of_builtin_observability(
    tmp_path, monkeypatch, collector_path, worker
):
    container_id = "a" * 64
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        f"17 16 8:1 /var/lib/docker/containers/{container_id}/hosts /etc/hosts "
        "rw,relatime - ext4 /dev/root rw\n"
        f"18 16 8:1 /var/lib/docker/containers/{container_id}/hostname /etc/hostname "
        "rw,relatime - ext4 /dev/root rw\n"
    )
    monkeypatch.setattr(alloy, "_DOCKER_MOUNTINFO", mountinfo)
    monkeypatch.setenv("HOSTNAME", "custom-hostname")
    monkeypatch.setattr(
        alloy.runtime_envs,
        "GPUSTACK_RUNTIME_DOCKER_HOST",
        "http+unix:///run/docker-alt.sock",
    )
    monkeypatch.setenv(
        "GPUSTACK_LOG_OTLP_ENDPOINT", "https://collector.example/v1/logs"
    )
    monkeypatch.setenv("GPUSTACK_LOG_OTLP_AUTHORIZATION", "Bearer literal$token")
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        log_dir=str(tmp_path / "logs"),
        disable_builtin_observability=True,
        gateway_mode="disabled",
        server_url="http://server" if worker else None,
        token="test" if worker else None,
    )

    assert alloy.prepare_log_collection(cfg)
    assert "alloy" in prerun.determine_enabled_services(cfg, logs_active=True)
    assert "prometheus" not in prerun.determine_enabled_services(cfg, logs_active=True)
    assert collector_path.stat().st_mode & 0o777 == 0o600
    rendered = collector_path.read_text()
    assert 'loki.source.docker "application"' in rendered
    assert 'host = "unix:///run/docker-alt.sock"' in rendered
    assert (
        f'targets = [{{"__meta_docker_container_id" = "{container_id}"}}]' in rendered
    )
    assert "otelcol.receiver.loki.application.receiver" in rendered
    assert "gpustack.logs.export.application" in rendered
    assert ".jsonl" not in rendered
    assert collector_path.with_name("storage-path").read_text() == str(
        tmp_path / "data/log-collector/alloy"
    )
    assert 'otelcol.receiver.filelog "higress"' not in rendered
    for name in (
        "container.log",
        "container.workload-*.log",
        "component.sglang_smg.log",
    ):
        assert (
            str(tmp_path / f"logs/engine-export/archives/*/{name}.[0-9]*") in rendered
        )
    archive = "/engine-export/archives/1.2.3.4.0.engine.567/"
    pattern = re.compile(
        re.search(r"regex = `(/engine-export/archives/[^`]+)`", rendered)[1]
    )
    prefix, role = re.search(
        r'type = "add",\s+if = `attributes\["log.file.name"\] startsWith "([^"]+)"`,'
        r'\s+field = "attributes.role",\s+value = "([^"]+)"',
        rendered,
    ).groups()
    for name in ("component.sglang_smg.log", "component.sglang_smg.log.1"):
        assert pattern.fullmatch(archive + name)
        assert name.startswith(prefix) and role == "router"
    assert not "container.log".startswith(prefix)
    assert not pattern.fullmatch(archive + "component.other.log")
    assert 'endpoint = "https://collector.example/v1/logs"' in rendered
    assert 'headers = {"Authorization" = "Bearer literal$token"}' in rendered


def test_missing_docker_identity_keeps_file_sources(
    tmp_path, monkeypatch, collector_path, caplog
):
    monkeypatch.setattr(alloy, "_DOCKER_MOUNTINFO", tmp_path / "missing-mountinfo")
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        log_dir=str(tmp_path / "logs"),
        gateway_mode="embedded",
        log_otlp_endpoint="http://collector/v1/logs",
    )
    assert alloy.prepare_log_collection(cfg)
    rendered = collector_path.read_text()
    assert (
        "Unable to identify this Docker container for application logs" in caplog.text
    )
    assert 'loki.source.docker "application"' not in rendered
    assert 'otelcol.receiver.filelog "higress"' in rendered
    assert 'otelcol.receiver.filelog "engine"' in rendered
    assert str(tmp_path / "logs/higress/access.log") in rendered
    assert str(tmp_path / "logs/higress/access.log.[1-5]") in rendered


@pytest.fixture
def embedded_gateway(tmp_path, monkeypatch):
    templates = (
        Path(__file__).parents[2] / "pack/rootfs/etc/gpustack/data/defaultConfig"
    )
    monkeypatch.setattr(embedded_config, "HIGRESS_DEFAULT_CONFIG", templates)
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config(data_dir=str(tmp_path / "data"), gateway_mode="embedded")
    prepare = partial(
        embedded_config.prepare_gateway_config, config_path=tmp_path / "gateway.env"
    )
    return cfg, Path(cfg.higress_base_dir()) / "apiserver", templates, prepare


@pytest.mark.parametrize(
    ("endpoint", "host", "discovery"),
    [
        ("collector.example:4317", "collector.example", "STRICT_DNS"),
        ("192.0.2.1:4317", "192.0.2.1", "STATIC"),
        ("[2001:db8::1]:4317", "2001:db8::1", "STATIC"),
    ],
)
def test_embedded_otel_filter_address_and_request_id(
    embedded_gateway, endpoint, host, discovery
):
    cfg, apiserver, _, prepare = embedded_gateway
    prepare(cfg.model_copy(update={"trace_otlp_endpoint": endpoint}))
    config = yaml.safe_load((apiserver / HIGRESS_FILTER_PATH).read_text())
    cluster_patch, hcm_patch, router_patch, routes_patch = config["spec"][
        "configPatches"
    ]
    cluster = cluster_patch["patch"]["value"]
    address = cluster["load_assignment"]["endpoints"][0]["lb_endpoints"][0]
    assert address["endpoint"]["address"]["socket_address"] == {
        "address": host,
        "port_value": 4317,
    }
    assert cluster["type"] == discovery
    (protocol,) = cluster["typed_extension_protocol_options"].values()
    assert protocol["explicit_http_config"] == {"http2_protocol_options": {}}
    hcm = hcm_patch["patch"]["value"]["typed_config"]
    tracing = hcm["tracing"]
    assert tracing["provider"]["typed_config"]["grpc_service"]["envoy_grpc"] == {
        "cluster_name": cluster["name"]
    }
    assert tracing["custom_tags"] == [
        {"tag": "gpustack.request_id", "request_header": {"name": "x-request-id"}}
    ]
    assert tracing["random_sampling"] == {"value": 100}
    assert tracing["max_path_tag_length"] == 0
    mapper = hcm["local_reply_config"]["mappers"][0]
    assert mapper["headers_to_add"] == [
        {
            "header": {"key": "x-gpustack-request-id", "value": "%REQ(X-REQUEST-ID)%"},
            "append_action": "ADD_IF_ABSENT",
        }
    ]
    assert (
        routes_patch["patch"]["value"]["response_headers_to_add"]
        == mapper["headers_to_add"]
    )
    assert router_patch["patch"]["value"]["typed_config"]["start_child_span"] is True


@pytest.mark.parametrize("log_endpoint", [None, "http://collector:4318"])
def test_disabled_tracing_writes_edge_request_id_filter_without_configmap(
    embedded_gateway, log_endpoint
):
    cfg, apiserver, _, prepare = embedded_gateway
    prepare(
        cfg.model_copy(
            update={"disable_tracing": True, "log_otlp_endpoint": log_endpoint}
        )
    )
    assert not (apiserver / HIGRESS_CONFIGMAP_PATH).exists()
    config = yaml.safe_load((apiserver / HIGRESS_FILTER_PATH).read_text())
    manager_patch, route_patch = config["spec"]["configPatches"]
    manager = manager_patch["patch"]["value"]["typed_config"]
    assert manager["internal_address_config"] == NO_INTERNAL_ADDRESSES
    assert "tracing" not in manager
    assert "internal_only_headers" not in route_patch["patch"]["value"]


def test_embedded_logs_only_keeps_request_id_after_disabling_tracing(embedded_gateway):
    cfg, apiserver, _, prepare = embedded_gateway
    logs = cfg.model_copy(update={"log_otlp_endpoint": "http://collector:4318/v1/logs"})
    prepare(logs.model_copy(update={"trace_otlp_endpoint": "collector:4317"}))

    prepare(logs.model_copy(update={"disable_tracing": True}))
    config = yaml.safe_load((apiserver / HIGRESS_FILTER_PATH).read_text())
    manager_patch, route_patch = config["spec"]["configPatches"]
    manager = manager_patch["patch"]["value"]["typed_config"]
    assert "tracing" not in manager
    expected = [
        {
            "header": {"key": "x-gpustack-request-id", "value": "%REQ(X-REQUEST-ID)%"},
            "append_action": "ADD_IF_ABSENT",
        }
    ]
    assert manager["local_reply_config"]["mappers"][0]["headers_to_add"] == expected
    assert route_patch["patch"]["value"]["response_headers_to_add"] == expected
    configmap = yaml.safe_load((apiserver / HIGRESS_CONFIGMAP_PATH).read_text())
    mesh = yaml.safe_load(configmap["data"]["mesh"])
    assert mesh["accessLogEncoding"] == "JSON"
    assert "traceparent" not in json.loads(mesh["accessLogFormat"])

    prepare(cfg.model_copy(update={"disable_tracing": True}))
    configmap = yaml.safe_load((apiserver / HIGRESS_CONFIGMAP_PATH).read_text())
    assert yaml.safe_load(configmap["data"]["mesh"])["accessLogEncoding"] == "TEXT"


def test_disabling_tracing_rewrites_filter_without_tracing_even_without_configmap(
    embedded_gateway,
):
    cfg, apiserver, _, prepare = embedded_gateway
    filter_path = apiserver / HIGRESS_FILTER_PATH
    filter_path.parent.mkdir(parents=True)
    filter_path.write_text("stale generated resource")

    prepare(cfg.model_copy(update={"disable_tracing": True}))

    assert filter_path.exists()
    config = yaml.safe_load(filter_path.read_text())
    manager_patch, _ = config["spec"]["configPatches"]
    manager = manager_patch["patch"]["value"]["typed_config"]
    assert manager["internal_address_config"] == NO_INTERNAL_ADDRESSES
    assert "tracing" not in manager
    assert not (apiserver / HIGRESS_CONFIGMAP_PATH).exists()


def test_embedded_tracing_preserves_operator_access_log_format(embedded_gateway):
    cfg, apiserver, templates, prepare = embedded_gateway
    configmap_path = apiserver / HIGRESS_CONFIGMAP_PATH
    configmap_path.parent.mkdir(parents=True)
    configmap = yaml.safe_load((templates / HIGRESS_CONFIGMAP_PATH).read_text())
    mesh = yaml.safe_load(configmap["data"]["mesh"])
    mesh["accessLogFormat"] = "%START_TIME% %REQ(X-REQUEST-ID)%"
    configmap["data"]["mesh"] = yaml.safe_dump(mesh)
    current_config = yaml.safe_dump(configmap)
    configmap_path.write_text(current_config)

    prepare(cfg.model_copy(update={"trace_otlp_endpoint": "collector.example:4317"}))
    assert (apiserver / HIGRESS_FILTER_PATH).exists()
    assert configmap_path.read_text() == current_config

    prepare(cfg.model_copy(update={"disable_tracing": True}))
    config = yaml.safe_load((apiserver / HIGRESS_FILTER_PATH).read_text())
    assert [p["applyTo"] for p in config["spec"]["configPatches"]] == [
        "NETWORK_FILTER",
        "ROUTE_CONFIGURATION",
    ]
    assert configmap_path.read_text() == current_config


@pytest.mark.parametrize(
    ("encoding", "access_log_format", "valid"),
    [
        ("JSON", '{"path":"%REQ(:PATH)%","request_id":"%REQ(X-REQUEST-ID)%"}', True),
        ("TEXT", '{"path":"%REQ(:PATH)%","request_id":"%REQ(X-REQUEST-ID)%"}', True),
        ("JSON", '{"path":"%REQ(:PATH)%"}', False),
        ("TEXT", "", False),
    ],
)
def test_embedded_log_collection_reports_incompatible_format(
    embedded_gateway, caplog, encoding, access_log_format, valid
):
    cfg, apiserver, templates, prepare = embedded_gateway
    configmap_path = apiserver / HIGRESS_CONFIGMAP_PATH
    configmap_path.parent.mkdir(parents=True)
    configmap = yaml.safe_load((templates / HIGRESS_CONFIGMAP_PATH).read_text())
    mesh = yaml.safe_load(configmap["data"]["mesh"])
    mesh["accessLogEncoding"] = encoding
    mesh["accessLogFormat"] = access_log_format
    configmap["data"]["mesh"] = yaml.safe_dump(mesh)
    contents = yaml.safe_dump(configmap)
    configmap_path.write_text(contents)

    prepare(cfg.model_copy(update={"log_otlp_endpoint": "http://collector/v1/logs"}))

    assert configmap_path.read_text() == contents
    assert (
        "Could not verify the Higress access-log template" in caplog.text
    ) is not valid


def test_embedded_gateway_reconfigures_tracing_without_replacing_existing_settings(
    embedded_gateway,
):
    cfg, root, templates, prepare = embedded_gateway
    cm_path = root / HIGRESS_CONFIGMAP_PATH
    cm_path.parent.mkdir(parents=True)
    original = yaml.safe_load((templates / HIGRESS_CONFIGMAP_PATH).read_text())
    mesh = yaml.safe_load(original["data"]["mesh"])
    mesh["dnsRefreshRate"] = "30s"
    original["data"]["mesh"] = yaml.safe_dump(mesh)
    cm_path.write_text(yaml.safe_dump(original))

    prepare(cfg.model_copy(update={"trace_otlp_endpoint": "collector.internal:4317"}))
    envoy_path = root / HIGRESS_FILTER_PATH
    assert envoy_path.exists()
    updated = yaml.safe_load(cm_path.read_text())
    updated_mesh = yaml.safe_load(updated["data"]["mesh"])
    assert updated_mesh["dnsRefreshRate"] == "30s"
    assert updated["data"]["higress"] == original["data"]["higress"]
    assert updated_mesh["accessLogEncoding"] == "JSON"
    assert "%REQ(TRACEPARENT):55%" in updated_mesh["accessLogFormat"]

    prepare(cfg.model_copy(update={"disable_tracing": True}))
    disabled_filter = yaml.safe_load(envoy_path.read_text())
    assert [p["applyTo"] for p in disabled_filter["spec"]["configPatches"]] == [
        "NETWORK_FILTER",
        "ROUTE_CONFIGURATION",
    ]
    restored = yaml.safe_load(cm_path.read_text())
    assert yaml.safe_load(restored["data"]["mesh"]) == mesh


@pytest.mark.parametrize(
    ("endpoint", "expected_host"),
    [(None, "127.0.0.1"), ("collector.example:4317", "collector.example")],
)
def test_embedded_gateway_exports_directly_with_trace_queries(
    embedded_gateway, endpoint, expected_host
):
    cfg, root, _, prepare = embedded_gateway
    cfg = cfg.model_copy(
        update={
            "advertise_address": "192.0.2.10",
            "trace_otlp_endpoint": endpoint,
            "trace_query_url": "https://tempo.example" if endpoint else None,
        }
    )

    prepare(cfg)

    config = yaml.safe_load((root / HIGRESS_FILTER_PATH).read_text())
    cluster = config["spec"]["configPatches"][0]["patch"]["value"]
    endpoints = cluster["load_assignment"]["endpoints"][0]["lb_endpoints"]
    assert endpoints[0]["endpoint"]["address"]["socket_address"] == {
        "address": expected_host,
        "port_value": 4317,
    }


def test_disabled_collector_removes_stale_config_and_service(tmp_path, collector_path):
    collector_path.parent.mkdir(parents=True)
    collector_path.write_text("stale")
    cfg = Config(data_dir=str(tmp_path / "data"), log_otlp_endpoint=None)

    assert not alloy.prepare_log_collection(cfg)
    assert not collector_path.exists()
    assert "alloy" not in prerun.determine_enabled_services(cfg)

    s6_base_path = tmp_path / "s6-rc.d"
    prepare_s6_overlay(["alloy"], [], s6_base_path)
    service = s6_base_path / "user/contents.d/alloy"
    assert service.exists()
    prepare_s6_overlay([], [], s6_base_path)
    assert not service.exists()


@pytest.mark.parametrize(
    ("endpoint", "authorization"),
    [
        ("http://collector:4318", None),
        ("http://user:private@collector/v1/logs", None),
        ("http://collector/v1/logs", "Bearer private"),
        ("https://collector/v1/logs", "Bearer private\nX-Other: invalid"),
        ("grpc://collector/v1/logs", None),
    ],
)
def test_invalid_otlp_settings_skip_collector_without_logging_secrets(
    tmp_path, collector_path, caplog, endpoint, authorization
):
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        log_otlp_endpoint=endpoint,
        log_otlp_authorization=authorization,
    )

    assert not alloy.prepare_log_collection(cfg)
    assert not collector_path.exists()
    assert "private" not in caplog.text


@pytest.mark.parametrize(
    "patterns, message",
    [
        ('["valid", ""]', "GPUSTACK_LOG_REDACT_PATTERNS[1]"),
        ('["valid", 1]', "GPUSTACK_LOG_REDACT_PATTERNS[1]"),
        ('"secret"', "must be a JSON array"),
        ('["secret"', "must be a JSON array"),
    ],
)
def test_docker_rejects_invalid_redaction_configuration(
    tmp_path, collector_path, caplog, monkeypatch, patterns, message
):
    monkeypatch.setattr(envs, "LOG_REDACT_PATTERNS", patterns)
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        log_otlp_endpoint="http://collector/v1/logs",
    )

    assert not alloy.prepare_log_collection(cfg)
    assert not collector_path.exists()
    assert message in caplog.text
    assert "secret" not in caplog.text


def test_helm_logging_does_not_start_a_container_collector(tmp_path, collector_path):
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        log_otlp_endpoint="http://collector/v1/logs",
        log_pod_release="inference",
    )

    assert not alloy.prepare_log_collection(cfg)
    assert not collector_path.exists()


def test_vllm_pd_logs_keep_native_engine_and_coordinator_ids():
    pipeline = (
        Path(__file__).parents[2] / "charts/gpustack-chart/files/alloy/common.alloy"
    ).read_text()
    (coordinator_pattern,) = re.findall(
        r"value = `(\(\?P<pd_coordinator_id>[^`]+)`", pipeline
    )
    patterns = [
        re.compile(json.loads(literal.replace("%s", coordinator_pattern)))
        for literal in re.findall(
            r'ExtractPatterns\(log\.body, ("(?:[^"\\]|\\.)*")\)', pipeline
        )
    ]
    coordinator = (
        "___prefill_addr_127.0.0.1:8000___decode_addr_[::1]:9000_"
        "78651a8e19a445a3a3ce157e1578f1d7"
    )
    for engine_id in (
        f"chatcmpl-{coordinator}-b7a64399",
        f"0_chatcmpl-{coordinator}_0-92309ad8",
    ):
        line = f"(APIServer pid=12) INFO 11-16 08:01:00 Added request {engine_id}."
        assert any(
            (match := pattern.fullmatch(line))
            and match.groupdict()
            == {
                "engine_request_id": engine_id,
                "pd_coordinator_id": coordinator,
            }
            for pattern in patterns
        )

    for router in (
        (
            "2026-11-16 08:01:00 DEBUG vllm_router_rs::routers::http::vllm_pd_router: "
            f"src/routers/http/vllm_pd_router.rs:1323: Generated vLLM request ID: {coordinator}"
        ),
        (
            "\x1b[2m2026-11-16T08:01:00.123456Z\x1b[0m \x1b[34mDEBUG\x1b[0m "
            "vllm_router_rs::routers::http::vllm_pd_router: "
            f"src/routers/http/vllm_pd_router.rs:1323: Generated vLLM request ID: {coordinator}"
        ),
    ):
        assert any(
            (match := pattern.fullmatch(router))
            and match.groupdict() == {"pd_coordinator_id": coordinator}
            for pattern in patterns
        )


def test_alloy_engine_format_accepts_pd_router_runtime_logs():
    root = Path(__file__).parents[2]
    k8s_config = (
        root / "charts/gpustack-chart/files/alloy/kubernetes.alloy"
    ).read_text()
    docker_config = (
        root / "pack/rootfs/etc/gpustack/logging/docker.alloy.tmpl"
    ).read_text()
    common_config = (
        root / "charts/gpustack-chart/files/alloy/common.alloy"
    ).read_text()

    k8s_pattern = re.search(r"firstline = `([^`]+)`", k8s_config).group(1)
    docker_pattern = re.search(r"line_start_pattern = `([^`]+)`", docker_config).group(
        1
    )
    assert k8s_pattern == docker_pattern

    filter_literal = re.search(
        r'otelcol\.processor\.filter "engine_format"[\s\S]*?'
        r'not IsMatch\(log\.body, ("(?:[^"\\]|\\.)*")\)',
        common_config,
    ).group(1)
    filter_pattern = json.loads(filter_literal)
    assert filter_pattern == k8s_pattern

    multiline_re = re.compile(k8s_pattern)
    filter_re = re.compile(filter_pattern)

    accepted = [
        "[2026-12-14 07:12:09 TP0] Prefill batch",
        "[2026-12-14T08:06:18Z INFO sgl_router] started",
        "(APIServer pid=12) INFO 11-16 08:01:00 Added request chatcmpl-123.",
        "DEBUG: vllm-router starting with config",
        '{"timestamp":"2026-12-14T08:00:00Z","target":"smg::router","message":"ok"}',
        (
            "\x1b[2m2026-12-14 07:12:09\x1b[0m \x1b[32m INFO\x1b[0m "
            "vllm_router_rs::server: registered worker"
        ),
        (
            "\x1b[2m2026-12-14 07:12:09\x1b[0m \x1b[31mERROR\x1b[0m "
            "vllm_router_rs::routers::http::vllm_pd_router: "
            "src/routers/http/vllm_pd_router.rs:3075: transfer failed"
        ),
        (
            "2026-11-16 08:01:00 DEBUG vllm_router_rs::routers::http::vllm_pd_router: "
            "src/routers/http/vllm_pd_router.rs:1323: Generated vLLM request ID: abc"
        ),
        (
            "\x1b[2m2026-12-14T08:06:18.484329Z\x1b[0m \x1b[32m INFO\x1b[0m "
            "\x1b[2msgl_router::server::routes::chat\x1b[0m: forwarding"
        ),
        (
            "\x1b[2m2026-12-14T08:06:18.484329Z\x1b[0m \x1b[31mERROR\x1b[0m "
            "\x1b[2msgl_router::server::routes::chat\x1b[0m: backend 503"
        ),
        "2026-12-14T08:06:18.484329+08:00  WARN sgl_router::worker: unhealthy",
        "2026-12-14 07:12:09,123 ERROR worker: failed\n  stack frame line 2",
    ]
    rejected = [
        "Loading safetensors checkpoint shards: 100% Completed | 2/2 [00:01<00:00]",
        '  File "/usr/local/lib/python3.12/site-packages/vllm/server.py", line 42',
        "Traceback (most recent call last):",
        "plain stdout banner without prefix",
        "2026-12-14 07:12:09 plain text without a log level",
        "2026-12-14 07:12:09INFO missing whitespace separator",
        "    at src/routers/http/vllm_pd_router.rs:3075",
    ]

    for line in accepted:
        assert multiline_re.search(line), f"multiline pattern rejected: {line!r}"
        assert filter_re.search(line), f"engine_format filter rejected: {line!r}"

    for line in rejected:
        assert not multiline_re.search(line), f"multiline pattern accepted: {line!r}"
        assert not filter_re.search(line), f"engine_format filter accepted: {line!r}"

    payload_drop_literal = re.search(
        r'otelcol\.processor\.filter "engine_format"[\s\S]*?'
        r'log\.attributes\["role"\] == "router" and '
        r'IsMatch\(log\.body, ("(?:[^"\\]|\\.)*")\)',
        common_config,
    )
    assert payload_drop_literal is not None
    payload_drop_re = re.compile(json.loads(payload_drop_literal.group(1)))

    dropped_router_payloads = [
        (
            '2026-12-14 07:12:09 DEBUG vllm_router_rs::routers::http::vllm_pd_router: '
            'Prefill request payload: {"prompt":"secret user prompt"}'
        ),
        (
            "\x1b[2m2026-12-14T08:06:18.484329Z\x1b[0m \x1b[34mDEBUG\x1b[0m "
            'vllm_router_rs::routers::http::vllm_pd_router: '
            'Decode request payload: {"messages":[{"role":"user","content":"secret"}]}'
        ),
    ]
    for line in dropped_router_payloads:
        assert filter_re.search(
            line
        ), f"engine_format should recognize record: {line!r}"
        assert payload_drop_re.search(line), f"router payload filter missed: {line!r}"

    for line in accepted:
        assert not payload_drop_re.search(
            line
        ), f"router payload filter dropped normal log: {line!r}"


@pytest.mark.parametrize("method", ["POST", "PUT"])
def test_native_sgl_router_access_log_correlates_the_platform_request(method):
    pipeline = (
        Path(__file__).parents[2] / "charts/gpustack-chart/files/alloy/common.alloy"
    ).read_text()
    ansi, access = re.findall(
        r'(?:replace_pattern|ExtractPatterns)\(log\.cache\["sgl_router_access"\], '
        r'("(?:[^"\\]|\\.)*")',
        pipeline,
    )
    request_id = "43f63040-94b0-4fac-b0a5-049316636475"
    line = (
        "2026-12-14T08:06:18.484329Z  INFO sgl_router::server::app: "
        f"http_request pod_id=router-1 request_id={request_id} method={method} "
        'path=/v1/rerank status=200 engine_rid="0123456789abcdef"'
    )
    pattern = re.compile(json.loads(access))
    colored = line.replace("request_id=", "\x1b[3mrequest_id\x1b[0m\x1b[2m=\x1b[0m")
    for record in (line, colored):
        match = pattern.search(re.sub(json.loads(ansi), "", record))
        assert match and match.group("request_id") == request_id
    assert not pattern.search(line.replace(request_id, "-"))
    assert not pattern.search(line.replace("http_request", "other_event"))
    assert not pattern.search(line.replace(f"method={method}", "method=GET"))

    json_method, json_id = re.findall(
        r'IsMatch\(log\.cache\["sgl_router_json"\]\["fields"\]\["(?:method|request_id)"\], "([^"]+)"\)',
        pipeline,
    )
    assert re.fullmatch(json_method, method)
    assert not re.fullmatch(json_method, "GET")
    assert re.fullmatch(json_id, request_id)
    assert re.fullmatch(json_id, request_id.replace("-", ""))
    assert not re.fullmatch(json_id, "-")


@pytest.mark.parametrize("bootstrap_room", [0, 6_721_395_813_317_762_539, None])
def test_sglang_pd_attempt_id_preserves_bootstrap_room(bootstrap_room):
    pipeline = (
        Path(__file__).parents[2] / "charts/gpustack-chart/files/alloy/common.alloy"
    ).read_text()
    pattern, replacement = re.search(
        r'replace_pattern\(log\.cache\["engine_json"\], '
        r'("(?:[^"\\]|\\.)*"), ("(?:[^"\\]|\\.)*")\)',
        pipeline,
    ).groups()
    replacement = re.sub(r"\$(\d+)", r"\\g<\1>", json.loads(replacement))
    record = {"obj": {"bootstrap_room": bootstrap_room, "other_field": 1}}
    parsed = json.loads(re.sub(json.loads(pattern), replacement, json.dumps(record)))

    expected = str(bootstrap_room) if bootstrap_room is not None else None
    assert parsed["obj"] == {"bootstrap_room": expected, "other_field": 1}


def test_builtin_tempo_credentials_are_private_and_reused(tmp_path, monkeypatch):
    from cryptography import x509
    from gpustack.observability.tempo import prepare_tempo_credentials
    import ipaddress

    directory = tmp_path / "tls"
    prepare_tempo_credentials(directory, "127.0.0.1")
    original = (directory / "server.crt").read_bytes()
    prepare_tempo_credentials(directory, "127.0.0.1")
    assert (directory / "server.crt").read_bytes() == original
    assert directory.stat().st_mode & 0o777 == 0o700
    assert (directory / "client.key").stat().st_mode & 0o777 == 0o600
    prepare_tempo_credentials(directory, "10.0.0.5")
    cert = x509.load_pem_x509_certificate((directory / "server.crt").read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert ipaddress.ip_address("10.0.0.5") in san.get_values_for_type(x509.IPAddress)


def test_gateway_removes_public_trace_context_before_tracing():
    from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
        get_ingress_tracing_envoyfilter,
    )

    resource = get_ingress_tracing_envoyfilter("traces", "default", "tempo:4317")
    patches = resource.spec.configPatches
    hcm = next(
        p.patch.value["typed_config"] for p in patches if p.applyTo == "NETWORK_FILTER"
    )
    route = next(p.patch.value for p in patches if p.applyTo == "ROUTE_CONFIGURATION")
    assert hcm["internal_address_config"] == NO_INTERNAL_ADDRESSES
    assert route["internal_only_headers"] == ["traceparent", "tracestate"]
    assert hcm["tracing"]["random_sampling"]["value"] == 100


@pytest.mark.parametrize(
    "endpoint, expected_sni, san_type",
    [
        ("127.0.0.1:4317", None, "IP_ADDRESS"),
        ("[::1]:4317", None, "IP_ADDRESS"),
        ("tempo.local:4317", "tempo.local", "DNS"),
    ],
)
def test_gateway_otlp_tls_uses_sni_only_for_dns(endpoint, expected_sni, san_type):
    from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
        get_ingress_tracing_envoyfilter,
    )

    resource = get_ingress_tracing_envoyfilter(
        "traces", "default", endpoint, tls_dir="/private/tls"
    )
    cluster = next(
        p.patch.value for p in resource.spec.configPatches if p.applyTo == "CLUSTER"
    )
    tls = cluster["transport_socket"]["typed_config"]
    assert tls.get("sni") == expected_sni
    match = tls["common_tls_context"]["validation_context"][
        "match_typed_subject_alt_names"
    ]
    assert match[0]["san_type"] == san_type
    assert tls["common_tls_context"]["validation_context"]["trusted_ca"] == {
        "filename": "/private/tls/ca.crt"
    }


@pytest.mark.parametrize(
    "broken",
    ["server.crt", "client.crt", "ca.crt", "server.key", "client.key", "missing_san"],
)
def test_builtin_tempo_repairs_invalid_generated_credentials(
    tmp_path, monkeypatch, broken
):
    from cryptography import x509
    from gpustack.observability.tempo import (
        prepare_tempo_credentials,
        _tempo_credentials_reusable,
    )
    from datetime import datetime, timezone

    directory = tmp_path / "tls"
    prepare_tempo_credentials(directory, "127.0.0.1")
    if broken == "missing_san":
        from unittest.mock import Mock

        load = x509.load_pem_x509_certificate
        content = (directory / "server.crt").read_bytes()
        certificate = load(content)
        no_san = Mock(wraps=certificate)
        no_san.not_valid_after_utc = certificate.not_valid_after_utc
        no_san.extensions.get_extension_for_class.side_effect = x509.ExtensionNotFound(
            "Missing SAN", x509.SubjectAlternativeName.oid
        )
        monkeypatch.setattr(
            x509,
            "load_pem_x509_certificate",
            lambda data: no_san if data == content else load(data),
        )
    else:
        (directory / broken).write_text("invalid")
    prepare_tempo_credentials(directory, "127.0.0.1")
    assert _tempo_credentials_reusable(
        directory, "127.0.0.1", datetime.now(timezone.utc)
    )


def test_gateway_trace_config_preserves_forwarded_scheme_policy():
    from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
        get_ingress_tracing_envoyfilter,
    )

    resource = get_ingress_tracing_envoyfilter("traces", "default", "tempo:4317")
    hcm = next(
        p.patch.value["typed_config"]
        for p in resource.spec.configPatches
        if p.applyTo == "NETWORK_FILTER"
    )
    assert {
        "use_remote_address",
        "xff_num_trusted_hops",
        "scheme_header_transformation",
        "forward_client_cert_details",
    }.isdisjoint(hcm)
    route = next(
        p.patch.value
        for p in resource.spec.configPatches
        if p.applyTo == "ROUTE_CONFIGURATION"
    )
    assert "x-forwarded-proto" not in route["internal_only_headers"]
    assert "baggage" not in route["internal_only_headers"]


@pytest.mark.parametrize(
    ("gateway_mode", "disable_usage_ingest", "expected"),
    [
        ("embedded", False, True),
        ("embedded", True, False),
        ("disabled", False, False),
    ],
)
def test_usage_ingest_service_starts_only_beside_the_embedded_gateway(
    tmp_path, gateway_mode, disable_usage_ingest, expected
):
    """The ingest service exists to receive the embedded gateway's reports on
    its own core; nothing else has reports to send it."""
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode=gateway_mode,
        disable_usage_ingest=disable_usage_ingest,
        disable_builtin_observability=True,
        usage_ingest_port=30081,
    )

    services = prerun.determine_enabled_services(cfg)

    assert ("usage-ingest" in services) is expected
    ports = prerun.ports_for_services(cfg)
    assert (30081 in ports) is expected
    if expected:
        assert ports[30081] == "usage-ingest"


def test_usage_ingest_port_conflicts_fail_prerun_like_any_other_service(tmp_path):
    """The ingest port is checked with the other services' ports, so a
    collision is a startup error rather than a restart loop in s6."""
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="embedded",
        disable_builtin_observability=True,
        usage_ingest_port=15000,
    )

    with pytest.raises(Exception, match="Port conflict"):
        prerun.ports_for_services(cfg)


def test_usage_ingest_port_conflicting_with_api_port_is_rejected(tmp_path):
    """The API port is assigned without a conflict check; the ingest port is
    registered after it so that path still catches an overlap."""
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="embedded",
        disable_builtin_observability=True,
        api_port=30081,
        usage_ingest_port=30081,
    )

    with pytest.raises(Exception, match="30081 is already used by gpustack"):
        prerun.ports_for_services(cfg)


@pytest.mark.parametrize(
    ("services", "expected"),
    [
        (["usage-ingest", "postgres"], True),
        (["usage-ingest"], False),
        (["postgres"], False),
    ],
)
def test_usage_ingest_stops_before_bundled_postgres_only_when_both_run(
    tmp_path, services, expected
):
    """s6 stops a service before its dependencies, so depending on PostgreSQL
    keeps the database up for the last flush. With an external database the
    dependency must be absent, or s6 would start the bundled one."""
    s6_base = tmp_path / "s6-rc.d"
    marker = s6_base / "usage-ingest" / "dependencies.d" / "postgres"
    marker.parent.mkdir(parents=True)
    marker.touch()

    prerun.prepare_s6_overlay(services, [], s6_base)

    assert marker.exists() is expected


@pytest.mark.parametrize(
    ("services", "expected"),
    [
        (["gateway", "usage-ingest"], True),
        (["gateway"], False),
        (["usage-ingest"], False),
    ],
)
def test_gateway_stops_before_usage_ingest_only_when_both_run(
    tmp_path, services, expected
):
    """s6 stops a service before its dependencies, so gateway depending on
    usage-ingest keeps the ingest service up while Envoy drains. When
    usage-ingest is disabled, the dependency must be absent so s6 does not
    start it."""
    s6_base = tmp_path / "s6-rc.d"
    marker = s6_base / "gateway" / "dependencies.d" / "usage-ingest"
    marker.parent.mkdir(parents=True)
    marker.touch()

    prerun.prepare_s6_overlay(services, [], s6_base)

    assert marker.exists() is expected


@pytest.mark.parametrize(
    ("disable_usage_ingest", "usage_ingest_address", "usage_ingest_port", "expected"),
    [
        (False, None, 30081, "true"),
        (False, None, 31081, "true"),
        (True, None, 30081, "false"),
        (False, "ingest.internal:30081", 30081, "false"),
    ],
)
def test_prepare_gateway_config_exports_local_usage_ingest_settings(
    embedded_gateway,
    tmp_path,
    disable_usage_ingest,
    usage_ingest_address,
    usage_ingest_port,
    expected,
):
    cfg, _, _, prepare = embedded_gateway
    env_file = tmp_path / "gateway.env"
    prepare(
        cfg.model_copy(
            update={
                "disable_usage_ingest": disable_usage_ingest,
                "usage_ingest_address": usage_ingest_address,
                "usage_ingest_port": usage_ingest_port,
            }
        )
    )
    values = dict(
        line.split("=", 1) for line in env_file.read_text().splitlines() if "=" in line
    )
    assert values["GPUSTACK_USAGE_INGEST_ENABLED"] == expected
    assert values["GPUSTACK_USAGE_INGEST_PORT"] == str(usage_ingest_port)


def test_prepare_gateway_config_exports_upstream_concurrency_threshold(
    embedded_gateway,
    tmp_path,
    monkeypatch,
):
    from gpustack import envs

    cfg, _, _, prepare = embedded_gateway
    env_file = tmp_path / "gateway.env"

    prepare(cfg)
    values = dict(
        line.split("=", 1) for line in env_file.read_text().splitlines() if "=" in line
    )
    assert values["DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD"] == str(
        envs.GATEWAY_UPSTREAM_CONCURRENCY_THRESHOLD
    )

    monkeypatch.setattr(envs, "GATEWAY_UPSTREAM_CONCURRENCY_THRESHOLD", 250000)
    prepare(cfg)
    values = dict(
        line.split("=", 1) for line in env_file.read_text().splitlines() if "=" in line
    )
    assert values["DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD"] == "250000"


@pytest.mark.parametrize(
    ("services", "expect_postgres_dep", "expect_gateway_dep"),
    [
        (["gateway", "gpustack-stop", "postgres"], True, True),
        (["gpustack-stop", "postgres"], True, False),
        (["gateway", "postgres"], False, False),
        (["gateway", "gpustack-stop"], False, True),
        (["gateway"], False, False),
    ],
)
def test_gpustack_stop_dependencies_order_between_gateway_and_postgres(
    tmp_path, services, expect_postgres_dep, expect_gateway_dep
):
    s6_base = tmp_path / "s6-rc.d"
    pg_marker = s6_base / "gpustack-stop" / "dependencies.d" / "postgres"
    gw_marker = s6_base / "gateway" / "dependencies.d" / "gpustack-stop"
    pg_marker.parent.mkdir(parents=True)
    gw_marker.parent.mkdir(parents=True)
    pg_marker.touch()
    gw_marker.touch()

    prerun.prepare_s6_overlay(services, [], s6_base)

    assert pg_marker.exists() is expect_postgres_dep
    assert gw_marker.exists() is expect_gateway_dep


@pytest.mark.parametrize(
    ("database_url", "server_url", "expect_stop", "expect_postgres"),
    [
        (None, None, True, True),
        ("postgresql://user:pass@database.example/db", None, True, False),
        (None, "http://server:80", False, False),
    ],
)
def test_gpustack_stop_enabled_for_all_server_roles_only(
    tmp_path, database_url, server_url, expect_stop, expect_postgres
):
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        database_url=database_url,
        server_url=server_url,
        token="test-token" if server_url else None,
        gateway_mode="disabled" if server_url else "embedded",
        disable_builtin_observability=True,
    )
    services = prerun.determine_enabled_services(cfg)
    assert ("gpustack-stop" in services) is expect_stop
    assert ("postgres" in services) is expect_postgres

    s6_base = tmp_path / "s6-rc.d"
    prerun.prepare_s6_overlay(services, [], s6_base)
    pg_marker = s6_base / "gpustack-stop" / "dependencies.d" / "postgres"
    gw_marker = s6_base / "gateway" / "dependencies.d" / "gpustack-stop"
    assert pg_marker.exists() is (expect_stop and expect_postgres)
    assert gw_marker.exists() is (expect_stop and "gateway" in services)


@pytest.mark.parametrize("disable_tracing", [False, True])
def test_prepare_gateway_config_backfills_missing_mesh_drain_defaults(
    embedded_gateway, disable_tracing
):
    """Upgrading a persistent DATA_DIR whose higress-config.yaml lacks
    terminationDrainDuration must backfill it without overriding Istio's
    default drainDuration (45s), while preserving custom operator overrides."""
    cfg, apiserver, templates, prepare = embedded_gateway
    configmap_path = apiserver / HIGRESS_CONFIGMAP_PATH
    configmap_path.parent.mkdir(parents=True)
    configmap = yaml.safe_load((templates / HIGRESS_CONFIGMAP_PATH).read_text())
    mesh = yaml.safe_load(configmap["data"]["mesh"])
    mesh["defaultConfig"].pop("drainDuration", None)
    mesh["defaultConfig"].pop("terminationDrainDuration", None)
    configmap["data"]["mesh"] = yaml.safe_dump(mesh, sort_keys=False)
    configmap_path.write_text(yaml.safe_dump(configmap, sort_keys=False))

    update = {"disable_tracing": disable_tracing}
    if not disable_tracing:
        update["trace_otlp_endpoint"] = "collector.example:4317"
    prepare(cfg.model_copy(update=update))

    updated_cm = yaml.safe_load(configmap_path.read_text())
    updated_mesh = yaml.safe_load(updated_cm["data"]["mesh"])
    assert "drainDuration" not in updated_mesh["defaultConfig"]
    assert updated_mesh["defaultConfig"]["terminationDrainDuration"] == "5s"

    # Custom operator overrides must be preserved on subsequent starts.
    updated_mesh["defaultConfig"]["drainDuration"] = "15s"
    updated_mesh["defaultConfig"]["terminationDrainDuration"] = "7s"
    updated_cm["data"]["mesh"] = yaml.safe_dump(updated_mesh, sort_keys=False)
    configmap_path.write_text(yaml.safe_dump(updated_cm, sort_keys=False))

    prepare(cfg.model_copy(update=update))

    preserved_cm = yaml.safe_load(configmap_path.read_text())
    preserved_mesh = yaml.safe_load(preserved_cm["data"]["mesh"])
    assert preserved_mesh["defaultConfig"]["drainDuration"] == "15s"
    assert preserved_mesh["defaultConfig"]["terminationDrainDuration"] == "7s"


def test_worker_trace_ingest_runs_independently_of_usage(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="embedded",
        enable_worker=True,
        disable_usage_ingest=True,
        trace_ingest_port=31082,
    )
    services = prerun.determine_enabled_services(cfg, tempo_active=True)
    assert "trace-ingest" in services and "usage-ingest" not in services
    assert prerun.ports_for_services(cfg)[31082] == "trace-ingest"
    assert cfg.get_worker_trace_url() == "http://127.0.0.1:31082"
    assert cfg.effective_trace_otlp_endpoint == "127.0.0.1:4317"
    assert cfg.get_trace_ingest_url() == "https://127.0.0.1:4318/v1/traces"
    prepare_s6_overlay(services, [], tmp_path)
    marker = tmp_path / "trace-ingest" / "dependencies.d" / "postgres"
    assert marker.exists()
    cfg.trace_ingest_port = cfg.api_port
    with pytest.raises(Exception, match="Port conflict"):
        prerun.ports_for_services(cfg)
    cfg.disable_tracing = True
    disabled = prerun.determine_enabled_services(cfg)
    assert "trace-ingest" not in disabled
    assert cfg.get_worker_trace_url() == cfg.get_server_url()
    prepare_s6_overlay(disabled, [], tmp_path)
    assert not marker.exists()


def test_external_export_does_not_need_worker_ingest(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="embedded",
        trace_otlp_endpoint="collector:4317",
        trace_query_url="http://collector:3200",
    )
    assert "trace-ingest" not in prerun.determine_enabled_services(cfg)
    assert cfg.trace_ingest_port not in prerun.ports_for_services(cfg)
    assert cfg.get_worker_trace_url() == cfg.get_server_url()
    assert cfg.effective_trace_otlp_endpoint == "collector:4317"
