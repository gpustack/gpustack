import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import subprocess

from starlette.requests import Request
import pytest
from pydantic import ValidationError

from gpustack.cmd.prerun import prepare_observability_config, setup_prerun_cmd
from gpustack.cmd.start import parse_args, set_common_options, setup_start_cmd
from gpustack.config.config import Config
from gpustack.routes import prometheus as prometheus_routes


def test_gateway_hop_marker_has_a_trace_only_derivation(config):
    expected = hmac.new(
        config.jwt_secret_key.encode(), b"gateway-trace-hop", hashlib.sha256
    ).hexdigest()

    assert config.get_derived_gateway_hop_marker() == expected
    assert config.get_derived_gateway_hop_marker() != config.get_derived_gateway_token()


@pytest.mark.parametrize(
    "retention, expected",
    [
        ({}, []),
        ({"TIME": "", "SIZE": ""}, []),
        ({"TIME": "7d"}, ["--storage.tsdb.retention.time=7d"]),
        ({"SIZE": "10GB"}, ["--storage.tsdb.retention.size=10GB"]),
        (
            {"TIME": "90d", "SIZE": "80GB"},
            ["--storage.tsdb.retention.time=90d", "--storage.tsdb.retention.size=80GB"],
        ),
        (
            {"TIME": "7d --web.enable-admin-api"},
            ["--storage.tsdb.retention.time=7d --web.enable-admin-api"],
        ),
    ],
)
def test_builtin_prometheus_retention(tmp_path, retention, expected):
    root = Path(__file__).resolve().parents[2] / "pack/rootfs/etc/s6-overlay"
    run = (root / "s6-rc.d/prometheus/run").read_text()
    run = run.replace("/etc/s6-overlay/scripts", '"$1"')
    run = run.replace("exec /usr/local/bin/prometheus", r"printf '%s\n'")
    config = tmp_path / "observability"
    config.mkdir()
    (config / ".env").touch()
    config_file = tmp_path / "prometheus.yml"
    config_file.touch()
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "GPUSTACK_RUN_DIR": str(tmp_path),
        "PROMETHEUS_CONFIG_FILE": str(config_file),
        "DATA_DIR": str(tmp_path),
    }
    for name, value in retention.items():
        env[f"GPUSTACK_BUILTIN_PROMETHEUS_RETENTION_{name}"] = value
    result = subprocess.run(
        ["bash", "-c", run, "run", str(root / "scripts")],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert [s for s in result.stdout.splitlines() if s.startswith("--")] == [
        f"--config.file={config_file}",
        f"--storage.tsdb.path={tmp_path}/prometheus",
        "--web.listen-address=0.0.0.0:19090",
        "--web.external-url=/prometheus",
        "--web.route-prefix=/prometheus",
        *expected,
    ]


@pytest.mark.parametrize("wanted_up", ["true", "false"])
def test_tempo_finish_only_delays_restarts(monkeypatch, tmp_path, wanted_up):
    svstat = tmp_path / "s6-svstat"
    svstat.write_text(f'#!/bin/sh\n[ "$*" = "-o wantedup ." ] && echo {wanted_up}\n')
    sleep = tmp_path / "sleep"
    sleep.write_text('#!/bin/sh\necho "$1"\n')
    svstat.chmod(0o755)
    sleep.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))

    finish = (
        Path(__file__).resolve().parents[2]
        / "pack/rootfs/etc/s6-overlay/s6-rc.d/tempo/finish"
    )
    result = subprocess.run(
        [str(finish), "0", "0", "."], check=True, capture_output=True, text=True
    )

    assert result.stdout == ("5\n" if wanted_up == "true" else "")


def test_config_uses_non_default_builtin_observability_ports(tmp_path):
    cfg = Config(data_dir=str(tmp_path / "data"))

    assert cfg.builtin_prometheus_port == 19090
    assert cfg.builtin_grafana_port == 13000
    assert cfg.get_builtin_prometheus_url() == "http://127.0.0.1:19090"
    assert cfg.get_grafana_url() == "http://127.0.0.1:13000"


def test_external_grafana_disables_builtin_prometheus_proxy_target(tmp_path):
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        grafana_url="https://grafana.example.com",
    )

    assert cfg.get_grafana_url() == "https://grafana.example.com"
    assert cfg.get_builtin_prometheus_url() is None


def test_external_prometheus_wins_over_the_builtin_one(tmp_path):
    """The query target and the proxy target are not the same question: the
    proxy only ever fronts the embedded Prometheus, while the server's own
    queries follow the external one when it is configured."""
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        prometheus_url="https://prometheus.example.com/",
    )

    assert cfg.get_prometheus_url() == "https://prometheus.example.com"
    assert cfg.get_builtin_prometheus_url() == "http://127.0.0.1:19090"


def test_external_prometheus_survives_disabled_builtin_observability(tmp_path):
    """The case the setting exists for: observability delegated to somebody
    else's stack, where without it every server-side metric query goes dark."""
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        disable_builtin_observability=True,
        prometheus_url="https://prometheus.example.com",
    )

    assert cfg.get_builtin_prometheus_url() is None
    assert cfg.get_prometheus_url() == "https://prometheus.example.com"


def test_no_prometheus_at_all_is_a_first_class_answer(tmp_path):
    cfg = Config(data_dir=str(tmp_path / "data"), disable_builtin_observability=True)

    assert cfg.get_prometheus_url() is None


def test_external_observability_compose_provides_default_prometheus_query_url(
    tmp_path, monkeypatch
):
    """The external observability Compose stack disables embedded observability
    and must wire gpustack-server to the Compose Prometheus service by default
    so native monitoring charts keep a query endpoint."""
    import re
    import yaml
    from gpustack.monitoring.prometheus import prometheus_url

    compose_path = (
        Path(__file__).resolve().parents[2]
        / "docker-compose"
        / "docker-compose.external-observability.yaml"
    )
    compose = yaml.safe_load(compose_path.read_text())
    server_env_entries = compose["services"]["gpustack-server"]["environment"]
    prometheus_service = compose["services"]["prometheus"]
    assert prometheus_service is not None

    provided_env = {"GPUSTACK_GRAFANA_URL": "https://grafana.example.com"}

    def expand_compose_var(raw: str) -> str:
        def repl(match: re.Match) -> str:
            var, op, fallback = match.group(1), match.group(2), match.group(3)
            val = provided_env.get(var)
            if op == ":?":
                if not val:
                    raise AssertionError(f"required variable {var} missing: {fallback}")
                return val
            if op == ":-":
                return val if val else fallback
            return val or ""

        return re.sub(r"\$\{([A-Z0-9_]+)(:\?|:-)([^}]*)\}", repl, raw)

    for name in (
        "GPUSTACK_DISABLE_BUILTIN_OBSERVABILITY",
        "GPUSTACK_GRAFANA_URL",
        "GPUSTACK_PROMETHEUS_URL",
    ):
        monkeypatch.delenv(name, raising=False)

    for entry in server_env_entries:
        key, _, raw_val = entry.partition("=")
        monkeypatch.setenv(key, expand_compose_var(raw_val))

    cfg = parse_args(
        _parse_cli(
            "start",
            ["--data-dir", str(tmp_path / "data"), "--gateway-mode", "disabled"],
        )
    )
    assert cfg.disable_builtin_observability is True
    assert cfg.get_builtin_prometheus_url() is None
    assert cfg.get_grafana_url() == "https://grafana.example.com"
    assert cfg.get_prometheus_url() == "http://prometheus:9090"

    monkeypatch.setattr("gpustack.monitoring.prometheus.get_global_config", lambda: cfg)
    assert prometheus_url() == "http://prometheus:9090"


@pytest.mark.parametrize(
    ("environment", "options", "expected"),
    [
        ("docker", {}, "127.0.0.1:4317"),
        ("docker", {"enable_worker": True}, "127.0.0.1:4317"),
        (
            "docker",
            {"builtin_tempo_otlp_listen_address": "0.0.0.0"},
            "127.0.0.1:4317",
        ),
        (
            "docker",
            {"builtin_tempo_otlp_listen_address": "::"},
            "[::1]:4317",
        ),
        (
            "docker",
            {"builtin_tempo_otlp_listen_address": "10.0.0.5"},
            "10.0.0.5:4317",
        ),
        (
            "docker",
            {"builtin_tempo_otlp_listen_address": "[fd00::5]"},
            "[fd00::5]:4317",
        ),
        ("docker", {"trace_otlp_endpoint": "collector:4321"}, "collector:4321"),
        (
            "docker",
            {"trace_otlp_endpoint": "collector:4321", "disable_tracing": True},
            None,
        ),
        ("docker", {"server_url": "http://server"}, None),
        ("kubernetes", {}, None),
        (
            "kubernetes",
            {"trace_otlp_endpoint": "tempo.namespace:4317"},
            "tempo.namespace:4317",
        ),
        ("host", {}, None),
    ],
)
def test_effective_trace_endpoint(
    tmp_path, monkeypatch, environment, options, expected
):
    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    if environment in {"docker", "kubernetes"}:
        monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    if environment == "kubernetes":
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "kube-api")
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="disabled",
        advertise_address="2001:db8::10",
        token="registration-token",
        **options,
    )

    assert cfg.effective_trace_otlp_endpoint == expected


def test_effective_trace_endpoint_does_not_probe_advertise_address(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="disabled",
        token="registration-token",
    )
    monkeypatch.setattr(
        Config,
        "get_advertise_address",
        lambda _self: (_ for _ in ()).throw(AssertionError("unexpected call")),
    )

    assert cfg.effective_trace_otlp_endpoint == "127.0.0.1:4317"
    assert cfg.get_trace_ingest_url() == "https://127.0.0.1:4318/v1/traces"

    worker_cfg = Config(
        data_dir=str(tmp_path / "worker-data"),
        server_url="http://server:80",
        token="registration-token",
    )
    assert worker_cfg.effective_trace_otlp_endpoint is None
    worker_cfg._local_trace_proxy_endpoint = "127.0.0.1:49152"
    assert worker_cfg.effective_trace_otlp_endpoint == "127.0.0.1:49152"
    worker_cfg.disable_tracing = True
    assert worker_cfg.effective_trace_otlp_endpoint is None


@pytest.mark.parametrize("value", ["not-an-ip", "127.0.0.1:4317", "0.0.0.0/0"])
def test_builtin_tempo_otlp_listen_address_validation(tmp_path, value):
    with pytest.raises(ValidationError, match="builtin_tempo_otlp_listen_address"):
        Config(
            data_dir=str(tmp_path / "data"),
            builtin_tempo_otlp_listen_address=value,
        )


@pytest.mark.parametrize("field", ["trace_otlp_endpoint", "trace_advertise_endpoint"])
@pytest.mark.parametrize(
    "value",
    ['a$(command):4317', 'https://collector:4317', '[1:1]:4317', 'collector:65536'],
)
def test_trace_endpoint_validation(tmp_path, field, value):
    with pytest.raises(ValidationError, match=field):
        Config(data_dir=str(tmp_path / "data"), **{field: value})


def _parse_cli(subcommand: str, argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    setup_start_cmd(subparsers)
    setup_prerun_cmd(subparsers)
    return parser.parse_args([subcommand, *argv])


def test_worker_trace_proxy_port_uses_startup_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    config_path = tmp_path / "worker.yaml"
    config_path.write_text("worker_trace_proxy_port: 45001\n")
    args = ["--data-dir", str(tmp_path), "--config-file", str(config_path)]
    monkeypatch.delenv("GPUSTACK_WORKER_TRACE_PROXY_PORT", raising=False)
    assert parse_args(_parse_cli("start", args)).worker_trace_proxy_port == 45001
    monkeypatch.setenv("GPUSTACK_WORKER_TRACE_PROXY_PORT", "45002")
    assert parse_args(_parse_cli("start", args)).worker_trace_proxy_port == 45002
    args.extend(["--worker-trace-proxy-port", "45003"])
    assert parse_args(_parse_cli("start", args)).worker_trace_proxy_port == 45003


@pytest.mark.parametrize("port", [0, 65536])
def test_worker_trace_proxy_rejects_invalid_port(tmp_path, port):
    with pytest.raises(ValidationError, match="worker_trace_proxy_port"):
        Config(data_dir=str(tmp_path), worker_trace_proxy_port=port)


def test_trace_query_settings_use_server_cli_and_disable_with_tracing(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    builtin = Config(data_dir=str(tmp_path / "builtin"), builtin_tempo_http_port=3320)
    assert builtin.get_trace_query_url() == "https://127.0.0.1:3320"

    cfg = parse_args(
        _parse_cli(
            "start",
            [
                "--data-dir",
                str(tmp_path / "configured"),
                "--gateway-mode",
                "disabled",
                "--trace-otlp-endpoint",
                "collector:4317",
                "--trace-query-url",
                "https://tempo.example/tempo/",
            ],
        )
    )
    assert cfg.get_trace_query_url() == "https://tempo.example/tempo"
    cfg.disable_tracing = True
    assert cfg.get_trace_query_url() is None


@pytest.mark.parametrize("subcommand", ["start", "prerun"])
@pytest.mark.parametrize(
    ("flag", "attr", "env_name", "flag_value", "env_value"),
    [
        (
            "--trace-otlp-endpoint",
            "trace_otlp_endpoint",
            "GPUSTACK_TRACE_OTLP_ENDPOINT",
            "collector.cli:4317",
            "collector.env:4317",
        ),
        (
            "--log-otlp-endpoint",
            "log_otlp_endpoint",
            "GPUSTACK_LOG_OTLP_ENDPOINT",
            "http://collector.cli:4318/v1/logs",
            "http://collector.env:4318/v1/logs",
        ),
    ],
)
def test_otlp_endpoint_cli_flags_and_env_precedence(
    monkeypatch, subcommand, flag, attr, env_name, flag_value, env_value
):
    monkeypatch.delenv(env_name, raising=False)
    assert getattr(_parse_cli(subcommand, []), attr) is None
    assert getattr(_parse_cli(subcommand, [flag, flag_value]), attr) == flag_value

    monkeypatch.setenv(env_name, env_value)
    assert getattr(_parse_cli(subcommand, []), attr) == env_value
    assert getattr(_parse_cli(subcommand, [flag, flag_value]), attr) == flag_value


def test_otlp_endpoint_cli_flags_reach_config_and_preserve_yaml(tmp_path, monkeypatch):
    for name in (
        "GPUSTACK_DISABLE_TRACING",
        "GPUSTACK_TRACE_OTLP_ENDPOINT",
        "GPUSTACK_LOG_OTLP_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)

    cfg = parse_args(
        _parse_cli(
            "start",
            [
                "--data-dir",
                str(tmp_path / "data"),
                "--gateway-mode",
                "disabled",
                "--trace-otlp-endpoint",
                "collector.example:4317",
                "--log-otlp-endpoint",
                "http://collector.example:4318/v1/logs",
            ],
        )
    )
    assert cfg.trace_otlp_endpoint == "collector.example:4317"
    assert cfg.effective_trace_otlp_endpoint == "collector.example:4317"
    assert cfg.log_otlp_endpoint == "http://collector.example:4318/v1/logs"

    yaml_data = {
        "data_dir": str(tmp_path / "yaml-data"),
        "trace_otlp_endpoint": "yaml-collector:4317",
        "log_otlp_endpoint": "http://yaml-collector:4318/v1/logs",
    }
    set_common_options(_parse_cli("start", []), yaml_data)
    yaml_cfg = Config(**yaml_data)
    assert yaml_cfg.trace_otlp_endpoint == "yaml-collector:4317"
    assert yaml_cfg.log_otlp_endpoint == "http://yaml-collector:4318/v1/logs"


def test_incluster_gateway_scrape_job_uses_pod_discovery(tmp_path, monkeypatch):
    """In incluster mode the gateway pods are not on localhost, so the builtin
    Prometheus must discover them via pod annotations instead — and keep the
    `higress` label the builtin Grafana dashboard selects on."""
    import yaml

    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="incluster",
        gateway_namespace="gpustack",
    )
    prometheus_config = tmp_path / "prometheus" / "prometheus.yml"
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("PROMETHEUS_CONFIG_FILE", str(prometheus_config))
    monkeypatch.setenv("GF_PATHS_PROVISIONING", str(tmp_path / "grafana"))

    prepare_observability_config(cfg)

    config = yaml.safe_load(prometheus_config.read_text())
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}
    job = jobs["higress-gateway-pods"]
    assert job["metrics_path"] == "/stats/prometheus"
    sd = job["kubernetes_sd_configs"][0]
    assert sd["role"] == "pod"
    assert sd["namespaces"]["names"] == ["gpustack"]

    # only higress-gateway pods are kept. Prometheus relabel regexes are RE2,
    # which has no backreferences, so a rule comparing the container port to
    # the annotated port is not expressible; the address rewrite above maps
    # every target of a pod to the same annotated endpoint, and Prometheus
    # collapses targets that end up with identical label sets.
    keeps = {
        tuple(r["source_labels"]): r["regex"]
        for r in job["relabel_configs"]
        if r.get("action") == "keep"
    }
    assert keeps[("__meta_kubernetes_pod_name",)] == ".*higress-gateway.*"
    assert keeps[("__meta_kubernetes_pod_phase",)] == "Running"
    # No relabel regex may contain a backreference: Prometheus compiles them
    # with RE2 and refuses to load the whole config file otherwise.
    for rule in job["relabel_configs"]:
        if "regex" not in rule:
            continue
        assert "\\" not in rule["regex"].replace(
            "\\d", ""
        ), f"regex {rule['regex']!r} uses an escape RE2 may reject"

    targets = {
        (r["target_label"], r.get("replacement"))
        for r in job["relabel_configs"]
        if "target_label" in r
    }
    assert ("namespace", None) in targets
    assert ("pod", None) in targets
    assert ("higress", "gpustack-higress-gateway") in targets


def test_prepare_prometheus_config_writes_observability_env(tmp_path, monkeypatch):
    import yaml

    cfg = Config(
        data_dir=str(tmp_path / "data"),
        builtin_prometheus_port=19100,
        builtin_grafana_port=13100,
    )
    tmp_run = tmp_path / "run"
    observability_config_path = tmp_run / "observability" / ".env"
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_run))

    prometheus_config = tmp_path / "prometheus" / "prometheus.yml"
    grafana_provisioning_dir = tmp_path / "grafana" / "provisioning"
    monkeypatch.setenv("PROMETHEUS_CONFIG_FILE", str(prometheus_config))
    monkeypatch.setenv("GF_PATHS_PROVISIONING", str(grafana_provisioning_dir))

    prepare_observability_config(cfg)

    env_text = observability_config_path.read_text()
    prom_text = prometheus_config.read_text()
    datasource = yaml.safe_load(
        (grafana_provisioning_dir / "datasources" / "datasource.yaml").read_text()
    )["datasources"][0]

    assert "PROMETHEUS_PORT=19100" in env_text
    assert "GF_SERVER_HTTP_PORT=13100" in env_text
    assert f"PROMETHEUS_DATA_DIR={tmp_path / 'data' / 'prometheus'}" in env_text
    assert "127.0.0.1:10161/metrics/targets" in prom_text
    assert datasource["url"] == "http://127.0.0.1:19100/prometheus"
    assert datasource["orgId"] == 1


@pytest.mark.asyncio
async def test_prometheus_proxy_uses_configured_builtin_port(monkeypatch, tmp_path):
    custom_port = 19999
    cfg = Config(data_dir=str(tmp_path / "data"), builtin_prometheus_port=custom_port)
    monkeypatch.setattr(prometheus_routes, "get_global_config", lambda: cfg)

    captured = {}

    async def fake_proxy_to(request, url):
        captured["url"] = url
        return {"url": url}

    monkeypatch.setattr(prometheus_routes, "proxy_to", fake_proxy_to)
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/prometheus/api/v1/query",
            "query_string": b"query=up",
            "headers": [],
        }
    )

    response = await prometheus_routes.prometheus_proxy("api/v1/query", request)

    expected_url = f"http://127.0.0.1:{custom_port}/prometheus/api/v1/query?query=up"
    assert response == {"url": expected_url}
    assert captured["url"] == expected_url


def test_builtin_proxy_scrape_job_presents_the_gateway_token(tmp_path, monkeypatch):
    """Scrapes routed through the forward proxy must authenticate, so the
    generated job carries the credential the proxy accepts — and the file
    that embeds it is not world-readable."""
    import stat
    import yaml

    cfg = Config(data_dir=str(tmp_path / "data"))
    prometheus_config = tmp_path / "prometheus" / "prometheus.yml"
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("PROMETHEUS_CONFIG_FILE", str(prometheus_config))
    monkeypatch.setenv("GF_PATHS_PROVISIONING", str(tmp_path / "grafana"))

    prepare_observability_config(cfg)

    config = yaml.safe_load(prometheus_config.read_text())
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}
    proxy_job = jobs["gpustack-proxy-worker-discovery"]
    assert proxy_job["authorization"]["credentials"] == cfg.get_derived_gateway_token()

    # Only the proxied job needs a credential; direct scrapes none.
    for name in ("gpustack-worker-discovery", "gpustack-server"):
        assert "authorization" not in jobs[name]

    mode = stat.S_IMODE(prometheus_config.stat().st_mode)
    assert not (mode & stat.S_IRWXO), f"prometheus.yml is world-accessible: {mode:o}"


def test_cache_service_dashboard_json_matches_route_contract(tmp_path):
    """The bundled dashboard must carry the uid the redirect endpoint uses
    by default and the template variables the redirect query string sets."""
    dashboard_path = (
        Path(__file__).resolve().parents[2]
        / "docker-compose"
        / "grafana"
        / "grafana_dashboards"
        / "gpustack-cache-service.json"
    )
    with dashboard_path.open() as f:
        dashboard = json.load(f)

    cfg = Config(data_dir=str(tmp_path / "data"))
    assert dashboard["uid"] == cfg.grafana_cache_service_dashboard_uid
    assert dashboard["title"] == "GPUStack Cache Service"

    # The redirect query string sets these two; further variables (worker
    # filter, attached-models chain) are dashboard-internal.
    var_names = [var["name"] for var in dashboard["templating"]["list"]]
    assert var_names[:2] == ["cluster_name", "cache_service_name"]


def _dashboards_dir() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "docker-compose"
        / "grafana"
        / "grafana_dashboards"
    )


def _variables(dashboard_file: str) -> dict:
    with (_dashboards_dir() / dashboard_file).open() as f:
        dashboard = json.load(f)
    return {var["name"]: var for var in dashboard["templating"]["list"]}


@pytest.mark.parametrize(
    "dashboard_file", [p.name for p in _dashboards_dir().glob("*.json")]
)
def test_custom_variable_options_are_comma_separated(dashboard_file):
    """A custom variable's query is a comma-separated list, and Grafana
    re-derives the options from it on load — so a hand-written `options`
    array agreeing with a query that does not parse hides the fault. A `|`
    between values yields one option whose text is the whole string, and a
    variable read as `x=~"$var"` then matches everything no matter which of
    its two entries the reader picks: a filter that silently does nothing.
    """
    for name, var in _variables(dashboard_file).items():
        if var.get("type") != "custom":
            continue
        query = var["query"]
        assert isinstance(query, str), f"{dashboard_file}:{name} query must be a string"
        values = [value.strip() for value in query.split(",")]
        for value in values:
            assert value, f"{dashboard_file}:{name} has an empty option"
            assert "|" not in value, (
                f"{dashboard_file}:{name} option {value!r} carries a '|'; "
                "custom variables split on ',' and this becomes one option"
            )


def test_pd_dashboard_derives_the_counted_role_from_the_model():
    """Which side of a pair counts KV transfers follows from the connector,
    so the dashboard reads it off the exporter rather than asking. A custom
    variable here would leave it wherever the last reader left it, and the
    transfer panels would report a flat zero on a healthy group whose
    connector moves bytes the other way.
    """
    var = _variables("gpustack-pd.json")["counted_role"]

    assert var["type"] == "query"
    assert "gpustack:pd_mode_info" in var["definition"]
    assert "$model_name" in var["definition"]
    assert var["regex"] == '/kv_counted_role="([^"]+)"/'


def test_provider_dashboard_json_matches_declaration():
    """A provider dashboard and the declaration pointing at it ship
    together. A declared uid with no dashboard is a dead link from the
    service page; a dashboard no provider claims is dead weight — what a
    provider moving to a package of its own leaves behind. Neither side
    is checked by the other's absence, so both are."""
    from gpustack.config.config import Config
    from gpustack.server.cache_provider_catalog import asset_providers

    dashboards_dir = (
        Path(__file__).resolve().parents[2]
        / "docker-compose"
        / "grafana"
        / "grafana_dashboards"
    )
    dashboards_by_uid = {}
    for path in dashboards_dir.glob("*.json"):
        with path.open() as f:
            dashboard = json.load(f)
        dashboards_by_uid[dashboard["uid"]] = dashboard

    declared = {
        provider.dashboard_uid: provider.name
        for provider in asset_providers()
        if provider.dashboard_uid
    }
    for uid, name in declared.items():
        dashboard = dashboards_by_uid.get(uid)
        assert dashboard is not None, (
            f"provider '{name}' declares dashboard_uid '{uid}' but no "
            "dashboard JSON ships with it"
        )
        var_names = [var["name"] for var in dashboard["templating"]["list"]]
        assert var_names[:2] == ["cluster_name", "cache_service_name"]

    # The platform's own dashboards answer to the config defaults rather
    # than to a provider; a gpustack-prefixed one that neither claims is
    # a leftover.
    fields = Config.model_fields
    platform = {
        fields[name].default
        for name in (
            "grafana_worker_dashboard_uid",
            "grafana_model_dashboard_uid",
            "grafana_pd_dashboard_uid",
            "grafana_cache_service_dashboard_uid",
        )
    }
    # Held to the same two-way rule as a provider's: naming a uid in the
    # config is the declaration, so a default pointing at nothing is the
    # same dead link a provider's would be.
    missing = sorted(uid for uid in platform if uid not in dashboards_by_uid)
    assert not missing, f"config defaults with no dashboard JSON: {missing}"

    orphans = sorted(
        uid
        for uid in dashboards_by_uid
        if uid.startswith("gpustack-") and uid not in platform and uid not in declared
    )
    assert not orphans, f"dashboards nothing declares: {orphans}"


@pytest.mark.parametrize("helm", [False, True])
def test_external_trace_queries_preserve_the_worker_export_endpoint(
    tmp_path, monkeypatch, helm
):
    from gpustack.config.config import worker_trace_endpoint

    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    if helm:
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "kube-api")
    else:
        monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = Config(
        data_dir=str(tmp_path),
        gateway_mode="disabled",
        trace_otlp_endpoint="collector:4317",
        trace_query_url="http://tempo:3200",
    )
    assert worker_trace_endpoint(cfg) == "collector:4317"
    cfg.trace_query_url = None
    assert worker_trace_endpoint(cfg) == "collector:4317"
    cfg.trace_ingest_url = "https://tempo:4318/v1/traces"
    assert worker_trace_endpoint(cfg) is None


def test_worker_trace_port_only_changes_the_upload_destination(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("GPUSTACK_WORKER_TRACE_INGEST_PORT", "31082")
    cfg = Config(
        data_dir=str(tmp_path / "worker-data"),
        server_url="http://gpustack-server.default.svc:30080",
        token="registration-token",
    )
    assert not cfg.use_trace_ingest_service()
    assert cfg.get_worker_trace_url() == "http://gpustack-server.default.svc:31082"
    assert cfg.get_server_url() == "http://gpustack-server.default.svc:30080"
    cfg.server_url = "https://control.example"
    assert cfg.get_worker_trace_url() == "https://control.example"
    cfg.worker_trace_ingest_port = None
    assert cfg.get_worker_trace_url() == cfg.get_server_url()
