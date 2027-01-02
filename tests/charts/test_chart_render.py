"""Render assertions for charts/gpustack-chart.

`helm lint` only checks that a chart renders; it says nothing about *what* it
renders. These tests pin the parts that are easy to break silently: which
components each mode deploys, where the workers are told to find their server,
which Secret carries the token, and which misconfigurations are refused outright
rather than installed into a broken cluster.

Skipped when `helm` is absent, or when the chart's dependencies cannot be
fetched, so neither a machine without helm nor an outage at somebody else's
chart repository turns this suite red.
"""

import json
import pathlib
import shutil
import subprocess
import sys
from copy import deepcopy
from functools import lru_cache

import pytest
import yaml

from gpustack import __operator_version__
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    get_ingress_tracing_envoyfilter,
)

# An empty list would make every private address internal to Envoy.
NO_INTERNAL_ADDRESSES = {
    "cidr_ranges": [{"address_prefix": "192.0.2.1", "prefix_len": 32}]
}
HELM = shutil.which("helm")
SAFE_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

pytestmark = pytest.mark.skipif(HELM is None, reason="helm is not installed")

CHART = "charts/gpustack-chart"
CHART_DIR = pathlib.Path(CHART)

# The gpustack-operator chart accepts `global.hub` as an alias for its own
# `global.imageRegistry` from this version on. Below it, one registry value
# cannot cover the whole release; at or above it, it must. Deriving the
# expectation from the pin rather than from a hand-managed marker means bumping
# the dependency is the only edit — nothing is left to remember afterwards.
OPERATOR_HUB_ALIAS_SINCE = (0, 8, 7)

# The same release carries the other half of the `global.*` contract: from this
# version the operator chart falls back to `global.nodeSelector` for every
# workload it can confine, rather than for its own Deployment alone. Both changes
# merged before any tag was cut, so one threshold covers both — and if that ever
# stops being true, the interlock below says so on the bump rather than in a
# cluster.
OPERATOR_NODE_SELECTOR_SINCE = (0, 8, 7)


def pinned_operator_version() -> tuple[int, ...]:
    chart = yaml.safe_load((CHART_DIR / "Chart.yaml").read_text())
    for dependency in chart.get("dependencies") or []:
        if dependency.get("name") == "gpustack-operator":
            core = dependency["version"].split("-")[0].split("+")[0]
            return tuple(int(part) for part in core.split("."))
    # Absent dependency: treated as "before the alias". Its presence is asserted
    # in test_operator_version_pin.py, so this does not swallow a missing pin.
    return ()


@pytest.fixture(scope="module", autouse=True)
def chart_dependencies(tmp_path_factory):
    """Prepare dependencies without modifying the checkout's vendored archive.

    `helm template` resolves dependencies while loading the chart — before any
    value is read — so a missing `charts/` fails every render here regardless of
    what the test asks for, including when its sub-charts are disabled. Higress
    is checked in under charts/, while the operator is downloaded when missing.

    `dependency update` rather than `build`: the lock file is not tracked either,
    and `build` refuses a repository that was never `helm repo add`-ed, which is
    the normal state of a runner.
    """
    render_path = tmp_path_factory.mktemp("helm-chart") / CHART_DIR.name
    shutil.copytree(CHART_DIR, render_path)
    chart = yaml.safe_load((render_path / "Chart.yaml").read_text())
    wanted = [d["name"] for d in chart.get("dependencies") or []]
    vendored = {path.name for path in (render_path / "charts").glob("*")}
    missing = [
        name for name in wanted if not any(entry.startswith(name) for entry in vendored)
    ]
    if missing:
        try:
            result = subprocess.run(
                [HELM, "dependency", "update", str(render_path)],
                capture_output=True,
                text=True,
                timeout=600,
            )
        except subprocess.TimeoutExpired:
            pytest.skip(f"chart dependency download timed out ({', '.join(missing)})")
        if result.returncode != 0:
            # Last line, not the whole log: `dependency update` narrates each repo.
            detail = (result.stderr.strip() or result.stdout.strip()).splitlines()
            pytest.skip(
                f"chart dependencies unavailable ({', '.join(missing)}): "
                f"{detail[-1] if detail else 'helm dependency update failed'}"
            )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(sys.modules[__name__], "CHART", str(render_path))
        yield


# Every render has to name the gpustack image: `image.tag` is deliberately
# required so a checkout cannot silently pair these templates with the last
# released image. Any value works here — nothing is pulled.
BASE = ["--set", "image.tag=test"]
WORKER_ONLY = [
    "--set",
    "server.enabled=false",
    "--set",
    "higress-core.enabled=false",
    "--set",
    "worker.enabled=true",
]
# Worker-only refuses to render without both: there is no in-release server to
# address and no server to mint a token.
SERVER_AND_TOKEN = [
    "--set",
    "worker.serverURL=http://gpustack:30080",
    "--set",
    "registrationToken=from-server",
]


def render(*args: str) -> list[dict]:
    # Identical values render once, but assertions receive independent objects.
    return deepcopy(_render(*args))


@pytest.fixture(scope="module", autouse=True)
def render_cache():
    yield
    _render.cache_clear()


@lru_cache(maxsize=None)
def _render(*args: str) -> list[dict]:
    result = subprocess.run(
        [HELM, "template", "gpustack", CHART, *BASE, *args],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        pytest.fail(f"helm template failed:\n{result.stderr}")
    return [doc for doc in yaml.load_all(result.stdout, Loader=SAFE_YAML_LOADER) if doc]


def render_error(*args: str) -> str:
    """Stderr of a render expected to be refused."""
    result = subprocess.run(
        [HELM, "template", "gpustack", CHART, *BASE, *args],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode != 0, "render was expected to fail but succeeded"
    return result.stderr


def names(docs: list[dict], kind: str) -> set[str]:
    return {d["metadata"]["name"] for d in docs if d["kind"] == kind}


def container_env(docs: list[dict], kind: str, name: str) -> dict[str, str]:
    for doc in docs:
        if doc["kind"] == kind and doc["metadata"]["name"] == name:
            container = doc["spec"]["template"]["spec"]["containers"][0]
            return {
                e["name"]: e.get("value")
                for e in container.get("env", [])
                if "value" in e
            }
    pytest.fail(f"{kind}/{name} not rendered")


@pytest.mark.parametrize("trace_mode", ["builtin", "external", "disabled"])
@pytest.mark.parametrize("logs", [False, True])
def test_observability_endpoints_reach_server_and_workers(logs, trace_mode):
    log_endpoint = "https://logs.test:4318/v1/logs"
    external_endpoint = "collector.monitoring.svc:4317"
    trace_endpoint = {
        "builtin": "gpustack-tempo.inference.svc.tenant.test:4317",
        "external": external_endpoint,
        "disabled": None,
    }[trace_mode]
    docs = render(
        "--namespace",
        "inference",
        "--set",
        "worker.enabled=true,worker.gpuVendors={nvidia,amd},clusterDomain=tenant.test",
        "--set",
        f"tracing.enabled={str(trace_mode != 'disabled').lower()}",
        "--set-string",
        f"logging.endpoint={log_endpoint if logs else ''}",
        "--set-string",
        f"tracing.endpoint={external_endpoint if trace_mode != 'builtin' else ''}",
        "--set-string",
        f"tracing.queryURL={'https://tempo.example' if trace_mode != 'builtin' else ''}",
    )
    for kind, name in (
        ("StatefulSet", "gpustack-server"),
        ("DaemonSet", "gpustack-worker"),
        ("DaemonSet", "gpustack-worker-nvidia"),
        ("DaemonSet", "gpustack-worker-amd"),
    ):
        env = container_env(docs, kind, name)
        assert env.get("GPUSTACK_LOG_OTLP_ENDPOINT") == (log_endpoint if logs else None)
        assert env.get("GPUSTACK_TRACE_OTLP_ENDPOINT") == (
            None if trace_mode == "builtin" and kind == "DaemonSet" else trace_endpoint
        )
        assert env.get("GPUSTACK_DISABLE_TRACING") == (
            "true" if trace_mode == "disabled" else None
        )
        if kind == "DaemonSet":
            assert env.get("GPUSTACK_WORKER_TRACE_INGEST_PORT") == (
                "30082" if trace_mode == "builtin" else None
            )
    _check_trace_ingest_routes(docs, 30082 if trace_mode == "builtin" else None)
    server = container_env(docs, "StatefulSet", "gpustack-server")
    assert "gpustack-alloy" not in names(docs, "Service")
    assert "gpustack-managed-alloy" not in names(docs, "ConfigMap")
    assert (
        server.get("GPUSTACK_TRACE_QUERY_URL")
        == {
            "builtin": "https://gpustack-tempo.inference.svc.tenant.test:3200",
            "external": "https://tempo.example",
            "disabled": None,
        }[trace_mode]
    )
    assert server.get("GPUSTACK_TRACE_QUERY_TLS_DIR") == (
        "/etc/gpustack/tempo-query-tls" if trace_mode == "builtin" else None
    )
    for kind in ("Deployment", "Service", "ConfigMap"):
        assert ("gpustack-tempo" in names(docs, kind)) is (trace_mode == "builtin")
    assert ("gpustack-tempo-query-tls" in names(docs, "Secret")) is (
        trace_mode == "builtin"
    )
    for kind in ("Deployment", "ConfigMap"):
        assert ("gpustack-alloy" in names(docs, kind)) is logs
    assert "gpustack-higress-log-collector" not in names(docs, "DaemonSet")
    assert "gpustack-otel-tracing" in names(docs, "EnvoyFilter")
    if trace_mode == "disabled" and not logs:
        tracing_ef = next(
            doc
            for doc in docs
            if doc["kind"] == "EnvoyFilter"
            and doc["metadata"]["name"] == "gpustack-otel-tracing"
        )
        patches = tracing_ef["spec"]["configPatches"]
        assert [p["applyTo"] for p in patches] == [
            "NETWORK_FILTER",
            "ROUTE_CONFIGURATION",
        ]
        hcm = patches[0]["patch"]["value"]["typed_config"]
        assert hcm["internal_address_config"] == NO_INTERNAL_ADDRESSES
        assert "tracing" not in hcm


def _check_trace_ingest_routes(docs, port):
    expected = [port] if port else []
    ingress = next(
        d
        for d in docs
        if d["kind"] == "Ingress" and d["metadata"]["name"] == "gpustack"
    )
    paths = ingress["spec"]["rules"][0]["http"]["paths"]
    assert paths[-1]["path"] == "/"
    assert [
        (p["backend"]["service"]["name"], p["backend"]["service"]["port"]["number"])
        for p in paths
        if p["path"] == "/v2/traces/otlp" and p["pathType"] == "Exact"
    ] == [("gpustack-server-cluster-ip", value) for value in expected]
    for name in ("gpustack-server", "gpustack-server-cluster-ip"):
        service = next(
            d for d in docs if d["kind"] == "Service" and d["metadata"]["name"] == name
        )
        assert [
            p["port"] for p in service["spec"]["ports"] if p["name"] == "trace-http"
        ] == expected


def test_trace_receiver_accepts_null_server_environment():
    docs = render("--set", "server.environmentConfig=null")
    _check_trace_ingest_routes(docs, 30082)


def test_trace_receiver_override_preserves_an_explicit_worker_server_url():
    docs = render(
        "--set",
        "worker.enabled=true,worker.serverURL=https://control.example",
        "--set-string",
        "server.environmentConfig.GPUSTACK_TRACE_INGEST_PORT=31337",
    )
    _check_trace_ingest_routes(docs, 31337)
    worker = container_env(docs, "DaemonSet", "gpustack-worker")
    assert worker["GPUSTACK_SERVER_URL"] == "https://control.example"
    assert "GPUSTACK_WORKER_TRACE_INGEST_PORT" not in worker


def _chart_resource(docs, kind, name):
    return next(
        doc for doc in docs if doc["kind"] == kind and doc["metadata"]["name"] == name
    )


@pytest.mark.parametrize("traces, logs", [(True, False), (False, True), (True, True)])
def test_managed_alloy_uses_only_selected_signals(traces, logs, tmp_path):
    docs = render(
        "--namespace",
        "inference",
        "--set",
        "worker.enabled=true,clusterDomain=tenant.test,server.replicas=2,"
        f"tracing.managedExport={str(traces).lower()},logging.managedExport={str(logs).lower()}",
    )
    server = _chart_resource(docs, "StatefulSet", "gpustack-server")["spec"]
    pod = server["template"]["spec"]
    main, sidecar = pod["containers"]
    env = container_env(docs, "StatefulSet", "gpustack-server")
    assert server["replicas"] == 2
    assert ("GPUSTACK_MANAGED_TRACE_EXPORT" in env) is traces
    assert ("GPUSTACK_MANAGED_LOG_EXPORT" in env) is logs
    assert "GPUSTACK_LOG_OTLP_ENDPOINT" not in env
    worker = _chart_resource(docs, "DaemonSet", "gpustack-worker")["spec"]["template"]
    worker_env = container_env(docs, "DaemonSet", "gpustack-worker")
    assert ("GPUSTACK_MANAGED_LOG_EXPORT" in worker_env) is logs
    assert ("GPUSTACK_LOG_POD_RELEASE" in worker_env) is logs
    assert ("gpustack.ai/log-release" in worker["metadata"]["labels"]) is logs
    for private in (
        "GPUSTACK_MANAGED_TRACE_EXPORT",
        "GPUSTACK_LOG_OTLP",
        "GPUSTACK_TRACE_OTLP",
        "GPUSTACK_SYSTEM_SETTINGS_KEY",
        "managed-token",
        "alloy-tls",
        "alloy-logs-tls",
    ):
        assert private not in str(worker)
    _check_managed_token(pod, main, sidecar, tmp_path)
    volumes = {v["name"]: v for v in pod["volumes"]}

    host = "gpustack-alloy.inference.svc.tenant.test"
    service = _chart_resource(docs, "Service", "gpustack-alloy")["spec"]
    assert service["selector"] == server["selector"]["matchLabels"]
    ports = {p["port"] for p in service["ports"]}
    assert ports == (({4317, 4318} if traces else set()) | ({4319} if logs else set()))
    config = _chart_resource(docs, "ConfigMap", "gpustack-managed-alloy")["data"][
        "managed.alloy"
    ]
    assert config.count("client_ca_file") == len(ports)
    assert 'endpoint = "http://127.0.0.1:19318"' in config
    assert ("/v1/traces" in config) is traces
    assert ("/v1/logs" in config) is logs
    assert "auth = otelcol.auth.bearer.bridge.handler" in config
    assert "is_secret = true" in config and "nonsensitive" not in config
    assert 'compression = "none"' in config and config.count("enabled = false") == 2
    assert ('otelcol.receiver.otlp "traces"' in config) is traces
    assert ('otelcol.receiver.otlp "logs"' in config) is logs
    assert (
        env["GPUSTACK_TRACE_QUERY_URL"]
        == "https://gpustack-tempo.inference.svc.tenant.test:3200"
    )
    assert env["GPUSTACK_TRACE_QUERY_TLS_DIR"] == "/etc/gpustack/tempo-query-tls"
    if traces:
        assert env["GPUSTACK_TRACE_OTLP_ENDPOINT"] == f"{host}:4317"
        assert env["GPUSTACK_TRACE_INGEST_URL"] == f"https://{host}:4318/v1/traces"
        assert env["GPUSTACK_TRACE_OTLP_TLS_DIR"] == "/etc/gpustack/alloy-tls"
        assert (
            'endpoint = "https://gpustack-tempo.inference.svc.tenant.test:4318"'
            in config
        )
        assert (
            "otelcol.exporter.otlphttp.tempo.input, otelcol.exporter.otlphttp.bridge.input"
            in config
        )
        envoy = _chart_resource(docs, "EnvoyFilter", "gpustack-otel-tracing")
        cluster = envoy["spec"]["configPatches"][0]["patch"]["value"]
        tls = cluster["transport_socket"]["typed_config"]
        assert tls["sni"] == host
        assert "kubernetes://gpustack-alloy-tls-cacert" in str(tls)
        assert "gpustack-tempo-query-tls" not in str(tls)
        assert {i["key"] for i in volumes["alloy-tls"]["secret"]["items"]} == {
            "ca.crt",
            "client.crt",
            "client.key",
        }
    assert ("gpustack-alloy" in names(docs, "Role")) is logs
    assert ("gpustack-alloy" in names(docs, "Deployment")) is logs
    if logs:
        _check_managed_log_reader(docs, host)


def _check_managed_token(pod, main, sidecar, tmp_path):
    assert sidecar["name"] == "managed-alloy"
    assert "--server.http.listen-addr=127.0.0.1:12345" in sidecar["args"]
    assert not sidecar.get("env") and not sidecar.get("envFrom")
    volumes = {v["name"]: v for v in pod["volumes"]}
    assert volumes["managed-token"]["emptyDir"]["medium"] == "Memory"
    for container in main, sidecar:
        mount = next(
            v for v in container["volumeMounts"] if v["name"] == "managed-token"
        )
        assert mount["readOnly"]
    (init,) = pod["initContainers"]
    assert init["name"] == "managed-token"
    assert (
        init["securityContext"]["runAsUser"] == sidecar["securityContext"]["runAsUser"]
    )
    # The actual init script must write one private, newline-free token per Pod.
    target = tmp_path / "managed-token"
    script = init["args"][0].replace("/run/gpustack/logging/managed-token", str(target))
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, check=True
    )
    assert not result.stdout and not result.stderr
    assert target.stat().st_mode & 0o777 == 0o600
    assert (
        len(target.read_bytes()) >= 32
        and target.read_text().strip() == target.read_text()
    )


def _check_managed_log_reader(docs, host):
    reader = _chart_resource(docs, "Deployment", "gpustack-alloy")["spec"]
    assert reader["replicas"] == 1 and reader["strategy"]["type"] == "Recreate"
    assert "managed-token" not in str(reader)
    assert "gpustack-alloy-logs-tls" in str(reader)
    assert "gpustack-alloy-tls" not in str(reader)
    log_env = container_env(docs, "Deployment", "gpustack-alloy")
    assert log_env["GPUSTACK_LOG_OTLP_ENDPOINT"] == f"https://{host}:4319/v1/logs"
    assert log_env["GPUSTACK_MANAGED_LOG_EXPORT"] == "true"
    assert "GPUSTACK_LOG_HIGRESS_SELECTOR" in log_env
    assert "GPUSTACK_LOG_OTLP_AUTHORIZATION" not in log_env
    pipeline = _chart_resource(docs, "ConfigMap", "gpustack-alloy")["data"]
    assert (
        'managed = sys.env("GPUSTACK_MANAGED_LOG_EXPORT") == "true"'
        in pipeline["kubernetes.alloy"]
    )
    common = pipeline["common.alloy"]
    assert common.count("logs = [otelcol.processor.transform.redact.input]") == 3
    assert common.count("logs = [otelcol.exporter.otlphttp.logs.input]") == 1
    assert common.count("enabled = !argument.managed.value") == 2
    assert "auth = argument.auth.value" in common
    assert "headers = argument.headers.value" in common


def test_managed_alloy_separate_tls_identity_and_reuse(tmp_path, monkeypatch):
    from base64 import b64decode
    from cryptography import x509

    args = (
        "--namespace",
        "inference",
        "--set",
        "tracing.managedExport=true,logging.managedExport=true,tracing.tempo.queryTLSSecretName=old-tempo",
    )
    docs = render(*args)
    server = _chart_resource(docs, "StatefulSet", "gpustack-server")
    assert "old-tempo" in str(server)
    trace = _chart_resource(docs, "Secret", "gpustack-alloy-tls")
    logs = _chart_resource(docs, "Secret", "gpustack-alloy-logs-tls")
    assert logs["data"]["ca.crt"] != trace["data"]["ca.crt"]
    for secret in trace, logs:
        data = secret["data"]
        cert = x509.load_pem_x509_certificate(b64decode(data["server.crt"]))
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        assert san.value.get_values_for_type(x509.DNSName) == [
            "gpustack-alloy.inference.svc.cluster.local"
        ]
    assert trace["data"]["tls.crt"] == trace["data"]["client.crt"]
    assert trace["data"]["tls.key"] == trace["data"]["client.key"]

    chart = shutil.copytree(CHART, tmp_path / "chart")
    monkeypatch.setattr(sys.modules[__name__], "CHART", str(chart))
    template = chart / "templates" / "alloy.yaml"
    lookup = 'lookup "v1" "Secret" $.Release.Namespace $name'
    template.write_text(
        template.read_text().replace(lookup, "get $.Values.existing $name")
    )
    existing = {s["metadata"]["name"]: s for s in (trace, logs)}
    fixture = tmp_path / "existing.yaml"
    fixture.write_text(yaml.safe_dump({"existing": existing}))
    reused = render(*args, "-f", str(fixture))
    for name, original in existing.items():
        assert _chart_resource(reused, "Secret", name)["data"] == original["data"]
    assert "Rotate" in render_error(
        *args, "-f", str(fixture), "--set", "clusterDomain=other.net"
    )
    del logs["data"]["client.key"]
    fixture.write_text(yaml.safe_dump({"existing": existing}))
    assert "requires client.key" in render_error(*args, "-f", str(fixture))


@pytest.mark.parametrize(
    "option, server, worker",
    [
        ("", None, "false"),
        (",debug=true", "true", "true"),
        (",debug=false", "false", "false"),
        (",server.environmentConfig.GPUSTACK_DEBUG=true", "true", "false"),
        (",worker.environmentConfig.GPUSTACK_DEBUG=true", None, "true"),
    ],
)
def test_debug_is_optional_on_server_and_defaults_off_on_worker(option, server, worker):
    docs = render("--set", f"worker.enabled=true,tracing.enabled=false{option}")
    server_data = _chart_resource(docs, "ConfigMap", "server-config")["data"]
    worker_data = _chart_resource(docs, "ConfigMap", "worker-config")["data"]
    if server is None:
        assert "GPUSTACK_DEBUG" not in server_data
    else:
        assert server_data["GPUSTACK_DEBUG"] == server
    assert worker_data["GPUSTACK_DEBUG"] == worker


def test_debug_environment_overrides_render_one_key_per_component():
    # A YAML loader silently discards duplicate keys, so check the manifests.
    output = subprocess.check_output(
        [
            HELM,
            "template",
            "gpustack",
            CHART,
            *BASE,
            "--show-only",
            "templates/server-config.yaml",
            "--show-only",
            "templates/worker-config.yaml",
            "--set",
            "worker.enabled=true,tracing.enabled=false,debug=true,"
            "server.environmentConfig.GPUSTACK_DEBUG=false,"
            "worker.environmentConfig.GPUSTACK_DEBUG=false",
        ],
        text=True,
        timeout=300,
    )
    assert output.count("GPUSTACK_DEBUG:") == 2
    assert output.count('GPUSTACK_DEBUG: "false"') == 2


def test_settings_freeze_and_unfreeze_roll_server_pods():
    key = "GPUSTACK_SYSTEM_SETTINGS_READ_ONLY"
    checksums = []
    for value in (None, "true", "false"):
        options = "tracing.enabled=false"
        if value:
            options += f",server.environmentConfig.{key}={value}"
        docs = render("--set", options)
        config = _chart_resource(docs, "ConfigMap", "server-config")
        assert config["data"].get(key) == value
        server = _chart_resource(docs, "StatefulSet", "gpustack-server")
        pod = server["spec"]["template"]
        checksums.append(pod["metadata"]["annotations"]["checksum/server-config"])

    assert len(set(checksums)) == 3


def test_settings_registry_and_ingress_url_remain_deployment_inputs():
    docs = render(
        "--set",
        "tracing.enabled=false,global.hub=mirror.example.com,"
        "server.ingress.hostname=gpustack.example.com",
    )
    env = container_env(docs, "StatefulSet", "gpustack-server")
    assert env["GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY"] == "mirror.example.com"
    data = _chart_resource(docs, "ConfigMap", "server-config")["data"]
    assert data["GPUSTACK_SERVER_EXTERNAL_URL"] == "http://gpustack.example.com"


def test_settings_key_secret_is_server_only():
    docs = render(
        "--set",
        "worker.enabled=true,server.usageIngest.enabled=true,"
        "server.externalDatabaseURL=postgresql://db/gpu,server.settingsKeySecretName=offline-key,"
        "logging.managedExport=true,tracing.enabled=false,server.environmentConfig.GPUSTACK_RUN_DIR=/opt/runtime",
    )
    server = _chart_resource(docs, "StatefulSet", "gpustack-server")
    main, sidecar = server["spec"]["template"]["spec"]["containers"]
    key = "GPUSTACK_SYSTEM_SETTINGS_KEY"
    assert next(e for e in main["env"] if e["name"] == key) == {
        "name": key,
        "valueFrom": {"secretKeyRef": {"name": "offline-key", "key": key}},
    }
    assert "/opt/runtime/logging/managed-token" in str(main)
    assert "offline-key" not in str(sidecar)
    assert "gpustack-usage-ingest" in names(docs, "Deployment")
    assert "gpustack-tempo" not in names(docs, "Deployment")
    for doc in docs:
        if doc is not server:
            assert "offline-key" not in str(doc) and key not in str(doc)


@pytest.mark.parametrize("field", ["server", "worker"])
def test_settings_key_cannot_be_written_to_a_configmap(field):
    error = render_error(
        "--set-string",
        f"{field}.environmentConfig.GPUSTACK_SYSTEM_SETTINGS_KEY=never-print-this",
    )
    assert "server.settingsKeySecretName" in error and "never-print-this" not in error


@pytest.mark.parametrize(
    "options, reason",
    [
        (
            "logging.managedExport=true,logging.endpoint=https://logs/v1/logs",
            "logging.managedExport",
        ),
        (
            "logging.managedExport=true,logging.caSecret.name=direct",
            "logging.managedExport",
        ),
        (
            "logging.managedExport=true,logging.authorizationSecret.name=direct",
            "logging.managedExport",
        ),
        ("logging.managedExport=true,logging.redactPatterns={a*}", "must not match"),
        ("tracing.managedExport=true,tracing.enabled=false", "built-in Tempo"),
        (
            "server.environmentConfig.GPUSTACK_MANAGED_LOG_EXPORT=true",
            "environmentConfig",
        ),
        ("tracing.managedExport=true,tracing.endpoint=external:4317", "built-in Tempo"),
        (
            "tracing.managedExport=true,tracing.advertiseEndpoint=external:4317",
            "built-in Tempo",
        ),
        (
            "tracing.managedExport=true,higress-core.global.enableIstioAPI=false",
            "enableIstioAPI",
        ),
        (
            "tracing.managedExport=true,server.environmentConfig.GPUSTACK_TRACE_OTLP_ENDPOINT=direct:4317",
            "environmentConfig",
        ),
    ],
)
def test_managed_export_rejects_conflicting_sources(options, reason):
    assert reason in render_error("--set", options)


@pytest.mark.parametrize("signal", ["logging", "tracing"])
def test_managed_export_needs_server_and_boolean(signal):
    assert "requires server.enabled" in render_error(
        *WORKER_ONLY, *SERVER_AND_TOKEN, "--set", f"{signal}.managedExport=true"
    )
    assert "must be a boolean" in render_error(
        "--set-string", f"{signal}.managedExport=false"
    )


def test_managed_and_direct_can_select_different_signals():
    docs = render("--set", "logging.managedExport=true,tracing.endpoint=direct:4317")
    env = container_env(docs, "StatefulSet", "gpustack-server")
    assert env["GPUSTACK_TRACE_OTLP_ENDPOINT"] == "direct:4317"
    assert "gpustack-alloy-tls" not in names(docs, "Secret")
    docs = render(
        "--set", "tracing.managedExport=true,logging.endpoint=https://direct/v1/logs"
    )
    env = container_env(docs, "Deployment", "gpustack-alloy")
    assert env["GPUSTACK_LOG_OTLP_ENDPOINT"] == "https://direct/v1/logs"
    assert "gpustack-alloy-logs-tls" not in names(docs, "Secret")


@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize("claim_name", ["", "trace-data"])
def test_bundled_tempo_uses_a_dedicated_workload_and_storage(replicas, claim_name):
    docs = render(
        "--namespace",
        "inference",
        "--set",
        f"server.replicas={replicas},tracing.tempo.retention=12h,"
        "tracing.advertiseEndpoint=trace.example:4317,server.dataVolume.hostPath=/srv/gpustack",
        "--set-string",
        "server.externalDatabaseURL=postgresql://database.example/db",
        "--set-string",
        f"tracing.tempo.existingClaim={claim_name}",
    )
    tempo = {
        doc["kind"]: doc for doc in docs if doc["metadata"]["name"] == "gpustack-tempo"
    }
    assert set(tempo) == {"Service", "Deployment", "ConfigMap"}
    config = yaml.safe_load(tempo["ConfigMap"]["data"]["config.yaml"])
    assert config["compactor"]["compaction"] == {"block_retention": "12h"}
    assert config["storage"]["trace"]["wal"]["path"] == "/var/tempo/wal"
    assert config["storage"]["trace"]["local"]["path"] == "/var/tempo/blocks"
    assert config["server"]["http_listen_port"] == 3200
    tls_dir = "/etc/gpustack/tempo-query-tls"
    assert config["server"]["http_tls_config"] == {
        "cert_file": f"{tls_dir}/server.crt",
        "key_file": f"{tls_dir}/server.key",
        "client_ca_file": f"{tls_dir}/ca.crt",
        "client_auth_type": "RequireAndVerifyClientCert",
    }
    assert config["internal_server"] == {"enable": True, "http_listen_port": 3201}
    service = tempo["Service"]["spec"]
    deployment = tempo["Deployment"]["spec"]
    template = deployment["template"]
    assert deployment["replicas"] == 1
    assert deployment["strategy"] == {"type": "Recreate"}
    assert service["type"] == "ClusterIP"
    assert service["selector"] == deployment["selector"]["matchLabels"]
    assert (
        service["selector"]
        == template["metadata"]["labels"]
        == {"app": "gpustack-tempo"}
    )
    assert [(p["name"], p["port"], p["targetPort"]) for p in service["ports"]] == [
        ("otlp-http", 4318, "otlp-http"),
        ("otlp-grpc", 4317, "otlp-grpc"),
        ("https", 3200, "https"),
    ]
    pod = template["spec"]
    assert pod["securityContext"] == {
        "runAsNonRoot": True,
        "runAsUser": 10001,
        "runAsGroup": 10001,
        "fsGroup": 10001,
    }
    (container,) = pod["containers"]
    assert container["image"] == "docker.io/gpustack/mirrored-tempo:2.10.10"
    assert "command" not in container
    assert container["args"] == ["-config.file=/etc/tempo/config.yaml"]
    assert container["readinessProbe"]["httpGet"] == {
        "path": "/ready",
        "port": "readiness",
    }
    assert {p["name"]: p["containerPort"] for p in container["ports"]} == {
        "otlp-http": 4318,
        "otlp-grpc": 4317,
        "https": 3200,
        "readiness": 3201,
    }
    mounts = {v["name"]: v for v in container["volumeMounts"]}
    volumes = {v["name"]: v for v in pod["volumes"]}
    assert mounts["tempo-config"]["mountPath"] == "/etc/tempo"
    assert volumes["tempo-config"]["configMap"] == {"name": "gpustack-tempo"}
    assert mounts["tempo-data"]["mountPath"] == "/var/tempo"
    assert volumes["tempo-data"] == {
        "name": "tempo-data",
        **(
            {"persistentVolumeClaim": {"claimName": claim_name}}
            if claim_name
            else {"emptyDir": {}}
        ),
    }
    assert not names(docs, "PersistentVolumeClaim")
    assert mounts["tempo-query-tls"]["mountPath"] == tls_dir
    assert {item["key"] for item in volumes["tempo-query-tls"]["secret"]["items"]} == {
        "ca.crt",
        "server.crt",
        "server.key",
    }

    tls_secret = next(
        doc
        for doc in docs
        if doc["kind"] == "Secret"
        and doc["metadata"]["name"] == "gpustack-tempo-query-tls"
    )
    assert tls_secret["metadata"]["namespace"] == "inference"
    assert set(tls_secret["data"]) == {
        "tls.crt",
        "tls.key",
        "ca.crt",
        "server.crt",
        "server.key",
        "client.crt",
        "client.key",
    }
    server_workload = next(
        doc
        for doc in docs
        if doc["kind"] == "StatefulSet" and doc["metadata"]["name"] == "gpustack-server"
    )
    assert server_workload["spec"]["replicas"] == replicas
    server_pod = server_workload["spec"]["template"]["spec"]
    (server_container,) = server_pod["containers"]
    assert {"mountPath": tls_dir, "name": "tempo-query-tls", "readOnly": True} in (
        server_container["volumeMounts"]
    )
    server_tls = next(
        v["secret"] for v in server_pod["volumes"] if v["name"] == "tempo-query-tls"
    )
    assert (
        server_tls["secretName"] == volumes["tempo-query-tls"]["secret"]["secretName"]
    )
    assert {item["key"] for item in server_tls["items"]} == {
        "ca.crt",
        "client.crt",
        "client.key",
    }
    server = container_env(docs, "StatefulSet", "gpustack-server")
    assert not any(name.startswith("GPUSTACK_BUILTIN_TEMPO_") for name in server)
    assert server["GPUSTACK_TRACE_ADVERTISE_ENDPOINT"] == "trace.example:4317"
    assert (
        server["GPUSTACK_TRACE_OTLP_ENDPOINT"]
        == "gpustack-tempo.inference.svc.cluster.local:4317"
    )
    assert (
        server["GPUSTACK_TRACE_QUERY_URL"]
        == "https://gpustack-tempo.inference.svc.cluster.local:3200"
    )
    assert server["GPUSTACK_TRACE_QUERY_TLS_DIR"] == tls_dir


@pytest.mark.parametrize(
    "value,expected",
    [
        ("", "168h"),
        ("7days", "168h"),
        ("-1h", "168h"),
        ("0s", "168h"),
        (".1ns", "168h"),
        ("9223372036854775808ns", "168h"),
        ("+1h30.5m", "+1h30.5m"),
        ("1ns", "1ns"),
        ("9223372036854775807ns", "9223372036854775807ns"),
    ],
)
def test_bundled_tempo_retention_requires_a_positive_go_duration(value, expected):
    docs = render("--set-string", f"tracing.tempo.retention={value}")
    config = next(
        yaml.safe_load(doc["data"]["config.yaml"])
        for doc in docs
        if doc["kind"] == "ConfigMap" and doc["metadata"]["name"] == "gpustack-tempo"
    )
    assert config["compactor"]["compaction"]["block_retention"] == expected


def test_bundled_tempo_can_mount_an_existing_query_tls_secret():
    name = "tempo-tls"
    docs = render("--set-string", f"tracing.tempo.queryTLSSecretName={name}")
    assert name not in names(docs, "Secret")
    assert "gpustack-tempo-query-tls" not in names(docs, "Secret")
    mounts = {
        doc["kind"]: next(
            v["secret"]
            for v in doc["spec"]["template"]["spec"]["volumes"]
            if v["name"] == "tempo-query-tls"
        )
        for doc in docs
        if (doc["kind"], doc["metadata"]["name"])
        in {("StatefulSet", "gpustack-server"), ("Deployment", "gpustack-tempo")}
    }
    assert {kind: secret["secretName"] for kind, secret in mounts.items()} == {
        "Deployment": name,
        "StatefulSet": name,
    }


@pytest.mark.parametrize(
    "invalid_key,empty_value",
    [
        (None, False),
        ("client.crt", False),
        ("client.crt", True),
        ("client.key", False),
        ("client.key", True),
    ],
)
def test_bundled_tempo_reuses_chart_managed_tls_secret(
    monkeypatch, tmp_path, invalid_key, empty_value
):
    chart = shutil.copytree(CHART, tmp_path / "chart")
    monkeypatch.setattr(sys.modules[__name__], "CHART", str(chart))
    template = chart / "templates" / "tempo.yaml"
    # Exercise the real template offline with a fixture in place of the cluster lookup.
    lookup = 'lookup "v1" "Secret" .Release.Namespace $secretName'
    source = template.read_text()
    assert lookup in source
    template.write_text(source.replace(lookup, ".Values.testExistingTempoSecret"))
    data = {
        "ca.crt": "Y2E=",
        "server.crt": "c2VydmVy",
        "server.key": "c2VydmVyLWtleQ==",
        "client.crt": "Y2xpZW50",
        "client.key": "Y2xpZW50LWtleQ==",
    }
    if invalid_key and empty_value:
        data[invalid_key] = ""
    elif invalid_key:
        del data[invalid_key]
    args = (
        "--namespace",
        "inference",
        "--show-only",
        "templates/tempo.yaml",
        "--set-json",
        f"testExistingTempoSecret={json.dumps({'data': data})}",
    )
    if invalid_key:
        assert (
            "Tempo TLS Secret inference/gpustack-tempo-query-tls "
            f"requires a non-empty {invalid_key}" in render_error(*args)
        )
        return
    secret = next(doc for doc in render(*args) if doc["kind"] == "Secret")
    assert secret["data"] == {
        **data,
        "tls.crt": data["client.crt"],
        "tls.key": data["client.key"],
    }


def test_external_query_url_does_not_use_the_bundled_tempo_client_credentials():
    docs = render("--set-string", "tracing.queryURL=https://tempo.example")
    server = container_env(docs, "StatefulSet", "gpustack-server")
    assert server["GPUSTACK_TRACE_QUERY_URL"] == "https://tempo.example"
    assert "GPUSTACK_TRACE_QUERY_TLS_DIR" not in server
    assert "gpustack-tempo-query-tls" in names(docs, "Secret")
    tempo = next(
        doc
        for doc in docs
        if doc["kind"] == "Deployment" and doc["metadata"]["name"] == "gpustack-tempo"
    )
    assert "tempo-query-tls" in {
        vol["name"] for vol in tempo["spec"]["template"]["spec"]["volumes"]
    }


@pytest.mark.parametrize("auth_secret", ["", "logs-auth"])
def test_logging_references_existing_secrets(auth_secret):
    docs = render(
        "--set",
        f"logging.authorizationSecret.name={auth_secret},logging.caSecret.name=logs-ca",
        "--set-string",
        "logging.endpoint=https://collector:4318/v1/logs",
    )
    assert "logs-auth" not in names(docs, "Secret")
    server = container_env(docs, "StatefulSet", "gpustack-server")
    assert "GPUSTACK_LOG_OTLP_AUTHORIZATION" not in server
    assert "GPUSTACK_LOG_OTLP_CA_FILE" not in server
    alloy = next(
        doc
        for doc in docs
        if doc["kind"] == "Deployment" and doc["metadata"]["name"] == "gpustack-alloy"
    )
    pod = alloy["spec"]["template"]["spec"]
    env = {entry["name"]: entry for entry in pod["containers"][0]["env"]}
    if auth_secret:
        assert env["GPUSTACK_LOG_OTLP_AUTHORIZATION"]["valueFrom"]["secretKeyRef"] == {
            "name": auth_secret,
            "key": "authorization",
        }
    else:
        assert "GPUSTACK_LOG_OTLP_AUTHORIZATION" not in env
    ca = next(
        volume["secret"]
        for volume in pod["volumes"]
        if volume["name"] == "gpustack-otel-ca"
    )
    assert ca == {
        "secretName": "logs-ca",
        "items": [{"key": "ca.crt", "path": "ca.crt"}],
    }


def test_bundled_alloy_uses_the_upstream_entrypoint_and_chart_pipeline():
    docs = render(
        "--set-string",
        "logging.endpoint=http://collector:4318/v1/logs",
        "--set-string",
        "global.hub=mirror.example.com",
    )
    resources = {
        doc["kind"]: doc for doc in docs if doc["metadata"]["name"] == "gpustack-alloy"
    }
    config = resources["ConfigMap"]["data"]
    assert set(config) == {"common.alloy", "kubernetes.alloy"}
    for name, contents in config.items():
        assert contents == (CHART_DIR / "files" / "alloy" / name).read_text()
    assert '/etc/gpustack/logging/common.alloy' in config["kubernetes.alloy"]
    pod = resources["Deployment"]["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    assert container["image"] == "mirror.example.com/gpustack/mirrored-alloy:v1.22.0"
    assert "command" not in container
    assert container["args"] == [
        "run",
        "--disable-reporting",
        "--storage.path=/var/lib/alloy",
        "/etc/gpustack/logging/kubernetes.alloy",
    ]
    assert pod["securityContext"] == {
        "runAsUser": 473,
        "runAsGroup": 473,
        "fsGroup": 473,
        "runAsNonRoot": True,
    }
    assert {"name": "alloy-state", "mountPath": "/var/lib/alloy"} in container[
        "volumeMounts"
    ]
    assert {
        "name": "alloy-config",
        "mountPath": "/etc/gpustack/logging",
        "readOnly": True,
    } in container["volumeMounts"]
    assert {"name": "alloy-config", "configMap": {"name": "gpustack-alloy"}} in pod[
        "volumes"
    ]
    assert {"name": "alloy-state", "emptyDir": {}} in pod["volumes"]


@pytest.mark.parametrize(
    "patterns",
    [[], [r"\b1[3-9][0-9]{9}\b", r'(?i)"email"\s*:', r"\Q$(POD_NAMESPACE)\E"]],
)
def test_logging_redaction_patterns_reach_alloy(patterns):
    docs = render(
        "--set-string",
        "logging.endpoint=http://collector:4318/v1/logs",
        "--set-json",
        f"logging.redactPatterns={json.dumps(patterns)}",
    )
    alloy = container_env(docs, "Deployment", "gpustack-alloy")
    value = alloy["GPUSTACK_LOG_REDACT_PATTERNS"]
    assert "$(POD_NAMESPACE)" not in value
    assert json.loads(value) == patterns


@pytest.mark.parametrize("invalid", ["", 1, "[", r"(x)\1"])
def test_logging_rejects_invalid_redaction_pattern(invalid):
    error = render_error(
        "--set-string",
        "logging.endpoint=http://collector:4318/v1/logs",
        "--set-json",
        f"logging.redactPatterns={json.dumps(['valid', invalid])}",
    )
    assert "logging.redactPatterns[1] must be a non-empty RE2 expression" in error


@pytest.mark.parametrize("pattern", ["foo|", "(?:)", "a*", r"\B"])
def test_logging_rejects_redaction_patterns_that_match_the_empty_string(pattern):
    patterns = [r"\btoken\b", pattern]
    error = render_error(
        "--set-string",
        "logging.endpoint=http://collector:4318/v1/logs",
        "--set-json",
        f"logging.redactPatterns={json.dumps(patterns)}",
    )
    assert "logging.redactPatterns[1] must not match the empty string" in error


def test_legacy_higress_log_collection_values_do_not_mount_host_logs():
    docs = render(
        "--is-upgrade",
        "--set",
        "logging.higress.mode=nodeCollector",
        "--set-string",
        "logging.endpoint=https://collector:4318/v1/logs",
    )
    obsolete = "gpustack-higress-log-collector"
    assert obsolete not in names(docs, "DaemonSet")
    assert obsolete not in names(docs, "ConfigMap")
    for doc in docs:
        if doc["kind"] in {"Deployment", "DaemonSet", "StatefulSet"}:
            volumes = doc["spec"]["template"]["spec"].get("volumes", [])
            assert all(
                not volume.get("hostPath", {})
                .get("path", "")
                .startswith(("/var/log/pods", "/var/log/containers"))
                for volume in volumes
            )


@pytest.mark.parametrize("kind", ["Deployment", "DaemonSet"])
@pytest.mark.parametrize(
    "logs,traces", [(False, False), (False, True), (True, False), (True, True)]
)
def test_bundled_higress_uses_stdout_and_shared_alloy(kind, logs, traces):
    docs = render(
        "--namespace",
        "inference",
        "--set",
        f"higress-core.gateway.kind={kind},higress-core.gateway.name=edge",
        "--set",
        f"tracing.enabled={str(traces).lower()}",
        "--set-string",
        f"logging.endpoint={'https://otel:4318/v1/logs' if logs else ''}",
    )
    (gateway,) = (
        doc for doc in docs if doc["kind"] == kind and doc["metadata"]["name"] == "edge"
    )
    template = gateway["spec"]["template"]
    assert [entry["name"] for entry in template["spec"]["containers"]] == [
        "higress-gateway"
    ]
    labels = template["metadata"]["labels"]
    assert labels.get("gpustack.ai/log-source") == "higress"
    assert "gpustack.ai/log-release" not in labels

    (higress_config,) = (
        doc for doc in docs if doc["metadata"]["name"] == "higress-config"
    )
    mesh = yaml.safe_load(higress_config["data"]["mesh"])
    assert mesh["accessLogFile"] == "/dev/stdout"
    assert mesh["accessLogEncoding"] == "JSON"
    fields = json.loads(mesh["accessLogFormat"])
    assert fields["trace_id"] == "%REQ(X-B3-TRACEID)%"
    assert fields["traceparent"] == "%REQ(TRACEPARENT):55%"
    assert fields["path"] == "%REQ(X-ENVOY-ORIGINAL-PATH?:PATH)%"
    assert fields["request_id"] == "%REQ(X-REQUEST-ID)%"
    assert "GPUSTACK_HELM_HIGRESS_LOG_FORMAT" not in container_env(
        docs, "StatefulSet", "gpustack-server"
    )
    assert "gpustack-higress-file-log" not in names(docs, "EnvoyFilter")
    assert ("gpustack-alloy" in names(docs, "Deployment")) is logs
    if not logs:
        return
    alloy = next(
        doc
        for doc in docs
        if doc["kind"] == "Deployment" and doc["metadata"]["name"] == "gpustack-alloy"
    )
    assert alloy["spec"]["replicas"] == 1
    assert alloy["spec"]["strategy"]["type"] == "Recreate"
    alloy_pod = alloy["spec"]["template"]["spec"]
    assert alloy_pod["serviceAccountName"] == "gpustack-alloy"
    assert (
        container_env(docs, "Deployment", "gpustack-alloy")[
            "GPUSTACK_LOG_HIGRESS_SELECTOR"
        ]
        == "edge;inference-edge"
    )
    assert all("hostPath" not in volume for volume in alloy_pod["volumes"])
    role = next(
        doc
        for doc in docs
        if doc["kind"] == "Role" and doc["metadata"]["name"] == "gpustack-alloy"
    )
    assert role["metadata"]["namespace"] == "inference"
    assert {resource for rule in role["rules"] for resource in rule["resources"]} == {
        "pods",
        "pods/log",
    }
    assert "gpustack-alloy" not in names(docs, "ClusterRole")


def test_bundled_higress_log_format_survives_worker_values_upgrade():
    def get_mesh(docs):
        return next(
            doc["data"]["mesh"]
            for doc in docs
            if doc["metadata"]["name"] == "higress-config"
        )

    options = ("--set-string", "logging.endpoint=http://otel:4318/v1/logs")
    before = get_mesh(render(*options))
    after = get_mesh(render(*options, "--set-string", "worker.nodeSelector.zone=other"))
    assert before == after
    assert yaml.safe_load(after)["accessLogEncoding"] == "JSON"


def test_existing_gateway_agent_can_disable_only_gateway_collection():
    docs = render(
        "--set",
        "worker.enabled=true,logging.higress.enabled=false,"
        "logging.endpoint=http://otel:4318/v1/logs",
    )
    assert "GPUSTACK_LOG_HIGRESS_SELECTOR" not in container_env(
        docs, "Deployment", "gpustack-alloy"
    )
    assert "gpustack-alloy" in names(docs, "Deployment")
    for kind, name in (
        ("StatefulSet", "gpustack-server"),
        ("DaemonSet", "gpustack-worker"),
    ):
        assert container_env(docs, kind, name)["GPUSTACK_LOG_POD_RELEASE"] == "gpustack"


def test_bundled_higress_tracing_preserves_custom_stdout_format():
    docs = render(
        "--set",
        "tracing.endpoint=otel:4317,logging.endpoint=http://otel:4318/v1/logs,"
        "logging.higress.enabled=false,higress-core.meshConfig.accessLogEncoding=TEXT",
        "--set-string",
        "higress-core.meshConfig.accessLogFormat=%REQ(:METHOD)%",
    )
    higress_config = next(
        doc for doc in docs if doc["metadata"]["name"] == "higress-config"
    )
    mesh = yaml.safe_load(higress_config["data"]["mesh"])
    assert mesh["accessLogFormat"] == "%REQ(:METHOD)%"
    assert mesh["accessLogEncoding"] == "TEXT"
    assert "GPUSTACK_HELM_HIGRESS_LOG_FORMAT" not in container_env(
        docs, "StatefulSet", "gpustack-server"
    )


@pytest.mark.parametrize(
    "encoding,access_log_format",
    [
        ("JSON", '{"path":"%REQ(:PATH)%","request_id":"%REQ(X-REQUEST-ID)%"}'),
        ("TEXT", '{"path":"%REQ(:PATH)%","request_id":"%REQ(X-REQUEST-ID)%"}'),
        (
            "TEXT",
            '{"path":"%REQ(:PATH)%","request_id":"%REQ(X-REQUEST-ID)%",'
            '"response_code":%RESPONSE_CODE%}',
        ),
    ],
)
def test_bundled_higress_log_collection_preserves_custom_format(
    encoding, access_log_format
):
    docs = render(
        "--set",
        "logging.endpoint=http://otel:4318/v1/logs,"
        f"higress-core.meshConfig.accessLogEncoding={encoding}",
        "--set-literal",
        f"higress-core.meshConfig.accessLogFormat={access_log_format}",
    )
    configmap = next(doc for doc in docs if doc["metadata"]["name"] == "higress-config")
    mesh = yaml.safe_load(configmap["data"]["mesh"])
    assert mesh["accessLogEncoding"] == encoding
    assert mesh["accessLogFormat"] == access_log_format
    assert "GPUSTACK_HELM_HIGRESS_LOG_FORMAT" not in container_env(
        docs, "StatefulSet", "gpustack-server"
    )


@pytest.mark.parametrize(
    "setting,containers",
    [
        ("higress-core.global.enableIstioAPI=false", {"higress-gateway"}),
        ("higress-core.global.o11y.enabled=true", {"higress-gateway", "promtail"}),
    ],
)
def test_higress_logs_keep_existing_gateway_pod_layout(setting, containers):
    docs = render(
        "--set",
        f"{setting},logging.endpoint=http://otel:4318/v1/logs",
    )
    gateway = next(
        doc
        for doc in docs
        if doc["kind"] == "Deployment" and doc["metadata"]["name"] == "higress-gateway"
    )
    pod = gateway["spec"]["template"]["spec"]
    assert {container["name"] for container in pod["containers"]} == containers
    assert "automountServiceAccountToken" not in pod
    assert "gpustack-higress-file-log" not in names(docs, "EnvoyFilter")
    assert (
        container_env(docs, "StatefulSet", "gpustack-server")[
            "GPUSTACK_LOG_OTLP_ENDPOINT"
        ]
        == "http://otel:4318/v1/logs"
    )


@pytest.mark.parametrize(
    "endpoint",
    ["collector.monitoring.svc:4317", "10.32.1.2:4317", "[fd00::7]:4317", None, ""],
)
def test_bundled_higress_tracing_matches_embedded_settings(endpoint):
    setting = (
        f"tracing.endpoint={endpoint}"
        if endpoint is not None
        else "logging.endpoint=http://collector:4318/v1/logs"
    )
    docs = render(
        "--namespace",
        "inference",
        "--set",
        f"higress-core.gateway.name=edge,tracing.enabled={str(endpoint is not None).lower()}",
        "--set-string",
        setting,
    )
    effective_endpoint = (
        "gpustack-tempo.inference.svc.cluster.local:4317"
        if endpoint == ""
        else endpoint
    )
    expected = get_ingress_tracing_envoyfilter(
        "gpustack-otel-tracing",
        "inference",
        effective_endpoint,
    )
    tracing = next(
        doc
        for doc in docs
        if doc["kind"] == "EnvoyFilter"
        and doc["metadata"]["name"] == "gpustack-otel-tracing"
    )
    if endpoint == "":
        cluster = next(
            p["patch"]["value"]
            for p in tracing["spec"]["configPatches"]
            if p["applyTo"] == "CLUSTER"
        )
        tls = cluster.pop("transport_socket")["typed_config"]
        assert tls["sni"] == "gpustack-tempo.inference.svc.cluster.local"
        context = tls["common_tls_context"]
        assert context["tls_certificate_sds_secret_configs"] == [
            {
                "name": "kubernetes://gpustack-tempo-query-tls",
                "sds_config": {"ads": {}, "resource_api_version": "V3"},
            }
        ]
        validation = context["combined_validation_context"]
        assert validation["default_validation_context"][
            "match_typed_subject_alt_names"
        ] == [
            {
                "san_type": "DNS",
                "matcher": {"exact": "gpustack-tempo.inference.svc.cluster.local"},
            }
        ]
        assert validation["validation_context_sds_secret_config"] == {
            "name": "kubernetes://gpustack-tempo-query-tls-cacert",
            "sds_config": {"ads": {}, "resource_api_version": "V3"},
        }
    assert (
        tracing["spec"]["configPatches"]
        == expected.model_dump(by_alias=True, mode="json", exclude_none=True)["spec"][
            "configPatches"
        ]
    )
    gateway = next(
        doc
        for doc in docs
        if doc["kind"] == "Deployment" and doc["metadata"]["name"] == "edge"
    )
    assert (
        tracing["spec"]["workloadSelector"]["labels"]
        == gateway["spec"]["selector"]["matchLabels"]
    )


def test_existing_gateway_and_worker_only_telemetry():
    endpoint = "collector.monitoring.svc:4317"
    settings = (
        "--set-string",
        "logging.endpoint=http://collector:4318/v1/logs",
        "--set-string",
        f"tracing.endpoint={endpoint}",
    )
    docs = render(
        "--set", "higress-core.enabled=false,gateway.namespace=gateway", *settings
    )
    server = container_env(docs, "StatefulSet", "gpustack-server")
    assert server["GPUSTACK_TRACE_OTLP_ENDPOINT"] == endpoint
    assert server["GPUSTACK_GATEWAY_NAMESPACE"] == "gateway"
    assert "gpustack-otel-tracing" not in names(docs, "EnvoyFilter")
    assert "GPUSTACK_LOG_HIGRESS_SELECTOR" not in container_env(
        docs, "Deployment", "gpustack-alloy"
    )
    assert "gpustack-higress-file-log" not in names(docs, "EnvoyFilter")
    assert "gpustack-higress-collector" not in names(docs, "ConfigMap")
    assert "gpustack-tempo" not in names(docs, "Service")
    docs = render(*WORKER_ONLY, *SERVER_AND_TOKEN, *settings)
    assert (
        container_env(docs, "DaemonSet", "gpustack-worker")[
            "GPUSTACK_TRACE_OTLP_ENDPOINT"
        ]
        == endpoint
    )
    assert "gpustack-otel-tracing" not in names(docs, "EnvoyFilter")
    assert "gpustack-higress-log-collector" not in names(docs, "DaemonSet")
    assert "gpustack-higress-file-log" not in names(docs, "EnvoyFilter")
    assert "gpustack-higress-collector" not in names(docs, "ConfigMap")
    assert "gpustack-tempo" not in names(docs, "Service")


def test_worker_only_without_a_trace_endpoint_has_no_tempo():
    docs = render(*WORKER_ONLY, *SERVER_AND_TOKEN)
    worker = container_env(docs, "DaemonSet", "gpustack-worker")
    assert "GPUSTACK_TRACE_OTLP_ENDPOINT" not in worker
    for kind in ("Deployment", "Service", "ConfigMap"):
        assert "gpustack-tempo" not in names(docs, kind)
    assert "gpustack-tempo-query-tls" not in names(docs, "Secret")


def test_builtin_tracing_does_not_require_the_higress_istio_api():
    docs = render("--set", "higress-core.global.enableIstioAPI=false")
    assert "gpustack-otel-tracing" not in names(docs, "EnvoyFilter")
    assert "gpustack-tempo" in names(docs, "Service")
    server = container_env(docs, "StatefulSet", "gpustack-server")
    assert server["GPUSTACK_TRACE_OTLP_ENDPOINT"] == (
        "gpustack-tempo.default.svc.cluster.local:4317"
    )


@pytest.mark.parametrize(
    "settings,message",
    [
        (
            "logging.endpoint=http://logs/v1/logs,logging.authorizationSecret.name=logs-auth",
            "require an HTTPS",
        ),
        ("logging.endpoint=https://user:password@logs/v1/logs", "without credentials"),
        ("tracing.endpoint=https://collector:4317", "OTLP/gRPC host:port"),
        ("tracing.endpoint=collector:65536", "OTLP/gRPC host:port"),
        ("tracing.advertiseEndpoint=collector:0", "tracing.advertiseEndpoint"),
        (
            "tracing.endpoint=collector:4317,higress-core.global.enableIstioAPI=false",
            "global.enableIstioAPI",
        ),
    ],
)
def test_invalid_telemetry_settings_are_rejected(settings, message):
    assert message in render_error("--set", settings)


class TestServerOnly:
    """The default: a control plane and no workers."""

    def test_deploys_server_without_worker_or_operator(self):
        docs = render()
        assert "gpustack-server" in names(docs, "StatefulSet")
        assert names(docs, "DaemonSet") == set()
        # The operator sub-chart is gated on worker.enabled; losing that
        # condition would silently add it, Kueue, NFD and the CSI drivers to
        # every server-only release.
        assert not [d for d in docs if "operator" in d["metadata"]["name"]]
        assert not [d for d in docs if "kueue" in d["metadata"]["name"].lower()]

    def test_no_registration_token_secret(self):
        # Nothing registers, so no token is minted.
        docs = render()
        assert "registration-token" not in names(docs, "Secret")
        server = _chart_resource(docs, "StatefulSet", "gpustack-server")
        refs = [
            source["secretRef"]["name"]
            for source in server["spec"]["template"]["spec"]["containers"][0].get(
                "envFrom", []
            )
            if "secretRef" in source
        ]
        assert "registration-token" not in refs

    def test_explicit_registration_token_creates_secret_and_mounts_on_server(self):
        from base64 import b64decode

        docs = render("--set", "registrationToken=preset-control-token")
        secret = _chart_resource(docs, "Secret", "registration-token")
        assert (
            b64decode(secret["data"]["GPUSTACK_TOKEN"]).decode()
            == "preset-control-token"
        )
        server = _chart_resource(docs, "StatefulSet", "gpustack-server")
        refs = [
            source["secretRef"]["name"]
            for source in server["spec"]["template"]["spec"]["containers"][0].get(
                "envFrom", []
            )
            if "secretRef" in source
        ]
        assert "registration-token" in refs

    @pytest.mark.parametrize("worker_enabled", ["true", "false"])
    def test_stored_token_survives_a_changed_registration_token(
        self, tmp_path, worker_enabled
    ):
        """The server keeps the token it created its default cluster with, so an
        upgrade must not hand workers a different one."""
        from base64 import b64decode, b64encode

        # `helm template` has no cluster to look the Secret up in.
        chart = tmp_path / "gpustack-chart"
        shutil.copytree(CHART, chart)
        template = chart / "templates" / "registration-token.yaml"
        source = template.read_text()
        lookup = (
            'lookup "v1" "Secret" .Release.Namespace '
            '(include "gpustack.registrationTokenSecretName" .)'
        )
        assert source.count(lookup) == 1
        stored = b64encode(b"stored-token").decode()
        template.write_text(
            source.replace(lookup, f'dict "data" (dict "GPUSTACK_TOKEN" "{stored}")')
        )

        result = subprocess.run(
            [
                HELM,
                "template",
                "gpustack",
                str(chart),
                *BASE,
                "--set",
                f"worker.enabled={worker_enabled},registrationToken=changed-token",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr
        docs = [doc for doc in yaml.safe_load_all(result.stdout) if doc]
        secret = _chart_resource(docs, "Secret", "registration-token")
        assert b64decode(secret["data"]["GPUSTACK_TOKEN"]) == b"stored-token"


def _cpu_millis(quantity: str) -> int:
    """Whole millicores in a Kubernetes CPU quantity, e.g. "2" or "500m"."""
    if quantity.endswith("m"):
        return int(quantity[:-1])
    return round(float(quantity) * 1000)


def _memory_mi(quantity: str) -> int:
    """Whole mebibytes in a Kubernetes memory quantity, e.g. "1024Mi" or "1Gi"."""
    if quantity.endswith("Gi"):
        return int(quantity[:-2]) * 1024
    return int(quantity.removesuffix("Mi"))


class TestHigressPlugins:
    """The plugin-server Deployment rides the server image by default.

    The server publishes WasmPlugin URLs from its own bundled
    gpustack-higress-plugins manifest, so a plugin-server on a stale dedicated
    image 404s them and wedges the gateway listener. Sharing the server
    image.tag makes the two move together under `helm upgrade --set
    image.tag=...` without pulling a new chart.
    """

    def _deployment(self, docs: list[dict]) -> dict:
        for doc in docs:
            if doc["kind"] == "Deployment" and doc["metadata"]["name"].endswith(
                "higress-plugins"
            ):
                return doc
        pytest.fail("higress-plugins Deployment not rendered")

    def test_defaults_to_the_server_image(self):
        pod_spec = self._deployment(render())["spec"]["template"]["spec"]
        container = pod_spec["containers"][0]
        assert container["image"] == "docker.io/gpustack/gpustack:test"
        # The server image's ENTRYPOINT funnels everything into
        # `gpustack start`; the plugin server must bypass it explicitly, with
        # the command the dedicated image's Dockerfile CMD already carries.
        assert container["command"] == [
            "gpustack-plugins",
            "start",
            "--port",
            "8080",
            "--host",
            "0.0.0.0",
        ]

    def test_pinned_dedicated_image_still_renders(self):
        docs = render(
            "--set",
            "higressPlugins.image.repository=gpustack/higress-plugins",
            "--set",
            "higressPlugins.image.tag=0.5.0.post2",
        )
        container = self._deployment(docs)["spec"]["template"]["spec"]["containers"][0]
        assert container["image"] == "docker.io/gpustack/higress-plugins:0.5.0.post2"

    def test_default_limits_carry_the_gateway_start_up_burst(self):
        """The default limits absorb every gateway replica's start-up downloads.

        Each gateway replica downloads each wasm module it references from
        the plugin server when it starts, one request per reference, all at
        once -- and the agent abandons a fetch after 15s without retrying, so
        a plugin server throttled below the burst leaves that gateway pod
        unready until it is restarted. The defaults must clear the burst of
        the default gateway (`higress-core.gateway.replicas: 2`).
        """
        resources = self._deployment(render())["spec"]["template"]["spec"][
            "containers"
        ][0]["resources"]
        assert _cpu_millis(resources["limits"]["cpu"]) >= 2000
        assert _memory_mi(resources["limits"]["memory"]) >= 1024

    def test_resources_follow_the_configured_values(self):
        docs = render(
            "--set-string",
            "higressPlugins.resources.requests.cpu=500m",
            "--set-string",
            "higressPlugins.resources.requests.memory=256Mi",
            "--set-string",
            "higressPlugins.resources.limits.cpu=4",
            "--set-string",
            "higressPlugins.resources.limits.memory=2Gi",
        )
        container = self._deployment(docs)["spec"]["template"]["spec"]["containers"][0]
        assert container["resources"] == {
            "requests": {"cpu": "500m", "memory": "256Mi"},
            "limits": {"cpu": "4", "memory": "2Gi"},
        }


class TestServerAndWorker:
    def test_deploys_both_and_the_operator(self):
        docs = render("--set", "worker.enabled=true")
        assert "gpustack-server" in names(docs, "StatefulSet")
        assert "gpustack-worker" in names(docs, "DaemonSet")
        assert "gpustack-operator-worker" in names(docs, "Deployment")
        assert "kueue-controller-manager" in names(docs, "Deployment")

    def test_operator_and_kueue_images_match_the_exported_release(self):
        docs = render("--set", "worker.enabled=true")
        images = {
            container["image"]
            for doc in docs
            if doc["kind"] == "Deployment"
            for container in doc["spec"]["template"]["spec"]["containers"]
        }
        assert f"docker.io/gpustack/gpustack-operator:{__operator_version__}" in images
        assert "docker.io/gpustack/mirrored-kueue:v0.18.11" in images

    def test_workers_can_read_the_node_memory_cgroups(self):
        (worker,) = [
            doc["spec"]["template"]["spec"]
            for doc in render("--set", "worker.enabled=true")
            if doc["kind"] == "DaemonSet"
            and doc["metadata"]["name"] == "gpustack-worker"
        ]
        volumes = {volume["name"]: volume for volume in worker["volumes"]}
        mounts = {
            mount["name"]: mount for mount in worker["containers"][0]["volumeMounts"]
        }
        assert volumes["host-cgroup"]["hostPath"] == {
            "path": "/sys/fs/cgroup",
            "type": "Directory",
        }
        assert mounts["host-cgroup"]["mountPath"] == "/run/gpustack/host-cgroup"
        assert mounts["host-cgroup"]["readOnly"] is True

    def test_workers_address_the_in_release_server(self):
        docs = render("--set", "worker.enabled=true")
        env = container_env(docs, "DaemonSet", "gpustack-worker")
        assert env["GPUSTACK_SERVER_URL"] == "http://gpustack-server.default.svc:30080"

    def test_one_daemonset_per_vendor_plus_cpu(self):
        docs = render(
            "--set", "worker.enabled=true", "--set", "worker.gpuVendors={nvidia,amd}"
        )
        assert names(docs, "DaemonSet") >= {
            "gpustack-worker",
            "gpustack-worker-nvidia",
            "gpustack-worker-amd",
        }


class TestWorkerProbes:
    """Worker probes are values, so a worker that is slow to register or busy
    under load can be tuned without patching the DaemonSet."""

    @staticmethod
    def _worker_container(docs: list[dict]) -> dict:
        return next(
            doc["spec"]["template"]["spec"]["containers"][0]
            for doc in docs
            if doc["kind"] == "DaemonSet"
            and doc["metadata"]["name"] == "gpustack-worker"
        )

    def test_worker_defers_liveness_with_a_startup_probe(self):
        container = self._worker_container(render("--set", "worker.enabled=true"))
        assert container["startupProbe"] == {
            "httpGet": {"path": "/healthz", "port": "api"},
            "periodSeconds": 10,
            "timeoutSeconds": 2,
            "failureThreshold": 30,
        }
        assert container["readinessProbe"] == {
            "httpGet": {"path": "/readyz", "port": "api"},
            "initialDelaySeconds": 5,
            "periodSeconds": 10,
            "timeoutSeconds": 5,
            "failureThreshold": 3,
            "successThreshold": 1,
        }
        assert container["livenessProbe"] == {
            "httpGet": {"path": "/healthz", "port": "api"},
            "initialDelaySeconds": 10,
            "periodSeconds": 10,
            "timeoutSeconds": 5,
            "failureThreshold": 5,
            "successThreshold": 1,
        }

    def test_worker_probes_merge_partial_overrides_and_can_be_disabled(self):
        container = self._worker_container(
            render(
                "--set",
                "worker.enabled=true",
                "--set",
                "worker.readinessProbe.timeoutSeconds=9",
                "--set",
                "worker.livenessProbe=null",
            )
        )
        readiness = dict(container["readinessProbe"])
        assert readiness.pop("timeoutSeconds") == 9
        assert readiness == {
            "httpGet": {"path": "/readyz", "port": "api"},
            "initialDelaySeconds": 5,
            "periodSeconds": 10,
            "failureThreshold": 3,
            "successThreshold": 1,
        }
        assert "livenessProbe" not in container
        assert container["startupProbe"]["failureThreshold"] == 30


@pytest.mark.parametrize(
    "certmanager, override, expected",
    [
        ("false", {}, {"insecureSkipVerify": True}),
        (
            "true",
            {},
            {
                "serverName": "kueue-controller-manager-metrics-service.default.svc",
                "insecureSkipVerify": False,
                "ca": {
                    "secret": {
                        "name": "kueue-metrics-server-cert",
                        "key": "ca.crt",
                    }
                },
            },
        ),
        (
            "true",
            {"serverName": "metrics.example.com", "insecureSkipVerify": False},
            {"serverName": "metrics.example.com", "insecureSkipVerify": False},
        ),
        (
            "false",
            {"serverName": "metrics.example.com"},
            {"serverName": "metrics.example.com", "insecureSkipVerify": True},
        ),
    ],
)
def test_kueue_metrics_tls(certmanager, override, expected):
    args = [
        "--set",
        "worker.enabled=true",
        "--set",
        "gpustack-operator.kueue.enablePrometheus=true",
        "--set",
        f"gpustack-operator.global.certmanager.enabled={certmanager}",
    ]
    for key, value in override.items():
        args.extend(
            [
                "--set",
                "gpustack-operator.kueue.metrics.serviceMonitor.tlsConfig."
                f"{key}={str(value).lower() if isinstance(value, bool) else value}",
            ]
        )
    monitors = [doc for doc in render(*args) if doc["kind"] == "ServiceMonitor"]
    assert len(monitors) == 1
    assert monitors[0]["spec"]["endpoints"][0]["tlsConfig"] == expected


class TestCPUWorkerDisabled:
    """`worker.cpuEnabled=false` — no workers on the nodes no runtime claims.

    The case it exists for is a control plane sharing the cluster with its GPU
    nodes: the CPU DaemonSet would otherwise cover exactly the nodes that must
    not gain a worker.
    """

    ARGS = (
        "--set",
        "worker.enabled=true",
        "--set",
        "worker.cpuEnabled=false",
        "--set",
        "worker.gpuVendors={nvidia}",
    )

    def test_renders_the_vendor_daemonsets_and_not_the_cpu_one(self):
        docs = render(*self.ARGS)
        daemonsets = names(docs, "DaemonSet")
        assert "gpustack-worker-nvidia" in daemonsets
        # Suffixed even as the only worker DaemonSet. Promoting it onto the
        # unsuffixed name would make it adopt the CPU DaemonSet's pods on an
        # upgrade and reschedule the whole runtime for a nodeSelector change.
        assert "gpustack-worker" not in daemonsets

    def test_the_worker_service_still_selects_the_daemonset_it_has(self):
        # The Service picks its selector from the same mode flag the DaemonSet
        # labels do. Deriving that flag from the DaemonSet count instead would
        # leave this single-vendor case labelled `app: gpustack-worker` and
        # selected by `component: worker`, i.e. a Service with no endpoints.
        docs = render(*self.ARGS)
        service = next(
            d
            for d in docs
            if d["kind"] == "Service" and d["metadata"]["name"] == "worker"
        )
        daemonset = next(
            d
            for d in docs
            if d["kind"] == "DaemonSet"
            and d["metadata"]["name"] == "gpustack-worker-nvidia"
        )
        labels = daemonset["spec"]["template"]["metadata"]["labels"]
        assert service["spec"]["selector"].items() <= labels.items()

    def test_refuses_a_release_with_no_worker_left_to_deploy(self):
        error = render_error(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.cpuEnabled=false",
            "--set",
            "worker.gpuVendors=null",
        )
        assert "no worker DaemonSet at all" in error

    def test_refuses_a_vendor_the_daemonsets_would_not_render(self):
        # The DaemonSet template iterates the *canonical* vendors and renders
        # nothing for a name outside them, so a guard counting the raw list
        # would pass a typo straight into the state it exists to reject.
        error = render_error(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.cpuEnabled=false",
            "--set",
            "worker.gpuVendors={bogus}",
        )
        assert "no supported GPU vendor" in error
        # The names it would have accepted, so the typo is fixable from the
        # message alone.
        assert "nvidia" in error

    def test_an_unset_value_keeps_the_cpu_daemonset(self):
        # Helm drops a key set to null, and plain truthiness would read that
        # `nil` as false — deleting the CPU workers from a cluster that only
        # meant to leave the key out.
        docs = render("--set", "worker.enabled=true", "--set", "worker.cpuEnabled=null")
        assert "gpustack-worker" in names(docs, "DaemonSet")

    @pytest.mark.parametrize("written", ["false", "False", "FALSE"])
    def test_a_string_false_turns_it_off_like_a_bool(self, written):
        # `--set-string` (and a values file quoting the value) would otherwise
        # be a non-empty string, i.e. read as "on" — the opposite of what it
        # says. YAML reads an unquoted `False` as the bool, so only the quoted
        # spellings reach the template with their case intact.
        docs = render(
            "--set",
            "worker.enabled=true",
            "--set-string",
            f"worker.cpuEnabled={written}",
        )
        assert "gpustack-worker" not in names(docs, "DaemonSet")

    def test_a_server_only_release_is_unaffected(self):
        # The guard is about workers; a control plane that renders none of them
        # must not be refused for switching this off.
        render("--set", "worker.cpuEnabled=false")


class TestWorkerGPUVendorsValidation:
    """`worker.gpuVendors` names must be canonical vendors; a typo fails the render."""

    def test_every_listed_vendor_valid_renders_one_daemonset_each(self):
        docs = render(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.gpuVendors={nvidia,amd}",
        )
        assert {"gpustack-worker-nvidia", "gpustack-worker-amd"} <= names(
            docs, "DaemonSet"
        )

    @pytest.mark.parametrize(
        "vendors", ["{nvidiaa}", "{nvidia,amdd}", "{nvidia,bogus,amd}"]
    )
    def test_refuses_a_misspelled_vendor_even_with_the_cpu_daemonset_on(self, vendors):
        # The CPU DaemonSet keeps the release installable, so without this guard
        # the dropped vendor's DaemonSet is just silently absent.
        error = render_error(
            "--set",
            "worker.enabled=true",
            "--set",
            f"worker.gpuVendors={vendors}",
        )
        bad = next(v for v in ("nvidiaa", "amdd", "bogus") if v in vendors)
        assert f"unsupported GPU vendor(s) in worker.gpuVendors: {bad}" in error
        assert "amd, ascend, cambricon" in error

    def test_ignores_gpu_vendors_when_the_worker_is_off(self):
        render("--set", "worker.gpuVendors={bogus}")


class TestWorkerOnly:
    def test_deploys_no_server_side_components(self):
        docs = render(*WORKER_ONLY, *SERVER_AND_TOKEN)
        assert names(docs, "StatefulSet") == set()
        assert "server-config" not in names(docs, "ConfigMap")
        assert not [d for d in docs if "higress" in d["metadata"]["name"]]
        # The workers and the operator are the point of this mode.
        assert "gpustack-worker" in names(docs, "DaemonSet")
        assert "gpustack-operator-worker" in names(docs, "Deployment")

    def test_workers_address_the_external_server(self):
        docs = render(*WORKER_ONLY, *SERVER_AND_TOKEN)
        env = container_env(docs, "DaemonSet", "gpustack-worker")
        assert env["GPUSTACK_SERVER_URL"] == "http://gpustack:30080"

    def test_supplied_token_wins_over_the_namespace(self):
        # Worker-only takes its token from the server that owns the cluster, so
        # the supplied value is authoritative — unlike the all-in-one mode, where
        # an existing Secret is preserved across upgrades.
        docs = render(
            *WORKER_ONLY,
            "--set",
            "worker.serverURL=http://gpustack:30080",
            "--set",
            "registrationToken=from-server",
        )
        secret = next(
            d
            for d in docs
            if d["kind"] == "Secret" and d["metadata"]["name"] == "registration-token"
        )
        assert secret["data"]["GPUSTACK_TOKEN"] == "ZnJvbS1zZXJ2ZXI="  # from-server

    def test_refuses_a_render_without_a_server_address(self):
        assert "worker.serverURL is required" in render_error(*WORKER_ONLY)

    def test_refuses_a_render_without_a_token(self):
        # No server to mint one, and generating a random token would produce
        # workers that can never register.
        error = render_error(
            *WORKER_ONLY, "--set", "worker.serverURL=http://gpustack:30080"
        )
        assert "registrationToken is required" in error


class TestRegistrationTokenSecretName:
    """Referencing a Secret this release does not own."""

    ARGS = (
        "--set",
        "worker.enabled=true",
        "--set",
        "registrationTokenSecretName=shared-token",
    )

    def test_creates_nothing_and_references_the_named_secret(self):
        docs = render(*self.ARGS)
        assert "shared-token" not in names(docs, "Secret")
        assert "registration-token" not in names(docs, "Secret")
        for kind, name in (
            ("DaemonSet", "gpustack-worker"),
            ("StatefulSet", "gpustack-server"),
        ):
            doc = next(
                d for d in docs if d["kind"] == kind and d["metadata"]["name"] == name
            )
            refs = [
                source["secretRef"]["name"]
                for source in doc["spec"]["template"]["spec"]["containers"][0].get(
                    "envFrom", []
                )
                if "secretRef" in source
            ]
            assert "shared-token" in refs, f"{kind}/{name} envFrom: {refs}"

    def test_no_token_required_when_the_secret_is_external(self):
        # The `required` on registrationToken must not fire for a Secret this
        # release is not going to write.
        render(
            *WORKER_ONLY,
            "--set",
            "worker.serverURL=http://gpustack:30080",
            "--set",
            "registrationTokenSecretName=shared-token",
        )

    def test_server_only_mounts_external_registration_token_secret(self):
        docs = render("--set", "registrationTokenSecretName=shared-token")
        assert "shared-token" not in names(docs, "Secret")
        assert "registration-token" not in names(docs, "Secret")
        server = _chart_resource(docs, "StatefulSet", "gpustack-server")
        refs = [
            source["secretRef"]["name"]
            for source in server["spec"]["template"]["spec"]["containers"][0].get(
                "envFrom", []
            )
            if "secretRef" in source
        ]
        assert "shared-token" in refs


class TestImagePullSecret:
    """Two releases in one namespace can only share the canonical Secret."""

    def test_created_and_referenced_by_default(self):
        docs = render()
        assert "gpustack-image-pull-secret" in names(docs, "Secret")

    def test_create_false_references_without_creating(self):
        docs = render("--set", "imagePullSecret.create=false")
        assert "gpustack-image-pull-secret" not in names(docs, "Secret")
        # The reference is independent of creation — it comes from
        # global.imagePullSecrets, which sub-charts read too.
        pod = next(d for d in docs if d["kind"] == "StatefulSet")["spec"]["template"][
            "spec"
        ]
        assert pod["imagePullSecrets"] == [{"name": "gpustack-image-pull-secret"}]

    def test_refuses_credentials_that_would_be_discarded(self):
        error = render_error(
            "--set",
            "imagePullSecret.create=false",
            "--set",
            "imagePullSecret.credentials.username=u",
            "--set",
            "imagePullSecret.credentials.password=p",
        )
        assert "would be discarded" in error


@pytest.mark.parametrize(
    "override,nvidia,mthreads,denglin,ascend",
    [
        (None, "nvidia", "mthreads", "dlrt", "ascend"),
        (
            "global.manufacturers.nvidia.runtimeName=runc",
            "runc",
            "mthreads",
            "dlrt",
            "ascend",
        ),
        (
            "gpustack-operator.global.manufacturers.mthreads.runtimeName=mt",
            "nvidia",
            "mt",
            "dlrt",
            "ascend",
        ),
        (
            "global.manufacturers.denglin.runtimeName=dl",
            "nvidia",
            "mthreads",
            "dl",
            "ascend",
        ),
        (
            "global.manufacturers.nvidia.runtimeName=",
            None,
            "mthreads",
            "dlrt",
            "ascend",
        ),
        ("global.manufacturers.mthreads=null", "nvidia", None, "dlrt", "ascend"),
        (
            "global.manufacturers.nvidia.runtimeInjectsDriver=false",
            None,
            "mthreads",
            "dlrt",
            "ascend",
        ),
        (
            "global.manufacturers.ascend.runtimeInjectsDriver=false",
            "nvidia",
            "mthreads",
            "dlrt",
            None,
        ),
        (
            "global.manufacturers.ascend.runtimeName=hpu",
            "nvidia",
            "mthreads",
            "dlrt",
            "hpu",
        ),
    ],
)
def test_worker_runtime_classes_match_operator(
    override, nvidia, mthreads, denglin, ascend
):
    overrides = ["--set", override] if override else []
    docs = render(
        "--set",
        "worker.enabled=true,worker.gpuVendors={nvidia,mthreads,denglin,amd,ascend}",
        *overrides,
    )
    pods = {
        doc["metadata"]["name"]: doc["spec"]["template"]["spec"]
        for doc in docs
        if doc["kind"] == "DaemonSet"
    }
    classes = {
        doc["metadata"]["name"]: doc["handler"]
        for doc in docs
        if doc["kind"] == "RuntimeClass"
    }
    for vendor, expected in (
        ("nvidia", nvidia),
        ("mthreads", mthreads),
        ("denglin", denglin),
        ("ascend", ascend),
    ):
        pod = pods[f"gpustack-worker-{vendor}"]
        if expected is None:
            # A row that does not justify a RuntimeClass has none created.
            # Ascend is the exception: its runtimeInjectsDevices field still
            # creates the class, the worker only does not name it.
            if vendor == "ascend":
                assert "ascend" in classes
            else:
                assert vendor not in classes
            assert "runtimeClassName" not in pod
            continue
        runtime = pod["runtimeClassName"]
        assert runtime == expected
        assert classes[runtime] == expected
    assert "runtimeClassName" not in pods["gpustack-worker"]
    assert "runtimeClassName" not in pods["gpustack-worker-amd"]


class TestWorkerEnvironment:
    """The worker's environment is a contract with the runtime, not a detail.

    Registration used to render its own DaemonSet, and its template carried
    vendor-specific variables the chart did not. Deleting that renderer moved the
    contract here without moving those variables with it, so a MIG-partitioned
    NVIDIA cluster registered fine and then could not see its own MIG instances.
    These pin the ones whose absence is silent.
    """

    def test_the_nvidia_worker_declares_it_manages_mig(self):
        # The NVIDIA container runtime hides the driver's MIG capability subtree
        # from a container that does not declare it manages MIG, and the
        # management library authorizes partition-scoped calls by opening a file
        # under it. Without these, a MIG instance carved by the operator's
        # device manager is invisible to the worker and every partition-scoped
        # call fails with NO_PERMISSION — on a MIG cluster only, which is why no
        # install test would catch it.
        docs = render(
            "--set", "worker.enabled=true", "--set", "worker.gpuVendors={nvidia}"
        )
        vendor = next(
            doc
            for doc in docs
            if doc["kind"] == "DaemonSet"
            and doc["metadata"]["name"] == "gpustack-worker-nvidia"
        )
        env = {
            entry["name"]: entry.get("value")
            for entry in vendor["spec"]["template"]["spec"]["containers"][0]["env"]
        }
        assert env.get("NVIDIA_MIG_CONFIG_DEVICES") == "all"
        assert env.get("NVIDIA_MIG_MONITOR_DEVICES") == "all"

    def test_the_ascend_worker_selects_device_zero_for_runtime_injection(self):
        # The Ascend container runtime injects the driver and the 950
        # generation's UB user-space libraries (liburma) only into a pod that
        # names its devices, and it accepts integers and a-b ranges only:
        # "all" aborts container creation. One id activates detection of
        # every NPU because DCMI enumerates through the manager device, so
        # the worker asks for device 0 instead of every device node.
        #
        # Mirrored deployment fills every env name this pod carries into the
        # model pods it deploys; a device-selection variable would pin a
        # class-carrying model pod to device 0 instead of the scheduler's
        # allocation. The pod env replaces the image's ignore list, so it
        # restates the MIG declarations the image filters: envFrom can carry
        # them onto any vendor's worker, and a replaced list would let them
        # mirror again.
        docs = render(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.gpuVendors={nvidia,ascend}",
        )
        daemonsets = {
            doc["metadata"]["name"]: doc for doc in docs if doc["kind"] == "DaemonSet"
        }
        vendor = daemonsets["gpustack-worker-ascend"]["spec"]["template"]["spec"][
            "containers"
        ][0]
        env = {entry["name"]: entry.get("value") for entry in vendor["env"]}
        assert env.get("ASCEND_VISIBLE_DEVICES") == "0"
        assert env.get(
            "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT_IGNORE_ENVIRONMENTS"
        ) == (
            "ASCEND_VISIBLE_DEVICES;"
            "NVIDIA_MIG_CONFIG_DEVICES;"
            "NVIDIA_MIG_MONITOR_DEVICES"
        )
        for name in ("gpustack-worker", "gpustack-worker-nvidia"):
            container = daemonsets[name]["spec"]["template"]["spec"]["containers"][0]
            names = {entry["name"] for entry in container["env"]}
            assert "ASCEND_VISIBLE_DEVICES" not in names
            assert (
                "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT_IGNORE_ENVIRONMENTS"
                not in names
            )

    def test_the_denglin_worker_runs_under_the_dlrt_class(self):
        # Denglin's container runtime handler is registered as the dlrt class,
        # the operator's vendor identity names it, and it injects the node's
        # DLML (libdlml.so) into every pod naming the class — the same
        # injection the operator's denglin device manager relies on. The
        # worker pod needs that injection to load the detector, so the vendor
        # carries a runtime class instead of a hostPath library mount.
        docs = render(
            "--set", "worker.enabled=true", "--set", "worker.gpuVendors={denglin}"
        )
        vendor = next(
            doc
            for doc in docs
            if doc["kind"] == "DaemonSet"
            and doc["metadata"]["name"] == "gpustack-worker-denglin"
        )
        assert vendor["spec"]["template"]["spec"]["runtimeClassName"] == "dlrt"

    def test_the_intel_worker_uses_class_scoped_nfd_rule_by_default(self):
        # NFD's generic pci-8086.present matches Intel NICs (class 02xx) on
        # non-Intel-GPU nodes. By default the chart installs a NodeFeatureRule
        # matching Intel display/GPU PCI classes (0300, 0380) and selects on
        # feature.node.kubernetes.io/pci-03_8086.present instead.
        docs = render(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.gpuVendors={intel}",
        )
        vendor = next(
            doc
            for doc in docs
            if doc["kind"] == "DaemonSet"
            and doc["metadata"]["name"] == "gpustack-worker-intel"
        )
        pod = vendor["spec"]["template"]["spec"]
        env = {e["name"]: e.get("value") for e in pod["containers"][0]["env"]}
        assert env["GPUSTACK_RUNTIME_DETECT"] == "INTEL"
        assert "GPUSTACK_RUNTIME_KUBERNETES_RESOURCE_INJECTION_POLICY" not in env
        assert (
            pod["nodeSelector"]["feature.node.kubernetes.io/pci-03_8086.present"]
            == "true"
        )
        assert pod["nodeSelector"]["feature.gpustack.ai/acceleratable"] == "true"
        assert "feature.node.kubernetes.io/pci-8086.present" not in pod["nodeSelector"]

        nfr = next(
            doc
            for doc in docs
            if doc["kind"] == "NodeFeatureRule"
            and doc["metadata"]["name"] == "gpustack-intel-gpu"
        )
        rule = nfr["spec"]["rules"][0]
        assert rule["labels"] == {"pci-03_8086.present": "true"}
        match = rule["matchFeatures"][0]["matchExpressions"]
        assert match["vendor"]["value"] == ["8086"]
        assert match["class"] == {"op": "InRegexp", "value": ["^03"]}

    def test_the_intel_worker_uses_the_override_selector(self):
        # A cluster with its own Intel NFD labels can override nodeSelector,
        # which also suppresses the bundled Intel NodeFeatureRule.
        docs = render(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.gpuVendors={intel}",
            "--set-string",
            r"worker.intel.nodeSelector.intel\.feature\.node\.kubernetes\.io/gpu=true",
        )
        vendor = next(
            doc
            for doc in docs
            if doc["kind"] == "DaemonSet"
            and doc["metadata"]["name"] == "gpustack-worker-intel"
        )
        pod = vendor["spec"]["template"]["spec"]
        env = {e["name"]: e.get("value") for e in pod["containers"][0]["env"]}
        assert env["GPUSTACK_RUNTIME_DETECT"] == "INTEL"
        assert "GPUSTACK_RUNTIME_KUBERNETES_RESOURCE_INJECTION_POLICY" not in env
        assert pod["nodeSelector"]["intel.feature.node.kubernetes.io/gpu"] == "true"
        assert "feature.gpustack.ai/acceleratable" not in pod["nodeSelector"]
        assert not any("8086" in k for k in pod["nodeSelector"])
        assert not any(
            doc["kind"] == "NodeFeatureRule"
            and doc["metadata"]["name"] == "gpustack-intel-gpu"
            for doc in docs
        )

    def test_the_intel_injection_policy_is_a_value(self):
        # Default is empty so the runtime chooses Auto (KDP with operator >= 0.13.0,
        # falling back to Env otherwise), while still allowing explicit overrides.
        def policy(*extra: str):
            docs = render(
                "--set",
                "worker.enabled=true",
                "--set",
                "worker.gpuVendors={intel}",
                *extra,
            )
            return container_env(docs, "DaemonSet", "gpustack-worker-intel")

        assert "GPUSTACK_RUNTIME_KUBERNETES_RESOURCE_INJECTION_POLICY" not in policy()
        assert (
            policy("--set", "worker.intel.injectionPolicy=Env")[
                "GPUSTACK_RUNTIME_KUBERNETES_RESOURCE_INJECTION_POLICY"
            ]
            == "Env"
        )
        assert (
            policy("--set", "worker.intel.injectionPolicy=Auto")[
                "GPUSTACK_RUNTIME_KUBERNETES_RESOURCE_INJECTION_POLICY"
            ]
            == "Auto"
        )
        assert (
            policy("--set", "worker.intel.injectionPolicy=KDP")[
                "GPUSTACK_RUNTIME_KUBERNETES_RESOURCE_INJECTION_POLICY"
            ]
            == "KDP"
        )

    def test_null_worker_intel_falls_back_to_defaults(self):
        # Passing worker.intel: null drops the sub-map during Helm value coalescing;
        # templates must not dereference nil.
        docs = render(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.gpuVendors={intel}",
            "--set",
            "worker.intel=null",
        )
        vendor = next(
            doc
            for doc in docs
            if doc["kind"] == "DaemonSet"
            and doc["metadata"]["name"] == "gpustack-worker-intel"
        )
        pod = vendor["spec"]["template"]["spec"]
        env = {e["name"]: e.get("value") for e in pod["containers"][0]["env"]}
        assert env["GPUSTACK_RUNTIME_DETECT"] == "INTEL"
        assert "GPUSTACK_RUNTIME_KUBERNETES_RESOURCE_INJECTION_POLICY" not in env
        assert (
            pod["nodeSelector"]["feature.node.kubernetes.io/pci-03_8086.present"]
            == "true"
        )
        assert pod["nodeSelector"]["feature.gpustack.ai/acceleratable"] == "true"
        assert any(
            doc["kind"] == "NodeFeatureRule"
            and doc["metadata"]["name"] == "gpustack-intel-gpu"
            for doc in docs
        )

    def test_the_cpu_worker_relies_on_acceleratable_label_with_intel(self):
        # Operator >= 0.13.0 manages Intel acceleratable labels (including marking
        # iGPU-only nodes acceleratable=false via ConfirmedEmpty), so the CPU worker
        # must not add a static Intel nodeAffinity exclusion.
        docs = render(
            "--set", "worker.enabled=true", "--set", "worker.gpuVendors={intel}"
        )
        cpu = next(
            doc
            for doc in docs
            if doc["kind"] == "DaemonSet"
            and doc["metadata"]["name"] == "gpustack-worker"
        )
        assert "nodeAffinity" not in cpu["spec"]["template"]["spec"]["affinity"]

    def test_non_intel_vendors_do_not_render_intel_nfd_rule(self):
        docs = render(
            "--set", "worker.enabled=true", "--set", "worker.gpuVendors={nvidia}"
        )
        assert not any(
            doc["kind"] == "NodeFeatureRule"
            and doc["metadata"]["name"] == "gpustack-intel-gpu"
            for doc in docs
        )

    def test_the_cpu_worker_declares_nothing_vendor_specific(self):
        # The same variables on the CPU DaemonSet would ask the NVIDIA runtime
        # hook for a capability on nodes that have no driver to grant it.
        docs = render("--set", "worker.enabled=true")
        cpu = next(
            doc
            for doc in docs
            if doc["kind"] == "DaemonSet"
            and doc["metadata"]["name"] == "gpustack-worker"
        )
        env = {
            entry["name"]
            for entry in cpu["spec"]["template"]["spec"]["containers"][0]["env"]
        }
        assert not {name for name in env if "MIG" in name}


class TestGuards:
    def test_refuses_an_empty_release(self):
        error = render_error(
            "--set", "server.enabled=false", "--set", "higress-core.enabled=false"
        )
        assert "Nothing to deploy" in error

    @pytest.mark.parametrize("policy", ["env", "CDI", "auto", "true"])
    def test_refuses_an_unknown_intel_injection_policy(self, policy):
        error = render_error(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.gpuVendors={intel}",
            "--set-string",
            f"worker.intel.injectionPolicy={policy}",
        )
        assert "worker.intel.injectionPolicy must be one of Env, Auto or KDP" in error

    def test_refuses_a_falsy_non_string_intel_injection_policy(self):
        error = render_error(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.gpuVendors={intel}",
            "--set",
            "worker.intel.injectionPolicy=false",
        )
        assert "worker.intel.injectionPolicy must be one of Env, Auto or KDP" in error

    @pytest.mark.parametrize("policy", ["Env", "Auto", "KDP", ""])
    def test_accepts_the_known_intel_injection_policies(self, policy):
        docs = render(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.gpuVendors={intel}",
            "--set-string",
            f"worker.intel.injectionPolicy={policy}",
        )
        assert "gpustack-worker-intel" in names(docs, "DaemonSet")

    def test_does_not_check_the_intel_policy_without_the_intel_worker(self):
        docs = render(
            "--set",
            "worker.enabled=true",
            "--set",
            "worker.gpuVendors={nvidia}",
            "--set-string",
            "worker.intel.injectionPolicy=env",
        )
        assert "gpustack-worker-nvidia" in names(docs, "DaemonSet")

    @pytest.mark.xfail(
        pinned_operator_version() < OPERATOR_HUB_ALIAS_SINCE,
        strict=True,
        reason=(
            "the pinned gpustack-operator predates the global.hub alias, so its "
            "tree renders without the mirror prefix. strict=True both ways: below "
            "the alias version this must fail, at or above it must pass."
        ),
    )
    def test_hub_covers_every_image(self):
        # One registry key has to reach everything: higress-core reads
        # global.hub natively, the operator tree reads global.imageRegistry and
        # accepts hub as its alias. Anything left behind means a mirrored install
        # that pulls fine on a connected cluster and fails halfway on an
        # air-gapped one. Rendering the real vendored sub-charts is what makes
        # this catch a regression in the operator's patched image helper.
        docs = render(
            "--set", "global.hub=mirror.example.com", "--set", "worker.enabled=true"
        )
        images = set()
        for doc in docs:
            if doc["kind"] not in ("Deployment", "DaemonSet", "StatefulSet", "Job"):
                continue
            pod = doc["spec"]["template"]["spec"]
            # `or []`, not a .get default: a key present with a null value would
            # otherwise put None into the concatenation.
            containers = (pod.get("containers") or []) + (
                pod.get("initContainers") or []
            )
            for container in containers:
                images.add(container["image"])
        strays = sorted(i for i in images if not i.startswith("mirror.example.com/"))
        assert not strays, f"images not pointing at the mirror: {strays}"

    def test_higress_uses_existing_mirror_repositories(self):
        images = {
            container["image"].rsplit(":", 1)[0]
            for doc in render()
            if doc["kind"] in ("DaemonSet", "Deployment")
            for container in doc["spec"]["template"]["spec"]["containers"]
        }
        assert {
            "docker.io/gpustack/mirrored-higress-gateway",
            "docker.io/gpustack/mirrored-higress-higress",
            "docker.io/gpustack/mirrored-higress-pilot",
        } <= images

    def test_gateway_api_injector_names_the_same_gateway_image(self):
        docs = render(
            "--set",
            "higress-core.global.enableGatewayAPI=true",
            "--set",
            "higress-core.global.enableGatewayAPIDeploymentController=true",
        )
        # The deployment controller moves the gateway from a DaemonSet to a
        # Deployment, so match the container rather than the workload kind.
        gateway_image = next(
            container["image"]
            for doc in docs
            if doc["kind"] in ("DaemonSet", "Deployment")
            for container in doc["spec"]["template"]["spec"]["containers"]
            if container["name"] == "higress-gateway"
        )
        injector = next(
            doc
            for doc in docs
            if doc["kind"] == "ConfigMap"
            and doc["metadata"]["name"] == "istio-sidecar-injector"
        )
        values = json.loads(injector["data"]["values"])
        assert values["gatewayImage"] == gateway_image

    def test_requires_an_image_tag(self):
        result = subprocess.run(
            [HELM, "template", "gpustack", CHART],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode != 0
        assert "image.tag is required" in result.stderr

    @pytest.mark.xfail(
        pinned_operator_version() < OPERATOR_NODE_SELECTOR_SINCE,
        strict=True,
        reason=(
            "the pinned gpustack-operator falls back to global.nodeSelector for "
            "its own Deployment only, so the components it deploys render "
            "unconfined. strict=True both ways: below that version this must "
            "fail, at or above it must pass."
        ),
    )
    def test_the_node_selector_confines_what_the_operator_deploys(self):
        # The server hands a cluster's node selector over as `global.nodeSelector`
        # and nothing else, so what it reaches is decided entirely inside the
        # operator's tree — by a fallback in each sub-chart that no value here can
        # substitute for. Rendering the vendored sub-charts is the only thing that
        # says whether a bump actually delivered it.
        docs = render(
            "--set",
            "worker.enabled=true",
            "--set",
            "global.nodeSelector.gpustack\\.ai/pool=infra",
        )
        selectors = {
            doc["metadata"]["name"]: (
                doc["spec"]["template"]["spec"].get("nodeSelector") or {}
            )
            for doc in docs
            if doc["kind"] in ("Deployment", "DaemonSet", "StatefulSet")
        }

        for name in (
            "gpustack-operator-worker",
            "kueue-controller-manager",
            "node-feature-discovery-master",
            "node-feature-discovery-gc",
            "csi-nfs-controller",
            "csi-s3-controller",
        ):
            assert (
                selectors.get(name, {}).get("gpustack.ai/pool") == "infra"
            ), f"{name} is confined by global.nodeSelector"

        # And the ones that have to cover the nodes they serve are not: confining
        # NFD's worker would leave every node outside the pool unlabelled, which
        # is what the workers themselves select on.
        for name in ("node-feature-discovery-worker", "csi-nfs-node", "csi-s3-node"):
            assert "gpustack.ai/pool" not in selectors.get(
                name, {}
            ), f"{name} covers the nodes it serves and must not be confined"


class TestWatchIsolation:
    ENABLE = "gateway.watchIsolation.enabled=true"

    @pytest.mark.parametrize(
        "args",
        [
            (),
            (*WORKER_ONLY, *SERVER_AND_TOKEN, "--set", ENABLE),
        ],
    )
    def test_no_watch_resources_by_default_or_without_server(self, args):
        docs = render(*args)
        assert "gpustack-watch" not in names(docs, "Ingress")
        assert "gpustack-watch-disable-ai-wasm" not in names(docs, "EnvoyFilter")

    @pytest.mark.parametrize(
        "setting,message",
        [
            ("higress-core.enabled=false", "bundled Higress"),
            ("higress-core.global.enableIstioAPI=false", "global.enableIstioAPI"),
        ],
    )
    def test_requires_bundled_gateway_with_istio_api(self, setting, message):
        error = render_error("--set", f"{self.ENABLE},{setting}")
        assert message in error

    def test_rejects_truthy_string_false(self):
        error = render_error("--set-string", "gateway.watchIsolation.enabled=false")
        assert "gateway.watchIsolation.enabled must be a boolean" in error

    @pytest.mark.parametrize(
        ("override", "expect_watch"),
        [
            ("gateway=null", False),
            ("server.ingress=null", True),
            ("server.ingress.tls=null", True),
        ],
    )
    def test_null_sections_fall_to_their_defaults(self, override, expect_watch):
        # A section overridden to null must read as its documented default,
        # not fail the render on a nil pointer.
        docs = render("--set", self.ENABLE, "--set", override)
        watch = [
            d
            for d in docs
            if d["kind"] == "Ingress" and d["metadata"]["name"] == "gpustack-watch"
        ]
        assert bool(watch) is expect_watch
        if expect_watch:
            (rule,) = watch[0]["spec"]["rules"]
            assert "host" not in rule
            assert "tls" not in watch[0]["spec"]
            assert watch[0]["metadata"].get("annotations", {}) == {
                "higress.io/match-method": "GET",
                "higress.io/exact-match-query-watch": "true",
            }

    def test_a_null_higress_core_is_reported_as_a_missing_bundled_gateway(self):
        error = render_error("--set", f"{self.ENABLE},higress-core=null")
        assert "requires the bundled Higress gateway" in error
        assert "nil pointer" not in error

    @pytest.fixture
    def resources(self):
        docs = render(
            "--namespace",
            "inference",
            "--set",
            f"{self.ENABLE},server.apiPort=31081",
            "--set",
            "gateway.ingressClassname=edge,higress-core.global.ingressClass=edge",
            "--set",
            "higress-core.gateway.name=edge,higress-core.gateway.labels.app=custom",
            "--set",
            "server.ingress.hostname=api.example.org",
            "--set",
            "server.ingress.tls.minProtocolVersion=TLSv1.2",
            "--set",
            "server.ingress.tls.cert=dGVzdA==,server.ingress.tls.key=dGVzdA==",
        )
        return {(d["kind"], d["metadata"]["name"]): d for d in docs}

    def test_watch_ingress_matches_only_exact_watch_requests(self, resources):
        anchor = resources["Ingress", "gpustack"]
        watch = resources["Ingress", "gpustack-watch"]
        assert watch["metadata"]["namespace"] == "inference"
        assert anchor["metadata"]["annotations"] == {
            "higress.io/tls-min-protocol-version": "TLSv1.2"
        }
        assert watch["metadata"]["annotations"] == {
            **anchor["metadata"]["annotations"],
            "higress.io/match-method": "GET",
            "higress.io/exact-match-query-watch": "true",
        }
        assert watch["spec"]["ingressClassName"] == "edge"
        assert watch["spec"]["tls"] == anchor["spec"]["tls"]
        (rule,) = watch["spec"]["rules"]
        assert rule["host"] == "api.example.org"
        # The anchor also carries the trace-ingest path when the builtin Tempo
        # is on; the watch routes shadow its root path only.
        root = next(
            path
            for path in anchor["spec"]["rules"][0]["http"]["paths"]
            if path["path"] == "/"
        )
        assert root["path"] == "/" and root["pathType"] == "Prefix"
        assert root["backend"]["service"] == {
            "name": "gpustack-server-cluster-ip",
            "port": {"number": 31081},
        }
        paths = rule["http"]["paths"]
        assert len(paths) == 6
        assert {p["path"] for p in paths} == {
            "/v2/models",
            "/v2/model-instances",
            "/v2/model-files",
            "/v2/inference-backends",
            "/v2/benchmarks",
            "/v2/cache-service-instances",
        }
        assert all(
            p["pathType"] == "Exact" and p["backend"] == root["backend"] for p in paths
        )

    def test_only_watch_routes_skip_inference_filters(self, resources):
        envoy = resources["EnvoyFilter", "gpustack-watch-disable-ai-wasm"]
        assert envoy["metadata"]["namespace"] == "inference"
        gateway = resources["Deployment", "edge"]
        assert (
            envoy["spec"]["workloadSelector"]["labels"]
            == gateway["spec"]["selector"]["matchLabels"]
        )
        (patch,) = envoy["spec"]["configPatches"]
        assert patch["applyTo"] == "HTTP_ROUTE"
        assert patch["match"] == {
            "context": "GATEWAY",
            "routeConfiguration": {"vhost": {"route": {"name": "gpustack-watch"}}},
        }
        # An exact allowlist keeps auth, header sanitation and third-party filters active.
        plugins = (
            "ai-proxy",
            "ai-statistics",
            "model-router",
            "token-usage",
            "model-mapper",
            "lb-session-affinity",
            "lb-least-load",
            "lb-decision-service",
            "lb",
            "set-model-pre-route",
        )
        assert patch["patch"]["operation"] == "MERGE"
        assert patch["patch"]["value"]["typed_per_filter_config"] == {
            f"extensions.istio.io/wasmplugin/inference.gpustack-{plugin}": {
                "@type": "type.googleapis.com/envoy.config.route.v3.FilterConfig",
                "disabled": True,
            }
            for plugin in plugins
        }


class TestGatewayTLSVersions:
    """The chart's Ingress is the anchor the whole gateway's TLS floor comes from.

    GPUStack copies the bounds off it onto every Ingress it generates for an LLM
    route, so this one annotation is the only place they are set. The server is
    deliberately *not* told through its environment: two owners for one anchor is
    how the chart and the server end up disagreeing about it.
    """

    def ingress_annotations(self, docs: list[dict]) -> dict[str, str]:
        for doc in docs:
            if doc["kind"] == "Ingress" and doc["metadata"]["name"] == "gpustack":
                return doc["metadata"].get("annotations") or {}
        pytest.fail("Ingress/gpustack not rendered")

    def test_unset_by_default(self):
        # Existing releases keep Higress' defaults: stamping a floor on upgrade
        # would drop clients they still serve.
        assert self.ingress_annotations(render()) == {}

    def test_both_bounds_land_on_the_anchor(self):
        docs = render(
            "--set",
            "server.ingress.tls.minProtocolVersion=TLSv1.2",
            "--set",
            "server.ingress.tls.maxProtocolVersion=TLSv1.3",
        )
        assert self.ingress_annotations(docs) == {
            "higress.io/tls-min-protocol-version": "TLSv1.2",
            "higress.io/tls-max-protocol-version": "TLSv1.3",
        }

    def test_a_floor_alone_leaves_the_ceiling_to_higress(self):
        docs = render("--set", "server.ingress.tls.minProtocolVersion=TLSv1.2")
        assert self.ingress_annotations(docs) == {
            "higress.io/tls-min-protocol-version": "TLSv1.2"
        }

    def test_the_server_is_not_told_through_its_environment(self):
        # In-cluster the server reads the anchor, not its own environment. An env
        # var here would be a second owner for the same setting.
        docs = render("--set", "server.ingress.tls.minProtocolVersion=TLSv1.2")
        env = container_env(docs, "StatefulSet", "gpustack-server")
        assert not [name for name in env if "TLS_MIN" in name or "TLS_MAX" in name]

    def test_a_release_predating_these_keys_renders_unchanged(self):
        # A values file that sets only cert/key, as every existing release has.
        # The new keys must be absent rather than empty-valued: `higress.io/
        # tls-min-protocol-version: ""` is a value Higress rejects, and it
        # rejects it by keeping TLS 1.0.
        docs = render(
            "--set",
            "server.ingress.hostname=gpustack.example.com",
            "--set",
            "server.ingress.tls.cert=dGVzdA==",
            "--set",
            "server.ingress.tls.key=dGVzdA==",
        )
        assert self.ingress_annotations(docs) == {}

    def test_the_envoy_spelling_is_normalized(self):
        # TLSv1_2 is Envoy's spelling and the likeliest thing to reach for.
        # Higress rejects it, so the chart translates rather than passes it on.
        docs = render("--set", "server.ingress.tls.minProtocolVersion=tlsv1_2")
        assert self.ingress_annotations(docs) == {
            "higress.io/tls-min-protocol-version": "TLSv1.2"
        }

    def test_an_unusable_version_is_refused(self):
        # Refusing the install is the point: Higress ignores a value it cannot
        # parse and keeps accepting TLS 1.0, so a render that succeeded here
        # would look like a raised floor and be none.
        error = render_error("--set", "server.ingress.tls.minProtocolVersion=TLSv1.4")
        assert "is not a TLS version Higress accepts" in error

    def test_an_inverted_range_is_refused(self):
        error = render_error(
            "--set",
            "server.ingress.tls.minProtocolVersion=TLSv1.3",
            "--set",
            "server.ingress.tls.maxProtocolVersion=TLSv1.2",
        )
        assert "no TLS version would be accepted" in error

    def test_falsey_scalars_are_validated_not_skipped(self):
        # `with` treats false and 0 as unset. Neither is a TLS version, but
        # skipping them would render no annotation and leave TLS 1.0 in place --
        # the silent failure this validation exists to prevent.
        for value in ("false", "0"):
            error = render_error(
                "--set", f"server.ingress.tls.minProtocolVersion={value}"
            )
            assert "is not a TLS version Higress accepts" in error
            # The operator has to recognize what they typed in the message.
            assert f'"{value}"' in error


class TestWorkerOperatorSettingsAccess:
    """The worker SA carries the server's operator-settings calls through the
    cluster proxy, so it must be able to read and patch ``gpustack.ai``
    Settings."""

    def test_worker_can_evict_the_pods_it_creates(self):
        """Without this, a replica that autoscaling removes could not leave."""
        roles = [
            d
            for d in render("--set", "worker.enabled=true")
            if d["kind"] in ("Role", "ClusterRole")
        ]
        # An aggregated ClusterRole takes its rules from other roles and lists none.
        (evicts,) = [
            role
            for role in roles
            if any(
                "pods/eviction" in rule.get("resources", [])
                for rule in role.get("rules") or []
            )
        ]
        verbs = {
            resource: set(rule["verbs"])
            for rule in evicts["rules"]
            for resource in rule.get("resources", [])
        }
        assert verbs["pods/eviction"] == {"create"}
        assert "create" in verbs["pods"]

    def test_worker_can_read_and_patch_settings(self):
        docs = render("--set", "worker.enabled=true")
        role = next(
            d
            for d in docs
            if d["kind"] == "ClusterRole"
            and d["metadata"]["name"] == "gpustack-worker-workload-api"
        )
        rule = next(
            r
            for r in role["rules"]
            if "settings" in r.get("resources", [])
            and "gpustack.ai" in r.get("apiGroups", [])
        )
        assert {"get", "patch"} <= set(rule["verbs"])
        binding = next(
            d
            for d in docs
            if d["kind"] == "ClusterRoleBinding"
            and d["roleRef"]["name"] == role["metadata"]["name"]
        )
        assert binding["subjects"][0]["name"] == "gpustack-worker"


class TestGatewayUpstreamConcurrencyThreshold:
    """Bundled Higress Pilot exports DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD so
    large worker fleets (5 persistent watches per worker) do not exhaust the
    10,000 upstream circuit-breaker default at 2,000 workers."""

    def _pilot_threshold(self, docs: list[dict]) -> str:
        controller = next(
            d
            for d in docs
            if d["kind"] == "Deployment"
            and d["metadata"]["name"].endswith("higress-controller")
        )
        pilot = next(
            c
            for c in controller["spec"]["template"]["spec"]["containers"]
            if c["name"] == "discovery"
        )
        env = {e["name"]: e.get("value") for e in pilot.get("env") or []}
        return env["DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD"]

    def test_defaults_to_100000(self):
        assert self._pilot_threshold(render()) == "100000"

    def test_operator_override_propagates(self):
        docs = render(
            "--set", "higress-core.global.defaultUpstreamConcurrencyThreshold=250000"
        )
        assert self._pilot_threshold(docs) == "250000"
