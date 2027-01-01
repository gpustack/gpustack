import os
import sys
import argparse
import logging
from pathlib import Path
from shutil import move
from typing import List, Dict, Optional, Sequence

from gpustack.config.config import Config
from gpustack.schemas.config import GatewayModeEnum
from gpustack.envs import MIGRATION_DATA_DIR, DATA_MIGRATION
from gpustack.extension import Plugin, iter_plugin_classes
from gpustack.logging import check_log_redact_patterns, setup_logging
from gpustack.gateway.embedded_config import prepare_gateway_config
from gpustack.observability.alloy import docker_managed_exports, prepare_log_collection
from gpustack.observability.tempo import prepare_builtin_tempo
from gpustack.cmd.start import (
    start_cmd_options,
    parse_args,
)
from gpustack.utils.envs import get_gpustack_env
from gpustack.utils.ephemeral_ports import ensure_reserved_against_ephemeral
from gpustack.utils.network import (
    is_port_available,
    is_port_reusable,
    parse_port_range,
)
from gpustack.utils.s6_services import (
    S6Service,
    S6Services,
    gateway_services,
    postgres_services,
    migration_services,
    observability_services,
    log_collection_services,
    managed_export_bridge,
    managed_trace_receivers,
    trace_storage_services,
    trace_ingest_services,
    usage_ingest_services,
    gpustack_stop_services,
    all_services,
    gpustack_service_name,
)

logger = logging.getLogger(__name__)
S6_BASE_PATH = Path("/etc/s6-overlay/s6-rc.d")


def setup_prerun_cmd(subparsers: argparse._SubParsersAction):
    parser_server: argparse.ArgumentParser = subparsers.add_parser(
        "prerun",
        description="Perform pre-run checks and setup s6-overlay configuration for GPUStack.",
    )
    # following args are hidden and used for debugging or advanced usage
    parser_server.add_argument(
        "--s6-base-path",
        type=str,
        help=argparse.SUPPRESS,
        default=get_gpustack_env("S6_BASE_PATH"),
    )
    start_cmd_options(parser_server)

    parser_server.set_defaults(func=run)


def run(args: argparse.Namespace):
    try:
        cfg = parse_args(args)
        setup_logging(cfg.debug)
        logger.info(
            "Starting pre-run checks and setup s6-overlay configuration for GPUStack..."
        )
        s6_base_path = Path(args.s6_base_path) if args.s6_base_path else S6_BASE_PATH
        managed = docker_managed_exports(cfg)
        if (
            cfg.log_otlp_endpoint or (managed and cfg.managed_log_export)
        ) and not cfg.log_pod_release:
            # Fail before startup: invalid patterns would stop all log shipping.
            check_log_redact_patterns()
        tempo_active = prepare_builtin_tempo(cfg)
        if (
            managed
            and cfg.managed_trace_export
            and cfg.server_role() != Config.ServerRole.WORKER
            and not tempo_active
        ):
            raise ValueError("Docker managed traces require built-in Tempo")
        logs_active = prepare_log_collection(cfg)
        enabled_services = determine_enabled_services(
            cfg, logs_active=logs_active, tempo_active=tempo_active
        )
        # migrate hardcode postgres data dir if needed for determining dependency services
        migrate_hardcode_postgres_data_and_password(cfg, enabled_services)
        dependency_services = determine_dependency_services(cfg)
        plugin_services = prepare_plugin_services(cfg, s6_base_path, enabled_services)
        plugin_names = [service.name for service in plugin_services]
        enabled_services.extend(plugin_names)
        if len(dependency_services) == 0 and len(enabled_services) == 0:
            logger.info("No extra s6 services for gpustack to enable.")
        else:
            logger.info(
                "Enabled s6 services: %s, dependencies for gpustack: %s",
                enabled_services,
                dependency_services,
            )
        check_ports_availability(cfg, *enabled_services, extra_services=plugin_services)
        prepare_s6_overlay(
            enabled_services,
            dependency_services,
            s6_base_path,
            plugin_names=plugin_names,
            plugin_state_path=Path(cfg.data_dir) / "s6-plugin-services",
        )

        reserve_ports_against_ephemeral(cfg)
        if "postgres" in enabled_services:
            prepare_postgres_config(cfg)
        if cfg.gateway_mode == GatewayModeEnum.embedded:
            prepare_gateway_config(
                cfg, prepare_env("GPUSTACK_GATEWAY_CONFIG", "gateway")
            )
        elif cfg.use_trace_ingest_service():
            # The s6 receiver waits for migrations before it parses the CLI.
            prepare_env("GPUSTACK_GATEWAY_CONFIG", "gateway").write_text(
                f"GPUSTACK_API_PORT={cfg.get_api_port()}\n"
            )
        if use_builtin_grafana(cfg):
            prepare_observability_config(cfg)
        logger.info("Pre-run checks and setup completed successfully.")
    except Exception as e:
        logger.fatal(f"Failed to pre-check the configuration: {e}")
        sys.exit(1)


def ports_for_services(cfg: Config) -> Dict[int, str]:
    ports = {}
    is_server = cfg.server_role() in [Config.ServerRole.SERVER, Config.ServerRole.BOTH]
    is_worker = cfg.server_role() in [Config.ServerRole.WORKER, Config.ServerRole.BOTH]
    # postgres
    if not cfg.database_url and is_server:
        postgres_services.set_ports(cfg, ports)

    if cfg.gateway_mode == GatewayModeEnum.embedded:
        gateway_services.set_ports(cfg, ports)

    if use_builtin_grafana(cfg):
        observability_services.set_ports(cfg, ports)

    # gpustack server/worker
    gateway_disabled = cfg.gateway_mode == GatewayModeEnum.disabled
    enabled_tls = cfg.ssl_certfile is not None and cfg.ssl_keyfile is not None
    if is_server:
        ports[cfg.port] = gpustack_service_name
        ports[cfg.proxy_port] = gpustack_service_name
        if enabled_tls:
            ports[cfg.tls_port] = gpustack_service_name
        if not cfg.disable_metrics:
            ports[cfg.metrics_port] = gpustack_service_name
    if is_worker:
        ports[cfg.worker_port] = gpustack_service_name
        if not cfg.disable_worker_metrics:
            ports[cfg.worker_metrics_port] = gpustack_service_name
    # when gateway is disabled, api port is not required
    if not gateway_disabled:
        ports[cfg.api_port] = gpustack_service_name

    # After the direct assignments above, which do not check for conflicts,
    # so an ingest port equal to the API port is rejected here instead of
    # leaving the ingest service to fail on every bind. Only the embedded
    # gateway's sibling process binds a port on this host.
    if cfg.gateway_mode == GatewayModeEnum.embedded and cfg.usage_ingest_enabled():
        usage_ingest_services.set_ports(cfg, ports)

    if cfg.use_trace_ingest_service():
        trace_ingest_services.set_ports(cfg, ports)

    if cfg.use_builtin_tempo():
        trace_storage_services.set_ports(cfg, ports)

    if docker_managed_exports(cfg):
        managed_export_bridge.set_ports(cfg, ports)
        if cfg.managed_trace_export and is_server:
            managed_trace_receivers.set_ports(cfg, ports)

    return ports


def prepare_plugin_services(
    cfg: Config, s6_base_path: Path, enabled_services: List[str]
) -> List[S6Service]:
    services = []
    reserved = set(all_services()) | {gpustack_service_name}
    for name, plugin_class in iter_plugin_classes():
        if not (isinstance(plugin_class, type) and issubclass(plugin_class, Plugin)):
            continue
        try:
            configured = list(
                plugin_class.prepare_container_services(
                    cfg, s6_base_path, enabled_services
                )
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to prepare container services for {name}: {e}"
            ) from e
        for service in configured:
            if service.name in reserved:
                raise ValueError(
                    f"Plugin {name!r} returned reserved s6 service {service.name!r}"
                )
            services.append(service)
    return services


def check_ports_availability(
    cfg: Config, *services: str, extra_services: Sequence[S6Service] = ()
):
    active_services = [*services, gpustack_service_name]
    ports = ports_for_services(cfg)
    S6Services(*extra_services).set_ports(cfg, ports)
    ports_to_check = {
        port: service for port, service in ports.items() if service in active_services
    }
    should_fail = False
    for port, service in ports_to_check.items():
        if is_port_available(port):
            continue
        if is_port_reusable(port):
            # Only residual TCP state (e.g. TIME_WAIT from a process that
            # just exited) holds the port. The s6 services bind with
            # SO_REUSEADDR, the same way this probe just did, so the port
            # is effectively available for them.
            logger.info(
                f"Port {port} required for service '{service}' is held only by "
                "residual TCP state and will be rebound."
            )
            continue
        if service in trace_storage_services.services:
            # The Tempo longrun can retry independently of the Server.
            port_field = next(
                field
                for field in trace_storage_services.service_port_getters[service]
                if isinstance(field, str) and getattr(cfg, field) == port
            )
            logger.warning(
                "Port %s required for service '%s' is not available. GPUStack will "
                "continue to start. Set GPUSTACK_%s to an available port or set "
                "GPUSTACK_DISABLE_TRACING=true.",
                port,
                service,
                port_field.upper(),
            )
            continue
        message = f"Port {port} required for service '{service}' is not available."
        if service in trace_ingest_services.services:
            # Worker credentials must not be sent to an unrelated listener.
            message += (
                " Set GPUSTACK_TRACE_INGEST_PORT to an available port"
                " or set GPUSTACK_DISABLE_TRACING=true."
            )
        logger.error(message)
        should_fail = True
    if should_fail:
        raise Exception("One or more required ports are not available.")


def reserve_ports_against_ephemeral(cfg: Config):
    """
    Reserve gpustack's service and Ray port ranges against the kernel's
    ephemeral port range so outbound connections (by gpustack, higress, or
    any other sibling process sharing the netns) don't transiently squat on
    ports that Ray or inference servers will later bind().

    Runs here (in prerun) rather than inside the worker so the reservation
    is applied before any s6 service starts. Skipped on server-only hosts:
    the configured ranges are only bound by model instances and Ray, both
    of which run on worker hosts.
    """
    if cfg.server_role() not in [Config.ServerRole.WORKER, Config.ServerRole.BOTH]:
        return

    ranges = []
    for name in ("service_port_range", "ray_port_range"):
        value = getattr(cfg, name, None)
        if not value:
            continue
        try:
            ranges.append((name, parse_port_range(value)))
        except ValueError:
            logger.debug("Skipping unparseable %s=%r", name, value)
    if ranges:
        ensure_reserved_against_ephemeral(ranges)


def cleanup_s6_services(base_path: Path, *services: str):
    for service in services:
        service_path = base_path / service
        if service_path.exists():
            service_path.unlink()


def create_s6_services(base_path: Path, *services: str):
    for service in services:
        service_path = base_path / service
        service_path.parent.mkdir(parents=True, exist_ok=True)
        service_path.touch()


def migrate_hardcode_postgres_data_and_password(
    cfg: Config, enabled_services: List[str]
):
    if "postgres" not in enabled_services:
        return
    # following paths are hardcoded in the postgres s6 service scripts in v2.0.0.
    # in post 2.0.0 versions, we support custom data dir via cfg.data_dir.
    # here we migrate the data from hardcoded paths to the new paths if needed.
    pair = {
        Path("/var/lib/gpustack/postgres/data"): Path(cfg.postgres_base_dir()) / "data",
        Path("/var/lib/gpustack/postgres_root_pass"): Path(cfg.data_dir)
        / "postgres_root_pass",
        Path("/var/lib/gpustack/run/migration_done"): get_migration_done_file(cfg),
    }
    for hardcode_path, target_path in pair.items():
        if hardcode_path == target_path or not hardcode_path.exists():
            continue
        if target_path.exists():
            logger.warning(
                "Both PostgreSQL paths %s and %s exist. Using %s.",
                hardcode_path,
                target_path,
                target_path,
            )
            continue
        logger.info(
            f"Migrating hardcoded postgres file/dir {hardcode_path} to {target_path}"
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        move(hardcode_path, target_path)


def prepare_postgres_config(cfg: Config):
    # prepare postgres dirs
    # same reason as gateway_shared_config_dir
    config_path = prepare_env("GPUSTACK_POSTGRES_CONFIG", "postgresql")
    with open(config_path, "w") as f:
        f.write(f"DATA_DIR={cfg.data_dir}\n")
        f.write(f"LOG_DIR={cfg.log_dir}\n")
        f.write(f"EMBEDDED_DATABASE_PORT={cfg.database_port}\n")
        f.write(f"STATE_MIGRATION_DONE_FILE={get_migration_done_file(cfg)}\n")
        f.write(f"POSTGRES_DATA_DIR={os.path.join(cfg.postgres_base_dir(), 'data')}\n")


def get_migration_done_file(cfg: Config) -> Path:
    return Path(cfg.data_dir) / "run" / "state_migration_done"


def prepare_observability_config(cfg: Config):
    env_config_path = prepare_env("GPUSTACK_OBSERVABILITY_CONFIG", "observability")
    with open(env_config_path, "w") as f:
        f.write(f"DATA_DIR={cfg.data_dir}\n")
        f.write(f"LOG_DIR={cfg.log_dir}\n")
        f.write(f"PROMETHEUS_PORT={cfg.builtin_prometheus_port}\n")
        f.write(f"GF_SERVER_HTTP_PORT={cfg.builtin_grafana_port}\n")
        f.write(f"PROMETHEUS_DATA_DIR={os.path.join(cfg.data_dir, 'prometheus')}\n")
        f.write(f"GF_PATHS_DATA={os.path.join(cfg.data_dir, 'grafana')}\n")
        f.write(f"GF_PATHS_LOGS={os.path.join(cfg.log_dir, 'grafana')}\n")
        f.write(
            f"GF_PATHS_PLUGINS={os.path.join(cfg.data_dir, 'grafana', 'plugins')}\n"
        )

    prometheus_config_path = Path(
        os.getenv("PROMETHEUS_CONFIG_FILE", "/etc/prometheus/prometheus.yml")
    )
    prometheus_config_path.parent.mkdir(parents=True, exist_ok=True)
    prometheus_config = f"""# Managed by GPUStack
global:
  scrape_interval: 15s
  scrape_timeout: 10s
  evaluation_interval: 15s
scrape_configs:
  - job_name: gpustack-worker-discovery
    scrape_interval: 5s
    http_sd_configs:
      - url: "http://127.0.0.1:{cfg.metrics_port}/metrics/targets"
        refresh_interval: 1m
  - job_name: gpustack-proxy-worker-discovery
    scrape_interval: 5s
    proxy_url: "http://127.0.0.1:{cfg.get_proxy_port()}"
    # The forward proxy authenticates every request, so scrapes routed
    # through it present the derived gateway token. Prometheus sends this
    # as the Authorization header on the proxied absolute-URI request.
    authorization:
      credentials: "{cfg.get_derived_gateway_token()}"
    http_sd_configs:
      - url: "http://127.0.0.1:{cfg.metrics_port}/metrics/proxy-targets"
        refresh_interval: 1m
  - job_name: gpustack-server
    scrape_interval: 5s
    static_configs:
      - targets:
          - 127.0.0.1:{cfg.metrics_port}
"""

    if cfg.gateway_mode == GatewayModeEnum.embedded:
        pilot_status_port = os.getenv('GATEWAY_PILOT_AGENT_METRICS_PORT', '15020')
        prometheus_config += f"""  - job_name: gpustack-gateway
    metrics_path: /stats/prometheus
    scrape_interval: 5s
    static_configs:
      - targets:
          - 127.0.0.1:{pilot_status_port}
        labels:
          higress: {cfg.gateway_namespace}-higress-gateway
"""

    if cfg.gateway_mode == GatewayModeEnum.incluster:
        # The in-cluster gateway pods carry the standard prometheus.io/*
        # annotations (set by the higress-core chart), so pod service discovery
        # follows replicas and pod recreation without further configuration.
        # Discovery uses the server pod's own service account, which the chart
        # grants pods get/list/watch to.
        prometheus_config += f"""  - job_name: higress-gateway-pods
    metrics_path: /stats/prometheus
    scrape_interval: 5s
    kubernetes_sd_configs:
      - role: pod
        namespaces:
          names:
            - {cfg.gateway_namespace}
    relabel_configs:
      - source_labels: [__meta_kubernetes_pod_annotation_prometheus_io_scrape]
        action: keep
        regex: "true"
      - source_labels: [__meta_kubernetes_pod_name]
        action: keep
        regex: .*higress-gateway.*
      - source_labels: [__meta_kubernetes_pod_phase]
        action: keep
        regex: Running
      - source_labels: [__address__, __meta_kubernetes_pod_annotation_prometheus_io_port]
        action: replace
        regex: ([^:]+)(?::\\d+)?;(\\d+)
        replacement: $1:$2
        target_label: __address__
      - source_labels: [__meta_kubernetes_pod_annotation_prometheus_io_path]
        action: replace
        target_label: __metrics_path__
        regex: (.+)
      - source_labels: [__meta_kubernetes_namespace]
        target_label: namespace
      - source_labels: [__meta_kubernetes_pod_name]
        target_label: pod
      - target_label: higress
        replacement: {cfg.gateway_namespace}-higress-gateway
"""

    prometheus_config_path.write_text(prometheus_config)
    # The config carries the gateway token, so keep it to the services that
    # read it. A read-only or exotic mount can refuse chmod even on a file
    # this process just wrote; failing to tighten the mode must not take
    # the whole server down with it.
    try:
        os.chmod(prometheus_config_path, 0o600)
    except OSError as e:
        logger.warning(
            f"Failed to restrict permissions on {prometheus_config_path}: {e}"
        )

    grafana_provisioning_dir = Path(
        os.getenv("GF_PATHS_PROVISIONING", "/etc/grafana/provisioning")
    )
    datasource_path = grafana_provisioning_dir / "datasources" / "datasource.yaml"
    datasource_path.parent.mkdir(parents=True, exist_ok=True)
    datasource_path.write_text(
        f"""apiVersion: 1

datasources:
  - name: Prometheus
    type: prometheus
    uid: prometheus
    url: http://127.0.0.1:{cfg.builtin_prometheus_port}/prometheus
    isDefault: true
    access: proxy
    editable: true
    orgId: 1
"""
    )


def determine_enabled_services(
    cfg: Config, logs_active: bool = False, tempo_active: bool = False
) -> List[str]:
    services = []
    is_server = cfg.server_role() in [
        Config.ServerRole.SERVER,
        Config.ServerRole.BOTH,
    ]
    # embedded database
    if cfg.database_url is None and is_server:
        services.extend(postgres_services.all_services())
    if is_server:
        services.extend(gpustack_stop_services.all_services())

    # gateway services
    if cfg.gateway_mode == GatewayModeEnum.embedded:
        services.extend(gateway_services.all_services())
        # The embedded gateway's usage reports go to a sibling process that
        # this container starts; elsewhere the ingest service is deployed
        # separately and named by usage_ingest_address.
        if cfg.usage_ingest_enabled():
            services.extend(usage_ingest_services.all_services())

    # embedded observability
    if use_builtin_grafana(cfg):
        services.extend(observability_services.all_services())
    if logs_active:
        services.extend(log_collection_services.all_services())
    if tempo_active:
        services.extend(trace_storage_services.all_services())
    if cfg.use_trace_ingest_service():
        services.extend(trace_ingest_services.all_services())

    return services


def use_builtin_grafana(cfg: Config) -> bool:
    if cfg.disable_builtin_observability:
        return False
    if cfg.grafana_url is not None:
        return False

    server_role = cfg.server_role() in [
        Config.ServerRole.SERVER,
        Config.ServerRole.BOTH,
    ]
    return server_role


def determine_dependency_services(cfg: Config) -> List[str]:
    dependencies = []

    if cfg.server_role() in [
        Config.ServerRole.SERVER,
        Config.ServerRole.BOTH,
    ]:
        # embedded database
        if cfg.database_url is None:
            dependencies.extend(postgres_services.dep_services)

        # migration
        old_db_file = Path(cfg.data_dir) / "database.db"
        should_migrate = (
            MIGRATION_DATA_DIR is not None or DATA_MIGRATION
        ) and old_db_file.exists()
        if should_migrate and MIGRATION_DATA_DIR is not None:
            logger.warning(
                "GPUSTACK_MIGRATION_DATA_DIR is deprecated. Migrating to %s.",
                cfg.data_dir,
            )
        # This is the hardcooded migration done file path
        migration_done = get_migration_done_file(cfg).exists()
        postgres_data_exists = (Path(cfg.data_dir) / "postgres" / "data").exists()
        if (
            cfg.database_url is None
            and should_migrate
            and not migration_done
            and not postgres_data_exists
        ):
            dependencies.extend(migration_services.dep_services)

    # gateway services
    if cfg.gateway_mode == GatewayModeEnum.embedded:
        dependencies.extend(gateway_services.dep_services)

    return dependencies


def _valid_s6_service_name(name: str) -> bool:
    return bool(
        name and name not in (".", "..") and not set(name).intersection("/\\\r\n\0")
    )


def _record_plugin_services(
    contents: Path, state_file: Path, plugin_names: Sequence[str]
) -> None:
    if not all(map(_valid_s6_service_name, plugin_names)):
        raise ValueError("Plugin returned an invalid s6 service name")
    try:
        previous = state_file.read_text().splitlines()
    except FileNotFoundError:
        previous = []
    cleanup_s6_services(contents, *filter(_valid_s6_service_name, previous))
    if plugin_names or previous:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(
            "".join(f"{name}\n" for name in sorted(set(plugin_names)))
        )


def prepare_s6_overlay(
    enabled_services: List[str],
    dependency_services: List[str],
    s6_base_path: Path = S6_BASE_PATH,
    *,
    plugin_names: Sequence[str] = (),
    plugin_state_path: Optional[Path] = None,
):
    s6_overlay_path = s6_base_path / "user/contents.d"
    s6_overlay_path.mkdir(parents=True, exist_ok=True)
    cleanup_s6_services(s6_overlay_path, *all_services())
    if plugin_state_path is not None:
        _record_plugin_services(s6_overlay_path, plugin_state_path, plugin_names)

    create_s6_services(
        s6_overlay_path, *(set(enabled_services) | set(dependency_services))
    )
    set_ingest_postgres_dependencies(s6_base_path, enabled_services)
    set_gateway_usage_ingest_dependency(s6_base_path, enabled_services)
    set_gpustack_stop_dependencies(s6_base_path, enabled_services)


def set_ingest_postgres_dependencies(s6_base_path: Path, enabled_services: List[str]):
    """Make ingest services start after, and stop before, the bundled PostgreSQL.

    s6 stops a service before its dependencies, so the dependency keeps the
    database up while the ingest service drains its last flush. A dependency
    on a service that is not enabled would start it, so the marker is added
    and removed here rather than shipped in the image: with an external
    database there is no PostgreSQL service to depend on.
    """
    for name in ("usage-ingest", "trace-ingest"):
        marker = s6_base_path / name / "dependencies.d" / "postgres"
        if name in enabled_services and "postgres" in enabled_services:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        else:
            marker.unlink(missing_ok=True)


def set_gateway_usage_ingest_dependency(
    s6_base_path: Path, enabled_services: List[str]
):
    """Make gateway stop before usage-ingest when both run in this container.

    s6 stops a service before its dependencies, so the dependency keeps
    usage-ingest (and transitively the bundled PostgreSQL) running while Envoy
    drains and flushes its final usage reports. A dependency on a disabled
    service would start it, so the marker is added and removed dynamically.
    """
    marker = s6_base_path / "gateway" / "dependencies.d" / "usage-ingest"
    if {"gateway", "usage-ingest"} <= set(enabled_services):
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    else:
        marker.unlink(missing_ok=True)


def set_gpustack_stop_dependencies(s6_base_path: Path, enabled_services: List[str]):
    """Order gpustack-stop after gateway and before bundled PostgreSQL.

    In s6-rc teardown, gpustack-stop stops the gpustack start CMD process after
    gateway drains (in parallel with usage-ingest) and before bundled
    PostgreSQL stops when enabled, so in-process usage buffers flush cleanly
    against both bundled and external databases.
    """
    enabled = set(enabled_services)
    postgres_marker = s6_base_path / "gpustack-stop" / "dependencies.d" / "postgres"
    if {"gpustack-stop", "postgres"} <= enabled:
        postgres_marker.parent.mkdir(parents=True, exist_ok=True)
        postgres_marker.touch()
    else:
        postgres_marker.unlink(missing_ok=True)

    gateway_marker = s6_base_path / "gateway" / "dependencies.d" / "gpustack-stop"
    if {"gateway", "gpustack-stop"} <= enabled:
        gateway_marker.parent.mkdir(parents=True, exist_ok=True)
        gateway_marker.touch()
    else:
        gateway_marker.unlink(missing_ok=True)


def prepare_env(env_name: str, scope: str, env_file_name: str = ".env") -> Path:
    config_path = os.getenv(env_name)
    if config_path is None:
        base_dir = Path(os.getenv("GPUSTACK_RUN_DIR", "/run/gpustack"))
        config_path = base_dir / scope / env_file_name
    else:
        config_path = Path(config_path)

    config_path.parent.mkdir(parents=True, exist_ok=True)
    return config_path
