from glob import escape as escape_glob
import json
import logging
import os
from pathlib import Path
import re
import secrets
from string import Template

from gpustack_runtime import envs as runtime_envs

from gpustack.config.config import Config
from gpustack.logging import validate_log_export_config
from gpustack.schemas.config import GatewayModeEnum
from gpustack.utils.atomic_file import write_text_atomically
from gpustack.utils.path_security import resolve_safe_path

logger = logging.getLogger(__name__)

ALLOY_LOG_TEMPLATE = Path("/etc/gpustack/logging/docker.alloy.tmpl")
_DOCKER_MOUNTINFO = Path("/proc/self/mountinfo")
_DOCKER_CONTAINER_MOUNT = re.compile(r"/containers/([0-9a-f]{64})/[^/]+$")


def _log_export_options(cfg: Config) -> dict:
    endpoint = cfg.log_otlp_endpoint or ""
    authorization = (
        cfg.log_otlp_authorization.get_secret_value()
        if cfg.log_otlp_authorization
        else ""
    )
    headers = (
        f'{{"Authorization" = {json.dumps(authorization)}}}' if authorization else "{}"
    )
    return {
        "endpoint": json.dumps(endpoint),
        "headers": headers,
        "ca_file": json.dumps(cfg.log_otlp_ca_file or ""),
        "managed": "",
    }


def _docker_application_log_receiver(*, managed: bool = False) -> str:
    # Docker bind-mounts these generated files even with a custom hostname
    # or a private cgroup namespace.
    container_ids = set()
    try:
        for line in _DOCKER_MOUNTINFO.read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) < 5 or fields[4] not in (
                "/etc/hostname",
                "/etc/hosts",
                "/etc/resolv.conf",
            ):
                continue
            match = _DOCKER_CONTAINER_MOUNT.search(fields[3])
            if match:
                container_ids.add(match[1])
    except OSError:
        pass

    if len(container_ids) != 1:
        logger.warning("Unable to identify this Docker container for application logs")
        return ""

    (container_id,) = container_ids
    host = runtime_envs.GPUSTACK_RUNTIME_DOCKER_HOST.removeprefix("http+")
    if managed and host.startswith("unix://"):
        socket = Path(host.removeprefix("unix://"))
        if not socket.is_socket() or not os.access(socket, os.W_OK):
            logger.warning("Docker socket unavailable for managed application logs")
            return ""
    return f'''loki.source.docker "application" {{
  host = {json.dumps(host)}
  targets = [{{"__meta_docker_container_id" = {json.dumps(container_id)}}}]
  forward_to = [otelcol.receiver.loki.application.receiver]
}}

otelcol.receiver.loki "application" {{
  output {{
    logs = [gpustack.logs.export.application]
  }}
}}'''


def docker_worker_logs(cfg: Config) -> bool:
    """Only a standalone Docker Worker needs a local log forwarding proxy."""
    return (
        getattr(cfg, "managed_log_export", False) is True
        and not cfg.log_pod_release
        and bool(os.getenv("GPUSTACK_RUN_DIR"))
        and "KUBERNETES_SERVICE_HOST" not in os.environ
        and cfg.server_role() == Config.ServerRole.WORKER
    )


def docker_managed_exports(cfg: Config) -> bool:
    """Helm owns its mounted secret and collection configuration."""
    if "KUBERNETES_SERVICE_HOST" in os.environ:
        return False
    if cfg.server_role() == Config.ServerRole.WORKER:
        return docker_worker_logs(cfg)
    return cfg.managed_trace_export or cfg.managed_log_export


def _render_logs(cfg: Config, state: Path) -> str:
    from gpustack.worker.log_export import ENGINE_LOG_EXPORT_DIR

    options = _log_export_options(cfg)
    if cfg.managed_log_export:
        options.update(
            endpoint='"http://127.0.0.1:19318/v1/logs"',
            headers="{}",
            managed="\n  managed = true\n  auth = otelcol.auth.bearer.managed.handler",
        )
    directory = escape_glob(str(Path(cfg.log_dir)))
    engine = [
        f"{directory}/{ENGINE_LOG_EXPORT_DIR}/archives/*/{name}{suffix}"
        for name in (
            "container.log",
            "container.workload-*.log",
            "component.sglang_smg.log",
        )
        for suffix in ("", ".[0-9]*")
    ]
    higress_receiver = ""
    if cfg.gateway_mode == GatewayModeEnum.embedded and not docker_worker_logs(cfg):
        higress = [
            f"{directory}/higress/access.log{suffix}" for suffix in ("", ".[1-5]")
        ]
        higress_receiver = f'''otelcol.receiver.filelog "higress" {{
  include = {json.dumps(higress)}
  start_at = "end"
  storage = otelcol.storage.file.offsets.handler

  output {{
    logs = [gpustack.logs.export.higress]
  }}
}}'''

    return Template(ALLOY_LOG_TEMPLATE.read_text()).substitute(
        **options,
        offsets=json.dumps(str(state)),
        application_receiver=_docker_application_log_receiver(
            managed=cfg.managed_log_export
        ),
        engine=json.dumps(engine),
        higress_receiver=higress_receiver,
    )


def _render_traces(cfg: Config) -> str:
    if not cfg.use_builtin_tempo():
        raise ValueError("Docker managed traces require built-in Tempo")
    tls = Path(cfg.get_trace_tls_dir())
    files = {
        "server_cert": "server.crt",
        "server_key": "server.key",
        "client_cert": "client.crt",
        "client_key": "client.key",
        "ca_file": "ca.crt",
    }
    credentials = {}
    for name, filename in files.items():
        path = resolve_safe_path(filename, tls)
        if not path.is_file():
            raise ValueError("Missing Tempo credentials for managed traces")
        credentials[name] = json.dumps(str(path))
    template = ALLOY_LOG_TEMPLATE.with_name("docker-traces.alloy.tmpl")
    return Template(template.read_text()).substitute(
        **credentials,
        tempo=json.dumps(f"https://127.0.0.1:{cfg.builtin_tempo_otlp_http_port}"),
    )


def prepare_log_collection(cfg: Config) -> bool:
    """Render the Docker Alloy pipelines and report whether s6 should start Alloy."""
    managed = docker_managed_exports(cfg)
    if (cfg.managed_trace_export or cfg.managed_log_export) and not managed:
        return False

    try:
        run = os.getenv("GPUSTACK_RUN_DIR") or "/run/gpustack"
        directory = resolve_safe_path("logging", run, allow_base_itself=False)
        path = directory / "config.alloy"
        path.unlink(missing_ok=True)
        token = directory / "managed-token"
        if "KUBERNETES_SERVICE_HOST" not in os.environ:
            token.unlink(missing_ok=True)
        state = Path(cfg.data_dir) / "log-collector"
        sections = []
        if managed:
            token = resolve_safe_path("managed-token", directory)
            sections.append(
                'local.file "managed_token" {\n'
                f'  filename = {json.dumps(str(token))}\n'
                '  is_secret = true\n}\n\n'
                'otelcol.auth.bearer "managed" {\n'
                '  token = local.file.managed_token.content\n}'
            )
        if cfg.managed_trace_export and not docker_worker_logs(cfg):
            sections.append(_render_traces(cfg))
        if not cfg.log_pod_release and validate_log_export_config(cfg):
            sections.append(_render_logs(cfg, state))
        elif cfg.managed_log_export:
            raise ValueError("Docker managed logs require local collection")
        if not sections:
            return False

        write_text_atomically(path.with_name("storage-path"), str(state / "alloy"))
        if managed:
            write_text_atomically(token, secrets.token_urlsafe(32))
        # Direct exports may include credentials. Atomic replacement uses 0600.
        write_text_atomically(path, "\n\n".join(sections))
    except (OSError, TypeError, KeyError, ValueError) as exc:
        if managed:
            raise ValueError("Unable to prepare managed Docker telemetry") from None
        logger.error("Unable to enable application log collection: %s", exc)
        return False
    return True
