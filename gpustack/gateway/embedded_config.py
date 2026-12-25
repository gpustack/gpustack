import json
import logging
import os
from pathlib import Path
from typing import Optional

import yaml

from gpustack.logging import log_export_configured
from gpustack.config.config import Config
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    HIGRESS_CONFIGMAP,
    HIGRESS_DEFAULT_CONFIG,
    configure_higress_access_log_context,
    get_ingress_tracing_envoyfilter,
)
from gpustack.utils.atomic_file import write_text_atomically

logger = logging.getLogger(__name__)

_HIGRESS_TRACING_FILTER = "gpustack-otel-tracing"


def prepare_gateway_config(cfg: Config, config_path: Path) -> None:
    """Prepare files consumed by the embedded Higress services."""
    higress_embedded_kubeconfig = Path(cfg.higress_base_dir()) / "kubeconfig"

    if (
        cfg.use_trace_index()
        and not cfg.use_builtin_tempo()
        and not cfg.trace_receiver_tls_dir
    ):
        from gpustack.observability.tempo import prepare_tempo_credentials

        prepare_tempo_credentials(Path(cfg.get_trace_receiver_tls_dir()), "127.0.0.1")
    _prepare_higress_observability(
        higress_embedded_kubeconfig.parent / "apiserver",
        cfg.server_trace_endpoint,
        log_enabled=log_export_configured(cfg),
        tls_dir=cfg.get_trace_receiver_tls_dir(),
    )
    local_usage_ingest = cfg.usage_ingest_enabled() and not cfg.usage_ingest_address
    with open(config_path, "w") as f:
        f.write(f"DATA_DIR={cfg.data_dir}\n")
        f.write(f"LOG_DIR={cfg.log_dir}\n")
        f.write(f"GATEWAY_HTTP_PORT={cfg.get_gateway_port()}\n")
        f.write(f"GATEWAY_HTTPS_PORT={cfg.tls_port}\n")
        f.write(f"GATEWAY_CONCURRENCY={cfg.gateway_concurrency}\n")
        f.write(f"GPUSTACK_API_PORT={cfg.get_api_port()}\n")
        f.write(
            f"GPUSTACK_USAGE_INGEST_ENABLED={'true' if local_usage_ingest else 'false'}\n"
        )
        f.write(f"GPUSTACK_USAGE_INGEST_PORT={cfg.usage_ingest_port}\n")
        f.write(f"EMBEDDED_KUBECONFIG_PATH={higress_embedded_kubeconfig}\n")
    with open(higress_embedded_kubeconfig, "w") as f:
        f.write(
            f"""apiVersion: v1
kind: Config
clusters:
  - name: higress
    cluster:
      server: https://127.0.0.1:{os.getenv('APISERVER_PORT', '18443')}
      insecure-skip-tls-verify: true
users:
  - name: higress-admin
    user: {{}}
contexts:
  - name: higress
    context:
      cluster: higress
      user: higress-admin
current-context: higress
"""
        )


def _backfill_mesh_drain_defaults(mesh: dict, defaults: dict) -> bool:
    """Backfill missing Envoy drain settings on upgraded ConfigMaps.

    Existing values are preserved so operator overrides survive upgrades.
    """
    if not isinstance(mesh, dict) or not isinstance(defaults, dict):
        return False
    default_proxy = defaults.get("defaultConfig")
    if not isinstance(default_proxy, dict):
        return False
    proxy_cfg = mesh.get("defaultConfig")
    if proxy_cfg is None:
        proxy_cfg = {}
        mesh["defaultConfig"] = proxy_cfg
    elif not isinstance(proxy_cfg, dict):
        return False
    changed = False
    for key in ("terminationDrainDuration",):
        if key not in proxy_cfg and key in default_proxy:
            proxy_cfg[key] = default_proxy[key]
            changed = True
    return changed


def _set_higress_access_log_context(
    configmap_path: Path, template: dict, *, trace_enabled: bool, log_enabled: bool
) -> None:
    defaults = yaml.safe_load(template["data"]["mesh"])
    configmap = (
        yaml.safe_load(configmap_path.read_text())
        if configmap_path.exists()
        else template
    )
    mesh = yaml.safe_load(configmap["data"]["mesh"])
    access_log_changed = configure_higress_access_log_context(
        mesh, defaults, trace_enabled=trace_enabled, log_enabled=log_enabled
    )
    drain_changed = _backfill_mesh_drain_defaults(mesh, defaults)
    if access_log_changed or drain_changed:
        configmap["data"]["mesh"] = yaml.safe_dump(mesh, sort_keys=False)
        write_text_atomically(
            configmap_path, yaml.safe_dump(configmap, sort_keys=False)
        )
    if log_enabled and not _supports_higress_log_collection(mesh):
        logger.warning(
            "Could not verify the Higress access-log template. Check that emitted "
            "records are JSON with string path and request_id fields."
        )


def _supports_higress_log_collection(mesh: dict) -> bool:
    if not isinstance(mesh, dict):
        return False
    try:
        fields = json.loads(mesh.get("accessLogFormat", ""))
    except (TypeError, ValueError, RecursionError):
        return False
    return isinstance(fields, dict) and all(
        isinstance(fields.get(field), str) for field in ("path", "request_id")
    )


def _prepare_higress_observability(
    apiserver_dir: Path,
    endpoint: Optional[str],
    *,
    log_enabled: bool,
    tls_dir: Optional[str] = None,
) -> None:
    """Configure the embedded gateway before the file-backed API server starts."""
    configmap_path = apiserver_dir / HIGRESS_CONFIGMAP
    filter_path = apiserver_dir / "envoyfilters" / f"{_HIGRESS_TRACING_FILTER}.yaml"
    template = yaml.safe_load((HIGRESS_DEFAULT_CONFIG / HIGRESS_CONFIGMAP).read_text())
    resource = get_ingress_tracing_envoyfilter(
        _HIGRESS_TRACING_FILTER,
        template["metadata"]["namespace"],
        endpoint,
        tls_dir=tls_dir,
    )
    write_text_atomically(
        filter_path,
        yaml.safe_dump(
            resource.model_dump(mode="json", exclude_none=True), sort_keys=False
        ),
    )
    enabled = bool(endpoint) or log_enabled
    if enabled or configmap_path.exists():
        _set_higress_access_log_context(
            configmap_path,
            template,
            trace_enabled=bool(endpoint),
            log_enabled=log_enabled,
        )
