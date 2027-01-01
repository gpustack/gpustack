from enum import Enum
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from gpustack import __benchmark_runner_version__
from gpustack.utils.network import check_gateway_upstream


class GatewayModeEnum(str, Enum):
    """
    For both server and worker gateway mode
    auto - automatically detect the gateway mode
    embedded - use the embedded gateway(server)
    incluster - connect to an in-cluster gateway(server)
    external - connect to an external gateway(server)
    disabled - disable the gateway(server/worker)

    The support of worker gateway mode is reserved for future use.
    Only incluster and external modes are supported for worker.
    """

    auto = "auto"
    embedded = "embedded"
    incluster = "incluster"
    external = "external"
    disabled = "disabled"


class GatewayWatchIsolationEnum(str, Enum):
    """
    How the server keeps its /v2 API route out of the inference Wasm filters,
    so long-lived Watch streams stop pinning old Wasm VM generations.

    auto - enable when the gateway is known to support disabling a Wasm filter
           per route (Higress >= 2.2.8); off with a warning when the version
           cannot be determined
    on - enable whenever the gateway is not disabled, whatever its version
    off - never create the resources, and delete the ones this server created
    """

    auto = "auto"
    on = "on"
    off = "off"


class ModelInstanceProxyModeEnum(str, Enum):
    """
    Enum for Model Instance Proxy Mode
    WORKER - Proxy through the worker
    DIRECT - Direct access to the model instance
    DELEGATED - Preserved for proxying through cluster gateway (not implemented yet)
    TUNNEL - Worker dials out to the server over a tunnel (for workers behind firewall/NAT)
    """

    WORKER = "worker"
    DIRECT = "direct"
    DELEGATED = "delegated"
    TUNNEL = "tunnel"


class SensitivePredefinedConfig(BaseModel):
    """Fields delivered as env with the worker registration command.

    Membership means a field is emitted into the registration env (read by
    the worker before its first connection to the server), excluded from
    the runtime worker-config broadcast, and included in a cloud
    instance's config.yaml. ``huggingface_token`` rides this channel
    because spawned subprocesses need it as env; ``insecure_tls`` because
    TLS is negotiated at that first connection, before any runtime
    delivery could arrive.
    """

    # Common options
    huggingface_token: Optional[str] = Field(
        default=None, json_schema_extra={"env_var": "HF_TOKEN"}
    )
    # Skip TLS verification of the server on GPUStack's own HTTPS
    # connections. A worker also accepts it directly via --insecure-tls,
    # the config file, or GPUSTACK_INSECURE_TLS alone.
    insecure_tls: Optional[bool] = None


class PredefinedConfig(SensitivePredefinedConfig):
    # Common options
    debug: bool = False
    cache_dir: Optional[str] = None
    log_dir: Optional[str] = None
    bin_dir: Optional[str] = None
    benchmark_dir: Optional[str] = None
    system_default_container_registry: Optional[str] = None
    container_namespace: Optional[str] = None
    image_name_override: Optional[str] = None
    image_repo: str = "gpustack/gpustack"
    benchmark_image_repo: str = (
        f"gpustack/benchmark-runner:{__benchmark_runner_version__}"
    )
    gateway_mode: GatewayModeEnum = GatewayModeEnum.auto
    gateway_kubeconfig: Optional[str] = None
    gateway_upstream_server_address: Optional[str] = None
    gateway_namespace: str = "higress-system"
    service_discovery_name: Optional[str] = None

    # Worker options
    worker_ifname: Optional[str] = None
    disable_worker_metrics: bool = False
    worker_port: int = 10150
    worker_metrics_port: int = 10151
    service_port_range: Optional[str] = "40000-40063"
    ray_port_range: Optional[str] = "41000-41999"
    benchmark_max_duration_seconds: Optional[int] = None
    system_reserved: Optional[dict] = None
    pipx_path: Optional[str] = None

    @field_validator("gateway_upstream_server_address", mode="before")
    @classmethod
    def _validate_gateway_upstream_server_address(cls, v):
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("gateway_upstream_server_address must be a string")
        raw = v.strip()
        if not raw:
            return None
        from urllib.parse import urlsplit

        entries = []
        for part in raw.split(","):
            entry = part.strip()
            if not entry or any(ch.isspace() for ch in entry) or "://" in entry:
                raise ValueError(
                    f"Invalid gateway_upstream_server_address entry {part!r}: "
                    "expected host:port"
                )
            parsed = urlsplit(f"//{entry}")
            try:
                port = parsed.port
            except ValueError as e:
                raise ValueError(
                    f"Invalid gateway_upstream_server_address entry {part!r}: {e}"
                ) from None
            if (
                not parsed.hostname
                or port is None
                or not (1 <= port <= 65535)
                or parsed.path
                or parsed.query
                or parsed.fragment
                or parsed.username is not None
                or parsed.password is not None
            ):
                raise ValueError(
                    f"Invalid gateway_upstream_server_address entry {part!r}: "
                    "expected host:port"
                )
            entries.append(entry)
        addresses = ",".join(entries)
        try:
            check_gateway_upstream(addresses)
        except ValueError as e:
            raise ValueError(
                f"Invalid gateway_upstream_server_address {raw!r}: {e}"
            ) from None
        return addresses

    @field_validator("system_reserved", mode="before")
    @classmethod
    def _validate_system_reserved(cls, v):
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError("system_reserved must be a dict")
        for key in ("ram", "vram", "memory", "gpu_memory"):
            if key not in v or v[key] is None:
                continue
            raw = v[key]
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(
                    f"system_reserved.{key} must be a non-negative integer (GiB), got {raw!r}"
                )
            if raw < 0:
                raise ValueError(f"system_reserved.{key} must be non-negative")
        return v

    tools_download_base_url: Optional[str] = None
    enable_hf_transfer: bool = False  # Deprecated
    enable_hf_xet: bool = False  # Deprecated
    proxy_mode: Optional[ModelInstanceProxyModeEnum] = None


class PredefinedConfigNoDefaults(PredefinedConfig):
    debug: Optional[bool] = None
    disable_worker_metrics: Optional[bool] = None
    enable_hf_transfer: Optional[bool] = None  # Deprecated
    enable_hf_xet: Optional[bool] = None  # Deprecated
    worker_port: Optional[int] = None
    worker_metrics_port: Optional[int] = None
    service_port_range: Optional[str] = None
    ray_port_range: Optional[str] = None
    benchmark_max_duration_seconds: Optional[int] = None
    image_repo: Optional[str] = None
    benchmark_image_repo: Optional[str] = None
    gateway_mode: Optional[str] = None
    gateway_namespace: Optional[str] = None
    # Cluster default read by each P/D instance at startup.
    kv_transfer_ifname: Optional[str] = None


class PredefinedConfigPublic(PredefinedConfigNoDefaults):
    """Worker settings with credentials masked in public responses."""

    model_config = ConfigDict(from_attributes=True)
    huggingface_token: Optional[SecretStr] = None


def parse_base_model_to_env_vars(
    config: BaseModel,
) -> dict[str, str]:
    env_vars = {}
    for field_name, field in config.__class__.model_fields.items():
        extra = getattr(field, 'json_schema_extra', None) or {}
        env_var = extra.get("env_var")
        if env_var is None:
            # assuming the field name is in snake_case
            env_var = f"GPUSTACK_{field_name.upper()}"
        value = getattr(config, field_name)
        if value is not None:
            if isinstance(value, bool):
                env_vars[env_var] = "true" if value else "false"
            else:
                env_vars[env_var] = str(value)
    return env_vars
