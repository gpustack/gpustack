import ipaddress
import logging
import os
import re
import secrets
import socket
import uuid
from enum import Enum
from typing import Any, Callable, List, Literal, Optional, Dict
from urllib.parse import urlparse

import httpx
import hmac
import hashlib

from gpustack_runtime.detector import (
    manufacturer_to_backend,
    available_manufacturers,
    available_backends,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict
from gpustack.security import DEFAULT_JWT_TOKEN_EXPIRE_MINUTES
from gpustack.utils import validators
from gpustack.utils.url_security import URLSecurityError, validate_http_url
from gpustack.validation.scheduler import SchedulerValidation
from gpustack.schemas.workers import (
    CPUInfo,
    FileSystemInfo,
    GPUDeviceStatus,
    KernelInfo,
    MemoryInfo,
    MountPoint,
    OperatingSystemInfo,
    SwapInfo,
    SystemInfo,
    UptimeInfo,
    GPUDevicesStatus,
    GPUNetworkInfo,
)
from gpustack.schemas.users import AuthProviderEnum
from gpustack.schemas.config import (
    GatewayWatchIsolationEnum,
    ModelInstanceProxyModeEnum,
    PredefinedConfig,
    PredefinedConfigNoDefaults,
    GatewayModeEnum,
)
from gpustack import __operator_version__, envs
from gpustack.config.registration import (
    read_registration_token,
    read_worker_token,
    determine_default_registry,
    registration_token_filename,
    worker_token_filename,
)
from gpustack.ssl_context import make_ssl_context
from gpustack.utils.certificates import read_server_ca_bundle
from gpustack.utils.network import (
    get_first_non_loopback_ip,
    use_proxy_env_for_url,
)
from gpustack.utils.file import (
    CREDENTIAL_FILE_MODE,
    DATA_DIR_MODE,
    ensure_dir,
    restrict_permissions,
    write_credential_file,
)
from gpustack.utils import platform

_config = None

logger = logging.getLogger(__name__)


class GatewayPluginEntry(BaseModel):
    """Operator-supplied overrides for one gateway plugin.

    Deliberately a generic envelope: this module knows nothing about any
    individual plugin's settings, so adding a knob to a plugin never touches
    config.py. ``config`` is handed to the plugin's own module, which validates
    its slice against a model declaring exactly the fields it is willing to let
    an operator set -- for a plugin that makes access decisions that whitelist
    is load-bearing, since some of its config fields would be a way to grant
    access rather than to configure it.

    The scope of this section is "what ends up in the WasmPlugin CR". Knobs
    that govern how the *server* maintains that CR stay in ``gpustack.envs``,
    which keeps the two mechanisms honest about when a change takes effect:
    here, on the next reconcile; there, on restart.
    """

    model_config = ConfigDict(extra="forbid")

    # Where Envoy pulls the module from, replacing the URL derived from the
    # plugin manifest. Set both this and ``sha256`` when pointing at a build
    # the manifest does not carry.
    url: Optional[str] = None
    sha256: Optional[str] = None
    # Constrained rather than free text: an unrecognised value is only refused
    # by the Kubernetes API, i.e. once per reconcile, forever, with the failure
    # nowhere near the thing that caused it.
    image_pull_policy: Optional[
        Literal["UNSPECIFIED_POLICY", "IfNotPresent", "Always"]
    ] = None
    # Passed through to the plugin module for validation; shaped like the CR's
    # own ``defaultConfig`` so an operator can transcribe field paths straight
    # out of the plugin's documentation.
    config: Dict[str, Any] = {}


class WorkerConfig(PredefinedConfig):
    # common config which should be dynamic or not configurable
    data_dir: Optional[str] = None
    advertise_address: Optional[str] = None
    # Worker options which are different for each worker
    token: Optional[str] = None
    server_url: Optional[str] = None
    worker_ip: Optional[str] = None
    worker_name: Optional[str] = None
    worker_trace_proxy_port: Optional[int] = Field(default=None, gt=0, le=65535)
    # Local startup setting for the NIXL KV transfer interface. With no
    # explicit device from Worker, startup, or cluster settings, the worker
    # interface is the fallback on a host with a single candidate interface.
    #
    # P/D instances read the cluster default separately at deployment time.
    kv_transfer_ifname: Optional[str] = None


class Config(WorkerConfig, BaseSettings):
    """A class used to define GPUStack configuration.

    Attributes:
        port: Port to bind the server to. Default is 80.
        tls_port: Port to bind the TLS server to. Default is 443.
        api_port: Port to bind the gpustack API server to. Default is 30080.
        usage_ingest_port: Port to bind the gateway usage-ingest service to. Default is 30081.
        usage_ingest_address: host:port of an ingest service running outside this host; unset uses loopback with the embedded gateway.
        disable_usage_ingest: Serve gateway usage reports from the API server instead of the usage-ingest service.
        advertise_address: The address to expose for external access. Auto-detected by default.
        debug: Enable debug mode.
        data_dir: Directory to store data. Default is OS specific.
        huggingface_token: User Access Token to authenticate to the Hugging Face Hub.

        metrics_port: Port to expose metrics on.
        disable_metrics: Disable server metrics.
        ssl_keyfile: Path to the SSL key file.
        ssl_certfile: Path to the SSL certificate file.
        ssl_ca_certfile: Path to the CA bundle workers use to verify the server.
        database_url: URL of the database.
        redis_url: URL of the Redis used by features that need shared,
                    fast state (e.g. LB plugin's shared state backend).
                    Format: redis://host[:port][/db]. No credentials
                    (they would be materialized in the gateway CR) and
                    no TLS (rediss://): the LB plugin's redis client
                    has no TLS knob. A bare Kubernetes Service name
                    resolves in the gateway namespace; use a fully
                    qualified DNS name when Redis is elsewhere.
        disable_worker: (Deprecated) Disable embedded worker.
        enable_worker: Enable embedded worker.
        bootstrap_password: Password for the bootstrap admin user.
        jwt_secret_key: Secret key for JWT. Auto-generated by default.
        jwt_token_expire_minutes: Web UI session token lifetime in minutes.
        log_stream_timeout_seconds: Total timeout for live log requests to workers.
        force_auth_localhost: (Deprecated, no-op) Localhost callers are always authenticated.
                              Retained for backwards compatibility.
        scheduler_validation: Optional server mandate for engine compatibility checks.
        disable_update_check: Disable update check.
        update_check_url: URL to check for updates.
        ota_server_url: URL of the OTA server the official content sources are read
                        from. Defaults to the public OTA server.
        model_catalog_file: Path or URL to the model catalog file.

        token: Shared secret used to register worker.
        server_url: URL of the server.
        worker_ip: IP address of the worker node. Auto-detected by default.
        worker_ifname: Network interface name of the worker node. Auto-detected by default.
        worker_name: Name of the worker node. Use the hostname by default.
        kv_transfer_ifname: Worker startup setting for KV transfer in built-in vLLM NIXL and
                   SGLang NIXL. Passed to UCX_NET_DEVICES as a device or device list.
        disable_worker_metrics: Disable worker metrics.
        worker_metrics_port: Port to expose metrics on.
        worker_port: Port to bind the worker to.
        service_port_range: Port range for inference services, specified as a string in the form 'N1-N2'. Both ends of the range are inclusive. Default is '40000-40063'.
        ray_port_range: Port range for Ray services(vLLM distributed deployment using), specified as a string in the form 'N1-N2'. Both ends of the range are inclusive. Default is '41000-41999'.
        log_dir: Directory to store logs.
        bin_dir: Directory to store additional binaries, e.g., versioned backend executables.
        benchmark_dir: Directory to store benchmark results.
        benchmark_max_duration_seconds: Max duration for a benchmark before timeout. Disabled when unset.
        pipx_path: Path to the pipx executable, used to install versioned backends.
        system_reserved: Reserved system resources.
        tools_download_base_url: Base URL to download dependency tools.
        enable_hf_transfer: [Deprecated] No-op since huggingface_hub v1.0 removed hf_transfer support; hf_xet is now the default downloader.
        enable_cors: Enable CORS in server.
        allow_origins: A list of origins that should be permitted to make cross-origin requests.
        allow_credentials: Indicate that cookies should be supported for cross-origin requests.
        allow_methods: A list of HTTP methods that should be allowed for cross-origin requests.
        allow_headers: A list of HTTP request headers that should be supported for cross-origin requests.
        server_external_url: Specified external URL for the server.
        system_default_container_registry: Default registry for container images (server and inference images). Images are expected under the 'gpustack' namespace; for multi-level namespaces keep 'gpustack' as the last level and set this to the parent path.
        container_namespace: Namespace for default GPUStack container images, including worker, runner and runtime images. Explicit worker image overrides take precedence.
        image_name_override: Force override of the image name.
        image_repo: Repository for the container images. When the image lives outside the 'gpustack' namespace (e.g. 'gpustack-ai/gpustack'), point system_default_container_registry to the parent namespace path and set this to the remaining repository path.
        service_discovery_name: Name of the service discovery service in DNS. Only useful when deployed in Kubernetes with service discovery.
        gateway_mode: Gateway deployment mode. Options are 'auto', 'embedded', 'incluster', 'external', 'disabled'. Default is 'auto'.
        gateway_kubeconfig: Path to the kubeconfig file for gateway. Only used when gateway_mode is 'external'.
        gateway_watch_isolation: Keep the server's /v2 API route out of the inference Wasm filters. Options are 'auto' (default: on when the gateway is Higress >= 2.2.8), 'on', 'off'.
        gateway_upstream_server_address: Comma-separated host:port server addresses for external gateway upstreams: IP addresses, or DNS names that share one port. Only used when gateway_mode is 'external'.
        gateway_concurrency: Number of concurrent connections for the embedded gateway. Default is 16.
        gateway_namespace: The namespace where the gateway component is deployed.
        namespace: Kubernetes namespace for GPUStack to deploy gateway routing rules and model instances.
        trusted_proxy_cidrs: CIDR networks of proxies in front of the gateway whose X-Forwarded-For
                             appends are honored when resolving the client IP. Unset means only the
                             entry the gateway appended is trusted, so forwarded headers cannot spoof
                             the source address.
        disable_builtin_observability: Disable embedded Grafana and Prometheus services.
        log_otlp_endpoint: Full OTLP/HTTP logs URL to enable structured log collection and export.
        log_query_url: Loki HTTP base URL for querying exported system logs.
        log_query_authorization: Authorization header for HTTPS Loki queries.
        log_query_ca_file: Custom CA bundle for HTTPS Loki queries.
        disable_tracing: Disable GPUStack-managed trace export and embedded Tempo.
        trace_otlp_endpoint: OTLP/gRPC host:port for exporting traces to an external receiver.
        trace_advertise_endpoint: OTLP/gRPC host:port to include in Worker registration when the default address is unreachable from Workers.
        trace_query_url: Base HTTP URL for querying traces from Tempo.
        prometheus_url: Base URL of an external Prometheus to query. When unset, the embedded one is used if it is enabled. Set this to keep the server's own metric queries working on a deployment that delegates observability to its own stack.
        grafana_url: Base URL for Grafana UI used by redirects and proxying. When unset, defaults to the embedded Grafana URL unless builtin observability is disabled.
        grafana_worker_dashboard_uid: Grafana dashboard UID for worker dashboard.
        grafana_model_dashboard_uid: Grafana dashboard UID for model dashboard.
        grafana_pd_dashboard_uid: Grafana dashboard UID for the prefill/decode dashboard,
            which a disaggregated model's monitoring link goes to instead of the model one.
        grafana_cache_service_dashboard_uid: Grafana dashboard UID for cache service dashboard.
        gateway_plugin_server_url: URL to fetch gateway plugin manifest for embedded gateway.
        shuihua_api_base_url: Base URL of the Shuihua API.
    """

    # Server options
    # Deprecated, as we using docker image to run the server, host is not used.
    host: Optional[str] = None
    # The port and tls_port are used in gateway configuration.
    port: Optional[int] = 80
    tls_port: Optional[int] = 443
    # The api_port is used in gpustack server/worker serving API requests.
    api_port: Optional[int] = 30080
    proxy_port: Optional[int] = 30079
    # Loopback port of the usage-ingest service, the process that receives the
    # embedded gateway's per-request usage reports so metering runs on its own
    # core instead of the server's event loop. The API server keeps serving the
    # same route for other gateway modes and as a fallback.
    usage_ingest_port: int = Field(default=30081, gt=0, le=65535)
    # Where the gateway should send usage reports when the ingest service does
    # not run on this host's loopback: ``host:port`` of a separate deployment.
    # Unset means loopback (embedded gateway) or no ingest service at all.
    usage_ingest_address: Optional[str] = None
    # Keep usage reports on the API server instead of the usage-ingest service.
    disable_usage_ingest: bool = False
    database_port: Optional[int] = 5432
    database_url: Optional[str] = None
    # Redis URL for features that need shared, fast state (the LB
    # plugin's shared-state backend, and enterprise features when the
    # enterprise edition is installed). redis://host[:port][/db] only:
    # credentialed urls are refused (they would be materialized in the
    # gateway CR) and so is rediss:// (the LB plugin's redis client has
    # no TLS knob).
    redis_url: Optional[str] = None
    disable_worker: Optional[bool] = None  # Deprecated
    enable_worker: bool = False
    bootstrap_password: Optional[str] = None
    jwt_secret_key: Optional[str] = None
    jwt_token_expire_minutes: int = Field(
        default=DEFAULT_JWT_TOKEN_EXPIRE_MINUTES,
        gt=0,
        le=365 * 24 * 60,
    )
    log_stream_timeout_seconds: int = Field(
        default_factory=lambda: min(max(0, envs.PROXY_TIMEOUT), 365 * 24 * 3600),
        ge=0,
        le=365 * 24 * 3600,
    )
    resources: Optional[dict] = None
    ssl_keyfile: Optional[str] = None
    ssl_certfile: Optional[str] = None
    ssl_ca_certfile: Optional[str] = None
    # Deprecated, no-op. Localhost callers must always authenticate now.
    # Kept for backwards compatibility with existing config files
    # and CLI invocations. Will be removed in a future release.
    force_auth_localhost: Optional[bool] = None
    metrics_port: int = 10161
    disable_metrics: bool = False
    scheduler_validation: Optional[SchedulerValidation] = None
    disable_update_check: bool = False
    disable_openapi_docs: bool = False
    update_check_url: Optional[str] = None
    ota_server_url: Optional[str] = None
    model_catalog_file: Optional[str] = None
    enable_cors: bool = False
    allow_origins: Optional[List[str]] = ['*']
    allow_credentials: bool = False
    allow_methods: Optional[List[str]] = ['GET', 'POST']
    # The last one is what the UI sends with an edit of a deployment, to not
    # overwrite one that somebody else saved in between.
    allow_headers: Optional[List[str]] = [
        'Authorization',
        'Content-Type',
        'X-API-Key',
        'X-GPUStack-Expected-Updated-At',
    ]
    external_auth_type: Optional[str] = None  # external auth type
    # Human-readable name of the identity provider behind the active SSO
    # provider (e.g. "Okta"), shown on the login page's SSO button. When
    # it is unset or blank, the login page falls back to the protocol
    # name in ``external_auth_type``. Global rather than per-provider
    # because ``init_auth`` activates at most one provider.
    external_auth_provider_name: Optional[str] = None
    external_auth_name: Optional[str] = None  # external auth name
    external_auth_full_name: Optional[str] = None  # external auth full name
    external_auth_avatar_url: Optional[str] = None  # external auth avatar url
    external_auth_default_inactive: bool = False  # external auth default inactive
    # Skip TLS verification for the external-auth IdP handshake (OIDC/CAS).
    # Testing against self-signed IdPs only; never enable in production.
    external_auth_insecure_skip_tls_verify: bool = False
    # Group sync. ``external_auth_groups`` is the OIDC claim name or
    # SAML AttributeStatement key that carries the user's group list.
    # Sane defaults are provider-specific (OIDC usually emits
    # ``groups``; SAML varies widely — ``memberOf``,
    # ``http://schemas.xmlsoap.org/claims/Group``, custom names),
    # so this stays ``None`` until the admin sets it explicitly,
    # matching the style of ``external_auth_name`` and friends.
    # ``external_auth_group_sync`` reconciles the user's Group
    # memberships on every login when enabled (provider-sourced rows
    # only; admin-curated ``source=Local`` memberships are never
    # touched). Disabled by default so a misconfigured claim can't
    # silently wipe hand-managed memberships the first time SSO hits
    # an upgraded server.
    external_auth_groups: Optional[str] = None
    external_auth_group_sync: bool = False
    oidc_client_id: Optional[str] = None  # oidc client id
    oidc_client_secret: Optional[str] = None  # oidc client secret
    oidc_redirect_uri: Optional[str] = None  # oidc redirect uri
    oidc_issuer: Optional[str] = None  # oidc issuer
    oidc_pkce: bool = False  # S256 proof key for authorization code exchange
    oidc_skip_userinfo: bool = False  # skip to request the oidc user_info endpoint
    oidc_use_userinfo: Optional[bool] = (
        None  # Deprecated, use oidc_skip_userinfo instead
    )
    openid_configuration: Optional[dict] = None  # fetched openid configuration
    saml_sp_entity_id: Optional[str] = None  # saml sp_entity_id
    saml_sp_acs_url: Optional[str] = None  # saml sp_acs_url
    saml_sp_x509_cert: Optional[str] = ''  # saml sp_x509_cert
    saml_sp_private_key: Optional[str] = ''  # saml sp_private_key
    saml_sp_attribute_prefix: Optional[str] = None  # saml sp attribute prefix
    saml_idp_entity_id: Optional[str] = None  # saml idp_entityId
    saml_idp_server_url: Optional[str] = None  # saml idp_server_url
    saml_idp_logout_url: Optional[str] = None
    saml_sp_slo_url: Optional[str] = None
    saml_idp_x509_cert: Optional[str] = ''  # saml idp_x509_cert
    saml_security: Optional[str] = '{}'  # saml security
    # CAS (Central Authentication Service) settings. Enabled when
    # ``cas_server_url`` is set; takes precedence after OIDC and SAML
    # in :meth:`init_auth`. CAS speaks XML over HTTP — the ticket
    # validator parses CAS 2.0 / 3.0 ``serviceValidate`` responses,
    # with or without the ``cas:`` namespace prefix, so most CAS
    # servers in the wild work without extra tuning.
    cas_server_url: Optional[str] = None  # e.g. https://cas.example.com/cas
    # Required unless ``server_external_url`` is set; when unset, the CAS
    # ``service`` URL is built as ``{server_external_url}/auth/cas/callback``.
    # The value must match what is registered on the CAS server and is never
    # derived from request headers.
    cas_callback_url: Optional[str] = None
    # CAS 3.0 ``/p3/serviceValidate`` returns ``<cas:attributes>``;
    # CAS 2.0 ``/serviceValidate`` returns only ``<cas:user>``. We
    # default to 3.0 so the ``cas_*_attribute`` mappings have data to
    # work with; pre-CAS-3.0 servers can override to ``/serviceValidate``.
    cas_validate_endpoint: str = "/p3/serviceValidate"
    # Attribute names to read out of the CAS XML. ``cas_username_attribute``
    # defaults to CAS's built-in ``cas:user`` element; the other two stay
    # off unless mapped, since CAS attribute schemas vary by deployment.
    cas_username_attribute: Optional[str] = None
    cas_full_name_attribute: Optional[str] = None
    cas_avatar_attribute: Optional[str] = None
    server_external_url: Optional[str] = None
    # Allowlist for the X-Forwarded-Host header behind a reverse proxy. When
    # unset, derived from server_external_url. If both are unset, it defaults to
    # ["*"] (trust any host), which is not recommended unless the server is only
    # reachable via a trusted proxy.
    trusted_hosts: Optional[List[str]] = None
    # custom post-logout redirection key for compatibility with different IdPs.
    external_auth_post_logout_redirect_key: Optional[str] = None
    # Number of concurrent connections for the embedded gateway.
    gateway_concurrency: int = 16
    gateway_plugin_server_url: Optional[str] = None
    gateway_ingress_class: str = "higress"
    # Server only: the /v2 API route's isolation from the inference Wasm
    # filters (see gpustack.gateway.ensure_watch_isolation_resources). A
    # Worker gateway never carries that route.
    gateway_watch_isolation: GatewayWatchIsolationEnum = GatewayWatchIsolationEnum.auto
    # CIDR networks of the proxies deployed in front of the gateway.
    # ``client_ip_getter`` walks X-Forwarded-For from the right and skips
    # entries inside these networks (addresses trusted proxies appended);
    # the first entry outside them is the client. Unset means no hop is
    # trusted, so only the entry the gateway itself appended is used and a
    # client cannot spoof its source address with forwarded headers. List a
    # front proxy's subnet only when that proxy appends X-Forwarded-For (or
    # overwrites it with the address it observed) itself.
    trusted_proxy_cidrs: Optional[List[str]] = None
    # Per-plugin overrides, keyed by the plugin's *manifest* name -- the one
    # ``supported_plugins`` and the module URL are built from, which for five of
    # the eight plugins differs from the WasmPlugin resource name they appear
    # under in the cluster (``transformer`` vs ``gpustack-header-transformer``,
    # ``ai-statistics`` vs ``gpustack-ai-statistics``, ...). See
    # ``gpustack.gateway.plugins.plugin_spec_overrides``.
    gateway_plugin: Dict[str, GatewayPluginEntry] = {}

    shuihua_api_base_url: str = "https://hub.do.top"

    disable_builtin_observability: bool = False
    # Deployment capabilities. External destinations are configured separately
    # in Settings and must never replace the internal receiver or its TLS keys.
    managed_trace_export: bool = False
    managed_log_export: bool = False
    log_otlp_endpoint: Optional[str] = Field(default=None, repr=False)
    log_otlp_authorization: Optional[SecretStr] = Field(default=None, repr=False)
    log_otlp_ca_file: Optional[str] = None
    log_pod_release: Optional[str] = None
    log_query_url: Optional[str] = None
    log_query_authorization: Optional[SecretStr] = Field(default=None, repr=False)
    log_query_ca_file: Optional[str] = None
    disable_tracing: bool = False
    trace_otlp_endpoint: Optional[str] = None
    trace_advertise_endpoint: Optional[str] = None
    trace_query_url: Optional[str] = None
    trace_query_tls_dir: Optional[str] = None
    trace_otlp_tls_dir: Optional[str] = None
    trace_ingest_url: Optional[str] = None
    trace_ingest_port: int = Field(default=30082, gt=0, le=65535)
    # In-release Helm Workers contact the Server service without using Ingress.
    worker_trace_ingest_port: Optional[int] = Field(default=None, gt=0, le=65535)
    builtin_tempo_otlp_listen_address: str = "127.0.0.1"
    builtin_tempo_otlp_port: int = Field(default=4317, gt=0, le=65535)
    builtin_tempo_otlp_http_port: int = Field(default=4318, gt=0, le=65535)
    builtin_tempo_http_port: int = Field(default=3200, gt=0, le=65535)
    builtin_tempo_grpc_port: int = Field(default=9095, gt=0, le=65535)
    builtin_prometheus_port: int = 19090
    prometheus_url: Optional[str] = None
    builtin_grafana_port: int = 13000
    grafana_url: Optional[str] = None
    grafana_worker_dashboard_uid: Optional[str] = "gpustack-worker"
    grafana_model_dashboard_uid: Optional[str] = "gpustack-model"
    grafana_pd_dashboard_uid: Optional[str] = "gpustack-pd"
    grafana_cache_service_dashboard_uid: Optional[str] = "gpustack-cache-service"

    # Seed the shared database policy once; administrators can change it online.
    # Zero keeps the installation unlimited.
    benchmark_archive_max_total_bytes: int = Field(default=0, ge=0, le=9007199254740991)

    # Archive retention follows the Benchmark unless an administrator sets days.
    benchmark_archive_retention_days: Optional[int] = Field(default=None, ge=1)
    benchmark_archive_sample_step_seconds: int = Field(default=5, ge=1)
    benchmark_archive_source_interval_seconds: Optional[int] = Field(default=None, ge=1)
    benchmark_archive_flush_interval_seconds: int = Field(default=60, ge=1)
    benchmark_archive_settle_seconds: int = Field(default=30, ge=0)
    benchmark_archive_max_concurrency: int = Field(default=2, ge=1, le=32)
    benchmark_archive_max_run_bytes: int = Field(default=256 * 1024 * 1024, ge=1)

    # Server-wide default for the GPUStack Operator image. Cluster-level
    # ``k8s_options.operator_image`` overrides this when set.
    operator_image: str = f"gpustack/gpustack-operator:{__operator_version__}"

    # Server-wide Kubernetes namespace for gateway routing rules and model
    # instances (see ``get_namespace``). Cluster manifest rendering uses
    # ``k8s_options.namespace`` when set and falls back to this value
    # (then the built-in ``gpustack-system`` default) via
    # ``TemplateConfig.namespace``.
    namespace: str = "gpustack-system"

    server_id: Optional[str] = None

    _set_worker_fields = {}
    _derive_gateway_token = None
    _derive_gateway_metrics_token = None
    _derive_gateway_hop_marker = None
    _derive_auth_cache_key = None
    _jwt_secret_key_user_provided = False
    _data_dir_was_fresh = False
    _deployment_fields: frozenset[str] = frozenset()
    _local_trace_proxy_endpoint: Optional[str] = None

    model_config = SettingsConfigDict(
        env_prefix="GPUSTACK_",
        protected_namespaces=('settings_',),
        extra="allow",
        hide_input_in_errors=True,
    )

    def model_post_init(self, context: Any) -> None:
        # Capture CLI, YAML and BaseSettings environment inputs before validators
        # and initialization assign derived values (including auth aliases).
        self._deployment_fields = frozenset(self.model_fields_set)

    def __init__(self, **values):
        if {"system_settings_key", "GPUSTACK_SYSTEM_SETTINGS_KEY"} & values.keys():
            raise ValueError("Supply GPUSTACK_SYSTEM_SETTINGS_KEY via the environment")
        super().__init__(**values)
        self._set_worker_fields = self.model_dump(
            exclude_defaults=True,
            exclude_unset=True,
            exclude_none=True,
            include=self.__pydantic_fields_set__
            & set(PredefinedConfig.model_fields.keys()),
        )

        def prepare_dir(dir_path: Optional[str], default: str) -> str:
            return default if dir_path is None else os.path.abspath(dir_path)

        # common options
        self.data_dir = prepare_dir(self.data_dir, self.get_data_dir())
        # Snapshot data_dir emptiness before any init step writes into it
        # (e.g., prepare_jwt_secret_key, make_dirs). _is_both_role() reads
        # this to decide if this is a fresh v2.0.1+ install.
        self._data_dir_was_fresh = not os.path.isdir(self.data_dir) or not os.listdir(
            self.data_dir
        )
        self.cache_dir = prepare_dir(
            self.cache_dir, os.path.join(self.data_dir, "cache")
        )
        self.bin_dir = prepare_dir(self.bin_dir, os.path.join(self.data_dir, "bin"))
        self.log_dir = prepare_dir(self.log_dir, os.path.join(self.data_dir, "log"))
        self.benchmark_dir = prepare_dir(
            self.benchmark_dir, os.path.join(self.data_dir, "benchmarks")
        )
        if isinstance(self.grafana_url, str) and not self.grafana_url.strip():
            self.grafana_url = None

        if self.token is None:
            self.token = read_registration_token(self.data_dir)

        if self.advertise_address is None and os.path.exists(
            os.path.join(self.data_dir, "advertise_address")
        ):
            with open(os.path.join(self.data_dir, "advertise_address"), "r") as f:
                addr = f.read().strip()
                try:
                    if len(addr) > 0 and ipaddress.ip_address(addr):
                        self.advertise_address = addr
                except Exception:
                    pass

        if (
            self._is_worker()
            and self.token is None
            and read_worker_token(self.data_dir) is None
        ):
            raise Exception("Token is required when running as worker")

        # Generate server_id if not provided
        if self.server_id is None:
            self.server_id = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"

        # Snapshot whether jwt_secret_key came from user input (flag / env / config
        # file) before prepare_jwt_secret_key() auto-fills it. Server startup uses
        # this to enforce that distributed mode requires an explicit key.
        self._jwt_secret_key_user_provided = self.jwt_secret_key is not None
        self.prepare_jwt_secret_key()

        # server options
        self.init_auth()

        if self.system_reserved is None:
            self.system_reserved = {"ram": 0, "vram": 0}

        if self.service_discovery_name is None:
            self.service_discovery_name = "worker" if self._is_worker() else "server"

        self.make_dirs()
        self.detect_gateway_mode()

        # default to worker proxy mode if running as worker
        if self.proxy_mode is None:
            self.proxy_mode = ModelInstanceProxyModeEnum.WORKER

        # Keep this label stable to preserve deployed forwarding credentials.
        self._derive_gateway_token = hmac.new(
            self.jwt_secret_key.encode(), b"gateway-metrics-push", hashlib.sha256
        ).hexdigest()
        # Reporting authority must never be attached to forwarded client requests.
        self._derive_gateway_metrics_token = hmac.new(
            self.jwt_secret_key.encode(), b"gateway-metrics-report", hashlib.sha256
        ).hexdigest()
        # Opens the entry of a deployment without running replicas, where nobody is
        # asked for an API key any more. The gateway puts it on requests to such an
        # entry only.
        self._derive_entry_token = hmac.new(
            self.jwt_secret_key.encode(), b"gateway-cold-start-entry", hashlib.sha256
        ).hexdigest()
        # This marker only continues gateway tracing context. A separate,
        # domain-separated value keeps it from authorizing metrics, identity,
        # or trusted forwarded addresses if it is exposed independently.
        self._derive_gateway_hop_marker = hmac.new(
            self.jwt_secret_key.encode(), b"gateway-trace-hop", hashlib.sha256
        ).hexdigest()
        # Signing key for the ``x-gpustack-auth-cache`` marker, which the gateway
        # plugin issues and verifies on its own (see the API-key auth design,
        # §3.5). Derived rather than reused for two independent reasons:
        #
        # * ``jwt_secret_key`` itself also signs user session JWTs, so putting it
        #   in a WasmPlugin CR would ship the ability to forge an admin session
        #   cookie to every gateway pod via xDS.
        # * the derived *gateway token* is no substitute either -- that one is
        #   sent to the server in plaintext on every request and compared for
        #   equality, i.e. designed to be transmitted, whereas a signing key is
        #   designed never to be.
        self._derive_auth_cache_key = hmac.new(
            self.jwt_secret_key.encode(), b"gateway-auth-cache", hashlib.sha256
        ).hexdigest()

    @field_validator("scheduler_validation", mode="before")
    @classmethod
    def _normalize_scheduler_validation(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("trace_otlp_endpoint", "trace_advertise_endpoint")
    @classmethod
    def _validate_trace_otlp_endpoint(
        cls, value: Optional[str], info: ValidationInfo
    ) -> Optional[str]:
        value = (value or "").strip()
        if not value:
            return None

        if re.fullmatch(r"(?:[A-Za-z0-9_.-]+|\[[0-9A-Fa-f:.]+\]):[0-9]{1,5}", value):
            try:
                if urlparse(f"//{value}").port:
                    return value
            except ValueError:
                pass

        raise ValueError(f"{info.field_name} must be an OTLP/gRPC host:port address")

    @field_validator("builtin_tempo_otlp_listen_address")
    @classmethod
    def _validate_builtin_tempo_otlp_listen_address(cls, value: Optional[str]) -> str:
        value = (value or "").strip()
        if not value:
            return "127.0.0.1"
        if value.startswith("[") and value.endswith("]"):
            value = value[1:-1]
        try:
            return str(ipaddress.ip_address(value))
        except ValueError:
            raise ValueError(
                "builtin_tempo_otlp_listen_address must be an IP address"
            ) from None

    @field_validator("trace_query_url")
    @classmethod
    def _validate_trace_query_url(cls, value: Optional[str]) -> Optional[str]:
        value = (value or "").strip().rstrip("/")
        if not value:
            return None
        try:
            validate_http_url(
                value,
                allowed_schemes=("http", "https"),
                allow_credentials=False,
                allow_query=False,
                allow_fragment=False,
                allow_port_zero=False,
                max_length=None,
            )
        except URLSecurityError:
            raise ValueError("trace_query_url must be an HTTP(S) base URL") from None
        return value

    @field_validator("log_query_url")
    @classmethod
    def _validate_log_query_url(cls, value: Optional[str]) -> Optional[str]:
        value = (value or "").strip().rstrip("/")
        if not value:
            return None
        try:
            validate_http_url(
                value,
                allowed_schemes=("http", "https"),
                allow_credentials=False,
                allow_query=False,
                allow_fragment=False,
                allow_port_zero=False,
                max_length=None,
            )
        except URLSecurityError:
            raise ValueError("log_query_url must be an HTTP(S) base URL") from None
        return value

    @model_validator(mode="after")
    def _validate_log_query_security(self):
        authorization = (
            self.log_query_authorization.get_secret_value()
            if self.log_query_authorization
            else ""
        )
        if any(ord(char) < 32 or ord(char) == 127 for char in authorization):
            raise ValueError("Invalid log query Authorization header")
        if (authorization or self.log_query_ca_file) and not (
            self.log_query_url and urlparse(self.log_query_url).scheme == "https"
        ):
            raise ValueError("Log query authentication and custom CAs require HTTPS")
        return self

    @field_validator("cas_callback_url")
    @classmethod
    def _validate_cas_callback_url(cls, value: Optional[str]) -> Optional[str]:
        value = (value or "").strip()
        if not value:
            return None
        try:
            validate_http_url(
                value,
                allowed_schemes=("http", "https"),
                allow_credentials=False,
                allow_fragment=False,
                allow_port_zero=False,
                max_length=None,
            )
        except URLSecurityError:
            raise ValueError("cas_callback_url must be a valid HTTP(S) URL") from None
        return value

    def uses_chart_trace_receiver(self) -> bool:
        """Recognize the chart's internal mTLS pair, not an external collector."""
        name = "alloy" if self.managed_trace_export else "tempo"
        tls_dir = "alloy-tls" if self.managed_trace_export else "tempo-query-tls"
        endpoint = self.trace_otlp_endpoint or ""
        return bool(
            re.fullmatch(
                rf"[a-z0-9-]+-{name}\.[a-z0-9-]+\.svc\.[a-z0-9.-]+:4317", endpoint
            )
            and self.trace_ingest_url == f"https://{endpoint[:-5]}:4318/v1/traces"
            and self.trace_otlp_tls_dir == f"/etc/gpustack/{tls_dir}"
        )

    @model_validator(mode="after")
    def validate_managed_exports(self):
        if self.managed_log_export and (
            self.log_otlp_endpoint
            or self.log_otlp_authorization
            or self.log_otlp_ca_file
        ):
            raise ValueError("managed_log_export conflicts with direct log export")
        if self.managed_trace_export and (
            self.disable_tracing
            or self.trace_advertise_endpoint
            or (
                (
                    self.trace_otlp_endpoint
                    or self.trace_ingest_url
                    or self.trace_otlp_tls_dir
                )
                and not self.uses_chart_trace_receiver()
            )
        ):
            raise ValueError(
                "managed_trace_export requires built-in tracing without a direct receiver"
            )
        return self

    @field_validator("trusted_proxy_cidrs")
    @classmethod
    def _validate_trusted_proxy_cidrs(cls, value):
        # Fail at startup rather than at request time: an invalid entry here
        # would otherwise be discovered as a client IP that silently fails to
        # resolve.
        if value is None:
            return value
        for cidr in value:
            try:
                ipaddress.ip_network(cidr, strict=False)
            except ValueError:
                raise ValueError(
                    f'Invalid CIDR network "{cidr}" in trusted_proxy_cidrs.'
                )
        return value

    @model_validator(mode="after")
    def check_all(self):  # noqa: C901
        if 'PYTEST_CURRENT_TEST' in os.environ:
            # Skip validation during tests
            return self

        if (self.ssl_keyfile and not self.ssl_certfile) or (
            self.ssl_certfile and not self.ssl_keyfile
        ):
            raise Exception(
                'Both "ssl_keyfile" and "ssl_certfile" must be provided, or neither.'
            )

        if self.ssl_ca_certfile and not os.path.isfile(self.ssl_ca_certfile):
            raise Exception(
                f'CA certificate file "{self.ssl_ca_certfile}" does not exist.'
            )

        if self.ssl_ca_certfile:
            read_server_ca_bundle(self.ssl_ca_certfile, self.ssl_certfile)

        if self.server_url:
            self.server_url = self.server_url.rstrip("/")
            if validators.url(self.server_url) is not True:
                raise Exception("Invalid server URL.")

        if self.server_external_url:
            self.server_external_url = self.server_external_url.rstrip("/")
            if validators.url(self.server_external_url) is not True:
                raise Exception("Invalid server external URL.")

        if self.resources:
            self.get_gpu_devices()
            self.get_system_info()

        if self.service_port_range:
            self.check_port_range(self.service_port_range)

        if self.ray_port_range:
            self.check_port_range(self.ray_port_range, diff=20)

        if self.oidc_use_userinfo is not None:
            self.oidc_skip_userinfo = not self.oidc_use_userinfo

        if self.database_url is not None:
            self.check_database_url()

        return self

    def get_grafana_url(self) -> Optional[str]:
        if self.grafana_url is not None:
            return self.grafana_url
        if self.disable_builtin_observability:
            return None
        return f"http://127.0.0.1:{self.builtin_grafana_port}"

    def get_builtin_prometheus_url(self) -> Optional[str]:
        if self.disable_builtin_observability or self.grafana_url is not None:
            return None
        return f"http://127.0.0.1:{self.builtin_prometheus_port}"

    def get_prometheus_url(self) -> Optional[str]:
        """Where to send PromQL, external first.

        An explicit `prometheus_url` wins over the embedded one, and that
        ordering is the point of the setting: a deployment that delegates
        observability to its own stack disables the embedded Prometheus, and
        without this every metric-backed feature would go dark there — not
        just the charts, but the checks that read metrics to decide whether a
        deployment is working at all.

        `None` means no Prometheus is reachable. Callers must treat that as
        "cannot tell", never as "nothing is wrong".
        """
        if self.prometheus_url:
            return self.prometheus_url.rstrip("/")
        return self.get_builtin_prometheus_url()

    @staticmethod
    def check_port_range(port_range: str, diff: Optional[int] = None):
        ports = port_range.split("-")
        if len(ports) != 2:
            raise Exception(f"Invalid port range: {port_range}")
        if not ports[0].isdigit() or not ports[1].isdigit():
            raise Exception("Port range must be numeric")
        if int(ports[0]) > int(ports[1]):
            raise Exception(f"Invalid port range: {ports[0]} > {ports[1]}")
        if diff is not None:
            if int(ports[1]) - int(ports[0]) + 1 < diff:
                raise Exception(
                    f"Port range is too small: {port_range}, at least {diff} ports are required"
                )

    def make_dirs(self):
        # The data dir holds every credential this process mints or accepts
        # (the JWT signing secret, registration and worker tokens, the initial
        # admin password). It is kept unlistable rather than fully private:
        # the embedded PostgreSQL runs as its own user and must traverse it,
        # and the credential files themselves are 0600, so traversal without
        # read rights exposes nothing. Credential files present at startup
        # are re-tightened on every start; on a read-only mount (the chart's
        # bootstrap-password Secret) that chmod is a best-effort no-op.
        ensure_dir(self.data_dir, DATA_DIR_MODE)
        for credential_filename in (
            "jwt_secret_key",
            registration_token_filename,
            worker_token_filename,
            "initial_admin_password",
        ):
            credential_path = os.path.join(self.data_dir, credential_filename)
            if os.path.exists(credential_path):
                restrict_permissions(credential_path, CREDENTIAL_FILE_MODE)
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.bin_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.benchmark_dir, exist_ok=True)
        # ensure higress data dir exists
        os.makedirs(self.higress_base_dir(), exist_ok=True)
        if self.server_role() != self.ServerRole.WORKER:
            os.makedirs(self.postgres_base_dir(), exist_ok=True)

    def get_system_info(self) -> SystemInfo:  # noqa: C901
        """get system info from resources
        resource example:
        ```yaml
        resources:
            cpu:
              total: 10
            memory:
              total: 34359738368
              is_unified_memory: true
            swap:
              total: 3221225472
            filesystem:
              - name: Macintosh HD
                mount_point: /
                mount_from: /dev/disk3s1s1
                total: 994662584320
            os:
              name: macOS
              version: "14.5"
            kernel:
              name: Darwin
              release: 23.5.0
              version: "Darwin Kernel Version 23.5.0: Wed May  1 20:12:58 PDT 2024;"
              architecture: ""
            uptime:
              uptime: 355250885
              boot_time: 2025-02-24T09:17:51.337+0800
        ```
        """
        system_info: SystemInfo = SystemInfo()
        if not self.resources:
            return None

        cpu_dict = self.resources.get("cpu")
        if cpu_dict and cpu_dict.get("total"):
            system_info.cpu = CPUInfo(total=cpu_dict.get("total"))

        memory_dict = self.resources.get("memory")
        if memory_dict and memory_dict.get("total"):
            system_info.memory = MemoryInfo(total=memory_dict.get("total"))

        swap_dict = self.resources.get("swap")
        if swap_dict and swap_dict.get("total"):
            system_info.swap = SwapInfo(total=swap_dict.get("total"))

        filesystem_dict = self.resources.get("filesystem")
        if filesystem_dict:
            filesystem: FileSystemInfo = []
            for fs in filesystem_dict:
                name = fs.get("name")
                mount_point = fs.get("mount_point")
                mount_from = fs.get("mount_from")
                total = fs.get("total")
                if not name:
                    raise Exception("Filesystem name is required")
                if not mount_point:
                    raise Exception("Filesystem mount_point is required")
                if not mount_from:
                    raise Exception("Filesystem mount_from is required")
                if total is None:
                    raise Exception("Filesystem total is required")
                filesystem.append(
                    MountPoint(
                        name=name,
                        mount_point=mount_point,
                        mount_from=mount_from,
                        total=total,
                    )
                )
            system_info.filesystem = filesystem

        os_dict = self.resources.get("os")
        if os_dict:
            name = os_dict.get("name")
            version = os_dict.get("version")
            if not name:
                raise Exception("OS name is required")
            if not version:
                raise Exception("OS version is required")
            system_info.os = OperatingSystemInfo(name=name, version=version)

        kernel_dict = self.resources.get("kernel")
        if kernel_dict:
            name = kernel_dict.get("name")
            release = kernel_dict.get("release")
            version = kernel_dict.get("version")
            architecture = kernel_dict.get("architecture")
            if not name:
                raise Exception("Kernel name is required")
            if not release:
                raise Exception("Kernel release is required")
            if not version:
                raise Exception("Kernel version is required")
            system_info.kernel = KernelInfo(
                name=name, release=release, version=version, architecture=architecture
            )

        uptime_dict = self.resources.get("uptime")
        if uptime_dict:
            uptime = uptime_dict.get("uptime")
            boot_time = uptime_dict.get("boot_time")
            if uptime is None:
                raise Exception("Uptime is required")
            if not boot_time:
                raise Exception("Boot time is required")
            system_info.uptime = UptimeInfo(uptime=uptime, boot_time=boot_time)

        if not any(
            [
                system_info.cpu,
                system_info.memory,
                system_info.swap,
                system_info.filesystem,
                system_info.os,
                system_info.kernel,
                system_info.uptime,
            ]
        ):
            return None

        return system_info

    def get_gpu_devices(self) -> GPUDevicesStatus:  # noqa: C901
        """get gpu devices from resources
        resource example:
        ```yaml
        resources:
            gpu_devices:
            - name: Ascend CANN 910b
              vendor: ascend
              arch_family: Ascend910B2
              index: 0
              device_index: 0              # optional
              device_chip_index: 0         # optional
              compute_capability: "9.0"    # optional
              power: 300                   # optional, power limit in Watts
              power_used: 150              # optional, current power in Watts
              memory:
                  total: 22906503168
                  is_unified_memory: true
              network:
                  status: "up"
                  inet: "29.17.45.215"
                  netmask: "255.255.0.0"   # optional
                  mac: "6c34:91:87:3c:ae"  # optional
                  gateway: "29.17.0.1"     # optional
                  iface: "eth4"            # optional
                  mtu: 8192                # optional
        ```
        """
        gpu_devices: GPUDevicesStatus = []
        if not self.resources:
            return None

        gpu_device_dict = self.resources.get("gpu_devices")
        if not gpu_device_dict:
            return None

        for gd in gpu_device_dict:
            name = gd.get("name")
            arch_family = gd.get("arch_family", None)
            index = gd.get("index")
            compute_capability = gd.get("compute_capability", None)
            device_index = gd.get("device_index", index)
            device_chip_index = gd.get("device_chip_index", 0)
            vendor = gd.get("vendor")
            memory = gd.get("memory")
            network = gd.get("network")
            runtime_version = gd.get("runtime_version")
            power = gd.get("power", None)
            power_used = gd.get("power_used", None)
            type_ = gd.get("type") or manufacturer_to_backend(vendor)

            if not name:
                raise Exception("GPU device name is required")

            if index is None:
                raise Exception("GPU device index is required")

            vendors = available_manufacturers()
            if vendor not in vendors:
                raise Exception(
                    f"Unsupported GPU device vendor, available vendors are: {','.join(map(str, vendors))}"
                )

            if not memory:
                raise Exception("GPU device memory is required")
            elif not memory.get("total"):
                raise Exception("GPU device memory total is required")

            if network:
                network_status = network.get("status", "up")
                if network_status not in ["up", "down"]:
                    raise Exception(
                        "GPU device network status is invalid, supported status are: up, down"
                    )
                network_inet = network.get("inet", None)
                if network_inet is None:
                    raise Exception("GPU device network inet is required")
                elif not validators.ip(network_inet):
                    raise Exception("GPU device network inet is invalid")
                network_netmask = network.get("netmask", None)
                if network_netmask and not validators.ip(network_netmask):
                    raise Exception("GPU device network netmask is invalid")
                gateway = network.get("gateway", None)
                if gateway and not validators.ip(gateway):
                    raise Exception("GPU device network gateway is invalid")

            types = available_backends()
            if type_ not in types:
                raise Exception(
                    f"Unsupported GPU type, available type are: {','.join(map(str, types))}"
                )

            gpu_devices.append(
                GPUDeviceStatus(
                    index=index,
                    arch_family=arch_family,
                    compute_capability=compute_capability,
                    device_index=device_index,
                    device_chip_index=device_chip_index,
                    name=name,
                    vendor=vendor,
                    runtime_version=runtime_version,
                    memory=MemoryInfo(
                        total=memory.get("total"),
                        is_unified_memory=memory.get("is_unified_memory", False),
                    ),
                    network=(
                        None
                        if not network
                        else GPUNetworkInfo(
                            status=network.get("status", "up"),
                            inet=network.get("inet"),
                            netmask=network.get("netmask", ""),
                            mac=network.get("mac", ""),
                            gateway=network.get("gateway", ""),
                            iface=network.get("iface", None),
                            mtu=network.get("mtu", None),
                        )
                    ),
                    power=power,
                    power_used=power_used,
                    type=type_,
                )
            )

        return gpu_devices

    def get_database_url(self) -> str:
        if self.database_url is not None:
            return self.database_url
        return (
            f"postgresql://root@127.0.0.1:{self.database_port}/gpustack?sslmode=disable"
        )

    def check_database_url(self):
        if self.database_url is None:
            return

        if not self.database_url.startswith(
            "postgresql://"
        ) and not self.database_url.startswith("mysql://"):
            raise Exception(
                "Unsupported database scheme. Supported databases are postgresql, and mysql."
            )

    def init_auth(self):
        if self.oidc_issuer:
            self._validate_oidc_issuer_config(self.oidc_issuer)
            self.external_auth_type = AuthProviderEnum.OIDC
            self.openid_configuration = get_openid_configuration(
                self.oidc_issuer,
                # This fetch runs during Config.__init__, before the global
                # config exists and before make_ssl_context could see
                # insecure_tls -- whose documented scope includes the
                # external-auth IdP handshake. Passing it here skips the
                # handshake directly and keeps the factory's cache from
                # being seeded with a verifying context first.
                insecure_skip_tls_verify=(
                    self.external_auth_insecure_skip_tls_verify
                    or bool(self.insecure_tls)
                ),
            )
            discovered_issuer = (
                self.openid_configuration.get("issuer")
                if isinstance(self.openid_configuration, dict)
                else None
            )
            self._validate_oidc_issuer_config(discovered_issuer)
        elif self.saml_idp_server_url:
            self.external_auth_type = AuthProviderEnum.SAML
        elif self.cas_server_url:
            self.external_auth_type = AuthProviderEnum.CAS
            self._validate_cas_callback_config()

    def _validate_oidc_issuer_config(self, issuer: Optional[str]) -> None:
        """Reject tenant-independent templated OIDC issuers.

        Endpoints such as Microsoft Entra ID ``/common/`` advertise an issuer
        template containing ``{tenantid}`` that accepts tokens from arbitrary
        external tenants when the IdP app is multi-tenant. Require a concrete
        single-tenant issuer URL instead.
        """
        if isinstance(issuer, str) and "{tenantid}" in issuer.lower():
            raise ValueError(
                "Multi-tenant OIDC issuer templates containing '{tenantid}' "
                "are not supported. Configure a tenant-specific '--oidc-issuer' "
                "URL (for example, "
                "'https://login.microsoftonline.com/<tenant-id>/v2.0')."
            )

    def _validate_cas_callback_config(self) -> None:
        """Require an operator-configured CAS callback or external URL.

        The CAS ``service`` parameter binds a service ticket to this server
        and must come from static configuration rather than request headers.
        """
        external_url = (self.server_external_url or "").strip()
        if not self.cas_callback_url and not external_url:
            raise ValueError(
                "CAS authentication requires either 'cas_callback_url' or "
                "'server_external_url' to be configured."
            )
        if external_url:
            try:
                validate_http_url(
                    external_url,
                    allowed_schemes=("http", "https"),
                    allow_credentials=False,
                    allow_query=False,
                    allow_fragment=False,
                    allow_port_zero=False,
                    max_length=None,
                )
            except URLSecurityError:
                raise ValueError(
                    "server_external_url must be a valid HTTP(S) URL when used "
                    "with CAS authentication."
                ) from None

    @staticmethod
    def get_data_dir():
        app_name = "gpustack"
        if os.name == "nt":  # Windows
            data_dir = os.path.join(os.environ["APPDATA"], app_name)
        elif os.name == "posix":
            data_dir = f"/var/lib/{app_name}"
        else:
            raise Exception("Unsupported OS")

        return os.path.abspath(data_dir)

    def prepare_jwt_secret_key(self):
        if self.jwt_secret_key is not None:
            return

        key_path = os.path.join(self.data_dir, "jwt_secret_key")
        if os.path.exists(key_path):
            with open(key_path, "r") as file:
                key = file.read().strip()
        else:
            key = secrets.token_hex(32)
            ensure_dir(self.data_dir, DATA_DIR_MODE)
            write_credential_file(key_path, key)

        self.jwt_secret_key = key

    def _is_worker(self):
        return self.server_url is not None

    def postgres_base_dir(self) -> str:
        return os.path.join(self.data_dir, "postgresql")

    def higress_base_dir(self) -> str:
        return os.path.join(self.data_dir, "higress")

    def detect_gateway_mode(self):
        if self.gateway_mode == GatewayModeEnum.auto:
            if self.server_role() == self.ServerRole.WORKER:
                self.gateway_mode = GatewayModeEnum.disabled
                return
            is_embedded = self.gateway_kubeconfig is None
            in_cluster = platform.is_inside_kubernetes()
            if in_cluster and platform.is_supported_higress(self.gateway_ingress_class):
                self.gateway_mode = GatewayModeEnum.incluster
            elif is_embedded:
                # in cluster but not supported higress will fallback to embedded
                self.gateway_mode = GatewayModeEnum.embedded
            else:
                self.gateway_mode = GatewayModeEnum.external

        if (
            self.server_role() == self.ServerRole.WORKER
            and self.gateway_mode == GatewayModeEnum.embedded
        ):
            raise Exception("Cannot run embedded gateway when running as worker.")

        if self.gateway_mode == GatewayModeEnum.embedded:
            # path to embed kubeconfig
            self.gateway_kubeconfig = os.path.join(
                self.higress_base_dir(), "kubeconfig"
            )
        if (
            self.gateway_mode == GatewayModeEnum.external
            and not platform.is_supported_higress(
                self.gateway_ingress_class, self.gateway_kubeconfig
            )
        ):
            raise Exception("The k8s cluster for gpustack does not support Higress.")

        if self.gateway_plugin_server_url is None:
            # for embedded gateway model, higress will fetch plugins from gpustack server
            # for disabled gateway model, gateway_plugin_server_url is not used, so it doesn't matter if it's set or not.
            address = "127.0.0.1"
            if self.gateway_mode == GatewayModeEnum.incluster:
                address = get_first_non_loopback_ip()
            elif self.gateway_mode == GatewayModeEnum.external:
                address = self.get_advertise_address()
            self.gateway_plugin_server_url = f"http://{address}:{self.get_api_port()}"
        else:
            if self.gateway_mode == GatewayModeEnum.embedded:
                raise Exception(
                    "Cannot set gateway_plugin_server_url when running embedded gateway, as the embedded gateway will use the local plugin server."
                )

    class ServerRole(Enum):
        SERVER = "server"
        WORKER = "worker"
        BOTH = "both"

    def server_role(self) -> ServerRole:
        if self._is_worker():
            return self.ServerRole.WORKER
        elif self._is_both_role():
            return self.ServerRole.BOTH
        else:
            return self.ServerRole.SERVER

    def usage_ingest_enabled(self) -> bool:
        """Whether the usage-ingest service receives the gateway's usage reports.

        It exists to take the gateway's per-request reports off the server's
        event loop. The embedded gateway reports to a sibling process on
        loopback; any other deployment names where its ingest service lives
        with ``usage_ingest_address``, and without either the API port serves.
        """
        if self.disable_usage_ingest:
            return False
        if self.server_role() not in [Config.ServerRole.SERVER, Config.ServerRole.BOTH]:
            return False
        return self.gateway_mode == GatewayModeEnum.embedded or bool(
            self.usage_ingest_address
        )

    def usage_ingest_endpoint(self) -> str:
        """``host:port`` the gateway reports usage to."""
        return self.usage_ingest_address or f"127.0.0.1:{self.usage_ingest_port}"

    def use_builtin_tempo(self) -> bool:
        """Return whether the Docker entrypoint should start its local Tempo."""
        return (
            bool(os.getenv("GPUSTACK_RUN_DIR"))
            and "KUBERNETES_SERVICE_HOST" not in os.environ
            and not self._is_worker()
            and not self.disable_tracing
            and not self.trace_otlp_endpoint
        )

    def get_trace_tls_dir(self) -> Optional[str]:
        if self.use_builtin_tempo():
            return os.path.join(self.data_dir, "tempo", "tls")
        return self.trace_otlp_tls_dir

    def get_trace_query_url(self) -> Optional[str]:
        if self.disable_tracing:
            return None
        if self.trace_query_url:
            return self.trace_query_url
        if self.use_builtin_tempo():
            return f"https://127.0.0.1:{self.builtin_tempo_http_port}"
        return None

    def get_log_query_url(self) -> Optional[str]:
        """Return the explicitly configured Loki query endpoint."""
        return self.log_query_url

    def use_trace_ingest_service(self) -> bool:
        """Run a sibling HTTP receiver only where the gateway can route to it."""
        return bool(
            os.getenv("GPUSTACK_RUN_DIR")
            and not self._is_worker()
            and self.gateway_mode
            in (GatewayModeEnum.embedded, GatewayModeEnum.incluster)
            and self.get_trace_ingest_url()
        )

    def get_worker_trace_url(self) -> str:
        """The embedded Worker normally bypasses the gateway's HTTP routes."""
        if self.use_trace_ingest_service():
            return f"http://127.0.0.1:{self.trace_ingest_port}"
        if self.server_url and self.worker_trace_ingest_port:
            # Only the internal HTTP service has a separate receiver port.
            # HTTPS Workers must use the gateway for TLS termination.
            url = httpx.URL(self.server_url)
            if url.scheme == "http":
                return str(url.copy_with(port=self.worker_trace_ingest_port))
        return self.get_server_url()

    def get_trace_ingest_url(self) -> Optional[str]:
        """Return the platform OTLP/HTTP receiver used by authenticated Worker ingest."""
        if self.disable_tracing:
            return None
        if self.trace_ingest_url:
            return self.trace_ingest_url
        if self.use_builtin_tempo():
            if self.managed_trace_export:
                return "https://127.0.0.1:14318/v1/traces"
            return f"https://127.0.0.1:{self.builtin_tempo_otlp_http_port}/v1/traces"
        return None

    @property
    def effective_trace_otlp_endpoint(self) -> Optional[str]:
        """Resolve the receiver for span producers in this deployment."""
        if self.disable_tracing:
            return None
        if self._local_trace_proxy_endpoint:
            return self._local_trace_proxy_endpoint
        if self.use_builtin_tempo():
            if self.managed_trace_export:
                return "127.0.0.1:14317"
            listen_ip = ipaddress.ip_address(self.builtin_tempo_otlp_listen_address)
            if listen_ip.is_unspecified:
                host = "::1" if listen_ip.version == 6 else "127.0.0.1"
            else:
                host = str(listen_ip)
            if ":" in host:
                host = f"[{host}]"
            return f"{host}:{self.builtin_tempo_otlp_port}"
        return self.trace_otlp_endpoint

    def _is_both_role(self) -> bool:
        """
        Determine if the server is running in both server and worker mode. If the
        `enable_worker` flag is set to True, the server is running in both modes. If the
        `disable_worker` flag is set to True, the server is running in server-only mode.

        If neither flag is set, decide by data_dir state:
        - An empty/missing data_dir indicates a fresh install, which defaults to
          server-only mode (the v2.0.1+ default).
        - Otherwise fall back to checking the `bootstrap_version` file: its
          presence marks a data_dir that was first initialized by v2.0.1+
          (server-only default); its absence on a non-empty data_dir means a
          legacy v2.0.0 install that defaults to both modes.

        Returns:
            bool: True if running in both server and worker mode, False otherwise.
        """
        if self._is_worker():
            return False
        elif self.enable_worker:
            return True
        elif self.disable_worker:
            return False

        if self._data_dir_was_fresh:
            return False

        bootstrap_version_path = os.path.join(self.data_dir, "bootstrap_version")
        if os.path.exists(bootstrap_version_path):
            return False

        return True

    def get_advertise_address(self) -> str:
        return self.advertise_address or get_first_non_loopback_ip()

    def get_namespace(self) -> str:
        # for the embedded gateway, use the gateway namespace
        if self.gateway_mode in [GatewayModeEnum.embedded, GatewayModeEnum.external]:
            return self.gateway_namespace
        return self.namespace

    def get_external_hostname(self) -> Optional[str]:
        hostname = None
        if self.server_external_url:
            parsed_url = urlparse(self.server_external_url)
            hostname = parsed_url.hostname
        if not hostname:
            return None
        try:
            ipaddress.ip_address(hostname)
            return None
        except Exception:
            return hostname

    def get_trusted_hosts(self) -> List[str]:
        """Resolve the allowlist gating X-Forwarded-Host rewriting.

        Priority:
        1. non-empty trusted_hosts (incl. ["*"] opt-out)
        2. host derived from server_external_url
        3. ["*"] — trust any host (protection is opt-in via trusted_hosts)

        Port/bracket normalization is left to the middleware.
        """
        if self.trusted_hosts:
            # Blank/whitespace entries are dropped; a list left with no valid
            # host falls through so ["", " "] behaves like the empty list.
            hosts = [
                host.strip() for host in self.trusted_hosts if host and host.strip()
            ]
            if hosts:
                return hosts
        if self.server_external_url:
            hostname = urlparse(self.server_external_url).hostname
            if hostname:
                return [hostname]
        return ["*"]

    def get_tls_secret_name(self) -> Optional[str]:
        if not self.ssl_certfile or not self.ssl_keyfile:
            return None
        hostname = self.get_external_hostname()
        if hostname:
            return f"gpustack-tls-{hostname.replace('.', '-')}"
        else:
            return "gpustack-tls-default"

    def get_server_url(self) -> str:
        # returns server if not None else returns embedded server url
        return (
            self.server_url or f"http://127.0.0.1:{self.api_port}"
            if self.api_port
            else "http://127.0.0.1"
        )

    def get_api_port(self, embedded_worker: bool = False) -> int:
        if embedded_worker:
            return self.worker_port
        if self.server_role() != self.ServerRole.WORKER:
            return self.api_port
        return (
            self.api_port
            if self.gateway_mode == GatewayModeEnum.embedded
            else self.worker_port
        )

    def get_gateway_port(self) -> int:
        return (
            self.port
            if self.server_role() != self.ServerRole.WORKER
            else self.worker_port
        )

    def reload_token(self):
        token = read_registration_token(self.data_dir)
        if token:
            self.token = token

    def reload_worker_config(self, worker_config: Optional[PredefinedConfigNoDefaults]):
        if worker_config is None:
            return
        # Apply the settings that are shared with the local startup schema.
        updated = {
            **worker_config.model_dump(
                include=set(PredefinedConfig.model_fields), exclude_none=True
            ),
            **self._set_worker_fields,
        }
        for key, value in updated.items():
            if key in self.__class__.model_fields:
                setattr(self, key, value)
        self.check_all()

    def get_system_reserved(self) -> Dict[str, int]:
        system_reserved_in_bytes = {**(self.system_reserved or {})}
        ram = (
            system_reserved_in_bytes.get(
                "ram", system_reserved_in_bytes.pop("memory", 0)
            )
            or 0
        )
        vram = (
            system_reserved_in_bytes.get(
                "vram", system_reserved_in_bytes.pop("gpu_memory", 0)
            )
            or 0
        )
        system_reserved_in_bytes["ram"] = int(ram) << 30
        system_reserved_in_bytes["vram"] = int(vram) << 30
        return system_reserved_in_bytes

    def get_proxy_port(self) -> int:
        return self.proxy_port

    def get_proxy_listen_address(self, default: str = "0.0.0.0") -> str:
        return "127.0.0.1" if self.gateway_mode == GatewayModeEnum.embedded else default

    def get_proxy_url(self) -> Optional[str]:
        return f"http://{self.get_proxy_listen_address(self.get_advertise_address())}:{self.get_proxy_port()}"

    def get_derived_gateway_token(self) -> str:
        return self._derive_gateway_token

    def get_derived_gateway_metrics_token(self) -> str:
        return self._derive_gateway_metrics_token

    def get_derived_entry_token(self) -> str:
        return self._derive_entry_token

    def get_derived_gateway_hop_marker(self) -> str:
        return self._derive_gateway_hop_marker

    def get_derived_auth_cache_key(self) -> str:
        return self._derive_auth_cache_key


def has_custom_container_namespace(container_namespace: Optional[str]) -> bool:
    """Return whether the value changes the default ``gpustack`` namespace."""
    return (container_namespace or "").strip().strip("/") not in ("", "gpustack")


def apply_container_namespace_to_image(
    image: str, container_namespace: Optional[str]
) -> str:
    """Replace the namespace of GPUStack's default image references.

    References in another namespace already identify their repository and stay
    unchanged. Full image overrides are returned before reaching this helper.
    """
    namespace = (container_namespace or "").strip().strip("/")
    if namespace and image.startswith("gpustack/"):
        return f"{namespace}/{image.removeprefix('gpustack/')}"
    return image


def get_image_name(
    image_name_override: Optional[str],
    registry: Optional[str] = None,
    image_repo: str = "gpustack/gpustack",
    container_namespace: Optional[str] = None,
) -> str:
    if image_name_override:
        return image_name_override
    # Lazy import: gpustack.extension imports from this module at top level.
    from gpustack.extension import resolve_version_info

    version, _ = resolve_version_info()
    if version.removeprefix("v") == "0.0.0":
        version = "dev"
    prefix = f"{registry}/" if registry else ""
    image_repo = apply_container_namespace_to_image(image_repo, container_namespace)
    return f"{prefix}{image_repo}:{version}"


def worker_trace_endpoint(cfg: Optional[Config]) -> Optional[str]:
    """Advertise external receivers; bundled Tempo is reached through the Server API."""
    if cfg is None or not (endpoint := cfg.effective_trace_otlp_endpoint):
        return None
    if cfg.get_trace_ingest_url():
        return None
    return cfg.trace_advertise_endpoint or endpoint


def get_cluster_image_name(
    worker_config: Optional[PredefinedConfigNoDefaults],
    cluster_registry: Optional[str] = None,
    registry_resolver: Optional[Callable[[Config], Optional[str]]] = None,
) -> str:
    cfg = get_global_config()
    # A resolver can explicitly clear a process-local registry override.
    default_registry = (
        registry_resolver(cfg)
        if registry_resolver
        else cfg.system_default_container_registry
    )
    registry = determine_default_registry(cluster_registry or default_registry)
    cluster_override = worker_config.image_name_override if worker_config else None
    cluster_repo = worker_config.image_repo if worker_config else None
    cluster_namespace = worker_config.container_namespace if worker_config else None
    # The server-level override typically comes from the Helm chart and pins
    # the exact image the server runs. It is the default for a cluster that
    # pins nothing about where its own workers pull from — but a full
    # reference, so once a cluster sets a registry, repository or custom
    # namespace those explicit settings decide the image instead of being
    # swallowed whole.
    server_override = (
        cfg.image_name_override
        if cluster_registry is None
        and cluster_repo is None
        and not has_custom_container_namespace(cluster_namespace)
        else None
    )
    container_namespace = (
        cluster_namespace if cluster_namespace is not None else cfg.container_namespace
    )
    if cluster_repo is not None:
        container_namespace = None
    return get_image_name(
        image_name_override=cluster_override or server_override,
        image_repo=cluster_repo or cfg.image_repo,
        registry=registry,
        container_namespace=container_namespace,
    )


def get_openid_configuration(
    issuer: str, insecure_skip_tls_verify: bool = False
) -> dict:
    """Fetch OpenID configuration from the issuer."""
    url = f"{issuer.rstrip('/')}/.well-known/openid-configuration"
    try:
        use_proxy_env = use_proxy_env_for_url(url)
        verify = False if insecure_skip_tls_verify else make_ssl_context()
        with httpx.Client(timeout=10, verify=verify, trust_env=use_proxy_env) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        raise Exception(
            f"Failed to get OpenID configuration: {str(e)}. Please check the issuer URL and ensure {url} is accessible."
        ) from e


def get_global_config() -> Config:
    return _config


def set_global_config(cfg: Config):
    global _config
    _config = cfg
    return cfg
