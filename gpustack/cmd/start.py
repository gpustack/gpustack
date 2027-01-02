import argparse
import asyncio
import gc
import json
import logging
import multiprocessing
import os
import sys
from contextlib import contextmanager
from typing import Any, Dict, Iterator
from urllib.parse import urlsplit

import yaml
from pydantic_settings import EnvSettingsSource

from gpustack.config.config import set_global_config
from gpustack import envs
from gpustack.extension import Plugin, iter_plugin_classes, resolve_version_info
from gpustack.logging import setup_application_logging
from gpustack.utils.envs import get_gpustack_env, get_gpustack_env_bool
from gpustack.utils.task import run_asyncio
from gpustack.worker.worker import Worker
from gpustack.config import Config
from gpustack.schemas.config import GatewayWatchIsolationEnum
from gpustack.server.server import Server
from gpustack.gateway import initialize_gateway

logger = logging.getLogger(__name__)


class OptionalBoolAction(argparse.Action):
    def __init__(self, option_strings, dest, nargs=None, **kwargs):
        if nargs is not None:
            raise ValueError("nargs not allowed")
        super(OptionalBoolAction, self).__init__(
            option_strings, dest, nargs=0, **kwargs
        )
        self.default = kwargs.get("default")

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, True)


def setup_start_cmd(subparsers: argparse._SubParsersAction):
    parser_server: argparse.ArgumentParser = subparsers.add_parser(
        "start",
        help="Run GPUStack server or worker.",
        description="Run GPUStack server or worker.",
    )
    start_cmd_options(parser_server)


def start_cmd_options(parser_server: argparse.ArgumentParser):
    common_group = parser_server.add_argument_group("Common settings")
    common_group.add_argument(
        "--advertise-address",
        type=str,
        help="The IP address to expose for external access. If not set, the system will auto-detect a suitable local IP address.",
        default=get_gpustack_env("ADVERTISE_ADDRESS"),
    )
    common_group.add_argument(
        "--port",
        type=int,
        help="Port to bind the server to.",
        default=get_gpustack_env("PORT"),
    )
    common_group.add_argument(
        "--tls-port",
        type=int,
        help="Port to bind the TLS server to.",
        default=get_gpustack_env("TLS_PORT"),
    )
    common_group.add_argument(
        "--api-port",
        type=int,
        help="Port to bind the GPUStack API server to.",
        default=get_gpustack_env("API_PORT"),
    )
    common_group.add_argument(
        "--proxy-port",
        type=int,
        help="Port for the HTTP/HTTPS proxy server used in tunnel proxy mode to forward inference requests to workers behind firewalls or NAT via persistent WebSocket tunnels.",
        default=get_gpustack_env("PROXY_PORT"),
    )
    common_group.add_argument(
        "--config-file",
        type=str,
        help="Path to the YAML config file.",
        default=get_gpustack_env("CONFIG_FILE"),
    )
    common_group.add_argument(
        "-d",
        "--debug",
        action=OptionalBoolAction,
        help="Enable debug mode.",
        default=get_gpustack_env_bool("DEBUG"),
    )
    common_group.add_argument(
        "--data-dir",
        type=str,
        help="Directory to store data. The default is OS specific.",
        default=get_gpustack_env("DATA_DIR"),
    )
    common_group.add_argument(
        "--cache-dir",
        type=str,
        help="Directory to store cache (e.g., model files). The default is <data-dir>/cache.",
        default=get_gpustack_env("CACHE_DIR"),
    )
    common_group.add_argument(
        "--bin-dir",
        type=str,
        help="Directory to store additional binaries, e.g., versioned backend executables.",
        default=get_gpustack_env("BIN_DIR"),
    )
    common_group.add_argument(
        "--pipx-path",
        type=str,
        help="Path to the pipx executable, used to install versioned backends.",
        default=get_gpustack_env("PIPX_PATH"),
    )
    common_group.add_argument(
        "--huggingface-token",
        type=str,
        help="User Access Token to authenticate to the Hugging Face Hub.",
        default=os.getenv("HF_TOKEN"),
    )
    common_group.add_argument(
        "--insecure-tls",
        action=OptionalBoolAction,
        help="Skip TLS verification on GPUStack's own HTTPS connections (worker to server, server to external-auth IdP). For trusted networks where the server certificate cannot be verified otherwise.",
        default=get_gpustack_env_bool("INSECURE_TLS"),
    )
    common_group.add_argument(
        "--system-default-container-registry",
        type=str,
        help="Default container registry for GPUStack to pull system and inference images. The default is 'docker.io'. Keep all GPUStack business images under the 'gpustack' namespace; if a multi-level namespace is required, keep 'gpustack' as the last level (e.g. 'awesome.com/amazing-group/amazing-subgroup/gpustack') and set this to the parent path (e.g. 'awesome.com/amazing-group/amazing-subgroup'). If the images cannot stay under the 'gpustack' namespace, set the container_namespace config key to change it for GPUStack worker, runner and runtime images; use --image-repo and --benchmark-image-repo for repository-specific overrides.",
        default=get_gpustack_env("SYSTEM_DEFAULT_CONTAINER_REGISTRY"),
    )
    common_group.add_argument(
        "--container-namespace",
        type=str,
        help="Default namespace for GPUStack worker, runner, runtime, benchmark and cache service images.",
        default=get_gpustack_env("CONTAINER_NAMESPACE"),
    )
    common_group.add_argument(
        "--image-name-override",
        type=str,
        help="Override the default image name for the GPUStack container.",
        default=get_gpustack_env("IMAGE_NAME_OVERRIDE"),
    )
    common_group.add_argument(
        "--image-repo",
        type=str,
        help="Override the default image repository gpustack/gpustack for the GPUStack container (do not include the tag; GPUStack appends the version tag automatically). If the image lives outside the 'gpustack' namespace (e.g. 'awesome.com/amazing-group/amazing-subgroup/gpustack-ai/gpustack:<tag>'), set --system-default-container-registry to the parent path (e.g. 'awesome.com/amazing-group/amazing-subgroup') first, then set this to 'gpustack-ai/gpustack'.",
        default=get_gpustack_env("IMAGE_REPO"),
    )
    common_group.add_argument(
        "--benchmark-image-repo",
        type=str,
        help="Override the default benchmark image repository gpustack/benchmark-runner for the GPUStack benchmark container. Unlike --image-repo, this value is used as-is, so include the tag. If the image lives outside the 'gpustack' namespace (e.g. 'awesome.com/amazing-group/amazing-subgroup/gpustack-ai/benchmark-runner:<tag>'), set --system-default-container-registry to the parent path (e.g. 'awesome.com/amazing-group/amazing-subgroup') first, then set this to 'gpustack-ai/benchmark-runner:<tag>'.",
        default=get_gpustack_env("BENCHMARK_IMAGE_REPO"),
    )
    common_group.add_argument(
        "--gateway-mode",
        type=str,
        help=(
            "Gateway running mode. Options: embedded, incluster, external, "
            "disabled, or auto (default)."
        ),
        default=get_gpustack_env("GATEWAY_MODE"),
    )
    common_group.add_argument(
        "--gateway-kubeconfig",
        type=str,
        help="Path to the kubeconfig file for gatway. Only useful for external gateway-mode.",
        default=get_gpustack_env("GATEWAY_KUBECONFIG"),
    )
    common_group.add_argument(
        "--gateway-upstream-server-address",
        type=str,
        help="Comma-separated host:port addresses (e.g. '10.0.0.10:8080,10.0.0.11:8080') that an external gateway uses to reach GPUStack servers. Either IP addresses, or DNS names that share one port. Used for the gpustack upstream and cold-start entry upstreams when gateway-mode is external.",
        default=get_gpustack_env("GATEWAY_UPSTREAM_SERVER_ADDRESS"),
    )
    common_group.add_argument(
        "--gateway-namespace",
        type=str,
        help="The namespace where the gateway component is deployed.",
        default=get_gpustack_env("GATEWAY_NAMESPACE"),
    )
    common_group.add_argument(
        "--trusted-proxy-cidrs",
        action="append",
        help="CIDR networks of proxies deployed in front of the gateway (e.g. --trusted-proxy-cidrs 10.0.0.0/8). The client IP resolution walks X-Forwarded-For through these proxies; when unset, only the address the gateway itself observed is used, so client-supplied forwarding headers cannot spoof the source address. List a subnet only when the proxy in front appends X-Forwarded-For itself.",
    )
    common_group.add_argument(
        "--service-discovery-name",
        type=str,
        help="the name of the service discovery service in DNS. Only useful when deployed in Kubernetes with service discovery.",
        default=get_gpustack_env("SERVICE_DISCOVERY_NAME"),
    )
    common_group.add_argument(
        "--namespace",
        type=str,
        help="Kubernetes namespace for GPUStack to deploy gateway routing rules and model instances.",
        default=os.getenv("POD_NAMESPACE"),
    )

    common_group.add_argument(
        "-t",
        "--token",
        type=str,
        help="Initial registration token for the server's built-in Default Cluster, "
        "or the target cluster's registration token when starting a worker.",
        default=get_gpustack_env("TOKEN"),
    )

    server_group = parser_server.add_argument_group("Server settings")

    # Database settings
    server_group.add_argument(
        "--database-port",
        type=int,
        help="Port of the database. Example: 5432 for PostgreSQL.",
        default=get_gpustack_env("DATABASE_PORT"),
    )
    server_group.add_argument(
        "--metrics-port",
        type=int,
        help="Port to expose server metrics.",
        default=get_gpustack_env("METRICS_PORT"),
    )
    server_group.add_argument(
        "--database-url",
        type=str,
        help="URL of the database. Example: postgresql://user:password@hostname:port/db_name.",
        default=get_gpustack_env("DATABASE_URL"),
    )

    # Embedded worker settings
    server_group.add_argument(
        "--disable-worker",
        action=OptionalBoolAction,
        help="(DEPRECATED) Disable the embedded worker for the GPUStack server. New installations will not have the embedded worker by default. Use '--enable-worker' to enable the embedded worker if needed. If neither flag is set, for backward compatibility, the embedded worker will be enabled by default for legacy installations prior to v2.0.1.",
        default=get_gpustack_env_bool("DISABLE_WORKER"),
    )
    server_group.add_argument(
        "--enable-worker",
        action=OptionalBoolAction,
        help="Enable the embedded worker for the GPUStack server.",
        default=get_gpustack_env_bool("ENABLE_WORKER"),
    )

    # Server settings
    server_group.add_argument(
        "--disable-metrics",
        action=OptionalBoolAction,
        help="Disable server metrics.",
        default=get_gpustack_env_bool(
            "DISABLE_METRICS",
        ),
    )
    server_group.add_argument(
        "--trace-ingest-port",
        type=int,
        help="Internal HTTP port for authenticated Worker trace uploads.",
        default=get_gpustack_env("TRACE_INGEST_PORT"),
    )
    server_group.add_argument(
        "--usage-ingest-port",
        type=int,
        help="Port to bind the gateway usage-ingest service to.",
        default=get_gpustack_env("USAGE_INGEST_PORT"),
    )
    server_group.add_argument(
        "--usage-ingest-address",
        type=str,
        help=(
            "host:port the gateway sends usage reports to when the ingest "
            "service runs outside this host, e.g. a Kubernetes Service. Set "
            "together with --gateway-mode incluster or external; the embedded "
            "gateway uses the loopback service."
        ),
        default=get_gpustack_env("USAGE_INGEST_ADDRESS"),
    )
    server_group.add_argument(
        "--disable-usage-ingest",
        action=OptionalBoolAction,
        help=(
            "Serve gateway usage reports from the API server instead of the "
            "dedicated usage-ingest service."
        ),
        default=get_gpustack_env_bool("DISABLE_USAGE_INGEST"),
    )
    server_group.add_argument(
        "--bootstrap-password",
        type=str,
        help="Initial password for the default admin user. Random by default.",
        default=get_gpustack_env("BOOTSTRAP_PASSWORD"),
    )
    server_group.add_argument(
        "--log-stream-timeout-seconds",
        type=int,
        help="Total timeout for live log requests in seconds. Defaults to the proxy "
        "timeout (1800 seconds by default). Use 0 to disable the total timeout; "
        "idle streams still time out after the proxy timeout.",
        default=get_gpustack_env("LOG_STREAM_TIMEOUT_SECONDS"),
    )
    server_group.add_argument(
        "--ssl-keyfile",
        type=str,
        help="Path to the SSL key file.",
        default=get_gpustack_env("SSL_KEYFILE"),
    )
    server_group.add_argument(
        "--ssl-certfile",
        type=str,
        help="Path to the SSL certificate file.",
        default=get_gpustack_env("SSL_CERTFILE"),
    )
    server_group.add_argument(
        "--ssl-ca-certfile",
        type=str,
        help="Path to the CA bundle workers use to verify the server.",
        default=get_gpustack_env("SSL_CA_CERTFILE"),
    )
    server_group.add_argument(
        "--force-auth-localhost",
        action=OptionalBoolAction,
        help="(DEPRECATED) No-op. Localhost callers are always authenticated; "
        "this flag is retained for backwards compatibility with existing configurations "
        "and will be removed in a future release.",
        default=get_gpustack_env_bool("FORCE_AUTH_LOCALHOST"),
    )
    scheduler_validation_env = get_gpustack_env("SCHEDULER_VALIDATION")
    server_group.add_argument(
        "--scheduler-validation",
        choices=("strict", "warn"),
        default=(
            scheduler_validation_env
            if scheduler_validation_env and scheduler_validation_env.strip()
            else None
        ),
        help="Enforce engine compatibility checks or warn and defer to the engine. "
        "When unset, honor role and model preferences (strict by default).",
    )
    server_group.add_argument(
        "--disable-update-check",
        action=OptionalBoolAction,
        help="Disable update check.",
        default=get_gpustack_env_bool("DISABLE_UPDATE_CHECK"),
    )
    server_group.add_argument(
        "--disable-openapi-docs",
        action=OptionalBoolAction,
        help="Disable autogenerated OpenAPI documentation endpoints (Swagger UI at /docs, ReDoc at /redoc, and the raw spec at /openapi.json).",
        default=get_gpustack_env_bool("DISABLE_OPENAPI_DOCS"),
    )
    server_group.add_argument(
        "--update-check-url",
        type=str,
        help=argparse.SUPPRESS,
        default=get_gpustack_env("UPDATE_CHECK_URL"),
    )
    server_group.add_argument(
        "--ota-server-url",
        type=str,
        help="URL of the OTA server the official content sources are read from — the "
        "index and the documents sit directly under it, e.g. "
        "https://ota.example.com/gpustack. Defaults to the public OTA server; point "
        "it at a copy of your own when that one is unreachable.",
        default=get_gpustack_env("OTA_SERVER_URL"),
    )
    server_group.add_argument(
        "--redis-url",
        type=str,
        help=(
            "Redis URL used by features that need shared, fast state "
            "(e.g. the LB gateway plugin's shared-state backend). "
            "Format: redis://host[:port][/db]. No credentials "
            "(they would be materialized in the gateway CR) and no "
            "TLS (rediss://): the LB plugin's redis client has no "
            "TLS knob. A bare Kubernetes Service name resolves in the "
            "gateway namespace; use a fully qualified DNS name when "
            "Redis is elsewhere."
        ),
        default=get_gpustack_env("REDIS_URL"),
    )
    server_group.add_argument(
        "--model-catalog-file",
        type=str,
        help="Path or URL to the model catalog file.",
        default=get_gpustack_env("MODEL_CATALOG_FILE"),
    )
    server_group.add_argument(
        "--server-external-url",
        type=str,
        help="External URL of the server. Should be set if the server is behind a reverse proxy.",
        default=get_gpustack_env("SERVER_EXTERNAL_URL"),
    )
    server_group.add_argument(
        "--gateway-concurrency",
        type=int,
        help="Number of concurrent connections for the embedded gateway. The default is 16.",
        default=get_gpustack_env("GATEWAY_CONCURRENCY"),
    )
    server_group.add_argument(
        "--gateway-watch-isolation",
        type=str,
        choices=[mode.value for mode in GatewayWatchIsolationEnum],
        help="Keep the /v2 API route out of the inference Wasm filters so long-lived Watch streams stop pinning old Wasm VMs. Options: auto (default: on when the gateway is Higress >= 2.2.8), on, off.",
        default=get_gpustack_env("GATEWAY_WATCH_ISOLATION"),
    )
    server_group.add_argument(
        "--gateway-plugin-server-url",
        type=str,
        help=argparse.SUPPRESS,
        default=get_gpustack_env("GATEWAY_PLUGIN_SERVER_URL"),
    )
    server_group.add_argument(
        "--gateway-ingress-class",
        type=str,
        help=argparse.SUPPRESS,
        default=get_gpustack_env("GATEWAY_INGRESS_CLASS"),
    )
    server_group.add_argument(
        "--shuihua-api-base-url",
        type=str,
        help=argparse.SUPPRESS,
        default=get_gpustack_env("SHUIHUA_API_BASE_URL"),
    )

    # Observability settings
    common_group.add_argument(
        "--disable-tracing",
        action=OptionalBoolAction,
        help="Disable GPUStack-managed trace export and embedded Tempo.",
        default=get_gpustack_env_bool("DISABLE_TRACING"),
    )
    common_group.add_argument(
        "--trace-otlp-endpoint",
        type=str,
        help="OTLP/gRPC host:port for exporting traces to an external receiver. Overrides embedded Tempo when set.",
        default=get_gpustack_env("TRACE_OTLP_ENDPOINT"),
    )
    common_group.add_argument(
        "--log-otlp-endpoint",
        type=str,
        help="Full OTLP/HTTP logs URL (e.g. http://<collector-host>:4318/v1/logs) to enable structured log collection and export.",
        default=get_gpustack_env("LOG_OTLP_ENDPOINT"),
    )
    server_group.add_argument(
        "--trace-query-url",
        help="Tempo HTTP base URL for deployment request tracing.",
        default=get_gpustack_env("TRACE_QUERY_URL"),
    )
    server_group.add_argument(
        "--log-query-url",
        help=(
            "Loki HTTP base URL for querying exported system logs. "
            "Set GPUSTACK_LOG_QUERY_AUTHORIZATION for HTTPS authentication."
        ),
    )
    server_group.add_argument(
        "--log-query-ca-file",
        help="Custom CA bundle for HTTPS Loki queries.",
    )
    server_group.add_argument(
        "--disable-builtin-observability",
        action=OptionalBoolAction,
        help="Disable embedded Grafana and Prometheus services.",
        default=get_gpustack_env_bool("DISABLE_BUILTIN_OBSERVABILITY"),
    )
    server_group.add_argument(
        "--builtin-prometheus-port",
        type=int,
        help="Port for the embedded Prometheus service. Default is 19090.",
        default=get_gpustack_env("BUILTIN_PROMETHEUS_PORT"),
    )
    server_group.add_argument(
        "--builtin-grafana-port",
        type=int,
        help="Port for the embedded Grafana service. Default is 13000.",
        default=get_gpustack_env("BUILTIN_GRAFANA_PORT"),
    )
    server_group.add_argument(
        "--prometheus-url",
        type=str,
        help="Base URL of an external Prometheus to query. When unset, the embedded one is used if it is enabled. Set this to keep the server's own metric queries (cache service and per-deployment cache charts) working on a deployment that delegates observability to its own stack.",
        default=get_gpustack_env("PROMETHEUS_URL"),
    )
    server_group.add_argument(
        "--grafana-url",
        type=str,
        help="Grafana base URL for dashboard redirects and proxying. Must be browser-reachable (not a container-only hostname). If set, embedded Grafana and Prometheus will be disabled. Only required for external Grafana.",
        default=get_gpustack_env("GRAFANA_URL"),
    )
    server_group.add_argument(
        "--grafana-worker-dashboard-uid",
        type=str,
        help="Grafana dashboard UID for worker dashboard redirects.",
        default=get_gpustack_env("GRAFANA_WORKER_DASHBOARD_UID"),
    )
    server_group.add_argument(
        "--grafana-model-dashboard-uid",
        type=str,
        help="Grafana dashboard UID for model dashboard redirects.",
        default=get_gpustack_env("GRAFANA_MODEL_DASHBOARD_UID"),
    )

    # CORS settings
    server_group.add_argument(
        "--enable-cors",
        action=OptionalBoolAction,
        help="Enable Cross-Origin Resource Sharing (CORS) on the server.",
        default=get_gpustack_env_bool("ENABLE_CORS"),
    )
    server_group.add_argument(
        "--allow-credentials",
        action=OptionalBoolAction,
        help="Allow cookies and credentials in cross-origin requests.",
        default=get_gpustack_env_bool("ALLOW_CREDENTIALS"),
    )
    server_group.add_argument(
        "--allow-origins",
        action='append',
        help='Origins allowed for cross-origin requests. Specify the flag multiple times for multiple origins. Example: --allow-origins https://example.com --allow-origins https://api.example.com. Default: ["*"] (all origins allowed).',
    )
    server_group.add_argument(
        "--allow-methods",
        action='append',
        help='HTTP methods allowed in cross-origin requests. Specify the flag multiple times for multiple methods. Example: --allow-methods GET --allow-methods POST. Default: ["GET", "POST"].',
    )
    server_group.add_argument(
        "--allow-headers",
        action='append',
        help='HTTP request headers allowed in cross-origin requests. Specify the flag multiple times for multiple headers. Example: --allow-headers Authorization --allow-headers X-API-Key --allow-headers Content-Type. Default: ["Authorization", "Content-Type", "X-API-Key", "X-GPUStack-Expected-Updated-At"].',
    )
    server_group.add_argument(
        "--trusted-hosts",
        action='append',
        help='Allowlist for the X-Forwarded-Host header behind a reverse proxy. Specify the flag multiple times for multiple hosts. When unset, derived from --server-external-url. If both are unset, it defaults to "*" to trust any host (not recommended unless the server is only reachable via a trusted proxy).',
    )

    server_group.add_argument(
        "--jwt-token-expire-minutes",
        type=int,
        help="Lifetime of a Web UI session token in minutes. Defaults to 120.",
        default=get_gpustack_env("JWT_TOKEN_EXPIRE_MINUTES"),
    )

    # OIDC settings
    server_group.add_argument(
        "--oidc-issuer",
        type=str,
        help="The issuer URL of the OIDC provider. OIDC discovery under `<issuer>/.well-known/openid-configuration` will be used to discover the OIDC configuration.",
        default=get_gpustack_env("OIDC_ISSUER"),
    )
    server_group.add_argument(
        "--oidc-client-id",
        type=str,
        help="OIDC client ID.",
        default=get_gpustack_env("OIDC_CLIENT_ID"),
    )
    server_group.add_argument(
        "--oidc-client-secret",
        type=str,
        help="OIDC client secret.",
        default=get_gpustack_env("OIDC_CLIENT_SECRET"),
    )
    server_group.add_argument(
        "--oidc-redirect-uri",
        type=str,
        help="The redirect URI configured in your OIDC application. This must be set to `<server-url>/auth/oidc/callback`.",
        default=get_gpustack_env("OIDC_REDIRECT_URI"),
    )
    server_group.add_argument(
        "--oidc-pkce",
        action=OptionalBoolAction,
        help="Enable PKCE with S256 for OIDC login. Disabled by default.",
        default=get_gpustack_env_bool("OIDC_PKCE"),
    )
    server_group.add_argument(
        "--oidc-skip-userinfo",
        action=OptionalBoolAction,
        help="Skip using the UserInfo endpoint and retrieve user details from the ID token.",
        default=get_gpustack_env_bool("OIDC_SKIP_USERINFO"),
    )
    server_group.add_argument(
        "--oidc-use-userinfo",
        action=OptionalBoolAction,
        help="[Deprecated] Use the UserInfo endpoint to fetch user details after authentication.",
        default=get_gpustack_env_bool("OIDC_USE_USERINFO"),
    )

    # SAML settings
    server_group.add_argument(
        "--saml-idp-server-url",
        type=str,
        help="SAML IdP server URL.",
        default=get_gpustack_env("SAML_IDP_SERVER_URL"),
    )
    server_group.add_argument(
        "--saml-idp-logout-url",
        type=str,
        help="SAML IdP Single Logout endpoint URL.",
        default=get_gpustack_env("SAML_IDP_LOGOUT_URL"),
    )
    server_group.add_argument(
        "--saml-idp-entity-id",
        type=str,
        help="SAML IdP entity ID.",
        default=get_gpustack_env("SAML_IDP_ENTITY_ID"),
    )
    server_group.add_argument(
        "--saml-idp-x509-cert",
        type=str,
        help="SAML IdP X.509 certificate.",
        default=get_gpustack_env("SAML_IDP_X509_CERT"),
    )
    server_group.add_argument(
        "--saml-sp-entity-id",
        type=str,
        help="SAML SP entity ID.",
        default=get_gpustack_env("SAML_SP_ENTITY_ID"),
    )
    server_group.add_argument(
        "--saml-sp-acs-url",
        type=str,
        help="SAML SP Assertion Consumer Service(ACS) URL. It should be set to `<server-url>/auth/saml/callback`.",
        default=get_gpustack_env("SAML_SP_ACS_URL"),
    )
    server_group.add_argument(
        "--saml-sp-slo-url",
        type=str,
        help="SAML SP Single Logout Service URL. It can be set to `<server-url>/auth/saml/logout/callback` if you need to receive LogoutResponse.",
        default=get_gpustack_env("SAML_SP_SLO_URL"),
    )
    server_group.add_argument(
        "--saml-sp-x509-cert",
        type=str,
        help="SAML SP X.509 certificate.",
        default=get_gpustack_env("SAML_SP_X509_CERT"),
    )
    server_group.add_argument(
        "--saml-sp-private-key",
        type=str,
        help="SAML SP private key.",
        default=get_gpustack_env("SAML_SP_PRIVATE_KEY"),
    )
    server_group.add_argument(
        "--saml-sp-attribute-prefix",
        type=str,
        help="SAML Service Provider attribute prefix, which is used for fetching the attributes that are specified by --external-auth-*. e.g., 'http://schemas.auth0.com/'.",
        default=get_gpustack_env("SAML_SP_ATTRIBUTE_PREFIX"),
    )
    server_group.add_argument(
        "--saml-security",
        type=str,
        help="SAML security settings in JSON.",
        default=get_gpustack_env("SAML_SECURITY"),
    )

    # CAS settings
    server_group.add_argument(
        "--cas-server-url",
        type=str,
        help="CAS (Central Authentication Service) server base URL, e.g., 'https://cas.example.com/cas'. Setting this enables CAS login and requires --cas-callback-url or --server-external-url.",
        default=get_gpustack_env("CAS_SERVER_URL"),
    )
    server_group.add_argument(
        "--cas-callback-url",
        type=str,
        help="CAS callback URL registered with the CAS server. Required when CAS is enabled unless --server-external-url is set (in which case it defaults to `<server-external-url>/auth/cas/callback`).",
        default=get_gpustack_env("CAS_CALLBACK_URL"),
    )
    server_group.add_argument(
        "--cas-validate-endpoint",
        type=str,
        help="CAS ticket validation endpoint, relative to --cas-server-url. Default: '/p3/serviceValidate' (CAS 3.0, returns attributes). Use '/serviceValidate' for pre-3.0 servers.",
        default=get_gpustack_env("CAS_VALIDATE_ENDPOINT"),
    )
    server_group.add_argument(
        "--cas-username-attribute",
        type=str,
        help="CAS XML attribute name to use as the GPUStack username. Defaults to the CAS `cas:user` element when unset.",
        default=get_gpustack_env("CAS_USERNAME_ATTRIBUTE"),
    )
    server_group.add_argument(
        "--cas-full-name-attribute",
        type=str,
        help="CAS XML attribute name to use as the user's full name, e.g., 'displayName'.",
        default=get_gpustack_env("CAS_FULL_NAME_ATTRIBUTE"),
    )
    server_group.add_argument(
        "--cas-avatar-attribute",
        type=str,
        help="CAS XML attribute name to use as the user's avatar URL.",
        default=get_gpustack_env("CAS_AVATAR_ATTRIBUTE"),
    )

    # External Authentication settings
    server_group.add_argument(
        "--external-auth-provider-name",
        type=str,
        help="Name of the identity provider shown on the login page's SSO button, e.g., 'Okta'. Applies to the enabled SSO provider. Defaults to the protocol name (OIDC/SAML/CAS) when unset. This is a display label, unlike --external-auth-name, which maps a claim/attribute to the username.",
        default=get_gpustack_env("EXTERNAL_AUTH_PROVIDER_NAME"),
    )
    server_group.add_argument(
        "--external-auth-name",
        type=str,
        help="Mapping of external authentication user information to username, e.g., 'preferred_username'. For SAML, you must configure the full attribute name like 'http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress' or simplify with 'emailaddress' by '--saml-sp-attribute-prefix'.",
        default=get_gpustack_env("EXTERNAL_AUTH_NAME"),
    )
    server_group.add_argument(
        "--external-auth-full-name",
        type=str,
        help="Mapping of external authentication user information to user's full name. Multiple elements can be combined, e.g., 'name' or 'firstName+lastName'.  For SAML, you must configure the full attribute name like 'http://schemas.xmlsoap.org/ws/2005/05/identity/claims/name' or simplify with 'name' by '--saml-sp-attribute-prefix'.",
        default=get_gpustack_env("EXTERNAL_AUTH_FULL_NAME"),
    )
    server_group.add_argument(
        "--external-auth-avatar-url",
        type=str,
        help="Mapping of external authentication user information to user's avatar URL. e.g.,'picture'. For SAML, you must configure the full attribute name like 'http://schemas.auth0.com/picture' or simplify with 'picture' by '--saml-sp-attribute-prefix'.",
        default=get_gpustack_env("EXTERNAL_AUTH_AVATAR_URL"),
    )
    server_group.add_argument(
        "--external-auth-default-inactive",
        action=OptionalBoolAction,
        help="Set newly created externally authenticated users inactive by default.",
        default=get_gpustack_env_bool("EXTERNAL_AUTH_DEFAULT_INACTIVE"),
    )
    server_group.add_argument(
        "--external-auth-insecure-skip-tls-verify",
        action=OptionalBoolAction,
        help="Skip TLS verification for the external-auth IdP handshake "
        "(OIDC/CAS). Testing against self-signed IdPs only; never in production.",
        default=get_gpustack_env_bool("EXTERNAL_AUTH_INSECURE_SKIP_TLS_VERIFY"),
    )
    server_group.add_argument(
        "--external-auth-post-logout-redirect-key",
        type=str,
        help="Generic key for post-logout redirection across IdPs.",
        default=get_gpustack_env("EXTERNAL_AUTH_POST_LOGOUT_REDIRECT_KEY"),
    )

    for name, help_text in (
        (
            'max_total_bytes',
            'Total benchmark archive capacity in bytes when the server first '
            'initializes the shared policy. Use 0 for unlimited. Change the '
            'active limit under Archive Storage on the Benchmarks page.',
        ),
        (
            'retention_days',
            'Benchmark archive retention in days. When unset, archives are '
            'retained with the benchmark record.',
        ),
        (
            'sample_step_seconds',
            'Requested interval in seconds between saved benchmark monitoring points.',
        ),
        (
            'source_interval_seconds',
            'Effective interval in seconds at which the external Prometheus '
            'sources used by benchmark charts are updated.',
        ),
        (
            'flush_interval_seconds',
            'Seconds between saved benchmark archive checkpoints. Final capture '
            'is scheduled separately when the benchmark ends.',
        ),
        (
            'settle_seconds',
            'Seconds to wait for source metrics to finish arriving after the benchmark ends.',
        ),
        (
            'max_concurrency',
            'Maximum concurrent benchmark archive jobs per server.',
        ),
        (
            'max_run_bytes',
            'Maximum size in bytes for each of the compressed and uncompressed '
            'forms of a benchmark archive.',
        ),
    ):
        server_group.add_argument(
            '--benchmark-archive-' + name.replace('_', '-'),
            type=int,
            help=help_text,
            default=get_gpustack_env('BENCHMARK_ARCHIVE_' + name.upper()),
        )

    worker_group = parser_server.add_argument_group("Worker settings")
    worker_group.add_argument(
        "-s",
        "--server-url",
        type=str,
        help="Server to connect to.",
        default=get_gpustack_env("SERVER_URL"),
    )
    worker_group.add_argument(
        "--worker-ip",
        type=str,
        help="IP address of the worker node. Auto-detected by default.",
        default=get_gpustack_env("WORKER_IP"),
    )
    worker_group.add_argument(
        "--worker-ifname",
        type=str,
        help="Network interface name of the worker node. Auto-detected by default.",
        default=get_gpustack_env("WORKER_IFNAME"),
    )
    worker_group.add_argument(
        "--kv-transfer-ifname",
        type=str,
        help=(
            "Interface for KV transfer in built-in vLLM NIXL and SGLang NIXL. "
            "Takes a UCX device or comma-separated device list, such as ens5f0 or "
            "mlx5_2:1,mlx5_3:1."
        ),
        default=get_gpustack_env("KV_TRANSFER_IFNAME"),
    )
    worker_group.add_argument(
        "--worker-name",
        type=str,
        help="Name of the worker node. Use the hostname by default.",
        default=get_gpustack_env("WORKER_NAME"),
    )
    worker_group.add_argument(
        "--worker-port",
        type=int,
        help="Port to bind the worker to.",
        default=get_gpustack_env("WORKER_PORT"),
    )
    worker_group.add_argument(
        "--worker-trace-proxy-port",
        type=int,
        help="Loopback port for the Worker OTLP trace proxy. Defaults to a persistent automatically assigned port.",
        default=get_gpustack_env("WORKER_TRACE_PROXY_PORT"),
    )
    worker_group.add_argument(
        "--service-port-range",
        type=str,
        help="Port range for inference services, specified as a string in the form 'N1-N2'. Both ends of the range are inclusive. The default is '40000-40063'.",
        default=get_gpustack_env("SERVICE_PORT_RANGE"),
    )
    worker_group.add_argument(
        "--ray-port-range",
        type=str,
        help="Port range for Ray services(vLLM distributed deployment using), specified as a string in the form 'N1-N2'. Both ends of the range are inclusive. The default is '41000-41999'.",
        default=get_gpustack_env("RAY_PORT_RANGE"),
    )
    worker_group.add_argument(
        "--benchmark-max-duration-seconds",
        type=int,
        help="Max duration for a benchmark before timeout. Disabled when unset.",
        default=get_gpustack_env("BENCHMARK_MAX_DURATION_SECONDS"),
    )
    worker_group.add_argument(
        "--disable-worker-metrics",
        action=OptionalBoolAction,
        help="Disable worker metrics.",
        default=get_gpustack_env_bool(
            "DISABLE_WORKER_METRICS",
        ),
    )
    worker_group.add_argument(
        "--worker-metrics-port",
        type=int,
        help="Port to expose worker metrics.",
        default=get_gpustack_env("WORKER_METRICS_PORT"),
    )
    worker_group.add_argument(
        "--log-dir",
        type=str,
        help="Directory to store logs.",
        default=get_gpustack_env("LOG_DIR"),
    )
    worker_group.add_argument(
        "--benchmark-dir",
        type=str,
        help="Directory to store benchmark results.",
        default=get_gpustack_env("BENCHMARK_DIR"),
    )
    worker_group.add_argument(
        "--system-reserved",
        type=json.loads,
        help="The system reserves resources during scheduling, measured in GiB. \
        Where RAM is reserved per worker, and VRAM is reserved per GPU device. \
        By default, no resources are reserved. \
        Example: '{\"ram\": 2, \"vram\": 1}' or '{\"memory\": 2, \"gpu_memory\": 1}', \
        Note: The 'memory' and 'gpu_memory' keys are deprecated and will be removed in future releases.",
        default=get_gpustack_env("SYSTEM_RESERVED"),
    )
    worker_group.add_argument(
        "--tools-download-base-url",
        type=str,
        help=argparse.SUPPRESS,
        default=get_gpustack_env("TOOLS_DOWNLOAD_BASE_URL"),
    )
    worker_group.add_argument(
        "--enable-hf-transfer",
        action=OptionalBoolAction,
        help="[Deprecated] hf_transfer support was removed in huggingface_hub v1.0; this flag is a no-op.",
        default=os.getenv("HF_HUB_ENABLE_HF_TRANSFER"),
    )
    worker_group.add_argument(
        "--enable-hf-xet",
        action=OptionalBoolAction,
        help="[Deprecated] Enable downloading model files using Hugging Face Xet.",
    )
    worker_group.add_argument(
        "--proxy-mode",
        type=str,
        help="Proxy mode for server accessing model instances: "
        "direct (server connects directly), worker (via worker proxy), "
        "or tunnel (worker dials out to the server; for workers behind firewall/NAT). "
        "Default value is direct for embedded worker, and worker for standalone worker.",
    )

    # Allow plugins to set up start command arguments
    _setup_plugin_start_args(parser_server)

    parser_server.set_defaults(func=run)


def _setup_plugin_start_args(parser: argparse.ArgumentParser):
    """Allow plugins to set up start command arguments.

    Called at CLI-parse time — no FastAPI app or ``Config`` exists yet —
    so we invoke the classmethod ``Plugin.setup_start_cmd`` on the plugin
    *class* directly, without instantiating it.
    """
    for name, plugin_class in iter_plugin_classes():
        if not (isinstance(plugin_class, type) and issubclass(plugin_class, Plugin)):
            continue
        try:
            plugin_class.setup_start_cmd(parser)
            logger.debug(f"Set up start args from plugin: {name}")
        except Exception as e:
            raise RuntimeError(
                f"Failed to set up CLI args from plugin '{name}': {e}"
            ) from e


def _contribute_plugin_config(args: argparse.Namespace, config_data: dict):
    """Allow plugins to forward their CLI args into the ``Config`` kwargs.

    Plugin-contributed argparse fields land on ``args`` but are not picked
    up by core's ``set_*_options`` whitelists; this hook bridges the gap so
    plugins can expose their settings on the resulting ``cfg`` (which uses
    Pydantic ``extra="allow"``).
    """
    for name, plugin_class in iter_plugin_classes():
        if not (isinstance(plugin_class, type) and issubclass(plugin_class, Plugin)):
            continue
        try:
            plugin_class.contribute_config(args, config_data)
        except Exception as e:
            raise RuntimeError(
                f"Failed to contribute config from plugin '{name}': {e}"
            ) from e


def export_insecure_tls_env(cfg: Config):
    """Surface an ``--insecure-tls`` / config-file setting as the env variable.

    This process already decided via the global config (see
    ``make_ssl_context``), but spawned subprocesses -- the benchmark runner,
    the embedded worker -- read ``GPUSTACK_INSECURE_TLS`` at import and have
    no global config, so the switch has to reach them as env.
    """
    if cfg.insecure_tls:
        os.environ[envs.INSECURE_TLS_ENV] = "true"


def run(args: argparse.Namespace):
    from gpustack.server.settings.storage import load_deployment_key

    try:
        load_deployment_key()
        cfg = parse_args(args)
        export_insecure_tls_env(cfg)
        setup_application_logging(cfg, "worker" if cfg.server_url else "server")
        debug_env_info()
        set_third_party_env(cfg=cfg)
        start_tracemalloc_if_enabled()
        if cfg.server_url:
            initialize_gateway(cfg)
        multiprocessing.set_start_method('spawn')

        version, git_commit = resolve_version_info()
        logger.info(f"GPUStack version: {version} ({git_commit})")

        if cfg.server_url:
            run_worker(cfg)
        else:
            run_server(cfg)
    except Exception as e:
        logger.exception(e)
        sys.exit(1)


@contextmanager
def server_gc_threshold() -> Iterator[None]:
    """Apply an optional generation 2 threshold only in the server process."""
    value = envs.SERVER_GC_THRESHOLD2
    if value is None:
        yield
        return

    original = gc.get_threshold()
    try:
        threshold = int(value)
        if threshold <= 0:
            raise ValueError
        gc.set_threshold(original[0], original[1], threshold)
    except (ValueError, OverflowError):
        logger.warning(
            "GPUSTACK_SERVER_GC_THRESHOLD2 must be a positive integer in range. "
            "Keeping GC thresholds %s.",
            original,
        )
        yield
        return

    try:
        logger.info("Server GC thresholds: %s", gc.get_threshold())
        yield
    finally:
        gc.set_threshold(*original)


def run_server(cfg: Config):
    server = Server(
        config=cfg,
        worker_process=multiprocessing.Process(target=run_worker, args=(cfg,)),
    )

    try:
        with server_gc_threshold():
            run_asyncio(server.start())
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    except Exception:
        raise
    finally:
        logger.info("Server has shut down.")


def run_worker(cfg: Config):
    # Spawned workers initialize process-local tracing before allocating state.
    start_tracemalloc_if_enabled()
    if not cfg.server_url:
        # Embedded workers start in a new process; standalone workers use run()'s setup.
        setup_application_logging(cfg, "worker")
    set_global_config(cfg)
    worker = Worker(cfg)
    worker.start()


def load_config_from_yaml(yaml_file: str) -> Dict[str, Any]:
    with open(yaml_file, "r") as file:
        return yaml.safe_load(file)


def parse_args(args: argparse.Namespace, for_ingest: bool = False) -> Config:
    config_data = {}
    if args.config_file:
        config_data.update(load_config_from_yaml(args.config_file))

    # CLI args have higher priority than config file
    set_common_options(args, config_data)
    set_server_options(args, config_data)
    set_worker_options(args, config_data)
    _contribute_plugin_config(args, config_data)
    if for_ingest:
        # Config.__init__ resolves the external-auth provider, which for OIDC
        # fetches the discovery document over the network, and validates the
        # TLS file settings. Ingest services use gateway or Worker credentials. They do
        # not need interactive sign-in or the public API TLS files.
        for option in (
            "oidc_issuer",
            "saml_idp_server_url",
            "cas_server_url",
            "ssl_keyfile",
            "ssl_certfile",
            "ssl_ca_certfile",
        ):
            # None rather than absent, so an environment-provided value is
            # overridden too.
            config_data[option] = None

    try:
        cfg = Config(**config_data)
    except Exception as e:
        raise Exception(f"Config error: {e}")

    set_global_config(cfg)

    return cfg


def set_config_option(args, config_data: dict, option_name: str):
    option_value = getattr(args, option_name, None)
    if option_value is not None:
        config_data[option_name] = option_value


def set_common_options(args, config_data: dict):
    options = [
        "debug",
        "data_dir",
        "cache_dir",
        "bin_dir",
        "pipx_path",
        "huggingface_token",
        "insecure_tls",
        "system_default_container_registry",
        "container_namespace",
        "image_name_override",
        "image_repo",
        "benchmark_image_repo",
        "advertise_address",
        "port",
        "tls_port",
        "api_port",
        "proxy_port",
        "gateway_mode",
        "gateway_kubeconfig",
        "gateway_upstream_server_address",
        "gateway_namespace",
        "trusted_proxy_cidrs",
        "service_discovery_name",
        "namespace",
        "disable_tracing",
        "trace_otlp_endpoint",
        "log_otlp_endpoint",
    ]

    for option in options:
        set_config_option(args, config_data, option)


def _log_query_origin(url: str) -> tuple:
    try:
        parsed = urlsplit(url.strip())
        default_port = 443 if parsed.scheme == "https" else 80
        return parsed.scheme, parsed.hostname, parsed.port or default_port
    except (AttributeError, ValueError):
        raise ValueError("Invalid log_query_url") from None


def _set_log_query_options(args: argparse.Namespace, config_data: dict) -> None:
    # Keep each credential bound to the origin that supplied it. Explicit
    # empty values override lower-priority settings, including BaseSettings.
    security = ("log_query_authorization", "log_query_ca_file")
    fields = ("log_query_url", *security)
    settings = EnvSettingsSource(Config)
    env = {
        key: settings.get_field_value(Config.model_fields[key], key)[0]
        for key in fields
    }
    cli = {key: getattr(args, key, None) for key in fields}
    resolved = {}
    credential_urls = {}
    for source in (config_data, env, cli):
        url = source.get("log_query_url")
        if isinstance(url, str) and not url.strip():
            # Clear supplied credentials without claiming unset fields as
            # explicit deployment inputs in Settings.
            resolved["log_query_url"] = None
            for key in security:
                if key in resolved or source.get(key) is not None:
                    resolved[key] = None
            credential_urls.clear()
            continue
        if url is not None:
            resolved["log_query_url"] = url
        for key in security:
            value = source.get(key)
            if value is not None:
                resolved[key] = None if value == "" else value
                credential_urls[key] = resolved.get("log_query_url")

    url = resolved.get("log_query_url")
    for key, bound_url in credential_urls.items():
        if (
            url
            and bound_url
            and resolved[key]
            and url != bound_url
            and _log_query_origin(url) != _log_query_origin(bound_url)
        ):
            raise ValueError(f"Set or clear {key} when changing the Loki origin")
    config_data.update(resolved)


def set_server_options(args, config_data: dict):
    _set_log_query_options(args, config_data)
    for option in Config.model_fields:
        if option.startswith('benchmark_archive_'):
            set_config_option(args, config_data, option)
    options = [
        "metrics_port",
        "database_port",
        "disable_metrics",
        "trace_ingest_port",
        "usage_ingest_port",
        "usage_ingest_address",
        "disable_usage_ingest",
        "database_url",
        "redis_url",
        "disable_worker",
        "enable_worker",
        "bootstrap_password",
        "jwt_token_expire_minutes",
        "log_stream_timeout_seconds",
        "ssl_keyfile",
        "ssl_certfile",
        "ssl_ca_certfile",
        "force_auth_localhost",
        "scheduler_validation",
        "disable_update_check",
        "disable_openapi_docs",
        "update_check_url",
        "ota_server_url",
        "model_catalog_file",
        "enable_cors",
        "allow_origins",
        "allow_credentials",
        "allow_methods",
        "allow_headers",
        "trusted_hosts",
        "external_auth_provider_name",
        "external_auth_name",
        "external_auth_full_name",
        "external_auth_avatar_url",
        "external_auth_default_inactive",
        "external_auth_insecure_skip_tls_verify",
        "oidc_issuer",
        "oidc_client_id",
        "oidc_client_secret",
        "oidc_redirect_uri",
        "oidc_pkce",
        "external_auth_post_logout_redirect_key",
        "oidc_skip_userinfo",
        "oidc_use_userinfo",
        "saml_idp_server_url",
        "saml_idp_logout_url",
        "saml_idp_entity_id",
        "saml_idp_x509_cert",
        "saml_sp_entity_id",
        "saml_sp_acs_url",
        "saml_sp_slo_url",
        "saml_sp_x509_cert",
        "saml_sp_private_key",
        "saml_sp_attribute_prefix",
        "saml_security",
        "cas_server_url",
        "cas_callback_url",
        "cas_validate_endpoint",
        "cas_username_attribute",
        "cas_full_name_attribute",
        "cas_avatar_attribute",
        "server_external_url",
        "gateway_concurrency",
        "gateway_plugin_server_url",
        "gateway_ingress_class",
        "gateway_watch_isolation",
        "shuihua_api_base_url",
        "disable_builtin_observability",
        "builtin_prometheus_port",
        "builtin_grafana_port",
        "prometheus_url",
        "grafana_url",
        "trace_query_url",
        "grafana_worker_dashboard_uid",
        "grafana_model_dashboard_uid",
    ]

    for option in options:
        set_config_option(args, config_data, option)


def set_worker_options(args, config_data: dict):
    options = [
        "token",
        "server_url",
        "worker_ip",
        "worker_ifname",
        "kv_transfer_ifname",
        "worker_name",
        "worker_port",
        "worker_trace_proxy_port",
        "disable_worker_metrics",
        "worker_metrics_port",
        "service_port_range",
        "ray_port_range",
        "benchmark_max_duration_seconds",
        "log_dir",
        "benchmark_dir",
        "system_reserved",
        "tools_download_base_url",
        "enable_hf_transfer",
        "proxy_mode",
    ]

    for option in options:
        set_config_option(args, config_data, option)


def debug_env_info():
    hf_endpoint = os.getenv("HF_ENDPOINT")
    if hf_endpoint:
        logger.debug(f"Using HF_ENDPOINT: {hf_endpoint}")


def start_tracemalloc_if_enabled() -> None:
    if envs.DEBUG_ENABLE_TRACEMALLOC:
        import tracemalloc

        if not tracemalloc.is_tracing():
            tracemalloc.start()
            logger.info("tracemalloc started for memory profiling")


def set_third_party_env(cfg: Config):
    if cfg.enable_hf_transfer:
        logger.warning(
            "enable_hf_transfer is deprecated and ignored: hf_transfer support was "
            "removed in huggingface_hub v1.0. hf_xet is now the default downloader."
        )
    if cfg.force_auth_localhost is not None:
        logger.warning(
            "force_auth_localhost is deprecated and ignored: localhost callers "
            "are always authenticated. This flag will be removed in a future "
            "release."
        )
