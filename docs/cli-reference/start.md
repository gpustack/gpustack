---
hide:
  - toc
---

# gpustack start

Run GPUStack server or worker.

```bash
gpustack start [OPTIONS]
```

!!! note "CLI Argument Placement"

    In Docker, the actual command executed by `docker run` consists of **ENTRYPOINT** and **COMMAND**.

    The `gpustack/gpustack` image sets its `ENTRYPOINT`, which can be simply understood as
    (or considered equivalent to):

        gpustack start

    Therefore, CLI arguments for `gpustack start` must be placed after the image name,
    at the end of the `docker run` command, rather than as options to `docker run` itself.

    Example:

        docker run [docker options] gpustack/gpustack <start-args>

    In Kubernetes, these arguments should be specified using the `args` field
    in the container specification.

## Configurations

### Common Options

| <div style="width:180px">Flag</div>         | <div style="width:100px">Default</div> | Description                                                                                                                           |
|---------------------------------------------|----------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| `--advertise-address` value                 | (empty)                                | The IP address to expose for external access.<br/>If not set, the system will auto-detect a suitable local IP address.                |
| `--config-file` value                       | (empty)                                | Path to the YAML config file.                                                                                                         |
| `-d` value, `--debug` value                 | `False`                                | To enable debug mode, the short flag -d is not supported in Windows because this flag is reserved by PowerShell for CommonParameters. |
| `--data-dir` value                          | (empty)                                | Directory to store data. Default is OS specific.                                                                                      |
| `--cache-dir` value                         | (empty)                                | Directory to store cache (e.g., model files). Defaults to <data-dir>/cache.                                                           |
| `--huggingface-token` value                 | (empty)                                | User Access Token to authenticate to the Hugging Face Hub. Can also be configured via the `HF_TOKEN` environment variable.                                                                            |
| `--insecure-tls`                            | `False`                                | Skip TLS verification on GPUStack's own HTTPS connections (worker to server, server to external-auth IdP). For trusted networks where the server certificate cannot be verified otherwise.                                                                                                                                                                                                              |
| `--bin-dir` value                           | (empty)                                | Directory to store additional binaries, e.g., versioned backend executables.                                                          |
| `--pipx-path` value                         | (empty)                                | Path to the pipx executable, used to install versioned backends.                                                                      |
| `--system-default-container-registry` value | `docker.io`                            | Default container registry for GPUStack to pull system and inference images.<br/>Keep all GPUStack business images under the `gpustack` namespace; if a multi-level namespace is required, keep `gpustack` as the last level, e.g. `awesome.com/amazing-group/amazing-subgroup/gpustack`. Then set this flag (or the server/worker `system_default_container_registry` config key, or the `GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY` environment variable) to the parent path, e.g. `awesome.com/amazing-group/amazing-subgroup`.<br/>To move the default GPUStack worker, runner, and runtime images to another namespace, set the server/worker `container_namespace` config key. Use `--image-repo` and `--benchmark-image-repo` for repository-specific overrides. |
| `--container-namespace` value               | (empty)                                | Default namespace for GPUStack worker, runner, runtime, benchmark, and cache service images. Can also be set through the `container_namespace` config key or the `GPUSTACK_CONTAINER_NAMESPACE` environment variable. |
| `--image-repo` value                        | `gpustack/gpustack`                    | Override the default image repository for the GPUStack container. Do not include the tag in the value; GPUStack appends the version tag automatically.<br/>If the image `gpustack/gpustack:<tag>` lives outside the `gpustack` namespace, e.g. `awesome.com/amazing-group/amazing-subgroup/gpustack-ai/gpustack:<tag>`, first point `--system-default-container-registry=awesome.com/amazing-group/amazing-subgroup` to the registry with the parent namespace, then set this flag (or the server/worker `image_repo` config key, or the `GPUSTACK_IMAGE_REPO` environment variable) to `gpustack-ai/gpustack`. |
| `--gateway-mode` value                      | `auto`                                 | Gateway running mode. Options: embedded, incluster, external, disabled, or auto (default).                                           |
| `--gateway-kubeconfig` value                | (empty)                                | Path to the kubeconfig file for gateway. Only useful for external gateway-mode.                                                       |
| `--gateway-upstream-server-address` value            | (empty)                                | Comma-separated `host:port` addresses (e.g. `10.0.0.10:8080,10.0.0.11:8080`) that an external gateway uses to reach GPUStack servers for the `gpustack` upstream and cold-start entry upstreams. Use either IP addresses, or full DNS names (e.g. `lb.internal:8080`) that share one port. When unset, defaults to `<advertise-address>:<api-port>`. Required when running multiple servers with `--gateway-mode=external`. |
| `--gateway-namespace` value                 | `higress-system`                       | The namespace where the gateway component is deployed.                                                                                |
| `--trusted-proxy-cidrs` value               | (empty)                                | CIDR networks of proxies deployed in front of the gateway (repeat the flag for multiple networks). The client IP resolution walks `X-Forwarded-For` from the right through these proxies; when unset, only the address the gateway itself observed is used, so client-supplied forwarding headers cannot spoof the source address. List a subnet only when the proxy in front appends `X-Forwarded-For` itself. |
| `--service-discovery-name` value            | (empty)                                | The name of the service discovery service in DNS. Only useful when deployed in Kubernetes with service discovery.                     |
| `--namespace` value                         | (empty)                                | Kubernetes namespace for GPUStack to deploy gateway routing rules and model instances.                                                |
| `--disable-tracing`                         | `False`                                | Disable GPUStack-managed trace export and embedded Tempo.                                                                             |
| `--trace-otlp-endpoint` value               | (empty)                                | OTLP/gRPC `host:port` for exporting traces to an external receiver. Overrides embedded Tempo when set.                                |
| `--log-otlp-endpoint` value                 | (empty)                                | Full OTLP/HTTP logs URL (e.g., `http://<collector-host>:4318/v1/logs`) to enable structured log collection and export.                |

!!! note "External Higress Gateway"

    - Do not share one external Higress gateway between two GPUStack instances. Although `gpustack-upstreams` paths are isolated by namespace, `McpBridge`, model entry names, and `WasmPlugin` CRs are shared across the gateway.
    - Install the Higress `EnvoyFilter` CRD and grant GPUStack permission to manage `EnvoyFilter` resources in the gateway namespace. GPUStack requires the internal-headers filter before publishing gateway routes and plugins.
    - The `gpustack-internal-headers` `EnvoyFilter` applies to the entire gateway listener, so other routes sharing an external Higress gateway with GPUStack will no longer receive `x-envoy-internal` from private-IP requests.

### Server Options

| <div style="width:180px">Flag</div>              | <div style="width:100px">Default</div>           | Description                                                                                                                                                                                                                                                                                                                                   |
|--------------------------------------------------|--------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--port` value                                   | `80`                                             | Port to bind the server to.                                                                                                                                                                                                                                                                                                                   |
| `-t` value, `--token` value                      | (empty)                                          | On a fresh server-only installation, supplying a token creates the built-in `Default Cluster`. With `--enable-worker`, the server generates a token if you omit it. The embedded worker shares the cluster token. The server keeps an existing token and writes the active value to `<data-dir>/token`.                                       |
| `--tls-port` value                               | `443`                                            | Port to bind the TLS server to.                                                                                                                                                                                                                                                                                                               |
| `--api-port` value                               | `30080`                                          | Port to bind the GPUStack API server to.                                                                                                                                                                                                                                                                                                      |
| `--proxy-port` value                             | `30079`                                          | Port to bind the GPUStack proxy server to.                                                                                                                                                                                                                                                                                                    |
| `--database-port` value                          | `5432`                                           | Port of the embedded PostgresSQL database.                                                                                                                                                                                                                                                                                                    |
| `--metrics-port` value                           | `10161`                                          | Port to expose server metrics.                                                                                                                                                                                                                                                                                                                |
| `--disable-metrics`                              | `False`                                          | Disable server metrics.                                                                                                                                                                                                                                                                                                                       |
| `--trace-ingest-port` value                      | `30082`                                          | Internal HTTP port for the trace-ingest process that receives authenticated Worker uploads.                                                                                                                                                                                                                                                   |
| `--usage-ingest-port` value                      | `30081`                                          | Port to bind the gateway usage-ingest service to.                                                                                                                                                                                                                                                                                            |
| `--usage-ingest-address` value                   | (empty)                                          | `host:port` the gateway sends usage reports to when the ingest service runs outside this host (e.g. a Kubernetes Service). Unset means the loopback service for the embedded gateway, or the API server otherwise.                                                                                          |
| `--disable-usage-ingest`                         | `False`                                          | Serve gateway usage reports from the API server instead of the usage-ingest service.                                                                                                                                                                                                                                                        |
| `--disable-worker`                               | (empty)                                          | (DEPRECATED) Disable the embedded worker for the GPUStack server. New installations will not have the embedded worker by default. Use '--enable-worker' to enable the embedded worker if needed. If neither flag is set, for backward compatibility, the embedded worker will be enabled by default for legacy installations prior to v2.0.1. |
| `--enable-worker`                                | `False`                                          | Enable the embedded worker for the GPUStack server.                                                                                                                                                                                                                                                                                           |
| `--bootstrap-password` value                     | Auto-generated.                                  | Initial password for the default admin user.                                                                                                                                                                                                                                                                                                  |
| `--jwt-token-expire-minutes` value               | `120`                                            | Lifetime of each Web UI session token and its cookie, in minutes (1 to 525600). Active sessions can renew before expiration. Can also be set with `GPUSTACK_JWT_TOKEN_EXPIRE_MINUTES`. |
| `--log-stream-timeout-seconds` value             | `GPUSTACK_PROXY_TIMEOUT_SECONDS` (`1800` by default) | Total time in seconds for a live log request to a worker (model instances, benchmarks, and KV Cache). Use `0` to disable the total timeout; idle streams with no output still time out after `GPUSTACK_PROXY_TIMEOUT_SECONDS` (`1800` by default). Can also be set with `GPUSTACK_LOG_STREAM_TIMEOUT_SECONDS`. |
| `--database-url` value                           | Embedded PostgreSQL.                             | URL of the database. Supports PostgreSQL 13.0+, MySQL 8.0.36+, and compatible databases such as openGauss (postgresql:// scheme) and OceanBase (mysql:// scheme). Example: postgresql://username:password@host:port/dbname or mysql://username:password@host:port/dbname                                                                      |
| `--redis-url` value                              | None                                             | URL of an external Redis for features that need shared, fast state (the LB plugin's shared-state backend). Format: `redis://host[:port][/db]`. Credentials are refused (they would be materialized in the gateway CR) and TLS (`rediss://`) is not supported. A bare Kubernetes Service name (for example `redis://gpustack-redis:6379/0`) resolves in the gateway namespace; use a fully qualified DNS name when Redis is deployed elsewhere.                                                                                |
| `--ssl-keyfile` value                            | (empty)                                          | Path to the SSL key file.                                                                                                                                                                                                                                                                                                                     |
| `--ssl-certfile` value                           | (empty)                                          | Path to the SSL certificate file.                                                                                                                                                                                                                                                                                                             |
| `--ssl-ca-certfile` value                        | (empty)                                          | Path to the PEM CA bundle workers use to verify the GPUStack server. Required when the server certificate is signed by a private CA.                                                                                                                                                                                                      |
| `--force-auth-localhost`                         | (unset)                                          | (Deprecated, no-op) Localhost callers are always authenticated; retained for backwards compatibility and will be removed in a future release.                                                                                                                                                                                                 |
| `--scheduler-validation` | (unset) | Force `strict` or `warn` for [engine compatibility checks](../environment-variables.md#engine-compatibility-checks). Leave unset to honor model and role preferences. |
| `--disable-update-check`                         | `False`                                          | Disable update check.                                                                                                                                                                                                                                                                                                                         |
| `--ota-server-url` value                         | (empty)                                          | URL of the OTA server the official content sources are read from — the index and the files sit directly under it, e.g. https://ota.example.com/gpustack. Defaults to the public OTA server; point it at a copy of your own when that one is unreachable from your network, or to serve an internal deployment from your own repository. It covers all three kinds of content at once, they stay `Official` and keep auto-updating, and `Reset to Official Source` in the UI returns to it. See [OTA Content Updates](../user-guide/ota-content-updates.md). |
| `--disable-openapi-docs`                         | `False`                                          | Disable autogenerated OpenAPI documentation endpoints (Swagger UI at /docs, ReDoc at /redoc, and the raw spec at /openapi.json).                                                                                                                                                                                                              |
| `--model-catalog-file` value                     | (empty)                                          | Path or URL to the model catalog file.                                                                                                                                                                                                                                                                                                        |
| `--enable-cors`                                  | `False`                                          | Enable Cross-Origin Resource Sharing (CORS) on the server.                                                                                                                                                                                                                                                                                    |
| `--allow-credentials`                            | `False`                                          | Allow cookies and credentials in cross-origin requests.                                                                                                                                                                                                                                                                                       |
| `--allow-origins` value                          | `["*"]`                                          | Origins allowed for cross-origin requests. Specify the flag multiple times for multiple origins. Example: `--allow-origins https://example.com --allow-origins https://api.example.com`                                                                                                                                                       |
| `--allow-methods` value                          | `["GET", "POST"]`                                | HTTP methods allowed in cross-origin requests. Specify the flag multiple times for multiple methods. Example: `--allow-methods GET --allow-methods POST`                                                                                                                                                                                      |
| `--allow-headers` value                          | `["Authorization", "Content-Type", "X-API-Key", "X-GPUStack-Expected-Updated-At"]` | HTTP request headers allowed in cross-origin requests. Specify the flag multiple times for multiple headers. Example: `--allow-headers Authorization --allow-headers X-API-Key --allow-headers Content-Type`                                                                                                                                  |
| `--oidc-issuer` value                            | (empty)                                          | OpenID Connect issuer URL.                                                                                                                                                                                                                                                                                                                    |
| `--oidc-client-id` value                         | (empty)                                          | OpenID Connect client ID.                                                                                                                                                                                                                                                                                                                     |
| `--oidc-client-secret` value                     | (empty)                                          | OpenID Connect client secret.                                                                                                                                                                                                                                                                                                                 |
| `--oidc-redirect-uri` value                      | (empty)                                          | The redirect URI configured in your OIDC application. This must be set to `<server-url>/auth/oidc/callback`.                                                                                                                                                                                                                                  |
| `--external-auth-post-logout-redirect-key` value | (empty)                                          | Generic parameter name used for post-logout redirection across different IdPs. Applied to both OIDC and SAML.                                                                                                                                                                                                                                 |
| `--oidc-pkce`                                    | `False`                                          | Enable PKCE with `S256` for OIDC login.                                                                                                                                                                                                                                                                                                       |
| `--oidc-skip-userinfo`                           | `False`                                          | Skip requesting the OIDC userinfo_endpoint and instead attempt to parse it directly from the header.                                                                                                                                                                                                                                          |
| `--oidc-use-userinfo`                            | (empty)                                          | [Deprecated] Use the UserInfo endpoint to fetch user details after authentication.                                                                                                                                                                                                                                                            |
| `--saml-idp-server-url` value                    | (empty)                                          | SAML Identity Provider server URL.                                                                                                                                                                                                                                                                                                            |
| `--saml-idp-entity-id` value                     | (empty)                                          | SAML Identity Provider entity ID.                                                                                                                                                                                                                                                                                                             |
| `--saml-idp-x509-cert` value                     | (empty)                                          | SAML Identity Provider X.509 certificate.                                                                                                                                                                                                                                                                                                     |
| `--saml-sp-entity-id` value                      | (empty)                                          | SAML Service Provider entity ID.                                                                                                                                                                                                                                                                                                              |
| `--saml-sp-acs-url` value                        | (empty)                                          | SAML Service Provider Assertion Consumer Service URL. This must be set to `<server-url>/auth/saml/callback`.                                                                                                                                                                                                                                  |
| `--saml-sp-x509-cert` value                      | (empty)                                          | SAML Service Provider X.509 certificate.                                                                                                                                                                                                                                                                                                      |
| `--saml-sp-private-key` value                    | (empty)                                          | SAML Service Provider private key.                                                                                                                                                                                                                                                                                                            |
| `--saml-idp-logout-url` value                    | (empty)                                          | SAML Identity Provider Single Logout endpoint URL.                                                                                                                                                                                                                                                                                            |
| `--saml-sp-slo-url` value                        | (empty)                                          | SAML Service Provider Single Logout Service callback URL (e.g., `<server-url>/auth/saml/logout/callback`).                                                                                                                                                                                                                                    |
| `--saml-security` value                          | (empty)                                          | SAML security settings in JSON format.                                                                                                                                                                                                                                                                                                        |
| `--cas-server-url` value                         | (empty)                                          | CAS (Central Authentication Service) server base URL, e.g., `https://cas.example.com/cas`. Setting this enables CAS login and requires `--cas-callback-url` or `--server-external-url`.                                                                                                                                                     |
| `--cas-callback-url` value                       | (empty)                                          | CAS callback URL registered with the CAS server. Required when CAS is enabled unless `--server-external-url` is set, in which case it defaults to `<server-external-url>/auth/cas/callback`.                                                                                                                                                  |
| `--cas-validate-endpoint` value                  | `/p3/serviceValidate`                            | CAS ticket validation endpoint, relative to `--cas-server-url`. Use `/serviceValidate` for pre-CAS-3.0 servers (no attribute support).                                                                                                                                                                                                        |
| `--cas-username-attribute` value                 | (empty)                                          | CAS XML attribute name to use as the GPUStack username. Defaults to the CAS `cas:user` element when unset.                                                                                                                                                                                                                                    |
| `--cas-full-name-attribute` value                | (empty)                                          | CAS XML attribute name to use as the user's full name.                                                                                                                                                                                                                                                                                        |
| `--cas-avatar-attribute` value                   | (empty)                                          | CAS XML attribute name to use as the user's avatar URL.                                                                                                                                                                                                                                                                                       |
| `--external-auth-provider-name` value            | (empty)                                          | Name of the identity provider shown on the login page's SSO button, e.g., `Okta`. Defaults to the protocol name (OIDC/SAML/CAS) when unset.                                                                                                                                                                                                   |
| `--external-auth-name` value                     | (empty)                                          | Mapping of external authentication user information to username, e.g., preferred_username.                                                                                                                                                                                                                                                    |
| `--external-auth-full-name` value                | (empty)                                          | Mapping of external authentication user information to user's full name. Multiple elements can be combined, e.g., `name` or `firstName+lastName`.                                                                                                                                                                                             |
| `--external-auth-avatar-url` value               | (empty)                                          | Mapping of external authentication user information to user's avatar URL.                                                                                                                                                                                                                                                                     |
| `--external-auth-default-inactive`               | `False`                                          | True if new users should be deactivated by default.                                                                                                                                                                                                                                                                                           |
| `--external-auth-insecure-skip-tls-verify`       | `False`                                          | Skip TLS verification for the external-auth IdP handshake (OIDC/CAS). For testing against self-signed IdPs only; never use in production.                                                                                                                                                                                                     |
| `--server-external-url` value                    | (empty)                                          | The external server URL for worker registration. This option is required when provisioning workers via cloud providers, ensuring that workers can connect to the server correctly.                                                                                                                                                            |
| `--trusted-hosts` value                          | (empty)                                          | Allowlist for `the X-Forwarded-Host` header behind a reverse proxy. When unset, derived from `--server-external-url`. If both are unset, it defaults to `*` to trust any host (not recommended unless the server is only reachable via a trusted proxy).                                                                                      |
| `--saml-sp-attribute-prefix` value               | (empty)                                          | SAML Service Provider attribute prefix, used for fetching attributes specified by --external-auth-\*.                                                                                                                                                                                                                                         |
| `--gateway-concurrency` value                    | `16`                                             | Number of concurrent connections for the embedded gateway.                                                                                                                                                                                                                                                                                    |
| `--gateway-watch-isolation` value                | `auto`                                           | Keep the server's /v2 API route out of the inference Wasm filters so long-lived Watch streams stop pinning old Wasm VMs. Options: auto (default: on when the gateway is Higress >= 2.2.8), on, off.                                                                                                                                           |
| `--disable-builtin-observability`                | `False`                                          | Disable embedded Grafana and Prometheus services.                                                                                                                                                                                                                                                                                             |
| `--trace-query-url` value | (empty) | Base HTTP(S) URL for querying Tempo in deployment details. |
| `--log-query-url` value | (empty) | Loki HTTP(S) base URL for querying exported system logs via `/v2/system/logs` and platform diagnostic tools. Set `GPUSTACK_LOG_QUERY_AUTHORIZATION` for HTTPS authentication. |
| `--log-query-ca-file` value | (empty) | Path to a custom CA bundle for HTTPS Loki queries (`--log-query-url` must use `https://`). |
| `--builtin-prometheus-port` value                | `19090`                                          | Port for the embedded Prometheus service.                                                                                                                                                                                                                                                                                                     |
| `--builtin-grafana-port` value                   | `13000`                                          | Port for the embedded Grafana service.                                                                                                                                                                                                                                                                                                        |
| `--prometheus-url` value                         | (empty)                                          | Base URL of an external Prometheus to query. When unset, the embedded one is used if it is enabled. Set this to keep metric-backed features (model and PD dashboards, bandwidth self-check) working on a deployment that delegates observability to its own stack.                                                                             |
| `--grafana-url` value                            | (empty)                                          | Grafana base URL for dashboard redirects and proxying. Must be browser-reachable (not a container-only hostname). If set, embedded Grafana and Prometheus will be disabled. Only required for external Grafana.                                                                                                                               |
| `--grafana-worker-dashboard-uid` value           | (empty)                                          | Grafana dashboard UID for worker dashboard redirects.                                                                                                                                                                                                                                                                                         |
| `--grafana-model-dashboard-uid` value            | (empty)                                          | Grafana dashboard UID for model dashboard redirects.                                                                                                                                                                                                                                                                                          |
| `--benchmark-archive-max-total-bytes` value | `0`                                              | Total benchmark archive capacity in bytes when the server first initializes the shared policy. Use 0 for unlimited. Change the active limit under Archive Storage on the Benchmarks page. |
| `--benchmark-archive-retention-days` value       | (empty)                                          | Benchmark archive retention in days. When unset, archives are retained with the benchmark record. |
| `--benchmark-archive-sample-step-seconds` value  | `5`                                              | Requested interval in seconds between saved benchmark monitoring points. |
| `--benchmark-archive-source-interval-seconds` value | (empty)                                          | Effective interval in seconds at which the external Prometheus sources used by benchmark charts are updated. |
| `--benchmark-archive-flush-interval-seconds` value | `60`                                             | Seconds between saved benchmark archive checkpoints. Final capture is scheduled separately when the benchmark ends. |
| `--benchmark-archive-settle-seconds` value       | `30`                                             | Seconds to wait for source metrics to finish arriving after the benchmark ends. |
| `--benchmark-archive-max-concurrency` value      | `2`                                              | Maximum concurrent benchmark archive jobs per server. |
| `--benchmark-archive-max-run-bytes` value        | `268435456`                                      | Maximum size in bytes for each of the compressed and uncompressed forms of a benchmark archive. |

### Worker Options

| <div style="width:180px">Flag</div>      | <div style="width:100px">Default</div> | Description                                                                                                                                                                                  |
|------------------------------------------|----------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `-t` value, `--token` value              | (empty)                                | On a worker, the same option supplies the target cluster's registration token. Get it from `Add Worker` → `Run command` or, for the built-in `Default Cluster`, from `<data-dir>/token` on the server. Keep the token available for re-registration on restart. |
| `-s` value, `--server-url` value         | (empty)                                | Server to connect to.                                                                                                                                                                        |
| `--worker-name` value                    | (empty)                                | Name of the worker node. Use the hostname by default.                                                                                                                                        |
| `--worker-ip` value                      | (empty)                                | IP address of the worker node. Auto-detected by default.                                                                                                                                     |
| `--disable-worker-metrics`               | `False`                                | Disable metrics.                                                                                                                                                                             |
| `--worker-metrics-port` value            | `10151`                                | Port to expose metrics.                                                                                                                                                                      |
| `--worker-port` value                    | `10150`                                | Port to bind the worker to. Use a consistent value for all workers.                                                                                                                          |
| `--worker-trace-proxy-port` value | (automatic) | Loopback port for the Worker OTLP trace proxy. By default the Worker saves and reuses its automatically assigned port. (`GPUSTACK_WORKER_TRACE_PROXY_PORT`) |
| `--service-port-range` value             | `40000-40063`                          | Port range for inference services, specified as a string in the form 'N1-N2'. Both ends of the range are inclusive.                                                                          |
| `--ray-port-range` value                 | `41000-41999`                          | Port range for Ray services(vLLM distributed deployment using), specified as a string in the form 'N1-N2'. Both ends of the range are inclusive.                                             |
| `--log-dir` value                        | (empty)                                | Directory to store logs.                                                                                                                                                                     |
| `--system-reserved` value                | (empty)                                | The system reserves resources for the worker during scheduling, measured in GiB. By default, no resources are reserved, Example: '{\"ram\": 2, \"vram\": 1}'.                                |
| `--enable-hf-transfer`                   | `False`                                | [Deprecated] hf_transfer support was removed in huggingface_hub v1.0; this flag is a no-op. hf_xet is now the default downloader.                                                            |
| `--enable-hf-xet`                        | `False`                                | [Deprecated] Enable downloading model files using Hugging Face Xet.                                                                                                                          |
| `--worker-ifname` value                  | (empty)                                | Network interface name of the worker node. Auto-detected by default.                                                                                                                         |
| `--kv-transfer-ifname` value                      | (empty)                                | KV transfer interface in built-in vLLM NIXL and SGLang NIXL deployments. Examples include the Linux interface `ens5f0`, the RDMA HCA port `mlx5_2:1`, and a comma-separated device list such as `ens5f0,ens6f0`. See [KV interface selection](../user-guide/pd-disaggregation.md#the-kv-transfer-interface). |
| `--proxy-mode` value                     | (empty)                                | Proxy mode for accessing model instances: `direct`, `worker`, or `tunnel` (worker dials out to the server; for workers behind firewall/NAT). Default `direct` embedded, `worker` standalone. |
| `--benchmark-image-repo` value           | `gpustack/benchmark-runner`            | Override the default benchmark image repo for the GPUStack benchmark container. Unlike `--image-repo`, this value is used as-is, so include the tag.<br/>If the image `gpustack/benchmark-runner:<tag>` lives outside the `gpustack` namespace, e.g. `awesome.com/amazing-group/amazing-subgroup/gpustack-ai/benchmark-runner:<tag>`, first point `--system-default-container-registry=awesome.com/amazing-group/amazing-subgroup` to the registry with the parent namespace, then set this flag (or the worker `benchmark_image_repo` config key, or the `GPUSTACK_BENCHMARK_IMAGE_REPO` environment variable) to `gpustack-ai/benchmark-runner:<tag>`. |
| `--benchmark-dir` value                  | `<data-dir>/benchmarks`                | Directory to store benchmark results.                                                                                                                                                        |
| `--benchmark-max-duration-seconds` value | (empty)                                | Max duration for a benchmark before timeout. Disabled when empty.                                                                                                                            |

### Available Environment Variables

Most command line parameters can also be set via environment variables with the `GPUSTACK_` prefix and in uppercase
format (e.g., `--data-dir` can be set via `GPUSTACK_DATA_DIR`).

For environment variables beyond the command-line parameters mentioned above, please refer to
the [environment variables documentation](../environment-variables.md).

## Config File

!!! warning "Gateway usage-report authentication"

    Upgrade the server, the `gpustack-token-usage` module, and its generated
    configuration together. The module uses `report_header_add` exclusively
    for its reports. The forwarding credential in `header_add` is separate
    from the credential used to authorize usage ingestion.
    Never place the report credential in forwarding or ext-auth headers.

    Use module version 1.9.0 or later, including with custom module URLs.
    Bundled deployments require a plugin package containing a supported build.
    Mixed versions can lose usage records when retries are exhausted. To roll back,
    stop inference traffic, block external access to the internal metrics endpoint,
    and restore the server, module, and configuration together. No database migration
    is required.

You can configure start options using a YAML-format config file when starting GPUStack server or worker. Here is a
complete example:

```yaml
# Common Options
advertise_address: exposed_server_or_worker_ip
debug: false
data_dir: /path/to/data_dir
cache_dir: /path/to/cache_dir
benchmark_dir: /path/to/benchmark_dir
benchmark_image_repo: gpustack/benchmark-runner
container_namespace: gpustack
token: your_token
huggingface_token: your_huggingface_token
insecure_tls: false

# Server Options
port: 80
tls_port: 443
api_port: 30080
metrics_port: 10161
disable_metrics: false
enable_worker: false
bootstrap_password: your_admin_password
jwt_token_expire_minutes: 120
# If omitted, the log stream timeout inherits GPUSTACK_PROXY_TIMEOUT_SECONDS.
# log_stream_timeout_seconds: 1800
database_url: postgresql://username:password@host:port/dbname
# database_url: mysql://username:password@host:port/dbname
ssl_keyfile: /path/to/keyfile
ssl_certfile: /path/to/certfile
ssl_ca_certfile: /path/to/ca-bundle.pem
disable_update_check: false
disable_openapi_docs: false
model_catalog_file: /path_or_url/to/model_catalog_file
enable_cors: false
allow_credentials: false
allow_origins: [ "*" ]
allow_methods: [ "GET", "POST" ]
allow_headers: [ "Authorization", "Content-Type", "X-API-Key", "X-GPUStack-Expected-Updated-At" ]
oidc_issuer: https://your_oidc_issuer
oidc_client_id: your_oidc_client_id
oidc_client_secret: your_oidc_client_secret
oidc_redirect_uri: http://your_gpustack_server_url/auth/oidc/callback
saml_idp_server_url: https://your_saml_idp_server_url
saml_idp_entity_id: your_saml_idp_entity_id
saml_idp_x509_cert: your_saml_idp_x509_cert_pem
saml_sp_entity_id: your_saml_sp_entity_id
saml_sp_acs_url: http://your_gpustack_server_url/auth/saml/callback
saml_sp_x509_cert: your_saml_sp_x509_cert_pem
saml_sp_private_key: your_saml_sp_private_key_pem
saml_security: '{"wantAssertionsSigned": true, "wantMessagesSigned": true}'
cas_server_url: https://your_cas_server_url
cas_username_attribute: uid
cas_full_name_attribute: displayName
external_auth_provider_name: Okta
external_auth_name: email
external_auth_full_name: name
external_auth_avatar_url: picture
server_external_url: http://your_gpustack_server_url_for_external_access
trusted_hosts: [ "your_reverse_proxy_hostname" ]
disable_builtin_observability: false
builtin_prometheus_port: 19090
builtin_grafana_port: 13000
# Per-plugin overrides for the API gateway, keyed by the plugin's manifest name
# -- which for several of them is not the name of the WasmPlugin resource they
# are deployed as (`transformer` is deployed as `gpustack-header-transformer`,
# `ai-statistics` as `gpustack-ai-statistics`). Keying by the wrong one matches
# nothing, silently.
#
# `url` / `sha256` / `image_pull_policy` say where Envoy pulls the module from,
# replacing the address derived from the bundled plugin manifest. `config` is
# the plugin's own settings and is validated against what that plugin accepts,
# so a field it does not declare fails startup rather than being ignored.
gateway_plugin:
  gpustack-ext-auth:
    config:
      local_auth:
        # Whether the gateway authenticates API keys itself. Turned off, every
        # credential is forwarded to the server instead, as it was before.
        enabled: true
      authz:
        # How long the gateway waits for the server to authorize a request.
        # Sized for a loaded server rather than a healthy one: a server that is
        # down refuses the connection and is detected at once, so this governs
        # only the case of one too busy to answer yet -- where waiting is what
        # keeps a load spike from being read as an outage.
        timeout: 30000
      # Let a caller the gateway authenticated itself through while the server
      # is unreachable -- a rolling upgrade included. Authorization is skipped
      # for the duration; unknown keys and anonymous callers are still refused.
      failure_mode_allow_authenticated: true
  ai-statistics:
    config:
      enable_content_types: [ application/json, text/event-stream ]
  # Fields are the plugin's own camelCase config keys; only whitelisted ones
  # are accepted, so a field the server does not vouch for fails startup
  # instead of being forwarded.
  gpustack-ai-proxy:
    config:
      # Reject tool-call messages that arrive without the assistant message
      # that initiated them ("strict"), or the plugin's default ("off").
      toolCallValidation: strict

# Worker Options
server_url: http://your_gpustack_server_url
worker_name: your_worker_name
worker_ip: 192.168.1.101
disable_worker_metrics: false
worker_metrics_port: 10151
worker_port: 10150
service_port_range: 40000-40063
ray_port_range: 41000-41999
log_dir: /path/to/log_dir
system_reserved:
  ram: 2
  vram: 1
enable_hf_transfer: false
proxy_mode: worker
```
