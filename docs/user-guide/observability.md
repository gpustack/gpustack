# Observability

Monitor GPUStack metrics with Prometheus and Grafana, and use inference logs and traces to investigate individual requests.

## Overview

GPUStack provides a comprehensive set of metrics for model serving and GPU resource management. By integrating Prometheus and Grafana, users can collect, store, and visualize these metrics in real time, enabling efficient monitoring and troubleshooting.

## Native Model Monitoring

Open a deployment name under **Model Service → Deployments** to view Overview, Monitoring, Instances, GPU Resources, and Configuration. Monitoring groups can be expanded independently and share the selected time, instance, and PD role filters.

- Runtime charts use the inference engines' metrics. Gateway measurements do not replace missing engine samples. PD latency is labeled by the producing role and represents a local request, not automatically the complete client request.
- Latency statistics are Avg, P50, P95, and P99 where supported. The statistic row covers the selected interval; trend points use the shorter rate window shown on the page. Missing observations remain gaps rather than zero. Unsupported, inapplicable, failed, and stale measurements are distinguished.
- GPU and host trends use owner-qualified stable identities. Upgrade Workers to collect the new stable history series; older Workers can still provide their latest reported device values. Unverifiable legacy device history is not reconstructed from GPU indexes. Physical measurements include other workloads sharing the device or host.
- Runtime history covers current instances and their observed source epochs. Hardware history covers the currently associated devices under their recorded owner; neither is a complete historical placement audit.

Model monitoring, Model dashboard redirects, and benchmark monitoring require the organization Owner role or platform administrator access. GPUStack also checks visibility of the requested deployment or benchmark and the associated resources.

Worker and GPU monitoring and their dashboard redirects follow resource visibility. Organization members can use these endpoints for resources they can view. Grafana and Prometheus proxy endpoints apply their own permissions.

The semantic endpoints are `GET /v2/models/{id}/metrics` and `GET /v2/models/{id}/resource-metrics`. They accept controlled filters; clients do not submit PromQL. Charts, tables, and CSV exports use the same authorized results.

## Built-in Observability (Default)

By default, GPUStack starts with an embedded Prometheus and Grafana. You can access them via:

- **Prometheus**: `http://your_gpustack_server_host_ip/prometheus`
- **Grafana**: `http://your_gpustack_server_host_ip/grafana`

Built-in Grafana is configured for anonymous Viewer access and has the login form disabled. Admin credentials remain `admin` / `grafana` by default.

## External Observability (Optional)

If you want an external Prometheus/Grafana stack, we recommend using the provided Docker Compose files:

Run the following commands to clone the latest stable release:

```bash
LATEST_TAG=$(
    curl -s "https://api.github.com/repos/gpustack/gpustack/releases" \
    | grep '"tag_name"' \
    | sed -E 's/.*"tag_name": "([^"]+)".*/\1/' \
    | grep -Ev 'rc|beta|alpha|preview' \
    | head -1
)
echo "Latest stable release: $LATEST_TAG"
git clone -b "$LATEST_TAG" https://github.com/gpustack/gpustack.git
cd gpustack/docker-compose
```

Before starting, set `GPUSTACK_GRAFANA_URL` to a browser-reachable Grafana URL (not a container-only hostname like `grafana`). The Compose file points `GPUSTACK_PROMETHEUS_URL` to `http://prometheus:9090` on the Compose network by default so GPUStack's native monitoring charts can query Prometheus directly.

Start external Prometheus/Grafana (this disables the built-in stack):

```bash
sudo docker compose -f docker-compose.external-observability.yaml up -d
```

If you already have an external Prometheus/Grafana stack, you can configure it manually instead:

1. **Configure Prometheus to scrape GPUStack metrics**  
   Add targets for the GPUStack metrics endpoint (default `:10161`) and worker discovery endpoint. Example:

   ```yaml
   scrape_configs:
     - job_name: gpustack-worker-discovery
       scrape_interval: 5s
       http_sd_configs:
         - url: "http://<gpustack_server_host>:10161/metrics/targets"
           refresh_interval: 1m
     - job_name: gpustack-server
       scrape_interval: 10s
       static_configs:
         - targets: ["<gpustack_server_host>:10161"]
   ```

   Workers in `tunnel` proxy mode are only reachable through the server's forward proxy (default port `30079`), which authenticates every request it relays. To scrape those workers, add a job that presents the registration token of a cluster as the credential for the proxy hop. The command that the UI shows when you add a worker contains it. Keep it secret, because it also allows workers to join the cluster. API keys created in the UI are refused with 401. With the embedded gateway, which is the default, this port only accepts connections from inside the server container:

   ```yaml
     - job_name: gpustack-proxy-worker-discovery
       scrape_interval: 5s
       proxy_url: "http://<gpustack_server_host>:30079"
       authorization:
         credentials: "<cluster_registration_token>"
       http_sd_configs:
         - url: "http://<gpustack_server_host>:10161/metrics/proxy-targets"
           refresh_interval: 1m
   ```
2. **Import GPUStack dashboards into Grafana**  
   Use the dashboards provided in the `docker-compose/grafana/grafana_dashboards/` directory as a starting point.
3. **Point GPUStack to your Grafana and Prometheus**  
   Set `GPUSTACK_GRAFANA_URL` to the externally reachable Grafana URL so dashboard redirects work (this must be reachable from the user's browser), and set `GPUSTACK_PROMETHEUS_URL` to the Prometheus base URL reachable from the GPUStack Server so native monitoring charts can query metrics.

## Accessing Metrics

- **GPUStack Metrics Endpoint**:  
  Access metrics at `http://<gpustack_server_host>:10161/metrics`
- **GPUStack Worker Metrics Targets**:  
  Access metrics at `http://<gpustack_server_host>:10161/metrics/targets`
- **Prometheus UI**:  
  Access Prometheus at `http://<host>:19090` by default, or the port configured by `--builtin-prometheus-port` / `GPUSTACK_BUILTIN_PROMETHEUS_PORT`.
- **Grafana UI**:  
  Access Grafana at `http://<host>:13000` by default, or the port configured by `--builtin-grafana-port` / `GPUSTACK_BUILTIN_GRAFANA_PORT`. Built-in Grafana is configured for anonymous Viewer access with the login form disabled. The admin credentials remain `admin` / `grafana` by default.

## Inference Logs and Traces

Use the `X-GPUStack-Request-Id` response header to look up inference logs, traces, and usage records. The bundled gateway always adds this header. Docker servers export traces to embedded Tempo by default. Helm Server releases deploy a dedicated Tempo workload by default. Log export is independent and requires a log endpoint.

In native mode (gateway disabled), GPUStack always generates a platform UUID for each inference request, returns it in the `X-GPUStack-Request-Id` response header, and records it on usage records. When trace or log export is enabled, it also replaces any client-supplied `X-Request-Id` in the request forwarded downstream so Worker and engine logs, traces, and usage records share the same ID. Associate the returned platform ID with your own business request ID on the client. When both exports are disabled, GPUStack preserves the client-supplied `X-Request-Id` forwarded downstream while still returning `X-GPUStack-Request-Id`.

| Trace destination or setting | Docker | Helm |
| --- | --- | --- |
| Built-in Tempo | Default on the Server | Default in a Server release |
| External OTLP/gRPC receiver | Set `GPUSTACK_TRACE_OTLP_ENDPOINT` | Set `tracing.endpoint` |
| Built-in Tempo block retention (default `168h`) | Set `GPUSTACK_BUILTIN_TEMPO_RETENTION` | Set `tracing.tempo.retention` |
| Disabled | Set `GPUSTACK_DISABLE_TRACING=true` | Set `tracing.enabled=false` |

Tempo removes expired blocks during periodic cleanup. Retention controls block age. Total disk use depends on the volume of traces received and the space required by the write-ahead log (WAL), compaction, and blocks pending deletion.

Estimate the space for retained blocks by multiplying the ingested trace rate by the average on-disk block bytes per trace and the retention duration in seconds. For a worked example, assume 10 requests per second, 100% sampling, one trace per sampled request, and 1,000 on-disk block bytes per trace. That gives about 864 MB of blocks per day, or 6.05 GB over seven days. Adding an illustrative 50% headroom brings the estimate to about 9.1 GB. Measure block bytes per trace and peak space for WAL, compaction, and pending deletions under a representative workload to size the volume and its headroom.

In deployment details, `Request Tracing` shows up to 20 matching platform requests from the last 24 hours initially. Organization owners and platform administrators can view traces for models they can access. Set a time range and filter by instance, HTTP status or minimum request duration. To locate a specific request, paste its exact `X-GPUStack-Request-Id`. For external Tempo, configure `GPUSTACK_TRACE_QUERY_URL` or `tracing.queryURL`.

Check `GET /v2/models/{id}/request-traces/capabilities`. Both `tracing_enabled` and `trace_query_configured` must be `true`. If the first is false, check trace export. If only the second is false, check the Server's Tempo query client and HTTP endpoint (`GPUSTACK_TRACE_QUERY_URL` or Helm `tracing.queryURL`). An OTLP receiver alone cannot answer queries.

For [Enterprise resource pools](https://docs.gpustack-enterprise.ai/enterprise/resource-pools/#investigate-a-slow-request-with-request-traces), check `pool.queue_wait` (waiting for a GPU), `pool.drain_previous` (previous requests finishing) and `pool.model_switch` (starting the next model). If switching dominates, compare instance startup logs with the pool's switch history. Without trace queries, authorized users can still inspect that history.

Select **Load more** to append results using the same filters. Each click makes one search. Results are samples and may omit requests, especially during bursts. A fallback can appear under both models. A stream that disconnects after HTTP 200 can match both **2xx** and **Disconnected**. Open a request to inspect its final outcome, retries and available Router, Prefill and Decode spans. Calls made directly to an instance do not appear in the list.

The API `GET /v2/models/{id}/request-traces` accepts `q` (exact platform request ID), `window` or `start` and `end` (Unix seconds), `instance_id` (platform entry instance), `http_status`, `min_duration_ms` and `page_size` (1–200). When present, pass the fields in `next_query` with the same filters instead of `window`. Deduplicate by `trace_id` and `entry_span_id` as batches can overlap. A true `truncated` flag indicates partial results, either because the search skipped a busy interval or because Tempo did not finish all search jobs. If Tempo reports an incomplete search with no matches, the API returns HTTP 503 so callers can retry.

When using external Tempo, give each GPUStack installation its own Tempo instance or tenant. If multiple installations use one Tempo cluster, configure their ingest and query endpoints to select the tenant assigned to each installation. Model IDs are local to GPUStack, so sharing a tenant can expose requests from another installation with the same model ID.

When log export is enabled, the Server and Workers write one JSON stream to the container console. Alloy reads that stream alongside supported engine log formats. To check for discarded records, use Alloy's `otelcol_processor_filter_logs_filtered_total` metric with the `engine_format` or `higress_format` component. The engine filter rejects standalone plain-text lines without a recognized log prefix.

For standard vLLM and SGLang launches, GPUStack automatically configures enabled log export (`vLLM >= 0.10.1`, `SGLang >= 0.5.9`) and trace export on managed runner images (`vLLM >= 0.17.0`, `SGLang >= 0.5.12`). Managed PD Router recipes apply their supported observability defaults. Older or custom images keep their existing launch behavior and continue to work with explicit telemetry settings, which always take precedence.

To skip automatic tracing for one deployment’s engines and managed PD Router, set `GPUSTACK_DISABLE_ENGINE_TRACING=1` under **Advanced Options → Environment Variables** on the deployment and restart its instances. Gateway and Worker tracing still follow the global settings. Remove the variable to restore automatic engine tracing on the next launch.

Managed engines authenticate to the Worker's local trace proxy with an instance-scoped credential. With bundled Tempo, the embedded gateway and the Helm Ingress route `POST /v2/traces/otlp` to the dedicated `trace-ingest` process. It checks Worker credentials and instance assignments in the database, then forwards accepted spans to Tempo. Higress exports its own spans directly to Tempo. Tempo ingestion requires mutual TLS; its client credentials belong only to platform components. Public inference entrypoints generate a new trace ID and do not inherit caller-supplied trace context.

The receiver accepts up to 16 simultaneous uploads and uses at most four database connections. Both the receiver and the main API return HTTP 503 when all upload slots are busy or the four-second upload deadline expires. The receiver also limits its shared Worker credential lookup to two seconds. Monitor `GET /healthz` on the internal receiver port (default `30082`) separately from the Server API. This checks the receiver process, not delivery to Tempo.

If a Worker receives a new API key during registration, restart the running model instances that export traces through that Worker's local proxy so they receive fresh trace credentials. Ordinary Worker restarts with the same API key keep the existing trace credentials valid.

External receiver authentication and network isolation are the operator's responsibility. Prevent workload containers from writing directly to a shared receiver; a reachable unauthenticated receiver does not provide tenant isolation. Keep platform credentials and the Worker data directory inaccessible to workload containers. Host-privileged containers require separate trusted Workers. Configuring a direct external trace receiver at deployment or disabling tracing stops built-in Tempo.

Platform administrators can enable **experimental** trace and log export independently in **Settings > Observability**. First, enable collection for the signal you need. For Docker, set `GPUSTACK_MANAGED_TRACE_EXPORT=true` or `GPUSTACK_MANAGED_LOG_EXPORT=true` and recreate the Server container. For Helm, upgrade the Server release with `tracing.managedExport` or `logging.managedExport` enabled. Managed tracing keeps built-in Tempo and sends a copy to the external receiver. Leave the direct destination for that signal unset. Log collection requires access to the log sources.

For logs from a separate Docker Worker, also set `GPUSTACK_MANAGED_LOG_EXPORT=true` on that Worker. Its Server URL must use HTTPS with a verifiable certificate. Leave the external collector credential on the Server. A Worker-only Helm release keeps its own log destination.

Set the OTLP/gRPC trace address (`host:port`) and full OTLP/HTTP log URL independently. Saving `Authorization` requires TLS for traces, HTTPS for logs and a [Settings encryption key (automatic or `GPUSTACK_SYSTEM_SETTINGS_KEY`)](../environment-variables.md#authentication-security). The optional test sends one sample from the Server without saving. Success means the Collector accepted the sample. The Server loads saved changes within a few seconds. Export covers all organizations. Overload or a receiver outage can cause gaps, so check actual delivery at the receiver.

### Configure Docker

1. To enable log export, set `GPUSTACK_LOG_OTLP_ENDPOINT=http://<collector-host>:4318/v1/logs` on the Server and each separate Worker that exports logs. Mount `/var/run/docker.sock:/var/run/docker.sock` and use a logging driver that supports `docker logs`.
2. To export traces to an external receiver, set `GPUSTACK_TRACE_OTLP_ENDPOINT=<collector-host>:4317` on the Server and each separate Worker. To use built-in Tempo with remote Workers, see [Enable Tracing on Existing Docker Workers](../upgrade/cluster.md#enable-tracing-on-existing-docker-workers).
3. Replace `<collector-host>` with a name or address reachable from those containers. Pass the variables with `docker run -e` or under `environment` in your Compose file, then recreate the containers.

Docker runs Tempo and Alloy inside the GPUStack container. Tempo stores its WAL and blocks under `<data_dir>/tempo` and listens on loopback (`127.0.0.1`) by default for both queries and OTLP ingest. Separate Docker Workers automatically forward local Worker and engine spans to the Server's authenticated trace ingest API without exposing port `4317`. Trace files follow the lifecycle of the Server data volume. To change block retention, set `GPUSTACK_BUILTIN_TEMPO_RETENTION` on the Server and recreate its container.

If you load-balance multiple Docker Server replicas within one GPUStack installation, configure `GPUSTACK_TRACE_OTLP_ENDPOINT` and `GPUSTACK_TRACE_QUERY_URL` on each replica to use the same external Tempo instance or tenant. With separate local Tempo stores, replicas can return different trace lists or show entries whose details they cannot retrieve.

Changing `GPUSTACK_BUILTIN_TEMPO_OTLP_LISTEN_ADDRESS` does not disable mutual TLS. Workers use the Server API instead of receiving Tempo client certificates. If Tempo configuration cannot be prepared, container startup fails with an error.

### Configure Helm

1. Configure the endpoints in the Helm values of each GPUStack release. Set `logging.endpoint` to enable log export and `tracing.endpoint` to use an external trace receiver. Worker-only releases can use the Server's receiver by setting `tracing.endpoint`.

   ```yaml
   logging:
     endpoint: "http://<collector-host>:4318/v1/logs"
   tracing:
     endpoint: "<collector-host>:4317"
   ```

2. Replace `<collector-host>` with the receiver address and upgrade the Helm release. Use a namespace-qualified Service DNS name for a Collector in another namespace.

The bundled Higress gateway writes JSON access logs by default. To change its format, set `higress-core.meshConfig.accessLogEncoding` and `higress-core.meshConfig.accessLogFormat` in the Helm values.

The Tempo and Alloy images use `global.hub`, which defaults to `docker.io`. For private mirrors, keep the `gpustack/mirrored-tempo` and `gpustack/mirrored-alloy` repository paths.

The Chart runs Tempo separately from the Server Pods and mounts an `emptyDir` at `/var/tempo` by default. Replacing the Tempo Pod discards traces stored on this volume. To persist traces across Pod replacements, set `tracing.tempo.existingClaim` to an existing PVC in the release namespace. The volume must be writable by UID or group `10001`. To change block retention, set `tracing.tempo.retention` and upgrade the release. An empty or invalid retention value uses `168h`.

Workers in the same release use the dedicated port on the internal Server service by default. Remote Workers using the Ingress URL upload to `POST /v2/traces/otlp` on that host. The Ingress routes this path to the same receiver, which checks Worker credentials and authentication policies before reserving an upload slot. Keep the receiver port (default `30082`) internal. Clients connecting to the API port directly still use the main process. The Server and bundled Higress use mutual TLS to write to Tempo; inference containers do not receive Tempo client credentials.

For GitOps deployments, create a Secret in the Server release's namespace and set `tracing.tempo.queryTLSSecretName` to its name. Include `ca.crt`, `server.crt`, `server.key`, `client.crt`, and `client.key`. The server certificate must cover `<release>-tempo.<namespace>.svc.<cluster-domain>`. Use the same CA when renewing the server and client certificates. Create a new Secret and update its name in the Helm values to roll the Tempo and Server Pods with the renewed certificates. Also include `tls.crt` and `tls.key` containing the same client certificate and key as `client.crt` and `client.key`; Higress obtains these through SDS. Restart existing model instances after upgrading to provision their trace credentials.

Restart or redeploy running model instances after changing their trace export endpoint.

### Redact Exported Logs

Alloy can replace matches in the log body, exception stack trace, and `path` with `***` before exporting logs. Use a list of non-empty RE2 regular expressions. An empty list disables redaction. Request, trace, and span IDs remain available for correlation.

For Docker, pass `GPUSTACK_LOG_REDACT_PATTERNS` as a JSON array of strings on each container that exports logs. This example masks email addresses and mainland Chinese mobile numbers:

```bash
GPUSTACK_LOG_REDACT_PATTERNS='["(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+[.][A-Z]{2,}","\\b1[3-9][0-9]{9}\\b"]'
```

For Helm, set the equivalent YAML list in each release that exports logs:

```yaml
logging:
  redactPatterns:
    - '(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+[.][A-Z]{2,}'
    - '\b1[3-9][0-9]{9}\b'
```

Recreate the Docker containers or upgrade the Helm release to apply the rules. Check the exported records in your log backend by `request_id`. The rules affect new exports from the GPUStack-managed Alloy. Original records remain available through `docker logs`, `kubectl logs`, or the runtime's log files. Previously exported records and traces are outside these rules.

For Docker log export, malformed `GPUSTACK_LOG_REDACT_PATTERNS` makes the prerun step exit before GPUStack services start, so the container does not finish starting. The value must be a valid JSON array whose entries are non-empty strings. The container log reports `Failed to pre-check the configuration: GPUSTACK_LOG_REDACT_PATTERNS must be a JSON array of strings` or identifies an entry as `GPUSTACK_LOG_REDACT_PATTERNS[<index>] must be a non-empty RE2 expression`. Correct the JSON or the identified entry, then recreate the container. This prerun check does not compile non-empty RE2 expressions; an expression that Alloy cannot compile can still stop log export while GPUStack serves requests.

### Look Up a Request

1. Send a request to a running chat model and keep the response headers. Replace `<gpustack-host>`, `<api-key>`, and `<model-name>` with your deployment values. See [API Key Management](api-key-management.md) for inference permissions.

   ```bash
   curl --silent --show-error --no-buffer \
     --dump-header response-headers.txt \
     'http://<gpustack-host>/v1/chat/completions' \
     --header 'Authorization: Bearer <api-key>' \
     --header 'Content-Type: application/json' \
     --data '{"model":"<model-name>","messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":8,"stream":true}'

   grep -i '^X-GPUStack-Request-Id:' response-headers.txt
   ```

2. In your log backend, set the time range around the request and filter on the `request_id` log attribute. Use the OTLP resource attribute `service.name` to select a source such as `higress`, `gpustack.server`, or `gpustack.engine`. Where present, `worker_id`, `model_instance_id`, and `role` can narrow the results.
3. If a log record carries an OTLP trace ID, use that ID to retrieve the trace from your trace backend. With tracing enabled, you can also search for the platform request ID using the `gpustack.request_id` span attribute, including when log export is off.

### Example with Loki and Grafana

1. For a Loki deployment with [OTLP ingestion and structured metadata enabled](https://grafana.com/docs/loki/latest/send-data/otel/), set `GPUSTACK_LOG_OTLP_ENDPOINT` or `logging.endpoint` to its full ingest URL, such as `http://<loki-host>:3100/otlp/v1/logs`. For traces, configure `GPUSTACK_TRACE_OTLP_ENDPOINT` or `tracing.endpoint` with a Tempo OTLP/gRPC address reachable by the span producers. Configure Grafana data sources with the Loki and Tempo HTTP query URLs.
2. In Grafana `Explore`, select Loki, set the request's time range, and replace `<request-id>` with the `X-GPUStack-Request-Id` response header value. With Loki's default OTLP mapping, `service.name` becomes the `service_name` stream label, and `request_id` is structured metadata.

   ```logql
   {service_name=~"higress|gpustack[.](server|worker|engine)"} | request_id="<request-id>"
   ```

   To narrow the results, append `| worker_id="<worker-id>"` or `| model_instance_id="<instance-id>"` for records that carry those fields.
3. If a result carries `trace_id`, copy it into the Tempo data source's `TraceQL` query field. To open the trace directly from a log result, configure a Loki [derived field](https://grafana.com/docs/grafana/latest/datasources/loki/configure/#derived-fields) of type `Label` matching `^trace_id$`, with an internal link to the Tempo data source and `${__value.raw}` as the query.

Manage retention and access in the external platform. If tenant users can query the data, enforce tenant isolation there.

!!! tip "Find PD engine logs"

    For SGLang Mooncake, use `request_id` to find both engine logs and `pd_attempt_id` to distinguish dispatch attempts. For vLLM NIXL, find the entry log by `request_id`, then search for its `pd_coordinator_id` across both engine logs. If the entry log lacks that field, narrow the Prefill logs by request time and instance, and copy `pd_coordinator_id` from a confirmed match.

### System Health and Exported Log Queries

Platform administrators can inspect control-plane health and query exported Loki logs directly through GPUStack's REST API, the built-in [Assistant](assistant.md), or the [MCP Server](../integrations/mcp-server.md):

- **Control-plane health** (`GET /v2/system/health`, `inspect_system_health` tool): Returns database probe latency, Event Bus subscriber queue saturation, unhealthy workers and model instances, and whether log export, log querying, tracing, and trace querying are configured. Works without a log query backend.
- **Exported system logs** (`GET /v2/system/logs`, `query_system_logs` tool): Queries exported logs from Loki with bounded structured filters (`service`: `all`, `gpustack.server`, `gpustack.worker`, `higress`, or `gpustack.engine`; minimum `severity` (`ERROR`, `WARNING` or `INFO`); `request_id`; `trace_id`; `worker_id`; `model_id`; `model_instance_id`; `keyword`; time window up to 24 hours, default `15m`; `limit` up to 100). Credentials found in returned diagnostic text are redacted.

To search existing logs with `/v2/system/logs` or `query_system_logs`, configure **Settings > Observability > Loki query** separately from log export. Enter the Loki base URL. The optional `Authorization` header requires HTTPS and is independent of the export credential. When changing the URL, replace or clear the query credential. A test runs without saving and can succeed with no matches. Settings accepts private network destinations but blocks loopback and metadata addresses.

You can also configure queries at deployment. Setting any of these options makes the entire Loki query group read-only in Settings.

- `--log-query-url` / `GPUSTACK_LOG_QUERY_URL`: Loki HTTP(S) base URL (for example `https://loki.example.com:3100`).
- `GPUSTACK_LOG_QUERY_AUTHORIZATION`: Optional `Authorization` header value for authenticated HTTPS Loki endpoints.
- `--log-query-ca-file` / `GPUSTACK_LOG_QUERY_CA_FILE`: Optional custom CA bundle path for HTTPS Loki endpoints.

Both `GPUSTACK_LOG_QUERY_AUTHORIZATION` and `--log-query-ca-file` / `GPUSTACK_LOG_QUERY_CA_FILE` require an `https://` `GPUSTACK_LOG_QUERY_URL`.

CLI flags override environment variables, which override YAML. If an override changes the Loki scheme, host, or port, set or explicitly clear any inherited authorization header and CA file in the same configuration source. Otherwise the server refuses to start. For authenticated switches, set the URL and credentials together in the environment.

## Migration from Older Compose Setups

If you previously used Docker Compose to run Prometheus/Grafana alongside GPUStack:

- **Keep external observability (recommended for continuity)**:  
  Leave your existing Prometheus/Grafana containers running. Update Prometheus scrape targets to the new GPUStack metrics endpoint, set `GPUSTACK_GRAFANA_URL` to your browser-reachable Grafana URL, and set `GPUSTACK_PROMETHEUS_URL` to the Prometheus base URL reachable from the GPUStack Server.

- **Switch to built-in observability**:  
  Stop the old Prometheus/Grafana containers, then use the latest `docker-compose.server.yaml` (GPUStack only). Built-in Grafana/Prometheus will take over. Historical metrics from the old Prometheus will not be migrated unless you keep the old stack read-only.

## Customizing Metrics Mapping

GPUStack supports dynamic customization of metrics mapping through its configuration API. This allows you to update how runtime engine metrics are mapped to GPUStack metrics without restarting the service. The configuration is managed centrally on the server and can be accessed or modified via HTTP API.

### API Endpoints

- **Get Current Metrics Config**

  - GET `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config`
  - Returns the current metrics mapping configuration in JSON format.

- **Update Metrics Config**

  - POST `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config`
  - Accepts a JSON payload to update the metrics mapping configuration. Changes take effect immediately for all workers.

- **Get Default Metrics Config**
  - GET `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/default-config`
  - Returns the default metrics mapping configuration in JSON format, useful for reference or resetting.

### Example Usage

**Get current config:**

```bash
curl http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config
```

**Update config:**

```bash
curl -X POST http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config \
     -H "Content-Type: application/json" \
     -d @custom_metrics_config.json
```

_(where `custom_metrics_config.json` is your new config file)_

**Get default config:**

```bash
curl http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/default-config
```

> **Note**: The configuration should be provided in valid JSON format.

## Metrics Exposed by GPUStack

The following metrics are exposed by GPUStack and can be scraped by Prometheus. Each metric includes hierarchical labels for cluster, worker, model, and instance identification.

### LLM Serving Runtime Metrics

| Metric Name                            | Type      | Description                                                                 |
| -------------------------------------- | --------- | --------------------------------------------------------------------------- |
| gpustack:num_requests_running          | Gauge     | Number of requests currently being processed.                               |
| gpustack:num_requests_waiting          | Gauge     | Number of requests waiting in the queue.                                    |
| gpustack:num_requests_swapped          | Gauge     | Number of requests swapped out to CPU.                                      |
| gpustack:prefix_cache_hit_rate         | Gauge     | Prefix cache hit rate.                                                      |
| gpustack:kv_cache_usage_ratio          | Gauge     | KV-cache usage ratio. 1.0 means fully used.                                 |
| gpustack:prefix_cache_queries          | Counter   | Number of prefix cache queries (total tokens).                              |
| gpustack:prefix_cache_hits             | Counter   | Number of prefix cache hits (total tokens).                                 |
| gpustack:prompt_tokens                 | Counter   | Total number of prefill tokens processed.                                   |
| gpustack:generation_tokens             | Counter   | Total number of generated tokens.                                           |
| gpustack:request_prompt_tokens         | Histogram | Number of prefill tokens processed per request.                             |
| gpustack:request_generation_tokens     | Histogram | Number of generation tokens processed per request.                          |
| gpustack:time_to_first_token_seconds   | Histogram | Time to generate first token.                                               |
| gpustack:inter_token_latency_seconds   | Histogram | Time to generate the next token after the previous token has been produced. |
| gpustack:time_per_output_token_seconds | Histogram | Time per generated token.                                                   |
| gpustack:e2e_request_latency_seconds   | Histogram | End-to-end request latency.                                                 |
| gpustack:request_success               | Counter   | Total number of successful requests.                                        |
| gpustack:request_preemptions           | Counter   | Total number of preemptions from the engine.                                |

These metrics are mapped from various runtime engines (vLLM, SGLang, MindIE) as defined in metrics_config.yaml.

### Worker Metrics

| Metric Name                                      | Type  | Description                                      |
| ------------------------------------------------ | ----- | ------------------------------------------------ |
| gpustack:worker_status                           | Gauge | Worker status (with state label).                |
| gpustack:worker_node_os                          | Info  | Operating system information of the worker node. |
| gpustack:worker_node_kernel                      | Info  | Kernel information of the worker node.           |
| gpustack:worker_node_uptime_seconds              | Gauge | Uptime in seconds of the worker node.            |
| gpustack:worker_node_cpu_cores                   | Gauge | Total CPU cores of the worker node.              |
| gpustack:worker_node_cpu_utilization_rate        | Gauge | CPU utilization rate of the worker node.         |
| gpustack:worker_node_memory_total_bytes          | Gauge | Total memory in bytes of the worker node.        |
| gpustack:worker_node_memory_used_bytes           | Gauge | Memory used in bytes of the worker node.         |
| gpustack:worker_node_memory_utilization_rate     | Gauge | Memory utilization rate of the worker node.      |
| gpustack:worker_node_gpu                         | Info  | GPU information of the worker node.              |
| gpustack:worker_node_gpu_cores                   | Gauge | Total GPU cores of the worker node.              |
| gpustack:worker_node_gpu_utilization_rate        | Gauge | GPU utilization rate of the worker node.         |
| gpustack:worker_node_gpu_temperature_celsius     | Gauge | GPU temperature in Celsius.                      |
| gpustack:worker_node_gpu_power_limit_watts       | Gauge | GPU power management limit in watts.             |
| gpustack:worker_node_gpu_power_used_watts        | Gauge | GPU power usage in watts.                        |
| gpustack:worker_node_gram_total_bytes            | Gauge | Total GPU RAM in bytes.                          |
| gpustack:worker_node_gram_allocated_bytes        | Gauge | Allocated GPU RAM in bytes.                      |
| gpustack:worker_node_gram_used_bytes             | Gauge | Used GPU RAM in bytes.                           |
| gpustack:worker_node_gram_utilization_rate       | Gauge | GPU RAM utilization rate.                        |
| gpustack:worker_node_filesystem_total_bytes      | Gauge | Total filesystem size in bytes.                  |
| gpustack:worker_node_filesystem_used_bytes       | Gauge | Used filesystem size in bytes.                   |
| gpustack:worker_node_filesystem_utilization_rate | Gauge | Filesystem utilization rate.                     |

### Server Metrics

| Metric Name                                 | Type  | Description                                                   |
| ------------------------------------------- | ----- | ------------------------------------------------------------- |
| gpustack:cluster                            | Info  | Cluster information (ID, name, provider).                     |
| gpustack:cluster_status                     | Gauge | Cluster status (with state label).                            |
| gpustack:model                              | Info  | Model information (ID, name, runtime, source, category).      |
| gpustack:model_desired_instances            | Gauge | Target instance count across all roles, zero when stopped.    |
| gpustack:model_running_instances            | Gauge | Running instances, including routers and draining instances.  |
| gpustack:model_unready_instances            | Gauge | Sum of positive shortfalls in ready instances per role.       |
| gpustack:model_instance_status              | Gauge | Status of each model instance (with state label).             |
| gpustack:model_instance_restart_count       | Gauge | Model instance restart count.                                 |
| gpustack:model_instance_latest_restart_time | Gauge | Model instance latest restart time as Unix timestamp seconds. |
| gpustack:server_gc_full_duration_seconds    | Histogram | Duration of full (generation 2) garbage collections in seconds. |

On large clusters, frequent full collections can delay API requests. With server metrics enabled, use `100 * rate(gpustack:server_gc_full_duration_seconds_sum[15m])` to estimate the percentage of time each server spends in full collections. Compare it with request latency and process RSS.

By default, the server keeps Python's GC thresholds. To test less frequent full collections, set [`GPUSTACK_SERVER_GC_THRESHOLD2=500`](../environment-variables.md#server-garbage-collection) on the server and restart it. The `2` in `threshold2` refers to Python's oldest generation. Python checks how many generation 1 collections have run since the last full collection, along with other [GC conditions](https://docs.python.org/3.11/library/gc.html#gc.set_threshold). Workers keep their own thresholds. A higher value can retain unreachable objects longer and increase memory use. It does not limit the duration of a single collection. Remove the variable and restart the server to revert.

### Event Bus Metrics

| Metric Name                         | Type    | Description                                                                                                      |
| ----------------------------------- | ------- | ---------------------------------------------------------------------------------------------------------------- |
| gpustack:bus_subscribers            | Gauge   | Active bus subscribers per `topic` + `source` (several may share `source=streaming`, one per open watch stream). |
| gpustack:bus_queue_depth            | Gauge   | Max queue depth across subscribers sharing `topic`+`source`.                                                     |
| gpustack:bus_queue_capacity         | Gauge   | Per-subscriber queue maxsize (see env knob below).                                                               |
| gpustack:bus_queue_full             | Gauge   | 1 if any subscriber sharing `topic`+`source` has a full queue.                                                   |
| gpustack:bus_queue_saturation_ratio | Gauge   | Max `qsize / maxsize` in `[0, 1]`. Sustained > 0.8 ⇒ slow consumer.                                              |
| gpustack:bus_subscriber_latest_keys | Gauge   | Max ids pending coalesced UPDATED delivery (size of `latest_by_key`).                                            |
| gpustack:bus_events_total           | Counter | Cumulative event counts summed across subscribers sharing `topic`+`source`. Extra labels: `kind`, `event_type`.  |

> **Note**: All metrics are labeled with relevant identifiers (cluster, worker, model, instance, user) for fine-grained monitoring and filtering.

## High-Speed Network (InfiniBand / RoCE) Link Health

Linux GPUStack Workers collect per-adapter, per-port InfiniBand and RoCE link health telemetry through the built-in Worker `MetricExporter` on port `10151`. Both the built-in Prometheus stack and external Prometheus scrapers (including Workers in `tunnel` proxy mode) collect these metrics automatically without an external `node_exporter`.

### RDMA Link Health Metrics

#### Port Metadata and Operational State

| Metric Name | Type | Description |
| --- | --- | --- |
| `gpustack:worker_rdma_port_info` | Gauge (`1.0`) | Metadata series per physical RDMA port. Carries immutable labels (`worker_id`, `worker_uuid`, `owner_principal_id`, `adapter`, `port`, `link_layer`) and mutable metadata labels (`netdev`, `pci_bdf`, `rate_gbps`, `worker_name`). |
| `gpustack:worker_rdma_port_state` | Gauge | Operational state code of each physical RDMA port: `0=UNKNOWN`, `1=DOWN`, `2=INIT`, `3=ARMED`, `4=ACTIVE`, `5=ACTIVE_DEFER`. Keyed strictly by immutable labels (`worker_id`, `worker_uuid`, `owner_principal_id`, `adapter`, `port`, `link_layer`). |

Cumulative RDMA counters and `gpustack:worker_rdma_port_state` carry only the six immutable port identity labels (`worker_id`, `worker_uuid`, `owner_principal_id`, `adapter`, `port`, `link_layer`). Mutable fields (`netdev`, `pci_bdf`, `rate_gbps`, `worker_name`) live exclusively on `gpustack:worker_rdma_port_info`. Keeping mutable attributes off counter series ensures that network interface renames, link-rate renegotiations, or worker renames never split cumulative `_total` time series.

#### Cumulative Link-Health and Throughput Counters

Every counter below is keyed strictly by `(worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)`:

| Metric Name | Type | Unit | Description |
| --- | --- | --- | --- |
| `gpustack:worker_rdma_link_down_total` | Counter | `events` | Cumulative RDMA port link-down transition count. |
| `gpustack:worker_rdma_pcs_symbol_errors_total` | Counter | `errors` | Cumulative RDMA port PCS symbol errors. |
| `gpustack:worker_rdma_fec_corrected_bits_total` | Counter | `bits` | Cumulative RDMA port FEC corrected bits. |
| `gpustack:worker_rdma_fec_corrected_blocks_total` | Counter | `blocks` | Cumulative RDMA port FEC corrected blocks. |
| `gpustack:worker_rdma_fec_uncorrectable_blocks_total` | Counter | `blocks` | Cumulative RDMA port FEC uncorrectable blocks. |
| `gpustack:worker_rdma_port_rcv_errors_total` | Counter | `errors` | Cumulative RDMA port receive errors. |
| `gpustack:worker_rdma_port_xmit_discards_total` | Counter | `packets` | Cumulative RDMA port transmit discards. |
| `gpustack:worker_rdma_excessive_buffer_overrun_errors_total` | Counter | `errors` | Cumulative RDMA port excessive buffer overrun errors. |
| `gpustack:worker_rdma_np_cnp_sent_total` | Counter | `packets` | Cumulative RoCE notification point CNPs sent. |
| `gpustack:worker_rdma_rp_cnp_handled_total` | Counter | `packets` | Cumulative RoCE reaction point CNPs handled. |
| `gpustack:worker_rdma_out_of_buffer_total` | Counter | `packets` | Cumulative RDMA port out-of-buffer events. |
| `gpustack:worker_rdma_rx_bytes_total` | Counter | `bytes` (`bytes_per_second` in rate queries) | Cumulative RDMA port received bytes. |
| `gpustack:worker_rdma_tx_bytes_total` | Counter | `bytes` (`bytes_per_second` in rate queries) | Cumulative RDMA port transmitted bytes. |

Counter collection follows these rules:

- **64-bit counter priority:** GPUStack prioritizes 64-bit vendor `hw_counters/`, extended counters (`counters_ext/`), netdev counters, and Linux Generic Netlink `ethtool` statistics over narrow InfiniBand PMA `counters/` (such as 8-bit `link_downed` or 16-bit `symbol_error`, which saturate at `255` or `65535`).
- **Distinct FEC series:** `gpustack:worker_rdma_fec_corrected_bits_total`, `gpustack:worker_rdma_fec_corrected_blocks_total`, and `gpustack:worker_rdma_fec_uncorrectable_blocks_total` remain separate metrics. GPUStack never adds corrected bits into corrected blocks.
- **Byte conversion:** InfiniBand and RoCE `port_rcv_data` and `port_xmit_data` counters report 4-byte words and are multiplied by 4 to export bytes; Ethernet `netdev` fallback counters (`statistics/rx_bytes`, `statistics/tx_bytes`) are exported directly in bytes.
- **`Unavailable` vs `0` semantics:** When a driver, NIC, or kernel does not expose a counter, or returns a `UINT64_MAX` sentinel, GPUStack omits that metric sample from `/metrics` instead of emitting `0` and marks the counter `Unavailable` in the UI.

### Collection Requirements, Container Notes, and Scope Boundaries

- **Automatic Worker exposure:** The Worker `MetricExporter` (`:10151`) exposes all RDMA port metrics directly for both built-in Prometheus and external Prometheus (including Workers scraped via the `tunnel` forward proxy). Do not deploy `node_exporter` or add host-to-worker relabeling rules.
- **Physical PCIe adapters only:** GPUStack inspects `/sys/class/infiniband` and retains all physical host PCIe InfiniBand and RoCE ports in every operational state (`DOWN`, `INIT`, `ARMED`, `ACTIVE`, `ACTIVE_DEFER`, `UNKNOWN`) so failed or flapping ports stay visible. SR-IOV virtual functions (`device/physfn`) and virtual software RDMA devices (`rxe`, `siw` lacking a PCI `device` symlink) are excluded.
- **Containerized Workers:** Linux Workers running with host networking (`--network=host` in Docker or `hostNetwork: true` in Kubernetes) read sysfs counters and query Linux `>= 5.13` Generic Netlink `ethtool` (`ETHTOOL_MSG_FEC_GET`, `ETHTOOL_MSG_STATS_GET`) directly in-process after verifying matching `ifindex` identity in the active network namespace. Neither the `ethtool` CLI binary nor `CAP_NET_ADMIN` is required. When a Worker runs inside an isolated network namespace or on an older kernel where Generic Netlink stats are inaccessible, GPUStack omits unsupported counters and displays `Unavailable` in the UI rather than `0`.

!!! note "Scope boundaries"

    Ascend NPU-onboard firmware RoCE ports (managed outside Linux `/sys/class/infiniband`) and Windows or macOS hosts are out of scope for Linux host HCA link-health collection.

### Prometheus Alerting Rules

Add the following copy-ready `groups:` rule file to your Prometheus configuration to alert on repeated RDMA link drops and newly observed uncorrectable FEC blocks.

Both expressions join against `gpustack:worker_rdma_port_info` on all six immutable port identity labels (`worker_id`, `worker_uuid`, `owner_principal_id`, `adapter`, `port`, `link_layer`) using `group_left(worker_name, netdev)`. Joining on the full 6-label port key ensures strictly 1-to-1 matching per physical port and prevents Prometheus many-to-many join errors on multi-port or multi-adapter Workers.

```yaml
groups:
  - name: gpustack-rdma-link-health
    rules:
      - alert: GPUStackWorkerRDMALinkFlapping
        expr: |
          (increase(gpustack:worker_rdma_link_down_total[15m]) >= 2)
            * on (worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)
            group_left(worker_name, netdev)
            gpustack:worker_rdma_port_info
        for: 0m
        labels:
          severity: warning
        annotations:
          summary: "Repeated RDMA link drops on worker {{ $labels.worker_name }} ({{ $labels.adapter }} port {{ $labels.port }})"
          description: >-
            Worker {{ $labels.worker_name }} (worker_id={{ $labels.worker_id }})
            recorded {{ $value }} link-down transitions in the last 15 minutes on
            {{ $labels.link_layer }} adapter {{ $labels.adapter }} port {{ $labels.port }}
            (netdev={{ $labels.netdev }}).

      - alert: GPUStackWorkerRDMAUncorrectableFEC
        expr: |
          (increase(gpustack:worker_rdma_fec_uncorrectable_blocks_total[5m]) > 0)
            * on (worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)
            group_left(worker_name, netdev)
            gpustack:worker_rdma_port_info
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "Uncorrectable FEC blocks on worker {{ $labels.worker_name }} ({{ $labels.adapter }} port {{ $labels.port }})"
          description: >-
            Worker {{ $labels.worker_name }} (worker_id={{ $labels.worker_id }})
            observed {{ $value }} uncorrectable FEC blocks in the last 5 minutes on
            {{ $labels.link_layer }} adapter {{ $labels.adapter }} port {{ $labels.port }}
            (netdev={{ $labels.netdev }}).
```
