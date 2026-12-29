# MCP Server

GPUStack exposes a built-in, stateless, **read-only** [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server at `/mcp` over Streamable HTTP. External AI agents and IDE clients can connect to `/mcp` to inspect cluster resources, plan standalone or Prefill/Decode (PD) deployments, preview configuration diffs, analyze logs, metrics, and request traces, and search GPUStack's bundled documentation — independently of the built-in [Assistant](../user-guide/assistant.md).

## Overview

- **Endpoint**: `<gpustack-server-url>/mcp`
- **Transport**: Streamable HTTP (`stateless=True`, JSON responses)
- **Safety guarantee**: Every MCP tool is annotated with `readOnlyHint: true`, `destructiveHint: false`, and `openWorldHint: false`. MCP tools never create, modify, restart, scale, or delete resources. To perform approved writes from an external agent, pair `/mcp` with GPUStack's REST API and the bundled [Agent Skills](agent-skills.md).
- **Dynamic permission filtering**: `tools/list` only exposes tools authorized for the caller's role and active organization.

GPUStack's aggregate MCP hub for registered MCP servers is a separate endpoint at `/mcp-hub`; this page documents the built-in read-only server at `/mcp`.

## Authentication and Tenant Scope

Every request to `/mcp` is authenticated before entering the MCP transport:

- **Supported credentials**:
  - `Authorization: Bearer <api-key>` (recommended)
  - `X-API-Key: <api-key>`
  - HTTP Basic authentication or a valid Web UI session cookie
- **Required API key scope**: `management` or `*`. An `inference`-only key is rejected. Ordinary worker and system accounts cannot access `/mcp`. The platform server token is an exception under legacy HTTP Basic authentication. Use a scoped API key for external agents. See [API Key Management](../user-guide/api-key-management.md).
- **Organization selection**:
  - Organization-scoped API keys automatically run inside their bound organization.
  - Platform Administrator keys created without a fixed organization can target a specific organization by passing the `X-Organization-Id: <org-id>` request header.

## Transport Security (Host and Origin)

GPUStack validates the `Host` and `Origin` headers on `/mcp` requests to protect against DNS rebinding and cross-origin abuse:

- **Host validation**: When `--trusted-hosts` is unset (default `*`), native MCP clients can connect using any host. When `--trusted-hosts` (or `--server-external-url`) is configured, the request's `Host` header must match one of the configured trusted hosts.
- **Browser `Origin` validation**: Non-browser native clients do not send an `Origin` header and work out of the box. Browser-based MCP clients send an `Origin` header that must match one of:
  - Hosts derived from `--trusted-hosts` (HTTP or HTTPS)
  - Loopback HTTP origins (`http://localhost`, `http://127.0.0.1`, `http://[::1]`, any port) when `--trusted-hosts` is `*`
  - The origin of `--server-external-url`
  - Non-wildcard entries in `--allow-origins` when `--enable-cors` is enabled

See [CLI Reference: Start](../cli-reference/start.md#server-options) for details on these flags.

## Client Configuration

Replace `https://gpustack.example.com` with your GPUStack server URL and `gpustack_...` with a `management` (or `*`) API key.

### Claude Code

Register GPUStack as a Streamable HTTP MCP server using the Claude Code CLI:

```bash
claude mcp add --transport http gpustack https://gpustack.example.com/mcp \
  --header "Authorization: Bearer gpustack_your_management_api_key"
```

If you are using a Platform Administrator key without a fixed organization and want to scope the session to a specific organization, add `--header "X-Organization-Id: <org-id>"`.

### Codex

Register GPUStack as a Streamable HTTP MCP server using the Codex CLI (pass the environment variable **name** holding your API key):

```bash
export GPUSTACK_API_KEY="gpustack_your_management_api_key"
codex mcp add gpustack \
  --url https://gpustack.example.com/mcp \
  --bearer-token-env-var GPUSTACK_API_KEY
```

Alternatively, add the server directly to `~/.codex/config.toml` (or `.codex/config.toml` in a project):

```toml
[mcp_servers.gpustack]
url = "https://gpustack.example.com/mcp"
bearer_token_env_var = "GPUSTACK_API_KEY"
```

To scope a Platform Administrator key without a fixed organization to a specific organization, add `http_headers = { "X-Organization-Id" = "<org-id>" }` under `[mcp_servers.gpustack]`.

### Antigravity

Add GPUStack to `~/.gemini/config/mcp_config.json` (or `.agents/mcp_config.json` for a workspace, or open the raw config via **MCP Servers** > **Manage MCP Servers** > **View raw config** / `/mcp` in CLI):

```json
{
  "mcpServers": {
    "gpustack": {
      "serverUrl": "https://gpustack.example.com/mcp",
      "headers": {
        "Authorization": "Bearer gpustack_your_management_api_key"
      }
    }
  }
}
```

If you are using a Platform Administrator key without a fixed organization and want to scope the session to a specific organization, add `"X-Organization-Id": "<org-id>"` to `headers`.

### Generic Streamable HTTP MCP Clients (Cursor, VS Code, etc.)

```json
{
  "mcpServers": {
    "gpustack": {
      "type": "http",
      "url": "https://gpustack.example.com/mcp",
      "headers": {
        "Authorization": "Bearer gpustack_your_management_api_key"
      }
    }
  }
}
```

### Verify Connectivity with `curl`

You can test authentication and list authorized tools directly over Streamable HTTP:

```bash
curl -sS https://gpustack.example.com/mcp \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

## Available Tools

`/mcp` exposes **30** read-only tools drawn from GPUStack's assistant toolset. Interactive Web UI–only tools (`ask_user_questions`, `propose_deployment`, `propose_benchmark`, and `enable_capabilities`) are excluded from `/mcp`.

### Documentation and Configuration

| Tool | Required Role | Description |
| --- | --- | --- |
| `search_docs` | Any authenticated | Search GPUStack's bundled offline documentation (`/help/`). |
| `read_doc` | Any authenticated | Read a section from the offline documentation by location or `/help/` URL (up to 6,144 bytes per call). |
| `lookup_runtime_config` | Any authenticated | Look up static runtime config fields, environment variables, and CLI flag definitions from the installed package (redacts secret defaults; does not expose live server secrets). |
| `get_deployment_guide` | Any authenticated | Read a built-in deployment playbook by topic (`standard_deploy`, `pd_disaggregation`, `compatibility_rules`, `backend_parameters`). |

### Cluster, Resource, and Catalog Discovery

| Tool | Required Role | Description |
| --- | --- | --- |
| `get_resources` | Any authenticated | List visible clusters, workers, and GPUs with memory and allocation details. |
| `inspect_cluster_context` | Any authenticated | Combine deployable clusters, GPUs, backend versions, and optional model or PD context in one call. Members can search the catalog and specify a visible cluster, but receive no deployable clusters or model files. Use `get_resources` for visible resources. |
| `get_deployments` | Org Owner / Platform Admin | Read deployed models and instance states. |
| `get_model_config` | Org Owner / Platform Admin | Read editable configuration of a model deployment. |
| `search_catalog` | Any authenticated | Search or browse the Model Catalog by model name, task/capability keyword, or category. |
| `get_catalog_specs` | Any authenticated | Read deployable specs of a Model Catalog entry by ID. |
| `get_inference_backends` | Any authenticated | List available inference backends and versions. |
| `resolve_pd_modes` | Any authenticated | Resolve supported Prefill/Decode disaggregation modes and routers for a cluster and backend. |
| `get_cluster_topology` | Any authenticated | Read active cluster topology layers and gather domains. |
| `get_cache_services` | Org Owner / Platform Admin | List shared KV cache services. |
| `get_model_files` | Org Owner / Platform Admin | List cached model files and their locations. |

### Deployment, Change, and Benchmark Planning

All planning tools run in stateless read-only mode over `/mcp`: they evaluate placement, compute diffs, and validate parameters without executing writes.

| Tool | Required Role | Description |
| --- | --- | --- |
| `plan_deployment` | Org Owner / Platform Admin | Plan and evaluate a standalone or PD deployment, returning candidate specs and static placement previews. |
| `evaluate_deployment` | Org Owner / Platform Admin | Run static compatibility and resource evaluation for a deployment spec on a target cluster. |
| `propose_model_change` | Org Owner / Platform Admin | Preview a model update (`config`), scale (`replicas`), restart, delete, or revision rollback (`revision`) with parameter diffs and placement previews without applying the change. |
| `get_benchmarks` | Org Owner / Platform Admin | List benchmarks, inspect a run, or compare a run against a baseline. |
| `plan_benchmark` | Org Owner / Platform Admin | Validate a benchmark plan for a ready LLM or return preference questions when workload parameters are omitted. |

### Diagnostics, Metrics, and Request Tracing

| Tool | Required Role | Description |
| --- | --- | --- |
| `inspect_model_diagnostics` | Org Owner / Platform Admin | Aggregate model state, instance summaries, placement, bounded logs, detected failure patterns, and available metrics. |
| `inspect_model_instance` | Org Owner / Platform Admin | Inspect a single model instance, its placement, parent model, and recent logs. |
| `get_model_instance_logs` | Org Owner / Platform Admin | Read a bounded log excerpt for a model instance, optionally filtered by keyword or restart attempt. |
| `get_resource_metrics` | Any authenticated | Summarize historical hardware metrics for a worker or GPU device. |
| `get_model_metrics` | Org Owner / Platform Admin | Summarize historical inference runtime metrics (TTFT, TPOT, latency percentiles, queue depth, KV cache, preemptions, prefix cache) for a model. |
| `lookup_request_traces` | Org Owner / Platform Admin | Find up to 10 platform request samples by exact request ID, time range (default `24h`), entry `instance_id`, `http_status` or `min_duration_ms`. Inspect details for the final outcome. |
| `inspect_request_trace` | Org Owner / Platform Admin | Inspect a single request trace by `trace_id`, `request_id`, or Request Tracing URL to break down gateway, proxy, PD router, queue, prefill, and decode latency. |

For all three instance log tools, `log_round` accepts `auto` (default), `current`, or `previous`.

### Platform Administration

| Tool | Required Role | Description |
| --- | --- | --- |
| `inspect_system_health` | Platform Admin | Inspect control-plane health: database probe latency, Event Bus queue saturation, unhealthy workers and model instances, and logging/tracing capabilities. |
| `query_system_logs` | Platform Admin | Query exported platform logs (`gpustack.server`, `gpustack.worker`, `higress`, `gpustack.engine`) with structured filters when `GPUSTACK_LOG_QUERY_URL` is configured. See [Observability](../user-guide/observability.md#system-health-and-exported-log-queries). |
| `inspect_gpustack_source` | Platform Admin | Inspect bounded snippets from allowlisted GPUStack package source by location, error text, or keyword to localize tracebacks. No arbitrary host-file access is permitted. |

## Related Documentation

- Use the [Agent Skills bootstrap prompt](agent-skills.md#one-prompt-bootstrap) to discover `/mcp` through `/llms.txt` and read or install the bundled skill.
- [Assistant](../user-guide/assistant.md) — Use the built-in Web UI Assistant with interactive confirmation cards.
- [Observability](../user-guide/observability.md) — Configure Prometheus, Tempo, and Loki (`GPUSTACK_LOG_QUERY_URL`) to power diagnostic tools.
