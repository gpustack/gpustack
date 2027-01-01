# GPUStack model management API reference

All paths are relative to the GPUStack server URL. Authenticate REST requests with
`Authorization: Bearer <api key>` or `X-API-Key: <api key>`. Use the
[approval workflow](../SKILL.md#get-approval-before-executing) before sending write requests.

- `/v2` calls need a key with `management` (or `*`) scope; `/v1` calls need `inference` (or `*`).
- Management APIs for models (including metrics and request traces), model instances and logs,
  model files, cache services, model routes, route targets, model evaluations, model revisions
  and benchmarks require an organization owner or Platform Admin. The same restriction applies
  to their MCP tools. Members can use `inspect_cluster_context` to search the catalog without
  reading model files and `get_resources` to list visible clusters, workers and GPUs.
- An admin key created with no organization sees all organizations; `X-Organization-Id: ORG_ID` scopes a
  request to one.

Tag external-agent requests with `-H "X-GPUStack-Source: external-agent"` and optionally
`-H "X-GPUStack-Correlation-Id: <uuid>"`. GPUStack's `ManagementAudit` records these hints on
instrumented mutations, including model create/update/restart/delete, model rollback and route writes.
The server derives the actor and tenant from authorization and resource ownership. Clients can set
either header, so neither proves who sent a request or whether the user approved it.

Standard paginated lists accept `page` and `perPage` (default 100), and return
`{"items": [...], "pagination": {"page", "perPage", "total", "totalPage"}}`.

## Diagnostic and source tools

These read-only tools are available in both the built-in Assistant and stateless `/mcp`.
They do not apply configuration changes or bypass the caller's resource permissions.

| Tool | Arguments | Result and access |
|---|---|---|
| `inspect_model_diagnostics` | At least one of `model_id`, `instance_id` (positive integers); `include_logs=true`, `include_metrics=true`, `log_round="auto"`. | Organization owner or Platform Admin only. Model state, instance counts and bounded instance summaries, focus placement, available logs, detected failure patterns and optional metrics. If both IDs are supplied, the instance must belong to the model. |
| `lookup_runtime_config` | `query` (1–200 characters); `kind="all"` (`all`, `config`, `env`, `cli`); `limit=8` (1–20). | Static config, CLI and environment definitions from the installed package. Defaults and constraints are metadata, not verified effective runtime values. Secret defaults are redacted. |
| `inspect_gpustack_source` | `mode="error_text"` (`location`, `error_text`, `keyword`) and the matching argument; `limit=3` (1–5). | Platform Admin only. Bounded snippets from allowlisted GPUStack source. Locations can be package-relative paths or dotted modules with a line or symbol. No arbitrary host-file access. The Assistant allows two source inspections per chat turn. |

`inspect_model_diagnostics`, `inspect_model_instance` and `get_model_instance_logs` accept
`log_round="auto"` (default) to read current logs and check for a previous serving attempt.
Set `log_round="current"` or `log_round="previous"` to read only that attempt.

Example MCP arguments:

```json
{"model_id": 5, "include_logs": true, "include_metrics": true}
```

```json
{"query": "GPUSTACK_LOG_QUERY_URL", "kind": "config", "limit": 3}
```

```json
{"mode": "location", "location": "gpustack.config.config:Config", "limit": 1}
```

Tools report unavailable evidence when an optional source cannot be read. Interpret log patterns as
diagnostic clues, not proof of a root cause. Use live logs, metrics and resource state to verify a source
hypothesis. `enable_capabilities` is an internal Web UI Assistant tool and is not exposed by `/mcp`.

## Clusters and workers

| Method | Path | Notes |
|---|---|---|
| GET | `/v2/clusters` | Filters: `name`, `search`, `mine=true` (manageable clusters), `gpu_instance_enabled=false` (model deployment clusters). Fields: `id`, `name`, `state`, `workers`, `ready_workers`, `gpus`, `models`. |
| GET | `/v2/clusters/{id}` | |
| POST | `/v2/clusters` | Required: `name`. `provider` defaults to `Docker`. |
| GET | `/v2/clusters/{id}/registration-token` | Token for registering a worker. |
| GET | `/v2/workers` | Filters: `cluster_id`, `name`, `search`, `label=key=value` (repeatable; the same key ORs, different keys AND). `state`: `ready`, `not_ready`, `unreachable`, `pending`, `provisioning`, `initializing`, `deleting`, `error`, `maintenance`; `state_message` explains a non-ready state. |
| GET | `/v2/workers/{id}` | |

## Models

| Method | Path | Notes |
|---|---|---|
| GET | `/v2/models` | Filters: `state`, `search`, `categories`, `cluster_id`, `backend`. |
| GET | `/v2/models/{id}` | |
| POST | `/v2/models` | Create. See fields below. `409` if the name is taken. |
| PUT | `/v2/models/{id}` | Send `name`, `source`, the corresponding `huggingface_repo_id`, `model_scope_model_id` or `local_path`, and only the approved changes. See [sparse updates](gotchas.md#send-a-sparse-model-put) and [scaling schedules](gotchas.md#a-scaling-schedule-owns-replicas). |
| DELETE | `/v2/models/{id}` | Removes instances and route targets, and the auto-created route unless other targets use it. Returns `200` with a `null` body or `202` while cleanup is pending. GET returns `404` when deletion finishes. |
| POST | `/v2/models/{id}/restart` | Replaces every instance. No request body. Returns `202` with `completed: false`, `observe_url`, `restarted: true` and `deleted_instances` (names, empty while waiting for old workloads to stop). Returns `200` with `restarted: false` and `completed: true` when there are no instances. Returns `409` when a restart is in progress or the model is being deleted. |
| GET | `/v2/models/{id}/instances` | List the model's instances. |

Use the optional precondition headers with values from the reviewed `GET /v2/models/{id}` response.
For configuration or metadata edits, pass `updated_at` in `X-GPUStack-Expected-Updated-At` on PUT.
For standard replica-only scaling, restart, or deletion, pass `configuration_fingerprint` in
`X-GPUStack-Expected-Configuration-Fingerprint` on PUT, restart POST, or DELETE respectively.
A mismatch returns `409`.

Model `state`: `pending` (also the stopped state, with `replicas: 0`), `partial`, `running`, `error`.
`running` means at least one replica is ready; for a model with `roles`, that the group can serve. A
model with `roles` reports per-role `desired` and `ready` counts in `role_status`, and its `replicas` is a
`0`/`1` switch. The create response has `state: null`. Use instance states
to decide whether a change took effect.

### Create fields

| Field | Required | Notes |
|---|---|---|
| `name` | yes | Unique per organization. With `enable_model_route`, must also be a valid route name. |
| `source` | yes | `huggingface`, `model_scope` or `local_path`. |
| `huggingface_repo_id` / `model_scope_model_id` / `local_path` | yes, matching `source` | |
| `huggingface_filename` / `model_scope_file_path` | no | Select one file from the repo, e.g. a GGUF. |
| `cluster_id` | yes | Required by the create handler. |
| `replicas` | no | Default `1`; `0` creates the model stopped. |
| `backend` | no | `vLLM`, `SGLang`, `MindIE`, `VoxBox`, `Custom`, or any other backend enabled on the server (`GET /v2/inference-backends`). |
| `backend_version` | no | Not together with `image_name` on built-in backends. |
| `backend_parameters` | no | List of strings. Built-in backends reject `--port`, `--api-key`, `--served-model-name`, and validate vLLM data-parallel/load-balancer and SGLang `--policy`/`--attn-dp-size` flags. |
| `image_name`, `run_command` | no | For `Custom`. `run_command` placeholders: `{{model_path}}`, `{{port}}`, `{{model_name}}`, `{{worker_ip}}`, `{{gpu_count}}`, `{{gpu_ids}}`. |
| `categories` | no | `llm`, `embedding`, `image`, `video`, `reranker`, `speech_to_text`, `text_to_speech`, `decision`, `unknown`. Newly supplied unsupported values are rejected (`422` on create, `400` on update). |
| `enable_model_route` | no | Create a route named after the model. |
| `worker_selector` | no | Map of worker labels, e.g. `{"gpu": "a100"}`. |
| `env` | no | Map of environment variables for the backend container. |
| `cpu_offloading` | no | Allow CPU memory; needed for CPU-only inference with a Custom backend. |
| `distributed_inference_across_workers` | no | Defaults to `true` for vLLM, SGLang and MindIE, `false` otherwise. |
| `restart_on_error` | no | Default `true`. |
| `scaling_schedule` | no | `{"enabled", "paused", "baseline_replicas", "rules": [{"start_cron", "duration_seconds", "replicas"}]}`. While enabled, the schedule sets `replicas`. On update, a sent object replaces the stored one; send it whole. |
| `roles` | for PD | List with each role's `name` and `replicas`. Use `prefill`, `decode` and `router`, with one replica for the router. Use role-level `backend_parameters`, `env` or placement selectors when the roles need distinct settings. |
| `disaggregation` | for PD | Includes `mode` and optionally `vendor` to select a vendor partition in a mixed cluster. Match the mode to the available backend and hardware. |

Standard create body, for `POST /v2/models` after approval:

```json
{
  "name": "qwen3-8b",
  "source": "huggingface",
  "huggingface_repo_id": "Qwen/Qwen3-8B",
  "backend": "vLLM",
  "cluster_id": 1,
  "replicas": 1,
  "enable_model_route": true
}
```

PD example fields to add to the create body and to the evaluation spec for a compatible vLLM/NIXL
cluster:

```json
{
  "replicas": 1,
  "roles": [
    {"name": "prefill", "replicas": 1},
    {"name": "decode", "replicas": 1},
    {"name": "router", "replicas": 1}
  ],
  "disaggregation": {"mode": "vllm-nixl"}
}
```

For a Custom backend serving a single GGUF on CPU, for example, set `huggingface_filename` to the
GGUF file, `cpu_offloading: true`, and use a llama.cpp server image. A matching `run_command` is
`-m {{model_path}} --host 0.0.0.0 --port {{port}} --alias {{model_name}} -c 4096`. Choose the context
size based on available memory.

## Model instances

| Method | Path | Notes |
|---|---|---|
| GET | `/v2/model-instances` | Filters: `model_id`, `worker_id`, `cluster_id`, `state`, `search`. |
| GET | `/v2/model-instances/{id}` | |
| GET | `/v2/model-instances/{id}/logs` | Text served as `application/octet-stream`. Use `tail=200` and a client timeout. The tail limits the backend log, and provisioning lines can precede it. Keep `follow` false (the default). |
| DELETE | `/v2/model-instances/{id}` | Replica reconciliation replaces an instance removed from a running model. Returns `202` while workload cleanup is pending. A managed group member with stale configuration (model `stale: true`) can return `400`. Apply the new config with an approved group restart instead. |

Instance `state`: `pending`, `analyzing`, `scheduled`, `initializing`, `downloading`, `starting`,
`running`, `error`, `unreachable`. For diagnosis compare `state_message`, `worker_id`, `worker_name`,
`gpu_indexes`, `role`, `backend_version`, `download_progress` and `restart_count`. Use
[resource monitoring](#resource-monitoring) for historical measurements.

## Catalog

| Method | Path | Notes |
|---|---|---|
| GET | `/v2/model-sets` | Filters: `search`, `categories`. Each set has `size` and `size_unit` (`M`, `B` or `T` parameters). |
| GET | `/v2/model-sets/{id}/specs` | Deployable specs, optionally filtered with `cluster_id`. A listed spec is not guaranteed to run on that cluster. |

A spec is almost a create body: drop `quantization`, `mode`, `gpu_filters` and `ready_replicas`; add
`name`, `cluster_id` and optionally `enable_model_route`.

## Deployment evaluation

| Method | Path | Body |
|---|---|---|
| POST | `/v2/model-evaluations` | `cluster_id` and `model_specs` (array of proposed specs). For in-place changes, include `replacement_model_id` (a positive deployment ID) and set `cluster_id` to that model's current cluster. |

The response is `{"results": [...]}`, with `compatible`, `compatibility_messages`,
`scheduling_messages`, `default_spec`, `error` and `error_message` per spec. For a failed placement,
read the scheduling messages. `resource_claim` contains estimated `ram` and `vram` in bytes for one
ordinary replica or the entire PD group. PD results can include `role_resource_claims` and, for
placements that fail, `role_resource_demands_by_cluster_id`. A role's `placeable` demand count is
estimated in isolation from the other roles.

Replacement evaluation excludes the current model's instances from the placement calculation. It
leaves the existing deployment running and reserves no capacity. Recheck results against actual
startup and readiness. For a standard deployment with multiple replicas, a one-replica claim alone
is insufficient to establish that the requested replica count fits.

## Model revisions

| Method | Path | Notes |
|---|---|---|
| GET | `/v2/models/{id}/revisions` | Paginated, newest first. `page` defaults to 1 and `perPage` to 20 (maximum 100). Each item has `id`, `model_id`, `revision`, `created_at` and `created_by`. |
| GET | `/v2/models/{id}/revisions/{revision}` | Revision metadata and its saved configuration `spec`. The URL takes the revision number, distinct from the row's `id`. |
| POST | `/v2/models/{id}/rollback-preview` | After approval, send `{"target_revision": N}`. Returns `current_revision`, `target_revision`, `current`, `desired`, `changes` and `changed`. |
| POST | `/v2/models/{id}/rollback` | After approval, send `{"target_revision": N}`. Returns the updated model. |

The first history GET can initialize a baseline record. For an initial rollback proposal, compare the
live configuration with the selected revision using GET. Use `target_revision` as the revision number.
Rollback goes through the normal model update path and records a new revision when the deployment
configuration changes. It restores recorded configuration fields while keeping live identity and
access settings. Review replica and schedule changes for their impact and restart to apply restored
launch settings. Keep secrets in configuration and diff values out of user-facing output.

## Benchmarks

| Method | Path | Notes |
|---|---|---|
| GET | `/v2/benchmarks` | Paginated. Filter by exact `model_id`, `model_name`, `state`, `dataset_name`, `load_type` or `target_mode`. |
| GET | `/v2/benchmarks/{id}` | Inspect `state`, `state_message`, workload fields, `snapshot` and summary metrics. |
| GET | `/v2/benchmarks/{id}/results` | Per-point results array. Set `include_raw=false` for summaries without the raw metrics dump. |
| GET | `/v2/benchmarks/{id}/logs` | Use `tail=200` and a client timeout. |
| POST | `/v2/benchmarks` | Start a new run with a unique `name`. Use `model_id` to identify the deployment and specify `dataset_name` (`Random` or `ShareGPT`). See workload fields below. |
| PATCH | `/v2/benchmarks/{id}/state` | After approval, send `{"state": "stopped"}` for a `queued`, `pending` or `running` run. Pass the observed `run_id` in the body when available. Verify the state and check whether workload cleanup has finished before reusing the resources. |

For `Random`, set `dataset_input_tokens` and `dataset_output_tokens`. Pin the same `dataset_seed`
for a reproducible pair, with equivalent cache conditions. Use `target_mode: "model_instance"` for
direct serving (the router for PD) or `target_mode: "route"` with `route_name` for the gateway path.
Confirm the route targets the intended deployment before benchmarking it. Set `load_type` to
`fixed_rate` or `concurrency` with `request_rate` as the chosen load on that axis. Set a
`total_requests` or `max_seconds` budget.

Example body for a single load point. Choose the load and budget with the user before sending it.

```json
{
  "name": "qwen3-8b-baseline",
  "model_id": 42,
  "target_mode": "model_instance",
  "dataset_name": "Random",
  "dataset_input_tokens": 512,
  "dataset_output_tokens": 128,
  "dataset_seed": 42,
  "load_type": "concurrency",
  "request_rate": 4,
  "total_requests": 100,
  "max_seconds": 120
}
```

Wait for `state: completed` before using a run as performance evidence and check `request_total` and
`request_successful` for usable samples. Use matching result points and statistics. TTFT is
`time_to_first_token_mean`, `time_to_first_token_p95` or `time_to_first_token_p99` in milliseconds.
Decode-only TPOT uses `inter_token_latency_mean`, `inter_token_latency_p95` or
`inter_token_latency_p99` in milliseconds. For throughput, choose `output_tokens_per_second_mean`
or `tokens_per_second_mean` and use the same measure for both runs.

## Resource monitoring

| Method | Path | Query and result |
|---|---|---|
| GET | `/v2/models/{id}/metrics` | Engine latency, throughput and saturation metrics for current instances. Time range, comma-separated `instance_ids`, `role` (default `all`), `view` (`aggregate` by default or `instances`), `statistic` (comma-separated `avg`, `p50`, `p95`, `p99`) and `section` (`all`, `llm` or `pd`). |
| GET | `/v2/models/{id}/resource-metrics` | Hardware history associated with current instances. Time range, `instance_ids`, `role`, `device_id` and `all_devices`. |
| GET | `/v2/workers/{id}/detail` | Inventory and visible instance associations. Optional `device_id` selects a device. |
| GET | `/v2/gpu-devices/{id}/detail` | GPU inventory and visible instance associations for a GPU device ID. |
| GET | `/v2/workers/{id}/metrics` | Worker hardware history. Time range and optional `device_id`. |
| GET | `/v2/gpu-devices/{id}/metrics` | Hardware history for a GPU device ID. Time range. |
| GET | `/v2/models/{id}/monitoring-capabilities`, `/v2/workers/{id}/monitoring-capabilities`, `/v2/gpu-devices/{id}/monitoring-capabilities` | Supported ranges and retention hints. |

Supply a time range with `window` (default `1h`, for example `30m`) or both `start` and `end` as
Unix seconds. Use the returned `start` and `end` to report the interval actually observed. Check
`available`, `reason`, and per-metric `status` and `coverage` where present. Missing data does not
establish zero utilization.

Use the model metrics response's `metrics` map for interval summaries and time series. Check
`history_scope` and each metric's coverage before generalizing across instances.

## Request tracing

| Method | Path | Query and result |
|---|---|---|
| GET | `/v2/models/{id}/request-traces/capabilities` | Check `tracing_enabled` and `trace_query_configured` before looking up traces. |
| GET | `/v2/models/{id}/request-traces` | Sample platform requests for this model. Use `q` for an exact platform request ID, `window` (default `24h`) or `start` and `end` in Unix seconds, `instance_id` (platform entry instance), `http_status` (`2xx`, `3xx`, `4xx`, `5xx` or `disconnected`) and `min_duration_ms`. Set `page_size` to at most 10 for this workflow (API accepts 1–200). Read one batch of `items`. The UI can request more samples using `next_query`. Direct instance calls are excluded. |
| GET | `/v2/models/{id}/request-traces/{trace_id}` | For a list entry, pass its `observation_source` as `scope` and its `entry_span_id`. Use the detail to check the final outcome and engine spans, including failures after HTTP 200. Returns `request`, `spans` and `span_count`. The request includes outcome, timing and available engine or request metrics. |

For agent lookups, stop after one batch even if `next_query` is present. Use
[model metrics](#resource-monitoring) for aggregate trends. For a pasted trace URL, use its path and
query IDs against the configured GPUStack server.

## System diagnostics

Both endpoints require a Platform Admin management key.

| Method | Path | Query and result |
|---|---|---|
| GET | `/v2/system/health` | Control-plane snapshot with database probe latency, Event Bus queue saturation, unhealthy workers and model instances, and logging and tracing capabilities. Works without a log query backend. |
| GET | `/v2/system/logs` | Queries exported logs when `GPUSTACK_LOG_QUERY_URL` is configured. Filter by `service` (`all`, `gpustack.server`, `gpustack.worker`, `higress` or `gpustack.engine`), minimum `severity` (`ERROR`, `WARNING` or `INFO`), `request_id`, `trace_id`, `worker_id`, `model_id`, `model_instance_id` or `keyword`. Use `window` (default `15m`) or `start` and `end` in Unix seconds, and `limit` up to 100. |

Check `available` and `reason` before interpreting log `entries`. An unconfigured log backend
returns `available: false`. Use a narrow incident window and the request or trace ID when available.

## Model routes

| Method | Path | Notes |
|---|---|---|
| GET | `/v2/model-routes` | `targets` and `ready_targets` are counts. `created_model_id` is present only on a route created by `enable_model_route`. |
| GET | `/v2/model-routes/{id}` | |
| POST | `/v2/model-routes` | `{"name": "...", "targets": [{"model_id": N}]}`. |
| PUT | `/v2/model-routes/{id}` | `name` required. Sending `targets` makes that list the complete set: entries with an `id` keep that target, entries without one create a target, unlisted targets are deleted. |
| DELETE | `/v2/model-routes/{id}` | |
| POST | `/v2/model-routes/{id}/add-targets` | Body is a bare JSON list of targets. Replaces the whole set, like PUT. |
| GET | `/v2/model-route-targets` | Paged; read every page. Filter with `route_id`. Fields: `id`, `route_id`, `model_id`, `state` (`active` when serving), `weight`. |
| GET / POST | `/v2/model-routes/{id}/access` | Inspect route access policy and grants with GET. POST accepts `access_policy` and `principals`. A supplied `principals` list replaces all grants. |
| GET | `/v2/my-models` | Routes visible to the caller. |

A target has exactly one of `model_id` or `provider_id`. `weight` defaults to `0` (the target created by
`enable_model_route` for a single replica gets `100`); weights on one route must be all positive or all
zero. Route names match `^[A-Za-z](?:[A-Za-z0-9_\-.:]*[A-Za-z0-9])?$` and are unique per organization.
A new or changed model target starts `unavailable` and becomes `active` once its model is running, so
`ready_targets` in a route write response can read low until then.

## OpenAI-compatible API

| Method | Path | Notes |
|---|---|---|
| GET | `/v1/models` | Routes with at least one ready target, limited to `allowed_model_names` if the key has them. Non-platform organizations' routes appear as `<org>/<route>`. |
| POST | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank` | `model` is the route name. Choose the endpoint supported by the model. |
| POST | `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/speech` | Inference for supported audio models. |
| POST | `/v1/images/generations`, `/v1/images/edits`, `/v1/images/variations` | Inference for supported image models. |

`404 Model not found`: unknown route, or not visible to or allowed for this key. `503 No running instances
available`: route exists, no active target.

After approval, send a small inference request through the route with the intended inference key:

```bash
curl -sS -H "Authorization: Bearer ${GPUSTACK_INFERENCE_KEY:-$GPUSTACK_API_KEY}" \
  -H "Content-Type: application/json" "$GPUSTACK_URL/v1/chat/completions" \
  -d '{"model": "qwen3-8b", "messages": [{"role": "user", "content": "hello"}]}'
```

## API keys

| Method | Path | Notes |
|---|---|---|
| POST | `/v2/api-keys` | Required: `name`. Optional: `scope` (`["*"]` default, or `management` / `inference`), `allowed_model_names`, `expires_in` (seconds), `description`. The key value is returned only in this response. |
| GET | `/v2/api-keys` | |
| DELETE | `/v2/api-keys/{id}` | |
