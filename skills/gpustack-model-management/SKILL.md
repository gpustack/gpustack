---
name: gpustack-model-management
description: Inspect, deploy, scale, restart, route and troubleshoot GPUStack models, including prefill/decode disaggregation, benchmark optimization and revision rollback. Use the REST API for approved changes and optional GPUStack MCP tools for planning and diagnosis.
---

# GPUStack model management

- [API reference](references/api.md) for endpoint contracts and request examples.
- [Operational gotchas](references/gotchas.md) for approval, retries, readiness and configuration pitfalls.
- [OpenClaw setup](references/openclaw.md) for installing the skill and using a GPUStack model as a provider.

## Connect

1. **Pure REST mode.** Set `GPUSTACK_URL` to the server URL without a trailing slash and `GPUSTACK_API_KEY`
   to a key from **API Keys**. Use a `management` or `*` key for `/v2`. Inference under `/v1` needs an
   `inference` or `*` key. Use `GPUSTACK_INFERENCE_KEY` if you have a separate inference key.
2. **MCP + Skill mode.** If the client is also connected to GPUStack's stateless read-only `/mcp`
   endpoint, use Streamable HTTP with the same Bearer management API key. Prefer the available MCP tools
   for cluster inspection, request tracing, bounded and cleaned logs, metrics aggregation, deployment
   and PD planning, model-change diff previews and docs lookup. Use REST for approved writes and
   inference verification. Fall back to REST for reads when the corresponding MCP tool is unavailable.

Both modes work independently of GPUStack's built-in Assistant LLM. Check the active organization before
acting. Reading or managing deployments, instances and their logs, model files, cache services,
routes and benchmarks requires an organization owner or platform admin. Members can use
`get_resources` to inspect visible hardware. For deployment, list manageable clusters with
`GET /v2/clusters?mine=true&gpu_instance_enabled=false` and confirm the intended cluster has ready
workers. See the [API reference](references/api.md) for tenant selection and authentication.

```bash
gs() {
  curl -sS -H "Authorization: Bearer $GPUSTACK_API_KEY" \
    -H "Content-Type: application/json" \
    -H "X-GPUStack-Source: external-agent" "$@"
}
```

Add `-H "X-GPUStack-Correlation-Id: <uuid>"` when useful to link requests from the same operation.
Both headers are client-supplied correlation clues. Authorization comes from the authenticated identity,
key scope and organization permissions.

## Get approval before executing

These instructions guide the agent. The REST API checks permissions but cannot verify that the
user approved a request in the agent's chat.

- Run `GET` queries and read-only `POST /v2/model-evaluations` without write confirmation.
- Before **every other `POST`, `PUT` and `DELETE`**, as well as benchmark stop via `PATCH`, present the
  target resource and organization, exact parameters or configuration diff, and expected impact. Include
  any restart, service interruption, GPU cost or benchmark load. Wait for explicit user approval of the
  specific requests before sending them. A single approval can cover a described sequence such as an
  update, restart and inference check.
- If the request times out or its outcome is unknown, read actual resource state first. Check model
  configuration, instance IDs and restart status, revision history or benchmark name and run status as
  applicable. Never blindly retry a create, restart, rollback or benchmark mutation.
- After an accepted write, poll the actual resource until the workflow's completion condition is met.
  Report pending or failed work using the latest observed state and stop polling to investigate a failure.

## Look up product docs on demand

When the MCP docs tools are available, use `search_docs` to find the relevant passage and `read_doc` to read it. Otherwise
browse `$GPUSTACK_URL/help/` for Performance Lab baselines, PD disaggregation guides and troubleshooting.
Installations without bundled docs redirect to the online site. Use published numbers as starting
references and confirm feasibility through live `POST /v2/model-evaluations` and performance through actual
benchmarks.

Use `lookup_runtime_config` for static config fields, environment variables and CLI flags, including
defaults and constraints. These definitions do not reveal effective server settings or secrets.
See [diagnostic and source tools](references/api.md#diagnostic-and-source-tools).

## Deploy or change a model

1. Resolve the model source, backend and `cluster_id`. Use a Hugging Face or ModelScope repo, local
   path or [catalog spec](references/api.md#catalog). Evaluate the intended configuration on that
   cluster. Inspect `compatible`,
   `scheduling_messages` and the resource estimate. For an in-place configuration change, include the
   current deployment's `replacement_model_id` and its current `cluster_id` to estimate placement and
   VRAM after releasing its existing allocations.
   [Deployment evaluation](references/api.md#deployment-evaluation)
2. Preview the config and expected GPU allocation. Once approved, create the model or update the existing
   one. Send only required identity fields and approved changes. Use the reviewed `updated_at` for
   configuration edits and `configuration_fingerprint` for standard replica-only changes and restarts.
   Follow the [concurrency checks](references/gotchas.md#send-a-sparse-model-put). For an
   OpenAI-compatible endpoint, enable the automatic model route
   on create or configure a route separately. [Model requests](references/api.md#models)
3. For a standard deployment, wait for the desired count of instances in `running`. Changes to launch
   settings require a restart to apply to existing instances. Record the current instance IDs before
   restarting, follow the restart's `observe_url`, and confirm that `restarting_since` clears and the new
   instances are ready. For standard stop or scale, update `replicas` (zero stops), respecting an enabled
   scaling schedule. Confirm a stop by checking that no instances remain.
   [Readiness and restart behavior](references/gotchas.md#the-model-row-lags-read-the-instances)
   [Scheduled scaling](references/gotchas.md#a-scaling-schedule-owns-replicas)

### Prefill/decode disaggregation (PD)

- Declare `roles` explicitly with `prefill`, `decode` and `router`, and set `disaggregation` to a mode
  supported by the backend and hardware. Evaluate the full group, including per-role counts and
  overrides, before proposing the write. The router runs one replica.
  [PD fields and example](references/api.md#create-fields)
- Use top-level `replicas: 1` to run the group and `roles[].replicas` to scale each role. Confirm that
  every role in `role_status` has `ready == desired` and the model has `state: running`.
- Apply a launch change through a whole-model restart or an approved stop/start. With stop/start, set
  top-level `replicas: 0`, wait until all old instances are gone, then set `replicas: 1` if the user
  approved starting it. A stop is complete when no instances remain, even though `role_status` retains
  the desired counts. A managed restart waits for old workloads to stop before forming the new group.
  Keep a previously paused deployment stopped unless the user approves starting it.

## Diagnose a failure

1. Start with `inspect_model_diagnostics(model_id=...)` or `inspect_model_diagnostics(instance_id=...)`
   when available. It combines authorized model and instance state, placement, bounded logs, detected
   failure patterns and available metrics. Only organization owners and platform admins can use
   this tool. Use `include_logs=false` or `include_metrics=false` to skip those reads. After a restart,
   compare `log_round="previous"` with `log_round="current"` to distinguish the original failure
   from the current state. Read the model config, placement, states, `state_message` and `restart_count`. Compare
   healthy and failing replicas or the same role across workers. For pending or analyzing instances,
   check scheduling messages, eligible GPU placement and VRAM demand. For startup errors or repeated
   restarts, inspect backend version, flags, download progress and the first actionable log error.
   Recover one deployment at a time when startup competes for GPU memory.
2. Fetch bounded instance logs with `GET /v2/model-instances/{id}/logs?tail=200` and a client timeout.
   Never use an unbounded `follow=true` stream. Use historical model, worker or GPU metrics over the
   incident window to check utilization and memory pressure.
   [Instance logs and monitoring](references/api.md#model-instances)
3. For `/v1`, check credentials on `401`, key scope and permission on `403`, route name, organization
   prefix and access grants on `404`, and ready targets and instance availability on `503`. A route absent
   from `/v1/models` can still exist without a ready target. Inspect its management state and access rules.
4. For aggregate inference latency, throughput or saturation, start with `get_model_metrics`
   (`GET /v2/models/{id}/metrics`) over the incident window. Avoid broad trace scans.
   [Model metrics](references/api.md#resource-monitoring)
5. For a specific `X-GPUStack-Request-Id`, `trace_id` or Request Tracing URL
   (`/v2/models/{id}/request-traces/{trace_id}?entry_span_id=...`), use `inspect_request_trace`.
   Use `lookup_request_traces` to find up to 10 platform request samples by exact request ID,
   entry `instance_id`, `http_status` (such as `5xx`), time range (default `24h`) or
   `min_duration_ms`. Samples can omit recent requests.
   Check details for the final outcome. A stream can fail after HTTP 200.
   Check the spans and timings available for the gateway, proxy, PD router, queue, prefill
   and decode. Cross-check implicated instances with `get_model_instance_logs` using
   `keyword=<request_id>`. In REST mode, search the bounded log response for that ID.
   [Request tracing](references/api.md#request-tracing)
6. For control-plane incidents, use `inspect_system_health` (`GET /v2/system/health`) to check the
   database, Event Bus saturation, unhealthy workers and instances, and observability capabilities.
   When `GPUSTACK_LOG_QUERY_URL` is configured, use `query_system_logs` (`GET /v2/system/logs`) with
   `service`, `severity`, `request_id`, `trace_id`, `worker_id` or `model_instance_id` filters to
   correlate `gpustack.server`, `gpustack.worker`, `higress` and `gpustack.engine` logs. Both tools
   require Platform Admin permissions. [System diagnostics](references/api.md#system-diagnostics)
   Platform Admins can then use `inspect_gpustack_source` to locate an error template, source location or
   keyword in the installed GPUStack package. Treat source snippets as implementation evidence, and
   verify that the observed runtime failure follows that path before proposing a fix.
7. Report verified facts, hypotheses and missing or truncated evidence separately. Propose the smallest
   fix. After an approved change and restart, confirm the effective config and readiness, then verify
   that the original symptom cleared. For a serving failure, use an approved inference request through
   the affected route. [Inference verification](references/api.md#openai-compatible-api)

## Optimize performance interactively

1. Agree on the metric and workload with the user, such as p95 TTFT, p95 TPOT, output tokens per second,
   or throughput at a given GPU cost. Inspect live metrics and existing benchmark runs and record the
   current model revision. Reuse a baseline only if its configuration and workload are comparable.
2. If a baseline run is needed, present the model or route, workload, duration/request budget, expected
   load on live inference and any GPU cost, then get approval before creating the benchmark. Wait for
   results and record the measured conditions. [Benchmarks](references/api.md#benchmarks)
3. Propose the exact tuning diff and expected effects. Confirm the config change and restart with the
   user, verify readiness and the effective settings, then obtain approval for the candidate benchmark.
4. Match the baseline workload, model/backend and version, hardware, input/output lengths, concurrency
   or request rate, dataset, seed, and cache/warmup conditions. Keep the target path and result point
   comparable. Compute gains only for comparable runs with valid samples. Report raw values and sample
   counts alongside gains. Say when the result is incomparable, has no samples, is flat or regresses.
5. If the candidate is flat or worse, show the intended baseline revision and rollback diff and get
   approval for rollback and any restart. Verify saved config and revision after rollback, apply the
   restored launch settings through the approved restart or stop/start, then check readiness and the
   original metric or symptom. [Revision history and rollback](references/api.md#model-revisions)

## Manage routes and delete deployments

- For a route change, read every page of its targets and keep the IDs of targets that should remain.
  Confirm the approved target list after the write, then check route availability.
  [Model routes](references/api.md#model-routes)
- For a model deletion, preview affected instances and route targets. After approval, send the reviewed
  `configuration_fingerprint` in `X-GPUStack-Expected-Configuration-Fingerprint` on DELETE.
  Check that the model returns `404` and no instances remain. A deletion waiting for old workloads can return `202`.
  If a separately created route is empty, ask before deleting it. For shared routes, verify that the
  other targets remain. [Deletion and gateway behavior](references/gotchas.md#routes-you-create-outlive-the-model)
