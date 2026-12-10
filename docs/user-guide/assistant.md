# Assistant

Open **Assistant** from the Web UI header to inspect your cluster, plan deployments, diagnose failures, or benchmark a running model. The Assistant can investigate immediately. You review proposed changes on a confirmation card.

## Choose and Test an Assistant Model { #supported-models }

1. Open **Assistant settings** and select the model that will answer your questions. You can also switch models below the message box.
2. Click **Test tool calling**. GPUStack asks the model for a `get_resources` call and validates the reply without executing the tool. If the test fails, check connectivity and tool-calling support or choose another model.
3. Save your settings and ask “Which GPUs are available in my organization?”

If the list is empty, check that you have access to one of these options.

- A running LLM with at least one ready replica and a visible, dedicated route created for that deployment. The route must have one active target and no model name override.
- An LLM configured on a supported [Model Provider](model-provider-management.md), such as Claude, Gemini, or OpenAI. Check [what the provider receives](#permissions-and-multi-tenancy) before using an external service.

!!! note

    - Only organization owners and platform administrators can select a Model Provider directly. Organization members can use visible deployed LLMs.
    - A model-restricted API key (`allowed_model_names` set) cannot invoke a Model Provider directly.
    - Provider connections honor `GPUSTACK_PROVIDER_TEST_EGRESS_ALLOWLIST`. See [Environment Variables](../environment-variables.md#authentication-security).

## Try a Deployment, Diagnosis, or Benchmark { #capabilities-and-modes }

By default, `auto` selects tools from your message and the current page. Try these examples with your own cluster and model names. If the Assistant asks for a preference, select an answer or type your own.

| Task | Example prompt |
| --- | --- |
| Deploy (`deploy`) | “Find Qwen3-8B in the [Model Catalog](model-catalog.md). Can I run one replica on a single GPU in cluster lab? Show the backend, memory estimate and proposed placement.” |
| Diagnose (`troubleshoot`) | “This instance failed after a restart. Compare its current and previous startup logs. Which error explains the failure and what is the smallest change I can try?” |
| Benchmark (`optimize`) | “Plan a baseline for this model with concurrency 4, 512 input tokens and 128 output tokens. After the run, compare p95 time to first token and output tokens per second with the previous run under the same load.” |

During a reply, adjacent tool calls share one progress line. Expand it to see the result and tool name for each step. Log reads identify the instance and serving attempt when available. Unresolved errors appear on the progress line. After a successful retry, expand the group to see the retry count and initial error.

## Context, Mentions, and Attachments

Open the relevant deployment, instance, worker, benchmark or Playground page before asking a question. Type `/` to mention up to **3** deployments, workers or catalog entries per request. You can attach an instance log excerpt or include text files and links in your message.

With a vision-capable model, each user message accepts up to **4** images (`png`, `jpeg`, `webp` or `gif`). Each base64 data URI can contain up to **2,800,000 characters**. The combined limit is **11,200,000 characters** across all image data URIs in the request, including messages outside the active context window.

Both `/v2/assistant/chat` and `/v2/assistant/chat/stream` accept up to **100 messages** and a request body of at most **32 MiB**.

## Review and Apply a Proposal { #confirmation-cards-and-safety }

A chat reply can propose a deployment, update, scale, restart, deletion, rollback or benchmark. Typing “yes” in chat does not submit the change.

1. **Review the card.** Check the organization, target, configuration changes and possible service interruption. A placement preview estimates memory use and GPU placement without reserving resources. Benchmarks send real requests and can slow down live traffic.
2. **Revise the proposal.** On editable cards, change the proposed JSON and select **Apply and check** to recheck resources and compatibility. This updates the preview only. If a field is locked or the model has changed, ask for a new proposal.
3. **Confirm on the card.** Review the final diff and any Prefill/Decode (PD) launch plan before submitting. Saving launch settings may leave existing instances on the old configuration. Choose **Save and restart** when available only if you can tolerate an interruption.
4. **Verify the outcome.** Check startup logs and readiness for every replica or PD role, then send a small inference request in Playground. For a benchmark, wait for completion and compare equivalent workloads. If submission times out, inspect the resource before retrying.

## Permissions and Data Sharing { #permissions-and-multi-tenancy }

Every Assistant request and tool call runs under your authenticated identity and active organization (`TenantContext`). The Assistant cannot bypass GPUStack's role-based access control:

| Role | What the Assistant Can Do |
| --- | --- |
| **Organization Member** | Search offline docs, look up static runtime configuration, and inspect visible clusters, workers, GPUs, hardware metrics, Model Catalog entries, and inference backends. Members cannot prepare confirmation cards. |
| **Organization Owner** | Everything an Organization Member can do, plus inspecting deployments, instances and their logs, model configurations, runtime metrics, request traces, cache services, model files, and benchmarks in their organization. Owners can evaluate placements and prepare deployment, model-change, rollback, and benchmark confirmation cards. |
| **Platform Administrator** | Everything an Organization Owner can do across organizations, plus platform-level diagnostics: inspecting control-plane health (`GET /v2/system/health`), querying exported system logs (`GET /v2/system/logs` when `GPUSTACK_LOG_QUERY_URL` is configured), and inspecting allowlisted GPUStack source snippets to localize tracebacks. |

!!! warning "What the selected model receives"

    An external provider can receive your message, recent conversation history, attachments (including file contents, images and log excerpts), page context, mentions, tool definitions and tool results. Depending on your permissions and the task, results can include resource names, deployment settings, logs, metrics, request traces or source snippets. Read-only checks can send data before you confirm any changes.

    GPUStack masks some recognizable secrets in diagnostic output and configuration defaults. Other sensitive information can remain. Remove credentials and private data before sending anything, and choose a model approved for the data involved.

## External AI Agents

If you want to connect external coding or operations agents (such as Claude Code, Cursor, or OpenClaw) directly to GPUStack without using the built-in Web UI Assistant, see:

- [MCP Server](../integrations/mcp-server.md) for GPUStack's read-only Streamable HTTP `/mcp` endpoint.
- Use [Agent Skills](../integrations/agent-skills.md#one-prompt-bootstrap) to connect an external agent through `/llms.txt` and read or install `gpustack-model-management`.

## Advanced API Reference { #api-endpoints }

For API clients, `/v2/assistant` requires an authenticated session or an API key with `management` scope. Listing, testing and chatting with deployed models also use `/v1`, so the same key needs `inference` as well. A `*` key covers both scopes. A management-only key can still use eligible providers directly, subject to the restrictions above.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/v2/assistant/models` | List available deployed LLMs and eligible Model Provider LLMs for the caller. |
| `GET` | `/v2/assistant/mentions` | Search mentionable deployments, workers, and catalog entries (optional `q` query parameter). |
| `POST` | `/v2/assistant/test` | Validate connectivity and a tool call without executing the tool. Returns `204 No Content` on success. |
| `POST` | `/v2/assistant/chat` | Send a non-streaming conversation turn and receive the message, sources, questions, and any prepared action cards. |
| `POST` | `/v2/assistant/chat/stream` | Send a streaming conversation turn over Server-Sent Events (`text/event-stream`), emitting incremental `text`, tool progress, `done`, and `error` events. |

Key request controls on `/v2/assistant/chat` and `/v2/assistant/chat/stream`:

- `selection`: Target model (`{"source": "deployment", "model_id": <id>, "model": "<route-name>"}` or `{"source": "provider", "provider_id": <id>, "model": "<model-name>"}`).
- `mode`: Optional routing mode (`auto`, `deploy`, `troubleshoot`, or `optimize`).
- `locale`: Optional reply language hint (for example `en-US`, `zh-CN`, `ja-JP`, `ru-RU`, `tr-TR`).
- `context_messages`: Number of recent messages kept in the conversation window (default `10`, range `1`–`100`).
- `max_tool_rounds`: Maximum tool-calling iterations per turn (default `30`, range `1`–`50`).
