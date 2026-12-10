# Agent Skills

## One-Prompt Bootstrap

Replace the example URL with your GPUStack server URL and paste this prompt into Claude Code, Codex, OpenClaw or Antigravity.

```text
Read https://gpustack.example.com/llms.txt and follow its links on this server.
Help me connect to the read-only /mcp endpoint over Streamable HTTP using GPUSTACK_API_KEY from my environment.
Never ask me to paste a key into chat or print it. Verify access with tools/list.
Ask whether to read the skill online or install all four Markdown files locally, preserving references/.
Confirm the destination before writing files. Show the impact and get my explicit approval before every mutating REST request.
```

## Bundled Skills

| Skill | Included Files | Summary |
| --- | --- | --- |
| `gpustack-model-management` | `SKILL.md`, `references/api.md`, `references/gotchas.md`, `references/openclaw.md` | Guides an agent to inspect, deploy, scale, restart, route, benchmark, roll back, and troubleshoot GPUStack models (including Prefill/Decode disaggregation) with explicit user approval before every mutating request. |

## Discovery and Download Endpoints

These public routes serve only static documentation. They require no API key and expose no cluster or tenant data.

- `GET /` advertises the entry point with `Link: </llms.txt>; rel="describedby"`.
- `GET /llms.txt` returns a [llms.txt v2.1](https://llmstxt.org/) guide. Resolve its relative links against the URL you fetched.
- `GET /skills/<name>/<file_path>` returns Markdown, for example `/skills/gpustack-model-management/SKILL.md`.

## Operating Modes

The `gpustack-model-management` skill supports two workflows, both independent of GPUStack's built-in [Assistant](../user-guide/assistant.md):

1. **Pure REST Mode**: Set `GPUSTACK_URL` (without a trailing slash) and `GPUSTACK_API_KEY` (a `management` or `*` scope key for `/v2`). Set `GPUSTACK_INFERENCE_KEY` if you use a separate `inference`-scoped key to verify `/v1` serving endpoints.
2. **MCP + Skill Mode (Recommended)**: Connect your agent to GPUStack's read-only [MCP Server](mcp-server.md) at `<gpustack-server-url>/mcp` using the same management API key, and read the `gpustack-model-management` skill online or install it locally. The agent uses `/mcp` tools for cluster inspection, deployment/PD planning, diff previews, request tracing, bounded logs, metrics, and offline docs lookup, and uses REST calls only for user-approved writes and inference checks.

!!! note

    Management operations for models, routes, evaluations, revisions, and benchmarks require an **Organization Owner** or **Platform Administrator** API key with `management` (or `*`) scope. Platform Administrator keys without a fixed organization can pass `X-Organization-Id: <org-id>` to target a specific organization.

## Install the Skill

### Direct Download from Your GPUStack Server

Read the files online for read-only work. To install them manually, set `skills_dir` to your agent’s skills directory. Use `$HOME/.claude/skills` for Claude Code or `$HOME/.openclaw/workspace/skills` for OpenClaw. The commands replace any existing copies of the four files.

```bash
export GPUSTACK_URL="https://gpustack.example.com"
skills_dir="./.agents/skills"
name="gpustack-model-management"
(
  set -e
  mkdir -p "$skills_dir/$name/references"
  for file in SKILL.md references/api.md references/gotchas.md references/openclaw.md; do
    curl -fsS "$GPUSTACK_URL/skills/$name/$file" -o "$skills_dir/$name/$file"
  done
)
```

### Configure Environment Variables

Export credentials in your shell before launching your agent:

```bash
export GPUSTACK_URL="https://gpustack.example.com"
export GPUSTACK_API_KEY="gpustack_your_management_api_key"
# Optional: separate inference-scoped key for /v1 verification requests
export GPUSTACK_INFERENCE_KEY="gpustack_your_inference_api_key"
```

For OpenClaw, you can alternatively declare the environment variables in your OpenClaw configuration under `skills.entries`:

```json5
{
  skills: {
    entries: {
      "gpustack-model-management": {
        enabled: true,
        env: {
          GPUSTACK_URL: "https://gpustack.example.com",
          GPUSTACK_API_KEY: "gpustack_your_management_api_key",
        },
      },
    },
  },
}
```

To also use a GPUStack-hosted model as the backing LLM for Claude Code or OpenClaw, see [Integrate with Claude Code](integrate-with-claude-code.md) and [Integrate with OpenClaw](integrate-with-openclaw.md).

## Approval Workflow and Audit Correlation

The skill tells the agent to obtain approval. GPUStack checks REST permissions, but the server cannot verify that a person approved the request in the agent's chat. Use a least-privilege API key and configure confirmation controls in the agent.

- **Read-only operations without extra confirmation**: `GET` queries, `/mcp` tool calls, and read-only placement evaluation (`POST /v2/model-evaluations`).
- **Explicit confirmation before every mutation**: Before sending any other `POST`, `PUT`, `DELETE`, or benchmark stop (`PATCH /v2/benchmarks/{id}/state`), the agent presents the target organization and resource, exact parameters or configuration diff, and expected impact (restarts, downtime, GPU allocation, or benchmark load), then waits for explicit approval.
- **No blind retries**: On timeouts or ambiguous responses, the agent reads live resource state first rather than repeating create, restart, rollback, or benchmark mutations.
- **Audit headers**: The skill instructs external agents to include:
  - `X-GPUStack-Source: external-agent`
  - `X-GPUStack-Correlation-Id: <uuid>` (optional, to link multiple requests belonging to the same workflow)

GPUStack's `ManagementAudit` records these client correlation clues alongside the server-verified actor, organization, target resource, and outcome on management mutations (including model create, update, restart, delete, revision rollback, and route changes).

The client supplies both headers. They help correlate requests but cannot prove caller identity or user approval, and reusing a correlation ID does not prevent duplicate writes. The following example assumes you have approved the model update and saved its request body in `approved-update.json`. Set `MODEL_ID` to the reviewed model ID and `REVIEWED_UPDATED_AT` to the exact `updated_at` from its `GET /v2/models/{id}` response.

```bash
curl -fsS -X PUT "$GPUSTACK_URL/v2/models/$MODEL_ID" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -H "X-GPUStack-Expected-Updated-At: $REVIEWED_UPDATED_AT" \
  -H "Content-Type: application/json" \
  -H "X-GPUStack-Source: external-agent" \
  -H "X-GPUStack-Correlation-Id: 550e8400-e29b-41d4-a716-446655440000" \
  --data-binary @approved-update.json
```

## Related Documentation

- [MCP Server](mcp-server.md) — Connect external agents to GPUStack's read-only `/mcp` Streamable HTTP endpoint.
- [Assistant](../user-guide/assistant.md) — Use GPUStack's built-in Web UI Assistant.
- [API Key Management](../user-guide/api-key-management.md) — Create scoped `management` and `inference` API keys.
