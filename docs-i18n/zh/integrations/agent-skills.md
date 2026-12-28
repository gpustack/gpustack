---
translation_status: translated
---

# Agent Skills { #agent-skills }

## 一条提示词完成接入 { #one-prompt-bootstrap }

把示例地址换成你的 GPUStack 服务器地址，然后将以下提示词粘贴到 Claude Code、Codex、OpenClaw 或 Antigravity。

```text
读取 https://gpustack.example.com/llms.txt 并访问其中指向本站的链接。
使用环境变量 GPUSTACK_API_KEY，通过 Streamable HTTP 连接只读 /mcp，用 tools/list 验证访问权限。
不要让我在聊天中粘贴密钥，也不要输出密钥。
先问我要在线阅读 Skill，还是将全部四个 Markdown 文件安装到本地并保留 references/ 目录。
写入文件前先确认路径。每次发送变更资源的 REST 请求前，说明影响并征得我的明确同意。
```

## 内置 Skill { #bundled-skills }

| Skill | 包含文件 | 简介 |
| --- | --- | --- |
| `gpustack-model-management` | `SKILL.md`、`references/api.md`、`references/gotchas.md`、`references/openclaw.md` | 指导 Agent 检查、部署、扩缩容、重启、路由配置、性能压测、版本回滚及排查 GPUStack 模型（包括预填充/解码分离部署），并在每次变更请求前征得用户明确批准。 |

## 发现与下载端点 { #discovery-and-download-endpoints }

以下公开入口只提供静态文档，无需 API 密钥，不包含集群或租户数据。

- `GET /` 通过响应头 `Link: </llms.txt>; rel="describedby"` 声明接入地址。
- `GET /llms.txt` 返回符合 [llms.txt v2.1](https://llmstxt.org/) 的指南。用实际请求地址解析相对链接。
- `GET /skills/<name>/<file_path>` 返回 Markdown 文件，例如 `/skills/gpustack-model-management/SKILL.md`。

## 运行模式 { #operating-modes }

`gpustack-model-management` Skill 支持两种工作模式，均独立于 GPUStack 内置的[智能助手](../user-guide/assistant.md)：

1. **纯 REST 模式**：设置 `GPUSTACK_URL`（不含末尾斜杠）与 `GPUSTACK_API_KEY`（用于 `/v2` 的 `management` 或 `*` 范围密钥）。若使用单独的 `inference` 密钥验证 `/v1` 推理端点，可额外设置 `GPUSTACK_INFERENCE_KEY`。
2. **MCP + Skill 模式（推荐）**：使用同一管理 API 密钥将 Agent 接入 GPUStack 的只读 [MCP 服务器](mcp-server.md)（`<gpustack-server-url>/mcp`），并在线阅读或在本地安装 `gpustack-model-management` Skill。Agent 优先通过 `/mcp` 工具完成集群检查、部署/PD 规划、差异预览、链路追踪、有界日志、指标与离线文档查询，仅在用户批准后通过 REST 接口执行写操作和推理验证。

!!! note

    模型、路由、评估、版本回滚与性能测试的管理操作要求**组织所有者**或**平台管理员**身份且具备 `management`（或 `*`）范围的 API 密钥。未绑定固定组织的平台管理员密钥可通过 `X-Organization-Id: <org-id>` 指定目标组织。

## 安装 Skill { #install-the-skill }

### 直接从 GPUStack 服务器下载 { #direct-download-from-your-gpustack-server }

只读操作可直接在线阅读。手动安装时，将 `skills_dir` 设为 Agent 的技能目录。Claude Code 使用 `$HOME/.claude/skills`，OpenClaw 使用 `$HOME/.openclaw/workspace/skills`。以下命令会覆盖同名的四个文件。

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

### 配置环境变量 { #configure-environment-variables }

启动 Agent 前在 Shell 中导出凭据：

```bash
export GPUSTACK_URL="https://gpustack.example.com"
export GPUSTACK_API_KEY="gpustack_your_management_api_key"
# 可选：使用单独的推理权限密钥验证 /v1 请求
export GPUSTACK_INFERENCE_KEY="gpustack_your_inference_api_key"
```

在 OpenClaw 中，也可以在配置文件的 `skills.entries` 下声明环境变量：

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

如需同时将 GPUStack 托管的模型作为 Claude Code 或 OpenClaw 的底层推理模型，请参阅[与 Claude Code 集成](integrate-with-claude-code.md)和[与 OpenClaw 集成](integrate-with-openclaw.md)。

## 审批工作流与审计关联 { #approval-workflow-and-audit-correlation }

Skill 指导 Agent 在操作前征得批准。GPUStack 会校验 REST 请求权限，但服务端无法验证用户是否在 Agent 对话中确认过该请求。请使用最小权限的 API 密钥，并在 Agent 端配置确认机制。

- **无需额外确认的只读操作**：`GET` 查询、`/mcp` 工具调用以及只读放置评估（`POST /v2/model-evaluations`）。
- **每次变更前必须明确确认**：在发送任何其他 `POST`、`PUT`、`DELETE` 或停止性能测试（`PATCH /v2/benchmarks/{id}/state`）请求前，Agent 必须先展示目标组织与资源、确切参数或配置差异以及预期影响（重启、服务中断、GPU 占用或压测负载），并等待用户明确批准。
- **禁止盲目重试**：遇到超时或结果不明时，Agent 必须先读取实时资源状态，绝不直接重复发送创建、重启、回滚或性能测试变更请求。
- **审计请求头**：Skill 指导外部 Agent 在请求中携带以下请求头：
  - `X-GPUStack-Source: external-agent`
  - `X-GPUStack-Correlation-Id: <uuid>`（可选，用于关联同一工作流下的多次请求）

GPUStack 的 `ManagementAudit` 会在管理变更（包括模型创建、更新、重启、删除、版本回滚与路由修改）中记录这些客户端关联线索，并与服务端核验的操作者身份、组织、目标资源和执行结果一同落盘。

这两个请求头均由客户端提供，仅用于关联请求，不能证明调用者身份或用户已批准操作。重复使用同一关联 ID 也不能防止重复写入。以下示例假设你已批准模型更新，并将请求体保存为 `approved-update.json`。将 `MODEL_ID` 设为已审阅的模型 ID，将 `REVIEWED_UPDATED_AT` 设为审阅时 `GET /v2/models/{id}` 返回的 `updated_at` 原值。

```bash
curl -fsS -X PUT "$GPUSTACK_URL/v2/models/$MODEL_ID" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -H "X-GPUStack-Expected-Updated-At: $REVIEWED_UPDATED_AT" \
  -H "Content-Type: application/json" \
  -H "X-GPUStack-Source: external-agent" \
  -H "X-GPUStack-Correlation-Id: 550e8400-e29b-41d4-a716-446655440000" \
  --data-binary @approved-update.json
```

## 相关文档 { #related-documentation }

- [MCP 服务器](mcp-server.md) — 将外部 Agent 接入 GPUStack 的只读 `/mcp` Streamable HTTP 端点。
- [智能助手](../user-guide/assistant.md) — 使用 GPUStack 内置 Web 界面智能助手。
- [API 密钥管理](../user-guide/api-key-management.md) — 创建按 `management` 与 `inference` 划分范围的 API 密钥。
