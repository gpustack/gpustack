---
translation_status: translated
---

# MCP 服务器 { #mcp-server }

GPUStack 在 `/mcp` 路径上通过 Streamable HTTP 内置了一个无状态、**只读**的 [Model Context Protocol（MCP）](https://modelcontextprotocol.io/)服务器。外部 AI Agent 与 IDE 客户端可以连接 `/mcp`，用于检查集群资源、规划常规或预填充/解码（PD）分离部署、预览配置差异、分析日志/指标与请求链路追踪，以及检索 GPUStack 内置离线文档——该能力完全独立于内置的[智能助手](../user-guide/assistant.md)。

## 概述 { #overview }

- **端点**：`<gpustack-server-url>/mcp`
- **传输协议**：Streamable HTTP（`stateless=True`，JSON 响应）
- **安全保证**：每个 MCP 工具均标注了 `readOnlyHint: true`、`destructiveHint: false` 和 `openWorldHint: false`。MCP 工具绝不会创建、修改、重启、扩缩容或删除任何资源。如需通过外部 Agent 执行经批准的写操作，请将 `/mcp` 与 GPUStack REST API 及内置的 [Agent Skills](agent-skills.md) 配合使用。
- **动态权限过滤**：`tools/list` 仅返回调用者角色与当前组织有权使用的工具。

GPUStack 为已注册 MCP 服务器提供的聚合 MCP Hub 是位于 `/mcp-hub` 的独立端点；本页面介绍的是位于 `/mcp` 的内置只读服务器。

## 认证与租户范围 { #authentication-and-tenant-scope }

所有发往 `/mcp` 的请求在进入 MCP 传输层前都会先经过身份认证：

- **支持的凭据**：
  - `Authorization: Bearer <api-key>`（推荐）
  - `X-API-Key: <api-key>`
  - HTTP Basic 认证或有效的 Web 界面会话 Cookie
- **所需的 API 密钥范围**：`management` 或 `*`。仅有 `inference` 权限的密钥无法访问。普通 Worker 和系统账户无权访问 `/mcp`。通过旧版 HTTP Basic 认证的平台服务器令牌（server token）是例外。请为外部 Agent 使用限定权限的 API 密钥。详见[API 密钥管理](../user-guide/api-key-management.md)。
- **组织选择**：
  - 绑定到特定组织的 API 密钥会自动在该组织内运行。
  - 未绑定固定组织的平台管理员密钥可通过传递 `X-Organization-Id: <org-id>` 请求头来指定目标组织。

## 传输安全（Host 与 Origin） { #transport-security-host-and-origin }

GPUStack 会校验 `/mcp` 请求的 `Host` 与 `Origin` 请求头，以防范 DNS 重绑定与跨站滥用：

- **Host 校验**：未设置 `--trusted-hosts`（默认 `*`）时，原生 MCP 客户端可使用任意主机名连接。配置了 `--trusted-hosts`（或 `--server-external-url`）后，请求的 `Host` 必须匹配已配置的可信主机列表。
- **浏览器 `Origin` 校验**：非浏览器原生客户端不发送 `Origin` 头，可直接使用。基于浏览器的 MCP 客户端发送的 `Origin` 必须匹配以下之一：
  - 由 `--trusted-hosts` 派生的主机（HTTP 或 HTTPS）
  - 当 `--trusted-hosts` 为 `*` 时的本机回环 HTTP 源（`http://localhost`、`http://127.0.0.1`、`http://[::1]`，任意端口）
  - `--server-external-url` 对应的源
  - 启用 `--enable-cors` 时 `--allow-origins` 中的非通配符条目

这些启动参数的详细说明请参阅[命令行参考：启动](../cli-reference/start.md#server-options)。

## 客户端配置 { #client-configuration }

将下方示例中的 `https://gpustack.example.com` 替换为你的 GPUStack 服务地址，将 `gpustack_...` 替换为具备 `management`（或 `*`）范围的 API 密钥。

### Claude Code { #claude-code }

使用 Claude Code CLI 将 GPUStack 注册为 Streamable HTTP MCP 服务器：

```bash
claude mcp add --transport http gpustack https://gpustack.example.com/mcp \
  --header "Authorization: Bearer gpustack_your_management_api_key"
```

如果使用未绑定固定组织的平台管理员密钥并希望将会话限定到特定组织，请额外添加 `--header "X-Organization-Id: <org-id>"`。

### Codex { #codex }

使用 Codex CLI 将 GPUStack 注册为 Streamable HTTP MCP 服务器（传入保存 API 密钥的环境变量**名称**）：

```bash
export GPUSTACK_API_KEY="gpustack_your_management_api_key"
codex mcp add gpustack \
  --url https://gpustack.example.com/mcp \
  --bearer-token-env-var GPUSTACK_API_KEY
```

或者，直接将服务器配置添加到 `~/.codex/config.toml`（或项目根目录下的 `.codex/config.toml`）：

```toml
[mcp_servers.gpustack]
url = "https://gpustack.example.com/mcp"
bearer_token_env_var = "GPUSTACK_API_KEY"
```

如果使用未绑定固定组织的平台管理员密钥并希望限定到特定组织，请在 `[mcp_servers.gpustack]` 下添加 `http_headers = { "X-Organization-Id" = "<org-id>" }`。

### Antigravity { #antigravity }

将 GPUStack 添加到 `~/.gemini/config/mcp_config.json`（或工作区级的 `.agents/mcp_config.json`，也可在界面中通过 **MCP Servers** > **Manage MCP Servers** > **View raw config** 或在 CLI 中运行 `/mcp` 打开配置文件）：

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

如果使用未绑定固定组织的平台管理员密钥并希望将会话限定到特定组织，请在 `headers` 中添加 `"X-Organization-Id": "<org-id>"`。

### 通用 Streamable HTTP MCP 客户端（Cursor、VS Code 等） { #generic-streamable-http-mcp-clients-cursor-vs-code-etc }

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

### 使用 `curl` 验证连通性 { #verify-connectivity-with-curl }

你可以直接通过 Streamable HTTP 测试认证并列出已授权的工具：

```bash
curl -sS https://gpustack.example.com/mcp \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

## 可用工具 { #available-tools }

`/mcp` 暴露了来自 GPUStack 助手工具集的 **30** 个只读工具。仅用于 Web 界面交互的工具（`ask_user_questions`、`propose_deployment`、`propose_benchmark` 和 `enable_capabilities`）不包含在 `/mcp` 中。

### 文档与配置 { #documentation-and-configuration }

| 工具 | 所需角色 | 说明 |
| --- | --- | --- |
| `search_docs` | 任意已认证用户 | 检索 GPUStack 内置的离线文档（`/help/`）。 |
| `read_doc` | 任意已认证用户 | 按路径位置或 `/help/` URL 读取离线文档章节（单次调用最多返回 6,144 字节）。 |
| `lookup_runtime_config` | 任意已认证用户 | 查询当前安装包中的静态运行时配置字段、环境变量与 CLI 参数定义（对敏感默认值脱敏，不暴露线上密钥）。 |
| `get_deployment_guide` | 任意已认证用户 | 按主题读取内置部署指南（`standard_deploy`、`pd_disaggregation`、`compatibility_rules`、`backend_parameters`）。 |

### 集群、资源与目录发现 { #cluster-resource-and-catalog-discovery }

| 工具 | 所需角色 | 说明 |
| --- | --- | --- |
| `get_resources` | 任意已认证用户 | 列出可见的集群、Worker 与 GPU 及其显存和分配详情。 |
| `inspect_cluster_context` | 任意已认证用户 | 单次调用汇总可部署集群、GPU、后端版本及可选的模型或 PD 上下文。组织成员可检索模型目录并指定可见集群，结果中不包含可部署集群或模型文件。请使用 `get_resources` 查看可见资源。 |
| `get_deployments` | 组织所有者 / 平台管理员 | 读取已部署模型及其实例状态。 |
| `get_model_config` | 组织所有者 / 平台管理员 | 读取模型部署的可编辑配置。 |
| `search_catalog` | 任意已认证用户 | 按模型名称、任务/能力关键词或类别检索或浏览模型目录。 |
| `get_catalog_specs` | 任意已认证用户 | 按 ID 读取模型目录条目的可部署规格。 |
| `get_inference_backends` | 任意已认证用户 | 列出可用的推理后端与版本。 |
| `resolve_pd_modes` | 任意已认证用户 | 解析指定集群和后端支持的预填充/解码分离模式与路由器。 |
| `get_cluster_topology` | 任意已认证用户 | 读取集群活跃的拓扑层级与汇聚域（gather domains）。 |
| `get_cache_services` | 组织所有者 / 平台管理员 | 列出共享 KV 缓存服务。 |
| `get_model_files` | 组织所有者 / 平台管理员 | 列出已缓存的模型文件及其所在位置。 |

### 部署、变更与性能测试规划 { #deployment-change-and-benchmark-planning }

所有规划类工具在 `/mcp` 上均以无状态只读模式运行：它们仅执行放置评估、差异计算和参数校验，不会发起写操作。

| 工具 | 所需角色 | 说明 |
| --- | --- | --- |
| `plan_deployment` | 组织所有者 / 平台管理员 | 规划并评估常规或 PD 分离部署，返回候选规格与静态放置预览。 |
| `evaluate_deployment` | 组织所有者 / 平台管理员 | 在目标集群上对指定部署规格执行静态兼容性与资源评估。 |
| `propose_model_change` | 组织所有者 / 平台管理员 | 预览模型更新（`config`）、扩缩容（`replicas`）、重启、删除或版本回滚（`revision`）的参数差异与放置预览，不执行实际变更。 |
| `get_benchmarks` | 组织所有者 / 平台管理员 | 列出性能测试、查看某次运行详情，或将某次运行与基线对比。 |
| `plan_benchmark` | 组织所有者 / 平台管理员 | 校验已就绪 LLM 的性能测试计划；省略负载参数时返回偏好澄清问题。 |

### 诊断、指标与请求链路追踪 { #diagnostics-metrics-and-request-tracing }

| 工具 | 所需角色 | 说明 |
| --- | --- | --- |
| `inspect_model_diagnostics` | 组织所有者 / 平台管理员 | 聚合模型状态、实例摘要、放置信息、有界日志、识别到的故障模式及可用指标。 |
| `inspect_model_instance` | 组织所有者 / 平台管理员 | 查看单个模型实例、其放置位置、所属模型及近期日志。 |
| `get_model_instance_logs` | 组织所有者 / 平台管理员 | 读取模型实例的有界日志摘录，支持按关键词或重启轮次过滤。 |
| `get_resource_metrics` | 任意已认证用户 | 汇总 Worker 或 GPU 设备的历史硬件指标。 |
| `get_model_metrics` | 组织所有者 / 平台管理员 | 汇总模型的历史推理运行时指标（TTFT、TPOT、延迟分位数、队列深度、KV 缓存、抢占与前缀缓存命中）。 |
| `lookup_request_traces` | 组织所有者 / 平台管理员 | 按完整的平台请求 ID、时间范围（默认 `24h`）、入口实例 `instance_id`、`http_status` 或 `min_duration_ms` 查找最多 10 条平台请求样本。最终执行结果请查看详情。 |
| `inspect_request_trace` | 组织所有者 / 平台管理员 | 通过 `trace_id`、`request_id` 或 Request Tracing URL 查看单条请求链路，拆解网关、代理、PD 路由器、排队、预填充与解码各阶段耗时。 |

三个读取实例日志的工具均支持 `log_round`，可选值为 `auto`（默认）、`current` 或 `previous`。

### 平台管理 { #platform-administration }

| 工具 | 所需角色 | 说明 |
| --- | --- | --- |
| `inspect_system_health` | 平台管理员 | 检查控制面健康状态：数据库探测延迟、Event Bus 队列饱和度、异常 Worker 与模型实例，以及日志/追踪能力配置状态。 |
| `query_system_logs` | 平台管理员 | 在配置 `GPUSTACK_LOG_QUERY_URL` 后，通过结构化过滤条件查询导出的平台日志（`gpustack.server`、`gpustack.worker`、`higress`、`gpustack.engine`）。详见[可观测性](../user-guide/observability.md#system-health-and-exported-log-queries)。 |
| `inspect_gpustack_source` | 平台管理员 | 按代码位置、报错文本或关键词查看白名单范围内 GPUStack 安装包源码的有界片段，用于定位异常堆栈；禁止访问宿主机任意文件。 |

## 相关文档 { #related-documentation }

- 使用 [Agent Skills 接入提示词](agent-skills.md#one-prompt-bootstrap)，通过 `/llms.txt` 发现 `/mcp`，在线阅读或在本地安装内置 Skill。
- [智能助手](../user-guide/assistant.md) — 使用内置 Web 界面智能助手与交互式确认卡片。
- [可观测性](../user-guide/observability.md) — 配置 Prometheus、Tempo 与 Loki（`GPUSTACK_LOG_QUERY_URL`）以支撑诊断工具。
