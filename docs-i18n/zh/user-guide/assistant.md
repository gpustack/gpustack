---
translation_status: translated
---

# 智能助手 { #assistant }

从 Web 界面顶部打开**智能助手**，即可查看集群资源、规划部署、排查故障或为运行中的模型设计压测。助手可以直接查询信息，涉及变更时会先展示确认卡片。

## 选择并测试助手模型 { #supported-models }

1. 打开**助手设置**，选择负责回答问题的模型。也可以在输入框下方切换模型。
2. 点击**测试工具调用**。GPUStack 会要求模型返回一次 `get_resources` 调用并验证响应，不会实际执行该工具。测试失败时，检查连接和模型的工具调用能力，或改用其他模型。
3. 保存设置，试着问“当前组织有哪些 GPU 可用？”

如果列表为空，请检查自己能否访问以下任一模型。

- 已部署且正在运行的 LLM，至少有一个就绪副本。部署时创建的专属路由须对你可见，且仅有一个活跃目标，未覆盖模型名称。
- 在支持的[模型提供商](model-provider-management.md)上配置的 LLM，例如 Claude、Gemini 或 OpenAI。使用外部服务前，请先了解[提供商可能收到哪些数据](#permissions-and-multi-tenancy)。

!!! note

    - 仅组织所有者和平台管理员可以直接选择模型提供商；组织成员可使用可见的已部署 LLM。
    - 限制模型范围的 API 密钥（设置了 `allowed_model_names`）不能直接调用模型提供商。
    - 提供商连接遵循 `GPUSTACK_PROVIDER_TEST_EGRESS_ALLOWLIST` 限制。详见[环境变量](../environment-variables.md#authentication-security)。

## 尝试部署、排障与压测 { #capabilities-and-modes }

默认的 `auto` 模式会根据你的消息和当前页面选择工具。可以将下列示例中的集群和模型替换为自己的资源。如果助手询问偏好，可以选择选项或自行输入。

| 任务 | 示例提问 |
| --- | --- |
| 部署（`deploy`） | “在[模型目录](model-catalog.md)里查找 Qwen3-8B。能在 lab 集群用一张 GPU 部署一个副本吗？列出推理后端、预计显存占用和候选 GPU。” |
| 排障（`troubleshoot`） | “这个实例重启后启动失败了。对比本次和上一次的启动日志，找出导致失败的报错，并给出改动最小的修复建议。” |
| 压测（`optimize`） | “为当前模型设计一次基线压测，并发 4，输入 512 个 token，输出 128 个 token。完成后与上一次相同负载的结果对比 p95 首 token 延迟和每秒输出 token 数。” |

助手回复时，相邻的工具调用共用一行进度。展开后可以查看每一步的结果和工具名。读取日志时，如果有实例和启动轮次信息，也会一并显示。尚未解决的异常直接显示在进度行中。重试成功后，展开仍可查看重试次数和首次错误。

## 上下文、提及与附件 { #context-mentions-and-attachments }

可以先打开相关部署、实例、Worker、性能测试或体验中心页面，再针对当前资源提问。输入 `/` 可在一次请求中提及最多 **3** 个部署、Worker 或模型目录条目。还可以附上实例日志片段、文本文件和链接。

使用支持视觉的模型时，每条用户消息最多可附加 **4** 张图片（`png`、`jpeg`、`webp` 或 `gif`）。每张图片的 base64 Data URI 最长 **2,800,000 个字符**。每次请求中所有图片的 Data URI 合计不能超过 **11,200,000 个字符**，包括当前上下文窗口之外的历史消息。

`/v2/assistant/chat` 和 `/v2/assistant/chat/stream` 每次请求最多接受 **100 条消息**，请求体上限为 **32 MiB**。

## 审阅并应用方案 { #confirmation-cards-and-safety }

助手可以为部署、更新、扩缩容、重启、删除、回滚或压测生成确认卡片。在对话中回复“同意”不会提交变更。

1. **审阅卡片。** 核对目标组织、资源、配置差异和可能的服务中断。放置预览只估算内存、显存和候选 GPU，不会预留资源。压测会发送真实请求，可能影响线上推理。
2. **修改方案。** 对于可编辑的卡片，修改 JSON 后点击**应用并检查**，重新检查资源和兼容性。这一步只更新预览。如果字段被锁定或模型已发生变化，请让助手重新生成方案。
3. **在卡片上确认。** 提交前检查最终差异和可能出现的预填充/解码（PD）启动计划。保存启动参数后，现有实例可能仍沿用旧配置。如果卡片提供**保存并重启**，请在能接受中断时再选择。
4. **检查结果。** 查看启动日志，检查每个副本或 PD 角色是否就绪，再到体验中心发送一条简短的推理请求。压测结束后，在相同负载下比较指标。提交超时时先检查资源现状，再决定是否重试。

## 权限与数据发送范围 { #permissions-and-multi-tenancy }

每次智能助手请求及工具调用都在调用者已认证的身份与当前组织（`TenantContext`）下执行，不会绕过 GPUStack 的基于角色的访问控制：

| 角色 | 智能助手可执行的操作 |
| --- | --- |
| **组织成员** | 可检索离线文档、查询静态运行时配置，查看可见的集群、Worker、GPU、硬件指标、模型目录条目和推理后端。无法生成确认卡片。 |
| **组织所有者** | 拥有组织成员的全部权限，还可在所属组织内查看部署、实例及其日志、模型配置、运行时指标、请求链路追踪、缓存服务、模型文件和性能测试，评估部署放置，生成部署、模型变更、回滚和性能测试确认卡片。 |
| **平台管理员** | 在跨组织范围内拥有组织所有者的全部权限，此外还可进行平台级诊断：检查控制面健康状态（`GET /v2/system/health`）、查询已导出的系统日志（配置 `GPUSTACK_LOG_QUERY_URL` 后的 `GET /v2/system/logs`），以及查看白名单范围内的 GPUStack 源码片段以定位异常堆栈。 |

!!! warning "所选模型可能收到哪些数据"

    选择外部提供商时，你的消息、近期对话、附件（包括文件内容、图片和日志片段）、页面上下文、提及的资源、工具定义和工具结果都可能发送给提供商。根据你的权限和任务，结果可能包含资源名称、部署配置、日志、指标、请求链路或源码片段。即使只做查询，也可能在确认变更前发送这些数据。

    GPUStack 会遮蔽诊断输出和配置默认值中部分可识别的敏感信息，仍可能有遗漏。发送前请移除凭据和隐私数据，并选择获准处理相关数据的模型。

## 外部 AI Agent { #external-ai-agents }

如果你希望将外部编程或运维 Agent（如 Claude Code、Cursor 或 OpenClaw）直接接入 GPUStack，而不依赖内置的 Web 界面智能助手，请参阅：

- [MCP 服务器](../integrations/mcp-server.md)：了解 GPUStack 的只读 Streamable HTTP `/mcp` 端点。
- 通过 [Agent Skills 接入提示词](../integrations/agent-skills.md#one-prompt-bootstrap) 引导外部 Agent 读取 `/llms.txt`，在线阅读或在本地安装 `gpustack-model-management`。

## 进阶 API 参考 { #api-endpoints }

调用 `/v2/assistant` 需要已登录的会话或具有 `management` 权限的 API 密钥。列出、测试或使用已部署模型对话还会访问 `/v1`，因此同一密钥还需具备 `inference` 权限。`*` 包含这两种权限。仅有 `management` 权限的密钥在符合上述限制时仍可直接使用模型提供商。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/v2/assistant/models` | 列出调用者可用的已部署 LLM 与符合条件的模型提供商 LLM。 |
| `GET` | `/v2/assistant/mentions` | 搜索可提及的部署、Worker 与目录条目（支持可选查询参数 `q`）。 |
| `POST` | `/v2/assistant/test` | 验证连通性和工具调用格式，不执行工具。成功时返回 `204 No Content`。 |
| `POST` | `/v2/assistant/chat` | 发送非流式对话轮次，返回回复消息、信息来源、澄清问题以及已准备的操作卡片。 |
| `POST` | `/v2/assistant/chat/stream` | 通过 Server-Sent Events（`text/event-stream`）发送流式对话轮次，增量推送 `text`、工具进度、`done` 与 `error` 事件。 |

`/v2/assistant/chat` 与 `/v2/assistant/chat/stream` 的主要请求参数：

- `selection`：目标模型（`{"source": "deployment", "model_id": <id>, "model": "<route-name>"}` 或 `{"source": "provider", "provider_id": <id>, "model": "<model-name>"}`）。
- `mode`：可选路由模式（`auto`、`deploy`、`troubleshoot` 或 `optimize`）。
- `locale`：可选回复语言提示（例如 `en-US`、`zh-CN`、`ja-JP`、`ru-RU`、`tr-TR`）。
- `context_messages`：对话窗口保留的最近消息条数（默认 `10`，范围 `1`–`100`）。
- `max_tool_rounds`：单轮对话最大工具调用轮数（默认 `30`，范围 `1`–`50`）。
