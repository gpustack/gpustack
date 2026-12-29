---
translation_status: translated
---

# MCP 服务管理 { #mcp-server-management }

GPUStack 支持注册外部 MCP（Model Context Protocol）服务，并通过网关对外暴露。每个服务都会获得固定路径、GPUStack API key 鉴权，以及由平台托管的上游凭证，因此客户端无需知道上游地址或密钥。

## 创建 MCP 服务 { #create-an-mcp-server }

1. 进入 `Models` 中的 `MCP Servers`。
2. 点击 `Add MCP Server`。
3. 填写 `Name` 和 `Slug`。Slug 会成为 `/mcp/default/` 下的公开 URL 段，创建后不可修改。
4. 填写上游 `Endpoint`（仅支持 `http` 或 `https`）。`Transport` 为 Streamable HTTP，这是 v1 唯一支持的传输方式；HTTP+SSE 的服务无法注册。
5. 当上游 MCP 路径与公开路径不同时，可按需设置 `Upstream Path`。
6. 可按需配置 `Upstream Authentication`（bearer、basic 或自定义 Header）。网关会在每个请求中注入这些凭证。
7. 点击 `Test Connection`，在保存前对端点执行 `initialize` 和 `tools/list`。
8. 点击 `Save`。

网关资源写入完成后，服务状态会变为 `Ready`。详情页展示的是服务已保存的工具目录。点击 `Sync` 会从上游拉取 `tools/list` 并合并进来：新工具默认启用，schema 有变化的工具会刷新快照，上游不再提供的工具会被标记为禁用而不是删除。

## 路径 { #path }

每个服务都可通过 `/mcp/{owner_name}/{slug}` 访问。v1 中所有者固定为 default org，因此路径为 `/mcp/default/{slug}`。Slug 需匹配 `^[a-z][a-z0-9-]{0,62}$`，并在组织内唯一。要修改路径，只能删除后重新创建。

## 访问控制 { #access-control }

访问策略与模型路由一致：

| 策略 | 行为 |
| --- | --- |
| `Authenticated` | 任何已认证的 GPUStack 用户都可以调用该服务。default org 默认使用此策略。 |
| `Allowed Principals` | 仅被授权的用户、用户组或组织可以调用。 |
| `Public` | 任何能访问网关的人无需认证即可调用。UI 在选择前会二次确认。 |

管理操作（创建、编辑、删除、访问控制）需要组织 OWNER 角色或平台管理员权限。组织成员可以查看服务、浏览工具并复制客户端配置。

## 成员视图 { #member-view }

组织成员有一个面向用户的 `MCP Servers` 页面，其中列出他们可以调用的服务：所有启用的、访问策略为 `Authenticated` 或 `Public` 的服务，以及授权给该用户、其所属用户组或其组织的 `Allowed Principals` 服务。已禁用的服务和未授权的服务不会出现。

管理操作（创建、编辑、删除、访问控制）仍在 `Gateway` 下的 `MCP Servers` 中，需要组织 OWNER 角色或平台管理员权限。

## 内置 Helper { #built-in-helper }

GPUStack 以内置 MCP 服务的形式自带只读智能助手 `GPUStack Helper`（slug 为 `gpustack-helper`）。它与你注册的服务并列展示，可通过 `/mcp/default/gpustack-helper` 访问，也可通过 `/mcp-hub` 以 `gpustack-helper___{tool}` 的形式调用。它遵循服务提供方的规则，但有两点不同：

- 它的工具由平台写入工具目录，不可编辑；目录列出当前 GPUStack 版本内置的工具，其中文档与集群巡检工具对所有已认证用户开放，部署类工具面向组织 OWNER，系统类工具面向平台管理员。
- 授权是委托的（delegated）。网关不会为 Helper 注入上游凭证，也不会剥离你的凭证：每个请求都带着调用者自己的 API key 或会话到达智能助手，由智能助手按其在 `/mcp` 端点上完全相同的方式鉴权。Hub 列出 Helper 的工具时也遵循同一规则，因此调用者只会看到自己角色可用的工具。

与 `/mcp` 一样，Helper 要求 API key 具有 `management` 权限范围；仅有 `mcp` 权限范围的 key 在 Hub 中看不到它的工具。

## 客户端配置 { #client-configuration }

详情页提供 Claude、Codex 和 Cursor 的可直接粘贴配置。所有配置都使用 API key 占位符，请替换为你自己的 GPUStack API key。上游凭证不会出现在配置中，因为它由网关注入。

所有配置均为 Streamable HTTP，这是 v1 唯一支持的传输方式。

## 安全说明 { #security-notes }

- 上游凭证在所有 API 响应中都会打码。更新时，打码值（`********`）表示保持已保存的值不变。
- 内置 Helper 没有需要注入的上游凭证：网关会把调用者自己的凭证透传给它，由智能助手负责鉴权，因此用你的 key 发起的调用只拥有你的权限，不会更多。
- 工具发现由控制面发起，而不是网关。目标地址必须能从 Server 访问。
- 工具发现会拒绝 loopback、link-local 和云 metadata 地址段（包括各云厂商非 link-local 的 metadata 地址）、未指定地址和多播地址。私网地址可以访问，因此集群内的 MCP 服务无需额外配置。
- 发现响应限制为 1 MB 和 500 个工具，超时 15 秒。不做任何缓存：连接测试或同步总会直接联系上游。
- 授权根据请求路径（`/mcp/{owner_name}/{slug}`）识别 MCP 服务器，该路径由网关在认证之前得出；不对应任何在线服务器的路径会被拒绝。没有任何请求头用于指定服务器，因此客户端伪造的同名头永远不会被信任。
