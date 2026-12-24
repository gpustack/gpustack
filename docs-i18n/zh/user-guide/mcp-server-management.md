---
translation_status: translated
---

# MCP 服务管理 { #mcp-server-management }

GPUStack 支持注册外部 MCP（Model Context Protocol）服务，并通过网关对外暴露。每个服务都会获得固定路径、GPUStack API key 鉴权，以及由平台托管的上游凭证，因此客户端无需知道上游地址或密钥。

## 创建 MCP 服务 { #create-an-mcp-server }

1. 进入 `Models` 中的 `MCP Servers`。
2. 点击 `Add MCP Server`。
3. 填写 `Name` 和 `Slug`。Slug 会成为 `/mcp/default/` 下的公开 URL 段，创建后不可修改。
4. 填写上游 `Endpoint`（仅支持 `http` 或 `https`）。`Transport` 为 Streamable HTTP：v1 仅支持 Streamable HTTP，不支持 SSE。使用 SSE 传输创建、更新或测试服务会被拒绝。
5. 当上游 MCP 路径与公开路径不同时，可按需设置 `Upstream Path`。
6. 可按需配置 `Upstream Authentication`（bearer、basic 或自定义 Header）。网关会在每个请求中注入这些凭证。
7. 点击 `Test Connection`，在保存前对端点执行 `initialize` 和 `tools/list`。
8. 点击 `Save`。

网关资源写入完成后，服务状态会变为 `Ready`。打开详情页时会实时从上游加载工具列表，工具列表不会落库。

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

## 客户端配置 { #client-configuration }

详情页提供 Claude、Codex 和 Cursor 的可直接粘贴配置。所有配置都使用 API key 占位符，请替换为你自己的 GPUStack API key。上游凭证不会出现在配置中，因为它由网关注入。

所有配置均为 Streamable HTTP，因为 v1 仅支持 Streamable HTTP，不支持 SSE。

## 安全说明 { #security-notes }

- 上游凭证在所有 API 响应中都会打码。更新时，打码值（`********`）表示保持已保存的值不变。
- 工具发现由控制面发起，而不是网关。目标地址必须能从 Server 访问。
- 工具发现会拒绝 loopback、link-local（含云 metadata）、多播、保留地址以及未列入允许范围的私网地址。如需注册私网中的 MCP 服务，请将其 CIDR 列入 `GPUSTACK_MCP_ALLOW_PRIVATE_CIDRS`。
- 发现响应限制为 1 MB 和 500 个工具，超时 15 秒，内存缓存 30 秒。
- 授权根据请求路径（`/mcp/{owner_name}/{slug}`）识别 MCP 服务器，该路径由网关在认证之前得出；不对应任何在线服务器的路径会被拒绝。没有任何请求头用于指定服务器，因此客户端伪造的同名头永远不会被信任。
