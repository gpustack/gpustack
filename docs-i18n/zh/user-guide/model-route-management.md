---
translation_status: translated
---

# 模型路由管理 { #model-route-management }

GPUStack 提供模型路由管理能力。通过模型路由，可以实现模型别名、流量分配、容灾，以及公共模型和私有模型的统一入口。

## 创建路由 { #create-route }

1. 进入 `Routes` 页面。
2. 单击 `Add Route`。
3. 填写路由 `Name`，作为对外服务的模型名称。
4. 选择一个或多个 `Route Targets`。
5. 单击 `Save` 按钮。

## 管理路由目标 { #manage-route-targets }

1. 进入 `Routes` 页面。
2. 展开要管理目标的模型路由。
3. 对不再保留的目标，单击其 `Operations` 列中的 `Delete` 按钮。
4. 单击 `Operations` 列中的 `Edit` 按钮。在编辑路由页面中，为模型路由添加或移除目标，或调整目标的流量权重。
5. 在编辑路由页面中，为此路由选择或清除回退路由目标。

## 负载均衡 { #load-balancing }

模型路由包含多个目标时，GPUStack 网关侧的 LB 插件会决定每个请求由哪个目标处理。路由行为由路由配置推导：目标权重与已启用的策略插件（Session Affinity、Least Inflight Request、Decision Service Routing）共同决定路由上显示的 `Route By` 模式。

### Route By { #route-by }

路由列表中的 `Route By` 列显示请求在路由目标间的分配方式。它由 GPUStack 在每次路由变更时，根据配置中的目标权重和已启用策略插件计算得出，绝不是客户端输入。

| Route By | 配置形式 | 路由行为 |
| --- | --- | --- |
| `Target Weight` | 每个目标的权重均大于 0 | 按权重在目标间分配流量；每个目标的权重必须大于 0 |
| `Policy` | 无权重，且路由至少启用了一个策略插件（Session Affinity、Least Inflight Request、Decision Service Routing） | 由启用的策略插件选择目标 |
| *（轮询）* | 所有目标都没有权重，且未启用策略 | 在目标间轮询 |

说明：

- 权重与策略互斥：要么每个目标都有权重，要么所有目标都没有权重。混合配置会使路由不可用，请将每个目标权重都设置为大于 0，或全部设置为 0。
- 回退目标永远不作为候选目标，其权重在推导模式时会被忽略。
- 此模式描述配置形式，而非实时实例健康状态；即使实例停机，全部目标均配置权重的路由仍显示 `Target Weight`。

### 策略插件 { #policy-plugins }

策略插件参与 `Policy` 路由：每个插件为各目标返回一个分数，网关选择加权总分最高的目标。每个插件的 `Weight`（正数，允许小数）决定其在总分中的占比；未设置时使用插件的内置默认值。

#### 会话亲和性 { #session-affinity }

将同一会话的请求路由到同一目标，保持提示词缓存热度。会话通过有序键链识别。

- `Session Keys (Ordered, First Match Wins)`——按顺序排列的键来源链，首个产生值的来源生效。每个条目可以是请求 `Header`（例如 `session-id`）或 `Body Key`（例如 `prompt_cache_key`）。启用会话亲和性时，至少需要一个会话键。

默认情况下，网关只在路径以 `/responses` 或 `/messages` 结尾时检查请求体中的键。对于 `/v1/chat/completions`，仅设置 `prompt_cache_key` 无法让同一会话的请求持续路由到同一目标。请在同一会话的每次请求中发送相同的 `session-id` 请求头。默认键链已包含此请求头。如果自定义键链中没有此键，请将 `session-id` 作为 `Header` 添加。

如果客户端只能发送 `prompt_cache_key`，可在路由 API 请求的 `plugins["session-affinity"]` 中将 `enableOnPathSuffix` 设为 `["/responses", "/messages", "/v1/chat/completions"]`。这样既保留了默认后缀，也支持聊天补全请求。提交此配置段会替换已保存的配置，因此请发送包含 `sessionKeys` 的完整配置段，并确保键链包含作为 `Body Key` 的 `prompt_cache_key`。网关在检查请求体中的键时会缓冲一份请求体副本。

#### 最少在途请求 { #least-inflight-request }

根据各目标正在处理的请求数评分，优先将请求路由到在途请求最少的目标。

同时启用 Session Affinity 和 Least Inflight Request 时，会话亲和性奖励会话当前绑定的目标，而最少在途请求策略奖励空闲目标。只有最少在途请求插件的投票差距超过亲和性插件时，会话才会迁离原目标；默认权重下，这在包含 2–3 个目标的路由中很容易发生，而在包含 5 个及以上目标的路由中不会发生。可以调整插件的 `Weight` 改变这一平衡；具体数值和示例参见[使用 LB 策略进行路由](../tutorials/routing-with-lb-policies.md)。

#### 决策服务路由 { #decision-service-routing }

按任务难度对目标评分：每个请求会被截断，并附带模型选择问题发送到兼容 Jev 的决策服务——即 `Model` - `Provider` 页面中的外部 `TypeSafe Decision Service (Jev)` 提供商，或本地部署的决策模型（参见[使用决策模型](../using-models/using-decision-models.md)）——其回答会转换为加权投票。决策失败、超时或收到非 2xx 响应时，会静默回退到其他插件。

设置项：

- `Decision Service`——决策服务来源（必填）：外部 TypeSafe 提供商，或本地部署的决策模型（`decision` 类别中处于运行状态的部署）。两者互斥，只能选择其一。
- `Decision Model`——发起询问的决策引擎，由所选来源自动推导：外部提供商取所选引擎（如 `jev-latest`，读取自该提供商缓存的引擎），本地部署取部署名称。未设置或值无效时，跳过决策路由，请求回退到其他插件。
- `Instructions`——发送给决策服务的模型选择问题的附加指导。
- `Model Criteria`——模型名称 → 能力描述：决策服务选择模型的依据。至少需要一条标准，可从路由目标生成条目。
- `Weight`——与其他策略组合时，在加权总分中的贡献权重；未设置时使用内置默认值（10）。

小模型与大模型之间路由的完整示例，参见[使用 LB 策略进行路由](../tutorials/routing-with-lb-policies.md)。

### 目标分组 { #target-groups }

目标分组在权重或策略插件生效之前，按请求收窄路由的候选目标池。每个目标携带一个 `groups` 列表（所属分组名），路由的 LB 插件配置在 `plugins.lb.groups` 下以有序的 `{name, match}` 条目列表定义这些分组：

- `name`——目标加入分组时使用的名字；小写 DNS 标签风格（`a-z`、`0-9`、`-`，以字母开头，最多 63 个字符），在路由内唯一。
- `match`——各条件按 AND 组合；第一个所有条件都满足的分组胜出，只有列出其名字的目标保留为候选。条件包括：
    - `headers[]`——请求头 `name`，带 `exact` 或 `prefix` 二者之一。
    - `context_length`——请求体长度（字节）位于 `min` / `max` 之内。无法测量的边界永不匹配，请求因此留在完整候选池。
    - `context_tokens`——请求的**估算** prompt token 数位于 `min` / `max` 之内：由网关的代理路由器对请求文本做真实分词统计，而不是按字节折算。路由器未测量的请求两个边界都不匹配。与 `context_length` 互斥（插件只按字节求值并丢弃 token 边界）；需要支持该条件的 LB 插件版本以及 `gpustack-generic-proxy-router` 1.3.0 及以上。路由器默认即测量，无需额外开启任何网关配置。
    - `has_image`——`true` / `false`：请求是否携带图片内容部分。`false` 是一个真实的条件（“该池不支持视觉”），不是“未设置”。与 `context_tokens` 要求相同的插件版本。
    - 空的 `match` 是兜底：所有请求都收窄到该分组的成员。

`match.model` 不受支持，会返回 422——一条路由只服务一个模型名，按请求的模型名分组没有可区分的场景。

没有任何分组匹配的请求由完整的候选目标池处理，无论目标是否分组。一个目标可以属于多个分组。回退目标从不参与分组。在 LB 路由上，`fallback_status_codes` 只用来把目标标记为回退层候选——状态码本身不会被比对；无论命中哪个分组，回退层只在主层耗尽或其预算用尽后才会进入（见重选预算）。

名字在路由渲染时解析：目标列出了路由未定义的名字时，该目标只留在完整候选池；没有任何目标引用的定义会被丢弃（服务端日志给出告警）。典型用法是把某一类流量（租户请求头、长上下文请求）固定到特定目标，其余流量保持加权分配。

### 重选预算 { #re-selection-budget }

当某次派发以可重定向的状态码失败时，请求重新进入路由，由 LB 插件把请求转移到**另一个**候选。两层各有一个预算：

- `plugins.lb.max_reselections`：请求最多可以被转移到另一个**主层**候选多少次。未设置表示自适应默认值：在**没有** fallback 层的路由上，主候选池会在可重试失败时逐一耗尽了——每个 cluster 一次重选——让瞬时故障（扩容时实例已进入配置但其 cluster 尚未在 Envoy 生效、滚动发布中途死亡的端点）被健康副本吸收，而不是把 503 暴露给客户端；在**有** fallback 层的路由上，未设置即为 0：首次失败直接进入该层，这正是配置它所要求的语义。
- `plugins.lb.fallback_max_reselections`：进入 fallback 层后，最多可以再转移到另一个 **fallback 层**候选多少次。未设置渲染为 0：fallback 层的第一个目标就是整次尝试。

它们统计的是重选次数而不是重试次数：同一个 cluster 永远不会被派发两次，因此三个 cluster 的池无论预算多大都最多尝试三次。显式的 `max_reselections: 0` 即使在没有 fallback 层的路由上也会关闭主层重选——首次失败直接到达客户端（或 fallback 层）。两层预算独立计算——主层预算是否用尽不影响能否到达 fallback 目标。两层都耗尽时，LB 插件当场返回 `no_candidate` 503，不再产生重定向。

什么算可重试取决于池：没有 fallback 层的路由只在 `503` 上重新进入——即请求从未到达引擎时 Envoy 产生的状态码（找不到 cluster、连接失败、没有健康上游）。其他任何错误——超长 prompt 的 `400`、引擎的 `500`、提供方的 `401` 或 `429`——都在首次尝试后原样到达客户端。由于该匹配器无法区分上游返回的 `503` 与合成的 `503`，默认耗尽池只对全部为 GPUStack 管理实例的池启用：在那里 `503` 意味着引擎不可用，切到健康副本正是正确答案。提供方候选的 `503` 是真实的卸流应答，往往还带有应当遵守的 `Retry-After` 提示，因此包含提供方的池保持显式启用：手动设置 `max_reselections` 才会对它执行耗尽重选。有 fallback 层的路由保留更宽的 4xx/5xx 触发条件，因为进入该层正是对这些失败的回应。单 cluster 路由无论预算多大都不会安装重定向策略：请求无处可移。

fallback 目标（`fallback_status_codes`）构成路由 LB 候选池的 fallback 层：它们不参与正常流量分配，只有在主层耗尽或其预算用尽后才会被进入。
## 授权路由访问 { #authorize-route-access }

1. 进入 `Routes` 页面。
2. 找到要修改授权设置的路由。
3. 单击 `Operations` 列中的 `Access Settings` 按钮。
4. 根据需要更改 `Access Scope`。
5. 对于 `Allowed Users` 范围，选择要授权访问此路由的用户，单击 `>` 确认。
6. 单击 `Save` 按钮。

## 编辑路由 { #edit-route }

1. 进入 `Routes` 页面。
2. 找到要编辑的路由。
3. 单击 `Operations` 列中的 `Edit` 按钮。
4. 根据需要修改名称、模型类别、描述和路由目标。
5. 单击 `Save` 按钮。

## 删除路由 { #delete-route }

1. 进入 `Routes` 页面。
2. 找到要删除的路由。
3. 单击 `Operations` 列中的 `Delete` 按钮。
4. 确认删除。
