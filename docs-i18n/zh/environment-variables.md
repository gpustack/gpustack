---
translation_status: translated
---

# 环境变量 { #environment-variables }

GPUStack 支持通过多种环境变量进行配置。

大多数命令行参数也可通过带有 `GPUSTACK_` 前缀的全大写环境变量设置（例如，可通过 `GPUSTACK_DATA_DIR` 设置 `--data-dir`）。

可设置为环境变量的命令行参数完整列表，请参阅 [CLI 参考](cli-reference/start.md#available-environment-variables)，本文不再重复说明。

### 优先级顺序 { #priority-order }

配置值按以下优先级应用（从高到低）：

1. 命令行参数
2. 环境变量
3. 配置文件
4. 在设置页保存且已生效的值（仅限支持的选项）
5. 默认值

这意味着命令行参数始终覆盖环境变量，环境变量则覆盖配置文件中的值。

### 常规与排障 { #general-and-troubleshooting }

平台管理员可打开 **设置 → 常规与排障**。部署时显式指定的选项优先，页面上对应的选项只读。移除部署配置后，如有已暂停的设置，核对并重新保存后才会生效。

- **Server 外部访问地址**（`GPUSTACK_SERVER_EXTERNAL_URL`）。填写登录回调和集群访问使用的 HTTPS 基址。保存或清空地址后，请重启**所有 Server**。
- **系统默认镜像仓库**（`GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY`）。填写不带协议的仓库地址，例如 `registry.example.com:5000/team`。Worker 在注册时获取默认仓库。已有 Worker 需重启，后续部署才会使用新仓库。集群指定的仓库优先。
- **Server 日志级别**（部署时用 `GPUSTACK_DEBUG` 控制调试模式）。每台 Server 每 5 秒检查一次 GPUStack 应用日志级别的变化。`DEBUG` 和 `TRACE` 对应调试模式，关闭后恢复 `INFO`。Worker 日志不受影响。

点击 **检查更新** 可手动检查 GPUStack 版本。还可在同一页面管理模型库、内置后端、社区后端、内置 Router 和 KV 缓存供应商的更新源。

## GPUStack 核心环境变量 { #gpustack-core-environment-variables }

这些环境变量通常用于集成第三方服务。

**适用对象**列表示应在何处设置环境变量：

- **Server** - 适用于 GPUStack Server。
- **Worker** - 适用于 GPUStack Worker。
- **模型** - 适用于模型部署配置。

### 代理配置 { #proxy-configuration }

| <div style="width:100px">变量</div> | 说明                                                                                                                 | 默认值 | 适用对象      |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------- | --------------- |
| `HTTP_PROXY`                            | HTTP 代理 URL，例如 `http://proxy-server:port`。                                                                            | (empty) | Server & Worker |
| `HTTPS_PROXY`                           | HTTPS 代理 URL，例如 `https://proxy-server:port`。                                                                          | (empty) | Server & Worker |
| `NO_PROXY`                              | 不经过代理的主机列表，以逗号分隔。例如 `127.0.0.1,10.0.0.0/8,192.168.0.0/16,172.16.0.0/16,localhost,cluster.local`。 | (empty) | Server & Worker |

### Hugging Face Hub { #hugging-face-hub }

| <div style="width:100px">变量</div> | 说明                                              | 默认值 | 适用对象      |
| --------------------------------------- | -------------------------------------------------------- | ------- | --------------- |
| `HF_ENDPOINT`                           | Hugging Face Hub 端点，例如 `https://hf-mirror.com`。 | (empty) | Server & Worker |
| `HF_TOKEN`                              | Hugging Face Hub 访问 Token。                           | (empty) | Server & Worker |

### 调试 { #debugging }

| 变量 | 说明 | 默认值 | 适用范围 |
| --- | --- | --- | --- |
| `GPUSTACK_DEBUG_ENABLE_TRACEMALLOC` | 启动时启用 Python 内存分配追踪。独立于 `--debug`；追踪会增加 CPU 和内存开销。修改后需要重启 GPUStack。 | `false` | Server 和 Worker |

### 服务端垃圾回收 { #server-garbage-collection }

| 变量 | 说明 | 默认值 | 适用范围 |
| --- | --- | --- | --- |
| `GPUSTACK_SERVER_GC_THRESHOLD2` | 服务端调用 `gc.set_threshold()` 设置 Python 第 2 代垃圾回收阈值，取值为正整数。值无效时，服务端记录警告并保留原有阈值。 | 未设置（沿用 Python 当前阈值） | Server |

调高阈值（例如设为 `500`）可以降低完整垃圾回收的频率，但可能增加内存占用。设置或移除变量后，请重启服务端，并通过[服务端指标](user-guide/observability.md#server-metrics)观察完整回收的停顿和内存占用。

### 内置 Prometheus { #built-in-prometheus }

| 变量 | 说明 | 默认值 | 适用对象 |
| --- | --- | --- | --- |
| `GPUSTACK_BUILTIN_PROMETHEUS_RETENTION_TIME` | 指标最长保留时间，例如 `90d`（`--storage.tsdb.retention.time`）。 | (empty) | Server |
| `GPUSTACK_BUILTIN_PROMETHEUS_RETENTION_SIZE` | 指标存储空间上限，例如 `80GB`（`--storage.tsdb.retention.size`）。 | (empty) | Server |

在 Server 容器上设置这些变量后重启容器。留空时不传递对应参数。如果同时设置两个上限，Prometheus 会按先达到的上限清理数据。请为预写日志和临时文件预留磁盘空间。

### 数据库配置 { #database-configuration }

| 变量                   | 说明                                  | 默认值 | 适用对象 |
| -------------------------- | -------------------------------------------- | ------- | ---------- |
| `GPUSTACK_DB_ECHO`         | 启用数据库查询日志。               | `false` | Server     |
| `GPUSTACK_DB_POOL_SIZE`    | 数据库连接池大小。               | `30`    | Server     |
| `GPUSTACK_DB_MAX_OVERFLOW` | 数据库连接池最大溢出连接数。       | `20`    | Server     |
| `GPUSTACK_DB_POOL_TIMEOUT` | 数据库连接池超时时间，单位为秒。 | `30`    | Server     |
| `GPUSTACK_DB_POOL_RECYCLE` | 数据库连接回收时间，单位为秒。 | `1800`  | Server     |
| `GPUSTACK_DB_IDLE_IN_TRANSACTION_SESSION_TIMEOUT_SECONDS` | PostgreSQL 的 `idle_in_transaction_session_timeout`（秒）。终止开启事务后长时间空闲的会话，防止泄漏的会话耗尽连接池；正在执行的查询不受影响。`0` 表示禁用。非 PostgreSQL 数据库忽略此项。 | `28800` | Server |
| `GPUSTACK_DATA_MIGRATION` | 设为 `true` 时，启动时迁移数据目录中旧版内置 SQLite 数据库。参见[迁移](migration.md)。 | `false` | Server |

### 网络配置 { #network-configuration }

| 变量                                       | 说明                                                                                                                                                  | 默认值 | 适用对象      |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------- | --------------- |
| `GPUSTACK_PROXY_TIMEOUT_SECONDS`               | 代理推理请求的绝对最长时限，单位为秒。                                                                                                 | `1800`  | Server & Worker |
| `GPUSTACK_LOG_STREAM_TIMEOUT_SECONDS` | 实时日志请求到 Worker 的总时长上限（秒），适用于模型实例、Benchmark 和 KV Cache。设为 `0` 可取消总时长上限；长时间无输出的空闲日志流仍受 `GPUSTACK_PROXY_TIMEOUT_SECONDS`（默认 `1800`）空闲超时限制。 | `GPUSTACK_PROXY_TIMEOUT_SECONDS` (默认为 `1800`) | Server |
| `GPUSTACK_PROXY_TTFT_TIMEOUT_SECONDS`          | 等待流式响应首个数据块的兜底超时时间，单位为秒。由于包含排队和预填充阶段，应设置得足够宽裕。                             | `300`   | Server & Worker |
| `GPUSTACK_PROXY_STREAM_IDLE_TIMEOUT_SECONDS`   | 流式响应开始后，数据块之间允许的最长间隔，单位为秒。不适用于非流式响应，因为其响应体仅在结束时返回。部分后端在生成长工具调用参数期间不会输出任何数据，因此该值不宜过小；设为 `0` 可关闭此检查，仅保留 `GPUSTACK_PROXY_TIMEOUT_SECONDS` 总超时。 | `300`  | Server & Worker |
| `GPUSTACK_PROXY_UPSTREAM_IDLE_TIMEOUT_SECONDS` | Higress 上游连接池的空闲超时时间，单位为秒。与请求持续时间无关：它回收空闲连接，不限制单个请求的时长。        | `3`     | Server          |
| `GPUSTACK_TUNNEL_COALESCE_MS` | Worker 转发隧道会话的响应后、读取下一个数据块前的等待时间，单位为毫秒，使连续到达的数据块合并为一条隧道消息。流式响应每批最多增加相应的延迟；空闲之后的首个数据块不会被延迟。仅适用于隧道代理模式的 Worker。设为 `0` 可禁用。 | `5` | Worker |
| `GPUSTACK_TCP_CONNECTOR_LIMIT`                 | HTTP 客户端 TCP 连接器的连接数限制。                                                                                                                             | `1000`  | Server & Worker |
| `GPUSTACK_SKIP_RESERVE_EPHEMERAL_PORTS` | 启动时不再将 GPUStack 配置的端口范围写入 `/proc/sys/net/ipv4/ip_local_reserved_ports`。适用于主机已自行管理端口保留，或保留这些范围会耗尽临时端口池的情况。 | `false` | Worker |

### Server 缓存配置 { #server-cache-configuration }

| 变量                            | 说明                  | 默认值 | 适用对象 |
| ----------------------------------- | ---------------------------- | ------- | ---------- |
| `GPUSTACK_SERVER_CACHE_TTL_SECONDS` | Server 缓存 TTL，单位为秒。 | `600`   | Server     |
| `GPUSTACK_AUTH_CACHE_TTL_SECONDS`   | 单节点 Server 上提交后主动失效的认证缓存（`UserService.get_by_id`、`APIKeyService.get_by_access_key`）TTL，单位为秒。多副本部署继续使用 `GPUSTACK_SERVER_CACHE_TTL_SECONDS`。直接修改数据库中的凭据（绕过 ORM 钩子）在单节点上最多可能需要等待该 TTL（默认 1 小时）才会生效。 | `3600`  | Server     |

### 身份认证与安全 { #authentication-security }

| 变量                            | 说明                                                                                                                                                                              | 默认值 | 适用对象      |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | --------------- |
| `GPUSTACK_JWT_TOKEN_EXPIRE_MINUTES` | 每个 Web UI 会话令牌及其 Cookie 的有效期（分钟，1 到 525600）。活跃会话可在过期前续签。 | `120` | Server |
| `GPUSTACK_SYSTEM_SETTINGS_KEY` | 用于加密设置页保存的凭据。显式指定的 Fernet 密钥优先于本地密钥。请勿复用 JWT 签名密钥。 | （未设置） | Server |
| `GPUSTACK_SYSTEM_SETTINGS_READ_ONLY` | 禁止管理员修改或测试系统设置，适用于 Server 版本不一致的升级期间。已生效的设置继续使用。 | `false` | Server |
| `GPUSTACK_PROVIDER_TEST_EGRESS_ALLOWLIST` | 提供方端点（`/get-models`、`/test-model`、`/test-decision-model`）连接调用方指定的基础 URL 时，允许访问的 CIDR、IP 地址和 DNS 名称列表。仅当目标主机名等于某个允许名称或以该名称结尾（以点为边界），或所有解析出的地址均位于某个允许 CIDR 内时，才允许访问。其他目标均被拒绝，包括非 http(s) 基础 URL。为空表示不限制。例如 `api.openai.com,10.0.1.0/24,vllm.internal.corp`。 | (empty) | Server          |
| `GPUSTACK_WORKER_ALLOWED_MODEL_PATHS` | Worker `/files/*` 接口除自身 `cache_dir` 外允许访问的绝对目录路径列表（逗号分隔）。非空时，所有 `/files/*` 请求解析符号链接后必须落在列表目录或 `cache_dir` 内；列表中的相对路径、`..` 路径段及根目录会被忽略。为空时兼容 `cache_dir` 之外的现有 `local_path` 部署，但仍会拦截 `data_dir` 内除 `cache_dir` 外的 Worker 运行状态文件。例如 `/models,/mnt/nfs/models`。 | (empty) | Worker          |

使用内置数据库的单机 Docker Server 未显式指定密钥时，首次启动会生成 `<data_dir>/system_settings_key`，重启后继续使用。请将该文件与数据库分开备份。已有加密配置时，密钥丢失或损坏后须从备份恢复，GPUStack 不会自动替换。

使用 Helm 或外部数据库时，所有读写凭据的 Server 必须共用同一个持久化的 `GPUSTACK_SYSTEM_SETTINGS_KEY`。使用 Helm 时，将 `server.settingsKeySecretName` 指向包含该键的 Secret。

轮换密钥时，先将所有 Server 更新为 `old,new`，再全部更新为 `new,old`。用英文逗号分隔两个实际密钥，写入时只使用第一把密钥。所有含凭据的配置组（包括已挂起的组）都用新密钥重写，并验证仅用新密钥即可解密后，才能移除旧密钥。不要为了轮换密钥而启用已挂起的组。

### 网关配置 { #gateway-configuration }

| 变量                                           | 说明                                                                                                                                                                                                                | 默认值   | 适用对象 |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ---------- |
| `GPUSTACK_GATEWAY_UPSTREAM_SERVER_ADDRESS` | 外部网关访问 GPUStack Server 时使用的地址，与 [`--gateway-upstream-server-address`](cli-reference/start.md) 相同。使用 `--gateway-mode=external` 运行多个 Server 时需要设置。 | （空） | Server |
| `GPUSTACK_GATEWAY_PORT_CHECK_INTERVAL`             | GPUStack Server 检查内置网关监听端口的间隔，单位为秒。                                                                                                                                        | `2`       | Server     |
| `GPUSTACK_GATEWAY_PORT_CHECK_RETRY_COUNT`          | GPUStack Server 检查内置网关监听端口的重试次数。                                                                                                                                                | `300`     | Server     |
| `GPUSTACK_GATEWAY_AUTH_RECONCILE_INTERVAL_SECONDS` | Server 根据数据库重新计算网关本地认证 API key 的频率。绕过 ORM 的删除不会发出事件，因此在公共路由上，此值表示这类已删除 key 最长可能继续生效的时间。 | `30`      | Server     |
| `GPUSTACK_GATEWAY_AUTH_ALLOW_CUSTOM_KEYS`          | 是否允许网关认证自定义 API key（用户自行提供密钥值的 key）。关闭时，key 仍可使用，但每次请求都由 Server 认证。开启时，key 会发布到网关配置中，并以密钥本身的无盐快速哈希作为索引；该哈希在不同部署间一致，因此弱密钥可被预计算表破解。`custom` 不要求密钥熵，因此允许用户自行选择密钥的环境应关闭此选项。每次协调时都会重新读取此值，所以关闭后会撤回开启期间已发布的自定义 key，而不只是影响新 key。 | `true`    | Server     |
| `GPUSTACK_GATEWAY_AUTH_MAX_CR_BYTES`               | Server 写入网关认证插件的 key 表和公共路由规则的字节预算。应低于 etcd 约 1.5 MiB 的对象上限；超出预算的 key 会在每次请求时通过 Server 认证。                | `1100000` | Server     |
| `GPUSTACK_GATEWAY_TLS_MIN_PROTOCOL_VERSION`        | 网关 HTTPS 监听器接受的最低 TLS 协议版本。可选值为 `TLSv1.0`、`TLSv1.1`、`TLSv1.2`、`TLSv1.3`，其他值会在启动时被拒绝。为空时，Higress 使用默认值，接受 TLS 1.0 和 1.1。在 `incluster` 模式下忽略此设置，详见下文。 | (empty)   | Server     |
| `GPUSTACK_GATEWAY_TLS_MAX_PROTOCOL_VERSION`        | 上述监听器接受的最高 TLS 协议版本。可选值和适用范围相同，通常无需设置。                                                                                                                                         | (empty)   | Server     |
| `GPUSTACK_GATEWAY_UPSTREAM_CONCURRENCY_THRESHOLD`  | 传递给内置 Higress Pilot 的默认上游断路器上限（`DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD`，控制 `max_connections`、`max_pending_requests`、`max_requests`）。从 Higress 默认值 `10000` 提高，避免超过 2,000 个 Worker（每个 Worker 维持 5 条长连接 watch）时触发 `503 upstream_cx_overflow`。下限为 `>= 1024`。在 `incluster` 模式下请改用 Helm 的 `higress-core.global.defaultUpstreamConcurrencyThreshold`。 | `100000`  | Server     |

TLS 协议版本配置会写入 `GPUSTACK_GATEWAY_MIRROR_INGRESS_NAME` 指定的 Ingress，GPUStack 为 LLM 路由生成的每个 Ingress 都从中复制版本上下限。
在 `incluster` 模式下，该 Ingress 由 Helm chart 管理，应在 chart 中设置 `server.ingress.tls.minProtocolVersion` / `maxProtocolVersion`。
上述环境变量会被忽略，设置时会输出警告。变更会立即应用到该 Ingress，并在下次协调时应用到已有 LLM 路由；重启 Server 可立即传播。

最终进入网关插件**内部**配置的设置，应放在配置文件的 `gateway_plugin` 下，而不是通过此处的环境变量设置，从而让两种机制各自具有明确的生效时间：配置文件中的值在下次协调时生效，此处的环境变量在重启时生效。
以下两个设置已移至配置文件，对应环境变量已弃用。但它们仍作为可由配置文件覆盖的默认值生效，避免升级时静默改变已有部署。设置其中任一变量都会输出警告。

| 已弃用变量                                   | 说明                                              | 替代设置                                                | 默认值                              | 适用对象 |
| ----------------------------------------------------- | -------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------ | ---------- |
| `GPUSTACK_HIGRESS_EXT_AUTH_TIMEOUT_MS`                | 网关身份认证调用超时时间，单位为毫秒。    | `gateway_plugin.gpustack-ext-auth.config.authz.timeout`    | `30000`                              | Server     |
| `GPUSTACK_GATEWAY_AI_STATISTICS_PLUGIN_CONTENT_TYPES` | 纳入 token 用量计量的内容类型，以逗号分隔。   | `gateway_plugin.ai-statistics.config.enable_content_types` | `application/json,text/event-stream` | Server     |

### 推理可观测性配置 { #inference-observability-configuration }

| 变量 | 描述 | 默认值 | 作用范围 |
| --- | --- | --- | --- |
| `GPUSTACK_MANAGED_TRACE_EXPORT` | 启用设置页管理的追踪通路，保留内置 Tempo。 | `false` | Server |
| `GPUSTACK_MANAGED_LOG_EXPORT` | 启用结构化日志，供设置页管理的日志通路使用。 | `false` | Server & Worker |
| `GPUSTACK_DISABLE_TRACING` | 禁用 GPUStack 管理的追踪上报和内置 Tempo。 | `false` | Server & Worker |
| `GPUSTACK_TRACE_OTLP_ENDPOINT` | 外部追踪接收端的 OTLP/gRPC `host:port`。配置后替代默认的内置 Tempo 接收端。 | — | Server & Worker |
| `GPUSTACK_TRACE_ADVERTISE_ENDPOINT` | 新生成的 Worker 注册命令中使用的外部 OTLP/gRPC 接收端地址，格式为 `host:port`。启用 Server 追踪写入 API 时（包括使用内置 Tempo 时），GPUStack 会忽略此设置。 | — | Server |
| `GPUSTACK_TRACE_QUERY_URL` | 部署详情查询 Trace 使用的 Tempo HTTP(S) 基础 URL。 | — | Server |
| `GPUSTACK_TRACE_INGEST_PORT` | 独立进程 trace-ingest 接收 Worker 上报的内部 HTTP 端口。无需向公网开放。 | `30082` | Server |
| `GPUSTACK_WORKER_TRACE_INGEST_PORT` | Worker 上报追踪数据时使用的 Server 端口。同一 Helm release 使用内置 Tempo 和默认 Server URL 时由 Chart 自动设置。 该设置仅对 HTTP 生效。使用 HTTPS 时，Worker 按配置的网关地址上报。 | — | Worker |
| `GPUSTACK_LOG_OTLP_ENDPOINT` | 完整的 OTLP/HTTP 日志写入 URL，例如 `http://<collector-host>:4318/v1/logs`。设置后启用结构化日志上报。 | — | Server & Worker |
| `GPUSTACK_LOG_QUERY_URL` | 通过 `GET /v2/system/logs` 与 `query_system_logs` 助手/MCP 工具查询已导出平台日志所使用的 Loki HTTP(S) 基础 URL。参见[系统健康与导出日志查询](user-guide/observability.md#system-health-and-exported-log-queries)。 | — | Server |
| `GPUSTACK_LOG_QUERY_AUTHORIZATION` | HTTPS Loki 日志查询使用的 `Authorization` 请求头值。要求 `GPUSTACK_LOG_QUERY_URL` 使用 `https://`。 | — | Server |
| `GPUSTACK_LOG_QUERY_CA_FILE` | 验证 HTTPS Loki 日志查询所使用的自定义 CA 证书包路径。要求 `GPUSTACK_LOG_QUERY_URL` 使用 `https://`。 | — | Server |
| `GPUSTACK_LOG_REDACT_PATTERNS` | 由非空 RE2 正则表达式组成的 JSON 数组，用于掩码上报日志中的匹配内容。参见[对上报日志脱敏](user-guide/observability.md#redact-exported-logs)。 | `[]` | Server & Worker |

### 追踪存储配置 { #trace-storage-configuration }

| 变量 | 描述 | 默认值 | 作用范围 |
| --- | --- | --- | --- |
| `GPUSTACK_BUILTIN_TEMPO_OTLP_LISTEN_ADDRESS` | Docker 内置 Tempo 的 OTLP/gRPC 接收端监听的 IP 地址（默认端口为 `4317`）。使用远程 Worker 时保留默认回环地址。Worker 的本地追踪代理通过需要认证的 Server API 转发 Span，Tempo 客户端证书保留在 Server 上。 | `127.0.0.1` | Server |
| `GPUSTACK_BUILTIN_TEMPO_RETENTION` | Docker 内置 Tempo 的块保留时间。请使用正数的 Go 时长，例如 `72h`。值无效时会记录警告并采用 `168h`。参见[推理日志和追踪](user-guide/observability.md#inference-logs-and-traces)。 | `168h` | Server |

### 用量跟踪配置 { #usage-tracking-configuration }

| 变量                                           | 说明                                                                                                                                                                                                                                        | 默认值      | 适用对象 |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ | ---------- |
| `GPUSTACK_TIMEZONE`                                | 平台统一的 IANA 时区（例如 `Asia/Shanghai`），用于所有用量视图的时间分桶，以及最近活跃时间和事件时间的显示（参见下方说明）。为空时使用操作系统本地时区（`TZ` / `/etc/localtime`）。替代已弃用的 `GPUSTACK_USAGE_ROLLUP_TIMEZONE`（仍作为别名生效）。 | (empty)      | Server     |
| `GPUSTACK_USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN`   | 当网关报告为 `completed=false` 且 `input_token` 为空时，用于估算提示词 tokens 的每 token 字节数除数。默认值针对以英文为主的 GPT 风格分词器；对于以中日韩文字为主的工作负载，应降低此值（例如 `2`）。         | `4`          | Server     |
| `GPUSTACK_USAGE_ESTIMATED_TOKENS_PER_OUTPUT_CHUNK` | 对于 `output_token` 为空的不完整流式响应，用于估算生成 tokens 的每数据块 token 数乘数。                                                                                                                                | `1`          | Server     |
| `GPUSTACK_USAGE_DETAILS_RETENTION_MONTHS`          | `model_usage_details`（逐请求审计表）的保留期限。仅由 leader 运行的归档器会将早于此期限的记录（以 `COALESCE(completed_at, created_at)` 为基准）移至 `model_usage_details_archive`。                          | `13`         | Server     |
| `GPUSTACK_USAGE_DETAILS_ARCHIVE_CRON`              | 用量明细归档器定期扫描使用的 Cron 表达式（UTC）。无论此计划如何设置，归档器也会在 Server 启动时执行一次。                                                                                                 | `0 3 * * *`  | Server     |
| `GPUSTACK_USAGE_DETAILS_ARCHIVE_BATCH_SIZE`        | 每批归档迁移的行数。较小批次有助于在对复制延迟敏感的环境中缩短事务，较大批次可减少往返开销。                                                                           | `1000`       | Server     |
| `GPUSTACK_USAGE_DETAILS_BUFFER_MAX_SIZE`           | 两次刷写之间，内存中的逐请求明细缓冲区的硬上限。在持续刷写失败（数据库不可用、表结构不一致）时限制内存增长。溢出时丢弃最早的报告（审计行和它的用量贡献一起丢），并输出节流 `WARNING` 日志。 | `100000`     | Server     |
| `GPUSTACK_RESOURCE_USAGE_TICK_SECONDS`             | 实例用量采集器的定时执行间隔（秒）。对于自上次执行以来没有生命周期事件的长时间运行 GPU/CPU 实例，此任务会刷写累积的运行时长。                                                    | `300`        | Server     |
| `GPUSTACK_STORAGE_USAGE_TICK_SECONDS`              | 持久卷（存储）用量采集器的定时执行间隔（秒）。                                                                                                                                                            | `300`        | Server     |
| `GPUSTACK_METERED_USAGE_SEAL_GRACE_SECONDS`        | 小时桶结束后、封存（最终确定）前的宽限窗口（秒）。当 `now >= bucket_end + grace` 时封存，用于容纳延迟事件或时钟偏差；此值应大于采集间隔。已封存的桶不可修改。 | `900`        | Server     |
| `GPUSTACK_METERED_USAGE_RETENTION_MONTHS`          | `metered_usage`（每小时资源用量汇总）的保留期限。仅由 leader 运行的归档器会将早于此期限的已封存记录移至 `metered_usage_archive`。该值必须远大于采集器的结算时间范围（小时）。            | `13`         | Server     |
| `GPUSTACK_METERED_USAGE_ARCHIVE_CRON`              | 计量用量归档器定期扫描使用的 Cron 表达式（UTC）。无论此计划如何设置，归档器也会在 Server 启动时执行一次。                                                                                                 | `0 4 * * *`  | Server     |
| `GPUSTACK_METERED_USAGE_ARCHIVE_BATCH_SIZE`        | 计量用量每批归档迁移的行数。较小批次可缩短事务，较大批次可减少往返开销。                                                                                                          | `5000`       | Server     |
| `GPUSTACK_USAGE_EVENTS_RETENTION_MONTHS`           | `resource_events`（资源生命周期与审计日志）的保留期限。仅由 leader 运行的归档器会将早于此期限的记录移至 `resource_events_archive`。                                                                              | `13`         | Server     |
| `GPUSTACK_USAGE_EVENTS_ARCHIVE_CRON`               | 资源事件归档器定期扫描使用的 Cron 表达式（UTC）。无论此计划如何设置，归档器也会在 Server 启动时执行一次。                                                                                               | `30 3 * * *` | Server     |
| `GPUSTACK_USAGE_EVENTS_ARCHIVE_BATCH_SIZE`         | 资源事件每批归档迁移的行数。                                                                                                                                                                                            | `5000`       | Server     |
| `GPUSTACK_USAGE_BREAKDOWN_MAX_NO_PAGINATION_ROWS`  | 不分页（`page=-1`）的明细分组查询最多可返回的桶数；趋势图和导出会一次获取完整序列。超出限制的请求会被拒绝（HTTP 400），不会静默截断。调高可支持更宽范围的仪表盘，调低可限制内存使用。       | `50000`      | Server     |
| `GPUSTACK_USAGE_EXPORT_MAX_ROWS` | 用量导出中单个工作表的最大行数，各工作表分别计算。超出时导出会被拒绝；若请求设置了 `split: auto`，则拆分为多个文件打包为一个归档返回，归档总行数可以超过此值。数据库仍需先计算每个完整结果，调大时请谨慎。 | `100000` | Server |
| `GPUSTACK_USAGE_EXPORT_SOFT_ROWS` | 最大工作表的行数超过此值时，UI 提示用量导出可能耗时较长，导出仍会执行。 | `10000` | Server |

!!! note "`GPUSTACK_TIMEZONE` 的适用范围与夏令时"

    此统一时区控制所有用量视图：每日 `model_usages` token 汇总、GPU/存储时间桶，以及显示的最近活跃时间和资源事件时间。对于采用**夏令时（DST）**的时区，需要注意两点：

    - 夏令时切换附近，事件显示的时间可能与其计入的时间桶不在同一日历日。
    - 夏令时切换后重新运行相同的历史查询，旧记录可能被重新分配到相差一小时的桶中，因此结果会随时间变化。

    不采用夏令时的时区（UTC、`Asia/Shanghai` 等）计算准确，不受影响。

### 集群配置 { #cluster-configuration }

| 变量                              | 说明                                                                                                     | 默认值 | 适用对象 |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_DEFAULT_CLUSTER_KUBERNETES` | 自动创建默认集群时，如果设置此变量，将使用 `Kubernetes` 提供方。 | `false` | Server     |

### 内容来源配置 { #content-source-configuration }

| 变量                                   | 说明                                                                                                                                                                                                                                                                                                                 | 默认值 | 适用对象 |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_MODEL_CATALOG_SOURCE` | 指定内置目录和 OTA 官方目录使用的模型源。设为 `modelscope` 或 `huggingface` 可跳过连通性检查。设为 `auto` 时，仅当 Server 能访问 ModelScope 且无法访问 Hugging Face 时才使用 ModelScope。显式指定的 `--model-catalog-file` 优先于内置目录。 | `auto` | Server |
| `GPUSTACK_BOOTSTRAP_WITH_EMBEDDED_SOURCES` | 使用内置内容启动所有内容类型（模型目录、社区后端、内置后端版本、缓存提供方），而不是使用已发布文档，因此不会从 OTA Server 获取任何内容。此设置仅决定初始状态：之后投入使用的内容类型仍保留其当前来源。适用于无法访问 OTA Server 的环境，或需要将内容固定为已安装版本的情况。 | `false` (`true` on a development build; an empty value counts as unset) | Server     |

### 调度器配置 { #scheduler-configuration }

| 变量                                            | 说明                                                                 | 默认值 | 适用对象 |
| --------------------------------------------------- | --------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_SCHEDULER_VALIDATION` | 对所有部署强制使用 `strict` 或 `warn` 模式进行引擎兼容性检查。未设置服务器策略时，使用模型和角色各自的设置。 | (unset) | Server |
| `GPUSTACK_SCHEDULER_SCALE_UP_PLACEMENT_MAX_SCORE`   | 调度器放置评分器使用的最高放置分数。                 | `100`   | Server     |
| `GPUSTACK_SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE`    | 模型文件已存在时，叠加到放置分数上的最高本地性分数。 | `5`     | Server     |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_STATUS_MAX_SCORE`    | 缩容时，状态评分器的最大贡献分数（归一化后）。                 | `100`   | Server     |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_OFFLOAD_MAX_SCORE`   | 缩容时，卸载评分器的最大贡献分数（归一化后）。                | `10`    | Server     |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_PLACEMENT_MAX_SCORE` | 缩容时，放置评分器的最大贡献分数（归一化后）。              | `1`     | Server     |
| `GPUSTACK_SCALING_SCHEDULER_INTERVAL`               | 定时扩缩容根据各时间窗口重新计算模型副本数的间隔，单位为秒。协调采用状态驱动方式，因此此值只限制跨过窗口边界后最长多久会被检测到，不影响正确性。最小有效值为 `1` 秒。 | `30`    | Server     |

#### 引擎兼容性检查 { #engine-compatibility-checks }

如果推理引擎支持某种配置，可以在模型或 `roles` 的某个角色中将 `scheduler_validation` 设为 `warn` 来尝试该配置。例如，支持补齐视觉注意力头数的引擎可能允许为具有 16 个视觉注意力头的模型设置 `--tensor-parallel-size=3`。GPUStack 会保留指定的并行度，并对不匹配的情况发出警告。自动选择 GPU 数量时，GPUStack 仍会寻找兼容的并行度。

服务器选项 `--scheduler-validation` 优先于模型和角色的设置。环境变量为空或只含空白字符时，使用 YAML 中的值。若 YAML 中的值也为空，则不设置服务器策略。服务器策略生效期间，更新部署会保留已有的模型和角色设置，新部署不保存单独的设置。移除服务器策略后，未单独设置的角色会继承模型设置。将设置改为 `null` 即可清除。检查两个角色之间的兼容性时，只有双方都允许以警告方式继续，GPUStack 才会放行。

如果服务器、模型和角色均未设置适用的策略，GPUStack 默认使用 `strict`。为保持向后兼容，GPUStack 会保留以下行为。

- 即使预览提示架构无法识别或不受支持，调度器仍可将模型加入队列。显式设置 `strict` 会在入队时阻止这类模型。
- `GPUSTACK_SKIP_MODEL_EVALUATION=1` 可跳过架构检查和 Prefill/Decode 兼容性检查。显式设置策略后，即使启用该变量，也会按策略执行这些检查。
- 手动选择 GPU 时，`GPUSTACK_SKIP_GPU_COUNT_CHECK=1` 或 vLLM 的 `GPUSTACK_MANUAL_DP=1` 还可跳过最终的张量并行（TP）整除性检查。显式设置策略后，仍可豁免 GPU 数量检查，但在能够确定并行布局时会检查 TP 整除性。

在 `strict` 模式下，手动选卡时，调度器仍可能允许单副本部署超出预估可用容量。在 `warn` 模式下，即使尚未产生引擎告警，调度器也会拒绝资源超额的放置方案。

评估响应中的 `results[].validation_warnings` 列出了降级为警告的规则。继续前请检查 `compatible` 和 `error`。自动调度仍会检查 GPU 容量。两种模式都会检查预留端口、Worker 资格、权限、Rank 分配和必要的配置结构。引擎可能在启动时或角色间首次交换数据时拒绝这些参数。可通过实例的 `scheduler_validation_result` 查看调度时采用的模式和警告，通过引擎日志查看启动错误。

#### 多角色组调度 { #multi-role-group-scheduling }

这些权重和时间窗口适用于声明了角色的部署，即预填充与解码分离组及其路由器，不影响普通单角色部署。以下每项分数都是对调度器评分链的最大贡献；设为 `0` 会完全移除对应因素的影响。

| 变量                                             | 说明                                                                 | 默认值 | 适用对象 |
| ---------------------------------------------------- | --------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_SCHEDULER_TOPOLOGY_PROXIMITY_MAX_SCORE`    | 为角色扩容或放置路由器时，候选 Worker 与组中已放置成员共享的每一级拓扑可获得的最高分。应高于放置评分器 100 分的分差，使空闲容量无法抵消声明拓扑中整整一级的亲近性。设置为 `0` 时，后续成员仅按资源匹配情况放置。 | `150`   | Server     |
| `GPUSTACK_SCHEDULER_PAIRING_AFFINITY_MAX_SCORE`      | 为分离式部署组中的某个角色扩容时，候选 Worker 上每个相反角色成员可贡献的最高分，用于使 KV 传输保持在同一宿主机内。此值是**下限**，并非最终使用的权重：调度器取此值与评分链中其他评分器分数上限之和加一的较大者，确保无论启用哪些评分器，都遵循“相反角色成员越多越优先，容量用于打破平局”。`0` 作为关闭开关，不会被提高到下限。 | `200`   | Server     |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_PAIRING_MAX_SCORE`    | 缩减组内某个角色时，同一 Worker 上相反角色成员对该成员保留分数的最大贡献。在所有多余成员都健康、且状态和卸载分数相同的常见情形下，它决定移除对象。应保持**低于 50**，即状态评分器在“启动中”与“运行中”之间的分差；达到或超过该值时，周围有其他成员的启动中成员可能排在独处的健康成员之前，调度器将无法优先删除已异常的成员。`0` 表示仅根据状态和放置分数选择移除对象。 | `20`    | Server     |
| `GPUSTACK_SCHEDULER_DRAIN_WINDOW_SECONDS`            | 缩容的组成员从路由器注册表移除后继续运行的时长。此值不是进程退出宽限时间，而是供仍从该成员获取 KV cache 的解码任务完成的时间；引擎自身无法等待这些任务。`0` 表示立即删除，无角色部署始终采用立即删除。 | `60`    | Server     |
| `GPUSTACK_PD_ROUTER_START_TIMEOUT_SECONDS`           | 静态 PD 路由器的接替者最多可用多长时间启动，超过后放弃并稍后重试（最小 `30`）。适用于允许自动扩缩替换路由器的部署。在此之前由原路由器继续服务，准备退出的 Prefill 或 Decode 成员也会等待接替者。默认值为首次拉取镜像留出了时间。为其他部署预留的 GPU 只保留几分钟，因此在没有路由器镜像的节点上，预留可能先失效，这些成员随后继续提供服务。 | `600`   | Server     |
| `GPUSTACK_SCHEDULER_GATHER_BLOCKED_DWELL_SECONDS`    | `MustGather` 组成员等待放置多久后，部署才报告 `gather_blocked_scale_out`。超过此时间不会使任何内容过期；它仅用于区分“调度器尚未执行”和“调度器已执行，但聚集域内没有可放置的位置”。每次扩容都会经历前一阶段，若不设置等待时间，所有扩容都会显示此标记。`0` 表示只要存在尚未放置的成员，就立即报告拒绝。 | `120`   | Server     |

### GPU 实例配置 { #gpu-instance-configuration }

| 变量                                               | 说明                                                                                                                                                                                               | 默认值 | 适用对象 |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_GPU_INSTANCE_TRANSITIONING_REQUEUE_INTERVAL`      | 控制器通过内存重新入队，重新观察仍在状态转换中（尚未稳定）的 GPU 实例的间隔，单位为秒；PV / PVT 完成清理控制器也复用此值，重新探测仍在清理的实例。已就绪记录的状态偏移由下游监听检测。最小有效值为 `1` 秒。 | `15`    | Server     |
| `GPUSTACK_GPU_INSTANCE_READY_SWEEP_INTERVAL`                | 可选低频扫描的间隔，单位为秒，用于重新观察已稳定就绪的 GPU 实例，补充下游监听在重连间隙可能遗漏的 Worker 端状态变化。`0`（默认）表示禁用；仅在实际发现此类监听覆盖缺口时，才应启用低频扫描。                            | `0`     | Server     |
| `GPUSTACK_GPU_INSTANCE_PV_FINALIZING_UNREACHABLE_TOLERANCE` | 持久卷（PV / PVT）终结器在 Kubernetes 集群的所有 Worker 都不可用时等待该集群的秒数；超过后放弃该集群并释放该行。完全没有 Worker 的集群会立即跳过——它从未持有过该卷。持续不可达的集群会先被等待，然后被释放，其卷可能仍留在该集群中。`0` 表示立即放弃——与 `GPUSTACK_GPU_INSTANCE_UNREADABLE_CR_TOLERANCE` 相反，后者的 `0` 表示不设上限。 | `1800` | Server |
| `GPUSTACK_GPU_INSTANCE_FINALIZING_UNREACHABLE_TOLERANCE` | 删除 GPU 实例时，在放弃并释放该行之前，等待其无法访问的集群的秒数——集群的所有 Worker 都不可用、网络不通，或集群已被删除。期间该行会等待，并写入一条点名该集群的消息，随后被释放；该实例的自定义资源可能仍留在该集群中。`0` 表示立即放弃——与 `GPUSTACK_GPU_INSTANCE_PV_FINALIZING_UNREACHABLE_TOLERANCE` 一致，与 `GPUSTACK_GPU_INSTANCE_UNREADABLE_CR_TOLERANCE` 相反，后者的 `0` 表示不设上限。 | `1800` | Server |

### Worker 与模型配置 { #worker-and-model-configuration }

| 变量                                                         | 说明                                                                                                                     | 默认值 | 适用对象     |
|------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|---------|----------------|
| `GPUSTACK_WORKER_HEARTBEAT_INTERVAL`                             | Worker 心跳间隔，单位为秒。                                                                                           | `30`    | Worker         |
| `GPUSTACK_WORKER_STATUS_SYNC_INTERVAL`                           | Worker 状态同步间隔，单位为秒。                                                                              | `30`    | Worker         |
| `GPUSTACK_KV_TRANSFER_IFNAME`                                    | Worker 启动时读取此变量，用来指定内置 vLLM NIXL 和 SGLang NIXL 部署的 KV 传输接口。示例包括 Linux 接口 `ens5f0`、RDMA HCA 端口 `mlx5_2:1`，以及以逗号分隔的设备列表 `ens5f0,ens6f0`。参见 [KV 传输接口](user-guide/pd-disaggregation.md#the-kv-transfer-interface)。 | (empty) | Worker         |
| `GPUSTACK_WORKER_UNREACHABLE_CHECK_MODE`                         | Worker 不可达检测模式。可选值：`auto`、`enabled`、`disabled`。`auto` 在 Worker 数量 > 50 时停止检测，但仍会检测已标记为不可达的 Worker，以便其恢复。            | `auto`  | Server         |
| `GPUSTACK_WORKER_HEARTBEAT_GRACE_PERIOD`                         | Worker 心跳宽限期，单位为秒。                                                                                       | `150`   | Server         |
| `GPUSTACK_MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD`                | 模型实例重新调度宽限期，单位为秒。                                                                              | `300`   | Server         |
| `GPUSTACK_SLEEP_HOLD_DELAY_SECONDS`                              | 资源池中即将休眠的引擎在撤下后继续响应请求的时长，单位为秒。网关约在一秒内感知撤下，在此之前仍会把请求发给该引擎。模型之间的切换会相应变长。设为 `0` 可关闭等待：切换更快，但请求可能收到 HTTP 503。MySQL 和 OceanBase 只保存整秒，等待时间最多可能再多一秒。 | `1.5`   | Server         |
| `GPUSTACK_MODEL_EVALUATION_CACHE_MAX_SIZE`                       | 模型评估缓存的最大容量。                                                                                         | `1000`  | Server         |
| `GPUSTACK_MODEL_EVALUATION_CACHE_TTL`                            | 模型评估缓存 TTL，单位为秒。                                                                                       | `3600`  | Server         |
| `GPUSTACK_WORKER_ORPHAN_WORKLOAD_CLEANUP_GRACE_PERIOD`           | Worker 孤立工作负载清理宽限期，单位为秒。                                                                         | `300`   | Worker         |
| `GPUSTACK_WORKER_ORPHAN_BENCHMARK_WORKLOAD_CLEANUP_GRACE_PERIOD` | Worker 孤立基准测试工作负载清理宽限期，单位为秒。                                                               | `300`   | Worker         |
| `GPUSTACK_WORKER_STATUS_COLLECTION_LOG_SLOW_SECONDS`             | Worker 状态采集耗时超过此秒数时，增加一条慢采集调试日志。                                             | `180`   | Worker         |
| `GPUSTACK_MODEL_INSTANCE_HEALTH_CHECK_INTERVAL`                  | 模型实例健康检查间隔，单位为秒。                                                                                | `3`     | Worker         |
| `GPUSTACK_DISABLE_OS_FILELOCK`                                   | 禁用操作系统文件锁。                                                                                                           | `false` | Worker         |
| `GPUSTACK_ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY`               | 允许较低 CUDA 次版本的设备运行较高次版本的镜像。可在 Worker 上全局设置，或针对单个模型设置；模型级设置优先。 | `false` | Worker & 模型 |
| `GPUSTACK_HOST_IPC` | 推理容器是否加入宿主机 IPC 命名空间。未设置时，仅挂载了[缓存服务](user-guide/cache-service-management.md)的部署使用 host IPC（其 CUDA-IPC 零拷贝传输需要）。可在 Worker 全局或单个模型上设置 `true`/`false` 覆盖默认行为（模型级优先），例如在 PodSecurity 策略拒绝 `hostIPC` Pod 的 Kubernetes 集群上设为 `false`，此时缓存回退为主机内存拷贝。使用 host IPC 时 Docker 会忽略 `shm_size`。也可通过缓存服务的 env 作用于缓存服务容器。 | (empty) | Worker & 模型 |
| `GPUSTACK_RESTART_IN_FLIGHT_LAPSE_SECONDS`                       | 首次重启仍在重建期间，`POST /models/{id}/restart` 持续以 HTTP 409 拒绝第二次请求的时长。没有此保护时，第二次拆除会删除首次重启刚创建的替代实例。保护会自动失效，使始终无法达到 `running` 状态的部署仍可再次重启；此值应长于需要拉取镜像并从磁盘读取权重的冷启动时间。 | `900`   | Server         |
| `GPUSTACK_SERVE_LOG_MAX_BYTES`                                   | 单个推理服务日志在一次重启期间的字节预算。超出后保留头部，轮转尾部，并在两者之间插入标记。`0` 表示取消限制。 | `67108864` | Worker |
| `GPUSTACK_SERVE_LOG_HEAD_BYTES`                                  | 上述预算中为日志头部保留的字节数，头部只写入一次，不再改写。最大为总预算的一半；`0` 表示仅保留第一行。 | `8388608` | Worker |

### 基准测试配置 { #benchmark-configuration }

| 变量                                   | 说明                                                                                                                                      | 默认值                                                                               | 适用对象 |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- | ---------- |
| `GPUSTACK_BENCHMARK_DATASET_SHAREGPT_PATH` | 当 `dataset_name` 设置为 `ShareGPT` 时，基准测试容器使用的 ShareGPT 数据集路径。默认镜像已包含该数据集。 | `/workspace/benchmark-runner/sharegpt_data/ShareGPT_V3_unfiltered_cleaned_split.json` | Worker     |
| `GPUSTACK_BENCHMARK_REQUEST_TIMEOUT`       | 每个基准测试请求的超时时间，单位为秒。                                                                                                   | `3600`                                                                                | Worker     |

### 模型部署配置 { #model-deployment-configuration }

!!! note

    这些环境变量**不应**在启动 GPUStack 时设置，而应在部署模型时，在**高级选项 > 环境变量**中配置，用于自定义模型推理服务行为。

| <div style="width:180px">变量</div>                   | 说明                                                                                                                                                                                                                                                                                                                 | 默认值 | 适用对象     |
|-----------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------|----------------|
| `GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED`          | 禁用自动推理服务命令脚本。设为 `1` 或 `true` 时，不执行负责软件包安装及其他准备任务的脚本。                                                                                                                                                         | `0`     | 模型          |
| `PYPI_PACKAGES_INSTALL`                                   | 在模型推理或基准测试容器启动前安装的额外 PyPI 包。多个包以空格分隔。可用时脚本使用 `uv pip install`，否则使用 `pip install`。用于基准测试时，可通过基准测试的 `env` 字段配置（例如升级 `transformers` 或安装分词器依赖）。 | (empty) | 模型 & 基准测试 |
| `GPUSTACK_NON_MODEL_WORKLOAD`                           | 为不加载模型权重的独立服务启用无加速器调度（接受 `true`、`1`、`yes` 或 `on`，不区分大小写）。参见[非模型工作负载](#non-model-workloads)。 | `false` | 模型 |
| `GPUSTACK_MODEL_CPU_CLAIM`                              | 非模型工作负载的可选 CPU 核数，必须为有限的正数。用于容器资源配置，不参与 GPUStack 的调度容量计算。 | (empty) | 模型 |
| `GPUSTACK_MODEL_RAM_CLAIM`                              | 用户声明的 RAM 需求（单位为字节），供调度器进行容量规划。设置 `GPUSTACK_NON_MODEL_WORKLOAD=true` 时，覆盖默认的 2 GiB 调度预留和容器内存限制；必须为不小于 64 MiB（67108864 字节）的整数。 | (empty) | 模型 |
| `GPUSTACK_MODEL_VRAM_CLAIM`                               | 用户声明的模型 VRAM 需求（单位为 Byte），供调度器进行容量规划。                                                                                                                                                                                                                        | (empty) | 模型          |
| `GPUSTACK_SKIP_MODEL_EVALUATION`                          | 在部署顶层 `env` 中设置非空值（例如 `1`），模型元数据评估出错时仍可继续预检。模型目录的规格可以提供该变量的默认值。预检照常校验输入，并在条件允许时估算资源需求。对于 PD，此设置会跳过早期卡型检查，且仅在未设置校验策略时跳过 P/D 配对检查。实际调度和启动时的检查照常执行。 | (empty) | 模型          |
| `GPUSTACK_MANUAL_DP` | GPUStack 2.3.1 之后新增。设为 `1`，可在新版 vLLM MP 部署中保留通过多个独立部署手动部署 DP 的方式。 | `0` | 模型 |
| `GPUSTACK_SKIP_GPU_COUNT_CHECK`                           | 跳过“手动选择的 GPU 数量必须等于并行 world size（tp×pp×dp）”的验证。仅在手动选择 GPU 时生效，不影响自动调度。适用于并行参数有意不同于所选 GPU 数量的手动单节点部署。 | (empty) | 模型          |
| `GPUSTACK_MAIN_WORKER`                                    | 副本跨多个 Worker 部署时，指定作为主 Worker 的 Worker 名称。仅在手动选择 GPU 时生效。所有此类副本都使用该 Worker，因此其所选 GPU 需要为每个副本留出足够的空闲资源。如果未选择该 Worker 上的 GPU，则忽略此设置。如果该 Worker 不可用，SGLang 副本不会被调度，其他后端则使用默认顺序。不支持 GGUF 模型。 | (empty) | 模型          |
| `GPUSTACK_DISABLE_METRICS`                                | 禁用模型指标的暴露和采集。                                                                                                                                                                                                                                                                        | (empty) | 模型          |
| `GPUSTACK_MODEL_HEALTH_CHECK_PATH`                        | 指定模型暴露的 HTTP 健康检查路径。                                                                                                                                                                                                                                                                  | (empty) | 模型          |
| `GPUSTACK_MODEL_RUNTIME_UID`                              | 控制容器内运行进程的用户权限。                                                                                                                                                                                                                                                     | (empty) | 模型          |
| `GPUSTACK_MODEL_RUNTIME_GID`                              | 控制容器内运行进程的用户组权限。                                                                                                                                                                                                                                                    | (empty) | 模型          |
| `GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB`                     | 容器共享内存（`/dev/shm`）大小，单位为 GiB。默认为 Worker 可分配内存的 50%（若容器设置了内存限制则同时不超过该限制的 50%，无法获取 Worker 内存时回退为 `10.0` GiB）。启用 host IPC 时（`GPUSTACK_HOST_IPC=true` 或挂载共享缓存服务时）此设置无效。 | `50% RAM` | 模型          |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED`           | 为此模型启用推理健康检查。启用后，GPUStack 定期发送最小推理请求，验证模型是否正确响应。                                                                                                                                                             | `false` | 模型          |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_INTERVAL`          | 推理健康检查间隔，单位为秒（最小值 `60`）。如果在此间隔内观察到近期成功的推理流量，则跳过主动检查。                                                                                                                                                            | `300`   | 模型          |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_TIMEOUT`           | 每次定期推理健康检查请求的超时时间，单位为秒。SGLang PD 引擎角色默认为 25，其他情况默认为 15；显式设置的值优先。                                                                                                                                                        | `15/25` | 模型          |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD` | 将实例标记为不健康前，允许的连续推理健康检查失败次数。                                                                                                                                                                                                                             | `3`     | 模型          |
| `GPUSTACK_ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY`        | 允许较低 CUDA 次版本的设备运行较高次版本的镜像。可在 Worker 上全局设置，或针对单个模型设置；模型级设置优先。                                                                                                                                                                                             | `false` | Worker & 模型 |

#### 使用示例 { #usage-example }

部署模型时，进入**高级选项 > 环境变量**并添加：

```bash
# Install additional packages before model serving starts
PYPI_PACKAGES_INSTALL=torch-audio==2.0.0 transformers==4.30.0

# Disable the serving command script entirely
GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED=1
```

推理服务命令脚本会自动处理：

- 安装 `PYPI_PACKAGES_INSTALL` 指定的额外 PyPI 包
- 同时支持使用 `uv pip` 和 `pip` 安装软件包
- 通过 `PIP_INDEX_URL` 和 `PIP_EXTRA_INDEX_URL` 处理自定义 PyPI 索引

#### 非模型工作负载 { #non-model-workloads }

对于不加载模型权重的独立服务（例如 Dynamo frontend），在部署的环境变量中设置
`GPUSTACK_NON_MODEL_WORKLOAD=true`：

```yaml
env:
  GPUSTACK_NON_MODEL_WORKLOAD: "true"
  GPUSTACK_MODEL_RAM_CLAIM: "4294967296"  # Optional: 4 GiB
  GPUSTACK_MODEL_CPU_CLAIM: "1.5"  # Optional: 1.5 CPU cores
```

此模式跳过模型架构和基于权重的资源评估。GPUStack 不分配 GPU、不预留显存。
文件来源检查、下载和挂载仍然生效，服务可以继续使用 tokenizer 文件。该开关独立于
后端版本的推理框架，不改变普通 CPU 模型推理行为。

滚动升级期间，Worker 必须明确上报支持非模型工作负载的 CPU 和内存配置，才会参与此类工作负载的调度。
如果没有符合条件的 Worker，实例会保持待调度状态，直到有兼容的 Worker 可用。

调度器为所有独立部署（包括非 Custom 后端）记录资源要求（包括 GPU 类型选择），
实例此后每次启动都使用记录的分配结果。修改该开关、CPU/RAM 声明或 GPU 类型选择不会改变现有分配。
将非 Custom 后端切换为 Custom 后，同一实例原地重启时也沿用记录的资源配置。
新的资源配置在实例重新调度或新建实例时生效。
非模型工作负载的容器内存上限使用调度时记录的 RAM 分配值。
这只保证资源配置一致性，不会冻结镜像、命令及其他后端配置。
没有记录的旧实例继续沿用兼容行为，GPUStack 不会根据当前部署配置补造资源记录；
需要重新调度后才能获得同样的资源保证。

对于非模型工作负载，调度器默认预留 2 GiB RAM，容器的内存硬上限也是 2 GiB。显式设置
`GPUSTACK_MODEL_RAM_CLAIM` 会覆盖这两个值。仅在设置 `GPUSTACK_MODEL_CPU_CLAIM`
时声明 CPU 资源。
创建或更新部署时会拒绝非法的资源声明。

对于显式声明的 CPU，Docker 使用 CPU shares（相对权重），Kubernetes 则设置相同的 CPU
requests 和 limits（硬上限）。两种运行时都会执行内存限制；Docker
还会将内存上限与内存加 swap 上限设为相同的值，从而禁止额外使用 swap。
Kubernetes 的内存 requests 和 limits 相等，默认均为 2 GiB。未声明 CPU 时，Pod 的
QoS 等级为 Burstable。声明 CPU 后，Pod 的 QoS 等级还取决于其他容器的资源设置，
参见 [Kubernetes Pod QoS](https://kubernetes.io/docs/concepts/workloads/pods/pod-qos/)。

非模型模式仅支持使用自定义后端版本，或直接指定镜像和命令的 **Custom** 后端的独立部署。
启用时拒绝手动指定
`gpu_selector.gpu_ids`、显式设置 `gpu_selector.gpus_per_replica`、`gpu_type_selector`、
`GPUSTACK_MODEL_VRAM_CLAIM`、`distributed_inference_across_workers=true`，
以及原生多角色/PD 部署；使用这些配置时
需关闭该开关。容器权限和环境变量沿用 Custom 后端的常规处理方式。请自行配置镜像和
应用以 CPU 方式运行：容器仍可能访问 GPU 设备，Docker 镜像继承部署模式也可能继承
worker 的设备请求。

## GPUStack Runtime 环境变量 { #gpustack-runtime-environment-variables }

这些环境变量由 GPUStack Runtime 使用，通常用于调整运行在 Docker/Kubernetes 中的推理后端行为。

它们仅在 Worker 中有效。请在 Worker 容器内设置环境变量，以确保正确生效。

### 全局变量 { #global-variables }

| 变量                         | 说明                | 默认值 |
| -------------------------------- | -------------------------- | ------- |
| `GPUSTACK_RUNTIME_LOG_LEVEL`     | 日志级别。                 | `INFO`  |
| `GPUSTACK_RUNTIME_LOG_WARNING`   | 启用警告日志。   | `0`     |
| `GPUSTACK_RUNTIME_LOG_EXCEPTION` | 启用异常日志。 | `0`     |

### 检测器变量 { #detector-variables }

| 变量                                           | 说明                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | 默认值                                 |
| -------------------------------------------------- |--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------| --------------------------------------- |
| `GPUSTACK_RUNTIME_DETECT`                          | 使用的检测器。可选值：`Auto`、`AMD`、`ASCEND`、`CAMBRICON`、`DENGLIN`、`HYGON`、`ILUVATAR`、`INTEL`、`METAX`、`MTHREADS`、`NVIDIA`。                                                                                                                                                                                                                                                                                                                                                                                                                                          | `Auto`                                  |
| `GPUSTACK_RUNTIME_DETECT_NO_PCI_CHECK`             | 检测时跳过 PCI 检查。适用于 WSL 环境。                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | (empty)                                 |
| `GPUSTACK_RUNTIME_DETECT_PCI_CLASS_PREFIXES`       | 检测时检查的 PCI 类别前缀。`GPUSTACK_RUNTIME_DETECT_NO_PCI_CHECK` 为 false 时，检测器检查设备的 PCI 类别是否以任一指定前缀开头。                                                                                                                                                                                                                                                                                                                                      | 02,03,0b,12                             |
| `GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY` | 检测到的后端与资源键的映射，例如 `{"cuda": "nvidia.com/devices", "rocm": "amd.com/devices"}`。用于将 gpustack-runner 的后端名称映射到对应资源键。                                                                                                                                                                                                                                                                                                                                          | The default values named by each vendor |
| `GPUSTACK_RUNTIME_DETECT_DENGLIN_METRICS`          | 通过 DLML 查询登临 GPU 的可选温度和功耗指标。 | `0`                                     |
| `GPUSTACK_RUNTIME_DETECT_PHYSICAL_INDEX_PRIORITY`  | 检测设备时优先使用物理索引。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | `1`                                     |

#### ROCm 检测器专用变量 { #rocm-detector-specific-variables }

!!! note

    同样适用于基于 ROCm 的后端，例如海光。

| 变量             | 说明             | 默认值     |
| -------------------- | ----------------------- | ----------- |
| `ROCM_SMI_LIB_PATH`  | ROCm SMI 库路径。  | (empty)     |
| `ROCM_HOME`          | ROCm 主目录。    | (empty)     |
| `ROCM_PATH`          | ROCm 路径。              | `/opt/rocm` |
| `ROCM_CORE_LIB_PATH` | ROCm 核心库路径。 | (empty)     |

### 部署器变量 { #deployer-variables }

| 变量                                                           | 说明                                                                                                                                                                                                                                                                                                                                               | 默认值                                         |
| ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `GPUSTACK_RUNTIME_DEPLOY`                                          | 使用的部署器。可选值：Auto、Docker、Kubernetes、Podman（实验性）。                                                                                                                                                                                                                                                                                 | `Auto`                                          |
| `GPUSTACK_RUNTIME_DEPLOY_API_CALL_ERROR_DETAIL`                    | 在部署时输出 API 调用错误详情。                                                                                                                                                                                                                                                                                                    | `1`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_PRINT_CONVERSION`                         | 在部署时输出转换结果。GPUStack Runtime 提供统一的 Workload 定义 API，并将其转换为具体容器运行时 API 调用（例如 Docker SDK、Kubernetes API、Podman SDK）。启用此选项后，在 INFO 日志中输出最终转换的 API 调用，便于调试。                       | `0`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_ASYNC`                                    | 启用异步部署。                                                                                                                                                                                                                                                                                                                           | `1`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_ASYNC_THREADS`                            | 线程池中的线程数。                                                                                                                                                                                                                                                                                                                  | (empty)                                         |
| `GPUSTACK_RUNTIME_DEPLOY_MIRRORED_NAME`                            | 部署器名称。                                                                                                                                                                                                                                                                                                                                 | (empty)                                         |
| `GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT_IGNORE_ENVIRONMENTS`  | 镜像部署时忽略的环境变量名称。                                                                                                                                                                                                                                                                                          | (empty)                                         |
| `GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT_IGNORE_VOLUMES`       | 镜像部署时忽略的卷挂载目标。                                                                                                                                                                                                                                                                                           | (empty)                                         |
| `GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_REGISTRY_USERNAME`      | 默认容器镜像仓库的用户名。如果 GPUStack runner 镜像托管在需要身份认证的仓库中，请在每个 GPUStack Worker（或包含 Worker 的 GPUStack Server）启动时，将此变量设为访问用户名。实际使用中，建议直接在容器运行时中配置访问用户名。 | (empty) |
| `GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_REGISTRY_PASSWORD`      | 默认容器镜像仓库的密码。如果 GPUStack runner 镜像托管在需要身份认证的仓库中，请在每个 GPUStack Worker（或包含 Worker 的 GPUStack Server）启动时，将此变量设为访问密码。实际使用中，建议直接在容器运行时中配置访问密码。 | (empty) |
| `GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_NAMESPACE`              | 默认 runner 容器镜像的命名空间。如果 GPUStack runner 镜像位于 `gpustack` 命名空间之外，例如 `gpustack-ai`，请将此变量设置为 `gpustack-ai`。对于多级命名空间，例如 `awesome.com/amazing-group/amazing-subgroup/gpustack-ai`，请通过 `--system-default-container-registry`（或 Worker 的 `system_default_container_registry` 配置键，或 `GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY` 环境变量）声明包含父命名空间的镜像仓库，例如 `--system-default-container-registry=awesome.com/amazing-group/amazing-subgroup`。 | `gpustack` |
| `GPUSTACK_RUNTIME_DEPLOY_IMAGE_PULL_POLICY`                        | 部署器的镜像拉取策略（例如 Always、IfNotPresent、Never）。                                                                                                                                                                                                                                                                                   | `IfNotPresent`                                  |
| `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY`                      | 部署时包含 Container Device Interface（CDI）规范的目录路径，或生成 CDI 规范的目标目录。                                                                                                                                                                                                    | `/var/run/cdi`                                  |
| `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_CDI`                     | 手动配置容器设备接口映射，告诉容器运行时应将哪些设备注入容器。例如 `nvidia.com/devices=nvidia.com/gpu;amd.com/devices=amd.com/gpu`。键为资源键，值为 Container Device Interface（CDI）键。                                                      | The default values named by each vendor         |
| `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES` | 手动配置运行时可见设备环境变量的映射，告诉容器运行时应将哪些设备注入容器。例如 `nvidia.com/devices=NVIDIA_VISIBLE_DEVICES;amd.com/devices=AMD_VISIBLE_DEVICES`。键为资源键，值为环境变量名称。                              | The default values named by each vendor         |
| `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_BACKEND_VISIBLE_DEVICES` | 手动配置后端可见设备环境变量的映射，告诉设备运行时（例如 ROCm、CUDA、OneAPI）在容器内使用哪些设备。例如 `nvidia.com/devices=CUDA_VISIBLE_DEVICES;amd.com/devices=ROCR_VISIBLE_DEVICES`。键为资源键，值为环境变量名称列表。 | The default values named by each vendor         |
| `GPUSTACK_RUNTIME_DEPLOY_RUNTIME_VISIBLE_DEVICES_VALUE_UUID`       | 对指定的运行时可见设备环境变量使用 UUID。                                                                                                                                                                                                                                                                                    | (empty)                                         |
| `GPUSTACK_RUNTIME_DEPLOY_BACKEND_VISIBLE_DEVICES_VALUE_ALIGNMENT`  | 对指定的后端可见设备环境变量启用值对齐。                                                                                                                                                                                                                                                                       | `ASCEND_RT_VISIBLE_DEVICES,NPU_VISIBLE_DEVICES` |
| `GPUSTACK_RUNTIME_DEPLOY_CPU_AFFINITY`                             | 为部署的工作负载启用 CPU 亲和性。                                                                                                                                                                                                                                                                                                               | `0`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_NUMA_AFFINITY`                            | 为部署的工作负载启用 NUMA 亲和性。启用后也会隐式启用 `GPUSTACK_RUNTIME_DEPLOY_CPU_AFFINITY`。                                                                                                                                                                                                                                        | `0`                                             |

#### Docker 部署器专用变量 { #docker-deployer-specific-variables }

| 变量                                            | 说明                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 默认值                            |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| `GPUSTACK_RUNTIME_DOCKER_HOST`                      | Docker 连接主机，用于覆盖默认 Docker 主机。                                                                                                                                                                                                                                                                                                                                                                                                                         | `http+unix:///var/run/docker.sock` |
| `GPUSTACK_RUNTIME_DOCKER_PAUSE_IMAGE`               | Docker 中 pause 容器使用的镜像。                                                                                                                                                                                                                                                                                                                                                                                                                                       | `gpustack/runtime:pause`           |
| `GPUSTACK_RUNTIME_DOCKER_UNHEALTHY_RESTART_IMAGE`   | Docker 中用于不健康重启的容器镜像。                                                                                                                                                                                                                                                                                                                                                                                                                               | `gpustack/runtime:health`          |
| `GPUSTACK_RUNTIME_DOCKER_RESOURCE_INJECTION_POLICY` | Docker 部署器的资源注入策略（例如 Env、CDI）。<br/>`Env`：通过标准环境变量注入资源，基于 `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES`。<br/>`CDI`：通过 CDI 注入资源，基于 `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_CDI`。                                                                                                                                                                         | `Env`                              |
| `GPUSTACK_RUNTIME_DOCKER_CDI_SPECS_GENERATE`        | 使用 CDI 资源注入策略时，在部署期间生成 CDI 规范，要求 `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY` 存在。仅当 `GPUSTACK_RUNTIME_DOCKER_RESOURCE_INJECTION_POLICY` 设置为 `CDI` 时生效。使用内置规则为部署器生成 CDI 规范；如果输出文件与其他工具（例如 NVIDIA Container Toolkit）生成的 CDI 规范冲突，请禁用此选项，并手动移除输出文件。 | `1`                                |

#### Kubernetes 部署器专用变量 { #kubernetes-deployer-specific-variables }

| 变量                                                     | 说明                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 默认值         |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| `GPUSTACK_RUNTIME_KUBERNETES_NODE_NAME`                      | 部署工作负载的目标 Kubernetes Node 名称。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | (empty)         |
| `GPUSTACK_RUNTIME_KUBERNETES_NAMESPACE`                      | 部署工作负载的目标 Kubernetes 命名空间。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | `default`       |
| `GPUSTACK_RUNTIME_KUBERNETES_DOMAIN_SUFFIX`                  | Kubernetes 服务的域名后缀。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | `cluster.local` |
| `GPUSTACK_RUNTIME_KUBERNETES_SERVICE_TYPE`                   | Kubernetes 服务类型。可选值：ClusterIP、NodePort、LoadBalancer。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | `ClusterIP`     |
| `GPUSTACK_RUNTIME_KUBERNETES_QUORUM_READ`                    | 是否为 Kubernetes 服务使用 quorum read。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | `0`             |
| `GPUSTACK_RUNTIME_KUBERNETES_DELETE_PROPAGATION_POLICY`      | Kubernetes 资源的删除传播策略。可选值：Foreground、Background、Orphan。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | `Foreground`    |
| `GPUSTACK_RUNTIME_KUBERNETES_RESOURCE_INJECTION_POLICY`      | Kubernetes 部署器的资源注入策略。可选值：Auto、Env、KDP。<br/>`Auto`：根据环境自动选择资源注入策略。<br/>`Env`：通过标准环境变量注入资源，依赖底层 Container Toolkit，并基于 `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES`。<br/>`KDP`：通过 Kubernetes Device Plugin 注入资源。                                                                                                                                                                                                                                                                                                            | `Auto`          |
| `GPUSTACK_RUNTIME_KUBERNETES_KDP_PER_DEVICE_MAX_ALLOCATIONS` | Kubernetes Device Plugin 中，单个设备的最大分配次数。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | `10`            |
| `GPUSTACK_RUNTIME_KUBERNETES_KDP_DEVICE_ALLOCATION_POLICY`   | Kubernetes Device Plugin 的设备分配策略。可选值：Auto、CDI、Env、Opaque。<br/>`Auto`：根据环境自动选择设备分配策略。<br/>`Env`：通过运行时可见设备环境变量分配设备，基于 `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES`，要求 Container Toolkit 支持。<br/>`CDI`：通过生成的 CDI 规范分配设备，基于 `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_CDI`，便于调试和排障；要求 `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY` 存在。<br/>`Opaque`：使用内置逻辑分配，便于部署，但较难排障。 | `Auto`          |
| `GPUSTACK_RUNTIME_KUBERNETES_KDP_CDI_SPECS_GENERATE`         | 在部署期间生成 CDI 规范，要求 `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY` 存在。仅当 `GPUSTACK_RUNTIME_KUBERNETES_KDP_DEVICE_ALLOCATION_POLICY` 设置为 `CDI` 时生效。使用内置规则为部署器生成 CDI 规范；如果输出文件与其他工具（例如 NVIDIA Container Toolkit）生成的 CDI 规范冲突，请禁用此选项，并手动移除输出文件。                                                                                                                                                                                                                                                                                 | `1`             |

#### Podman 部署器专用变量 { #podman-deployer-specific-variables }

!!! note

    Podman 部署器为实验性功能，需要 4.9 或更高版本。

| 变量                                          | 说明                                                                                                                                                                                                                                                                                                                                                                                                                      | 默认值                               |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| `GPUSTACK_RUNTIME_PODMAN_HOST`                    | Podman 连接主机，用于覆盖默认 Podman 主机。                                                                                                                                                                                                                                                                                                                                                            | `http+unix:///run/podman/podman.sock` |
| `GPUSTACK_RUNTIME_PODMAN_PAUSE_IMAGE`             | Podman 中 pause 容器使用的镜像。默认与 `GPUSTACK_RUNTIME_DOCKER_PAUSE_IMAGE` 相同。                                                                                                                                                                                                                                                                                                                | `gpustack/runtime:pause`              |
| `GPUSTACK_RUNTIME_PODMAN_UNHEALTHY_RESTART_IMAGE` | Podman 中用于不健康重启的容器镜像。默认与 `GPUSTACK_RUNTIME_DOCKER_UNHEALTHY_RESTART_IMAGE` 相同。                                                                                                                                                                                                                                                                                            | `gpustack/runtime:health`             |
| `GPUSTACK_RUNTIME_PODMAN_CDI_SPECS_GENERATE`      | 在部署期间生成 CDI 规范，要求 `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY` 存在。使用内置规则为部署器生成 CDI 规范；如果输出文件与其他工具（例如 NVIDIA Container Toolkit）生成的 CDI 规范冲突，请禁用此选项，并手动移除输出文件。默认与 `GPUSTACK_RUNTIME_DOCKER_CDI_SPECS_GENERATE` 相同。 | `1`                                   |
