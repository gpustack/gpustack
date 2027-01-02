---
translation_status: translated
---

# 可观测性 { #observability }

本文介绍如何使用 Prometheus 和 Grafana 监控 GPUStack Server、Worker 及 LLM 服务的运行时指标。

## 概述 { #overview }

GPUStack 为模型服务和 GPU 资源管理提供全面的指标集。通过集成 Prometheus 和 Grafana，用户可以实时收集、存储和可视化这些指标，从而高效监控和排查问题。

## 模型原生监控 { #native-model-monitoring }

在 **模型服务 → 部署** 中点击部署名称，可查看概览、监控、实例、GPU 资源和配置。监控分块可独立展开，并共用所选时间、实例和 PD 角色筛选。

- 运行时图表使用推理引擎指标，不以网关数据填补缺失的引擎样本。PD 时延标明实际观测角色，表示本地子请求，不自动等同完整客户端请求。
- 支持的时延统计为 Avg、P50、P95、P99。统计栏覆盖所选完整区间，趋势点使用页面注明的较短速率窗口。缺失观测保留空缺，不补零；未支持、不适用、失败与陈旧状态分别说明。
- GPU 和主机趋势使用带归属快照的稳定身份。升级 Worker 后开始采集新的稳定历史序列；旧 Worker 仍可提供设备的最新上报值。不根据 GPU 序号推测无法验证的旧历史。物理指标包含共享同一设备或主机的其他负载。
- 引擎历史覆盖当前实例及已观测的来源代次；硬件历史覆盖当前关联设备在记录归属下的观测，两者都不代表完整历史放置审计。

模型监控、模型 Dashboard 跳转和基准测试监控要求组织 Owner 或平台管理员权限。GPUStack 同时检查请求的部署或基准测试及关联资源是否可见。

Worker 和 GPU 的监控与 Dashboard 跳转按资源可见性授权。组织成员可以使用这些接口查看自己有权访问的资源。Grafana 和 Prometheus 的代理接口各自校验访问权限。

语义接口为 `GET /v2/models/{id}/metrics` 和 `GET /v2/models/{id}/resource-metrics`，只接受受控筛选，不接受客户端 PromQL。图表、表格和 CSV 导出共用同一份已授权结果。

## 内置可观测性（默认） { #built-in-observability-default }

默认情况下，GPUStack 会启动内嵌的 Prometheus 和 Grafana。可通过以下地址访问：

- **Prometheus**：`http://your_gpustack_server_host_ip/prometheus`
- **Grafana**：`http://your_gpustack_server_host_ip/grafana`

内置 Grafana 已配置匿名 Viewer 访问，并禁用登录表单。管理员凭据默认仍为 `admin` / `grafana`。

## 外部可观测性（可选） { #external-observability-optional }

如果希望使用外部 Prometheus/Grafana 环境，建议使用提供的 Docker Compose 文件：

运行以下命令克隆最新稳定版本：

```bash
LATEST_TAG=$(
    curl -s "https://api.github.com/repos/gpustack/gpustack/releases" \
    | grep '"tag_name"' \
    | sed -E 's/.*"tag_name": "([^"]+)".*/\1/' \
    | grep -Ev 'rc|beta|alpha|preview' \
    | head -1
)
echo "Latest stable release: $LATEST_TAG"
git clone -b "$LATEST_TAG" https://github.com/gpustack/gpustack.git
cd gpustack/docker-compose
```

启动前，将 `GPUSTACK_GRAFANA_URL` 设置为浏览器可访问的 Grafana URL，而不是 `grafana` 这类仅容器内可访问的主机名。Compose 文件默认将 `GPUSTACK_PROMETHEUS_URL` 指向 Compose 网络内的 `http://prometheus:9090`，以便 GPUStack 原生监控图表直接查询指标。

启动外部 Prometheus/Grafana（这会禁用内置环境）：

```bash
sudo docker compose -f docker-compose.external-observability.yaml up -d
```

如果已有外部 Prometheus/Grafana 环境，也可以改为手动配置：

1. **配置 Prometheus 抓取 GPUStack 指标**\
   为 GPUStack 指标端点（默认 `:10161`）和 Worker 发现端点添加目标。例如：

   ```yaml
   scrape_configs:
     - job_name: gpustack-worker-discovery
       scrape_interval: 5s
       http_sd_configs:
         - url: "http://<gpustack_server_host>:10161/metrics/targets"
           refresh_interval: 1m
     - job_name: gpustack-server
       scrape_interval: 10s
       static_configs:
         - targets: ["<gpustack_server_host>:10161"]
   ```

   `tunnel` 代理模式的 Worker 只能通过服务端正向代理（默认端口 `30079`）访问，该代理会对中继的每个请求进行认证。要抓取这些 Worker 的指标，请添加一个把集群注册令牌作为代理跳凭证的抓取作业。在 UI 中添加 Worker 时，所示命令中包含该令牌。请妥善保管，因为它也可用于将 Worker 加入集群。在 UI 中创建的 API 密钥会被拒绝（401）。使用默认的内嵌网关时，该端口只接受来自 Server 容器内部的连接：

   ```yaml
     - job_name: gpustack-proxy-worker-discovery
       scrape_interval: 5s
       proxy_url: "http://<gpustack_server_host>:30079"
       authorization:
         credentials: "<cluster_registration_token>"
       http_sd_configs:
         - url: "http://<gpustack_server_host>:10161/metrics/proxy-targets"
           refresh_interval: 1m
   ```
2. **将 GPUStack 仪表盘导入 Grafana**\
   使用 `docker-compose/grafana/grafana_dashboards/` 目录中提供的仪表盘作为起点。
3. **将 GPUStack 指向你的 Grafana 和 Prometheus**\
   将 `GPUSTACK_GRAFANA_URL` 设置为浏览器可访问的 Grafana URL 以支持仪表盘重定向，并将 `GPUSTACK_PROMETHEUS_URL` 设置为 GPUStack Server 可访问的 Prometheus 基础 URL，以便原生监控图表查询指标。

## 访问指标 { #accessing-metrics }

- **GPUStack 指标端点**：\
  在 `http://<gpustack_server_host>:10161/metrics` 访问指标。
- **GPUStack Worker 指标目标**：\
  在 `http://<gpustack_server_host>:10161/metrics/targets` 访问指标。
- **Prometheus UI**：\
  默认通过 `http://<host>:19090` 访问 Prometheus，或使用 `--builtin-prometheus-port` / `GPUSTACK_BUILTIN_PROMETHEUS_PORT` 配置的端口。
- **Grafana UI**：\
  默认通过 `http://<host>:13000` 访问 Grafana，或使用 `--builtin-grafana-port` / `GPUSTACK_BUILTIN_GRAFANA_PORT` 配置的端口。内置 Grafana 已配置匿名 Viewer 访问，并禁用登录表单。管理员凭据默认仍为 `admin` / `grafana`。

## 推理日志和追踪 { #inference-logs-and-traces }

通过响应头 `X-GPUStack-Request-Id` 可以查询推理日志、Trace 和用量记录。内置网关始终会添加此响应头。Docker Server 默认将 Trace 上报到内置 Tempo。Helm Server release 默认部署独立的 Tempo 工作负载。日志上报独立配置，需要指定日志端点。

在原生模式（禁用网关）下，GPUStack 始终会为每个推理请求生成平台 UUID，通过响应头 `X-GPUStack-Request-Id` 返回，并记录到用量明细中。启用 trace 或日志导出后，还会覆盖转发给下游的请求中的客户端 `X-Request-Id`，使 Worker 和引擎日志、trace 以及用量记录共享同一个 ID。客户端应将返回的平台 ID 与自己的业务请求 ID 建立对应关系。两种导出均关闭时，GPUStack 保留向下游转发的客户端 `X-Request-Id`，但仍会返回 `X-GPUStack-Request-Id` 响应头。

| 追踪目标或配置 | Docker | Helm |
| --- | --- | --- |
| 内置 Tempo | Server 默认启用 | Server release 默认启用 |
| 外部 OTLP/gRPC 接收端 | 设置 `GPUSTACK_TRACE_OTLP_ENDPOINT` | 设置 `tracing.endpoint` |
| 内置 Tempo 的块保留时间（默认 `168h`） | 设置 `GPUSTACK_BUILTIN_TEMPO_RETENTION` | 设置 `tracing.tempo.retention` |
| 禁用追踪 | 设置 `GPUSTACK_DISABLE_TRACING=true` | 设置 `tracing.enabled=false` |

Tempo 会在定期清理时移除过期的块。保留时间控制块的保留期限。磁盘总用量取决于接收的 Trace 数据量，以及预写日志（WAL）、数据压缩合并和待删除块占用的空间。

估算保留块的空间时，用每秒写入的 Trace 数乘以每条 Trace 对应的平均磁盘块字节数，再乘以保留秒数。以演算为例，假设每秒 10 个请求、100% 采样、每个采样请求产生一条 Trace，且每条 Trace 对应的磁盘块平均占 1,000 字节。每天约产生 864 MB 的块，七天约 6.05 GB。若假设再预留 50%，总量约为 9.1 GB。请在有代表性的负载下测量每条 Trace 对应的块字节数，以及 WAL、压缩合并和待删除块的峰值占用，据此确定所需容量和余量。

部署详情的 `Request Tracing` 标签页默认查近 24 小时，首批最多显示 20 条匹配的平台请求。组织所有者和平台管理员可以查看其有权访问的模型的链路。可指定时间范围，按实例、HTTP 状态或最小请求耗时筛选。要定位某次请求，请粘贴完整的 `X-GPUStack-Request-Id`。使用外部 Tempo 时，通过 `GPUSTACK_TRACE_QUERY_URL` 或 `tracing.queryURL` 配置查询端点。

检查 `GET /v2/models/{id}/request-traces/capabilities`。查询要求 `tracing_enabled` 和 `trace_query_configured` 均为 `true`。前者为假时检查追踪上报；仅后者为假时检查 Server 的 Tempo 查询客户端和 HTTP 端点（`GPUSTACK_TRACE_QUERY_URL` 或 Helm 的 `tracing.queryURL`）。仅配置 OTLP 接收端无法查询。

使用[企业版资源池](https://docs.gpustack-enterprise.ai/enterprise/resource-pools/#investigate-a-slow-request-with-request-traces)时，依次检查 `pool.queue_wait`（等卡）、`pool.drain_previous`（等待上个模型的在途请求结束）和 `pool.model_switch`（启动下个模型）。若切换耗时最长，将实例启动日志与池内切换记录对照。未配置追踪查询时，有权限的用户仍可查看切换记录。

点击**加载更多**可按相同条件追加查询。每次点击只搜索一次。结果为样本，请求密集时可能无法展示全部记录。发生 fallback 时，两个模型下可能各有一条记录。收到 HTTP 200 后断开的流式请求可以同时匹配 **2xx** 和**已断开**。打开请求详情可查看最终结果、重试过程和已采集的 Router、Prefill 及 Decode 阶段。直接访问实例的调用不会出现在列表中。

接口 `GET /v2/models/{id}/request-traces` 支持 `q`（精确匹配平台请求 ID）、`window` 或 `start` 和 `end`（Unix 秒）、`instance_id`（平台入口实例）、`http_status`、`min_duration_ms` 和 `page_size`（1–200）。如返回 `next_query`，保留筛选条件，用其中的参数替换 `window` 继续查询。相邻批次可能重叠，按 `trace_id` 和 `entry_span_id` 组合去重。`truncated` 为真表示结果不完整，可能是跳过了请求密集的时段，或 Tempo 未完成全部查询任务。如果 Tempo 报告查询未完成且没有匹配结果，接口会返回 HTTP 503，调用方可重试。

使用外部 Tempo 时，每套 GPUStack 必须使用独立的 Tempo 实例或租户。若多套 GPUStack 共用一个 Tempo 集群，请将每套 GPUStack 的写入端点和查询端点都路由到各自的专属租户。模型 ID 仅在本套 GPUStack 内唯一，共享租户可能导致用户看到另一套 GPUStack 中相同模型 ID 的请求。

启用日志上报后，Server 和 Worker 将日志以单一 JSON 流写入容器控制台。Alloy 同时读取该日志流和受支持格式的引擎日志。要检查丢弃的记录，请查看 Alloy 的 `otelcol_processor_filter_logs_filtered_total` 指标中的 `engine_format` 或 `higress_format` 组件。引擎过滤器会丢弃缺少可识别日志前缀的独立纯文本行。

对于标准 vLLM 和 SGLang 启动方式，GPUStack 会自动配置已启用的日志上报（`vLLM >= 0.10.1`、`SGLang >= 0.5.9`）以及受管 Runner 镜像的 Trace 上报（`vLLM >= 0.17.0`、`SGLang >= 0.5.12`）。托管 PD Router 配方应用各自支持的可观测性默认设置。旧版本或自定义镜像保持原有启动行为，并继续支持显式遥测配置，且显式设置始终优先。

要关闭单个部署的引擎和托管 PD Router 的自动追踪，请在该部署的**高级配置 → 环境变量**中设置 `GPUSTACK_DISABLE_ENGINE_TRACING=1`，然后重启实例。网关和 Worker 的追踪继续遵循全局设置。移除变量后，下次启动将恢复自动追踪。

托管引擎使用实例专属凭据访问 Worker 本地追踪代理。使用内置 Tempo 时，内置网关和 Helm Ingress 会把 `POST /v2/traces/otlp` 转交给独立进程 `trace-ingest`。它查询数据库，校验 Worker 凭证和实例归属，然后将通过校验的追踪数据转发给 Tempo。Higress 自身的追踪数据仍直接发往 Tempo。Tempo 写入要求双向 TLS，客户端凭据仅供平台组件使用。对外推理入口生成新的 trace ID，不继承调用方提供的追踪上下文。

接收进程最多同时处理 16 批上报，最多使用 4 个数据库连接。并发已满或上报超过 4 秒时，接收进程和主 API 都会返回 HTTP 503。接收进程还将多个请求共用的 Worker 凭证查询限制在 2 秒内。可在内部接收端口（默认 `30082`）单独请求 `GET /healthz`，检查进程是否可用。该检查不代表数据已写入 Tempo，Server API 有独立的健康检查。

如果 Worker 在注册时获得新的 API key，请重启通过该 Worker 本地代理上报 trace 的模型实例，使它们获得新的追踪凭据。普通 Worker 重启沿用同一个 API key 时，现有追踪凭据仍然有效。

外部接收端的认证和网络隔离由运维方负责。必须阻止工作负载容器绕过认证入口直接写入共享接收端；可访问但无认证的接收端不提供租户隔离。平台凭据和 Worker 数据目录不可向工作负载容器开放；拥有宿主机级权限的容器需要独立的可信 Worker。在部署时配置追踪直连外部接收端或禁用追踪，都会停止内置 Tempo。

平台管理员可在**设置 > 可观测性**中分别启用追踪导出和日志导出，两项均为**实验性功能**。首次使用前，Docker 部署需设置 `GPUSTACK_MANAGED_TRACE_EXPORT=true` 或 `GPUSTACK_MANAGED_LOG_EXPORT=true`，再重建 Server 容器。Helm 部署需在 Server 所在的 release 中启用 `tracing.managedExport` 或 `logging.managedExport` 并执行升级。托管追踪保留内置 Tempo，另向外部接收端发送一份追踪数据。同一信号不能同时配置直连目标。日志采集需要相应的日志源读取权限。

如需采集独立 Docker Worker 的日志，还需在该 Worker 上设置 `GPUSTACK_MANAGED_LOG_EXPORT=true`。Worker 连接 Server 时必须使用证书可验证的 HTTPS 地址。外部采集器凭据只在 Server 上配置。仅含 Worker 的 Helm release 继续使用自己的日志目标。

分别填写 OTLP/gRPC 追踪地址（`host:port`）和完整的 OTLP/HTTP 日志 URL。保存 `Authorization` 需要[系统设置加密密钥（自动生成或由 `GPUSTACK_SYSTEM_SETTINGS_KEY` 指定）](../environment-variables.md#authentication-security)，追踪需启用 TLS，日志需使用 HTTPS。可选测试会从 Server 发送一条样本，不会保存配置。测试成功表示接收端已接受该样本。Server 会在保存后的几秒内加载新配置。导出涵盖所有组织。过载或接收端故障可能导致部分数据丢失，请在接收端核对实际投递情况。

### 配置 Docker { #configure-docker }

1. 若要启用日志上报，请在 Server 和每个上报日志的独立 Worker 上设置 `GPUSTACK_LOG_OTLP_ENDPOINT=http://<collector-host>:4318/v1/logs`。挂载 `/var/run/docker.sock:/var/run/docker.sock`，并使用支持 `docker logs` 的日志驱动。
2. 若要将 Trace 上报到外部接收端，请在 Server 和每个独立 Worker 上设置 `GPUSTACK_TRACE_OTLP_ENDPOINT=<collector-host>:4317`。如需让远程 Worker 使用内置 Tempo，请参见[为现有 Docker Worker 启用追踪](../upgrade/cluster.md#enable-tracing-on-existing-docker-workers)。
3. 将 `<collector-host>` 替换为这些容器可访问的名称或地址。用 `docker run -e` 传入环境变量，或在 Compose 文件的 `environment` 中设置，再重新创建容器。

Docker 在同一个 GPUStack 容器中启动 Tempo 和 Alloy。Tempo 将 WAL 和块存放在 `<data_dir>/tempo` 下，查询和 OTLP 写入默认均仅监听回环地址（`127.0.0.1`）。独立的 Docker Worker 会自动通过 Server 已认证的追踪写入 API 转发本机 Worker 和引擎的 Span，无需对外暴露 `4317` 端口。Trace 文件的生命周期随 Server 数据卷。若要调整块保留时间，请在 Server 上设置 `GPUSTACK_BUILTIN_TEMPO_RETENTION`，然后重新创建容器。

如果同一套 GPUStack 部署中的多个 Docker Server 副本通过负载均衡对外提供服务，请在各副本上配置 `GPUSTACK_TRACE_OTLP_ENDPOINT` 和 `GPUSTACK_TRACE_QUERY_URL`，让所有副本共用同一个外部 Tempo 实例或租户。若各副本使用独立的内置 Tempo，不同副本返回的列表可能不一致，列表中的部分 Trace 也可能无法打开详情。

修改 `GPUSTACK_BUILTIN_TEMPO_OTLP_LISTEN_ADDRESS` 不会关闭双向 TLS。Worker 使用 Server API，不接收 Tempo 客户端证书。若 Tempo 配置准备失败，容器启动会报错退出。

### 配置 Helm { #configure-helm }

1. 在各 GPUStack release 的 Helm values 中配置端点。设置 `logging.endpoint` 以启用日志上报，设置 `tracing.endpoint` 以使用外部追踪接收端。仅部署 Worker 的 release 可以通过设置 `tracing.endpoint` 使用 Server 的接收端。

   ```yaml
   logging:
     endpoint: "http://<collector-host>:4318/v1/logs"
   tracing:
     endpoint: "<collector-host>:4317"
   ```

2. 将 `<collector-host>` 替换为接收端的地址，再升级 Helm release。如果 Collector 位于其他命名空间，请使用带命名空间的 Service DNS 名称。

内置 Higress 网关默认写入 JSON 访问日志。若要更改日志格式，请在 Helm values 中设置 `higress-core.meshConfig.accessLogEncoding` 和 `higress-core.meshConfig.accessLogFormat`。

Tempo 和 Alloy 镜像使用 `global.hub`，默认值为 `docker.io`。将镜像同步到私有仓库时，请保留 `gpustack/mirrored-tempo` 和 `gpustack/mirrored-alloy` 仓库路径。

Chart 将 Tempo 与 Server Pod 独立部署，默认在 `/var/tempo` 挂载 `emptyDir`。替换 Tempo Pod 时，此卷中的历史 Trace 会丢失。若要在 Pod 替换后保留 Trace，请将 `tracing.tempo.existingClaim` 设为 release 所在命名空间中已有的 PVC。存储卷必须允许 UID 或组 `10001` 写入。若要调整块保留时间，请设置 `tracing.tempo.retention` 并升级 release。 保留时间为空或无效时使用 `168h`。

同一 release 中的 Worker 默认通过 Server 内部服务的专用端口上报。远程 Worker 使用 Ingress 地址时，向该地址的 `POST /v2/traces/otlp` 上报。Ingress 将这条路径转发给同一个接收进程。接收进程先校验 Worker 凭证和认证策略，再分配上传名额。接收端口（默认 `30082`）只需在内部网络开放。直连 API 端口的请求仍由主进程处理。Server 和内置 Higress 使用双向 TLS 写入 Tempo，推理容器不持有 Tempo 客户端凭据。

对于 GitOps 部署，在 Server release 所在命名空间创建 Secret，并将名称设为 `tracing.tempo.queryTLSSecretName`。Secret 应包含 `ca.crt`、`server.crt`、`server.key`、`client.crt` 和 `client.key`。服务端证书必须覆盖 `<release>-tempo.<namespace>.svc.<cluster-domain>`。更新服务端和客户端证书时使用同一个 CA。创建新 Secret 并更新 Helm values 中的名称，使 Tempo 和 Server Pod 使用新证书完成更新。 还需包含 `tls.crt` 和 `tls.key`，内容分别与 `client.crt` 和 `client.key` 相同，供 Higress 通过 SDS 获取。升级后重启现有模型实例，以配置实例专属追踪凭据。

更改 Trace 上报端点后，请重启或重新部署正在运行的模型实例。

### 对上报日志脱敏 { #redact-exported-logs }

Alloy 可以在上报前将日志正文、异常堆栈和 `path` 中匹配的内容替换为 `***`。请提供由非空 RE2 正则表达式组成的列表，空列表会关闭脱敏。请求 ID、Trace ID 和 Span ID 仍可用于关联查询。

在 Docker 中，将 `GPUSTACK_LOG_REDACT_PATTERNS` 作为 JSON 字符串数组传给每个上报日志的容器。下面的示例会掩码电子邮件地址和中国大陆手机号码。

```bash
GPUSTACK_LOG_REDACT_PATTERNS='["(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+[.][A-Z]{2,}","\\b1[3-9][0-9]{9}\\b"]'
```

在 Helm 中，为每个上报日志的 release 设置等效的 YAML 列表。

```yaml
logging:
  redactPatterns:
    - '(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+[.][A-Z]{2,}'
    - '\b1[3-9][0-9]{9}\b'
```

重新创建 Docker 容器或升级 Helm release 以应用规则，并在日志后端按 `request_id` 检查已上报的记录。规则适用于 GPUStack 管理的 Alloy 新上报的日志。通过 `docker logs`、`kubectl logs` 或运行时日志文件仍可访问原始记录。此前已上报的记录和 Trace 不受这些规则影响。

对于 Docker 日志上报，格式错误的 `GPUSTACK_LOG_REDACT_PATTERNS` 会使预运行步骤在 GPUStack 服务启动前退出，因此容器无法完成启动。该值必须是有效的 JSON 数组，且其中每一项都必须是非空字符串。容器日志会报告 `Failed to pre-check the configuration: GPUSTACK_LOG_REDACT_PATTERNS must be a JSON array of strings`，或通过 `GPUSTACK_LOG_REDACT_PATTERNS[<index>] must be a non-empty RE2 expression` 指出有问题的条目。修正 JSON 或所指出的条目，然后重新创建容器。此预运行检查不会编译非空的 RE2 表达式；Alloy 无法编译的表达式仍可能导致日志停止上报，而 GPUStack 继续处理请求。

### 查询请求 { #look-up-a-request }

1. 向正在运行的聊天模型发送请求并保留响应头。将 `<gpustack-host>`、`<api-key>` 和 `<model-name>` 替换为实际部署的值。推理权限参见 [API 密钥管理](api-key-management.md)。

   ```bash
   curl --silent --show-error --no-buffer \
     --dump-header response-headers.txt \
     'http://<gpustack-host>/v1/chat/completions' \
     --header 'Authorization: Bearer <api-key>' \
     --header 'Content-Type: application/json' \
     --data '{"model":"<model-name>","messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":8,"stream":true}'

   grep -i '^X-GPUStack-Request-Id:' response-headers.txt
   ```

2. 在日志后端按请求发生时间设置搜索范围，并按 `request_id` 日志属性筛选。使用 OTLP 资源属性 `service.name` 可选择 `higress`、`gpustack.server`、`gpustack.engine` 等来源。如果记录包含 `worker_id`、`model_instance_id` 或 `role`，可以进一步缩小范围。
3. 如果日志记录带有 OTLP Trace ID，可在追踪后端按该 ID 查询。启用追踪后，即使关闭日志上报，也可以通过 Span 属性 `gpustack.request_id` 搜索平台请求 ID。

### Loki 和 Grafana 示例 { #example-with-loki-and-grafana }

1. 对于[启用了 OTLP 写入和结构化元数据](https://grafana.com/docs/loki/latest/send-data/otel/)的 Loki，在 `GPUSTACK_LOG_OTLP_ENDPOINT` 或 `logging.endpoint` 中设置完整的写入 URL，例如 `http://<loki-host>:3100/otlp/v1/logs`。将 `GPUSTACK_TRACE_OTLP_ENDPOINT` 或 `tracing.endpoint` 设为 Span 上报组件可访问的 Tempo OTLP/gRPC 地址。在 Grafana 中使用 Loki 和 Tempo 的 HTTP 查询 URL 配置数据源。
2. 在 Grafana 的 `Explore` 中选择 Loki 并设置请求所在的时间范围。将 `<request-id>` 替换为响应头 `X-GPUStack-Request-Id` 的值。Loki 的默认 OTLP 映射将 `service.name` 转换为流标签 `service_name`，并将 `request_id` 保存为结构化元数据。

   ```logql
   {service_name=~"higress|gpustack[.](server|worker|engine)"} | request_id="<request-id>"
   ```

   若记录带有相应字段，可追加 `| worker_id="<worker-id>"` 或 `| model_instance_id="<instance-id>"` 来缩小结果范围。
3. 若结果包含 `trace_id`，可将其复制到 Tempo 数据源的 `TraceQL` 查询字段。若要直接从日志打开 Trace，请配置 Loki 的[派生字段](https://grafana.com/docs/grafana/latest/datasources/loki/configure/#derived-fields)，类型设为 `Label`，匹配 `^trace_id$`，并使用 `${__value.raw}` 作为链接到 Tempo 数据源的查询。

在外部平台配置留存和访问权限。若租户用户可查询其中的数据，请在该平台执行租户隔离。

!!! tip "查找 PD 引擎日志"

    对于 SGLang Mooncake，使用 `request_id` 查找两个引擎的日志，并使用 `pd_attempt_id` 区分派发尝试。对于 vLLM NIXL，先按 `request_id` 查找入口日志，再用其中的 `pd_coordinator_id` 查询两端引擎日志。如果入口日志缺少此字段，可按请求时间和实例缩小 Prefill 日志的范围，确认匹配记录后复制其 `pd_coordinator_id`。

### 系统健康与导出日志查询 { #system-health-and-exported-log-queries }

平台管理员可以通过 GPUStack REST API、内置[智能助手](assistant.md)或 [MCP 服务器](../integrations/mcp-server.md)直接检查控制面健康状态并查询导出的 Loki 日志：

- **控制面健康状态**（`GET /v2/system/health`、`inspect_system_health` 工具）：返回数据库探测延迟、Event Bus 订阅者队列饱和度、异常 Worker 与模型实例，以及日志导出、日志查询、链路追踪和追踪查询的配置状态。无需配置日志查询后端即可使用。
- **导出系统日志**（`GET /v2/system/logs`、`query_system_logs` 工具）：通过有界的结构化过滤条件查询 Loki 中已导出的日志（`service`：`all`、`gpustack.server`、`gpustack.worker`、`higress` 或 `gpustack.engine`；最低日志级别 `severity`（`ERROR`、`WARNING` 或 `INFO`）；`request_id`；`trace_id`；`worker_id`；`model_id`；`model_instance_id`；`keyword`；时间窗口最长 24 小时，默认 `15m`；`limit` 最多 100 条）。返回诊断文本中识别到的凭据会被自动脱敏。

要通过 `/v2/system/logs` 或 `query_system_logs` 搜索已有日志，请在**设置 > 可观测性 > Loki 查询**中单独配置 Loki 基础 URL。可选的 `Authorization` 请求头要求使用 HTTPS，查询凭据与日志导出凭据相互独立。更换 URL 时，须重新填写或清除查询凭据。测试不会保存配置，没有匹配结果也算查询成功。设置页允许使用私有网段的目标地址，但会拦截回环地址和元数据服务地址。

也可以在部署时配置查询。显式指定以下任一参数后，设置页中的整个 Loki 查询组将只读。

- `--log-query-url` / `GPUSTACK_LOG_QUERY_URL`：Loki HTTP(S) 基础 URL（例如 `https://loki.example.com:3100`）。
- `GPUSTACK_LOG_QUERY_AUTHORIZATION`：可选，用于需要认证的 HTTPS Loki 端点的 `Authorization` 请求头值。
- `--log-query-ca-file` / `GPUSTACK_LOG_QUERY_CA_FILE`：可选，用于 HTTPS Loki 端点的自定义 CA 证书包路径。

`GPUSTACK_LOG_QUERY_AUTHORIZATION` 与 `--log-query-ca-file` / `GPUSTACK_LOG_QUERY_CA_FILE` 均要求 `GPUSTACK_LOG_QUERY_URL` 使用 `https://`。

命令行参数优先于环境变量，环境变量优先于 YAML。若覆盖配置时改变了 Loki 的协议、主机或端口，请在同一配置来源中重新设置或显式清空继承的授权头和 CA 文件路径，否则服务器会拒绝启动。切换到需要认证的端点时，请用环境变量同时设置 URL 和凭据。

## 从旧版 Compose 配置迁移 { #migration-from-older-compose-setups }

如果此前使用 Docker Compose 在 GPUStack 之外运行 Prometheus/Grafana：

- **保留外部可观测性（建议用于保持连续性）**：\
  继续运行现有 Prometheus/Grafana 容器。将 Prometheus 抓取目标更新为新的 GPUStack 指标端点，将 `GPUSTACK_GRAFANA_URL` 设置为浏览器可访问的 Grafana URL，并将 `GPUSTACK_PROMETHEUS_URL` 设置为 GPUStack Server 可访问的 Prometheus 基础 URL。

- **切换到内置可观测性**：\
  停止旧 Prometheus/Grafana 容器，然后使用最新的 `docker-compose.server.yaml`（仅 GPUStack）。内置 Grafana/Prometheus 会接管。旧 Prometheus 的历史指标不会迁移；如需保留访问，可以将旧环境以只读方式保留。

## 自定义指标映射 { #customizing-metrics-mapping }

GPUStack 支持通过配置 API 动态自定义指标映射，无需重启服务即可更新运行时引擎指标到 GPUStack 指标的映射方式。配置集中在 GPUStack Server 上管理，可通过 HTTP API 访问或修改。

### API 端点 { #api-endpoints }

- **获取当前指标配置**

  - GET `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config`
  - 以 JSON 格式返回当前指标映射配置。

- **更新指标配置**

  - POST `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config`
  - 接受 JSON 请求体，更新指标映射配置。更改会立即对所有 Worker 生效。

- **获取默认指标配置**
  - GET `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/default-config`
  - 以 JSON 格式返回默认指标映射配置，便于参考或重置。

### 使用示例 { #example-usage }

**获取当前配置：**

```bash
curl http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config
```

**更新配置：**

```bash
curl -X POST http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config \
     -H "Content-Type: application/json" \
     -d @custom_metrics_config.json
```

_（其中 `custom_metrics_config.json` 是你的新配置文件）_

**获取默认配置：**

```bash
curl http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/default-config
```

> **说明**：配置必须采用有效的 JSON 格式。

## GPUStack 暴露的指标 { #metrics-exposed-by-gpustack }

以下指标由 GPUStack 暴露，可由 Prometheus 抓取。每个指标都包含用于识别集群、Worker、模型和实例的层级标签。

### LLM 服务运行时指标 { #llm-serving-runtime-metrics }

| 指标名称 | 类型 | 描述 |
| --- | --- | --- |
| gpustack:num_requests_running | Gauge | 当前正在处理的请求数。 |
| gpustack:num_requests_waiting | Gauge | 队列中等待的请求数。 |
| gpustack:num_requests_swapped | Gauge | 换出到 CPU 的请求数。 |
| gpustack:prefix_cache_hit_rate | Gauge | 前缀缓存命中率。 |
| gpustack:kv_cache_usage_ratio | Gauge | KV 缓存使用比例，1.0 表示全部使用。 |
| gpustack:prefix_cache_queries | Counter | 前缀缓存查询数（token 总数）。 |
| gpustack:prefix_cache_hits | Counter | 前缀缓存命中数（token 总数）。 |
| gpustack:prompt_tokens | Counter | 已处理的预填充 token 总数。 |
| gpustack:generation_tokens | Counter | 已生成的 token 总数。 |
| gpustack:request_prompt_tokens | Histogram | 每个请求处理的预填充 token 数。 |
| gpustack:request_generation_tokens | Histogram | 每个请求处理的生成 token 数。 |
| gpustack:time_to_first_token_seconds | Histogram | 生成首个 token 的时间。 |
| gpustack:inter_token_latency_seconds | Histogram | 上一个 token 生成后，到生成下一个 token 的时间。 |
| gpustack:time_per_output_token_seconds | Histogram | 每个生成 token 所用的时间。 |
| gpustack:e2e_request_latency_seconds | Histogram | 端到端请求延迟。 |
| gpustack:request_success | Counter | 成功请求总数。 |
| gpustack:request_preemptions | Counter | 引擎发生的抢占总次数。 |

这些指标按照 metrics_config.yaml 中的定义，从不同运行时引擎（vLLM、SGLang、MindIE）映射而来。

### Worker 指标 { #worker-metrics }

| 指标名称 | 类型 | 描述 |
| --- | --- | --- |
| gpustack:worker_status | Gauge | Worker 状态（包含 state 标签）。 |
| gpustack:worker_node_os | Info | Worker 节点的操作系统信息。 |
| gpustack:worker_node_kernel | Info | Worker 节点的内核信息。 |
| gpustack:worker_node_uptime_seconds | Gauge | Worker 节点运行时长，单位为秒。 |
| gpustack:worker_node_cpu_cores | Gauge | Worker 节点的 CPU 总核数。 |
| gpustack:worker_node_cpu_utilization_rate | Gauge | Worker 节点的 CPU 利用率。 |
| gpustack:worker_node_memory_total_bytes | Gauge | Worker 节点内存总量，单位为字节。 |
| gpustack:worker_node_memory_used_bytes | Gauge | Worker 节点已用内存，单位为字节。 |
| gpustack:worker_node_memory_utilization_rate | Gauge | Worker 节点内存利用率。 |
| gpustack:worker_node_gpu | Info | Worker 节点的 GPU 信息。 |
| gpustack:worker_node_gpu_cores | Gauge | Worker 节点的 GPU 总核心数。 |
| gpustack:worker_node_gpu_utilization_rate | Gauge | Worker 节点的 GPU 利用率。 |
| gpustack:worker_node_gpu_temperature_celsius | Gauge | GPU 温度，单位为摄氏度。 |
| gpustack:worker_node_gpu_power_limit_watts | Gauge | GPU 功耗管理上限，单位为瓦。 |
| gpustack:worker_node_gpu_power_used_watts | Gauge | GPU 功耗，单位为瓦。 |
| gpustack:worker_node_gram_total_bytes | Gauge | GPU RAM 总量，单位为字节。 |
| gpustack:worker_node_gram_allocated_bytes | Gauge | 已分配 GPU RAM，单位为字节。 |
| gpustack:worker_node_gram_used_bytes | Gauge | 已用 GPU RAM，单位为字节。 |
| gpustack:worker_node_gram_utilization_rate | Gauge | GPU RAM 利用率。 |
| gpustack:worker_node_filesystem_total_bytes | Gauge | 文件系统总大小，单位为字节。 |
| gpustack:worker_node_filesystem_used_bytes | Gauge | 文件系统已用大小，单位为字节。 |
| gpustack:worker_node_filesystem_utilization_rate | Gauge | 文件系统利用率。 |

### GPUStack Server 指标 { #server-metrics }

| 指标名称 | 类型 | 描述 |
| --- | --- | --- |
| gpustack:cluster | Info | 集群信息（ID、名称、提供商）。 |
| gpustack:cluster_status | Gauge | 集群状态（包含 state 标签）。 |
| gpustack:model | Info | 模型信息（ID、名称、运行时、来源、类别）。 |
| gpustack:model_desired_instances | Gauge | 各角色的期望实例数之和，部署停止时为 0。 |
| gpustack:model_running_instances | Gauge | 运行中的实例数，包括路由实例和正在排空请求的实例。 |
| gpustack:model_unready_instances | Gauge | 各角色的就绪实例缺口之和。某一角色多出的实例不会抵消其他角色的缺口。 |
| gpustack:model_instance_status | Gauge | 每个模型实例的状态（包含 state 标签）。 |
| gpustack:model_instance_restart_count | Gauge | 模型实例重启次数。 |
| gpustack:model_instance_latest_restart_time | Gauge | 模型实例最近重启时间，以 Unix 时间戳秒数表示。 |
| gpustack:server_gc_full_duration_seconds    | Histogram | 服务端完整垃圾回收（第 2 代）的耗时，单位为秒。 |

在大规模集群中，频繁的完整垃圾回收可能延迟 API 请求。启用服务端指标后，使用 `100 * rate(gpustack:server_gc_full_duration_seconds_sum[15m])` 估算每个服务端进程花在完整回收上的时间占比（%），并对照请求延迟和进程常驻内存（RSS）。

服务端默认保留 Python 的 GC 阈值。如需试验降低完整回收频率，可在服务端设置 [`GPUSTACK_SERVER_GC_THRESHOLD2=500`](../environment-variables.md#server-garbage-collection) 并重启。`threshold2` 末尾的 `2` 指 Python 最老的第 2 代。阈值以第 1 代回收的次数为单位，是否触发完整回收还取决于 [Python 的其他条件](https://docs.python.org/3.11/library/gc.html#gc.set_threshold)。worker 保持原有设置。较高的阈值可能让不可达对象保留更久，增加内存占用，也无法限制单次回收的时长。移除该环境变量并重启服务端即可还原。

### 事件总线指标 { #event-bus-metrics }

| 指标名称 | 类型 | 描述 |
| --- | --- | --- |
| gpustack:bus_subscribers | Gauge | 每组 `topic` + `source` 的活跃总线订阅者数（多个订阅者可以共享 `source=streaming`，每条打开的 watch 流对应一个订阅者）。 |
| gpustack:bus_queue_depth | Gauge | 共享 `topic`+`source` 的订阅者中的最大队列深度。 |
| gpustack:bus_queue_capacity | Gauge | 每个订阅者的队列 maxsize（参见下方环境变量设置）。 |
| gpustack:bus_queue_full | Gauge | 共享 `topic`+`source` 的任一订阅者队列已满时为 1。 |
| gpustack:bus_queue_saturation_ratio | Gauge | `[0, 1]` 范围内最大的 `qsize / maxsize`。持续 > 0.8 ⇒ 消费者处理缓慢。 |
| gpustack:bus_subscriber_latest_keys | Gauge | 等待合并后 UPDATED 事件投递的 ID 最大数量（`latest_by_key` 的大小）。 |
| gpustack:bus_events_total | Counter | 对共享 `topic`+`source` 的订阅者求和的累计事件数。附加标签：`kind`、`event_type`。 |

> **说明**：所有指标均带有相关标识符标签（集群、Worker、模型、实例、用户），便于细粒度监控和筛选。

## 高速网络（InfiniBand / RoCE）链路健康 { #high-speed-network-infiniband-roce-link-health }

Linux GPUStack Worker 通过端口 `10151` 上的内置 Worker `MetricExporter` 采集每网卡、每端口的 InfiniBand 与 RoCE 链路健康遥测指标。内置 Prometheus 监控栈与外部 Prometheus 采集器（包括处于 `tunnel` 代理模式的 Worker）均可自动采集这些指标，无需部署外部 `node_exporter`。

### RDMA 链路健康指标 { #rdma-link-health-metrics }

#### 端口元数据与运行状态 { #port-metadata-and-operational-state }

| 指标名称 | 类型 | 说明 |
| --- | --- | --- |
| `gpustack:worker_rdma_port_info` | Gauge (`1.0`) | 每个物理 RDMA 端口的元数据序列。包含不可变标签（`worker_id`、`worker_uuid`、`owner_principal_id`、`adapter`、`port`、`link_layer`）与可变元数据标签（`netdev`、`pci_bdf`、`rate_gbps`、`worker_name`）。 |
| `gpustack:worker_rdma_port_state` | Gauge | 每个物理 RDMA 端口的运行状态码：`0=UNKNOWN`、`1=DOWN`、`2=INIT`、`3=ARMED`、`4=ACTIVE`、`5=ACTIVE_DEFER`。严格以不可变标签（`worker_id`、`worker_uuid`、`owner_principal_id`、`adapter`、`port`、`link_layer`）作为键值。 |

累计 RDMA 计数器与 `gpustack:worker_rdma_port_state` 仅携带六个不可变端口身份标签（`worker_id`、`worker_uuid`、`owner_principal_id`、`adapter`、`port`、`link_layer`）。可变字段（`netdev`、`pci_bdf`、`rate_gbps`、`worker_name`）仅存在于 `gpustack:worker_rdma_port_info`。将可变属性与计数器序列分离，可确保网卡重命名、链路速率重协商或 Worker 重命名不会导致累计 `_total` 时间序列断裂。

#### 累计链路健康与吞吐计数器 { #cumulative-link-health-and-throughput-counters }

以下每个计数器均严格以 `(worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)` 作为键值：

| 指标名称 | 类型 | 单位 | 说明 |
| --- | --- | --- | --- |
| `gpustack:worker_rdma_link_down_total` | Counter | `events` | 累计 RDMA 端口链路断开（link-down）次数。 |
| `gpustack:worker_rdma_pcs_symbol_errors_total` | Counter | `errors` | 累计 RDMA 端口 PCS 符号错误数。 |
| `gpustack:worker_rdma_fec_corrected_bits_total` | Counter | `bits` | 累计 RDMA 端口 FEC 纠正比特数。 |
| `gpustack:worker_rdma_fec_corrected_blocks_total` | Counter | `blocks` | 累计 RDMA 端口 FEC 纠正块数。 |
| `gpustack:worker_rdma_fec_uncorrectable_blocks_total` | Counter | `blocks` | 累计 RDMA 端口 FEC 不可纠正块数。 |
| `gpustack:worker_rdma_port_rcv_errors_total` | Counter | `errors` | 累计 RDMA 端口接收错误数。 |
| `gpustack:worker_rdma_port_xmit_discards_total` | Counter | `packets` | 累计 RDMA 端口发送丢弃包数。 |
| `gpustack:worker_rdma_excessive_buffer_overrun_errors_total` | Counter | `errors` | 累计 RDMA 端口严重缓冲区溢出错误数。 |
| `gpustack:worker_rdma_np_cnp_sent_total` | Counter | `packets` | 累计 RoCE 通知点发送的 CNP 包数。 |
| `gpustack:worker_rdma_rp_cnp_handled_total` | Counter | `packets` | 累计 RoCE 响应点处理的 CNP 包数。 |
| `gpustack:worker_rdma_out_of_buffer_total` | Counter | `packets` | 累计 RDMA 端口缓冲区耗尽事件数。 |
| `gpustack:worker_rdma_rx_bytes_total` | Counter | `bytes`（速率查询中为 `bytes_per_second`） | 累计 RDMA 端口接收字节数。 |
| `gpustack:worker_rdma_tx_bytes_total` | Counter | `bytes`（速率查询中为 `bytes_per_second`） | 累计 RDMA 端口发送字节数。 |

计数器采集遵循以下规则：

- **64 位计数器优先**：GPUStack 优先采集 64 位厂商 `hw_counters/`、扩展计数器（`counters_ext/`）、netdev 计数器以及 Linux Generic Netlink `ethtool` 统计信息，而非位宽较窄的 InfiniBand PMA `counters/`（例如会在 `255` 或 `65535` 饱和的 8 位 `link_downed` 或 16 位 `symbol_error`）。
- **独立的 FEC 序列**：`gpustack:worker_rdma_fec_corrected_bits_total`、`gpustack:worker_rdma_fec_corrected_blocks_total` 与 `gpustack:worker_rdma_fec_uncorrectable_blocks_total` 保持为独立指标，GPUStack 绝不会将纠正比特数累加到纠正块数中。
- **字节换算**：InfiniBand 与 RoCE 的 `port_rcv_data` 和 `port_xmit_data` 计数器以 4 字节字为单位上报，导出时会乘以 4 换算为字节；以太网 `netdev` 回退计数器（`statistics/rx_bytes`、`statistics/tx_bytes`）直接以字节导出。
- **`Unavailable` 与 `0` 的语义区分**：当驱动、网卡或内核未暴露某个计数器，或返回 `UINT64_MAX` 哨兵值时，GPUStack 会在 `/metrics` 中省略该样本而非输出 `0`，并在 UI 中将其标记为 `Unavailable`。

### 采集要求、容器注意事项与范围边界 { #collection-requirements-container-notes-and-scope-boundaries }

- **Worker 自动暴露**：Worker `MetricExporter`（`:10151`）直接向内置 Prometheus 和外部 Prometheus（包括通过 `tunnel` 正向代理抓取的 Worker）暴露所有 RDMA 端口指标。无需部署 `node_exporter` 或配置宿主机到 Worker 的重标记规则。
- **仅限物理 PCIe 网卡**：GPUStack 检查 `/sys/class/infiniband` 并保留处于任意运行状态（`DOWN`、`INIT`、`ARMED`、`ACTIVE`、`ACTIVE_DEFER`、`UNKNOWN`）的宿主机物理 PCIe InfiniBand 与 RoCE 端口，使故障或抖动端口始终可见。SR-IOV 虚拟功能（`device/physfn`）与软件虚拟 RDMA 设备（缺少 PCI `device` 符号链接的 `rxe`、`siw`）会被排除。
- **容器化 Worker**：使用宿主机网络模式（Docker 中的 `--network=host` 或 Kubernetes 中的 `hostNetwork: true`）运行的 Linux Worker 会在当前网络命名空间中校验匹配的 `ifindex` 身份后，进程内直接读取 sysfs 计数器并查询 Linux `>= 5.13` Generic Netlink `ethtool`（`ETHTOOL_MSG_FEC_GET`、`ETHTOOL_MSG_STATS_GET`），既不需要 `ethtool` 命令行二进制文件，也不需要 `CAP_NET_ADMIN` 权限。当 Worker 运行在隔离网络命名空间或无法访问 Generic Netlink 统计信息的较旧内核上时，GPUStack 会省略不支持的计数器，并在 UI 中显示 `Unavailable` 而非 `0`。

!!! note "范围边界"

    Ascend NPU 板载固件 RoCE 端口（不在 Linux `/sys/class/infiniband` 下管理）以及 Windows 或 macOS 宿主机不在 Linux 宿主机 HCA 链路健康采集范围内。

### Prometheus 告警规则 { #prometheus-alerting-rules }

将以下可直接复制使用的 `groups:` 规则文件添加到您的 Prometheus 配置中，以在出现重复 RDMA 断链或新增不可纠正 FEC 块时触发告警。

两个表达式均通过 `group_left(worker_name, netdev)` 按全部六个不可变端口身份标签（`worker_id`、`worker_uuid`、`owner_principal_id`、`adapter`、`port`、`link_layer`）关联 `gpustack:worker_rdma_port_info`。按完整 6 标签端口键关联可确保每个物理端口严格 1 对 1 匹配，避免多端口或多网卡 Worker 上出现 Prometheus 多对多关联错误。

```yaml
groups:
  - name: gpustack-rdma-link-health
    rules:
      - alert: GPUStackWorkerRDMALinkFlapping
        expr: |
          (increase(gpustack:worker_rdma_link_down_total[15m]) >= 2)
            * on (worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)
            group_left(worker_name, netdev)
            gpustack:worker_rdma_port_info
        for: 0m
        labels:
          severity: warning
        annotations:
          summary: "Repeated RDMA link drops on worker {{ $labels.worker_name }} ({{ $labels.adapter }} port {{ $labels.port }})"
          description: >-
            Worker {{ $labels.worker_name }} (worker_id={{ $labels.worker_id }})
            recorded {{ $value }} link-down transitions in the last 15 minutes on
            {{ $labels.link_layer }} adapter {{ $labels.adapter }} port {{ $labels.port }}
            (netdev={{ $labels.netdev }}).

      - alert: GPUStackWorkerRDMAUncorrectableFEC
        expr: |
          (increase(gpustack:worker_rdma_fec_uncorrectable_blocks_total[5m]) > 0)
            * on (worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)
            group_left(worker_name, netdev)
            gpustack:worker_rdma_port_info
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "Uncorrectable FEC blocks on worker {{ $labels.worker_name }} ({{ $labels.adapter }} port {{ $labels.port }})"
          description: >-
            Worker {{ $labels.worker_name }} (worker_id={{ $labels.worker_id }})
            observed {{ $value }} uncorrectable FEC blocks in the last 5 minutes on
            {{ $labels.link_layer }} adapter {{ $labels.adapter }} port {{ $labels.port }}
            (netdev={{ $labels.netdev }}).
```
