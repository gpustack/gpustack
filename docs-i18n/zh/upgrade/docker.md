# 通过 Docker 升级 { #upgrade-via-docker }

对于使用 Docker 安装的 GPUStack，可以通过拉取新镜像并重新创建容器进行升级。

以下升级说明仅适用于 GPUStack v2.0 及更高版本。

对于 v0.7 之前的安装，请参阅[迁移指南](../migration.md)。

!!! note

    1. 升级时，请先升级 GPUStack Server，再升级 Worker。

    2. 请**不要**从 main（dev）版本或候选发布（rc）版本升级，也不要升级到这些版本，因为它们可能包含不兼容更改。如需试用 main 或 rc 版本，请全新安装。

!!! warning

    **先备份：** 升级之前，强烈建议备份数据库。

    对于使用内嵌 PostgreSQL 数据库的默认安装，请停止 GPUStack Server，并备份容器内以下位置的 PostgreSQL 数据库目录：

    ```
    /var/lib/gpustack/postgresql/data
    ```

    如果使用外部数据库，请改用数据库提供方的备份流程。

!!! note "升级外部 Higress 后验证网关插件"

    适用于外部 Higress 网关通过 HTTP 从 GPUStack Server 拉取插件模块的情况。滚动升级期间，如果旧 Server 仍在运行时发生拉取失败，网关会继续保留旧版插件，直到推送新的 `WasmPlugin` spec 更新。升级后的 Server 会在滚动稳定后自动校验 HTTP 地址，并在每个受管 `WasmPlugin` 上写入 `spec.sha256`。

    网关命名空间中只要有任意一个 `WasmPlugin` 无法拉取（包括第三方或自定义 `WasmPlugin`），都会阻塞 Higress 中所有插件的更新，因此必须确保网关命名空间内的每个 `WasmPlugin` 均可拉取。

    如需将 Envoy 当前加载的插件摘要（`15000/config_dump`、`EcdsConfigDump`）与升级后 Server 内置的插件摘要进行对比，请在安装了 `python3` 的宿主机上运行第一条命令（网关镜像不含 `python3`，且 `127.0.0.1:15000` 仅在网关容器内可访问），并对升级后的 Server 容器运行第二条命令。资源名称与清单名称有所不同（例如 `gpustack-llm-ext-auth` 与 `gpustack-ext-auth`、`gpustack-model-mapper` 与 `gpustack-lb`），请以 SHA-256 摘要为准进行对比：

    ```bash
    docker exec <gateway-container> curl -sS http://127.0.0.1:15000/config_dump | python3 -c '
    import json, os, sys
    doc = json.load(sys.stdin)
    for cfg in doc.get("configs", []):
        if cfg.get("@type", "").endswith("EcdsConfigDump"):
            for item in cfg.get("ecds_filters", []):
                ec = item.get("ecds_filter", {})
                name = ec.get("name", "")
                fn = ec.get("typed_config", {}).get("config", {}).get("vm_config", {}).get("code", {}).get("local", {}).get("filename", "")
                if "gpustack" in name and fn:
                    print(name, os.path.basename(fn).removesuffix(".wasm"))
    '
    ```

    ```bash
    docker exec <gpustack-server-container> python3 -c '
    from gpustack.gateway.plugins import supported_plugins
    for p in supported_plugins:
        print(p.name, p.version, p.get_local_sha256())
    '
    ```

    如果所有旧 Server 停止后网关仍保留旧版插件，请确认已无旧 Server 运行且网关命名空间中的所有 `WasmPlugin` 均可拉取，然后将对应 `WasmPlugin` 的 `spec.sha256` 更新为 Server 内置插件的摘要（或重启网关容器）。

先升级 **GPUStack Server**，再升级 **Worker**。GPUStack Server 的升级方式为：拉取新镜像，可以指定版本标签或使用 `latest` 标签；移除旧容器；使用与之前**相同的参数和数据卷**，通过新镜像启动新容器。

!!! note

    请将部署参数和 `GPUSTACK_SYSTEM_SETTINGS_KEY` 与数据库分开备份。若密钥由 Docker 自动生成，请保留数据卷中的 `<data_dir>/system_settings_key`。

    滚动升级时，在所有支持设置页的 Server 上设置 [`GPUSTACK_SYSTEM_SETTINGS_READ_ONLY=true`](../environment-variables.md#authentication-security)，保持各副本使用相同的密钥和部署参数。如果部署参数将覆盖尚未挂起的在线配置组，新副本会在就绪前停止启动。撤销冲突参数后重试。所有 Server 都升级完成后，再更新 UI 并解除只读限制。

    若要回退到仅支持 Loki 查询 URL 的版本，请先在当前版本允许写入时，通过设置页清除查询凭据。若目标版本不支持设置页，请在回退前通过部署参数恢复必要的集成。

## 升级 GPUStack Server { #upgrade-the-server }

同时使用内置网关和内置 Tempo 时，Server 会在回环地址上使用 TCP 端口 `30082` 接收 Worker 的追踪上报。若该端口已有其他进程监听，Server 将拒绝启动，以免将 Worker 凭证发给其他进程。此时可将 `GPUSTACK_TRACE_INGEST_PORT` 设为可用端口，或设置 `GPUSTACK_DISABLE_TRACING=true` 关闭 GPUStack 管理的追踪功能。无需将接收端口映射到外部网络。

```bash
docker pull gpustack/gpustack:latest  # or: docker pull gpustack/gpustack:vx.y.z

docker stop -t 60 gpustack
docker rm gpustack

docker run -d --name gpustack \
  --stop-timeout 60 \
  ... \
  gpustack/gpustack:latest
  ...
```

未使用 `--stop-timeout 60` 创建的已有容器不会自动继承 60 秒停止超时；停止旧容器时请使用 `docker stop -t 60`，并在重新创建容器时添加 `--stop-timeout 60`。

## 升级 Worker { #upgrade-the-workers }

GPUStack Server 使用新版本启动并正常运行后，升级各集群中的 Worker。Docker、Kubernetes 和云集群的操作流程见[升级集群部署](cluster.md)。

使用 DP Attention 的 SGLang 部署可能保留旧版本的不完整端口预留。升级所有参与的 Worker 后，在部署上执行 **Restart Model**，或重新部署，以创建具有完整端口预留的新实例。仅重启引擎进程或 Worker 会保留现有实例的端口。

对于自定义 `run_command` 模板，请在模型或角色的 `backend_parameters` 中声明 DP Attention 参数，使端口规划能在启动前预留所需范围。Worker 会检查模板渲染后的命令，并在端口预留不足时报错，不会更改已发布的端口。

## 通过 Docker Compose 升级 { #upgrade-via-docker-compose }

如果使用从仓库克隆的 Docker Compose 部署，请切换到新发布标签，并使用更新后的镜像重新创建容器：

```bash
cd gpustack

# Fetch the tags and check out the target stable release
git fetch --tags
git checkout <new-tag>   # e.g. vx.y.z

cd docker-compose

# Pull the new image and recreate the containers
sudo docker compose -f docker-compose.server.yaml pull
sudo docker compose -f docker-compose.server.yaml up -d
```

!!! note

    仓库自带的 `docker-compose.server.yaml` 已为 GPUStack Server 服务配置 `stop_grace_period: 60s`，使内嵌服务有足够时间正常退出；自定义 Docker Compose 文件也应配置 `stop_grace_period: 60s`，独立 `docker run` 部署应添加 `--stop-timeout 60`。在容器内部，内嵌 PostgreSQL 服务受 s6 的 `40s` `timeout-kill` 上限约束，仅提高 `--stop-timeout`、`docker stop -t` 或 `stop_grace_period` 不会延长该 40 秒的 PostgreSQL 停止上限。
