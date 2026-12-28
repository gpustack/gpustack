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
