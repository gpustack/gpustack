---
translation_status: translated
---

# 使用 Fluence 添加 GPU 集群 { #adding-a-gpu-cluster-using-fluence }

创建集群时，GPUStack 可以使用 [Fluence](https://fluence.ai) GPU 云创建 Worker，并将其加入 GPUStack 集群。Worker 是 Fluence 的 GPU 虚拟机，按小时从其目录中的报价（offer）租用。

## 准备工作 { #preparation }

需要一个具有 `gpu:read` 和 `gpu:write` 权限范围的 Fluence API Key。GPUStack 通过 `X-API-KEY` 请求头发送该密钥，并且不会将其写入日志。

启动 GPUStack Server 时，请指定 `--server-external-url` 参数。Fluence 虚拟机通过该地址向 Server 注册并保持隧道连接，因此虚拟机必须能够访问它。如果 Server 运行在代理之后，请在此处填写代理地址。

## 创建 Fluence 集群 { #create-fluence-cluster }

### 创建云凭据 { #create-cloud-credential }

在 `Cloud Credentials` 页面创建一个 `Fluence` 云凭据。只需填写 `API Key` 一项。

### 使用云凭据创建集群 { #create-cluster-with-cloud-credential }

在集群创建页面，将 `Cloud Provider` 选择为 `Fluence`，输入名称，选择刚创建的云凭据，并配置 `GPUStack Server URL`。Fluence 没有区域可选：位置由您为 Worker Pool 选择的报价决定。

### 创建 Worker Pool { #create-worker-pool }

按需填写 `Name`、`Replicas` 和 `Batch Size`。

`Instance Type` 是 Fluence 的报价 ID。报价由公开的目录接口列出，无需 API Key：

```bash
curl "https://api.fluence.dev/v3/gpu/offers?workload=vm"
```

每个报价会显示其 GPU 型号和数量、位置、每小时价格，以及可启动的操作系统镜像。请选择 `capabilities.startupScript` 为 `true` 的报价：GPUStack 使用启动脚本来启动 Worker，没有启动脚本的报价会在租用任何资源之前被拒绝。

`OS Image` 是该报价的 `osImages` 之一。留空则使用该报价的默认镜像，GPUStack 将其视为带有 CUDA 和 Docker 的 Ubuntu 镜像。

Worker 的安装通过 `apt` 进行，因此只有 Ubuntu 和 Debian 镜像可用，GPUStack 会在租用任何资源之前拒绝其他镜像（例如 AlmaLinux）。镜像本身已包含的内容决定了首次启动时的操作：

| 镜像名称包含 | 首次启动 |
| --- | --- |
| `cuda` | 使用镜像自带的 NVIDIA 驱动，并将 Docker 指向 NVIDIA 运行时。 |
| 不含 `cuda`（例如 `debian-12`） | 安装 NVIDIA 驱动和工具包，然后重启，这会多花几分钟。 |
| `docker` | 使用镜像自带的 Docker。如果没有，GPUStack 会安装 `docker.io`。 |

支持标签，每个实例最多 16 个。暂不支持卷。

全部设置完成后点击 `Save`。

## 等待 Worker 创建完成 { #waiting-for-workers-to-be-provisioned }

保存集群后，进入 `Workers` 页面查看 Fluence Worker 的创建进度。该过程包括以下几个步骤：

1. 生成 SSH 密钥。Fluence 在创建请求中直接接收公钥，因此不会在服务商处注册任何内容。
2. 创建实例。创建是异步的：Fluence 接受请求后，实例会从 `pending` 和 `provisioning` 变为 `running`。
3. 等待实例启动。
4. 等待分配连接信息。
5. Worker 进入 `Initialized` 状态，等待 Worker 容器启动并连接到 Server。

Worker 达到 `Ready` 状态后，即可在其上部署模型。

启动脚本是将 Worker 的 cloud-config 渲染成的 Shell 脚本，因为 Fluence 会在首次启动时以 root 身份运行一次普通脚本（以 `#!` 开头）。其输出会写入实例上的 `/var/log/gpustack-bootstrap.log`。

## 通过 SSH 连接 Worker { #connecting-to-a-worker-over-ssh }

在 Worker 的操作菜单中使用 `View SSH Access`，获取可连接实例的 `Host`、`Port` 和 `Connection Command`。列出的 IP 是 Fluence 为该实例报告的主机。

集群默认使用 `tunnel` 代理模式，因此 Worker 通过 Server 的 WebSocket 隧道提供推理服务，无需允许入站访问。除非您的网络可以直接路由到实例，否则请保持默认设置。

## 重试失败的 Worker { #retrying-a-failed-worker }

Fluence 会将每个幂等键永久绑定到对应的实例，即使该实例之后失败也是如此。GPUStack 对 Worker 的每次创建尝试都会发送新的键，因此要重试失败的 Worker，请删除它，让 Worker Pool 创建一个替代的 Worker。

如果创建请求以无法确定 Fluence 是否已接受的方式失败，例如连接中断，GPUStack 会先用幂等键查询实例，再做其他操作，因此重试不会租用第二个实例。查询会重复约 20 秒，如果始终无法确定结果，幂等键会写入 Server 日志。此时该键下可能已经存在一个实例，因此在重新创建 Worker 之前，请先检查您的 Fluence 控制台。

## 安全缩减 Fluence Worker { #safely-scale-down-fluence-workers }

当不再需要某个 Fluence Worker 时，请按以下步骤结束实例并停止计费：

- 调整 Worker Pool 的副本数，使其与要保留的 Worker 数量一致。请注意，此步骤不会自动删除 Worker。
- 确保要删除的 Worker 上没有部署模型实例。
- 按需删除 Worker，对应的实例也会随之结束。

## 故障排查 { #troubleshooting }

**Worker 一直停留在 `Initialized`，始终没有变为 `Ready`。** 实例已启动，但 Worker 容器没有启动。请通过 SSH 连接并检查：

```bash
sudo tail -n 100 /var/log/gpustack-bootstrap.log
docker ps -a
```

**Worker 已是 `Ready`，但没有报告任何 GPU。** Docker 没有使用 NVIDIA 运行时：

```bash
nvidia-smi
which nvidia-ctk
docker info | grep -i runtime
```

**创建请求被 `no_offer_matches` 或 `offer_out_of_stock` 拒绝。** 该报价已不可用。请从目录中选择另一个报价，并更新 Worker Pool 的 `Instance Type`。
