# 安装要求 { #installation-requirements }

本页介绍运行 GPUStack 的节点所需的软件和网络条件。

## 操作系统要求 { #operating-system-requirements }

GPUStack 支持 **AMD64** 和 **ARM64** 架构上的大多数现代 Linux 发行版。

!!! note

    - 不支持直接通过 PyPI 安装 GPUStack。为获得最佳兼容性，请使用提供的 Docker 镜像。
    - 必须安装 Network Time Protocol（NTP）软件包，确保节点之间的状态同步保持一致。

## 数据库要求 { #database-requirements }

GPUStack Server 将状态存储在 SQL 数据库中。GPUStack Server 容器镜像包含内嵌 PostgreSQL 数据库，无需任何配置即可使用。

也可以通过 `--database-url` 参数或 `GPUSTACK_DATABASE_URL` 环境变量使用外部数据库。兼容以下数据库：

| 数据库 | 已验证版本 | 数据库 URL 格式 |
| ---------- | --------------------- | ------------------------------------------------ |
| PostgreSQL | `13.0+` | `postgresql://username:password@host:port/dbname` |
| MySQL | `8.0.36+` | `mysql://username:password@host:port/dbname` |
| openGauss | `v6.0.5`, `v7.0.0-RC3` | `postgresql://username:password@host:port/dbname` |
| OceanBase | `CE-v4.3.5` | `mysql://username:password@host:port/dbname` |

!!! note

    - openGauss 兼容 PostgreSQL，OceanBase 兼容 MySQL，因此分别使用 `postgresql://` 和 `mysql://` URL 格式。
    - 使用 openGauss 时，不支持默认的仅 `sha256` 密码格式（`password_encryption_type = 2`）。请在创建或更新数据库角色前，通过 `gs_guc reload` 将 `password_encryption_type` 设置为 `1`（推荐）或 `0`（例如 `gs_guc reload -D <data_dir> -c "password_encryption_type = 1"`，集群环境可使用 `-N all -I all`；不支持在会话中执行 `SET`），然后创建角色或使用 `ALTER USER` 重置已有角色的密码。
    - 在 Kubernetes（Helm）上首次连接到空 OceanBase 数据库安装时，初始迁移耗时可能超过默认的 300 秒 Server `startupProbe` 时限。请在首次安装时设置 `--set server.startupProbe.failureThreshold=90`（15 分钟）。

配置示例见[使用外部数据库](installation.md#using-an-external-database)。

## 加速器运行时要求 { #accelerator-runtime-requirements }

GPUStack 支持多种通用加速器作为推理后端，包括：

- [x] NVIDIA GPU
- [x] AMD GPU
- [x] 昇腾 NPU
- [x] 海光 DCU
- [x] 平头哥 PPU
- [x] 沐曦 GPU
- [x] 摩尔线程 GPU（实验性）
- [x] 天数智芯 GPU（实验性）
- [x] 寒武纪 MLU（实验性）
- [x] Intel GPU（实验性）
- [x] 登临 GPU（实验性）

运行 GPUStack 前，请确保已安装所有所需驱动和工具包。

### NVIDIA GPU { #nvidia-gpu }

#### 要求 { #requirements }

- 支持 NVIDIA CUDA 12.8 或更高版本的 [NVIDIA GPU Driver](https://www.nvidia.com/en-us/drivers/)。
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit)

!!! note "Kubernetes GPU 节点"

    如果 GPU 由 Kubernetes 节点提供，请按上述要求在每个节点安装驱动和工具包，或由 [NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html) 管理。如果已安装 NVIDIA GPU Operator，请禁用其 device plugin、GPU Feature Discovery、Node Feature Discovery、MIG Manager 和 CDI 组件，因为它们会与 GPUStack 的设备管理冲突。详情见[厂商前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#nvidia)。

运行以下命令验证：

```bash
sudo nvidia-smi

# If using Docker
sudo docker info 2>/dev/null | grep -q "nvidia" \
    && echo "NVIDIA Container Toolkit OK" \
    || (echo "NVIDIA Container Toolkit not configured"; exit 1)
```

#### 支持的推理后端 { #supported-inference-backends }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] [VoxBox](https://github.com/gpustack/vox-box)
- [x] 自定义

### AMD GPU { #amd-gpu }

#### 要求 { #requirements_1 }

- 支持 AMD ROCm 7.0 或更高版本的 [AMD GPU Driver](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)。
- [AMD Container Runtime](https://instinct.docs.amd.com/projects/container-toolkit/en/latest/container-runtime/overview.html)

!!! note "Kubernetes GPU 节点"

    如果 GPU 由 Kubernetes 节点提供，请按上述要求在每个节点安装驱动，或由 [AMD GPU Operator](https://instinct.docs.amd.com/projects/gpu-operator/en/latest/index.html) 管理。如果已安装 AMD GPU Operator，请禁用其 device plugin、node labeller、内置 Node Feature Discovery 和 Kernel Module Management 组件，因为它们会与 GPUStack 的设备管理冲突。详情见[厂商前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#amd)。

运行以下命令验证：

```bash
sudo amd-smi static

# If using Docker
sudo docker info 2>/dev/null | grep -q "amd" \
    && echo "AMD Container Toolkit OK" \
    || (echo "AMD Container Toolkit not configured"; exit 1)
```

#### 支持的推理后端 { #supported-inference-backends_1 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)（需要 gfx9 系列 GPU）
- [x] 自定义

### 昇腾 NPU { #ascend-npu }

#### 要求 { #requirements_2 }

- [昇腾 NPU Driver](https://www.hiascend.com/hardware/firmware-drivers/community)
- [昇腾 Docker Runtime](https://www.hiascend.com/document/detail/zh/mindcluster/730/clustersched/dlug/dlug_installation_017.html)

运行以下命令验证：

```bash
sudo npu-smi info

# If using Docker
sudo docker info 2>/dev/null | grep -q "ascend" \
    && echo "Ascend Container Toolkit OK" \
    || (echo "Ascend Container Toolkit not configured"; exit 1)
```

!!! note "使用昇腾运行时启动 Worker"

    使用 Docker 时，请按照 `添加 Worker` 显示的命令，使用 `--runtime ascend` 启动 Worker。推理容器会继承 Worker 的容器运行时，`npu-smi` 等宿主机工具由该运行时提供给容器。

#### 支持的设备 { #supported-devices }

- [x] 昇腾 NPU 910C 系列
- [x] 昇腾 NPU 910B 系列（910B1 ~ 910B4）
- [x] 昇腾 NPU 310P3

#### 支持的推理后端 { #supported-inference-backends_2 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] [MindIE](https://www.hiascend.com/document/detail/zh/mindie/21RC2/index/index.html)
- [x] 自定义

### 海光 DCU { #hygon-dcu }

#### 要求 { #requirements_3 }

- [海光 DCU Driver](https://developer.sourcefind.cn/tool/)
- [海光 DTK Toolkit](https://developer.sourcefind.cn/tool/)

!!! note "Kubernetes GPU 节点"

    如果 DCU 由 Kubernetes 节点提供，请按上述要求在每个节点安装驱动和工具包，或由 [海光 DCU Operator](https://developer.sourcefind.cn/document/7541efc4-54b1-11f1-8265-0242ac150003) 管理。如果已安装海光 DCU Operator，请禁用其 device plugin 和 node labeller 组件，因为它们会与 GPUStack 的设备管理冲突。详情见[厂商前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#hygon)。

运行以下命令验证：

```bash
sudo hy-smi
```

#### 支持的设备 { #supported-devices_1 }

- [x] 海光 DCU

#### 支持的推理后端 { #supported-inference-backends_3 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] 自定义

### 平头哥 PPU { #t-head-ppu }

#### 要求 { #requirements_8 }

- 平头哥 PPU Driver
- 平头哥 PPU SDK

运行以下命令验证：

```bash
sudo ppu-smi
```

#### 支持的推理后端 { #supported-inference-backends_8 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] 自定义

### 沐曦 GPU { #metax-gpu }

#### 要求 { #requirements_4 }

- [沐曦 GPU Driver](https://developer.metax-tech.com/softnova/download?package_kind=Driver)
- [沐曦 MACA SDK](https://developer.metax-tech.com/softnova/download?package_kind=SDK)

!!! note "Kubernetes GPU 节点"

    如果 GPU 由 Kubernetes 节点提供，请按上述要求在每个节点安装驱动和 SDK，或由 [沐曦 GPU Operator](https://developer.metax-tech.com/api/client/document/preview/1411/k8s/00_overview.html) 管理。沐曦 GPU Operator 的 device plugin 无法禁用，因此如果已安装该 Operator，请在保留节点驱动和 SDK 的前提下将其卸载，再将节点添加到 GPUStack。详情见[厂商前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#metax)。

运行以下命令验证：

```bash
sudo mx-smi
```

#### 支持的推理后端 { #supported-inference-backends_4 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] 自定义

### 摩尔线程 GPU { #mthreads-gpu }

#### 要求 { #requirements_5 }

- [摩尔线程 GPU Driver](https://docs.mthreads.com/)
- [摩尔线程 Container Toolkit](https://developer.mthreads.com/sdk/download/CloudNative)

!!! note "Kubernetes GPU 节点"

    如果 GPU 由 Kubernetes 节点提供，请按上述要求在每个节点安装驱动和工具包，或由 [MT GPU Operator](https://docs.mthreads.com/cloud-native/cloud-native-doc-online/introduction/) 管理。MT GPU Operator 在默认 `full` 模式下无法禁用 device plugin，因此如果已安装该 Operator，请切换到不包含 device plugin 的 `core` 模式，或在保留节点驱动和工具包的前提下卸载该 Operator，再将节点添加到 GPUStack。详情见[厂商前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#moore-threads)。

运行以下命令验证：

```bash
sudo mthreads-gmi

# If using Docker
sudo docker info 2>/dev/null | grep -q "mthreads" \
    && echo "MThreads Container Toolkit OK" \
    || (echo "MThreads Container Toolkit not configured"; exit 1)
```

#### 支持的推理后端 { #supported-inference-backends_5 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] 自定义

### 天数智芯 GPU { #iluvatar-gpu }

#### 要求 { #requirements_6 }

- [天数智芯 GPU Driver](https://support.iluvatar.com/#/login)
- [天数智芯 Container Toolkit](https://github.com/Deep-Spark/ix-container-toolkit)

!!! note "Kubernetes GPU 节点"

    如果 GPU 由 Kubernetes 节点提供，请按上述要求在每个节点安装驱动和工具包，或由 [ix-GPU-Operator](https://developer.iluvatar.com/docs/generaldocs_ix_gpu_operator) 管理。如果已安装 ix-GPU-Operator，请禁用其 device plugin 和 feature discovery 组件，因为它们会与 GPUStack 的设备管理冲突。详情见[厂商前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#iluvatar)。

运行以下命令验证：

```bash
sudo ixsmi

# If using Docker
sudo docker info 2>/dev/null | grep -q "iluvatar" \
    && echo "Iluvatar Container Toolkit OK" \
    || (echo "Iluvatar Container Toolkit not configured"; exit 1)
```

#### 支持的推理后端 { #supported-inference-backends_6 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] 自定义

### 寒武纪 MLU { #cambricon-mlu }

#### 要求 { #requirements_7 }

- 寒武纪 MLU Driver
- 寒武纪 NeuWare Toolkit

运行以下命令验证：

```bash
sudo cnmon
```

#### 支持的推理后端 { #supported-inference-backends_7 }

- [x] 自定义

### Intel GPU { #intel-gpu }

已在 Intel Arc Pro B60（Battlemage）上完成 Docker 和 Kubernetes 部署验证。

#### 要求 { #requirements_9 }

- 暴露 `/dev/dri/card*` 和 `/dev/dri/renderD*` 的 [Intel GPU 内核驱动](https://dgpu-docs.intel.com/driver/installation.html)（`i915` 或 `xe`）。
- **Docker**：已启用 [CDI](https://docs.docker.com/reference/cli/dockerd/#enable-cdi-devices) 的 Docker（Docker < 28 需在 `/etc/docker/daemon.json` 中配置 `"features": {"cdi": true}`）。Intel 不提供专用容器运行时，设备通过 CDI（`intel.com/gpu`）注入。请传递 `-e GPUSTACK_RUNTIME_DOCKER_RESOURCE_INJECTION_POLICY=CDI`，并将 CDI 规范目录绑定挂载到 Worker 容器中（默认 `/var/run/cdi:/var/run/cdi`）。Worker 使用与 Intel 官方 `intel-cdi-specs-generator` 相同的设备命名方式（`0000-2b-00-0-0xe211`）并写入同名文件（`intel.com-gpu.yaml`），因此二者会相互覆盖而不会冲突。
- **Kubernetes**：无需容器 `RuntimeClass`。Worker 通过按类别限定的 NFD `NodeFeatureRule`（`feature.node.kubernetes.io/pci-03_8086.present=true`）调度到 Intel GPU 节点。如果集群已经发布 Intel 自身的 NFD 标签（例如 `intel.feature.node.kubernetes.io/gpu=true`），可通过 `worker.intel.nodeSelector` 固定调度目标。

!!! note "Kubernetes 隔离说明"

    默认情况下 `worker.intel.injectionPolicy` 留空，由运行时按 `Auto` 自动选择：当集群的 Operator 管理 Intel 显卡（v0.13.0+）时通过设备插件（`KDP`）注入显卡，否则回退到 `Env`。在 `Env` 模式下，模型 Pod 以特权模式运行，并通过 `ZE_AFFINITY_MASK` 和 `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1` 选择显卡，Kubernetes 调度器并不知道 Pod 使用了哪张卡，因此不要与通过设备插件或 DRA 申请显卡的工作负载共享这些卡。如需覆盖默认行为，可将 `worker.intel.injectionPolicy` 显式设为 `Auto`、`KDP` 或 `Env`。

Level Zero 加载器和 Intel GPU 用户态驱动已内置在 GPUStack Worker 镜像中，因此宿主机无需安装用户态驱动即可完成设备检测；推理后端镜像自带各自的用户态驱动副本。

运行以下命令验证：

```bash
ls /dev/dri/card* /dev/dri/renderD*
```

!!! note "不使用 `--privileged` 运行 Worker"

    通过 CDI 按显卡 UUID 传入设备，并添加 `PERFMON` 权限，使 Worker 能够读取显存占用和利用率：

    ```bash
    docker run ... \
        --device intel.com/gpu=<uuid> \
        --cap-add PERFMON \
        ...
    ```

    如果没有 `PERFMON`（或 `CAP_SYS_ADMIN`），Xe 驱动会隐藏已用显存和引擎活动信息，导致每张卡都被上报为完全空闲、利用率不可用，同时 Worker 会输出警告日志。利用率和功耗还依赖平台暴露引擎和功耗计数器，部分虚拟机可能不支持。Worker 只会列出分配给它的显卡，因此请将需要其管理的显卡一并传入。

!!! note "改用挂载宿主机 Level Zero 库"

    如果通过挂载宿主机库替换镜像内置库，动态链接器（`ldconfig` 或 `LD_LIBRARY_PATH`）必须能找到 `libze_loader.so.1`。过于陈旧的发行版软件包（例如 Ubuntu 24.04 的 `libze-intel-gpu1` 23.43）无法初始化 Battlemage GPU；请使用 Intel [compute-runtime](https://github.com/intel/compute-runtime/releases) 发布的软件包。

#### 支持的推理后端 { #supported-inference-backends_9 }

- [x] [vLLM](https://github.com/vllm-project/vllm)（需要自定义镜像；暂无内置 runner 镜像）
- [x] 自定义

### Denglin GPU { #denglin-gpu }

#### 要求 { #requirements_10 }

- 登临宿主机驱动套件，包括 DL-SMI（`dlsmi`）和 DLML（`libdlml.so`）。
- 登临容器运行时（DLRT），在 Docker 或 containerd 中注册为 OCI 运行时 `dlrt`。
- **Docker**：使用 `--runtime dlrt` 启动 Worker。GPUStack Worker 镜像声明了 `DENGLIN_DEVICES=all`，使 DLRT 能注入 DLML 和全部设备用于检测。模型容器仅获得其授权的设备。
- **Kubernetes**：在每个登临节点的 containerd 中注册 `dlrt` 处理器。GPUStack Operator 发布 `dlrt` RuntimeClass，当 `worker.gpuVendors` 包含 `denglin` 时，Worker DaemonSet 会使用该 RuntimeClass。安装和冲突检查请参阅[登临厂商前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#denglin)。

宿主机驱动和 DLRT 是厂商提供的前置组件，GPUStack 不会将它们打包到镜像中。

运行以下命令验证宿主机驱动和 Docker 运行时：

```bash
sudo dlsmi

sudo docker info 2>/dev/null | grep -q "dlrt" \
    && echo "Denglin Container Runtime OK" \
    || (echo "Denglin Container Runtime not configured"; exit 1)
```

对于 Kubernetes，验证 RuntimeClass 是否存在：

```bash
kubectl get runtimeclass dlrt
```

#### 支持的推理后端 { #supported-inference-backends_10 }

- [x] [vLLM](https://github.com/vllm-project/vllm)（需要登临自定义镜像；暂无内置 runner 镜像）
- [x] 自定义

## 网络要求 { #networking-requirements }

### 连通性要求 { #connectivity-requirements }

GPUStack 正常运行需要以下网络连通性：

**GPUStack Server 到 Worker：** GPUStack Server 必须能够访问 Worker，以代理推理请求。

**Worker 到 GPUStack Server：** Worker 必须能够访问 GPUStack Server，以注册和发送更新。

**Worker 到 Worker：** 跨多个 Worker 进行分布式推理时需要。

### 端口要求 { #port-requirements }

GPUStack 使用以下端口进行通信：

#### GPUStack Server 端口 { #server-ports }

| 端口 | 说明 |
| --------- | ------------------------------------------------------------ |
| TCP 80 | GPUStack UI 和 API 端点的默认端口 |
| TCP 443 | 启用 TLS 时，GPUStack UI 和 API 端点的默认端口 |
| TCP 10161 | GPUStack Server 指标端点的默认端口 |
| TCP 30080 | GPUStack Server 内部 API 的默认端口 |
| TCP 30082 | Worker 追踪上报的内部接收端口，请勿对外开放。 |
| TCP 5432 | 内嵌 Postgres 数据库的默认端口 |

#### Worker 端口 { #worker-ports }

| 端口 | 说明 |
| --------------- | -------------------------------------------------------------- |
| TCP 10150 | GPUStack Worker 的默认端口 |
| TCP 10151 | Worker 指标端点的默认端口 |
| TCP 40000-40063 | 推理服务端口范围 |
| TCP 41000-41999 | Ray 服务端口范围，用于 vLLM 分布式部署 |

##### 使用 Ray 的分布式 vLLM 端口 { #distributed-vllm-with-ray-ports }

使用分布式 vLLM 时，GPUStack 会解析上述 Ray 服务端口范围，并按以下顺序分配：

1. GCS Server 端口，范围内第一个端口
2. Client Server 端口，保留以兼容旧版，已不再使用，见 https://github.com/gpustack/gpustack/issues/4171
3. Dashboard 端口
4. Dashboard gRPC 端口，从 Ray 2.45.0 起不再使用，保留以兼容旧版
5. Dashboard agent gRPC 端口
6. Dashboard agent 监听端口
7. 指标导出端口
8. Node Manager 端口
9. Object Manager 端口
10. Raylet runtime env agent 端口
11. Worker 的最小端口号
12. Worker 的最大端口号，即范围内最后一个端口

Ray 端口详情见 [Ray 文档](https://docs.ray.io/en/latest/ray-core/configure.html#ports-configurations)。

#### 内嵌网关端口 { #embedded-gateway-ports }

GPUStack Server 和 Worker 的内嵌网关均使用以下端口进行内部通信。

| 端口 | 主机 | 说明 |
| --------- | --------- | ---------------------------------------------------- |
| TCP 18443 | 127.0.0.1 | 基于文件的 APIServer 通过 HTTPS 提供服务的端口 |
| TCP 15000 | 127.0.0.1 | Envoy 网关管理端口 |
| TCP 15021 | 0.0.0.0 | Envoy 网关健康检查端口 |
| TCP 15090 | 0.0.0.0 | Envoy 网关指标端口 |
| TCP 9876 | 127.0.0.1 | Pilot-discovery 自省端口 |
| TCP 15010 | 127.0.0.1 | Pilot-discovery 通过 HTTP/gRPC 提供 XDS 的端口 |
| TCP 15012 | 127.0.0.1 | Pilot-discovery 通过安全 gRPC 提供 XDS 的端口 |
| TCP 15020 | 0.0.0.0 | Pilot-agent 指标端口 |
| TCP 8888 | 127.0.0.1 | Controller 通过 HTTP 提供 XDS 的端口 |
| TCP 15051 | 127.0.0.1 | Controller 通过 gRPC 提供 XDS 的端口 |
