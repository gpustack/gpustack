<br>

<p align="center">
    <img alt="GPUStack" src="https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/gpustack-logo.png" width="300px"/>
</p>
<br>

<p align="center">
    <a href="https://docs.gpustack.ai" target="_blank">
        <img alt="Documentation" src="https://img.shields.io/badge/文档-GPUStack-blue?logo=readthedocs&logoColor=white"></a>
    <a href="https://github.com/gpustack/gpustack/blob/main/LICENSE" target="_blank">
        <img alt="License" src="https://img.shields.io/github/license/gpustack/gpustack?logo=github&logoColor=white&label=License&color=blue"></a>
    <a href="https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/wechat-group-qrcode.jpg" target="_blank">
        <img alt="WeChat" src="https://img.shields.io/badge/微信群-GPUStack-blue?logo=wechat&logoColor=white"></a>
    <a href="https://discord.gg/VXYJzuaqwD" target="_blank">
        <img alt="Discord" src="https://img.shields.io/badge/Discord-GPUStack-blue?logo=discord&logoColor=white"></a>
    <a href="https://twitter.com/intent/follow?screen_name=gpustack_ai" target="_blank">
        <img alt="Follow on X(Twitter)" src="https://img.shields.io/twitter/follow/gpustack_ai?logo=X"></a>
</p>
<br>

<p align="center">
  <a href="https://github.com/gpustack/gpustack/blob/main/README.md">English</a> |
  <a href="https://github.com/gpustack/gpustack/blob/main/README_CN.md">简体中文</a> |
  <a href="https://github.com/gpustack/gpustack/blob/main/README_JP.md">日本語</a>
</p>

<br>

## 概述

GPUStack 是一个开源的 GPU 集群管理器，用于 AI 模型推理服务和 GPU 实例供应。它配置和编排推理引擎（vLLM、SGLang、TensorRT-LLM 或您自定义的引擎），并支持按需启动可通过 SSH 访问的 GPU 实例。其核心功能包括：

- **多集群 GPU 管理。** 跨本地服务器、Kubernetes 集群和云提供商管理 GPU 集群。支持为模型部署和 GPU 实例进行 GPU 切分，并可配置显存和计算资源配额。
- **可插拔推理引擎。** 自动配置高性能推理引擎，如 vLLM、SGLang 和 TensorRT-LLM。您也可以根据需要添加自定义推理引擎。
- **Day 0 模型支持。** GPUStack 的可插拔引擎架构使您能够在新模型发布当天即可部署。
- **性能优化配置。** 提供低延迟和高吞吐预调优配置。支持 Prefill/Decode 分离，可分别配置两个阶段的副本与资源。平台统一管理共享 KV Cache，让兼容的部署和副本复用前缀缓存，并通过 L2 存储扩展缓存容量及跨节点复用。同时提供对 EAGLE3、MTP、N-grams 等推测性解码方法的内置支持。
- **内置性能评估。** Auto Tune 自动探索不同并发或请求速率，找到吞吐量上限或满足服务等级目标（SLO）的最大并发数。
- **GPU 实例。** 按需启动可通过 SSH 访问的 GPU 实例，适用于开发、微调和交互式工作负载。
- **企业级运维能力。** 支持自动故障恢复、负载均衡、监控、认证和访问控制。

## 架构

GPUStack 使开发团队、IT 组织和服务提供商能够大规模地提供模型即服务。它支持用于 LLM、语音、图像和视频模型的行业标准 API。该平台内置用户认证和访问控制、GPU 性能和利用率的实时监控，以及令牌使用量和 API 请求率的详细计量。

下图展示了单个 GPUStack 服务器如何管理跨本地和云环境的多个 GPU 集群。GPUStack 调度器分配 GPU 以最大化资源利用率，并选择合适的推理引擎以实现最佳性能。管理员还可以通过集成的 Grafana 和 Prometheus 仪表板全面了解系统运行状况和指标。

![gpustack-v2-architecture](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/gpustack-v2-architecture.png)

## 集群全景视图

[GPUStack 企业版](https://gpustack.ai/enterprise/)的 GPU 集群拓扑视图提供整个集群的实时全景：所有 Worker、GPU 和模型部署尽收眼底，并实时展示利用率、分配情况和健康状态。

![gpustack-cluster-topology](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/cluster-topology.png)

## 优化的推理性能

GPUStack 的自动化引擎选择和参数优化可开箱即用地提供强大的推理性能。下图展示了相较于默认 vLLM 配置的吞吐量提升：

![h200-throughput-comparison](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/h200-throughput-comparison.png)

有关详细的基准测试方法和结果，请访问我们的 [推理性能实验室](https://docs.gpustack.ai/latest/performance-lab/overview/)。

通过 GPUStack 的内置性能评估，探索模型部署的承载能力。**Auto Tune** 自适应调整负载，自动探测吞吐量上限或满足服务等级目标（SLO）的最大并发数，并通过详细的吞吐量与延迟图表为容量规划提供依据。

![gpustack-benchmark](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/benchmark.png)

## 支持的加速器

GPUStack 支持多种 AI 推理加速器：

- **NVIDIA GPU**
- **AMD GPU**
- **Ascend NPU**
- **Hygon DCU**
- **T-Head PPU**
- **MetaX GPU**
- **MThreads GPU**
- **Iluvatar GPU**
- **Cambricon MLU**
- **Intel GPU**
- **Denglin GPU**

有关详细的要求和设置说明，请参阅[安装要求](https://docs.gpustack.ai/latest/installation/requirements/)文档。

## 快速入门

### 前提条件

1.  一个至少配备一块 NVIDIA GPU 的节点。对于其他类型的 GPU，请在 GPUStack UI 中添加 worker 时查看指南，或参阅[安装文档](https://docs.gpustack.ai/latest/installation/requirements/)获取更多详细信息。
2.  确保 worker 节点上已安装 NVIDIA 驱动程序、[Docker](https://docs.docker.com/engine/install/) 和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。
3.  （可选）一个用于托管 GPUStack server 的 CPU 节点。GPUStack server 不需要 GPU，可以在仅有 CPU 的机器上运行。必须安装 [Docker](https://docs.docker.com/engine/install/)。同时支持 Docker Desktop（适用于 Windows 和 macOS）。如果没有专用的 CPU 节点，可以将 GPUStack server 安装在 GPU worker 节点所在的同一台机器上。
4.  GPUStack worker 节点仅支持 Linux。如果你使用 Windows，可考虑使用 WSL2 并避免使用 Docker Desktop。macOS 不支持作为 GPUStack worker 节点。

### 安装 GPUStack

运行以下命令，使用 Docker 安装并启动 GPUStack server：

```bash
sudo docker run -d --name gpustack \
    --restart unless-stopped \
    --stop-timeout 60 \
    -p 80:80 \
    --volume gpustack-data:/var/lib/gpustack \
    gpustack/gpustack
```

<details>
<summary>通过南京大学的 Quay 镜像站安装</summary>

如果在中国大陆访问 Docker Hub 较慢或无法拉取，可以通过[南京大学的 Quay 镜像站](https://sci.nju.edu.cn/9e/05/c30384a564741/page.htm)拉取 Server 镜像。

```bash
sudo docker run -d --name gpustack \
    --restart unless-stopped \
    --stop-timeout 60 \
    -p 80:80 \
    --volume gpustack-data:/var/lib/gpustack \
    quay.nju.edu.cn/gpustack/gpustack
```

后续拉取 GPUStack 默认镜像时，GPUStack 依次检查 Docker Hub、`quay.nju.edu.cn` 和 `quay.io`。如需固定使用 Quay 官方源，请将命令中的域名改为 `quay.io`，并在镜像名后加上 `--system-default-container-registry quay.io`。
</details>

检查 GPUStack 启动日志：

```bash
sudo docker logs -f gpustack
```

GPUStack 启动后，运行以下命令获取默认管理员密码：

```bash
sudo docker exec gpustack cat /var/lib/gpustack/initial_admin_password
```

打开浏览器，访问 `http://你的主机IP` 以进入 GPUStack UI。使用默认用户名 `admin` 和上面获取的密码登录。

### 设置 GPU 集群

1.  在 GPUStack UI 中，导航到 `集群` 页面。
2.  点击 `添加集群` 按钮。
3.  选择 `Docker` 作为集群提供商。
4.  填写新集群的 `名称` 和 `描述` 字段，然后点击 `保存` 按钮。
5.  按照界面指南配置新的 worker 节点。你需要在 worker 节点上运行一个 Docker 命令以将其连接到 GPUStack server。命令将类似于以下内容：
    ```bash
    sudo docker run -d --name gpustack-worker \
          --restart=unless-stopped \
          --privileged \
          --network=host \
          --volume /var/run/docker.sock:/var/run/docker.sock \
          --volume gpustack-data:/var/lib/gpustack \
          --runtime nvidia \
          gpustack/gpustack \
          --server-url http://你的_gpustack_server_url \
          --token 你的_worker_token \
          --advertise-address 192.168.1.2
    ```
6.  在 worker 节点上执行该命令以连接到 GPUStack server。
7.  worker 节点成功连接后，它将出现在 GPUStack UI 的 `Workers` 页面中。

### 部署模型

1.  在 GPUStack 用户界面中导航到 `Catalog` 页面。
2.  从可用模型列表中选择 `Qwen3.5-0.8B` 模型。

![从目录部署 qwen3](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/quick-start/quick-start-qwen3.png)

3.  部署兼容性检查通过后，点击 `Save` 按钮部署模型。

4.  GPUStack 将开始下载模型文件并部署模型。当部署状态显示为 `Running` 时，表示模型已成功部署。

![模型运行中](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/quick-start/model-running.png)

5.  点击导航菜单中的 `Playground - Chat`，检查右上角 `Model` 下拉菜单中是否选中了 `qwen3.5-0.8b` 模型。现在您可以在 UI  playground 中与模型聊天了。

![快速聊天](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/quick-start/quick-chat.png)

### 通过 API 使用模型

1.  导航到 `Access Control` > `API Keys` 页面，然后点击 `New API Key` 按钮。
2.  填写 `Name` 并点击 `Save` 按钮。
3.  复制生成的 API 密钥并将其保存在安全的地方。请注意，该密钥仅在创建时可见一次。
4.  您现在可以使用该 API 密钥访问 GPUStack 提供的 OpenAI 兼容 API 端点。例如，使用 curl 如下所示：

```bash
# 将 `your_api_key` 和 `your_gpustack_server_url`
# 替换为您实际的 API 密钥和 GPUStack 服务器 URL。
export GPUSTACK_API_KEY=your_api_key
curl http://your_gpustack_server_url/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -d '{
    "model": "qwen3.5-0.8b",
    "messages": [
      {
        "role": "system",
        "content": "You are a helpful assistant."
      },
      {
        "role": "user",
        "content": "Tell me a joke."
      }
    ],
    "stream": true
  }'
```

## 文档

请参阅 [官方文档站点](https://docs.gpustack.ai) 获取完整文档。

## 构建

1.  安装 [Docker](https://docs.docker.com/engine/install/)。
2.  运行 `make package`。

## 加入社区

扫码加入社区群：

<p align="left">
    <img alt="Wechat-group" src="https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/wechat-group-qrcode.jpg" width="300px"/>
</p>

## 贡献

如果您有兴趣为 GPUStack 做贡献，请阅读 [贡献指南](https://github.com/gpustack/gpustack/blob/main/docs/contributing.md)。

想为模型增加硬件支持？请参阅[部署配方贡献指南](https://github.com/gpustack/gpustack/blob/main/recipes/CONTRIBUTING.md)。

感谢所有为 GPUStack 做出贡献的开发者！

<a href="https://github.com/gpustack/gpustack/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=gpustack/gpustack" alt="GPUStack 贡献者" />
</a>

## 许可证

版权所有 (c) 2024-2026 GPUStack 作者

根据 Apache License, Version 2.0（"许可证"）授权；
除非符合许可证，否则您不得使用此文件。
您可以在 [LICENSE](https://github.com/gpustack/gpustack/blob/main/LICENSE) 文件中获取许可证副本。

除非适用法律要求或书面同意，根据许可证分发的软件按"原样"分发，无任何明示或暗示的担保或条件。
请参阅许可证中规定的特定语言管理权限及许可证下的限制。
