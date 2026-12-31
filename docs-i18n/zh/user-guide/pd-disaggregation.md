---
translation_status: translated
---

# PD 分离 { #pd-disaggregation }

预填充/解码（PD）分离将部署拆为独立运行的角色：**prefill** 计算提示词的 KV 缓存，**decode** 根据缓存生成 token，前方的 **router** 将每个请求串联到这两个阶段。KV 缓存通过网络在两者之间传输，而无需重新计算。

两个阶段的资源需求相反。Prefill 受计算能力限制，希望采用较大的张量并行；decode 受内存带宽限制，希望处理大量并发序列。单体部署必须为两者选用同一组参数。分离后，可以根据各自实际任务独立确定规模和调优，并按工作负载调整二者比例：提示词占比较高的工作负载需要更多 prefill，生成较长的工作负载需要更多 decode。

它也带来实际成本：请求在处理过程中需要跨网络传输，需要维持的角色从一个增加为三个，组的可用性取决于其中可用性最低的角色。只有两个阶段的需求确实冲突时，分离才值得采用。

## 何时有效，何时无效 { #when-it-helps-and-when-it-does-not }

以下三个问题决定是否适用：

1. **Prefill 和 decode 是否需要不同参数？** 如果一组引擎参数就能让两阶段达到可接受的效果，分离只会增加复杂性，不会增加吞吐量。
2. **提示词与生成内容的比例是否远离 1:1？** 收益来自两侧独立调整规模，只有负载明显不同时才值得。
3. **KV 传输是否足够快？** 每次请求都需要通过网络传输提示词的 KV 缓存。在低速或共享链路上，传输时间会抵消节省的 prefill 时间。

单 GPU，或提示词和生成内容都较短的工作负载，通常在不分离时更快。

## 部署分离模型 { #deploying-a-disaggregated-model }

1. 按常规方式部署模型，然后展开 `Disaggregation` 部分并启用。
2. 选择 **PD 模式**。一个模式就是一套完整方案，包括引擎、KV 连接器和 router，因此连接器、握手变量和端口都由这一选择确定，不会单独出现在表单中。可用模式取决于后端；针对其他引擎的模式会显示为禁用，并说明原因。
3. 设置每个角色的**副本数**。它决定比例：2 个 prefill 和 1 个 decode 构成 2P1D 组。
4. 在两侧需求不同时，覆盖各角色设置。保持继承的字段使用部署级值，因此只需填写不同之处。
5. 保存。

### 各角色独立配置后端 { #independent-role-backends }

Prefill、Decode、Router 可以分别使用不同的后端、版本和镜像。这里的**上层配置**，指部署页面顶部的后端设置。

**继承上层，还是单独设置？**

- 保持**继承上层**，该角色的后端、版本和镜像就跟随上层配置。
- 想单独设置某个角色，就在该角色中选择具体后端。后端、版本、镜像和命令会成为该角色自己的一组配置，之后修改上层配置不会改变这一组设置。

例如，Prefill 和 Decode 继续用 vLLM，Router 则选择你注册的路由后端。

**哪些设置优先？**

角色单独选择后端后，按下表决定使用什么。优先级从左到右，前一项没有配置时才看下一项。

| 设置 | 使用规则 |
| --- | --- |
| 版本 | 使用该角色选择的版本。选择 **Auto** 时，由该角色的后端自动选版本，不使用上层版本。 |
| 镜像 | 角色填写的镜像 → 所选后端和版本中配置的镜像 → GPUStack 自动选择的兼容 Runner 镜像。自己填写的镜像以它的 tag 或 digest 为准。 |
| Prefill / Decode 命令 | 角色填写的命令优先；没有填写时，按所选推理后端的默认方式启动。 |

选择 **Custom** 时，直接填写镜像。Prefill 和 Decode 还需要填写执行命令；Router 按下面的顺序选择命令。

**Router 的命令优先级**

系统从上到下查找，使用第一个可用的命令：

1. 你在 Router 角色中填写的执行命令。
2. Router 所选版本中定义的执行命令。
3. Router 所选后端的默认执行命令。
4. PD 方案自动生成的 Router 命令。

第 2、3 项来自 Router 自己选择的后端。无论是内置后端、社区后端，还是你注册的后端，都按这个顺序处理。只更换 Router 镜像，不会改变命令的优先级。如果这四处都没有可用命令，则无法保存部署。

**后端参数和环境变量**

这两项与后端、版本、镜像、命令分开配置：

- **后端参数**：Prefill 或 Decode 有自己的参数列表时，用这份列表替代上层列表。Router 使用自己的参数列表，追加到 Router 命令后。选择后端时，页面会带入该后端的默认参数，启动时以角色保存的列表为准。
- **环境变量**。部署级配置了环境变量时，可以为每个角色选择环境变量模式。新角色默认选择**继承并覆盖**。
    - **继承并覆盖**（`env_mode: merge`）合并部署级和角色级变量。同名变量以角色配置为准。
    - **只用本角色变量**（`env_mode: replace`）使用角色自己的变量表。角色变量表为空时，该角色的用户变量也为空。

    部署级变量为空、选择控件隐藏时，已选模式仍会保存。省略 `env_mode` 或设为 `null` 时，角色的 `env: null` 继承部署级变量。显式设置的字典（包括 `{}`）会整表替换部署级变量。

    Prefill 和 Decode 从后端默认值带入表单的变量会保存为角色变量。Router 按顺序从角色的生效环境变量、所选后端版本、后端默认配置及适用的 PD 方案默认值中取值。同名变量使用排在最前面的值。

Prefill 和 Decode 使用的后端和版本需要满足所选 PD 方案的要求。自行指定的镜像需要包含对应的启动程序，并支持匹配的连接器协议。

### Router 运行时命令模板 { #runtime-router-command-arguments }

角色或后端定义的命令拥有全部 flags；GPUStack 在 P/D 就绪后填入运行时数据，不追加方案 flags。两者都没有命令时，才使用 PD 方案的默认命令和成员更新策略。数据模板也支持 `custom` PD 模式。

- `{{worker_ip}}` 是当前 Router 的 Worker IP; `{{port}}` 是分配的服务端口; `{{ports.prometheus}}` 是方案分配的命名端口.
- `prefill` / `decode` 包含当前组内全部就绪端点，按地址稳定排序。每项提供 `ip`, `port`, `url`, `ports`. 命名端口属于各端点，例如 `{{p.ports.bootstrap}}`.
- `prefill_urls` / `decode_urls` 是 URL 列表，支持 `join`.

有两个 prefill 和两个 decode 端点时，下面两个循环各生成两组参数。可以按所用程序修改 flags 或监听地址。vLLM NIXL 示例：

```text
vllm-router --vllm-pd-disaggregation --kv-connector nixl
  --host 0.0.0.0 --port {{port}}
  --prometheus-host 0.0.0.0 --prometheus-port {{ports.prometheus}}
  {% for p in prefill %}
    --prefill {{p.url}}
  {% endfor %}
  {% for d in decode %}
    --decode {{d.url}}
  {% endfor %}
```

如果程序接受逗号分隔的端点列表：

```text
my-router --listen {{worker_ip}} --listen-port {{port}}
  --prefill-endpoints "{{prefill_urls | join(',')}}"
  --decode-endpoints "{{decode_urls | join(',')}}"
```

仅支持变量取值、端点或 URL 列表的单层循环，以及使用固定分隔符连接 URL 列表。未知变量和不支持的语法会在保存时拒绝；启动时缺少命名端口会报错。不支持任意函数调用、导入、条件、嵌套循环或其他过滤器。换行分隔参数；这是 argv 模板，不会隐式执行 shell。替换值包含空格或引号时仍保持为一个参数。

模板也可引用已配置的环境变量，例如 `{{ROUTER_CONFIG}}`。Router 使用其环境变量模式确定的生效变量，方案中的默认值优先级更低。模板中同名的运行时变量优先。

Router 继承上层配置时复用镜像和版本，但在任何 PD 模式下都不继承上层推理命令。独立选择后端时，使用其版本级 `run_command` 或 `default_run_command`，并保留后端定义中 entrypoint 与命令参数的正常组合语义。角色填写的 `run_command` 是完整启动命令，会覆盖该 entrypoint。没有任何可用命令来源（包括 `custom` PD 模式）时，提交会因缺少 Router 命令而被拒绝。

命令的字面文本遵循 POSIX 引号规则。正则表达式或路径包含反斜杠时，使用单引号包裹以保留反斜杠，例如：

```text
my-router --regex '\d+\s+' --config 'C:\models\router.json' --port {{port}}
```

部署保存原始模板；实例配置快照记录展开后的命令。引用对端数据的命令会在成员或其重启代次变化时重新展开，并重建 Router。没有引用对端数据的自定义命令需要手动维护成员；GPUStack 不根据 flags 推断成员管理 API。

显式指定 Router 或部署镜像时，完整命令会覆盖镜像自带的应用 ENTRYPOINT，无需镜像内提供 shell。

## 组的启动方式 { #how-a-group-starts }

启动顺序经过设计，了解它有助于理解组启动时显示的状态：

1. Prefill 和 decode 实例在同一事务中**同时**创建。支持 gang admission 时，它们也会一同准入，因为只启动一半的组无法提供服务。
2. 两个角色各自都有运行中的成员后，才创建 **router**。它最后创建，是因为其命令行包含对端地址，而对端启动前这些地址尚不存在。
3. Router 启动后注册组端点。只注册 router；prefill 和 decode 成员虽在各自端口提供 OpenAI 形式的 API，但都无法独立完成整个请求。

因此，组在开始服务之前会短暂报告 `Partially ready`，这是正常流程，而非故障。

### Router CPU 调度 { #router-cpu-placement }

GPUStack 用 Worker 上报的 CPU 总量减去其他 PD Router 的预留量，再检查是否满足当前 Router 的请求（默认 2 核）。预留在放置时生效，不需要等容器创建。没有上报 CPU 容量的 Worker 不参与选址；旧版本未记录 CPU 预留的实例在重新放置后才开始计入。

这是 GPUStack 内部的计账，不代表 Kubernetes 节点的剩余配额。如果 kubelet 拒绝 Pod 并报告 `OutOfcpu`，GPUStack 会保留原因。启用**出错时重启**且 Worker 支持停止确认时，GPUStack 等待旧 Pod 清理后，优先尝试在本轮恢复中未拒绝过该 Router 的合格 Worker。所有合格 Worker 都试过后，退避后可开始新一轮。滚动升级期间，不支持停止确认的 Worker 仍在本机重试。

## 理解组状态 { #reading-a-groups-state }

| 显示内容 | 含义 |
| --- | --- |
| `Pending` | 尚无运行中的成员。 |
| `Partially ready` | 已有成员启动，但组仍无法服务：某个角色没有就绪成员，或 router 的端点尚未注册。 |
| `Running` | 每个角色至少有一个就绪成员，且端点已注册。 |
| `Ratio 2:1 (currently 1:1)` | 组正在服务，但尚未达到请求的比例。显示在状态旁边，不替代状态。 |
| 时钟图标 / `Config changed` | 运行中的成员早于当前显示的配置；重启之前，角色无法扩容。参见[应用配置更改](#applying-a-configuration-change)。 |

未达到请求比例属于降级，而不是独立状态：请求 3P1D、实际运行 2P1D 的组仍可服务，只是吞吐量达不到规划值。

## 应用配置更改 { #applying-a-configuration-change }

编辑分离部署**不会**使其重启。更改会被保存，组标记为正在运行旧配置；重启前不会发生变动。

这是有意为之。逐个重启成员会在一段时间内将使用新配置的 prefill 与使用旧配置的 decode 配对，而引擎会接受这种配对。例如，上下文长度不匹配时，握手能完成，KV 能成功传输，短提示词也能正确回答；只有提示词超过 decode 侧窗口时才会失败，而此时 prefill 计算成本已经付出。错误答案比重启更糟，因此重新启动任何成员之前，会先停止整个组。

在部署上使用 `Restart` 应用更改。它会停止整个组，并让其按当前配置重新组成。不提供仅重启部分角色的操作，因为这正会产生上述新旧混配。

如果没有待应用的配置更改，伸缩会修改各角色的实例数，而无需重启整个组。Router 行为取决于所选配方在 `pd-modes.yaml` 中的 `router.membership_update`：

| 策略 | 内置配方 | 伸缩或成员恢复时的行为 |
| --- | --- | --- |
| `dynamic` | vLLM NIXL（P/D）、vLLM Ascend Mooncake（P/D）、SGLang Mooncake/NIXL（`SGLang Model Gateway`） | GPUStack 通过成员管理 API 更新 router。 |
| `restart` | vLLM Mooncake、SGLang Mooncake/NIXL（`sgl-router`，SGLang `>=0.5.23` 默认）、vLLM NIXL（E/P/D）、vLLM Ascend Mooncake（E/P/D） | 新增 GPU 成员就绪后，GPUStack 替换 router，刷新启动时的对端和 bootstrap 元数据。移除或重启成员时，只要两侧均有可用对端，就立即触发刷新。保留的 GPU 实例继续运行，但服务会短暂不可用，正在处理的请求可能失败。 |
| `manual` | Custom | 操作人员更新 router 对端和 bootstrap 元数据，并在需要时重启 router。 |

不含运行时参数占位符的静态 Router 命令采用手动成员管理；包含占位符的命令按上文规则更新。部署表单和副本编辑器显示所选或已绑定配方的策略。删除实例时，如果恢复需要替换 router 或由操作人员处理，也会给出警告。

静态 router 快照包含实例身份、重启代次、HTTP 地址和具名端口。因此，即使替换或重启发生在相同地址，仍会刷新 Mooncake bootstrap 元数据。没有快照的现有 router，会在对端就绪时替换一次。

**存在已保存但尚未重启应用的更改时，角色不能扩容。** 新成员将根据已编辑配置创建，与未采用该配置的旧成员并行运行，形成上述新旧混配。伸缩设置会在重启时与配置更改一同生效。

**缩容**仍立即生效，无论是否存在待应用更改，因为减少成员不会产生不匹配的配对。

## 结合共享 KV 缓存使用 { #using-a-shared-kv-cache-with-it }

分离部署与共享 KV 缓存互补，而非相互替代。GPUStack 会自动组合两者：按常规方式接入缓存服务，两个连接器就会合并为引擎接受的一份配置。

每个接入缓存的 vLLM 角色都会生成 `MultiConnector[PD, Store]`。包装连接器在 prefill 上使用 `kv_producer`，在 decode 上使用 `kv_consumer`。各子连接器保留其传输或存储所需角色。

| 模式 | 无缓存 | 进程内缓存 | 缓存服务 |
| --- | --- | --- | --- |
| `vllm-nixl`（NVIDIA 默认） | `NixlConnector` | `NixlConnector` + `SimpleCPUOffloadConnector` | 仅 prefill：`NixlConnector` + LMCache；仅支持 LMCache |
| `vllm-mooncake`（NVIDIA） | `MooncakeConnector` | `MooncakeConnector` + `SimpleCPUOffloadConnector` | `MooncakeConnector` + `MooncakeStoreConnector`；仅支持 Mooncake |
| `vllm-ascend-mooncake` | 根据模型选择的 Mooncake PD 连接器 | PD 连接器 + `SimpleCPUOffloadConnector` | PD 连接器 + `AscendStoreConnector`；仅支持 Mooncake |

进程内 `SimpleCPUOffloadConnector` 子连接器在两个角色上都使用 `kv_both`。对于 NIXL，共享 LMCache 仅支持 prefill。即使 MultiConnector 将请求的加载分配给 NIXL，其 MP 连接器仍可能加载缓存前缀；第二次异步完成可能使 decode 崩溃（[vLLM #53049](https://github.com/vllm-project/vllm/issues/53049)）。NVIDIA Mooncake Store 在 prefill 上使用 `kv_both`，在 decode 上使用 `kv_consumer`。昇腾 Store 在 prefill 上使用 `kv_producer`，在 decode 上使用 `kv_consumer`。这些配置遵循 [vLLM 0.29 Mooncake Store](https://docs.vllm.ai/en/v0.29.0/features/mooncake_store_connector_usage/#disaggregated-prefill-decode-xpyd) 和 [vLLM-Ascend 0.23 KV pool](https://docs.vllm.ai/projects/ascend/en/v0.23.0/user_guide/feature_guide/kv_pool.html)。

昇腾为标准 KV 布局选择 `MooncakeConnectorV1`，包括 Qwen3、GLM-5 和 DeepSeek V3.1；为 DeepSeek V4、V4 Flash 和 V4 Pro 等混合布局选择 `MooncakeHybridConnector`。选择依据是预训练配置，包括压缩注意力和循环层，而非部署名称。两个角色使用同一份保存的选择。如果布局元数据不可用，混合连接器负责回退处理标准布局。GPUStack 会针对部署的模型输入保留此选择，避免某成员启动后元数据才变得可用，导致其他成员使用不同连接器。

NIXL 缓存组合使用 vLLM 0.26 起提供的真实块契约。PD 方案声明支持的缓存提供商和连接器设置，不定义或检查缓存服务版本或客户端包要求。缓存提供商负责自身服务与客户端的兼容性。Runner 依赖仍为 0.5.4。两种 NVIDIA 模式都以 vLLM 0.27.1 或更高版本为内置 runner 基线：这些 CUDA runner 提供从引擎镜像运行的 `vllm-router` 0.1.15。昇腾模式基于相同原因采用 CANN 0.23 基线。这些最低版本描述 GPUStack 内置镜像，而非每个连接器首次出现在上游的版本。

NVIDIA Mooncake 配合共享 Store 时，还有额外的 0.29 基线。GPUStack 0.29 runner 包含被拒绝加载的修复：Store 子连接器必须跳过已分配给 PD 子连接器的加载。MultiConnector 向未选中的 Store 传递零个外部 token，修复会在发出待处理加载前检查 `can_load`。这也适用于 decode 侧缓存命中。原版 vLLM 0.29 需要回移此修复，上游 0.30 已包含它。参见 [runner 修复](https://github.com/gpustack/runner/commit/f0264ed)。

请为每个需要缓存的角色单独接入服务。下拉菜单会按模式、提供商和角色筛选服务，API 也会强制执行这些兼容规则。PD 引擎版本范围属于建议：选择超出范围的内置引擎版本时，会针对模式或已启用缓存显示警告，但仍允许部署和注入缓存。自定义版本和显式指定的镜像不会显示此类警告。
启动失败通过实例状态和日志报告。

Auto 当前根据后端、加速器运行时和平台选择 runner，不会按 PD 模式或缓存组合的版本范围筛选。SGLang 通过参数和配置文件接入 LMCache 或 MeshFusion，而不使用 vLLM MultiConnector。

NVIDIA Mooncake 要求推理镜像中包含其 transfer-engine 运行时和 RDMA 支持。GPUStack runner 镜像还暴露 Mooncake 传输/过期指标，传输计数器在 prefill 上读取。GPUStack 分配唯一的 prefill bootstrap 端口，并传递给 router。使用 vllm-router 0.1.15 时，成员变化会重启 router 以刷新 bootstrap 元数据，可能短暂中断流量。

### 独立 SGLang Router 的分词器文件 { #tokenizer-files-for-the-standalone-sglang-router }

启用 KV Event Routing 时，独立的 `sgl-router` 会使用模型分词器进行前缀匹配。在 Docker 和 Kubernetes 上，Router 均以只读方式挂载分词器目录。

- 对于 Hugging Face 和 ModelScope 模型，Router Worker 会将分词器文件下载到模型缓存下的 `_tokenizers` 目录中。这些文件使用与模型权重分开的 ModelFile 记录。
- 对于 `local_path` 模型，请在每个符合条件的 Router Worker 的指定路径上提供模型目录，并包含 `tokenizer.json` 和 `tokenizer_config.json`。Router 以 UID 和 GID 1000 运行，需要遍历目录和读取文件的权限。在常规属主下，目录权限 `0755` 与文件权限 `0644` 可正常工作。在 Kubernetes 上，当目录位于 Worker 卷内时，GPUStack 使用只读 subpath；对于其他节点本地目录，则使用只读 host path。
- 配方中的 `--no-tokenizer` 启动方式会跳过模型下载和分词器挂载。

请同时更新 Server 和 Router Worker，以便远程模型使用仅下载分词器的路径。

## 网络要求 { #networking-requirements }

### Kubernetes：Pod 需要集群提供的能力 { #on-kubernetes-what-the-pods-ask-the-cluster-for }

组成员同时需要主机网络、hostPort、主机 IPC 和设备挂载，超出了 `baseline` Pod Security Admission 级别允许的范围。GPUStack 会据此为自己管理的命名空间设置标签。其对自备集群的含义，以及**不**涵盖的内容，参见[命名空间与 Pod Security Admission](cluster-management.md#namespaces-and-pod-security-admission)。

### KV 传输接口 { #the-kv-transfer-interface }

在内置的 vLLM NIXL 和 SGLang NIXL 部署中，UCX 可能选择容器网桥，例如 `docker0`、`br-*` 或 `flannel.1`。如果 UCX 公布了对端无法访问的地址，握手就会失败。GPUStack 按以下优先级为每个 Worker 选择 KV 传输接口。

1. **编辑节点**中的 **KV 传输网卡**。
2. Worker 启动配置（`--kv-transfer-ifname`、`GPUSTACK_KV_TRANSFER_IFNAME` 或 Worker 本地 YAML 中的 `kv_transfer_ifname`）。
3. 集群 **Worker Configuration** YAML 中的 `kv_transfer_ifname`。
4. 自动检测。存在多个候选接口时，实例错误信息会列出这些接口，请据此指定传输设备。

仅包含空白字符的值视为未设置。实例启动时，GPUStack 去除每个逗号分隔条目首尾的空白字符，再通过 `UCX_NET_DEVICES` 按指定顺序将设备名和端口传给 UCX。示例包括 Linux 接口 `ens5f0`、本机 RDMA HCA 端口 `mlx5_2:1`，以及以逗号分隔的设备列表 `ens5f0,ens6f0`。

每次 Prefill 或 Decode 实例启动时，包括扩容和故障恢复时，都会读取最新的节点覆盖值和集群默认值。运行中的实例会继续使用启动时选定的设备。重启 PD 部署即可将更改应用到所有实例。

### Ascend Mooncake 网络配置 { #ascend-mooncake-networking }

在 `vllm-ascend-mooncake` 中，宿主机侧的握手使用 Worker 的注册 IP（`worker_ip`）和承载该地址的宿主机接口（`Worker.ifname`）。KV 数据通过 NPU 侧的 RoCE 端口传输。GPUStack 将本机的 `/etc/hccn.conf` 挂载到 Prefill 和 Decode 容器中。

### 端口 { #ports }

每个角色需要自己的 HTTP 端口，以及连接器要求的端口。GPUStack 从 Worker 的服务端口范围中按连续端口段分配，确保同一主机上的两个成员不会冲突。

默认范围包含 **64 个端口**，对大多数部署足够，但并非所有部署都适用：使用每 rank 一个端口的连接器时，张量并行大小为 8 的成员会占用九个端口。如果每台主机运行多个此类成员，请扩大 `--service-port-range`。

!!! warning "GPUStack 无法管理的三类端口"

    某些连接器会绑定由引擎在运行时选择的端口，并未在 GPUStack 能读取的任何位置声明：

    - SGLang 的 rank 端口，来自主机临时端口范围；
    - Mooncake 每 rank 的 transfer-engine 握手端口；
    - Mooncake 的 segment 端口。

    对于这些端口，配置文件中写入的值**不是**实际绑定端口，因此 GPUStack 无法预留它们，也无法将其声明为主机端口。观测到的范围约为 15000–17000 和 20000–20800，因此默认服务范围（40000–40063）不会与它们相遇；避免冲突靠的是范围分离，而非预留。

    **因此，不要将 `--service-port-range` 移入这些范围。** 实测中，当连接器端口段从 20001 开始时，成员自身的第二个 rank 尝试绑定 20003，却发现该端口已被引擎刚刚自行选择的 transfer-engine 端口占用。同样的部署将端口段放在默认范围后，第一次就成功启动。

    如果成员反复重启且始终无法达到 `Running`，请检查引擎日志中是否有 `Address already in use`。

    端口去重也仅覆盖一个 Worker 进程。同一主机上的第二个 GPUStack Worker，或手动启动的容器，都不在其管理范围内。

## 约束 { #constraints }

推理引擎版本、模型和 KV connector 决定支持哪些张量并行拓扑。不兼容的配置可能在启动时或传输 KV 时出错。两侧启动后，发起推理请求并确认 Decode 收到了远端 KV。

在部署顶层 `env` 中将 `GPUSTACK_SKIP_MODEL_EVALUATION` 设置为非空值（例如 `1`），模型元数据评估出错时仍可继续预检。模型目录的规格可以提供该变量的默认值。预检照常校验输入、报告必须跨主机部署的角色，并在条件允许时估算资源需求。

对于 PD，此设置会跳过早期卡型检查。仅在未设置[引擎校验策略](../environment-variables.md#engine-compatibility-checks)时，才会同时跳过 P/D 配对检查。设置策略后，只有两个角色都允许以警告方式继续，GPUStack 才会将兼容性判断交给引擎。GPUStack 照常校验部署结构，在实际调度时检查 Worker 是否符合要求并分配资源和端口。

默认情况下，GPUStack 会在保存部署时检查以下设置。

- **Prefill 和 decode 必须声明相同的上下文长度。** 没有引擎会检查这一点，不匹配在长提示词到来之前不可见。
- 两侧的**数据类型、KV 缓存数据类型、块大小和 KV 缓存布局必须一致**。
- **角色引擎必须是所选模式能够配置的引擎。** 跨角色混用引擎需要 `custom` 模式，并由你提供连接参数。
- **使用 `custom` 模式的分离部署不能同时使用扩展 KV 缓存。** 其他模式都会自动组合两者（参见[结合共享 KV 缓存使用](#using-a-shared-kv-cache-with-it)）；`custom` 完全不注入连接器配置，因此没有可以组合缓存的配置，需要自行编写组合配置。
- **定时伸缩与分离部署不能组合使用。**

在 `vllm-nixl` 中使用混合循环状态与注意力的模型，或在 `vllm-mooncake` 中使用 Qwen3 Gated DeltaNet 模型时，如果仅在 Prefill 或 Decode 一侧启用多 Token 预测（MTP），模型评估会给出兼容性警告。两端缓存布局不同时，即使引擎启动成功，也可能在首次 KV 传输时失败。请在两侧配置兼容的 MTP，或在两侧都关闭 MTP。如果已确认运行时支持该组合，仍可提交部署。使用自定义启动配置时，请核对运行时的连接器要求。

对于 `vllm-nixl`，兼容性检查包括角色专用环境变量。`VLLM_KV_CACHE_LAYOUT` 接受等价别名（`NHD`/`LBNHC` 和 `HND`/`LBHNC`）。对于 MLA 模型，`VLLM_MLA_DISABLE` 必须产生兼容的潜在 KV 表示。在支持的运行时中，NIXL 循环状态传输要求 `VLLM_SSM_CONV_STATE_LAYOUT=DS`。对于分块局部注意力，会结合 HMA 参数检查 `VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE`。显式选择的注意力后端也会比较。

这些检查使用每个角色按其模式解析后的环境变量。依赖模型的检查也会读取源配置。未知配置、运行时版本和传输布局通过 `pairing_unverified` 报告。角色之间的网络地址、端口、设备名称和性能设置可以不同。实验性的布局置换仍受引擎传输方向和 HMA 限制约束。

## 限制 { #limitations }

- Router 以单副本运行。
- **`custom` router 完全按所写配置部署。** 内置模式会将上游 router 的熔断器设置为默认阈值，即十次失败请求；自定义 router 保留自身附带的默认值。
- 使用内置 runner 镜像的 router 会将 `nofile` 软上限提高到 65536，但不超过可用的硬上限。如果 router 角色显式指定了 `image_name`，或从部署级配置继承了该字段，则保留直接启动方式，以支持不包含 shell 的镜像。这类镜像的 `nofile` 限制需要通过容器运行时配置。
- **vLLM 模式下，返回错误的 prefill 成员不会从轮转中移除。** 上游 router 只将传输错误视为 prefill 失败，因此 prefill 返回 HTTP 500 时只会记录日志，请求仍继续发往 decode 并返回 200。实测使用模拟 prefill，让十二次请求全部失败，均未触发熔断。SGLang 模式则会把此类错误计入熔断器。无论哪种模式，组面板中的 **PD Effectiveness** 指标才是发现某成员已停止贡献的依据；router 自身的请求计数器无法反映。
- **组空闲期间死亡的成员，要到下一次请求时才会被发现。** 检测沿请求路径执行，没有流量就没有检测机会；router 后台扫描每分钟运行一次。空闲期后的首批请求会重试，然后绕过死亡成员路由。
- 组内所有成员必须使用相同 GPU 类型；混用卡型的组无法原子准入。
- 角色仅限 prefill、decode 和 router。
- **路由策略。** `vllm-nixl` 和 `vllm-ascend-mooncake` 启用 `--enable-igw` 时，Prefill 和 Decode 共用一个全局策略。默认值为 `cache_aware`，可在 Router 角色中用 `--policy` 修改。静态 `vllm-mooncake` 和 SGLang 等支持分段策略的模式，可以用 `--prefill-policy` 和 `--decode-policy` 分别设置。

### 渲染请求返回 HTTP 403 { #http-403-on-render-requests }

使用 `cache_aware` 策略时，vLLM Router 在为 `/v1/chat/completions` 请求选择路由前，可能会向 Prefill 和 Decode 两端的引擎发送提示词渲染请求。如果 vLLM 引擎未启用 `--enable-scale-out`，其访问日志可能显示 Router 发起的 `POST /v1/chat/completions/render` 返回 HTTP 403。可在该引擎的启动日志中查找 `Scale-out endpoints are disabled`，确认 scale-out 端点已禁用。

Router 将此类 403 归为 `preparation_rejected`，不会回退到 `/tokenize`。缺少用于前缀匹配评分的提示词 token 时，Router 可能会为受影响的阶段选择负载最低的 Worker。原始聊天请求仍可能成功。

当两个阶段都使用 `cache_aware` 时，Router 的 Prometheus 计数器 `vllm_router_kv_routing_inputs_total{transport="pd_decode",result="preparation_rejected"}` 只统计 Decode 阶段被拒绝的准备请求。该计数器无法区分 HTTP 状态码，也不统计 Prefill 阶段被拒绝的准备请求或失败的聊天请求。

- 如果无需按缓存亲和性选择路由，且 Router 使用全局策略，可在 Router 角色中设置 `--policy round_robin`。
- 如果需要保留缓存感知路由，可考虑在受影响的 vLLM 引擎上启用 `--enable-scale-out`。此参数还会启用其他端点，请先检查访问控制。
