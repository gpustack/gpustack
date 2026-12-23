---
translation_status: translated
---

# 模型目录 { #model-catalog }

模型目录是经过 GPUStack 调优的模型索引。

## 浏览模型 { #browse-models }

进入 `Catalog` 页面即可浏览模型目录。可以按名称和类别筛选模型。以下截图展示模型目录页面：

![模型目录](../assets/model-catalog.png)

## 从目录部署模型 { #deploy-a-model-from-the-catalog }

单击模型卡片即可从模型目录部署模型。页面会显示模型部署配置，可以检查和自定义部署配置，然后单击 `Save` 按钮部署模型。

## 自定义模型目录 { #customize-model-catalog }

可以在 GPUStack Server 配置中使用 `--model-catalog-file` 参数提供 YAML 文件，以自定义模型目录。它接受本地文件路径或 URL。结构定义可参考[内置模型目录文件](https://github.com/gpustack/gpustack/blob/main/gpustack/assets/model-catalog.yaml)。

要在不重启 GPUStack Server 的情况下自定义目录，请改为配置目录来源：自定义文档会替换随包提供的目录，抽屉中也会提供该目录，供你作为编辑起点。参见 [OTA 内容更新](ota-content-updates.md)。

如果要在平台的模型目录基础上添加，而不是替换它，在你的文档中设置 `include_platform_entries: true`。这时文档中的模型集合、草稿模型和配方会按名称并入官方模型目录（尚未拉取官方目录时并入内置目录），官方条目也会继续更新。两边有同名模型集合时，它们的规格合并在一起；有同名草稿模型或配方时，使用你的。

以下是自定义模型目录 YAML 文件的示例：

```yaml
draft_models:
- name: Qwen3-8B-EAGLE3
  algorithm: eagle3
  source: huggingface
  huggingface_repo_id: Tengyunw/qwen3_8b_eagle3
model_sets:
- name: Deepseek R1 0528
  description: DeepSeek-R1-0528 is a minor version of the DeepSeek R1 model that features enhanced reasoning depth and inference capabilities. These improvements are achieved through increased computational resources and algorithmic optimizations applied during post-training. The model delivers strong performance across a range of benchmark evaluations, including mathematics, programming, and general logic, with overall capabilities approaching those of leading models such as O3 and Gemini 2.5 Pro.
  home: https://www.deepseek.com
  icon: /static/catalog_icons/deepseek.png
  categories:
    - llm
  capabilities:
    - context/128K
  size: 671
  licenses:
    - mit
  release_date: "2025-05-28"
  specs:
    - mode: throughput
      quantization: FP8
      gpu_filters:
        vendor: nvidia
        compute_capability: ">=9.0" # Hopper or later
      source: huggingface
      huggingface_repo_id: deepseek-ai/DeepSeek-R1-0528
      backend: SGLang
      backend_parameters:
        - --enable-dp-attention
        - --context-length=32768
    - mode: standard
      quantization: FP8
      source: huggingface
      huggingface_repo_id: deepseek-ai/DeepSeek-R1-0528
      backend: vLLM
      backend_parameters:
        - --max-model-len=32768
```

### 在隔离环境中使用模型目录 { #using-model-catalog-in-air-gapped-environments }

内置模型目录从 Hugging Face 或 ModelScope 获取模型。如果在无法访问互联网的隔离环境中使用 GPUStack，可以自定义模型目录，改用本地路径模型来源。以下是示例：

```yaml
model_sets:
- name: Deepseek R1 0528
  description: DeepSeek-R1-0528 is a minor version of the DeepSeek R1 model that features enhanced reasoning depth and inference capabilities. These improvements are achieved through increased computational resources and algorithmic optimizations applied during post-training. The model delivers strong performance across a range of benchmark evaluations, including mathematics, programming, and general logic, with overall capabilities approaching those of leading models such as O3 and Gemini 2.5 Pro.
  home: https://www.deepseek.com
  icon: /static/catalog_icons/deepseek.png
  categories:
    - llm
  capabilities:
    - context/128K
  size: 671
  licenses:
    - mit
  release_date: "2025-05-28"
  specs:
    - mode: throughput
      quantization: FP8
      gpu_filters:
        vendor: nvidia
        compute_capability: ">=9.0" # Hopper or later
      source: local_path
      local_path: /path/to/DeepSeek-R1-0528
      backend: SGLang
      backend_parameters:
        - --enable-dp-attention
        - --context-length=32768
    - mode: standard
      quantization: FP8
      source: local_path
      # assuming you have /path/to/DeepSeek-R1-0528 directory
      local_path: /path/to/DeepSeek-R1-0528
      backend: vLLM
      backend_parameters:
        - --max-model-len=32768
```

### 部署配方 { #deployment-recipes }

部署配方是部署表单为一个模型提供的配置，与模型目录自带的规格并列：每个配方写明了它所针对的后端、版本、参数和硬件，来自 vLLM Recipes 和 SGLang Cookbook。配方随模型目录一起提供：内置目录和官方目录各自带有发布在旁边的配方文档（[`model-recipes.yaml`](https://github.com/gpustack/gpustack/blob/main/gpustack/assets/model-recipes.yaml)），官方配方独立于官方目录更新。

图像、视频和文本转语音模型的配方来自同一站点上的 vLLM-Omni 配方。配方渲染的每个任务（例如文生视频）在其声明的每种硬件上各成一个配置，任务名称是配置标题的最后一段。同一条命令能服务的多个任务合为一个配置。没有声明硬件的配方，按不限硬件提供，集群中最大的 Worker 有上游写明的显存即可适配。这些配置需要带有 vLLM-Omni 的 vLLM 版本。需要专为该模型构建的镜像的配置不会导入；`--num-gpus` 写明的 GPU 数多于并行参数相乘结果的配置也不会导入，因为 GPUStack 按并行参数相乘的结果调度 GPU。

你自己的模型目录可以在 `recipes` 下列出配方，每个配方都遵循该文档的结构：

```yaml
recipes:
- name: org/My-Model
  title: My-Model
  models:
  - repo_id: org/My-Model
  variants:
  - name: vllm:h200:tp
    backend: vLLM
    backend_version: ">=0.30.0"
    repo_id: org/My-Model
    quantization: bf16
    mode: latency
    strategy: single_node_tp
    strategy_label: Tensor Parallel
    hardware:
      id: h200
      label: H200
      vendor: nvidia
      gpu_names: ["H200*"]
      gpu_count: 8
    backend_parameters:
    - --tensor-parallel-size=8
    origin:
      source: my-team
model_sets:
- name: ...
```

GPUStack 依次从自定义目录、官方目录和内置目录中选取配方。省略 `recipes` 会保留官方或内置配方。如果未启用 `include_platform_entries`，显式设置 `recipes: []` 会禁用这些配方。自定义配方默认替换平台配方，设置 `include_platform_entries: true` 可以合并两者。

配方可用的字段见[模型目录结构](#model-catalog-schema)。

在部署表单和模型库的部署抽屉中，**配方**字段按名称列出模型的配置：模型版本、配置针对的硬件、后端、优化取向，vLLM 的配置还带有并行策略，例如 `DeepSeek-R1 · H200×8 · vLLM · 吞吐优先 · DEP` 或 `DeepSeek-R1 · H200×8×2 节点 · vLLM · 面向生产 · PD`。适用于当前集群的配置排在最前，其他硬件的配置需要展开后才显示；每组中模型自己的配置排在任意模型的配置之前。新建部署时，如果只匹配到一个配方，GPUStack 可以自动应用默认配置。复制部署或编辑表单时会保留已有值。匹配到多个模型时，请手动选择配方。配置首先按与集群的匹配程度排序。匹配程度相同时，自定义配置优先于平台配置，单节点配置优先于多节点或 PD 分离配置。从模型库卡片部署时，卡片对应的模型版本优先于配方中的其他版本。字段右侧按钮打开的**配方构建器**可以逐项选择配置（后端、硬件、版本、策略），开关功能、调优，并预览参数；在其中改动过的配置会在字段中标为“已调整”。配置中的推测解码会填入表单的**推测解码**设置，而不是写在参数里，因此草稿模型由 GPUStack 随模型一起下载（从 ModelScope 部署时从 ModelScope 下载），也可以像其他设置一样修改。设置中没有对应字段的选项（如 vLLM 的 `draft_sample_method`）以 `--speculative-config.<key>=<value>` 的形式留在参数中，GPUStack 会把它们合并进传给 vLLM 的同一份配置；两处设置了同一个字段时以参数为准，与参数优先于 GPUStack 自行设置的其他值一致。从本地路径部署时，以仓库名指定的草稿模型从模型库所用的仓库下载：服务端无法访问 Hugging Face 时从 ModelScope 下载，否则从 Hugging Face 下载。

管理员和组织所有者也可以不写文档，直接在**模型库**页面管理配方：切换到**配方**，会逐行列出所有配置，模型是其中一列；可以直接部署某个配置，为某个模型或任意模型添加自己的配置，克隆任一配置作为起点，以及编辑、删除自己的配置。配置的**显示名称**前半部分是模型、硬件和后端，根据下方的选择自动生成，后面接你填写的名称，例如 `Qwen3-8B · H200×1 · vLLM · long-context`；配方列表和部署表单的**配方**字段都按它显示。克隆配置时名称预填为原名称加 `-copy`。适用于任意模型的配置不指定模型版本：它的名称以**任意模型**开头，在**配方**字段中排在该模型自己的配置之后，在**配方构建器**的模型下拉框中，与模型自己的配方并列为**任意模型**；选择后只设置后端、版本、参数和环境变量，模型保持部署时选择的不变。部署操作菜单中的**保存为配方**会带入后端、版本、参数和所用 GPU 的信息。模型没有仓库可填，或集群无法访问模型仓库时（如离线环境），来源选择**本地路径**，填写模型在 Server 或 Worker 上的目录：系统从这里的 `config.json` 识别模型，以本地路径部署该模型时也会提供此配置。从本地路径部署保存时会按这种方式带出。以这种方式添加的配置位于所有模型目录之上，并显示为自定义提供。组织所有者添加的配置属于该组织：只有该组织的成员能在**配方**列表、部署表单和模型库卡片中看到，它们在那里并入平台的配方；其他组织的配置永远不会显示。管理员在未进入任何组织时添加的配置属于平台，所有组织都能看到。管理员在**全部**视图中管理平台配置，切换到具体组织后可管理该组织的配置。保存前请检查参数和环境变量中是否包含凭据。只有选择**带入部署环境变量**后，环境变量才会加入草稿。即使选中该项，GPUStack 也会过滤 `HF_TOKEN` 等常见凭据变量。**模型名称**决定新配置属于哪个模型：输入已有模型的名称，配置会加入它的配方；输入新名称则作为新模型。只有自定义配置的模型只在**配方**中列出，不会成为**模型库**卡片，因为没有地方提供它的图标、发布时间等信息；通过模型库来源添加该模型后，它会有卡片，这些配置也会并入其中。已列出该模型版本的配方对应的模型会自动填入，例如 `Qwen/Qwen3-8B-FP8` 对应 Qwen3-8B；否则填入模型版本自己的名称。结构相同的模型（如微调前的原模型）只作为建议，因为 `config.json` 分不出模型和由它微调的 Reranker。部署某个配方列出的模型版本时，先提供写给它的配置，再提供该配方中量化方式相同（如都未量化）的其他配置。

**配方**列表可按任一列排序，并按来源、后端和 **GPU 厂商**筛选。要把配置复制到另一套环境或纳入版本管理，勾选后点击**导出 YAML**，或在单个配置的操作中选择它：导出的文件是上文格式的配方文档，包含这些配置用到的模型版本、功能和策略。管理员和组织所有者点击**导入 YAML** 即可把文档中的配置添加为自己的配置（组织所有者导入的配置属于该组织）：每个配置加入 `name` 对应的自定义配方，与其中已有配置同名的会替换原配置；写入前会先校验整个文档。内置或上游配置导出时保留原名，原样导入后会在其配方中取代原配置；如需与原配置并存，请在文件中改名。API 中对应的是 `POST /v2/recipes/export` 和 `POST /v2/custom-recipes/import`。

对于 API 客户端，`GET /v2/model-sets` 返回带有数字 ID 的目录条目。添加 `include_recipes=true` 可同时获取仅由配方生成的卡片。识别模型、获取详情、评估和渲染时，使用相同的 `cluster_id`。渲染时传入详情中的 `revision` 可检测配方是否有变更。使用 `POST /v2/custom-recipes/variants` 追加单个配置。更新或删除自定义文档时必须提供整数查询参数 `revision`。如果版本已过期或新增的配置重名，服务端会返回 HTTP 409。请刷新文档后重试。

### 模型目录结构 { #model-catalog-schema }

模型目录 YAML 文件包含以下部分：

- `draft_models`：用于推测解码的草稿模型列表。
- `model_sets`：经过测试和优化的模型集合列表。
- `recipes`：可选。你自己的部署配方，参见[部署配方](#deployment-recipes)。
- `include_platform_entries`：可选。设为 `true` 时，文档中的条目会添加到平台的模型目录中，而不是替换它，参见[自定义模型目录](#customize-model-catalog)。

每个草稿模型包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| name | string | 草稿模型名称。 |
| algorithm | string | 模型使用的推测解码算法。目前仅支持 eagle3。 |
| source | string | 模型来源（例如 huggingface、model_scope）。 |
| huggingface_repo_id | string | 模型的 Hugging Face 仓库 ID（source 为 huggingface 时使用）。 |
| model_scope_model_id | string | 模型的 ModelScope 仓库 ID（source 为 model_scope 时使用）。 |

每个模型集合包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| name | string | 模型名称。 |
| description | string | 模型的简要描述。 |
| home | string | 模型主页 URL。 |
| icon | string | 模型图标 URL。 |
| categories | list of str | 模型所属类别列表。 |
| capabilities | list of str | 模型能力列表。 |
| size | int | 模型大小，以十亿参数为单位。 |
| licenses | list of str | 模型许可证列表。 |
| release_date | string | 模型发布日期，格式为 YYYY-MM-DD。 |
| experimental | boolean | 可选。设为 `true` 时，模型目录条目会显示“实验性”标签。设为 `false`、`null` 或省略此字段时，标签不显示。此字段仅用于展示。 |
| specs | list of spec | 模型部署规格列表。 |

每个部署规格包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| mode | string | GPUStack 为不同使用场景提供常规和优化模式，包括吞吐量、延迟和标准场景。用户也可以按需定义自定义模式。 |
| quantization | string | 量化类型（例如 FP16、FP8、INT8）。 |
| gpu_filters | dict | 用于指定兼容 GPU 的 GPU 筛选条件。 |

部署规格的其他字段与模型 API 字段类似。更多详情参见 [API 参考](../api-reference.md)。

每个配方包含以下字段。标为 *Generated* 的字段由配方同步生成，手写配方时可以省略。

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| name | string | 模型的仓库，例如 `Qwen/Qwen3-8B`。在所有配方中唯一。 |
| title | string | 显示的名称。 |
| description | string | 可选。简短的描述。 |
| categories | list of str | 可选。与模型集合相同，例如 `llm`。 |
| models | list of model | 配方中各配置部署的模型版本。部署时指定的模型会与它们匹配。 |
| variants | list of variant | 可部署的配置。 |
| features | list of feature | 可选。各配置中可以在部署时开启或关闭的部分。 |
| strategies | map of str to str | 可选。各配置使用的每个策略 ID 及其作用。 |
| notes | list of note | 可选。与配方一起显示的说明：`title`、`body`，以及适用的 `hardware` ID 和 `backend`。 |
| upstream | list of source | 可选。配方的来源页面（`source`、`url`），作为署名显示。 |
| icon, home, licenses, size, activated_size, size_unit, capabilities |  | 可选。没有模型集合覆盖的模型在目录卡片上显示的内容，与模型集合相同。 |
| modelscope_ids | map of str to str | *Generated.* 配方部署或下载的每个 Hugging Face 仓库对应的 ModelScope ID：只能访问 ModelScope 的集群改用它们部署。 |
| first_synced_at, model_created_at | date | *Generated.* 同步首次导入该配方的时间，以及其仓库的创建时间。 |

配方中的每个模型包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| repo_id | string | 模型版本的仓库；只有本地副本的模型版本则为其目录。 |
| local_path | string | 可选，用于自定义配方。模型在 Server 或 Worker 上的副本所在目录：从这里读取其 `config.json`，不访问模型仓库，供离线集群使用。 |
| fingerprint | string | *Generated.* 由其 `config.json` 中的架构和尺寸字段计算的哈希，用于把本地副本、微调模型或其他发布者的量化版本识别为该模型。 |
| quantization_key | string | *Generated.* 权重的存储方式，从其 `config.json` 读取；ModelSlim 为昇腾量化的模型版本在 `config.json` 中不写量化信息，从其 `quant_model_description.json` 读取，例如 `modelslim:w8a8_dynamic`。 |

配方中的每个配置包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| name | string | 在配方内唯一。 |
| backend | string | 推理后端，例如 `vLLM`、`SGLang`；也可以是自定义后端的名称，例如 `llamacpp-custom`，部署时镜像和启动命令取自该后端的定义。 |
| backend_version | string | 可选。版本约束，例如 `>=0.30.0`。使用集群上满足约束的最高版本；省略时可使用任何版本。不符合 PEP 440 写法的版本（自定义后端常见，如 `b5000`）只能精确指定（`==b5000`）或省略。 |
| repo_id | string | 它部署的模型版本。 |
| source | string | 可选。`repo_id` 所在的模型仓库：`huggingface`（默认）或 `model_scope`；在自定义配方中也可以是 `local_path`，表示以 Server 或 Worker 上的目录标识的模型版本，此时 `repo_id` 即该目录。 |
| quantization | string | 可选。显示的精度，例如 `fp8`。 |
| label, description | string | 可选。模型版本的名称（当它不只是精度时），以及对它的描述。 |
| vram_gb | int | 可选。所需的 GPU 显存。需要的显存超过最大的若干 worker（数量与配置跨越的 worker 数相同）合计显存的配置会显示为不可部署。 |
| mode | string | 可选。优化目标：`latency`、`throughput`、`balanced` 或 `production`。 |
| strategy, strategy_label | string | 可选。模型的部署布局，例如 `single_node_tp`，以及显示的名称。 |
| strategy_short | string | 可选。配置名称中显示的策略简称，例如 `DEP`。未填写时，vLLM Recipes 的策略使用各自的简称（`TP`、`TEP`、`DEP`、`DPA+TP`、`TP+DP`、`TP+PP`、`PD`），其他策略不显示。 |
| hardware | hardware | 可选。配置所针对的显卡以及一个副本占用的数量。省略时适用于任何硬件。 |
| backend_parameters | list of str | 后端参数，格式为 `--flag=value`。 |
| env | map of str to str | 可选。环境变量。 |
| disaggregation | disaggregation | 可选。指定 `mode`、`roles` 和 `topology`。拓扑默认为 `pd`，使用独立多模态编码器时选 `epd`。可通过 `GET /v2/pd-recipes` 查看支持的组合。 |
| features | list of str | 可选。该配置可以开启的配方功能（同一后端的）名称。 |
| default_features | list of str | 可选。默认开启的功能。 |
| default_modes | map of str to str | 可选。对于有模式的功能，该配置默认使用的模式，优先于功能自身的 `default_mode`。 |
| verification | string | *Generated.* 谁按原样运行过它：`upstream-verified`、`upstream-supported` 或 `upstream-provided`。你自己目录中的配方无论写的是什么都显示为 `custom-provided`，与该目录中模型集合的规格一致。 |
| origin | origin | 来源：`source`（作为署名显示），以及可选的 `url`、`ref`，和上游对 `hardware`、`strategy`、`variant` 的命名。 |
| title | string | *自动生成。* 配置显示的名称：模型版本、硬件、后端、优化取向和 `strategy_short`，例如 `DeepSeek-R1 · H200×8 · vLLM · Throughput-oriented · DEP`。两个配置名称相同时，如果模型版本来自不同发布者，会在模型版本后用括号写上发布者，例如 `Kimi-K2.6-NVFP4 (RedHatAI)`；否则在末尾加上上游对该配置的命名。没有指定硬件的以 `Any hardware` 表示；自定义后端保留 `-custom` 后缀，以便与同名的内置后端区分。在 UI 中创建的自定义配置以其 `name` 代替取向和策略作为最后一段，例如 `Any model · Any hardware · vLLM · any-qwen`。 |

配置的硬件包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| id, label | string | 显卡的 ID 和显示的名称。 |
| vendor | string | worker 上报的 GPU 厂商：`nvidia`、`amd`、`ascend`、`hygon`、`mthreads`、`iluvatar`、`cambricon`、`metax` 或 `thead`。 |
| vendor_variant | string | 可选。昇腾的 CANN 变体：`910b`、`a3` 或 `950`。 |
| gpu_names | list of str | 可选。与设备名称匹配的通配符模式，不区分大小写，两边开头的厂商名（`NVIDIA`、`GeForce`、`AMD`、`Instinct`、`Ascend`）都会先去掉。`H200*` 也匹配 `H200 NVL` 和 `H200-SXM`；为了不让较短的型号匹配到更长的型号，可以把型号和它的版本一起列出，如 `H20`、`H20 *`、`H20-*`，这样不会匹配 `H200`。省略时匹配该厂商的任何显卡。 |
| gpu_count | int | 一个副本在它跨越的每个 worker 上占用的显卡数量。 |
| worker_count | int | 可选。一个副本跨越的 worker 数量；大于 1 时以 `distributed_inference_across_workers` 部署。默认为 `1`。 |
| memory_gb | int | 可选。单卡显存，仅用于显示。 |

配置的 disaggregation 中每个角色包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| name | string | 必须各有一个 `prefill` 和 `decode`。仅 E/P/D 需要且必须有一个 `encoder`。省略 `router` 时由平台提供。昇腾 P/D 的 MindIE-Motor 启用 KV 事件路由后，可通过 `kv-conductor` 调整对应服务。 |
| replicas | int | 每个引擎角色的副本数，默认为 `1`。Router 和 KV Conductor 各运行一个副本，不占用加速卡。 |
| gpu_count | int | 该角色的成员在它跨越的每个 worker 上占用的显卡数量。 |
| worker_count | int | 可选。该成员跨越的 worker 数量。默认为 `1`。 |
| backend_parameters, env | list / map | 引擎角色在共享设置上追加参数并覆盖环境变量。推测解码仅适用于 Prefill 和 Decode。CPU 服务使用各自的设置。 |
| backend, backend_version | string | 选择托管的 Router 或指定角色版本。引擎角色使用配置指定的推理后端。 |
| resources | map | CPU 服务需要的 CPU 核数和内存字节数。 |
| extended_kv_cache | map | 设置支持的引擎角色的本地缓存。共享缓存服务 ID、Worker 与 GPU 绑定、挂载和自定义命令在目标部署中配置。 |
| default_suppressions | map | 列出要省略的默认参数名和环境变量名。 |

所选 Router 和拓扑支持时，可用 `features: [kv_event_routing]` 开启 KV 事件路由。还可设置 `vendor`、`readiness`（`any_per_role` 或 `all`）和 `kv_load_failure_policy`（`fail`，支持时可选 `recompute`）。GPUStack 在目标集群解析版本并校验部署。以下示例适用于支持图像输入的模型。

```yaml
disaggregation:
  mode: vllm-nixl
  topology: epd
  roles:
    - name: encoder
      replicas: 2
      backend_parameters: ["--tensor-parallel-size=1"]
    - name: prefill
      gpu_count: 4
      backend_parameters: ["--tensor-parallel-size=4"]
    - name: decode
      gpu_count: 4
      backend_parameters: ["--tensor-parallel-size=4"]
    - name: router
      backend: vLLM Router
      resources: {cpu: 2, memory: 2147483648}
```

配方中的每个功能包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| name | string | 在同一后端内唯一；即配置的 `features` 中使用的名称。 |
| backend | string | 适用的后端。 |
| description | string | 可选。功能的作用。 |
| default | bool | 可选。配置没有指定自己的默认值时是否默认开启。默认为 `true`。 |
| args, env | list / map | 可选。功能开启时添加的参数和环境变量。 |
| modes | list of mode | 可选。功能开启时可选的其他方式，每个都有 `name`、`label`、`description` 以及自己的 `args` 和 `env`；功能开启时选择其中一个。 |
| default_mode | string | 可选。配置没有指定模式时使用的模式。 |
