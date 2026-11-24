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

生效的配方与模型目录遵循相同的顺序：你自己的目录，其次是官方目录，最后是内置目录，但只在带有配方的目录之间比较。你自己的目录如果没有列出配方，只会改变列出的模型，官方或内置配方照常生效。列出了配方的目录会替换这些配方，除非它设置了 `include_platform_entries: true`：这时它的配方会并入官方或内置配方。

配方可用的字段见[模型目录结构](#model-catalog-schema)。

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
| repo_id | string | 模型版本的仓库。 |
| fingerprint | string | *Generated.* 由其 `config.json` 中的架构和尺寸字段计算的哈希，用于把本地副本、微调模型或其他发布者的量化版本识别为该模型。 |
| quantization_key | string | *Generated.* 权重的存储方式，从其 `config.json` 读取。 |

配方中的每个配置包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| name | string | 在配方内唯一。 |
| backend | string | 推理后端，例如 `vLLM`、`SGLang`。 |
| backend_version | string | 可选。版本约束，例如 `>=0.30.0`。使用集群上满足约束的最高版本；省略时可使用任何版本。 |
| repo_id | string | 它部署的模型版本。 |
| source | string | 可选。`repo_id` 所在的模型仓库：`huggingface`（默认）或 `model_scope`。 |
| quantization | string | 可选。显示的精度，例如 `fp8`。 |
| label, description | string | 可选。模型版本的名称（当它不只是精度时），以及对它的描述。 |
| vram_gb | int | 可选。所需的 GPU 显存。需要的显存超过最大的若干 worker（数量与配置跨越的 worker 数相同）合计显存的配置会显示为不可部署。 |
| mode | string | 可选。优化目标：`latency`、`throughput` 或 `balanced`。 |
| strategy, strategy_label | string | 可选。模型的部署布局，例如 `single_node_tp`，以及显示的名称。 |
| hardware | hardware | 可选。配置所针对的显卡以及一个副本占用的数量。省略时适用于任何硬件。 |
| backend_parameters | list of str | 后端参数，格式为 `--flag=value`。 |
| env | map of str to str | 可选。环境变量。 |
| disaggregation | disaggregation | 可选。由不同的成员分别承担 prefill 和 decode：部署时使用的 GPUStack PD `mode`（如 `vllm-nixl`）及其 `roles`。上面的参数和环境变量在两个角色中都会使用，`hardware` 描述两个角色合起来的硬件。 |
| features | list of str | 可选。该配置可以开启的配方功能（同一后端的）名称。 |
| default_features | list of str | 可选。默认开启的功能。 |
| default_modes | map of str to str | 可选。对于有模式的功能，该配置默认使用的模式，优先于功能自身的 `default_mode`。 |
| verification | string | *Generated.* 谁按原样运行过它：`upstream-verified`、`upstream-supported` 或 `upstream-provided`。你自己目录中的配方无论写的是什么都显示为 `custom-provided`，与该目录中模型集合的规格一致。 |
| origin | origin | 来源：`source`（作为署名显示），以及可选的 `url`、`ref`，和上游对 `hardware`、`strategy`、`variant` 的命名。 |

配置的硬件包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| id, label | string | 显卡的 ID 和显示的名称。 |
| vendor | string | worker 上报的 GPU 厂商：`nvidia`、`amd`、`ascend` 或 `thead`。 |
| vendor_variant | string | 可选。昇腾的 CANN 变体：`910b`、`a3` 或 `950`。 |
| gpu_names | list of str | 可选。与设备名称匹配的模式，例如 `H200*`；省略时匹配该厂商的任何显卡。 |
| gpu_count | int | 一个副本在它跨越的每个 worker 上占用的显卡数量。 |
| worker_count | int | 可选。一个副本跨越的 worker 数量；大于 1 时以 `distributed_inference_across_workers` 部署。默认为 `1`。 |
| memory_gb | int | 可选。单卡显存，仅用于显示。 |

配置的 disaggregation 中每个角色包含以下字段：

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| name | string | `prefill` 或 `decode`。PD 模式的 router 由 GPUStack 自动添加。 |
| gpu_count | int | 该角色的成员在它跨越的每个 worker 上占用的显卡数量。 |
| worker_count | int | 可选。该成员跨越的 worker 数量。默认为 `1`。 |
| backend_parameters, env | list / map | 可选。该角色在配置自身的参数和环境变量之外额外使用的内容。 |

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
