# Model Catalog

The Model Catalog is an index of GPUStack-tuned models.

## Browse Models

You can browse the Model Catalog by navigating to the `Catalog` page. You can filter models by name and category. The following screenshot shows the Model Catalog page:

![Model Catalog](../assets/model-catalog.png)

## Deploy a Model from the Catalog

You can deploy a model from the Model Catalog by clicking the model card. A model deployment configuration page will appear. You can review and customize the deployment configuration and click the `Save` button to deploy the model.

## Customize Model Catalog

You can customize the Model Catalog by providing a YAML file via GPUStack server configuration using the `--model-catalog-file` flag. It accepts either a local file path or a URL. You can refer to the built-in model catalog file [here](https://github.com/gpustack/gpustack/blob/main/gpustack/assets/model-catalog.yaml) for the schema.

To customize the catalog without restarting the server, configure a catalog source instead — your document replaces the packaged catalog, and the drawer hands you that catalog to start from. See [OTA Content Updates](ota-content-updates.md).

To add to the platform's catalog rather than replace it, set `include_platform_entries: true` in your document. Its model sets, draft models and recipes then join the official catalog by name — or the packaged one, while no official catalog has been fetched — and the official entries keep updating. Where both name the same model set, their specs combine; where both name the same draft model or recipe, yours is used.

The following is an example of a custom model catalog YAML file:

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

### Using Model Catalog in Air-Gapped Environments

The built-in model catalog sources models from either Hugging Face or ModelScope. If you are using GPUStack in an air-gapped environment without internet access, you can customize the model catalog to use a local-path model source. Here is an example:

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

### Deployment Recipes

Deployment recipes are the configurations the deployment form offers for a model, beside the catalog's own specs: the backend, version, parameters and hardware each was written for, imported from vLLM Recipes and the SGLang Cookbook. They come with the catalog: the packaged and official catalogs each bring the recipe document published beside them ([`model-recipes.yaml`](https://github.com/gpustack/gpustack/blob/main/gpustack/assets/model-recipes.yaml)), and the official recipes update apart from the official catalog.

A catalog of your own can list recipes under `recipes`, each following the schema of that document:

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

Which recipes serve follows the same order as the catalog — your own catalog, else the official one, else the packaged one — but only among catalogs that carry recipes. A catalog of your own that lists none changes the models listed and leaves the official or packaged recipes serving. One that lists recipes replaces those, unless it sets `include_platform_entries: true`: its recipes then join the official or packaged ones.

The fields a recipe takes are listed in [Model Catalog Schema](#model-catalog-schema).

### Model Catalog Schema

The Model Catalog YAML file contains the following sections:

- `draft_models`: A list of draft models for speculative decoding.
- `model_sets`: A list of model sets that are tested and optimized.
- `recipes`: Optional. Deployment recipes of your own; see [Deployment Recipes](#deployment-recipes).
- `include_platform_entries`: Optional. Set to `true` to add the document's entries to the platform's catalog instead of replacing it; see [Customize Model Catalog](#customize-model-catalog).

Each draft model has the following fields:

| Field               | Type          | Description                                                                                     |
|---------------------|---------------|-------------------------------------------------------------------------------------------------|
| name                | string        | The name of the draft model.                                                                    |
| algorithm           | string        | The speculative decoding algorithm of the model. Currently, only eagle3 is supported.                                                    |
| source              | string        | The source of the model (e.g., huggingface, model_scope).                                               |
| huggingface_repo_id | string        | The Hugging Face repository ID of the model (if source is huggingface).                            |
| model_scope_model_id  | string        | The ModelScope repository ID of the model (if source is model_scope).                              | 

Each model set has the following fields:

| Field        | Type         | Description                                                                                                                                                             |
| ------------ | ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| name         | string       | The name of the model.                                                                                                                                                  |
| description  | string       | A brief description of the model.                                                                                                                                       |
| home         | string       | The homepage URL of the model.                                                                                                                                          |
| icon         | string       | The icon URL of the model.                                                                                                                                              |
| categories   | list of str  | A list of categories that the model belongs to.                                                                                                                         |
| capabilities | list of str  | A list of capabilities of the model.                                                                                                                                    |
| size         | int          | The size of the model in billions of parameters.                                                                                                                        |
| licenses     | list of str  | A list of licenses of the model.                                                                                                                                        |
| release_date | string       | The release date of the model in YYYY-MM-DD format.                                                                                                                     |
| experimental | boolean      | Optional. Set to `true` to display an Experimental badge on the catalog item. Use `false`, `null`, or omit the field to hide the badge. This field is for display only. |
| specs        | list of spec | A list of deployment specifications for the model.                                                                                                                      |


Each deployment spec has the following fields:

| Field               | Type          | Description                                                                                     |
|---------------------|---------------|-------------------------------------------------------------------------------------------------|
| mode                | string        | GPUStack provides both conventional and optimized modes for different use cases, including throughput, latency, and standard scenarios. Users can also define custom modes as needed. |
| quantization        | string        | The quantization type (e.g., FP16, FP8, INT8).                                               |
| gpu_filters         | dict          | GPU filters to specify compatible GPUs.                                                  |

Other fields in a deployment spec are similar to the models API fields. For more details, see the [API Reference](../api-reference.md) documentation.

Each recipe has the following fields. Fields marked *Generated* are filled in by the recipe sync and can be left out of a recipe written by hand.

| Field          | Type               | Description |
|----------------|--------------------|-------------|
| name           | string             | The model's repository, e.g. `Qwen/Qwen3-8B`. Unique among the recipes. |
| title          | string             | The name shown. |
| description    | string             | Optional. A short description. |
| categories     | list of str        | Optional. As in a model set, e.g. `llm`. |
| models         | list of model      | The checkpoints the variants deploy. A model a deployment names is matched against them. |
| variants       | list of variant    | The deployable configurations. |
| features       | list of feature    | Optional. Parts of the variants that can be turned on or off at deploy time. |
| strategies     | map of str to str  | Optional. Each strategy id the variants use, and what it does. |
| notes          | list of note       | Optional. Notes shown with the recipe: `title`, `body`, and the `hardware` ids and `backend` they apply to. |
| upstream       | list of source     | Optional. The pages the recipe was taken from (`source`, `url`), shown as attribution. |
| icon, home, licenses, size, activated_size, size_unit, capabilities | | Optional. What the catalog card shows for a model no model set covers, as in a model set. |
| modelscope_ids | map of str to str  | *Generated.* Each Hugging Face repository the recipe deploys or downloads, to its ModelScope id: what a cluster reaching only ModelScope deploys instead. |
| first_synced_at, model_created_at | date | *Generated.* When the sync first imported the recipe, and when its repository was created. |

Each model of a recipe has the following fields:

| Field            | Type   | Description |
|------------------|--------|-------------|
| repo_id          | string | The checkpoint's repository. |
| fingerprint      | string | *Generated.* A hash of the architecture and size fields of its `config.json`, which identifies a local copy, a fine-tune or another publisher's quantization as this model. |
| quantization_key | string | *Generated.* How its weights are stored, read from its `config.json`. |

Each variant of a recipe has the following fields:

| Field              | Type              | Description |
|--------------------|-------------------|-------------|
| name               | string            | Unique within the recipe. |
| backend            | string            | The inference backend, e.g. `vLLM`, `SGLang`. |
| backend_version    | string            | Optional. A version specifier such as `>=0.30.0`. The highest version available on the cluster that satisfies it is used; left out, any version is. |
| repo_id            | string            | The checkpoint it deploys. |
| source             | string            | Optional. The hub `repo_id` is on: `huggingface` (default) or `model_scope`. |
| quantization       | string            | Optional. The precision shown, e.g. `fp8`. |
| label, description | string            | Optional. The checkpoint's name where it is more than its precision, and a description of it. |
| vram_gb            | int               | Optional. The GPU memory it needs. A variant needing more than the largest workers have, as many as it spans, is offered as not deployable. |
| mode               | string            | Optional. What it is tuned for: `latency`, `throughput` or `balanced`. |
| strategy, strategy_label | string      | Optional. How it lays the model out, e.g. `single_node_tp`, and the name shown. |
| hardware           | hardware          | Optional. The card it was written for and how many one replica takes. Left out, it is offered for any hardware. |
| backend_parameters | list of str       | The backend's parameters, as `--flag=value`. |
| env                | map of str to str | Optional. Environment variables. |
| disaggregation     | disaggregation    | Optional. Serves prefill and decode from separate members: the GPUStack PD `mode` it deploys with, such as `vllm-nixl`, and its `roles`. The parameters and env above run in both roles, and its `hardware` covers both. |
| features           | list of str       | Optional. The names of the recipe's features (of this backend) it can turn on. |
| default_features   | list of str       | Optional. Those on by default. |
| default_modes      | map of str to str | Optional. For a feature with modes, the mode it starts in for this variant, ahead of the feature's `default_mode`. |
| verification       | string            | *Generated.* Who has run it as written: `upstream-verified`, `upstream-supported` or `upstream-provided`. A recipe in a catalog of your own is shown as `custom-provided` whatever it says, as a model set's specs there are. |
| origin             | origin            | Where it was taken from: `source` (shown as attribution), and optionally `url`, `ref`, and the upstream's `hardware`, `strategy` and `variant` names. |

The hardware of a variant has the following fields:

| Field          | Type        | Description |
|----------------|-------------|-------------|
| id, label      | string      | An id for the card, and the name shown. |
| vendor         | string      | The GPU vendor as workers report it: `nvidia`, `amd`, `ascend` or `thead`. |
| vendor_variant | string      | Optional. For Ascend, the CANN variant: `910b`, `a3` or `950`. |
| gpu_names      | list of str | Optional. Patterns matched against the device name, such as `H200*`; left out, any card of the vendor matches. |
| gpu_count      | int         | How many cards one replica takes on each worker it spans. |
| worker_count   | int         | Optional. How many workers one replica spans; more than one deploys it with `distributed_inference_across_workers`. Defaults to `1`. |
| memory_gb      | int         | Optional. One card's memory, for display. |

Each role of a variant's disaggregation has the following fields:

| Field | Type | Description |
| --- | --- | --- |
| name | string | `prefill` or `decode`. GPUStack adds the router of the PD mode itself. |
| gpu_count | int | How many cards the role's member takes on each worker it spans. |
| worker_count | int | Optional. How many workers the member spans. Defaults to `1`. |
| backend_parameters, env | list / map | Optional. What the role runs beside the variant's own parameters and env. |

Each feature of a recipe has the following fields:

| Field        | Type              | Description |
|--------------|-------------------|-------------|
| name         | string            | Unique per backend; what a variant's `features` names. |
| backend      | string            | The backend it applies to. |
| description  | string            | Optional. What it does. |
| default      | bool              | Optional. Whether it starts on where a variant names no defaults of its own. Defaults to `true`. |
| args, env    | list / map        | Optional. The parameters and environment variables added while it is on. |
| modes        | list of mode      | Optional. Further ways it can be on, each with a `name`, `label`, `description` and its own `args` and `env`; one is picked while the feature is on. |
| default_mode | string            | Optional. The mode it starts in where a variant names none. |
