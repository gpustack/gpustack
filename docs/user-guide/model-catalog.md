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

Image, video and text-to-speech models come from the vLLM-Omni recipes on the same site. Each task a recipe renders, such as text to video, is a configuration of its own on each hardware the recipe declares, and the task's name ends the configuration's title. Tasks that one command serves alike are a single configuration. A recipe that declares no hardware is offered for any hardware and fits a cluster whose largest worker has the GPU memory upstream states. These configurations need a vLLM version that ships vLLM-Omni. A configuration is left out when it needs an image built for that model alone, or when it names more GPUs in `--num-gpus` than its parallelism flags multiply to: GPUStack schedules the GPUs the parallelism flags multiply to.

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

Which recipes serve follows the same order as the catalog — your own catalog, else the official one, else the packaged one — but only among catalogs that carry recipes. Omitting `recipes` keeps the official or packaged recipes. An explicit `recipes: []` disables them unless `include_platform_entries` is enabled. One that lists recipes replaces those, unless it sets `include_platform_entries: true`: its recipes then join the official or packaged ones.

The fields a recipe takes are listed in [Model Catalog Schema](#model-catalog-schema).

In the deployment form and the catalog's deploy drawer, the **Recipe** field lists a model's configurations by name: the checkpoint, the hardware it was written for, the backend, what it is tuned for and, for vLLM, how it lays the model out, e.g. `DeepSeek-R1 · H200×8 · vLLM · Throughput-oriented · DEP` or `DeepSeek-R1 · H200×8×2 nodes · vLLM · Production-oriented · PD`. Those that fit the cluster come first and those for other hardware on request, the model's own ahead of configurations for any model in each. New deployments can apply a default automatically when one recipe matches. Copies and edited forms retain their values. Choose a recipe manually when multiple models match. The list ranks configurations by how well they fit the cluster, then your own ahead of the platform's, then those served from a single worker ahead of those spanning several workers or splitting prefill and decode, and, deploying from a catalog card, the card's own checkpoint ahead of the recipe's others. **Recipe Builder**, the button beside the field, picks a configuration one option at a time (backend, hardware, checkpoint, strategy), turns its features on or off, tunes it, and previews its parameters. A configuration changed there is marked *adjusted* in the field. A configuration's speculative decoding is applied to the form's **Speculative Decoding** settings rather than its parameters, so GPUStack downloads its draft model with the model, from ModelScope when deploying from there, and it can be changed like any other setting. Options the settings have no field for, such as vLLM's `draft_sample_method`, stay among the parameters as `--speculative-config.<key>=<value>`, which GPUStack merges into the one configuration vLLM receives; where both set a key, the parameters apply, as they do over any setting GPUStack makes itself. Deploying from a local path, a draft model named by its repository comes from the hub the catalog deploys from: ModelScope where the server cannot reach Hugging Face, Hugging Face otherwise.

Admins and organization owners can also manage recipes on the **Model Catalog** page without writing a document: switch it to **Recipes** to list every configuration, one per row with its model as a column, deploy one directly, add a configuration of your own for a model or for any model, clone any configuration to start from, and edit or delete your own. A configuration's **Display Name** starts with its model, hardware and backend, filled in from what you choose below it, and ends in a name you give it, e.g. `Qwen3-8B · H200×1 · vLLM · long-context`; the recipe list and the deployment form's **Recipe** field show it by it. Cloning a configuration suggests its name followed by `-copy`. A configuration for any model names no checkpoint: its name starts with **Any model**, it is listed in the **Recipe** field after the model's own, and as **Any model** in **Recipe Builder**'s model list, beside the model's recipe, it sets the backend, version, parameters and environment variables, and the model stays the one the deployment names. A deployment's action menu offers **Save as Recipe**, which fills in its backend, version, parameters and the GPUs it runs on. Where the model has no repository to name, or the cluster cannot reach its hub, as offline, choose **Local Path** as its source and give the directory on the server or a worker that holds it: the model is identified from the `config.json` there, so deployments of it from a local path are offered the configuration. Saving a deployment from a local path fills it in this way. Configurations added this way sit above every catalog's and are shown as custom-provided. Those an organization owner adds belong to the organization: only its members see them, in the **Recipes** list, the deployment form and the catalog's cards, where they join the platform's recipes; another organization's are never shown. Those an admin adds without acting in an organization are the platform's, which every organization sees. Admins manage platform configurations in **All**. Switch to an organization to manage its configurations. Review parameters and environment variables for credentials before saving. Environment variables stay out of the draft unless you choose **Include deployment environment variables**. GPUStack filters common credential names such as `HF_TOKEN` even when you include variables. **Model Name** says which model a new one belongs to: enter an existing model's name to add it to that model's recipe, or a new name for a new model. A model whose configurations are all your own is listed under **Recipes** only, not as a **Model Catalog** card, as nothing gives it an icon or a release date; adding the model through a catalog source gives it a card, which its configurations join. The model whose recipe already lists the checkpoint is filled in, e.g. Qwen3-8B for `Qwen/Qwen3-8B-FP8`, else the checkpoint's own name; models built alike, such as the one a fine-tune was trained from, are only suggested, since `config.json` cannot tell a model from its reranker. Deploying a checkpoint a recipe lists offers the configurations written for it first, then the recipe's others for checkpoints stored the same way, such as unquantized.

The **Recipes** list sorts by any of its columns and filters by source, backend and **GPU vendor**. To copy configurations to another installation, or keep them under version control, select them and choose **Export YAML**, or choose it from one configuration's actions: the file is a recipe document in the format above, with the checkpoints, features and strategies the configurations use. Admins and organization owners choose **Import YAML** to add a document's configurations as their own, an organization owner's to the organization: each is added to the custom recipe its `name` gives, one with the name of a configuration already there replaces it, and the whole document is checked before anything is written. A built-in or upstream configuration keeps its name when exported, so imported unchanged it takes the original's place in its recipe; rename it in the file to add it beside the original. The API offers the same as `POST /v2/recipes/export` and `POST /v2/custom-recipes/import`.

For API clients, `GET /v2/model-sets` returns catalog entries with numeric IDs. Add `include_recipes=true` to include recipe-only cards. Use the same `cluster_id` for identification, details, evaluation and rendering. Send the detail’s `revision` when rendering to detect changes. Use `POST /v2/custom-recipes/variants` to append a single configuration. Updating or deleting a custom document requires its integer `revision` query parameter. A stale write or a duplicate append returns HTTP 409. Refresh the document before retrying.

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
| repo_id          | string | The checkpoint's repository, or for one known by its local copy alone, its directory. |
| local_path       | string | Optional, on a custom recipe. A directory on the server or a worker holding a copy of the checkpoint: its `config.json` is read from there instead of from the hub, as a cluster without internet access needs. |
| fingerprint      | string | *Generated.* A hash of the architecture and size fields of its `config.json`, which identifies a local copy, a fine-tune or another publisher's quantization as this model. |
| quantization_key | string | *Generated.* How its weights are stored, read from its `config.json`, or, for a checkpoint ModelSlim quantized for Ascend, whose `config.json` names no quantization, from its `quant_model_description.json`, e.g. `modelslim:w8a8_dynamic`. |

Each variant of a recipe has the following fields:

| Field              | Type              | Description |
|--------------------|-------------------|-------------|
| name               | string            | Unique within the recipe. |
| backend            | string            | The inference backend, e.g. `vLLM`, `SGLang`, or a custom one by its name, e.g. `llamacpp-custom`, whose image and command a deployment takes from the backend. |
| backend_version    | string            | Optional. A version specifier such as `>=0.30.0`. The highest version available on the cluster that satisfies it is used; left out, any version is. A version not written as PEP 440 has it, as a custom backend's may be (`b5000`), can only be named exactly, `==b5000`, or left out. |
| repo_id            | string            | The checkpoint it deploys. |
| source             | string            | Optional. The hub `repo_id` is on: `huggingface` (default) or `model_scope`; or `local_path`, on a custom recipe, for a checkpoint known by its directory on the server or a worker, which `repo_id` then is. |
| quantization       | string            | Optional. The precision shown, e.g. `fp8`. |
| label, description | string            | Optional. The checkpoint's name where it is more than its precision, and a description of it. |
| vram_gb            | int               | Optional. The GPU memory it needs. A variant needing more than the largest workers have, as many as it spans, is offered as not deployable. |
| mode               | string            | Optional. What it is tuned for: `latency`, `throughput`, `balanced` or `production`. |
| strategy, strategy_label | string      | Optional. How it lays the model out, e.g. `single_node_tp`, and the name shown. |
| strategy_short     | string            | Optional. The strategy as the variant's name shows it, e.g. `DEP`. Left out, vLLM Recipes' strategies get theirs (`TP`, `TEP`, `DEP`, `DPA+TP`, `TP+DP`, `TP+PP`, `PD`) and others go without. |
| hardware           | hardware          | Optional. The card it was written for and how many one replica takes. Left out, it is offered for any hardware. |
| backend_parameters | list of str       | The backend's parameters, as `--flag=value`. |
| env                | map of str to str | Optional. Environment variables. |
| disaggregation | disaggregation | Optional. Set `mode`, `roles` and `topology` (`pd` by default, or `epd` for a separate multimodal encoder). Choose a supported combination from `GET /v2/pd-recipes`. |
| features           | list of str       | Optional. The names of the recipe's features (of this backend) it can turn on. |
| default_features   | list of str       | Optional. Those on by default. |
| default_modes      | map of str to str | Optional. For a feature with modes, the mode it starts in for this variant, ahead of the feature's `default_mode`. |
| verification       | string            | *Generated.* Who has run it as written: `upstream-verified`, `upstream-supported` or `upstream-provided`. A recipe in a catalog of your own is shown as `custom-provided` whatever it says, as a model set's specs there are. |
| origin             | origin            | Where it was taken from: `source` (shown as attribution), and optionally `url`, `ref`, and the upstream's `hardware`, `strategy` and `variant` names. |
| title              | string            | *Generated.* The name it is shown by: its checkpoint, hardware, backend, mode and `strategy_short`, e.g. `DeepSeek-R1 · H200×8 · vLLM · Throughput-oriented · DEP`. Where two variants would read alike, the checkpoint's publisher follows its name, e.g. `Kimi-K2.6-NVFP4 (RedHatAI)`, if they come from different publishers; else the upstream's name for the variant is added at the end. `Any hardware` stands for hardware a variant does not name, and a custom backend keeps its `-custom` suffix, which tells it from a built-in backend it may be named after. A configuration of your own made in the UI ends in its `name` in place of mode and strategy, e.g. `Any model · Any hardware · vLLM · any-qwen`. |

The hardware of a variant has the following fields:

| Field          | Type        | Description |
|----------------|-------------|-------------|
| id, label      | string      | An id for the card, and the name shown. |
| vendor         | string      | The GPU vendor as workers report it: `nvidia`, `amd`, `ascend`, `hygon`, `mthreads`, `iluvatar`, `cambricon`, `metax` or `thead`. |
| vendor_variant | string      | Optional. For Ascend, the CANN variant: `910b`, `a3` or `950`. |
| gpu_names      | list of str | Optional. Glob patterns matched against the device name, case ignored and with a leading vendor (`NVIDIA`, `GeForce`, `AMD`, `Instinct`, `Ascend`) dropped from both. `H200*` also takes `H200 NVL` and `H200-SXM`; to keep a shorter model from taking longer ones, list it with its editions, as `H20`, `H20 *` and `H20-*` do, which `H200` does not match. Left out, any card of the vendor matches. |
| gpu_count      | int         | How many cards one replica takes on each worker it spans. |
| worker_count   | int         | Optional. How many workers one replica spans; more than one deploys it with `distributed_inference_across_workers`. Defaults to `1`. |
| memory_gb      | int         | Optional. One card's memory, for display. |

Each role of a variant's disaggregation has the following fields:

| Field | Type | Description |
| --- | --- | --- |
| name | string | Require one `prefill` and one `decode`. Include exactly one `encoder` for E/P/D only. The platform supplies the `router` unless configured here. An optional `kv-conductor` customizes MindIE-Motor KV Event Routing on Ascend P/D. |
| replicas | int | Engine replicas per role, default `1`. Router and KV Conductor each run one replica and consume no accelerators. |
| gpu_count | int | How many cards the role's member takes on each worker it spans. |
| worker_count | int | Optional. How many workers the member spans. Defaults to `1`. |
| backend_parameters, env | list / map | Engine roles add to shared settings. Speculative decoding applies to Prefill and Decode only. CPU services use their own settings. |
| backend, backend_version | string | Select a managed router or pin a role version. Engine roles use the variant's backend. |
| resources | map | CPU cores and memory in bytes for a CPU service. |
| extended_kv_cache | map | Local cache sizing for supported engine roles. Leave shared cache service IDs, worker and GPU bindings, mounts and custom commands to the target deployment. |
| default_suppressions | map | Optional default flag and environment variable names to omit. |

Use `features: [kv_event_routing]` when available for the selected router and topology. Optional settings include `vendor`, `readiness` (`any_per_role` or `all`) and `kv_load_failure_policy` (`fail` or `recompute` where supported). GPUStack resolves versions and checks the deployment on the target cluster. The following example uses an image-capable model.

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
