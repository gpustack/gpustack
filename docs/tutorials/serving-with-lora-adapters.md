# Serving Models with LoRA Adapters

LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning method that adapts a base model to a specific domain by loading small adapter files instead of retraining the full weights.

GPUStack lets you mount multiple LoRA adapters on a deployed base LLM and automatically creates one Model Route per adapter; callers switch adapters per request by setting the OpenAI-compatible `model` field to the corresponding route name, without dedicating a separate GPU to each fine-tune.

This tutorial shows how to attach multiple LoRA adapters to a single base model on the vLLM, SGLang, or Ascend MindIE backend, and how to invoke a specific adapter through the OpenAI-compatible API.

!!! note

    LoRA is currently supported only on the `vLLM`, `SGLang`, and `Ascend MindIE` backends. The `lora_list` configuration is ignored on other backends.

## Prerequisites

Before proceeding, ensure the following:

- GPUStack is installed and running.
- A Linux worker node with a GPU is available. The base model used here is `Qwen3-8B`, so the GPU needs enough memory to serve an 8B model (for example, 24 GB or more). The two adapters share this same instance and add only a small amount of extra memory.
- Access to Hugging Face for downloading the model and adapter files.

This tutorial mounts **two** LoRA adapters on a single base model so you can see how callers switch between fine-tunes per request. It uses the following configuration:

| Item | Value used in this tutorial |
| --- | --- |
| Model source | `Hugging Face` |
| Backend | `vLLM` |
| Base model | `Qwen/Qwen3-8B` |
| LoRA adapter 1 | `AMaslovskyi/qwen-devops-foundation-lora` (named `devops`) |
| LoRA adapter 2 | `XinyuanWang/qwen3-8b-medical-lora` (named `medical`) |

Both adapters declare `Qwen/Qwen3-8B` as their base model. This is a hard requirement: every adapter mounted on one deployment must share the same base model.

!!! tip

    Once you have completed the tutorial with these values, you can swap in `ModelScope` or `Local Path` as the source, `SGLang` or `Ascend MindIE` as the backend, and your own base model and adapters. See [Backend Compatibility & Limits](#backend-compatibility-limits) for the per-backend differences.

## Step 1: Deploy the Base Model with LoRA Adapters

1. Navigate to the `Deployments` page and click `Deploy Model`, then choose `Hugging Face` as the source.
2. In the search box, type `Qwen/Qwen3-8B` and select it from the results.
3. Set the backend to `vLLM`.
4. Expand the `Advanced` section and locate `LoRA Adapters`. Add the **first** adapter:

      - In the adapter dropdown, type `AMaslovskyi/qwen-devops-foundation-lora` and select it.
      - In the `LoRA name` field, enter `devops`.

5. Click to add the **second** adapter:

      - In the adapter dropdown, type `XinyuanWang/qwen3-8b-medical-lora` and select it.
      - In the `LoRA name` field, enter `medical`.

6. Click `Save` to finish the deployment.

![Screenshot: LoRA Adapters section on the Deployment form with both adapters added](../assets/tutorials/serving-with-lora-adapters/1-deployment-lora-form.png)

!!! note

    Enter only the bare adapter name (`devops`, `medical`) without the base model prefix. GPUStack automatically derives the full identifier (`qwen3-8b:devops`, `qwen3-8b:medical`), which is also the Model Route name you use to invoke each adapter (see [Step 2](#step-2-invoke-a-lora-adapter)).

!!! tip

    Each adapter needs a distinct `LoRA name` — to mount more, just repeat the add step. If an adapter you want does not appear in the dropdown, first confirm on Hugging Face or ModelScope that the model actually ships a LoRA adapter, then paste its full repository ID into the search box to select it.

## Step 2: Invoke a LoRA Adapter

After deployment, GPUStack automatically creates a Model Route for each LoRA adapter, named `<base-model-name>:<adapter-name>`. In this tutorial that yields three routes — the base `qwen3-8b`, plus `qwen3-8b:devops` and `qwen3-8b:medical`. Each LoRA route appears alongside the base model's own Model Route on the `Model Routes` page and is tagged with a `LoRA` badge for easy identification. Each LoRA route belongs to the base model's organization; outside the `default` organization it is addressed with the organization prefix, like the organization's other Model Routes (for example, `team-a/qwen3-8b:devops`).

![Screenshot: Model Routes page listing the base route and both LoRA adapter routes](../assets/tutorials/serving-with-lora-adapters/3-model-routes-list.png)

When you pick a model in `Playground`, the dropdown lists the base model and every LoRA adapter; switching the option routes the request to the corresponding adapter. The same applies through the OpenAI-compatible API — set the `model` field to the base model name or any adapter route name. Under the hood, all adapters share the same GPU instance, so switching between them is far cheaper than swapping models.

![Screenshot: Playground model dropdown listing the base model and both LoRA adapters](../assets/tutorials/serving-with-lora-adapters/2-playground-model-list.png)

For example, the same prompt can be routed to either fine-tune just by changing the `model` field. Send the DevOps adapter a Kubernetes question:

```bash
curl http://<your-gpustack-server>/v1/chat/completions \
  -H "Authorization: Bearer <your-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-8b:devops",
    "messages": [{"role": "user", "content": "How do I debug a CrashLoopBackOff pod?"}]
  }'
```

Then route a clinical question to the medical adapter by changing only the `model` value:

```bash
curl http://<your-gpustack-server>/v1/chat/completions \
  -H "Authorization: Bearer <your-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-8b:medical",
    "messages": [{"role": "user", "content": "What are the first-line treatments for type 2 diabetes?"}]
  }'
```

Replace `<your-gpustack-server>` with your server address and `<your-api-key>` with an API key created on the `API Keys` page. Sending `"model": "qwen3-8b"` instead targets the base model with no adapter applied.

!!! note "Upgrading from an earlier version"

    After the upgrade, each existing LoRA route of a deployment outside the `default` organization moves into the deployment's organization and is addressed as `<organization-name>/<base-model-name>:<adapter-name>` (for example, `team-a/qwen3-8b:devops`); the bare `<base-model-name>:<adapter-name>` no longer reaches it. The upgrade leaves a route where it is, still addressed by its bare name, when the route has a target other than its deployment or the deployment's organization already has a model route of that name; in the latter case it logs the warning `LoRA model route <id> ('<route-name>') keeps its current owner`. Before you change any client, check the upgrade log for that warning and confirm that the route is listed on the `Model Routes` page of the deployment's organization. Only for routes that moved, update client configuration to send the organization-prefixed name, and review API keys limited to `Allowed models` whose list contains the bare name: the upgrade does not change API keys, so replace that name with the organization-prefixed name; otherwise those keys lose access to the adapter.

## Step 3: Manage LoRA Adapters

You can adjust the LoRA configuration after the deployment is created:

- **Add an adapter**: Edit the deployed model and save. Instances already in the `Running` state must be restarted before the newly added adapter is mounted and served.
- **Remove an adapter**: Delete the corresponding entry from the deployed model. GPUStack automatically removes the matching Model Route once no `Running` instance is still using the adapter.
- **Name conflicts**: Model Route names are unique within an organization. If two different base models in the same organization add adapters whose names resolve to the same Model Route, submission is rejected with a conflict error. Rename one of the adapters to recover. Other organizations can use the same base model and adapter names.


## Backend Compatibility & Limits

LoRA support varies across inference backends:

| Backend | LoRA startup arguments / configuration | Key limits |
| --- | --- | --- |
| `vLLM` | `--enable-lora`, `--max-loras`, `--lora-modules` | `--max-loras` is set automatically from the `lora_list` length. The adapter count is fixed once the base model starts; changes require an instance restart. |
| `SGLang` | `--enable-lora`, `--lora-paths name=path`, `--max-loras-per-batch` | The number of LoRAs activated simultaneously in one batch is limited by `--max-loras-per-batch`. |
| `Ascend MindIE` | `maxLoras` / `maxLoraRank` / `LoraModules` in the config file | `maxLoraRank` defaults to 64; adapters with a higher rank fail to start. `maxLoras=0` automatically equals the mounted adapter count. |

GPUStack injects these parameters automatically; you usually do not need to repeat them under `Backend Parameters`. Only override defaults (for example, raising `maxLoraRank`) by adding the flag under `Advanced` → `Backend Parameters`.

!!! note

    For vLLM, setting `--lora-modules` under `Backend Parameters` replaces the entire list from `LoRA Adapters`. Include every adapter you want to serve. GPUStack leaves `--max-loras` and `--max-lora-rank` unset unless you specify them. [vLLM 0.35.0](https://docs.vllm.ai/en/v0.35.0/configuration/engine_args/#max-lora-rank) defaults to a maximum rank of 16. If any adapter has a higher rank, set `--max-lora-rank` explicitly to a supported value at least as high as the largest rank.

For full details and limits, see each backend's official documentation:

- vLLM: [LoRA Adapters](https://docs.vllm.ai/en/stable/features/lora/)
- SGLang: [LoRA Serving](https://docs.sglang.io/docs/advanced_features/lora)
- Ascend MindIE: [Multi-LoRA (Chinese only)](https://www.hiascend.com/document/detail/zh/mindie/300/mindiellm/llmdev/user_guide/feature/multi_lora.md)
