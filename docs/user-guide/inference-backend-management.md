# Inference Backend Management

GPUStack allows admins to configure inference backends and backend versions.

This article serves as an operational guide for the Inference Backend page. For supported built-in backends and their capabilities, see [Built-in Inference Backends](built-in-inference-backends.md).

For guidelines for configuring custom backends and examples of custom backends that have been verified to work, see [Custom Inference Backends](../tutorials/using-custom-backends.md).

## Backend Sources

GPUStack supports three types of inference backends:

- **Built-in**: Pre-configured backends maintained by GPUStack (e.g., vLLM, MindIE, VoxBox). These cannot be deleted.
- **Community**: Backends shared by the Community Backend Marketplace. You can enable them as needed.
- **Custom**: Backends you create with your own configurations. These can be freely added, edited, and deleted.

The Built-in and Community lists are updated over the air, without upgrading GPUStack. You can also point either list at a document of your own. See [OTA Content Updates](ota-content-updates.md).

## Parameter Description

| Parameter Name                | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Required |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------- |
| Name                          | Inference backend name                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Yes      |
| Compatible Engine | Optional compatibility declaration for custom and community backends. See [Compatible Engine](#compatible-engine). | No |
| Health Check Path | Optional endpoint for checking readiness. If omitted, GPUStack uses the applicable engine's readiness policy. | No |
| Default Execution Command     | Container startup command/args. For example (vLLM): `vllm serve {{model_path}} --port {{port}} --served-model-name {{model_name}} --host {{worker_ip}}`. The placeholders `{{model_path}}`, `{{model_name}}`, `{{port}}`, `{{worker_ip}}`, `{{gpu_count}}`, `{{gpu_ids}}`, and `{{VAR_NAME}}` (for environment variables) are automatically substituted when the deployment is scheduled to a worker; after placeholder substitution, arguments are split using POSIX-style. `{{gpu_count}}` and `{{gpu_ids}}` reflect the GPUs assigned on the Worker running the command. Quote values with spaces and avoid shell operators. | No       |
| Default Entrypoint            | Container entrypoint override. If set, it replaces the image entrypoint for this backend. Arguments are split using POSIX-style.                                                                                                                                                                                                                                                                                                                                                                 | No       |
| Default Environment Variables | Environment variables to set for all versions of this backend. Can be referenced in commands using `{{VAR_NAME}}` syntax. Version-specific environment variables take precedence.                                                                                                                                                                                                                                                                                                                | No       |
| Default Backend Parameters    | Pre-populate the Advanced Backend Parameters section during deployment; you can adjust them before launching                                                                                                                                                                                                                                                                                                                                                                                     | No       |
| Flag Format                   | Controls how each `--key value` pair is rendered when assembling the backend's launch command: `Space Separated (--key value)` or `Equal Sign (--key=value)`. Leave empty to disable normalization (parameters are kept exactly as entered). Multi-value options always stay space-separated. See [Flag Format](#flag-format).                                                                                                                                                                       | No       |
| Common Backend Parameters     | A list of commonly used parameters for this backend, shown as suggestions in the `Backend Parameters` input during deployment for quick entry. Unlike `Default Backend Parameters`, these are only offered for quick selection and are not pre-filled when the deployment form is opened. Does not affect runtime behavior.                                                                                                                                                                                                                                                     | No       |
| Description                   | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | No       |
| Version Configs               | Configure available versions of this backend                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Yes      |
| Default Version               | Preselected during deployment. If you don't choose a version, its image is used                                                                                                                                                                                                                                                                                                                                                                                                                  | No       |

## Compatible Engine { #compatible-engine }

Set **Compatible Engine** (`backend_family` in YAML and JSON) on a custom or community backend to use the corresponding built-in engine's compatibility checks, scheduling, and startup behavior. Use the case-sensitive values `vLLM` or `SGLang`, or leave the field unspecified (`null`). The declaration applies to every version of the backend. GPUStack still selects the backend by its own name and uses its configured versions, images, commands, and environment. Built-in backends have a fixed engine. The gateway resolves the deployment's engine from the same declaration, so request-priority delivery and the translation of multimodal embeddings and rerank payloads follow the declared family.

Each configured image must support the engine's startup arguments, distributed runtime, and readiness checks. OpenAI API compatibility alone is insufficient. The family declaration does not establish that the image includes Ray, SGLang Model Gateway (SMG), or a KV cache connector. Use compatible Server, Worker, and UI versions when enabling the feature.

Custom and community backend versions are configuration keys for selecting images and commands, not upstream engine versions, even when a key looks like a version number. GPUStack does not use these keys for engine-version comparisons or automatically add optional version-dependent arguments. Image authors can configure supported arguments in `default_backend_param`. When local or shared KV cache is explicitly enabled, GPUStack attempts the requested integration without an engine-version gate, while retaining hardware, provider, framework, role, and placement checks. If the image lacks the connector or required arguments, engine startup can fail. Built-in backend version rules remain unchanged, including advisory engine-version ranges for prefill/decode (PD) deployments.

Community source authors can include `backend_family` in the backend YAML. GPUStack does not infer it from existing backend names. An Org's non-null value overrides the Platform value for the same backend name. An Org value of `null` inherits the Platform value.

See the [vLLM example](../tutorials/using-custom-backends.md#example-independent-vllm-backend) and [SGLang example](../tutorials/using-custom-backends.md#example-independent-sglang-backend).

## Environment Variables

You can define environment variables at two levels:

- **Backend level** (`Default Environment Variables`): Applied to all versions of the backend
- **Version level** (`Environment Variables`): Specific to a version, overrides backend-level variables

Use `{{VAR_NAME}}` to reference an environment variable in a command. For example, set `TP` to `{{gpu_count}}` and use `--tp={{TP}}` in the command. On a Worker assigned two GPUs, this produces `--tp=2`. Starting with v2.4.0, GPUStack expands deployment placeholders in the referenced value once. Environment variables cannot reference one another, and deployment variables take precedence over environment variables with the same name.

**Example:**

```yaml
backend_name: my-backend-custom
default_env:
  MODEL_CACHE_DIR: /cache
  LOG_LEVEL: info
version_configs:
  v1:
    image_name: my-image:v1
    custom_framework: cuda
    run_command: "serve {{model_path}} --cache {{MODEL_CACHE_DIR}} --log-level {{LOG_LEVEL}} --port {{port}}"
    env:
      MODEL_CACHE_DIR: /custom-cache # Overrides backend-level value
```

In this example:

- `MODEL_CACHE_DIR` is set to `/cache` at the backend level
- Version `v1` overrides it to `/custom-cache`
- `LOG_LEVEL` remains `info` for all versions
- Both variables are referenced in the command using `{{VAR_NAME}}` syntax

Version Configs parameter description:

| Parameter Name                   | Description                                                                                                                                                                    | Required |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------- |
| Version                          | Version name shown in the Backend Version dropdown during deployment                                                                                                           | Yes      |
| Image Name                       | Container image name for the backend (e.g., `ghcr.io/org/image:tag`)                                                                                                           | Yes      |
| Framework<br/>(custom_framework) | Backend framework (internal identifier: `custom_framework`). Deployment and scheduling are filtered by supported frameworks                                                    | Yes      |
| Environment Variables            | Environment variables specific to this version. Overrides backend-level `Default Environment Variables`. Can be referenced in `Execution Command` using `{{VAR_NAME}}` syntax. | No       |
| Entrypoint                       | Version-specific container entrypoint override. If omitted, `Default Entrypoint` is used. Arguments are split using POSIX-style.                                               | No       |
| Execution Command                | Version-specific startup command. If omitted, the Default Execution Command is used. Parsing and splitting rules are identical to `Default Execution Command`.                 | No       |

## Flag Format

`Flag Format` controls how GPUStack renders each `--key value` pair when assembling the backend's launch command. It is configured at the backend level, applies to all model deployments that use this backend, and takes effect when the worker assembles the container launch command.

Available values:

- `Space Separated (--key value)`: separated by a space, rendered as `--key value`.
- `Equal Sign (--key=value)`: joined by `=`, rendered as `--key=value`.
- Empty (default): no normalization; parameters are kept exactly as entered in `Backend Parameters`.

Use this field to enforce a consistent parameter style when an inference engine's command-line parser accepts only one of the two forms, without rewriting each parameter manually.

**Example:**

With the backend's `Flag Format` set to `Equal Sign (--key=value)`, a deployment using this backend with the following `Backend Parameters`:

```bash
--tensor-parallel-size 2 --max-model-len 8192 --lora-modules a=/path1 b=/path2
```

is normalized into the launch command as:

```bash
vllm serve Qwen/Qwen3.5-0.8B --tensor-parallel-size=2 --max-model-len=8192 --lora-modules a=/path1 b=/path2
```

`--tensor-parallel-size` and `--max-model-len` are converted to equal-sign form, while `--lora-modules` keeps the space-separated form because it carries multiple values.

!!! note

    - **Multi-value options** (e.g., `--lora-modules`) always stay space-separated regardless of the selected format. Converting them to `--key=value` form changes argparse semantics, since subsequent values typically overwrite previous ones.
    - **Single-dash short options** (e.g., llama.cpp's `-n`, `-ngl`, and `-m`) are preserved verbatim, not coerced into double-dash forms like `--n`.

## Add Custom Inference Backend

1. Click the "Add Backend" button in the top-right corner.
2. You can add a custom inference backend by completing the form or by pasting a YAML definition. Refer to the parameter descriptions above for field meanings.
3. The backend name cannot be modified after creation. Custom backend names must end with "-custom" (pre-filled in the form).
4. Click "Save" to submit.

There are two ways to add a custom inference backend:

- Through the UI form: Navigate to the **Model Service > Inference Backends** page and click the **Add Custom Inference Backend** button.
- Through YAML configuration: Import a YAML file containing the backend configuration.

### Enable Community Inference Backend

These are essentially custom backends with a "community" source label, allowing you to quickly create custom backends without manual configuration.

1. On the Inference Backend page, click the "Add Backend" button in the top-right corner.
2. Select the "Community" option to browse available community backends from the marketplace.
3. Locate the backend you want to use and click "Enable" from the card's action menu.
4. Once enabled, the backend becomes available for model deployments. To disable, delete the backend from the Inference Backend page.

## Edit Inference Backend or Add Custom Version

1. On the Inference Backend page, locate the target backend. From the card's top-right dropdown menu, choose "Edit".
2. Modify backend properties (the name cannot be changed), or add a new version.
3. For built-in backends, custom versions must end with "-custom" (pre-filled in the form).
4. Click "Save" to submit.

You can edit **Compatible Engine** on an independent backend that is already in use. Backend edits and community source refreshes update the configuration that Workers cache. Subsequent compatibility checks, scheduling, and launches resolve the updated configuration. Updates do not automatically restart instances. A running container keeps the image and command it started with, although runtime checks can read the updated configuration. After changing the compatible engine, restart or redeploy affected instances to launch them with the new configuration.

### Example: Add a Custom Version to the Built-in vLLM Inference Backend

1. On the Inference Backend page, locate the vLLM inference backend. From the card's top-right dropdown menu, choose "Edit".
2. In the Version Configs section, click "Add Version".
3. Fill in the fields as follows:

- Version: `0.19.0`
- Image Name: `vllm/vllm-openai:v0.19.0`
- Framework: `cuda`
- Override Image Entrypoint: `vllm serve`
- Execution Command: `{{model_path}} --host {{worker_ip}} --port {{port}} --served-model-name {{model_name}}`

4. Click "Save" to submit.

!!! note

    vLLM has changed the entrypoint of its Docker image since v0.11.1. Therefore, when adding a custom version for vLLM v0.11.1 or later, you must specify the `Override Image Entrypoint` and `Execution Command` field; otherwise, the model will fail to start. If you use newer versions of `gpustack/runner` images, you don't need to set the `Execution Command` field.

    For backends that supply the executable through `Override Image Entrypoint` (such as vLLM and SGLang), the `Execution Command` must contain arguments only. Do not put the executable (e.g. `vllm serve` or `python -m vllm ...`) in the `Execution Command`, otherwise it would be appended after the entrypoint and produce a duplicated prefix like `vllm serve python -m vllm ...`.

### Example: Add a Custom Version to the Built-in SGLang Inference Backend

1. On the Inference Backend page, locate the SGLang inference backend. From the card's top-right dropdown menu, choose "Edit".
2. In the Version Configs section, click "Add Version".
3. Fill in the fields as follows:

- Version: `0.5.10`
- Image Name: `lmsysorg/sglang:v0.5.10`
- Framework: `cuda`
- Override Image Entrypoint: `sglang serve`
- Execution Command: `--model-path {{model_path}} --host {{worker_ip}} --port {{port}}`

4. Click "Save" to submit.

## Delete Custom Inference Backend

1. On the Inference Backend page, locate the target backend and select "Delete" from the card's top-right dropdown menu.
2. Built-in backends cannot be deleted.
3. Click "Delete" in the confirmation dialog.

## List Versions of Inference Backend

On the Inference Backend page, click anywhere on the backend card (except the action buttons) to open a modal where you can browse all built-in and custom-added versions.

## Flexible Testing Deployment

Use this mode to quickly verify or tweak the image and startup command without editing the backend definition.

1. Navigate to the Deployments page, click the "Deploy Model" button, and choose any model source.
2. In the Basic tab, open the "Backend" dropdown and select "Custom" under the "Built-in" section.
3. Two fields appear: `image_name` and `run_command`. These override the backend configuration for this deployment only.
4. Review the remaining required settings and submit the deployment.

## Limitations of Custom Inference Backends

Custom and community backends with an effective `vLLM` or `SGLang` family can use automatic scheduling and manual GPU selection across Workers where the engine supports the deployment. The same topology, hardware, version, and dependency requirements apply. Turning off **Allow Distributed Inference Across Workers** keeps the instance on one Worker. A backend without an effective compatible engine is limited to one Worker per instance.
