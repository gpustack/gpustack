# Using Custom Inference Backends

This guide explains how to add custom inference backends in GPUStack, including using verified community configurations and creating your own from scratch.

For parameter descriptions, see the [User Guide](../user-guide/inference-backend-management.md).

## Backend Types

GPUStack supports three types of inference backends:

- **Built-in**: Pre-configured backends (vLLM, MindIE, VoxBox, SGLang...) maintained by GPUStack, automatically optimized for different hardware.
- **Community**: Pre-verified custom backend configurations. These are essentially CustomBackends labeled "community" to simplify manual setup.
- **Custom**: Backends you configure yourself with custom Docker images and commands.

## Using Community Backends

Community backends provide the fastest way to add popular inference engines.

**Steps:**

1. Navigate to Inference Backend page → Click "Add Backend"
2. Select "Community" option
3. Browse the "Community Backend Marketplace" and enable the backends you need

## Creating Custom Backends

### Core Steps
1. Prepare the Docker image for the required inference backend
2. Understand the image's ENTRYPOINT or CMD to determine the startup command
3. Add configuration on the Inference Backend page
4. Deploy models and select the newly added backend

### Example: TensorRT-LLM
The following uses TensorRT-LLM as an example to illustrate how to add and use an inference backend.
> These examples are functional demonstrations, not performance-optimized configurations. For better performance, consult each backend’s official documentation for tuning.

1. Find the required image from the [release page](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release) linked from the TensorRT-LLM documentation.
2. TensorRT-LLM images must launch the inference service using `trtllm-serve`; otherwise, they start an interactive shell session. The `run_command` supports placeholders such as `{{model_path}}` and `{{port}}` (and optionally `{{model_name}}`, `{{worker_ip}}`, `{{gpu_count}}`, `{{gpu_ids}}`), which are automatically replaced with the actual values when the deployment is scheduled to a worker. `{{gpu_count}}` and `{{gpu_ids}}` reflect the GPUs assigned on the scheduled worker.
3. Add configuration on the Inference Backend page; YAML import is supported. Example:
```yaml
backend_name: TensorRT-LLM-custom
default_version: 1.2.0rc0
version_configs:
  1.2.0rc0:
    image_name: nvcr.io/nvidia/tensorrt-llm/release:1.2.0rc0
    run_command: 'trtllm-serve {{model_path}} --host 0.0.0.0 --port {{port}}'
    custom_framework: cuda
```

4. On the Deployments page, select the newly added backend and deploy the model.
![image.png](../assets/tutorials/using-custom-backend/deploy-by-custom-backend.png)

**Result**

After the inference backend service starts, you can see the model_instance status becomes RUNNING.
![image.png](../assets/tutorials/using-custom-backend/custom-backend-running.png)
You can engage in conversations in the Playground.
![image.png](../assets/tutorials/using-custom-backend/use-custom-backend-in-playground.png)

### Custom Backends With a Compatible Engine { #custom-backends-with-a-compatible-engine }

Import each YAML example as a separate custom backend. Replace the example image with a compatible image that every participating Worker can pull. The keys in `version_configs` identify image configurations; `default_version` selects one of those keys and does not declare the upstream engine version. When deploying, select the backend by its configured name. To use multiple Workers, enable **Allow Distributed Inference Across Workers**, then use automatic scheduling or manually select GPUs across Workers. GPUStack adds the serving and topology arguments for the selected engine.

See the [compatible engine requirements](../user-guide/inference-backend-management.md#compatible-engine).

#### Example: Independent vLLM Backend { #example-independent-vllm-backend }

```yaml
backend_name: vendor-vllm-custom
backend_family: vLLM
default_version: 0.19.0-custom
version_configs:
  0.19.0-custom:
    image_name: registry.example.com/team/vendor-vllm:0.19.0
    custom_framework: cuda
    entrypoint: vllm serve
    run_command: '"{{model_path}}"'
```

For a cross-Worker vLLM deployment, set `--distributed-executor-backend=mp` in **Backend Parameters** if the image supports multi-node multiprocessing. To use `--distributed-executor-backend=ray`, use an image that includes a compatible Ray installation.

#### Example: Independent SGLang Backend { #example-independent-sglang-backend }

```yaml
backend_name: vendor-sglang-custom
backend_family: SGLang
default_version: 0.5.10-custom
version_configs:
  0.5.10-custom:
    image_name: registry.example.com/team/vendor-sglang:0.5.10
    custom_framework: cuda
    entrypoint: sglang serve
    run_command: '--model-path "{{model_path}}"'
```

Use an image that supports SGLang's native multi-node startup arguments, including `--nnodes`, `--node-rank`, and `--dist-init-addr`. For managed routing, include `sglang-router` 0.3.2 in the image. GPUStack verifies the `sglang-router` version when dependency metadata is available and attempts startup when metadata is unavailable.

## Advanced Configuration

### Using Environment Variables

Environment variables provide flexible configuration without hardcoding values in commands:

```yaml
backend_name: advanced-backend-custom
default_env:
  CACHE_DIR: /models/cache
  LOG_LEVEL: info
version_configs:
  v1:
    image_name: my-backend:v1
    custom_framework: cuda
    run_command: 'serve {{model_path}} --cache {{CACHE_DIR}} --log-level {{LOG_LEVEL}} --port {{port}}'
    env:
      LOG_LEVEL: debug  # Override for this version
```

In this example:
- `CACHE_DIR` and `LOG_LEVEL` are defined at the backend level
- Version `v1` overrides `LOG_LEVEL` to `debug`
- Both variables are referenced in the command using `{{VAR_NAME}}` syntax

In GPUStack v2.4.0 and later, environment values can also contain deployment
placeholders. For example, set `TP_SIZE` to `{{gpu_count}}` in the deployment
environment and use `--tp-size {{TP_SIZE}}` in `run_command`. On a worker assigned
two GPUs, the command receives `--tp-size 2`. Environment values cannot reference
each other. If a deployment variable and an environment variable share a name,
the deployment variable takes precedence.

### Custom Entrypoint

Override the container's default entrypoint when the image requires custom initialization. You can set entrypoints at both backend and version levels:

```yaml
backend_name: custom-entry-backend-custom
default_entrypoint: /usr/local/bin/default-init
version_configs:
  v1:
    image_name: my-backend:v1
    custom_framework: cuda
    run_command: 'serve {{model_path}} --port {{port}}'
  v2:
    image_name: my-backend:v2
    custom_framework: cuda
    entrypoint: /usr/local/bin/v2-init  # Version-specific entrypoint overrides default
    run_command: 'serve {{model_path}} --port {{port}}'
```
