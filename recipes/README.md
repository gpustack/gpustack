# GPUStack deployment recipes

A recipe tells GPUStack how to launch a model on specific hardware. This
directory holds community contributions and GPUStack-maintained profiles.
GPUStack combines them with vLLM Recipes and the SGLang Cookbook for the
Model Catalog and Recipe Builder.

**[Contribute a recipe](CONTRIBUTING.md)** · [Hardware IDs](hardware.yaml) · [Editor schema](schema.json)

Find a file by lowercasing the weight repository ID and adding `.yaml`.
For example, `Qwen/Qwen3-8B` maps to [qwen/qwen3-8b.yaml](qwen/qwen3-8b.yaml).
A separately published quantization has its own file.

| Example | What to look for |
| --- | --- |
| [Qwen3-8B](qwen/qwen3-8b.yaml) | Single-card vLLM and SGLang profiles for different accelerators |
| [Qwen3-Coder-Next](qwen/qwen3-coder-next.yaml) | Four cards on one worker with tensor parallelism |
| [GLM-Image](zai-org/glm-image.yaml) | Two vLLM-Omni stages assigned to separate cards |

For multi-worker launches, P/D and E/P/D, see the
[layout examples](CONTRIBUTING.md#multi-worker-and-disaggregated-launches).
They show how to size each role and keep cluster-specific settings out of a profile.

Use `make build-recipes` for local contributions. It rebuilds the packaged
[recipe document](../gpustack/assets/model-recipes.yaml) and editor schema
from local files. Maintainers use `make sync-recipes` to refresh upstream
recipes as well. OTA reads the packaged document from this repository.
