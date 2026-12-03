"""Validation shared by Docker slice deployment and scheduling."""

from gpustack_runtime.envs import to_bool
from gpustack.schemas.models import BackendEnum, get_backend, is_gguf_model
from gpustack.utils.command import _iter_param_pairs
from gpustack.utils.gpu import parse_gpu_id


def slice_policy(model):
    return getattr(getattr(model, "gpu_selector", None), "docker_slice", None)


def validate_docker_slice_spec(model):
    if any(slice_policy(role) for role in model.roles or []):
        raise ValueError("Docker GPU slices require a single-engine deployment")
    if not slice_policy(model):
        return
    if (
        get_backend(model) != BackendEnum.VLLM
        or model.roles
        or model.disaggregation
        or model.gpu_type_selector
        or model.image_name
        or model.run_command
        or is_gguf_model(model)
        or (model.extended_kv_cache and model.extended_kv_cache.is_shared())
        or to_bool((model.env or {}).get("GPUSTACK_HOST_IPC", "false"))
        or set(model.categories or []) & {"image", "text-to-speech"}
    ):
        raise ValueError(
            "Docker GPU slices require the built-in single-engine vLLM runner"
        )
    selector = model.gpu_selector
    ids = selector.gpu_ids or []
    valid, target = parse_gpu_id(ids[0]) if len(ids) == 1 else (False, None)
    if (
        not valid
        or target["device"] != "cuda"
        or selector.gpus_per_replica not in (None, 1)
    ):
        raise ValueError("A Docker GPU slice must select exactly one physical CUDA GPU")
    _validate_runner_settings(model)


def _validate_runner_settings(model):
    for name in model.env or {}:
        if name in {
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            "GPUSTACK_MANUAL_DP",
            "GPUSTACK_MODEL_VRAM_CLAIM",
            "GPUSTACK_MODEL_RAM_CLAIM",
            "CUDA_MPS_PIPE_DIRECTORY",
            "PYPI_PACKAGES_INSTALL",
            "PYTHONPATH",
            "PYTHONHOME",
            "BASH_ENV",
            "PATH",
            "GPU_CORE_UTILIZATION_POLICY",
            "CUDA_DISABLE_CONTROL",
        } or name.startswith(
            ("CUDA_DEVICE_", "NVIDIA_", "GPUSTACK_SLICE_", "LIBCUDA_", "HAMI_")
        ):
            raise ValueError(f"{name} is managed by the Docker GPU slice runtime")
    for name, value in _iter_param_pairs(model.backend_parameters or []):
        key = name.replace("_", "-")
        if (
            key in {"gpu-memory-utilization", "device-memory-utilization"}
            and value == "0.9"
        ):
            continue
        if (
            key
            in {
                "tp",
                "pp",
                "dp",
                "tensor-parallel-size",
                "pipeline-parallel-size",
                "data-parallel-size",
            }
            and value == "1"
        ):
            continue
        if key in {
            "tp",
            "pp",
            "dp",
            "tensor-parallel-size",
            "pipeline-parallel-size",
            "data-parallel-size",
            "gpu-memory-utilization",
            "device-memory-utilization",
            "kv-cache-memory-bytes",
            "kv-cache-memory",
            "num-gpu-blocks-override",
            "config",
            "omni",
            "distributed-executor-backend",
            "data-parallel-backend",
            "worker-cls",
            "worker-extension-cls",
        } or key.startswith("data-parallel-"):
            raise ValueError(
                f"--{name} conflicts with single-GPU Docker slice placement"
            )
