"""Loading vLLM weights with fastsafetensors where it is known to be safe.

fastsafetensors reads the weight files straight into GPU memory, several files
in parallel, which makes a start from a cold page cache several times faster.
Until vLLM has taken the tensors, the GPUs hold part of the weights twice, one
file at a time, so it is only chosen where every GPU of the replica has room for
that. vLLM allocates the KV cache only once the weights are loaded, so the claim
of the replica and the second copy need not fit at the same time. A replica that
fails to start with it loads its weights the default way from then on.
"""

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

from gpustack.utils.command import find_last_parameter, flatten_to_argv
from gpustack.worker import gpu_memory
from gpustack.worker.log_sources import find_instance_log_dir, instance_log_dir

logger = logging.getLogger(__name__)

PACKAGE = "fastsafetensors"
LOAD_FORMAT_ARGUMENT = "--load-format=fastsafetensors"
# With -1 the next file is read only after vLLM has taken the one before it.
QUEUE_SIZE_ENV = "VLLM_FASTSAFETENSORS_QUEUE_SIZE"
QUEUE_SIZE = "-1"

_FAILED_MARKER = "fastsafetensors-failed"
_MIB = 1024**2
# What loading needs besides the weights and the file being read: the CUDA
# context, a copy of the largest tensor, and memory the driver keeps although it
# reports it as free. These took 2.4 GiB with an 8B model.
_LOADING_RESERVE = 3 * 1024**3

# Parameters that choose how the weights are read, or may do so from a file.
_LOADER_PARAMETERS = {
    "load-format",
    "config",
    "model-loader-extra-config",
    "qlora-adapter-name-or-path",
    "speculative-config",
}


def unsupported_reason(
    gpu_types: Iterable[Optional[str]],
    parameters: List[str],
    env: Optional[Mapping[str, str]],
    weights_dir: Optional[str],
) -> Optional[str]:
    """Why the replica cannot load its weights with fastsafetensors.

    Args:
        gpu_types: The type of every GPU the replica runs on.
        parameters: The deployment's own backend parameters.
        env: The deployment's own environment variables.
        weights_dir: Where the worker finds the weights.

    Returns:
        A reason to log, None when nothing stands in the way.
    """
    gpu_types = list(gpu_types)
    if not gpu_types or any(gpu_type != "cuda" for gpu_type in gpu_types):
        return "the replica does not run on NVIDIA CUDA GPUs only"
    names = {
        token.partition("=")[0].lstrip("-").replace("_", "-")
        for token in flatten_to_argv(parameters or [])
        if token.startswith("--")
    }
    given = sorted(names & _LOADER_PARAMETERS)
    if given:
        return f"the deployment sets --{given[0]}"
    quantization = find_last_parameter(parameters or [], ["quantization", "q"])
    if quantization == "bitsandbytes":
        return "bitsandbytes quantizes the weights while they are read"
    if any(
        name in text.lower()
        for item in (env or {}).items()
        for text in item
        for name in ("load-format", "load_format")
    ):
        return "the deployment chooses a load format in its environment"
    if not safetensors_files(weights_dir):
        return "the weights are not in local safetensors files"
    return None


def safetensors_files(weights_dir: Optional[str]) -> List[Path]:
    """The files fastsafetensors would read, none where vLLM would read others.

    vLLM looks for weights next to the configuration only. A directory that
    holds GGUF files as well is left to the default way.
    """
    if not weights_dir:
        return []
    path = Path(weights_dir)
    try:
        if not path.is_dir() or any(path.glob("*.gguf")):
            return []
        return sorted(f for f in path.glob("*.safetensors") if f.is_file())
    except OSError as e:
        logger.debug("Cannot list the weights in %s: %s", weights_dir, e)
        return []


def room_shortage(
    claims: Mapping[int, int],
    gpu_indexes: Iterable[int],
    weight_files: Iterable[int],
    free: Optional[Dict[int, int]],
) -> Optional[str]:
    """Why the GPUs have no room to load the weights with fastsafetensors.

    Every GPU must have more free memory than

    - the replica claims there, so that the engine starts at all;
    - twice the weights, which covers weights split into several files;
    - the weights, the largest file and a reserve. This is more than twice the
      weights where a single file holds most of them.

    Under tensor parallelism a GPU receives only its part of the weights. Asking
    for room for all of them errs on the side of not using it.

    Args:
        claims: GPU memory the replica claims, by GPU index.
        gpu_indexes: The GPUs of the replica on this worker.
        weight_files: Size of every weight file in bytes.
        free: Free GPU memory in bytes by GPU index, None when unknown.

    Returns:
        A reason to log, None when every GPU has room.
    """
    gpu_indexes, weight_files = list(gpu_indexes), list(weight_files)
    weights = sum(weight_files)
    if not gpu_indexes or weights <= 0:
        return "the GPUs or the size of the weights are not known"
    if free is None:
        return "the free memory of the GPUs cannot be read"
    loading = max(2 * weights, weights + max(weight_files) + _LOADING_RESERVE)
    for index in gpu_indexes:
        claim, available = claims.get(index), free.get(index)
        if claim is None or available is None:
            return f"the claim or the free memory of GPU {index} is not known"
        if available <= claim:
            return (
                f"GPU {index} has {available // _MIB} MiB free, not more than the "
                f"{claim // _MIB} MiB claimed"
            )
        if available <= loading:
            return (
                f"GPU {index} has {available // _MIB} MiB free, not more than the "
                f"{loading // _MIB} MiB needed while {weights // _MIB} MiB of "
                "weights are loaded"
            )
    return None


def free_gpu_memory() -> Optional[Dict[int, int]]:
    """Free memory in bytes of every GPU of this worker, by index."""
    devices = gpu_memory.read_gpu_memory()
    if devices is None or any(device.free is None for device in devices.values()):
        return None
    return {index: device.free for index, device in devices.items()}


def failed_before(serve_log_dir: str, instance_id: int) -> bool:
    """Whether this replica already failed to start with fastsafetensors.

    The mark lives with the replica's logs, which a fresh start of the replica
    removes.
    """
    directory = find_instance_log_dir(Path(serve_log_dir), instance_id)
    return directory is not None and (directory / _FAILED_MARKER).exists()


def remember_failure(
    serve_log_dir: str,
    instance_name: str,
    instance_id: int,
    injected: Optional[List[str]],
) -> bool:
    """Keep a replica that failed to start with fastsafetensors from using it again.

    Args:
        serve_log_dir: Directory holding the serve logs of the worker.
        instance_name: Name of the replica.
        instance_id: Id of the replica.
        injected: Backend parameters GPUStack added at its last start.

    Returns:
        True when the failure was a start with fastsafetensors.
    """
    if "--load-format fastsafetensors" not in " ".join(injected or []).replace(
        "=", " "
    ):
        return False
    log_dir = Path(serve_log_dir)
    directory = find_instance_log_dir(log_dir, instance_id) or instance_log_dir(
        log_dir, instance_name, instance_id
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / _FAILED_MARKER).write_text(
        "The replica failed to start while loading its weights with "
        f"{PACKAGE}. It loads them the default way until it starts afresh.\n"
    )
    return True
