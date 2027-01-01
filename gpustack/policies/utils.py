import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
import math
import os
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from sqlmodel.ext.asyncio.session import AsyncSession
from gpustack.client.worker_filesystem_client import (
    WorkerFilesystemClient,
    probe_workers_until_first,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.policies.base import (
    Allocatable,
)
from gpustack.scheduler.calculator import calculate_local_model_weight_size
from gpustack.schemas.model_files import ModelFileStateEnum
from gpustack.schemas.models import (
    ModelInstance,
    Model,
    CategoryEnum,
    RoleEffectiveModel,
    RoleNameEnum,
    role_takes_no_accelerator,
    is_image_or_video_model,
    SourceEnum,
    is_llm_model,
    get_backend,
    BackendEnum,
    require_backend_family,
)
from gpustack.schemas.workers import Worker, GPUDevicesStatus, GPUDeviceStatus
from pydantic import BaseModel

from gpustack.server.services import ModelFileService
from gpustack.utils.command import (
    _iter_param_pairs,
    find_bool_parameter,
)
from gpustack.utils.hub import get_model_weight_size, get_diffusion_model_weight_size
from gpustack.utils.lora_model_source import (
    lora_entry_to_model_source,
    normalized_lora_list,
)
from gpustack.utils.math import largest_power_of_2_leq
from gpustack.utils.model_env import get_ram_claim_from_model_env
from gpustack.utils.vllm_topology import manual_dp_enabled

logger = logging.getLogger(__name__)


class WorkerGPUInfo(BaseModel):
    """
    Data structure to represent a GPU device with its associated worker information.
    """

    worker_id: int
    worker_name: str
    gpu_device: GPUDeviceStatus
    allocatable_vram: int  # in bytes


def group_gpu_devices_by_memory(
    gpu_devices: GPUDevicesStatus,
) -> List[GPUDevicesStatus]:
    """
    Group GPU devices by allocatable memory size with the constraint that the minimum
    allocatable GPU memory in each group should not be less than 0.9 times the
    allocatable memory of other GPUs in the same group.

    Args:
        gpu_devices: List of GPU device information

    Returns:
        List of GPU device groups, where each group is a list of GPU devices

    Example:
        If we have GPUs with allocatable memory [8GB, 8.5GB, 16GB, 16.5GB, 32GB],
        they might be grouped as:
        - Group 1: [8GB, 8.5GB] (8GB >= 8.5GB * 0.9 = 7.65GB)
        - Group 2: [16GB, 16.5GB] (16GB >= 16.5GB * 0.9 = 14.85GB)
        - Group 3: [32GB]
    """
    if not gpu_devices:
        return []

    def get_allocatable_memory(gpu: GPUDeviceStatus) -> Optional[int]:
        """Calculate allocatable memory (total - allocated)"""
        if not gpu.memory or gpu.memory.total is None:
            return None
        allocated = gpu.memory.allocated or 0
        return gpu.memory.total - allocated

    # Filter out GPUs without valid memory information
    valid_gpus = []
    for gpu in gpu_devices:
        allocatable_memory = get_allocatable_memory(gpu)
        if allocatable_memory is not None and allocatable_memory > 0:
            valid_gpus.append(gpu)

    if not valid_gpus:
        return []

    # Sort GPUs by allocatable memory size (ascending order)
    sorted_gpus = sorted(valid_gpus, key=lambda gpu: get_allocatable_memory(gpu))

    groups = []
    current_group = []

    for gpu in sorted_gpus:
        if not current_group:
            # Start a new group
            current_group = [gpu]
        else:
            # Check if this GPU can be added to the current group
            min_allocatable_memory = get_allocatable_memory(
                current_group[0]
            )  # First GPU has minimum allocatable memory
            current_gpu_allocatable_memory = get_allocatable_memory(gpu)

            # Check if min_allocatable_memory >= current_gpu_allocatable_memory * 0.9
            # This ensures the minimum allocatable memory is not less than 0.9 times any other allocatable memory in the group
            if min_allocatable_memory >= current_gpu_allocatable_memory * 0.9:
                current_group.append(gpu)
            else:
                # Cannot add to current group, start a new group
                groups.append(current_group)
                current_group = [gpu]

    # Add the last group
    if current_group:
        groups.append(current_group)

    return groups


def group_workers_by_gpu_type(workers: List[Worker]) -> Dict[str, List[Worker]]:
    """
    Group workers by their GPU types.

    Args:
        workers: List of workers containing GPU devices

    Returns:
        Dictionary mapping GPU type to list of workers that with gpus of that type
    """
    gpu_type_to_workers: Dict[str, List[Worker]] = {}

    for worker in workers:
        if not worker.status or not worker.status.gpu_devices:
            gpu_type_to_workers.setdefault(None, []).append(worker)
            continue

        # Collect unique GPU types for this worker
        gpus: Dict[str, GPUDevicesStatus] = {}
        for gpu in worker.status.gpu_devices:
            gpus.setdefault(gpu.type, []).append(gpu)

        # Add worker to each GPU type group
        for gpu_type, gpus_of_type in gpus.items():
            # Each group gets its own status: a shallow worker copy shares it,
            # so every group of a mixed worker would end up with the last type.
            w = worker.model_copy(
                update={
                    "status": worker.status.model_copy(
                        update={"gpu_devices": gpus_of_type}
                    )
                }
            )
            gpu_type_to_workers.setdefault(gpu_type, []).append(w)

    return gpu_type_to_workers


def worker_largest_gpu_memory(worker: Worker) -> Optional[int]:
    """The total memory of the biggest GPU a worker reports.

    Reads `total` rather than what is free, because that is the figure a
    member's VRAM reservation is a fraction of: two cards of one model are the
    same kind of card whether one of them is busy or idle. The biggest card
    stands for the worker because the candidate selectors take cards in
    descending order of allocatable memory, so it is the first one a member
    lands on.

    Args:
        worker: The worker whose GPU telemetry to read.

    Returns:
        The biggest GPU's total memory in bytes, or None when the worker
        reports no GPU with a readable total.
    """
    status = getattr(worker, "status", None)
    devices = getattr(status, "gpu_devices", None) if status else None
    totals = [
        gpu.memory.total
        for gpu in devices or []
        if getattr(gpu, "memory", None) and getattr(gpu.memory, "total", None)
    ]
    return max(totals) if totals else None


def group_workers_by_gpu_memory_size(
    workers: List[Worker], tolerance: float = 0.9
) -> List[List[Worker]]:
    """Band workers whose biggest GPU is the same size.

    Two cards count as one size when the smaller is at least `tolerance` of the
    bigger, which absorbs the few hundred MiB between boards of one model: a
    48 GiB card reporting 47.4 GiB is not a different kind of card.

    Workers reporting no GPU total are left out of the result altogether. Their
    size is not known, and an unknown is not a size to band them under.

    Args:
        workers: The workers to band.
        tolerance: How much smaller a band's smallest card may be than its
            biggest, as a fraction of the biggest.

    Returns:
        Bands ordered by size, smallest first; within a band the workers are
        ordered by size and then by id, so an unchanged fleet bands the same
        way twice.
    """
    sized = []
    for worker in workers:
        size = worker_largest_gpu_memory(worker)
        if size:
            sized.append((size, getattr(worker, "id", 0) or 0, worker))
    if not sized:
        return []
    sized.sort(key=lambda entry: (entry[0], entry[1]))

    bands: List[List[Worker]] = []
    current: List[Worker] = []
    smallest = 0
    for size, _worker_id, worker in sized:
        if current and smallest < size * tolerance:
            bands.append(current)
            current = []
        if not current:
            smallest = size
        current.append(worker)
    bands.append(current)
    return bands


def get_vram_claim_from_model_env(model: Model) -> Optional[int]:
    """
    Get the VRAM claim from model environment variable 'GPUSTACK_MODEL_VRAM_CLAIM' if set.
    """
    if model.env and 'GPUSTACK_MODEL_VRAM_CLAIM' in model.env:
        try:
            return int(model.env['GPUSTACK_MODEL_VRAM_CLAIM'])
        except ValueError:
            logger.warning(
                f"Invalid VRAM claim value for model {model.name}: {model.env['GPUSTACK_MODEL_VRAM_CLAIM']}"
            )

    return None


def should_skip_gpu_count_check(
    model: Model, *, backend_family: Optional[str] = None
) -> bool:
    """
    Whether manual DP or GPUSTACK_SKIP_GPU_COUNT_CHECK bypasses the world-size check.
    Only honored when GPUs are manually selected; auto-scheduling is unaffected.
    """
    family = require_backend_family(get_backend(model), backend_family)
    if not (model.gpu_selector and model.gpu_selector.gpu_ids):
        return False
    if not model.env:
        return False
    if family == BackendEnum.VLLM and manual_dp_enabled(model.env):
        return True
    value = model.env.get("GPUSTACK_SKIP_GPU_COUNT_CHECK")
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def gpu_pool_width(model: Model) -> Optional[int]:
    """Only explicit ID or label pools constrain the physical GPU selectors."""
    selector = model.gpu_selector
    if not selector or model.gpu_type_selector:
        return None
    if selector.gpu_ids or selector.label_selector:
        return selector.gpus_per_replica or None
    return None


def default_manual_gpu_count(model: Model, *, backend_family: str) -> int:
    """Size a manual pool for one replica when no parallel width was specified."""
    replicas = model.replicas or 1
    if model.roles and not isinstance(model, RoleEffectiveModel):
        # A group's replicas field is an on/off switch. Only the engine
        # roles inheriting this pool compete for these cards.
        replicas = (
            sum(
                role.replicas
                for role in model.roles
                if role.gpu_selector is None
                and not role_takes_no_accelerator(model, role.name)
            )
            or 1
        )
    count = max(1, len(model.gpu_selector.gpu_ids) // replicas)
    if should_skip_gpu_count_check(model, backend_family=backend_family):
        return count
    return largest_power_of_2_leq(count)


async def _get_cached_model_size(
    session: Optional[AsyncSession],
    model: Model,
) -> Optional[int]:
    """
    Get cached file size from downloaded ModelFile.
    """
    if not session:
        return None

    source_index = model.model_source_index
    if not source_index:
        return None

    model_files = await ModelFileService(session).get_by_source_index(source_index)
    if not model_files:
        return None

    # Find READY files with size
    for mf in model_files:
        if mf.state == ModelFileStateEnum.READY and mf.size:
            logger.info(f"Using cached size {mf.size} from ModelFile {mf.id}")
            return mf.size

    return None


async def estimate_lora_weights_bytes(
    model: Model,
    token: Optional[str],
    workers: Optional[List[Worker]],
    session: Optional[AsyncSession],
) -> int:
    total = 0
    for entry in normalized_lora_list(model):
        try:
            src = lora_entry_to_model_source(entry)
        except ValueError:
            continue
        cached_used = False
        if session:
            mfs = await ModelFileService(session).get_by_source_index(
                src.model_source_index
            )
            for mf in mfs or []:
                if mf.state == ModelFileStateEnum.READY and mf.size:
                    total += mf.size
                    cached_used = True
                    break
        if cached_used:
            continue
        try:
            if src.source in (
                SourceEnum.HUGGING_FACE,
                SourceEnum.MODEL_SCOPE,
            ):
                lm = Model(
                    name=model.name,
                    source=src.source,
                    huggingface_repo_id=src.huggingface_repo_id,
                    huggingface_filename=src.huggingface_filename,
                    model_scope_model_id=src.model_scope_model_id,
                    model_scope_file_path=src.model_scope_file_path,
                    local_path=src.local_path,
                    categories=model.categories or [],
                    meta={},
                    replicas=1,
                    ready_replicas=0,
                    cluster_id=model.cluster_id,
                    access_policy=getattr(model, 'access_policy', None),
                )
                w = await _get_remote_model_weight_size(
                    lm, token, 15, is_diffusion=False
                )
                total += int(w or 0)
            elif (
                src.source == SourceEnum.LOCAL_PATH
                and workers
                and model.source == SourceEnum.LOCAL_PATH
            ):
                if not src.local_path:
                    continue
                w = await get_local_model_weight_size(
                    src.local_path, workers, is_diffusion=False
                )
                total += int(w or 0)
        except Exception as e:
            logger.warning(
                "Cannot estimate LoRA weight size for model %s entry %s: %s",
                model.name,
                entry,
                e,
            )
    return total


_CACHED_ESTIMATE_VRAM: ContextVar[Optional[Tuple[Any, int]]] = ContextVar(
    "_CACHED_ESTIMATE_VRAM", default=None
)
_MODEL_WEIGHT_SIZES: ContextVar[Optional[Dict[Any, int]]] = ContextVar(
    "_MODEL_WEIGHT_SIZES", default=None
)


@contextmanager
def reuse_model_weight_sizes(sizes: Dict[Any, int]) -> Iterator[None]:
    """Share positive model weight size reads during a group placement."""
    token = _MODEL_WEIGHT_SIZES.set(sizes)
    try:
        yield
    finally:
        _MODEL_WEIGHT_SIZES.reset(token)


def _weight_size_cache_key(
    model: Model, *, is_diffusion: bool = False
) -> Optional[Tuple[Any, str, bool]]:
    source = getattr(model, "source", None)
    if source == SourceEnum.HUGGING_FACE:
        identifier = getattr(model, "huggingface_repo_id", None)
    elif source == SourceEnum.MODEL_SCOPE:
        identifier = getattr(model, "model_scope_model_id", None)
    elif source == SourceEnum.LOCAL_PATH:
        identifier = getattr(model, "local_path", None)
    else:
        return None
    if not identifier:
        return None
    return (source, identifier, is_diffusion)


def _store_weight_size(cache_key: Optional[Tuple[Any, str, bool]], size: int) -> int:
    sizes = _MODEL_WEIGHT_SIZES.get()
    if sizes is not None and cache_key and size and size > 0:
        sizes[cache_key] = size
    return size


async def _get_remote_model_weight_size(
    model: Model,
    token: Optional[str],
    timeout_in_seconds: int,
    *,
    is_diffusion: bool = False,
) -> int:
    sizes = _MODEL_WEIGHT_SIZES.get()
    cache_key = _weight_size_cache_key(model, is_diffusion=is_diffusion)
    if sizes is not None and cache_key and cache_key in sizes:
        return sizes[cache_key]

    weight_size = 0
    if is_diffusion:
        try:
            weight_size = await asyncio.wait_for(
                asyncio.to_thread(get_diffusion_model_weight_size, model, token),
                timeout=timeout_in_seconds,
            )
        except asyncio.TimeoutError:
            raise
        except Exception as e:
            logger.debug(
                "Diffusion weight sizing via model_index.json failed for %s (%s); "
                "falling back to standard model weight sizing.",
                model.name,
                e,
            )
    if not weight_size:
        weight_size = await asyncio.wait_for(
            asyncio.to_thread(get_model_weight_size, model, token),
            timeout=timeout_in_seconds,
        )
    return _store_weight_size(cache_key, weight_size)


def _normalize_weight_size(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


ENCODER_TENSOR_PATTERN = (
    r"^(?:(?:model|thinker|transformer)\.)?(?:"
    r"visual|visual_encoder|vision|vision_tower|vision_model|vision_encoder|"
    r"vision_embed_tokens|vision_projector|multi_modal_projector|"
    r"multimodal_projector|mm_projector|mm_input_projection|embed_vision|"
    r"vpm|resampler|mlp1|aligner|audio_tower|audio_encoder|audio_projector"
    r")(?:\.|$)"
)


def is_encoder_only_model(model: Any) -> bool:
    """Return True when the model loads only multimodal encoder weights.

    A projected ``RoleEffectiveModel`` for the ``encoder`` role is always
    treated as encoder-only. Explicit ``ec_role="ec_producer"`` is likewise
    treated as encoder-only to match vLLM E/P/D recipes.
    """
    if (
        isinstance(model, RoleEffectiveModel)
        and model._role_name == RoleNameEnum.ENCODER.value
    ):
        return True
    params = getattr(model, "backend_parameters", None)
    if not params:
        return False
    if find_bool_parameter(
        params,
        ["encoder-only", "encoder_only"],
        negative_param_names=["no-encoder-only", "no_encoder_only"],
        last_wins=True,
    ) or find_bool_parameter(
        params,
        ["mm-encoder-only", "mm_encoder_only"],
        negative_param_names=["no-mm-encoder-only", "no_mm_encoder_only"],
        last_wins=True,
    ):
        return True
    has_dotted = False
    dotted_role: Optional[str] = None
    json_raw: Optional[str] = None
    for key, value in _iter_param_pairs(params, tokenized=False):
        prefix, dot, attr = key.partition(".")
        norm_prefix = prefix.replace("_", "-")
        if dot and norm_prefix == "ec-transfer-config":
            has_dotted = True
            if attr == "ec_role":
                dotted_role = value
        elif not dot and norm_prefix == "ec-transfer-config" and value is not None:
            json_raw = value
    # Dotted fields are assembled into a separate object appended after JSON
    # arguments in vLLM, so any dotted key overrides JSON regardless of order.
    if has_dotted:
        return dotted_role == "ec_producer"
    if json_raw is not None:
        try:
            cfg = json.loads(json_raw)
        except (ValueError, TypeError):
            return False
        return isinstance(cfg, dict) and cfg.get("ec_role") == "ec_producer"
    return False


def _sum_safetensors_tensor_bytes(
    tensors: Optional[Dict[str, Dict[str, Any]]],
) -> int:
    if not tensors:
        return 0
    total = 0
    for tensor in tensors.values():
        offsets = tensor.get("data_offsets") if isinstance(tensor, dict) else None
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 2
            or type(offsets[0]) is not int
            or type(offsets[1]) is not int
            or not 0 <= offsets[0] <= offsets[1]
        ):
            return 0
        total += offsets[1] - offsets[0]
    return total


def _dtype_element_bytes(dtype_value: Any) -> float:
    dtype = str(dtype_value).removeprefix("torch.").lower()
    if dtype in ("float32", "fp32", "f32", "float"):
        return 4.0
    if dtype in ("float8", "fp8", "f8", "int8", "uint8") or any(
        token in dtype for token in ("fp8", "float8", "int8")
    ):
        return 1.0
    if dtype in ("int4", "uint4", "fp4", "nf4"):
        return 0.5
    return 2.0


def _estimate_vision_encoder_weight_size_from_config(pretrained_config: Any) -> int:
    vision_config = _get_config_value(pretrained_config, "vision_config")
    if not vision_config:
        thinker_config = _get_config_value(pretrained_config, "thinker_config")
        vision_config = _get_config_value(thinker_config, "vision_config")
    if not vision_config:
        return 0

    depth = _get_config_int(vision_config, "depth") or _get_config_int(
        vision_config, "num_hidden_layers"
    )
    hidden = _get_config_int(vision_config, "hidden_size") or _get_config_int(
        vision_config, "embed_dim"
    )
    if not depth or depth <= 0 or not hidden or hidden <= 0:
        return 0

    intermediate = _get_config_int(vision_config, "intermediate_size")
    if not intermediate or intermediate <= 0:
        mlp_ratio = _get_config_value(vision_config, "mlp_ratio")
        if (
            isinstance(mlp_ratio, (int, float))
            and not isinstance(mlp_ratio, bool)
            and math.isfinite(mlp_ratio)
            and mlp_ratio > 0
        ):
            intermediate = int(hidden * mlp_ratio)
        else:
            intermediate = 4 * hidden

    act = str(
        _get_config_value(vision_config, "hidden_act")
        or _get_config_value(vision_config, "hidden_activation")
        or ""
    ).lower()
    mlp_matrices = 3 if any(k in act for k in ("silu", "swiglu", "geglu", "glu")) else 2
    block_params = depth * (4 * hidden * hidden + mlp_matrices * hidden * intermediate)

    in_chans = (
        _get_config_int(vision_config, "in_chans")
        or _get_config_int(vision_config, "in_channels")
        or _get_config_int(vision_config, "num_channels")
        or 3
    )
    patch = _get_config_int(vision_config, "patch_size") or 14
    temporal = _get_config_int(vision_config, "temporal_patch_size") or 1
    patch_params = in_chans * temporal * patch * patch * hidden

    merge = _get_config_int(vision_config, "spatial_merge_size") or 1
    merged_dim = hidden * merge * merge
    out_hidden = _get_config_int(vision_config, "out_hidden_size")
    if not out_hidden or out_hidden <= 0:
        text_cfg = _get_config_value(pretrained_config, "text_config") or (
            pretrained_config
        )
        out_hidden = _get_config_int(text_cfg, "hidden_size") or hidden
    projector_params = merged_dim * merged_dim + merged_dim * out_hidden

    dtype = (
        _get_config_value(vision_config, "dtype")
        or _get_config_value(vision_config, "torch_dtype")
        or _get_config_value(pretrained_config, "dtype")
        or _get_config_value(pretrained_config, "torch_dtype")
        or "bfloat16"
    )
    return int(
        (block_params + patch_params + projector_params) * _dtype_element_bytes(dtype)
    )


def _positive_config_int(config: Any, *keys: str) -> Optional[int]:
    for key in keys:
        value = _get_config_int(config, key)
        if value is not None and value > 0:
            return value
    return None


def _estimate_audio_encoder_weight_size_from_config(pretrained_config: Any) -> int:
    thinker_config = _get_config_value(pretrained_config, "thinker_config")
    audio_config = (
        _get_config_value(pretrained_config, "audio_config")
        or _get_config_value(pretrained_config, "audio_tower_config")
        or _get_config_value(thinker_config, "audio_config")
        or _get_config_value(thinker_config, "audio_tower_config")
    )
    if not audio_config:
        return 0

    layers = _positive_config_int(
        audio_config, "encoder_layers", "num_hidden_layers", "depth"
    )
    hidden = _positive_config_int(audio_config, "d_model", "hidden_size")
    if not layers or not hidden:
        return 0

    ffn = (
        _positive_config_int(audio_config, "encoder_ffn_dim", "intermediate_size")
        or 4 * hidden
    )
    act = str(
        _get_config_value(audio_config, "activation_function")
        or _get_config_value(audio_config, "hidden_act")
        or ""
    ).lower()
    mlp_matrices = 3 if any(k in act for k in ("silu", "swiglu", "geglu", "glu")) else 2
    block_params = layers * (4 * hidden * hidden + mlp_matrices * hidden * ffn)

    mel_bins = (
        _positive_config_int(audio_config, "num_mel_bins", "input_feat_size") or 128
    )
    conv_params = 3 * mel_bins * hidden + 3 * hidden * hidden
    text_cfg = (
        _get_config_value(pretrained_config, "text_config")
        or _get_config_value(thinker_config, "text_config")
        or thinker_config
        or pretrained_config
    )
    out_hidden = (
        _positive_config_int(audio_config, "output_dim")
        or _positive_config_int(text_cfg, "hidden_size")
        or hidden
    )
    proj_params = hidden * out_hidden
    dtype = (
        _get_config_value(audio_config, "dtype")
        or _get_config_value(audio_config, "torch_dtype")
        or _get_config_value(thinker_config, "dtype")
        or _get_config_value(thinker_config, "torch_dtype")
        or _get_config_value(pretrained_config, "dtype")
        or _get_config_value(pretrained_config, "torch_dtype")
        or "bfloat16"
    )
    return max(
        0,
        int((block_params + conv_params + proj_params) * _dtype_element_bytes(dtype)),
    )


def _estimate_encoder_weight_size_from_config(pretrained_config: Any) -> int:
    return _estimate_vision_encoder_weight_size_from_config(
        pretrained_config
    ) + _estimate_audio_encoder_weight_size_from_config(pretrained_config)


async def _estimate_encoder_weight_size(
    model: Model,
    token: Optional[str],
    workers: Optional[List[Worker]],
    pretrained_config: Any = None,
) -> int:
    # Imported lazily because lookup_table imports policies.utils at module load.
    from gpustack.policies.lookup_table import try_read_safetensors_tensors

    tensors, _ = await try_read_safetensors_tensors(
        model,
        ENCODER_TENSOR_PATTERN,
        token,
        workers,
        require_index=False,
    )
    size = _sum_safetensors_tensor_bytes(tensors)
    if size > 0:
        return size
    return _estimate_encoder_weight_size_from_config(pretrained_config)


async def _lookup_model_weight_size(
    model: Model,
    token: Optional[str],
    workers: Optional[List[Worker]],
    session: Optional[AsyncSession],
    timeout_in_seconds: int = 15,
) -> int:
    try:
        if (
            model.source == SourceEnum.HUGGING_FACE
            or model.source == SourceEnum.MODEL_SCOPE
        ):
            return _normalize_weight_size(
                await _get_remote_model_weight_size(
                    model, token, timeout_in_seconds, is_diffusion=False
                )
            )
        if model.source == SourceEnum.LOCAL_PATH:
            cached_size = await _get_cached_model_size(session, model)
            if cached_size:
                return _normalize_weight_size(cached_size)
            return _normalize_weight_size(
                await get_local_model_weight_size(
                    model.local_path, workers, is_diffusion=False
                )
            )
    except asyncio.TimeoutError:
        logger.warning(f"Timeout when getting weight size for model {model.name}")
    except Exception as e:
        logger.warning(f"Cannot get weight size for model {model.name}: {e}")
    return 0


async def _try_estimate_encoder_vram(
    model: Model,
    token: Optional[str],
    workers: Optional[List[Worker]],
    pretrained_config: Any = None,
) -> Optional[int]:
    if is_image_or_video_model(model):
        return None
    encoder_weight_size = _normalize_weight_size(
        await _estimate_encoder_weight_size(
            model, token, workers, pretrained_config=pretrained_config
        )
    )
    if encoder_weight_size > 0:
        return int(encoder_weight_size * 1.2) + 512 * 1024**2
    return None


async def estimate_model_vram(
    model: Model,
    token: Optional[str] = None,
    workers: Optional[List[Worker]] = None,
    session: Optional[AsyncSession] = None,
    offloaded_weights: int = 0,
    pretrained_config: Any = None,
) -> int:
    """
    Estimate the vram requirement in bytes heuristically.
    This is the minimum requirement to help us decide how many GPUs are needed for the model.
    If users explicitly set parameters like tp & pp, this estimation is not needed.

    Formula for diffusion image and video generation models:

        VRAM = WEIGHT_SIZE

    Formula for LLM models:

        VRAM = WEIGHT_SIZE * 1.2 + RESERVED_FOOTPRINT

    Formula for encoder-only models (falls back to ``pretrained_config`` when
    safetensors headers are unavailable):

        VRAM = ENCODER_WEIGHT_SIZE * 1.2 + 512 MiB

    Reference for the 20% overhead: https://blog.eleuther.ai/transformer-math/#total-inference-memory

    For example, using bfloat16,
    - 0.5B requires 3.1 GiB
    - 3B requires 8.9 GiB
    - 7B requires 19.0 GiB
    - 72B requires 164.5 GiB

    """
    env_vram_claim = get_vram_claim_from_model_env(model)
    if env_vram_claim is not None:
        # Use as a potential workaround if the empirical vram estimation is far beyond the expected value.
        return env_vram_claim

    encoder_only = is_encoder_only_model(model)
    cached_vram = _CACHED_ESTIMATE_VRAM.get()
    if (
        not encoder_only
        and cached_vram is not None
        and cached_vram[0] == getattr(model, "model_source_key", None)
        and cached_vram[1] > 0
    ):
        return cached_vram[1]

    if encoder_only:
        encoder_vram = await _try_estimate_encoder_vram(
            model, token, workers, pretrained_config=pretrained_config
        )
        if encoder_vram is not None:
            return encoder_vram

    weight_size = 0
    if is_image_or_video_model(model):
        try:
            return await estimate_diffusion_model_vram(model, token, workers, session)
        except asyncio.TimeoutError:
            logger.warning(f"Timeout when getting weight size for model {model.name}")
        except Exception as e:
            logger.warning(f"Cannot get weight size for model {model.name}: {e}")
    else:
        weight_size = await _lookup_model_weight_size(model, token, workers, session)

    # Reference: https://blog.eleuther.ai/transformer-math/#total-inference-memory
    if not 0 <= offloaded_weights <= weight_size:
        logger.warning(
            "Inconsistent lookup table size for model %s; keeping all weights in VRAM",
            model.name,
        )
        offloaded_weights = 0
    activation_overhead_factor = 1.2
    if model.categories and CategoryEnum.TEXT_TO_SPEECH in model.categories:
        # Emperical factor base on Qwen3-TTS
        activation_overhead_factor = 3

    # CUDA graphs can take additional 1~3 GiB memory
    # https://github.com/vllm-project/vllm/blob/v0.6.1/vllm/worker/model_runner.py#L1313
    # For non-LLM models like embedding, set a smaller overhead
    framework_overhead = 2 * 1024**3 if is_llm_model(model) else 512 * 1024**2

    lora_extra = 0
    if model.lora_list:
        try:
            lora_extra = await estimate_lora_weights_bytes(
                model, token, workers, session
            )
        except Exception as e:
            logger.warning(
                "LoRA VRAM estimation skipped for model %s: %s", model.name, e
            )

    return (
        int((weight_size - offloaded_weights + lora_extra) * activation_overhead_factor)
        + framework_overhead
    )


async def _estimate_local_diffusion_weight_size(
    model: Model,
    workers: Optional[List[Worker]],
    session: Optional[AsyncSession],
    timeout_in_seconds: int,
) -> int:
    cached_size = await _get_cached_model_size(session, model)
    if cached_size:
        return cached_size
    weight_size = 0
    try:
        weight_size = await asyncio.wait_for(
            get_local_model_weight_size(model.local_path, workers, is_diffusion=True),
            timeout=timeout_in_seconds,
        )
    except asyncio.TimeoutError:
        raise
    except Exception as e:
        logger.debug(
            "Local diffusion weight sizing failed for %s (%s); "
            "falling back to standard local weight sizing.",
            model.name,
            e,
        )
    if not weight_size and os.path.exists(model.local_path):
        weight_size = await asyncio.wait_for(
            get_local_model_weight_size(model.local_path, workers, is_diffusion=False),
            timeout=timeout_in_seconds,
        )
    return weight_size


async def estimate_diffusion_model_vram(
    model: Model,
    token: Optional[str] = None,
    workers: Optional[List[Worker]] = None,
    session: Optional[AsyncSession] = None,
) -> int:
    """Estimate VRAM weight size for image/video diffusion and hybrid models.

    Uses ``model_index.json`` component sizing when present and falls back to
    standard repository weight sizing for models without ``model_index.json``
    (such as hybrid AR+diffusion checkpoints like BAGEL).
    """
    env_vram_claim = get_vram_claim_from_model_env(model)
    if env_vram_claim is not None:
        return env_vram_claim
    weight_size = 0
    timeout_in_seconds = 15
    try:
        if (
            model.source == SourceEnum.HUGGING_FACE
            or model.source == SourceEnum.MODEL_SCOPE
        ):
            weight_size = await _get_remote_model_weight_size(
                model, token, timeout_in_seconds, is_diffusion=True
            )
        elif model.source == SourceEnum.LOCAL_PATH:
            weight_size = await _estimate_local_diffusion_weight_size(
                model, workers, session, timeout_in_seconds
            )
    except asyncio.TimeoutError:
        logger.warning(f"Timeout when getting weight size for model {model.name}")
    except Exception as e:
        logger.warning(f"Cannot get weight size for model {model.name}: {e}")

    return _normalize_weight_size(weight_size)


def get_worker_model_instances(
    all_model_instances: List[ModelInstance], worker: Worker
) -> List[ModelInstance]:
    """
    Get all model instances related to the worker, including:
    1. Model instances assigned to this worker (main worker)
    2. Model instances that use this worker as a subordinate worker in distributed inference
    """
    # Filter to get only the relevant instances:
    # 1. Instances assigned to this worker (main worker)
    # 2. Instances that use this worker as a subordinate worker
    relevant_instances = []
    for model_instance in all_model_instances:
        # Check if this is a main worker instance
        if model_instance.worker_id == worker.id:
            relevant_instances.append(model_instance)
        # Check if this worker is used as a subordinate worker
        elif (
            model_instance.distributed_servers
            and model_instance.distributed_servers.subordinate_workers
        ):
            for (
                subordinate_worker
            ) in model_instance.distributed_servers.subordinate_workers:
                if subordinate_worker.worker_id == worker.id:
                    relevant_instances.append(model_instance)
                    break

    return relevant_instances


class ListMessageBuilder:
    def __init__(self, messages: Optional[str | List[str]]):
        if not messages:
            self._messages = []
        self._messages = messages if isinstance(messages, list) else [messages]

    def append(self, message: str):
        self._messages.append(message)

    def extend(self, message: List[str]):
        self._messages.extend(message)

    def __str__(self) -> str:
        return "\n".join([f"- {line}" for line in self._messages])


def get_model_num_attention_heads(pretrained_config) -> Optional[int]:
    """
    Get the number of attention heads in the model.
    Priority: llm_config > text_config > root-level setting > thinker_config.text_config
    """

    num_attention_heads = None
    try:
        # Helper to get num_attention_heads from config
        def get_heads_from(cfg, key="num_attention_heads"):
            value = getattr(cfg, key, None)
            if isinstance(value, int) and value > 0:
                return value
            return None

        thinker_config = getattr(pretrained_config, "thinker_config", None)
        thinker_text_config = (
            getattr(thinker_config, "text_config", None) if thinker_config else None
        )

        configs_by_priority = [
            getattr(pretrained_config, "llm_config", None),
            getattr(pretrained_config, "text_config", None),
            pretrained_config,
            thinker_text_config,
        ]

        for config in configs_by_priority:
            if not config:
                continue
            heads = get_heads_from(config)
            if heads is not None:
                num_attention_heads = heads
                break

    except Exception as e:
        logger.warning(f"Cannot get num_attention_heads: {e}")

    return num_attention_heads


def _get_config_value(config: Any, key: str) -> Any:
    if config is None:
        return None
    if isinstance(config, dict):
        return config.get(key)
    return getattr(config, key, None)


def _get_config_int(config: Any, key: str) -> Optional[int]:
    value = _get_config_value(config, key)
    if type(value) is int:
        return value
    return None


def get_model_vision_num_attention_heads(pretrained_config: Any) -> Optional[int]:
    """
    Get total vision attention heads used for TP divisibility check.

    Priority for raw heads: num_attention_heads > num_heads.
    The final value is:
        total_vision_heads = raw_heads + max(num_dummy_heads, 0)
    """
    try:
        vision_config = _get_config_value(pretrained_config, "vision_config")
        if not vision_config:
            return None

        num_heads = _get_config_int(vision_config, "num_attention_heads")
        if num_heads is None:
            num_heads = _get_config_int(vision_config, "num_heads")
        if num_heads is None or num_heads <= 0:
            return None

        num_dummy_heads = _get_config_int(vision_config, "num_dummy_heads") or 0
        return num_heads + max(num_dummy_heads, 0)
    except Exception as e:
        logger.warning(f"Cannot get vision num_attention_heads: {e}")
        return None


async def get_local_model_weight_size(
    local_path: str,
    workers: Optional[List[Worker]] = None,
    is_diffusion: bool = False,
) -> int:
    """
    Get the local model weight size in bytes.

    If the model exists locally (on the server), calculate it locally.
    Otherwise, if workers are provided, check if the model exists on any worker and get the size from there.

    Args:
        local_path: Path to the model directory
        workers: Optional list of workers to check
        is_diffusion: Whether this is a diffusion model (default: False)

    Returns:
        Total size in bytes
    """
    sizes = _MODEL_WEIGHT_SIZES.get()
    cache_key = (
        (SourceEnum.LOCAL_PATH, local_path, is_diffusion) if local_path else None
    )
    if sizes is not None and cache_key and cache_key in sizes:
        return sizes[cache_key]

    if os.path.exists(local_path):
        if not os.path.isdir(local_path):
            raise NotADirectoryError(
                f"The specified path '{local_path}' is not a directory."
            )
        try:
            # Use utility function to calculate size
            return _store_weight_size(
                cache_key, calculate_local_model_weight_size(local_path, is_diffusion)
            )
        except Exception as e:
            logger.error(f"Failed to calculate size locally for {local_path}: {e}")
            raise e

    if not workers:
        raise FileNotFoundError(f"The specified path '{local_path}' does not exist.")

    logger.info(f"Probing model weight size across {len(workers)} workers")
    async with WorkerFilesystemClient() as fs_client:

        async def try_get_size_from_worker(worker: Worker) -> Optional[int]:
            """Try to get model weight size from a single worker."""
            try:
                size = await fs_client.get_model_weight_size(worker, local_path)
                if isinstance(size, int):
                    logger.info(
                        f"Successfully got model weight size from worker {worker.id}: {size} bytes"
                    )
                    return size
                return None
            except Exception as e:
                logger.debug(
                    f"Failed to get model weight size from worker {worker.id}: {e}"
                )
                return None

        result = await probe_workers_until_first(
            workers,
            try_get_size_from_worker,
            lambda r: r is not None,
        )
        if result is not None:
            return _store_weight_size(cache_key, result)

    raise FileNotFoundError(
        f"No worker returned a model weight size for '{local_path}'."
    )


def group_worker_gpu_by_memory(
    workers: List[Worker],
    resource_view: ResourceView,
    ram_claim: int = 0,
    gpu_type: Optional[str] = None,
    min_allocatable_ratio: float = 0,
) -> List[List[WorkerGPUInfo]]:
    """
    Group GPU devices from multiple workers by allocatable memory size with the constraint
    that the minimum allocatable GPU memory in each group should not be less than 0.9 times
    the allocatable memory of other GPUs in the same group.

    Args:
        resource_view: Resource view for this scheduling pass
        workers: List of workers containing GPU devices
        ram_claim: RAM claim in bytes to filter out workers that do not have enough RAM
        min_allocatable_ratio: Leave out GPUs whose allocatable share of total VRAM is
            below this. They are dropped before grouping, so an unusable GPU never
            decides which of the others belong together.

    Returns:
        List of GPU device groups, where each group is a list of WorkerGPUInfo objects
        containing worker information and GPU device details

    Example:
        If we have GPUs from different workers with allocatable memory [8GB, 8.5GB, 16GB, 16.5GB, 32GB],
        they might be grouped as:
        - Group 1: [WorkerGPUInfo(worker1, gpu1, 8GB), WorkerGPUInfo(worker2, gpu2, 8.5GB)]
        - Group 2: [WorkerGPUInfo(worker1, gpu3, 16GB), WorkerGPUInfo(worker3, gpu1, 16.5GB)]
        - Group 3: [WorkerGPUInfo(worker2, gpu4, 32GB)]
    """
    if not workers:
        return []

    # Collect all GPU devices with their worker information and allocatable VRAM
    worker_gpu_infos = []

    for worker in workers:
        if not worker.status or not worker.status.gpu_devices:
            continue

        # Get allocatable resources for this worker
        allocatable = resource_view.allocatable(worker, gpu_type)

        if ram_not_enough(ram_claim, allocatable):
            continue

        for gpu_device in worker.status.gpu_devices:
            if gpu_device.index is None:
                continue
            if not gpu_device.memory or gpu_device.memory.total == 0:
                continue

            # Get allocatable VRAM for this specific GPU
            gpu_index = gpu_device.index
            allocatable_vram = allocatable.vram.get(gpu_index, 0)

            # Only include GPUs with positive allocatable VRAM
            if (
                allocatable_vram > 0
                and allocatable_vram / gpu_device.memory.total >= min_allocatable_ratio
            ):
                worker_gpu_info = WorkerGPUInfo(
                    worker_id=worker.id,
                    worker_name=worker.name,
                    gpu_device=gpu_device,
                    allocatable_vram=allocatable_vram,
                )
                worker_gpu_infos.append(worker_gpu_info)

    if not worker_gpu_infos:
        return []

    # Sort GPUs by allocatable VRAM size (ascending order)
    sorted_worker_gpu_infos = sorted(
        worker_gpu_infos, key=lambda info: info.allocatable_vram
    )

    groups = []
    current_group = []

    for worker_gpu_info in sorted_worker_gpu_infos:
        if not current_group:
            # Start a new group
            current_group = [worker_gpu_info]
        else:
            # Check if this GPU can be added to the current group
            min_allocatable_vram = current_group[
                0
            ].allocatable_vram  # First GPU has minimum allocatable VRAM
            current_allocatable_vram = worker_gpu_info.allocatable_vram

            # Check if min_allocatable_vram >= current_allocatable_vram * 0.9
            # This ensures the minimum allocatable VRAM is not less than 0.9 times any other allocatable VRAM in the group
            if min_allocatable_vram >= current_allocatable_vram * 0.9:
                current_group.append(worker_gpu_info)
            else:
                # Cannot add to current group, start a new group
                groups.append(current_group)
                current_group = [worker_gpu_info]

    # Add the last group
    if current_group:
        groups.append(current_group)

    return groups


def ram_not_enough(ram_claim: int, allocatable: Allocatable) -> bool:
    """
    Check if the allocatable RAM is not enough for the claimed RAM.
    """
    if ram_claim <= 0:
        return False
    return allocatable.ram < ram_claim


def get_model_ram_claim(model: Model, offloaded_ram: int = 0) -> int:
    """
    Get the RAM requirement for the model in bytes.

    A user declaration overrides the per-worker estimate. Otherwise, CPU weights
    and a LOCAL extended KV cache both reserve host RAM.
    """
    declared_ram = get_ram_claim_from_model_env(model)
    if declared_ram is not None:
        return declared_ram
    extended_kv_cache = model.extended_kv_cache
    if (
        extended_kv_cache
        and extended_kv_cache.is_local()
        and extended_kv_cache.ram_size
        and extended_kv_cache.ram_size > 0
    ):
        # The in-process cache lives in the engine's own address space, so
        # the deployment claims it. Shared mode claims nothing: the cache
        # is the cache server's, sized by the service's own capacity.
        return offloaded_ram + extended_kv_cache.ram_size * 1024**3
    return offloaded_ram


def get_computed_ram_claim(
    model: Model,
    vram_claim: Dict[int, int],
    static_ram: Optional[int] = None,
    *,
    offloaded_ram: int = 0,
) -> Optional[int]:
    """
    Get the computed RAM claim for the model based on the provided model and vram_claim.
    The priority is as follows:
    1. If static_ram is provided, use it.
    2. If GPUSTACK_MODEL_RAM_CLAIM is set, use the declared per-worker total.
    3. Add offloaded weights to the LOCAL extended KV cache's size, or its
       RAM ratio multiplied by the total VRAM reservation.
    4. If no host memory is required, return None.

    Only the in-process mode claims here. A deployment attached to a cache
    service holds no CPU cache of its own — the worker skips the sizing
    entirely and the cache lives in the cache server's container, under the
    service's own capacity — so claiming for it would reserve host RAM
    nothing uses, once per attached deployment.
    """
    if static_ram:
        return static_ram

    declared_ram = get_ram_claim_from_model_env(model)
    if declared_ram is not None:
        return declared_ram

    ext = model.extended_kv_cache
    if not ext or not ext.is_local():
        return offloaded_ram or None

    claim = None
    # static ram size
    if ext.ram_size and ext.ram_size > 0:
        claim = ext.ram_size * 1024**3

    # ram ratio to vram
    elif ext.ram_ratio and ext.ram_ratio > 0 and vram_claim:
        total_vram_claim = sum(vram_claim.values())
        claim = int(total_vram_claim * ext.ram_ratio)

    return (claim or 0) + offloaded_ram if claim is not None or offloaded_ram else None


def sort_workers_by_gpu_count(workers: List[Worker]):
    """
    Sort workers by the number of GPUs.
    """
    workers.sort(
        key=lambda worker: (
            len(worker.status.gpu_devices)
            if worker.status and worker.status.gpu_devices
            else 0
        ),
        reverse=True,
    )


def sort_gpu_indexes_by_allocatable_rate(
    worker: Worker, allocatable: dict, gpu_type: Optional[str] = None
) -> List[int]:
    """
    Sort GPU indexes of a worker by allocatable VRAM rate (allocatable_vram / total_vram), ascending.
    """
    allocatable_rate = {
        gpu.index: (
            allocatable.get(gpu.index, 0) / gpu.memory.total
            if gpu.memory
            and gpu.memory.total
            and (gpu_type is None or gpu.type == gpu_type)
            else 0
        )
        for gpu in worker.status.gpu_devices
    }

    # return a list of gpu indexes sorted by allocatable rate in ascending order
    return sorted(allocatable_rate, key=lambda idx: allocatable_rate[idx], reverse=True)


def sort_selected_workers_by_gpu_type_and_resource(
    workers: List[Worker],
    selected_gpu_indexes_by_gpu_type_and_worker: Dict[str, Dict[str, List[int]]],
    get_worker_allocatable_resource: Callable[[Worker, Optional[str]], Allocatable],
) -> Dict[str, List[Worker]]:
    """
    Filter and sort selected workers by their GPU resource availability.

    This function selects workers whose names are in `selected_gpu_workers`,
    then sorts their GPU devices by allocatable VRAM rate (ascending),
    and finally sorts the workers by the number of GPUs (descending).
    """
    selected_workers_by_gpu_type = {
        gpu_type: [] for gpu_type in selected_gpu_indexes_by_gpu_type_and_worker.keys()
    }
    selected_gpu_types = list(selected_gpu_indexes_by_gpu_type_and_worker.keys())
    for gpu_type in selected_gpu_types:
        for worker in workers:
            # Skip invalid
            selected_gpu_indexes = selected_gpu_indexes_by_gpu_type_and_worker.get(
                gpu_type, {}
            ).get(worker.name)
            if (
                not worker.status
                or not worker.status.gpu_devices
                or not selected_gpu_indexes
            ):
                continue

            # Sort selected GPUs by allocatable rate
            allocatable = get_worker_allocatable_resource(worker, gpu_type)
            sorted_gpu_indexes = [
                idx
                for idx in sort_gpu_indexes_by_allocatable_rate(
                    worker, allocatable.vram
                )
                if idx in selected_gpu_indexes
            ]
            sorted_gpus = [
                gpu
                for idx in sorted_gpu_indexes
                for gpu in worker.status.gpu_devices
                if gpu.index == idx and (gpu_type is None or gpu.type == gpu_type)
            ]

            # Create a copy of the worker with sorted GPUs
            w = worker.model_copy(deep=True)
            w.status.gpu_devices = sorted_gpus
            selected_workers_by_gpu_type[gpu_type].append(w)

    # Sort workers by GPU count
    for gpu_type in selected_workers_by_gpu_type:
        sort_workers_by_gpu_count(selected_workers_by_gpu_type[gpu_type])
    return selected_workers_by_gpu_type
