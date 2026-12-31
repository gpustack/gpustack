import argparse
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import dataclasses
import json
from enum import Enum
import logging
import os
import subprocess
from dataclasses import dataclass
import time
from typing import List, Optional, Dict, Tuple, Any, Iterator
from dataclasses_json import dataclass_json

from gpustack.client.worker_filesystem_client import (
    WorkerFilesystemClient,
    probe_workers_until_first,
)
from gpustack.config.config import get_global_config
from gpustack.policies.worker_filters.cluster_filter import ClusterFilter
from gpustack.policies.worker_filters.gpu_matching_filter import GPUMatchingFilter
from gpustack.policies.worker_filters.label_matching_filter import LabelMatchingFilter
from gpustack.policies.worker_filters.local_path_filter import LocalPathFilter
from gpustack.scheduler.metadata_errors import gguf_parser_error
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    SourceEnum,
    get_backend,
    get_mmproj_filename,
    CategoryEnum,
    is_audio_model,
    require_backend_family,
)
from gpustack.schemas.workers import Worker
from gpustack.utils.compat_importlib import pkg_resources
from gpustack.utils.command import flatten_to_argv, rewrite_value_bool_flags
from gpustack.utils.convert import parse_duration, safe_int
from gpustack.utils.envs import should_skip_model_evaluation
from gpustack.utils.hub import (
    filter_filename,
    list_repo,
    match_hugging_face_files,
    match_model_scope_file_paths,
    get_pretrained_config,
    get_diffusers_model_index,
    read_repo_file_content,
    sum_diffusion_component_weight_sizes,
    sum_weight_file_sizes,
)
from gpustack.utils.model_config import safe_pretrained_config_from_dict
from gpustack.utils.path_security import PathSecurityError, resolve_safe_path
from gpustack.utils import platform
from gpustack.utils.diffusion import normalize_diffusers_model_index

logger = logging.getLogger(__name__)
fetch_file_timeout_in_seconds = 15
_DIFFUSERS_INDEX_TIMEOUT_SECONDS = fetch_file_timeout_in_seconds


class GPUOffloadEnum(str, Enum):
    Full = "full"
    Partial = "partial"
    Disable = "disable"


@dataclass_json
@dataclass
class LayerMemoryEstimate:
    uma: int
    nonuma: int
    handleLayers: Optional[int] = None


@dataclass_json
@dataclass
class MemoryEstimate:
    fullOffloaded: bool
    ram: LayerMemoryEstimate
    vrams: List[LayerMemoryEstimate]
    offloadLayers: Optional[int] = None  # Not available for diffusion models

    def to_log_string(self) -> str:
        vram_strings = ', '.join(
            [
                f"(uma:{vram.uma}, non-uma:{vram.nonuma}, layers:{vram.handleLayers})"
                for vram in self.vrams
            ]
        )
        return (
            f"layers: {self.offloadLayers}, "
            f"{'full offloaded, ' if self.fullOffloaded else ''}"
            f"ram: (uma:{self.ram.uma}, non-uma:{self.ram.nonuma}, layers:{self.ram.handleLayers}), "
            f"vrams: [{vram_strings}]"
        )


@dataclass_json
@dataclass
class Estimate:
    items: List[MemoryEstimate]
    architecture: str
    embeddingOnly: bool = False
    imageOnly: bool = False
    distributable: bool = False
    reranking: bool = False
    decision: bool = False
    contextSize: Optional[int] = None


@dataclass_json
@dataclass
class Architecture:
    # Describe the model architecture,
    # value from "model", "projector", "adapter" and so on.
    type: Optional[str] = "model"
    # Describe the model architecture name.
    architecture: Optional[str] = None
    # Describe the clip's projector type,
    # only used when type is "projector".
    clipProjectorType: Optional[str] = None
    # Describe the adapter type,
    # only used when type is "adapter".
    adapterType: Optional[str] = None
    # Describe the diffusion model architecture,
    # only used when type is "diffusion".
    diffusionArchitecture: Optional[str] = None
    # Describe the conditioners of the diffusion model,
    # only used when type is "diffusion".
    diffusionConditioners: Optional[List[Dict]] = None
    # Describe the autoencoder of the diffusion model,
    # only used when type is "diffusion".
    diffusionAutoencoder: Optional[Dict] = None

    def is_deployable(self) -> bool:
        """
        Check if the model is deployable.
        Returns:
            bool: True if the model is deployable, False otherwise.
        """

        if self.type in ["projector", "adapter"] and not self.architecture:
            return False

        if self.architecture == "diffusion":
            return bool(self.diffusionConditioners and self.diffusionAutoencoder)

        return True

    def __str__(self) -> str:
        """
        Get a string representation of the architecture.
        """

        if self.type == "projector":
            return f"projector({self.clipProjectorType})"
        elif self.type == "adapter":
            return f"adapter({self.adapterType})"
        else:
            if self.architecture == "diffusion":
                return f"diffusion model({self.diffusionArchitecture})"
            else:
                return f"model({self.architecture})"


@dataclass_json
@dataclass
class GGUFParserOutput:
    estimate: Estimate
    architecture: Optional[Architecture] = None


@dataclass
class ModelResourceClaim:
    model: Model
    resource_claim_estimate: Estimate
    resource_architecture: Optional[Architecture] = None

    # overwrite the hash to use in uniquequeue
    def __hash__(self):
        if self.model.id and self.model.updated_at:
            return hash((self.model.id, self.model.updated_at))
        return hash(self.model.model_source_index)

    def __eq__(self, other):
        if isinstance(other, ModelResourceClaim):
            return self.__hash__() == other.model.__hash__()
        return False


def _get_empty_estimate(n_gpu: int = 1) -> Tuple[Estimate, Architecture]:
    empty_layer_memory_estimate = LayerMemoryEstimate(
        uma=0, nonuma=0, handleLayers=None
    )
    memory_estimate = MemoryEstimate(
        offloadLayers=999,
        fullOffloaded=True,
        ram=empty_layer_memory_estimate,
        vrams=[empty_layer_memory_estimate for _ in range(n_gpu)],
    )
    e = Estimate(
        items=[memory_estimate],
        contextSize=0,
        architecture="",
        embeddingOnly=False,
        imageOnly=False,
        distributable=False,
        reranking=False,
    )
    a = Architecture()
    return e, a


def _gguf_parser_env(model: Model) -> dict:
    env = os.environ.copy()
    if model.source == SourceEnum.HUGGING_FACE:
        global_config = get_global_config()
        if global_config.huggingface_token:
            env["HF_TOKEN"] = str(global_config.huggingface_token)
    return env


def _parse_draft_gpu_layers(value: str) -> int:
    if value == "auto":
        return -1
    if value == "all":
        return -2
    return int(value)


class NoExitArgumentParser(argparse.ArgumentParser):
    def _get_option_tuples(self, option_string):
        # Exact options have already matched. An unknown flag such as -cb is
        # a separate llama.cpp option, not a context size attached to -c.
        if (
            option_string.startswith(("-c", "-b"))
            and len(option_string) > 2
            and option_string[2].isalpha()
        ):
            return []
        return super()._get_option_tuples(option_string)

    def error(self, message):
        raise argparse.ArgumentError(None, message)

    def exit(self, status=0, message=None):
        if status != 0:
            raise argparse.ArgumentError(None, message or "Unknown error")
        # Ignore exit with status 0 (e.g., --help, --version)
        return


def _gguf_parameter_tokens(parameters: Optional[List[str]]) -> List[str]:
    """Match llama.cpp's long option spelling without changing argument values."""
    tokens = flatten_to_argv(parameters)
    for index, token in enumerate(tokens):
        if token.startswith("--"):
            key, sep, value = token.partition("=")
            tokens[index] = key.replace("_", "-") + sep + value
    return tokens


# llama.cpp takes a value for these boolean flags, e.g. "--flash-attn on|off|auto".
# Every spelling maps to the spelling that turns the flag off.
VALUE_TAKING_BOOL_FLAGS = {
    "--flash-attention": "--no-flash-attention",
    "--flash-attn": "--no-flash-attn",
    "--diffusion-fa": "--no-diffusion-fa",
    "-fa": "--no-flash-attn",
}


_GGUF_REMOTE_NETWORK_PROPERTIES = frozenset(
    {
        "header",
        "skip_dns_cache",
        "skip_proxy",
        "skip_range_download_detect",
        "skip_tls_verify",
    }
)


@dataclass
class GGUFParserCommandMutableParameters:
    # NB(thxCode): Partial options are not applied to backend, but to the parser.
    # We can receive these options from the backend advanced config.

    backend_version: Optional[str] = None

    # Estimate
    flash_attention: Optional[bool] = None
    main_gpu: Optional[int] = None
    parallel_size: int = 4
    platform_footprint: str = "150,500"
    # Estimate/LLaMACpp
    batch_size: Optional[int] = None
    cache_type_k: Optional[str] = None
    cache_type_v: Optional[str] = None
    ctx_size: int = 8192
    rope_freq_base: Optional[float] = None
    rope_freq_scale: Optional[float] = None
    rope_scale: Optional[float] = None
    rope_scaling: Optional[str] = None
    yarn_orig_ctx: Optional[int] = None
    override_tensor: Optional[List[str]] = None
    gpu_layers_draft: Optional[int] = None
    mmap: bool = False
    no_kv_offload: Optional[bool] = None
    split_mode: Optional[str] = None
    ubatch_size: Optional[int] = None
    visual_max_image_size: Optional[int] = None
    max_projected_cache: int = 10
    swa_full: bool = False
    # Estimate/StableDiffusionCpp
    image_autoencoder_tiling: bool = True
    image_batch_count: Optional[int] = None
    image_free_compute_memory_immediately: Optional[bool] = None
    image_height: Optional[int] = None
    image_no_autoencoder_offload: Optional[bool] = None
    image_no_conditioner_offload: Optional[bool] = None
    image_no_control_net_offload: Optional[bool] = None
    image_width: Optional[int] = None
    # Load
    cache_expiration: str = "0"
    skip_cache: Optional[bool] = None
    skip_dns_cache: Optional[bool] = None
    skip_proxy: Optional[bool] = None
    skip_range_download_detect: Optional[bool] = None
    skip_tls_verify: Optional[bool] = None
    header: Optional[List[str]] = None

    def from_args(self, args: List[str]):
        parser = NoExitArgumentParser(exit_on_error=False, allow_abbrev=False)

        # Default any True arguments here,
        # so that they can be set to False later.
        parser.set_defaults(image_autoencoder_tiling=True)

        # Estimate
        parser.add_argument(
            "--flash-attention",
            "--flash-attn",
            "--diffusion-fa",
            "-fa",
            type=bool,
            action=argparse.BooleanOptionalAction,  # generated "--no-flash-attention", "--no-flash-attn", "--no-diffusion-fa"
            required=False,
        )
        parser.add_argument(
            "--main-gpu",
            "-mg",
            type=int,
            required=False,
        )
        parser.add_argument(
            "--parallel-size",
            "--parallel",
            "-np",
            type=int,
            required=False,
        )
        parser.add_argument(
            "--platform-footprint",
            type=str,
            required=False,
        )
        # Estimate/LLaMACpp
        parser.add_argument(
            "--batch-size",
            "-b",
            type=int,
            required=False,
        )
        parser.add_argument(
            "--cache-type-k",
            "-ctk",
            type=str,
            required=False,
        )
        parser.add_argument(
            "--cache-type-v",
            "-ctv",
            type=str,
            required=False,
        )
        parser.add_argument(
            "--ctx-size",
            "-c",
            type=int,
            required=False,
        )
        parser.add_argument("--kv-unified-per-slot", type=int, default=0)
        parser.add_argument(
            "--rope-freq-base",
            type=float,
            required=False,
        )
        parser.add_argument(
            "--rope-freq-scale",
            type=float,
            required=False,
        )
        parser.add_argument(
            "--rope-scale",
            type=float,
            required=False,
        )
        parser.add_argument(
            "--rope-scaling",
            type=str,
            required=False,
        )
        parser.add_argument(
            "--yarn-orig-ctx",
            type=int,
            required=False,
        )
        parser.add_argument(
            "--override-tensor",
            "-ot",
            action='append',
            required=False,
        )
        parser.add_argument(
            "--gpu-layers-draft",
            "--n-gpu-layers-draft",
            "--spec-draft-ngl",
            "-ngld",
            type=_parse_draft_gpu_layers,
            required=False,
        )
        parser.add_argument(
            "--mmap",
            type=bool,
            action=argparse.BooleanOptionalAction,  # generated "--no-mmap"
            required=False,
        )
        parser.add_argument(
            "--no-kv-offload",
            "-nkvo",
            action='store_true',
            required=False,
        )
        parser.add_argument(
            "--kv-offload",
            "-kvo",
            dest="no_kv_offload",
            action='store_false',
            default=False,
        )
        parser.add_argument(
            "--split-mode",
            "-sm",
            type=str,
            required=False,
        )
        parser.add_argument(
            "--ubatch-size",
            "-ub",
            type=int,
            required=False,
        )
        parser.add_argument(
            "--visual-max-image-size",
            type=int,
            required=False,
        )
        parser.add_argument(
            "--max-projected-cache",
            "--visual-max-image-cache",
            type=int,
            required=False,
        )
        parser.add_argument(
            "--swa-full",
            action='store_true',
            required=False,
        )
        # Estimate/StableDiffusionCpp
        parser.add_argument(
            "--image-autoencoder-tiling",
            "--image-vae-tiling",
            "--vae-tiling",
            action='store_true',
            dest="image_autoencoder_tiling",
            required=False,
        )
        parser.add_argument(
            "--image-no-autoencoder-tiling",
            "--image-no-vae-tiling",
            action='store_false',
            dest="image_autoencoder_tiling",
            required=False,
        )
        parser.add_argument(
            "--image-batch-count",
            "--batch-count",
            "--image-max-batch",
            type=int,
            required=False,
        )
        parser.add_argument(
            "--image-free-compute-memory-immediately",
            action='store_true',
            required=False,
        )
        parser.add_argument(
            "--image-height",
            "--height",
            "--image-max-height",
            type=int,
            required=False,
        )
        parser.add_argument(
            "--image-no-autoencoder-offload",
            "--vae-on-cpu",
            "--image-no-vae-model-offload",
            action='store_true',
            required=False,
        )
        parser.add_argument(
            "--image-no-conditioner-offload",
            "--clip-on-cpu",
            "--image-no-text-encoder-model-offload",
            action='store_true',
            required=False,
        )
        parser.add_argument(
            "--image-no-control-net-offload",
            "--control-net-cpu",
            "--image-no-control-net-model-offload",
            action='store_true',
            required=False,
        )
        parser.add_argument(
            "--image-width",
            "--width",
            "--image-max-width",
            type=int,
            required=False,
        )
        # Load
        parser.add_argument(
            "--cache-expiration",
            type=str,
            required=False,
        )
        parser.add_argument(
            "--skip-cache",
            action='store_true',
            required=False,
        )
        parser.add_argument(
            "--skip-dns-cache",
            action='store_true',
            required=False,
        )
        parser.add_argument(
            "--skip-proxy",
            action='store_true',
            required=False,
        )
        parser.add_argument(
            "--skip-range-download-detect",
            action='store_true',
            required=False,
        )
        parser.add_argument(
            "--skip-tls-verify",
            action='store_true',
            required=False,
        )
        parser.add_argument(
            "--header",
            action='append',
            required=False,
        )

        slogger = logger.getChild("gguf_parser_command")

        try:
            # The backend parameters are an argv, but each entry may hold more
            # than one token, e.g. "--flash-attn on". Flatten them first, then
            # fold the value of the flags that llama.cpp spells with a value
            # into the flag spelling, so that the parser reads what the user
            # asked for.
            argv, unrecognized = rewrite_value_bool_flags(
                _gguf_parameter_tokens(args), VALUE_TAKING_BOOL_FLAGS
            )
            for value in unrecognized:
                slogger.warning(f"Ignored an unsupported boolean flag value: {value}")

            args_parsed, _ = parser.parse_known_args(args=argv)
            # llama-server resolves negative parallel counts to the default
            # before sizing the shared context pool.
            if args_parsed.parallel_size is not None and args_parsed.parallel_size < 0:
                args_parsed.parallel_size = None
            for attr_name in [attr.name for attr in dataclasses.fields(self.__class__)]:
                try:
                    attr_value = getattr(args_parsed, attr_name, None)
                    if attr_value is not None:
                        try:
                            setattr(self, attr_name, attr_value)
                        except ValueError as e:
                            slogger.warning(
                                f"Failed to receive mutable parameter {attr_name}: {e}"
                            )
                except AttributeError:
                    # If reach here, that means the field is an internal property,
                    # which would not register in the argument parser.
                    pass

            # llama-server sizes the shared pool only when -c is absent.
            # An explicit -c 0 requests the model's full context.
            if args_parsed.ctx_size is None and args_parsed.kv_unified_per_slot > 0:
                self.ctx_size = self.parallel_size * args_parsed.kv_unified_per_slot

            # llama.cpp uses the logical batch (default 2048) for -ub 0,
            # while gguf-parser ignores zero and defaults to 512.
            if self.ubatch_size == 0:
                self.ubatch_size = (
                    self.batch_size if self.batch_size is not None else 2048
                )
        except Exception as e:
            slogger.warning(f"Failed to parse mutable parameters: {e}")

        # gguf-parser rejects -1 (llama.cpp "auto"), which needs the host
        # devices to resolve, so the draft model keeps the default estimate.
        if self.gpu_layers_draft == -1:
            self.gpu_layers_draft = None

    def extend_command(
        self, command: List[str], *, include_remote_network_flags: bool = True
    ):
        skipped_properties = {
            "backend_version",
        }
        if not include_remote_network_flags:
            skipped_properties |= _GGUF_REMOTE_NETWORK_PROPERTIES

        for attr_name in [attr.name for attr in dataclasses.fields(self.__class__)]:
            if attr_name in skipped_properties:
                # Skip internal or disallowed properties.
                continue

            attr_value = getattr(self, attr_name, None)
            if attr_value is not None:
                if isinstance(attr_value, bool):
                    command.append(
                        f"--{attr_name.replace('_', '-')}={'true' if attr_value else 'false'}"
                    )
                elif isinstance(attr_value, int):
                    command.append(f"--{attr_name.replace('_', '-')}={str(attr_value)}")
                elif isinstance(attr_value, list):
                    for sv in attr_value:
                        command.append(f"--{attr_name.replace('_', '-')}={str(sv)}")
                else:
                    command.append(f"--{attr_name.replace('_', '-')}={str(attr_value)}")


async def _gguf_parser_command(
    model: Model, offload: GPUOffloadEnum = GPUOffloadEnum.Full, **kwargs
):
    bin_path = pkg_resources.files("gpustack.third_party.bin.gguf-parser").joinpath(
        "gguf-parser" + (".exe" if platform.system() == "windows" else "")
    )

    # Preset the command with immutable arguments.
    command = [
        bin_path,
        "--skip-tokenizer",
        "--skip-metadata",
        "--json",
    ]

    # Extend the command with mutable arguments.
    params = GGUFParserCommandMutableParameters(backend_version=model.backend_version)
    params.from_args(model.backend_parameters)
    include_remote_network_flags = getattr(model, "source", None) in (
        SourceEnum.HUGGING_FACE,
        SourceEnum.MODEL_SCOPE,
    )
    params.extend_command(
        command, include_remote_network_flags=include_remote_network_flags
    )
    # Extend the command with controlled arguments.
    cache_dir = kwargs.get("cache_dir")
    if cache_dir:
        command.extend(["--cache-path", cache_dir])

    if offload == GPUOffloadEnum.Full:
        command.extend(["--gpu-layers", "-2"])
    elif offload == GPUOffloadEnum.Partial:
        command.extend(["--gpu-layers-step", "1"])
    elif offload == GPUOffloadEnum.Disable:
        command.extend(["--gpu-layers", "0"])

    tensor_split = kwargs.get("tensor_split")
    if tensor_split:
        if all(i < 1024 * 1024 for i in tensor_split):
            # user provided
            tensor_split_str = ",".join([str(i) for i in tensor_split])
        else:
            # computed by the system, convert to MiB to prevent overflow
            tensor_split_str = ",".join(
                [str(int(i / (1024 * 1024))) for i in tensor_split]
            )
        command.extend(["--tensor-split", tensor_split_str])

    rpc = kwargs.get("rpc")
    if rpc:
        rpc_str = ",".join([v for v in rpc])
        command.extend(["--rpc", rpc_str])
    source_args = await _gguf_parser_command_args_from_source(
        model, cache_expiration=params.cache_expiration, **kwargs
    )
    command.extend(source_args)

    return command


async def _try_parse_on_workers(
    model: Model,
    workers: List[Worker],
    offload: GPUOffloadEnum,
    **kwargs,
) -> ModelResourceClaim:
    """
    Try to parse GGUF on specified workers concurrently.

    Returns:
        ModelResourceClaim from the first worker that succeeds.

    Raises:
        ValueError: If no workers are given, or every worker fails (with per-worker details).
    """
    if not workers:
        raise ValueError(
            f"No workers are available to run gguf-parser for model '{model.name}'."
        )

    # Prepare parameters once
    offload_str = offload.value  # "full", "partial", "disable"

    # Prepare override parameters (only pass necessary ones)
    parse_kwargs = {}
    for key in ("tensor_split", "rpc"):
        if key in kwargs:
            parse_kwargs[key] = kwargs[key]

    worker_errors: Dict[str, str] = {}

    async with WorkerFilesystemClient() as fs_client:

        async def try_parse_on_worker(worker: Worker) -> Optional[ModelResourceClaim]:
            """Try to parse GGUF on a single worker."""
            try:
                output_dict = await fs_client.parse_gguf(
                    worker,
                    model,
                    offload=offload_str,
                    **parse_kwargs,
                )
                claim = GGUFParserOutput.from_dict(output_dict)
                if offload == GPUOffloadEnum.Disable:
                    clear_vram_claim(claim)

                logger.info(
                    f"Successfully parsed GGUF on worker {worker.name} "
                    f"for model {model.name}"
                )
                return ModelResourceClaim(
                    model=model,
                    resource_claim_estimate=claim.estimate,
                    resource_architecture=claim.architecture,
                )
            except Exception as e:
                error_msg = str(e)
                logger.info(
                    f"Failed to parse GGUF on worker {worker.name} for model "
                    f"{model.name}: {error_msg}"
                )
                worker_errors[worker.name] = error_msg
                return None

        result = await probe_workers_until_first(
            workers,
            try_parse_on_worker,
            lambda r: r is not None,
        )
        if result is not None:
            return result

    error_items = list(worker_errors.items())
    shown_errors = "; \n".join(f"{name}: {err}" for name, err in error_items[:3])
    if len(error_items) > 3:
        shown_errors += f" (+{len(error_items) - 3} more)"
    raise ValueError(
        f"Failed to run gguf-parser on all {len(workers)} available worker(s) "
        f"for model '{model.name}'.\n"
        f"Per-worker details:\n{shown_errors}"
    )


_CACHED_PRETRAINED_CONFIG: ContextVar[Optional[Tuple[Any, Any]]] = ContextVar(
    "_CACHED_PRETRAINED_CONFIG", default=None
)
_PRETRAINED_CONFIGS: ContextVar[Optional[Dict[Any, Any]]] = ContextVar(
    "_PRETRAINED_CONFIGS", default=None
)


@contextmanager
def reuse_pretrained_configs(configs: Dict[Any, Any]) -> Iterator[None]:
    """Share successful model configuration reads during a group placement."""
    token = _PRETRAINED_CONFIGS.set(configs)
    try:
        yield
    finally:
        _PRETRAINED_CONFIGS.reset(token)


def _pretrained_config_cache_key(model: Model) -> Optional[Tuple[Any, str]]:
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
    return (source, identifier)


async def get_pretrained_config_with_workers(
    model: Model,
    workers: Optional[List[Worker]] = None,
    trust_remote_code: bool = False,
    *,
    backend_family: Optional[str] = None,
    allow_missing_worker_config: bool = False,
) -> Optional[Any]:
    """
    Unified async entry point for getting pretrained config.

    Handles all model sources with appropriate fallback strategies:
    - For LOCAL_PATH model which is not available locally, get from workers
    - For others, read JSON metadata using installed configuration classes

    Args:
        model: Model to get config for
        workers: Available workers (for LOCAL_PATH)
        trust_remote_code: Legacy option, ignored. Metadata never executes repository code.
        allow_missing_worker_config: Accept a confirmed absence on every matching worker.

    Returns:
        PretrainedConfig object or None

    Raises:
        ValueError: If config is required but cannot be loaded
    """
    cached = _CACHED_PRETRAINED_CONFIG.get()
    if (
        cached is not None
        and cached[0] == getattr(model, "model_source_key", None)
        and cached[1] is not None
    ):
        return cached[1]

    pretrained_config = None
    timeout_in_seconds = 15
    configs = _PRETRAINED_CONFIGS.get()
    cache_key = _pretrained_config_cache_key(model)
    if configs is not None and cache_key and cache_key in configs:
        return configs[cache_key]

    try:
        if model.source == SourceEnum.LOCAL_PATH and not os.path.exists(
            model.local_path
        ):
            logger.info(
                f"Model path '{model.local_path}' does not exist in server node. Trying workers..."
            )
            pretrained_config = await get_pretrained_config_from_workers(
                model,
                workers,
                backend_family=backend_family,
                missing_ok=allow_missing_worker_config,
            )
        else:
            logger.info(f"Trying to get pretrained config from {model.source}")
            pretrained_config = await asyncio.wait_for(
                asyncio.to_thread(get_pretrained_config, model),
                timeout=timeout_in_seconds,
            )
        if configs is not None and cache_key and pretrained_config is not None:
            configs[cache_key] = pretrained_config
    except Exception as e:
        if should_fallback_load_config_json(e, model, backend_family=backend_family):
            config_dict = await asyncio.wait_for(
                asyncio.to_thread(
                    read_repo_file_content,
                    model,
                    "config.json",
                    token=get_global_config().huggingface_token,
                ),
                timeout=timeout_in_seconds,
            )
            if config_dict:
                pretrained_config = safe_pretrained_config_from_dict(config_dict)
                if configs is not None and cache_key and pretrained_config is not None:
                    configs[cache_key] = pretrained_config
                return pretrained_config

            # If config_dict is None for LOCAL_PATH, provide a clearer error message
            if model.source == SourceEnum.LOCAL_PATH:
                raise ValueError(
                    f"Model path '{model.local_path}' does not exist or config.json is not found. "
                    f"Please ensure the model files are available at the specified path."
                )

        if getattr(
            model, "_deployment_skip_model_evaluation", False
        ) or should_skip_model_evaluation(model.env):
            return pretrained_config

        if model.categories and any(
            cat in model.categories
            for cat in [CategoryEnum.IMAGE, CategoryEnum.VIDEO, CategoryEnum.UNKNOWN]
        ):
            return pretrained_config

        raise e

    return pretrained_config


def should_fallback_load_config_json(
    e: Exception, model: Model, *, backend_family: Optional[str] = None
) -> bool:
    """
    Determine whether to fallback to loading config.json based on the exception and model.

    Args:
        e: The exception encountered during loading
        model: The model being processed
    Returns:
        bool: True if should fallback to loading config.json, False otherwise
    """

    # For LOCAL_PATH models, the path must be a valid directory
    if model.source == SourceEnum.LOCAL_PATH and not (
        model.local_path and os.path.isdir(model.local_path)
    ):
        return False

    if (
        require_backend_family(get_backend(model), backend_family)
    ) == BackendEnum.VLLM and is_audio_model(model):
        # TODO(michelia): Qwen3-ASR is currently supported by vLLM but not yet by Hugging Face Transformers.
        # Track upstream progress: https://github.com/huggingface/transformers/issues/43837
        return True

    # Retry direct JSON retrieval when configuration loading surfaces a
    # Transformers architecture/version diagnostic.
    msg = str(e).lower()
    if (
        "update transformers" in msg
        or "pip install --upgrade transformers" in msg
        or "does not recognize this architecture" in msg
        or "install transformers from source" in msg
    ):
        return True

    # Fallback for a custom runtime the user pinned, or import errors
    return (
        model.backend_version is not None
        or model.image_name is not None
        or isinstance(e, ImportError)
    )


async def get_diffusers_model_index_with_workers(
    model: Model,
    workers: Optional[List[Worker]] = None,
    *,
    backend_family: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return confirmed metadata or absence; raise when inspection is unavailable."""
    if model.source not in (
        SourceEnum.HUGGING_FACE,
        SourceEnum.MODEL_SCOPE,
        SourceEnum.LOCAL_PATH,
    ):
        return None
    try:
        data = await asyncio.wait_for(
            asyncio.to_thread(
                get_diffusers_model_index,
                model,
                token=get_global_config().huggingface_token,
            ),
            timeout=_DIFFUSERS_INDEX_TIMEOUT_SECONDS,
        )
        if data is None and model.source == SourceEnum.LOCAL_PATH:
            cluster_id = getattr(model, "cluster_id", None)
            workers = [
                worker
                for worker in (workers or [])
                if cluster_id is None or worker.cluster_id == cluster_id
            ]
            data = await asyncio.wait_for(
                read_local_path_file_from_workers(
                    model,
                    "model_index.json",
                    workers,
                    missing_ok=True,
                    backend_family=backend_family,
                ),
                timeout=_DIFFUSERS_INDEX_TIMEOUT_SECONDS,
            )
        return normalize_diffusers_model_index(data)
    except asyncio.TimeoutError as e:
        logger.warning(
            "Timed out inspecting Diffusers metadata for model %s (%s): %s",
            getattr(model, "id", None),
            model.readable_source,
            type(e).__name__,
        )
        raise
    except Exception as e:
        logger.warning(
            "Could not inspect Diffusers metadata for model %s (%s): %s",
            getattr(model, "id", None),
            model.readable_source,
            type(e).__name__,
        )
        raise


async def read_local_path_file_from_workers(  # noqa: C901
    model: Model,
    file_path: str,
    workers: List[Worker],
    *,
    backend_family: Optional[str] = None,
    missing_ok: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Read a file from LOCAL_PATH model by querying workers.

    Steps:
    1. Apply filters (cluster, GPU selector, label selector, local path) to reduce broadcast scope
    2. Broadcast to filtered workers

    Args:
        model: Model with source LOCAL_PATH
        file_path: Relative path to the file (e.g., "config.json", "model_index.json")
        workers: List of workers to query
        missing_ok: Return None only when every matching worker confirms absence.

    Returns:
        File content as dict if successful

    Raises:
        ValueError: If the file cannot be read from any worker, with per-worker diagnostic details.
    """
    if not workers:
        raise ValueError(
            f"No workers are available to read '{file_path}' for model '{model.name}'. "
        )

    # Build full file path
    fp = os.path.join(model.local_path, file_path)

    worker_errors: Dict[str, str] = {}
    missing_workers = set()

    # Step 1: Apply filters to reduce broadcast scope
    filtered_workers = workers
    filter_messages = []

    # Scope worker filesystem queries to the model's cluster
    if getattr(model, "cluster_id", None) is not None:
        cluster_filter = ClusterFilter(model)
        filtered_workers, cluster_messages = await cluster_filter.filter(
            filtered_workers
        )
        filter_messages.extend(cluster_messages)

    # Apply GPUMatchingFilter
    if model.gpu_selector:
        gpu_filter = GPUMatchingFilter(model)
        filtered_workers, gpu_messages = await gpu_filter.filter(filtered_workers)
        filter_messages.extend(gpu_messages)

    # Apply LabelMatchingFilter
    if model.worker_selector:
        label_filter = LabelMatchingFilter(model, backend_family=backend_family)
        filtered_workers, label_messages = await label_filter.filter(filtered_workers)
        filter_messages.extend(label_messages)

    # Apply LocalPathFilter for LOCAL_PATH models
    local_path_filter = LocalPathFilter(model)
    filtered_workers, local_path_messages = await local_path_filter.filter(
        filtered_workers
    )
    filter_messages.extend(local_path_messages)

    if filter_messages:
        for msg in filter_messages:
            logger.info(f"Worker filtering for {file_path} read: {msg}")

    # Step 2: Probe filtered workers in bounded batches with early stop
    if not filtered_workers:
        if filter_messages:
            shown = filter_messages[:3]
            suffix = (
                f" (+{len(filter_messages) - 3} more)"
                if len(filter_messages) > 3
                else ""
            )
            detail = "; ".join(shown) + suffix
        else:
            detail = "no workers matched the current filters"
        raise ValueError(
            f"No workers are available after filtering to read '{file_path}' "
            f"for model '{model.name}'. {detail}"
        )

    logger.info(
        f"Probing {file_path} across {len(filtered_workers)} filtered workers "
        f"(reduced from {len(workers)} total workers)"
    )
    async with WorkerFilesystemClient() as filesystem_client:

        async def try_read_from_worker(worker: Worker) -> Optional[Dict[str, Any]]:
            """Try to read file from a single worker."""
            try:
                logger.info(f"Trying to read {file_path} from worker {worker.name}")
                content = await filesystem_client.read_model_config(
                    worker, fp, missing_ok=missing_ok
                )
                if content or (missing_ok and content is not None):
                    logger.info(
                        f"Successfully read {file_path} from worker {worker.name}"
                    )
                    return content
                if missing_ok:
                    missing_workers.add(id(worker))
                worker_errors[worker.name] = "file not found or empty"
                return None
            except Exception as e:
                error_msg = str(e)
                logger.info(
                    f"Failed to read {file_path} from worker {worker.name}: {error_msg}"
                )
                worker_errors[worker.name] = error_msg
                return None

        result = await probe_workers_until_first(
            filtered_workers,
            try_read_from_worker,
            lambda r: bool(r) or (missing_ok and r is not None),
        )
        if result or (missing_ok and result is not None):
            return result

    if missing_ok and len(missing_workers) == len(filtered_workers):
        return None

    error_items = list(worker_errors.items())
    shown_errors = ";\n".join(f"{name}: {err}" for name, err in error_items[:3])
    if len(error_items) > 3:
        shown_errors += f" (+{len(error_items) - 3} more)"
    raise ValueError(
        f"Failed to read '{file_path}' from all {len(filtered_workers)} available "
        f"worker(s) for model '{model.name}'.\n"
        f"Per-worker details:\n{shown_errors}"
    )


async def get_pretrained_config_from_workers(
    model: Model,
    workers: List[Worker],
    *,
    backend_family: Optional[str] = None,
    missing_ok: bool = False,
) -> Optional[Any]:
    """
    Get pretrained config from remote workers for LOCAL_PATH models.

    Args:
        model: Model with source LOCAL_PATH
        workers: List of workers to query
        missing_ok: Return None if every matching worker reports a missing config.

    Returns:
        PretrainedConfig object if successful

    Raises:
        ValueError: If config.json cannot be read from any worker.
    """
    config_dict = await read_local_path_file_from_workers(
        model,
        "config.json",
        workers,
        backend_family=backend_family,
        missing_ok=missing_ok,
    )
    if missing_ok and config_dict is None:
        return None

    return safe_pretrained_config_from_dict(config_dict)


async def _calculate_from_workers(  # noqa: C901
    model: Model,
    workers: List[Worker],
    offload: GPUOffloadEnum,
    *,
    backend_family: Optional[str] = None,
    **kwargs,
) -> ModelResourceClaim:
    """
    Calculate model resource claim by running gguf-parser on a worker.

    Args:
        model: Model to calculate the resource claim for.
        workers: List of available workers.
        offload: GPU offload strategy.
        kwargs: Additional arguments to pass to the GGUF parser.

    Returns:
        ModelResourceClaim from the first worker that succeeds.

    Raises:
        ValueError: If no worker remains after filtering, or gguf-parser fails on every worker.
    """
    # Step 1: Apply worker filters before broadcasting
    filtered_workers = workers
    filter_messages = []

    # Scope worker filesystem queries to the model's cluster
    if getattr(model, "cluster_id", None) is not None:
        cluster_filter = ClusterFilter(model)
        filtered_workers, cluster_messages = await cluster_filter.filter(
            filtered_workers
        )
        filter_messages.extend(cluster_messages)

    # Apply GPUMatchingFilter
    if model.gpu_selector:
        from gpustack.policies.worker_filters.gpu_matching_filter import (
            GPUMatchingFilter,
        )

        gpu_filter = GPUMatchingFilter(model)
        filtered_workers, gpu_messages = await gpu_filter.filter(filtered_workers)
        filter_messages.extend(gpu_messages)

    # Apply LabelMatchingFilter
    if model.worker_selector:
        from gpustack.policies.worker_filters.label_matching_filter import (
            LabelMatchingFilter,
        )

        label_filter = LabelMatchingFilter(model, backend_family=backend_family)
        filtered_workers, label_messages = await label_filter.filter(filtered_workers)
        filter_messages.extend(label_messages)

    # Apply LocalPathFilter for LOCAL_PATH models
    local_path_filter = LocalPathFilter(model)
    filtered_workers, local_path_messages = await local_path_filter.filter(
        filtered_workers
    )
    filter_messages.extend(local_path_messages)

    if filter_messages:
        for msg in filter_messages:
            logger.info(f"Worker filtering for GGUF parsing: {msg}")

    # Step 2: Broadcasting to filtered workers
    if not filtered_workers:
        if filter_messages:
            shown = filter_messages[:3]
            suffix = (
                f" (+{len(filter_messages) - 3} more)"
                if len(filter_messages) > 3
                else ""
            )
            detail = "; ".join(shown) + suffix
        else:
            detail = "no workers matched the current filters"
        raise ValueError(
            f"No workers are available after filtering to run gguf-parser "
            f"for model '{model.name}'. {detail}"
        )

    logger.info(
        f"Broadcasting GGUF parse request to {len(filtered_workers)} filtered workers "
        f"(reduced from {len(workers)} total workers) for model {model.name}"
    )
    return await _try_parse_on_workers(model, filtered_workers, offload, **kwargs)


async def calculate_gguf_model_resource_claim(
    model: Model,
    offload: GPUOffloadEnum = GPUOffloadEnum.Full,
    workers: Optional[List[Worker]] = None,
    *,
    backend_family: Optional[str] = None,
    **kwargs,
) -> ModelResourceClaim:
    """
    Calculate the resource claim of the model.
    Args:
        model: Model to calculate the resource claim for.
        offload: GPU offload strategy.
        workers: Optional list of available workers for remote parsing.
        kwargs: Additional arguments to pass to the GGUF parser.
    """

    if model.source == SourceEnum.LOCAL_PATH and not os.path.exists(model.local_path):
        # Try to calculate on worker if workers are provided
        if workers:
            logger.info(
                f"Model path '{model.local_path}' does not exist on the server node. "
                f"Running gguf-parser on workers for model {model.name}..."
            )
            return await _calculate_from_workers(
                model, workers, offload, backend_family=backend_family, **kwargs
            )

        # Skip the calculation if the model is not available, policies like spread strategy still apply.
        # TODO Support user provided resource claim for better scheduling.
        e, a = _get_empty_estimate()
        tensor_split = kwargs.get("tensor_split")
        if tensor_split:
            e, a = _get_empty_estimate(n_gpu=len(tensor_split))
        return ModelResourceClaim(
            model=model,
            resource_claim_estimate=e,
            resource_architecture=a,
        )

    command = await _gguf_parser_command(model, offload, **kwargs)
    env = _gguf_parser_env(model)
    try:
        start_time = time.time()
        logger.trace("Running GGUF parser for model %s", model.name)

        process = await asyncio.create_subprocess_exec(
            *command,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        stdout, stderr = await process.communicate()

        if process.returncode != 0:
            raise subprocess.CalledProcessError(
                process.returncode, command, output=stdout, stderr=stderr
            )

        cmd_output = stdout.decode()
        claim: GGUFParserOutput = GGUFParserOutput.from_json(cmd_output)
        latency = time.time() - start_time

        if offload == GPUOffloadEnum.Full:
            logger.trace(
                f"Finished running parser for full offload model instance {model.name}, latency: {latency:.2f}, "
                f"{claim.estimate.items[0].to_log_string()}"
            )
        elif offload == GPUOffloadEnum.Partial:
            logger.trace(
                f"Finished running parser for partial offloading model instance {model.name}, latency: {latency:.2f}, at least: "
                f"{claim.estimate.items[1].to_log_string() if len(claim.estimate.items) > 1 else claim.estimate.items[0].to_log_string()}"
            )
        elif offload == GPUOffloadEnum.Disable:
            logger.trace(
                f"Finished running parser for disabled offloading model instance {model.name}, latency: {latency:.2f}, "
                f"{claim.estimate.items[0].to_log_string()}"
            )
            clear_vram_claim(claim)

        return ModelResourceClaim(
            model=model,
            resource_claim_estimate=claim.estimate,
            resource_architecture=claim.architecture,
        )
    except subprocess.CalledProcessError as e:
        # Parser output can contain signed URLs and private network addresses.
        logger.error("GGUF parser exited with status %s", e.returncode)
        raise gguf_parser_error(e.stderr or e.stdout or b"") from None
    except Exception as e:
        raise Exception(
            f"Failed to parse the output of the GGUF parser, error: {e}",
        )


def clear_vram_claim(claim: GGUFParserOutput):
    for item in claim.estimate.items:
        # gguf-parser provides vram claim when offloadLayers is 0 due to current llama.cpp behavior, but llama-box won't allocate such vram.
        if item.offloadLayers == 0:
            item.vrams = [
                LayerMemoryEstimate(uma=0, nonuma=0, handleLayers=0) for _ in item.vrams
            ]


async def _gguf_parser_command_args_from_source(model: Model, **kwargs) -> List[str]:
    """
    Get the model url based on the model source.
    Args:
        model: Model to get the url for.
    """

    if model.source not in [
        SourceEnum.HUGGING_FACE,
        SourceEnum.MODEL_SCOPE,
        SourceEnum.LOCAL_PATH,
    ]:
        raise ValueError(f"Unsupported source: {model.source}")

    try:
        if model.source in [SourceEnum.HUGGING_FACE, SourceEnum.MODEL_SCOPE]:
            cache_expiration = kwargs.get("cache_expiration")
            if cache_expiration and cache_expiration != "0":
                cache_expiration = parse_duration(cache_expiration)
            cache_expiration = safe_int(cache_expiration)
            if model.source == SourceEnum.HUGGING_FACE:
                repo_arg, file_arg, mmproj_arg = [
                    "--hf-repo",
                    "--hf-file",
                    "--hf-mmproj-file",
                ]
                repo_id = model.huggingface_repo_id
                file_name = model.huggingface_filename
            else:
                repo_arg, file_arg, mmproj_arg = [
                    "--ms-repo",
                    "--ms-file",
                    "--ms-mmproj-file",
                ]
                repo_id = model.model_scope_model_id
                file_name = model.model_scope_file_path

            args = [repo_arg, repo_id]

            global_config = get_global_config()
            repo_file_infos = await asyncio.wait_for(
                asyncio.to_thread(
                    list_repo,
                    repo_id,
                    model.source,
                    global_config.huggingface_token,
                    cache_expiration,
                    required_filename=file_name,
                ),
                timeout=fetch_file_timeout_in_seconds,
            )
            repo_files = [file.get("name", "") for file in repo_file_infos]
            model_filename = filter_filename(file_name, repo_files)
            if len(model_filename) == 0:
                raise ValueError(f"File {file_name} not found in {repo_id}")

            args.extend([file_arg, model_filename[0]])

            mmproj_filename = get_mmproj_filename(model)
            mmproj_filename = filter_filename(mmproj_filename, repo_files)
            if mmproj_filename:
                args.extend([mmproj_arg, mmproj_filename[0]])

            return args
        elif model.source == SourceEnum.LOCAL_PATH:
            return ["--path", model.local_path]
    except asyncio.TimeoutError:
        raise Exception(
            f"Timeout when getting the file for model {model.name or model.readable_source}"
        )
    except Exception as e:
        raise Exception(
            f"Failed to get the file for model {model.name or model.readable_source}, error: {e}"
        )


def read_model_index_json(path: str) -> dict:
    """
    Read and parse model_index.json from local directory.

    Args:
        path: Directory path containing model_index.json

    Returns:
        Parsed JSON data from model_index.json, or None if not found

    Raises:
        json.JSONDecodeError: If model_index.json is invalid
        PermissionError: If permission denied
        OSError: For other I/O errors
    """
    model_index_path = os.path.join(path, "model_index.json")

    if not os.path.exists(model_index_path):
        return None

    try:
        with open(model_index_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except PermissionError:
        logger.error(f"Permission denied reading model_index.json: {model_index_path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse model_index.json: {e}")
        raise
    except OSError as e:
        logger.error(f"Failed to read model_index.json: {e}")
        raise


def calculate_llm_model_weight_size(path: str) -> int:
    """
    Calculate total size of LLM model weights in root directory.

    Args:
        path: Directory path to scan

    Returns:
        Total size in bytes of weight files

    Raises:
        FileNotFoundError: If path doesn't exist
        NotADirectoryError: If path is not a directory
        PermissionError: If permission denied
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"The specified path '{path}' does not exist.")

    if not os.path.isdir(path):
        raise NotADirectoryError(f"The specified path '{path}' is not a directory.")

    try:
        with os.scandir(path) as it:
            return sum_weight_file_sizes(
                (entry.name, entry.stat().st_size) for entry in it if entry.is_file()
            )
    except PermissionError:
        logger.error(f"Permission denied when accessing '{path}'.")
        raise


def calculate_diffusion_model_weight_size(path: str) -> int:
    """
    Calculate total size of diffusion model weights.

    Logic:
    1. Read model_index.json to get pipeline components
    2. Scan subdirectories defined in pipeline
    3. Sum up the weight files the pipeline loads, see
       sum_diffusion_component_weight_sizes

    Args:
        path: Directory path containing model_index.json

    Returns:
        Total size in bytes of weight files

    Raises:
        FileNotFoundError: If model_index.json not found or path doesn't exist
        NotADirectoryError: If path is not a directory
        PermissionError: If permission denied
        json.JSONDecodeError: If model_index.json is invalid
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"The specified path '{path}' does not exist.")

    if not os.path.isdir(path):
        raise NotADirectoryError(f"The specified path '{path}' is not a directory.")

    # Read pipeline definition
    pipeline_data = read_model_index_json(path)

    if pipeline_data is None:
        raise FileNotFoundError(f"model_index.json not found in {path}")

    if not isinstance(pipeline_data, dict):
        raise TypeError(f"model_index.json in {path} is not a valid JSON object.")

    # Remove metadata keys (starting with _)
    component_dirs = {key for key in pipeline_data.keys() if not key.startswith('_')}

    total_size = 0

    # Scan each component directory
    for component_dir in component_dirs:
        try:
            component_path = str(
                resolve_safe_path(
                    component_dir,
                    base_dir=path,
                    reject_absolute_relative=True,
                    reject_dotdot_segments=True,
                    allow_base_itself=False,
                )
            )
        except PathSecurityError:
            logger.warning(
                "Skipping invalid diffusion component path %r in %s",
                component_dir,
                path,
            )
            continue

        if not os.path.isdir(component_path):
            continue

        # Scan files in component directory
        try:
            with os.scandir(component_path) as entries:
                total_size += sum_diffusion_component_weight_sizes(
                    (entry.name, entry.stat().st_size)
                    for entry in entries
                    if entry.is_file()
                )
        except PermissionError:
            logger.error(f"Permission denied scanning directory: {component_path}")
            raise
        except OSError as e:
            logger.error(f"Error scanning directory {component_path}: {e}")
            raise

    return total_size


def calculate_local_model_weight_size(path: str, is_diffusion: bool = False) -> int:
    """
    Calculate model weight size based on model type.

    Unified entry point for calculating model weight sizes.

    Args:
        path: Directory path to scan
        is_diffusion: Whether this is a diffusion model (default: False)

    Returns:
        Total size in bytes of weight files

    Raises:
        FileNotFoundError: If path doesn't exist
        NotADirectoryError: If path is not a directory
        PermissionError: If permission denied
        json.JSONDecodeError: If model_index.json is invalid (diffusion only)
    """
    if is_diffusion:
        return calculate_diffusion_model_weight_size(path)
    else:
        return calculate_llm_model_weight_size(path)


def hf_model_filename(
    repo_id: str, filename: Optional[str] = None, token: Optional[str] = None
) -> Optional[str]:
    if filename is None:
        return None
    else:
        matching_files = match_hugging_face_files(repo_id, filename, None, token)
        if len(matching_files) == 0:
            raise ValueError(f"File {filename} not found in {repo_id}")

        return matching_files[0]


def hf_mmproj_filename(model: Model, token: Optional[str] = None) -> Optional[str]:
    mmproj_filename = get_mmproj_filename(model)
    matching_files = match_hugging_face_files(
        model.huggingface_repo_id, mmproj_filename, None, token
    )
    if len(matching_files) == 0:
        return None

    matching_files = sorted(matching_files, reverse=True)

    return matching_files[0]


def model_scope_file_path(model_id: str, file_path: str) -> str:
    file_paths = match_model_scope_file_paths(model_id, file_path)
    if len(file_paths) == 0:
        raise ValueError(f"File {file_path} not found in {model_id}")
    return file_paths[0]


def model_scope_mmproj_file_path(model: Model) -> Optional[str]:
    mmproj_filename = get_mmproj_filename(model)
    file_paths = match_model_scope_file_paths(
        model.model_scope_model_id, mmproj_filename
    )
    if len(file_paths) == 0:
        return None

    file_paths = sorted(file_paths, reverse=True)

    return file_paths[0]
