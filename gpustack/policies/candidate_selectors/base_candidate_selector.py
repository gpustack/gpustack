from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, fields
import enum
import logging
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from transformers import PretrainedConfig
from gpustack.utils.inference_backend import ScopedBackendFamilies
from gpustack.config import Config
from gpustack.policies.event_recorder.recorder import EventCollector, EventLevelEnum
from gpustack.schemas.models import (
    get_backend,
    ModelInstance,
    BackendEnum,
    CategoryEnum,
    ComputedResourceClaim,
    Model,
    ModelInstanceSubordinateWorker,
    RoleEffectiveModel,
    SourceEnum,
    find_role,
    get_backend_family,
    is_embedding_model,
    is_llm_model,
    is_omni_model,
    is_reranker_model,
    require_backend_family,
)
from gpustack.schemas.workers import Worker
from gpustack.utils.model_config import get_hf_text_config, get_max_model_len
from gpustack.scheduler.calculator import get_pretrained_config_with_workers
from gpustack.scheduler.metadata_errors import transient_metadata_error
from gpustack.utils.gpu import (
    abbreviate_worker_gpu_indexes,
    group_gpu_ids_by_worker,
    group_gpu_indexes_by_gpu_type_and_worker,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.validation.pd.environment import PDPairingError
from gpustack.validation.scheduler import (
    EngineCompatibilityError,
    EngineValidation,
    server_validation,
)
from gpustack.policies.base import (
    Allocatable,
    MemberResourceClaim,
    ModelInstanceScheduleCandidate,
)
from gpustack.policies.blocked_gpus import BlockedGPUs, find_blocked_gpus
from gpustack.policies.utils import (
    ListMessageBuilder,
    default_manual_gpu_count,
    get_computed_ram_claim,
    get_main_worker_from_model_env,
    get_model_num_attention_heads,
    get_model_vision_num_attention_heads,
    get_vram_claim_from_model_env,
    get_worker_model_instances,
    gpu_pool_width,
    ram_not_enough,
    should_skip_gpu_count_check,
    sort_gpu_indexes_by_allocatable_rate,
    sort_selected_workers_by_gpu_type_and_resource,
)
from gpustack.utils.context_length import (
    CandidateParallelism,
    candidate_per_gpu_reserved_vram,
    placement_parallelism,
)
from gpustack.utils.unit import byte_to_gib

logger = logging.getLogger(__name__)

EVENT_ACTION_DEFAULT = "default_scheduling_msg"
MISSING_ATTENTION_HEADS_MESSAGE = (
    "Skipping attention-head divisibility check: model configuration does not provide "
    "valid num_attention_heads. The inference backend will validate parallelism at startup."
)
EVENT_ACTION_MANUAL_MULTI = "manual_multi_gpu_scheduling_msg"
EVENT_ACTION_AUTO_MULTI_WORKER_MULTI_GPU = "auto_multi_worker_multi_gpu_scheduling_msg"
EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU = (
    "auto_single_worker_multi_gpu_scheduling_msg"
)
EVENT_ACTION_AUTO_SINGLE_GPU = "auto_single_gpu_scheduling_msg"


def gpu_utilization_requirement(utilization: float) -> str:
    """Describe the share of a card an engine reserves, for scheduling messages."""
    return (
        f"each GPU needs at least {round(utilization * 100, 1):g}% "
        "of its total VRAM allocatable"
    )


@dataclass
class RequestEstimateUsage:
    ram: int
    vram: int


class ModelAttentionTypeEnum(enum.Enum):
    UNK = "unknown"
    MHA = "multi_head_attention"
    GQA = "grouped_query_attention"
    MQA = "multi_query_attention"
    MLA = "multi_head_latent_attention"


@dataclass
class ModelParameters:
    architectures: List[str] = None
    model_type: Optional[str] = None
    derived_max_seq_len: Optional[int] = None
    num_hidden_layers: int = 0
    hidden_size: Optional[int] = None
    intermediate_size: Optional[int] = None
    num_heads: Optional[int] = None
    n_groups: Optional[int] = None
    vocab_size: Optional[int] = None
    num_attention_heads: Optional[int] = None
    num_attention_heads_per_layer: Optional[List[int]] = None
    num_key_value_heads: Optional[int] = None
    n_group: Optional[int] = None
    head_dim: Optional[int] = None
    q_lora_rank: Optional[int] = None
    kv_lora_rank: Optional[int] = None
    qk_rope_head_dim: Optional[int] = None
    qk_nope_head_dim: Optional[int] = None
    v_head_dim: Optional[int] = None
    torch_dtype: str = "bfloat16"
    quantize: Optional[str] = None
    quantization_config: Optional[Dict] = None
    moe_num_experts: Optional[int] = None
    moe_num_shared_experts: Optional[int] = None
    moe_intermediate_size: Optional[int] = None

    is_multimodel: bool = False
    vision_config: Optional[Union[Dict, PretrainedConfig]] = None
    vision_num_attention_heads: Optional[int] = None

    @property
    def is_moe(self) -> bool:
        return bool(self.moe_num_experts) or any(
            "moe" in architecture.lower() for architecture in self.architectures or []
        )

    def from_model_pretrained_config(  # noqa: C901
        self, model: Model, pretrained_config: Any
    ):
        """
        Parse the model's (hyper)parameters from the model.
        """
        if hasattr(pretrained_config, "vision_config"):
            self.is_multimodel = True
            self.vision_config = pretrained_config.vision_config
            self.vision_num_attention_heads = get_model_vision_num_attention_heads(
                pretrained_config
            )

        # The root architecture identifies the complete model, including vision.
        if hasattr(pretrained_config, "architectures"):
            self.architectures = pretrained_config.architectures

        root_config = pretrained_config
        pretrained_config = get_hf_text_config(root_config)
        if not self.architectures:
            self.architectures = getattr(pretrained_config, "architectures", None)
        if pretrained_config is None and CategoryEnum.LLM in model.categories:
            # An empty dict can represent unavailable server-local metadata.
            # Only None means configuration loading returned no result at all.
            raise ValueError(f"Failed to get model {model.name} pretrained config")

        per_layer_attributes = (
            getattr(pretrained_config, "per_layer_attributes", None) or ()
        )
        for attr_name in [attr.name for attr in fields(self.__class__)]:
            if attr_name in {
                "architectures",
                "is_multimodel",
                "vision_config",
                "vision_num_attention_heads",
                "intermediate_size",
                "num_heads",
                "n_groups",
            }:
                continue
            try:
                if attr_name in per_layer_attributes and attr_name in {
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                }:
                    layer_values = [
                        self._get_attention_parameter(layer_config, attr_name)
                        for layer_config in pretrained_config.per_layer_config
                    ]
                    # Scalar resource estimates must cover the widest layer.
                    attr_value = max(layer_values)
                    if attr_name == "num_attention_heads":
                        self.num_attention_heads_per_layer = layer_values
                else:
                    attr_value = getattr(pretrained_config, attr_name, None)
                if (
                    attr_name == "num_key_value_heads"
                    and attr_value is None
                    and per_layer_attributes
                ):
                    attr_value = self.num_attention_heads
                if attr_value is not None:
                    setattr(self, attr_name, attr_value)
            except AttributeError:
                # If reach here, that means the field is an internal property,
                # which would not register in the argument parser.
                pass

        self._read_state_space_parameters(pretrained_config)

        # Default
        self.derived_max_seq_len = get_max_model_len(
            pretrained_config, default=None, fallback_config=root_config
        )
        if not self.num_attention_heads:
            # For backward compatibility, try to get num_attention_heads from llm_config.
            self.num_attention_heads = get_model_num_attention_heads(pretrained_config)
        if not self.head_dim and self.hidden_size and self.num_attention_heads:
            # The smallest head count gives the widest inferred head dimension.
            num_attention_heads = min(
                self.num_attention_heads_per_layer or [self.num_attention_heads]
            )
            self.head_dim = self.hidden_size // num_attention_heads
        if not self.moe_num_experts:
            for key in [
                "n_routed_experts",
                "num_local_experts",
                "num_experts",
            ]:
                if value := getattr(pretrained_config, key, None):
                    self.moe_num_experts = value
                    break
        if self.moe_num_experts and not self.moe_num_shared_experts:
            for key in [
                "n_shared_experts",
                "num_shared_experts",
            ]:
                if value := getattr(pretrained_config, key, None):
                    self.moe_num_shared_experts = value
                    break

    def is_attention_free(self) -> bool:
        """Identify pure SSM families; hybrid attention models are not exempt."""
        return self.model_type in {"mamba", "mamba2", "falcon_mamba"}

    def _read_state_space_parameters(self, config: Any) -> None:
        # These dimensions constrain pure SSM parallelism. Attention models can
        # vary their MLP widths per layer without having a global intermediate size.
        if not self.is_attention_free():
            return
        for name in ("intermediate_size", "num_heads", "n_groups"):
            setattr(self, name, getattr(config, name, None))
        if self.intermediate_size is None:
            expand = getattr(config, "expand", None)
            if type(expand) is int and type(self.hidden_size) is int:
                self.intermediate_size = expand * self.hidden_size

    @staticmethod
    def _get_attention_parameter(config: Any, attr_name: str) -> Optional[int]:
        """Resolve optional attention defaults before aggregating layer values."""
        value = getattr(config, attr_name, None)
        if attr_name == "num_key_value_heads" and value is None:
            # Multi-head attention uses one KV head for each query head.
            return getattr(config, "num_attention_heads", None)
        if attr_name == "head_dim" and not value:
            hidden_size = getattr(config, "hidden_size", None)
            num_attention_heads = getattr(config, "num_attention_heads", None)
            if hidden_size and num_attention_heads:
                return hidden_size // num_attention_heads
        return value

    def get_attention_type(self) -> ModelAttentionTypeEnum:
        """
        Get the attention type based on the hyperparameters.
        """

        if self.num_attention_heads and self.num_key_value_heads:
            if self.num_key_value_heads == 1:
                return ModelAttentionTypeEnum.MQA
            elif (
                1 < self.num_key_value_heads < self.num_attention_heads
                and self.num_attention_heads % self.num_key_value_heads == 0
            ):
                return ModelAttentionTypeEnum.GQA
            elif self.num_key_value_heads == self.num_attention_heads:
                if self.q_lora_rank and self.kv_lora_rank:
                    return ModelAttentionTypeEnum.MLA
                return ModelAttentionTypeEnum.MHA
        return ModelAttentionTypeEnum.UNK


class ScheduleCandidatesSelector(ABC):
    # Opt-in flag for idle-worker hardware-profile offer reuse in GroupCapacity.
    # Selectors that read external per-node state (e.g., K8s Devices CRDs) must
    # leave this False.
    supports_idle_profile_reuse: bool = False
    # GPUStack configuration.
    _config: Config
    # Model to be scheduled.
    _model: Model
    # Model hyperparameters.
    _model_params: ModelParameters
    # Frequently used model parameter in selectors.
    _num_attention_heads: int
    _vision_num_attention_heads: int
    # Number of GPUs required by the model.
    # Derived from GPU selectors(manual) or Parallelism parameters(auto).
    _gpu_count: int
    # Selected worker names if manual GPU selection is used.
    _selected_gpu_workers: Optional[List[str]]
    # Selected GPU indexes by gpu type and worker name if manual GPU selection is used.
    _selected_gpu_indexes_by_gpu_type_and_worker: Dict[str, Dict[str, List[int]]]
    # Worker VRAM totals by GPU indexs cache.
    _vram_totals_by_gpu_type_and_worker_and_gpu_idxs: Dict[
        str, Dict[str, Dict[int, int]]
    ]
    # Worker allocatable resource cache by gpu type.
    _workers_allocatable_resource_by_gpu_type: Dict[str, Dict[int, Allocatable]]

    def __init__(
        self,
        config: Config,
        model: Model,
        model_instances: List[ModelInstance],
        *,
        backend_family: Optional[str] = None,
        families_by_owner: Optional[ScopedBackendFamilies] = None,
        resource_view: ResourceView,
    ):
        self._config = config
        self._validation = EngineValidation.for_model(model, config=config)
        self._model = model
        self._backend_family = require_backend_family(
            get_backend(model), backend_family
        )
        self._families_by_owner = families_by_owner or {}
        self._model_instances = model_instances
        self._resource_view = resource_view
        self._model_params = ModelParameters()
        self._pretrained_config: Optional[PretrainedConfig] = None
        self._num_attention_heads = 0
        self._vision_num_attention_heads = 0
        self._gpu_count = 0
        self._selected_gpu_workers = None
        self._selected_gpu_indexes_by_gpu_type_and_worker = {}
        self._vram_totals_by_gpu_type_and_worker_and_gpu_idxs = {}
        self._workers_allocatable_resource_by_gpu_type = {}
        # The workers under evaluation, kept for explaining a refusal.
        self._evaluated_workers: List[Worker] = []
        self._blocked_gpus: Optional[BlockedGPUs] = None
        self._gpu_count_workers: Optional[List[Worker]] = None
        self._gpu_count_candidate_found = False

    @abstractmethod
    def get_messages(self) -> List[str]:
        """
        Get diagnostic messages from the selector.
        :return: A list of diagnostic messages.
        """
        pass

    def get_blocked_gpus(self) -> Optional[BlockedGPUs]:
        """GPUs ruled out by existing allocations, if this selector tracks them."""
        return self._blocked_gpus

    def get_notes(self) -> List[str]:
        """The messages without the blocked GPUs.

        A caller that asks about many workers in turn reports those once for
        all of them, using ``get_blocked_gpus``.
        """
        return self.get_messages()

    def get_resource_claim(self) -> Optional[MemberResourceClaim]:
        """What one instance of this model costs, as this selector priced it.

        Only meaningful after ``select_candidates`` has run -- that is where the
        resource-fit selectors compute the claim -- and it is the *same* number
        their refusal quotes, not a second estimate of it.

        The **reservation**, not the weights: an engine that takes a fraction
        of the whole card books far more than the model needs, and the figure
        a reader acts on is the one that will be held. Falls back to the
        weights claim for a selector that reserves exactly what it needs.

        ``None`` when this selector does not price a deployment as one pair of
        totals: GGUF sizes per layer and per GPU, so there is no single figure
        to hand back, and a caller must be able to say nothing rather than show
        a zero it invented. No backend that can be disaggregated is in that
        group today (see ``PD_BACKENDS``), which is why the group refusal path
        is the only caller.

        :return: The per-instance VRAM and RAM claim, or None.
        """
        vram = getattr(self, "_reserved_vram", None) or getattr(
            self, "_vram_claim", None
        )
        ram = getattr(self, "_ram_claim", None)
        if vram is None and ram is None:
            return None
        return MemberResourceClaim(vram=int(vram or 0), ram=int(ram or 0))

    @abstractmethod
    async def select_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Get schedule candidates.
        :param workers: The list of workers to select from.
        :return: A list of schedule candidates.
        """
        pass

    @abstractmethod
    def _should_check_vision_tp_divisibility(self) -> bool:
        """
        Whether this backend enforces TP divisibility for vision attention heads.
        """
        pass

    def _uses_legacy_vllm_defaults(self) -> bool:
        # An unselected backend can pass metadata evaluation without a config.
        # Honor explicit validation policies even for those legacy deployments.
        return (
            self._backend_family == BackendEnum.VLLM
            and not self._model.backend
            and not self._model.scheduler_validation
            and not server_validation()
            and not getattr(self._config, "scheduler_validation", None)
        )

    def _allows_missing_pretrained_config(self) -> bool:
        return self._uses_legacy_vllm_defaults() and (
            is_llm_model(self._model)
            or (
                (is_embedding_model(self._model) or is_reranker_model(self._model))
                and (get_vram_claim_from_model_env(self._model) or 0) > 0
            )
        )

    def _allows_missing_worker_config(self) -> bool:
        categories = self._model.categories or []
        return (
            self._uses_legacy_vllm_defaults()
            and (
                CategoryEnum.SPEECH_TO_TEXT in categories
                or CategoryEnum.DECISION in categories
            )
            and (get_vram_claim_from_model_env(self._model) or 0) > 0
        )

    async def _load_pretrained_config(
        self, workers: List[Worker]
    ) -> Optional[PretrainedConfig]:
        try:
            return await get_pretrained_config_with_workers(
                self._model,
                workers,
                backend_family=self._backend_family,
                allow_missing_worker_config=self._allows_missing_worker_config(),
            )
        except (EngineCompatibilityError, PDPairingError):
            raise
        except (OSError, ValueError) as e:
            if not self._allows_missing_pretrained_config():
                raise
            unavailable = transient_metadata_error(e)
            if unavailable is not None:
                raise unavailable from e
            return None

    async def _init_model_parameters(self, workers: List[Worker]):
        if is_omni_model(self._model, backend_family=self._backend_family):
            # Current model parameters are for llm-like models.
            return

        try:
            pretrained_config = await self._load_pretrained_config(workers)
            self._pretrained_config = pretrained_config
            if pretrained_config is None and (
                self._allows_missing_pretrained_config()
                or self._allows_missing_worker_config()
            ):
                logger.warning(
                    "Pretrained config unavailable for %s. Estimating resources without architecture metadata.",
                    self._model.name,
                )
                return

            self._model_params.from_model_pretrained_config(
                self._model, pretrained_config
            )
            self._num_attention_heads = self._model_params.num_attention_heads
            self._vision_num_attention_heads = (
                self._model_params.vision_num_attention_heads
            )
            if self._missing_attention_heads():
                logger.warning(MISSING_ATTENTION_HEADS_MESSAGE)
        except (EngineCompatibilityError, PDPairingError):
            raise
        except Exception as e:
            hub = {
                SourceEnum.HUGGING_FACE: "Hugging Face",
                SourceEnum.MODEL_SCOPE: "ModelScope",
            }.get(self._model.source)
            if hub and transient_metadata_error(e) is not None:
                raise ValueError(
                    f"Unable to fetch config.json from {hub} for model "
                    f"{self._model.name}. Please retry."
                ) from e
            raise ValueError(
                f"Failed to parse model {self._model.name} hyperparameters: {e}"
            ) from e

    def _set_gpu_count(
        self,
        world_size: Optional[int] = None,
        strategies: Optional[List[str]] = None,
    ):
        model = self._model
        self._explicit_parallelism = bool(world_size)
        selector = model.gpu_selector
        width = gpu_pool_width(model)
        if width is not None:
            if width < 1:
                raise ValueError("gpus_per_replica must be positive.")
            self._gpu_count = width
        if selector and selector.gpu_ids:
            gpu_indexes_by_gpu_type_and_worker = (
                group_gpu_indexes_by_gpu_type_and_worker(model.gpu_selector.gpu_ids)
            )
            gpu_ids_by_worker = group_gpu_ids_by_worker(model.gpu_selector.gpu_ids)
            self._selected_gpu_workers = list(gpu_ids_by_worker.keys())
            self._selected_gpu_indexes_by_gpu_type_and_worker = (
                gpu_indexes_by_gpu_type_and_worker
            )

            if not self._gpu_count:
                self._gpu_count = self._manual_pool_width(
                    world_size, len(selector.gpu_ids)
                )

        # Only explicit GPU IDs allow manual world-size exceptions.
        if world_size and world_size > 0:
            if self._gpu_count and self._gpu_count != world_size:
                # Both gpu selector and parallelism are set, validate they match.
                if should_skip_gpu_count_check(
                    model, backend_family=self._backend_family
                ):
                    logger.warning(
                        f"Model {model.name}: world size ({world_size}) does not match "
                        f"selected gpu count ({self._gpu_count}); skipping the check due "
                        f"to GPUSTACK_MANUAL_DP or GPUSTACK_SKIP_GPU_COUNT_CHECK. Keeping the selected gpu count."
                    )
                    return
                strategies_str = "/".join(strategies) if strategies else "parallelism"
                raise ValueError(
                    f"Model {model.name} has {strategies_str} set, but the selected gpu count ({self._gpu_count}) does not match the world size ({world_size}). "
                    f"Adjust the selected GPUs or the parallelism backend parameters so they match. "
                    f"If the mismatch is intentional, add GPUSTACK_SKIP_GPU_COUNT_CHECK=1 to the model's environment variables to bypass this check and keep the selected gpu count."
                )

            self._gpu_count = world_size

    def _manual_pool_width(self, world_size: Optional[int], pool_size: int) -> int:
        # Roles are projected after defaults, with their own replica counts.
        if isinstance(self._model, RoleEffectiveModel):
            return world_size or default_manual_gpu_count(
                self._model, backend_family=self._backend_family
            )
        # Metadata evaluation can be skipped. A vLLM pool can still hold
        # several replicas, each with the width declared by the engine.
        if (
            self._backend_family == BackendEnum.VLLM
            and world_size
            and 0 < world_size <= pool_size
            and not should_skip_gpu_count_check(
                self._model, backend_family=self._backend_family
            )
        ):
            return world_size
        return pool_size

    def _can_span_workers(self, per_node: int) -> bool:
        """Automatic multi-worker allocation uses complete, equal-size nodes."""
        if self._gpu_count and (
            self._gpu_count <= per_node or self._gpu_count % per_node
        ):
            return False
        return self._explicit_parallelism or self._allows_tp_width(per_node)

    def _can_waive_tp_divisibility(self) -> bool:
        # Free search must keep looking for a compatible width. Only the final
        # placement knows the actual TP (which may differ from the card count).
        return bool(self._gpu_count) and self._validation.mode == "warn"

    def _allows_tp_width(self, width: int) -> bool:
        return self._can_waive_tp_divisibility() or self._is_tp_size_divisible(width)

    def _single_worker_tp_error(self, available_count: int) -> Optional[str]:
        if self._can_waive_tp_divisibility():
            return None
        width = (
            self._gpu_count
            if self._gpu_count and not self._explicit_parallelism
            else available_count
        )
        return self._check_tp_size_divisibility(width)

    def _fits_tp(self, candidate: ModelInstanceScheduleCandidate, tp: int) -> bool:
        message = self._check_tp_size_divisibility(tp)
        if not message:
            return True
        if not self._can_waive_tp_divisibility():
            self._add_message(message)
            return False
        if message not in candidate.validation_warnings:
            candidate.validation_warnings.append(message)
        return True

    def _attach_validation(self, candidate: ModelInstanceScheduleCandidate) -> None:
        for warning in self._validation.warnings:
            if warning not in candidate.validation_warnings:
                candidate.validation_warnings.append(warning)

    def _fits_parallelism(self, candidate: ModelInstanceScheduleCandidate) -> bool:
        """Check a physical vLLM or SGLang allocation against its launch parameters."""
        skip_count = should_skip_gpu_count_check(
            self._model, backend_family=self._backend_family
        )
        if skip_count and not (
            server_validation()
            or self._model.scheduler_validation
            or getattr(self._config, "scheduler_validation", None)
        ):
            return True
        counts = [
            len(member.gpu_indexes or [])
            for member in [candidate, *(candidate.subordinate_workers or [])]
        ]
        try:
            layout = placement_parallelism(self._model, self._backend_family, counts)
        except ValueError as error:
            if skip_count or (
                self._selected_gpu_workers and candidate.subordinate_workers
            ):
                # The backend validates execution topology for explicit placements.
                return True
            self._add_message(str(error))
            return False
        if skip_count:
            # Manual DP and the count opt-out own physical width, not engine rules.
            return self._fits_tp(candidate, layout.tp)
        required = layout.weight_shards * layout.dp * layout.pcp
        if sum(counts) != required:
            self._add_message(
                f"Parallelism requires {required} GPUs, but the allocation has {sum(counts)}."
            )
            return False
        if not self._fits_tp(candidate, layout.tp):
            return False
        # A user may overcommit GPUs on purpose, so those count as if idle.
        message = self._copy_vram_shortage(
            layout,
            (
                candidate_per_gpu_reserved_vram(candidate)
                if candidate.overcommit
                else self._usable_vram_per_gpu(candidate)
            ),
        )
        if message:
            self._add_message(message)
            return False
        candidate.parallelism = {"tp": layout.tp, "pp": layout.pp, "dp": layout.dp}
        if layout.pcp > 1:
            candidate.parallelism["pcp"] = layout.pcp
        if layout.attention_dp > 1:
            candidate.parallelism["attention_dp"] = layout.attention_dp
        return True

    def _copy_vram_shortage(
        self, layout: CandidateParallelism, vram_per_gpu: List[int]
    ) -> Optional[str]:
        """Explain why a model copy does not fit its share of the GPUs, if so."""
        # DP and prefill-CP duplicate dense weights. Expert placement can
        # shard the weights differently, so the dense bound does not apply.
        if layout.dp * layout.pcp <= 1 or self._model_params.is_moe:
            return None
        if (
            not vram_per_gpu
            or min(vram_per_gpu) * layout.weight_shards >= self._vram_claim
        ):
            return None
        return (
            f"Each model copy needs approximately {byte_to_gib(self._vram_claim)} GiB "
            f"across {layout.weight_shards} GPUs (TP={layout.tp}, PP={layout.pp}, "
            f"DP={layout.dp}, PCP={layout.pcp})."
        )

    def _manual_copy_vram_shortage(
        self, candidate: ModelInstanceScheduleCandidate
    ) -> Optional[str]:
        """Explain why a model copy overcommits manually selected GPUs, if so."""
        return None

    def get_worker_allocatable_resource(
        self, worker: Worker, gpu_type: Optional[str] = None
    ) -> Allocatable:
        """
        Get the worker's allocatable resource, with caching for efficiency.
        Args:
            worker: Worker object
            gpu_type: Optional GPU type to filter
        Returns:
            Allocatable: The allocatable resource of the worker
        """

        allocatable = self._workers_allocatable_resource_by_gpu_type.get(
            gpu_type, {}
        ).get(worker.id)
        if allocatable is not None:
            return allocatable

        allocatable = self._resource_view.allocatable(worker, gpu_type)
        self._workers_allocatable_resource_by_gpu_type.setdefault(
            gpu_type, {}
        ).setdefault(worker.id, allocatable)
        return allocatable

    def _get_worker_vram_totals(
        self, worker: Worker, gpu_type: Optional[str] = None
    ) -> Dict[int, int]:
        """
        Get a mapping from GPU idxs to total VRAM for the given worker, filtered by gpu_type if provided.
        Uses cache for efficiency.

        Args:
            worker: Worker object

        Returns:
            Dict[int, int]: Mapping from GPU idxs to total VRAM (bytes)
        """
        vram_by_ids = self._vram_totals_by_gpu_type_and_worker_and_gpu_idxs.get(
            gpu_type, {}
        ).get(worker.name)
        if vram_by_ids is not None:
            return vram_by_ids

        if not worker.status or not worker.status.gpu_devices:
            return {}

        vram_by_idxs = {
            gpu.index: gpu.memory.total if gpu.memory and gpu.memory.total else 0
            for gpu in worker.status.gpu_devices
            if gpu.index is not None and (gpu_type is None or gpu.type == gpu_type)
        }
        self._vram_totals_by_gpu_type_and_worker_and_gpu_idxs.setdefault(gpu_type, {})[
            worker.name
        ] = vram_by_idxs
        return vram_by_idxs

    def _usable_vram(
        self, total_vram: int, allocatable_vram: int, gpu_memory_utilization: float
    ) -> int:
        """The VRAM an engine can use on one GPU at the given utilization.

        Most engines take the fraction of the whole card. One that takes it of
        the VRAM free at startup overrides this.
        """
        return int(total_vram * gpu_memory_utilization)

    def _usable_vram_per_gpu(
        self, candidate: ModelInstanceScheduleCandidate
    ) -> List[int]:
        """The VRAM an engine can use on each GPU of a candidate.

        This decides whether the model fits. It can be less than the candidate
        reserves, for an engine that sizes itself by the VRAM free at startup.
        """
        return candidate_per_gpu_reserved_vram(candidate)

    def _get_worker_resource_claim(
        self,
        worker: Worker,
        gpu_indexes: List[int],
        gpu_memory_utilization: float,
        request: Optional[RequestEstimateUsage] = None,
        gpu_type: Optional[str] = None,
    ) -> Dict[int, int]:
        """
        Given a worker and gpu indexes, get the vram claim according to gpu_memory_utilization.
        Returns a dictionary of gpu index to vram claim in bytes.
        """
        vram_claim: Dict[int, int] = {}
        for gpu in worker.status.gpu_devices:
            if gpu.index not in gpu_indexes or (
                gpu_type is not None and gpu.type != gpu_type
            ):
                continue

            claim = 0
            # LLMs
            if gpu_memory_utilization > 0:
                claim = int(gpu.memory.total * gpu_memory_utilization)
            # non LLMs
            else:
                if request is not None:
                    claim = int(request.vram / len(gpu_indexes))
                else:
                    claim = 0

            vram_claim[gpu.index] = claim
        return vram_claim

    def _get_worker_gpu_addresses(
        self,
        worker: Worker,
        gpu_indexes: List[int],
        gpu_type: Optional[str] = None,
    ) -> List[str]:
        """
        Given a worker and gpu indexes, get the gpu addresses according to gpu_indexes.
        Returns a list of GPU addresses.
        """
        gpu_addresses = []

        if self._model.backend != BackendEnum.ASCEND_MINDIE.value:
            return gpu_addresses

        for gpu in worker.status.gpu_devices:
            if gpu.index not in gpu_indexes and (
                gpu_type is not None and gpu.type != gpu_type
            ):
                continue

            addr = (
                gpu.network.inet
                if gpu.network and gpu.network.status == 'up' and gpu.network.inet
                else "-.-.-.-"
            )
            gpu_addresses.append(addr)
        return gpu_addresses

    def _compute_ram_claim(
        self, vram_claim: Dict[int, int], static_ram: Optional[int] = None
    ) -> Optional[int]:
        return get_computed_ram_claim(self._model, vram_claim, static_ram)

    def _finalize_candidate_ram(  # noqa: B027
        self, candidate: ModelInstanceScheduleCandidate
    ) -> None:
        """Allow backends to refine RAM claims using the complete candidate layout."""
        pass

    def _find_blocked_gpus(
        self,
        gpu_memory_utilization: Dict[str, float],
        *,
        fractions_by_capacity: Optional[Dict[str, Dict[int, float]]] = None,
    ) -> None:
        """Record the evaluated GPUs whose existing allocations rule them out."""
        self._blocked_gpus = find_blocked_gpus(
            self._evaluated_workers,
            self._resource_view,
            gpu_memory_utilization,
            getattr(self._model, "owner_principal_id", None),
            self._selected_gpu_indexes_by_gpu_type_and_worker,
            fractions_by_capacity=fractions_by_capacity,
        )

    def _with_blocked_gpus(self, messages: List[str]) -> List[str]:
        """Add the blocked GPUs to the last message, which explains the refusal."""
        line = self._blocked_gpus.message() if self._blocked_gpus else None
        if not line or not messages:
            return messages
        last = messages[-1].rstrip("\n")
        return [*messages[:-1], f"{last}\n{ListMessageBuilder(line)}"]

    def _record_gpu_count_workers(self, workers: List[Worker]) -> None:
        """Keep the matched inventory before resource checks exclude devices."""
        self._gpu_count_workers = list(workers)
        self._gpu_count_candidate_found = False

    def _record_gpu_count_result(
        self, candidates: List[ModelInstanceScheduleCandidate]
    ) -> None:
        self._gpu_count_candidate_found = bool(candidates)

    def _count_reported_gpus(
        self, allow_distributed: bool, allowed_gpu_type: Optional[str]
    ) -> Tuple[Dict[Optional[str], int], List[str]]:
        selector = self._model.gpu_selector
        # Read the original pins because resource checks can prune the working set.
        pins = group_gpu_indexes_by_gpu_type_and_worker(
            selector.gpu_ids if selector and selector.gpu_ids else []
        )
        selected_workers = set(self._selected_gpu_workers or [])
        empty_workers = []
        reported = defaultdict(int)
        for worker in self._gpu_count_workers or []:
            status = getattr(worker, "status", None)
            devices = getattr(status, "gpu_devices", None) or []
            if not devices and worker.name in selected_workers:
                empty_workers.append(worker.name)
            indexes: Dict[Optional[str], Set[Optional[int]]] = defaultdict(set)
            for gpu in devices:
                if allowed_gpu_type is not None and gpu.type != allowed_gpu_type:
                    continue
                if pins and gpu.index not in pins.get(gpu.type, {}).get(
                    worker.name, []
                ):
                    continue
                indexes[gpu.type].add(gpu.index)
            for gpu_type, worker_indexes in indexes.items():
                count = len(worker_indexes)
                reported[gpu_type] = (
                    reported[gpu_type] + count
                    if allow_distributed
                    else max(reported[gpu_type], count)
                )
        return reported, empty_workers

    def _get_gpu_count_messages(
        self,
        required_gpu_count: int,
        parallelism: Dict[str, int],
        *,
        allow_distributed: bool,
        allowed_gpu_type: Optional[str] = None,
    ) -> List[str]:
        """Explain a failed placement using the inventory of the whole search.

        Call from get_messages only. GroupCapacity reads get_notes after probing
        individual workers, which may each supply part of a distributed layout.
        """
        if (
            not required_gpu_count
            or self._gpu_count_workers is None
            or self._gpu_count_candidate_found
        ):
            return []
        reported, empty_workers = self._count_reported_gpus(
            allow_distributed, allowed_gpu_type
        )
        available = max(reported.values(), default=0)
        if available >= required_gpu_count:
            return []

        if not parallelism and (width := gpu_pool_width(self._model)) is not None:
            parallelism = {"gpus_per_replica": width}
        details = ", ".join(f"{name}={value}" for name, value in parallelism.items())
        backend = get_backend(self._model)
        if isinstance(backend, BackendEnum):
            backend = backend.value
        gpu_label = "GPU" if required_gpu_count == 1 else "GPUs"
        requirement = f"{backend} requires {required_gpu_count} {gpu_label} per replica"
        if details:
            requirement += f" ({details})"
        available_label = "GPU" if available == 1 else "GPUs"
        inventory = f"{available} eligible {available_label}"
        if len(reported) > 1:
            inventory += " of the same type"
        if self._selected_gpu_workers:
            inventory += " in the selected pool"
        if allow_distributed:
            message = (
                f"{requirement}, but the matching workers provide only {inventory}."
            )
        else:
            message = (
                f"{requirement} on a single worker, but no matching worker "
                f"provides more than {inventory}."
            )
        messages = ListMessageBuilder(message)
        if empty_workers:
            messages.append(
                f"Selected workers reporting no GPUs: {', '.join(sorted(empty_workers))}."
            )
        return [f"{messages}\n"]

    def _worker_ram_overcommit_message(
        self, worker: Worker, ram: Optional[int], gpu_type: Optional[str] = None
    ) -> str:
        allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
        if not ram_not_enough(ram or 0, allocatable):
            return ""
        return (
            f"Worker {worker.name} requires {byte_to_gib(ram)} GiB of RAM, "
            f"but only {byte_to_gib(allocatable.ram)} GiB is allocatable."
        )

    def _generate_manual_selected_gpus_overcommit_message(  # noqa: C901
        self,
        candidate: ModelInstanceScheduleCandidate,
        workers: List[Worker],
        request: RequestEstimateUsage,
        gpu_memory_utilization: float,
    ) -> Tuple[bool, str, float]:
        """Check whether the candidate is overcommit and generate overcommit message.

        Args:
            candidate (ModelInstanceScheduleCandidate): The candidate to check.
            workers (List[Worker]): The list of workers.
            vram_claim (int): The model VRAM claim in bytes.
            gpu_memory_utilization (float): The required GPU memory utilization ratio.

        Returns:
            Tuple[bool, str, float]: A tuple of (is_overcommit, message, effective_vram).
        """

        if not self._model.gpu_selector or not self._model.gpu_selector.gpu_ids:
            return (False, "", 0)

        # 1. Build worker set for easy access.
        worker_set = {w.name: w for w in workers}

        # 2. Summarize the total VRAM and the number that meets the utilization for selected GPUs.
        #    Generate:
        #    - total_vram
        #    - satisfied_gpus_by_worker
        #    - satisfied_gpus_total_allocatable_vram_for_non_llms
        #    - selected_gpus_total_allocatable_vram_for_non_llms
        selected_gpu_count = len(self._model.gpu_selector.gpu_ids)
        satisfied_gpus_by_worker = {}
        satisfied_gpus_count = 0
        satisfied_gpus_usable_vram = 0
        satisfied_gpus_total_allocatable_vram_for_non_llms = 0
        selected_gpus_total_allocatable_vram_for_non_llms = 0
        for (
            gpu_type,
            worker_gpu_indexes,
        ) in self._selected_gpu_indexes_by_gpu_type_and_worker.items():
            for wn, g in worker_gpu_indexes.items():
                w = worker_set.get(wn)
                if w is None:
                    continue

                wa = self.get_worker_allocatable_resource(w, gpu_type)
                vram_total_by_index = self._get_worker_vram_totals(w, gpu_type)
                if wa.vram is None:
                    continue
                for gpu_index in g:
                    total_vram = vram_total_by_index.get(gpu_index)
                    allocatable_vram = wa.vram.get(gpu_index)
                    selected_gpus_total_allocatable_vram_for_non_llms += (
                        allocatable_vram or 0
                    )
                    if gpu_memory_utilization == 0:  # non LLMs
                        satisfied_gpus_count += 1
                        satisfied_gpus_total_allocatable_vram_for_non_llms += (
                            allocatable_vram or 0
                        )
                        satisfied_gpus_by_worker.setdefault(gpu_type, {}).setdefault(
                            wn, {}
                        )[gpu_index] = True
                    else:  # LLMs
                        if not total_vram or allocatable_vram is None:
                            continue

                        allocatable_gpu_memory_utilization = (
                            allocatable_vram / total_vram
                        )
                        if allocatable_gpu_memory_utilization >= gpu_memory_utilization:
                            usable_vram = self._usable_vram(
                                total_vram, allocatable_vram, gpu_memory_utilization
                            )
                            satisfied_gpus_count += 1
                            satisfied_gpus_usable_vram += usable_vram
                            satisfied_gpus_by_worker.setdefault(
                                gpu_type, {}
                            ).setdefault(wn, {})[gpu_index] = usable_vram

        # 3. Summarize the total VRAM and the number that meets the utilization for used GPUs.
        used_gpu_count = 0
        used_satisfied_count = 0
        used_satisfied_usable_vram = 0
        used_gpus_total_allocatable_vram_for_non_llms = 0
        used_ram_claim_total = 0
        ram_messages = []

        pairs = [
            (
                candidate.worker.name,
                candidate.gpu_type,
                candidate.gpu_indexes,
                candidate.computed_resource_claim,
            )
        ]
        if candidate.subordinate_workers:
            for sw in candidate.subordinate_workers:
                pairs.append(
                    (
                        sw.worker_name,
                        sw.gpu_type,
                        sw.gpu_indexes,
                        sw.computed_resource_claim,
                    )
                )

        for wn, gpu_type, indexes, claim in pairs:
            w = worker_set.get(wn)
            wa = self.get_worker_allocatable_resource(w, gpu_type)
            used_ram_claim_total += claim.ram or 0
            if msg := self._worker_ram_overcommit_message(w, claim.ram, gpu_type):
                ram_messages.append(msg)

            used_gpu_count += len(indexes)
            for idx in indexes:
                allocatable_vram = wa.vram.get(idx)
                used_gpus_total_allocatable_vram_for_non_llms += allocatable_vram or 0

                usable_vram = (
                    satisfied_gpus_by_worker.get(gpu_type, {}).get(wn, {}).get(idx)
                )
                if usable_vram is not None:
                    used_satisfied_count += 1
                    used_satisfied_usable_vram += usable_vram

        # 4. Determine if overcommit occurred.
        copy_shortage = self._manual_copy_vram_shortage(candidate)
        overcommit = (
            sum(self._usable_vram_per_gpu(candidate)) < request.vram
            or (request.ram > 0 and used_ram_claim_total < request.ram)
            or used_satisfied_count < used_gpu_count
            or bool(ram_messages)
            or bool(copy_shortage)
        )

        if not overcommit:
            return (False, "", 0)

        # 5. Build scheduling message.
        using_partial = used_gpu_count < selected_gpu_count
        used_devices_msg = abbreviate_worker_gpu_indexes(
            candidate.worker.name,
            candidate.gpu_indexes,
            len(candidate.subordinate_workers or []),
            (used_gpu_count - len(candidate.gpu_indexes)),
            8,
        )

        scheduling_msg = ListMessageBuilder(
            "Manual GPU selection resulted in resource overcommit."
        )
        effective_vram = 0
        if gpu_memory_utilization == 0:
            # non-LLM case
            if using_partial:
                effective_vram = used_gpus_total_allocatable_vram_for_non_llms
                scheduling_msg.extend(
                    [
                        f"Using {used_devices_msg} out of {selected_gpu_count} selected devices.",
                        f"Used GPUs provide {byte_to_gib(effective_vram)} GiB allocatable VRAM.",
                    ]
                )
            else:
                effective_vram = selected_gpus_total_allocatable_vram_for_non_llms
                scheduling_msg.append(
                    f"Selected GPUs have {byte_to_gib(effective_vram)} GiB of VRAM."
                )
        else:
            # LLM case
            if using_partial:
                effective_vram = (
                    used_gpus_total_allocatable_vram_for_non_llms
                    * gpu_memory_utilization
                )
                scheduling_msg.extend(
                    [
                        f"Using {used_devices_msg} out of {selected_gpu_count} selected devices.",
                        f"Used GPUs provide {byte_to_gib(used_gpus_total_allocatable_vram_for_non_llms):.2f} GiB allocatable VRAM, "
                        f"{used_satisfied_count}/{used_gpu_count} of GPUs meet the VRAM utilization ratio, "
                        f"providing {byte_to_gib(used_satisfied_usable_vram):.2f} GiB of allocatable VRAM.",
                    ]
                )
            else:
                effective_vram = (
                    selected_gpus_total_allocatable_vram_for_non_llms
                    * gpu_memory_utilization
                )
                scheduling_msg.extend(
                    [
                        f"Selected GPUs have {byte_to_gib(selected_gpus_total_allocatable_vram_for_non_llms):.2f} GiB allocatable VRAM, "
                        f"{satisfied_gpus_count}/{selected_gpu_count} of GPUs meet the VRAM utilization ratio, "
                        f"providing {byte_to_gib(satisfied_gpus_usable_vram):.2f} GiB of allocatable VRAM."
                    ]
                )

        if copy_shortage:
            scheduling_msg.append(copy_shortage)
        scheduling_msg.extend(ram_messages)
        return (True, str(scheduling_msg), effective_vram)

    def _get_non_overcommit_and_best_overcommit_candidates(
        self,
        candidates: List[ModelInstanceScheduleCandidate],
        workers: List[Worker],
        request: RequestEstimateUsage,
        gpu_memory_utilization: Dict[str, float],
    ) -> Tuple[
        List[ModelInstanceScheduleCandidate],
        Optional[ModelInstanceScheduleCandidate],
        Optional[str],
    ]:
        """Separate non-overcommit candidates and find the best overcommit candidate.
        Args:
            candidates (List[ModelInstanceScheduleCandidate]): The list of candidates to check.
            workers (List[Worker]): The list of workers.
            request (RequestEstimateUsage): The estimated resource usage request.
            gpu_memory_utilization (Dict[str, float]): The required GPU memory utilization ratio by GPU type, key is the GPU type, * is for all types.
        Returns:
            Tuple[List[ModelInstanceScheduleCandidate], Optional[ModelInstanceScheduleCandidate], Optional[str]]:
                A tuple of (non_overcommit_candidates, best_overcommit_candidate, overcommit_message).
        """

        non_overcommits_candidates = []
        max_effective_vram = 0
        best_overcommit_candidate = None
        overcommit_msg = None
        for c in candidates:
            self._finalize_candidate_ram(c)
            # A mixed pool can produce different reservations for the same GPU type.
            fraction = c.computed_resource_claim.vram_utilization
            if fraction is None:
                fraction = gpu_memory_utilization.get(
                    c.gpu_type, gpu_memory_utilization.get("*", 0)
                )
            overcommit, msg, effective_vram = (
                self._generate_manual_selected_gpus_overcommit_message(
                    c, workers, request, fraction
                )
            )
            c.overcommit = overcommit

            if not overcommit:
                non_overcommits_candidates.append(c)
            elif effective_vram >= max_effective_vram:
                max_effective_vram = effective_vram
                best_overcommit_candidate = c
                overcommit_msg = msg

        if non_overcommits_candidates:
            return non_overcommits_candidates, None, None

        return non_overcommits_candidates, best_overcommit_candidate, overcommit_msg

    def _find_manual_gpu_selection_candidates(  # noqa: C901
        self,
        workers: List[Worker],
        gpu_memory_utilization: Dict[str, float],
        request: RequestEstimateUsage,
        event_collector: EventCollector,
        *,
        multi_worker_block_reason: Optional[str] = None,
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Find candidates for manual GPU selection based on user-specified GPU IDs.
        This function handles all manual GPU selection scenarios for vLLM.

        args:
            workers: List of available workers.
            gpu_memory_utilization: Required GPU memory utilization ratio by GPU type, key is the GPU type, * is for all types.
            request: The estimated resource usage request.
            event_collector: Event collector for logging events.
            multi_worker_block_reason: Message to report if this placement requires
                multiple workers and the engine configuration disallows it.
        """
        # Skip if no manual GPU selection is specified
        if not self._selected_gpu_workers:
            return []

        # Not allow heterogeneous gpu types
        if (
            self._gpu_count == len(self._model.gpu_selector.gpu_ids)
            and len(self._selected_gpu_indexes_by_gpu_type_and_worker.keys()) > 1
        ):
            event_collector.add(
                EventLevelEnum.ERROR,
                EVENT_ACTION_MANUAL_MULTI,
                str(
                    ListMessageBuilder(
                        "Deployment with heterogeneous GPU types is not supported, please select GPUs of the same type or update GPUs per replica.",
                    )
                ),
            )
            return []

        logger.debug(
            f"Manual GPU selection: workers={self._selected_gpu_workers}, "
            f"worker_count={len(self._selected_gpu_workers)}, "
            f"gpu_indexes_by_worker_and_type={self._selected_gpu_indexes_by_gpu_type_and_worker}"
        )

        candidates = []

        # Filter and sort selected workers by resource
        selected_workers_by_gpu_type = sort_selected_workers_by_gpu_type_and_resource(
            workers,
            self._selected_gpu_indexes_by_gpu_type_and_worker,
            self.get_worker_allocatable_resource,
        )

        # Handle single-worker single gpu scenarios
        if self._gpu_count == 1:
            for gpu_type, workers_of_type in selected_workers_by_gpu_type.items():
                gpu_memory_utilization_for_type = gpu_memory_utilization.get(
                    gpu_type,
                    gpu_memory_utilization.get("*", 0),
                )
                for worker in workers_of_type:
                    for gpu in worker.status.gpu_devices:
                        worker_candidates = (
                            self._manual_select_single_worker_multi_gpu_candidates(
                                worker,
                                [gpu.index],
                                gpu_memory_utilization_for_type,
                                request,
                                gpu_type,
                            )
                        )
                        candidates.extend(worker_candidates)

        # Handle single-worker multi-GPU and multi-worker scenarios
        elif self._gpu_count > 1:

            # Single-worker multi-GPU selection
            for gpu_type, workers_of_type in selected_workers_by_gpu_type.items():
                gpu_memory_utilization_for_type = gpu_memory_utilization.get(
                    gpu_type,
                    gpu_memory_utilization.get("*", 0),
                )
                for worker in workers_of_type:
                    selected_gpu_indexes = [
                        gpu.index for gpu in worker.status.gpu_devices
                    ]
                    if selected_gpu_indexes is None:
                        continue

                    worker_candidates = (
                        self._manual_select_single_worker_multi_gpu_candidates(
                            worker,
                            selected_gpu_indexes,
                            gpu_memory_utilization_for_type,
                            request,
                            gpu_type,
                        )
                    )
                    candidates.extend(worker_candidates)

            # Multi-worker multi-GPU selection
            if not candidates:
                for gpu_type, selected_workers in selected_workers_by_gpu_type.items():
                    if len(selected_workers) > 1 and multi_worker_block_reason:
                        event_collector.add(
                            EventLevelEnum.INFO,
                            EVENT_ACTION_MANUAL_MULTI,
                            str(ListMessageBuilder(multi_worker_block_reason)),
                        )
                        return []
                    gpu_memory_utilization_for_type = gpu_memory_utilization.get(
                        gpu_type,
                        gpu_memory_utilization.get("*", 0),
                    )
                    worker_candidates = (
                        self._manual_select_multi_worker_multi_gpu_candidates(
                            selected_workers,
                            gpu_memory_utilization_for_type,
                            request,
                            gpu_type,
                        )
                    )
                    candidates.extend(worker_candidates)
                candidates = self._keep_preferred_main_worker(candidates)

        if not candidates:
            return []

        # Separate non-overcommit and overcommit candidates
        non_overcommits_candidates, best_overcommit_candidate, overcommit_msg = (
            self._get_non_overcommit_and_best_overcommit_candidates(
                candidates, workers, request, gpu_memory_utilization
            )
        )

        # Return non-overcommit candidates if any
        if non_overcommits_candidates:
            return non_overcommits_candidates

        # Handle overcommit candidates
        if self._model.replicas > 1:
            event_collector.add(
                EventLevelEnum.INFO,
                EVENT_ACTION_MANUAL_MULTI,
                str(
                    ListMessageBuilder(
                        f"Found {len(candidates) - len(non_overcommits_candidates)} candidate, manual scheduling for multi-replica model instances does not allow overcommit or heterogeneous deployment topologies.",
                    )
                ),
            )
            return []

        if best_overcommit_candidate:
            event_collector.add(
                EventLevelEnum.INFO, EVENT_ACTION_MANUAL_MULTI, overcommit_msg
            )
            return [best_overcommit_candidate]

        return []

    def _manual_select_single_worker_multi_gpu_candidates(
        self,
        worker: Worker,
        gpu_indexes: List[int],
        gpu_memory_utilization: float,
        request: RequestEstimateUsage,
        gpu_type: Optional[str] = None,
    ) -> List[ModelInstanceScheduleCandidate]:
        """Manually select multi GPU candidates."""

        # Early exit
        if len(gpu_indexes) < self._gpu_count:
            return []

        allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
        vram_totals_by_gpu_idx = self._get_worker_vram_totals(worker, gpu_type)

        # Check if the GPU is satisfied the requirement
        satisfied_gpu_indexes = []
        unsatisfied_gpu_indexes = []
        for gpu_index in gpu_indexes:
            allocatable_vram = allocatable.vram.get(gpu_index, 0)
            total_vram = vram_totals_by_gpu_idx.get(gpu_index, 0)

            # LLMs
            if gpu_memory_utilization > 0:
                if (
                    total_vram > 0
                    and allocatable_vram / total_vram >= gpu_memory_utilization
                ):
                    satisfied_gpu_indexes.append(gpu_index)
                else:
                    unsatisfied_gpu_indexes.append(gpu_index)
            # non LLMs
            else:
                satisfied_gpu_indexes.append(gpu_index)

            if len(satisfied_gpu_indexes) >= self._gpu_count:
                break

        # Extend with unsatisfied gpu indexes if not enough satisfied gpus
        used_gpu_indexes = satisfied_gpu_indexes.copy()
        used_gpu_indexes.extend(
            unsatisfied_gpu_indexes[: self._gpu_count - len(satisfied_gpu_indexes)]
        )

        # Get vram claims for used gpus
        vram_claims = self._get_worker_resource_claim(
            worker, used_gpu_indexes, gpu_memory_utilization, request, gpu_type
        )
        return [
            ModelInstanceScheduleCandidate(
                worker=worker,
                gpu_type=gpu_type,
                gpu_indexes=used_gpu_indexes,
                gpu_addresses=self._get_worker_gpu_addresses(
                    worker, used_gpu_indexes, gpu_type
                ),
                computed_resource_claim=ComputedResourceClaim(
                    vram=vram_claims,
                    ram=self._compute_ram_claim(vram_claims, request.ram),
                    vram_utilization=gpu_memory_utilization,
                ),
            )
        ]

    def _worker_gpus_meet_ratio(
        self, worker: Worker, gpu_type: Optional[str], ratio: float
    ) -> bool:
        """Whether all GPUs offered by this worker meet the free VRAM ratio."""
        if not worker.status or not worker.status.gpu_devices:
            return False
        if ratio <= 0:
            return True
        allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
        return all(
            gpu.memory
            and gpu.memory.total
            and allocatable.vram.get(gpu.index, 0) / gpu.memory.total >= ratio
            for gpu in worker.status.gpu_devices
        )

    def _manual_multi_worker_sort_key(
        self, worker: Worker, gpu_memory_utilization: float, gpu_type: Optional[str]
    ) -> Tuple[int, ...]:
        """Rank a worker whose GPU list contains only the pinned devices."""
        return (
            self._worker_gpus_meet_ratio(worker, gpu_type, gpu_memory_utilization),
            len(worker.status.gpu_devices),
        )

    def _sort_manual_workers(
        self,
        workers: List[Worker],
        gpu_memory_utilization: float,
        gpu_type: Optional[str],
    ) -> List[Worker]:
        """Sort the pinned Workers by their resources, keeping ties in pin order."""
        return sorted(
            workers,
            key=lambda worker: self._manual_multi_worker_sort_key(
                worker, gpu_memory_utilization, gpu_type
            ),
            reverse=True,
        )

    def _rank_manual_workers(
        self,
        workers: List[Worker],
        gpu_memory_utilization: float,
        gpu_type: Optional[str],
    ) -> List[Worker]:
        """Order the pinned Workers with the primary first."""
        preferred = self._preferred_main_worker()
        return sorted(
            self._sort_manual_workers(workers, gpu_memory_utilization, gpu_type),
            key=lambda worker: worker.name != preferred,
        )

    def _preferred_main_worker(self) -> Optional[str]:
        """Return the worker named by GPUSTACK_MAIN_WORKER if it has pinned GPUs."""
        preferred = get_main_worker_from_model_env(self._model)
        return preferred if preferred in (self._selected_gpu_workers or []) else None

    def _keep_preferred_main_worker(
        self, candidates: List[ModelInstanceScheduleCandidate]
    ) -> List[ModelInstanceScheduleCandidate]:
        """Drop multi-worker candidates led by another worker, if any can be led by
        the worker named in GPUSTACK_MAIN_WORKER. Otherwise, warn and keep them all.
        """
        preferred = get_main_worker_from_model_env(self._model)
        if not preferred or not candidates:
            return candidates
        led = [c for c in candidates if c.worker.name == preferred]
        if led:
            return led
        reason = (
            "it is not available for this placement"
            if self._preferred_main_worker()
            else "no GPUs are selected on it"
        )
        logger.warning(
            f"GPUSTACK_MAIN_WORKER of model {self._model.name} names {preferred}, "
            f"but {reason}."
        )
        return candidates

    def _manual_select_multi_worker_multi_gpu_candidates(
        self,
        workers: List[Worker],
        gpu_memory_utilization: float,
        request: RequestEstimateUsage,
        gpu_type: Optional[str] = None,
    ) -> List[ModelInstanceScheduleCandidate]:
        """Manual select multi worker multi GPU candidates."""
        if len(workers) < 2:
            return []

        workers = self._rank_manual_workers(workers, gpu_memory_utilization, gpu_type)
        main_worker = workers[0]
        main_worker_name = main_worker.name
        main_gpu_indexes = self._selected_gpu_indexes_by_gpu_type_and_worker.get(
            gpu_type, {}
        ).get(main_worker_name, [])
        main_vram_claim = self._get_worker_resource_claim(
            main_worker, main_gpu_indexes, gpu_memory_utilization, request, gpu_type
        )

        # Handle subordinate workers
        subordinate_workers: List[ModelInstanceSubordinateWorker] = []
        for worker in workers:

            # Skip if the worker is not selected
            if (
                self._selected_gpu_indexes_by_gpu_type_and_worker.get(gpu_type, {}).get(
                    worker.name
                )
                is None
            ):
                continue
            if worker.name == main_worker_name:
                continue
            if not self._validate_distributed_limit_per_worker(worker):
                continue

            # Sort GPUs by allocatable rate
            gpu_indexes = self._selected_gpu_indexes_by_gpu_type_and_worker.get(
                gpu_type, {}
            ).get(worker.name, [])
            vram_allocatable = self._get_worker_resource_claim(
                worker, gpu_indexes, gpu_memory_utilization, request, gpu_type
            )
            sorted_gpu_indexes = sort_gpu_indexes_by_allocatable_rate(
                worker, vram_allocatable, gpu_type
            )

            # Calculate how many GPUs can be assigned to this subordinate worker
            current_gpu_count = len(main_gpu_indexes) + sum(
                len(sw.gpu_indexes) for sw in subordinate_workers
            )
            remaining_gpu_count = max(self._gpu_count - current_gpu_count, 0)
            assign_count = min(len(gpu_indexes), remaining_gpu_count)

            # Assign GPUs to the subordinate worker
            sw_gpu_indexes = sorted_gpu_indexes[:assign_count]
            vram_claim = self._get_worker_resource_claim(
                worker, sw_gpu_indexes, gpu_memory_utilization, request, gpu_type
            )

            subordinate_workers.append(
                ModelInstanceSubordinateWorker(
                    worker_id=worker.id,
                    worker_name=worker.name,
                    worker_ip=worker.ip,
                    worker_ifname=worker.ifname,
                    total_gpus=len(worker.status.gpu_devices),
                    gpu_type=gpu_type,
                    gpu_indexes=sw_gpu_indexes,
                    gpu_addresses=self._get_worker_gpu_addresses(
                        worker, sw_gpu_indexes
                    ),
                    computed_resource_claim=ComputedResourceClaim(
                        vram=vram_claim,
                        ram=self._compute_ram_claim(vram_claim, request.ram),
                        vram_utilization=gpu_memory_utilization,
                    ),
                )
            )

            current_gpu_count = len(main_gpu_indexes) + sum(
                len(sw.gpu_indexes) for sw in subordinate_workers
            )
            if self._gpu_count and current_gpu_count >= self._gpu_count:
                break

        gpu_per_node = [len(main_gpu_indexes)] + [
            len(worker.gpu_indexes) for worker in subordinate_workers
        ]
        if not subordinate_workers or sum(gpu_per_node) != self._gpu_count:
            return []
        return [
            ModelInstanceScheduleCandidate(
                worker=main_worker,
                gpu_type=gpu_type,
                gpu_indexes=main_gpu_indexes,
                gpu_addresses=self._get_worker_gpu_addresses(
                    main_worker, main_gpu_indexes
                ),
                computed_resource_claim=ComputedResourceClaim(
                    vram=main_vram_claim,
                    ram=self._compute_ram_claim(main_vram_claim, request.ram),
                ),
                subordinate_workers=subordinate_workers,
            )
        ]

    def _validate_distributed_limit_per_worker(self, worker: Worker) -> bool:
        """Keep the legacy limit outside port-isolated managed vLLM groups."""
        family = self._backend_family
        if family != BackendEnum.VLLM and not self._model.backend:
            return True
        instances = get_worker_model_instances(self._model_instances, worker)
        for instance in instances:
            servers = instance.distributed_servers
            model = getattr(instance, "model", None)
            if not (servers and servers.subordinate_workers and model):
                continue
            role = find_role(model, getattr(instance, "role", None))
            if family != BackendEnum.VLLM and not (
                model.backend or (role and role.backend)
            ):
                continue
            existing_family = getattr(
                instance, "backend_family", None
            ) or get_backend_family(
                model,
                self._families_by_owner.get(getattr(model, "owner_principal_id", None)),
                role,
            )
            if existing_family != family:
                continue
            if (
                family == BackendEnum.VLLM
                and getattr(servers, "workloads", None) is not None
            ):
                # Managed groups reserve their communication ports per
                # instance; device and memory claims still constrain fits.
                continue
            name = getattr(instance, "name", None) or (
                f"planned member of {getattr(model, 'name', 'deployment')}"
            )
            family_name = getattr(family, "value", family)
            self._messages = [
                str(
                    ListMessageBuilder(
                        f"Each worker can run only one distributed {family_name} instance. Worker '{worker.name}' already has '{name}'."
                    )
                ),
            ]

            return False

        return True

    def _is_tp_size_divisible(self, tp_size: int) -> bool:
        """
        Check whether InferenceBackend's constraint of parameter divisibility is satisfied.
        1. num_attention_heads
        2. vision_num_attention_heads
        3. vocab_size
        4. Known pure-SSM channel, head and group dimensions

        Notes on `tp_size` (tensor parallel size) usage in auto scheduling:
        - Single-worker multi-GPU: `tp_size` is the number of GPUs currently selected
          in the traversal (i.e., `gpu_sum`). The scheduler grows the candidate set
          incrementally and validates divisibility at each step.
        - Multi-worker multi-GPU: selected workers are constrained to have the same
          number of GPUs, so `tp_size` equals the per-worker GPU count (i.e., `gpu_count`)
        """
        return bool(tp_size) and self._check_tp_size_divisibility(tp_size) is None

    def _check_tp_size_divisibility(
        self,
        tp_size: int,
    ) -> Optional[str]:
        """
        Check whether InferenceBackend's constraint of parameter divisibility is satisfied.
        1. num_attention_heads
        2. vision_num_attention_heads
        3. vocab_size
        4. Known pure-SSM channel, head and group dimensions

        Return:
            None if divisibility is satisfied, otherwise an error message.
        """
        if not tp_size:
            return None
        if self._model_params.is_attention_free():
            if message := self._check_state_space_tp_size(tp_size):
                return message
        for num_attention_heads in self._model_params.num_attention_heads_per_layer or [
            self._num_attention_heads
        ]:
            if (
                type(num_attention_heads) is int
                and num_attention_heads > 0
                and num_attention_heads % tp_size != 0
            ):
                return (
                    f"Total number of attention heads ({num_attention_heads})"
                    " must be divisible by tensor parallel size "
                    f"({tp_size})."
                )
        if (
            self._should_check_vision_tp_divisibility()
            and self._vision_num_attention_heads
            and self._vision_num_attention_heads % tp_size != 0
        ):
            return (
                f"Total number of vision attention heads ({self._vision_num_attention_heads})"
                " must be divisible by tensor parallel size "
                f"({tp_size})."
            )

        if (
            self._model_params.vocab_size
            and self._model_params.vocab_size % tp_size != 0
        ):
            return (
                f"Vocabulary size ({self._model_params.vocab_size})"
                " must be divisible by tensor parallel size "
                f"({tp_size})."
            )

        return None

    def _check_state_space_tp_size(self, tp_size: int) -> Optional[str]:
        """Check known SSM dimensions without treating absent metadata as invalid."""
        # Mamba-1 shards intermediate channels. Mamba-2 also shards SSM heads and
        # groups, with a single group replicated across ranks.
        # https://github.com/vllm-project/vllm/blob/e8ae84bf7e992c63570905fce3073fd7a7de2412/vllm/model_executor/layers/mamba/mamba_mixer2.py
        # https://github.com/sgl-project/sglang/blob/7d1a16d3eb2d12d540db7f849b0815bf6f82fb7e/python/sglang/srt/layers/attention/mamba/mamba1.py
        dimensions = {"intermediate_size": self._model_params.intermediate_size}
        if self._model_params.model_type == "mamba2":
            dimensions["num_heads"] = self._model_params.num_heads
            if self._model_params.n_groups != 1:
                dimensions["n_groups"] = self._model_params.n_groups
        for name, value in dimensions.items():
            if type(value) is int and value > 0 and value % tp_size != 0:
                return (
                    f"SSM {name} ({value}) must be divisible by tensor parallel size "
                    f"({tp_size})."
                )
        return None

    def _missing_attention_heads(self) -> bool:
        """Whether LLM tensor-parallel checks lack a positive head count per layer."""
        if (
            is_omni_model(self._model, backend_family=self._backend_family)
            or self._model_params.is_attention_free()
        ):
            return False
        heads = self._model_params.num_attention_heads_per_layer or [
            self._num_attention_heads
        ]
        return any(type(value) is not int or value <= 0 for value in heads)
