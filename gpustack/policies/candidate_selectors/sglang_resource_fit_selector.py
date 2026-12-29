import logging
import shlex
from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Literal, Optional, Tuple, Union

from gpustack.utils import command, context_length, template
from gpustack.utils.inference_backend import ScopedBackendFamilies
from gpustack.validation.scheduler import EngineCompatibilityError
from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.policies.resource_view import ResourceView
from gpustack.policies.lookup_table import (
    LookupTableEstimate,
    estimate_offloaded_lookup_tables,
    format_lookup_table_message,
)
from gpustack.policies.candidate_selectors.base_candidate_selector import (
    EVENT_ACTION_AUTO_MULTI_WORKER_MULTI_GPU,
    EVENT_ACTION_AUTO_SINGLE_GPU,
    EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
    EVENT_ACTION_DEFAULT,
    EVENT_ACTION_MANUAL_MULTI,
    ModelParameters,
    RequestEstimateUsage,
    ScheduleCandidatesSelector,
    gpu_utilization_requirement,
)
from gpustack.policies.event_recorder.recorder import (
    EventCollector,
    EventLevelEnum,
    log_selector_info,
)
from gpustack.policies.utils import (
    get_computed_ram_claim,
    ListMessageBuilder,
    should_skip_gpu_count_check,
    group_worker_gpu_by_memory,
    WorkerGPUInfo,
    estimate_model_vram,
    get_model_ram_claim,
    group_workers_by_gpu_type,
    ram_not_enough,
    sort_workers_by_gpu_count,
    estimate_diffusion_model_vram,
    sort_gpu_indexes_by_allocatable_rate,
)
from gpustack.schemas.models import (
    BackendEnum,
    ModelInstance,
    ComputedResourceClaim,
    Model,
    ModelInstanceSubordinateWorker,
    RoleEffectiveModel,
    is_gguf_model,
    is_image_or_video_model,
    ROUTER_DEFAULT_MEMORY,
)
from gpustack.schemas.workers import Worker
from gpustack.config import Config
from gpustack.utils.command import (
    find_bool_parameter,
    find_parameter,
    find_int_parameter,
    find_last_int_parameter,
    find_last_parameter,
)
from gpustack.utils.context_length import placement_parallelism
from gpustack.utils.unit import byte_to_gib, byte_to_mib
from gpustack.utils.model_instance_workers import (
    SGLANG_MULTI_NODE_DP_ERROR,
    sglang_parallelism,
    sglang_speculative_algorithm,
    uses_native_sglang_router,
    validate_sglang_dpa_version,
    validate_sglang_diffusion_version,
)


def reserve_sglang_smg_ram(
    candidates, selector
) -> List[ModelInstanceScheduleCandidate]:
    """Add one CPU router's RAM to each feasible primary, leaving Engines unchanged."""
    result = []
    for candidate in candidates:
        ram = (candidate.computed_resource_claim.ram or 0) + ROUTER_DEFAULT_MEMORY
        available = selector.get_worker_allocatable_resource(
            candidate.worker, candidate.gpu_type
        )
        if ram_not_enough(ram, available):
            continue
        reserved = replace(
            candidate,
            computed_resource_claim=candidate.computed_resource_claim.model_copy(
                update={"ram": ram}
            ),
        )
        result.append(reserved)
    return result


logger = logging.getLogger(__name__)
_EVENT_ACTION_RAM_NOT_ENOUGH = "ram_not_enough"
_VRAM_BALANCE_CHECK_ENV = "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK"
_MAX_BALANCED_MANUAL_GROUPS = 16
_TP_OPTIONS = ("tp-size", "tensor-parallel-size", "tp")
_PP_OPTIONS = ("pp-size", "pipeline-parallel-size")
_DP_OPTIONS = ("dp-size", "data-parallel-size", "dp")
LocalTPStages = Union[Literal["auto"], int, None]


class IncompatibleLocalTP(EngineCompatibilityError):
    """A local TP launch cannot map the requested ranks to Workers."""


def _local_tp_single_copy(model: Model, argv: List[str]) -> bool:
    if find_last_parameter(argv, _DP_OPTIONS, tokenized=True) is None:
        return True
    dp = find_last_int_parameter(argv, _DP_OPTIONS, tokenized=True)
    if dp is None or dp < 1:
        return False
    if dp == 1:
        return True
    if should_skip_gpu_count_check(model, backend_family=BackendEnum.SGLANG):
        return False
    # Legacy attention DP shares the TP group. With separate attention DP
    # greater than one, --dp-size still specifies independent copies.
    if find_bool_parameter(
        argv, ["enable-dp-attention"], last_wins=True, tokenized=True
    ):
        attention = find_last_int_parameter(
            argv, ["attn-dp-size", "attention-data-parallel-size"], tokenized=True
        )
        if (attention or 1) <= 1:
            return True
    raise IncompatibleLocalTP(
        "SGLang local TP uses all allocated GPUs on each worker and cannot fit "
        f"independent --dp-size={dp}. Use --dp-size=1 with more replicas "
        "or set a fixed TP on one worker."
    )


def get_local_tp_stages(
    model: Model,
    *,
    command_args: Optional[List[str]] = None,
    entrypoint_args: Optional[List[str]] = None,
) -> Optional[int]:
    """Read PP only when TP will occupy a whole local allocation."""
    if (
        model.roles
        or isinstance(model, RoleEffectiveModel)
        or model.gpu_type_selector
        or is_image_or_video_model(model)
        or is_gguf_model(model)
    ):
        return None
    if command_args is None:
        # Standalone selectors have no resolved backend template.
        if not model.run_command or "{{" not in model.run_command:
            return None
        variables = dict(model.env or {})
        for name in template.deployment_variables():
            variables[name] = "{{" + name + "}}"
        rendered = template.render(model.run_command, variables, context="run command")
        if "{{gpu_count}}" not in rendered:
            return None
        command_args = context_length.split_command_arguments(rendered)
    if not any("{{gpu_count}}" in arg for arg in command_args):
        return None
    argv = [*command_args, *command.flatten_to_argv(model.backend_parameters)]
    if find_last_parameter(argv, _TP_OPTIONS, tokenized=True) != "{{gpu_count}}":
        return None
    if not _local_tp_single_copy(model, [*(entrypoint_args or []), *argv]):
        return None
    # Only the run command renders local TP. The literal entrypoint can
    # supply PP before command and deployment overrides.
    stages = find_last_int_parameter(
        (entrypoint_args + argv) if entrypoint_args else argv,
        _PP_OPTIONS,
        tokenized=True,
    )
    return stages if stages and stages > 1 else None


class SGLangResourceFitSelector(ScheduleCandidatesSelector):
    def __init__(
        self,
        cfg: Config,
        model: Model,
        model_instances: List[ModelInstance],
        *,
        backend_family: Optional[str] = None,
        families_by_owner: Optional[ScopedBackendFamilies] = None,
        resource_view: ResourceView,
        managed_sglang: bool = False,
        local_tp_stages: LocalTPStages = "auto",
    ):
        super().__init__(
            cfg,
            model,
            model_instances,
            resource_view=resource_view,
            backend_family=backend_family,
            families_by_owner=families_by_owner,
        )
        self._managed_sglang = managed_sglang

        self._vram_claim = 0
        self._ram_claim = 0
        self._offloaded_ram = 0
        self._messages = []
        self._event_collector = EventCollector(self._model, logger)

        self._param_mem_fraction_static = 0
        self._mem_fraction_static_by_gpu_type = {"*": 0}

        self._tp_size = 1
        self._pp_size = 1
        self._dp_size = 1
        self._chunked_prefill_size = None
        self._cuda_graph_max_bs = None

        # for multi worker schedule
        self._largest_multi_gpu_vram: int = 0
        self._largest_multi_gpu_total = 0
        self._largest_multi_gpu_utilization_satisfied_count = 0
        self._largest_multi_gpu_usable_vram = 0
        # What SGLang can use together on that worker.
        self._largest_multi_gpu_group_vram = 0
        # The best usable group on any worker, which can be a different one.
        self._best_multi_gpu_group_vram = 0
        self._best_multi_gpu_group_size = 0
        self._largest_single_gpu_vram = 0
        self._largest_single_gpu_vram_utilization = 0
        # What one member would actually reserve on a card it lands on, as
        # opposed to what the model's weights need. For an engine that takes a
        # fraction of the whole card (vLLM's `--gpu-memory-utilization`, SGLang's
        # `--mem-fraction-static`) the two differ by an order of magnitude: a
        # 0.6B model whose weights want 3.68 GiB still books 86% of a 48 GiB card.
        # Reporting the weights figure as "what this member costs" told an
        # operator their group needed 7 GiB on a cluster of 48 GiB cards, which
        # reads as room to spare.
        #
        # Recorded while scanning cards rather than taken off a candidate,
        # because the refusal path has no candidate -- that is the whole reason
        # it needs this.
        self._reserved_vram: int = 0
        self._unsatisfied_gpu_messages: Dict[str, List[int]] = {}
        self._is_diffusion = is_image_or_video_model(self._model)
        self._local_tp_stages: Optional[int] = None
        if not self._is_diffusion and not should_skip_gpu_count_check(
            model, backend_family=self._backend_family
        ):
            # Only standalone selectors infer from the model alone. A resolved
            # None can reflect an override from the backend environment.
            self._local_tp_stages = (
                get_local_tp_stages(model)
                if local_tp_stages == "auto"
                else local_tp_stages
            )
        if self._local_tp_stages is not None and find_last_parameter(
            model.backend_parameters, (*_PP_OPTIONS, *_DP_OPTIONS)
        ):
            # A PP override or explicit DP=1 must not pin the replica width
            # before a Worker supplies TP. The equal-node defaults already
            # compute TP and PP from the validated allocation.
            args = command.flatten_to_argv(model.backend_parameters)
            for flag in (*_PP_OPTIONS, *_DP_OPTIONS):
                args, _ = command.extract_flag_arguments(args, flag)
            # Consumers parse backend_parameters again. Keep quoted inline
            # values opaque even when they contain text resembling a flag.
            parameters = []
            for arg in args:
                key, sep, value = arg.partition("=")
                if sep and command.is_parameter_key(key):
                    arg = f"{key}={shlex.quote(value)}"
                parameters.append(arg)
            self._model = model.model_copy(update={"backend_parameters": parameters})

        world_size, strategies = self.get_world_size_from_backend_parameters(
            self._model
        )
        self._set_gpu_count(world_size, strategies)

    async def _init_model_parameters(self, workers: List[Worker]):
        await super()._init_model_parameters(workers)
        self._validate_and_set_arguments()

    def _should_check_vision_tp_divisibility(self) -> bool:
        if not self._model.backend_parameters:
            return True

        language_only = find_bool_parameter(
            self._model.backend_parameters, ["language-only"]
        )
        return not language_only

    @staticmethod
    def get_world_size_from_backend_parameters(
        model: Model,
    ) -> Tuple[Optional[int], Optional[List[str]]]:
        tp = find_last_int_parameter(model.backend_parameters, _TP_OPTIONS)
        pp = find_last_int_parameter(model.backend_parameters, _PP_OPTIONS)
        dp = find_int_parameter(model.backend_parameters, _DP_OPTIONS)
        if any(value is not None and value <= 0 for value in (tp, pp)):
            raise ValueError("SGLang tp-size and pp-size must be positive.")
        ranks, _, dp_attention = sglang_parallelism(model.backend_parameters)
        if dp is not None:
            # Legacy DPA reuses the TP group. With --attn-dp-size, --dp
            # still describes independent groups of model weights.
            attention_dp = find_int_parameter(
                model.backend_parameters,
                ["attn-dp-size", "attention-data-parallel-size"],
            )
            dp = (
                None
                if dp_attention and not attention_dp
                else ranks // (attention_dp or 1)
            )

        if tp or pp or dp:
            world_size = 1
            strategies = []
            if tp:
                strategies.append("tp")
                world_size *= tp
            if pp:
                strategies.append("pp")
                world_size *= pp
            if dp:
                strategies.append("dp")
                world_size *= dp

            return world_size, strategies

        return None, None

    def _get_nnodes(self) -> Optional[int]:
        nnodes = find_last_parameter(self._model.backend_parameters, ["nnodes"])
        return int(nnodes) if nnodes is not None else None

    @staticmethod
    def _rank_layout_issue(tp: int, pp: int, nnodes: int) -> Optional[str]:
        if min(tp, pp, nnodes) < 1:
            return "SGLang tp-size, pp-size and nnodes must be positive."
        if (tp * pp) % nnodes:
            return f"TP × PP ({tp} × {pp}) must be divisible by nnodes ({nnodes})."
        # The launcher assigns whole pipeline stages to nodes, or whole
        # groups of nodes to a pipeline stage.
        if max(pp, nnodes) % min(pp, nnodes):
            return (
                f"SGLang pp-size ({pp}) and nnodes ({nnodes}) must divide one another."
            )
        return None

    def _validate_and_set_arguments(self):
        model = self._model
        self._tp_size = (
            find_last_int_parameter(model.backend_parameters, _TP_OPTIONS) or 1
        )
        if self._is_diffusion:
            validate_sglang_diffusion_version(model, self._validation)
        validate_sglang_dpa_version(
            model, backend_family=self._backend_family, validation=self._validation
        )
        self._pp_size = (
            find_last_int_parameter(model.backend_parameters, _PP_OPTIONS) or 1
        )
        if self._local_tp_stages is not None:
            self._pp_size = self._local_tp_stages
            rank = find_last_parameter(model.backend_parameters, ["node-rank"])
            if rank is not None:
                raise EngineCompatibilityError(
                    "Remove --node-rank from backend parameters so each SGLang "
                    "Worker can use its assigned rank."
                )
        self._dp_size, _, _enable_dp_attention = sglang_parallelism(
            model.backend_parameters
        )

        nnodes = self._get_nnodes()
        if nnodes is None:
            nnodes = 1
        if message := self._rank_layout_issue(self._tp_size, self._pp_size, nnodes):
            raise ValueError(message)

        # Native Runner compatibility is checked by validate_sglang_dpa_version.
        if (
            self._dp_size > 1
            and nnodes != 1
            and not _enable_dp_attention
            and not uses_native_sglang_router(model)
        ):
            self._validation.check(
                "multi-node data parallel is not supported unless dp attention!"
            )

        message = self._check_tp_size_divisibility(self._tp_size)
        if message and not self._validation.warn(message):
            raise EngineCompatibilityError(
                message + " Consider adjusting your tp-size value."
            )

        mem_fraction_static = find_parameter(
            self._model.backend_parameters, ["mem-fraction-static"]
        )
        if mem_fraction_static:
            self._param_mem_fraction_static = float(mem_fraction_static)

    def _fits_parallelism(self, candidate: ModelInstanceScheduleCandidate) -> bool:
        declared = self._get_nnodes()
        actual = 1 + len(candidate.subordinate_workers or [])
        # The Worker renders TP from its own devices. Each stage therefore
        # fills one Worker, and all Workers must render the same TP.
        if self._local_tp_stages is not None and (
            actual != self._local_tp_stages
            or any(
                len(member.gpu_indexes or []) != len(candidate.gpu_indexes or [])
                for member in candidate.subordinate_workers or []
            )
        ):
            self._report_local_tp_mismatch()
            return False
        if declared is not None and declared != actual:
            self._add_message(
                f"--nnodes={declared} conflicts with the {actual} allocated workers."
            )
            return False
        if actual > 1:
            counts = [len(candidate.gpu_indexes or [])] + [
                len(worker.gpu_indexes or [])
                for worker in candidate.subordinate_workers
            ]
            layout = placement_parallelism(self._model, self._backend_family, counts)
            # Without an explicit --nnodes the actual topology is known only here.
            if (
                declared is None
                and layout.dp > 1
                and uses_native_sglang_router(self._model)
            ):
                if self._validation.mode != "warn":
                    self._add_message(SGLANG_MULTI_NODE_DP_ERROR)
                    return False
                candidate.validation_warnings.append(SGLANG_MULTI_NODE_DP_ERROR)
            if message := self._rank_layout_issue(layout.tp, layout.pp, actual):
                self._add_message(message)
                return False
            local_ranks = layout.weight_shards * layout.dp // actual
            if min(counts) < local_ranks:
                self._add_message(
                    f"SGLang needs {local_ranks} GPUs on each of its {actual} nodes."
                )
                return False
        return super()._fits_parallelism(candidate)

    def _cal_effective_vram(self, gpu_type: str) -> float:
        """Calculate effective VRAM considering SGLang's memory management."""
        if (
            self._is_diffusion
            or self._mem_fraction_static_by_gpu_type.get(gpu_type) == 0
        ):
            return self._vram_claim
        return self._vram_claim / self._mem_fraction_static_by_gpu_type.get(gpu_type)

    def _usable_vram(
        self, total_vram: int, allocatable_vram: int, gpu_memory_utilization: float
    ) -> int:
        """SGLang takes the fraction of the VRAM that is free when it starts.

        Placements still reserve the fraction of the whole card. That is the most
        SGLang takes after a restart, when other instances may have left the GPU.
        """
        return int(allocatable_vram * gpu_memory_utilization)

    def _usable_vram_per_gpu(
        self, candidate: ModelInstanceScheduleCandidate
    ) -> List[int]:
        """Ranks that work together all take the budget of the one with least VRAM."""
        fractions = self._mem_fraction_static_by_gpu_type
        fraction = fractions.get(candidate.gpu_type) or fractions.get("*")
        if self._is_diffusion or not fraction:
            return super()._usable_vram_per_gpu(candidate)

        workers = {worker.id: worker for worker in self._evaluated_workers}
        members = [(candidate.worker, candidate.gpu_type, candidate.gpu_indexes)] + [
            (workers[member.worker_id], member.gpu_type, member.gpu_indexes)
            for member in candidate.subordinate_workers or []
        ]
        usable = []
        for worker, gpu_type, gpu_indexes in members:
            totals = self._get_worker_vram_totals(worker, gpu_type)
            allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
            usable.extend(
                self._usable_vram(
                    totals.get(index, 0), allocatable.vram.get(index, 0), fraction
                )
                for index in gpu_indexes or []
            )
        return [min(usable)] * len(usable) if usable else []

    def _manual_copy_vram_shortage(
        self, candidate: ModelInstanceScheduleCandidate
    ) -> Optional[str]:
        """A copy may fit an idle GPU but not the VRAM that is free now."""
        if self._is_diffusion or should_skip_gpu_count_check(
            self._model, backend_family=self._backend_family
        ):
            return None
        counts = [len(candidate.gpu_indexes or [])] + [
            len(member.gpu_indexes or [])
            for member in candidate.subordinate_workers or []
        ]
        try:
            layout = placement_parallelism(self._model, self._backend_family, counts)
        except ValueError:
            # The layout itself is reported when the candidate is validated.
            return None
        return self._copy_vram_shortage(layout, self._usable_vram_per_gpu(candidate))

    def _report_local_tp_mismatch(self) -> None:
        stages = self._local_tp_stages
        message = (
            f"SGLang --pp-size={stages} with local TP requires "
            f"{stages} workers with equal GPU counts."
        )
        if self._selected_gpu_workers:
            message += (
                " Set gpus_per_replica to PP times the number of GPUs per worker."
            )
        self._add_message(message)

    def _manual_multi_worker_sort_key(
        self, worker: Worker, gpu_memory_utilization: float, gpu_type: Optional[str]
    ) -> Tuple[int, ...]:
        """Prefer wider workers, then rank workers of equal width by VRAM."""
        fits, gpu_count = super()._manual_multi_worker_sort_key(
            worker, self._min_allocatable_ratio(gpu_type), gpu_type
        )
        return gpu_count, fits, self._worker_gpu_budget(worker, gpu_type)

    def _set_messages(self):
        """Set scheduling messages for SGLang."""
        if self._messages:
            return

        event_messages = {
            EVENT_ACTION_DEFAULT: "",
            EVENT_ACTION_MANUAL_MULTI: "",
            EVENT_ACTION_AUTO_MULTI_WORKER_MULTI_GPU: "",
            EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU: "",
            EVENT_ACTION_AUTO_SINGLE_GPU: "",
        }

        ram_messages = []
        for event in self._event_collector.events:
            if event.action == _EVENT_ACTION_RAM_NOT_ENOUGH:
                ram_messages.append(event.message)
            else:
                event_messages[event.action] = event.message

        messages = event_messages[EVENT_ACTION_DEFAULT] + "\n"
        if ram_messages:
            messages += str(ListMessageBuilder(ram_messages)) + "\n"
        for action in [
            EVENT_ACTION_MANUAL_MULTI,
            EVENT_ACTION_AUTO_MULTI_WORKER_MULTI_GPU,
            EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
            EVENT_ACTION_AUTO_SINGLE_GPU,
        ]:
            if event_messages[action]:
                messages += event_messages[action]
                break

        self._find_blocked_gpus(self._mem_fraction_static_by_gpu_type)

        self._messages.append(messages)

    def _add_message(self, message: str):
        # Several GPU sets can be rejected for the same reason.
        if message not in self._messages:
            self._messages.append(message)

    def get_messages(self) -> List[str]:
        return self._with_blocked_gpus(self._messages)

    def get_notes(self) -> List[str]:
        return self._messages

    async def select_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Get schedule candidates that fit the GPU resources requirement for SGLang.
        """

        self._evaluated_workers = workers

        # Initialize model parameters.
        await self._init_model_parameters(workers)

        lookup_estimate = LookupTableEstimate()
        if self._is_diffusion:
            self._vram_claim = await estimate_diffusion_model_vram(
                self._model, self._config.huggingface_token, workers
            )
        else:
            self.cal_mem_fraction_static(workers)
            lookup_estimate = await estimate_offloaded_lookup_tables(
                self._model,
                self._pretrained_config,
                self._config.huggingface_token,
                workers,
                backend_family=self._backend_family,
            )
            self._offloaded_ram = lookup_estimate.ram_bytes
            estimate_kwargs = (
                {"offloaded_weights": lookup_estimate.vram_bytes}
                if lookup_estimate.vram_bytes
                else {}
            )
            self._vram_claim = await estimate_model_vram(
                self._model, self._config.huggingface_token, workers, **estimate_kwargs
            )
        # Reserve one full table set per worker, assuming local DP sharing.
        # Pinned and file-backed storage use the same budget. File-backed tables
        # may use less resident RAM; dynamic residency and reclaimable page cache
        # are not modeled. Users can override the RAM claim if needed.
        self._ram_claim = get_model_ram_claim(self._model, self._offloaded_ram)

        log_selector_info(
            logger,
            "Calculated SGLang resource claim for model %s, VRAM claim: %s, RAM claim: %s",
            self._model.readable_source,
            self._vram_claim,
            self._ram_claim,
        )

        default_msg_list = ListMessageBuilder(
            f"The model requires approximately {byte_to_gib(self._vram_claim)} GiB of VRAM"
            f"{f' and {byte_to_gib(self._ram_claim)} GiB of RAM' if self._ram_claim > 0 else ''}."
        )
        if lookup_message := format_lookup_table_message(lookup_estimate, self._model):
            default_msg_list.append(lookup_message)
        max_mem_fraction_static = (
            max(self._mem_fraction_static_by_gpu_type.values())
            if self._mem_fraction_static_by_gpu_type
            else 0
        )
        if max_mem_fraction_static != 0 and not self._is_diffusion:
            default_msg_list.append(
                f"With --mem-fraction-static={max_mem_fraction_static}, "
                f"all GPUs combined need to provide at least {byte_to_gib(int(self._vram_claim / max_mem_fraction_static))} GiB of allocatable VRAM "
                f"and {gpu_utilization_requirement(max_mem_fraction_static)}."
            )
        self._event_collector.add(
            EventLevelEnum.INFO,
            EVENT_ACTION_DEFAULT,
            str(default_msg_list),
        )

        candidate_functions = [
            self.find_manual_gpu_selection_candidates,
            self.find_single_worker_single_gpu_full_offloading_candidates,
            self.find_single_worker_multi_gpu_full_offloading_candidates,
            self.find_multi_worker_multi_gpu_candidates,
        ]

        sort_workers_by_gpu_count(workers)

        for candidate_func in candidate_functions:

            if self.should_skip_candidate_func(candidate_func):
                continue

            logger.debug(
                f"SGLang model {self._model.readable_source}, filter candidates with resource fit selector: {candidate_func.__name__}"
            )

            candidates = candidate_func(workers)
            if not self._is_diffusion:
                candidates = [c for c in candidates if self._fits_parallelism(c)]
            if self._managed_sglang and candidates:
                candidates = reserve_sglang_smg_ram(candidates, self)
                if not candidates:
                    self._add_message(
                        "The primary Worker requires an additional "
                        f"{byte_to_gib(ROUTER_DEFAULT_MEMORY):g} GiB of RAM for SMG."
                    )

            if len(candidates) == 1 and candidates[0].overcommit:
                self._set_messages()

            if candidates:
                for candidate in candidates:
                    self._attach_validation(candidate)
                    candidate.estimated_vram_claim = self._vram_claim
                    if not candidate.overcommit:
                        candidate.usable_vram_per_gpu = min(
                            self._usable_vram_per_gpu(candidate), default=None
                        )
                    candidate.pretrained_config = self._pretrained_config
                return candidates

        self._set_messages()
        return []

    def _compute_ram_claim(
        self, vram_claim: Dict[int, int], static_ram: Optional[int] = None
    ) -> Optional[int]:
        """Add table storage to the local cache, honoring the total RAM override.

        With offloaded tables, recompute from the candidate's VRAM reservation
        because static_ram does not include a ratio-sized KV cache.
        """
        return get_computed_ram_claim(
            self._model,
            vram_claim,
            static_ram if not self._offloaded_ram else None,
            offloaded_ram=self._offloaded_ram,
        )

    def _worker_ram_fits(
        self, worker: Worker, vram_claim: Dict[int, int], gpu_type: Optional[str]
    ) -> bool:
        """Check the worker's full RAM claim and retain its refusal reason."""
        message = self._worker_ram_overcommit_message(
            worker, self._compute_ram_claim(vram_claim), gpu_type
        )
        if message:
            self._event_collector.add(
                EventLevelEnum.INFO, _EVENT_ACTION_RAM_NOT_ENOUGH, message
            )
        return not message

    def cal_mem_fraction_static(self, workers: List[Worker]):
        """Calculate mem_fraction_static for SGLang for all type gpus."""
        workers_by_gpu_type = group_workers_by_gpu_type(workers)
        valid_gpu_types = (
            set(self._selected_gpu_indexes_by_gpu_type_and_worker.keys())
            if self._selected_gpu_indexes_by_gpu_type_and_worker
            else set(workers_by_gpu_type.keys())
        )
        self._mem_fraction_static_by_gpu_type.update(
            {
                gpu_type: (
                    self._param_mem_fraction_static
                    if self._param_mem_fraction_static > 0
                    else MemFractionStaticCalculator(
                        self._model,
                        self._resource_view,
                        self._model_params,
                        gpu_type,
                        self._selected_gpu_indexes_by_gpu_type_and_worker,
                    )._cal_mem_fraction_static(workers_of_type)
                )
                for gpu_type, workers_of_type in workers_by_gpu_type.items()
                if gpu_type in valid_gpu_types
            }
        )

    def should_skip_candidate_func(self, candidate_func) -> bool:
        # Skip conditions for manual GPU selection.
        if (
            self._selected_gpu_workers
            and candidate_func != self.find_manual_gpu_selection_candidates
        ):
            return True

        # Skip conditions for distributed inference.
        if (
            not self._model.distributed_inference_across_workers
            and candidate_func == self.find_multi_worker_multi_gpu_candidates
        ):
            return True

        # SGLang Diffusion unsupported multi-worker
        if (
            is_image_or_video_model(self._model)
            and candidate_func == self.find_multi_worker_multi_gpu_candidates
        ):
            return True

        return False

    def find_manual_gpu_selection_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        request = RequestEstimateUsage(
            ram=self._ram_claim,
            vram=self._vram_claim,
        )
        multi_worker_block_reason = None
        if self._is_diffusion:
            request.vram = request.vram * self._gpu_count
            multi_worker_block_reason = "SGLang Diffusion requires GPUs on one worker."
        return self._find_manual_gpu_selection_candidates(
            workers,
            self._mem_fraction_static_by_gpu_type,
            request,
            self._event_collector,
            multi_worker_block_reason=multi_worker_block_reason,
        )

    def _manual_stage_width(self) -> Optional[int]:
        stages = self._local_tp_stages
        if (
            stages
            and self._model.distributed_inference_across_workers is not False
            and self._gpu_count < len(self._model.gpu_selector.gpu_ids)
            and self._gpu_count % stages == 0
        ):
            return self._gpu_count // stages
        return None

    def _manual_select_single_worker_multi_gpu_candidates(
        self,
        worker: Worker,
        gpu_indexes: List[int],
        gpu_memory_utilization: float,
        request: RequestEstimateUsage,
        gpu_type: Optional[str] = None,
    ) -> List[ModelInstanceScheduleCandidate]:
        # A single Worker cannot host two stages when TP fills its allocation.
        if self._manual_stage_width():
            return []
        return super()._manual_select_single_worker_multi_gpu_candidates(
            worker, gpu_indexes, gpu_memory_utilization, request, gpu_type
        )

    def _select_manual_stage_gpus(
        self, worker: Worker, width: int, fraction: float, gpu_type: Optional[str]
    ) -> None:
        # Manual selection supplies Worker copies with only the pinned GPUs.
        # Preserve the free-ratio order among devices that can host a rank.
        allocatable = self.get_worker_allocatable_resource(worker, gpu_type)

        def fits_rank(gpu):
            total = gpu.memory.total
            free = allocatable.vram.get(gpu.index, 0)
            usable = self._usable_vram(total, free, fraction)
            return (
                free / total >= fraction
                and usable * self._gpu_count >= self._vram_claim
            )

        devices = [
            gpu
            for gpu in worker.status.gpu_devices
            if gpu.memory and (gpu.memory.total or 0) > 0
        ]
        worker.status.gpu_devices = sorted(devices, key=fits_rank, reverse=True)[:width]

    def _manual_stage_sort_key(
        self, worker: Worker, fraction: float, gpu_type: Optional[str]
    ) -> Tuple[int, ...]:
        _, fits_ratio, budget = self._manual_multi_worker_sort_key(
            worker, fraction, gpu_type
        )
        vram = {
            gpu.index: int(gpu.memory.total * fraction)
            for gpu in worker.status.gpu_devices
        }
        fits = (
            fits_ratio
            and budget * self._gpu_count >= self._vram_claim
            and not self._worker_ram_overcommit_message(
                worker, self._compute_ram_claim(vram), gpu_type
            )
        )
        return fits, fits_ratio, budget

    def _candidate_members(
        self,
        candidate: ModelInstanceScheduleCandidate,
        workers_by_id: Dict[int, Worker],
    ) -> Optional[
        List[Tuple[Worker, Optional[str], List[int], Optional[ComputedResourceClaim]]]
    ]:
        members: List[
            Tuple[Worker, Optional[str], List[int], Optional[ComputedResourceClaim]]
        ] = [
            (
                candidate.worker,
                candidate.gpu_type,
                candidate.gpu_indexes or [],
                candidate.computed_resource_claim,
            )
        ]
        for sw in candidate.subordinate_workers or []:
            if sw.worker_id is None or sw.worker_id not in workers_by_id:
                return None
            members.append(
                (
                    workers_by_id[sw.worker_id],
                    sw.gpu_type,
                    sw.gpu_indexes or [],
                    sw.computed_resource_claim,
                )
            )
        return members

    def _candidate_requires_similar_vram(
        self, candidate: ModelInstanceScheduleCandidate
    ) -> bool:
        if not self._vram_balance_check_enabled() or not candidate.subordinate_workers:
            return False
        counts = [len(candidate.gpu_indexes or [])] + [
            len(sw.gpu_indexes or []) for sw in candidate.subordinate_workers
        ]
        try:
            layout = placement_parallelism(self._model, self._backend_family, counts)
        except ValueError:
            return False
        return layout.tp > 1

    def _candidate_has_similar_vram(
        self,
        candidate: ModelInstanceScheduleCandidate,
        workers_by_id: Dict[int, Worker],
    ) -> bool:
        members = self._candidate_members(candidate, workers_by_id)
        if members is None:
            return False
        vrams = []
        for worker, gpu_type, gpu_indexes, _ in members:
            allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
            vram_dict = (allocatable.vram or {}) if allocatable else {}
            for index in gpu_indexes:
                vrams.append(vram_dict.get(index, 0))
        return bool(vrams) and min(vrams) > 0 and max(vrams) * 0.9 <= min(vrams)

    def _manual_candidate_fits_parallelism(
        self, candidate: ModelInstanceScheduleCandidate
    ) -> bool:
        saved_messages = list(self._messages)
        saved_warnings = list(candidate.validation_warnings)
        try:
            return self._fits_parallelism(candidate)
        finally:
            self._messages = saved_messages
            candidate.validation_warnings = saved_warnings

    def _manual_candidate_rank(
        self,
        candidate: ModelInstanceScheduleCandidate,
        workers_by_id: Dict[int, Worker],
        gpu_memory_utilization: float,
        request: RequestEstimateUsage,
    ) -> Tuple[bool, bool, int]:
        members = self._candidate_members(candidate, workers_by_id)
        if members is None:
            return (False, False, 0)
        fits_ratio = True
        ram_ok = True
        total_ram = 0
        usable_list: List[int] = []
        counts: List[int] = []
        for worker, gpu_type, gpu_indexes, claim in members:
            counts.append(len(gpu_indexes))
            totals = self._get_worker_vram_totals(worker, gpu_type)
            allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
            vram_dict = (allocatable.vram or {}) if allocatable else {}
            claim_ram = claim.ram if claim else None
            total_ram += claim_ram or 0
            if self._worker_ram_overcommit_message(worker, claim_ram, gpu_type):
                ram_ok = False
            for index in gpu_indexes:
                total = totals.get(index, 0)
                free = vram_dict.get(index, 0)
                if gpu_memory_utilization > 0 and (
                    not total or free / total < gpu_memory_utilization
                ):
                    fits_ratio = False
                usable_list.append(
                    self._usable_vram(total, free, gpu_memory_utilization)
                )
        if request.ram > 0 and total_ram < request.ram:
            ram_ok = False
        min_usable = min(usable_list, default=0)
        vram_ok = bool(usable_list) and min_usable * len(usable_list) >= request.vram
        if (
            vram_ok
            and not self._is_diffusion
            and not should_skip_gpu_count_check(
                self._model, backend_family=self._backend_family
            )
        ):
            try:
                layout = placement_parallelism(
                    self._model, self._backend_family, counts
                )
            except ValueError:
                pass
            else:
                if self._copy_vram_shortage(layout, [min_usable] * len(usable_list)):
                    vram_ok = False
        return (fits_ratio and vram_ok and ram_ok, fits_ratio, min_usable)

    def _select_balanced_stage_workers(
        self,
        available: List[Worker],
        gpu_memory_utilization: float,
        gpu_type: Optional[str],
    ) -> List[Worker]:
        keys = {
            w.id: self._manual_stage_sort_key(w, gpu_memory_utilization, gpu_type)
            for w in available
        }
        fallback = available[: self._local_tp_stages]
        balanced_choices = [
            members[: self._local_tp_stages]
            for members in self._similar_worker_sets(available, gpu_type)
            if len(members) >= self._local_tp_stages
        ]
        if not balanced_choices:
            return fallback
        best_balanced = max(
            balanced_choices,
            key=lambda ch: (
                min(keys[w.id] for w in ch),
                tuple(keys[w.id] for w in ch),
            ),
        )
        if all(keys[w.id][0] for w in best_balanced):
            return best_balanced
        return fallback

    def _balanced_manual_groups(
        self,
        workers: List[Worker],
        gpu_memory_utilization: float,
        gpu_type: Optional[str],
    ) -> List[Tuple[int, List[Worker]]]:
        non_empty = [w for w in workers if w.status and w.status.gpu_devices]
        non_empty.sort(
            key=lambda w: self._manual_multi_worker_sort_key(
                w, gpu_memory_utilization, gpu_type
            ),
            reverse=True,
        )
        max_usable_by_worker: Dict[int, int] = {}
        for worker in non_empty:
            allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
            vram_dict = (allocatable.vram or {}) if allocatable else {}
            totals = self._get_worker_vram_totals(worker, gpu_type)
            max_usable_by_worker[worker.id] = max(
                (
                    self._usable_vram(
                        totals.get(gpu.index, 0),
                        vram_dict.get(gpu.index, 0),
                        gpu_memory_utilization,
                    )
                    for gpu in worker.status.gpu_devices
                ),
                default=0,
            )
        seen = set()
        groups: List[Tuple[int, List[Worker]]] = []
        for members in self._similar_worker_sets(non_empty, gpu_type):
            for group in (*self._split_by_gpu_count(members), members):
                if len(group) < 2:
                    continue
                if (
                    self._gpu_count
                    and sum(len(w.status.gpu_devices) for w in group) < self._gpu_count
                ):
                    continue
                sig = tuple(sorted(w.id for w in group))
                if sig not in seen:
                    seen.add(sig)
                    top_two = sorted(
                        (max_usable_by_worker[w.id] for w in group), reverse=True
                    )[:2]
                    groups.append((top_two[1], group))
        groups.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
        return groups[:_MAX_BALANCED_MANUAL_GROUPS]

    def _manual_select_balanced_multi_worker_candidates(
        self,
        workers: List[Worker],
        gpu_memory_utilization: float,
        request: RequestEstimateUsage,
        gpu_type: Optional[str] = None,
    ) -> List[ModelInstanceScheduleCandidate]:
        initial_messages = list(self._messages)
        default_candidates = super()._manual_select_multi_worker_multi_gpu_candidates(
            workers, gpu_memory_utilization, request, gpu_type
        )
        default_messages = list(self._messages)
        if (
            len(workers) < 2
            or not self._vram_balance_check_enabled()
            or (
                default_candidates
                and not self._candidate_requires_similar_vram(default_candidates[0])
            )
        ):
            return default_candidates

        workers_by_id = {w.id: w for w in workers}
        if default_candidates:
            default_cand = default_candidates[0]
            default_fits_par = self._manual_candidate_fits_parallelism(default_cand)
            default_rank = self._manual_candidate_rank(
                default_cand, workers_by_id, gpu_memory_utilization, request
            )
            default_balanced = self._candidate_has_similar_vram(
                default_cand, workers_by_id
            )
            if default_balanced and default_fits_par and default_rank[0]:
                self._messages = default_messages
                return default_candidates

        saved = list(self._messages)
        try:
            eligible_workers = [
                w
                for w in workers
                if w.status
                and w.status.gpu_devices
                and self._validate_distributed_limit_per_worker(w)
            ]
        finally:
            self._messages = saved
        if len(eligible_workers) < 2:
            self._messages = default_messages
            return default_candidates

        best_rank: Optional[Tuple[bool, bool, int]] = None
        best_candidate: Optional[ModelInstanceScheduleCandidate] = None
        for upper_bound, group in self._balanced_manual_groups(
            eligible_workers, gpu_memory_utilization, gpu_type
        ):
            if best_rank is not None and upper_bound <= best_rank[2]:
                break
            saved = list(self._messages)
            try:
                trial = super()._manual_select_multi_worker_multi_gpu_candidates(
                    group, gpu_memory_utilization, request, gpu_type
                )
            finally:
                self._messages = saved
            for candidate in trial:
                if (
                    self._candidate_requires_similar_vram(candidate)
                    and self._candidate_has_similar_vram(candidate, workers_by_id)
                    and self._manual_candidate_fits_parallelism(candidate)
                ):
                    rank = self._manual_candidate_rank(
                        candidate, workers_by_id, gpu_memory_utilization, request
                    )
                    if rank[0] and (best_rank is None or rank > best_rank):
                        best_rank = rank
                        best_candidate = candidate

        if best_candidate is None:
            self._messages = default_messages
            return default_candidates

        self._messages = initial_messages
        return [best_candidate]

    def _manual_select_multi_worker_multi_gpu_candidates(
        self,
        workers: List[Worker],
        gpu_memory_utilization: float,
        request: RequestEstimateUsage,
        gpu_type: Optional[str] = None,
    ) -> List[ModelInstanceScheduleCandidate]:
        width = self._manual_stage_width()
        if not width or all(len(w.status.gpu_devices) <= width for w in workers):
            return self._manual_select_balanced_multi_worker_candidates(
                workers, gpu_memory_utilization, request, gpu_type
            )

        eligible = []
        for worker in workers:
            self._select_manual_stage_gpus(
                worker, width, gpu_memory_utilization, gpu_type
            )
            if len(worker.status.gpu_devices) == width:
                eligible.append(worker)
        if len(eligible) < self._local_tp_stages:
            self._report_local_tp_mismatch()
            return []

        available = [
            worker
            for worker in eligible
            if self._validate_distributed_limit_per_worker(worker)
        ]
        if len(available) < self._local_tp_stages:
            return []
        available.sort(
            key=lambda worker: self._manual_stage_sort_key(
                worker, gpu_memory_utilization, gpu_type
            ),
            reverse=True,
        )
        selected = available[: self._local_tp_stages]
        if self._requires_similar_vram(width):
            selected = self._select_balanced_stage_workers(
                available, gpu_memory_utilization, gpu_type
            )
        return [
            _create_candidate(
                self._model,
                selected,
                gpu_memory_utilization,
                offloaded_ram=self._offloaded_ram,
            )
        ]

    def find_single_worker_single_gpu_full_offloading_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Find single worker single GPU candidates for SGLang.
        This function only handles automatic GPU selection.
        """
        if self._gpu_count is not None and self._gpu_count > 1:
            # Skip multi-GPU selection
            return []

        # Auto selection only
        candidates = []
        workers_by_gpu_type = group_workers_by_gpu_type(workers)
        for gpu_type, workers_of_type in workers_by_gpu_type.items():
            for worker in workers_of_type:
                worker_candidates = (
                    self._find_single_worker_single_gpu_full_offloading_candidates(
                        worker, gpu_type
                    )
                )
                candidates.extend(worker_candidates)

        return candidates

    def _find_single_worker_single_gpu_full_offloading_candidates(
        self, worker: Worker, gpu_type: Optional[str] = None
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Find single worker single gpu full offloading candidates for the model instance with worker.
        requires: worker.status.gpu_devices is not None
        """

        candidates = []

        allocatable = self.get_worker_allocatable_resource(worker, gpu_type)

        if not self._worker_ram_fits(worker, {}, gpu_type):
            return []

        if not worker.status.gpu_devices:
            return []

        for _, gpu in enumerate(worker.status.gpu_devices):
            if not gpu.memory or not gpu.memory.total:
                continue

            gpu_index = gpu.index
            allocatable_vram = allocatable.vram.get(gpu_index, 0)
            allocatable_gpu_utilization = allocatable_vram / gpu.memory.total

            if allocatable_vram > self._largest_single_gpu_vram:
                self._largest_single_gpu_vram = allocatable_vram
                self._largest_single_gpu_vram_utilization = allocatable_gpu_utilization
            fraction = self._mem_fraction_static_by_gpu_type.get(gpu_type)
            if fraction and not self._is_diffusion:
                self._reserved_vram = max(
                    self._reserved_vram, int(gpu.memory.total * fraction)
                )

            exceeds_vram = self._vram_claim > (
                gpu.memory.total
                if self._is_diffusion
                else self._usable_vram(gpu.memory.total, allocatable_vram, fraction)
            )
            exceeds_memory_utilization = (
                not self._is_diffusion
                and allocatable_gpu_utilization
                < self._mem_fraction_static_by_gpu_type.get(gpu_type)
            )
            if exceeds_vram or exceeds_memory_utilization:
                continue

            request_usage = (
                RequestEstimateUsage(ram=self._ram_claim, vram=self._vram_claim)
                if self._is_diffusion
                else None
            )
            vram_claim = self._get_worker_resource_claim(
                worker,
                [gpu_index],
                (
                    self._mem_fraction_static_by_gpu_type.get(gpu_type)
                    if not self._is_diffusion
                    else 0
                ),
                request=request_usage,
                gpu_type=gpu_type,
            )
            if not self._worker_ram_fits(worker, vram_claim, gpu_type):
                continue
            candidates.append(
                ModelInstanceScheduleCandidate(
                    worker=worker,
                    gpu_type=gpu.type,
                    gpu_indexes=[gpu_index],
                    computed_resource_claim=ComputedResourceClaim(
                        vram=vram_claim,
                        ram=self._compute_ram_claim(vram_claim),
                        vram_utilization=self._mem_fraction_static_by_gpu_type.get(
                            gpu_type
                        ),
                    ),
                )
            )

        if not candidates:
            event_msg = f"The current available GPU only has {byte_to_gib(self._largest_single_gpu_vram)} GiB allocatable VRAM."
            if (
                self._mem_fraction_static_by_gpu_type.get(gpu_type) != 0
                and not self._is_diffusion
            ):
                event_msg = (
                    event_msg.rstrip(".")
                    + f" ({(self._largest_single_gpu_vram_utilization * 100):.2f}%)."
                )
            self._event_collector.add(
                EventLevelEnum.INFO,
                EVENT_ACTION_AUTO_SINGLE_GPU,
                str(ListMessageBuilder(event_msg)),
            )

        return candidates

    def find_single_worker_multi_gpu_full_offloading_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Find single worker multi GPU candidates for SGLang.
        This function only handles automatic GPU selection.
        """
        if self._gpu_count == 1:
            return []
        candidates = []

        workers_by_gpu_type = group_workers_by_gpu_type(workers)
        for gpu_type, workers_of_type in workers_by_gpu_type.items():
            for worker in workers_of_type:
                worker_candidates = (
                    self._find_single_worker_multi_gpu_full_offloading_candidates(
                        worker, gpu_type
                    )
                )
                candidates.extend(worker_candidates)

        return candidates

    def _min_allocatable_ratio(self, gpu_type: Optional[str]) -> float:
        """The share of its VRAM a GPU must have allocatable to be used."""
        if self._is_diffusion:
            return 0
        return self._mem_fraction_static_by_gpu_type.get(gpu_type) or 0

    def _record_multi_gpu_capacity(
        self,
        worker: Worker,
        gpu_type: Optional[str],
        gpu_groups: List[List[WorkerGPUInfo]],
    ) -> None:
        """Remember the largest worker and the best usable group for a refusal message.

        Args:
            worker: The worker to measure.
            gpu_type: The GPU type being placed.
            gpu_groups: The worker's GPUs that meet the ratio, grouped by similar
                allocatable VRAM.
        """
        fraction = self._mem_fraction_static_by_gpu_type.get(gpu_type) or 0
        allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
        usable = {
            gpu.index: self._usable_vram(
                gpu.memory.total, allocatable.vram.get(gpu.index, 0), fraction
            )
            for gpu in worker.status.gpu_devices
            if gpu.memory
            and gpu.memory.total
            and allocatable.vram.get(gpu.index, 0) / gpu.memory.total >= fraction
        }
        # Ranks that work together all take the budget of the one with least VRAM.
        group_claims = [
            [min(usable[info.gpu_device.index] for info in group)] * len(group)
            for group in gpu_groups
            if len(group) > 1
        ]
        best_group = max(group_claims, key=sum, default=[])
        if sum(best_group) > self._best_multi_gpu_group_vram:
            self._best_multi_gpu_group_vram = sum(best_group)
            self._best_multi_gpu_group_size = len(best_group)

        worker_vram = sum(allocatable.vram.values())
        if (
            self._largest_multi_gpu_total
            and worker_vram <= self._largest_multi_gpu_vram
        ):
            return

        self._largest_multi_gpu_vram = worker_vram
        self._largest_multi_gpu_total = len(worker.status.gpu_devices)
        self._largest_multi_gpu_utilization_satisfied_count = len(usable)
        self._largest_multi_gpu_usable_vram = sum(usable.values())
        self._largest_multi_gpu_group_vram = sum(best_group)

    def _single_worker_candidate(
        self,
        worker: Worker,
        gpu_type: Optional[str],
        gpu_indexes: List[int],
        vram_claim: Dict[int, int],
        fraction: Optional[float],
    ) -> Optional[ModelInstanceScheduleCandidate]:
        """Build a multi-GPU candidate, or None if RAM or a model copy does not fit."""
        if not self._worker_ram_fits(worker, vram_claim, gpu_type):
            return None
        candidate = ModelInstanceScheduleCandidate(
            worker=worker,
            gpu_type=gpu_type,
            gpu_indexes=gpu_indexes,
            computed_resource_claim=ComputedResourceClaim(
                vram=vram_claim,
                ram=self._compute_ram_claim(vram_claim),
                vram_utilization=fraction,
            ),
        )
        if not self._is_diffusion and not self._fits_parallelism(candidate):
            return None
        # Same reason as the single-GPU scan above: `get_resource_claim`
        # quotes this in a group's refusal, and a multi-GPU member
        # without it falls back to the weights estimate — smaller than
        # what the engine seizes, by a factor of the card count.
        self._reserved_vram = max(self._reserved_vram, sum(vram_claim.values()))
        return candidate

    def _find_single_worker_multi_gpu_full_offloading_candidates(  # noqa: C901
        self, worker: Worker, gpu_type: Optional[str] = None
    ) -> List[ModelInstanceScheduleCandidate]:
        """Find single worker multi GPU candidates for a specific worker."""
        if not worker.status.gpu_devices or len(worker.status.gpu_devices) < 2:
            return []
        if not self._worker_ram_fits(worker, {}, gpu_type):
            return []

        # SGLang performs VRAM balancing checks. We group all GPUs based on available VRAM capacity
        gpu_group = group_worker_gpu_by_memory(
            [worker],
            ram_claim=self._ram_claim,
            gpu_type=gpu_type,
            resource_view=self._resource_view,
            min_allocatable_ratio=self._min_allocatable_ratio(gpu_type),
        )

        if not self._is_diffusion:
            self._record_multi_gpu_capacity(worker, gpu_type, gpu_group)

        fraction = self._mem_fraction_static_by_gpu_type.get(gpu_type)
        for info in gpu_group:
            gpu_list = info
            if self._is_diffusion and any(
                gpu.allocatable_vram < self._cal_effective_vram(gpu_type)
                for gpu in gpu_list
            ):
                continue
            total_allocatable_vram = sum(gpu.allocatable_vram for gpu in gpu_list)

            if not gpu_list or len(gpu_list) < 2:
                continue

            if (
                self._is_diffusion
                and total_allocatable_vram > self._largest_multi_gpu_vram
            ):
                self._largest_multi_gpu_vram = total_allocatable_vram
                self._best_multi_gpu_group_size = len(gpu_list)

            if total_allocatable_vram < self._cal_effective_vram(gpu_type):
                continue

            # Sort by vram in descending order
            sorted_gpu_devices: list[WorkerGPUInfo] = sorted(
                gpu_list,
                key=lambda gpu: gpu.allocatable_vram,
                reverse=True,
            )

            gpu_indexes = []
            vram_claim: Dict[int, int] = {}
            for gpu_device in sorted_gpu_devices:
                gpu = gpu_device.gpu_device
                gpu_indexes.append(gpu.index)
                gpu_sum = len(gpu_indexes)
                if self._is_diffusion:
                    vram_claim[gpu.index] = int(gpu_device.allocatable_vram)
                    usable_vram = sum(vram_claim.values())
                else:
                    vram_claim[gpu.index] = int(gpu.memory.total * fraction)
                    # GPUs are in descending order, so this one has least VRAM and
                    # sets the budget of all.
                    usable_vram = gpu_sum * self._usable_vram(
                        gpu.memory.total, gpu_device.allocatable_vram, fraction
                    )

                if self._gpu_count and gpu_sum < self._gpu_count:
                    continue
                if usable_vram >= self._vram_claim and self._allows_tp_width(
                    self._tp_size if self._explicit_parallelism else gpu_sum
                ):
                    candidate = self._single_worker_candidate(
                        worker, gpu_type, gpu_indexes, vram_claim, fraction
                    )
                    if candidate:
                        return [candidate]
                    break
                if self._gpu_count:
                    break

        event_msg_list = []
        if message := self._single_worker_tp_error(self._best_multi_gpu_group_size):
            event_msg_list.append(message)
        # Changing the tensor parallel size does not help when VRAM is short, so the
        # shortage is reported next to the parallelism error.
        vram_is_short = (
            not self._is_diffusion
            and self._best_multi_gpu_group_vram < self._vram_claim
        )

        # Nothing was measured: no worker offered a GPU set this branch could
        # size, so the counters are still at their initial zero. Printing them
        # says "this cluster has 0 of 0 GPUs and 0.00 GiB", which reads as an
        # empty fleet and contradicts the filter lines above it ("Matched 1/2
        # workers by READY status"). An absence of measurement has to say so.
        #
        # Diffusion is exempt: its sentence is built from the per-GPU claim
        # rather than from these counters, so it says something true whether
        # or not any worker was sized.
        if (
            len(event_msg_list) == 0
            and not self._is_diffusion
            and self._largest_multi_gpu_total == 0
        ):
            event_msg_list.append(
                "No worker offered a GPU set that could be sized for this model."
            )
        elif len(event_msg_list) == 0 or vram_is_short:
            fraction = self._mem_fraction_static_by_gpu_type.get(gpu_type)
            if self._is_diffusion:
                event_msg = f"SGLang Diffusion requires each GPU to provide {byte_to_gib(int(self._cal_effective_vram(gpu_type)))} GiB of allocatable VRAM when running in parallel."
            else:
                event_msg = f"The largest available worker has {byte_to_gib(self._largest_multi_gpu_vram):.2f} GiB allocatable VRAM."
            if fraction != 0 and not self._is_diffusion:
                event_msg = (
                    event_msg.rstrip(".")
                    + f", {self._largest_multi_gpu_utilization_satisfied_count}/{self._largest_multi_gpu_total} of GPUs meet the VRAM utilization ratio, providing {byte_to_gib(self._largest_multi_gpu_usable_vram):.2f} GiB of allocatable VRAM."
                )
                if (
                    self._largest_multi_gpu_utilization_satisfied_count > 1
                    and self._largest_multi_gpu_group_vram
                    < self._largest_multi_gpu_usable_vram
                ):
                    event_msg += f" SGLang can combine at most {byte_to_gib(self._largest_multi_gpu_group_vram):.2f} GiB of it, because it needs GPUs with similar allocatable VRAM."
            event_msg_list.append(event_msg)

        self._event_collector.add(
            EventLevelEnum.INFO,
            EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
            str(ListMessageBuilder(event_msg_list)),
        )

        return []

    def find_multi_worker_multi_gpu_candidates(
        self, workers: List[Worker], gpu_type: Optional[str] = None
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Find multi worker multi GPU candidates for SGLang.
        This function only handles automatic multi-worker selection.
        """

        candidates = []

        workers_by_gpu_type = group_workers_by_gpu_type(workers)
        for gpu_type, workers_of_type in workers_by_gpu_type.items():
            candidates.extend(
                self.auto_select_multi_worker_multi_gpu_candidates(
                    workers_of_type, gpu_type
                )
            )

        return candidates

    def _vram_balance_check_enabled(self) -> bool:
        check = (self._model.env or {}).get(_VRAM_BALANCE_CHECK_ENV)
        return str(check).lower() not in ("false", "0", "no", "n")

    def _requires_similar_vram(self, gpus_per_worker: int) -> bool:
        """Whether SGLang refuses to start on workers with different free VRAM.

        With tensor parallelism, every GPU of all pipeline stages needs at least 90%
        of the free VRAM of any other.
        """
        if not self._vram_balance_check_enabled():
            return False
        layout = placement_parallelism(
            self._model, self._backend_family, [gpus_per_worker] * 2
        )
        return layout.tp > 1

    def _similar_worker_sets(
        self, workers: List[Worker], gpu_type: Optional[str]
    ) -> List[List[Worker]]:
        """The largest sets of workers with similar allocatable VRAM on all GPUs.

        Sets are in ascending order of VRAM and may overlap: a worker can be similar
        to two others that are not similar to each other.

        VRAM reserved for the system counts as used, because it usually stands for
        programs that GPUStack does not manage, and SGLang finds less free VRAM then.
        """
        vram_ranges = []
        for worker in workers:
            allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
            vram = [
                allocatable.vram.get(gpu.index, 0) for gpu in worker.status.gpu_devices
            ]
            vram_ranges.append((min(vram), max(vram)))

        similar_sets: List[List[int]] = []
        for floor in sorted({lowest for lowest, _ in vram_ranges}):
            members = [
                position
                for position, (lowest, highest) in enumerate(vram_ranges)
                if lowest >= floor and highest * 0.9 <= floor
            ]
            if members and not (
                similar_sets and set(members).issubset(similar_sets[-1])
            ):
                similar_sets.append(members)
        return [[workers[position] for position in members] for members in similar_sets]

    @staticmethod
    def _split_by_gpu_count(workers: List[Worker]) -> List[List[Worker]]:
        """Split workers by their number of GPUs, the highest number first."""
        by_count = defaultdict(list)
        for worker in workers:
            by_count[len(worker.status.gpu_devices)].append(worker)
        return [by_count[count] for count in sorted(by_count, reverse=True)]

    def _worker_pools(
        self, workers: List[Worker], gpu_type: Optional[str]
    ) -> List[List[Worker]]:
        """Workers with the same number of GPUs that can run one model together.

        Args:
            workers: Workers that can each join a placement.
            gpu_type: The GPU type being placed.

        Returns:
            The pools in the order to try them. Those with similar VRAM come first,
            the smallest VRAM before the others, so that no more is taken than needed.
        """
        pools = [
            pool
            for members in self._similar_worker_sets(workers, gpu_type)
            for pool in self._split_by_gpu_count(members)
        ]
        pools.extend(
            pool
            for pool in self._split_by_gpu_count(workers)
            if not self._requires_similar_vram(len(pool[0].status.gpu_devices))
        )
        return pools

    def _worker_gpu_budget(self, worker: Worker, gpu_type: Optional[str]) -> int:
        """The VRAM SGLang can use on each GPU when it takes the whole worker."""
        fraction = self._mem_fraction_static_by_gpu_type.get(gpu_type) or 0
        allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
        return min(
            (
                self._usable_vram(
                    gpu.memory.total if gpu.memory else 0,
                    allocatable.vram.get(gpu.index, 0),
                    fraction,
                )
                for gpu in worker.status.gpu_devices
            ),
            # None of the GPUs selected on this worker may be schedulable.
            default=0,
        )

    def _workers_by_gpu_budget(
        self, workers: List[Worker], gpu_type: Optional[str]
    ) -> List[Worker]:
        """The workers that can join a placement, those with most VRAM first.

        The worker with least VRAM sets the budget of all, so taking them in this
        order gives the largest budget for any number of workers.
        """
        fraction = self._mem_fraction_static_by_gpu_type.get(gpu_type) or 0
        ratio = self._min_allocatable_ratio(gpu_type)
        usable_workers = [
            worker
            for worker in workers
            if self._worker_gpus_meet_ratio(worker, gpu_type, ratio)
            and self._worker_ram_fits(
                worker,
                {
                    gpu.index: int(gpu.memory.total * fraction)
                    for gpu in worker.status.gpu_devices
                },
                gpu_type,
            )
        ]
        return sorted(
            usable_workers,
            key=lambda worker: self._worker_gpu_budget(worker, gpu_type),
            reverse=True,
        )

    def auto_select_multi_worker_multi_gpu_candidates(
        self, workers: List[Worker], gpu_type: Optional[str] = None
    ) -> List[ModelInstanceScheduleCandidate]:
        """Auto select multi worker multi GPU candidates for SGLang."""
        # A worker joins with all of its GPUs, so only equal GPU counts combine.
        workers_by_gpu_count = defaultdict(list)
        for worker in workers:
            if worker.status and worker.status.gpu_devices:
                workers_by_gpu_count[len(worker.status.gpu_devices)].append(worker)
        workers_by_gpu_count = {
            gpu_count: group
            for gpu_count, group in workers_by_gpu_count.items()
            if len(group) > 1 and self._can_span_workers(gpu_count)
        }
        usable_workers = self._workers_by_gpu_budget(
            [worker for group in workers_by_gpu_count.values() for worker in group],
            gpu_type,
        )

        # Store the optimal combination info to show
        workers_combination: List[Worker] = []
        largest_vram = 0
        pools = self._worker_pools(usable_workers, gpu_type)
        for pool in pools:
            for size, vram_sum in self._combination_sizes(pool, gpu_type):
                if vram_sum > largest_vram:
                    workers_combination = pool[:size]
                    largest_vram = vram_sum
                if not self._is_full_combination(pool, size):
                    continue
                if vram_sum < self._vram_claim:
                    continue
                candidate = _create_candidate(
                    self._model,
                    pool[:size],
                    self._mem_fraction_static_by_gpu_type.get(gpu_type),
                    offloaded_ram=self._offloaded_ram,
                )
                if self._fits_parallelism(candidate):
                    return [candidate]

        self._report_no_worker_combination(
            workers_by_gpu_count,
            usable_workers,
            pools,
            workers_combination,
            largest_vram,
            gpu_type,
        )
        return []

    def _combination_sizes(
        self, pool: List[Worker], gpu_type: Optional[str]
    ) -> List[Tuple[int, int]]:
        """How many workers of the pool to take, and the VRAM they provide together.

        Args:
            pool: Workers with the same number of GPUs, those with most VRAM first.
            gpu_type: The GPU type being placed.
        """
        gpu_count = len(pool[0].status.gpu_devices)
        return [
            (size, size * gpu_count * self._worker_gpu_budget(worker, gpu_type))
            for size, worker in enumerate(pool, start=1)
            if not self._gpu_count or size * gpu_count <= self._gpu_count
        ]

    def _is_full_combination(self, pool: List[Worker], size: int) -> bool:
        """Whether that many workers of the pool have all GPUs a replica needs."""
        gpu_count = len(pool[0].status.gpu_devices)
        return size > 1 and size * gpu_count >= self._gpu_count

    def _full_combination_vram(
        self, pools: List[List[Worker]], gpu_type: Optional[str]
    ) -> int:
        """The most VRAM that workers of one pool with all required GPUs provide."""
        return max(
            (
                vram_sum
                for pool in pools
                for size, vram_sum in self._combination_sizes(pool, gpu_type)
                if self._is_full_combination(pool, size)
            ),
            default=0,
        )

    def _report_no_worker_combination(
        self,
        workers_by_gpu_count: Dict[int, List[Worker]],
        usable_workers: List[Worker],
        pools: List[List[Worker]],
        workers_combination: List[Worker],
        largest_vram: int,
        gpu_type: Optional[str],
    ) -> None:
        """Explain why no workers were combined.

        Args:
            workers_by_gpu_count: The workers considered, by their number of GPUs.
            usable_workers: Those that can join a placement, with most VRAM first.
            pools: Those that SGLang can start on together.
            workers_combination: The combination with most VRAM, if any.
            largest_vram: The VRAM that combination provides.
            gpu_type: The GPU type being placed.
        """
        if not usable_workers:
            # The single-worker messages tell what is wrong with the GPUs.
            return

        event_message = ListMessageBuilder([])
        if workers_combination:
            worker_names = [worker.name for worker in workers_combination]
            worker_names_msg = (
                str(worker_names[:3]).rstrip("]")
                + f"...(more {len(worker_names) - 3})]"
                if len(worker_names) > 3
                else str(worker_names)
            )
            message = f"The optimal combination {worker_names_msg} provides {byte_to_gib(largest_vram)} GiB of allocatable VRAM."
            gpu_count = len(workers_combination[0].status.gpu_devices)
            unusable_count = len(workers_by_gpu_count[gpu_count]) - sum(
                len(worker.status.gpu_devices) == gpu_count for worker in usable_workers
            )
            if unusable_count > 0:
                message += f" There are {unusable_count} {'workers' if unusable_count > 1 else 'worker'} that can provide {gpu_count} {'GPUs' if gpu_count > 1 else 'GPU'}, as the workers in the combination, but some GPUs among them fail to meet requirements."
            event_message.append(message)

        # The largest combination can be one worker with too few GPUs, so compare
        # only combinations that a replica could run on.
        similar_vram = self._full_combination_vram(pools, gpu_type)
        any_vram = self._full_combination_vram(
            self._split_by_gpu_count(usable_workers), gpu_type
        )
        if similar_vram < self._vram_claim <= any_vram:
            event_message.append(
                f"Workers with different allocatable VRAM could provide {byte_to_gib(any_vram)} GiB together, but SGLang needs GPUs with similar allocatable VRAM. "
                f"To turn off this check, set {_VRAM_BALANCE_CHECK_ENV}=false in the model's environment variables."
            )

        event_message.append(
            "Cannot find a suitable worker combination to run the model in distributed mode. "
            "If you are confident that the resources are sufficient, you may manually schedule the model by selecting the workers and GPUs."
        )
        self._event_collector.add(
            EventLevelEnum.INFO,
            EVENT_ACTION_AUTO_MULTI_WORKER_MULTI_GPU,
            str(event_message),
        )


def _create_candidate(
    model: Model,
    selected_workers: List[Worker],
    mem_fraction_static: float = 0.9,
    *,
    offloaded_ram: int = 0,
) -> ModelInstanceScheduleCandidate:
    """Create a candidate with SGLang-specific parameters and primary node confirmation."""
    if not selected_workers:
        raise ValueError("No workers provided for candidate creation")

    # Primary worker is the first one (with most GPUs)
    primary_worker = selected_workers[0]
    subordinate_workers = []

    # Calculate primary worker resources
    primary_gpu_indexes = []
    primary_vram_claim = {}
    gpu_type = None

    for gpu in primary_worker.status.gpu_devices:
        primary_gpu_indexes.append(gpu.index)
        primary_vram_claim[gpu.index] = int(gpu.memory.total * mem_fraction_static)
        gpu_type = gpu.type

    # Process subordinate workers if any
    if len(selected_workers) > 1:
        for worker in selected_workers[1:]:
            gpu_indexes = []
            vram_claim = {}

            if worker.status.gpu_devices:
                for gpu in worker.status.gpu_devices:
                    gpu_indexes.append(gpu.index)
                    vram_claim[gpu.index] = int(gpu.memory.total * mem_fraction_static)

            subordinate_worker = ModelInstanceSubordinateWorker(
                worker_id=worker.id,
                worker_name=worker.name,
                worker_ip=worker.ip,
                worker_ifname=worker.ifname,
                total_gpus=len(gpu_indexes),
                gpu_type=gpu_type,
                gpu_indexes=gpu_indexes,
                computed_resource_claim=ComputedResourceClaim(
                    vram=vram_claim,
                    ram=get_computed_ram_claim(
                        model, vram_claim, offloaded_ram=offloaded_ram
                    ),
                    vram_utilization=mem_fraction_static,
                ),
            )
            subordinate_workers.append(subordinate_worker)

    computed_resource_claim = ComputedResourceClaim(
        vram=primary_vram_claim,
        ram=get_computed_ram_claim(
            model, primary_vram_claim, offloaded_ram=offloaded_ram
        ),
    )

    return ModelInstanceScheduleCandidate(
        worker=primary_worker,
        gpu_type=gpu_type,
        gpu_indexes=primary_gpu_indexes,
        computed_resource_claim=computed_resource_claim,
        subordinate_workers=subordinate_workers if subordinate_workers else None,
    )


class MemFractionStaticCalculator:
    _model: Model
    _gpu_type: Optional[str]
    _chunked_prefill_size: Optional[int]
    _cuda_graph_max_bs: Optional[int]
    _enable_dp_attention: Optional[bool]
    _speculative_algorithm: Optional[str]
    _tp_size: int
    _pp_size: int
    _dp_size: int
    _max_pp_size: int

    # Model hyperparameters.
    _model_params: ModelParameters

    _selected_gpu_indexes_by_gpu_type_and_worker: Dict[str, Dict[int, List[int]]] = {}

    def __init__(
        self,
        model: Model,
        resource_view: ResourceView,
        model_params: ModelParameters,
        gpu_type: str,
        selected_gpu_indexes_by_gpu_type_and_worker: Dict[str, Dict[int, List[int]]],
    ) -> None:
        self._resource_view = resource_view
        self._model = model
        self._model_params = model_params
        self._gpu_type = gpu_type
        self._selected_gpu_indexes_by_gpu_type_and_worker = (
            selected_gpu_indexes_by_gpu_type_and_worker
        )

        self._chunked_prefill_size = find_int_parameter(
            self._model.backend_parameters, ["chunked-prefill-size"]
        )
        self._cuda_graph_max_bs = find_int_parameter(
            self._model.backend_parameters, ["cuda-graph-max-bs"]
        )
        self._dp_size, _, self._enable_dp_attention = sglang_parallelism(
            model.backend_parameters
        )
        self._speculative_algorithm = sglang_speculative_algorithm(model)
        self._tp_size = (
            find_int_parameter(
                model.backend_parameters, ["tp-size", "tensor-parallel-size", "tp"]
            )
            or 1
        )
        self._pp_size = (
            find_int_parameter(
                model.backend_parameters, ["pp-size", "pipeline-parallel-size"]
            )
            or 1
        )
        self._max_pp_size = max(
            self._pp_size,
            len(
                self._selected_gpu_indexes_by_gpu_type_and_worker.get(
                    self._gpu_type, {}
                )
            ),
        )

        self._select_tp_size = max(
            [self._tp_size]
            + [
                len(gpu_indexes)
                for gpu_indexes in self._selected_gpu_indexes_by_gpu_type_and_worker.get(
                    self._gpu_type, {}
                ).values()
            ]
        )

    def _cal_mem_fraction_static(self, workers: List[Worker]) -> float:  # noqa: C901
        """
        Adapted from sglang's server_args memory fraction logic.
        Logic of SGLang set default mem_fraction_static:
        https://github.com/sgl-project/sglang/blob/037c3982af4a996f41b38cacf59f0be24b8699f8/python/sglang/srt/server_args.py#L751-L919
        note: we largely maintained the same code structure and logic, except we removed some assignments unrelated to the calculation of mem_fraction_static.
        Args:
            workers: List of workers used to determine GPU memory characteristics, the input workers should only contain same type GPUs.
        """
        # The same-type precondition above, enforced rather than trusted.
        # Every branch below reads the fleet as one kind of machine: `_is_npu`
        # answers `any(...)`, so a single Ascend worker in the list sends
        # NVIDIA cards down the NPU thresholds, and `_get_min_gpu_sum` takes a
        # minimum across the whole list, so the smallest card sizes the
        # largest. Neither fails — together they return a plausible wrong
        # fraction, and a wrong `mem_fraction_static` is an OOM at startup or
        # VRAM left unused, discovered nowhere near here.
        #
        # Today's only caller groups by GPU type first. This is what keeps that
        # true for the next one, and it degrades rather than raises: 0 is the
        # value this field is initialised with and the one `_cal_effective_vram`
        # reads as «no adjustment», so a violated precondition costs SGLang's
        # own default instead of a scheduling pass.
        gpu_types = {
            gpu.type
            for worker in workers
            for gpu in ((worker.status and worker.status.gpu_devices) or [])
        }
        if len(gpu_types) > 1:
            logger.warning(
                "mem_fraction_static was asked for across more than one GPU "
                "type (%s); leaving it unset rather than sizing every card by "
                "one of them.",
                ", ".join(sorted(str(t) for t in gpu_types)),
            )
            return 0

        # Not dead despite the caller consulting `_param_mem_fraction_static`
        # first: that gate is `> 0`, so an explicit `--mem-fraction-static=0`
        # arrives here. Returning None then divided by None in
        # `_cal_effective_vram`.
        if find_parameter(self._model.backend_parameters, ["mem-fraction-static"]):
            return 0

        is_npu = self._is_npu(workers)
        gpu_mem_bytes = self._get_min_gpu_sum(workers)
        gpu_mem = byte_to_mib(gpu_mem_bytes)
        # Step 1: Use the minimum GPU memory of all workers to calculate _chunked_prefill_size and _cuda_graph_max_bs.
        if gpu_mem:
            if gpu_mem < 20 * 1024:
                # T4, 4080
                # (_chunked_prefill_size 2k, _cuda_graph_max_bs 8)
                if self._chunked_prefill_size is None:
                    self._chunked_prefill_size = 2048
                if self._cuda_graph_max_bs is None:
                    self._cuda_graph_max_bs = 8
            elif is_npu and gpu_mem < 32 * 1024:
                # Atlas A2B4
                # (_chunked_prefill_size 32k, _cuda_graph_max_bs 16 if tp < 4 else 64)
                if self._chunked_prefill_size is None:
                    self._chunked_prefill_size = 32768
                if self._cuda_graph_max_bs is None:
                    if self._get_max_tp_size() < 4:
                        self._cuda_graph_max_bs = 16
                    else:
                        self._cuda_graph_max_bs = 64
            elif gpu_mem < 35 * 1024:
                # A10, 4090, 5090
                # (_chunked_prefill_size 2k, _cuda_graph_max_bs 24 if tp < 4 else 80)
                if self._chunked_prefill_size is None:
                    self._chunked_prefill_size = 2048
                if self._cuda_graph_max_bs is None:
                    # Based on detailed statistics, when serving TP1/TP2 models on lower-end GPUs with HBM < 35GB, you can either disable cuda graph or set `_cuda_graph_max_bs` to a very small value to reduce the memory overhead of creating cuda graphs, with almost no impact on performance.
                    # However, when serving models with TP4 or TP8, we need to enable cuda graph to maintain high performance. In this case, we can set `_cuda_graph_max_bs` to 80 (half of the default value 160) to reduce the memory overhead of creating cuda graphs. Looking at the logs
                    # from TP4 serving of qwen2-72b, a value of 80 is sufficient and can reduce the memory overhead of creating cuda graphs on lower-end GPUs compared to the original 160, avoiding OOM issues.
                    if self._get_max_tp_size() < 4:
                        self._cuda_graph_max_bs = 24
                    else:
                        self._cuda_graph_max_bs = 80
            elif gpu_mem < 60 * 1024:
                # A100 (40GB), L40,
                # (_chunked_prefill_size 4k, _cuda_graph_max_bs 32 if tp < 4 else 160)
                if self._chunked_prefill_size is None:
                    self._chunked_prefill_size = 4096
                if self._cuda_graph_max_bs is None:
                    if self._get_max_tp_size() < 4:
                        self._cuda_graph_max_bs = 32
                    else:
                        self._cuda_graph_max_bs = 160
            elif is_npu and gpu_mem < 64 * 1024:
                # Atlas A2 and Atlas A3
                # (_chunked_prefill_size 32k, _cuda_graph_max_bs 64 if tp < 4 else 128)
                if self._chunked_prefill_size is None:
                    self._chunked_prefill_size = 32768
                if self._cuda_graph_max_bs is None:
                    if self._get_max_tp_size() < 4:
                        self._cuda_graph_max_bs = 64
                    else:
                        self._cuda_graph_max_bs = 128
            elif gpu_mem < 90 * 1024:
                # H100, A100
                # (_chunked_prefill_size 8k, _cuda_graph_max_bs 256 if tp < 4 else 512)
                if self._chunked_prefill_size is None:
                    self._chunked_prefill_size = 8192
                if self._cuda_graph_max_bs is None:
                    if self._get_max_tp_size() < 4:
                        self._cuda_graph_max_bs = 256
                    else:
                        self._cuda_graph_max_bs = 512
            elif gpu_mem < 160 * 1024:
                # H20, H200
                # (_chunked_prefill_size 8k, _cuda_graph_max_bs 256 if tp < 4 else 512)
                if self._chunked_prefill_size is None:
                    self._chunked_prefill_size = 8192
                if self._cuda_graph_max_bs is None:
                    if self._get_max_tp_size() < 4:
                        self._cuda_graph_max_bs = 256
                    else:
                        self._cuda_graph_max_bs = 512
            else:
                # B200, MI300
                # (_chunked_prefill_size 16k, _cuda_graph_max_bs 512)
                if self._chunked_prefill_size is None:
                    self._chunked_prefill_size = 16384
                if self._cuda_graph_max_bs is None:
                    self._cuda_graph_max_bs = 512
        else:
            # Fallback defaults when gpu_mem is None
            if self._chunked_prefill_size is None:
                self._chunked_prefill_size = 4096
            if self._cuda_graph_max_bs is None:
                self._cuda_graph_max_bs = 160

        # Step 2: Calculate reserved memory by other configs
        # Constant meta data (e.g., from attention backend)
        reserved_mem = 512
        # For activation during large prefill
        if self._chunked_prefill_size > 0:
            reserved_mem += max(self._chunked_prefill_size, 2048) * 1.5

        # For cuda graphs
        reserved_mem += self._cuda_graph_max_bs * 2
        # Some adjustments for large parallel size
        reserved_mem += self._get_max_tp_size() * self._max_pp_size / 8 * 1024

        if self._enable_dp_attention:
            # DP attention needs more padding for some operations
            reserved_mem += self._cuda_graph_max_bs * self._dp_size * 3

            # DP attention uses much more memory for large cuda graph max bs,
            # likely due to some inefficiencies in torch allocator or our implementation.
            # So we need to reserve more memory.
            if self._cuda_graph_max_bs > 300:
                reserved_mem += self._cuda_graph_max_bs * self._dp_size * 1.5

        if gpu_mem is not None and gpu_mem > 60 * 1024:
            reserved_mem = max(reserved_mem, 10 * 1024)

        if self._speculative_algorithm is not None:
            if self._speculative_algorithm == "STANDALONE":
                # standalonedraft model and cuda graphs
                reserved_mem += 6 * 1024
            elif self._speculative_algorithm != "NGRAM":
                # eagle draft models and cuda graphs
                reserved_mem += 2 * 1024

        # For piecewise cuda graphs
        enable_piecewise_cuda_graph = find_parameter(
            self._model.backend_parameters, ["enable-piecewise-cuda-graph"]
        )
        if enable_piecewise_cuda_graph:
            piecewise_cuda_graph_max_tokens = (
                find_int_parameter(
                    self._model.backend_parameters, ["piecewise-cuda-graph-max-tokens"]
                )
                or 0
            )
            reserved_mem += piecewise_cuda_graph_max_tokens // 4

        _mem_fraction_static = (
            round((gpu_mem - reserved_mem) / gpu_mem, 3)
            if gpu_mem is not None and gpu_mem > 0
            else 0.88
        )

        # Step 3: adjust mem_fraction_static for VL models
        # Multimodal models need more memory for the image processing,
        # so we adjust the mem_fraction_static accordingly.
        model_config = self._model_params
        vision_config = getattr(model_config, "vision_config", None)
        if vision_config is not None:
            # roughly reduce the mem_fraction_static base on params of Vit
            original_server_arg_mem_fraction = _mem_fraction_static
            # a base mem_fraction_static factor for regular Vit
            base_mem_fraction_reduction_ratio = 0.95

            # Qwen-VL family configs name the ViT layer count `depth` rather than `num_hidden_layers`.
            vit_num_layers = (
                getattr(vision_config, "num_hidden_layers", None)
                or getattr(vision_config, "depth", None)
                or 24
            )
            vit_hidden_size = getattr(vision_config, "hidden_size", 1024)

            # baseline ViT params (ViT-L/14)
            baseline_vit_layers = 24
            baseline_vit_hidden_size = 1024

            # weight params count
            current_complexity_score = vit_num_layers * (vit_hidden_size**2)
            baseline_complexity_score = baseline_vit_layers * (
                baseline_vit_hidden_size**2
            )
            complexity_ratio = (
                current_complexity_score / baseline_complexity_score
                if baseline_complexity_score > 0
                else 1.0
            )

            # every time the complexity grows 100%, adjust final factor for 10%
            sensitivity_scale = 0.1
            dynamic_adjustment_factor = 1.0 - sensitivity_scale * (
                complexity_ratio - 1.0
            )
            dynamic_adjustment_factor = max(0.8, min(1.05, dynamic_adjustment_factor))

            final_overall_factor = (
                base_mem_fraction_reduction_ratio * dynamic_adjustment_factor
            )

            _mem_fraction_static = round(
                original_server_arg_mem_fraction * final_overall_factor, 3
            )

        return _mem_fraction_static

    def _is_npu(self, workers: List[Worker]) -> bool:
        """
        Check if the selected GPU type is NPU
        """
        is_npu = self._gpu_type == 'cann' or any(
            ((gpu.vendor or '').lower() == 'ascend')
            or ((gpu.type or '').lower() == 'cann')
            for w in workers
            for gpu in ((w.status and w.status.gpu_devices) or [])
        )
        return is_npu

    def _get_min_gpu_sum(self, workers: List[Worker]) -> int:
        """
        Get the min GPU memory of input workers
        """
        use_manual = bool(self._selected_gpu_indexes_by_gpu_type_and_worker)
        totals: List[int] = []
        for worker in workers:
            if not worker.status or not worker.status.gpu_devices:
                continue

            # If gpus_per_replica is set, choose top-N GPUs by allocatable VRAM
            selected = None
            if use_manual:
                # Pre-selected GPU indexes for this worker when manual selection is used
                selected = self._selected_gpu_indexes_by_gpu_type_and_worker.get(
                    self._gpu_type, {}
                ).get(worker.name, [])

                if selected and self._model.gpu_selector.gpus_per_replica:
                    allocatable = self._resource_view.allocatable(
                        worker, self._gpu_type
                    )
                    sorted_gpu_indexes = [
                        idx
                        for idx in sort_gpu_indexes_by_allocatable_rate(
                            worker, allocatable.vram, gpu_type=self._gpu_type
                        )
                        if idx in selected
                    ]

                    selected = sorted_gpu_indexes[
                        : self._model.gpu_selector.gpus_per_replica
                    ]

            # Traverse GPUs for this worker and respect manual selection if present
            for gpu in worker.status.gpu_devices:
                if selected is not None and gpu.index not in selected:
                    continue
                total = gpu.memory.total if (gpu.memory and gpu.memory.total) else 0
                totals.append(total)
        return min(totals) if totals else 0

    def _get_max_tp_size(self) -> int:
        cmp_list = [self._tp_size, self._select_tp_size]
        if (
            self._model.gpu_selector
            and (
                self._model.gpu_selector.gpu_ids
                or self._model.gpu_selector.label_selector
            )
            and self._model.gpu_selector.gpus_per_replica
        ):
            cmp_list.append(self._model.gpu_selector.gpus_per_replica)
        return max(cmp_list)
