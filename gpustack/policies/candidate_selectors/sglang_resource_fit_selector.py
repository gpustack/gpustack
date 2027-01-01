import logging
import shlex
from collections import defaultdict
from copy import copy
from dataclasses import replace
from math import isfinite, prod
from typing import (
    AbstractSet,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
)

from gpustack.utils import command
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
    ModelSpecBase,
    RoleEffectiveModel,
    is_gguf_model,
    is_image_or_video_model,
    ROUTER_DEFAULT_MEMORY,
)
from gpustack.schemas.workers import Worker
from gpustack.config import Config
from gpustack.utils.command import (
    find_bool_parameter,
    find_last_int_parameter,
    find_last_parameter,
    sglang_diffusion_width,
)
from gpustack.utils.context_length import (
    DEFAULT_CONCURRENCY_MARGIN,
    FALLBACK_CONTEXT_LENGTH,
    candidate_per_gpu_reserved_vram,
    estimate_available_kv_bytes_per_gpu,
    estimate_request_kv_cache_bytes_per_gpu,
    get_context_length_param_aliases,
    is_context_length_applicable,
    placement_parallelism,
    resolve_kv_cache_dtype_from_parameters,
)
from gpustack.utils.template import render
from gpustack.utils.gpu import copy_worker_with_gpu_devices
from gpustack.utils.sglang_cuda_graph import (
    resolve_cuda_graphs,
    sglang_memory_parameters,
)
from gpustack.utils.unit import byte_to_gib, byte_to_mib
from gpustack.utils.version import version_in_range
from gpustack.utils.model_instance_workers import (
    SGLANG_MULTI_NODE_DP_ERROR,
    SGLANG_ROUTING_PUBLISHER_NODE_ERROR,
    bound_sglang_routing_plan,
    is_native_sglang_version,
    parse_sglang_routing,
    sglang_attention_tp_error,
    sglang_parallelism,
    sglang_routing_plan,
    sglang_runner_version,
    sglang_speculative_algorithm,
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


def format_sglang_smg_ram_message(
    candidates: List[ModelInstanceScheduleCandidate],
    selector: ScheduleCandidatesSelector,
    *,
    router_memory: Optional[int] = None,
) -> str:
    """Describe why no candidate primary Worker can host the managed Router."""
    reserve = ROUTER_DEFAULT_MEMORY if router_memory is None else router_memory
    reserve_gib = byte_to_gib(reserve)
    get_allocatable = (
        selector.get_worker_allocatable_resource
        if isinstance(selector, ScheduleCandidatesSelector)
        else None
    )
    entries: List[Tuple[str, int, int]] = []
    seen_workers: set = set()
    if get_allocatable is not None:
        for candidate in candidates:
            if not isinstance(candidate, ModelInstanceScheduleCandidate):
                continue
            worker = candidate.worker
            worker_key = worker.id if worker.id is not None else worker.name
            if worker_key in seen_workers:
                continue
            seen_workers.add(worker_key)
            total_ram = (candidate.computed_resource_claim.ram or 0) + reserve
            available = get_allocatable(worker, candidate.gpu_type)
            entries.append((worker.name, total_ram, available.ram or 0))

    if len(entries) == 1:
        worker_name, total_ram, available_ram = entries[0]
        return (
            f"The primary Worker {worker_name} requires an additional "
            f"{reserve_gib:g} GiB of RAM for SMG ({byte_to_gib(total_ram):g} GiB total, "
            f"but only {byte_to_gib(available_ram):g} GiB is allocatable)."
        )
    if entries:
        max_named = 3
        parts = [
            f"Worker {name} requires {byte_to_gib(total)} GiB of RAM, "
            f"but only {byte_to_gib(avail)} GiB is allocatable"
            for name, total, avail in entries[:max_named]
        ]
        summary = "; ".join(parts)
        if len(entries) > max_named:
            summary += f"; and {len(entries) - max_named} more"
        return (
            f"The primary Worker requires an additional {reserve_gib:g} GiB of RAM "
            f"for SMG: {summary}."
        )
    return (
        f"The primary Worker requires an additional "
        f"{reserve_gib:g} GiB of RAM for SMG."
    )


def _worker_gpu_count(worker: Worker) -> int:
    """Return the number of reported GPU devices on a Worker, or 0 if unavailable."""
    return len(worker.status.gpu_devices or []) if worker.status else 0


logger = logging.getLogger(__name__)
_EVENT_ACTION_RAM_NOT_ENOUGH = "ram_not_enough"
_EVENT_ACTION_VRAM_EXHAUSTED = "vram_exhausted"
_VRAM_BALANCE_CHECK_ENV = "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK"
_TP_VRAM_BALANCE_RATIO = 0.9
_TP_OPTIONS = ("tp-size", "tensor-parallel-size", "tp")
_PP_OPTIONS = ("pp-size", "pipeline-parallel-size")
_DP_OPTIONS = ("dp-size", "data-parallel-size", "dp")
LocalTPStages = Union[Literal["auto"], int, None]


def _format_gpu_split(width: int, count: int) -> str:
    unit = "GPU" if width == 1 else "GPUs"
    return f"{width} {unit} on each of {count} Workers"


def _project_standalone_command_parallelism(model: Model) -> Model:
    """Apply the same command projection when the selector runs standalone."""
    try:
        argv = command.sglang_run_command_args(model.run_command, model.env)
    except ValueError:
        return model
    projected, _ = project_sglang_command(model, argv, for_selection=True)
    return projected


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
        model.gpu_type_selector
        or is_image_or_video_model(model)
        or is_gguf_model(model)
    ):
        return None
    if command_args is None:
        # PD stages require a resolved role command, including version defaults.
        if model.roles or isinstance(model, RoleEffectiveModel):
            return None
        if not model.run_command or "{{" not in model.run_command:
            return None
        command_args = command.sglang_run_command_args(model.run_command, model.env)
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


def _sglang_command_constraints(
    model: ModelSpecBase, argv: List[str], inherited: Dict[str, int]
) -> List[str]:
    """Read node and attention constraints without changing the deployment."""
    overrides = model.backend_parameters or []
    parameters = []
    if any(arg.partition("=")[0] == "--enable-dp-attention" for arg in argv):
        parameters.append("--enable-dp-attention")
    if "--enable-prefill-cp" in argv:
        parameters.append("--enable-prefill-cp")
    for aliases in (
        ("nnodes",),
        ("attn-dp-size", "attention-data-parallel-size"),
        ("attn-cp-size", "attention-context-parallel-size"),
    ):
        size = find_last_int_parameter(argv, aliases, tokenized=True)
        if size is not None and find_last_parameter(overrides, aliases) is None:
            parameters.append(f"--{aliases[0]}={size}")
    # A symbolic TP can hide the outer DP count from the static weight layout.
    # A legacy command can instead use that count for attention inside TP.
    aliases = ("dp-size", "data-parallel-size", "dp")
    dp = find_last_int_parameter(argv, aliases, tokenized=True)
    if (
        (dp or 1) > 1
        and "dp-size" not in inherited
        and find_last_parameter(overrides, aliases) is None
    ):
        attention_dp, _, attention = sglang_parallelism([*parameters, *overrides])
        if not attention:
            return parameters
        version = sglang_runner_version(model, backend_family=BackendEnum.SGLANG)
        if attention_dp > 1 or is_native_sglang_version(version):
            parameters.append(f"--dp-size={dp}")
        elif version and version_in_range(version, ">=0.5.22"):
            # Do not suppress automatic TP by declaring a weight dimension.
            parameters.append(f"--attn-dp-size={dp}")
        elif "tp-size" in inherited or find_last_parameter(
            overrides, ["tp", "tp-size", "tensor-parallel-size"]
        ):
            # With fixed TP, keep the legacy width for graph padding.
            parameters.append(f"--dp-size={dp}")
    return parameters


def project_sglang_command(
    model: ModelSpecBase,
    argv: List[str],
    *,
    for_selection: bool,
    role: Optional[str] = None,
) -> Tuple[ModelSpecBase, bool]:
    """Return the placement view and whether the command supplied a weight layout."""
    overrides = model.backend_parameters or []
    inherited = command.sglang_command_parallelism(argv, overrides)
    if not inherited and not for_selection:
        return model, False
    parameters = [f"--{key}={value}" for key, value in inherited.items()]
    parameters.extend(_sglang_command_constraints(model, argv, inherited))
    if for_selection:
        # The PD recipe can supply the role only at launch. Explicit arguments
        # still win in their original order: entrypoint, command, user options.
        if role in ("prefill", "decode"):
            parameters.append(f"--disaggregation-mode={role}")
        parameters.extend(sglang_memory_parameters(argv))
    if not parameters:
        return model, False
    projected = model.model_copy(
        update={"backend_parameters": [*parameters, *overrides]}
    )
    return projected, bool(inherited)


class SGLangResourceFitSelector(ScheduleCandidatesSelector):
    supports_idle_profile_reuse: bool = True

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
        self._requires_local_publishers = False
        if managed_sglang and model.disaggregation is None:
            _, routing = parse_sglang_routing(
                model.backend_parameters,
                native=sglang_routing_plan(
                    model, backend_family=self._backend_family
                ).native_router,
            )
            self._requires_local_publishers = routing.needs_kv_events

        self._vram_claim = 0
        self._ram_claim = 0
        self._offloaded_ram = 0
        self._messages = []
        self._event_collector = EventCollector(self._model, logger)

        self._fallback_pools: List[List[Worker]] = []
        self._fallback_source: Optional["SGLangResourceFitSelector"] = None
        self._mem_fraction_static_by_gpu_type = {"*": 0}
        self._fractions_by_capacity: Dict[str, Dict[int, float]] = {}
        self._layout_calculators: Dict[str, MemFractionStaticCalculator] = {}
        self._manual_minimum: Optional[int] = None

        self._tp_size = 1
        self._pp_size = 1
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
        self._attention_sizes = (1, 1)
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
        if (
            local_tp_stages == "auto"
            and not self._is_diffusion
            and not self._model.roles
            and not isinstance(self._model, RoleEffectiveModel)
            and self._local_tp_stages is None
            and self._model.run_command
        ):
            self._model = _project_standalone_command_parallelism(self._model)

        self._param_mem_fraction_static = self._configured_mem_fraction()
        parallelism = self._parallelism_gpu_sizes(self._model)
        world_size = prod(parallelism.values()) if parallelism else None
        self._set_gpu_count(world_size, list(parallelism))
        self._manual_count_override = (
            world_size is not None and self._gpu_count != world_size
        )
        self._gpu_count_parallelism = (
            {
                {"num-gpus": "num-gpus", "tp-size": "TP"}.get(name, name.upper()): size
                for name, size in parallelism.items()
            }
            if not self._manual_count_override
            else {}
        )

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

    @classmethod
    def get_world_size_from_backend_parameters(
        cls,
        model: Model,
    ) -> Tuple[Optional[int], Optional[List[str]]]:
        sizes = cls._parallelism_gpu_sizes(model)
        return (prod(sizes.values()), list(sizes)) if sizes else (None, None)

    @staticmethod
    def _parallelism_gpu_sizes(model: Model) -> Dict[str, int]:
        if is_image_or_video_model(model):
            width, strategy = sglang_diffusion_width((), model.backend_parameters)
            if width is not None and strategy is not None:
                return {strategy: width}
        tp = find_last_int_parameter(model.backend_parameters, _TP_OPTIONS)
        pp = find_last_int_parameter(model.backend_parameters, _PP_OPTIONS)
        dp = find_last_int_parameter(model.backend_parameters, _DP_OPTIONS)
        if any(value is not None and value <= 0 for value in (tp, pp)):
            raise ValueError("SGLang tp-size and pp-size must be positive.")
        ranks, _, dp_attention = sglang_parallelism(model.backend_parameters)
        if dp is not None:
            # Legacy DPA reuses the TP group. With --attn-dp-size, --dp
            # still describes independent groups of model weights.
            attention_dp = find_last_int_parameter(
                model.backend_parameters,
                ["attn-dp-size", "attention-data-parallel-size"],
            )
            dp = (
                None
                if dp_attention and (attention_dp or 1) == 1
                else ranks // (attention_dp or 1)
            )

        return {
            name: size for name, size in (("tp", tp), ("pp", pp), ("dp", dp)) if size
        }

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
            find_last_int_parameter(
                model.backend_parameters,
                ("tp-size",) if self._is_diffusion else _TP_OPTIONS,
            )
            or 1
        )
        if self._is_diffusion:
            validate_sglang_diffusion_version(model, self._validation)
        self._attention_sizes = validate_sglang_dpa_version(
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
        nnodes = self._get_nnodes()
        if nnodes is None:
            nnodes = 1
        if message := self._rank_layout_issue(self._tp_size, self._pp_size, nnodes):
            raise ValueError(message)

        # Only the candidate has a real TP when the Worker will infer it.
        message = super()._check_tp_size_divisibility(self._tp_size)
        if message and not self._validation.warn(message):
            raise EngineCompatibilityError(
                message + " Consider adjusting your tp-size value."
            )

    def _configured_mem_fraction(self) -> Optional[float]:
        value = find_last_parameter(
            self._model.backend_parameters,
            ["mem-fraction-static", "mem_fraction_static"],
        )
        if value is None:
            return None
        # An unresolved explicit fraction cannot be priced as an automatic one.
        try:
            fraction = float(render(value, self._model.env or {}))
        except ValueError:
            raise ValueError(
                "--mem-fraction-static must resolve to a number before scheduling."
            ) from None
        if not 0 <= fraction <= 1:
            raise ValueError(
                "--mem-fraction-static must resolve to a number in [0, 1]."
            )
        return fraction

    def _check_tp_size_divisibility(self, tp_size: int) -> Optional[str]:
        return sglang_attention_tp_error(
            tp_size, *self._attention_sizes
        ) or super()._check_tp_size_divisibility(tp_size)

    def _fits_parallelism(self, candidate: ModelInstanceScheduleCandidate) -> bool:
        declared = self._get_nnodes()
        actual = 1 + len(candidate.subordinate_workers or [])
        # A single advertised loopback endpoint cannot reach remote publishers,
        # even if the deployment permits engine compatibility warnings.
        if actual > 1 and self._requires_local_publishers:
            self._add_message(SGLANG_ROUTING_PUBLISHER_NODE_ERROR)
            return False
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
            if declared is None and layout.dp > 1:
                if self._validation.mode != "warn":
                    self._add_message(SGLANG_MULTI_NODE_DP_ERROR)
                    return False
                if SGLANG_MULTI_NODE_DP_ERROR not in candidate.validation_warnings:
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
        if not super()._fits_parallelism(candidate):
            return False
        if self._fallback_source is None:
            return True
        return self._fallback_source._fits_shared_budget(candidate)

    def _fraction(self, gpu_type: Optional[str], capacity: int) -> float:
        """The smallest total capacity in a replica determines its launch fraction."""
        return self._fractions_by_capacity.get(gpu_type, {}).get(
            capacity, self._mem_fraction_static_by_gpu_type.get(gpu_type, 0)
        )

    def _capacity_options(
        self,
        gpu_type: Optional[str],
        capacities: Iterable[int],
        counts: Optional[List[int]] = None,
    ) -> Iterator[Tuple[Optional[int], float]]:
        """Try each possible minimum once, using the launch layout for this trial."""
        sizes = self._fractions_by_capacity.get(gpu_type)
        calculator = self._layout_calculators.get(gpu_type)
        if counts and calculator:
            sizes = calculator.fractions_for_layout(counts)
        if sizes is None:
            yield None, self._mem_fraction_static_by_gpu_type.get(gpu_type, 0)
            return
        # Fraction is not monotonic in capacity: graph defaults change by tier.
        options = sorted(sizes.keys() & set(capacities))
        if counts and options and all(sizes[size] <= 0 for size in options):
            self._event_collector.add(
                EventLevelEnum.INFO,
                _EVENT_ACTION_VRAM_EXHAUSTED,
                "SGLang runtime buffers and CUDA Graphs leave no VRAM for "
                f"weights and KV cache at TP={counts[0]}, PP={len(counts)}.",
            )
            return
        if counts and options and len({sizes[size] for size in options}) == 1:
            yield None, sizes[options[0]]
            return
        for size in options:
            if sizes[size] > 0:
                yield size, sizes[size]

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
        fraction = candidate.computed_resource_claim.vram_utilization
        if self._is_diffusion or not fraction:
            return super()._usable_vram_per_gpu(candidate)

        free = self._free_vram_per_gpu(candidate)
        return [int(min(free) * fraction)] * len(free) if free else []

    def _free_vram_per_gpu(
        self, candidate: ModelInstanceScheduleCandidate
    ) -> List[int]:
        """Use the same pre-launch free bytes for TP balance and rank budgets."""
        members = [(candidate.worker, candidate.gpu_type, candidate.gpu_indexes)] + [
            (self._workers_by_id[member.worker_id], member.gpu_type, member.gpu_indexes)
            for member in candidate.subordinate_workers or []
        ]
        free = []
        for worker, gpu_type, gpu_indexes in members:
            allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
            free.extend(allocatable.vram.get(index, 0) for index in gpu_indexes or [])
        return free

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
            message += " " + self._manual_stage_hint(stages)
        self._add_message(message)

    def _manual_stage_hint(self, stages: int) -> str:
        width, remainder = divmod(self._gpu_count, stages)
        if not remainder:
            if len(self._selected_gpu_workers) < stages:
                return f"Pin GPUs on {stages} different workers."
            if any(
                sum(len(indexes) >= width for indexes in workers.values()) >= stages
                for workers in self._selected_gpu_indexes_by_gpu_type_and_worker.values()
            ):
                if self._model.distributed_inference_across_workers is not False:
                    return "Check that the pinned GPUs are available on each worker."
                return (
                    "Set distributed_inference_across_workers=true to split "
                    "the replica across workers."
                )
        return "Set gpus_per_replica to PP times the number of GPUs per worker."

    def _manual_multi_worker_sort_key(
        self, worker: Worker, gpu_memory_utilization: float, gpu_type: Optional[str]
    ) -> Tuple[int, ...]:
        """Prefer wider workers, then rank workers of equal width by VRAM."""
        fits, gpu_count = super()._manual_multi_worker_sort_key(
            worker, gpu_memory_utilization, gpu_type
        )
        return (
            gpu_count,
            fits,
            self._worker_gpu_budget(worker, gpu_type, gpu_memory_utilization),
        )

    def _set_messages(self):
        """Set scheduling messages for SGLang."""
        event_messages = {
            EVENT_ACTION_DEFAULT: "",
            EVENT_ACTION_MANUAL_MULTI: "",
            EVENT_ACTION_AUTO_MULTI_WORKER_MULTI_GPU: "",
            EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU: "",
            EVENT_ACTION_AUTO_SINGLE_GPU: "",
        }

        memory_messages = []
        for event in self._event_collector.events:
            if event.action in (
                _EVENT_ACTION_RAM_NOT_ENOUGH,
                _EVENT_ACTION_VRAM_EXHAUSTED,
            ):
                memory_messages.append(event.message)
            else:
                event_messages[event.action] = event.message

        messages = event_messages[EVENT_ACTION_DEFAULT] + "\n"
        if memory_messages:
            messages += str(ListMessageBuilder(memory_messages)) + "\n"
        for action in [
            EVENT_ACTION_MANUAL_MULTI,
            EVENT_ACTION_AUTO_MULTI_WORKER_MULTI_GPU,
            EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
            EVENT_ACTION_AUTO_SINGLE_GPU,
        ]:
            if event_messages[action]:
                messages += event_messages[action]
                break

        self._find_blocked_gpus(
            self._mem_fraction_static_by_gpu_type,
            fractions_by_capacity=self._fractions_by_capacity,
        )

        self._add_message(messages)

    def _add_message(self, message: str):
        # Several GPU sets can be rejected for the same reason.
        if message not in self._messages:
            self._messages.append(message)

    def get_messages(self) -> List[str]:
        shortfall = self._get_gpu_count_messages(
            self._gpu_count,
            self._gpu_count_parallelism,
            allow_distributed=bool(
                (
                    self._selected_gpu_workers
                    or self._model.distributed_inference_across_workers
                )
                and not self._is_diffusion
                and self._get_nnodes() != 1
                and not self._requires_local_publishers
            ),
        )
        return [*shortfall, *self._with_blocked_gpus(self._messages)]

    def get_notes(self) -> List[str]:
        return self._messages

    async def select_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Get schedule candidates that fit the GPU resources requirement for SGLang.
        """

        # Initialize model parameters.
        await self._init_model_parameters(workers)
        self._record_gpu_count_workers(workers)

        lookup_estimate = LookupTableEstimate()
        if self._is_diffusion:
            self._vram_claim = await estimate_diffusion_model_vram(
                self._model, self._config.huggingface_token, workers
            )
        else:
            workers = self.cal_mem_fraction_static(workers)
            if not workers:
                self._set_messages()
                return []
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
        self._evaluated_workers = workers
        self._workers_by_id = {w.id: w for w in workers}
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
        if self._fractions_by_capacity or (
            self._layout_calculators
            and not self._gpu_count
            and sum(len(w.status.gpu_devices or []) for w in workers if w.status) > 1
        ):
            default_msg_list.append(
                "SGLang sizes --mem-fraction-static using each candidate's smallest GPU and TP/PP layout."
            )
        elif max_mem_fraction_static != 0 and not self._is_diffusion:
            required_vram = self._vram_claim / max_mem_fraction_static
            if not isfinite(required_vram):
                self._add_message(
                    "--mem-fraction-static is too small to fit the model."
                )
                return []
            default_msg_list.append(
                f"With --mem-fraction-static={max_mem_fraction_static}, "
                "all GPUs combined need to provide at least "
                f"{byte_to_gib(int(required_vram))} GiB of allocatable VRAM "
                f"and {gpu_utilization_requirement(max_mem_fraction_static)}."
            )
        self._event_collector.add(
            EventLevelEnum.INFO,
            EVENT_ACTION_DEFAULT,
            str(default_msg_list),
        )

        sort_workers_by_gpu_count(workers)
        candidates = self._find_candidates(workers)
        if any(not c.overcommit for c in candidates):
            return candidates

        if (
            self._param_mem_fraction_static is None
            and not self._model.run_command
            and find_last_parameter(self._model.backend_parameters, ["config"]) is None
            and is_context_length_applicable(self._model, self._backend_family)
        ):
            reduced = self._find_shared_gpu_candidates(workers)
            if reduced:
                self._reserved_vram = max(
                    sum(candidate_per_gpu_reserved_vram(c)) for c in reduced
                )
                self._record_gpu_count_result(reduced)
                return reduced

        self._set_messages()
        return candidates

    def _find_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        candidate_functions = [
            self.find_manual_gpu_selection_candidates,
            self.find_single_worker_single_gpu_full_offloading_candidates,
            self.find_single_worker_multi_gpu_full_offloading_candidates,
            self.find_multi_worker_multi_gpu_candidates,
        ]

        for candidate_func in candidate_functions:

            if self.should_skip_candidate_func(candidate_func):
                continue

            logger.debug(
                f"SGLang model {self._model.readable_source}, filter candidates with resource fit selector: {candidate_func.__name__}"
            )

            candidates = self._filter_launchable_candidates(candidate_func(workers))

            if self._fallback_source is not None:
                candidates = [c for c in candidates if not c.overcommit]

            if candidates:
                for candidate in candidates:
                    self._attach_validation(candidate)
                    candidate.estimated_vram_claim = self._vram_claim
                    if not candidate.overcommit:
                        candidate.usable_vram_per_gpu = min(
                            self._usable_vram_per_gpu(candidate), default=None
                        )
                    candidate.pretrained_config = self._pretrained_config
                candidates = self._prefer_manual_candidates(candidates)
                self._record_gpu_count_result(candidates)
                return candidates

        return []

    def _filter_launchable_candidates(
        self, candidates: List[ModelInstanceScheduleCandidate]
    ) -> List[ModelInstanceScheduleCandidate]:
        """Apply the same launch constraints to trial groups and final placements."""
        if not self._is_diffusion:
            candidates = [c for c in candidates if self._fits_parallelism(c)]
        if self._managed_sglang and candidates:
            preferred = self._pinned_router_primary()
            if preferred:
                candidates = [
                    c
                    for c in candidates
                    if not c.subordinate_workers or c.worker.name == preferred
                ]
                if not candidates:
                    self._add_message(
                        f"GPUSTACK_MAIN_WORKER requires {preferred} as the primary Worker."
                    )
                    return []
            rejected = candidates
            candidates = reserve_sglang_smg_ram(candidates, self)
            if not candidates:
                if preferred:
                    self._add_message(
                        f"GPUSTACK_MAIN_WORKER selects {preferred} as the primary Worker."
                    )
                self._add_message(format_sglang_smg_ram_message(rejected, self))
        return candidates

    def _fraction_limits(self, workers: List[Worker], gpu_type: str, default: float):
        """Index local GPUs and compatible worker pools by their limiting share."""
        local = defaultdict(dict)
        whole = {}
        selected = self._selected_gpu_indexes_by_gpu_type_and_worker.get(gpu_type)
        width = self._gpu_count
        if not width and self._model.distributed_inference_across_workers:
            width = sum(len(w.status.gpu_devices) for w in workers)
        for worker in workers:
            free = self.get_worker_allocatable_resource(worker, gpu_type).vram
            # The limiting GPU must support its shard even at the widest layout.
            # Round its share down at the same precision as the default.
            ranks = width or len(worker.status.gpu_devices)
            shares = []
            for gpu in worker.status.gpu_devices:
                if selected and gpu.index not in selected.get(worker.name, []):
                    continue
                if not gpu.memory or not gpu.memory.total:
                    continue
                available = free.get(gpu.index, 0)
                share = (available * 1000 // gpu.memory.total) / 1000
                shares.append(share)
                if (
                    0 < share < default
                    and int(available * share) * ranks >= self._vram_claim
                ):
                    local[share][worker.id] = worker
            whole[worker.id] = min(shares, default=0)

        distributed = defaultdict(list)
        if (
            not local
            or selected
            or not self._model.distributed_inference_across_workers
        ):
            return local, distributed

        # Similarity depends on allocatable bytes, independent of the fraction.
        # A placement can use a subset of a pool. Retry when another whole
        # worker joins, starting at the highest share with enough workers.
        eligible = [
            worker
            for worker in workers
            if whole[worker.id]
            and self._can_span_workers(len(worker.status.gpu_devices))
        ]
        for pool in self._worker_pools(eligible, gpu_type):
            needed = max(2, self._gpu_count // len(pool[0].status.gpu_devices))
            limits = sorted((whole[w.id] for w in pool), reverse=True)
            for share in set(limits[needed - 1 :]) & local.keys():
                distributed[share].append(pool)
        return local, distributed

    def _find_shared_gpu_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """Try the largest feasible share first, keeping default failure details."""
        result = []
        best = 0
        for gpu_type, group in group_workers_by_gpu_type(workers).items():
            default = self._mem_fraction_static_by_gpu_type.get(gpu_type)
            if not default or gpu_type is None:
                continue
            # Capacity tiers and inferred TP/PP can have different defaults.
            limit = (
                1
                if gpu_type in self._layout_calculators
                or gpu_type in self._fractions_by_capacity
                else default
            )
            local, distributed = self._fraction_limits(group, gpu_type, limit)
            trial = copy(self)
            trial._messages = []
            trial._event_collector = EventCollector(self._model)
            # A trial uses one fixed share. Keep the original calculators on
            # the source to check each proposed layout against its own default.
            trial._evaluated_workers = group
            trial._layout_calculators = {}
            trial._fractions_by_capacity = {}
            trial._fallback_source = self
            for fraction in sorted(local, reverse=True):
                if fraction < best:
                    break
                trial._mem_fraction_static_by_gpu_type = {gpu_type: fraction}
                trial._fallback_pools = distributed[fraction]
                # A manual placement may span multiple selected workers.
                pool = (
                    group
                    if self._selected_gpu_workers and self._gpu_count > 1
                    else list(local[fraction].values())
                )
                fits = trial._find_candidates(pool)
                if not fits:
                    continue
                if fraction > best:
                    result.clear()
                    best = fraction
                result.extend(fits)
                break
        return result

    def _fits_shared_budget(self, candidate: ModelInstanceScheduleCandidate) -> bool:
        # Price the actual ranks before accepting a trial. A different GPU tier
        # or inferred layout can have a lower default, even no graph budget.
        members = [candidate, *(candidate.subordinate_workers or [])]
        workers = [
            candidate.worker,
            *(self._workers_by_id[m.worker_id] for m in members[1:]),
        ]
        gpu_type = candidate.gpu_type
        minimum = min(
            self._get_worker_vram_totals(worker, gpu_type)[index]
            for worker, member in zip(workers, members)
            for index in member.gpu_indexes
        )
        default = self._layout_fraction(
            self._layout_calculators.get(gpu_type),
            workers,
            [len(m.gpu_indexes) for m in members],
            minimum,
            self._fraction(gpu_type, minimum),
        )
        claim = candidate.computed_resource_claim
        fraction = claim.vram_utilization
        if fraction >= default:
            return False
        candidate.estimated_vram_claim = self._vram_claim
        candidate.usable_vram_per_gpu = min(
            self._usable_vram_per_gpu(candidate), default=None
        )
        if not self._has_kv_capacity(candidate):
            return False
        claim.vram_utilization_reason = (
            f"Reduced --mem-fraction-static from {default} to {fraction} "
            "to fit the GPUs' remaining VRAM."
        )
        return True

    def _has_kv_capacity(self, candidate: ModelInstanceScheduleCandidate) -> bool:
        """Keep the normal context floor and concurrency margin even on shared GPUs."""
        parameters = self._model.backend_parameters
        available, tp, pp = estimate_available_kv_bytes_per_gpu(
            candidate, parameters, self._backend_family, env=self._model.env
        )
        if available is None or available <= 0:
            return False
        explicit = find_last_parameter(
            parameters, get_context_length_param_aliases(self._backend_family)
        )
        if explicit is None:
            native = self._model_params.derived_max_seq_len or FALLBACK_CONTEXT_LENGTH
            context = min(native, FALLBACK_CONTEXT_LENGTH)
        else:
            value = render(explicit, self._model.env or {})
            if not value.isdecimal():
                return False
            context = int(value)
        required = estimate_request_kv_cache_bytes_per_gpu(
            self._pretrained_config,
            context,
            tp_size=tp,
            pp_size=pp,
            kv_cache_dtype=resolve_kv_cache_dtype_from_parameters(parameters),
            backend_family=self._backend_family,
            env=self._model.env,
            backend_parameters=parameters,
        )
        return (
            required is not None and required * DEFAULT_CONCURRENCY_MARGIN <= available
        )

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

    def cal_mem_fraction_static(self, workers: List[Worker]) -> List[Worker]:
        """Size each GPU type and keep only devices with room for weights and KV."""
        selected = self._selected_gpu_indexes_by_gpu_type_and_worker
        fixed_pins = selected and self._gpu_count == len(
            self._model.gpu_selector.gpu_ids
        )
        exhausted = set()
        for gpu_type, group in group_workers_by_gpu_type(workers).items():
            if selected and gpu_type not in selected:
                continue
            if self._param_mem_fraction_static is not None:
                self._mem_fraction_static_by_gpu_type[gpu_type] = (
                    self._param_mem_fraction_static
                )
                continue

            calculator = MemFractionStaticCalculator(
                self._model, self._resource_view, self._model_params, gpu_type, selected
            )
            fraction = calculator._cal_mem_fraction_static(group)
            if not self._explicit_parallelism and not fixed_pins and fraction:
                self._layout_calculators[gpu_type] = calculator
            if fraction is not None:
                self._mem_fraction_static_by_gpu_type[gpu_type] = fraction
            if (
                not fixed_pins
                and len(set(calculator.fractions_by_capacity.values())) > 1
            ):
                self._fractions_by_capacity[gpu_type] = calculator.fractions_by_capacity
            for total in sorted(calculator.exhausted_sizes):
                exhausted.add((gpu_type, total))
                self._event_collector.add(
                    EventLevelEnum.INFO,
                    _EVENT_ACTION_VRAM_EXHAUSTED,
                    "SGLang runtime buffers and CUDA Graphs leave no VRAM for "
                    f"weights and KV cache on {byte_to_gib(total):g} GiB {gpu_type} devices.",
                )

        if not exhausted:
            return workers
        return self._exclude_exhausted_gpus(workers, exhausted)

    def _exclude_exhausted_gpus(
        self, workers: List[Worker], exhausted: set[tuple[str, int]]
    ) -> List[Worker]:
        eligible = []
        for worker in workers:
            devices = []
            for gpu in (worker.status and worker.status.gpu_devices) or []:
                if not gpu.memory or (gpu.type, gpu.memory.total) not in exhausted:
                    devices.append(gpu)
                    continue
                # Manual multi-worker placement also reads the pinned indexes.
                # Keep its view in sync without changing the requested width.
                pinned = self._selected_gpu_indexes_by_gpu_type_and_worker.get(
                    gpu.type, {}
                ).get(worker.name, [])
                if gpu.index in pinned:
                    pinned.remove(gpu.index)
            if devices:
                if len(devices) != len(worker.status.gpu_devices):
                    worker = copy_worker_with_gpu_devices(worker, devices)
                eligible.append(worker)
        return eligible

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

    def _prefer_manual_candidates(
        self, candidates: List[ModelInstanceScheduleCandidate]
    ) -> List[ModelInstanceScheduleCandidate]:
        """Compare only alternatives that passed layout and router checks."""
        if (
            not self._selected_gpu_workers
            or self._is_diffusion
            or len(candidates) < 2
            or self._gpu_count == 1
        ):
            return candidates

        balanced = [c for c in candidates if self._manual_group_balanced(c)]
        return balanced or candidates

    def _manual_group_balanced(self, candidate: ModelInstanceScheduleCandidate) -> bool:
        if not self._requires_similar_vram(len(candidate.gpu_indexes)):
            return True
        free = self._free_vram_per_gpu(candidate)
        return min(free) >= max(free) * _TP_VRAM_BALANCE_RATIO

    def _can_split_manual_pool(self) -> bool:
        return (
            self._model.distributed_inference_across_workers is not False
            and self._gpu_count < len(self._model.gpu_selector.gpu_ids)
            and not self._is_diffusion
        )

    def _manual_requires_multiple_workers(self) -> bool:
        # The GPU count opt-out does not override an explicit node count.
        return (
            self._explicit_parallelism
            and (self._get_nnodes() or 1) > 1
            and self._can_split_manual_pool()
        )

    def _manual_stage_width(self) -> Optional[int]:
        stages = self._local_tp_stages
        if stages and self._can_split_manual_pool() and self._gpu_count % stages == 0:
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
        # A single-Worker candidate would prevent a required multi-node search.
        if (
            len(gpu_indexes) < self._gpu_count
            or self._manual_stage_width()
            or self._manual_requires_multiple_workers()
        ):
            return []

        mixed = gpu_type in self._fractions_by_capacity
        if mixed:
            totals = self._get_worker_vram_totals(worker, gpu_type)
            gpu_indexes = [i for i in gpu_indexes if totals.get(i)]
            if len(gpu_indexes) < self._gpu_count:
                return []
            # The base selector keeps pins in descending order of free share,
            # including when it must fill the last slots with overcommitted GPUs.
            minimum = min(totals[i] for i in gpu_indexes[: self._gpu_count])
            gpu_memory_utilization = self._fraction(gpu_type, minimum)

        if not self._is_diffusion and 1 < self._gpu_count < len(gpu_indexes):
            balance = self._requires_similar_vram(self._gpu_count)
            if mixed or balance:
                candidate = self._select_gpu_window(
                    worker, gpu_type, gpu_indexes, balance
                )
                if candidate:
                    return [candidate]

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

    def _rank_manual_workers(
        self,
        workers: List[Worker],
        gpu_memory_utilization: float,
        gpu_type: Optional[str],
    ) -> List[Worker]:
        return self._prefer_balanced_manual_pool(
            workers, gpu_memory_utilization, gpu_type
        ) or self._promote_manual_router_primary(
            super()._rank_manual_workers(workers, gpu_memory_utilization, gpu_type),
            gpu_memory_utilization,
            gpu_type,
        )

    def _pinned_router_primary(self) -> Optional[str]:
        if not self._managed_sglang or not self._selected_gpu_workers:
            return None
        preferred = ((self._model.env or {}).get("GPUSTACK_MAIN_WORKER") or "").strip()
        return preferred if preferred in self._selected_gpu_workers else None

    def _promote_manual_router_primary(
        self,
        workers: List[Worker],
        fraction: float,
        gpu_type: Optional[str],
        *,
        split_stages: bool = False,
    ) -> List[Worker]:
        """Place a Worker able to host the managed Router first in manual fallback ranking."""
        if not self._managed_sglang or len(workers) < 2:
            return workers

        pins = self._selected_gpu_indexes_by_gpu_type_and_worker.get(gpu_type, {})
        available_keys = (
            None
            if split_stages
            else {
                w.id if w.id is not None else w.name
                for w in self._available_manual_workers(workers)
            }
        )

        def is_eligible(worker: Worker) -> bool:
            key = worker.id if worker.id is not None else worker.name
            if available_keys is not None and key not in available_keys:
                return False
            width = _worker_gpu_count(worker)
            return width > 0 and (
                split_stages or len(pins.get(worker.name, [])) == width
            )

        if preferred := self._pinned_router_primary():
            for index, worker in enumerate(workers):
                if worker.name != preferred:
                    continue
                if index == 0:
                    return workers
                if not is_eligible(worker):
                    logger.warning(
                        "Skipping GPUSTACK_MAIN_WORKER promotion to %s because it is "
                        "not eligible as a manual primary Worker.",
                        preferred,
                    )
                    return workers
                logger.info(
                    "GPUSTACK_MAIN_WORKER selects %s as the primary Worker.", preferred
                )
                return [worker, *workers[:index], *workers[index + 1 :]]
            return workers

        lead_width = _worker_gpu_count(workers[0])
        exact_total = (
            self._gpu_count is not None
            and sum(_worker_gpu_count(w) for w in workers) == self._gpu_count
        )
        for require_lead_width in (True, False) if exact_total else (True,):
            for index, worker in enumerate(workers):
                if require_lead_width and _worker_gpu_count(worker) != lead_width:
                    continue
                if is_eligible(worker) and self._manual_worker_ram_fits(
                    worker, fraction, gpu_type, reserve_router=True
                ):
                    if index == 0:
                        return workers
                    return [worker, *workers[:index], *workers[index + 1 :]]
        return workers

    def _prefer_balanced_manual_pool(
        self,
        workers: List[Worker],
        fraction: float,
        gpu_type: Optional[str],
        *,
        split_stages: bool = False,
    ) -> List[Worker]:
        """Return a complete TP group in launch order, or defer to manual ranking."""
        width = max((len(w.status.gpu_devices) for w in workers), default=0)
        if not width or self._is_diffusion:
            return []
        count, remainder = divmod(self._gpu_count, width)
        if remainder or count < 2 or count > len(workers):
            return []
        balance = self._requires_similar_vram(width)
        # Even a fixed group can choose which Worker runs the router.
        if (
            self._manual_minimum is None
            and not self._managed_sglang
            and (count == len(workers) or not balance)
        ):
            return []

        pins = self._selected_gpu_indexes_by_gpu_type_and_worker.get(gpu_type, {})
        layout = placement_parallelism(
            self._model, self._backend_family, [width] * count
        )
        eligible, fallback = [], []
        available = workers if split_stages else self._available_manual_workers(workers)
        for worker in available:
            if len(worker.status.gpu_devices) != width:
                continue
            # The base selector takes the primary's original pins. Never promote
            # a Worker whose pinned devices were filtered out by maintenance.
            if not split_stages and len(pins.get(worker.name, [])) != width:
                continue
            if not self._manual_worker_ram_fits(worker, fraction, gpu_type):
                continue
            fallback.append(worker)
            if not self._worker_gpus_meet_ratio(worker, gpu_type, fraction):
                continue
            budget = self._worker_gpu_budget(worker, gpu_type, fraction)
            if (
                budget * self._gpu_count >= self._vram_claim
                and not self._copy_vram_shortage(layout, [budget])
            ):
                eligible.append(worker)

        # Prefer the largest per-rank budget within a group.
        def rank_budget(worker):
            return self._worker_gpu_budget(worker, gpu_type, fraction)

        eligible.sort(key=rank_budget, reverse=True)
        if balance:
            pools = self._similar_worker_sets(eligible, gpu_type)
            ranked = self._manual_group_with_primary(pools, count, fraction, gpu_type)
            if (
                ranked
                or not self._can_relax_estimate()
                or len(eligible) == len(fallback)
            ):
                return ranked
            # Relax the estimate only after trying complete, fully funded groups.
            # Router RAM and TP balance still apply to the fallback.
            fallback.sort(key=rank_budget, reverse=True)
            pools = self._similar_worker_sets(fallback, gpu_type)
        elif self._manual_minimum is not None and not self._managed_sglang:
            pools = [eligible]
        else:
            # An extra busy Worker must not prevent a complete group from
            # finding a router host, even beyond the first count Workers.
            if len(eligible) < count:
                return []
            pools = [eligible]
        return self._manual_group_with_primary(
            pools, count, fraction, gpu_type, balance=balance
        )

    def _can_relax_estimate(self) -> bool:
        """Only a single manual replica can fall back on an estimated budget."""
        return (
            self._param_mem_fraction_static is None
            and self._model.replicas == 1
            and self._validation.mode == "strict"
        )

    def _manual_group_at_minimum(self, pool: List[Worker], count: int) -> List[Worker]:
        """Keep the primary first and include a Worker that sets the trial fraction."""
        if len(pool) < count:
            return []
        anchor = self._worker_anchor(pool, self._manual_minimum)
        if anchor is None:
            return []
        return [*pool[: count - 1], pool[max(count - 1, anchor)]]

    def _manual_group_with_primary(
        self,
        pools: List[List[Worker]],
        count: int,
        fraction: float,
        gpu_type: Optional[str],
        *,
        balance: bool = True,
    ) -> List[Worker]:
        """Keep a complete group starting at a viable primary whenever possible."""
        can_host = {}
        fallback = []
        preferred = self._pinned_router_primary()
        for pool in reversed(pools):
            if len(pool) < count:
                continue
            if preferred:
                # Select the pinned primary before trimming the group. SMG
                # admission must check that Worker's RAM, including on retries.
                ordered = sorted(pool, key=lambda w: w.name != preferred)
                if ordered[0].name != preferred:
                    logger.warning(
                        "Skipping router promotion because GPUSTACK_MAIN_WORKER "
                        "selects %s outside this group.",
                        preferred,
                    )
                    continue
                group = self._manual_group_at_minimum(ordered, count)
                if group:
                    return group
                continue
            ordered, start = self._rank_router_pool(pool, fraction, gpu_type, can_host)
            # Without balancing, retain the highest-budget followers when
            # promoting a later primary instead of dropping the whole prefix.
            if balance or start == 0:
                group = self._manual_group_at_minimum(pool[start:], count)
                if group:
                    return group
            if ordered and not fallback:
                fallback = self._manual_group_at_minimum(ordered, count)

        return fallback

    def _manual_worker_ram_fits(
        self,
        worker: Worker,
        fraction: float,
        gpu_type: Optional[str],
        *,
        reserve_router: bool = False,
    ) -> bool:
        vram = {
            gpu.index: int(gpu.memory.total * fraction)
            for gpu in worker.status.gpu_devices
        }
        ram = get_computed_ram_claim(
            self._model, vram, offloaded_ram=self._offloaded_ram
        )
        if reserve_router:
            ram = (ram or 0) + ROUTER_DEFAULT_MEMORY
        return not self._worker_ram_overcommit_message(worker, ram, gpu_type)

    def _available_manual_workers(self, workers: List[Worker]) -> List[Worker]:
        # Speculative checks must not replace the final placement's diagnostics.
        messages = self._messages
        try:
            return [
                worker
                for worker in workers
                if self._validate_distributed_limit_per_worker(worker)
            ]
        finally:
            self._messages = messages

    def _valid_fixed_split_widths(self) -> List[int]:
        if not self._explicit_parallelism or not self._gpu_count or self._gpu_count < 2:
            return []
        probe = placement_parallelism(
            self._model, self._backend_family, [self._gpu_count]
        )
        if (
            probe.weight_shards * probe.dp * probe.pcp != self._gpu_count
            and not self._manual_count_override
        ):
            return []
        declared = self._get_nnodes()
        if declared is None and probe.dp > 1 and self._validation.mode != "warn":
            return []
        widths = []
        for width in range(self._gpu_count // 2, 0, -1):
            count, remainder = divmod(self._gpu_count, width)
            if remainder or count < 2 or (declared is not None and declared != count):
                continue
            layout = placement_parallelism(
                self._model, self._backend_family, [width] * count
            )
            if self._rank_layout_issue(layout.tp, layout.pp, count):
                continue
            local_ranks = layout.weight_shards * layout.dp // count
            if width < local_ranks:
                continue
            widths.append(width)
        return widths

    def _layout_fraction(
        self,
        calculator,
        group: List[Worker],
        counts: List[int],
        minimum: Optional[int],
        fraction: float,
    ) -> float:
        if not calculator:
            return fraction
        fractions = calculator.fractions_for_layout(counts)
        capacity = minimum or min(self._worker_capacity(w) for w in group)
        return fractions.get(capacity, 0)

    def _manual_layout_mismatch_message(self) -> str:
        declared = self._get_nnodes()
        if declared == 1:
            return f"SGLang --nnodes=1 requires all {self._gpu_count} GPUs on 1 Worker."
        if self._explicit_parallelism:
            layout = placement_parallelism(
                self._model, self._backend_family, [self._gpu_count]
            )
            if declared is None and layout.dp > 1 and self._validation.mode != "warn":
                return SGLANG_MULTI_NODE_DP_ERROR
            parts = [f"TP={layout.tp}", f"PP={layout.pp}"]
            if layout.dp > 1:
                parts.append(f"DP={layout.dp}")
            if declared is not None:
                parts.append(f"--nnodes={declared}")
            constraint = ", ".join(parts)
            valid_widths = self._valid_fixed_split_widths()
            if valid_widths:
                if self._model.distributed_inference_across_workers is False:
                    return (
                        f"SGLang cannot fit {self._gpu_count} GPUs with {constraint} on one Worker. "
                        "Set distributed_inference_across_workers=true to split the replica."
                    )
                options = " or ".join(
                    _format_gpu_split(w, self._gpu_count // w) for w in valid_widths[:2]
                )
                return (
                    f"SGLang cannot fit {self._gpu_count} GPUs with {constraint} on "
                    "the selected Workers. Select an equal GPU count per Worker, "
                    f"for example {options}."
                )
            if declared is not None and (
                issue := self._rank_layout_issue(layout.tp, layout.pp, declared)
            ):
                return issue
            return (
                f"SGLang cannot fit {self._gpu_count} GPUs with {constraint} on "
                "the selected Workers."
            )
        divisors = [
            w
            for w in range(self._gpu_count // 2, 0, -1)
            if self._gpu_count % w == 0
            and (declared is None or declared == self._gpu_count // w)
        ]
        if divisors:
            options = " or ".join(
                _format_gpu_split(w, self._gpu_count // w) for w in divisors[:2]
            )
            return (
                f"SGLang needs {self._gpu_count} GPUs in an equal count per Worker "
                f"that divides {self._gpu_count}, for example {options}."
            )
        return (
            f"SGLang needs {self._gpu_count} GPUs distributed evenly across "
            "the selected Workers."
        )

    def _manual_layout_widths(
        self, workers: List[Worker], skip_count: bool
    ) -> Iterator[Optional[int]]:
        """Try whole Workers first unless TP is rendered from the local allocation."""
        stage_width = self._manual_stage_width()
        yield stage_width
        if stage_width or not self._can_split_manual_pool():
            return
        if (
            skip_count
            and not self._manual_count_override
            and not self._manual_requires_multiple_workers()
        ):
            return

        for width in self._valid_fixed_split_widths():
            if self._gpu_count // width > len(workers):
                break
            if any(len(w.status.gpu_devices) > width for w in workers):
                yield width

    def _manual_worker_layouts(
        self,
        workers: List[Worker],
        gpu_type: Optional[str],
        skip_count: bool,
        split_width: Optional[int],
    ) -> Iterator[Tuple[List[Worker], Optional[int], float]]:
        """Try each capacity before deciding how to split ranks across Workers."""
        calculator = self._layout_calculators.get(gpu_type)
        declared = (
            self._get_nnodes()
            if self._explicit_parallelism and not skip_count
            else None
        )
        totals = {
            gpu.memory.total
            for worker in workers
            for gpu in worker.status.gpu_devices
            if gpu.memory and gpu.memory.total
        }
        for minimum, fraction in self._capacity_options(gpu_type, totals):
            # Width is measured after filtering pins. A mixed Worker can
            # contribute a different width at each capacity threshold.
            pool = []
            for worker in workers:
                devices = [
                    gpu
                    for gpu in worker.status.gpu_devices
                    if gpu.memory and (gpu.memory.total or 0) >= (minimum or 1)
                ]
                if len(devices) >= (split_width or 1):
                    pool.append(copy_worker_with_gpu_devices(worker, devices))
            groups = [pool] if split_width else self._split_by_gpu_count(pool)
            # A user-managed layout can combine Workers of different widths
            # or take only some GPUs on the last Worker. Keep the equal groups
            # too: a greedy 3+1 may fail launch validation where 2+2 succeeds.
            if (
                not split_width
                and skip_count
                and self._explicit_parallelism
                and len(pool) >= 2
            ):
                width = len(pool[0].status.gpu_devices)
                if len(groups) > 1 or self._gpu_count % width:
                    yield pool, minimum, fraction
            for group in groups:
                width = split_width or len(group[0].status.gpu_devices)
                count, remainder = divmod(self._gpu_count, width)
                if remainder or count < 2 or len(group) < count:
                    continue
                if declared is not None and count != declared:
                    continue
                trial_fraction = self._layout_fraction(
                    calculator, group, [width] * count, minimum, fraction
                )
                if trial_fraction > 0:
                    yield group, minimum, trial_fraction

    def _manual_vram_windows(
        self, workers: List[Worker], gpu_type: Optional[str], width: int
    ) -> Iterator[List[Worker]]:
        """Try a common free-VRAM range before truncating each Worker's pins."""
        count = self._gpu_count // width
        # Graph defaults can make fractions non-monotonic across capacities.
        # Drop only pins that cannot fit a rank at any applicable fraction.
        totals = {
            gpu.memory.total
            for worker in workers
            for gpu in worker.status.gpu_devices
            if gpu.memory and gpu.memory.total
        }
        fractions = [
            fraction
            for _, fraction in self._capacity_options(gpu_type, totals, [width] * count)
            if fraction > 0
        ]
        if not fractions:
            return
        min_fraction, max_fraction = min(fractions), max(fractions)
        preferred = self._pinned_router_primary()
        router_hosts = set()
        devices = []
        for worker in workers:
            if len(worker.status.gpu_devices) < width:
                continue
            available = self.get_worker_allocatable_resource(worker, gpu_type)
            if ram_not_enough(self._ram_claim, available):
                continue
            pins = [
                (gpu, vram)
                for gpu in worker.status.gpu_devices
                if gpu.memory
                and gpu.memory.total
                and (vram := available.vram.get(gpu.index, 0)) / gpu.memory.total
                >= min_fraction
                and int(vram * max_fraction) * self._gpu_count >= self._vram_claim
            ]
            if len(pins) < width:
                continue
            devices.append((worker, pins))
            if (
                self._managed_sglang
                and (not preferred or preferred == worker.name)
                and not ram_not_enough(
                    self._ram_claim + ROUTER_DEFAULT_MEMORY, available
                )
            ):
                router_hosts.add(worker.name)
        if len(devices) < count or not any(len(pins) > width for _, pins in devices):
            return
        if self._managed_sglang and not router_hosts:
            return

        # Every balanced subset has a largest member. Try its free VRAM as
        # the ceiling, keeping the original pin order within the window.
        ceilings = {vram for _, pins in devices for _, vram in pins if vram > 0}
        if len(ceilings) < 2:
            return
        for ceiling in sorted(ceilings, reverse=True):
            floor = ceiling * _TP_VRAM_BALANCE_RATIO
            pool = []
            for worker, pins in devices:
                selected = [gpu for gpu, vram in pins if floor <= vram <= ceiling]
                if len(selected) >= width:
                    pool.append((worker, selected))
            if len(pool) >= count and (
                not self._managed_sglang or any(w.name in router_hosts for w, _ in pool)
            ):
                yield [
                    copy_worker_with_gpu_devices(w, selected) for w, selected in pool
                ]

    def _manual_width_trials(
        self,
        workers: List[Worker],
        request: RequestEstimateUsage,
        gpu_type: Optional[str],
        skip_count: bool,
        width: Optional[int],
    ) -> Iterator[
        Tuple[Optional[int], List[ModelInstanceScheduleCandidate], List[str]]
    ]:
        """Validate each pool with only its eligible pins and its own diagnostics."""
        for pool, minimum, fraction in self._manual_worker_layouts(
            workers, gpu_type, skip_count, width
        ):
            trial = copy(self)
            # Rejected trials must not hide the chosen group's overcommit warning.
            trial._messages = []
            trial._manual_minimum = minimum
            trial._selected_gpu_indexes_by_gpu_type_and_worker = {
                gpu_type: {
                    w.name: sorted(g.index for g in w.status.gpu_devices) for w in pool
                }
            }
            candidates = [
                candidate
                for candidate in trial._manual_worker_group(
                    pool, fraction, request, gpu_type, stage_width=width
                )
                if trial._manual_trial_fits(candidate, pool, request, skip_count)
            ]
            yield minimum, candidates, trial._messages

    def _manual_layout_candidates(
        self,
        workers: List[Worker],
        request: RequestEstimateUsage,
        gpu_type: Optional[str],
        skip_count: bool,
    ) -> Tuple[List[ModelInstanceScheduleCandidate], List[str]]:
        """Keep the first width with a balanced fit across all capacity tiers."""
        whole, candidates, errors = [], [], []
        for width in self._manual_layout_widths(workers, skip_count):
            for minimum, matches, messages in self._manual_width_trials(
                workers, request, gpu_type, skip_count, width
            ):
                # Keep a funded user-managed split. Retain an overcommit
                # only as a fallback while other groups are still available.
                if self._manual_count_override and minimum is None:
                    funded = [c for c in matches if not c.overcommit]
                    if funded:
                        return funded, []
                candidates.extend(matches)
                errors.extend(messages)
            if any(
                not c.overcommit and self._manual_group_balanced(c) for c in candidates
            ):
                return candidates, []
            # Splitting spare pins may improve TP balance, but must not turn
            # a funded whole-Worker placement into an overcommit.
            if width is None and any(not c.overcommit for c in candidates):
                whole, candidates = candidates, []
            if width and self._requires_similar_vram(width):
                for window in self._manual_vram_windows(workers, gpu_type, width):
                    retry = [
                        c
                        for _, matches, _ in self._manual_width_trials(
                            window, request, gpu_type, skip_count, width
                        )
                        for c in matches
                        if not c.overcommit
                    ]
                    if retry:
                        return retry, []
        return whole or candidates, errors

    def _manual_select_multi_worker_multi_gpu_candidates(
        self,
        workers: List[Worker],
        gpu_memory_utilization: float,
        request: RequestEstimateUsage,
        gpu_type: Optional[str] = None,
    ) -> List[ModelInstanceScheduleCandidate]:
        workers = [w for w in workers if w.status and w.status.gpu_devices]
        fixed = self._gpu_count == len(self._model.gpu_selector.gpu_ids)
        skip_count = should_skip_gpu_count_check(
            self._model, backend_family=self._backend_family
        )
        # A greedy selection can fill the primary and leave no ranks for
        # a required follower, even when every GPU has the same capacity.
        if fixed or (
            skip_count
            and gpu_type not in self._fractions_by_capacity
            and not self._manual_count_override
            and not self._manual_requires_multiple_workers()
        ):
            return self._manual_worker_group(
                workers, gpu_memory_utilization, request, gpu_type
            )

        candidates, errors = self._manual_layout_candidates(
            workers, request, gpu_type, skip_count
        )
        if candidates:
            # Do not replace a feasible user-managed split with a balanced
            # overcommit from a different capacity tier.
            if skip_count:
                candidates = [c for c in candidates if not c.overcommit] or candidates
            return [max(candidates, key=self._manual_group_priority)]
        if errors:
            for message in errors:
                self._add_message(message)
        elif skip_count:
            # An inferred layout may have no equal-width trial. Explain why
            # its original split cannot launch without admitting an unpriced group.
            for candidate in self._manual_worker_group(
                workers, gpu_memory_utilization, request, gpu_type
            ):
                self._fits_parallelism(candidate)
        elif self._local_tp_stages:
            self._report_local_tp_mismatch()
        else:
            self._add_message(self._manual_layout_mismatch_message())
        return []

    def _manual_group_priority(
        self, candidate: ModelInstanceScheduleCandidate
    ) -> Tuple[bool, bool, int]:
        """Keep a balanced group if possible, then prefer a fit over an overcommit."""
        return (
            self._manual_group_balanced(candidate)
            and (not candidate.overcommit or self._can_relax_estimate()),
            not candidate.overcommit,
            min(self._usable_vram_per_gpu(candidate)),
        )

    def _manual_trial_fits(
        self,
        candidate: ModelInstanceScheduleCandidate,
        pool: List[Worker],
        request: RequestEstimateUsage,
        skip_count: bool,
    ) -> bool:
        if skip_count and self._explicit_parallelism:
            self._price_manual_allocation(candidate, pool, request)
        elif not self._uses_manual_minimum(candidate, pool):
            return False
        if not self._validate_distributed_limit_per_worker(candidate.worker):
            return False
        # Per-copy checks use the idle reservation for manual overcommit.
        fraction = candidate.computed_resource_claim.vram_utilization
        candidate.overcommit, _, _ = (
            self._generate_manual_selected_gpus_overcommit_message(
                candidate, self._evaluated_workers, request, fraction
            )
        )
        # SMG reserves RAM on a copy. Keep the engine claim until final selection.
        return bool(self._filter_launchable_candidates([candidate]))

    def _price_manual_allocation(
        self,
        candidate: ModelInstanceScheduleCandidate,
        pool: List[Worker],
        request: RequestEstimateUsage,
    ) -> None:
        """A partial follower may leave the trial's smallest card unused."""
        workers = {w.id: w for w in pool}
        members = [(candidate.worker, candidate)] + [
            (workers[sw.worker_id], sw) for sw in candidate.subordinate_workers
        ]
        minimum = min(
            gpu.memory.total
            for worker, member in members
            for gpu in worker.status.gpu_devices
            if gpu.index in member.gpu_indexes
        )
        fraction = self._fraction(candidate.gpu_type, minimum)
        if fraction == candidate.computed_resource_claim.vram_utilization:
            return
        for worker, member in members:
            claim = member.computed_resource_claim
            claim.vram_utilization = fraction
            claim.vram = self._get_worker_resource_claim(
                worker, member.gpu_indexes, fraction, request, candidate.gpu_type
            )
            claim.ram = self._compute_ram_claim(claim.vram, request.ram)

    def _uses_manual_minimum(
        self, candidate: ModelInstanceScheduleCandidate, pool: List[Worker]
    ) -> bool:
        if self._manual_minimum is None:
            return True
        workers = {w.id: w for w in pool}
        members = [(candidate.worker.id, candidate.gpu_indexes or [])] + [
            (w.worker_id, w.gpu_indexes or [])
            for w in candidate.subordinate_workers or []
        ]
        return any(
            ((gpu.memory.total or 0) if gpu.memory else 0) == self._manual_minimum
            for worker_id, gpu_indexes in members
            if (worker := workers.get(worker_id)) is not None
            and worker.status
            and worker.status.gpu_devices
            for gpu in worker.status.gpu_devices
            if gpu.index in gpu_indexes
        )

    def _manual_worker_group(
        self,
        workers: List[Worker],
        gpu_memory_utilization: float,
        request: RequestEstimateUsage,
        gpu_type: Optional[str],
        *,
        stage_width: Optional[int] = None,
    ) -> List[ModelInstanceScheduleCandidate]:
        width = stage_width if stage_width is not None else self._manual_stage_width()
        if not width or all(len(w.status.gpu_devices) <= width for w in workers):
            candidates = super()._manual_select_multi_worker_multi_gpu_candidates(
                workers, gpu_memory_utilization, request, gpu_type
            )
            for candidate in candidates:
                candidate.computed_resource_claim.vram_utilization = (
                    gpu_memory_utilization
                )
            return candidates

        count = self._gpu_count // width
        eligible = []
        for worker in workers:
            self._select_manual_stage_gpus(
                worker, width, gpu_memory_utilization, gpu_type
            )
            if len(worker.status.gpu_devices) == width:
                eligible.append(worker)
        if len(eligible) < count:
            if self._local_tp_stages is not None:
                self._report_local_tp_mismatch()
            return []

        available = [
            worker
            for worker in eligible
            if self._validate_distributed_limit_per_worker(worker)
        ]
        if len(available) < count:
            return []
        ranked = self._prefer_balanced_manual_pool(
            available, gpu_memory_utilization, gpu_type, split_stages=True
        ) or self._promote_manual_router_primary(
            sorted(
                available,
                key=lambda worker: self._manual_stage_sort_key(
                    worker, gpu_memory_utilization, gpu_type
                ),
                reverse=True,
            ),
            gpu_memory_utilization,
            gpu_type,
            split_stages=True,
        )
        return [
            _create_candidate(
                self._model,
                ranked[:count],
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

        if not worker.status or not worker.status.gpu_devices:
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
            fraction = self._fraction(gpu_type, gpu.memory.total)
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
                not self._is_diffusion and allocatable_gpu_utilization < fraction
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
                fraction,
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
                        vram_utilization=fraction if not self._is_diffusion else None,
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
        """Only drop cards that cannot meet any capacity's reservation."""
        fractions = self._fractions_by_capacity.get(gpu_type)
        if fractions:
            return min(fractions.values())
        return self._mem_fraction_static_by_gpu_type.get(gpu_type) or 0

    def _record_multi_gpu_capacity(
        self,
        worker: Worker,
        gpu_type: Optional[str],
        best_group: int,
        best_fraction: Optional[float],
    ) -> None:
        """Keep the largest Worker's capacity for the refusal message."""
        allocatable = self.get_worker_allocatable_resource(worker, gpu_type)
        worker_vram = sum(allocatable.vram.values())
        if (
            self._largest_multi_gpu_total
            and worker_vram <= self._largest_multi_gpu_vram
        ):
            return
        usable = []
        for gpu in worker.status.gpu_devices:
            if not gpu.memory or not gpu.memory.total:
                continue
            fraction = best_fraction or self._fraction(gpu_type, gpu.memory.total)
            free = allocatable.vram.get(gpu.index, 0)
            if free / gpu.memory.total >= fraction:
                usable.append(self._usable_vram(gpu.memory.total, free, fraction))
        self._largest_multi_gpu_vram = worker_vram
        self._largest_multi_gpu_total = len(worker.status.gpu_devices)
        self._largest_multi_gpu_utilization_satisfied_count = len(usable)
        self._largest_multi_gpu_usable_vram = sum(usable)
        self._largest_multi_gpu_group_vram = best_group

    def _gpu_windows(
        self, infos: List[WorkerGPUInfo], gpu_type: Optional[str], balance: bool = True
    ) -> Iterator[Tuple[List[WorkerGPUInfo], int, float]]:
        """Try the freest GPUs first for each possible launch width."""
        infos = sorted(infos, key=lambda info: info.allocatable_vram, reverse=True)
        widths = [self._gpu_count]
        if not self._gpu_count:
            dp, cp = self._attention_sizes
            group = max(1, dp * cp)
            widths = range(max(2, group), len(infos) + 1, group)
            if not widths:
                # A small pool still needs a useful TP refusal.
                widths = range(2, len(infos) + 1)
        totals = {info.gpu_device.memory.total for info in infos}
        for width in widths:
            options = list(self._capacity_options(gpu_type, totals, [width]))
            eligible = {minimum: [] for minimum, _ in options}
            last_minimum = {}
            for info in infos:
                total = info.gpu_device.memory.total
                free = info.allocatable_vram
                for minimum, fraction in options:
                    if (
                        minimum is not None and total < minimum
                    ) or free / total < fraction:
                        continue
                    cards = eligible[minimum]
                    cards.append(info)
                    if minimum is None or total == minimum:
                        last_minimum[minimum] = len(cards) - 1
                    start = len(cards) - width
                    # A window must actually use the capacity that sets its fraction.
                    if start < 0 or last_minimum.get(minimum, -1) < start:
                        continue
                    if (
                        not balance
                        or free
                        >= cards[start].allocatable_vram * _TP_VRAM_BALANCE_RATIO
                    ):
                        yield cards, start, fraction

    def _gpu_groups(
        self, worker: Worker, gpu_type: Optional[str], pins: Optional[List[int]]
    ) -> Iterator[List[WorkerGPUInfo]]:
        ratio = self._min_allocatable_ratio(gpu_type)
        groups = group_worker_gpu_by_memory(
            [worker], self._resource_view, self._ram_claim, gpu_type, ratio
        )
        if pins:
            # Manual pins are already ranked by free share in the base selector.
            preferred = set(pins[: self._gpu_count])
            cards = [info for group in groups for info in group]
            yield [info for info in cards if info.gpu_device.index in preferred]
            yield cards
            return

        yield from groups
        # An inferred TP can lower the reservation. Include rejected cards in
        # the overlapping search, where each window checks its actual fraction.
        if gpu_type in self._layout_calculators and sum(map(len, groups)) < len(
            worker.status.gpu_devices
        ):
            groups = group_worker_gpu_by_memory(
                [worker], self._resource_view, self._ram_claim, gpu_type
            )
        elif len(groups) < 2:
            return
        yield [info for group in groups for info in group]

    def _select_gpu_window(
        self,
        worker: Worker,
        gpu_type: Optional[str],
        pins: Optional[List[int]] = None,
        balance: bool = True,
    ) -> Optional[ModelInstanceScheduleCandidate]:
        windows = (
            window
            for group in self._gpu_groups(worker, gpu_type, pins)
            if len(group) >= max(2, self._gpu_count)
            for window in self._gpu_windows(group, gpu_type, balance)
        )
        best_group = 0
        best_fraction = None
        for eligible, start, fraction in windows:
            weakest = eligible[-1]
            width = len(eligible) - start
            budget = width * self._usable_vram(
                weakest.gpu_device.memory.total, weakest.allocatable_vram, fraction
            )
            if budget > best_group:
                best_group, best_fraction = budget, fraction
            if budget > self._best_multi_gpu_group_vram:
                self._best_multi_gpu_group_vram = budget
                self._best_multi_gpu_group_size = width

            if budget < self._vram_claim or not self._allows_tp_width(
                self._tp_size if self._explicit_parallelism else width
            ):
                continue
            indexes = [item.gpu_device.index for item in eligible[start:]]
            if pins:
                selected = set(indexes)
                indexes = [i for i in pins if i in selected]
            claim = self._get_worker_resource_claim(
                worker, indexes, fraction, gpu_type=gpu_type
            )
            candidate = self._single_worker_candidate(
                worker, gpu_type, indexes, claim, fraction
            )
            if candidate:
                return candidate
        self._record_multi_gpu_capacity(worker, gpu_type, best_group, best_fraction)
        return None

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
        if (
            not worker.status
            or not worker.status.gpu_devices
            or len(worker.status.gpu_devices) < 2
        ):
            return []
        if not self._worker_ram_fits(worker, {}, gpu_type):
            return []

        if not self._is_diffusion:
            candidate = self._select_gpu_window(worker, gpu_type)
            if candidate:
                return [candidate]
        else:
            # Diffusion requires the full model budget on every selected device.
            for group in group_worker_gpu_by_memory(
                [worker], self._resource_view, self._ram_claim, gpu_type
            ):
                if len(group) < 2 or any(
                    g.allocatable_vram < self._vram_claim for g in group
                ):
                    continue
                available = sum(g.allocatable_vram for g in group)
                if available > self._largest_multi_gpu_vram:
                    self._largest_multi_gpu_vram = available
                    self._best_multi_gpu_group_size = len(group)
                claim = {}
                for item in sorted(
                    group, key=lambda g: g.allocatable_vram, reverse=True
                ):
                    claim[item.gpu_device.index] = item.allocatable_vram
                    if self._gpu_count and len(claim) < self._gpu_count:
                        continue
                    if self._allows_tp_width(
                        self._tp_size if self._explicit_parallelism else len(claim)
                    ):
                        candidate = self._single_worker_candidate(
                            worker, gpu_type, list(claim), claim, None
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
                event_msg = f"SGLang Diffusion requires each GPU to provide {byte_to_gib(self._vram_claim)} GiB of allocatable VRAM when running in parallel."
            else:
                event_msg = f"The largest available worker has {byte_to_gib(self._largest_multi_gpu_vram):.2f} GiB allocatable VRAM."
            if (
                gpu_type in self._layout_calculators
                and not self._largest_multi_gpu_group_vram
            ):
                event_msg += " No eligible multi-GPU group has a usable VRAM budget."
            elif fraction != 0 and not self._is_diffusion:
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

    def _requires_similar_vram(self, gpus_per_worker: int) -> bool:
        """Whether SGLang refuses to start on workers with different free VRAM.

        With tensor parallelism, every GPU of all pipeline stages needs at least 90%
        of the free VRAM of any other.
        """
        check = (self._model.env or {}).get(_VRAM_BALANCE_CHECK_ENV)
        if str(check).lower() in ("false", "0", "no", "n"):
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
                if lowest >= floor and highest * _TP_VRAM_BALANCE_RATIO <= floor
            ]
            if members and not (
                similar_sets and set(members).issubset(similar_sets[-1])
            ):
                similar_sets.append(members)
        return [[workers[position] for position in members] for members in similar_sets]

    def _rank_router_pool(
        self,
        pool: List[Worker],
        fraction: float,
        gpu_type: Optional[str],
        can_host: Dict[int, bool],
    ) -> Tuple[List[Worker], int]:
        """Promote the first feasible primary in an equal-width pool.

        Return the launch order and the number of leading Workers that fit
        only the engine. Pools can overlap, so share RAM checks across them.
        """
        if not self._managed_sglang:
            return pool, 0
        for index, worker in enumerate(pool):
            if worker.id not in can_host:
                can_host[worker.id] = self._manual_worker_ram_fits(
                    worker, fraction, gpu_type, reserve_router=True
                )
            if can_host[worker.id]:
                if not index:
                    return pool, 0
                return [worker, *pool[:index], *pool[index + 1 :]], index
        return [], len(pool)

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

    def _worker_gpu_budget(
        self, worker: Worker, gpu_type: Optional[str], fraction: float
    ) -> int:
        """The VRAM SGLang can use on each GPU when it takes the whole worker."""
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
        self, workers: List[Worker], gpu_type: Optional[str], fraction: float
    ) -> List[Worker]:
        """The workers that can join a placement, those with most VRAM first.

        The worker with least VRAM sets the budget of all, so taking them in this
        order gives the largest budget for any number of workers.
        """
        usable_workers = [
            worker
            for worker in workers
            if self._worker_gpus_meet_ratio(worker, gpu_type, fraction)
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
            key=lambda worker: self._worker_gpu_budget(worker, gpu_type, fraction),
            reverse=True,
        )

    def _ranked_worker_options(
        self, workers: List[Worker], gpu_type: Optional[str]
    ) -> Iterator[Tuple[List[Worker], Optional[int], float, Optional[int]]]:
        """Recheck free VRAM for each inferred pipeline, once for a fixed layout."""
        width = len(workers[0].status.gpu_devices)
        capacities = {w.id: self._worker_capacity(w) for w in workers}
        if gpu_type not in self._layout_calculators:
            sizes = [None]
        elif self._gpu_count:
            sizes = [self._gpu_count // width]
        else:
            sizes = range(2, len(workers) + 1)
        for size in sizes:
            counts = [width] * size if size else None
            for minimum, fraction in self._capacity_options(
                gpu_type, capacities.values(), counts
            ):
                eligible = [
                    w for w in workers if minimum is None or capacities[w.id] >= minimum
                ]
                ranked = self._workers_by_gpu_budget(eligible, gpu_type, fraction)
                if ranked:
                    yield ranked, minimum, fraction, size

    def _router_pools(
        self, workers: List[Worker], gpu_type: Optional[str]
    ) -> Iterator[Tuple[List[Worker], Optional[int], float, Optional[int], bool]]:
        """Rank a router host only after pricing the group's actual layout."""
        can_host = defaultdict(dict)
        pools = self._fallback_pools
        if self._fallback_source is None:
            ratio = self._min_allocatable_ratio(gpu_type)
            eligible = [
                w for w in workers if self._worker_gpus_meet_ratio(w, gpu_type, ratio)
            ]
            pools = self._worker_pools(eligible, gpu_type)
            if gpu_type in self._layout_calculators and len(eligible) < len(workers):
                # Inferred pipelines may also fit Workers below the initial threshold.
                pools.extend(self._worker_pools(workers, gpu_type))
        for pool in pools:
            for ranked, minimum, fraction, target in self._ranked_worker_options(
                pool, gpu_type
            ):
                ordered, lead = self._rank_router_pool(
                    ranked, fraction, gpu_type, can_host[fraction]
                )
                if ordered:
                    yield ordered, minimum, fraction, target, True
                if lead > 1 or not ordered:
                    yield ranked[:lead], minimum, fraction, target, False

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
        workers = [w for group in workers_by_gpu_count.values() for w in group]
        best = engine_only = None
        largest_vram = similar_vram = 0
        for pool, minimum, fraction, target, has_router in self._router_pools(
            workers, gpu_type
        ):
            if not has_router and engine_only:
                continue
            for size, last, vram_sum in self._combination_sizes(
                pool, gpu_type, minimum, fraction, target
            ):
                if vram_sum > largest_vram:
                    best = pool, size, last
                    largest_vram = vram_sum
                if not self._is_full_combination(pool, size):
                    continue
                similar_vram = max(similar_vram, vram_sum)
                if vram_sum < self._vram_claim:
                    continue
                candidate = _create_candidate(
                    self._model,
                    [*pool[: size - 1], pool[last]],
                    fraction,
                    offloaded_ram=self._offloaded_ram,
                )
                if not self._fits_parallelism(candidate):
                    continue
                if has_router:
                    return [candidate]
                # Other capacities and layouts may still admit a router.
                engine_only = candidate
                break

        if engine_only:
            return [engine_only]
        # Only the default pass reports shortfalls. Do not rank rejected pools again.
        if self._fallback_source is not None:
            return []

        workers_combination = []
        if best:
            pool, size, last = best
            workers_combination = [*pool[: size - 1], pool[last]]
        self._report_no_worker_combination(
            workers_by_gpu_count,
            workers_combination,
            largest_vram,
            similar_vram,
            gpu_type,
        )
        return []

    @staticmethod
    def _worker_capacity(worker: Worker) -> int:
        """Return the smallest total VRAM when the whole Worker participates."""
        return min(
            (gpu.memory.total or 0) if gpu.memory else 0
            for gpu in worker.status.gpu_devices
        )

    def _worker_anchor(
        self, pool: List[Worker], minimum: Optional[int]
    ) -> Optional[int]:
        """Find the best ranked Worker that supplies the assumed minimum."""
        if minimum is None:
            return 0
        return next(
            (
                i
                for i, worker in enumerate(pool)
                if self._worker_capacity(worker) == minimum
            ),
            None,
        )

    def _combination_sizes(
        self,
        pool: List[Worker],
        gpu_type: Optional[str],
        minimum: Optional[int],
        fraction: float,
        target: Optional[int] = None,
    ) -> Iterator[Tuple[int, int, int]]:
        """Yield worker count, last worker index and usable VRAM without copying every prefix."""
        if target and target > len(pool):
            return
        anchor = self._worker_anchor(pool, minimum)
        if anchor is None:
            return
        gpu_count = len(pool[0].status.gpu_devices)
        primary_budget = self._worker_gpu_budget(pool[0], gpu_type, fraction)
        for size in [target] if target else range(1, len(pool) + 1):
            if self._gpu_count and size * gpu_count > self._gpu_count:
                break
            # Promotion only moves the primary. Followers remain in descending
            # budget order, with the minimum-capacity Worker in the group.
            last = max(anchor, size - 1)
            budget = self._worker_gpu_budget(pool[last], gpu_type, fraction)
            yield size, last, size * gpu_count * min(primary_budget, budget)

    def _is_full_combination(self, pool: List[Worker], size: int) -> bool:
        """Whether that many workers of the pool have all GPUs a replica needs."""
        gpu_count = len(pool[0].status.gpu_devices)
        return size > 1 and size * gpu_count >= self._gpu_count

    def _report_no_worker_combination(
        self,
        workers_by_gpu_count: Dict[int, List[Worker]],
        workers_combination: List[Worker],
        largest_vram: int,
        similar_vram: int,
        gpu_type: Optional[str],
    ) -> None:
        """Explain why no workers were combined."""
        # Compare against the same layouts without the balance constraint
        # only when no placement succeeded.
        usable = {}
        any_vram = 0
        for group in workers_by_gpu_count.values():
            for ranked, minimum, fraction, target in self._ranked_worker_options(
                group, gpu_type
            ):
                usable.update((w.id, w) for w in ranked)
                for size, _, vram_sum in self._combination_sizes(
                    ranked, gpu_type, minimum, fraction, target
                ):
                    if self._is_full_combination(ranked, size):
                        any_vram = max(any_vram, vram_sum)
        if not usable:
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
                len(worker.status.gpu_devices) == gpu_count
                for worker in usable.values()
            )
            if unusable_count > 0:
                message += f" There are {unusable_count} {'workers' if unusable_count > 1 else 'worker'} that can provide {gpu_count} {'GPUs' if gpu_count > 1 else 'GPU'}, as the workers in the combination, but some GPUs among them fail to meet requirements."
            event_message.append(message)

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
        vram_utilization=mem_fraction_static,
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
    _enable_dp_attention: Optional[bool]
    _speculative_algorithm: Optional[str]
    _tp_size: int
    _pp_size: int
    _dp_size: int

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

        self.exhausted_sizes: set[int] = set()
        self.fractions_by_capacity: Dict[int, float] = {}
        self._argv = command.flatten_to_argv(model.backend_parameters)
        self._version = sglang_runner_version(model, backend_family=BackendEnum.SGLANG)
        self._role = find_last_parameter(
            self._argv, ["disaggregation-mode"], tokenized=True
        )
        if plan := bound_sglang_routing_plan(model):
            self._dp_size, self._enable_dp_attention = plan.ranks, plan.attention
        else:
            self._dp_size, _, self._enable_dp_attention = sglang_parallelism(
                model.backend_parameters
            )
        self._speculative_algorithm = sglang_speculative_algorithm(model)
        pins = selected_gpu_indexes_by_gpu_type_and_worker.get(gpu_type, {})
        selector = model.gpu_selector
        width = (
            selector.gpus_per_replica
            if selector and (selector.gpu_ids or selector.label_selector)
            else None
        )
        # Only exact pins determine the launch topology before selection.
        counts = list(map(len, pins.values()))
        if not counts or (width and sum(counts) > width):
            counts = [width or 1]
        layout = placement_parallelism(model, BackendEnum.SGLANG, counts)
        self._tp_size, self._pp_size = layout.tp, layout.pp
        self._layout_fractions: Dict[Tuple[int, int], Dict[int, float]] = {}

    def fractions_for_layout(self, counts: List[int]) -> Dict[int, float]:
        """Each inferred TP/PP layout has its own graph defaults and buffers."""
        layout = placement_parallelism(self._model, BackendEnum.SGLANG, counts)
        key = (layout.tp, layout.pp)
        if key not in self._layout_fractions:
            trial = copy(self)
            trial._tp_size, trial._pp_size = key
            self._layout_fractions[key] = {
                total: trial._fraction_for_capacity(byte_to_mib(total), self._npu)
                for total in self.fractions_by_capacity
            }
        return self._layout_fractions[key]

    def _memory_defaults(self, gpu_mem: float, is_npu: bool) -> Tuple[int, int]:
        """Return prefill chunk tokens and decode batch size for one GPU type."""
        small_tp = self._tp_size < 4
        if not gpu_mem:
            return 4096, 160
        if gpu_mem < 20 * 1024:
            return 2048, 8
        if is_npu and gpu_mem < 32 * 1024:
            return 32768, 16 if small_tp else 64
        # Ascend keeps its own capacity defaults even with phase-aware options.
        version = None if is_npu else self._version
        if gpu_mem < 35 * 1024 and not version_in_range(version, ">=1.0.1"):
            if version_in_range(version, ">=0.5.20"):
                return 4096, 48 if small_tp else 160
            return 2048, 24 if small_tp else 80
        if gpu_mem < 60 * 1024:
            if version_in_range(version, ">=1.0.0"):
                return 4096, 128 if small_tp else 160
            return 4096, 32 if small_tp else 160
        if is_npu and gpu_mem < 64 * 1024:
            return 32768, 64 if small_tp else 128
        if gpu_mem < 160 * 1024:
            return 8192, 256 if small_tp else 512
        return 16384, 512

    def _activation_tokens(
        self, chunk: int, decode_bs: int, running: Optional[int]
    ) -> int:
        if self._role == "decode":
            # Decode-only Workers never run a full prefill chunk.
            spec = self._model.speculative_config
            draft = find_last_int_parameter(
                self._argv, ["speculative-num-draft-tokens"], tokenized=True
            )
            if draft is None and spec and spec.enabled:
                draft = spec.num_draft_tokens
            return max((running or decode_bs) * (draft or 1), 2048)
        if chunk <= 0:
            chunk = (
                find_last_int_parameter(
                    self._argv, ["max-prefill-tokens"], tokenized=True
                )
                or 16384
            )
        return max(chunk, 2048)

    def _runtime_reserve_mib(self, gpu_mem: float, is_npu: bool) -> float:
        """Estimate activations and graph buffers using SGLang's memory_hook."""
        argv = self._argv
        default_chunk, default_bs = self._memory_defaults(gpu_mem, is_npu)
        chunk = find_last_int_parameter(argv, ["chunked-prefill-size"], tokenized=True)
        if chunk is None:
            chunk = default_chunk
        decode, prefill = resolve_cuda_graphs(
            argv,
            self._version,
            prefill_by_default=(
                self._gpu_type == "cuda" and not is_npu and self._pp_size == 1
            ),
        )
        running = find_last_int_parameter(
            argv, ["max-running-requests"], tokenized=True
        )
        # Some runners size default captures per attention rank. Explicit
        # lists and maxima remain independent of the running-request limit.
        per_rank = version_in_range(self._version, ">=1.0.1")
        attention_dp = self._dp_size if self._enable_dp_attention else 1
        if running and per_rank:
            default_bs = max(1, running // attention_dp)
        elif running and version_in_range(self._version, ">=0.5.22"):
            default_bs = min(default_bs, running)
        bs = max(decode.bs) if decode.bs else decode.max_bs or default_bs

        reserved = 512 + self._activation_tokens(chunk, bs, running) * 1.5
        reserved += self._tp_size * self._pp_size * 128
        deepep = (
            find_last_parameter(argv, ["moe-a2a-backend"], tokenized=True) == "deepep"
        )
        capture_decode = self._role != "prefill" and decode.backend != "disabled"
        if capture_decode:
            reserved += bs * 2
        if self._role != "prefill" and attention_dp > 1:
            # DPA needs padding even with decode capture disabled.
            reserved += bs * attention_dp * (4.5 if bs > 300 else 3)

        if self._role != "decode":
            prefill_tokens = chunk // attention_dp if per_rank else chunk
            limit = find_last_int_parameter(argv, ["max-total-tokens"], tokenized=True)
            reserved += prefill.prefill_reserve(
                min(prefill_tokens, limit) if limit else prefill_tokens,
                getattr(self._model_params, "kv_lora_rank", None) is not None,
            )
            if deepep and prefill.backend == "breakable":
                reserved += 1024

        if gpu_mem > 60 * 1024:
            reserved = max(reserved, 10 * 1024)
        if deepep and capture_decode:
            reserved += 2 * 1024
        return reserved

    def _cal_mem_fraction_static(self, workers: List[Worker]) -> Optional[float]:
        """Estimate the share available to weights and KV cache on one GPU type."""
        # Never apply one platform's defaults to another platform's capacity.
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

        # Explicit fractions bypass the calculator in cal_mem_fraction_static.
        if find_last_parameter(self._argv, ["mem-fraction-static"], tokenized=True):
            return 0

        # Graph defaults can change at capacity boundaries. Check each size once
        # before the smallest eligible device sets the shared fraction.
        self._npu = self._is_npu(workers)
        selected = self._selected_gpu_indexes_by_gpu_type_and_worker.get(self._gpu_type)
        totals = {
            gpu.memory.total
            for worker in workers
            for gpu in (worker.status and worker.status.gpu_devices) or []
            if gpu.memory
            and gpu.memory.total
            and (not selected or gpu.index in selected.get(worker.name, []))
        }
        fractions = {
            total: self._fraction_for_capacity(byte_to_mib(total), self._npu)
            for total in totals
        }
        # A rounded zero is exhaustion, not the selector's unset fraction.
        self.exhausted_sizes = {
            total for total, fraction in fractions.items() if fraction <= 0
        }
        self.fractions_by_capacity = {
            total: value for total, value in fractions.items() if value > 0
        }
        self._layout_fractions[self._tp_size, self._pp_size] = (
            self.fractions_by_capacity
        )
        total = self._get_min_gpu_sum(workers, self.exhausted_sizes)
        if not total and self.exhausted_sizes:
            return None
        return fractions.get(total, 0.88)

    def _fraction_for_capacity(self, gpu_mem: float, is_npu: bool) -> float:
        if not gpu_mem:
            return 0.88
        reserved_mem = self._runtime_reserve_mib(gpu_mem, is_npu)

        if self._speculative_algorithm is not None:
            if self._speculative_algorithm == "STANDALONE":
                # standalonedraft model and cuda graphs
                reserved_mem += 6 * 1024
            elif self._speculative_algorithm != "NGRAM":
                # eagle draft models and cuda graphs
                reserved_mem += 2 * 1024

        if (
            self._role != "decode"
            and find_bool_parameter(
                self._argv, ["enable-piecewise-cuda-graph"], tokenized=True
            )
            and not version_in_range(self._version, ">=0.5.14")
        ):
            piecewise_tokens = find_last_int_parameter(
                self._argv, ["piecewise-cuda-graph-max-tokens"], tokenized=True
            )
            reserved_mem += (piecewise_tokens or 0) // 4

        _mem_fraction_static = round((gpu_mem - reserved_mem) / gpu_mem, 3)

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

    def _get_min_gpu_sum(
        self, workers: List[Worker], excluded_sizes: AbstractSet[int] = frozenset()
    ) -> int:
        """Get the smallest eligible capacity, honoring a manual pool's replica width."""
        selected_by_worker = self._selected_gpu_indexes_by_gpu_type_and_worker.get(
            self._gpu_type, {}
        )
        totals = []
        for worker in workers:
            capacities = {
                gpu.index: gpu.memory.total
                for gpu in (worker.status and worker.status.gpu_devices) or []
                if gpu.memory
                and gpu.memory.total
                and gpu.memory.total not in excluded_sizes
            }
            if not selected_by_worker:
                totals.extend(capacities.values())
                continue

            selected = selected_by_worker.get(worker.name, [])
            width = self._model.gpu_selector.gpus_per_replica
            if selected and width:
                # Filter before taking the top N so a rejected card cannot occupy a slot.
                allocatable = self._resource_view.allocatable(worker, self._gpu_type)
                selected = [
                    idx
                    for idx in sort_gpu_indexes_by_allocatable_rate(
                        worker, allocatable.vram, gpu_type=self._gpu_type
                    )
                    if idx in selected and idx in capacities
                ][:width]
            totals.extend(capacities[idx] for idx in selected if idx in capacities)
        return min(totals, default=0)
